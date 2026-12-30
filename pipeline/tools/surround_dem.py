"""Surroundings from the photos: the elevation data (Copernicus GLO-30) laid under a scene's own points.

The data's cells sit half a cell, some 20 m, off the photos' frame, and the drone's GPS a few metres more; this finds the
shift and the height that fit the points the photos agree on (surround_points.py) and the trained model's own ground, and
resamples it in the scene's frame, the Earth's curve taken off. Where the points are few the shift stays near half a cell
(two scenes with points all round came out within 1.5 m of it).

--first: before there are points, from the model's own ground alone: good to a metre, for surround_stereo.py to start from.

A scene that isn't turned level (surround_tilt.py) is run twice where the photos show the sea's horizon: surround_level.py,
in between, measures how far its vertical leans, and the second run fits the elevation data leaning as much. The patches
themselves stay level: `lean` (metres up per metre east, per metre north) is to be added, to them and to the sea, by
whoever works in the scene's frame.

usage: uvp (with rasterio) tools/surround_dem.py <scene id> <dir> [--first]
  -> <dir>/dem_patch.npz: z (10 m grid, +-5 km), far_z (60 m, +-60 km), sea, lean
"""
import argparse, json, math, os
import numpy as np, rasterio
from scipy.ndimage import label, map_coordinates, spline_filter
from scipy.optimize import least_squares
import scene_level, surround_skyline
import visitor
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("dir"); ap.add_argument("--first", action="store_true"); a = ap.parse_args(); sid, out = a.scene, a.dir
cfg = json.load(open(os.path.join(visitor.WORK, "scenes.json")))[sid]; lat0, lng0 = cfg["lat"], cfg["lng"]; HALF = (13.5, 15.4)
ds = rasterio.open(os.path.join(visitor.WORK, "dem/cop30_S29-S30_W072_sites.tif")); Z = ds.read(1).astype(float); inv = ~ds.transform
# An island the data put twice as high as it is (89 m at the top, 58 m a few steps from the shore: seen from Ña María it stood up as a
# wall over the sea). Its outline against the sea's horizon in the drone's photos (DJI_0363, 0366) says 42 m, falling off gently
for lat_, lng_, top_ in ((-29.2609, -71.4802, 42.),):
    c_, r_ = inv * (lng_, lat_); lab_, _ = label(Z > .01, structure=np.ones((3, 3))); m_ = lab_ == lab_[int(r_), int(c_)]
    assert m_.sum() < 5000; Z[m_] = top_ * (Z[m_] / Z[m_].max()) ** 2
ZF = spline_filter(Z, 3)
def dem(e, n, smooth=False):
    col, row = inv * (lng0 + e / (111320 * math.cos(math.radians(lat0))), lat0 + n / 110852.)
    return map_coordinates(ZF if smooth else Z, [row - .5, col - .5], order=3 if smooth else 1, mode="nearest", prefilter=False)
drop = lambda d2: d2 / (2 * 6371000 * 1.15)
# How high the centre stands over the sea, where that was measured at the water's edge. It decides where the points lie in a few of
# the elevation data's cells only: in a valley's mouth narrower than those they tell nothing (10 m at Aguada Panucillo, where the
# water's edge says 3.2 and the hills' skyline 3.3). Elsewhere the points do: the elevation data stand 1 to 2 m over the sea they give
over_sea = scene_level.sea_of(sid); over_sea = None if over_sea is None else -over_sea; FEW = 25
f = os.path.join(out, "level.npz"); lean = np.radians(np.load(f)["lean"]) if os.path.exists(f) else np.zeros(2)
# the model's own ground, in 10 m cells: what it has close to the middle is sure
g = np.load(os.path.join(visitor.WORK, f"actual/{sid}_actual.npz")); G = g["ground"].astype(float); G = visitor.level_ground(sid, G) if "level" in np.load(os.path.join(out, "cameras.npz"), allow_pickle=True).files else G
h = int(g["half"]); k = np.arange(2 * h) - h + .5; e, n = np.meshgrid(k, k); ok = np.isfinite(G) & (np.hypot(e, n) < 25) & ~(g["water"] > .5); key = ((e + 200) // 10 * 100 + (n + 200) // 10).astype(int)
own = np.array([[e[m].mean(), n[m].mean(), np.percentile(G[m], 35)] for u in np.unique(key[ok]) if (m := ok & (key == u)).sum() >= 30]); own = own[dem(own[:, 0] + HALF[0], own[:, 1] + HALF[1]) > 1.5]
if a.first:
    d = dem(own[:, 0] + HALF[0], own[:, 1] + HALF[1]) - own[:, 2]; q = np.array([*HALF, np.median(d) if over_sea is None else over_sea]); print(f"{sid}: to start with, the centre {q[2]:.1f} m over the sea ({len(own)} cells of the model's own ground, {np.percentile(d, [16, 84]).round(1)})")
else:
    p = np.load(os.path.join(out, "points.npz")); x = p["xyz"].astype(float)[surround_skyline.sure(p)]; r = np.hypot(x[:, 0], x[:, 1])
    k = (r > 40) & (r < 900); x, r = x[k], r[k]
    key = (np.degrees(np.arctan2(x[:, 0], x[:, 1])) % 360 // 2).astype(int) * 1000 + (np.log(r) / .06).astype(int); o = np.argsort(key)
    u, s = np.unique(key[o], return_index=True); cells = [i for i in np.split(o, s[1:]) if len(i) >= 30]
    P = np.array([np.r_[np.median(x[i, :2], axis=0), np.percentile(x[i, 2], 35)] for i in cells]).reshape(-1, 3); P = P[dem(P[:, 0] + HALF[0], P[:, 1] + HALF[1]) > 3]                    # land only
    far = len(P); P = np.concatenate([P, own]); rr = np.hypot(P[:, 0], P[:, 1]); hold = math.sqrt(max(len(P), 40) / 20) / 4          # (the elevation data's errors reach over many cells: twenty of them count as one, against 4 m)
    res = lambda q: (P[:, 2] - P[:, :2] @ lean + q[2] - dem(P[:, 0] + q[0], P[:, 1] + q[1]) + drop(rr ** 2)) / (0.4 + 0.003 * rr)
    cells_ = len(np.unique((P[:, 0] // 28).astype(int) * 1000 + (P[:, 1] // 31).astype(int)))
    q = least_squares(lambda q: np.r_[res(q), hold * (q[0] - HALF[0]), hold * (q[1] - HALF[1])], [*HALF, np.median(dem(P[:, 0] + HALF[0], P[:, 1] + HALF[1]) - P[:, 2])], loss="soft_l1").x
    if cells_ < FEW and over_sea is not None: q = np.array([*HALF, over_sea])          # (nor do so few say how far it lies off: fitted, it met them 30 m away)
    e = res(q) * (0.4 + 0.003 * rr)
    print(f"{sid}: {far} cells of the photos' points (in {cells_} of the elevation data's), {len(own)} of the model's ground; the elevation data lies {q[0]:.1f} m east, {q[1]:.1f} m north; the centre is {q[2]:.2f} m over the sea{'' if over_sea is None else f' ({over_sea:.2f} at the water)'}; leaning {np.degrees(np.hypot(*lean)):.2f} degrees; left over, median {np.median(e):.2f}, 16-84% {np.percentile(e, [16, 84]).round(2)} m")
def patch(half, step):
    g = np.arange(-half, half + step / 2, step); e, n = np.meshgrid(g, g[::-1]); h = dem(e + q[0], n + q[1], True)
    return (h - q[2] - drop(e ** 2 + n ** 2)).astype(np.float32)
np.savez(os.path.join(out, "dem_patch.npz"), z=patch(5000, 10), half=5000, step=10, far_z=patch(60000, 60), far_half=60000, far_step=60, sea=-q[2], shift=q, lean=lean)

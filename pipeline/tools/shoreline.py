"""Where the sea meets the land in a scene, from the site's own drone photos, for the viewer's drawn sea.

The sea is flat, so everything is worked out on its plane, in 0.5 m cells (--cell) out to --half metres from the site.

1. Sea level. The reconstruction's points (seen in 4 photos or more) stop at the water: the sea's height is where
   their heights' lower tail ends (the 0.3rd percentile, 0.3 m lower for the swash), in the scene's own metres.
2. What water looks like here, learned from the scene itself, per photo pixel (colour and local texture, as a table):
   land examples are the pixels at the photos' own observations of points well above the sea; water examples are
   pixels whose ray reaches the sea plane, unblocked by the land's heights, far from every point and where the
   elevation model is at sea level. No fixed colours: each scene's water, foam, rock and sand train their own table.
3. Every cell is looked up in every photo that sees it (at the land's height where points give one, else on the
   sea plane; not through land in the way; steeper views count more), and the photos vote. White water that comes
   and goes between photos counts as foam, and as sea.
4. Geometry decides where it exists: cells with points over half a metre above the sea are land whatever their
   colour, and so are cells where the trained model has a dense sheet of small opaque splats above the sea.
   The votes are smoothed, specks dropped, and the sea is what is left connected in bodies of 30 m2 or more.

Writes into <out dir>:
  <id>_shore.png   R: distance from the shoreline (128 + 4/m: sea above 128, land below), G: how often the photos
                   saw white water there, B: whether the photos saw the cell (soft-edged), A: unused (255)
  <id>_sea_colour.png  the water's own colour as the photos saw it looking down, blurred (land filled from the sea beside)
  <id>_sea_photo.png  the photos' own water laid on the plane, --photo-cell metres a pixel out to --photo-half;
                   alpha: how well they saw it
  <id>_shore.json  sea level (metres above the scene's centre, east-north-up), cell, half, the far coast's reach, and
                   the sea's colour offshore looking down (deep) and seen from low down (grazing), sRGB
  <id>_shore_check.jpg  the photos laid on the plane, the decided shoreline in red, the inferred sea's edge in orange; <id>_shore_photos.jpg: it drawn on six photos

Usage: uvp tools/shoreline.py <scene id> <out dir> [--half 256] [--cell 0.5]
"""
import argparse
import json
import math
import os

import numpy as np
import pycolmap
import rasterio
import rasterio.transform
from PIL import Image, ImageDraw
from scipy.ndimage import (binary_closing, binary_dilation, binary_fill_holes, binary_opening, distance_transform_edt,
                           gaussian_filter, label, map_coordinates, maximum_filter, uniform_filter)
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("scene_id"); ap.add_argument("out")
ap.add_argument("--half", type=float, default=256.0); ap.add_argument("--cell", type=float, default=0.5)
ap.add_argument("--photo-half", type=float, default=192.0, help="metres: the photos' own water is laid out this far (0: none)")
ap.add_argument("--photo-cell", type=float, default=0.1875)
ap.add_argument("--sea-level", type=float, help="metres above the scene's centre, instead of the points' lower tail")
ap.add_argument("--dem", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dem/cop30_S29-S30_W072_sites.tif"))
ap.add_argument("--from-dem", action="store_true", help="for a site whose photos show no water: the sea is the elevation model's, up to the "
                "trained model's own ground, in a plain sea's colour; give --sea-level where the lowest point is not the shore")
ap.add_argument("--water", help="with --from-dem: 'E,N E,N ...', a stretch of sea the 30 m elevation model takes for land, drawn by hand off the drone's overhead picture")
ap.add_argument("--max-rim", type=float, default=2.5, help="metres: the trust test's limit for the land's height at the water (a cliffed shore stands higher)")
a = ap.parse_args()
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
cfg = json.load(open(os.path.join(WORK, "scenes.json")))[a.scene_id]
os.makedirs(a.out, exist_ok=True)
model = os.path.join(WORK, cfg["source"], "dataset")
rec = pycolmap.Reconstruction(os.path.join(model, "sparse", "0"))
centre = np.array(cfg["center"])
ids = [i for i, p in rec.points3D.items() if p.track.length() >= 4]
pts = np.array([rec.points3D[i].xyz for i in ids]) - centre
stable = set(ids)

# 1. sea level
z0 = a.sea_level if a.sea_level is not None else float(np.percentile(pts[:, 2], 0.3)) - 0.3
with rasterio.open(a.dem) as ds0:
    site_alt = float(next(ds0.sample([(cfg["lng"], cfg["lat"])]))[0])
print(f"{a.scene_id}: sea level {z0:.2f} m (the site's centre is {-z0:.1f} m above it; the elevation model has the site at {site_alt:.0f} m); {len(pts)} points, {len(rec.images)} photos")

H, C = a.half, a.cell; n = int(round(2 * H / C))
def cells(x, y):
    return np.clip(((y + H) / C).astype(int), 0, n - 1), np.clip(((x + H) / C).astype(int), 0, n - 1)
# the land's height where points give one: the highest point of each cell, spread 1 m, for what blocks a view; and
# a smoother one (median of the cell and its neighbours) to look land cells up at their own height
inside = (np.abs(pts[:, 0]) < H) & (np.abs(pts[:, 1]) < H)
pi, pj = cells(pts[inside, 0], pts[inside, 1])
top = np.full((n, n), -1e9); np.maximum.at(top, (pi, pj), pts[inside, 2])
has = top > -1e8
block = maximum_filter(top, 3)   # -1e9 where no point within a cell
num = uniform_filter(np.where(has, top, 0.0), 5); den = uniform_filter(has.astype(float), 5)
land_h = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)   # mean of the cells with points within 1 m
# The trained model's own surface is land too (step 4): real ground is a dense sheet of small opaque splats, which the sea
# never trains into (three or more under 0.4 m across in a cell, over 0.4 m above the sea: 0.0% of open-sea cells
# and two thirds of the land's at Pirca Caleta Ardiles 1). It caught a blue-grey gravel beach the photos voted water.
kf = 0.8 / cfg["diameter"]
sb = np.fromfile(os.path.join(WORK, cfg["build"]["splat"]), dtype=np.uint8).reshape(-1, 32)
hd = math.radians(cfg["heading"])
Rv = np.array([[math.cos(hd), 0, math.sin(hd)], [0, 1, 0], [-math.sin(hd), 0, math.cos(hd)]]) @ \
    np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
senu = (sb[:, :12].copy().view(np.float32).reshape(-1, 3) / kf) @ Rv
ssize = 4 * (sb[:, 12:24].copy().view(np.float32).reshape(-1, 3) / kf).max(1)
fine = (ssize < 0.4) & (sb[:, 27] > 128) & (np.abs(senu[:, 0]) < H) & (np.abs(senu[:, 1]) < H) & (senu[:, 2] > z0 + 0.4)
si, sj = cells(senu[fine, 0], senu[fine, 1])
dense = np.bincount(si * n + sj, minlength=n * n).reshape(n, n) >= 3
# Coarser, for the land away from the site, where the model's splats are bigger and fewer: six or more opaque splats
# under 1.5 m across in a 2 m cell, a metre or more above the sea. The sea trains into nothing like it (0.1% of
# open-sea cells at Pirca Caleta Ardiles 1); it keeps the vote from calling a roof, a road or a tarp inland water.
rough = (ssize < 1.5) & (sb[:, 27] > 100) & (np.abs(senu[:, 0]) < H) & (np.abs(senu[:, 1]) < H) & (senu[:, 2] > z0 + 1.0)
q4 = int(round(2.0 / C)); n4 = n // q4
ri, rj = cells(senu[rough, 0], senu[rough, 1])
model_land = np.bincount((ri // q4) * n4 + rj // q4, minlength=n4 * n4).reshape(n4, n4) >= 6
model_land = np.kron(model_land, np.ones((q4, q4), bool))[:n, :n]
if model_land.shape != (n, n): model_land = np.pad(model_land, ((0, n - model_land.shape[0]), (0, n - model_land.shape[1])))
# (within such a cell, only where its splats are: the blocks alone would push the shoreline up to 2 m off the rocks)
model_land &= binary_dilation(np.bincount(ri * n + rj, minlength=n * n).reshape(n, n) > 0, iterations=1)
model_land |= dense
print(f"  land by the model's surface: {dense.sum() * C * C:.0f} m2 (dense), {model_land.sum() * C * C:.0f} m2 (any)")
# ... and it hides what is behind it, like the points' tops
stop = np.full((n, n), -1e9); np.maximum.at(stop, (si, sj), senu[fine, 2])
block = np.maximum(block, maximum_filter(np.where(dense, stop, -1e9), 3))
# the elevation model on the grid, for the water examples and the far coast
with rasterio.open(a.dem) as ds:
    lat0, lng0 = cfg["lat"], cfg["lng"]; m_lat = 110_850.0; m_lng = 111_320.0 * math.cos(math.radians(lat0))
    dem = ds.read(1).astype(np.float32); dem_t = ds.transform
def dem_at(x, y):
    cols, rows = ~dem_t * (lng0 + x / m_lng, lat0 + y / m_lat)
    return map_coordinates(dem, [np.asarray(rows) - 0.5, np.asarray(cols) - 0.5], order=1, mode="nearest")
gx = (np.arange(n) + 0.5) * C - H
GX, GY = np.meshgrid(gx, gx)
dem_grid = dem_at(GX.ravel(), GY.ravel()).reshape(n, n)
far_from_points = distance_transform_edt(~has) * C

# the photos, at half size, with each pixel's features: brightness, blue minus red, green minus the others, texture
S = 2
photos = {}
def photo(im):
    if im.name not in photos:
        img = Image.open(os.path.join(model, "images", im.name)).convert("RGB")
        img = img.resize((img.width // S, img.height // S), Image.BILINEAR)
        px = np.asarray(img).astype(np.float32)
        lum = px.mean(-1)
        tex = np.sqrt(np.maximum(uniform_filter(lum * lum, 7) - uniform_filter(lum, 7) ** 2, 0))
        f = np.stack([np.clip(lum / 255 * 12, 0, 11.99), np.clip((px[..., 2] - px[..., 0] + 96) / 192 * 16, 0, 15.99),
                      np.clip((px[..., 1] - (px[..., 0] + px[..., 2]) / 2 + 48) / 96 * 12, 0, 11.99),
                      np.clip(np.log2(1 + tex), 0, 4.99)], -1).astype(np.uint8)
        photos[im.name] = (px.astype(np.uint8), f[..., 0].astype(np.int32) * 960 + f[..., 1] * 60 + f[..., 2] * 5 + f[..., 3],
                           (lum > 185) & (np.ptp(px, -1) < 40), (lum > 170) & (np.ptp(px, -1) < 38))
    return photos[im.name]
BINS = 12 * 16 * 12 * 5

def pose(im):
    cam = rec.cameras[im.camera_id]
    Rt = im.cam_from_world().matrix() if callable(im.cam_from_world) else im.cam_from_world.matrix()
    fx, fy, cx, cy = cam.params[:4]
    return Rt[:, :3], Rt[:, 3] + Rt[:, :3] @ centre, (fx / S, fy / S, cx / S, cy / S), cam.width // S, cam.height // S

def unblocked(eye, x, y, z, steps=24):
    """Whether the line from the eye to each point clears the land's heights (points' tops), sampled along it up to
    4 m short of the point (rough ground hides itself from a low camera otherwise)."""
    ok = np.ones(len(x), bool)
    reach = np.sqrt((x - eye[0]) ** 2 + (y - eye[1]) ** 2 + (z - eye[2]) ** 2)
    last = np.clip(1 - 4.0 / np.maximum(reach, 1e-6), 0.0, 0.97)
    for f in np.linspace(0.06, 1.0, steps):
        s = f * last
        sx, sy, sz = eye[0] + (x - eye[0]) * s, eye[1] + (y - eye[1]) * s, eye[2] + (z - eye[2]) * s
        inside = (np.abs(sx) < H) & (np.abs(sy) < H)
        i, j = cells(sx, sy)
        ok &= ~(inside & (block[i, j] > sz + 1.0))
    return ok

# 2. the table: land examples at the points' observations, water examples on the open sea plane
land_hist = np.zeros(BINS); water_hist = np.zeros(BINS)
images = [] if a.from_dem else [im for im in rec.images.values() if im.has_pose]
for im in images:
    R, t, (fx, fy, cx, cy), w, h = pose(im)
    px, feat, white, pale = photo(im)
    eye = -R.T @ t
    obs = [(p.xy, rec.points3D[p.point3D_id].xyz[2] - centre[2]) for p in im.points2D if p.has_point3D() and p.point3D_id in stable]
    if obs:
        xy = np.array([o[0] for o in obs]) / S; zz = np.array([o[1] for o in obs])
        xy = xy[zz > z0 + 1.5].astype(int)
        for dx in (-2, 0, 2):
            for dy in (-2, 0, 2):
                u = np.clip(xy[:, 0] + dx, 0, w - 1); v = np.clip(xy[:, 1] + dy, 0, h - 1)
                np.add.at(land_hist, feat[v, u], 1)
    # every 4th pixel's ray down to the sea plane
    u, v = np.meshgrid(np.arange(2, w, 4), np.arange(2, h, 4))
    d = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], -1).reshape(-1, 3) @ R   # world directions
    down = d[:, 2] < -0.05 * np.linalg.norm(d, axis=1)
    s = (z0 - eye[2]) / np.where(down, d[:, 2], -1.0)
    x, y = eye[0] + d[:, 0] * s, eye[1] + d[:, 1] * s
    ok = down & (np.abs(x) < H) & (np.abs(y) < H)
    i, j = cells(x, y)
    ok &= (far_from_points[i, j] > 10) & (dem_grid[i, j] < 1.0)
    ok[ok] = unblocked(eye, x[ok], y[ok], np.full(int(ok.sum()), z0))
    np.add.at(water_hist, feat[v.ravel()[ok], u.ravel()[ok]], 1)
print(f"  examples: {int(land_hist.sum())} land pixels, {int(water_hist.sum())} water pixels")
if water_hist.sum() < 2000 and not a.from_dem:
    raise SystemExit("  no open sea seen from this site's photos: nothing to do (the far coast comes from the elevation model)")
# smoothed over neighbouring bins, as log odds of water (equal priors)
def smooth(hist):
    return gaussian_filter(hist.reshape(12, 16, 12, 5), (0.7, 0.7, 0.7, 0.5), mode="nearest").ravel()
lw = smooth(water_hist) / max(water_hist.sum(), 1); ll = smooth(land_hist) / max(land_hist.sum(), 1)
odds = np.clip(np.log((lw + 1e-7) / (ll + 1e-7)), -4, 4).astype(np.float32)

# 3. the vote
votes = np.zeros((n, n)); weight = np.zeros((n, n)); seen = np.zeros((n, n)); whites = np.zeros((n, n))
best = np.zeros((n, n)); ortho = np.zeros((n, n, 3), np.uint8)
colour = np.zeros((n, n, 3)); colour_w = np.zeros((n, n))
low_colour = np.zeros((n, n, 3)); low_w = np.zeros((n, n))
cz = np.where(np.isfinite(land_h) & (land_h > z0), land_h, z0).ravel()
cxy = np.c_[GX.ravel(), GY.ravel(), cz]
for im in images:
    R, t, (fx, fy, cx, cy), w, h = pose(im)
    px, feat, white, pale = photo(im)
    eye = -R.T @ t
    pc = cxy @ R.T + t
    front = pc[:, 2] > 1.0
    u = np.where(front, pc[:, 0] / np.maximum(pc[:, 2], 1e-6) * fx + cx, -1)
    v = np.where(front, pc[:, 1] / np.maximum(pc[:, 2], 1e-6) * fy + cy, -1)
    rel = cxy - eye
    dist = np.linalg.norm(rel, axis=1)
    steep = -rel[:, 2] / np.maximum(dist, 1e-6)   # sine of the angle down to the cell
    ok = front & (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1) & (steep > 0.07) & (dist < 400)
    k = np.flatnonzero(ok)
    k = k[unblocked(eye, cxy[k, 0], cxy[k, 1], cxy[k, 2])]
    ui, vi = u[k].astype(int), v[k].astype(int)
    wt = steep[k] / (1 + (dist[k] * C / fx) * 0)   # steeper views place the cell better
    np.add.at(votes.ravel(), k, wt * odds[feat[vi, ui]]); np.add.at(weight.ravel(), k, wt)
    np.add.at(seen.ravel(), k, 1); np.add.at(whites.ravel(), k, white[vi, ui])
    # the sharpest look at each cell (most pixels a metre, seen steeply) for the check picture; the mean of the
    # steep looks for the water's colour
    sharp = steep[k] * fx / dist[k]
    better = sharp > best.ravel()[k]
    best.ravel()[k[better]] = sharp[better]; ortho.reshape(-1, 3)[k[better]] = px[vi[better], ui[better]]
    # (without the foam and the glare: the water between, so the drawn foam can lie over it)
    clear = ~pale[vi, ui] & (odds[feat[vi, ui]] > 0.5)   # and only what looks like water: not a rock's dark side
    cw = np.maximum(steep[k] - 0.05, 0) ** 2 * clear   # (steep looks count most: less of the sky's reflection in them)
    np.add.at(colour.reshape(-1, 3), k, px[vi, ui] * cw[:, None]); np.add.at(colour_w.ravel(), k, cw)
    # and as seen from low down (under about 9 degrees): the sea's colour toward the horizon, sky's reflection and all
    gw = ((steep[k] < 0.16) & clear).astype(float)
    np.add.at(low_colour.reshape(-1, 3), k, px[vi, ui] * gw[:, None]); np.add.at(low_w.ravel(), k, gw)
score = np.where(weight > 0, votes / np.maximum(weight, 1e-9), 0.0)
foam = np.where(seen >= 3, whites / np.maximum(seen, 1), 0.0)

# 4. points decide where they are; the rest by the smoothed vote
solid = has & (top > z0 + 0.5)
solid |= dense
solid_near = binary_dilation(solid, iterations=1)
enough = seen >= 3
smoothed = gaussian_filter(np.where(solid_near, -3.0, score), 1.0)
# and the elevation model says roughly where the sea is: its 30 m cells can't place a shoreline, but true water lay
# within 47 m of its sea at every scene checked (99% within 28 m), and a village's grey roofs and roads voted water
# at Las Pircas lay 30 to 139 m inland of it. Nothing over 60 m inland of the model's sea is sea.
by_dem_sea = distance_transform_edt(dem_grid >= 1.0) * C < 60
water = enough & (smoothed > 0) & ~solid_near & ~model_land & by_dem_sea
water = binary_opening(water, np.ones((2, 2), bool))
if a.from_dem: enough = np.ones((n, n), bool); water = dem_grid < 1.0
if a.from_dem: water &= ~solid_near & ~model_land
if a.from_dem and a.water:   # (drawn by hand, it wins over the model's surface: waves train into sheets of splats too)
    from matplotlib.path import Path
    hand = Path([tuple(float(v) for v in q.split(",")) for q in a.water.split()]).contains_points(np.c_[GX.ravel(), GY.ravel()]).reshape(n, n)
    water |= hand; model_land &= ~hand; solid &= ~hand
# the sea is what connects to open water (the water examples' cells); a pool beside it counts from 30 m2 when
# within 15 m of it. Sea-coloured gravel or a tarp inland is neither.
open_sea = enough & (far_from_points > 10) & (dem_grid < 1.0) & water
lab, cnt = label(water)
if cnt:
    area = np.bincount(lab.ravel(), minlength=cnt + 1) * C * C
    main = np.bincount(lab.ravel(), weights=open_sea.ravel(), minlength=cnt + 1) * C * C >= 100; main[0] = False
    sea = main[lab]
    near_sea = np.bincount(lab.ravel(), weights=binary_dilation(sea, iterations=int(15 / C)).ravel(), minlength=cnt + 1) > 0
    keep = main | ((area >= 30) & near_sea); keep[0] = False
    water = keep[lab]
# holes in the sea with no points on them (a foam patch voted land) are sea; islets and rocks with points stay
lab, cnt = label(~water)
if cnt:
    area = np.bincount(lab.ravel(), minlength=cnt + 1) * C * C
    pointed = np.bincount(lab.ravel(), weights=solid.ravel(), minlength=cnt + 1) > 0
    speck = (area < 6) & ~pointed; speck[0] = False
    water |= speck[lab]
# Is this a shoreline at all? At a real one the land comes down to the sea's level: of the land cells with a
# height (points or the model) within 2 m of the water found, the lowest fifth must lie within 2.5 m of the sea
# level, and there must be 500 m2 of water. Otherwise the sea is out of the photos' reach (or the sea level, read
# off the lowest points, isn't the sea's) and whatever was found is not trusted.
rough_top = np.full((n, n), -1e9); np.maximum.at(rough_top, (ri, rj), senu[rough, 2])
height = np.maximum(np.maximum(top, np.where(dense, stop, -1e9)), np.where(model_land, rough_top, -1e9))
rim = binary_dilation(water, iterations=int(2.0 / C)) & (height > -1e8)
low_rim = float(np.percentile(height[rim] - z0, 20)) if rim.sum() >= 200 else float("nan")
print(f"  the land's height at the water's edge: lowest fifth {low_rim:.1f} m above the sea level ({int(rim.sum())} cells); water {water.sum() * C * C:.0f} m2")
# ... and most of the water found must lie in the elevation model's own sea: at Las Pircas, where the sea is 140 m
# off, what passed the other tests was the village's roads and roofs, a third of it in that sea; real seas had 90%.
in_dem_sea = float((water & (dem_grid < 1.0)).sum()) / max(int(water.sum()), 1)
print(f"  {in_dem_sea * 100:.0f}% of that water is sea in the elevation model")
if a.from_dem: low_rim, in_dem_sea = 0.0, 1.0
if not (low_rim < a.max_rim) or (water.sum() * C * C < 500 and not a.from_dem) or in_dem_sea < 0.6:
    for end in ("shore.png", "coast.png", "sea_colour.png", "sea_photo.png", "shore.json", "shore.npz"):
        if os.path.exists(os.path.join(a.out, f"{a.scene_id}_{end}")): os.remove(os.path.join(a.out, f"{a.scene_id}_{end}"))
    raise SystemExit("  no shoreline within the photos' reach that can be trusted: nothing written")
water_sure = water.copy()   # the sea the photos decided; what follows adds the sea that is only inferred, for drawing
# Beside the sea, land is where the model has a surface. A cell the photos voted land with no surface within 1.5 m
# is a rock's picture thrown onto the water behind it (the photos look from low down), or a wet shelf the model
# doesn't have: the viewer would show a hole there. Joined to the sea within 30 m of it, such cells are sea.
bare = ~water & ~binary_dilation(solid, iterations=int(1.5 / C)) & ~model_land & by_dem_sea & binary_dilation(water, iterations=int(30 / C))
lab, cnt = label(water | bare)
if cnt:
    touches = np.bincount(lab.ravel(), weights=water.ravel(), minlength=cnt + 1) > 0; touches[0] = False
    halo = bare & touches[lab]
    print(f"  {halo.sum() * C * C:.0f} m2 voted land without a surface, beside the sea: counted as sea")
    water |= halo
known = enough & (binary_dilation(water, iterations=int(20 / C)) | binary_dilation(solid, iterations=int(20 / C)))
known |= solid
# Water the cameras couldn't see (behind a rock, under a cliff) is still water: cells no photo decided take the side
# of the nearest decided cell within 40 m, unless the geometry has land there. Left undecided they'd fall to the
# elevation model's 30 m coast, which calls the whole shore strip land, and the viewer showed holes behind the rocks.
gap_d, (gi_, gj_) = distance_transform_edt(~known, return_indices=True)
fill = ~known & (gap_d * C < 40) & water[gi_, gj_] & ~binary_dilation(solid, iterations=1) & ~model_land & by_dem_sea
water |= fill; known |= ~known & (gap_d * C < 40)
print(f"  {fill.sum() * C * C:.0f} m2 of unseen water filled in beside the sea")
print(f"  sea: {water.sum() * C * C:.0f} m2 within {H:.0f} m; cells seen by 3 photos or more: {enough.mean() * 100:.0f}%")

# signed distance from the shoreline, metres: sea positive
sd = np.where(water, distance_transform_edt(water), -distance_transform_edt(~water)) * C
shore = np.zeros((n, n, 4), np.uint8)
shore[..., 0] = np.clip(128 + 4 * sd, 0, 255)
shore[..., 1] = np.clip(gaussian_filter(np.where(water, foam, 0.0), 1.5) * 255 * 1.5, 0, 255)
shore[..., 2] = np.clip(gaussian_filter(known.astype(float), 2.0) * 255, 0, 255)
shore[..., 3] = 255
Image.fromarray(shore[::-1]).save(os.path.join(a.out, f"{a.scene_id}_shore.png"))
# the water's colour: the steep looks' mean over the sea, without the foam, blurred 3 m; land filled from the sea beside
col = colour / np.maximum(colour_w, 1e-9)[..., None]
valid = water & (colour_w > 0.05)
deep = grazing = None
blurred = np.broadcast_to(np.array([55.0, 100.0, 135.0]), (n, n, 3))   # (the first scenes' open sea, when no photo looked down at this one's)
if valid.sum() > 100:
    wsum = gaussian_filter(valid.astype(float), 3 / C)
    blurred = np.stack([gaussian_filter(np.where(valid, col[..., c], 0.0), 3 / C) for c in range(3)], -1) / np.maximum(wsum, 1e-6)[..., None]
    # Where no photo gave the water's colour: the nearest that did, easing over 5 to 25 m into the open sea's own
    # (the nearest alone made wedges of different blues fanning out from the last cells seen, a dark triangle on the sea)
    far_d, (ni, nj) = distance_transform_edt(wsum < 0.05, return_indices=True)
    have = wsum >= 0.05
    open_colour = np.median(blurred[have & (sd > 25)] if (have & (sd > 25)).sum() > 200 else blurred[have], axis=0)
    ease = np.clip((far_d * C - 5) / 20, 0, 1)[..., None]
    blurred = blurred[ni, nj] * (1 - ease) + open_colour * ease
    Image.fromarray(np.clip(blurred[::-1], 0, 255).astype(np.uint8)).resize((n // 2, n // 2), Image.BILINEAR).save(
        os.path.join(a.out, f"{a.scene_id}_sea_colour.png"))
    off = valid & (sd > 25)
    deep = np.median(blurred[off if off.sum() > 200 else valid], axis=0)
    lowm = water & (low_w >= 2) & (sd > 15)
    if lowm.sum() > 200: grazing = np.median((low_colour / np.maximum(low_w, 1e-9)[..., None])[lowm], axis=0)
    print("  water colour looking down, offshore:", deep.round(0), " seen from low down:", None if grazing is None else grazing.round(0))

if valid.sum() <= 100:
    Image.fromarray(np.clip(blurred[::-1], 0, 255).astype(np.uint8)).resize((n // 2, n // 2), Image.BILINEAR).save(os.path.join(a.out, f"{a.scene_id}_sea_colour.png"))
    deep, grazing = [55.0, 100.0, 135.0], [76.0, 127.0, 163.0]   # (Las Locitas' and Caleta Ardiles' open sea)
# the far coast, beyond the photos: the elevation model's sea (under 1 m) on a 16 m grid out to 4 km
FAR, FC = 4096.0, 16.0; fn = int(2 * FAR / FC)
fx_ = (np.arange(fn) + 0.5) * FC - FAR
FX, FY = np.meshgrid(fx_, fx_)
far_sea = dem_at(FX.ravel(), FY.ravel()).reshape(fn, fn) < 1.0
fsd = np.where(far_sea, distance_transform_edt(far_sea), -distance_transform_edt(~far_sea)) * FC
Image.fromarray(np.clip(128 + fsd / 4, 0, 255).astype(np.uint8)[::-1]).save(os.path.join(a.out, f"{a.scene_id}_coast.png"))
json.dump({"seaLevel": round(z0, 3), "half": H, "cell": C, "far": FAR, "farCell": FC, "heading": cfg["heading"],
           "photoHalf": a.photo_half,
           "deep": None if deep is None else [round(float(v)) for v in deep],
           "grazing": None if grazing is None else [round(float(v)) for v in grazing],
           "note": "east-north-up metres from the scene's centre; images have north up"},
          open(os.path.join(a.out, f"{a.scene_id}_shore.json"), "w"), indent=1)
np.savez_compressed(os.path.join(a.out, f"{a.scene_id}_shore.npz"), water=water_sure, drawn=water, score=score.astype(np.float32),
                    seen=seen.astype(np.uint16), foam=foam.astype(np.float32), solid=solid, known=known, z0=z0, half=H, cell=C)

# The photos' own water laid on the sea plane, for the viewer to draw near the site instead of a made-up sea: real
# surf, frozen as photographed. Each cell takes the photo that sees it best (most pixels a metre, seen steeply, not
# through land), chosen in whole regions (the photos' scores blurred 3 m) so that one photo's instant fills each
# stretch of water, blended where two meet. Alpha: how good the look is (0 under 1 pixel a metre, where the drawn
# sea takes over), and 0 on land past 30 m from the shoreline (the viewer draws the surface that far in under the land,
# so a gap in the model's shore shows the photos' own rock, gravel or sand there, not open water or the background).
PH, PC = a.photo_half, a.photo_cell
if a.from_dem:   # no photos' water: none of it shows
    Image.new("RGBA", (64, 64), (55, 100, 135, 0)).save(os.path.join(a.out, f"{a.scene_id}_sea_photo.png")); PH = 0
if PH > 0:
    m0 = int(round((H - PH) / C)); cn = n - 2 * m0   # the coarse grid's part
    region = np.zeros((n, n), bool); region[m0:n - m0, m0:n - m0] = True
    region &= sd > -31
    rk = np.flatnonzero(region.ravel())
    stack = np.zeros((len(images), cn, cn), np.float32)
    for q, im in enumerate(images):
        R, t, (fx, fy, cx, cy), w, h = pose(im)
        eye = -R.T @ t
        pc = cxy[rk] @ R.T + t
        rel = cxy[rk] - eye; dist = np.linalg.norm(rel, axis=1); steep = -rel[:, 2] / np.maximum(dist, 1e-6)
        ok = (pc[:, 2] > 1.0) & (steep > 0.12) & (dist < 250)
        u = pc[:, 0] / np.maximum(pc[:, 2], 1e-6) * fx + cx; v = pc[:, 1] / np.maximum(pc[:, 2], 1e-6) * fy + cy
        ok &= (u >= 6) & (u < w - 6) & (v >= 6) & (v < h - 6)
        ok[ok] = unblocked(eye, cxy[rk[ok], 0], cxy[rk[ok], 1], cxy[rk[ok], 2])
        if not ok.any(): continue
        # full-size pixels a metre, foreshortened; nothing from looks flatter than about 9 degrees, full weight from 14:
        # water seen from far and low is a smear (Pozo Agua Dulce's surf, 100 m off from 10 m up, looked like wet paint)
        # (and less toward a photo's borders and past 80 m, none past 110: each far photo's patch of sea showed as a
        # dark or pale wedge with straight sides)
        border = np.clip(np.minimum(np.minimum(u[ok], w - u[ok]) / (0.18 * w), np.minimum(v[ok], h - v[ok]) / (0.18 * h)), 0, 1)
        sc_ = np.zeros(n * n, np.float32)
        sc_[rk[ok]] = steep[ok] * (S * fx) / dist[ok] * np.clip((steep[ok] - 0.15) / 0.1, 0, 1) * border * np.clip((110 - dist[ok]) / 30, 0, 1)
        stack[q] = gaussian_filter(sc_.reshape(n, n), 3 / C)[m0:n - m0, m0:n - m0]
    best_s = stack.max(0)
    stack = np.where(stack > 0.6 * best_s, (stack / np.maximum(best_s, 1e-6)) ** 12, 0.0)
    pn = int(round(2 * PH / PC))
    fy_, fx_ = np.meshgrid((np.arange(pn) + 0.5) * PC - PH, (np.arange(pn) + 0.5) * PC - PH, indexing="ij")   # north, east
    ci_ = (fy_ + PH) / C - 0.5; cj_ = (fx_ + PH) / C - 0.5   # in coarse cells of the region
    sd_f = map_coordinates(sd[m0:n - m0, m0:n - m0], [ci_, cj_], order=1, mode="nearest")
    # (land cells are looked up at the land's own height where points give one, so the ground under a gap in the
    # model is drawn where it is)
    hz_f = map_coordinates(uniform_filter(cz.reshape(n, n), 3)[m0:n - m0, m0:n - m0], [ci_, cj_], order=1, mode="nearest")
    hz_f = np.where(sd_f > 0, z0, hz_f)
    acc = np.zeros((pn, pn, 3), np.float32); acc_w = np.zeros((pn, pn), np.float32)
    used = 0
    for q, im in enumerate(images):
        if stack[q].max() < 0.02: continue
        wq = map_coordinates(stack[q], [ci_, cj_], order=1, mode="nearest")
        sel = (wq > 0.01) & (sd_f > -31)
        if not sel.any(): continue
        used += 1
        R, t, (fx, fy, cx, cy), w, h = pose(im)
        full = np.asarray(Image.open(os.path.join(model, "images", im.name)).convert("RGB")).astype(np.float32)
        X = np.c_[fx_[sel], fy_[sel], hz_f[sel]] @ R.T + t
        u = X[:, 0] / X[:, 2] * fx * S + cx * S; v = X[:, 1] / X[:, 2] * fy * S + cy * S
        inb = (X[:, 2] > 1) & (u >= 1) & (u < full.shape[1] - 2) & (v >= 1) & (v < full.shape[0] - 2)
        si_ = np.flatnonzero(sel.ravel())[inb]
        # On the sea only what looks like water in the photo is laid down: a rock's or a headland's picture thrown
        # flat onto the water behind it read as land printed on the sea (Pirca Caleta Ardiles 1)
        looks = odds[photo(im)[1][np.clip((v[inb] / S).astype(int), 0, h - 1), np.clip((u[inb] / S).astype(int), 0, w - 1)]]
        wgt = wq.ravel()[si_] * np.where(sd_f.ravel()[si_] > 0, looks > -1.0, 1.0)
        for c in range(3):
            acc.reshape(-1, 3)[si_, c] += wgt * map_coordinates(full[..., c], [v[inb], u[inb]], order=1)
        acc_w.ravel()[si_] += wgt
    look = map_coordinates(best_s, [ci_, cj_], order=1, mode="nearest")
    alpha = np.clip((look - 1.0) / 1.2, 0, 1) * np.clip((sd_f + 30.0) / 2.0, 0, 1) * (acc_w > 0.05)
    # ... and none at all on sea the photos themselves voted land (the sea inferred where the model has no surface):
    # the drawn sea goes there
    voted = map_coordinates(gaussian_filter(score, 2.0)[m0:n - m0, m0:n - m0], [ci_, cj_], order=1, mode="nearest")
    alpha *= np.where(sd_f > 0, np.clip((voted + 0.2) / 0.5, 0, 1), 1.0)
    edge_fade = np.clip((PH - np.maximum(np.abs(fx_), np.abs(fy_))) / 10.0, 0, 1)
    rgb = acc / np.maximum(acc_w, 1e-6)[..., None]
    # (where no photo looked, the blurred water colour, so the edge of the photos' water doesn't filter toward black)
    soft = np.stack([map_coordinates(blurred[m0:n - m0, m0:n - m0, c], [ci_, cj_], order=1, mode="nearest") for c in range(3)], -1)
    rgb = np.where((acc_w > 0.05)[..., None], rgb, soft)
    rgba = np.dstack([np.clip(rgb, 0, 255), 255 * alpha * edge_fade]).astype(np.uint8)
    Image.fromarray(rgba[::-1]).save(os.path.join(a.out, f"{a.scene_id}_sea_photo.png"))
    Image.fromarray(rgba[::-1][..., :3] * (rgba[::-1][..., 3:] > 128)).resize((1024, 1024), Image.BILINEAR).save(
        os.path.join(a.out, f"{a.scene_id}_sea_photo_check.jpg"), quality=88)
    print(f"  photo sea: {used} photos, {(alpha > 0.5).sum() * PC * PC:.0f} m2 seen well enough, within {PH:.0f} m")

# check pictures: the photos laid on the plane with the shoreline in red; the shoreline on six photos
edge = binary_dilation(water, iterations=1) & ~water
chk = ortho.copy(); chk[~enough] = (25, 25, 25)
chk[binary_dilation(water, iterations=1) & ~water] = (255, 160, 0)   # the drawn sea's edge where it is only inferred
edge = binary_dilation(water_sure, iterations=1) & ~water_sure
chk[edge] = (255, 30, 30)
Image.fromarray(chk[::-1]).save(os.path.join(a.out, f"{a.scene_id}_shore_check.jpg"), quality=90)
m = int(100 / C)   # and the middle 200 m at twice the size
Image.fromarray(chk[::-1][n // 2 - m:n // 2 + m, n // 2 - m:n // 2 + m]).resize((4 * m, 4 * m), Image.NEAREST).save(
    os.path.join(a.out, f"{a.scene_id}_shore_check_near.jpg"), quality=90)
ey, ex = np.nonzero(edge)
E = np.c_[gx[ex], gx[ey], np.full(len(ex), z0)]
counts = []
for im in images:
    R, t, (fx, fy, cx, cy), w, h = pose(im)
    pc = E @ R.T + t
    ok = pc[:, 2] > 1
    u = pc[ok, 0] / pc[ok, 2] * fx + cx; v = pc[ok, 1] / pc[ok, 2] * fy + cy
    counts.append((int(((u > 0) & (u < w) & (v > 0) & (v < h) & (pc[ok, 2] < 80)).sum()), im.name))
counts.sort(reverse=True)
chosen = [nm for _, nm in counts[::max(1, len(counts) // 12)][:6]]
sheet = Image.new("RGB", (3 * 960, 2 * 720))
for q, nm in enumerate(chosen):
    im = next(i for i in images if i.name == nm)
    R, t, (fx, fy, cx, cy), w, h = pose(im)
    eye = -R.T @ t
    pic = Image.fromarray(photo(im)[0]).copy(); dr = ImageDraw.Draw(pic)
    pc = E @ R.T + t
    ok = (pc[:, 2] > 1) & (pc[:, 2] < 150)
    ok[ok] = unblocked(eye, E[ok, 0], E[ok, 1], E[ok, 2] + 0.3)
    u = pc[ok, 0] / pc[ok, 2] * fx + cx; v = pc[ok, 1] / pc[ok, 2] * fy + cy
    for uu, vv in zip(u, v):
        if 0 <= uu < w and 0 <= vv < h: dr.rectangle([uu - 1, vv - 1, uu + 1, vv + 1], fill=(255, 30, 30))
    sheet.paste(pic.resize((960, 720)), ((q % 3) * 960, (q // 3) * 720))
sheet.save(os.path.join(a.out, f"{a.scene_id}_shore_photos.jpg"), quality=88)

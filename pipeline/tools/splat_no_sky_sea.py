"""A scene's whole splat without its sky and its sea, and nothing else trimmed: the shoreline, its rocks and all the
land stay, however far and however rough (the owner, 23 Nov 2026, for the viewer's "Solo splat" version, after
rejecting splat_only.py's trim to the well-seen ground).

Sky and sea are what the reconstruction has no points on: both move or have no texture. A splat is unsupported when
fewer than three model points (seen in 3 photos or more) lie within 2 m of it (1.5% of its distance from the site,
farther out). Elevation is as seen from 2 m
above the site's centre. From the scene's base splat (scenes.json build.splat) and its model (scenes.json source):

- Sky. Unsupported splats that are blue, teal or purple, or neutral white (at any elevation: the sea's far band,
  foam and glare go with them), or above 3 degrees and over 15 m across (haze sheets). Also blue splats over 3 m
  across without three points within 1 m, and clearly sea-blue ones over 1.2 m without three within 0.5 m. And
  unsupported dark splats over 2 m across that aren't warm brown: the sheets deep water trains into. Within splat_reach.py's grid also unsupported splats more than
  2.5 m over the ground, whatever their colour: the pale haze that trains in at the drone's height.
- Sea. A 1 m cell is water when no model point lies within about 2 m and the splats over it (below 3 degrees) are
  sea-coloured together: blue or teal, the neutral white of foam, or dark and bluish. Cells join into bodies across
  2 m gaps; a body counts as sea from --min-sea m2 with at least 30% clearly blue or white cells (smaller or greyer
  ones are a pit's shade, a grey-blue cactus, a tarp). Everything below 3 degrees over a sea cell goes, and every
  unsupported splat within 8 m of one on cells without points near (dark water, glare), and within 30 m those over
  2 m across (the dark sheets the model lays over the water). Rocks give points, so the shoreline and its rocks stay.

Writes <out.splat> and <out>.jpg (top view of the middle 600 m: what stays in colour, sea found in blue, sea-coloured
ground too high to be sea in orange; north up).

Usage: uvp tools/splat_no_sky_sea.py <scene id> <out.splat> [--grid reach/<id>_grid.npz] [--min-sea 150]
"""
import argparse
import json
import math
import os

import numpy as np
import pycolmap
import rasterio
import rasterio.transform
from PIL import Image
from scipy.ndimage import (binary_closing, binary_dilation, binary_fill_holes, binary_opening, distance_transform_edt, label,
                           uniform_filter)
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("scene_id"); ap.add_argument("out")
ap.add_argument("--grid", help="splat_reach.py --grid maps, for the ground height near the site")
ap.add_argument("--min-sea", type=float, default=150.0)
ap.add_argument("--half", type=int, default=600, help="metres: half side of the area searched for sea")
ap.add_argument("--dem", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dem/cop30_S29-S30_W072_sites.tif"))
ap.add_argument("--max-sea-height", type=float, default=5.0, help="metres above sea level in the elevation model")
ap.add_argument("--shore", help="shoreline.py's <id>_shore.npz: where it decided, its sea and land replace the rules' own")
ap.add_argument("--why", help="save to this .npz, per splat of the base file, the rule that dropped it (0 = kept) and its east, north, up")
a = ap.parse_args()
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
cfg = json.load(open(os.path.join(WORK, "scenes.json")))[a.scene_id]
k = 0.8 / cfg["diameter"]
b = np.fromfile(os.path.join(WORK, cfg["build"]["splat"]), dtype=np.uint8).reshape(-1, 32)
pos = b[:, :12].copy().view(np.float32).reshape(-1, 3) / k   # metres, viewer frame (y down)
h = math.radians(cfg["heading"])
Rv = np.array([[math.cos(h), 0, math.sin(h)], [0, 1, 0], [-math.sin(h), 0, math.cos(h)]]) @ \
    np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
enu = pos @ Rv   # east, north, up from the centre (as crop_center.py)
rec = pycolmap.Reconstruction(os.path.join(WORK, cfg["source"], "dataset", "sparse", "0"))
# points seen in three photos or more: waves and foam match between two neighbouring photos now and then
pts = np.array([p.xyz for p in rec.points3D.values() if p.track.length() >= 3]) - np.array(cfg["center"])
r = np.hypot(enu[:, 0], enu[:, 1]); el = np.degrees(np.arctan2(enu[:, 2] - 2.0, np.maximum(r, 1e-3)))
near3, _ = cKDTree(pts).query(enu, k=3, distance_upper_bound=60.0)
near = near3[:, 0]
unsupported = ~(near3[:, 2] < np.maximum(2.0, 0.015 * r))   # three points near, not one
rgb = b[:, 24:27].astype(np.float32)
blue = rgb[:, 2] - rgb[:, 0] > 12   # blue, teal and the purple of some sky sheets; plants and sand are warmer
white = (rgb.mean(1) > 165) & (rgb[:, 2] - rgb[:, 0] > -4) & (np.ptp(rgb, axis=1) < 30)
sc = 4 * np.sort(b[:, 12:24].copy().view(np.float32).reshape(-1, 3) / k, axis=1)   # drawn size, metres, ascending
why = np.zeros(len(b), np.uint8)   # the first rule that drops each splat, for --why
def rule(code, m):
    why[m & (why == 0)] = code
rule(1, unsupported & blue); rule(2, unsupported & white); rule(3, unsupported & (el > 3) & (sc[:, 2] > 15))
sky = unsupported & (blue | white | ((el > 3) & (sc[:, 2] > 15)))
# a real surface is made of small splats: a big blue one is water or sky even beside the rocks' points, and a
# clearly sea-blue one over a metre across is too (tarps, boats and painted walls are made of small ones)
teal = (rgb[:, 2] - rgb[:, 0] > 30) & (rgb[:, 1] - rgb[:, 0] > 10)
rule(4, blue & (sc[:, 2] > 3.0) & ~(near3[:, 2] < 1.0)); rule(5, teal & (sc[:, 2] > 1.2) & ~(near3[:, 2] < 0.5))
sky |= (blue & (sc[:, 2] > 3.0) & ~(near3[:, 2] < 1.0)) | (teal & (sc[:, 2] > 1.2) & ~(near3[:, 2] < 0.5))
# deep water trains into big dark sheets, black to dark green, anywhere round the shore and under it: unsupported,
# over 2 m across, dark and not the warm brown of shaded ground
rule(6, unsupported & (sc[:, 2] > 2.0) & (rgb.mean(1) < 80) & (rgb[:, 0] - rgb[:, 2] < 8))
sky |= unsupported & (sc[:, 2] > 2.0) & (rgb.mean(1) < 80) & (rgb[:, 0] - rgb[:, 2] < 8)
if a.grid:
    g = np.load(a.grid); gh = int(g["half"])
    ing = (np.abs(enu[:, 0]) < gh) & (np.abs(enu[:, 1]) < gh)
    gi = np.clip((enu[:, 1] + gh).astype(int), 0, 2 * gh - 1); gj = np.clip((enu[:, 0] + gh).astype(int), 0, 2 * gh - 1)
    air = ing & ~(near < 2.0) & (enu[:, 2] - g["ground"][gi, gj] > 2.5)
    print(f"{a.scene_id}: {int((air & ~sky).sum())} more in the air near the site (over 2.5 m up, no model point within 2 m)")
    rule(7, air)
    sky |= air
print(f"{a.scene_id}: {len(b)} splats; {int(sky.sum())} sky-coloured splats dropped (unsupported and blue or white, or above 3 degrees and huge)")

H = a.half; n = 2 * H
inside = (np.abs(enu[:, 0]) < H) & (np.abs(enu[:, 1]) < H)
ci = np.clip((enu[:, 1] + H).astype(int), 0, n - 1); cj = np.clip((enu[:, 0] + H).astype(int), 0, n - 1)   # row: north
pm = (np.abs(pts[:, 0]) < H) & (np.abs(pts[:, 1]) < H)
points = np.zeros(n * n, np.int32); np.add.at(points, (pts[pm, 1] + H).astype(int) * n + (pts[pm, 0] + H).astype(int), 1)
points = points.reshape(n, n)
solid = uniform_filter((points > 0).astype(np.float32), 5) * 25 >= 1.5   # two cells with points within 2 m
w = (b[:, 27] / 255.0) * np.minimum(sc[:, 1] * sc[:, 2], 4.0) + 1e-9
low = inside & (el < 3)
acc = np.zeros((n * n, 4)); np.add.at(acc, (ci * n + cj)[low], np.c_[rgb[low] * w[low, None], w[low]])
top = (acc[:, :3] / np.maximum(acc[:, 3:], 1e-9)).reshape(n, n, 3); drawn = acc[:, 3].reshape(n, n) > 1e-4
R, G, B = top[..., 0], top[..., 1], top[..., 2]
clear = ((B - R > 10) & (G - R > -2)) | ((top.mean(-1) > 150) & (B - R > -4) & (np.ptp(top, axis=-1) < 30))
dark = (top.mean(-1) < 90) & (B - R > -2)
water = binary_opening(drawn & ~solid & (clear | dark), np.ones((2, 2), bool))
wl, wn = label(binary_dilation(water, np.ones((3, 3), bool)))
not_sea = np.zeros_like(water)
if wn:
    size = np.bincount(wl[water], minlength=wn + 1); strong = np.bincount(wl[water & clear], minlength=wn + 1)
    sea_body = (size >= a.min_sea) & (strong >= 0.3 * size); sea_body[0] = False
    # and the sea is at sea level: a body over ground the elevation model has well above it is far bluish ground
    # or haze lying on a hillside, not water (a quarter of its cells under --max-sea-height; the model's 30 m cells
    # smear a cliff's height some way out to sea)
    with rasterio.open(a.dem) as ds:
        lat0, lng0 = cfg["lat"], cfg["lng"]; m_lat = 110_850.0; m_lng = 111_320.0 * math.cos(math.radians(lat0))
        gy, gx = np.nonzero(water)
        rows, cols = rasterio.transform.rowcol(ds.transform, lng0 + (gx + 0.5 - H) / m_lng, lat0 + (gy + 0.5 - H) / m_lat)
        z = ds.read(1)[np.clip(rows, 0, ds.height - 1), np.clip(cols, 0, ds.width - 1)]
    for i in np.flatnonzero(sea_body):
        low_z = float(np.percentile(z[wl[gy, gx] == i], 25))
        if low_z > a.max_sea_height:
            sea_body[i] = False; not_sea |= water & (wl == i)
            print(f"  not sea: {int(size[i])} m2 of sea-coloured ground {low_z:.0f} m above sea level")
    water &= sea_body[wl]
# Land away from the shore keeps everything that lies on it, whatever its colour and however few points it has: a
# tent's plain white cloth, a roof, shaded rock and pale sand train into splats the sky rules above would take (the
# first version took a tent 60 m inland at Pirca Caleta Ardiles 1). Land: the cells with points, gaps up to 6 m
# closed and holes filled; away from the shore: over 10 m from the sea found; on it: from 3 m under to 5 m over the
# points' ground, and under 6 m across (no real surface is made of bigger splats).
order = np.argsort((pts[pm, 1] + H).astype(int) * n + (pts[pm, 0] + H).astype(int), kind="stable")
cell = ((pts[pm, 1] + H).astype(int) * n + (pts[pm, 0] + H).astype(int))[order]; first = np.r_[0, np.flatnonzero(np.diff(cell)) + 1]
ground = np.full(n * n, np.nan)
ground[cell[first]] = [np.median(c) for c in np.split(pts[pm, 2][order], first[1:])]
ground = ground.reshape(n, n)
_, (ni, nj) = distance_transform_edt(np.isnan(ground), return_indices=True); ground = ground[ni, nj]
yy, xx = np.ogrid[-6:7, -6:7]
land = binary_fill_holes(binary_closing(solid, (yy * yy + xx * xx) <= 36))
over = enu[:, 2] - ground[ci, cj]
on_land = inside & (land & ~binary_dilation(water, iterations=10))[ci, cj] & (over > -3) & (over < 5) & (sc[:, 2] < 6)
print(f"  {int((sky & on_land).sum())} of them kept after all: on land away from the shore, near the ground")
sky &= ~on_land; why[on_land] = 0
# what is left unsupported over the sea and just beside it, whatever its colour: dark water, glare
beside = binary_dilation(water, iterations=8) & ~solid
around = binary_dilation(water, iterations=30) & ~solid   # and the big soft sheets the model lays over the water farther out
sea = low & ~sky & ~on_land & inside & (water[ci, cj] | (beside[ci, cj] & unsupported) | (around[ci, cj] & unsupported & (sc[:, 2] > 2.0)))
print(f"  {int(sea.sum())} sea splats dropped ({int(water.sum())} m2 of sea found within {H} m)")
rule(8, sea)
keep = ~sky & ~sea
if a.shore:
    # The photos' own shoreline (shoreline.py), where it decided: over its sea (half a metre in from the edge)
    # everything up to 4 m above the water goes, and whatever has no points near; on its land everything near the
    # ground stays, up to the water's edge (the rules above take unsupported pale splats within 10 m of the sea
    # they found, which ate beaches and the rocks' feet)
    fs = np.load(a.shore); fh, fc, fz = float(fs["half"]), float(fs["cell"]), float(fs["z0"]); fn = fs["water"].shape[0]
    inf = (np.abs(enu[:, 0]) < fh) & (np.abs(enu[:, 1]) < fh)
    fi = np.clip(((enu[:, 1] + fh) / fc).astype(int), 0, fn - 1); fj = np.clip(((enu[:, 0] + fh) / fc).astype(int), 0, fn - 1)
    decided = inf & fs["known"][fi, fj]
    wet = decided & (~binary_dilation(~fs["water"], iterations=1))[fi, fj]
    dry = decided & ~fs["water"][fi, fj]
    gone = wet & ((enu[:, 2] < fz + 4.0) | unsupported)
    # On its land everything near the ground comes back, by how far from the water it lies: within 6 m only small
    # splats the colour rules didn't take (brought back, the pale and blue ones lay over the shore rocks as flecks of
    # sea); from 6 m the pale ones too (dry sand: without them Pozo Agua Dulce's beach was a hole); from 15 m all of
    # them, up to 4 m across (shaded rock is bluish, and a beach far from the site is made of big splats)
    inland = (distance_transform_edt(~fs["water"]) * fc)[fi, fj]
    low = dry & (enu[:, 2] > fz - 1.0) & (over < 5)
    stay = low & (sc[:, 2] < 1.5) & ~np.isin(why, (1, 2, 3, 4, 5))
    stay |= low & (inland > 6) & (sc[:, 2] < 2.5) & ~np.isin(why, (1, 3, 4, 5))
    stay |= low & (inland > 15) & (sc[:, 2] < 4.0)
    print(f"  with the photos' shoreline: {int((gone & keep).sum())} more splats dropped over its sea, {int((stay & ~keep).sum())} kept on its land")
    why[gone & keep] = 9; why[stay] = 0
    keep = (keep | stay) & ~gone
if a.why:
    np.savez_compressed(a.why, why=why, enu=enu.astype(np.float32), size=sc[:, 2].astype(np.float32), near3=near3[:, 2].astype(np.float32))
b[keep].tofile(a.out)
print(f"  {int(keep.sum())} splats, {os.path.getsize(a.out) / 1e6:.0f} MB -> {a.out}")
acc = np.zeros((n * n, 4)); s = keep & inside; np.add.at(acc, (ci * n + cj)[s], np.c_[rgb[s] * w[s, None], w[s]])
pic = np.where(acc[:, 3:] > 1e-4, acc[:, :3] / np.maximum(acc[:, 3:], 1e-9), 25.0).reshape(n, n, 3)
pic[water] = (40, 110, 220); pic[not_sea] = (240, 130, 20)
q = H // 2
Image.fromarray(np.clip(pic[::-1][q:-q, q:-q], 0, 255).astype(np.uint8)).resize((1200, 1200), Image.NEAREST).save(
    os.path.splitext(a.out)[0] + ".jpg", quality=88)

"""The scene as the viewer shows it by default ("Actual"): the model cut where it stops looking good, in one piece.

What it has to be (23 Nov 2026): the sensible crop of the scene, without floating splats or other junk, cut where it
stops looking good and not merely by distance, without holes in it and without islands beside its one surface.

From the model without its sky and sea (splat_nosky/<id>_shore.splat where shoreline.py found a sea, else
<id>_nosky.splat):

1. Where it holds a surface. A 1 m cell counts when the splats under 6 m hide it from above and it has detail for its
   distance from the site: splats no larger than 0.6 m + 1 m per --grow metres, --fine per m2 scaled down by that size
   squared. (The first rule, 6 opaque splats under 0.6 m per cell, was the ground the photos stood over and cut houses,
   roads and slopes that look right from the site; it is kept in tools/attic/splat_actual_tight_cut.py.)
2. One piece, no holes. Ground is where over --share of the cells around are such (7 m around at the site, 21 m far
   out); holes are filled, slots under 10 m closed, necks under 4 m cut, and the piece that holds the site is kept,
   its edge smoothed. The sea found by shoreline.py joins: rocks of 15 m2 or more within 60 m of the main land stay.
   Everything in the footprint stays, good or not: a poor patch inside is still ground.
3. Inside the footprint the model stays as "Solo splat" has it, but for what a visitor sees as junk (20 Dec:
   nothing may look worse than in "Solo splat"). Out go: what
   shows as flecks or wisps against the sky from where a visitor stands or flies (tools/visitor.py, which draws the
   kept model from some 150 viewpoints over the footprint; --no-visitor skips it); sky left hanging over the ground;
   the surf's pale needles and foam sheets within 25 m of the sea; the gross cases (very large, faint and wide in the
   air, hanging, underground, reaching past the edge); floaters (bodies of touching splats with no part at the
   ground's height); and whole standing bodies on a skyline of which the photos saw next to nothing well. (Until 20 Dec a splat also had to be backed by the photos, tools/photo_support.py: that rule
   took a fifth of what a visitor sees of Pirka 5, the hill's top and Pozo Agua Dulce's road with it, and what it
   left of those surfaces were the shards on the skylines. It is kept in tools/attic/splat_actual_photo_backing_rule.py;
   the photos' say now only draws the crop, 2b.)
4. Toward the land side of the cut the splats fade out over the last 2.5 m.

With a sea (sea/<id>_shore.npz) also writes the sea's maps for this cut, as <id>_actual_*: offshore rocks that
were cut become sea, and the shore map's alpha marks the footprint. For every scene it writes the terrain's map of
the cut, sea/<id>_actual_cut.png: the viewer draws the scene's terrain around the footprint and, lowered, under it.

Writes actual/<id>_actual.splat, actual/<id>_actual.jpg (top view: kept in colour, cut in dark red, outline white).
Usage: uvp tools/splat_actual.py <scene id> [--grow 25] [--fine 6] [--share 0.55] [--support 0.35] [--views 8] [--why out.npz]
"""
import argparse
import glob
import json
import math
import os
import shutil
import struct

import numpy as np
from PIL import Image
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
from scipy.ndimage import (binary_closing, binary_dilation, binary_erosion, binary_fill_holes, binary_opening,
                           distance_transform_edt, gaussian_filter, label, maximum_filter, median_filter, minimum_filter, uniform_filter)

ap = argparse.ArgumentParser()
ap.add_argument("scene_id")
ap.add_argument("--grow", type=float, default=25.0); ap.add_argument("--fine", type=float, default=6.0); ap.add_argument("--share", type=float, default=0.55)
ap.add_argument("--half", type=int, default=300)
ap.add_argument("--restore", help="photo_support.py --holes output: dropped splats that were a surface to the photos, to keep")
ap.add_argument("--crop-views", type=int, default=3); ap.add_argument("--crop-support", type=float, default=0.2)
ap.add_argument("--views", type=int, default=8, help="in how many photos a splat must be in clear view")
ap.add_argument("--support", type=float, default=0.35, help="the share of what a visitor can see of a splat that three photos must have seen")
ap.add_argument("--why", help="write what was kept and what the rules know of each splat (npz)")
ap.add_argument("--no-visitor", action="store_true", help="skip the visitor's views (the first pass of actual_batch.sh, which only looks for holes)")
ap.add_argument("--body-backed", type=float, default=0.05, help="a standing body on a skyline goes whole when no more than this share of it is backed by the photos")
ap.add_argument("--fleck-views", type=int, default=2, help="in how many of the visitor's views a splat must show as a fleck against the sky to go")
a = ap.parse_args()
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
smooth = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
sid = a.scene_id
cfg = json.load(open(os.path.join(WORK, "scenes.json")))[sid]
src = os.path.join(WORK, "splat_nosky", f"{sid}_shore.splat")
shore_npz = os.path.join(WORK, "sea", f"{sid}_shore.npz")
has_sea = os.path.exists(shore_npz) and os.path.exists(src)
if not has_sea: src = os.path.join(WORK, "splat_nosky", f"{sid}_nosky.splat")
os.makedirs(os.path.join(WORK, "actual"), exist_ok=True)
k = 0.8 / cfg["diameter"]
b = np.fromfile(src, dtype=np.uint8).reshape(-1, 32)
pos = b[:, :12].copy().view(np.float32).reshape(-1, 3) / k
h = math.radians(cfg["heading"])
Rv = np.array([[math.cos(h), 0, math.sin(h)], [0, 1, 0], [-math.sin(h), 0, math.cos(h)]]) @ \
    np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
enu = pos @ Rv
raw_sc = 4 * b[:, 12:24].copy().view(np.float32).reshape(-1, 3) / k
axis_order = np.argsort(raw_sc, axis=1)
sc = np.take_along_axis(raw_sc, axis_order, 1)   # drawn size, metres, ascending
# (how far each splat's longest axis leans out of the level: 0 flat, 1 upright)
q = (b[:, 28:32].astype(np.float32) - 128) / 128; q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-9
qw, qx, qy, qz = q.T
cols = np.stack([np.stack([1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + qw * qz), 2 * (qx * qz - qw * qy)], 1),
                 np.stack([2 * (qx * qy - qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz + qw * qx)], 1),
                 np.stack([2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)], 1)], 1)   # [n, axis, xyz]
long_dir = (np.take_along_axis(cols, axis_order[:, 2][:, None, None].repeat(3, 2), 1)[:, 0, :] @ Rv).astype(np.float32)
mid_dir = (np.take_along_axis(cols, axis_order[:, 1][:, None, None].repeat(3, 2), 1)[:, 0, :] @ Rv).astype(np.float32)
lean = np.abs(long_dir[:, 2])
# (and how far its flat side faces up: 1 lying, 0 standing on edge)
lying = np.abs((np.take_along_axis(cols, axis_order[:, 0][:, None, None].repeat(3, 2), 1)[:, 0, :] @ Rv)[:, 2])
del q, cols
size = sc[:, 2]; alpha = b[:, 27] / 255.0
H = a.half; n = 2 * H
inside = (np.abs(enu[:, 0]) < H) & (np.abs(enu[:, 1]) < H)
ci = np.clip((enu[:, 1] + H).astype(int), 0, n - 1); cj = np.clip((enu[:, 0] + H).astype(int), 0, n - 1)

# 1. where it holds a surface. (Not "where it is fine": a first version asked for 6 opaque splats under 0.6 m in
# every 1 m cell, which is the ground the photos stood over, and cut houses, the road and the slopes behind them,
# all of which look right from the site. Too tight a cut: it took good terrain away.)
# A cell is covered when splats no larger than the distance allows (0.6 m at the site, growing by a metre every
# --grow metres, 6 m at most) hide it from above; a visitor stands at the site, and ground 150 m off made of 3 m
# splats is as sharp to them as ground 15 m off made of 30 cm ones.
rs = np.hypot(enu[:, 0], enu[:, 1])
limit = lambda r: np.clip(0.6 + r / a.grow, 0.6, 6.0)
surf = inside & (alpha > 0.3) & (size < limit(rs))
area = 0.4 * sc[:, 1] * sc[:, 2]
def coverage(sel):
    tot = np.zeros((n, n))
    for lo, hi, w in ((0, 1.5, 1), (1.5, 2.5, 2), (2.5, 3.5, 3), (3.5, 5, 4), (5, 8, 6)):
        s_ = sel & (size >= lo) & (size < hi)
        g_ = np.bincount((ci * n + cj)[s_], weights=(alpha * area)[s_], minlength=n * n).reshape(n, n)
        tot += uniform_filter(g_, w) if w > 1 else g_
    return 1 - np.exp(-tot)
gy, gx = np.mgrid[0:n, 0:n]; rc = np.hypot(gy + 0.5 - H, gx + 0.5 - H)
# Hidden from above by the splats that are not smears (under 6 m), with detail in it. (Asking the small splats alone
# to hide the cell was wrong the other way: at Cactus they cover half the ground 20 m out and larger ones carry the
# rest, as in any trained model, and that rule kept a quarter of what the first one had.)
count = uniform_filter(np.bincount((ci * n + cj)[surf], minlength=n * n).reshape(n, n).astype(np.float32), 5)
good = (coverage(inside & (alpha > 0.3) & (size < 6.0)) > 0.5) & (count >= a.fine * (0.6 / limit(rc)) ** 2)
fine = surf

# 2. one piece, no holes
yy, xx = np.ogrid[-2:3, -2:3]; disk2 = (yy * yy + xx * xx) <= 4
# (ground, not spots: over --share of the cells around must be covered, "around" widening with distance as the
# splats do. Joining covered cells across gaps kept a fringe of bushes standing on nothing.)
# the sea found by shoreline.py is not part of the piece, but it joins: a rock standing in the drawn sea is not an
# island in the void, and cutting it left its flat picture lying on the water
water = np.zeros((n, n), bool)
if has_sea:
    fs = np.load(shore_npz); fh, fc = float(fs["half"]), float(fs["cell"]); fn = fs["water"].shape[0]; z0 = float(fs["z0"])
    wi = np.clip(((gy + 0.5 - H + fh) / fc).astype(int), 0, fn - 1); wj = np.clip(((gx + 0.5 - H + fh) / fc).astype(int), 0, fn - 1)
    within = (np.abs(gy + 0.5 - H) < fh) & (np.abs(gx + 0.5 - H) < fh)
    water = within & fs["drawn"][wi, wj]
def home_piece(land):
    lab, cnt = label(land | water)
    if not land.any(): raise SystemExit(f"{sid}: no ground found")
    home = lab[H, H]
    if home == 0 or water[H, H]:   # the centre itself in a gap: the land nearest to it
        d, (ni, nj) = distance_transform_edt(~land, return_indices=True); home = lab[ni[H, H], nj[H, H]]
    return (lab == home) & ~water
# Rocks in the sea stay with the piece when they are rocks beside its shore: 15 m2 or more, within 60 m of the main
# land. (Specks and far stacks go: "don't leave islands besides the main splat surface".)
def with_near_rocks(piece):
    lab, cnt = label(piece)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    main = sizes.argmax()
    if cnt > 1:
        off = distance_transform_edt(lab != main)
        near = np.full(cnt + 1, np.inf); np.minimum.at(near, lab.ravel(), off.ravel())
        stay = (sizes >= 15) & (near <= 60); stay[main] = True; stay[0] = False
        piece = stay[lab]
    return piece, lab == main
def footprint(good):
    """The piece of ground that holds the site, from the cells that count as covered."""
    solid_ground = np.zeros((n, n), bool)
    for w, lo, hi in ((7, 0, 60), (9, 60, 100), (13, 100, 150), (17, 150, 220), (21, 220, 1e9)):
        solid_ground |= (rc >= lo) & (rc < hi) & (uniform_filter(good.astype(np.float32), w) > a.share)
    piece = binary_fill_holes(binary_closing(solid_ground & ~water, disk2) | water) & ~water
    piece = home_piece(binary_opening(piece, disk2))
    # (slots under 10 m wide running into the piece are closed too: a crack through the ground is a hole to the eye)
    yy, xx = np.ogrid[-5:6, -5:6]
    grown = np.pad(piece | water, 6)
    piece = binary_fill_holes(binary_closing(grown, (yy * yy + xx * xx) <= 25))[6:-6, 6:-6] & ~water
    piece = home_piece(binary_fill_holes((gaussian_filter(piece.astype(np.float32), 1.5) > 0.5) | water) & ~water)
    piece, main_land = with_near_rocks(piece)
    # The shore belongs to the piece: land within 25 m of the sea, no further than 40 m from the main land and joined to
    # it, stays whatever its quality, to the water's edge. Cut there, the gap showed the terrain as a flat tan patch
    # between the rocks (a bad cut). The model's rough rocks, and the photos' ground under their gaps, are the
    # shore. (Measured from the main land, not from its rocks: from those the strip ran 250 m down the coast.)
    if has_sea:
        shore_land = ~water & (distance_transform_edt(~water) <= 25) & (distance_transform_edt(~main_land) <= 40)
        lab, cnt = label(shore_land | main_land)
        reached = np.zeros(cnt + 1, bool); reached[np.unique(lab[main_land])] = True; reached[0] = False
        piece, main_land = with_near_rocks(binary_fill_holes(reached[lab] | piece | water) & ~water)
    return piece, solid_ground
piece, solid_ground = footprint(good)

# 2b. The crop by quality (24 Nov: everything inside of good quality, and
# as little as possible of what is good left outside). The piece above is where the model has ground at
# all (`outer`: the ground skirt, tools/splat_skirt.py, is drawn there from the model's top view). The splats are kept
# where the photos back them: cells that photo-backed splats (tools/photo_support.py) hide from above, where over
# --share of the cells around are such; holes filled; every piece of 40 m2 or more inside `outer` stays, the one
# holding the site always. (Detached pieces are allowed now that the same ground runs under and between them.)
outer = piece
sup_path = os.path.join(WORK, "actual", f"{sid}_support.npz")
if not os.path.exists(sup_path): raise SystemExit(f"{sid}: run tools/photo_support.py {sid} first")
sup = np.load(sup_path)
if len(sup["support"]) != len(b) or str(sup["splat"]) != os.path.relpath(src, WORK):
    raise SystemExit(f"{sid}: actual/{sid}_support.npz is of another splat file ({sup['splat']}); run tools/photo_support.py {sid} again")
ratio = sup["support"] / np.maximum(sup["expose"], 1e-12)
vkey = ((np.floor(enu[:, 1] / 1.5).astype(np.int64) + 2048) * 4096 + np.floor(enu[:, 0] / 1.5).astype(np.int64) + 2048) * 512 + np.floor(enu[:, 2] / 1.5).astype(np.int64) + 256
_, vinv = np.unique(vkey, return_inverse=True)
around = (np.bincount(vinv, weights=np.minimum(sup["clear"], 30) * alpha) / np.maximum(np.bincount(vinv, weights=alpha), 1e-9))[vinv]
backed = (ratio >= a.support) & (sup["clear"] >= a.views) & (around >= a.views)
# (for the outline a looser backing than for single splats, --crop-views and --crop-support: at --views 8 the houses
# and trucks 60-100 m from the site at Pirca Caleta Ardiles 1 fell outside, which look right from the site)
backed_crop = (ratio >= a.crop_support) & (sup["clear"] >= a.crop_views) & (around >= a.crop_views)
good_q = coverage(inside & backed_crop & (alpha > 0.3) & (size < 6.0)) > 0.5
solid_q = np.zeros((n, n), bool)
for w_, lo_, hi_ in ((5, 0, 60), (7, 60, 100), (9, 100, 150), (13, 150, 1e9)):
    solid_q |= (rc >= lo_) & (rc < hi_) & (uniform_filter(good_q.astype(np.float32), w_) > a.share)
# ... and never less than the densely modelled ground (6 opaque splats under 0.6 m per cell, over half the cells
# within 3 m): scenes with few photos have few with a clear view of anything (Cactus, 51 photos: 224 m2 by the photos'
# measure alone), and the owner had already found that dense ground alone too tight a cut.
dense = np.bincount((ci * n + cj)[inside & (size < 0.6) & (alpha > 0.4)], minlength=n * n).reshape(n, n) >= 6
solid_q |= uniform_filter(dense.astype(np.float32), 7) > 0.55
q_piece = binary_opening(binary_fill_holes(binary_closing(solid_q & ~water, disk2) | water) & ~water, disk2) & outer
q_piece = (gaussian_filter(q_piece.astype(np.float32), 1.2) > 0.5) & ~water & outer
lab, cnt = label(q_piece)
if not cnt: raise SystemExit(f"{sid}: no ground that the photos back")
sizes = np.bincount(lab.ravel()); sizes[0] = 0
stay = sizes >= 40
# (a detached piece must be good by the strict measure, --views and --support, over 60% of it: at the looser one a
# smeared house 90 m from the site at Pirca Caleta Ardiles 1 stayed as an island)
strict = coverage(inside & backed & (alpha > 0.3) & (size < 6.0)) > 0.5
share_strict = np.bincount(lab.ravel(), weights=strict.ravel().astype(np.float64), minlength=cnt + 1) / np.maximum(sizes, 1)
dense_share = np.bincount(lab.ravel(), weights=dense.ravel().astype(np.float64), minlength=cnt + 1) / np.maximum(sizes, 1)
stay &= (share_strict >= 0.6) | (dense_share >= 0.6)
home = lab[H, H]
if home == 0:
    _, (hi_i, hi_j) = distance_transform_edt(lab == 0, return_indices=True); home = lab[hi_i[H, H], hi_j[H, H]]
# ... and is not surf: a reef's breakers are white in every photo, so the photos back them, and they stood offshore at
# Pozo Agua Dulce as smooth white hills. A detached piece over half of whose opaque splats are pale and that lies in
# or beside the sea goes.
if has_sea:
    rgb_ = b[:, 24:27].astype(np.float32)
    pale_ = (rgb_.min(1) > 150) & (rgb_.max(1) - rgb_.min(1) < 70)
    op_ = inside & (alpha > 0.3)
    pl = lab[ci, cj]
    pale_share = np.bincount(pl[op_], weights=pale_[op_].astype(np.float64), minlength=cnt + 1) / np.maximum(np.bincount(pl[op_], minlength=cnt + 1), 1)
    by_sea = np.zeros(cnt + 1, bool); by_sea[np.unique(lab[binary_dilation(water, iterations=3)])] = True
    stay &= ~((pale_share > 0.5) & by_sea)
stay[home] = True; stay[0] = False
piece = stay[lab]
# ... and what stands and the photos saw well, wherever the model has ground or within 25 m of it: boats on a beach,
# houses, trucks. The ground under them may be poor (the skirt draws it), but they are good, and from the site they
# are the scene: at Pirca del chango Amaro the row of boats 60-100 m off was left a flat smear on the skirt.
# A cell with 15 or more backed opaque splats standing over 0.4 m above its lowest ground; groups of 4 m2 or more.
low0 = np.full(n * n, np.inf, np.float32)
gsel = inside & (alpha > 0.3) & (size < 1.5)
np.minimum.at(low0, (ci * n + cj)[gsel], enu[gsel, 2].astype(np.float32))
# (each cell's own lowest splat, levelled over 5 m: with the lowest of the cells around, everything on a slope "stood")
low0 = median_filter(np.where(np.isfinite(low0), low0, 1e9).reshape(n, n), 5)
# (Solid things: sheets, not needles. Counted by any backed splat, the bushes of Meteorito's ridge came back with
# the boats, as dark feathers on the skyline. A hull, a wall or a roof is made of splats at least 0.12 m wide and no
# more than four times as long; a cell needs 0.4 m2 of them, in eight or more.)
standing = inside & backed & (alpha > 0.5) & (size < 2.0) & (enu[:, 2] - low0[ci, cj] > 0.6) & (sc[:, 1] > 0.12) & (size <= 4 * sc[:, 1])
st_n = np.bincount((ci * n + cj)[standing], minlength=n * n).reshape(n, n)
st_a = np.bincount((ci * n + cj)[standing], weights=(alpha * 0.4 * sc[:, 1] * size)[standing], minlength=n * n).reshape(n, n)
objects = binary_dilation((st_n >= 8) & (st_a >= 0.4), iterations=1)
objects &= (distance_transform_edt(~outer) < 25) & ~piece
olab, ocnt = label(objects)
if ocnt:
    osz = np.bincount(olab.ravel()); osz[0] = 0
    objects = (osz >= 4)[olab]
piece |= objects
print(f"{sid}: standing things the photos back, outside that ground: {int(objects.sum())} m2 in {int(len(np.unique(olab[objects])))} groups")
print(f"{sid}: ground at all {int(outer.sum())} m2; backed by the photos {int(piece.sum())} m2 in {int(stay.sum())} pieces (the site's: {int(sizes[home])} m2)")

# the ground's height: the surface splats' median in each cell, spread to the cells without
order = np.argsort((ci * n + cj)[fine], kind="stable"); cell = (ci * n + cj)[fine][order]
first = np.r_[0, np.flatnonzero(np.diff(cell)) + 1]
ground = np.full(n * n, np.nan)
ground[cell[first]] = [np.median(c) for c in np.split(enu[fine, 2][order], first[1:])]
ground = ground.reshape(n, n)
_, (ni, nj) = distance_transform_edt(np.isnan(ground), return_indices=True)
ground = median_filter(ground[ni, nj], 3)
over = enu[:, 2] - ground[ci, cj]
# (and its lowest surface, for what counts as under the ground: a cliff's or a wall's foot is far under its cell's median)
floor = np.full(n * n, np.nan)
floor[cell[first]] = [np.percentile(c, 5) for c in np.split(enu[fine, 2][order], first[1:])]
floor = minimum_filter(floor.reshape(n, n)[ni, nj], 5)

# (what many photos saw clear and face-on is exempt from the hanging rule: the faint metre-wide splats of the tent's
# cloth at Pirca Caleta Ardiles 1 went to it, seen clear by 40 photos)
backed_all = backed
# 3. what stays: everything in the footprint but the artifacts (the limits loosen with distance like the cells)
edge_in = distance_transform_edt(piece)   # metres inside the outline
keep = inside & binary_dilation(piece, iterations=2)[ci, cj]
reach = edge_in[ci, cj]
drop_big = size > np.clip(6.0 + (rs - 60) / 15, 6.0, 12.0)
drop_air = (over > 1.5 + rs / 50) & (((alpha < 0.3) & (size > 1.0)) | ((size > 4.0) & (over > 3.0 + rs / 25))) & ~backed_all   # (a tent's or a roof's big opaque splats stay)
drop_out = (size > 2.0) & (size / 2 > reach + 1.5)
drop_under = enu[:, 2] - floor[ci, cj] < -2.0 - rs / 50
# (faint and wide, in the air: lying in the ground such splats are part of how the surface looks, and "Solo splat" has them)
drop_faint = (alpha < 0.12) & (size > 1.0) & (over > 1.0 + rs / 50)
keep &= ~(drop_big | drop_air | drop_out | drop_under | drop_faint)
# (heights over the ground under the plants: the 20th percentile of each cell, levelled over 5 m)
low = np.full(n * n, np.nan)
low[cell[first]] = [np.percentile(c, 20) for c in np.split(enu[fine, 2][order], first[1:])]
low = median_filter(low.reshape(n, n)[ni, nj], 5)
over_low = enu[:, 2] - low[ci, cj]
# (No splat goes any more for not being backed by the photos: see 3 in the header, and the visitor's views below.)
drop_weak = np.zeros(len(b), bool)
# ... and sky left hanging over the ground, which photos looking down saw well enough: blue, over a metre up
rgbf = b[:, 24:27].astype(np.float32)
blue = (rgbf[:, 2] > rgbf[:, 0] + 20) & (rgbf[:, 2] >= rgbf[:, 1] - 5) & (rgbf.sum(1) > 330)
drop_sky = blue & (over > 1.0) & ((alpha < 0.7) | (size > 1.0)) & (size > 0.3)
# ... and the surf. Water that moved between photos is no surface: the model explains each photo's white water with
# pale needles and wisps, which three photos can well agree on where the surf always breaks, and which stand over
# the rocks as white sparks. Within 25 m of the sea found by shoreline.py, pale stretched or faint splats go.
drop_surf = np.zeros(len(b), bool)
if has_sea:
    pale = (rgbf.min(1) > 150) & (rgbf.max(1) - rgbf.min(1) < 70)
    to_water = distance_transform_edt(~water)[ci, cj]
    # (and pale sheets over 0.8 m: foam painted as white discs a metre or two wide, which from the shore are slanted
    # white streaks; the sea drawn under them has the photos' own foam)
    drop_surf = (to_water < 25) & pale & (((size > 0.4) & (size > 3 * sc[:, 1])) | ((alpha < 0.6) & (size > 0.4) & (over > 0.3)) | (size > 0.8))
    # ... but only what moved: surf is white in one photo and gone in the next, so the photos that see such a splat
    # clear mostly disagree with its colour (median share agreeing 0.2), while a pale thing that stands still has its
    # colour in all of them (0.9). Without this the rule took the cloth of the tent at Pirca Caleta Ardiles 1, 17 m
    # from the water (23 Nov: a tent full of holes that is whole in the full splat), and pale gravel with it.
    # Taken over each splat's 1.5 m surroundings, as the count of photos is.
    agree_share = sup["agree"] / np.maximum(sup["clear"], 1)
    cand_ = pale & (to_water < 25) & (sup["clear"] >= 3)
    still = np.bincount(vinv[cand_], weights=(agree_share * alpha)[cand_], minlength=vinv.max() + 1) / np.maximum(np.bincount(vinv[cand_], weights=alpha[cand_], minlength=vinv.max() + 1), 1e-9)
    drop_surf &= (still[vinv] < 0.6) | (sup["clear"] < 3)
    # ... and further than 8 m from the water only what stands over the ground (20 Dec): at Pozo Agua Dulce two thirds of
    # what this rule took lay flat in the ground 8 to 25 m from the sea, the beach's white sand, in splats over 0.8 m.
    drop_surf &= (to_water < 8) | (over_low > 0.3)
keep &= ~(drop_weak | drop_sky | drop_surf)
# floaters: what does not stand on the ground. Bodies of touching 0.5 m cells; a body stays when part of it lies at
# the ground's height. (The first version kept only the largest body, which far ground made of separate big splats is not.)
V = 0.5
zlo = float(np.percentile(enu[keep, 2], 0.1)) - 2; zhi = float(np.percentile(enu[keep, 2], 99.9)) + 6
ys, xs = np.nonzero(piece); y0, y1, x0, x1 = ys.min() - 3, ys.max() + 4, xs.min() - 3, xs.max() + 4
vi = ((enu[:, 1] + H - y0) / V).astype(int); vj = ((enu[:, 0] + H - x0) / V).astype(int); vk = ((enu[:, 2] - zlo) / V).astype(int)
dims = (int((y1 - y0) / V) + 1, int((x1 - x0) / V) + 1, int((zhi - zlo) / V) + 1)
inbox = keep & (vi >= 0) & (vi < dims[0]) & (vj >= 0) & (vj < dims[1]) & (vk >= 0) & (vk < dims[2])
solid = inbox & (alpha > 0.25)
occ = np.zeros(dims, bool); occ[vi[solid], vj[solid], vk[solid]] = True
occ = binary_dilation(occ, np.ones((3, 3, 3), bool))
lab3, cnt3 = label(occ, np.ones((3, 3, 3), bool))
seed = solid & (np.abs(over) < 1.0 + rs / 100)
standing = np.zeros(cnt3 + 1, bool); standing[lab3[vi[seed], vj[seed], vk[seed]]] = True; standing[0] = False
joined = np.zeros(len(b), bool); joined[inbox] = standing[lab3[vi[inbox], vj[inbox], vk[inbox]]]
floaters = keep & ~joined
keep &= joined
# No hole in what the photos see (photo_support.py --holes, run on a first pass of this tool): what it names stays
protected = np.zeros(len(b), bool)
if a.restore:
    rs_ = np.load(a.restore)
    if len(rs_["restore"]) != len(b): raise SystemExit(f"{sid}: {a.restore} is of another splat file")
    protected = rs_["restore"] & inside & binary_dilation(piece, iterations=2)[ci, cj]
    keep |= protected
# What a visitor sees as junk: flecks and wisps against the sky. The kept model is drawn from where visitors stand
# (up to 30 places over the footprint, six ways round each) and fly (16 views from outside and above); in each
# picture, whatever shows that is not part of a solid body of 1 m2 or more, nor the soft edge of one, nor over the
# sea, is a fleck (tools/visitor.py, flecks()). A splat whose centre lies on one, in clear view, in --fleck-views or
# more pictures goes; then again, for what stood behind, up to four times. Surfaces are never touched: a splat in a
# solid body is no fleck from anywhere. Measured against "Solo splat" (the footprint's splats, all of them): the
# share of what each view shows solid there that the cleaned model leaves open.
drop_fleck = np.zeros(len(b), bool); drop_body = np.zeros(len(b), bool)
in_piece = inside & binary_dilation(piece, iterations=2)[ci, cj]
if not a.no_visitor:
    import visitor
    vm = visitor.load(sid, src)
    vviews = visitor.stand_views(piece, ground, H)
    vsea = dict(water=water, z0=z0, half=H, ground=ground) if has_sea else dict(half=H, ground=ground)
    for round_ in range(4):
        sky_ = np.zeros(len(b), np.int32)
        cnt_, thin_, _ = visitor.flecks(vm, keep, vviews, skyline=sky_, **vsea)
        # (not what lies in the ground, its upper end within 0.35 m of the ground under the plants: thin ground at a
        # footprint's ragged edge shows half-transparent against the sky too, and at Cactus and Pirca Caleta Ardiles 4,
        # small footprints, a tenth of the ground a visitor sees went as "wisps")
        # ... and the feathers on a skyline: thin against the sky (narrower than 0.6 m as seen) in as many views, and
        # not backed by the photos. They are joined to the ground, so no flecks: Meteorito's ridge had its band of dark
        # feathers back without this (1-5% of them backed). Backed thin things, posts, fences and the well's frame, stay.
        new_ = keep & ((cnt_ >= a.fleck_views) | ((thin_ >= a.fleck_views) & ~backed)) & (over_low + 0.4 * size * lean > 0.35 + rs / 200)
        # ... and whole bodies that stand on a skyline and that the photos never saw well (21 Dec,
        # Meteorito's ridge). The bush clumps there are wider than 0.6 m and solid, so neither flecks nor
        # thin; taking the unbacked splats out of a body is what made shards, so a body goes whole or not at all.
        # Bodies: touching 0.5 m cells of what stands over the ground (as above). One goes when under --body-backed
        # (5%) of it, by opacity and area, is backed by the photos (three saw --support of it, --views have it in
        # clear view), 30% or more of it shows on a skyline in two or more views, and it is no hill: 60 m2 at most,
        # 5 m high at most. Meteorito's ridge clumps have 0-2% backed; every other bush and rock there 7% or more.
        stand_ = keep & (over_low + 0.4 * size * lean > 0.35 + rs / 200)
        if stand_.any():
            vq = np.floor(enu[stand_] / 0.5).astype(np.int64); vq -= vq.min(0)
            occ_ = np.zeros(vq.max(0) + 1, bool); solid_ = alpha[stand_] > 0.2; occ_[tuple(vq[solid_].T)] = True
            blab, bn = label(occ_, np.ones((3, 3, 3), bool))
            bod = blab[tuple(vq.T)]   # (0: a faint splat in a cell with nothing solid)
            bw = (alpha * area)[stand_]
            btot = np.maximum(np.bincount(bod, weights=bw, minlength=bn + 1), 1e-9)
            strict_ = ((ratio >= a.support) & (sup["clear"] >= a.views))[stand_]
            b_backed = np.bincount(bod, weights=bw * strict_, minlength=bn + 1) / btot
            b_sky = np.bincount(bod, weights=bw * (sky_[stand_] >= a.fleck_views), minlength=bn + 1) / btot
            b_n = np.bincount(bod[solid_], minlength=bn + 1)
            cols_ = np.unique(np.c_[bod, vq[:, 0], vq[:, 1]], axis=0)
            b_foot = np.bincount(cols_[:, 0], minlength=bn + 1) * 0.25
            b_top = np.zeros(bn + 1); np.maximum.at(b_top, bod, over_low[stand_])
            gone_ = (b_n >= 30) & (b_backed <= a.body_backed) & (b_sky >= 0.3) & (b_foot <= 60) & (b_top <= 5); gone_[0] = False
            body_ = np.zeros(len(b), bool); body_[np.flatnonzero(stand_)[gone_[bod]]] = True
            drop_body |= body_; new_ |= body_
        keep &= ~new_; drop_fleck |= new_ & ~drop_body
        if new_.sum() < 300: break
# What is left where the photos' say took the surface away is debris: flecks over a gap. A cell that what remains no
# longer hides from above (nor a cell beside it) keeps nothing; the terrain is brought up under it instead (below).
# (The footprint is not drawn again from what remains: by the same rule Pirca Caleta Ardiles 1 fell from 28,800 m2 to
# 11,100, under the first tight cut the owner rejected. What the photos back stays, however patchy; only clumps under
# 12 m2 standing apart go, and the gaps between are plain ground.)
covered_now = maximum_filter(coverage(keep & (alpha > 0.3) & (size < 6.0)) > 0.5, 3)
lab, cnt = label(covered_now, np.ones((3, 3), bool))
small = np.bincount(lab.ravel(), minlength=cnt + 1) < 12; small[0] = False
covered_now &= ~small[lab]
drop_remnant = keep & ~covered_now[ci, cj] & ~protected
keep &= ~drop_remnant
if not a.no_visitor:
    _, _, _, opened_ = visitor.flecks(vm, keep, vviews, base=in_piece, **vsea)
    worst_ = int(np.argmax(opened_))
    print(f"{sid}: from {len(vviews)} visitor's views, {int(drop_fleck.sum())} splats on flecks against the sky taken; of the ground and what stands on it that \"Solo splat\" shows in the footprint, "
          f"the cleaned model leaves {np.mean(opened_):.2%} open (worst view {np.max(opened_):.1%}, from {','.join(f'{v:.0f}' for v in vviews[worst_][0])} toward {','.join(f'{v:.0f}' for v in vviews[worst_][1])})")
    del vm
edge_in = distance_transform_edt(piece); reach = edge_in[ci, cj]
ys, xs = np.nonzero(piece)
print(f"{sid}: {len(b)} splats in; footprint {piece.sum()} m2 out to {rc[piece].max():.0f} m (covered cells {good.sum()} m2); out of it {int((~(inside & binary_dilation(piece, iterations=2)[ci, cj])).sum())}; "
      f"in it: too big {int(drop_big.sum())}, hanging {int(drop_air.sum())}, reaching out {int(drop_out.sum())}, underground {int(drop_under.sum())}, faint in the air {int(drop_faint.sum())}, flecks against the sky {int(drop_fleck.sum())}, unbacked bodies on a skyline {int(drop_body.sum())}, sky {int(drop_sky.sum())}, surf {int(drop_surf.sum())}, remnants {int(drop_remnant.sum())}, put back for the photos {int(protected.sum())}, floaters {int(floaters.sum())}")

# (why each splat went, for looking into complaints: 0 kept, 1 too big, 2 hanging, 3 reaching out, 4 underground, 5 faint,
# 6 not backed by the photos (none since 20 Dec), 7 sky, 8 surf, 9 floater, 10 remnant, 11 outside the footprint,
# 12 a fleck against the sky in the visitor's views, 13 part of an unbacked body on a skyline; the first that applied)
code = np.zeros(len(b), np.uint8)
for c_, m_ in ((11, ~(inside & binary_dilation(piece, iterations=2)[ci, cj])), (1, drop_big), (2, drop_air), (3, drop_out), (4, drop_under),
               (5, drop_faint), (6, drop_weak), (7, drop_sky), (8, drop_surf), (9, floaters), (10, drop_remnant), (12, drop_fleck), (13, drop_body)):
    code[(code == 0) & m_ & ~keep] = c_
# 4. the land side of the cut fades out
land_cut = binary_dilation(~piece & ~water, iterations=1) & piece
fade_d = distance_transform_edt(~land_cut)[ci, cj]
out = b[keep].copy()
# (the ground fades, not what stands on it: a boat or a wall at the edge of the cut stays solid)
fade_f = np.where(over_low[keep] < 0.6, np.clip(fade_d[keep] / 2.5, 0.15, 1.0), 1.0)
out[:, 27] = np.clip(out[:, 27] * fade_f, 0, 255).astype(np.uint8)
if a.why:   # what was kept, with what the rules know of it, to find what a view still shows
    np.savez_compressed(a.why, enu=enu[keep].astype(np.float32), sc=sc[keep], alpha=alpha[keep].astype(np.float32), over=over[keep].astype(np.float32),
                        over_low=over_low[keep].astype(np.float32), ratio=ratio[keep].astype(np.float32), lean=lean[keep], lying=lying[keep], rgb=b[keep, 24:27],
                        edge=reach[keep].astype(np.float32), index=np.flatnonzero(keep))
dst = os.path.join(WORK, "actual", f"{sid}_actual.splat")
out.tofile(dst)
print(f"  {len(out)} splats, {os.path.getsize(dst) / 1e6:.0f} MB -> actual/{sid}_actual.splat; the model covers {(covered_now & piece).sum() / piece.sum():.0%} of the footprint, the rest is plain ground")

# top view
rgb = b[:, 24:27].astype(np.float32); w = alpha * np.minimum(sc[:, 1] * sc[:, 2], 4.0) + 1e-9
def top(sel):
    acc = np.zeros((n * n, 4)); s = sel & inside; np.add.at(acc, (ci * n + cj)[s], np.c_[rgb[s] * w[s, None], w[s]])
    return acc
ak = top(keep); ag = top(~keep)
pic = np.where(ak[:, 3:] > 1e-4, ak[:, :3] / np.maximum(ak[:, 3:], 1e-9), np.where(ag[:, 3:] > 1e-4, 0.35 * ag[:, :3] / np.maximum(ag[:, 3:], 1e-9) + np.array([60, 0, 0]), 20.0)).reshape(n, n, 3)
pic[binary_dilation(piece, iterations=1) & ~piece] = (255, 255, 255)
pic[binary_dilation(outer, iterations=1) & ~outer] = (255, 200, 0)   # (yellow: where the model has ground at all)
pic[water & ~piece] = pic[water & ~piece] * 0.5 + np.array([10, 40, 90])
m = int(min(H, max(np.abs(ys - H).max(), np.abs(xs - H).max()) + 40))
Image.fromarray(np.clip(pic[::-1][H - m:H + m, H - m:H + m], 0, 255).astype(np.uint8)).resize((1200, 1200), Image.NEAREST).save(
    os.path.join(WORK, "actual", f"{sid}_actual.jpg"), quality=88)
np.savez_compressed(os.path.join(WORK, "actual", f"{sid}_actual.npz"), piece=piece, good=good, half=H, radius=float(np.hypot(ys - H, xs - H).max()),
                    ground=ground.astype(np.float32), water=water, covered=covered_now & piece, drop=~keep, code=code, objects=objects, protected=protected,
                    outside=~(inside & binary_dilation(piece, iterations=2)[ci, cj]))

# the sea's maps for this cut
if has_sea:
    sea = os.path.join(WORK, "sea")
    drawn = fs["drawn"]
    # the footprint on the sea's grid
    fy, fx = np.mgrid[0:fn, 0:fn]
    pi_ = np.clip(((fy + 0.5) * fc - fh + H).astype(int), 0, n - 1); pj_ = np.clip(((fx + 0.5) * fc - fh + H).astype(int), 0, n - 1)
    foot = outer[pi_, pj_]
    # Land outside the footprint is either the mainland beyond the cut, which the viewer leaves as hazy ground, or
    # what was cut off in the sea: offshore rocks, and cells the shoreline map called land for the sea's own stray
    # splats. Pieces under 2000 m2 are the latter and count as sea (left as land they were blocky gaps in the water).
    lab, cnt = label(~drawn & ~foot)
    islets = np.zeros_like(drawn)
    if cnt:
        area = np.bincount(lab.ravel(), minlength=cnt + 1) * fc * fc
        small = area < 2000; small[0] = False
        islets = small[lab]
    # ... and so are the rest's cells with mostly sea around them (of the cells outside the footprint within 12 m,
    # over half sea; twice): the same stray cells in patches beside the mainland, which checkered the water by the
    # shore at Pirca del Rubio Mugre. (Calling every strip under 32 m wide sea made bays on the inland side.)
    for _ in range(2):
        sea_c = (drawn | islets).astype(np.float32); out_c = (~foot).astype(np.float32)
        share = uniform_filter(sea_c, 49) / np.maximum(uniform_filter(out_c, 49), 1e-3)
        islets |= ~drawn & ~foot & (share > 0.5)
    sea_now = drawn | islets
    sd = np.where(sea_now, distance_transform_edt(sea_now), -distance_transform_edt(~sea_now)) * fc
    shore = np.asarray(Image.open(os.path.join(sea, f"{sid}_shore.png")).convert("RGBA"))[::-1].copy()
    shore[..., 0] = np.clip(128 + 4 * sd, 0, 255)
    shore[..., 3] = np.where(sea_now | binary_dilation(foot, iterations=2), 255, 0)
    Image.fromarray(shore[::-1]).save(os.path.join(sea, f"{sid}_actual_shore.png"))
    photo = np.asarray(Image.open(os.path.join(sea, f"{sid}_sea_photo.png")).convert("RGBA"))[::-1].copy()
    pn = photo.shape[0]; info = json.load(open(os.path.join(sea, f"{sid}_shore.json"))); ph = info["photoHalf"]
    qy, qx = np.mgrid[0:pn, 0:pn]
    qi = np.clip((((qy + 0.5) / pn * 2 * ph - ph) + fh) / fc, 0, fn - 1).astype(int); qj = np.clip((((qx + 0.5) / pn * 2 * ph - ph) + fh) / fc, 0, fn - 1).astype(int)
    photo[..., 3] = np.where(islets[qi, qj], 0, photo[..., 3])
    Image.fromarray(photo[::-1]).save(os.path.join(sea, f"{sid}_actual_sea_photo.png"))
    for end in ("coast.png", "shore.json"):
        shutil.copyfile(os.path.join(sea, f"{sid}_{end}"), os.path.join(sea, f"{sid}_actual_{end}"))
    # The water's colour, without what is not water's: where the photos looked down through shallows at sand or weed
    # the map is warm (red over blue), and spread over the sea beside it that drew mustard patches by the shore.
    # Warm cells take the open sea's colour.
    wc = np.asarray(Image.open(os.path.join(sea, f"{sid}_sea_colour.png")).convert("RGB")).astype(np.float32)
    open_sea = np.array(info.get("deep") or [55, 100, 135], np.float32)
    warm = gaussian_filter(np.clip((wc[..., 0] - wc[..., 2] + 25) / 30, 0, 1), 2)[..., None]
    Image.fromarray(np.clip(wc * (1 - warm) + open_sea * warm, 0, 255).astype(np.uint8)).save(os.path.join(sea, f"{sid}_actual_sea_colour.png"))
    photo_warm = np.clip((photo[..., 0].astype(np.float32) - photo[..., 2] + 25) / 30, 0, 1) * (drawn | islets)[qi, qj]
    photo[..., 3] = (photo[..., 3] * (1 - photo_warm)).astype(np.uint8)
    # ... and the photos' water only by the shore, ending softly: full to 45 m out, none past 95 m, its edge feathered
    # over a few metres (its jagged pale edge against the plain sea showed from above)
    pa = photo[..., 3].astype(np.float32) * (1 - smooth((sd[qi, qj] - 45) / 50))
    photo[..., 3] = np.minimum(pa, gaussian_filter(pa, 14)).astype(np.uint8)
    Image.fromarray(photo[::-1]).save(os.path.join(sea, f"{sid}_actual_sea_photo.png"))
    print(f"  sea maps for the cut: {islets.sum() * fc * fc:.0f} m2 of cut rocks counted as sea")

# The terrain's maps of the cut (1 m cells, north up), for the viewer to draw the scene's terrain around the piece:
# <id>_actual_cut.png   R: metres inside the footprint's edge (128 + 4 per metre, outside below 128);
#                       G: the sea as the photos have it (no terrain there);
#                       B: how far to move the terrain up (128 + 6 per metre): under the footprint to 4 m below the
#                       model's ground, so it shows only through gaps; at the edge to the model's ground, easing back
#                       to its own height over 50 m. (At its own height it stood as a smooth dune beside the rocks
#                       wherever the 30 m elevation model is a few metres off.)
# <id>_actual_tint.png  the model's own colours seen from above, blurred, carried outward from the edge; alpha 1 inside,
#                       0.85 at the edge to 0 at 35 m. (Pale satellite sand against dark rock read as a slab laid beside the site.)
sd = np.where(piece, distance_transform_edt(piece), -distance_transform_edt(~piece))
dist_out, (ni2, nj2) = distance_transform_edt(~piece, return_indices=True)
cut = np.zeros((n, n, 4), np.uint8); cut[..., 0] = np.clip(128 + 4 * sd, 0, 255)
cut[..., 3] = np.where(covered_now & piece, 255, 250)   # (A: 255 where the model covers the ground, 250 where it is plain ground: the viewer's plants stand there)
if has_sea:
    # G: 255 the photos' sea; 200 shore within 28 m of it where the sea's surface carries the photos' own picture of
    # the ground (detailedSea.ts lays it under the land there): no terrain in either, the picture is the better ground
    sea1 = within & sea_now[wi, wj]
    pe = ((gx + 0.5 - H + ph) / (2 * ph) * pn).astype(int); pnn = ((gy + 0.5 - H + ph) / (2 * ph) * pn).astype(int)
    inphoto = (pe >= 0) & (pe < pn) & (pnn >= 0) & (pnn < pn)
    pictured = inphoto & (photo[np.clip(pnn, 0, pn - 1), np.clip(pe, 0, pn - 1), 3] > 128) & (distance_transform_edt(~sea1) < 28) & piece
    cut[..., 1] = np.where(sea1, 255, np.where(pictured, 200, 0))
# (4 m under the model's ground where the model covers it; flush with it, a hand lower, in the gaps the cleanup left:
# what no photo backed is drawn as plain ground in the model's colours, not as a pit)
disp = -(0.2 + 3.8 * np.clip(gaussian_filter(covered_now.astype(np.float32), 1.0) * 1.5 - 0.25, 0, 1)) * smooth((sd + 1) / 5)
found = sorted(glob.glob(os.path.join(WORK, "env", "*", f"{sid}_terrain.glb")))
if found:
    raw = open(found[0], "rb").read(); jl = struct.unpack("<I", raw[12:16])[0]; js = json.loads(raw[20:20 + jl]); bin0 = 20 + jl + 8
    pts = []
    for node in js["nodes"]:
        if "mesh" not in node: continue
        for prim in js["meshes"][node["mesh"]]["primitives"]:
            acc = js["accessors"][prim["attributes"]["POSITION"]]; bv = js["bufferViews"][acc["bufferView"]]
            off = bin0 + bv.get("byteOffset", 0) + acc.get("byteOffset", 0); stride = bv.get("byteStride") or 12
            arr = np.frombuffer(raw, np.uint8, acc["count"] * stride, off).reshape(-1, stride)[:, :12].copy().view(np.float32).reshape(-1, 3)
            pts.append((arr * np.array(node.get("scale", [1, 1, 1])) + np.array(node.get("translation", [0, 0, 0]))) / (k * 10) @ Rv)
    tv = np.concatenate(pts); tv = tv[np.hypot(tv[:, 0], tv[:, 1]) < 1.6 * H]
    tv = tv[np.unique((tv[:, :2] * 50).round().astype(np.int64), axis=0, return_index=True)[1]]
    terrain = LinearNDInterpolator(tv[:, :2], tv[:, 2])(gx + 0.5 - H, gy + 0.5 - H)
    terrain = np.where(np.isnan(terrain), ground, terrain)
    over_terrain = np.where(piece, ground - terrain, 0).astype(np.float32)
    part = gaussian_filter(piece.astype(np.float32), 4)
    over_terrain = np.clip(gaussian_filter(over_terrain, 4) / np.maximum(part, 1e-3), -15, 15)
    # ... and under the photos' sea the terrain goes 2 m below the water, the land around easing down to that shore.
    # (The 30 m elevation model has hillsides where the photos have coves: left out there, the rest of the hillside
    # hung over the water with the horizon under it.)
    known = piece.copy(); want = over_terrain.copy()
    if has_sea:
        sea1 = within & sea_now[wi, wj] & ~piece
        want = np.where(sea1, np.minimum(z0 - 2.0 - terrain, 0), want); known |= sea1
    dist_known, (ki, kj) = distance_transform_edt(~known, return_indices=True)
    disp += gaussian_filter(want[ki, kj] * smooth(1 - dist_known / 50), 2)
    inp = over_terrain[piece]
    print(f"  terrain ({os.path.relpath(found[0], WORK)}): the model's ground stands {np.percentile(inp, 5):+.1f} to {np.percentile(inp, 95):+.1f} m over it (5th to 95th percentile)")
else:
    print("  no terrain found for this scene: its map only lowers the terrain under the footprint")
cut[..., 2] = np.clip(128 + 6 * disp, 0, 255)
Image.fromarray(cut[::-1]).save(os.path.join(WORK, "sea", f"{sid}_actual_cut.png"))
# (the colours: of everything the model had lying at the ground's height there, the splats the cleanup took out
# included: where it left a gap, the plain ground is a soft picture from above of what was there. Taken from what
# was kept around the gap instead, bushes and rocks mixed in and the gaps were tan patches on Pozo Agua Dulce's white
# sand.)
al = top(inside & (np.abs(over) < 0.5) & (alpha > 0.3) & ~drop_sky & ~drop_surf)
seen = (al[:, 3].reshape(n, n) > 1e-4) & piece
colour = np.where(seen[..., None], al[:, :3].reshape(n, n, 3) / np.maximum(al[:, 3:].reshape(n, n, 1), 1e-9), 0)
dens = gaussian_filter(seen.astype(np.float32), 1.5)
colour = gaussian_filter(colour, (1.5, 1.5, 0)) / np.maximum(dens[..., None], 1e-3)
_, (ti, tj) = distance_transform_edt(dens < 0.15, return_indices=True)
colour = colour[ti, tj]
colour = np.where(piece[..., None], colour, gaussian_filter(gaussian_filter(colour, (4, 4, 0))[ni2, nj2], (8, 8, 0)))
# (35 m, not 70: around a dark rock on pale sand the longer reach was a dark stain on the land, seen from above)
tint = np.dstack([np.clip(colour, 0, 255), 255 * np.where(piece, 1.0, 0.85 * smooth(1 - dist_out / 35))]).astype(np.uint8)
Image.fromarray(tint[::-1]).save(os.path.join(WORK, "sea", f"{sid}_actual_tint.png"))
# for tools/splat_skirt.py: the terrain's own heights on the grid (the model's ground where there is no terrain file),
# the sea as drawn, the ground under the plants, and what the kept splats cover
np.savez_compressed(os.path.join(WORK, "actual", f"{sid}_actual_grid.npz"), terrain=(terrain if found else ground).astype(np.float32),
                    sea=(sea1 if has_sea else np.zeros((n, n), bool)), z0=(z0 if has_sea else -1e6), low=low.astype(np.float32),
                    ground=ground.astype(np.float32), covered=covered_now & piece, piece=piece, outer=outer, good=good, keep=keep)

"""The ground around and under a cut scene, made from the model itself: a fine mesh's heights and a picture from above.

Why: the app's terrain near a site is the 30 m elevation model with the drone photos' mosaic laid on it. Its picture
of the ground is displaced from the model's (rocks and paths drawn twice, side by side), and its mesh cannot follow
the model's ground, so wherever the model has a gap or fades at its edge a second, misaligned layer shows (23 Nov
2026: a double layer, visibly out of line). The skirt is the same ground as the model's, seen from above, on the model's own heights; whatever
the cut or the cleanup took out is still there as a picture lying on the ground, in place.

From the model without sky and sea (the input of splat_actual.py) and that tool's grids (actual/<id>_actual_grid.npz),
on the same 1 m grid:
- heights: the model's ground. Where the kept model covers a cell, the 25th percentile of its ground splats less
  0.15 m, so the skirt lies just under it; elsewhere the median. Under the sea as drawn, 1.5 m below sea level, so the
  shore's slope runs into the water. Over the outer 30 m of the model's reach the heights ease into the terrain's own.
- picture (--pixels square, default 4096): the model drawn straight down, top first: opaque splats under 6 m that are
  not sky-blue in the air nor more than --tall m over the ground. Gaps filled from beside them.
- alpha: 1 where the model has ground, fading to 0 over the outer 8 m of its reach (there the skirt lies on the
  terrain's own surface, a hand over it).
Writes sea/<id>_actual_skirt.jpg, _skirt_alpha.png, _skirt_height.bin (float32, rows south to north, metres over the
scene's centre) and _skirt.json; and rewrites the cut map's B (sea/<id>_actual_cut.png): the terrain goes 3 m under
the skirt wherever the skirt is solid, and stays where it is under its fading rim.

Usage: uvp tools/splat_skirt.py <scene id> [--pixels 4096] [--tall 3]
"""
import argparse
import json
import math
import os

import numba
import numpy as np
import pycolmap
from PIL import Image
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes, binary_opening, distance_transform_edt, gaussian_filter, grey_opening, label, minimum_filter

ap = argparse.ArgumentParser()
ap.add_argument("scene_id"); ap.add_argument("--pixels", type=int, default=4096); ap.add_argument("--tall", type=float, default=3.0)
a = ap.parse_args()
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sid = a.scene_id
cfg = json.load(open(os.path.join(WORK, "scenes.json")))[sid]
g = np.load(os.path.join(WORK, "actual", f"{sid}_actual_grid.npz"))
sup = np.load(os.path.join(WORK, "actual", f"{sid}_support.npz"))
src = os.path.join(WORK, str(sup["splat"]))
n = g["ground"].shape[0]; H = n // 2
k = 0.8 / cfg["diameter"]
b = np.fromfile(src, dtype=np.uint8).reshape(-1, 32)
h = math.radians(cfg["heading"])
Rv = np.array([[math.cos(h), 0, math.sin(h)], [0, 1, 0], [-math.sin(h), 0, math.cos(h)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
enu = (b[:, :12].copy().view(np.float32).reshape(-1, 3) / k @ Rv).astype(np.float64)
sig = (b[:, 12:24].copy().view(np.float32).reshape(-1, 3) / k).astype(np.float64)
q = (b[:, 28:32].astype(np.float64) - 128) / 128; q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
w, x, y, z = q.T
R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
              np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
              np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)
axes = np.einsum("ij,njk->nik", Rv.T, R)
cov = np.einsum("nik,nk,njk->nij", axes, sig ** 2, axes)
size = 4 * sig.max(1); alpha = b[:, 27] / 255.0; rgb = b[:, 24:27].astype(np.float64)
inside = (np.abs(enu[:, 0]) < H) & (np.abs(enu[:, 1]) < H)
ci = np.clip((enu[:, 1] + H).astype(int), 0, n - 1); cj = np.clip((enu[:, 0] + H).astype(int), 0, n - 1)
ground = g["ground"]; over = enu[:, 2] - ground[ci, cj]; rs = np.hypot(enu[:, 0], enu[:, 1])
sea = g["sea"]; z0 = float(g["z0"]); terrain = g["terrain"]; covered = g["covered"]
smooth = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))

# what counts as ground to draw and to measure
blue = (rgb[:, 2] > rgb[:, 0] + 20) & (rgb[:, 2] >= rgb[:, 1] - 5) & (rgb.sum(1) > 330)
piece = g["piece"]
in_piece = binary_dilation(piece, iterations=3)[ci, cj]
# (outside the footprint nothing that stands: cut houses were painted flat on the ground, as smears)
draw = inside & (alpha > 0.15) & (size < 6.0) & ~(blue & (over > 1.0)) & (over < np.where(in_piece, a.tall + rs / 100, 0.7)) & (over > -8.0)

# (and nothing the cleanup took for sky, surf, haze or a floater: surf splats over the water stood in the skirt as
# smooth white hills on the sea at Pozo Agua Dulce)
code = np.load(os.path.join(WORK, "actual", f"{sid}_actual.npz"))["code"]
draw &= ~np.isin(code, (1, 2, 5, 7, 8, 9))

# 1. where the model has ground at all: cells its opaque splats hide, specks and pinholes aside
area = 0.4 * np.sort(4 * sig, axis=1)[:, 1] * size
hide = np.bincount((ci * n + cj)[draw & (alpha > 0.3)], weights=(alpha * area)[draw & (alpha > 0.3)], minlength=n * n).reshape(n, n)
has = (1 - np.exp(-gaussian_filter(hide, 0.7))) > 0.5
has = binary_opening(binary_closing(has, np.ones((5, 5), bool)), np.ones((3, 3), bool)) & ~sea
lab, cnt = label(has)
if cnt:
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    has = (sizes >= 60)[lab]   # (clumps under 60 m2 far out are not ground to stand a mesh on)
# (no holes: a house's roof or a rock's top left out of the drawing is still ground to the mesh; a first version let the
# terrain show through them as round dark patches)
yy_, xx_ = np.ogrid[-4:5, -4:5]
has = binary_fill_holes(binary_closing(np.pad(has | sea, 5), (yy_ * yy_ + xx_ * xx_) <= 16))[5:-5, 5:-5] & ~sea
# (no further than 25 m past the footprint: beyond, the model's ground from above is smears, and the terrain has no
# splats over it to disagree with)
has &= distance_transform_edt(~g["outer"]) < 25
# (and always under the kept model and 6 m around it: at Cactus the skirt's own measure of ground was smaller than the
# kept model, and the app's terrain stood over the model's edge instead, up to 1.1 m)
has |= binary_dilation(covered, iterations=6) & ~sea
reach = has | sea   # (the sea joins: the skirt runs to the water and under it)
dist_in = distance_transform_edt(has | binary_dilation(sea, iterations=3))   # metres inside the land-side edge
dist_in = np.where(sea, np.maximum(dist_in, 40), dist_in)

# 2. heights
# The lowest surface of each cell (5th percentile of its opaque splats), not its ground's median: at a cliff's foot the
# median is half-way up the face, and a mesh there stood in front of the rock as a pale ramp.
# (the 1st percentile, without what the cleanup found underground: under an overhang the floor's splats are a few
# among thousands of the rock's, the 5th percentile lay in the rock, and the mesh crossed the mouth of the shelter at
# Pirca del chango Amaro as a blurred sheet: "the inner part of the pirca ... covered by a layer of the mesh")
# (and with everything the kept model has, however far under its cell's ground: at a cliff the cell's ground is the
# top and the kept face goes 30 m down; the check at the end found the skirt 31 m over it at Pirca Caleta Ardiles 1)
sel = (draw | (g["keep"] & inside)) & (alpha > 0.3) & (code != 4)
order = np.argsort((ci * n + cj)[sel], kind="stable"); cell = (ci * n + cj)[sel][order]
first = np.r_[0, np.flatnonzero(np.diff(cell)) + 1]
p5 = np.full(n * n, np.nan); p5[cell[first]] = [np.percentile(c, 1) for c in np.split(enu[sel, 2][order], first[1:])]
p5 = p5.reshape(n, n)
_, (ni, nj) = distance_transform_edt(np.isnan(p5), return_indices=True)
p5 = np.minimum(p5[ni, nj], ground)
# Under the kept model and for 2 m around it, the lowest of the cells around less 0.15 m: the mesh runs straight
# from one cell's middle to the next and must stay inside the rock. Further off, the ground itself.
near = binary_dilation(covered, iterations=2)
inner = minimum_filter(p5, 3) - 0.15
# (Away from the kept model, the ground's smooth base: its lowest surface with every bump under 9 m across taken off,
# eased in over 2 to 8 m from the kept model. On the cells' own heights, each rock and clump the model has out there
# became a smooth mound with the ground's picture stretched over it, like a pimple, 24 Nov.)
base = gaussian_filter(grey_opening(np.minimum(p5, ground), size=(9, 9)), 2.0)
# (from 2 m outside it, fully by 4 m: eased in over 6 m, a 5 m clump in a gap of the kept model stayed a peak on
# Meteorito's skyline)
away = smooth((distance_transform_edt(~covered) - 2) / 2)
height = np.where(near, inner, ground * (1 - away) + base * away)
height = gaussian_filter(height, 0.8)
height = np.where(near, np.minimum(height, inner + 0.05), height)   # (smoothing must not lift it into the model)
if sea.any():
    under = z0 - 1.5
    shore = gaussian_filter(np.where(sea, under, height), 0.9)
    height = np.where(sea | (distance_transform_edt(~sea) < 2.5), np.minimum(shore, np.where(sea, under + 0.9, height)), height)
# (eased into the terrain's heights toward its rim, but never under the kept model or within 2 m of it: the rim ran
# 22 m west of the pirca at Pirca del chango Amaro, the surface under the model there was a quarter terrain, and it
# crossed the shelter's mouth 1.8 m over the floor)
ease = np.maximum(smooth((dist_in - 8) / 22), 1 - smooth((distance_transform_edt(~covered) - 2) / 10))
height = np.where(reach, (terrain + 0.1) * (1 - ease) + height * ease, terrain)
# (fading into the terrain over its outer 16 m)
alpha_map = np.where(sea & ~binary_dilation(has, iterations=3), 0.0, smooth(dist_in / 16)) * reach

# 3. the picture
@numba.njit(cache=True)
def paint(us, vs, zs, ca, cb, cc, rad, op, rgb, P):
    order = np.argsort(-zs)   # top first
    T = np.ones((P, P), np.float32); img = np.zeros((P, P, 3), np.float32)
    for o in order:
        u = us[o]; v = vs[o]; r = rad[o]; iu = int(u); iv = int(v)
        for yy in range(max(0, iv - r), min(P, iv + r + 1)):
            dy = yy + 0.5 - v
            for xx in range(max(0, iu - r), min(P, iu + r + 1)):
                dx = xx + 0.5 - u
                pw = -0.5 * (ca[o] * dx * dx + cc[o] * dy * dy) - cb[o] * dx * dy
                if pw < -4.5: continue
                al = op[o] * math.exp(pw)
                if al < 0.004: continue
                if al > 0.99: al = 0.99
                t = T[yy, xx]
                if t < 0.004: continue
                wgt = al * t
                img[yy, xx, 0] += wgt * rgb[o, 0]; img[yy, xx, 1] += wgt * rgb[o, 1]; img[yy, xx, 2] += wgt * rgb[o, 2]
                T[yy, xx] = t * (1.0 - al)
    return img, T

P = a.pixels; px = P / (2.0 * H)   # pixels per metre
d = np.flatnonzero(draw)
sxx = cov[d, 0, 0] * px * px + 0.3; syy = cov[d, 1, 1] * px * px + 0.3; sxy = -cov[d, 0, 1] * px * px   # (v runs south: north is up in the picture)
det = np.maximum(sxx * syy - sxy * sxy, 1e-9)
img, T = paint((enu[d, 0] + H) * px, (H - enu[d, 1]) * px, enu[d, 2], syy / det, -sxy / det, sxx / det,
               np.minimum(np.ceil(3 * np.sqrt(np.maximum(sxx, syy))), 64).astype(np.int32), alpha[d], rgb[d], P)
got = 1 - T
colour = img / np.maximum(got, 1e-3)[..., None]
solid = got > 0.6
# gaps take the colours beside them, from near to far (blurs of growing width; the nearest pixel alone made polygons)
wgt = np.clip((got - 0.3) / 0.5, 0, 1).astype(np.float32)
picture = colour * wgt[..., None]; have = wgt.copy()
for sigma in (1.5, 4, 10):
    dens = gaussian_filter(wgt, sigma)
    blur = gaussian_filter(colour * wgt[..., None], (sigma, sigma, 0)) / np.maximum(dens, 1e-4)[..., None]
    take = np.clip(dens / 0.05, 0, 1) * (1 - have)
    picture += blur * take[..., None]; have += take
q4 = P // 4
cq = (colour * wgt[..., None]).reshape(q4, 4, q4, 4, 3).mean((1, 3)); wq = wgt.reshape(q4, 4, q4, 4).mean((1, 3))
for sigma in (6, 16, 48):
    dens = gaussian_filter(wq, sigma)
    blur = gaussian_filter(cq, (sigma, sigma, 0)) / np.maximum(dens, 1e-5)[..., None]
    up = np.asarray(Image.fromarray(np.clip(blur, 0, 255).astype(np.uint8)).resize((P, P), Image.BILINEAR)).astype(np.float32)
    dens_up = np.asarray(Image.fromarray((np.clip(dens / 0.02, 0, 1) * 255).astype(np.uint8)).resize((P, P), Image.BILINEAR)).astype(np.float32) / 255
    take = dens_up * (1 - have)
    picture += up * take[..., None]; have += take
picture /= np.maximum(have, 1e-3)[..., None]
# The photos themselves, where they looked down at this ground: each pixel of the skirt takes the median colour of the
# (up to) five steepest photos that have it in frame (from 15 degrees down, within 250 m). Sharper than the model's
# top view wherever the model is poor, which is exactly where the skirt shows; and what stands (a house, a rock) falls
# on different ground in each photo, so the median leaves it out instead of painting it flat.
rec = pycolmap.Reconstruction(os.path.join(WORK, cfg["source"], "dataset", "sparse", "0")); centre = np.array(cfg["center"])
alpha_up = np.asarray(Image.fromarray((np.clip(alpha_map, 0, 1)[::-1] * 255).astype(np.uint8)).resize((P, P), Image.BILINEAR))
hei_up = np.asarray(Image.fromarray(height[::-1].astype(np.float32)).resize((P, P), Image.BILINEAR))
rows_, cols_ = np.nonzero(alpha_up > 0)
pts = np.stack([(cols_ + 0.5) / px - H, H - (rows_ + 0.5) / px, hei_up[rows_, cols_]], 1).astype(np.float32)
K = 5; M = len(pts)
best = np.full((M, K), -1.0, np.float32); cols5 = np.zeros((M, K, 3), np.uint8)
WI = 1200; used = 0
for im in sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name):
    cam = rec.cameras[im.camera_id]
    Rt = im.cam_from_world().matrix() if callable(im.cam_from_world) else im.cam_from_world.matrix()
    Rc = Rt[:, :3].astype(np.float32); tc = (Rt[:, 3] + Rt[:, :3] @ centre).astype(np.float32)
    sc_ = WI / cam.width; fx, fy, cx, cy = [float(v) * sc_ for v in cam.params[:4]]; HI = int(round(cam.height * sc_))
    c = pts @ Rc.T + tc
    zc = np.maximum(c[:, 2], 1e-3)
    u = fx * c[:, 0] / zc + cx; v = fy * c[:, 1] / zc + cy
    eye = -(Rc.T @ tc); d = pts - eye; dist = np.linalg.norm(d, axis=1)
    sin_el = -d[:, 2] / dist
    ok = (c[:, 2] > 1) & (u > 2) & (u < WI - 3) & (v > 2) & (v < HI - 3) & (sin_el > 0.26) & (dist < 250)
    if ok.sum() < 100: continue
    used += 1
    img = np.asarray(Image.open(os.path.join(WORK, cfg["source"], "dataset", "images", im.name)).convert("RGB").resize((WI, HI), Image.BILINEAR))
    idx = np.flatnonzero(ok)
    score = (sin_el[idx] * np.minimum(1.0, 80.0 / dist[idx])).astype(np.float32)
    colr = img[v[idx].astype(int), u[idx].astype(int)]
    for r in range(K):   # insert into the five best
        swap = score > best[idx, r]
        if not swap.any(): break
        ts_ = best[idx, r].copy(); tc_ = cols5[idx, r].copy()
        best[idx[swap], r] = score[swap]; cols5[idx[swap], r] = colr[swap]
        score = np.where(swap, ts_, score); colr = np.where(swap[:, None], tc_, colr)
count = (best > 0).sum(1)
vals = np.where((best > 0)[..., None], cols5.astype(np.float32), np.nan)
with np.errstate(all="ignore"): med = np.nanmedian(vals, axis=1)
wphoto = np.clip((count - 1) / 2.0, 0, 1).astype(np.float32)
sel_ = wphoto > 0
picture[rows_[sel_], cols_[sel_]] = picture[rows_[sel_], cols_[sel_]] * (1 - wphoto[sel_, None]) + med[sel_] * wphoto[sel_, None]
# By the sea, where neither the photos nor the model say what the ground is (between the shore's rocks), no skirt:
# the sea shows there. (Filled from beside, those places were grey and pink smudges on the water.)
known = np.zeros((P, P), np.float32); known[rows_[sel_], cols_[sel_]] = 1
known = np.maximum(known, (got > 0.3).astype(np.float32))
bs = P // n
known_cell = known[:bs * n, :bs * n].reshape(n, bs, n, bs).mean((1, 3))[::-1] if bs >= 1 else np.ones((n, n))
if sea.any():
    # (only at the water's own height: on higher ground it opened blue holes in the land at Meteorito)
    unknown = (gaussian_filter(known_cell, 1.0) < 0.35) & (distance_transform_edt(~sea) < 20) & ~covered & (height < z0 + 1.0)
    # (and only where such ground touches the sea: cut off from it, it was a blue pond in the land)
    lab_u, cnt_u = label(unknown | sea)
    touch = np.zeros(cnt_u + 1, bool); touch[np.unique(lab_u[sea])] = True; touch[0] = False
    unknown &= touch[lab_u]
    alpha_map = alpha_map * (1 - np.clip(gaussian_filter(unknown.astype(np.float32), 1.0) * 2, 0, 1))
print(f"{sid}: photos on the skirt: {used} photos, {sel_.mean():.0%} of its pixels from them (median of up to {K})")
del vals, cols5, best
# On steep ground a picture from above is stretched down the face into streaks: there it goes soft, so a rock's side
# left bare by the model is a plain rock-coloured face and not a curtain of lines
gy_, gx_ = np.gradient(height)
steep = smooth((np.hypot(gy_, gx_) - 0.8) / 1.2).astype(np.float32)
steep_up = np.asarray(Image.fromarray((gaussian_filter(steep, 1.0)[::-1] * 255).astype(np.uint8)).resize((P, P), Image.BILINEAR)).astype(np.float32)[..., None] / 255
picture = picture * (1 - 0.9 * steep_up) + gaussian_filter(picture, (10, 10, 0)) * (0.9 * steep_up)

sea_dir = os.path.join(WORK, "sea")
# The terrain beyond takes the skirt's colours at its rim, fading out over 160 m (sea/<id>_actual_tint.png, which the
# viewer mixes into the terrain's own): seen from above, the photos' ground was a dark patch on the satellite's pale
# sand. The rim's colours only, widely blurred: carried from the whole skirt, a dark rock stained the land around it.
bs_ = P // n
cellcol = picture[:bs_ * n, :bs_ * n].reshape(n, bs_, n, bs_, 3).mean((1, 3))[::-1]
rim = has & (dist_in < 30) & ~sea
if rim.sum() > 50:
    wr = gaussian_filter(rim.astype(np.float32), 12)
    rimcol = gaussian_filter(np.where(rim[..., None], cellcol, 0), (12, 12, 0)) / np.maximum(wr, 1e-4)[..., None]
    dist_rim, (ri, rj) = distance_transform_edt(wr < 0.05, return_indices=True)
    rimcol = gaussian_filter(rimcol[ri, rj], (10, 10, 0))
    dist_out_ = distance_transform_edt(~(has | sea))
    ta = np.where(has, 1.0, smooth(1 - dist_out_ / 160)) * ~sea
    # ... and not over the sea of the elevation model either (sea/<id>_actual_coast.png, 128 + metres/4, sea above 128):
    # the app's terrain has low hills offshore from the model's surf, which its satellite picture leaves sea-blue;
    # tinted with Pozo Agua Dulce's white sand they stood on the horizon as white hills.
    coast_png = os.path.join(sea_dir, f"{sid}_actual_coast.png")
    if os.path.exists(coast_png):
        cm = np.asarray(Image.open(coast_png).convert("L")).astype(np.float32)[::-1]
        far = float(json.load(open(os.path.join(sea_dir, f"{sid}_actual_shore.json")))["far"]); cw = cm.shape[0]
        gy_c, gx_c = np.mgrid[0:n, 0:n]
        ui = np.clip(((gx_c + 0.5 - H + far) / (2 * far) * cw).astype(int), 0, cw - 1); vi = np.clip(((gy_c + 0.5 - H + far) / (2 * far) * cw).astype(int), 0, cw - 1)
        dem_land = gaussian_filter((cm[vi, ui] <= 128).astype(np.float32), 6)
        ta = np.where(has, ta, ta * np.clip(dem_land * 2 - 1, 0, 1))
    Image.fromarray(np.dstack([np.clip(rimcol, 0, 255), 255 * np.clip(ta, 0, 1)]).astype(np.uint8)[::-1]).save(os.path.join(sea_dir, f"{sid}_actual_tint.png"))
Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8)).save(os.path.join(sea_dir, f"{sid}_actual_skirt.jpg"), quality=90)
Image.fromarray((np.clip(alpha_map, 0, 1) * 255).astype(np.uint8)[::-1]).save(os.path.join(sea_dir, f"{sid}_actual_skirt_alpha.png"))
height.astype("<f4").tofile(os.path.join(sea_dir, f"{sid}_actual_skirt_height.bin"))
json.dump({"half": H, "cells": n, "pixels": P, "note": "heights: float32, rows south to north, metres over the scene's centre; picture and alpha: north up"},
          open(os.path.join(sea_dir, f"{sid}_actual_skirt.json"), "w"))
# the terrain goes under it
cut_path = os.path.join(sea_dir, f"{sid}_actual_cut.png")
cut = np.asarray(Image.open(cut_path).convert("RGBA"))[::-1].copy()
solid_skirt = smooth((dist_in - 8) / 10) * reach
# The terrain under the skirt: 3 m under it where it is solid, 0.2 m under it at its fading rim (up or down, so the
# two meet there), and beyond the rim back to its own height over 40 m.
within_skirt = alpha_map > 0.02
want = height - (0.2 + 2.8 * solid_skirt) - terrain
dist_o, (oi, oj) = distance_transform_edt(~within_skirt, return_indices=True)
lift = np.where(within_skirt, want, np.clip(want[oi, oj], -8, 8) * smooth(1 - dist_o / 40))
if sea.any(): lift = np.where(sea, np.minimum(lift, z0 - 2.0 - terrain), lift)
# (smoothed to the terrain mesh's own coarseness, 6 m, but never above the skirt where it is solid: with a finer map
# the mesh's corners caught single values and stood as grey peaks on Meteorito's skyline)
lift = np.where(solid_skirt > 0.5, np.minimum(gaussian_filter(lift, 6.0), gaussian_filter(lift, 2.0)), gaussian_filter(lift, 6.0))
# (the app's terrain mesh is coarse: where the skirt is solid all around, lower it more than needed rather than have a
# corner of it show)
deep = gaussian_filter(solid_skirt, 6.0) > 0.98
lift = np.where(deep, np.minimum(lift, height - 6.0 - terrain), lift)
cut[..., 2] = np.clip(128 + 6 * lift, 0, 255)
Image.fromarray(cut[::-1]).save(cut_path)
# The check for "a layer of the mesh over the splat": in no cell may the skirt stand over the lowest surface (2nd
# percentile) of the kept model's opaque splats.
kk = g["keep"] & inside & (alpha > 0.3)
okey = (ci * n + cj)[kk]; oo = np.argsort(okey, kind="stable"); okey = okey[oo]; of = np.r_[0, np.flatnonzero(np.diff(okey)) + 1]
low2 = np.array([np.percentile(c, 2) for c in np.split(enu[kk, 2][oo], of[1:])]); many = np.diff(np.r_[of, len(okey)]) > 20
above = (height.ravel()[okey[of]] - low2)[many]
print(f"{sid}: check: the skirt stands over the kept model's lowest surface by more than 0.1 m in {int((above > 0.1).sum())} of {int(many.sum())} cells (worst {above.max():+.2f} m)" + ("" if (above > 0.1).mean() < 0.002 else "  <-- LOOK: a layer of mesh over the splats"))
print(f"{sid}: skirt over {int(has.sum())} m2 of the model's ground (the kept model covers {int(covered.sum())} m2 of it), {int((alpha_map > 0.5).sum())} m2 drawn; "
      f"picture {P} px ({100 / px:.1f} cm), {solid.mean():.0%} of it from the model directly; heights {height[alpha_map > 0.5].min():.1f} to {height[alpha_map > 0.5].max():.1f} m -> sea/{sid}_actual_skirt.*")

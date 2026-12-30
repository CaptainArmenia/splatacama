"""How much of each splat the photos saw: the measure behind the cleanup of a scene ("Actual", splat_actual.py).

A trained model is only pinned down where photos looked. A splat the photos saw face-on is where and what the photos
say; one they saw only edge-on, or through a gap, or in one photo alone, was free to become anything: a needle
pointing at the cameras, a blade in the air, a spark over the surf. From the cameras it is nearly invisible; from the
side, where a visitor stands, it is a feather on the skyline.

For every splat and every photo: the splat's cross-section as that photo sees it (the area of its ellipsoid
perpendicular to the line of sight, m2) times how clear the line of sight is (the transmittance a little in front of the
splat at its centre, from drawing the whole model into that photo's camera, front to back). `support` is the third largest
of those over all photos, so one or two photos don't make a splat real. `expose` is the largest cross-section it can
show a visitor: over level and downward lines of sight (10 degrees up to 40 down), all the way round.
`support / expose` near 1: the photos saw what a visitor will see. Near 0: the visitor sees what no photo did.

And colour: a splat of the real scene has its colour in every photo that sees it clear. One made to explain what moved
between photos (surf, its foam thrown up as white sparks over the rocks) or what was never there (a patch of sky
hanging over the ground) has it in the photos it was made for and not in the others. `clear`: in how many photos the
line of sight is more than half clear; `agree`: in how many of those the photo's colour there is within --colour of the
splat's.

(Recorded, not used: on gravel a splat is one pebble and the photo's pixel is the average of many, so good ground
disagrees as often as junk does.)

And how many photos, from how far apart: a rock's far top seen clear by four photos taken side by side was painted
with a few needles that look right from those four and like feathers from anywhere else. `spread` is the
root-mean-square angle (radians) between the lines of sight of the photos that see the splat clear and their mean.

Writes actual/<id>_support.npz, arrays in the order of the splat file: support, best (the largest), expose, views (in how
many photos the splat's centre was in the frame), clear, agree, spread.
With --render N it also draws N photos' views of the model (and of the model without the splats named in --drop, an
npz with a boolean `drop`) beside the photos, as a check that the cameras are right and of what a cleanup changes
from the photos' side: actual/<id>_support_views.jpg and the mean absolute difference per view.

Usage: uvp tools/photo_support.py <scene id> [--splat file] [--width 500] [--render 6] [--drop file.npz]
"""
import argparse
import json
import math
import os

import numba
import numpy as np
import pycolmap
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("scene_id"); ap.add_argument("--splat"); ap.add_argument("--width", type=int, default=500)
ap.add_argument("--colour", type=float, default=45.0, help="how far a splat's colour may be from a photo's and still agree with it (0-255, mean over red, green, blue)")
ap.add_argument("--holes", help="a cleanup's npz (splat_actual.py): find what it took that the photos saw as a surface, write <out or actual/<id>_restore.npz>")
ap.add_argument("--hole-views", type=int, default=16)   # (at 8 the feathers on a skyline came back: a few photos see them clear against the sky, and the sky behind them is "open")
ap.add_argument("--render", type=int, default=0); ap.add_argument("--drop"); ap.add_argument("--out")
a = ap.parse_args()
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sid = a.scene_id
cfg = json.load(open(os.path.join(WORK, "scenes.json")))[sid]
src = a.splat
if not src:
    src = os.path.join(WORK, "splat_nosky", f"{sid}_shore.splat")
    if not (os.path.exists(src) and os.path.exists(os.path.join(WORK, "sea", f"{sid}_shore.npz"))):
        src = os.path.join(WORK, "splat_nosky", f"{sid}_nosky.splat")
os.makedirs(os.path.join(WORK, "actual"), exist_ok=True)

# the splats, in metres east, north, up from the scene's centre
k = 0.8 / cfg["diameter"]
b = np.fromfile(src, dtype=np.uint8).reshape(-1, 32)
h = math.radians(cfg["heading"])
Rv = np.array([[math.cos(h), 0, math.sin(h)], [0, 1, 0], [-math.sin(h), 0, math.cos(h)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
enu = (b[:, :12].copy().view(np.float32).reshape(-1, 3) / k @ Rv).astype(np.float64)
sig = (b[:, 12:24].copy().view(np.float32).reshape(-1, 3) / k).astype(np.float64)   # standard deviations along the axes
q = (b[:, 28:32].astype(np.float64) - 128) / 128; q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
w, x, y, z = q.T
R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
              np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
              np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)   # viewer frame, columns = axes
axes = np.einsum("ij,njk->nik", Rv.T, R)   # the axes east, north, up (columns)
cov = np.einsum("nik,nk,njk->nij", axes, sig ** 2, axes)
# (the cross-section perpendicular to d is pi * sqrt(d' adj(cov) d), adj = det * inverse)
s1, s2, s3 = sig.T
adj = np.einsum("nik,nk,njk->nij", axes, np.stack([(s2 * s3) ** 2, (s1 * s3) ** 2, (s1 * s2) ** 2], 1), axes)
cov6 = np.ascontiguousarray(np.stack([cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2]], 1))
adj6 = np.ascontiguousarray(np.stack([adj[:, 0, 0], adj[:, 0, 1], adj[:, 0, 2], adj[:, 1, 1], adj[:, 1, 2], adj[:, 2, 2]], 1))
opacity = b[:, 27].astype(np.float64) / 255
rgb = b[:, 24:27].astype(np.float64)
N = len(b)
del R, axes, cov, adj

# the photos' cameras
model = os.path.join(WORK, cfg["source"], "dataset")
rec = pycolmap.Reconstruction(os.path.join(model, "sparse", "0"))
centre = np.array(cfg["center"])
images = sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name)
cams = []
for im in images:
    cam = rec.cameras[im.camera_id]
    Rt = im.cam_from_world().matrix() if callable(im.cam_from_world) else im.cam_from_world.matrix()
    s = a.width / cam.width
    fx, fy, cx, cy = cam.params[:4]
    cams.append((Rt[:, :3], Rt[:, 3] + Rt[:, :3] @ centre, fx * s, fy * s, cx * s, cy * s, a.width, int(round(cam.height * s))))
V = len(cams)
Rs = np.ascontiguousarray(np.array([c[0] for c in cams])); ts = np.ascontiguousarray(np.array([c[1] for c in cams]))
intr = np.ascontiguousarray(np.array([c[2:6] for c in cams])); W = cams[0][6]; H = max(c[7] for c in cams)


@numba.njit(cache=True)
def paint(o, sel, us, vs, rad, ca, cb, cc, opacity, rgb, T, img, W, H, want_image):
    i = sel[o]; u = us[o]; v = vs[o]; r = rad[o]
    iu = int(u); iv = int(v)
    op = opacity[i]
    for yy in range(max(0, iv - r), min(H, iv + r + 1)):
        ddy = yy + 0.5 - v
        for xx in range(max(0, iu - r), min(W, iu + r + 1)):
            ddx = xx + 0.5 - u
            p = -0.5 * (ca[o] * ddx * ddx + cc[o] * ddy * ddy) - cb[o] * ddx * ddy
            if p < -4.5: continue
            al = op * math.exp(p)
            if al < 0.004: continue
            if al > 0.99: al = 0.99
            t = T[yy, xx]
            if t < 0.003: continue
            if want_image:
                wgt = al * t
                img[yy, xx, 0] += wgt * rgb[i, 0]; img[yy, xx, 1] += wgt * rgb[i, 1]; img[yy, xx, 2] += wgt * rgb[i, 2]
            T[yy, xx] = t * (1.0 - al)


@numba.njit(cache=True)
def draw(enu, cov6, adj6, opacity, rgb, keep, Rc, tc, fx, fy, cx, cy, W, H, want_image, photo):
    """One camera: the model drawn front to back. Returns per splat the clear share of the line of sight to its centre
    times its cross-section from there (0 out of frame), and the image if asked."""
    n = enu.shape[0]
    depth = np.empty(n, np.float32); us = np.empty(n, np.float32); vs = np.empty(n, np.float32)
    ca = np.empty(n, np.float32); cb = np.empty(n, np.float32); cc = np.empty(n, np.float32); rad = np.empty(n, np.int32)
    sel = np.empty(n, np.int64); m = 0
    for i in range(n):
        if not keep[i]: continue
        px = Rc[0, 0] * enu[i, 0] + Rc[0, 1] * enu[i, 1] + Rc[0, 2] * enu[i, 2] + tc[0]
        py = Rc[1, 0] * enu[i, 0] + Rc[1, 1] * enu[i, 1] + Rc[1, 2] * enu[i, 2] + tc[1]
        pz = Rc[2, 0] * enu[i, 0] + Rc[2, 1] * enu[i, 1] + Rc[2, 2] * enu[i, 2] + tc[2]
        if pz < 0.3: continue
        u = fx * px / pz + cx; v = fy * py / pz + cy
        if u < -60 or u > W + 60 or v < -60 or v > H + 60: continue
        # the covariance on the image: J Rc cov Rc' J' + 0.3
        j00 = fx / pz; j02 = -fx * px / (pz * pz); j11 = fy / pz; j12 = -fy * py / (pz * pz)
        m0 = j00 * Rc[0, 0] + j02 * Rc[2, 0]; m1 = j00 * Rc[0, 1] + j02 * Rc[2, 1]; m2 = j00 * Rc[0, 2] + j02 * Rc[2, 2]
        n0 = j11 * Rc[1, 0] + j12 * Rc[2, 0]; n1 = j11 * Rc[1, 1] + j12 * Rc[2, 1]; n2 = j11 * Rc[1, 2] + j12 * Rc[2, 2]
        c00, c01, c02, c11, c12, c22 = cov6[i, 0], cov6[i, 1], cov6[i, 2], cov6[i, 3], cov6[i, 4], cov6[i, 5]
        t0 = c00 * m0 + c01 * m1 + c02 * m2; t1 = c01 * m0 + c11 * m1 + c12 * m2; t2 = c02 * m0 + c12 * m1 + c22 * m2
        sxx = m0 * t0 + m1 * t1 + m2 * t2 + 0.3
        sxy = n0 * t0 + n1 * t1 + n2 * t2
        t0 = c00 * n0 + c01 * n1 + c02 * n2; t1 = c01 * n0 + c11 * n1 + c12 * n2; t2 = c02 * n0 + c12 * n1 + c22 * n2
        syy = n0 * t0 + n1 * t1 + n2 * t2 + 0.3
        det = sxx * syy - sxy * sxy
        if det <= 1e-9: continue
        r = int(math.ceil(3.0 * math.sqrt(max(sxx, syy))))
        if r > 96: r = 96
        if u + r < 0 or u - r >= W or v + r < 0 or v - r >= H: continue
        sel[m] = i; depth[m] = pz; us[m] = u; vs[m] = v; ca[m] = syy / det; cb[m] = -sxy / det; cc[m] = sxx / det; rad[m] = r
        m += 1
    order = np.argsort(depth[:m])
    T = np.ones((H, W), np.float32)
    img = np.zeros((H, W, 3), np.float32)
    seen = np.zeros(n, np.float32)
    off = np.full(n, -1.0, np.float32)   # how far the splat's colour is from the photo's there, where the photo sees it clear
    eye = -(Rc.T @ tc)
    # The line of sight counts as clear when it is clear to a little in front of the splat (0.3 m and a hundredth of
    # the distance): a surface is many splats deep, and each of them has the others in front of it. So the drawing
    # runs behind the measuring by that much.
    j = 0
    for kk in range(m):
        o = order[kk]
        limit = depth[o] - (0.3 + 0.01 * depth[o])
        while j < m and depth[order[j]] < limit:
            paint(order[j], sel, us, vs, rad, ca, cb, cc, opacity, rgb, T, img, W, H, want_image)
            j += 1
        i = sel[o]; u = us[o]; v = vs[o]
        iu = int(u); iv = int(v)
        if 0 <= iu < W and 0 <= iv < H and u >= 0 and v >= 0:
            dx = enu[i, 0] - eye[0]; dy = enu[i, 1] - eye[1]; dz = enu[i, 2] - eye[2]
            dn = math.sqrt(dx * dx + dy * dy + dz * dz); dx /= dn; dy /= dn; dz /= dn
            sq = (adj6[i, 0] * dx * dx + adj6[i, 3] * dy * dy + adj6[i, 5] * dz * dz
                  + 2 * (adj6[i, 1] * dx * dy + adj6[i, 2] * dx * dz + adj6[i, 4] * dy * dz))
            seen[i] = T[iv, iu] * math.pi * math.sqrt(max(sq, 0.0))
            if T[iv, iu] > 0.5 and iv < photo.shape[0]:
                off[i] = (abs(rgb[i, 0] - photo[iv, iu, 0]) + abs(rgb[i, 1] - photo[iv, iu, 1]) + abs(rgb[i, 2] - photo[iv, iu, 2])) / 3.0
    if want_image:
        while j < m:
            paint(order[j], sel, us, vs, rad, ca, cb, cc, opacity, rgb, T, img, W, H, True)
            j += 1
    return seen, off, img, T


@numba.njit(parallel=True, cache=True)
def draw_many(enu, cov6, adj6, opacity, rgb, keep, Rs, ts, intr, W, H, first, count, out, out_off, photos):
    for j in numba.prange(count):
        v = first + j
        seen, off, _, _ = draw(enu, cov6, adj6, opacity, rgb, keep, Rs[v], ts[v], intr[v, 0], intr[v, 1], intr[v, 2], intr[v, 3], W, H, False, photos[v])
        out[j] = seen
        out_off[j] = off


@numba.njit(parallel=True, cache=True)
def holes_many(enu, cov6, adj6, opacity, rgb, base, kept, Rs, ts, intr, W, H, first, count, out, photos):
    """Per photo: the dropped splats that the photo saw clear in the model as it was, at a pixel the cleaned model no
    longer hides (its transmittance there over 0.6)."""
    n = enu.shape[0]
    for j in numba.prange(count):
        v = first + j
        Rc = Rs[v]; tc = ts[v]; fx = intr[v, 0]; fy = intr[v, 1]; cx = intr[v, 2]; cy = intr[v, 3]
        seen, off, _, _ = draw(enu, cov6, adj6, opacity, rgb, base, Rc, tc, fx, fy, cx, cy, W, H, False, photos[v])
        _, _, _, Tk = draw(enu, cov6, adj6, opacity, rgb, kept, Rc, tc, fx, fy, cx, cy, W, H, True, photos[v])
        for i in range(n):
            out[j, i] = False
            if kept[i] or not base[i] or off[i] < 0: continue
            px = Rc[0, 0] * enu[i, 0] + Rc[0, 1] * enu[i, 1] + Rc[0, 2] * enu[i, 2] + tc[0]
            py = Rc[1, 0] * enu[i, 0] + Rc[1, 1] * enu[i, 1] + Rc[1, 2] * enu[i, 2] + tc[1]
            pz = Rc[2, 0] * enu[i, 0] + Rc[2, 1] * enu[i, 1] + Rc[2, 2] * enu[i, 2] + tc[2]
            if pz < 0.3: continue
            iu = int(fx * px / pz + cx); iv = int(fy * py / pz + cy)
            if 0 <= iu < W and 0 <= iv < H and Tk[iv, iu] > 0.6: out[j, i] = True


everything = np.ones(N, np.bool_)
if a.render:
    drop = np.load(a.drop)["drop"] if a.drop else None
    # (what lies outside the footprint is cut on purpose and drawn as terrain: the comparison is of the footprint's part)
    base = ~np.load(a.drop)["outside"] if a.drop and "outside" in np.load(a.drop) else everything
    opened = []
    pick = np.linspace(0, V - 1, a.render).round().astype(int)
    rows = []
    for v in pick:
        full = Image.open(os.path.join(model, "images", images[v].name)).convert("RGB").resize((W, cams[v][7]), Image.BILINEAR)
        photo = np.zeros((H, W, 3), np.float32); photo[:cams[v][7]] = np.asarray(full)
        _, _, img, T = draw(enu, cov6, adj6, opacity, rgb, base, Rs[v], ts[v], *intr[v], W, H, True, np.zeros((1, 1, 3), np.uint8))
        img += T[..., None] * 200
        row = [photo, img]
        note = f"{images[v].name}: model against photo {np.abs(img - photo)[:cams[v][7]].mean():.1f}"
        if drop is not None:
            _, _, img2, T2 = draw(enu, cov6, adj6, opacity, rgb, ~drop, Rs[v], ts[v], *intr[v], W, H, True, np.zeros((1, 1, 3), np.uint8))
            img2 += T2[..., None] * 200
            row.append(img2)
            changed = (np.abs(img2 - img).max(-1) > 24)[:cams[v][7]]
            had = (T < 0.5)[:cams[v][7]]; gone = (T2 - T > 0.5)[:cams[v][7]]
            opened.append(gone.sum() / max(had.sum(), 1))
            note += f"; of what the photo sees of the footprint, {opened[-1]:.1%} is plain ground after the cleanup"
        print(" ", note)
        rows.append(np.concatenate(row, 1))
    Image.fromarray(np.clip(np.concatenate(rows, 0), 0, 255).astype(np.uint8)).save(a.out or os.path.join(WORK, "actual", f"{sid}_support_views.jpg"), quality=85)
    if opened: print(f"{sid}: the photos' side of the cleanup: {np.mean(opened):.1%} of what {len(opened)} photos see of the footprint became plain ground (worst {np.max(opened):.1%}) -> actual/{sid}_support_views.jpg (photo, model, cleaned model)")
    raise SystemExit

eyes = np.array([-(c[0].T @ c[1]) for c in cams]); dsum = np.zeros((N, 3))
photos = np.zeros((V, H, W, 3), np.uint8)
for v, im in enumerate(images):
    photos[v, :cams[v][7]] = np.asarray(Image.open(os.path.join(model, "images", im.name)).convert("RGB").resize((W, cams[v][7]), Image.BILINEAR))
if a.holes:
    # No hole may open in what the photos see: a splat the cleanup took, which --hole-views or more photos saw clear
    # at a place the cleaned model now leaves open, was a surface, whatever rule took it. (The tent's cloth at Pirca
    # Caleta Ardiles 1 went to the surf rule this way.) Sky and surf are judged by their own rules and stay out, as do
    # the cut outside the footprint, the oversized and what reaches past the edge.
    g = np.load(a.holes); kept = ~g["drop"]; base = ~g["outside"]; code = g["code"]
    hits = np.zeros(N, np.int32); CH = 16; buf = np.zeros((CH, N), np.bool_)
    for first in range(0, V, CH):
        count = min(CH, V - first)
        holes_many(enu, cov6, adj6, opacity, rgb, base, kept, Rs, ts, intr, W, H, first, count, buf, photos)
        hits += buf[:count].sum(0)
    restore = (hits >= a.hole_views) & np.isin(code, (2, 5, 6, 9, 10))
    names = {2: "hanging", 5: "faint", 6: "not backed", 9: "floater", 10: "remnant"}
    dst = a.out or os.path.join(WORK, "actual", f"{sid}_restore.npz")
    np.savez_compressed(dst, restore=restore, hits=hits, splat=os.path.relpath(src, WORK))
    print(f"{sid}: {int(restore.sum())} dropped splats were a surface to {a.hole_views} or more photos and go back (" + ", ".join(f"{names[c]} {int((restore & (code == c)).sum())}" for c in names) + f"); seen so but left out by their own rules: sky {int(((hits >= a.hole_views) & (code == 7)).sum())}, surf {int(((hits >= a.hole_views) & (code == 8)).sum())} -> {os.path.relpath(dst, WORK)}")
    raise SystemExit

top = np.zeros((3, N), np.float32); views = np.zeros(N, np.int32); clear = np.zeros(N, np.int32); agree = np.zeros(N, np.int32)
CH = 16
buf = np.zeros((CH, N), np.float32); buf_off = np.zeros((CH, N), np.float32)
for first in range(0, V, CH):
    count = min(CH, V - first)
    draw_many(enu, cov6, adj6, opacity, rgb, everything, Rs, ts, intr, W, H, first, count, buf, buf_off, photos)
    for j in range(count):
        s = buf[j]
        views += s > 0
        ok = buf_off[j] >= 0
        clear += ok; agree += ok & (buf_off[j] < a.colour)
        d = enu[ok] - eyes[first + j]; d /= np.linalg.norm(d, axis=1, keepdims=True)
        dsum[ok] += d
        for r in range(3):   # insert into the three largest
            swap = s > top[r]; t = top[r].copy(); top[r] = np.where(swap, s, top[r]); s = np.where(swap, t, s)
# what a visitor can be shown: the largest cross-section over lines of sight from 10 degrees up to 40 down
expose = np.zeros(N, np.float32)
for el in (10, 0, -10, -20, -30, -40):
    for az in range(0, 180, 15):   # (a cross-section is the same from both sides)
        d = np.array([math.cos(math.radians(el)) * math.sin(math.radians(az)), math.cos(math.radians(el)) * math.cos(math.radians(az)), math.sin(math.radians(el))])
        sq = (adj6[:, 0] * d[0] ** 2 + adj6[:, 3] * d[1] ** 2 + adj6[:, 5] * d[2] ** 2
              + 2 * (adj6[:, 1] * d[0] * d[1] + adj6[:, 2] * d[0] * d[2] + adj6[:, 4] * d[1] * d[2]))
        expose = np.maximum(expose, (math.pi * np.sqrt(np.maximum(sq, 0))).astype(np.float32))
# how far apart the photos that see it clear stand, as the root-mean-square angle of their lines of sight from the mean one (radians)
spread = np.sqrt(np.maximum(2 * (1 - np.linalg.norm(dsum, axis=1) / np.maximum(clear, 1)), 0)).astype(np.float32)
spread[clear < 2] = 0
dst = a.out or os.path.join(WORK, "actual", f"{sid}_support.npz")
np.savez_compressed(dst, support=top[2], best=top[0], expose=expose, views=views, clear=clear, agree=agree, spread=spread, width=W, photos=V, splat=os.path.relpath(src, WORK))
ratio = top[2] / np.maximum(expose, 1e-12)
print(f"{sid}: {N} splats, {V} photos at {W}x{H}; seen face-on by three photos (support over 0.5 of what a visitor can see): {(ratio > 0.5).mean():.0%}; "
      f"under 0.2: {(ratio < 0.2).mean():.0%}; in no photo: {(views == 0).mean():.1%} -> {os.path.relpath(dst, WORK)}")

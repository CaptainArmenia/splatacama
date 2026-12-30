"""Surroundings from the photos, the check: the page, seen from where the drone's photos were taken, against the photos.

For each photo the page's camera goes to its place and looks its way; the photo is resampled to the page's lens. Rings of
ground round the scene's centre are then compared: how far the picture is shifted (small patches, phase correlation) and
how much brighter or darker it is. A join would show as a step in either between the splats' rings and the land's. Water
is counted apart: its waves are elsewhere in every photo.

usage: uv run --no-project --with playwright==1.63.0 --with pillow --with numpy --with scipy --with opencv-python-headless \
         python tools/surround_check.py <base url> <site> <dir> <out.jpg> [--photos 5,14,24] [--bubble]
"""
import argparse, time
import cv2
import numpy as np
from playwright.sync_api import sync_playwright
from surround_views import FOV, Views, page
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("site"); ap.add_argument("dir"); ap.add_argument("out"); ap.add_argument("--photos", default=""); ap.add_argument("--bubble", action="store_true"); ap.add_argument("--show", type=int, default=6); ap.add_argument("--save", help="keep the pairs of pictures there (npz)")
a = ap.parse_args(); t0 = time.time(); W, H = 1200, 900; V = Views(a.dir, W, H); J = len(V.names)
near = [i for i in range(J) if V.R[i][2][2] > -.5 and np.hypot(*V.C[i][:2]) < 45]          # (visitors get no farther out)
ids = [int(q) for q in a.photos.split(",")] if a.photos else sorted({near[k] for k in np.linspace(0, len(near) - 1, 18).round().astype(int)})
shots = {}; pairs = {}
with sync_playwright() as p:
    b, pg = page(p, a.base, a.site, W, H, "?entorno=burbuja" if a.bubble else "")
    for i in ids: shots[i] = V.shoot(pg, i)
    b.close()
edges = [0, 20, 30, 45, 64, 92, 150, 300, 800, 1e6]; got = {k: [] for k in range(len(edges) - 1)}; P = 72; win = np.outer(np.hanning(P), np.hanning(P)).astype(np.float32); lum = lambda m: m.astype(np.float32) @ np.array([.3, .59, .11], np.float32); sheet = []; water = []; seas = []
for i in ids:
    M = V.upright(i); ph, ok = V.photo(i, M); R_, wet = V.rings(i, M, water=True); pairs |= {f"photo_{i}": np.where(ok[..., None], ph, 0), f"page_{i}": shots[i], f"far_{i}": R_, f"level_{i}": M}; app = shots[i]; A, B = lum(app), lum(ph); hp = lambda m: m - cv2.GaussianBlur(m, (0, 0), 9); a1, b1 = hp(A), hp(B); base = None; row = []
    for k in range(len(edges) - 1):
        m = ok & ~wet & (R_ >= edges[k]) & (R_ < edges[k + 1]); row.append((m.sum(), (app.astype(float) - ph)[m].mean(0) if m.sum() > 6000 else None))
    for y in range(P // 2, H - P // 2, P // 2):
        for x in range(P // 2, W - P // 2, P // 2):
            q = (slice(y - P // 2, y + P // 2), slice(x - P // 2, x + P // 2)); rr = R_[q]; med = np.median(rr)
            if not np.isfinite(med) or not ok[q].all() or b1[q].std() < 5: continue
            (dx, dy), conf = cv2.phaseCorrelate(b1[q].copy(), a1[q].copy(), win); k = int(np.searchsorted(edges, med) - 1); share = wet[q].mean()
            if share < .02: got[k].append((dx, dy, conf, i))
            elif share > .5: water.append((dx, dy, conf, i))
    got.setdefault("tone", []).append(row)
    if (m := ok & wet).sum() > 6000: seas.append((app.astype(float) - ph)[m].mean(0))
    if len(sheet) < a.show: sheet.append(np.concatenate([ph, app], 1)[::2, ::2])
print("metres from the centre: patches, how many match, their shift (middle, 84th percentile) in degrees and in metres on the ground's distance; brightness against the photos (red, green, blue)")
deg = FOV / H
for k in range(len(edges) - 1):
    g = np.array(got[k]).reshape(-1, 4); good = g[g[:, 2] > .12] if len(g) else g; tone = [t[k][1] for t in got["tone"] if t[k][1] is not None]; sh = np.hypot(good[:, 0], good[:, 1]) * deg if len(good) else np.array([np.nan])
    print(f"  {edges[k]:>4.0f}-{edges[k + 1]:<7.0f} {len(g):5d}  {len(good) / max(len(g), 1):4.0%}  {np.median(sh):.2f} {np.percentile(sh, 84):.2f}   {np.median(tone, 0).round(0) if tone else ''}  steps between photos {np.std(tone, 0).round(0) if len(tone) > 2 else ''}")
if water: g = np.array(water); good = g[g[:, 2] > .12]; print(f"  water        {len(g):5d}  {len(good) / len(g):4.0%}  {np.median(np.hypot(good[:, 0], good[:, 1])) * deg if len(good) else np.nan:.2f}        {np.median(seas, 0).round(0) if seas else ''}  (waves move: only the brightness counts)")
if a.save: np.savez(a.save, **pairs)
cv2.imwrite(a.out, np.concatenate(sheet, 0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]); print(f"{time.time() - t0:.0f} s")

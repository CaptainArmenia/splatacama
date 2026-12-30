"""Surroundings from the photos: where the page looks more like the photos with the model's splats, and where with the land alone.

On open ground the model is often made of a few large splats, seen by visitors from closer than the photos were; on cliffs, rocks and
houses it's far better than a surface with a picture on it. Which holds where is not guessed: the page (with every splat that
could stay: surround_export.py --all) is shot from the photos' places, with the splats and without, and both are held
against the photo. A photo doesn't judge the land it painted itself: from its own place that always looks right.

usage: uv run --no-project --with playwright==1.63.0 --with pillow --with numpy --with scipy --with opencv-python-headless \
         python tools/surround_judge.py <base url> <site> <dir> [--photos 48] [--check checks/env2]
Writes <dir>/judge.npz: better (cells of a metre, north up, `half` metres each way: how much closer to the photos the page is with the
splats; below 0 the land alone is), seen (pixels)
"""
import argparse, os, time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from playwright.sync_api import sync_playwright
from surround_views import Views, page
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("site"); ap.add_argument("dir"); ap.add_argument("--photos", type=int, default=48); ap.add_argument("--half", type=int, default=200); ap.add_argument("--check", default="checks/env2")
a = ap.parse_args(); t0 = time.time(); W, H, q = 1200, 900, 4; V = Views(a.dir, W, H); f32 = lambda m: m.astype(np.float32)
# photos that show some of the land around, spread over all of them
look = [i for i in range(len(V.names)) if V.R[i][2][2] > -.75 and np.hypot(*V.C[i][:2]) < 75]; ids = sorted({look[k] for k in np.linspace(0, len(look) - 1, min(a.photos, len(look))).round().astype(int)})


def shoot(some):
    with sync_playwright() as p:
        b, pg = page(p, a.base, a.site, W, H); out = {}
        for land in (False, True):
            pg.evaluate("l => window.__trialShow(!l, true)", land); pg.wait_for_timeout(700)
            for i in some: out[i, land] = V.shoot(pg, i, 900)
        b.close(); return out


with ThreadPoolExecutor(2) as ex: shots = {k: v for part in ex.map(shoot, (ids[::2], ids[1::2])) for k, v in part.items()}
print(f"{len(ids)} photos; {time.time() - t0:.0f} s", flush=True)
g = lambda m, s: cv2.GaussianBlur(m, (0, 0), s); lum = lambda m: f32(m) @ np.array([.3, .59, .11], np.float32)
label = np.load(os.path.join(a.dir, "paint_raw.npz"))["label"]; ring = np.load(os.path.join(a.dir, "layout.npz"))["ring"]; TH, TW = label.shape


def unlike(app, ph, ok):
    """How unlike the photo a picture of the page is, by place: its detail (as in SSIM, whatever the brightness), then its colour."""
    A, B = lum(app), lum(ph); ma, mb = g(A, 3), g(B, 3); va, vb, ab = g(A * A, 3) - ma ** 2, g(B * B, 3) - mb ** 2, g(A * B, 3) - ma * mb; c2 = 60.0
    d = f32(app) - f32(ph); d -= np.median(d[ok], 0); return 1 - (2 * ab + c2) / (va + vb + c2) + .5 * np.minimum(np.abs(g(d, 5)).mean(-1) / 30, 1.5)


def judge(i):
    M = V.upright(i); ph, ok = V.photo(i, M); two, land = (unlike(shots[i, k], ph, ok) for k in (False, True)); at = V.ground(i, M, q); e, n = at[..., 0], at[..., 1]; d = np.hypot(e, n); k = ok[q // 2::q, q // 2::q] & (d < a.half)
    # not where the land's colours are this photo's own
    col = ((np.arctan2(e, n) % (2 * np.pi)) / (2 * np.pi) * TW)[k].astype(int) % TW; r_ = np.log(np.maximum(d[k], V.r[0]) / V.r[0]) / V.step; row = np.zeros(len(r_), int)
    for c in np.unique(col * ring.shape[1] // TW): m = col * ring.shape[1] // TW == c; row[m] = np.interp(r_[m], ring[:, c], np.arange(len(ring))) / (len(ring) - 1) * (TH - 1)
    mine = label[row, col] == i; cell = ((a.half - n[k]).astype(int).clip(0, 2 * a.half - 1) * 2 * a.half + (e[k] + a.half).astype(int).clip(0, 2 * a.half - 1))[~mine]
    gain = (land - two)[q // 2::q, q // 2::q][k][~mine]; size = (2 * a.half) ** 2; return np.bincount(cell, gain, size), np.bincount(cell, minlength=size)


with ThreadPoolExecutor(6) as ex: got = list(ex.map(judge, ids))
total, seen = (f32(sum(x[k] for x in got)).reshape(2 * a.half, 2 * a.half) for k in (0, 1)); better = g(total, 1.2) / np.maximum(g(seen, 1.2), 1e-3); known = g(seen, 1.2) > 3; better = np.where(known, better, 0); np.savez(os.path.join(a.dir, "judge.npz"), better=better, seen=np.where(known, seen, 0), half=a.half)
yy, xx = np.mgrid[0:2 * a.half, 0:2 * a.half] + .5 - a.half; d = np.hypot(xx, yy)
for lo, hi in ((0, 18), (18, 30), (30, 45), (45, 64), (64, 92), (92, 150), (150, 200)): m = known & (d >= lo) & (d < hi); m.any() and print(f"  {lo}-{hi} m: with the splats {np.mean(better[m] > 0):.0%} of the ground is closer to the photos; by {np.percentile(better[m], [16, 50, 84]).round(2)}")
pic = np.zeros((2 * a.half, 2 * a.half, 3), np.uint8); pic[..., 1] = (np.clip(better, 0, .5) * 510) * known; pic[..., 2] = (np.clip(-better, 0, .5) * 510) * known; pic[..., 0] = known * 40; cv2.imwrite(os.path.join(a.check, "judge.jpg"), cv2.resize(pic, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)); print(f"{time.time() - t0:.0f} s")

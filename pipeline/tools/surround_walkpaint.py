"""Surroundings from the photos, for a scene photographed on foot (scenes.json "walk"): the ground in the middle, painted from the photos.

The trained model has little ground of its own there (the phone looked across it, at the walls). Each spot of the walked ground
(surround_walk.py) within 20 m takes its colour from the photo that sees it steepest and nearest, nothing standing in between
(the trained model's depth); photos join over 0.4 m. What none sees gets the colours round about and the grain of a seen place.

usage: tools/dap/.venv/bin/python tools/surround_walkpaint.py <dir> [--check out.jpg]      -> <dir>/middle.npz: rgb (north up, 40 m wide), have
"""
import argparse, os
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
import surround_skyline, surround_walk

ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--size", type=int, default=1536); ap.add_argument("--half", type=float, default=20.0); ap.add_argument("--check"); a = ap.parse_args()
c = np.load(os.path.join(a.dir, "cameras.npz"), allow_pickle=True); W, H, F, n = int(c["W"]), int(c["H"]), float(c["F"]), len(c["names"]); m = np.load(os.path.join(a.dir, "model_depth.npz")); gain = np.load(os.path.join(a.dir, "tone.npz"))["gain"]
s = np.load(os.path.join(a.dir, "surface.npz")); walked = surround_walk.ground(a.dir); N = a.size; q = (np.arange(N) + .5) / N * 2 * a.half - a.half; e, no = np.meshgrid(q, -q); R = np.hypot(e, no); r0 = float(s["r"][0]); nb = s["z"].shape[1]
ring = s["z"][np.abs(s["r"] - r0 - .5).argmin(), ((np.degrees(np.arctan2(e, no)) % 360) / 360 * nb).astype(int) % nb]; t = np.clip((R - 8) / (r0 - 8), 0, 1); z = walked(e, no) * (1 - t) + ring * t; X = np.stack([e, no, z], -1).astype(np.float32)
best = np.zeros((N, N), np.float32); label = np.full((N, N), 255, np.uint8); keep = []
for i in range(n):
    p = (X - c["C"][i].astype(np.float32)) @ c["R"][i].T.astype(np.float32); d = p[..., 2]; u, v = F * p[..., 0] / np.maximum(d, .01) + W / 2, F * p[..., 1] / np.maximum(d, .01) + H / 2; inside = (d > .6) & (u > 12) & (u < W - 12) & (v > 12) & (v < H - 12)
    dep = m["depth"][i].astype(np.float32); front = cv2.erode(np.where(dep > 0, dep, 1e3).astype(np.float32), np.ones((3, 3))); at = cv2.remap(front, (u / 2 - .5).astype(np.float32), (v / 2 - .5).astype(np.float32), cv2.INTER_NEAREST); clear = inside & (at > d * .9 - .25)
    far = np.linalg.norm(X - c["C"][i].astype(np.float32), axis=-1); steep = (c["C"][i][2] - z) / far; w = np.where(clear, np.clip(steep, 0, 1) / far, 0).astype(np.float32); w = cv2.GaussianBlur(w, (0, 0), .25 / (2 * a.half / N)) * clear; new = w > best; best[new] = w[new]; label[new] = i; keep.append((u.astype(np.float32), v.astype(np.float32)))
have = label < 255; rgb = np.zeros((N, N, 3), np.float32); tot = np.full((N, N), 1e-6, np.float32); sg = .2 / (2 * a.half / N)
for i in np.unique(label[have]):
    im, w = surround_skyline.undistorted(c, i, W, H, F); im = im[..., ::-1].astype(np.float32); u, v = keep[i]; g = cv2.GaussianBlur((label == i).astype(np.float32), (0, 0), sg); g[g < .02] = 0; g *= (u > 2) & (u < W - 2) & (v > 2) & (v < H - 2)
    px = cv2.remap(im, u - .5, v - .5, cv2.INTER_LINEAR) * gain[i]; blue = px[..., 2] > px[..., 0] + 14; g = g * ~blue; rgb += px * g[..., None]; tot += g
have &= tot > .05; rgb /= tot[..., None]; h_ = have.astype(np.float32); fill = None
for sg in (300, 90, 30, 10): share = cv2.GaussianBlur(h_, (0, 0), sg)[..., None]; soft = cv2.GaussianBlur(rgb * h_[..., None], (0, 0), sg) / np.maximum(share, 1e-4); fill = soft if fill is None else fill + (soft - fill) * np.clip(share / .25, 0, 1)
# the grain of the best seen places: round patches of 2 m laid at random over one another, turned at random
k = int(2 / (2 * a.half / N)) // 2 * 2; hi = rgb - cv2.GaussianBlur(rgb, (0, 0), 10); ok = cv2.boxFilter(h_, -1, (k, k)); good = (ok > .985) & (R > 4) & (R < a.half - 2); good[:k] = good[-k:] = good[:, :k] = good[:, -k:] = False; rng = np.random.default_rng(1)
score = np.where(good, cv2.boxFilter(best, -1, (k, k)), 0); ys, xs = np.nonzero(score > np.quantile(score[good], .8)); gy, gx = np.mgrid[:k, :k] + .5 - k / 2; win = np.cos(np.clip(np.hypot(gy, gx) / (k / 2), 0, 1) * np.pi / 2)[..., None].astype(np.float32); grain = np.zeros((N + 3 * k, N + 3 * k, 3), np.float32); sq = np.full((N + 3 * k, N + 3 * k, 1), 1e-3, np.float32)
for y in range(0, N + k, k // 3):
    for x in range(0, N + k, k // 3):
        t_ = rng.integers(len(ys)); Y, X_ = ys[t_] - k // 2, xs[t_] - k // 2; piece = np.rot90(hi[Y:Y + k, X_:X_ + k], rng.integers(4)); y1, x1 = y + rng.integers(k // 4), x + rng.integers(k // 4); grain[y1:y1 + k, x1:x1 + k] += piece * win; sq[y1:y1 + k, x1:x1 + k] += win ** 2
grain = (grain / np.sqrt(sq))[k // 2:k // 2 + N, k // 2:k // 2 + N]
soft_ = cv2.GaussianBlur(cv2.erode(h_, np.ones((5, 5))), (0, 0), 3)[..., None]; out = np.where(have[..., None], rgb, 0) * soft_ + (fill + grain) * (1 - soft_); out = out.clip(0, 255).astype(np.uint8)
np.savez_compressed(os.path.join(a.dir, "middle.npz"), rgb=out, have=have, half=a.half); print(f"{os.path.basename(os.path.normpath(a.dir))}: the middle's ground painted from {len(np.unique(label[have]))} photos: {have[R < a.half].mean():.0%} of it, {have[R < 12].mean():.0%} within 12 m")
if a.check: cv2.imwrite(a.check, np.concatenate([out, np.where(have[..., None], out, 0)], 1)[..., ::-1])

"""Surroundings from the photos, a check: where the page differs most from the photos at a coarse scale (each photo's own exposure taken out), by
place on the ground. By the sea most of what it lists is waves.

usage: uv run --no-project --with playwright==1.63.0 --with pillow --with numpy --with scipy --with opencv-python-headless \\
         python tools/surround_worst.py <dir> <pairs.npz of surround_check.py --save>
"""
import sys
import numpy as np, cv2
from scipy.ndimage import label
from surround_views import Views
D, pf = sys.argv[1:3]; q = np.load(pf); ids = sorted(int(k[6:]) for k in q.files if k.startswith("photo_")); H, W = q[f"photo_{ids[0]}"].shape[:2]; V = Views(D, W, H)
NB, ND = 120, 40; edge = np.log(np.array([1.0, 60000.0])); acc = np.zeros((ND, NB, 3)); ab = np.zeros((ND, NB)); cnt = np.zeros((ND, NB)); pics = np.zeros((ND, NB)); ph_, pg_ = np.zeros((ND, NB, 3)), np.zeros((ND, NB, 3)); wetc = np.zeros((ND, NB)); sky = []; per = np.zeros((ND, NB, len(ids)), np.float32) * np.nan
for n, i in enumerate(ids):
    ph, pgm, M = q[f"photo_{i}"].astype(np.float32), q[f"page_{i}"].astype(np.float32), q[f"level_{i}"]; ok = ph.sum(-1) > 0; g = V.ground(i, M, 6); full = lambda m: cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST); e, nn = full(np.where(np.isfinite(g[..., 0]), g[..., 0], 1e9)), full(np.where(np.isfinite(g[..., 1]), g[..., 1], 1e9)); land = np.abs(e) < 1e8; _, wet = V.rings(i, M, water=True)
    A, B = cv2.GaussianBlur(ph, (0, 0), 7), cv2.GaussianBlur(pgm, (0, 0), 7); gain = np.median((B + 8)[ok & land & ~wet] / (A + 8)[ok & land & ~wet], 0) if (ok & land & ~wet).sum() > 5000 else np.ones(3); A = (A + 8) * gain - 8; d = B - A; ds = np.hypot(e, nn); ib = ((np.degrees(np.arctan2(e, nn)) % 360) / 360 * NB).astype(int) % NB; idd = np.clip((np.log(np.maximum(ds, 1.0)) - edge[0]) / (edge[1] - edge[0]) * ND, 0, ND - 1).astype(int)
    k = ok & land; f = (idd * NB + ib)[k]; c = np.bincount(f, minlength=ND * NB); use = c > 250; s = lambda v: np.bincount(f, v[k], minlength=ND * NB); m_ = np.stack([s(d[..., t]) for t in range(3)], -1) / np.maximum(c, 1)[:, None]; per.reshape(-1, len(ids))[use, n] = np.abs(m_).max(-1)[use]; use = use.reshape(ND, NB); acc[use] += m_.reshape(ND, NB, 3)[use]; pics += use; ph_[use] += (np.stack([s(A[..., t]) for t in range(3)], -1) / np.maximum(c, 1)[:, None]).reshape(ND, NB, 3)[use]; pg_[use] += (np.stack([s(B[..., t]) for t in range(3)], -1) / np.maximum(c, 1)[:, None]).reshape(ND, NB, 3)[use]; wetc[use] += (s(wet.astype(np.float32)) / np.maximum(c, 1)).reshape(ND, NB)[use]; cnt[use] += c.reshape(ND, NB)[use]
    k = ok & ~land; 
    if k.sum() > 5000: sky.append((i, d[k].mean(0).round(1), np.abs(d[k]).mean().round(1)))
ok = pics >= 2; mean = np.where(ok[..., None], acc / np.maximum(pics, 1)[..., None], 0); size = np.abs(mean).max(-1); dist = lambda t: np.exp(edge[0] + (t + .5) / ND * (edge[1] - edge[0]))
print(f"{len(ids)} photos; cells of 3 deg x 32% in distance, seen by at least 2: {ok.sum()}; difference (coarse, exposure out) land: middle {np.median(size[ok & (wetc / np.maximum(pics, 1) < .3)]):.1f}, 9 in 10 under {np.percentile(size[ok & (wetc / np.maximum(pics, 1) < .3)], 90):.1f}; water: middle {np.median(size[ok & (wetc / np.maximum(pics, 1) > .7)]):.1f}, 9 in 10 under {np.percentile(size[ok & (wetc / np.maximum(pics, 1) > .7)], 90):.1f}")
print("sky (photo, mean difference, mean absolute):", sky[:6])
bad = ok & (size > 22); L, n = label(np.concatenate([bad, bad[:, :1]], 1), np.ones((3, 3))); L = L[:, :-1]; out = []
for t in range(1, n + 1):
    m = L == t
    if not m.any(): continue
    y, x = np.nonzero(m); w = cnt[m]; out.append((np.sum(w * size[m] / pics[m]), t, m))
for _, t, m in sorted(out, key=lambda v: -v[0])[:22]:
    y, x = np.nonzero(m); w = cnt[m] / cnt[m].sum(); az = np.degrees(np.angle(np.sum(w * np.exp(1j * np.radians((x + .5) * 3))))) % 360; print(f"{az:4.0f} deg ({np.ptp(x) * 3 + 3 if np.ptp(x) < 60 else 0:3d} wide) {dist(y.min()):6.0f}-{dist(y.max()):6.0f} m, {'water' if np.sum(w * wetc[m] / pics[m]) > .5 else 'land '} {int(pics[m].max())} photos, {cnt[m].sum() / pics[m].max():7.0f} px a photo: photo {(ph_[m] / pics[m][:, None] * w[:, None]).sum(0).round()}, page {(pg_[m] / pics[m][:, None] * w[:, None]).sum(0).round()}")

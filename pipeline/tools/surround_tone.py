"""Surroundings from the photos: each photo's exposure against the trained model's own look, so that a surface coloured
from the photos has the splats' tone. Draws the model from every photo's camera (quarter size) and takes, per colour,
the middle ratio between the two in linear light over what both show.

usage: uvp tools/surround_tone.py <scene id> <dir>      -> <dir>/tone.npz: gain (photos x 3), left (the ratios' spread, stops)
"""
import json, math, os, sys
import numba, numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
from concurrent.futures import ThreadPoolExecutor
import visitor
sid, d = sys.argv[1:3]; c = np.load(os.path.join(d, "cameras.npz"), allow_pickle=True); names, R, C = c["names"], c["R"], c["C"]
W, H = int(c["W"]) // 4, int(c["H"]) // 4; F = float(c["F"]) / 4; n = len(names)
m = visitor.load(sid, os.path.join(visitor.WORK, "splat_nosky", f"{sid}_nosky.splat"), level=True); keep = np.ones(len(m["enu"]), bool)
@numba.njit(parallel=True, cache=True)
def many(enu, cov6, op, rgb, keep, Rs, ts, F, W, H, I, T):
    for j in numba.prange(len(Rs)):
        a, b, _, _, _, _ = visitor.draw(enu, cov6, op, rgb, keep, Rs[j], ts[j], F, W / 2, H / 2, W, H, 0.3, 0.01); I[j] = a; T[j] = b
I = np.empty((n, H, W, 3), np.float32); T = np.empty((n, H, W), np.float32)
many(m["enu"], m["cov6"], m["opacity"], m["rgb"], keep, np.ascontiguousarray(R), np.ascontiguousarray(np.stack([-R[i] @ C[i] for i in range(n)])), F, W, H, I, T)
lin = lambda v: np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
def photo(i):
    im = Image.open(os.path.join(str(c["photos"]), str(names[i]))); full = im.width; im.draft("RGB", (im.width // 4, im.height // 4)); fx, fy, ox, oy = c["orig"][i][:4]
    x = lambda u: (u - W / 2) / F * fx + ox; y = lambda v: (v - H / 2) / F * fy + oy; s = im.width / full
    return np.asarray(im.convert("RGB").resize((W, H), Image.BOX, box=(max(0, x(0) * s), max(0, y(0) * s), min(im.width, x(W) * s), min(im.height, y(H) * s))), np.float32)
with ThreadPoolExecutor(8) as ex: ph = np.stack(list(ex.map(photo, range(n))))
gain, left = np.ones((n, 3)), np.zeros(n)
for i in range(n):
    ok = T[i] < 0.08; ok[:12] = ok[-12:] = False; w = uniform_filter(ok.astype(float), 9)
    a, b = (np.stack([uniform_filter(lin(q[..., k] / 255) * ok, 9) / np.maximum(w, 1e-6) for k in range(3)], -1)[4::9, 4::9] for q in (I[i] / np.maximum(1 - T[i], .5)[..., None], ph[i]))
    s = (w[4::9, 4::9] > .9) & (b.min(-1) > .01) & (b.max(-1) < .8)
    l = np.log2(a[s] / b[s]); gain[i] = 2 ** np.median(l, 0); left[i] = np.median(np.abs(l - np.median(l, 0)))
np.savez(os.path.join(d, "tone.npz"), gain=gain, left=left)
s = np.log2(gain).mean(1); print(f"{sid}: gains in stops {np.percentile(s, [0, 10, 50, 90, 100]).round(2)}; colour against grey {np.abs(np.log2(gain) - s[:, None]).max():.2f}; left over within a photo {np.median(left):.2f}")

"""Surroundings from the photos: the trained model seen from straight above, for the picture of the land from above
(surround_above.py): the rocks and shrubs where they really stand.

Only splats that lie on the measured surface or stand a little over it, and aren't smears.

usage: uvp tools/surround_top.py <scene id> <dir> [--half 30] [--pixels 2048]      -> <dir>/top.npz: rgb, clear (how much shows through), high (metres over the ground)
"""
import argparse, os, time
import numpy as np
from scipy.ndimage import map_coordinates
import visitor
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("dir"); ap.add_argument("--half", type=float, default=30.0); ap.add_argument("--pixels", type=int, default=2048)
a = ap.parse_args(); t0 = time.time(); N, half = a.pixels, a.half
m = visitor.load(a.scene, os.path.join(visitor.WORK, "splat_nosky", f"{a.scene}_nosky.splat"), level=True); x = m["enu"]
s = np.load(os.path.join(a.dir, "surface.npz")); r, z, g = s["r"].astype(float), s["z"].astype(float), s["ground"].astype(float); nb = z.shape[1]; wr = lambda q: np.concatenate([q, q[:, :2]], 1)
d = np.hypot(x[:, 0], x[:, 1]); at = [np.log(np.maximum(d, r[0]) / r[0]) / float(s["step"]), (np.arctan2(x[:, 0], x[:, 1]) % (2 * np.pi)) / (2 * np.pi) * nb]
over = x[:, 2] - map_coordinates(wr(z), at, order=1, mode="nearest"); big = m["sig"].max(1)
keep = (np.abs(x[:, 0]) < half + 5) & (np.abs(x[:, 1]) < half + 5) & ((d < 20) | ((over < 1.0 + .008 * d) & (over > -1.5))) & (big < .10 + .003 * d)
high = np.clip(x[:, 2] - np.where(d < 20, -2, map_coordinates(wr(g), at, order=1, mode="nearest")), 0, 10)
Z0 = 4000.0; fl = N / (2 * half) * Z0; Rc = np.ascontiguousarray(np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])); tc = np.ascontiguousarray(-Rc @ np.array([0, 0, Z0]))
parts = 8; T = np.ones((N, N), np.float32); img = np.zeros((N, N, 3), np.float32); h_ = np.zeros((N, N), np.float32); rows = np.linspace(0, N, parts + 1).astype(int)
from concurrent.futures import ThreadPoolExecutor
import numba
draw = numba.njit(nogil=True)(visitor.draw.py_func)


def strip(k):
    lo, hi = rows[k], rows[k + 1]; n = hi - lo; y = half - (lo + hi) / 2 / N * 2 * half; near = keep & (np.abs(x[:, 1] - y) < n / N * half + 4)
    im, t, dep, *_ = draw(x, m["cov6"], m["opacity"], m["rgb"], near, Rc, tc, fl, N / 2, N / 2 - lo, N, n, .3, 0.0); return k, im, t, dep


strip(0)
with ThreadPoolExecutor(8) as ex:
    for k, im, t, dep in ex.map(strip, range(parts)): img[rows[k]:rows[k + 1]] = im; T[rows[k]:rows[k + 1]] = t; h_[rows[k]:rows[k + 1]] = Z0 - dep / np.maximum(1 - t, 1e-4)
rgb = img / np.maximum(1 - T, 1e-3)[..., None]; yy, xx = np.mgrid[0:N, 0:N]; e = (xx + .5) / N * 2 * half - half; n = half - (yy + .5) / N * 2 * half; q = np.hypot(e, n)
gr = map_coordinates(wr(g), [np.log(np.maximum(q, r[0]) / r[0]) / float(s["step"]), (np.arctan2(e, n) % (2 * np.pi)) / (2 * np.pi) * nb], order=1, mode="nearest")
np.savez(os.path.join(a.dir, "top.npz"), rgb=rgb.clip(0, 255).astype(np.uint8), clear=(T * 255).astype(np.uint8), high=(h_ - gr).astype(np.float32), half=half)
print(f"{keep.sum() / 1e3:.0f}k splats, solid over {(T < .35).mean():.0%} of the square; {time.time() - t0:.0f} s")

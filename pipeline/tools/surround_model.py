"""Surroundings from the photos, step 4b: the trained model's own surface near the site, seen from straight above.

Up to some 45 m from the centre the model knows the ground better than pairs of photos do: narrow gullies between rocks
above all, which the photos' heights bridge like a roof. surround_surface.py lets the land lie nowhere over it.
Small splats come first; where they leave a hole (the dark floor of a gully), the larger, softer ones in it count.

usage: uvp tools/surround_model.py <scene id> <dir> [--half 60] [--pixels 1200]
  -> <dir>/model_top.npz: top (metres over the centre), clear (how much shows through, 0-255), north up, `half` metres each way
"""
import argparse, os, time
from concurrent.futures import ThreadPoolExecutor
import numba
import numpy as np
import visitor
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("dir"); ap.add_argument("--half", type=float, default=60.0); ap.add_argument("--pixels", type=int, default=1200)
a = ap.parse_args(); t0 = time.time(); N, half = a.pixels, a.half
m = visitor.load(a.scene, os.path.join(visitor.WORK, "splat_nosky", f"{a.scene}_nosky.splat"), level=True); x = m["enu"]; d = np.hypot(x[:, 0], x[:, 1])
about = (np.abs(x[:, 0]) < half + 5) & (np.abs(x[:, 1]) < half + 5) & (m["opacity"] > .1); size = m["sig"].max(1)
LAYERS = [about & (size < .10 + .003 * d), about & (size < .3), about & (size < .6), about & (size < 3) & (d < 30)]                       # (the largest only where the model is whole)
Z0 = 4000.0; fl = N / (2 * half) * Z0; Rc = np.ascontiguousarray(np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])); tc = np.ascontiguousarray(-Rc @ np.array([0, 0, Z0]))
parts = 8; T = np.ones((N, N), np.float32); h = np.zeros((N, N), np.float32); rows = np.linspace(0, N, parts + 1).astype(int); draw = numba.njit(nogil=True)(visitor.draw.py_func)


def strip(k, keep):
    lo, hi = rows[k], rows[k + 1]; n = hi - lo; y = half - (lo + hi) / 2 / N * 2 * half; near = keep & (np.abs(x[:, 1] - y) < n / N * half + 9)
    _, t, dep, *_ = draw(x, m["cov6"], m["opacity"], m["rgb"], near, Rc, tc, fl, N / 2, N / 2 - lo, N, n, .3, 0.0); return k, t, dep


strip(0, LAYERS[0]); c = (np.arange(N) + .5) / N * 2 * half - half; near26 = np.hypot(c[None], c[:, None]) < 26; solid = []
with ThreadPoolExecutor(8) as ex:
    for keep in LAYERS:
        for k, t, dep in ex.map(lambda k: strip(k, keep), range(parts)):
            q = slice(rows[k], rows[k + 1]); new = (T[q] >= .2) & (t < T[q]); h[q] = np.where(new, Z0 - dep / np.maximum(1 - t, 1e-4), h[q]); T[q] = np.where(new, t, T[q])
        solid.append(f"{(T < .2)[near26].mean():.0%}")
np.savez(os.path.join(a.dir, "model_top.npz"), top=h.astype(np.float32), clear=(T * 255).astype(np.uint8), half=half)
print(f"the model from above: solid over {(T < .2).mean():.0%} of the square; within 26 m, with ever larger splats, {', '.join(solid)}; {time.time() - t0:.0f} s")

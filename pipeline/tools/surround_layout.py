"""Surroundings from the photos, step 6: how the surface is laid out on its texture and its mesh.

The texture's columns are bearings; down a column its rows follow the ground outwards, dense where the ground can look
large from where the camera can go (rock faces, near ground seen from above), sparse where it can't (backs of rocks,
far flats). The mesh's vertices are a regular grid of the same layout, so nothing is ever smeared over a rock face.

usage: tools/dap/.venv/bin/python tools/surround_layout.py <dir> [--start 17] [--splats 30]

Writes <dir>/layout.npz: ring (rows 0..1024 x bearings: the place along surface.npz's rings, a fraction)
"""
import argparse, os
import numpy as np
from scipy.ndimage import gaussian_filter
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--start", type=float, default=17.0, help="metres: rows from here on")
ap.add_argument("--splats", type=float, default=30.0, help="metres: nearer than this the splats cover the surface")
a = ap.parse_args(); s = np.load(os.path.join(a.dir, "surface.npz")); r, z = s["r"].astype(float), s["z"].astype(float); nr, nb = z.shape
z = gaussian_filter(z, (0.7, 1.0), mode=("nearest", "wrap")); w = np.zeros((nr - 1, nb))
for h in (2, 4, 8, 15, 28, 41):
    for off in (0, 12):                                                  # standing nearer to it, too
        phi = np.arctan2(z - h, np.maximum(r - off, 6)[:, None]); dp = np.diff(phi, axis=0)
        w = np.maximum(w, np.where(dp > 0, dp, -0.12 * dp))
w = w + 2e-6; mid = np.sqrt(r[1:] * r[:-1])
w *= np.where(mid < a.start, 0, np.clip(0.22 + 0.78 * (mid - (a.splats - 12)) / 12, 0.22, 1))[:, None]
total = np.degrees(w.sum(0)); w = gaussian_filter(w, (1.5, 9), mode=("nearest", "wrap"))
cum = np.concatenate([np.zeros((1, nb)), np.cumsum(w, 0)]); cum /= cum[-1]
v = np.linspace(0, 1, 1025); ring = np.stack([np.interp(v, cum[:, j], np.arange(nr)) for j in range(nb)], 1)
np.savez(os.path.join(a.dir, "layout.npz"), ring=ring.astype(np.float32))
at = np.exp(np.interp(ring[:, ::64], np.arange(nr), np.log(r)))
print(f"a column covers {np.percentile(total, [5, 50, 95]).round(0)} degrees; median distance at rows 0, 1/8 .. 1:", np.median(at, 1)[::128].round(0))

"""Top-down image of the ground around the site from the near-vertical drone photos: the exemplar for generating the
ground beyond it.

Each cell of a square grid on the height map (ground_views.py cache) takes its color from the near-vertical photo that
sees it closest to the image center (least lean on walls and shrubs). Cells where the height map stands well above
the ground (walls, outcrop) are marked transparent.

Usage: drone_ortho.py <scene dir> <scene id> <ground cache dir> <out.png> [--half 22] [--res 0.01] [--min-down 75]
"""
import argparse
import json
import os

import numpy as np
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import binary_dilation

ap = argparse.ArgumentParser()
ap.add_argument("scene_dir")
ap.add_argument("scene_id")
ap.add_argument("cache")
ap.add_argument("out")
ap.add_argument("--half", type=float, default=22.0, help="half width of the square, meters")
ap.add_argument("--res", type=float, default=0.01, help="meters per pixel")
ap.add_argument("--min-down", type=float, default=75.0, help="use photos looking at least this many degrees down")
ap.add_argument("--object-height", type=float, default=0.8, help="mask cells this far above the ground, meters")
args = ap.parse_args()

center = np.array(json.load(open(os.path.join(args.scene_dir, "..", "scenes.json")))[args.scene_id]["center"])
Pz = np.load(os.path.join(args.scene_dir, "poses.npz"))
K, names = Pz["K"], [str(s) for s in Pz["names"]]
W, Hh = (int(v) for v in Pz["wh"])
C = np.array([-R.T @ t for R, t in zip(Pz["R"], Pz["t"])])
down = np.degrees(np.arcsin(np.array([R.T @ np.array([0, 0, 1.0]) for R in Pz["R"]])[:, 2] * -1))
use = [i for i in range(len(names)) if C[i, 2] - center[2] > 3 and down[i] >= args.min_down]
print(f"{len(use)} near-vertical drone photos")

# Height map grid (same layout as ground_views.py: square around the site, 0.25 m cells)
H = np.load(os.path.join(args.cache, "height.npy"))
G = np.load(os.path.join(args.cache, "height_ground.npy"))
cell = 0.25
ext = H.shape[0] * cell / 2
x0, y0 = center[0] - ext, center[1] - ext
ax_y, ax_x = y0 + (np.arange(H.shape[0]) + 0.5) * cell, x0 + (np.arange(H.shape[1]) + 0.5) * cell
hz = RegularGridInterpolator((ax_y, ax_x), H)
obj = RegularGridInterpolator((ax_y, ax_x), (H - G > args.object_height).astype(np.float32))

n = int(round(2 * args.half / args.res))
g = (np.arange(n) + 0.5) * args.res - args.half
gx, gy = np.meshgrid(center[0] + g, center[1] - g)  # image rows go north to south
pts = np.stack([gy.ravel(), gx.ravel()], -1)
X = np.stack([gx.ravel(), gy.ravel(), hz(pts)], -1)

best = np.full(len(X), np.inf)
out = np.zeros((len(X), 3), np.float32)
for i in use:
    Xc = X @ Pz["R"][i].T + Pz["t"][i]
    z = Xc[:, 2]
    ok = z > 0.5
    u = np.where(ok, K[0, 0] * Xc[:, 0] / np.maximum(z, 1e-6) + K[0, 2], -1)
    v = np.where(ok, K[1, 1] * Xc[:, 1] / np.maximum(z, 1e-6) + K[1, 2], -1)
    inside = ok & (u > 1) & (u < W - 2) & (v > 1) & (v < Hh - 2)
    off = np.hypot(u - W / 2, v - Hh / 2) / (W / 2)
    take = inside & (off < best)
    if not take.any():
        continue
    img = np.asarray(Image.open(os.path.join(args.scene_dir, "dataset", "images", names[i])).convert("RGB"), np.float32)
    uu, vv = u[take] - 0.5, v[take] - 0.5
    iu, iv = np.floor(uu).astype(int), np.floor(vv).astype(int)
    au, av = (uu - iu)[:, None], (vv - iv)[:, None]
    out[take] = ((img[iv, iu] * (1 - au) + img[iv, iu + 1] * au) * (1 - av)
                 + (img[iv + 1, iu] * (1 - au) + img[iv + 1, iu + 1] * au) * av)
    best[take] = off[take]

seen = np.isfinite(best).reshape(n, n)
mask = obj(pts).reshape(n, n) > 0.01
mask = binary_dilation(mask, iterations=int(0.3 / args.res))
alpha = (seen & ~mask).astype(np.uint8) * 255
rgba = np.concatenate([out.reshape(n, n, 3).clip(0, 255).astype(np.uint8), alpha[..., None]], -1)
Image.fromarray(rgba).save(args.out)
print(f"{n} x {n} px at {args.res * 100:.0f} cm, {seen.mean():.0%} seen, {(alpha > 0).mean():.0%} usable ground -> {args.out}")

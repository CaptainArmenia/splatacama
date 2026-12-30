"""Masks of the part of each photo that the app draws from the splat: the ground within --radius metres (horizontally)
of the site centre, where beyond it the app's terrain mesh takes over. The ground is a plane fitted to the model's
points inside that radius; each pixel's ray is cut with it. Writes <out dir>/<photo stem>.png (white = site) for
eval_views.py --masks, so a trainer is scored on what visitors see of its model and not on the far ground.

Usage: site_masks.py <dataset dir with sparse/0> <out dir> --center x y z --radius 28 --photos DJI_0019.JPG ...
"""
import argparse
import os

import numpy as np
import pycolmap
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("out_dir")
ap.add_argument("--center", type=float, nargs=3, required=True)
ap.add_argument("--radius", type=float, required=True)
ap.add_argument("--photos", nargs="+", required=True)
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
rec = pycolmap.Reconstruction(os.path.join(args.dataset, "sparse", "0"))
c = np.array(args.center)
P = np.array([p.xyz for p in rec.points3D.values()])
P = P[np.linalg.norm(P[:, :2] - c[:2], axis=1) < args.radius]
A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
keep = np.ones(len(P), bool)
for _ in range(4):  # drop the walls and other points off the ground, refit
    coef = np.linalg.lstsq(A[keep], P[keep, 2], rcond=None)[0]
    r = P[:, 2] - A @ coef
    keep = np.abs(r - np.median(r[keep])) < 0.5
print(f"ground plane from {keep.sum()} of {len(P)} points within {args.radius:.0f} m: slope "
      f"{np.degrees(np.arctan(np.hypot(coef[0], coef[1]))):.1f} degrees, {np.abs(r[keep]).mean():.2f} m mean residual")
n, d = np.array([coef[0], coef[1], -1.0]), coef[2]  # n . X + d = 0
by_name = {im.name: im for im in rec.images.values()}
for name in args.photos:
    im = by_name[name]
    cam = rec.cameras[im.camera_id]
    fx, fy, cx, cy = cam.params[:4]
    T = im.cam_from_world()
    R = T.rotation.matrix()
    o = -R.T @ np.array(T.translation)
    u, v = np.meshgrid(np.arange(cam.width) + 0.5, np.arange(cam.height) + 0.5)
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], -1) @ R  # world directions (R.T applied)
    denom = rays @ n
    t = -(o @ n + d) / np.where(np.abs(denom) < 1e-9, 1e-9, denom)
    X = o + rays * t[..., None]
    mask = (t > 0) & (np.linalg.norm(X[..., :2] - c[:2], axis=-1) < args.radius)
    Image.fromarray((mask * 255).astype(np.uint8)).save(os.path.join(args.out_dir, os.path.splitext(name)[0] + ".png"))
    print(f"{name}: {mask.mean() * 100:.0f}% of the frame is the site")

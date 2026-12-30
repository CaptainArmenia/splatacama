"""Give a reconstruction a level, roughly metric frame when its photos' GPS is too noisy for sfm_pick.py (hand-held phone
photos: Quebrada Cachinales' GPS fits 7 m median on a 15 m site, and model_aligner's frame came out tilted 47 degrees).

Up is the normal of the plane the cameras' horizontal image axis sweeps as the photographer walks around (hand-held
photos have little roll; whichever of the image x and y axes is the flatter set is taken, so photos stored rotated a
quarter turn work). The scale puts the median camera --eye-height metres above the ground points near it. North comes
from a 2D fit of the camera layout to the GPS positions (a rotation only: noisy, but it has every photo to average over).
The origin is the point the optical axes converge on. Writes <scene dir>/sparse/0 (the chosen mapper model),
sparse_enu (levelled) and dataset/ (undistorted to 1920 px), as sfm_pick.py does, and level.json.

Usage: level_from_cameras.py <scene dir> <photo dir> [--model sparse_prior/0] [--eye-height 1.5]
"""
import argparse
import glob
import json
import os
import shutil
import subprocess

import numpy as np
import pycolmap
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("scene_dir")
ap.add_argument("photo_dir")
ap.add_argument("--model", default="sparse_prior/0")
ap.add_argument("--eye-height", type=float, default=1.5)
args = ap.parse_args()
d = args.scene_dir
rec = pycolmap.Reconstruction(os.path.join(d, args.model))
ims = [im for im in rec.images.values() if im.has_pose]
R = np.array([im.cam_from_world().rotation.matrix() for im in ims])
C = np.array([im.projection_center() for im in ims])
P = np.array([p.xyz for p in rec.points3D.values()])

# up: normal of the flatter set of image axes
fits = [np.linalg.svd(R[:, ax, :]) for ax in (0, 1)]
ax = int(np.argmin([f[1][2] / f[1][1] for f in fits]))
up = fits[ax][2][2]
if np.median((C - np.median(P, axis=0)) @ up) < 0:
    up = -up
flatness = float(np.degrees(np.arcsin(np.clip(np.abs(R[:, ax, :] @ up), 0, 1))).mean())

# origin: the point closest to every optical axis
A, b = np.zeros((3, 3)), np.zeros(3)
for Rm, c in zip(R, C):
    z = Rm[2]
    M = np.eye(3) - np.outer(z, z)
    A += M
    b += M @ c
origin = np.linalg.solve(A, b)

# a level basis, then scale from the cameras' height above the ground points near them
e1 = np.cross(up, [1.0, 0, 0]); e1 /= np.linalg.norm(e1)
B = np.stack([e1, np.cross(up, e1), up])  # rows: x, y, up
Cl, Pl = (C - origin) @ B.T, (P - origin) @ B.T
span = np.percentile(np.linalg.norm(Cl[:, :2] - np.median(Cl[:, :2], axis=0), axis=1), 90)
h = []
for c in Cl:
    m = np.linalg.norm(Pl[:, :2] - c[:2], axis=1) < 0.25 * span
    if m.sum() > 30:
        h.append(c[2] - np.percentile(Pl[m, 2], 10))
scale = args.eye_height / float(np.median(h))


def gps(name):
    e = Image.open(os.path.join(args.photo_dir, name)).getexif().get_ifd(0x8825)
    if 2 not in e or 4 not in e:
        return None
    deg = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
    return deg(e[2]) * (-1 if e.get(1) == "S" else 1), deg(e[4]) * (-1 if e.get(3) == "W" else 1)


# north: rotation of the camera layout onto the GPS layout (east, north in metres)
fix = [(i, g) for i, im in enumerate(ims) if (g := gps(im.name))]
turn, gps_scale, gps_fit = 0.0, None, None
if len(fix) >= 10:
    ll = np.array([g for _, g in fix])
    lat0 = np.radians(ll[:, 0].mean())
    G = np.stack([(ll[:, 1] - ll[:, 1].mean()) * np.cos(lat0), ll[:, 0] - ll[:, 0].mean()], -1) * 111320.0
    X = Cl[[i for i, _ in fix], :2] * scale
    X = X - X.mean(0)
    U, S, Vt = np.linalg.svd(X.T @ G)
    if np.linalg.det(U @ Vt) < 0:
        Vt[-1] *= -1
    R2 = (U @ Vt).T  # G ~ X @ R2.T
    turn = float(np.degrees(np.arctan2(R2[1, 0], R2[0, 0])))
    gps_scale = float(np.sqrt((G ** 2).sum() / (X ** 2).sum()))
    gps_fit = float(np.median(np.linalg.norm(X @ R2.T - G, axis=1)))
    B = np.vstack([R2 @ B[:2], B[2]])

rot = pycolmap.Rotation3d(B)
rec.transform(pycolmap.Sim3d(scale, rot, -scale * (B @ origin)))
for sub in ("sparse/0", "sparse_enu", "dataset"):
    shutil.rmtree(os.path.join(d, sub), ignore_errors=True)
shutil.copytree(os.path.join(d, args.model), os.path.join(d, "sparse", "0"))
os.makedirs(os.path.join(d, "sparse_enu"))
rec.write(os.path.join(d, "sparse_enu"))
subprocess.run(["colmap", "image_undistorter", "--image_path", args.photo_dir, "--input_path",
                os.path.join(d, "sparse_enu"), "--output_path", os.path.join(d, "dataset"), "--output_type", "COLMAP",
                "--max_image_size", "1920"], capture_output=True, check=True)
os.makedirs(os.path.join(d, "dataset", "sparse", "0"), exist_ok=True)
for f in glob.glob(os.path.join(d, "dataset", "sparse", "*.bin")):
    shutil.move(f, os.path.join(d, "dataset", "sparse", "0"))
Cn = np.array([im.projection_center() for im in rec.images.values() if im.has_pose])
out = {"model": args.model, "horizontal_image_axis": "xy"[ax], "axis_off_level_deg": flatness, "scale": scale,
       "eye_height": args.eye_height, "north_turn_deg": turn, "gps_scale_ratio": gps_scale, "gps_fit_m": gps_fit,
       "photos": len(ims), "camera_radius_m": float(np.median(np.linalg.norm(Cn[:, :2], axis=1))),
       "camera_height_m": [float(v) for v in np.percentile(Cn[:, 2], [5, 50, 95])]}
json.dump(out, open(os.path.join(d, "level.json"), "w"), indent=1)
print(json.dumps(out, indent=1))

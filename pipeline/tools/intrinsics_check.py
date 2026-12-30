"""Check whether a scene's photos share one set of camera intrinsics, as sfm.sh assumes (--ImageReader.single_camera 1).

Prints the shared camera COLMAP estimated (sparse/0), then tests each photo for its own focal length: with the
reconstructed points held fixed, it refits the photo's pose together with a focal-length scale in the undistorted
model (dataset/sparse/0) and reports how far the scale is from 1. Autofocus changes the focal length a little (a thin
lens focused at distance d is f / (d - f) longer than at infinity: 1.2% at 1 m, 0.12% at 10 m for this 12.29 mm lens),
so the scale is also listed by how far the photo is from what it sees. A scale is only trusted for photos that see
depth (near-vertical photos of flat ground can trade focal length for height); the standard error says how well.

Usage: intrinsics_check.py <scene dir>...
"""
import os
import sys

import numpy as np
import pycolmap
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def check(scene):
    cam = next(iter(pycolmap.Reconstruction(os.path.join(scene, "sparse", "0")).cameras.values()))
    rec = pycolmap.Reconstruction(os.path.join(scene, "dataset", "sparse", "0"))
    pin = next(iter(rec.cameras.values()))
    fx, fy, cx, cy = pin.params[:4]
    xyz = {pid: p.xyz for pid, p in rec.points3D.items()}
    rows = []
    for im in rec.images.values():
        obs = [(p.xy, xyz[p.point3D_id]) for p in im.points2D if p.has_point3D()]
        if len(obs) < 50:
            continue
        uv, X = np.array([o[0] for o in obs]), np.array([o[1] for o in obs])
        T = im.cam_from_world()
        R0, t0 = T.rotation.matrix(), np.array(T.translation)

        def residual(p, fit_scale=True):
            Xc = X @ (Rotation.from_rotvec(p[:3]).as_matrix() @ R0).T + t0 + p[3:6]
            s = 1 + (p[6] if fit_scale else 0)
            return (np.column_stack([fx * s * Xc[:, 0] / Xc[:, 2] + cx, fy * s * Xc[:, 1] / Xc[:, 2] + cy]) - uv).ravel()

        fixed = least_squares(lambda p: residual(np.append(p, 0)), np.zeros(6), loss="soft_l1", f_scale=2.0)
        free = least_squares(residual, np.zeros(7), loss="soft_l1", f_scale=2.0)
        r = residual(free.x)
        J = free.jac
        sigma2 = np.median(np.abs(r)) ** 2 * 2.2  # robust variance of a residual component
        try:
            se = float(np.sqrt(np.linalg.inv(J.T @ J)[6, 6] * sigma2))
        except np.linalg.LinAlgError:
            se = float("inf")
        depth = float(np.median((X @ R0.T + t0)[:, 2]))
        rms = lambda v: float(np.sqrt(np.mean(np.minimum(v.reshape(-1, 2) ** 2, 25).sum(1))))  # px, clipped at 5 px
        rows.append((im.name, len(obs), depth, free.x[6], se, rms(residual(np.append(fixed.x, 0))), rms(r)))
    s, se, depth = np.array([r[3] for r in rows]), np.array([r[4] for r in rows]), np.array([r[2] for r in rows])
    good = se < 0.002
    half_diag = 0.5 * np.hypot(pin.width, pin.height)
    print(f"{os.path.basename(scene.rstrip('/'))}: shared camera {cam.model.name} {cam.width}x{cam.height}, "
          f"f = {cam.params[0]:.1f}, {cam.params[1]:.1f} px, centre {cam.params[2]:.1f}, {cam.params[3]:.1f}, "
          f"distortion {' '.join(f'{v:.4f}' for v in cam.params[4:])}")
    if good.sum() < 5:
        print(f"  only {int(good.sum())} of {len(rows)} photos constrain their own focal length")
        return
    sg = s[good]
    print(f"  {int(good.sum())} of {len(rows)} photos constrain their own focal length (standard error "
          f"{np.median(se[good]) * 100:.2f}%): scale {np.median(sg) * 100:+.2f}% median, {np.std(sg) * 100:.2f}% spread, "
          f"{sg.min() * 100:+.2f}% to {sg.max() * 100:+.2f}%; a 1% change moves the image corner "
          f"{half_diag * 0.01:.0f} px (of {pin.width} px wide)")
    for lo, hi in ((0, 2), (2, 4), (4, 8), (8, 16), (16, 1e9)):
        m = good & (depth >= lo) & (depth < hi)
        if m.any():
            print(f"    {lo}-{hi if hi < 1e9 else ''} m from what it sees: {int(m.sum())} photos, scale "
                  f"{np.median(s[m]) * 100:+.2f}% (median), {np.percentile(s[m], 10) * 100:+.2f}% to "
                  f"{np.percentile(s[m], 90) * 100:+.2f}% (10th-90th percentile)")
    e0, e1 = np.array([r[5] for r in rows]), np.array([r[6] for r in rows])
    print(f"  reprojection error, shared focal length -> each photo its own: {np.median(e0):.2f} -> {np.median(e1):.2f} px "
          f"(median photo), {np.percentile(e0, 95):.2f} -> {np.percentile(e1, 95):.2f} px (95th percentile)")
    worst = sorted((r for r, g in zip(rows, good) if g), key=lambda r: -abs(r[3]))[:3]
    print("  largest: " + ", ".join(f"{r[0]} {r[3] * 100:+.2f}% at {r[2]:.1f} m" for r in worst))


for scene in sys.argv[1:]:
    check(scene)

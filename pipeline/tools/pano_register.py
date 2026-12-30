"""Register a drone 360 panorama (equirectangular) in a site's reconstruction.

The panorama is cut into pinhole views, which are registered in the site's COLMAP model like extra photos (SIFT
features, matched against every site photo, `colmap image_registrator`). All their 2D-3D matches then fit one pose for
the whole panorama: its position and its rotation in the site's East-North-Up frame.

usage: uvp tools/pano_register.py <pano.jpg> <sfm dir> <out dir> [--features sift|aliked]

<sfm dir> holds db.db and sparse_enu/ (the database is copied and the views added to the copy). Writes
<out dir>/matches.npz (each matched point's direction in the panorama's frame and its distance) and pose.json:
  center_enu          the panorama's position, metres, in the model's frame
  enu_from_pano       3x3 rotation, row-major. The panorama's frame is a three.js camera's looking at the image
                      centre: x to its right, y up, z away from it. A pixel (u, v) looks along
                      lon = (u / W - 0.5) * 360, lat = (0.5 - v / H) * 180,
                      (cos lat sin lon, sin lat, -cos lat cos lon)
  centre_azimuth      where the image centre looks, degrees from north toward east; tilt: how far the panorama's up
                      is from the model's up
  views, matches, rms_deg, ...   how well it fits
"""
import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys

import numpy as np
import pycolmap
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

Image.MAX_IMAGE_PIXELS = None

SIZE = 2000        # view size, pixels
FOV = 60.0         # view field of view, degrees: about the site photos' pixels per degree at 2400 px
VIEWS = [(yaw, pitch) for pitch in (-12, -45) for yaw in range(0, 360, 45)] + [(yaw, -78) for yaw in range(0, 360, 90)]


def view_rotation(yaw, pitch):
    """pano_from_view: the view camera's axes (x right, y down, z forward) in the panorama's frame."""
    y, p = np.radians(yaw), np.radians(pitch)
    fwd = np.array([np.cos(p) * np.sin(y), np.sin(p), -np.cos(p) * np.cos(y)])
    right = np.array([np.cos(y), 0.0, np.sin(y)])
    down = np.cross(fwd, right)
    return np.stack([right, down, fwd], 1)


def cut_view(pano, yaw, pitch):
    h, w = pano.shape[:2]
    f = SIZE / 2 / np.tan(np.radians(FOV) / 2)
    px = (np.arange(SIZE) + 0.5 - SIZE / 2) / f
    x, y = np.meshgrid(px, px)
    d = np.stack([x, y, np.ones_like(x)], -1) @ view_rotation(yaw, pitch).T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    lon = np.arctan2(d[..., 0], -d[..., 2])
    lat = np.arcsin(np.clip(d[..., 1], -1, 1))
    u = (lon / (2 * np.pi) + 0.5) * w - 0.5
    v = (0.5 - lat / np.pi) * h - 0.5
    u0 = np.floor(u).astype(np.int64)
    v0 = np.clip(np.floor(v).astype(np.int64), 0, h - 2)
    fu, fv = (u - u0)[..., None], (v - v0)[..., None]
    a = pano[v0, u0 % w].astype(np.float32)
    b = pano[v0, (u0 + 1) % w].astype(np.float32)
    c = pano[v0 + 1, u0 % w].astype(np.float32)
    e = pano[v0 + 1, (u0 + 1) % w].astype(np.float32)
    out = (a * (1 - fu) + b * fu) * (1 - fv) + (c * (1 - fu) + e * fu) * fv
    return out.round().clip(0, 255).astype(np.uint8), f


def run(cmd, log):
    with open(log, "a") as fh:
        fh.write("$ " + " ".join(cmd) + "\n")
        fh.flush()
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode:
        sys.exit(f"failed ({r.returncode}): {' '.join(cmd)}; see {log}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pano")
    ap.add_argument("sfm")
    ap.add_argument("out")
    ap.add_argument("--features", default="sift", choices=["sift", "aliked"])
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    views_dir = os.path.join(out, "views")
    log = os.path.join(out, "colmap.log")
    db = os.path.join(out, "db.db")
    f = SIZE / 2 / np.tan(np.radians(FOV) / 2)
    names = [f"pano/y{yaw:03d}_p{pitch:+03d}.jpg" for yaw, pitch in VIEWS]
    matched = os.path.join(out, "matched.done")   # a rerun after a failure keeps the features and matches
    if not os.path.exists(matched):
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(os.path.join(views_dir, "pano"))
        pano = np.asarray(Image.open(args.pano).convert("RGB"))
        for (yaw, pitch), name in zip(VIEWS, names):
            Image.fromarray(cut_view(pano, yaw, pitch)[0]).save(os.path.join(views_dir, name), quality=95)
        del pano
        shutil.copy(os.path.join(args.sfm, "db.db"), db)
    con = sqlite3.connect(db)
    site_names = [r[0] for r in con.execute("select name from images order by image_id")]
    con.close()

    extract = ["colmap", "feature_extractor", "--database_path", db, "--image_path", views_dir,
               "--ImageReader.single_camera", "1", "--ImageReader.camera_model", "PINHOLE",
               "--ImageReader.camera_params", f"{f},{f},{SIZE / 2},{SIZE / 2}",
               "--FeatureExtraction.use_gpu", "0", "--FeatureExtraction.max_image_size", "2400"]
    match = ["colmap", "matches_importer", "--database_path", db, "--match_type", "pairs",
             "--FeatureMatching.use_gpu", "0"]
    if args.features == "sift":
        extract += ["--SiftExtraction.max_num_features", "8192"]
    else:
        extract += ["--FeatureExtraction.type", "ALIKED_N16ROT"]
        match += ["--FeatureMatching.type", "ALIKED_LIGHTGLUE", "--FeatureMatching.num_threads", "4"]
    if not os.path.exists(matched):
        run(extract, log)
        pairs = os.path.join(out, "pairs.txt")
        with open(pairs, "w") as fh:
            for n in names:
                for s in site_names:
                    fh.write(f"{n} {s}\n")
        run(match + ["--match_list_path", pairs], log)
        open(matched, "w").close()

    reg = os.path.join(out, "registered")
    shutil.rmtree(reg, ignore_errors=True)
    os.makedirs(reg)
    run(["colmap", "image_registrator", "--database_path", db, "--input_path", os.path.join(args.sfm, "sparse_enu"),
         "--output_path", reg], log)

    rec = pycolmap.Reconstruction(reg)
    bearings, points, per_view, centres = [], [], {}, []
    for image in rec.images.values():
        if not image.name.startswith("pano/") or not image.has_pose:
            continue
        yaw, pitch = int(image.name[6:9]), int(image.name[11:14])
        pano_from_view = view_rotation(yaw, pitch)
        n = 0
        for p2 in image.points2D:
            if not p2.has_point3D():
                continue
            ray = np.array([(p2.xy[0] - SIZE / 2) / f, (p2.xy[1] - SIZE / 2) / f, 1.0])  # the view as it was cut
            bearings.append(pano_from_view @ (ray / np.linalg.norm(ray)))
            points.append(rec.points3D[p2.point3D_id].xyz)
            n += 1
        per_view[image.name] = n
        centres.append(image.projection_center())
    if len(bearings) < 30:
        json.dump({"error": "too few matches", "views": per_view}, open(os.path.join(out, "pose.json"), "w"), indent=1)
        sys.exit(f"too few matches ({len(bearings)}) in {len(per_view)} views")
    bearings, points, centres = np.array(bearings), np.array(points), np.array(centres)

    # One pose for the panorama: start from the views' median centre and the rotation that best turns the bearings
    # onto the points' directions, then refine both on the angle between each bearing and its point.
    c0 = np.median(centres, 0)
    dirs = points - c0
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    r0, _ = Rotation.align_vectors(dirs, bearings)

    def residuals(x):
        r = Rotation.from_rotvec(x[:3]) * r0
        d = points - (c0 + x[3:])
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return (np.cross(r.apply(bearings), d)).ravel()

    fit = least_squares(residuals, np.zeros(6), loss="soft_l1", f_scale=np.radians(0.15))
    rot = Rotation.from_rotvec(fit.x[:3]) * r0
    centre = c0 + fit.x[3:]
    d = points - centre
    dist = np.linalg.norm(d, axis=1)
    ang = np.degrees(np.arcsin(np.clip(np.linalg.norm(np.cross(rot.apply(bearings), d / dist[:, None]), axis=1), 0, 1)))
    inl = ang < 0.5
    m = rot.as_matrix()
    fwd, up = -m[:, 2], m[:, 1]
    pose = {
        "pano": os.path.basename(args.pano),
        "features": args.features,
        "center_enu": centre.round(4).tolist(),
        "enu_from_pano": m.round(7).tolist(),
        "centre_azimuth": round(float(np.degrees(np.arctan2(fwd[0], fwd[1])) % 360), 3),
        "tilt_deg": round(float(np.degrees(np.arccos(np.clip(up[2], -1, 1)))), 3),
        "views_registered": len(per_view),
        "views": per_view,
        "matches": int(len(bearings)),
        "inliers_0.5deg": int(inl.sum()),
        "rms_deg": round(float(np.sqrt((ang[inl] ** 2).mean())), 4),
        "median_deg": round(float(np.median(ang)), 4),
        "view_centre_spread_m": np.abs(centres - np.median(centres, 0)).max(0).round(3).tolist(),
        "point_distance_m": [round(float(np.percentile(dist, q)), 1) for q in (5, 50, 95)],
        "moved_from_median_m": fit.x[3:].round(3).tolist(),
    }
    json.dump(pose, open(os.path.join(out, "pose.json"), "w"), indent=1)
    # The matched points as the panorama sees them, for checking a depth map against (tools/pano_depth_fit.py)
    np.savez(os.path.join(out, "matches.npz"), bearings=bearings, distance=dist, angle_deg=ang)
    print(json.dumps(pose, indent=1))


if __name__ == "__main__":
    main()

"""Finish a scene folder from sfm_aliked.sh as sfm.sh does, picking one of its mappers' models: align each model to
the photos' GPS (East-North-Up metres, colmap model_aligner), count the photos placed more than --max-error metres from
their GPS position (DJI's 0, 0 "no fix" positions are left out), keep the model with the most photos left (then the
most points), drop its misplaced photos and undistort it into dataset/ for Brush. A model whose photos don't fit their
GPS within 2 m (median) is not used.

With --old, the chosen model is first moved into the previous model's frame (model_aligner's origin is whichever
photo comes first, and scenes.json's centre and heading were picked in the old frame; Pirka 6 came out 28 m away on
18 Nov 2026), then it prints how the two compare: photos, points, reprojection error, track length and how far the
photos both models have moved. Writes pick.json in the scene folder; exits with 2 when no model is usable.

Usage: sfm_pick.py <scene dir, e.g. Pirka_6_ak> <photo dir> [--old <previous scene dir>] [--max-error 5]
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pycolmap
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("scene_dir")
ap.add_argument("photo_dir")
ap.add_argument("--old")
ap.add_argument("--max-error", type=float, default=5.0)
args = ap.parse_args()
d = args.scene_dir


def gps(name):
    """EXIF latitude, longitude, altitude, or None for a missing or 0, 0 fix."""
    e = Image.open(os.path.join(args.photo_dir, name)).getexif().get_ifd(0x8825)
    if 2 not in e or 4 not in e:
        return None
    deg = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
    lat, lon = deg(e[2]) * (-1 if e.get(1) == "S" else 1), deg(e[4]) * (-1 if e.get(3) == "W" else 1)
    alt = float(e.get(6, 0)) * (-1 if e.get(5) == b"\x01" else 1)
    return None if abs(lat) < 1e-6 and abs(lon) < 1e-6 else (lat, lon, alt)


def ecef(lat, lon, alt):
    a, e2 = 6378137.0, 6.69437999014e-3
    la, lo = np.radians(lat), np.radians(lon)
    n = a / np.sqrt(1 - e2 * np.sin(la) ** 2)
    return np.stack([(n + alt) * np.cos(la) * np.cos(lo), (n + alt) * np.cos(la) * np.sin(lo),
                     (n * (1 - e2) + alt) * np.sin(la)], -1)


def enu(llh, origin):
    la, lo = np.radians(origin[0]), np.radians(origin[1])
    rot = np.array([[-np.sin(lo), np.cos(lo), 0],
                    [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                    [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])
    return (ecef(*np.asarray(llh).T) - ecef(*origin)) @ rot.T


def centers(rec):
    return {im.name: im.projection_center() for im in rec.images.values() if im.has_pose}


def evaluate(model):
    """Align one mapper model to the GPS and measure it."""
    tag = "_".join(model.rstrip("/").split("/")[-2:])  # e.g. sparse_global_0
    out = os.path.join(d, "enu_" + tag)
    os.makedirs(out, exist_ok=True)
    log = subprocess.run(["colmap", "model_aligner", "--input_path", model, "--output_path", out, "--database_path",
                          os.path.join(d, "db.db"), "--ref_is_gps", "1", "--alignment_type", "enu",
                          "--alignment_max_error", "5"], capture_output=True, text=True).stderr
    open(os.path.join(d, f"align_{tag}.log"), "w").write(log)
    r = {"model": model, "enu": out, "aligned": "Alignment succeeded" in log}
    rec = pycolmap.Reconstruction(model)
    r.update(photos=rec.num_reg_images(), points=rec.num_points3D())
    if not r["aligned"]:
        return r
    rec = pycolmap.Reconstruction(out)
    c = centers(rec)
    fixes = {n: g for n in c if (g := gps(n))}
    names = sorted(fixes)
    origin = np.array(fixes[names[0]])
    diff = np.array([c[n] for n in names]) - enu([fixes[n] for n in names], origin)
    err = np.linalg.norm(diff - np.median(diff, axis=0), axis=1)  # any constant offset between the ENU conventions
    misplaced = [n for n, e in zip(names, err) if e > args.max_error]
    r.update(misplaced=misplaced, gps_median=float(np.median(err[err <= args.max_error])) if (err <= args.max_error).any()
             else float("inf"), reprojection=rec.compute_mean_reprojection_error(),
             track_length=rec.compute_mean_track_length())
    return r


models = sorted(p for p in glob.glob(os.path.join(d, "sparse_*", "*")) if os.path.isfile(os.path.join(p, "images.bin")))
cands = [evaluate(m) for m in models]
for r in cands:
    print(f"{r['model']}: {r['photos']} photos, {r['points']} points" + (
        f", {len(r['misplaced'])} misplaced, GPS fit {r['gps_median']:.2f} m (median), reprojection "
        f"{r['reprojection']:.2f} px" if r["aligned"] else ", alignment FAILED"), flush=True)
usable = [r for r in cands if r["aligned"] and r["gps_median"] < 2.0]
if not usable:
    json.dump({"candidates": cands, "chosen": None}, open(os.path.join(d, "pick.json"), "w"), indent=1)
    sys.exit("no usable model")
best = max(usable, key=lambda r: (r["photos"] - len(r["misplaced"]), r["points"]))
print(f"chosen: {best['model']}", flush=True)

# sfm.sh's layout: sparse/0 (the mapper's model), sparse_enu (aligned), dataset/ (undistorted, Brush's input)
for sub in ("sparse/0", "sparse_enu", "dataset"):
    shutil.rmtree(os.path.join(d, sub), ignore_errors=True)
shutil.copytree(best["model"], os.path.join(d, "sparse", "0"))
shutil.copytree(best["enu"], os.path.join(d, "sparse_enu"))
if best["misplaced"]:
    rec = pycolmap.Reconstruction(os.path.join(d, "sparse_enu"))
    for im in list(rec.images.values()):
        if im.name in best["misplaced"] and im.has_pose:
            rec.deregister_frame(im.frame_id)
    rec.write(os.path.join(d, "sparse_enu"))
    print(f"dropped {', '.join(best['misplaced'])}", flush=True)
frame_shift = None
if args.old:
    # model_aligner puts the East-North-Up origin at "the first GPS coordinate", which is not the same photo in every
    # model. scenes.json's centre, the terrain and the app scenes are in the previous model's frame, so move this one
    # there: the median offset of the photos both models have (a pure translation; both are aligned to the same GPS).
    old, new = pycolmap.Reconstruction(os.path.join(args.old, "sparse_enu")), pycolmap.Reconstruction(
        os.path.join(d, "sparse_enu"))
    co, cn = centers(old), centers(new)
    common = sorted(set(co) & set(cn))
    if common:
        frame_shift = np.median(np.array([cn[n] - co[n] for n in common]), axis=0)
        new.transform(pycolmap.Sim3d(1.0, pycolmap.Rotation3d(), -frame_shift))
        new.write(os.path.join(d, "sparse_enu"))
        print(f"moved into the previous model's frame: its origin was {np.linalg.norm(frame_shift):.2f} m away "
              f"({frame_shift[0]:+.2f} east, {frame_shift[1]:+.2f} north, {frame_shift[2]:+.2f} up)", flush=True)
subprocess.run(["colmap", "image_undistorter", "--image_path", args.photo_dir, "--input_path",
                os.path.join(d, "sparse_enu"), "--output_path", os.path.join(d, "dataset"), "--output_type", "COLMAP",
                "--max_image_size", "1920"], capture_output=True, check=True)
os.makedirs(os.path.join(d, "dataset", "sparse", "0"), exist_ok=True)
for f in glob.glob(os.path.join(d, "dataset", "sparse", "*.bin")):
    shutil.move(f, os.path.join(d, "dataset", "sparse", "0"))

result = {"candidates": cands, "chosen": best["model"]}
if args.old:
    old, new = pycolmap.Reconstruction(os.path.join(args.old, "sparse_enu")), pycolmap.Reconstruction(
        os.path.join(d, "sparse_enu"))
    co, cn = centers(old), centers(new)
    common = sorted(set(co) & set(cn))
    shift = np.linalg.norm(np.array([cn[n] - co[n] for n in common]), axis=1) if common else np.zeros(0)
    result["frame_shift"] = None if frame_shift is None else frame_shift.tolist()
    result["old"] = {"photos": len(co), "points": old.num_points3D(), "reprojection": old.compute_mean_reprojection_error(),
                     "track_length": old.compute_mean_track_length(), "common": len(common),
                     "shift_median": float(np.median(shift)) if common else None,
                     "shift_max": float(shift.max()) if common else None,
                     "only_old": sorted(set(co) - set(cn)), "only_new": sorted(set(cn) - set(co))}
    o = result["old"]
    print(f"old: {o['photos']} photos, {o['points']} points, reprojection {o['reprojection']:.2f} px, track length "
          f"{o['track_length']:.2f}; new: {len(cn)} photos, {new.num_points3D()} points, reprojection "
          f"{new.compute_mean_reprojection_error():.2f} px, track length {new.compute_mean_track_length():.2f}; "
          f"photos in both moved {o['shift_median']:.2f} m (median), {o['shift_max']:.2f} m (max)"
          if common else "old: no photos in common", flush=True)
json.dump(result, open(os.path.join(d, "pick.json"), "w"), indent=1, default=float)

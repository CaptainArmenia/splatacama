"""A model to register a 360 panorama in (tools/pano_register.py), for a scene whose COLMAP database is gone: new SIFT
features on the scene's undistorted photos, matched photo to photo, and points triangulated from the poses the scene
already has (<scene dir>/dataset/sparse/0, East-North-Up). The poses are not touched, so the panorama lands in the
frame the scene's splat was trained in.

Usage: uvp tools/pano_sfm.py <scene dir> <out dir>      -> <out dir>/db.db, <out dir>/sparse_enu/
"""
import os, shutil, sqlite3, subprocess, sys
import numpy as np
import pycolmap
scene, out = sys.argv[1:3]
images = os.path.abspath(os.path.join(scene, "dataset", "images")); db = os.path.join(out, "db.db")
RESUME = bool(os.environ.get("RESUME"))   # keep the features and matches of a run that stopped after them
if not RESUME: shutil.rmtree(out, ignore_errors=True)
os.makedirs(os.path.join(out, "known"), exist_ok=True); os.makedirs(os.path.join(out, "sparse_enu"), exist_ok=True)
rec = pycolmap.Reconstruction(os.path.join(scene, "dataset", "sparse", "0"))
posed = sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name)
open(os.path.join(out, "list.txt"), "w").write("".join(im.name + "\n" for im in posed))
T = os.environ.get("THREADS", "6")
def run(*cmd):
    with open(os.path.join(out, "colmap.log"), "a") as fh:
        if subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode: sys.exit("failed: " + " ".join(cmd))
if not RESUME: run("colmap", "feature_extractor", "--database_path", db, "--image_path", images, "--image_list_path", os.path.join(out, "list.txt"),
    "--ImageReader.camera_model", "PINHOLE", "--FeatureExtraction.use_gpu", "0", "--FeatureExtraction.num_threads", T,
    "--SiftExtraction.max_num_features", "6000")
if not RESUME: run("colmap", "exhaustive_matcher", "--database_path", db, "--FeatureMatching.use_gpu", "0", "--FeatureMatching.num_threads", T)
con = sqlite3.connect(db); ids = {n: (i, c) for i, n, c in con.execute("select image_id, name, camera_id from images")}; con.close()
with open(os.path.join(out, "known", "cameras.txt"), "w") as c, open(os.path.join(out, "known", "images.txt"), "w") as f:
    written = {}
    for im in posed:
        i, cid = ids[im.name]; cam = rec.cameras[im.camera_id]
        assert cam.model.name == "PINHOLE", cam.model.name
        if cid in written: assert np.allclose(written[cid], cam.params), "photos of one size with different cameras"
        else: c.write(f"{cid} PINHOLE {cam.width} {cam.height} " + " ".join(f"{v:.8f}" for v in cam.params) + "\n")
        written[cid] = list(cam.params)
        p = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        x, y, z, w = p.rotation.quat
        f.write(f"{i} {w} {x} {y} {z} " + " ".join(f"{v:.8f}" for v in p.translation) + f" {cid} {im.name}\n\n")
open(os.path.join(out, "known", "points3D.txt"), "w").close()
run("colmap", "point_triangulator", "--database_path", db, "--image_path", images, "--input_path", os.path.join(out, "known"),
    "--output_path", os.path.join(out, "sparse_enu"), "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0",
    "--Mapper.fix_existing_frames", "1", "--clear_points", "1")
r = pycolmap.Reconstruction(os.path.join(out, "sparse_enu")); print(out, r.summary().replace("\n", " "))
by = {im.name: im for im in r.images.values()}
move = [np.linalg.norm(by[im.name].projection_center() - im.projection_center()) for im in posed if im.name in by]
print(f"cameras moved by at most {max(move):.4f} m")

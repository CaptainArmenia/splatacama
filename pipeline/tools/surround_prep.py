"""Surroundings from the photos, step 1: a scene's photo cameras and a first depth for every photo.

Exports the cameras of a scene's photos in metres east, north, up from the scene's centre, and what the trained model
(without its sky) shows from each: a depth, and how much of the pixel it covers (little: sky). surround_stereo.py
measures the real depths from there.

Pictures are used as pinhole ones with square pixels: at `scale` 1 a photo is 1936 wide (1936 x 1440 with a focal length
of some 1450 for the Mini 2's 4000 x 3000, 1936 x 1088 with some 1360 for the Mavic 3's 5280 x 2970). The lens's own
numbers are kept in `orig`: fx fy cx cy k1 k2 p1 p2 on the photo's own pixels.

The lens comes from <source>/sparse_enu, or, for the scenes trained again in sites_msplat/, from the folder named by
`lens` in scenes.json (the model their dataset was undistorted from: the same poses).

usage: uvp tools/surround_prep.py <scene id> <out dir>
"""
import json
import os
import sys

import numpy as np
import pycolmap

import surround_slim
import visitor

sid, out = sys.argv[1:3]
WORK = visitor.WORK
cfg = json.load(open(os.path.join(WORK, "scenes.json")))[sid]
os.makedirs(out, exist_ok=True)
und = pycolmap.Reconstruction(os.path.join(WORK, cfg["source"], "dataset", "sparse", "0"))
raw = pycolmap.Reconstruction(os.path.join(WORK, cfg.get("lens", cfg["source"]), "sparse_enu"))
by_name = {im.name: im for im in raw.images.values()}
centre = np.array(cfg["center"], float)
images = sorted((im for im in und.images.values() if im.has_pose), key=lambda im: im.name)
ids = {im.image_id: i for i, im in enumerate(images)}
R, C, orig, size = [], [], [], []
for im in images:
    M = im.cam_from_world().matrix()
    R.append(M[:, :3]); C.append(-M[:, :3].T @ M[:, 3] - centre)
    cam = by_name[im.name].camera; other = by_name[im.name].cam_from_world().matrix()
    assert np.abs(other - M).max() < 1e-3, f"{im.name}: the lens's model has another pose"
    assert cam.model.name == "OPENCV", cam.model
    orig.append(cam.params); size.append((cam.width, cam.height))
R, C = np.array(R), np.array(C)
points = np.array([p.xyz for p in und.points3D.values()]) - centre
errors = np.array([p.error for p in und.points3D.values()])
tracks = [sorted({ids[e.image_id] for e in p.track.elements if e.image_id in ids}) for p in und.points3D.values()]
offs = np.cumsum([0] + [len(t) for t in tracks])
cam = images[0].camera
F = float(cam.params[1]); W = 1936; H = int(round(W * size[0][1] / size[0][0] / 16 - .3)) * 16          # (a multiple of 16, not over the photo's own edge)
assert len(set(size)) == 1, "photos of different sizes"
photos = os.path.join(WORK, os.path.expanduser(cfg["photos"])); assert all(os.path.exists(os.path.join(photos, im.name)) for im in images), photos
s = 0.5; w, h, f = int(W * s), int(H * s), F * s

m = visitor.load(sid, os.path.join(WORK, "splat_nosky", f"{sid}_nosky.splat"))
keep = np.ones(len(m["enu"]), bool)
n = len(images)
Ts, Ds = np.empty((n, h, w), np.float32), np.empty((n, h, w), np.float32)
seen, pu, pv = (np.empty((8, len(keep)), np.float32) for _ in range(3))
for a in range(0, n, 8):
    b = min(n, a + 8)
    Rc = np.ascontiguousarray(R[a:b]); tc = np.ascontiguousarray(np.stack([-R[i] @ C[i] for i in range(a, b)]))
    visitor.draw_views(m["enu"], m["cov6"], m["opacity"], m["rgb"], keep, Rc, tc, f, w / 2, h / 2, w, h,
                       Ts[a:b], Ds[a:b], seen[:b - a], pu[:b - a], pv[:b - a])
depth = np.where(Ts < 0.5, Ds / np.maximum(1 - Ts, 1e-6), 0)
np.savez(os.path.join(out, "cameras.npz"), names=np.array([im.name for im in images]), R=R, C=C, orig=np.array(orig), size=np.array(size),
         F=F, W=W, H=H, points=points, errors=errors, track_offs=offs, tracks=np.concatenate(tracks), photos=os.path.abspath(photos),
         centre=centre)
surround_slim.save(os.path.join(out, "model_depth.npz"), depth=depth.astype(np.float16) if depth.max() < 6e4 else depth, clear=(Ts * 255).astype(np.uint8))
print(n, f"photos of {W} x {H}, focal length {F:.1f};", len(points), "points; the model covers", round(float((Ts < 0.5).mean()), 3), "of their pixels; its depths",
      np.percentile(depth[depth > 0], [1, 25, 50, 75, 99]).round(1))

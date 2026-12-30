"""A viewer frame for a capture of a site that has no scene yet: where the site is in the model, how big, and which
way the start camera looks. Centre: the point the kept photos look at (closest to their viewing axes, reweighted
toward the axes that agree, so a few photos of something else don't pull it), dropped to the ground there (20th
percentile of the model's points around it). Diameter: half the median horizontal distance of the cameras, 4 to 20 m
(the sites so far: cameras 24 m out for a 13 m site, 11 m for 6 m). Heading: analysis.json's heading_for_viewer.
Also prints the centre's latitude and longitude, for the site's entry in the app.

Usage: uvp tools/new_site_frame.py <scene dir with analysis.json, sparse_enu/> <keep list or -> <out frame.json>
"""
import json
import os
import sys

import numpy as np
import pycolmap

d, keep_file, out = sys.argv[1:4]
a = json.load(open(os.path.join(d, "analysis.json")))
rec = pycolmap.Reconstruction(os.path.join(d, "sparse_enu"))
keep = None if keep_file == "-" else {l.strip() for l in open(keep_file) if l.strip()}
ims = [im for im in rec.images.values() if im.has_pose and (keep is None or im.name in keep)]
c = np.array([im.projection_center() for im in ims])
ax = np.array([im.cam_from_world().rotation.matrix()[2] for im in ims])
w = np.ones(len(ims)); p = np.array(a["center_enu"], dtype=float)
for _ in range(12):
    A = np.zeros((3, 3)); b = np.zeros(3)
    for ci, di, wi in zip(c, ax, w):
        P = np.eye(3) - np.outer(di, di); A += wi * P; b += wi * P @ ci
    p = np.linalg.solve(A, b)
    miss = np.linalg.norm(np.cross(p - c, ax), axis=1)
    w = 1.0 / (1.0 + (miss / 2.0) ** 2)
out_dist = np.hypot(*(c[:, :2] - p[:2]).T)
diameter = float(np.clip(round(0.5 * np.median(out_dist)), 4, 20))
pts = np.array([q.xyz for q in rec.points3D.values()])
near = pts[np.hypot(*(pts[:, :2] - p[:2]).T) < diameter / 2]
z = float(np.percentile(near[:, 2], 20)) if len(near) > 50 else float(a["center_enu"][2])
shift = p[:2] - np.array(a["center_enu"][:2])
lat = a["lat"] + shift[1] / 110_850.0
lng = a["lng"] + shift[0] / (111_320.0 * np.cos(np.radians(a["lat"])))
frame = {"center": [round(float(p[0]), 3), round(float(p[1]), 3), round(z, 3)], "heading": a["heading_for_viewer"],
         "diameter": diameter, "radius": round(1.2 * float(np.median(out_dist)), 1), "lat": round(float(lat), 6), "lng": round(float(lng), 6)}
json.dump(frame, open(out, "w"))
print(f"{os.path.basename(d.rstrip('/'))}: centre {np.linalg.norm(shift):.1f} m from the analysis centre, median miss of the axes {np.median(miss):.1f} m, "
      f"cameras {np.median(out_dist):.0f} m out, {len(near)} points around it -> {frame}")

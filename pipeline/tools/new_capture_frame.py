"""A viewer frame for a new capture of a site that already has a scene, before the new model is registered to it:
the live scene's centre (scenes.json lat, lng) carried into the new model's East-North-Up frame through the new
photos' GPS, the ground height from the new model's points around it, and the live scene's heading and diameter.
Both frames are East-North-Up, so the start view comes out like the live scene's, off by the two drones' GPS
difference (a few metres). For a first look with the scene drawn alone (no terrain); not a registration.

Usage: uvp tools/new_capture_frame.py <scene id> <new scene dir with analysis.json and sparse_enu/> <out frame.json>
"""
import json
import os
import sys

import numpy as np
import pycolmap

scene_id, d, out = sys.argv[1:4]
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
scene = json.load(open(os.path.join(here, "scenes.json")))[scene_id]
a = json.load(open(os.path.join(d, "analysis.json")))
north = (scene["lat"] - a["lat"]) * 110_850.0
east = (scene["lng"] - a["lng"]) * 111_320.0 * np.cos(np.radians(a["lat"]))
x, y = a["center_enu"][0] + east, a["center_enu"][1] + north
rec = pycolmap.Reconstruction(os.path.join(d, "sparse_enu"))
p = np.array([pt.xyz for pt in rec.points3D.values()])
near = p[np.hypot(p[:, 0] - x, p[:, 1] - y) < scene["diameter"] / 2]
z = float(np.percentile(near[:, 2], 20)) if len(near) > 50 else a["center_enu"][2]
frame = {"center": [round(float(x), 3), round(float(y), 3), round(z, 3)], "heading": scene["heading"],
         "diameter": scene["diameter"], "radius": scene.get("build", {}).get("fade", 20)}
json.dump(frame, open(out, "w"))
print(f"{scene_id}: live centre is {east:+.1f} m east, {north:+.1f} m north of the new capture's analysis centre; "
      f"{len(near)} points around it, ground {z:.2f} (analysis {a['center_enu'][2]:.2f}) -> {frame}")

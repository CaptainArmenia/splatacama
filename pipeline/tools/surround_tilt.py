"""Surroundings from the photos, step 2b: the scene turned level.

A scene's vertical comes from the drone's GPS. With many photos over a wide place it is a tenth of a degree off; with fifty photos
round one hut, two degrees: the sea's horizon would slope. scenes.json's "level" ([east, north]: degrees the scene leans up
toward each, measured by surround_skyline.py from the sea's horizon and the hills) turns the photos' places here, and the model
wherever the surroundings' steps load it (visitor.load(..., level=True)). Without that entry nothing changes, and
surround_level.py measures the lean for the elevation data and the sea to follow.

usage: uvp tools/surround_tilt.py <scene id> <dir>      -> <dir>/cameras.npz: R, C, points (as they were: R0, C0, points0), level
"""
import json, os, sys
import numpy as np
import visitor
sid, d = sys.argv[1:3]; cfg = json.load(open(os.path.join(visitor.WORK, "scenes.json")))[sid]; p = os.path.join(d, "cameras.npz"); c = dict(np.load(p, allow_pickle=True)); Q = visitor.level_of(cfg)
if Q is None and "R0" not in c: print(f"{sid}: no level given, left as it is"); sys.exit()
R, C, X = (c.get(k + "0", c[k]) for k in ("R", "C", "points")); Q = np.eye(3) if Q is None else Q
c.update(R0=R, C0=C, points0=X, R=R @ Q.T, C=C @ Q.T, points=X @ Q.T, level=np.array(cfg.get("level", [0, 0]), float)); np.savez(p, **c); print(f"{sid}: turned level, it leaned {np.hypot(*c['level']):.2f} degrees up toward {np.degrees(np.arctan2(*c['level'])) % 360:.0f}")

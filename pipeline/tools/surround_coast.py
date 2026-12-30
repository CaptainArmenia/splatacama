"""Surroundings from the photos, step 3b, for a site within some 150 m of the sea: the water's edge and the sea's level from
the photos' own points.

The satellite's shoreline (surround_shore.py) is right to 5-10 m and the elevation data's sea level to 2 m: enough from 150 m
on, far too little at 50 m. Nearer than that the points the photos agree on (surround_points.py) say what is land: all that
lies clearly over the level of the surf. Where there are none (the photos can't agree on moving water, nor see behind a
rock) it is water if the satellite says so, or the shoreline drawn earlier from the photos' colours (splat_actual.py).

usage: tools/dap/.venv/bin/python tools/surround_coast.py <scene id> <dir> [--level metres] [--check checks/env2]
Changes <dir>/dem_patch.npz (sea; the elevation data's own stays as sea_dem) and <dir>/shore.npz: near (water, 0-1, north
up, `near_step` metres a cell, `near_half` metres each way), and `water` within that.
"""
import argparse, os
import cv2
import numpy as np

import scene_level, surround_skyline

ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("dir"); ap.add_argument("--level", type=float); ap.add_argument("--over", type=float, default=.4, help="metres over the sea's level from which a point is land"); ap.add_argument("--check", default="checks/env2")
a = ap.parse_args(); W = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); f32 = lambda m: m.astype(np.float32); half, step = 200.0, .5; n = int(2 * half / step)
p = np.load(os.path.join(a.dir, "points.npz")); x = p["xyz"].astype(float); k = surround_skyline.sure(p) & (np.abs(x[:, :2]).max(1) < half - 1); x, c = x[k], p["rgb"][k].astype(float)
x[:, 2] -= x[:, :2] @ np.load(os.path.join(a.dir, "dem_patch.npz"))["lean"]          # heights over a level sea: the scene leans (surround_level.py)
sh = dict(np.load(os.path.join(a.dir, "shore.npz"))); H, st = float(sh["half"]), float(sh["step"]); far = sh.get("water_sat", sh["water"]); dem = dict(np.load(os.path.join(a.dir, "dem_patch.npz"))); old = float(dem.get("sea_dem", dem["sea"]))
# what is known already: the level measured for the app, where the scene has been turned level since; else the elevation data's
known_ = scene_level.sea_of(a.scene); about, off = (old, 4.0) if known_ is None else (known_, 1.2)
yy, xx = np.mgrid[0:n, 0:n] + .5; e, no = xx * step - half, half - yy * step; sat = cv2.remap(f32(far), f32((e + H) / st - .5), f32((H - no) / st - .5), cv2.INTER_LINEAR)
g = np.load(os.path.join(W, f"actual/{a.scene}_actual.npz")); h_ = int(g["half"]); own = cv2.remap(f32(g["water"]), f32(e + h_ - .5), f32(no + h_ - .5), cv2.INTER_LINEAR)          # (metre cells, south first)
i = ((half - x[:, 1]) / step).astype(int) * n + ((x[:, 0] + half) / step).astype(int); d = np.hypot(x[:, 0], x[:, 1])
# the level: that of the surf, white points by the water. A wave runs up the beach a little: so the lower quarter's
wet = cv2.dilate(((sat > .5) | (own > .5)).astype(np.uint8), np.ones((9, 9), np.uint8)).ravel()[i] > 0; surf = wet & (c.min(1) > 150) & (c.max(1) - c.min(1) < 40) & (d < 130) & (np.abs(x[:, 2] - about) < off)
if a.level is None and surf.sum() <= 300 and known_ is not None: a.level = known_
if a.level is None and surf.sum() <= 300: raise SystemExit("no surf near enough to measure: give --level, or leave this step out")
level = a.level if a.level is not None else float(np.percentile(x[surf, 2], 25))
order = np.lexsort((x[:, 2], i)); u, s0, cnt = np.unique(i[order], return_index=True, return_counts=True); mid = np.full(n * n, np.nan); mid[u] = x[order, 2][s0 + cnt // 2]; num = np.zeros(n * n); num[u] = cnt
high = f32((mid.reshape(n, n) > level + a.over) & (num.reshape(n, n) >= 2)); known = f32(num.reshape(n, n) >= 2); disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)); blur = lambda m, q: cv2.GaussianBlur(m, (0, 0), q)
share = blur(high, 1.2) / np.maximum(blur(known, 1.2), 1e-3); sure = blur(known, 1.2) > .25
water = np.where(sure, share < .5, (sat > .5) | (own > .5)); water = cv2.morphologyEx(cv2.morphologyEx(water.astype(np.uint8), cv2.MORPH_OPEN, disc(3)), cv2.MORPH_CLOSE, disc(2))
q, lab, stat, _ = cv2.connectedComponentsWithStats(water, connectivity=4); touch = np.zeros(q, bool); np.logical_or.at(touch, lab.ravel(), ((sat > .5) & (np.maximum(np.abs(e), np.abs(no)) > half - 5)).ravel()); touch[0] = False; water = touch[lab]          # joined to the open sea
q, lab, stat, _ = cv2.connectedComponentsWithStats((~water).astype(np.uint8), connectivity=4); water |= (stat[lab, cv2.CC_STAT_AREA] * step ** 2 < 8) & ~water          # specks of land
soft = blur(f32(water), 1.5); t = np.clip((np.maximum(np.abs(e), np.abs(no)) - 150) / 45, 0, 1); t = t * t * (3 - 2 * t); near = soft * (1 - t) + sat * t
box = cv2.resize(near, (int(2 * half / st),) * 2, interpolation=cv2.INTER_AREA); m = far.copy(); o = int(round((H - half) / st)); m[o:o + len(box), o:o + len(box)] = box
sh.update(water=f32(m), water_sat=f32(far), near=f32(near), near_half=half, near_step=step); np.savez(os.path.join(a.dir, "shore.npz"), **sh); dem.update(sea=level, sea_dem=old); np.savez(os.path.join(a.dir, "dem_patch.npz"), **dem)
print(f"{a.scene}: the sea lies at {level:.2f} m ({int(surf.sum())} points of surf; the elevation data has {old:.2f}{'' if known_ is None else f', the app {known_:.2f}'}); its nearest edge {np.hypot(e, no)[near > .5].min():.0f} m from the centre; the satellite had {np.mean((sat > .5) != (near > .5)):.1%} of the {2 * half:.0f} m square otherwise")
pic = np.zeros((n * n, 3), np.uint8); o_ = np.argsort(x[:, 2]); pic[i[o_]] = c[o_]; pic = cv2.cvtColor(pic.reshape(n, n, 3), cv2.COLOR_RGB2BGR)
for m, col in ((sat > .5, (255, 0, 255)), (near > .5, (0, 255, 255))): pic[m ^ cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)] = col
cv2.imwrite(os.path.join(a.check, "coast.jpg"), pic)

"""Surroundings from the photos, step 3a: how far the scene's vertical leans, from the sea's horizon in the photos.

A scene's vertical comes from the drone's GPS, and is a tenth to more than half a degree off. Half a degree is a metre in
a hundred: the elevation data and the sea laid level beside such a scene come to lie metres too high on one side and too
low on the other, and the horizon stands apart from the photographed one. Where the photos show the sea's horizon, it is
compared with where a level sea has it; surround_dem.py, run again, then lays the elevation data and the sea leaning as
much as the scene does. Sites without a sea horizon need no file. A scene that surround_tilt.py turned level is only
checked: what it says there should be next to nothing.

usage: tools/dap/.venv/bin/python tools/surround_level.py <dir>      (after surround_dem.py)
  -> <dir>/level.npz: lean (degrees up toward the east, toward the north)
"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
D = sys.argv[1]; c = np.load(os.path.join(D, "cameras.npz"), allow_pickle=True); R, C = c["R"].astype(float), c["C"].astype(float); dem = np.load(os.path.join(D, "dem_patch.npz")); sea = float(dem["sea_dem"] if "sea_dem" in dem.files else dem["sea"])
# bearings where no land stands before the horizon
r = np.exp(np.arange(np.log(150), np.log(40000), .02))[:, None]; az = np.radians(np.arange(0, 360, 1.0) + .5); e, n = r * np.sin(az), r * np.cos(az); z = map_coordinates(dem["far_z"], [(float(dem["far_half"]) - n) / float(dem["far_step"]), (e + float(dem["far_half"])) / float(dem["far_step"])], order=1, mode="nearest")
land = z + r * r / (2 * 6371000 * 1.15) > sea + 1.5; top = np.where(land, np.degrees(np.arctan2(z - 8, r)), -90).max(0).reshape(-1, 4).max(1); open_ = [4 * i for i in range(90) if top[i] < -.5]
el = np.radians(np.arange(-1.6, 1.6, .01))


def horizon(j):
    out = []; im = None
    for b in open_ if abs(R[j][2][2]) < .45 else []:
        E, A = np.meshgrid(el, np.radians(np.arange(b, b + 4, .08)), indexing="ij"); d = np.stack([np.cos(E) * np.sin(A), np.cos(E) * np.cos(A), np.sin(E)], -1) @ R[j].T; w = d[..., 2]
        if w.min() < .3: continue
        x, y = d[..., 0] / w, d[..., 1] / w; fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][j]; q = x * x + y * y; rad = 1 + k1 * q + k2 * q * q; u = fx * (x * rad + 2 * p1 * x * y + p2 * (q + 2 * x * x)) + ox; v = fy * (y * rad + p1 * (q + 2 * y * y) + 2 * p2 * x * y) + oy
        if im is None: im = cv2.imread(os.path.join(str(c["photos"]), str(c["names"][j]))).astype(np.float32)
        if min(u.min(), v.min()) < 20 or u.max() > im.shape[1] - 20 or v.max() > im.shape[0] - 20: continue
        p = cv2.remap(im, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR) @ np.array([.7, .3, 0], np.float32); m = np.median(np.diff(cv2.GaussianBlur(p, (1, 9), 2), axis=0), 1); k = int(m.argmax())
        if m[k] > .25 and p.std(1).mean() < 9: out.append((b + 2, np.degrees(el[k]) + np.degrees(np.sqrt(2 * (C[j][2] - sea) * .87 / 6371000))))
    return out


with ThreadPoolExecutor(8) as ex: q = np.array([o for g in ex.map(horizon, range(len(R))) for o in g])
if len(q) <= 20: sys.exit("too little of the sea's horizon in the photos: leave the scene as it is")
b = np.radians(q[:, 0]); M = np.stack([np.sin(b), np.cos(b)], 1)
# the lean most pieces agree on (some took the edge of a cloud or of the surf for the horizon), then their best fit
g = np.arange(-1.5, 1.501, .02); G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2); on = np.abs(q[:, 1] - (G @ M.T)[np.array([(np.abs(q[:, 1] - k @ M.T) < .05).sum() for k in G]).argmax()]) < .06
for _ in range(6): lean = np.linalg.lstsq(M[on], q[on, 1], rcond=None)[0]; e = q[:, 1] - M @ lean; on = np.abs(e) < max(.03, 2.5 * np.median(np.abs(e[on])))
line = f"{len(q)} pieces of horizon over {len(open_) * 4} degrees; it leans {np.hypot(*lean):.3f} degrees up toward {np.degrees(np.arctan2(*lean)) % 360:.0f}; left over {np.median(np.abs(e[on])):.3f} ({on.mean():.0%} of them used)"
if on.mean() < .6: sys.exit(line + ": too few agree, leave the scene as it is")
if "level" in c.files: print("(turned level already; what is left) " + line); sys.exit()
np.savez(os.path.join(D, "level.npz"), lean=lean); print(line)

"""Surroundings from the photos: where each photo shows open sky or open sea, so that nothing can stand in front of it.

Sky: what is joined to the top of the frame by pixels coloured like sky (blue, or bright and grey) above a skyline.
Sea: bluer than land, where the line of sight comes down on the sea by the elevation data, with its foam.

usage: tools/dap/.venv/bin/python tools/surround_open.py <dir> [folder for the check picture]      -> <dir>/open.npz: open (photos x half the picture's height and width: 0 land, 1 sky, 2 sea)
"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
d = sys.argv[1]; c = np.load(os.path.join(d, "cameras.npz"), allow_pickle=True); names, R, C = c["names"], c["R"], c["C"]
W, H = int(c["W"]) // 2, int(c["H"]) // 2; F = float(c["F"]) / 2; dem = np.load(os.path.join(d, "dem_patch.npz")); sea = float(dem["sea"]); lean = dem["lean"]; half, step = float(dem["half"]), float(dem["step"])
gx, gy = np.meshgrid((np.arange(W) + .5 - W / 2) / F, (np.arange(H) + .5 - H / 2) / F); ray = np.stack([gx, gy, np.ones_like(gx)], -1); ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
LOWEST = -.006 if "level" in c.files else -.03          # how far down sky can be: no farther than the sea's horizon, once the scene is level
def one(i):
    im = cv2.imread(os.path.join(str(c["photos"]), str(names[i]))); fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][i]; im = cv2.resize(im, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    r2 = gx * gx + gy * gy; rad = 1 + k1 * r2 + k2 * r2 * r2; u = fx * (gx * rad + 2 * p1 * gx * gy + p2 * (r2 + 2 * gx * gx)) + ox; v = fy * (gy * rad + p1 * (r2 + 2 * gy * gy) + 2 * p2 * gx * gy) + oy
    im = cv2.remap(im, (u / 4 - .5).astype(np.float32), (v / 4 - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    b, g, r = (im[..., k].astype(np.float32) for k in range(3)); lum = .3 * r + .59 * g + .11 * b; w = ray @ R[i]; up = w[..., 2]
    skyish = ((b > r + 4) & (lum > 105)) | ((lum > 165) & (np.abs(b - r) < 26)); skyish &= up > LOWEST
    n, lab = cv2.connectedComponents((skyish).astype(np.uint8), connectivity=4); top = np.unique(lab[:3][skyish[:3]]); s = np.isin(lab, top[top > 0]) & skyish
    s = cv2.morphologyEx(s.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0; s &= up > LOWEST
    # down to the sea: where the ray meets its level, is it sea there?
    t = (sea + C[i][:2] @ lean - C[i][2]) / np.minimum(up - w[..., :2] @ lean, -1e-4); e, nn = C[i][0] + t * w[..., 0], C[i][1] + t * w[..., 1]; far = np.hypot(e, nn)
    z = map_coordinates(dem["z"], [(half - nn) / step, (e + half) / step], order=1, mode="constant", cval=sea); wet = (up < -.0005) & ((z < sea + 1.5) | (far > half))
    blue = (b > r + 14) & (g > r) & (lum > 60); q = blue & (up < .004)
    q = cv2.morphologyEx(q.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); q = cv2.morphologyEx(q, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(q, connectivity=8); ok = np.zeros(n, bool)
    for k in range(1, n):
        m = lab == k; ok[k] = st[k, cv2.CC_STAT_AREA] > 150 and wet[m].mean() > .35
    out = np.zeros((H, W), np.uint8); out[ok[lab]] = 2; out[s] = 1; return out, im
with ThreadPoolExecutor(8) as ex: got = list(ex.map(one, range(len(names))))
np.savez_compressed(os.path.join(d, "open.npz"), open=np.stack([g[0] for g in got]))
pick = np.linspace(0, len(got) - 1, 12).round().astype(int); tiles = []
for i in pick:
    m, im = got[i]; im = im.copy(); im[m == 1] = im[m == 1] // 2 + np.array([110, 0, 110], np.uint8); im[m == 2] = im[m == 2] // 2 + np.array([0, 120, 0], np.uint8); tiles.append(cv2.resize(im, None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA))
cv2.imwrite(os.path.join(sys.argv[2] if len(sys.argv) > 2 else "checks/env2", "open.jpg"), np.concatenate([np.concatenate(tiles[k:k + 4], 1) for k in range(0, 12, 4)], 0)); print("sky", round(float(np.mean([(g[0] == 1).mean() for g in got])), 3), "sea", round(float(np.mean([(g[0] == 2).mean() for g in got])), 3))

"""How bright each photo of a scene is against the others, measured on what they share: every 3D point of the model
is seen by several photos, and the ratio of its brightness between two of them is the ratio of their exposure (and
light), whatever else is in the frame. Two photos are compared only on the points both see from nearly the same direction (rough ground
is much brighter down-sun than up-sun, which is not exposure). Solves one gain per photo and colour channel from the
pairs' median ratios (weighted least squares, reweighted against outliers), so a change of shutter, a cloud or a drift shows as a step or slope in the gains,
which a photo's mean brightness can't tell from a change of subject. Shadows that moved or vanished are not fixed.

Writes <scene dir>/gains.json: {"names": [...], "stops": [luminance gain of each photo in stops, median 0],
"rgb": [[r, g, b] linear factors that bring the photo to the set's median]}.
With --apply <new scene dir>: also writes a copy of the scene's dataset there with every photo multiplied by its
factors in linear light (sRGB decoded and re-encoded, JPEG quality 95), the model linked unchanged: a training set of
even exposure. Photos with too few shared points keep a factor of 1.

Usage: uvp tools/photo_gains.py <scene dir with dataset/> [--apply <new scene dir>]
"""
import argparse
import json
import os

import numpy as np
import pycolmap
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("scene"); ap.add_argument("--apply"); ap.add_argument("--photos", help="the original photos, for the time and the exposure settings")
ap.add_argument("--window", type=int, default=15)
a = ap.parse_args()
D = os.path.join(a.scene, "dataset")
rec = pycolmap.Reconstruction(os.path.join(D, "sparse", "0"))
ims = sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name)
decode = lambda v: np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
encode = lambda v: np.where(v <= 0.0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - 0.055)
S = 4   # each sample is the mean of an S x S block: less noise, and small pose errors don't matter
obs_i, obs_p, obs_v, raw_ids = [], [], [], []
for i, im in enumerate(ims):
    img = Image.open(os.path.join(D, "images", im.name)).convert("RGB")
    small = np.asarray(img.resize((img.width // S, img.height // S), Image.BOX), dtype=np.float32) / 255
    for p2 in im.points2D:
        if not p2.has_point3D(): continue
        x, y = int(p2.xy[0] / S), int(p2.xy[1] / S)
        if 0 <= x < small.shape[1] and 0 <= y < small.shape[0]:
            v = small[y, x]
            if v.max() < 0.94 and v.min() > 0.03:
                obs_i.append(i); obs_p.append(p2.point3D_id); raw_ids.append(p2.point3D_id); obs_v.append(np.log(decode(v)))
obs_i = np.array(obs_i); obs_v = np.array(obs_v)
_, obs_p = np.unique(np.array(obs_p), return_inverse=True)
n, m = len(ims), obs_p.max() + 1
# Rough ground is brighter with the sun behind the camera than against it, by more than any exposure change, so two
# photos are only compared on the points both see from nearly the same direction (under MAX_ANGLE degrees apart).
MAX_ANGLE = 12.0
centres = np.array([im.projection_center() for im in ims])
order_p = np.argsort(obs_p, kind="stable")
bp = np.searchsorted(obs_p[order_p], np.arange(m + 1))
kept_ids = np.unique(np.array(raw_ids))
X = np.array([rec.points3D[int(k)].xyz for k in kept_ids])
pair = {}
cosmax = np.cos(np.radians(MAX_ANGLE))
for p in range(m):
    k = order_p[bp[p]:bp[p + 1]]
    if len(k) < 2: continue
    ii = obs_i[k]
    rays = centres[ii] - X[p]; rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    close = rays @ rays.T > cosmax
    v = obs_v[k]
    for x, y in zip(*np.nonzero(np.triu(close, 1))):
        pair.setdefault((int(ii[x]), int(ii[y])), []).append(v[x] - v[y])
edges = [(i, j, np.median(np.array(d), 0), len(d)) for (i, j), d in pair.items() if len(d) >= 20]
# gains from the pair differences: least squares with weights, reweighted against outliers
g = np.zeros((n, 3))
degree = np.zeros(n, int)
for i, j, _, c in edges: degree[i] += 1; degree[j] += 1
count = degree
if edges:
    A = np.zeros((len(edges) + 1, n)); B = np.zeros((len(edges) + 1, 3)); w = np.ones(len(edges) + 1)
    for e, (i, j, d, c) in enumerate(edges):
        A[e, i], A[e, j] = 1, -1; B[e] = d; w[e] = min(c, 200) ** 0.5
    A[-1, :] = 1.0 / n; w[-1] = 100
    for _ in range(6):
        g = np.linalg.lstsq(A * w[:, None], B * w[:, None], rcond=None)[0]
        res = np.abs(A[:-1] @ g - B[:-1]).max(1)
        scale = max(np.median(res) * 1.5, 0.02)
        w[:-1] = np.array([min(c, 200) ** 0.5 for *_, c in edges]) / np.maximum(1, res / scale)
    g -= np.median(g[degree >= 2], 0)
MIN = 2   # a photo needs at least this many partners
count = np.where(degree >= MIN, 50, 0)
names = [im.name for im in ims]
# One photo's gain is noisy (a fifth to half a stop), while light and settings change in runs. So the correction is
# the running median over the photos in the order taken (--window, default 15), never across a change of the camera's
# settings (shutter, ISO, aperture from the EXIF of --photos).
key = {nm: (nm, None) for nm in names}
if a.photos:
    for nm in names:
        ex = Image.open(os.path.join(a.photos, nm)).getexif().get_ifd(0x8769)
        key[nm] = (str(ex.get(0x9003, "")) + nm, (float(ex.get(0x829A, 0) or 0), int(ex.get(0x8827, 0) or 0), float(ex.get(0x829D, 0) or 0)))
order = sorted(range(n), key=lambda i: key[names[i]][0])
ok = degree >= MIN
smooth = np.zeros((n, 3)); h = a.window // 2
for k, i in enumerate(order):
    near = [j for j in order[max(0, k - h):k + h + 1] if key[names[j]][1] == key[names[i]][1] and ok[j]]
    smooth[i] = np.median(g[near], 0) if near else 0.0
smooth -= np.median(smooth, 0)
Y = np.array([0.2126, 0.7152, 0.0722])
raw_stops, stops = (g @ Y) / np.log(2), (smooth @ Y) / np.log(2)
factors = np.exp(-smooth)
json.dump({"names": names, "order": [names[i] for i in order], "stops": [round(float(x), 3) for x in stops],
           "raw_stops": [round(float(x), 3) for x in raw_stops], "rgb": [[round(float(x), 4) for x in f] for f in factors],
           "partners": [int(c) for c in degree]}, open(os.path.join(a.scene, "gains.json"), "w"))
so = stops[order]
print(f"{os.path.basename(a.scene.rstrip('/'))}: {n} photos, {len(obs_i)} samples on {m} points, {len(edges)} photo pairs, {int((~ok).sum())} photos without partners; "
      f"brightness against the set's median in stops, smoothed over {a.window} photos: {so.min():+.2f} to {so.max():+.2f} "
      f"(single photos: 5-95% {np.percentile(raw_stops[ok], 5):+.2f} to {np.percentile(raw_stops[ok], 95):+.2f})")
cuts = [0] + [k for k in range(1, n) if abs(so[k] - so[k - 1]) > 0.12 or key[names[order[k]]][1] != key[names[order[k - 1]]][1]] + [n]
runs = [(b, e) for b, e in zip(cuts[:-1], cuts[1:])]
merged = []
for b, e in runs:
    if merged and e - b < 4 and key[names[order[b]]][1] == key[names[order[merged[-1][0]]]][1]: merged[-1] = (merged[-1][0], e)
    else: merged.append((b, e))
fmt = lambda b: (lambda t: f"1/{round(1 / t[0])} s ISO {t[1]}" if t and t[0] else "")(key[names[order[b]]][1])
print("  runs in the order taken: " + "; ".join(f"{names[order[b]]}-{names[order[e - 1]]} ({e - b}) {np.median(so[b:e]):+.2f} {fmt(b)}".rstrip() for b, e in merged[:14]) + (" ..." if len(merged) > 14 else ""))
if a.apply:
    out = os.path.join(a.apply, "dataset")
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    if not os.path.exists(os.path.join(out, "sparse")): os.symlink(os.path.realpath(os.path.join(D, "sparse")), os.path.join(out, "sparse"))
    for im, f in zip(ims, factors):
        v = np.asarray(Image.open(os.path.join(D, "images", im.name)).convert("RGB"), dtype=np.float32) / 255
        v = encode(decode(v) * f)
        Image.fromarray((np.clip(v, 0, 1) * 255 + 0.5).astype(np.uint8)).save(os.path.join(out, "images", im.name), quality=95, subsampling=0)
    for f in ("analysis.json", "keep_checked.txt", "pose_check.json", "sparse_enu", "preview.jpg"):
        if os.path.exists(os.path.join(a.scene, f)) and not os.path.exists(os.path.join(a.apply, f)):
            os.symlink(os.path.realpath(os.path.join(a.scene, f)), os.path.join(a.apply, f))
    print(f"  equalised dataset: {out}")

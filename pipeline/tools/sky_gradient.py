"""The sky's colours over a site, by height above the horizon, read from the site's own photos, for the viewer's
synthetic sky: a smooth gradient in the colours of the day the photos were taken, with the app's own clouds over it.

Every photo pixel whose ray points above the horizon and that looks like sky (not darker or warmer than sky can be)
goes into a 2-degree bin of elevation; each bin's colour is the mean of its bluer 60% (the clear sky between the
clouds; under an overcast, the overcast). Above the highest bin the sky deepens toward the zenith as clear skies do;
below the horizon it turns to the land's own colour in haze (from the cut model, actual/<id>_actual.splat).

Writes sea/<id>_sky.json: {"gradient": [[elevation degrees, r, g, b], ...]} (sRGB 0-255, -90 to 90).
Usage: uvp tools/sky_gradient.py <scene id>
"""
import json, math, os, sys
import numpy as np
import pycolmap
from PIL import Image

sid = sys.argv[1]
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
cfg = json.load(open(os.path.join(WORK, "scenes.json")))[sid]
model = os.path.join(WORK, cfg["source"], "dataset")
rec = pycolmap.Reconstruction(os.path.join(model, "sparse", "0"))
S = 4
bins = np.arange(1, 61, 2.0); samples = [[] for _ in bins]
for im in rec.images.values():
    if not im.has_pose: continue
    cam = rec.cameras[im.camera_id]; fx, fy, cx, cy = cam.params[:4]
    Rt = im.cam_from_world().matrix() if callable(im.cam_from_world) else im.cam_from_world.matrix()
    R = Rt[:, :3]
    img = Image.open(os.path.join(model, "images", im.name)).convert("RGB")
    px = np.asarray(img.resize((img.width // S, img.height // S), Image.BILINEAR)).astype(np.float32)
    v, u = np.mgrid[0:px.shape[0]:3, 0:px.shape[1]:3]
    d = np.stack([(u * S + S / 2 - cx) / fx, (v * S + S / 2 - cy) / fy, np.ones_like(u, float)], -1).reshape(-1, 3) @ R
    el = np.degrees(np.arcsin(d[:, 2] / np.linalg.norm(d, axis=1)))
    c = px[v.ravel(), u.ravel()]
    sky = (el > 1) & (c.mean(1) > 105) & (c[:, 2] >= c[:, 0] - 6)
    k = np.clip(((el - 1) / 2).astype(int), 0, len(bins) - 1)
    for i in np.unique(k[sky]): samples[i].append(c[sky & (k == i)])
grad = []
for e, s in zip(bins, samples):
    if not s: continue
    s = np.concatenate(s)
    if len(s) < 400: continue
    blue = s[:, 2] - s[:, 0]
    grad.append([float(e), *s[blue >= np.percentile(blue, 40)].mean(0)])
if len(grad) < 3:
    grad = [[1.0, 196, 212, 228], [15.0, 150, 185, 222], [40.0, 105, 150, 208]]   # no sky in the photos: a plain clear day
    print(f"{sid}: no sky in the photos, a plain clear sky")
g = np.array(grad)
# smooth along elevation
for c in (1, 2, 3):
    g[:, c] = np.convolve(np.pad(g[:, c], 2, mode="edge"), np.ones(5) / 5, mode="valid")
top = g[-1]; horizon = g[0]
blueness = max(0.0, min(1.0, (top[3] - top[1]) / 60.0))   # how clear the day was
zenith = top[1:] * (1 - blueness * np.array([0.42, 0.30, 0.12]))
# Below the horizon, where the cut model shows no land: the land's own colour seen through the haze (the mean of the
# cut model's splats, half way to the horizon's colour), so what lies beyond the cut reads as hazy ground. The sky's
# own blue there read as water missing from the sea.
ground = horizon[1:] * 0.9
cut = os.path.join(WORK, "actual", f"{sid}_actual.splat")
if os.path.exists(cut):
    sp = np.fromfile(cut, dtype=np.uint8).reshape(-1, 32)
    wgt = sp[:, 27].astype(np.float64)
    land = (sp[:, 24:27] * wgt[:, None]).sum(0) / wgt.sum()
    ground = 0.55 * land + 0.45 * horizon[1:]
out = [[-90.0, *(ground * 0.92)], [-25.0, *ground], [-4.0, *(0.5 * ground + 0.5 * horizon[1:])], [0.0, *horizon[1:]]]
out += [[float(r[0]), *r[1:]] for r in g]
if top[0] < 80: out.append([90.0, *zenith])
out = [[round(r[0], 1)] + [int(round(max(0, min(255, x)))) for x in r[1:]] for r in out]
os.makedirs(os.path.join(WORK, "sea"), exist_ok=True)
json.dump({"gradient": out}, open(os.path.join(WORK, "sea", f"{sid}_sky.json"), "w"))
print(f"{sid}: sky from {len(grad)} bins up to {top[0]:.0f} degrees; horizon {out[3][1:]}, ground {out[1][1:]}, at {out[-2][0]:.0f} degrees {out[-2][1:]}, zenith {out[-1][1:]}")

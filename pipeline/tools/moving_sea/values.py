"""values.py <place>          step 6, after breaks.py. What the shader needs to know of the sea, for every point of the land's mesh

- Metres from the water's edge, metres along the shore, how much later a wave gets there, and which way it runs: read from field.npz.
- The water without its foam: the land's own picture, its foam taken out (field.py). Over the bars foam never clears for long, so there it may be no lighter than water at that distance is (breaks.npz, with place.json's bars bridged from both sides). The colour is held to that from 22 m out on, not at the shore, where it is sand.
- How strong a wave must be to break there, from how often the place was white (breaks.npz); outside the photos' frame, from how often such a distance is.
- Where the still picture can stay, because it shows no foam: at the water's edge and far out.
Writes values.npz: tide (3 float32), water (red, green, blue, how strong), sea (255 for sea, how much can stay, the way the waves run, east and north).
"""
import math, sys
import cv2, numpy as np
from scipy.ndimage import gaussian_filter as gf, map_coordinates as mc
from scipy.special import erfinv
from place import LIGHT, Place, linear, srgb

p = Place(sys.argv[1]); m = p.mesh(); f, b = np.load(p.at("field.npz")), np.load(p.at("breaks.npz")); P, X = float(f["P"]), float(f["X"]); E, N, d = m["E"], m["N"], m["d"]; at = lambda a, order=1: mc(a, [(N + X) / P - .5, (E + X) / P - .5], order=order, mode="nearest")
off = at(f["off"]); runE, runN = at(f["runE"]), at(f["runN"]); l = np.hypot(runE, runN) + 1e-6; runE /= l; runN /= l; sea = (at(f["wet"].astype(np.float32), 0) > .5) & (d < 1450); tide = np.stack([off, at(f["along"]), at(f["arrival"])], -1).astype(np.float32)

bx = b["bx"]; keep = [i for i in range(len(bx)) if not any(lo <= bx[i] < hi for lo, hi in p.bars)]; W = gf(np.stack([np.interp(bx, bx[keep], b["W0"].astype(float)[keep, i]) for i in range(3)], 1), (2, 0), mode="nearest"); usual = np.stack([np.interp(off, bx, W[:, i]) for i in range(3)], -1)
q = f["water"]; good = np.isfinite(q[..., 0]); q = np.nan_to_num(q); w = gf(good.astype(float), 2); q = np.where(good[..., None], q, np.stack([gf(q[..., i], 2) / np.maximum(w, 1e-4) for i in range(3)], -1)); iy, ix = (N - f["wN"][0]) / (f["wN"][1] - f["wN"][0]), (E - f["wE"][0]) / (f["wE"][1] - f["wE"][0])
own = np.stack([mc(q[..., i], [iy, ix], order=1, mode="nearest") for i in range(3)], -1); known = mc((w > .05).astype(float), [iy, ix], order=1, mode="constant")
top = usual * 1.10; k = (own @ LIGHT) / np.maximum(top @ LIGHT, 1e-3); t = np.clip((off - 22) / 16, 0, 1) * np.clip((470 - off) / 60, 0, 1); water = own * (np.where(k > 1, 1 + (k - 1) * (1 - t), k) / np.maximum(k, 1e-3))[..., None]; hue = (t * np.clip((k - 1) * 2.5, 0, 1))[..., None]; water = np.where(known[..., None] > .5, water * (1 - hue) + top * hue, usual)

be, bn = b["E"][0], b["N"][:, 0]; ix, iy = (E - be[0]) / (be[1] - be[0]), (N - bn[0]) / (bn[1] - bn[0]); inside = np.clip(np.minimum.reduce([ix, be.size - 1 - ix, iy, bn.size - 1 - iy]) / 12, 0, 1); seen = mc((b["cnt"] >= 4).astype(float) * b["sea"], [iy, ix], order=1, mode="nearest") * inside
at_distance = np.array([np.median(b["share"][b["sea"] & (b["x"] >= v) & (b["x"] < v + 20)]) for v in range(0, 340, 20)]); k = np.clip((seen - .3) / .6, 0, 1); share = mc(np.nan_to_num(b["share"]), [iy, ix], order=1, mode="nearest") * k + np.interp(off, np.arange(10, 350, 20), at_distance) * (1 - k)
need = np.clip(.5 - .2 * math.sqrt(2) * erfinv(2 * np.clip(share / .52, .02, .98) - 1), 0, 1)

pic = p.picture(); H, w = pic.shape[:2]; light = cv2.blur(linear(pic.astype(np.float32)[..., ::-1] / 255) @ LIGHT.astype(np.float32), (3, 3)); brightest = cv2.dilate(light, np.ones((13, 17), np.uint8)); i = m["inner"]; v = np.zeros(E.shape); v[i:] = m["row"][i:] / 65535. * H; u = np.broadcast_to(np.arange(m["C"]) / m["C"] * w, E.shape).astype(np.float32)
ratio = cv2.remap(brightest, u, v.astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) / np.maximum(water @ LIGHT, 1e-3); stays = 1 - np.clip((ratio - np.where(off < 40, 1.28, 1.5)) / .2, 0, 1); stays = np.where(off < 1.0, 1., stays); stays = np.minimum(stays, cv2.erode(stays.astype(np.float32), np.ones((5, 5), np.uint8))); stays = cv2.GaussianBlur(stays.astype(np.float32), (0, 0), 1.6)

colour = np.zeros((*E.shape, 4), np.uint8); colour[..., :3] = srgb(water); colour[..., 3] = need * 255; np.savez(p.at("values.npz"), tide=tide, water=colour, sea=np.stack([sea * 255, stays * 255, (runE * .5 + .5) * 255, (runN * .5 + .5) * 255], -1).round().astype(np.uint8))
print(f"{sea.sum()} points of the mesh are sea; how strong a wave must be to break: {', '.join('%.2f' % q for q in np.percentile(need[sea & (off < 350)], [10, 50, 90]))} (10, 50, 90 %); the picture stays at {100 * stays[sea & (off > 0) & (off < 30)].mean():.0f} % of the edge and {100 * stays[sea & (off > 400) & (off < 700)].mean():.0f} % far out")

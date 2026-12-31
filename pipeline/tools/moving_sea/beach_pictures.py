"""beach_pictures.py <place> <out.webp>          of a steep beach: the ground the waves uncover, and the water without foam, both from the site's photos, straightened along the beach (beach.py)

No photo shows the whole beach without water, or the whole water without foam: each shows some of it, for the wave that ran just then. So each photo is laid on the beach's real ground (the scene's splats, else the clean surface, else the sea's level; what the ground hides from the camera is left out), and each place takes what shows it best:
  above   the ground: wet gravel, as grey as it gets (the blue on it is the sky in the water that runs off it, and the shader adds that). Where no photo saw it bare, further down, it goes on as it is above
  below   the water: where a photo shows it blue and without white. Its colours are evened out to those of the land's own picture farther out, which takes over there
place.json's "beach" has "pictures": along [from, to], bare and water [from, to] in metres seaward from where most waves end, size [wide, bare high, water high] in pixels, gap (pixels between the two), and for each which photos to take: {"bare": {"0162": limit, ...}, "water": {...}}, the limit being the farthest out it may be trusted: [[along, metres seaward of the beach's line], ...], or for water how good it is (a weight). "grain": [from, to] in metres seaward, where the grain for the rest may come from. "leave_out": {"0162": [from, to]}: where somebody stands on the beach in that photo.
"""
import json, os, sys
import cv2, numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as gf
from beach import Beach, Laid
from place import LIGHT, Place, linear, smooth, srgb

p = Place(sys.argv[1]); b = Beach(p); want = p.beach["pictures"]
s0, s1 = want["along"]; W, Hb, Hw = want["size"]; s = s0 + (np.arange(W) + .5) / W * (s1 - s0)
down = {k: want[k + "_reach"][0] + (np.arange(h) + .5) / h * (want[k + "_reach"][1] - want[k + "_reach"][0]) for k, h in (("bare", Hb), ("water", Hw))}


mean = b.lines(s)[1][None]; laid = Laid(p, b, s); take = lambda name, out: laid.take(name, out, mean)          # (the pictures' rows are metres seaward from where most waves end)


def even(a, w, sigma): n = np.stack([gf(np.where(w > 0, a[..., k], 0) * w, sigma) for k in range(3)], -1); return n / np.maximum(gf(w, sigma), 1e-4)[..., None]


def fill(a, w, sigmas):          # what lies in no photo, from ever wider round it
    out, have = a.copy(), w > .5
    for t in sigmas: g = gf(w, t); q = even(a, w, t); new = ~have & (g > .02); out[new] = q[new]; have |= new
    return out


# the ground
px = ((s1 - s0) / W, (want["bare_reach"][1] - want["bare_reach"][0]) / Hb); total, weights, detail = [], [], []
for name, limit in want["bare"].items():
    a, ok = take(name, down["bare"]); L = np.interp(s, *np.array(limit, float).T, left=-99, right=-99); lo, hi = want.get("leave_out", {}).get(name, (1, 0)); L = np.where((s > lo) & (s < hi), -99, L); rgb = srgb(even(a, ok.astype(float), (.12 / px[1], .12 / px[0]))); blue = rgb[..., 2] - rgb[..., 0]; grey = np.exp(-np.clip(blue - 14, 0, None) / 9.); w = ok * smooth(L - (down["bare"][:, None] + mean), 0, .5) * np.maximum(grey, .02) * (1 - smooth(a @ LIGHT, .45, .6)); m = even(a, w, (.8 / px[1], .8 / px[0])); total.append(m); weights.append(gf(w, (.8 / px[1], .8 / px[0]))); detail.append((np.log((a @ LIGHT) + .004) - np.log((m @ LIGHT) + .004), w, name))
Wt = np.stack(weights); colour = (np.stack(total) * Wt[..., None]).sum(0) / np.maximum(Wt.sum(0), 1e-4)[..., None]; have = np.clip(Wt.sum(0) * 6, 0, 1); colour = fill(colour, have, (20, 40, 80, 160, 320)); k = gf(have, 12)[..., None]; colour = colour * k + np.stack([gf(colour[..., i], 45) for i in range(3)], -1) * (1 - k)
# (under the waves it is as grey as where they have just left it: what blue is left in it goes)
l = colour @ LIGHT; tint = linear(np.array(want.get("wet", [90, 98, 105])) / 255); tint = tint / (tint @ LIGHT); low = smooth(down["bare"][:, None], -1.5, .5); l = l * (1 - low) + np.clip(l, *want.get("wet_light", [.085, .135])) * low; colour = colour * (l / np.maximum(colour @ LIGHT, 1e-4))[..., None] * (1 - low[..., None]) + l[..., None] * tint * low[..., None]
best = np.stack([w for _, w, _ in detail]); order = best.argmax(0); fine = np.take_along_axis(np.stack([d for d, _, _ in detail]), order[None], 0)[0]; seen = best.max(0) > .3; soft = gf(seen.astype(float), 6) > .6; seen &= soft
# (where nobody saw it bare: small pieces of what somebody saw, from anywhere on the beach, laid over each other at random, so that nothing comes back in rows)
rng = np.random.default_rng(4); ph, pw = int(1.5 / px[1]), int(1.8 / px[0]); fine = np.where(seen, fine, 0); flat = fine - gf(fine, .3 / px[0]) / np.maximum(gf(seen.astype(float), .3 / px[0]), .3); whole = cv2.erode(seen.astype(np.uint8), np.ones((ph, pw), np.uint8), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0; r, q = np.nonzero(whole); y = down["bare"][r]; k = (y > want.get("grain", [-.8, 4])[0]) & (y + 1.5 < want.get("grain", [-.8, 4])[1]) & (r % 4 == 0) & (q % 4 == 0); r, q = r[k], q[k]
big = np.array([np.abs(gf(flat[i:i + ph:3, j:j + pw:3], 1.3)).max() for i, j in zip(r, q)]); k = big < np.quantile(big, .5); r, q = r[k], q[k]; std = np.median([flat[i:i + ph, j:j + pw].std() for i, j in zip(r[::7], q[::7])]); w = np.outer(np.hanning(ph + 2)[1:-1], np.hanning(pw + 2)[1:-1]); g = np.zeros((Hb + 3 * ph, W + 3 * pw)); n = np.zeros_like(g); print(len(r), "pieces of bare gravel to choose from")
for y in range(0, Hb + ph + ph // 2, ph // 2):
    for x in range(0, W + pw + pw // 2, pw // 2): m = rng.integers(len(r)); d = flat[r[m]:r[m] + ph, q[m]:q[m] + pw][:, ::rng.choice([-1, 1])]; i, j = y + rng.integers(0, ph // 4), x + rng.integers(0, pw // 4); g[i:i + ph, j:j + pw] += w * d * np.clip(std / max(d.std(), 1e-3), .6, 1.7); n[i:i + ph, j:j + pw] += w * w
g = (g / np.sqrt(np.maximum(n, 1e-3)))[ph // 2:ph // 2 + Hb, pw // 2:pw // 2 + W]
under = smooth(down["bare"][:, None], -2.5, -.5) * np.ones(W); mix = np.clip(gf(seen.astype(float), 5) * 2 - 1, 0, 1); g = np.where(seen, fine, 0) * mix + g * (1 - mix) * under; bare = colour * np.exp(np.clip(g, -1.4, 1.4))[..., None]

# the water
px = ((s1 - s0) / W, (want["water_reach"][1] - want["water_reach"][0]) / Hw); S_, X_ = np.meshgrid(s, down["water"]); E, N = b.place(S_, X_ + mean); land = linear(p.from_above(E, N)[..., ::-1] / 255.).astype(np.float32); parts = []
for name, good in want["water"].items():
    if name == "land": a, ok = land, np.ones(E.shape, bool)
    else: a, ok = take(name, down["water"])
    limit = good if isinstance(good, list) else [[-99, good], [999, good]]; rgb = srgb(even(a, ok.astype(float), (.1 / px[1], .1 / px[0]))); blue = rgb[..., 2] - rgb[..., 0]; clear = smooth(blue, 14, 34) * (1 - smooth((a @ LIGHT), .32, .5)); clear = np.minimum(clear, cv2.erode(clear.astype(np.float32), np.ones((5, 5), np.uint8))); parts.append((a, ok * clear * np.interp(s, *np.array(limit, float).T)[None], name))
wide = (2.5 / px[1], 2.5 / px[0]); Ws = np.stack([gf(w, (.5 / px[1], .5 / px[0])) ** 2 for _, w, _ in parts]); Ws /= np.maximum(Ws.sum(0), 1e-6); lows = [even(a, w, wide) for a, w, _ in parts]; hs = [np.log((a @ LIGHT) + .004) - np.log((m @ LIGHT) + .004) for (a, _, _), m in zip(parts, lows)]
aim = sum(m * gf(k, 10)[..., None] for m, k in zip(lows, Ws)); far = smooth(down["water"][:, None], *want.get("land_from", [12, 20])); it = [n for _, _, n in parts].index("land") if "land" in want["water"] else None; clean = even(land, 1 - smooth(land @ LIGHT, .30, .45), wide); aim = aim * (1 - far[..., None]) + clean * far[..., None]; aim = even(aim, np.ones(E.shape), (1.2 / px[1], 1.2 / px[0]))
h = sum(np.clip(h, -1.2, .9) * k for h, k in zip(hs, Ws)) / np.sqrt(np.maximum((Ws ** 2).sum(0), .3)); water = aim * np.exp(h)[..., None]
out = np.concatenate([srgb(bare), np.repeat(srgb(bare)[-1:], want["gap"] // 2, 0), np.repeat(srgb(water)[:1], want["gap"] - want["gap"] // 2, 0), srgb(water)]).round().clip(0, 255).astype(np.uint8); Image.fromarray(out).save(sys.argv[2], quality=want.get("quality", 86), method=6); np.savez_compressed(p.at("beach_pictures.npz"), bare=bare.astype(np.float16), water=water.astype(np.float16), s=s, bare_x=down["bare"], water_x=down["water"])
print(out.shape, os.path.getsize(sys.argv[2]), "bytes; ground seen bare on %.0f %%, water without foam on %.0f %%" % (100 * seen.mean(), 100 * (np.stack([w for _, w, _ in parts]).max(0) > .3).mean()))

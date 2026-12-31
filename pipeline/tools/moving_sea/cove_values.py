"""cove_values.py <place>          in place of breaks.py and values.py, after cove.py. What the app's src/effects/steepBeach.ts needs to know of the sea, for every point of the land's mesh

- Metres seaward from where most waves end, metres along the beach, how much later a wave ends its run there, and which way it runs: read from field.npz.
- How far out from there the waves break, and how far up beyond it the largest run (beach.py), evened out a little: a front that is in step with its neighbours has no corners. Out in the cove all come from as far.
- How far the nearest rock is that stands in the water.
- How much of the land's own picture shows: all of it, but where the beach has pictures of its own (beach_pictures.py), and how much of the beach there is: none past its ends, where rocks stand.
- The water's colour without its foam, from the land's picture seen from above: the foam in it is cut out and the hole filled from around. And how much of that foam stays between waves. The photos of one spot at different times tell: what lies at a rock's foot comes with each wave and is gone soon after, a line of foam farther from the rocks stays for minutes, and at the cove's mouth (off > 150 m) it is somewhere in between.
Writes values.npz, the same names as values.py's: tide (3 float32), water (4 bytes: metres to where they break x 20, metres up x 40, metres to the rock x 10, how much beach), sea (255 for sea, how much of the land's picture, the way the waves run, east and north), clear (4 bytes: that colour in sRGB, and how much of the foam stays).
"""
import sys
import cv2, numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter as gf, map_coordinates as mc
from beach import Beach
from place import LIGHT, Place, linear, smooth, srgb

p = Place(sys.argv[1]); b = Beach(p); m = p.mesh(); f = np.load(p.at("field.npz")); P, X = float(f["P"]), float(f["X"]); E, N = m["E"], m["N"]; at = lambda a, order=1: mc(a.astype(np.float32), [(N + X) / P - .5, (E + X) / P - .5], order=order, mode="nearest"); reach = p.beach["waves"]["reach"][1]
off, along, late = (at(f[k]) for k in ("off", "along", "arrival")); runE, runN = at(f["runE"]), at(f["runN"]); l = np.hypot(runE, runN) + 1e-6; runE /= l; runN /= l; wet = at(f["wet"], 0) > .5
s, x = b.at(E, N); a0, a1 = p.beach["pictures"]["along"]; close = (np.abs(x) < 16) & (s > a0 - 6) & (s < a1 + 6); t = np.where(close, 1 - smooth(x, 9, 16), 0); off, along = off * (1 - t) + np.where(close, x, 0) * t, along * (1 - t) + np.where(close, s, 0) * t          # (close to the beach straight from its line: the field's half metres are coarse there)
low, mean, _ = b.lines(along); w = np.exp(-.5 * (np.arange(-4, 5) / 1.8) ** 2); high = sum(b.lines(along + d)[2] * v for d, v in zip(range(-4, 5), w)) / w.sum(); k = 1 - smooth(off, 25, 90); off = off - mean * k; low, high = low - mean, mean - high; t = smooth(off, 20, 50); low, high = low * (1 - t) + 6 * t, high * (1 - t) + 2 * t; up, gone = p.beach.get("top", [-6.2, 0])[0], reach + 40; e0, e1 = p.beach["ends"]
beach = smooth(along, e0, e0 + 5) * (1 - smooth(along, e1 - 5, e1)); own = 1 - beach * (1 - smooth(off, *p.beach["pictures"].get("until", [14, 18]))); sea = np.where(close & (s > e0) & (s < e1) & (off < 3), off > up, wet) & (off < gone) & (off > up)


def clear(step=1.):          # the water's colour without foam (light, not sRGB), for places in metres east and north
    west, east, south, north = p.beach["cove"]; e, n = np.meshgrid(np.arange(west - 60, east + 20, step), np.arange(south - 60, north + 20, step)); pic = linear(p.from_above(e, n)[..., ::-1] / 255.); light = pic @ LIGHT; pale = pic.min(-1) / np.maximum(pic.max(-1), 1e-6); foam = binary_dilation((light > .42) | ((light > .24) & (pale > .52)), iterations=2)
    sea_ = mc(f["wet"].astype(np.float32), [(n + X) / P - .5, (e + X) / P - .5], order=0, mode="nearest") > .5; use = (sea_ & ~foam).astype(float); far = smooth(mc(f["off"], [(n + X) / P - .5, (e + X) / P - .5], order=1, mode="nearest"), 100, 150); use *= (far == 0) | (pale < .45)
    for _ in range(3): use *= np.where(far > 0, light < (1.6 - .7 * far) * gf(light * use, 14 / step) / np.maximum(gf(use, 14 / step), 1e-3), True)          # (at the mouth nearly all of it is mixed with some foam: only its darker water counts, and no rock, which is grey)
    out, had = np.zeros(pic.shape), np.zeros(e.shape)
    for sigma in (2.5, 6, 15, 40): weight = gf(use, sigma / step); share = np.clip(weight / .25, 0, 1) * (1 - had); out += share[..., None] * np.stack([gf(pic[..., k] * use, sigma / step) for k in range(3)], -1) / np.maximum(weight, 1e-6)[..., None]; had += share
    out /= np.maximum(had, 1e-6)[..., None]; g = lambda a: cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)[::-1]; shown = srgb(pic).copy(); shown[foam & sea_] = (255, 0, 0); cv2.imwrite(p.at("clear.jpg"), np.concatenate([g(srgb(pic)), g(shown), g(srgb(out) * sea_[..., None])], 1), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return np.stack([mc(out[..., k], [(N - n[0, 0]) / step, (E - e[0, 0]) / step], order=1, mode="nearest") for k in range(3)], -1)


rock = at(f["rock"]); stays = .10 + .75 * smooth(rock, 3, 8); far = smooth(off, 120, 170); stays = stays * (1 - far) + .35 * far
byte = lambda v: np.clip(np.round(v), 0, 255).astype(np.uint8); np.savez(p.at("values.npz"), tide=np.stack([off, along, late], -1).astype(np.float32), water=np.stack([byte(low * 20), byte(high * 40), byte(rock * 10), byte(beach * 255)], -1), sea=np.stack([byte(sea * 255), byte(own * 255), byte((runE * .5 + .5) * 255), byte((runN * .5 + .5) * 255)], -1), clear=np.concatenate([byte(srgb(clear())), byte(stays * 255)[..., None]], -1))
i = sea & (beach > .5) & (off < 1); print(f"{sea.sum()} points of the mesh are sea, {(sea & (off < 20)).sum()} of them within 20 m of the beach; they break {low[i].min():.1f} to {low[i].max():.1f} m out, and the largest run {high[i].min():.1f} to {high[i].max():.1f} m up")

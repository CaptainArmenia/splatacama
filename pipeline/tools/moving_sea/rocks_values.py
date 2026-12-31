"""rocks_values.py <place>          of a shore of boulders, in place of breaks.py and values.py, after rocks.py and rocks_pictures.py. What the app's src/effects/rockyShore.ts needs to know of every point of the land's mesh

Writes values.npz, the same names as values.py's:
- tide (3 float32): metres to the shore; how high the gravel lies there (Place.gravel); how many seconds later than on average a wave gets there;
- water (4 bytes): how much higher this surface lies than the land's mesh, in 80ths of a metre (rocks.py says why); how far it hides splats under it, 255 for all; metres to a rock x 10; nothing;
- sea (4 bytes): 255 for sea; how much of the land's own picture shows, not the calm one of rocks_pictures.py, which counts where it ever turns white and some metres round it; the way the waves run, east and north;
- clear (4 bytes): the water's colour without foam, in sRGB, and how much of the foam in the land's picture stays between waves.
"""
import sys
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt as edt, gaussian_filter as gf, map_coordinates as mc
from place import LIGHT, Place, linear, smooth, srgb

p = Place(sys.argv[1]); k = p.rocks; w = k["waves"]; m = p.mesh(); west, east, south, north = k["box"]; px = k["px"]; f = np.load(p.at("field.npz")); P, X = float(f["P"]), float(f["X"]); at = np.arange(-X, X, P) + P / 2; E, N = np.meshgrid(at, at); shore, wet = f["shore"], f["wet"]          # (with the rocks in it: they're splats)
pics = np.load(p.at("rocks.npz")); px = k["px"]; ME, MN = m["E"], m["N"]; on = lambda a, order=1: mc(a.astype(np.float32), [(MN + X) / P - .5, (ME + X) / P - .5], order=order, mode="nearest"); over = lambda a, out=0.: np.where((ME > west) & (ME < east) & (MN > south) & (MN < north), mc(a.astype(np.float32), [(north - MN) / px - .5, (ME - west) / px - .5], order=1, mode="nearest"), out)
out = np.hypot(ME, MN); off, late, fromrock = np.maximum(on(shore), out - w["round"]), on(f["arrival"]), on(f["rock"]);          # (from so far round the site on, the shore too counts as the open sea: it passes into the still picture)
rE, rN = on(f["runE"]), on(f["runN"]); l = np.hypot(rE, rN) + 1e-6; rise = over(pics["rise"], -1.2); gravel = rise > -1.15
surfs = (pics["needs"] > -2.6).astype(np.float32); surfs = edt(surfs < .5) * px; inbox = np.minimum(np.minimum(E - west, east - E), np.minimum(N - south, north - N)); calm = np.maximum(over(1 - smooth(surfs, .5, 5.)) * smooth(on(inbox), 0, 6), gravel); own = 1 - calm          # the calm picture counts where it ever turns white, and some metres round it
sea = np.where(out < X - 1, on(wet.astype(np.float32), 0) > .5, m["water"]) | ((off < 1.2) & (calm > .5)) | gravel; sea &= off < w["reach"][1] + 40
if "gravel" in k: high = pics["rise"]; ends = lambda m: edt(~m) * px < .45; sea &= over(ends(high > .6) & ends(high < -1.15)) < .5          # (where dry gravel ends beside water, a triangle from one to the other would pass through all heights between, and be under water in part)
level, lean = p.sea(); lift = np.where(sea, over(f["top"], .03) - (m["U"] - level - ME * lean[0] - MN * lean[1]), 0).clip(0, 3.18); hides = np.where(sea, 1 - smooth(out, 55, 75), 0) * (1 - smooth(over(np.where(pics["rise"] > 1, p.gravel(*(q.astype(float) for q in np.meshgrid(west + (np.arange(pics["rise"].shape[1]) + .5) * px, north - (np.arange(pics["rise"].shape[0]) + .5) * px)))[2], 0.)), 1.8, 2.8)); lift *= 1 - smooth(out, 55, 75); hides *= 1 - over(f["lone"])          # (behind the highest water it lies under the splats, as the land does, and round a lone rock)


def clear(step=1.):          # the water's colour without foam (light, not sRGB): the calm picture's, and beyond it the land's own with the foam cut out
    e_, n_ = np.meshgrid(np.arange(-X, X, step), np.arange(-X, X, step)); pic = linear(p.from_above(e_, n_)[..., ::-1] / 255.); light = pic @ LIGHT; pale = pic.min(-1) / np.maximum(pic.max(-1), 1e-6); foam = binary_dilation((light > .30) | ((light > .16) & (pale > .42)) | (pale > .5), iterations=1); here = mc(shore.astype(np.float32), [(n_ + X) / P - .5, (e_ + X) / P - .5], order=1, mode="nearest") > 0; use = (here & ~foam).astype(float)
    inside = (e_ > west + 1) & (e_ < east - 1) & (n_ > south + 1) & (n_ < north - 1); q = np.stack([mc(gf(pics["water"][..., i].astype(np.float32), .4 / px), [(north - n_) / px - .5, (e_ - west) / px - .5], order=1, mode="nearest") for i in range(3)], -1); good = inside & (q.min(-1) / np.maximum(q.max(-1), 1e-6) < .5) & (q @ LIGHT < .2); pic = np.where(good[..., None], q, pic); use = np.where(inside, good & here, use)
    out, had = np.zeros(pic.shape), np.zeros(e_.shape)
    for sigma in (2.5, 6, 15, 40): weight = gf(use.astype(float), sigma / step); share = np.clip(weight / .25, 0, 1) * (1 - had); out += share[..., None] * np.stack([gf(pic[..., i] * use, sigma / step) for i in range(3)], -1) / np.maximum(weight, 1e-6)[..., None]; had += share
    out /= np.maximum(had, 1e-6)[..., None]; return np.stack([mc(out[..., i], [(MN + X) / step, (ME + X) / step], order=1, mode="nearest") for i in range(3)], -1)


byte = lambda v: np.clip(np.round(v), 0, 255).astype(np.uint8); np.savez(p.at("values.npz"), tide=np.stack([off, rise, late], -1).astype(np.float32), water=np.stack([byte(lift * 80), byte(hides * 255), byte(fromrock * 10), byte(0 * off)], -1), sea=np.stack([byte(sea * 255), byte(own * 255), byte((rE / l * .5 + .5) * 255), byte((rN / l * .5 + .5) * 255)], -1), clear=np.concatenate([byte(srgb(clear())), byte(np.full(off.shape, 40))[..., None]], -1)); print(f"{sea.sum()} points of the mesh are sea, {(sea & (own < .5)).sum()} of them on the calm picture")

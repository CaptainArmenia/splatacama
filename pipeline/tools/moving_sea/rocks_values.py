"""rocks_values.py <place>          of a shore of boulders, in place of breaks.py and values.py, after rocks.py and rocks_pictures.py. What the app's src/effects/rockyShore.ts needs to know of every point of the land's mesh

Writes values.npz, the same names as values.py's:
- tide (3 float32): metres to the shore; how high the gravel lies there (Place.gravel); how many seconds later than on average a wave gets there;
- water (4 bytes): how much higher this surface lies than the land's mesh, in 80ths of a metre (rocks.py says why); how far it hides splats under it, 255 for all; metres to a rock x 10; nothing;
- sea (4 bytes): 255 for sea; how much of the land's own picture shows, not the calm one of rocks_pictures.py, which counts where it ever turns white and some metres round it; the way the waves run, east and north;
- clear (4 bytes): the water's colour without foam, in sRGB, and how much of the foam in the land's picture stays between waves.
In place.json's "rocks", all of it may be left out:
  as_far       [from, to]: as many metres from the site the surface lies higher than the mesh and hides splats; from the one on to the other that fades out (55, 75)
  only_gravel  it does so on gravel alone: where no foam stands in the splats, and nobody gets near the rest of the shore, nothing has to be hidden
  whites       how readily a spot must turn white for the calm picture to count there (-2.6). 9: nowhere but on gravel. The rest of the shore keeps the land's own picture, which is far sharper; its foam comes and goes with the waves (seaWhites in the app)
  painted      true: rocks that only the land's picture has, and no splats: that stays there, and doesn't drift for some metres round them. "still": it doesn't drift there, but the calm picture counts as elsewhere (it has those rocks too: rocks_pictures.py's coves with stones ["land"])
  gravel.calm  [from, to]: how many metres round the gravel the calm picture counts
  calm         [[west, east, south, north], ...]: there it counts too, where a boat lies in the land's own
  still        the same, for water that stays as it is: the glare of the sun, in a bay nobody gets near
  unseen       metres: where no photo of 'water' sees the sea for so many metres round a spot (a pool behind a ridge), the land's own picture stays there too
  ashore       how many metres of land by the shore count as sea where the calm picture does (99: all up to 1.2 m from the water)
"""
import sys
import cv2, numpy as np
from scipy.ndimage import binary_closing, binary_dilation, binary_opening, distance_transform_edt as edt, gaussian_filter as gf, map_coordinates as mc
from place import LIGHT, Grid, Place, linear, smooth, srgb

p = Place(sys.argv[1]); k = p.rocks; w = k["waves"]; m = p.mesh(); lighter, paler = p.lighter(); west, east, south, north = k["box"]; px = k["px"]; f = np.load(p.at("field.npz")); P, X = float(f["P"]), float(f["X"]); at = np.arange(-X, X, P) + P / 2; E, N = np.meshgrid(at, at); shore, wet = f["shore"], f["wet"]          # (with the rocks in it: they're splats)
pics = np.load(p.at("rocks.npz")); px = k["px"]; ME, MN = m["E"], m["N"]; on = lambda a, order=1: mc(a.astype(np.float32), [(MN + X) / P - .5, (ME + X) / P - .5], order=order, mode="nearest"); over = lambda a, out=0.: np.where((ME > west) & (ME < east) & (MN > south) & (MN < north), mc(a.astype(np.float32), [(north - MN) / px - .5, (ME - west) / px - .5], order=1, mode="nearest"), out)
out = np.hypot(ME, MN); off, late, fromrock = np.maximum(on(shore), out - w["round"]), on(f["arrival"]), on(f["rock"]);          # (from so far round the site on, the shore too counts as the open sea: it passes into the still picture)
rE, rN = on(f["runE"]), on(f["runN"]); l = np.hypot(rE, rN) + 1e-6; rise = over(pics["rise"], -1.2); gravel = rise > -1.15
surfs = (pics["needs"] > k.get("whites", -2.6)).astype(np.float32); surfs = edt(surfs < .5) * px; inbox = np.minimum(np.minimum(E - west, east - E), np.minimum(N - south, north - N)); calm = np.maximum(over(1 - smooth(surfs, .5, 5.)) * smooth(on(inbox), 0, 6), gravel); near = k.get("gravel", {}).get("calm")
if near: calm = np.maximum(calm, over(1 - smooth(edt(pics["rise"] < -1.19) * px, *near)))
if "unseen" in k: calm = np.maximum(calm * smooth(over(gf(np.minimum(pics["seen"], 5.).astype(np.float32), k["unseen"] / px)), .7, 1.6), gravel)          # (the calm picture is made up where no photo sees the water, and the land's own is sharper)
if k.get("painted"):          # (looked for as far as the waves go, not in the box alone: the picture drifts there too)
    before = k.get("as_before"); g = Grid(p, k["box"], px) if before else Grid(p, [-X, X, -X, X], .4); px = g.px; up = pics["rise"] if before else p.gravel(g.E, g.N)[0]; on_g = lambda a, e_, n_: mc(a.astype(np.float32), [(g.north - n_) / px - .5, (e_ - g.west) / px - .5], order=1, mode="nearest"); light = g.land @ LIGHT; water = (g.field("wet", 0) > .5) & (up < -1.19); usual = np.median(light[water]); ok = water & (light > .5 * usual) & (light < 2 * usual); usual = gf(np.where(ok, light, 0), 8 / px) / np.maximum(gf(ok.astype(np.float32), 8 / px), 1e-3)
    disk = lambda r: np.hypot(*np.mgrid[-int(r + 1):int(r + 1) + 1, -int(r + 1):int(r + 1) + 1]) <= r; dark = water & (light < .45 * usual); dark = binary_opening(binary_closing(dark, disk(.6 / px)), disk(.45 / px)) & (up < -1.19); apart = np.where((ME > g.west) & (ME < g.east) & (MN > g.south) & (MN < g.north), on_g(edt(~dark) * px, ME, MN), 99. if before else 1e9)
    print(f"{dark.sum() * px * px:.0f} m2 of rock in the water are in the land's picture alone"); off = np.minimum(off, apart); calm = calm if k["painted"] == "still" else np.where(gravel, calm, calm * smooth(apart, .5, 3.5)); bare_of_rock = edt(~cv2.dilate((dark | ~(water | (up > -1.19))).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)) * px > 2; px = k["px"]
own = 1 - calm          # the calm picture counts where it ever turns white, and some metres round it
def boxes(which, soft): return np.max([0 * ME] + [smooth(np.minimum(np.minimum(ME - b[0], b[1] - ME), np.minimum(MN - b[2], b[3] - MN)), 0, soft) for b in k.get(which, [])], 0)
own *= 1 - boxes("calm", 5); rests = boxes("still", 12)
sea = np.where(out < X - 1, on(wet.astype(np.float32), 0) > .5, m["water"]) | ((off < 1.2) & (calm > .5) & (on(edt(~(shore > 0)) * P) < k.get("ashore", 99))) | gravel; sea &= off < w["reach"][1] + 40; sea &= ~p.behind_gravel(ME, MN) | (not k.get("hills"))
if "gravel" in k: high = pics["rise"]; ends = lambda m: edt(~m) * px < .45; sea &= over(ends(high > .6) & ends(high < -1.15)) < .5          # (where dry gravel ends beside water, a triangle from one to the other would pass through all heights between, and be under water in part)
level, lean = p.sea(); from_, to_ = k.get("as_far", (55, 75)); lift = np.where(sea, over(f["top"], .03) - (m["U"] - level - ME * lean[0] - MN * lean[1]), 0).clip(0, 3.18); hides = np.where(sea, 1 - smooth(out, from_, to_), 0) * (1 - smooth(over(np.where(pics["rise"] > 1, p.gravel(*(q.astype(float) for q in np.meshgrid(west + (np.arange(pics["rise"].shape[1]) + .5) * px, north - (np.arange(pics["rise"].shape[0]) + .5) * px)))[2], 0.)), 1.8, 2.8)); lift *= 1 - smooth(out, from_, to_); on_gravel = smooth(rise, -1.2, -1.05) if k.get("only_gravel") else 1; lift, hides = lift * on_gravel, hides * on_gravel; hides *= 1 - over(f["lone"])          # (behind the highest water it lies under the splats, as the land does, and round a lone rock)


def clear(step=1.):          # the water's colour without foam (light, not sRGB): the calm picture's, and beyond it the land's own with the foam cut out
    e_, n_ = np.meshgrid(np.arange(-X, X, step), np.arange(-X, X, step)); lighter, paler = p.lighter(e_, n_); deep = p.deep(e_, n_); pic = linear(p.from_above(e_, n_)[..., ::-1] / 255.); light = pic @ LIGHT; pale = pic.min(-1) / np.maximum(pic.max(-1), 1e-6); foam = binary_dilation((light < deep) | (light > .30 + lighter) | ((light > .16 + lighter) & (pale > .42 + paler)) | (pale > .5 + paler), iterations=1); here = mc(shore.astype(np.float32), [(n_ + X) / P - .5, (e_ + X) / P - .5], order=1, mode="nearest") > 0; use = (here & ~foam).astype(float)
    inside = (e_ > west + 1) & (e_ < east - 1) & (n_ > south + 1) & (n_ < north - 1); q = np.stack([mc(gf(pics["water"][..., i].astype(np.float32), .4 / px), [(north - n_) / px - .5, (e_ - west) / px - .5], order=1, mode="nearest") for i in range(3)], -1); good = inside & (q.min(-1) / np.maximum(q.max(-1), 1e-6) < .5 + paler) & (q @ LIGHT < .2 + lighter) & (q @ LIGHT >= deep); pic = np.where(good[..., None], q, pic); use = np.where(inside, good & here, use)
    if k.get("painted") is True: use = use * np.where((e_ > g.west) & (e_ < g.east) & (n_ > g.south) & (n_ < g.north) | bool(before), mc(bare_of_rock.astype(np.float32), [(g.north - n_) / g.px - .5, (e_ - g.west) / g.px - .5], order=1, mode="nearest"), 1.)          # (the picture is blurred at the feet of the rocks: grey)
    out, had = np.zeros(pic.shape), np.zeros(e_.shape)
    for sigma in (2.5, 6, 15, 40): weight = gf(use.astype(float), sigma / step); share = np.clip(weight / .25, 0, 1) * (1 - had); out += share[..., None] * np.stack([gf(pic[..., i] * use, sigma / step) for i in range(3)], -1) / np.maximum(weight, 1e-6)[..., None]; had += share
    out /= np.maximum(had, 1e-6)[..., None]; return np.stack([mc(out[..., i], [(MN + X) / step, (ME + X) / step], order=1, mode="nearest") for i in range(3)], -1)


byte = lambda v: np.clip(np.round(v), 0, 255).astype(np.uint8); np.savez(p.at("values.npz"), tide=np.stack([off, rise, late], -1).astype(np.float32), water=np.stack([byte(lift * 80), byte(hides * 255), byte(fromrock * 10), byte(0 * off)], -1), sea=np.stack([byte(sea * (1 - rests) * 255), byte(own * 255), byte((rE / l * .5 + .5) * 255), byte((rN / l * .5 + .5) * 255)], -1), clear=np.concatenate([byte(srgb(clear())), byte(np.full(off.shape, 40))[..., None]], -1)); print(f"{sea.sum()} points of the mesh are sea, {(sea & (own < .5)).sum()} of them on the calm picture")

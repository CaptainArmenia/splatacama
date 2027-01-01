"""far_sea.py <place>          for a site on a hill, from where the sea begins hundreds of metres off: in place of rocks.py, rocks_pictures.py and rocks_values.py

Nobody gets near that water: no gravel, no splats to hide, no surface to lift. What moves is the land's own picture of it, which goes with the wind, the swell's faint bands, and the surf. Where another site by the same shore already has its surf measured from close by, that one's pictures serve here too: the very same file, laid where it belongs in this site's frame.
Writes field.npz (on a grid of 'cell' metres, out to 'span' metres from the site: when a wave gets where, as in rocks.py), rocks.npz (the other site's measurements, where they lie here), values.npz (as rocks_values.py does) and far_sea.jpg to look at: the land's picture from above with a front every ten seconds, what is land (dark), and where the other site's pictures count (yellow).
place.json's "rocks":
  waves    {period, near, far, within, towards, reach, round, under}: as in rocks.py. Out at sea a swell of 14.6 s goes at 12 metres a second. under: how many waves are under way at once at the most, out to where they pass into the still picture (12; the app's ROCK_UNDER_WAY)
  from_afar  {cell, span, painted}: that grid; painted: as far as how many metres from the site rocks that only the land's picture has are looked for. There it doesn't drift
  of       {place, at, soft}: the other site's folder; where its centre lies here, metres east and north, as the pictures of both lie best over each other (near the GPS's difference: seen so flat, the same rocks are some metres nearer or farther off); and over how many metres its pictures end. There the rocks are still those of this site's own picture, seen from here: the app tells them by how dark they are
  sea      as elsewhere (pack_sea.py). tone: what the other site's water is multiplied by, to look as it does from here; this script prints what fits
"""
import json, os, sys
import cv2, numba as nb, numpy as np
from scipy.ndimage import binary_closing, binary_dilation, binary_opening, distance_transform_edt as edt, gaussian_filter as gf, map_coordinates as mc
from place import LIGHT, ROOT, Place, linear, smooth, srgb

p = Place(sys.argv[1]); k = p.rocks; w, far = k["waves"], k["from_afar"]; P, X = float(far["cell"]), float(far["span"]); m = p.mesh(); at = np.arange(-X, X, P) + P / 2; E, N = (a.astype(np.float32) for a in np.meshgrid(at, at)); disk = lambda r: np.hypot(*np.mgrid[-int(r + 1):int(r + 1) + 1, -int(r + 1):int(r + 1) + 1]) <= r
wet = p.on_mesh(E, N, m["water"].astype(float)) > .5; _, lab, st, _ = cv2.connectedComponentsWithStats((~wet).astype(np.uint8)); land, holds = (np.isin(lab, np.flatnonzero(st[:, 4] * P * P > many)) & ~wet for many in (60, 2500)); shore, deep = ((edt(~a) * P).astype(np.float32) for a in (land, holds)); del lab          # (a rock of some metres doesn't hold up a swell a hundred metres long)


@nb.njit(cache=False)
def sweep(T, sea, slow, h, rounds):          # the soonest a front can be there (as in rocks.py)
    H, W = T.shape
    for r in range(rounds):
        most = 0.
        for d in range(4):
            for y in (range(H) if d < 2 else range(H - 1, -1, -1)):
                for i in range(W):
                    x = i if d % 2 == 0 else W - 1 - i
                    if not sea[y, x]: continue
                    a, b = min(T[y, x - 1] if x else 1e9, T[y, x + 1] if x < W - 1 else 1e9), min(T[y - 1, x] if y else 1e9, T[y + 1, x] if y < H - 1 else 1e9); f = slow[y, x] * h; t = min(a, b) + f if abs(a - b) >= f else .5 * (a + b + np.sqrt(2 * f * f - (a - b) ** 2))
                    if t < T[y, x] - 1e-6: most = max(most, T[y, x] - t); T[y, x] = t
        if most < 1e-3: return r + 1
    return rounds


pace = w["near"] + (w["far"] - w["near"]) * (1 - np.exp(-deep / w["within"])); e, n = np.sin(np.radians(w["towards"])), np.cos(np.radians(w["towards"])); T = np.full(E.shape, 1e9); edge = np.zeros(E.shape, bool); edge[:, 0 if e > 0 else -1] = True; edge[0 if n > 0 else -1] = True; edge &= ~holds; T[edge] = ((E * e + N * n) / w["far"])[edge]; rounds = sweep(T, ~holds, (1 / pace).astype(np.float64), P, 20)
ok = T < 1e8; off_land = edt(~ok, return_indices=True); T = (T[tuple(off_land[1])] + off_land[0] * P / w["near"]).astype(np.float32); del off_land


def over(box, a, out=0., order=1):          # a picture of that box at the grid's or the mesh's places
    W_, E_, S_, N_ = box; h, wide = a.shape; return lambda x, y: np.where((x > W_) & (x < E_) & (y > S_) & (y < N_), mc(a.astype(np.float32), [(N_ - y) / (N_ - S_) * h - .5, (x - W_) / (E_ - W_) * wide - .5], order=order, mode="nearest"), out)


# the other site's pictures: where they count
of = k.get("of"); parts = None; ME, MN = m["E"], m["N"]; calm_at = calm_grid = None
if of:
    o = np.load(os.path.join(ROOT, of["place"], "rocks.npz")); its = json.load(open(os.path.join(ROOT, of["place"], "place.json")))["rocks"]; de, dn = of["at"]; moved = lambda b: [round(b[0] + de, 3), round(b[1] + de, 3), round(b[2] + dn, 3), round(b[3] + dn, 3)]; box = moved(its["box"]); px = its["px"]; needs, seen, its_water = o["needs"], o["seen"], o["water"]; parts = json.loads(str(o["parts"]))
    for name in ("calm", "ready", "rocks"): parts[name]["box"] = moved(parts[name]["box"])
    for q in parts.get("foams", []): q["box"] = moved(q["box"])
    parts["near"] = []          # (nobody gets that close)
    soft = of.get("soft", 25.); counts = smooth(gf(np.minimum(seen, 5.).astype(np.float32), 5 / px), .7, 1.6); calm_ = lambda x, y: over(box, counts)(x, y) * smooth(np.minimum(np.minimum(x - box[0], box[1] - x), np.minimum(y - box[2], box[3] - y)), 0, soft); calm_at, calm_grid = calm_(ME, MN), calm_(E, N)
surf = ok & (shore < 8) & ((calm_grid > .5) if of else (np.hypot(E, N) < 800)); T -= T[surf].mean(); near = 1 - smooth(deep, 2 * P, 7 * P); T = T * near + gf(T, 5 / P) * (1 - near); gy, gx = np.gradient(gf(T, 6 / P), P); l = np.hypot(gx, gy) + 1e-6; runE, runN = gx / l, gy / l          # (counted from the mean of the surf that is seen)

# the land's own picture from above: what is rock in it, and the water's colour without foam
pic = linear(p.from_above(E, N)[..., ::-1] / 255.).astype(np.float32); light = pic @ LIGHT; water = wet & (edt(wet) * P > P); foam = np.zeros(wet.shape, bool); out = np.hypot(E, N)
for _ in range(4): use = (water & ~foam).astype(np.float32); many = gf(use, 30 / P); usual = gf(light * use, 30 / P) / np.maximum(many, 1e-3); foam = water & ((light > 1.18 * usual + .02) | (light < .72 * usual))
# (finer, as far out as rocks are looked for: one of ten metres is a few spots of that grid)
Y, fine = float(far.get("painted", 900)), .7; here = lambda a, x, y, order=1: mc(a.astype(np.float32), [(y + X) / P - .5, (x + X) / P - .5], order=order, mode="nearest"); ys = np.arange(-Y, Y, fine) + fine / 2; e_, n_ = (a.astype(np.float32) for a in np.meshgrid(ys, ys)); its = linear(p.from_above(e_, n_)[..., ::-1] / 255.).astype(np.float32) @ LIGHT; rock = (here(water, e_, n_) > .5) & (its < .66 * here(usual, e_, n_)) & (np.hypot(e_, n_) < Y); rock = binary_opening(binary_closing(rock, disk(1.2)), disk(1.2)); print(f"{rock.sum() * fine * fine:.0f} m2 of rock in the water are in the land's picture alone"); dark = here(wet, E, N) < -1; i = np.floor((np.stack([n_[rock], e_[rock]]) + X) / P).astype(int); dark[i[0], i[1]] = True; apart = (edt(~dark) * P).astype(np.float32)
# (and for each of the mesh's points whether one lies in the cells round it: those are metres wide and tens of metres long)
def cells(a, many=6):
    C, R = m["C"], m["R"]; out = np.zeros((R, C), bool); s = (np.arange(many) + .5) / many
    for u in s:
        for v in s: ring = (1 - v) * m["d"][:-1] + v * m["d"][1:]; next_ = (1 - v) * np.roll(m["d"], -1, 1)[:-1] + v * np.roll(m["d"], -1, 1)[1:]; d = ring * (1 - u) + next_ * u; b = (np.arange(C) + u) / C * 2 * np.pi; x, y = d * np.sin(b), d * np.cos(b); in_ = d < Y - 2; hit = np.zeros(d.shape, bool); hit[in_] = a[((y[in_] + Y) / fine).astype(int), ((x[in_] + Y) / fine).astype(int)]; out[:-1] |= hit; out[1:] |= hit; side = np.roll(hit, 1, 1); out[:-1] |= side; out[1:] |= side
    return out
by_rock = cells(rock)
use = (wet & ~binary_dilation(foam, iterations=1) & ~binary_dilation(dark, iterations=2) & (edt(wet) * P > 2 * P)).astype(np.float32); clear, had = np.zeros(pic.shape, np.float32), np.zeros(E.shape, np.float32)
for sigma in (6, 15, 40, 120): weight = gf(use, sigma / P); share = np.clip(weight / .25, 0, 1) * (1 - had); clear += share[..., None] * np.stack([gf(pic[..., q] * use, sigma / P) for q in range(3)], -1) / np.maximum(weight, 1e-6)[..., None]; had += share
clear /= np.maximum(had, 1e-6)[..., None]
if of:          # what makes the other site's calm water look like this one's from here: by the water both show clear
    both = (calm_grid > .9) & (use > 0) & (over(box, needs, 9.)(E, N) < .8) & (apart > 6); theirs = np.stack([over(box, gf(its_water[..., q].astype(np.float32), 1.5 / px))(E, N) for q in range(3)], -1); ratio = clear[both] / np.maximum(theirs[both], 1e-3); print(f"the other site's water has to be multiplied by {np.median(ratio, 0).round(2).tolist()} ({both.sum() * P * P:.0f} m2 of both are clear; half of it between {np.percentile(ratio, 25, 0).round(2).tolist()} and {np.percentile(ratio, 75, 0).round(2).tolist()})")

# all of it for each point of the land's mesh
on = lambda a, order=1: mc(a.astype(np.float32), [(MN + X) / P - .5, (ME + X) / P - .5], order=order, mode="nearest"); mout = np.hypot(ME, MN); off = np.maximum(on(shore), mout - w["round"]); late = on(T); rE, rN = on(runE), on(runN); l = np.hypot(rE, rN) + 1e-6; still_by = on(apart); own = np.ones(ME.shape) if not of else 1 - calm_at; mine = own > .02; off = np.where(by_rock & mine, 0., np.minimum(off, np.where((mout < X - 1) & mine, still_by, 1e9)));          # (where the other site's pictures count alone, nothing of this one's drifts: there the rocks need no still water round them)
sea = m["water"] & (np.maximum(on(shore), mout - w["round"]) < w["reach"][1] + 200)
byte = lambda v: np.clip(np.round(v), 0, 255).astype(np.uint8); none = np.zeros(off.shape); np.savez(p.at("values.npz"), tide=np.stack([off, none - 1.2, late], -1).astype(np.float32), water=np.stack([byte(none), byte(none), byte(none + 80), byte(none)], -1), sea=np.stack([byte(sea * 255), byte(own * 255), byte((rE / l * .5 + .5) * 255), byte((rN / l * .5 + .5) * 255)], -1), clear=np.concatenate([byte(srgb(np.stack([on(clear[..., q]) for q in range(3)], -1))), byte(none + 40)[..., None]], -1))
np.savez(p.at("field.npz"), off=shore, shore=shore, rock=apart, arrival=T, runE=runE.astype(np.float32), runN=runN.astype(np.float32), wet=wet, P=P, X=X); np.savez(p.at("rocks.npz"), parts=json.dumps(parts) if parts else "")
inner = sea & (mout < X); need = (np.ptp(late[inner]) / w["period"]); print(f"{rounds} rounds; {sea.sum()} points of the mesh are sea, {(sea & (own < .5)).sum()} of them on the other site's pictures; a wave gets there from {late[inner].min():.0f} to {late[inner].max():.0f} s: {-late[inner].min() / w['period']:.1f} waves are still to come at the most, {late[inner].max() / w['period']:.1f} past")
s = max(1, round(1400 / (X / P)) and 1); im = p.from_above(E[::-1], N[::-1]).astype(np.uint8); t = T[::-1]; im[land[::-1]] = im[land[::-1]] // 2; im[(np.abs((t / 10 + .5) % 1 - .5) < .03) & wet[::-1]] = (0, 0, 255); calm_grid is not None and im.__setitem__(np.abs(calm_grid[::-1] - .5) < .2, (0, 220, 255)); cv2.imwrite(p.at("far_sea.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88]); print(im.shape)

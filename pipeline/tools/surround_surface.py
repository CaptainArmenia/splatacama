"""Surroundings from the photos, step 5: the voted heights (surround_heights.py) made into one clean surface, from
18 m out to the mountains.

- Cells few photos agree on, small islands of them, and noise over the sea go.
- What stands on the ground (rocks, bushes, houses) is told from the ground by an opening a few metres wide; the ground
  under and behind it is drawn from the seen ground around, falling back on the elevation data.
- Where nobody saw: that ground, and next to the back of something seen, its height dropping away within a metre or two.
  In front of something that looks over an edge (a pinnacle over the crest before it) the hidden ground climbs to where the
  thing is first seen: else it stood on nothing, a tower out of the elevation data's lower ground (Majada Tia Elsa).
- The photos' heights hand over to the elevation data between 350 and 800 m. The sea is flat, its shore the
  satellite's (surround_shore.py): the elevation data's coast lies 20-30 m off.
- Within 48 m it lies nowhere over the trained model's own surface (surround_model.py, if it was run).
- All this in level heights; at the end everything leans as much as the scene's vertical does (surround_level.py).

usage: tools/dap/.venv/bin/python tools/surround_surface.py <dir>   -> <dir>/surface.npz: r, z, ground, seen (0-1), sea_mask, sea (its level at the centre), lean
"""
import surround_walk
import os, sys
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, grey_opening, label, map_coordinates, distance_transform_edt, binary_dilation

d = sys.argv[1]; q = np.load(os.path.join(d, "votes.npz")); dem = np.load(os.path.join(d, "dem_patch.npz"))
r, z, seen, base, bdem, sea = q["r"], q["z"].astype(np.float64), q["seen"], q["ground"].astype(np.float64), q["dem"], float(q["sea"])
roof = q["roof"].astype(np.float64)
nr, nb = z.shape; step = np.log(r[1] / r[0]); R = r[:, None]; az = np.arange(nb) * 2 * np.pi / nb
lean = dem["lean"]; lift = R * (lean[0] * np.sin(az) + lean[1] * np.cos(az)); z, base, bdem, roof = z - lift, base - lift, bdem - lift, roof - lift          # level, for now
wrap = lambda a, n: np.concatenate([a[:, -n:], a, a[:, :n]], 1)
PAD = 64


def g(a, s):                                                             # blur in cells, bearings joined
    return gaussian_filter(a, s, mode=("nearest", "wrap"))


water = bdem < sea + 0.8
if os.path.exists(os.path.join(d, "shore.npz")):
    sh = np.load(os.path.join(d, "shore.npz")); sw, sh_half, sh_step = sh["water"], float(sh["half"]), float(sh["step"]); inland = (distance_transform_edt(sw < .5) * sh_step).astype(np.float32)
    def shore(m, rr): az_ = np.arange(nb) * 2 * np.pi / nb; e_, n_ = rr[:, None] * np.sin(az_), rr[:, None] * np.cos(az_); return map_coordinates(m, [(sh_half - n_) / sh_step - .5, (e_ + sh_half) / sh_step - .5], order=1, mode="nearest")
    if "near" in sh.files:                                                # a site by the sea: its own shoreline (surround_coast.py), finer
        nw, nh, ns = sh["near"], float(sh["near_half"]), float(sh["near_step"]); ni = (distance_transform_edt(nw < .5) * ns).astype(np.float32); both = shore
        def shore(m, rr):
            if m is not sw and m is not inland: return both(m, rr)
            b_ = np.arange(nb) * 2 * np.pi / nb; e_, n_ = rr[:, None] * np.sin(b_), rr[:, None] * np.cos(b_); k_ = np.clip((165 - rr[:, None]) / 25, 0, 1)
            return both(m, rr) * (1 - k_) + k_ * map_coordinates(nw if m is sw else ni, [(nh - n_) / ns - .5, (e_ + nh) / ns - .5], order=1, mode="nearest")
    water = np.where(R < 4200, shore(sw, r) > .5, water); land_ = shore(inland, r); base = np.where(R < 4200, np.where(water, sea, np.clip(base, sea + np.minimum(.5 + .3 * land_, 3), sea + 1.2 + .9 * land_ + np.maximum(land_ - 25, 0))), base); bdem = np.where(water, sea, np.maximum(bdem, sea + 1))
    isle, n_ = label(sw < .5); isle = np.bincount(isle.ravel())[isle] * sh_step ** 2 * (isle > 0); small = (shore(((isle > 0) & (isle < 2500)).astype(np.float32), r) > .3) & ~water & (R < 4200); base = np.where(small, sea + .5 + np.minimum(.12 * land_, 1), base)          # rocks in the sea: low, the mesh is too coarse for more
else: shore = None
water = cv2.morphologyEx(wrap(water.astype(np.uint8), PAD), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))[:, PAD:-PAD] > 0
valid = (seen >= 2) & (z - base > -5 - .02 * R) & (z - base < 14 + 0.05 * R)
# islands: the grid's cells are as wide as 1/330 of the distance, so sizes in cells mean the same angle everywhere
lab, n = label(wrap(valid, PAD), np.ones((3, 3))); size = np.bincount(lab.ravel()); big = size >= 220; big[0] = False
valid &= big[lab][:, PAD:-PAD]
lab, n = label(wrap(valid & water & (z > sea + 1.0), PAD), np.ones((3, 3))); size = np.bincount(lab.ravel())          # (only what's out of the water: the measured sea about it would join all rocks into one flat piece)
zz = np.where(valid, z, 0); high = np.bincount(lab.ravel(), wrap(zz, PAD).ravel()) / np.maximum(size, 1)
ok = (size >= 100) & (high > sea + 1.8); ok[0] = False                   # rocks in the sea, with the foot they stand on
rock = binary_dilation(ok[lab], np.ones((3, 3)), iterations=3)[:, PAD:-PAD]; print(f"{ok.sum()} rocks in the sea")
valid &= ~water | (rock & (z > sea + .2))
# noise: a median, then an average over like neighbours
zf = np.where(valid, z, base).astype(np.float32); med = cv2.medianBlur(wrap(zf, PAD), 5)[:, PAD:-PAD]
jump = np.abs(med - z) > 0.25 + 0.006 * R; z = np.where(valid & jump, med, np.where(valid, z, base))
rel = ((z - base) / (0.12 + 0.0022 * R)).astype(np.float32)              # in units of the expected noise
num = np.zeros_like(rel); den = np.zeros_like(rel); w0 = valid.astype(np.float32)
for dy in range(-3, 4):
    for dx in range(-3, 4):
        s = np.roll(np.roll(rel, dy, 0), dx, 1); w = np.roll(np.roll(w0, dy, 0), dx, 1) * np.exp(-(dy * dy + dx * dx) / 6.0 - np.minimum((s - rel) ** 2 / 2.0, 20))
        num += w * s; den += w
z = np.where(valid, base + num / np.maximum(den, 1e-6) * (0.12 + 0.0022 * R), base)

# the ground: an opening some 7 m wide at 60 m; seen cells close to it are ground
lowfill = np.where(valid, z, np.minimum(base, 1e9)); up = wrap(lowfill, PAD)
opened = grey_opening(cv2.medianBlur(up.astype(np.float32), 5), size=(31, 31))[:, PAD:-PAD]
opened = g(opened, 5)
isground = valid & (z - opened < 0.35 + 0.004 * R)
diff = np.where(isground, z - base, 0); num = np.zeros_like(diff); den = np.full_like(diff, 1e-9)
for s, w in ((2, 1.0), (6, 2e-2), (16, 5e-4), (40, 1.5e-5)):
    num += w * g(diff, s); den += w * g(isground.astype(float), s)
ground = base + num / (den + 3e-7)
ground = np.where(water & ~valid, sea, ground)

# behind something seen (farther out on the same bearing): its height falls away. Beside it: nothing, a rock is no wider
# than the photos show it
rows = np.where(valid, np.arange(nr)[:, None], -1); last = np.maximum.accumulate(rows, 0); has = last >= 0; last = np.maximum(last, 0)
ex = np.where(valid, np.maximum(z - ground, 0), 0); carry = np.where(has, np.take_along_axis(ex, last, 0), 0); back = np.where(has, R - r[last], 1e3)
fall = 1.0 + 0.006 * R                                                  # metres
drop_ = carry * np.exp(-(back / fall) ** 2); drop_ = np.minimum(drop_, cv2.medianBlur(wrap(drop_.astype(np.float32), PAD), 5)[:, PAD:-PAD] + .1)
dist = distance_transform_edt(~wrap(valid, PAD))[:, PAD:-PAD]
out = np.where(valid, z, ground + drop_)
next_ = np.minimum.accumulate(np.where(valid, np.arange(nr)[:, None], nr)[::-1], 0)[::-1]; more = has & (next_ < nr) & ~valid; next_ = np.minimum(next_, nr - 1); z1, z2 = np.take_along_axis(z, last, 0), np.take_along_axis(z, next_, 0); gap = r[next_] - r[last]
climb = np.where(more & (z2 > z1), np.maximum(z1 + (z2 - z1) * (R - r[last]) / np.maximum(gap, 1e-6) - out, 0) * np.exp(-(gap / (10 + .05 * R)) ** 2), 0); climb = g(cv2.medianBlur(wrap(climb.astype(np.float32), PAD), 5)[:, PAD:-PAD], (.5, 1.5)); out = np.where(valid, out, out + climb); print(f"hidden ground climbing to what looks over it: {(climb > .5).mean():.2%}")
soft = g(out, 1.0); out = np.where(valid, out, soft)
# never up into what a photo shows as open: under the lowest line of sight that passes over, and a little less
lid = roof - 0.05 - 0.0015 * R
over = np.where(valid, 0, np.clip(out - lid, 0, 12)); print("hidden ground too high for a line of sight:", f"{(over > 0).mean():.1%}, by", np.percentile(over[over > 0], [50, 84, 98]).round(1), "m")
for size, near_ in ((41, 16), (17, 7), (7, 3)):                          # lowered as a whole, not a line of sight at a time: that leaves furrows
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)); by = g(cv2.dilate(wrap(over.astype(np.float32), PAD), disc)[:, PAD:-PAD], size / 4.5); ease = np.clip(dist / near_, 0, 1); out = np.where(valid, out, out - by * ease * ease * (3 - 2 * ease)); over = np.where(valid, 0, np.clip(out - lid, 0, 12))
print("  left over", f"{(over > .1).mean():.1%}"); out = np.where(valid, np.minimum(out, roof + 0.05), out)
hand = np.clip((np.log(800) - np.log(R)) / np.log(800 / 350), 0, 1); hand = hand * hand * (3 - 2 * hand)
wide_g = g(ground, 2.0)
out = hand * out + (1 - hand) * np.where(water, sea, wide_g)
out = np.where(water & ~valid, np.where(dist < 3, np.minimum(out, sea + .6), sea), np.maximum(out, sea))

# close to the site the trained model knows the surface better (surround_model.py): the land lies nowhere over it. What the
# model leaves open there goes down with its neighbours
walked = surround_walk.ground(d)          # (a scene photographed on foot: the model's ground isn't to be trusted, the walk's is)
if walked is not None:
    k_ = int((r < 34).sum()); at_ = walked(R[:k_] * np.sin(az), R[:k_] * np.cos(az)) - lift[:k_]; near_ = np.clip((34 - R[:k_]) / 10, 0, 1); kept_ = np.clip(out[:k_], at_ - .7, at_ + 1.3); print(f"close by, {(np.abs(kept_ - out[:k_]) > .1)[r[:k_] < 24].mean():.1%} of the land to 24 m was off the walked ground: put back"); out[:k_] += (kept_ - out[:k_]) * near_; ground[:k_] = np.minimum(np.clip(ground[:k_], at_ - .7, None) * near_ + ground[:k_] * (1 - near_), out[:k_])
elif os.path.exists(os.path.join(d, "model_top.npz")):
    q_ = np.load(os.path.join(d, "model_top.npz")); th = float(q_["half"]); tn = q_["top"].shape[0]; k_ = int((r < 48).sum()); e_, n_ = R[:k_] * np.sin(az), R[:k_] * np.cos(az); u_, v_ = ((e_ + th) / (2 * th) * tn - .5).astype(np.float32), ((th - n_) / (2 * th) * tn - .5).astype(np.float32)
    sure = cv2.remap(cv2.erode((q_["clear"] < 51).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), u_, v_, cv2.INTER_LINEAR) > .99; over = np.where(sure, np.clip(out[:k_] + lift[:k_] - cv2.remap(q_["top"], u_, v_, cv2.INTER_LINEAR) - .05, 0, 4), 0).astype(np.float32); over = cv2.medianBlur(wrap(over, PAD), 5)[:, PAD:-PAD]
    open_n, open_d = np.zeros_like(over), np.full_like(over, 1e-6)
    for sg, w_ in ((3, 1.), (9, .02), (20, .0005)): open_n += w_ * g(over * sure, sg); open_d += w_ * g(sure.astype(np.float32), sg)
    by = np.where(sure, over, open_n / open_d * np.clip(open_d / .0002, 0, 1)); by = np.maximum(by, g(by, 1.5)) * np.clip((48 - R[:k_]) / 10, 0, 1) * ~water[:k_]; print(f"close by, {(over[r[:k_] < 26] > .4).mean():.1%} of the land to 26 m was more than 0.4 m over the model's surface: lowered"); out[:k_] -= by; ground[:k_] = np.minimum(ground[:k_], out[:k_])

# on to the mountains: the elevation data alone
far = np.exp(np.arange(np.log(r[-1]) + step, np.log(58000), step)); az = np.arange(nb) * 2 * np.pi / nb
E, N = far[:, None] * np.sin(az), far[:, None] * np.cos(az)
at = lambda Z, h, s: map_coordinates(Z, [(h - N) / s, (E + h) / s], order=1, mode="nearest")
near_z, far_z = at(dem["z"], float(dem["half"]), float(dem["step"])), at(dem["far_z"], float(dem["far_half"]), float(dem["far_step"]))
t = np.clip((far[:, None] - 3500) / 1200, 0, 1); fz = near_z * (1 - t) + far_z * t
drop = (far[:, None] ** 2) / (2 * 6371000 * 1.15); fz = np.maximum(fz, sea - drop)
fsea = fz < sea - drop + 0.8
if shore: fsea = np.where(far[:, None] < 4200, shore(sw, far) > .5, fsea); fz = np.where(~fsea & (far[:, None] < 4200), np.maximum(fz, sea - drop + 1), fz)
fz = np.where(fsea, sea - drop, fz)
r2 = np.concatenate([r, far]); Z = np.concatenate([out, fz]); G = np.concatenate([ground, fz]); S = np.concatenate([np.where(valid, 1.0, 0) * hand, np.zeros_like(fz)])
SM = np.concatenate([water & ~valid, fsea])
near_drop = np.where(SM, (r2[:, None] ** 2) / (2 * 6371000 * 1.15), 0); Z = np.where(SM, sea - near_drop, Z)
lift = r2[:, None] * (lean[0] * np.sin(az) + lean[1] * np.cos(az)); Z, G = Z + lift, G + lift          # back to the scene's frame
np.savez(os.path.join(d, "surface.npz"), r=r2, z=Z.astype(np.float32), ground=G.astype(np.float32), seen=S.astype(np.float32), sea_mask=SM, sea=sea, lean=lean, step=step)
print(f"{len(r2)} rings to {r2[-1] / 1000:.0f} km; seen within 40-100 m {S[(r2 > 40) & (r2 < 100)].mean():.0%}, 100-300 m {S[(r2 > 100) & (r2 < 300)].mean():.0%}")

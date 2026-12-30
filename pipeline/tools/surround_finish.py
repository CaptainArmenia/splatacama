"""Surroundings from the photos, step 8: the painted surface finished.

- Sea colours that fell on land by the shore (past the edge of a rock) go, with a margin. So do land colours that fell
  on the water, except the rocks that stand in it: photos from beside the one that painted such a spot are asked, and where
  they show water it was the edge of something near, or a bird. (Where none can be asked: rocks have foam round them.)
  Far out (from 1.2 km) haze makes land bluish too: there, what is darker or greyer than the water beside it goes.
- Small rocks in the sea without a measured height lie flat, and photos from two sides would draw them across each other:
  one photo that looks at the rock from the site's side paints it and the water round it (from the site it is a silhouette).
- What no photo shows is filled from like ground nearby: patches from the same distance and up to 45 degrees round,
  land from land and water from water, rocks from rocks (what stands how high over the ground guides it). Coarse to
  fine PatchMatch completion (Wexler, Barnes), on the GPU.
- Water no photo saw within 900 m, mostly behind rocks, goes on as the water round it: its tone is carried in from the
  photographed edge, its foam comes from water of that tone. Within
  160 m so do water seen in slivers between rocks and foam burnt out to white (farther off both are as fine as the picture).
- Far off (from 1.2 km) the gaps are the backs of hazy hills: they take the smooth colour of what's seen at that distance.
- The water's broad tone, which changes from photo to photo, is evened round the compass; its waves and foam stay.
- Joins between photos, and around the fills, vanish: the picture is rebuilt from its gradients (screened Poisson),
  keeping its broad colours. Land and water each by themselves.

usage: tools/dap/.venv/bin/python tools/surround_finish.py <dir>       -> <dir>/paint.npz (rgb, filled, land), <dir>/paint.jpg
"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import scipy.fft
from scipy.ndimage import distance_transform_edt
import patchfill
from surround_twigs import twigs

ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--keep", type=float, default=220.0, help="texels over which a photo's own brightness is kept")
a = ap.parse_args(); t0 = time.time()
q = np.load(os.path.join(a.dir, "paint_raw.npz")); rgb, label = q["rgb"].astype(np.float32), q["label"].astype(np.int32); TH, TW = label.shape
s = np.load(os.path.join(a.dir, "surface.npz")); r, z, ground, sm = s["r"], s["z"], s["ground"], s["sea_mask"]; nr, nb = z.shape
ring = np.load(os.path.join(a.dir, "layout.npz"))["ring"]
# (near twigs painted onto far land, before the fill copies them about)
label[twigs(q["rgb"], q["label"], ring, r, sm)] = 255
x, y = np.meshgrid(((np.arange(TW) + .5) / TW * nb).astype(np.float32), ((np.arange(TH) + .5) / TH * 1024).astype(np.float32))
wr = lambda m: np.concatenate([m, m[:, :2]], 1).astype(np.float32)
at = cv2.remap(wr(ring), x, y, cv2.INTER_LINEAR); get = lambda m: cv2.remap(wr(m), x, at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
dist = np.exp(np.interp(at, np.arange(nr), np.log(r))); sea = get(sm) > .5; tall = get(z) - get(ground)
# a small rock in the sea without a measured height is flat: photos from two sides would draw it across each other. The one that looks at it from the site's side paints it, and the water round it: from the site it's a silhouette


c = np.load(os.path.join(a.dir, "cameras.npz"), allow_pickle=True); R, C, F, W, H = c["R"], c["C"].astype(float), float(c["F"]), int(c["W"]), int(c["H"]); gain = np.load(os.path.join(a.dir, "tone.npz"))["gain"]; level, step = float(s["sea"]), np.log(r[1] / r[0]); lean = s["lean"].astype(float) if "lean" in s else np.zeros(2)
mt = np.load(os.path.join(a.dir, "model_top.npz")); hm = float(mt["half"]); pm = 2 * hm / mt["top"].shape[0]; inner = np.where(mt["clear"] < 90, mt["top"], -99.0)
bt = x / nb * 2 * np.pi; e_, n__ = dist * np.sin(bt), dist * np.cos(bt)


def height(e, n):                                                         # of the land, and in the middle of the model
    o_ = z[np.clip(np.log(np.maximum(np.hypot(e, n), r[0]) / r[0]) / step, 0, nr - 1).astype(int), ((np.arctan2(e, n) % (2 * np.pi)) / (2 * np.pi) * nb).astype(int) % nb]; i_, j_ = ((hm - n) / pm).astype(int), ((e + hm) / pm).astype(int); in_ = (i_ >= 0) & (j_ >= 0) & (i_ < inner.shape[0]) & (j_ < inner.shape[1]); m_ = np.full(e.shape, -99.0); m_[in_] = inner[i_[in_], j_[in_]]; return np.where(np.hypot(e, n) > r[0], np.maximum(o_, m_), m_)


def evened(col, j):                                                       # a photo's colours (0-255), its exposure evened
    q = np.asarray(col, np.float32) / 255; q = np.where(q <= .04045, q / 12.92, ((q + .055) / 1.055) ** 2.4) * gain[j]; return np.where(q <= .0031308, q * 12.92, 1.055 * np.maximum(q, 1e-6) ** (1 / 2.4) - .055).clip(0, 1) * 255


def low_rocks():
    bz = np.arange(nb) * 2 * np.pi / nb; E, N = r[:, None] * np.sin(bz), r[:, None] * np.cos(bz); piece = cv2.connectedComponentsWithStats((sm < .5).astype(np.uint8), connectivity=8)[1]; at_ = lambda w: np.bincount(piece.ravel(), np.broadcast_to(w, piece.shape).ravel()); n_ = np.maximum(at_(1.0), 1); size = at_(r[:, None] ** 2 * step * 2 * np.pi / nb); tall_ = at_(z - level - E * lean[0] - N * lean[1]) / n_; ce, cn = at_(E) / n_, at_(N) / n_
    done = np.zeros((TH, TW), bool); photos = {}
    for k in np.flatnonzero((size > 6) & (size < 2500) & (tall_ < 1.3) & (np.hypot(ce, cn) > 60) & (np.hypot(ce, cn) < 700)):
        if k == 0: continue
        P = np.array([ce[k], cn[k], level + ce[k] * lean[0] + cn[k] * lean[1]]); wide = np.sqrt(size[k] / np.pi) + 3; best = None; near_ = np.hypot(e_ - P[0], n__ - P[1]); about_ = np.bincount(label[(near_ < wide + 16) & sea], minlength=256) / max(((near_ < wide + 16) & sea).sum(), 1)
        for j in range(len(C)):
            v = P - C[j]; d = np.hypot(*v[:2]); off = np.degrees(np.arccos(np.clip(v[:2] @ P[:2] / d / np.hypot(*P[:2]), -1, 1)))
            if off > 14 or v[2] > -3: continue
            # all of it, and the water round it as far as the rock hides it, in the photo and in clear sight
            far_ = wide + min(3.5 * d / -v[2], 22); g_ = np.linspace(0, 2 * np.pi, 16, endpoint=False); rim = np.concatenate([P[None], *[P + np.stack([m * np.sin(g_), m * np.cos(g_), 0 * g_], 1) for m in (wide, far_)]]); q = (rim - C[j]) @ R[j].T
            if q[:, 2].min() < 20: continue
            u, w = F * q[:, 0] / q[:, 2] + W / 2, F * q[:, 1] / q[:, 2] + H / 2
            if min(u.min(), w.min(), W - u.max(), H - w.max()) < 16: continue
            to = rim[:17]; way = C[j] + np.linspace(.01, .93, 240)[:, None, None] * (to - C[j])[None]; clear_ = (way[..., 2] > height(way[..., 0], way[..., 1]) + .8).all(0)
            if clear_.mean() < .85 or not clear_[0]: continue
            c_ = off / 14 + d / 300 - 2 * about_[j]
            if best is None or c_ < best[0]: best = (c_, j, far_)
        if best is None: print(f"  rock at {P[0]:.0f},{P[1]:.0f}, {size[k]:.0f} m2: no photo from the site's side shows it whole"); continue
        _, j, far_ = best; de, dn = e_ - P[0], n__ - P[1]; there = (near_ < far_) & (sea | (near_ < wide * 1.5)) & ~done; free = np.ones(int(there.sum()), bool); to = np.stack([e_[there], n__[there], P[2] + de[there] * lean[0] + dn[there] * lean[1]], -1) - C[j]
        for m in np.linspace(.01, .94, 200): free &= C[j][2] + m * to[:, 2] > height(C[j][0] + m * to[:, 0], C[j][1] + m * to[:, 1]) + .8
        free_ = np.zeros((TH, TW), np.uint8); free_[there] = free; there &= cv2.erode(free_, np.ones((5, 5), np.uint8)) > 0          # (not what the land in front hides)
        if j not in photos: photos[j] = cv2.imread(os.path.join(str(c["photos"]), str(c["names"][j])))[..., ::-1]
        q = (np.stack([e_[there], n__[there], P[2] + de[there] * lean[0] + dn[there] * lean[1]], -1) - C[j]) @ R[j].T; a_, b_ = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]; fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][j]; r2 = a_ * a_ + b_ * b_; rad = 1 + k1 * r2 + k2 * r2 * r2
        im = photos[j]; pu, pv = fx * (a_ * rad + 2 * p1 * a_ * b_ + p2 * (r2 + 2 * a_ * a_)) + ox, fy * (b_ * rad + p1 * (r2 + 2 * b_ * b_) + 2 * p2 * a_ * b_) + oy; inside = (pu > 2) & (pv > 2) & (pu < im.shape[1] - 3) & (pv < im.shape[0] - 3); fine_ = cv2.GaussianBlur(im, (0, 0), .8)
        rows_ = lambda m: np.pad(m.astype(np.float32), (0, -len(m) % 1024)).reshape(-1, 1024); got_ = cv2.remap(fine_, rows_(pu), rows_(pv), cv2.INTER_LINEAR).reshape(-1, 3)[:len(pu)]; got_ = evened(got_, j)
        yy, xx = np.nonzero(there); yy, xx = yy[inside], xx[inside]; rgb[yy, xx] = got_[inside]; label[yy, xx] = j; done[yy, xx] = True
        print(f"  rock at {P[0]:.0f},{P[1]:.0f}, {size[k]:.0f} m2: photo {j}")
    return done



def strays(spots):
    """Of the spots of land's colour on the water, those that photos from beside the one that painted them show as water: the edge of something near, not a rock out there."""
    q = 8; m = spots.reshape(TH // q, q, TW // q, q).mean((1, 3)) > .12; by, bx = np.nonzero(m); wy, wx = by * q + q // 2, bx * q + q // 2
    # (each block is judged at the middle of its own spot)
    yy, xx = np.nonzero(spots); at_ = yy // q * (TW // q) + xx // q; n_ = np.maximum(np.bincount(at_, minlength=m.size), 1); wy, wx = (np.round(np.bincount(at_, w, minlength=m.size) / n_).astype(int)[by * (TW // q) + bx] for w in (yy, xx))
    P = np.stack([e_[wy, wx], n__[wy, wx], level + e_[wy, wx] * lean[0] + n__[wy, wx] * lean[1]], -1); from_ = label[wy, wx]; sees, water = np.zeros(len(P), int), np.zeros(len(P), int); own = np.stack([np.bincount(at_, rgb[yy, xx, k], minlength=m.size) / n_ for k in range(3)], -1)[by * (TW // q) + bx]; own_l = own @ np.array([.3, .59, .11]); to = P - C[np.minimum(from_, len(C) - 1)]; flat = np.hypot(to[:, 0], to[:, 1])

    def ask(j):
        v = P - C[j]; d = np.hypot(v[:, 0], v[:, 1]); q_ = v @ R[j].T; beside = (from_ != j) & (from_ < 255) & ((v[:, 0] * to[:, 0] + v[:, 1] * to[:, 1]) / np.maximum(d * flat, 1e-6) > np.cos(np.radians(20))) & (q_[:, 2] > 5); slope = (v[:, 2] / np.maximum(d, 1)) / np.minimum(to[:, 2] / np.maximum(flat, 1), -1e-3); beside &= (slope > .5) & (slope < 2); k = np.flatnonzero(beside)
        if not len(k): return j, k, None
        a_, b_ = q_[k, 0] / q_[k, 2], q_[k, 1] / q_[k, 2]; k = k[(np.abs(a_) < (W / 2 - 16) / F) & (np.abs(b_) < (H / 2 - 16) / F)]
        if not len(k): return j, k, None
        free = np.ones(len(k), bool)
        for g in np.linspace(.01, .95, 120): free &= C[j][2] + g * v[k, 2] > height(C[j][0] + g * v[k, 0], C[j][1] + g * v[k, 1]) + .5
        k = k[free]
        if not len(k): return j, k, None
        a_, b_ = q_[k, 0] / q_[k, 2], q_[k, 1] / q_[k, 2]; fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][j]; r2 = a_ * a_ + b_ * b_; rad = 1 + k1 * r2 + k2 * r2 * r2; pu, pv = fx * (a_ * rad + 2 * p1 * a_ * b_ + p2 * (r2 + 2 * a_ * a_)) + ox, fy * (b_ * rad + p1 * (r2 + 2 * b_ * b_) + 2 * p2 * a_ * b_) + oy
        im = cv2.blur(cv2.imread(os.path.join(str(c["photos"]), str(c["names"][j])), cv2.IMREAD_REDUCED_COLOR_2)[..., ::-1], (3, 3)); return j, k, evened(im[np.clip(pv / 2, 0, im.shape[0] - 1).astype(int), np.clip(pu / 2, 0, im.shape[1] - 1).astype(int)], j)

    with ThreadPoolExecutor(6) as ex:
        for j, k, got_ in ex.map(ask, range(len(C))):
            if got_ is not None: l_ = got_ @ np.array([.3, .59, .11]); sees[k] += 1; water[k] += ((got_[:, 2] - got_[:, 0] >= own[k, 2] - own[k, 0] + 22) & (l_ >= 60)) | (l_ > np.maximum(175, own_l[k] + 30))
    judged = sees >= 2; out_ = judged & (water >= .65 * sees); first = np.zeros(m.size, int); first[at_[::-1]] = np.arange(len(at_))[::-1]; part = cv2.connectedComponents(spots.astype(np.uint8), connectivity=8)[1][yy, xx][first[by * (TW // q) + bx]]
    n_ = np.bincount(part[judged], minlength=part.max() + 1); share = np.bincount(part[judged], out_[judged], minlength=part.max() + 1) / np.maximum(n_, 1); small = (n_ > 0) & (n_ <= 40); out_ = np.where(small[part], share[part] > .5, out_); judged |= small[part]          # (a small spot goes or stays as a whole: a rock's top hides other water in each photo)
    print(f"spots of land's colour on the water: {len(P)} blocks; {judged.sum()} seen by two photos more, {out_.sum()} of them as water"); m = np.zeros((2, TH // q, TW // q), np.uint8); m[0, by[out_], bx[out_]] = 1; m[1, by[judged], bx[judged]] = 1; return [np.repeat(np.repeat(k, q, 0), q, 1) > 0 for k in m]


whole = low_rocks() if "lean" in s else np.zeros((TH, TW), bool)
known = label < 255
# water's colour on land
R_, G_, B_ = rgb[..., 0], rgb[..., 1], rgb[..., 2]
blur = lambda m, k: cv2.blur(np.concatenate([m[:, -64:], m, m[:, :64]], 1).astype(np.float32), (k, k))[:, 64:-64]
lum = .3 * R_ + .59 * G_ + .11 * B_; near_sea = blur(sea, 41) > 0


def spread(im, m, sx, sy, up=4):
    """The mean of im where m, over sx texels round and sy down (Gaussian), at 1/up scale: (picture, how much of it is seen)."""
    k = m.astype(np.float32); q = np.concatenate([im * k[..., None], k[..., None]], -1); q = q.reshape(TH // up, up, TW // up, up, 4).mean((1, 3)); w = q.shape[1]; q = np.concatenate([q] * 3, 1)
    q = cv2.GaussianBlur(q, (0, 0), sx / up, sigmaY=sy / up, borderType=cv2.BORDER_REPLICATE)[:, w:2 * w]; q = cv2.resize(np.concatenate([q[:, -4:], q, q[:, :4]], 1), ((w + 8) * up, TH), interpolation=cv2.INTER_LINEAR)[:, 4 * up:-4 * up]; return q[..., :3] / np.maximum(q[..., 3:], 1e-6), q[..., 3]


if os.path.exists(os.path.join(a.dir, "shore.npz")):                      # metres from the water, on land
    sh = np.load(os.path.join(a.dir, "shore.npz")); hf, st_ = float(sh["half"]), float(sh["step"]); bz = x / nb * 2 * np.pi; u_, v_ = ((dist * np.sin(bz) + hf) / st_ - .5).astype(np.float32), ((hf - dist * np.cos(bz)) / st_ - .5).astype(np.float32); on = lambda m: cv2.remap(m, u_, v_, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    dry = distance_transform_edt(sh["water"] < .5) * st_; by_water = on(dry.astype(np.float32)) < 25
else: sh, by_water = None, near_sea
blue = (G_ > R_ - 2) & (((B_ > R_ + 22) & (B_ > 80)) | ((B_ > R_ + 9) & (lum > 150) & near_sea)); blue &= blur(blue, 7) > .5          # (grey rock is bluish too, by 10-20; boats and roofs are bluer than the sea)
wrong = blue & ~sea & (dist < 1500) & by_water; wrong = blur(wrong, 15) > .02
wrong &= ~near_sea | (tall > .5)                                          # at the shore itself the elevation data's coast is rough
if sh is not None: islet = cv2.connectedComponentsWithStats((sh["water"] < .5).astype(np.uint8), connectivity=8); islet = (islet[2][islet[1], cv2.CC_STAT_AREA] < 2500 / st_ ** 2) & (islet[1] > 0); wrong &= ~(on(cv2.dilate(islet.astype(np.float32), np.ones((5, 5)))) > .3)          # (a small rock in the sea is smaller than the satellite has it: the water the photos show round it is water)
known &= ~wrong
# land's colours on the water: the top of something near, cast past its edge. Close to the coast there are real rocks
coast = distance_transform_edt(sea) / TW * 2 * np.pi * dist            # metres off the coast, about
notwater = sea & ((B_ < R_ + 12) | (lum < 78)) & (lum < 175) & (dist < 9000); foam = blur(sea & (lum > 160) & (np.abs(B_ - R_) < 60), 61) > .06; cast = (blur(notwater, 5) > .3) & (coast > np.where(foam, 70, 14))
# something dark over the water, off the coast: a bird, or a rock
bird = (sea & (coast > 120) & (dist > 400) & (lum < blur(np.where(sea, lum, 120), 61) - 8)).astype(np.uint8); bits = cv2.connectedComponentsWithStats(bird, connectivity=8); bird = (bird > 0) & (bits[2][bits[1], cv2.CC_STAT_AREA] < 4000) & (bits[2][bits[1], cv2.CC_STAT_AREA] > 12)
# (rock in haze or shade is bluish too. Foam takes the blue out of the water as well, but it brightens as it does: what is less blue than the water about, and not as bright as foam would be, is rock)
near_w = sea & (label < 255) & (dist < 1200); water_ = near_w & ~notwater; odd = np.zeros_like(sea)
for _ in range(2):
    c_, m_ = spread(rgb, water_ & ~odd, 60, 30); lw, cw = c_ @ np.array([.3, .59, .11], np.float32), c_[..., 2] - c_[..., 0]; less = cw - (B_ - R_); odd = near_w & (m_ > 1e-3) & (less > 25) & (cw > 30) & (lum < lw + less / np.maximum(cw - 10, 20) * (235 - lw) - 35)
spots = ((blur((notwater | odd) & near_w & ~whole, 5) > .3) | (bird & near_w)) & sea & ~whole; gone, judged = strays(spots) if spots.any() else (spots, spots)
gone = (gone & spots) | (cast & ~judged); known &= ~((cv2.dilate(gone.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & sea & ~whole); known &= ~(blur(bird & (dist > 1200), 9) > .02)
bits = cv2.connectedComponentsWithStats(known.astype(np.uint8), connectivity=8); known &= bits[2][bits[1], cv2.CC_STAT_AREA] > 300
scrap = np.concatenate([known & sea] * 3, 1).astype(np.uint8); scrap = cv2.morphologyEx(scrap, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))[:, TW:2 * TW] > 0; known &= ~(sea & (dist < 160) & ~scrap)          # (near water seen in slivers between rocks: more often the rocks' colour than the water's)
known &= ~(sea & (dist > 1200)) | (cv2.morphologyEx(known.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) > 0)          # (far water caught in scraps over a ridge)
print(f"painted {known.mean():.1%}; dropped as sea on land {wrong.mean():.1%}", flush=True)
known |= whole
# surf a photo laid on a slope built by hand (scenes.json "ridge": surround_ridge.py), where it is far brighter than the rock
wipe = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../scenes.json"))).get(os.path.basename(os.path.normpath(a.dir)), {}).get("ridge", {}).get("wipe")
if wipe: b0_, b1_, r0_, r1_, most = wipe; bz_ = (np.arange(TW) + .5) / TW * 360; box = ~sea & (dist > r0_) & (dist < r1_) & ((bz_ > b0_) & (bz_ < b1_))[None]; white = box & (cv2.dilate((box & known & (lum > most)).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0); print(f"surf on the headland: {(white & known).sum()} texels dropped", flush=True); known &= ~white
low = dist[:, 0]                                                          # nothing to fill where even the splats' middle covers it
guide = [np.clip(tall / (0.012 * dist), 0, 1.5), 0.5 * np.log(dist)]                                              # like ground from like distances
if sh is not None:                                                        # by the sea, surf where the satellite shows surf and dark rock where it shows rock
    guide += [.9 * on(sh["foam"]) * sea, .7 * on(sh["rock"]) * ~sea]; isle = cv2.connectedComponentsWithStats((sh["water"] < .5).astype(np.uint8), connectivity=8); isle = isle[2][isle[1], cv2.CC_STAT_AREA] < 9000 / st_ ** 2
    shore_rock = np.maximum(np.maximum(on(sh["rock"]) * 1.5, on(isle.astype(np.float32)) * 1.3), np.clip((9 - on(dry.astype(np.float32))) / 6, 0, 1)).clip(0, 1) * ~sea * (dist < hf - 300)
else: shore_rock = None
guide = np.stack(guide, -1).astype(np.float32)


# land's colours on far water, where the haze turns them bluish too: whatever is darker or greyer than the water beside it. (A headland that stands higher than the elevation data has it hides that water in the photos)
open_ = known & sea & (dist > 1200) & (dist < 20000); fair = open_
for _ in range(2):
    c_, m_ = spread(rgb, fair, 160, 4); l_ = c_ @ np.array([.3, .59, .11], np.float32); veiled = open_ & (m_ > 1e-4) & ((lum < l_ - 14) | ((B_ - R_ < c_[..., 2] - c_[..., 0] - 16) & (lum < l_ + 4))); fair = open_ & ~(blur(veiled, 9) > .15)
print(f"land on far water: {(open_ & ~fair).sum() / max(open_.sum(), 1):.2%} of it dropped", flush=True); known &= ~open_ | fair
far = (dist > 1200) & ~sea & ~known; land = known & ~sea & (dist > 700); got = np.zeros_like(known); put = np.zeros_like(rgb)
for sx, sy in ((6, 5), (18, 7), (60, 10), (200, 14), (900, 24)):          # the nearest seen colours of the same distance
    c_, m_ = spread(rgb, land, sx, sy); now = far & ~got & (m_ > .04); put[now] = c_[now]; got |= now
soft = cv2.GaussianBlur(np.concatenate([put] * 3, 1), (0, 0), 3)[:, TW:2 * TW]; ok_ = cv2.GaussianBlur(np.concatenate([got.astype(np.float32)] * 3, 1), (0, 0), 3)[:, TW:2 * TW]
rgb[got] = (soft / np.maximum(ok_, 1e-3)[..., None])[got]
# ... with the grain of the seen land next to them, mirrored
mean_, _ = spread(rgb, land, 6, 5); y0_ = max(0, int(np.flatnonzero(got.any(1)).min()) - 8) if got.any() else TH; g3 = np.concatenate([land[y0_:]] * 3, 1)
if g3.any():
    at_ = distance_transform_edt(~g3, sampling=(3, 1), return_distances=False, return_indices=True)[:, :, TW:2 * TW]; yy_, xx_ = np.nonzero(got[y0_:]); sy_ = np.clip(2 * at_[0][yy_, xx_] - yy_, 0, TH - y0_ - 1); sx_ = (2 * at_[1][yy_, xx_] - xx_ - TW) % TW; good_ = land[y0_:][sy_, sx_]; rgb[y0_:][yy_[good_], xx_[good_]] += .85 * (rgb - mean_)[y0_:][sy_[good_], sx_[good_]]
unseen = ~known; known = known | got; label = np.where(got, 254, label)


# land farther from any photographed land than patches may come: no patch is like it. It takes the smooth colour of the land about, and later the picture from above (surround_above.py)
rows_, cols_ = int(.07 * TH), TW // 8; ks = known & ~sea; ks = np.concatenate([ks[:, -cols_:], ks, ks[:, :cols_]], 1).astype(np.uint8); blank = ~sea & ~known & (dist > 12) & (dist < 1200) & (cv2.dilate(ks, np.ones((2 * rows_ + 1, 1), np.uint8)) == 0)[:, cols_:-cols_]; blank &= cv2.boxFilter(ks.astype(np.float32), -1, (2 * cols_ + 1, 2 * rows_ + 1))[:, cols_:-cols_] < .01
print(f"land without its like in the photos: {blank.mean():.1%}", flush=True)
wash = known & ~sea & (dist < 1500) & (rgb[..., 2] - rgb[..., 0] > 14) & (rgb.mean(-1) > 90); wash = cv2.dilate(wash.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0          # surf and sky a photo laid on land's edge: nothing to fill other land with (it came out striped)
full = patchfill.fill(rgb, known, guide, sea.astype(np.uint8), even=.4, t0=t0, source=~(wash & ~sea) if (known & ~sea & ~wash).sum() > 20000 else None); lab = np.where(known, label, 256)
# near water no photo shows (behind the rocks): the surf round it goes on there. Its tone is carried in from the photographed water at its edge, its foam comes from water of that tone
surf = sea & (dist < 900); seen = surf & ~unseen & ~(blur(notwater | odd, 9) > .12); burnt = seen & (dist < 160) & (blur(blur(seen & (lum > 240), 17) > .5, 31) > .02); gap = surf & (unseen | burnt)          # (burnt-out white has a tone but no waves)
if gap.sum() > 500 and seen.sum() > 20000:
    calm_ = seen & (lum < np.quantile(lum[seen], .6))                     # (far from the photographed water its foam tells nothing: averaged in, it made pale lilac water)
    tone, sure = np.zeros_like(rgb), np.zeros((TH, TW), np.float32)
    for (sx, sy), w_ in zip(((5, 5), (12, 10), (30, 22), (80, 44), (240, 70), (900, 90)), (1, .04, 1e-3, 3e-5, 1e-6, 1e-8)):
        c_, m_ = spread(rgb, seen if sx < 60 else calm_, sx, sy); tone += w_ * m_[..., None] * c_; sure += w_ * m_
        if sx == 12: own_tone = c_
    tone /= np.maximum(sure, 1e-14)[..., None]; deep = np.clip(distance_transform_edt(gap) / 70, 0, 1)[..., None] * .6; tone = tone * (1 - deep) + spread(rgb, calm_, 160, 80)[0] * deep          # (far from any photographed water, the usual tone of the water about)
    l_ = tone.mean(-1, keepdims=True); tone *= np.where(l_ > 185, 185 + (l_ - 185) * .45, l_) / np.maximum(l_, 1)          # foam too bright for the photo carries no waves: a little darker, it does
    seam = (label != np.roll(label, -1, 1)); seam[:-1] |= label[1:] != label[:-1]; clean = seen & ~(cv2.dilate(seam.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (lum < 246)          # no patch from across a join of two photos, or from burnt-out white
    like = np.where((seen & ~gap)[..., None], own_tone, tone) / 255 * 1.6
    more = patchfill.fill(np.where(surf[..., None], rgb, tone), ~gap, like, reach=(1 / 6, .45), source=clean, first=tone, lead=5, crisp=(3.0, .3), even=.5, t0=t0)          # (from far off too: under a cliff no photographed water may lie near, and what finds no source stays blank)
    m_ = spread(more, surf, 14, 12)[0]; more = more - m_; more = tone + more.mean(-1, keepdims=True) * .6 + more * .4; lab[gap] = 256; full = np.where(gap[..., None], more.clip(0, 255), full); print(f"surf carried on over {gap.sum() / 1e3:.0f}k texels", flush=True)
if shore_rock is not None:                                                # (islets farther off than the shoreline data too)
    bits = cv2.connectedComponents((~sea).astype(np.uint8), connectivity=8)[1]; size_ = np.bincount(bits.ravel(), (dist * 2 * np.pi / TW * np.gradient(dist, axis=0)).ravel()); shore_rock = np.maximum(shore_rock, (size_[bits] < 9000) & ~sea & (dist < 6000))
stack = (get(s["stacks"]) > .25) & ~sea if "stacks" in s else np.zeros_like(sea); shore_rock = None if shore_rock is None else shore_rock * ~stack
if (stack & known).sum() > 300:                                           # a rock built from its outline is one rock all round: what no photo shows of it has its own tone, or that of the rocks about it
    own, sure = np.zeros_like(rgb), np.zeros((TH, TW), np.float32)
    for (sx, sy), w_ in zip(((5, 4), (14, 10), (40, 20), (160, 40), (900, 90)), (1, .03, 1e-3, 1e-5, 1e-8)): c_, m_ = spread(rgb, stack & known, sx, sy); own += w_ * m_[..., None] * c_; sure += w_ * m_
    own /= np.maximum(sure, 1e-14)[..., None]; mean_, _ = spread(full, ~sea, 24, 10); full = np.where((stack & unseen)[..., None], own + (full - mean_) * np.clip(own.mean(-1) / np.maximum(mean_.mean(-1), 1), .2, 1.2)[..., None], full); print(f"rocks from their outlines: {(stack & known).sum()} texels painted, {(stack & unseen).sum()} in their tone {rgb[stack & known].mean(0).round()}", flush=True)
if shore_rock is not None:                                                # the shore no photo shows is dark rock, not the slope's earth
    k_ = shore_rock * unseen; mean_, _ = spread(full, ~sea, 24, 10); rk = known & ~sea & (lum < 95) & (np.abs(R_ - B_) < 16) & (dist > 150); tone = np.median(rgb[rk], 0) if rk.sum() > 2000 else np.array([72., 69., 71.]); full = full * (1 - k_[..., None]) + (tone + 1.25 * (full - mean_)) * k_[..., None]; print("shore rock", tone.round(), f"{k_.mean():.2%}", flush=True)
# the usual tone: of the water by angle below the horizon, of the land (from 300 m) by distance; both grow paler toward it. What follows evens what's over it


def usual_tone(where, x, bins):
    at_ = np.digitize(x, bins); q = np.full((len(bins) + 1, 3), np.nan); mid = np.concatenate([[bins[0]], (bins[1:] + bins[:-1]) / 2, [bins[-1]]]); w_ = where & ~unseen
    for k in np.unique(at_[w_]):
        m = w_ & (at_ == k)
        if m.sum() > 400: q[k] = np.median(rgb[m], 0)
    ok = np.isfinite(q[:, 0])
    if ok.sum() < 4: return np.zeros(x.shape + (3,), np.float32)
    q = np.stack([cv2.GaussianBlur(np.interp(mid, mid[ok], q[ok, k]).astype(np.float32)[:, None], (1, 9), 1.2, borderType=cv2.BORDER_REPLICATE)[:, 0] for k in range(3)], 1); return np.stack([np.interp(x, mid, q[:, k]) for k in range(3)], -1).astype(np.float32)


usual = np.where(sea[..., None], usual_tone(sea, np.log(np.degrees(np.arctan((8 - float(s["sea"]) + dist * dist * .87 / 2 / 6371000) / np.maximum(dist, 1)))), np.linspace(np.log(.17), np.log(30), 44)), usual_tone(~sea & (dist > 300), np.log(np.maximum(dist, 300)), np.linspace(np.log(300), np.log(58000), 24)))
full = full - usual; wet = sea & (dist < 40000); plain = wet & ~unseen & (np.abs(full.mean(-1)) < 24) & (np.abs(full[..., 0] - full[..., 2]) < 30)          # (foam and rocks in the water keep what makes them so)
near_, n_ = spread(full, plain, 26, 16); more_, m_ = spread(full, plain, 90, 40); near_ = (near_ * n_[..., None] + more_ * .05 * m_[..., None]) / np.maximum(n_ + .05 * m_, 1e-6)[..., None]; wide, _ = spread(full, plain, 300, 22); full = np.where(wet[..., None], full + np.clip(wide - near_, -45, 45) * np.clip((n_ + .05 * m_) / .01, 0, 1)[..., None], full); lab = np.where(sea, lab + 300, lab)
into = distance_transform_edt(unseen & wet); calm = np.clip(into / 14, 0, 1) * .5 * (dist > 900); calm = np.maximum(calm, np.clip(into / 4, 0, 1) * np.clip((dist - 900) / 600, 0, 1))[..., None]; full = full * (1 - calm) + wide * calm          # the water no photo shows: its waves half as strong, so no seam between patches stands out; far out plain water (or the far shore's surf spreads)
line = (sea & (dist > 9000))[..., None]; full = np.where(line, wide, full)                                                # toward the horizon, no more than its colour
# the joins between photos vanish: what's added to the picture is smooth but for a step at each join, as high as the join's own. Land, water and the rocks in it each by themselves, or the surf's brightness runs on into the land beside it
lam = 1.0 / a.keep ** 2; ku = 2 - 2 * np.cos(2 * np.pi * np.fft.rfftfreq(TW)); kv = 2 - 2 * np.cos(np.pi * np.arange(TH) / TH); den = (ku[None] + kv[:, None] + lam).astype(np.float32); out = full.copy()
jx, jy = lab != np.roll(lab, -1, 1), lab[1:] != lab[:-1]
for part in (sea, ~sea & ~stack, stack):
    inx, iny = jx & part & np.roll(part, -1, 1), jy & part[1:] & part[:-1]
    for ch in range(3):
        gx = np.where(inx, full[..., ch] - np.roll(full[..., ch], -1, 1), 0); gy = np.zeros_like(gx); gy[:-1] = np.where(iny, full[:-1, :, ch] - full[1:, :, ch], 0); div = gx - np.roll(gx, 1, 1); div[0] += gy[0]; div[1:] += gy[1:] - gy[:-1]
        add = scipy.fft.irfft(scipy.fft.idct(scipy.fft.dct(scipy.fft.rfft(-div.astype(np.float32), axis=1, workers=8), axis=0, type=2, norm="ortho", workers=8) / den, axis=0, type=2, norm="ortho", workers=8), n=TW, axis=1, workers=8); out[..., ch][part] += add[part]
out = (out + usual).clip(0, 255).round().astype(np.uint8)
np.savez(os.path.join(a.dir, "paint.npz"), rgb=out, filled=unseen, sea=sea, blank=blank); cv2.imwrite(os.path.join(a.dir, "paint.jpg"), out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
print(f"done {time.time() - t0:.0f} s; {os.path.getsize(os.path.join(a.dir, 'paint.jpg')) / 1e6:.1f} MB")

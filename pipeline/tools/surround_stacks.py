"""Surroundings from the photos, step 5b: rocks standing in the sea, from their outlines.

Black wet rock seen at a low angle gives the depth step next to nothing to match, so a rock as big as a house is missing
from the surface, or only a sliver of it is there. But the photos show its outline against the water. Where no photo sees
water, something stands; and no higher than the lowest line of sight that passes over it. From where the photos were taken
(the site) such a rock has the right outline to the pixel; how deep it is no photo tells: half as deep as it's wide.
Its front leans back over two rows of the page's mesh and more (some 8 m apart at 250 m), which from the site looks the same.
(Upright, it rose between one row and the next, a column sooner or later than its neighbour, and the surf before it was drawn
up the rock in pale teeth: the cove's rocks until 23 Dec 2026.)

Only between 60 and 700 m, in the sea of the surface, and where at least three photos agree and see its foot in the water. What the land in
front hides isn't asked about, and dark water with known land behind it proves nothing. Foam lies flat: its outline allows it no
height. So only what comes out 1.8 m high or more is a rock.

Rock is told from water by its colour, in the photos themselves: it's less green than the water about it in the same photo
and no brighter, while foam is bright. (The sea masks of surround_open.py come in blocks, and pass over small rocks.)

usage: uv run --no-project --python 3.12 --with numpy --with scipy --with numba --with opencv-python-headless python tools/surround_stacks.py <dir>
(after surround_surface.py, before surround_layout.py)       changes <dir>/surface.npz; the one before is kept as surface_flat.npz
"""
import os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from numba import njit, prange
from scipy.ndimage import binary_closing, binary_opening, distance_transform_edt, gaussian_filter, label, median_filter

d = sys.argv[1]; t0 = time.time(); flat = os.path.join(d, "surface_flat.npz"); out = os.path.join(d, "surface.npz")
if os.path.exists(flat) and os.path.getmtime(flat) > os.path.getmtime(out) - 1 and "stacks" in np.load(out).files: src = flat          # run twice: from the untouched one again
elif "stacks" in np.load(out).files: src = flat
else: src = out
q = dict(np.load(src)); r, z, sm, sea, lean = q["r"], q["z"].astype(np.float32), q["sea_mask"], float(q["sea"]), q["lean"].astype(float); nr, nb = z.shape; step = float(np.log(r[1] / r[0]))
c = np.load(os.path.join(d, "cameras.npz"), allow_pickle=True); R, C, F, W, H = c["R"].astype(np.float64), c["C"].astype(np.float64), float(c["F"]), int(c["W"]), int(c["H"])
OPEN = np.load(os.path.join(d, "open.npz"))["open"].astype(np.uint8); k = 1.0          # per photo: 0 land, 1 sky, 2 sea
gx, gy = np.meshgrid((np.arange(W) + .5 - W / 2) / F, (np.arange(H) + .5 - H / 2) / F); r2 = gx * gx + gy * gy; disc = lambda s_: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s_, s_))


def openness(i):                                                          # 1 where the photo shows water, foam or sky, 0 where rock
    im = cv2.imread(os.path.join(str(c["photos"]), str(c["names"][i]))); fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][i]; rad = 1 + k1 * r2 + k2 * r2 * r2
    im = cv2.remap(im, (fx * (gx * rad + 2 * p1 * gx * gy + p2 * (r2 + 2 * gx * gx)) + ox).astype(np.float32), (fy * (gy * rad + p1 * (r2 + 2 * gy * gy) + 2 * p2 * gx * gy) + oy).astype(np.float32), cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE); im = cv2.GaussianBlur(im, (0, 0), .8).astype(np.int16)
    l_ = .3 * im[..., 2] + .59 * im[..., 1] + .11 * im[..., 0]; o_ = cv2.resize(OPEN[i], (W, H), interpolation=cv2.INTER_NEAREST); gr = im[..., 1] - im[..., 2]
    # the water's own colour about each place, in this photo: rock is less green than that, and no brighter; or far darker
    sm_ = lambda m: cv2.resize(m.astype(np.float32), (W // 8, H // 8), interpolation=cv2.INTER_AREA); L8, G8, base = sm_(l_), sm_(gr), sm_(o_ == 2) > .95; far_ = lambda m: cv2.GaussianBlur(m.astype(np.float32), (0, 0), W / 8 / 16); big = lambda m: cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    for _ in range(3): n_ = far_(base); lw, gw = far_(L8 * base) / np.maximum(n_, 1e-4), far_(G8 * base) / np.maximum(n_, 1e-4); base &= (G8 > .6 * gw) & (L8 < 1.35 * lw) & (L8 > .65 * lw)
    lw, gw, sure = big(lw), big(gw), big(n_) > .02; rock_ = np.where(sure, ((gw > 22) & (gr < .45 * gw) & (l_ < 1.05 * lw)) | (l_ < .5 * lw), l_ < 40)
    rock_ = cv2.morphologyEx(rock_.astype(np.uint8), cv2.MORPH_OPEN, disc(3)); rock_ = cv2.morphologyEx(rock_, cv2.MORPH_CLOSE, disc(11)) | ((o_ == 0) & (l_ < 185)); return ((rock_ == 0) | (o_ == 1)).astype(np.uint8)


with ThreadPoolExecutor(8) as ex: o = np.stack(list(ex.map(openness, range(len(C)))))
print(f"outlines of {len(o)} photos, {time.time() - t0:.0f} s", flush=True)
mt = np.load(os.path.join(d, "model_top.npz")); inner = np.where(mt["clear"] < 90, mt["top"], -99.0).astype(np.float32); hm = float(mt["half"])
az = np.arange(nb) * 2 * np.pi / nb; E, N = r[:, None] * np.sin(az), r[:, None] * np.cos(az); level = sea + E * lean[0] + N * lean[1]; area = r[:, None] ** 2 * step * 2 * np.pi / nb * np.ones(nb)
PAD = 128; wrap = lambda m: np.concatenate([m[:, -PAD:], m, m[:, :PAD]], 1); cut = lambda m: m[:, PAD:-PAD]
# what may hide the sea from a photo: the land, but not small islands: they are what's looked for
lab, n = label(wrap(~sm), np.ones((3, 3))); size = np.bincount(lab.ravel(), wrap(area).ravel()); size[0] = 0; isle = cut((size[lab] < 4000) & (lab > 0)); block = np.where(isle, level - .5, z).astype(np.float32)


@njit(fastmath=True)
def top_at(e, n, block, inner, hm, r0, step, sea, le, ln):                # of what may stand in the way
    nr, nb = block.shape; ra = (e * e + n * n) ** .5; h = -99.0
    if ra > r0: i = min(int(np.log(ra / r0) / step), nr - 1); j = int((np.arctan2(e, n) / (2 * np.pi)) % 1.0 * nb) % nb; h = block[i, j]
    s = inner.shape[0] / (2 * hm); y, x = int((hm - n) * s), int((e + hm) * s)
    if 0 <= y < inner.shape[0] and 0 <= x < inner.shape[1]: h = max(h, inner[y, x])
    return h


@njit(fastmath=True)
def land_behind(X, Y, Z, cx, cy, cz, block, inner, hm, r0, step, sea, le, ln):          # whether the line of sight from a photo through a place there ends on known land
    far = (X * X + Y * Y) ** .5; go = 1.5
    for s in range(70):
        t = 1 + go / far; e, n, h = cx + X * t, cy + Y * t, cz + Z * t
        if h < sea + e * le + n * ln: return False
        if top_at(e, n, block, inner, hm, r0, step, sea, le, ln) > h: return True
        go = go * 1.09 + .8
    return False


@njit(parallel=True, fastmath=True)
def outlines(E, N, B, R, C, F, W, H, o, k, block, inner, hm, r0, step, sea, le, ln):
    m = len(E); J = len(C); rock, free, foot = np.zeros(m, np.int32), np.zeros(m, np.int32), np.zeros(m, np.int32); hull = np.full(m, 99.0, np.float32)
    for i in prange(m):
        tops = np.full(J, 1e3)
        for j in range(J):
            X, Y, Z = E[i] - C[j, 0], N[i] - C[j, 1], B[i] - C[j, 2]; zc = R[j, 2, 0] * X + R[j, 2, 1] * Y + R[j, 2, 2] * Z
            if zc < 20: continue
            u = F * (R[j, 0, 0] * X + R[j, 0, 1] * Y + R[j, 0, 2] * Z) / zc + W / 2; v = F * (R[j, 1, 0] * X + R[j, 1, 1] * Y + R[j, 1, 2] * Z) / zc + H / 2
            if u < 8 or u > W - 8 or v < 8 or v > H + 400: continue
            h0 = 0.0          # the lowest height there in clear sight, over the land in front
            for s in range(1, 90):
                t = (s / 90.0) ** 1.5; b = top_at(E[i] - X * t, N[i] - Y * t, block, inner, hm, r0, step, sea, le, ln); h0 = max(h0, (b + .3 - C[j, 2] * t) / (1 - t) - B[i])
            if h0 > 8: continue
            h = h0; a = -1.0
            while h < 26:
                zc = R[j, 2, 0] * X + R[j, 2, 1] * Y + R[j, 2, 2] * (Z + h); u = F * (R[j, 0, 0] * X + R[j, 0, 1] * Y + R[j, 0, 2] * (Z + h)) / zc + W / 2; v = F * (R[j, 1, 0] * X + R[j, 1, 1] * Y + R[j, 1, 2] * (Z + h)) / zc + H / 2
                if u < 8 or u > W - 8 or v < 8: break
                if v < H - 8:
                    if o[j, int(v / k), int(u / k)] > 0 or land_behind(X, Y, Z + h, C[j, 0], C[j, 1], C[j, 2], block, inner, hm, r0, step, sea, le, ln): a = h; break
                elif h - h0 > 1: break
                h += .2
            if a < 0: continue
            if a - h0 < .4: free[i] += 1
            else:
                rock[i] += 1; tops[rock[i] - 1] = a
                if h0 < .5: foot[i] += 1          # (seen down to the water)
        if rock[i]: s_ = np.sort(tops[:rock[i]]); hull[i] = s_[min(rock[i] - 1, int(rock[i] * .15))]
    return rock, free, foot, hull


ask = (sm | isle) & (r[:, None] > 60) & (r[:, None] < 700); yy, xx = np.nonzero(ask); rock, free, foot, hull = outlines(E[yy, xx], N[yy, xx], level[yy, xx], R, C, F, W, H, o, k, block, inner, hm, float(r[0]), step, sea, lean[0], lean[1])
is_ = np.zeros(z.shape, bool); top = np.zeros(z.shape, np.float32); good = (rock >= 3) & (free <= .12 * rock); is_[yy, xx] = good; top[yy, xx] = np.where(good, hull, 0); stands = np.zeros(z.shape, bool); stands[yy, xx] = good & (foot >= 3); stands = wrap(stands)
m = binary_closing(binary_opening(wrap(is_), np.ones((3, 3))), np.ones((3, 3))); top = median_filter(wrap(top), 5); lab, n = label(m & (top > .3), np.ones((3, 3)))
print(f"{len(yy)} places asked, {time.time() - t0:.0f} s; {good.sum()} where {(good * 1).sum() and 'something stands'}; {n} pieces")
Rw, Aw = wrap(r[:, None] * np.ones(nb)), wrap(area); add = np.zeros_like(top); kept = 0
for i in range(1, n + 1):
    p = lab == i; a = Aw[p].sum(); hi = np.percentile(top[p], 95)
    if a < 8 or hi < 1.8 or p[:, PAD:-PAD].sum() < p.sum() / 2: continue
    if a > 4000: print(f"  {a:.0f} m2 at {(Rw * p).sum() / p.sum():.0f} m: too big to be a rock nobody mapped, left out"); continue
    cols = np.flatnonzero(p.any(0)); front = np.where(p.any(0), np.argmax(p, 0), nr); wide = len(cols) * 2 * np.pi / nb * Rw[p].mean(); deep = max(3.0, .5 * wide); edge = p & (np.arange(p.shape[0])[:, None] < front + 3)          # its near edge
    if stands[edge].mean() < .3: print(f"  {wide:.0f} m wide at {Rw[p].mean():.0f} m: its foot is out of sight, so more likely land in front that is higher than measured; left out"); continue
    away_ = Rw[p].mean(); row_ = away_ ** 2 / 7900; lean_ = float(np.clip(2.2 * row_, 2.5, 45)); deep = max(deep, lean_ + row_)
    past = Rw - np.where(front < nr, r[np.minimum(front, nr - 1)], 1e9)[None]; q_ = np.clip((past - deep) / max(2.5, .5 * row_), 0, 9); even_ = gaussian_filter(np.where(p, top, 0), (0, nb / 1024)) / np.maximum(gaussian_filter(p.astype(np.float32), (0, nb / 1024)), .05); top_ = np.where(p, .5 * top + .5 * np.minimum(even_, 1.15 * top), 0)
    side = distance_transform_edt(np.pad(p, 1))[1:-1, 1:-1] * 2 * np.pi / nb * Rw          # metres in from its outline
    h = np.minimum(np.minimum(top_ * np.exp(-q_ * q_), .3 + 2.2 * side), .3 + top_ * np.clip(past / lean_, 0, 1)) * p; add = np.maximum(add, h); kept += 1; y_, x_ = np.nonzero(p); e_, n_ = (cut(wrap(E))[y_, (x_ - PAD) % nb].mean(), cut(wrap(N))[y_, (x_ - PAD) % nb].mean()); print(f"  rock at {e_:.0f},{n_:.0f}: {wide:.0f} m wide, {hi:.1f} m high; {deep:.0f} m deep, guessed")
add = cut(add); new = add > .25; rise = np.where(new, level + add, -99); had = z - level
Z = np.where(new, np.maximum(rise, np.where(isle, z, -99)), z); SM = sm & ~new; G = np.where(new, level, q["ground"]); S = np.where(new & sm, .5, q["seen"])
if src == out: shutil.copyfile(out, flat)
q.update(z=Z.astype(np.float32), sea_mask=SM, ground=G.astype(np.float32), seen=S.astype(np.float32), stacks=add.astype(np.float32)); np.savez(out[:-4] + "_new.npz", **q); os.replace(out[:-4] + "_new.npz", out); print(f"{kept} rocks built from their outlines, {area[new].sum():.0f} m2; {time.time() - t0:.0f} s")

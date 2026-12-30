"""shore_mask.py <scene> [--pic out.jpg --show 70,8]   what each photo shows along the shore: rock or water? -> env2/<scene>/shore_mask/<photo>.png (the depth maps' size): 0 land, 1 sky, 2 water, 3 can't be told
surround_open.py's own sea mask goes by colour: bare grey rock counts as foam or shade, and at El Meteorito the whole headland was "sea" (its cliffs were painted by guess, hence the grey domes and streaks). Here it's the measured
depth that tells them apart: rock is where several photos agree on a surface over the sea's level, moving water gives each photo another depth. The outlines then follow the colours (a graph cut that knows both sides)."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numba as nb, numpy as np
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--agree", type=int, default=2); ap.add_argument("--over", type=float, default=.35, help="metres over the sea from which a surface that photos agree on is rock"); ap.add_argument("--far", type=float, default=900); ap.add_argument("--pic"); ap.add_argument("--show", default=""); ap.add_argument("--only", action="store_true", help="the photos of --show alone"); a = ap.parse_args(); t0 = time.time()
D = f"{os.path.dirname(os.path.abspath(__file__))}/../env2/{a.scene}"; c = np.load(f"{D}/cameras.npz", allow_pickle=True); names = [str(n) for n in c["names"]]; R, C = c["R"].astype(np.float64), c["C"].astype(np.float64); F, W, H = float(c["F"]), int(c["W"]), int(c["H"]); S = np.load(f"{D}/surface.npz"); sea, lean = float(S["sea"]), S["lean"].astype(float); O = np.load(f"{D}/open.npz")["open"]; os.makedirs(f"{D}/shore_mask", exist_ok=True)
have = [i for i, n in enumerate(names) if os.path.exists(f"{D}/stereo_full/{n}.npz")]
with ThreadPoolExecutor(8) as ex: Z = dict(zip(have, ex.map(lambda i: np.load(f"{D}/stereo_full/{names[i]}.npz")["depth"].astype(np.float32), have)))
X, Y = np.meshgrid((np.arange(W) + .5 - W / 2) / F, (np.arange(H) + .5 - H / 2) / F)


@nb.njit(parallel=True, fastmath=True, cache=True)
def agree(d, r, cc, ds, rs, cs, F, tol):          # in how many of the other photos the surface each pixel shows is measured at the same place; and in how many the line of sight goes on through it
    h, w = d.shape; o = np.zeros((h, w), np.uint8); th = np.zeros((h, w), np.uint8)
    for y in nb.prange(h):
        for x in range(w):
            t = d[y, x]
            if t <= 0: continue
            a_, b_ = (x + .5 - w / 2) / F * t, (y + .5 - h / 2) / F * t; p = np.empty(3)
            for k in range(3): p[k] = r[0, k] * a_ + r[1, k] * b_ + r[2, k] * t + cc[k]
            for j in range(len(ds)):
                q0, q1, q2 = p[0] - cs[j, 0], p[1] - cs[j, 1], p[2] - cs[j, 2]; m = rs[j]; z = m[2, 0] * q0 + m[2, 1] * q1 + m[2, 2] * q2
                if z < 1: continue
                u = int((m[0, 0] * q0 + m[0, 1] * q1 + m[0, 2] * q2) / z * F + w / 2); v = int((m[1, 0] * q0 + m[1, 1] * q1 + m[1, 2] * q2) / z * F + h / 2)
                if u < 0 or v < 0 or u >= w or v >= h: continue
                e = ds[j, v, u]
                if e <= 0: continue
                if abs(e - z) < tol * z: o[y, x] += 1
                elif e > z * 1.04: th[y, x] += 1
    return o, th


SR, SZ, SW = np.log(S["r"].astype(np.float64)), S["z"].astype(np.float32), S["sea_mask"]


@nb.njit(parallel=True, fastmath=True, cache=True)
def lands(r, cc, F, w, h, q, lr, sz, sw, s0, l0, l1):          # for every q-th pixel: does its line of sight meet the land as known from all photos (1; 3: near the camera and well over the sea), or its sea (2), or nothing (0)
    o = np.zeros((h // q, w // q), np.uint8); nb_ = sz.shape[1]; st = lr[1] - lr[0]
    for y in nb.prange(h // q):
        for x in range(w // q):
            a_, b_ = ((x + .5) * q - w / 2) / F, ((y + .5) * q - h / 2) / F; d0, d1, d2 = r[0, 0] * a_ + r[1, 0] * b_ + r[2, 0], r[0, 1] * a_ + r[1, 1] * b_ + r[2, 1], r[0, 2] * a_ + r[1, 2] * b_ + r[2, 2]; t = 2.
            while t < 2500:
                e, n = cc[0] + d0 * t, cc[1] + d1 * t; k = min(max(int((np.log(max(np.sqrt(e * e + n * n), 1e-3)) - lr[0]) / st + .5), 0), len(lr) - 1); j = int((np.arctan2(e, n) % 6.283185307179586) / 6.283185307179586 * nb_ + .5) % nb_
                if cc[2] + d2 * t < sz[k, j]: o[y, x] = 2 if sw[k, j] else 3 if t < 45 and sz[k, j] - s0 - l0 * e - l1 * n > 1.5 else 1; break
                t = t * 1.008 + .05
    return o


def photo(i):
    im = cv2.imread(os.path.join(str(c["photos"]), names[i])); fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][i]; r2 = X * X + Y * Y; rad = 1 + k1 * r2 + k2 * r2 * r2; u = fx * (X * rad + 2 * p1 * X * Y + p2 * (r2 + 2 * X * X)) + ox; v = fy * (Y * rad + p1 * (r2 + 2 * Y * Y) + 2 * p2 * X * Y) + oy
    return cv2.remap(cv2.GaussianBlur(im, (0, 0), .45 * fx / F), (u - .5).astype(np.float32), (v - .5).astype(np.float32), cv2.INTER_LINEAR)


def beside(i):          # photos that look the same way from somewhere else
    ax = R[:, 2]; k = [j for j in have if j != i and ax[j] @ ax[i] > .55 and np.linalg.norm(C[j] - C[i]) > 1.2]; return sorted(k, key=lambda j: abs(np.linalg.norm(C[j] - C[i]) - 9) / 12 + 3 * (1 - ax[j] @ ax[i]))[:10]


def count(i):
    k = beside(i); return agree(Z[i], R[i], C[i], np.stack([Z[j] for j in k]), R[k], C[k], F, .012) if k else (np.zeros((H, W), np.uint8),) * 2


def one(q):
    i, (A, through) = q; d = Z[i]; ray = np.stack([X, Y, np.ones_like(X)], -1) @ R[i]; g = ray[..., 2] - ray[..., :2] @ lean; up = C[i][2] - sea - C[i][:2] @ lean; t = np.where(g < -1e-6, up / np.maximum(-g, 1e-6), 1e9)          # (how far along each line of sight the sea lies)
    over = up + g * d; sky = (cv2.resize((O[i] == 1).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0) & (t > 6000); wet = (t < 1e8) & ~sky          # (the sky mask takes the hazy far sea along: below the sea's horizon there's no sky)
    solid = lambda m, least, r=2: (lambda n, lab, st, _: np.isin(lab, np.flatnonzero(st[:, 4] > least)[1:] if n > 1 and st[0, 4] > least else np.flatnonzero(st[:, 4] > least)) & (lab > 0))(*cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2 * r + 1,) * 2, np.uint8)), connectivity=8)); k3 = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    none = d == 0; meas = (d > 0) & (A >= a.agree) & (A >= through) & (d < a.far); ground = (none & ~sky & wet) | ((d > 0) & (d < .7 * t) & (A >= 2) & (A > through))          # (nothing measured below the horizon: too near for the far depths, the ground under the drone)
    mb_ = cv2.blur(d, (9, 9)); even = (d > 0) & (cv2.blur(d * d, (9, 9)) - mb_ * mb_ < (.025 * mb_) ** 2) & (d < .8 * t) & (cv2.erode(d, np.ones((9, 9), np.uint8)) > 0); ground |= solid(even, 6000, 4)          # (near ground at the photo's edge, in no other photo: a smooth surface before the sea; the noise of water isn't smooth)
    sure = solid((meas & (over > a.over + .004 * d)) | ground, 300); maybe = solid(meas & (over > -.35), 60) | sure; im = photo(i); lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1), cv2.COLOR_BGR2LAB).astype(np.float32)
    noise = cv2.blur((meas & (over > -.2)).astype(np.float32), (21, 21)) < .3; far_ = cv2.dilate(maybe.astype(np.uint8), k3(20)) == 0; water = wet & ~maybe & noise          # (the depths of moving water agree with no other photo's)
    q0 = water & far_
    if q0.sum() < 3000 or sure.sum() < 3000: out = np.where(sure | ~wet, 0, 2).astype(np.uint8); out[sky] = 1; cv2.imwrite(f"{D}/shore_mask/{names[i]}.png", out); return i, im, out, over, A
    L, dark = lab[..., 0], np.zeros((H, W), bool); mw = cv2.GaussianBlur(np.where(q0, L, 0), (0, 0), 40) / np.maximum(cv2.GaussianBlur(q0.astype(np.float32), (0, 0), 40), 1e-3); mb = cv2.GaussianBlur(np.where(q0, lab[..., 2], 0), (0, 0), 40) / np.maximum(cv2.GaussianBlur(q0.astype(np.float32), (0, 0), 40), 1e-3); near_w = cv2.GaussianBlur(q0.astype(np.float32), (0, 0), 40) > .02; dark = wet & near_w & (L < mw - 28) & (lab[..., 2] > mb + 3) & (t < 700)          # (darker and greyer than the water round it: a rock too small to be measured)
    m = np.full((H, W), cv2.GC_PR_BGD, np.uint8); m[maybe] = cv2.GC_PR_FGD; m[dark] = cv2.GC_PR_FGD; core = cv2.erode(sure.astype(np.uint8), k3(9)) > 0; m[core] = cv2.GC_FGD          # (the depths reach a few pixels over an outline)
    m[(sure & ~core)] = cv2.GC_PR_FGD
    m[(water & far_ & ~cv2.dilate(dark.astype(np.uint8), k3(3)).astype(bool)) | sky] = cv2.GC_BGD; m[wet & (t > 1500) & ~maybe] = cv2.GC_BGD
    h_, w_ = H // 2, W // 2; sm = m[::2, ::2][:h_, :w_].copy(); ls = cv2.resize(lab, (w_, h_), interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8); y0 = max(int(np.argmax((~sky).any(1))) // 2 - 4, 0); rs = np.flatnonzero(((sm == cv2.GC_PR_FGD) | (sm == cv2.GC_PR_BGD)).any(1)); y1 = min(int(rs[-1]) + 40, h_) if len(rs) else h_
    part = sm[y0:y1].copy(); sk = sky[::2, ::2][:h_, :w_][y0:y1]; part[sk] = cv2.GC_BGD
    try: cv2.grabCut(ls[y0:y1], part, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error: pass
    half = np.zeros((h_, w_), np.uint8); half[y0:y1] = (part == cv2.GC_FGD) | (part == cv2.GC_PR_FGD); half[y1:] = 1; f = cv2.resize(half.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR); G = L / 255; r = 4; bx = lambda v: cv2.boxFilter(v, -1, (2 * r + 1,) * 2); mg, mf = bx(G), bx(f); va = bx(G * G) - mg * mg; al = (bx(G * f) - mg * mf) / (va + 4e-4); f = bx(al) * G + bx(mf - al * mg)          # (the outline at the depth maps' full size: a guided filter)
    rock = (f > .5) & ~sky; rock |= core; rock = solid(rock, 40, 1); wetk = solid(~rock & ~sky, 60, 0); out = np.where(wetk & wet, 2, 0).astype(np.uint8)
    at_ = cv2.resize(LAND[i], (W, H), interpolation=cv2.INTER_NEAREST); here = (at_ == 1) | (at_ == 3); old = cv2.resize((O[i] == 2).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0; lone = (out == 2) & here & ~old & (cv2.blur(L, (9, 9)) < 165) & (cv2.blur((A >= 1).astype(np.float32), (31, 31)) < .5); out[solid(lone, 1200, 4)] = 0; close = cv2.erode((at_ == 3).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0; seen_ = (d > 0) & (A >= 1) & (d > 1.5 * 45); out[(out == 2) & close & ~cv2.dilate(seen_.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)] = 0          # (ground at the photo's edge that no other photo overlaps: the land's surface is known from others, and its colour isn't the sea's)
    out[sky] = 1; cv2.imwrite(f"{D}/shore_mask/{names[i]}.png", out); return i, im, out, over, A


show = [int(q) for q in a.show.split(",") if q]; ids = [i for i in have if not a.only or i in show]; keep = {}; wide = [i for i in ids if (O[i] == 2).mean() > .003]          # (the rest look at the ground)
LAND = {i: lands(R[i], C[i], F, W, H, 8, SR, SZ, SW, sea, lean[0], lean[1]) for i in wide}
for k in range(0, len(wide), 8):
    B = [(i, count(i)) for i in wide[k:k + 8]]
    with ThreadPoolExecutor(8) as ex:
        for i, im, out, over, A in ex.map(one, B):
            if i in show: keep[i] = (im, out, over, A)
print(f"{len(wide)} of {len(names)} photos show the sea; {time.time() - t0:.0f} s")
if a.pic:
    T = []
    for i in show:
        if i not in keep: continue
        im, out, over, A = keep[i]; b = im.copy(); w_ = out == 2; b[w_] = (b[w_] * .35 + np.array([255, 160, 0]) * .65).astype(np.uint8); s_ = out == 1; b[s_] = (b[s_] * .35 + np.array([255, 0, 255]) * .65).astype(np.uint8); e = cv2.Canny((w_ * 255).astype(np.uint8), 50, 150) > 0; q = im.copy(); q[e] = (0, 0, 255); T.append(np.hstack([q, b])[:int(H * .62)])
    f = np.vstack(T); s_ = 2600 / f.shape[1]; cv2.imwrite(a.pic, cv2.resize(f, None, fx=s_, fy=s_, interpolation=cv2.INTER_AREA), [1, 90])

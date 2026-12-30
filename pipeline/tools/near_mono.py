"""near_mono.py <scene> <points.npz> <out.npz> --photos 0549,0550,... [--mono mono] [--radius 28] [--pic folder]
Ground and rock that a few photos show well but from places too far apart for the matching: surround_stereo.py wants three photos that agree, and a flight round a place at eye height, a photo every 7 m from 8 m away, has
two at the most, 40 degrees apart. Their depths there are noise, so nothing was measured and the training got a hole or smears (the western foot of Ña María's rocks, 28 Dec 2026; I had already called it "seen by no photo").
Here each photo's shape comes from the depth model (mono_depth.py: LONG=1190, into env2/<scene>/<mono>/<photo>.npz). It is tied to the measured points the photo shows (one straight line, then what is still off, smoothed over
picture and depth), and then moved nearer or farther piece by piece until the photo beside it shows the same (a sweep of up to 12 % round it, patches laid on the shape's own slope, smooth from place to place, held fast where
something is measured). Out: points where <points.npz> has none, for "near": {"also": out} (near_join_points.py puts them in after `fill`). What two photos agree on is measured; what one shows alone has the depth model's shape."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numba as nb, numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "points", "out")]; ap.add_argument("--photos", required=True); ap.add_argument("--mono", default="mono"); ap.add_argument("--radius", type=float, default=28); ap.add_argument("--mid", default="0,0"); ap.add_argument("--near", type=float, default=16, help="metres from the photo: farther off the matching does better"); ap.add_argument("--apart", type=float, default=.09, help="points no nearer than this to a measured one"); ap.add_argument("--fine", type=float, default=.036); ap.add_argument("--alone", action="store_true", help="also what one photo shows alone and nothing confirms"); ap.add_argument("--test", default="", help="e,n,r;...: measured points in these circles are kept from it, and what it makes there is held against them"); ap.add_argument("--pic"); a = ap.parse_args(); t0 = time.time()
D = f"{os.path.dirname(os.path.abspath(__file__))}/../env2/{a.scene}"; c = np.load(f"{D}/cameras.npz", allow_pickle=True); names = [str(n) for n in c["names"]]; R, C, F, W, H = c["R"].astype(float), c["C"].astype(float), float(c["F"]), int(c["W"]), int(c["H"]); mid = np.array([float(v) for v in a.mid.split(",")])
I = [next(k for k, n in enumerate(names) if n[4:8] == q) for q in a.photos.split(",")]; z = np.load(a.points); g = z["firm"] if "firm" in z.files else np.ones(len(z["p"]), bool); P, N, Sz = z["p"][g].astype(float), z["n"][g].astype(float), z["s"][g].astype(float); hid = np.zeros(len(P), bool)
for q in filter(None, a.test.split(";")): e_, n_, r_ = map(float, q.split(",")); hid |= np.hypot(P[:, 0] - e_, P[:, 1] - n_) < r_
Pt, Nt = P[hid], N[hid]; P, N, Sz = P[~hid], N[~hid], Sz[~hid]
S = 2; w, h, f = W // S, H // S, F / S          # half size: a patch of 11 pixels is 13 cm wide 8 m away
xx, yy = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5); X, Y = (xx - w / 2) / f, (yy - h / 2) / f; ray = np.stack([X, Y, np.ones_like(X)], -1)


def places(i):          # where the pixels lie in the photo as taken, as shares
    fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][i]; r2 = X * X + Y * Y; q = 1 + k1 * r2 + k2 * r2 * r2; ow, oh = c["size"][i]; return (fx * (X * q + 2 * p1 * X * Y + p2 * (r2 + 2 * X * X)) + ox) / ow, (fy * (Y * q + p1 * (r2 + 2 * Y * Y) + 2 * p2 * X * Y) + oy) / oh


CX, CD = 8, .03
def tie(m, meas, wt, sky):          # the model's shape on what is measured -> log depth, and which measured places it was laid on
    ok = (meas > 0) & ~sky; A = np.stack([m[ok], np.ones(ok.sum())], 1); y = meas[ok]; q = wt[ok] / y ** 2
    for _ in range(30): k = np.linalg.solve((A * q[:, None]).T @ A, (A * q[:, None]).T @ y); e = np.abs(A @ k / y - 1); q = wt[ok] / y ** 2 / np.maximum(e, .02)
    base = np.log(np.maximum(m * k[0] + k[1], .8)); lr = np.where(ok, np.log(np.maximum(meas, .1)) - base, 0); lo = base[~sky].min(); sh = (h // CX + 3, w // CX + 3, int((np.percentile(base[~sky], 99.5) - lo) / CD) + 3); at = np.stack([(yy - .5) / CX + 1, (xx - .5) / CX + 1, ((base - lo) / CD + 1).clip(0, sh[2] - 1)])
    def spread(v, k, sx, sd):
        G, Q = np.zeros(sh), np.zeros(sh); i = tuple(np.round(at[:, k]).astype(int)); np.add.at(G, i, v[k] * wt[k]); np.add.at(Q, i, wt[k]); G, Q = gaussian_filter(G, (sx, sx, sd)), gaussian_filter(Q, (sx, sx, sd)); return map_coordinates(G / (Q + 1e-3 * Q.max()), at, order=1, mode="nearest")
    for cut, sx, sd in ((.3, 9, 6), (.16, 6, 4), (.1, 4, 3), (.06, 3, 2)): ok &= np.abs(lr - spread(lr, ok, sx, sd)) < cut
    est = np.zeros_like(base)
    for sx, sd in ((14, 8), (7, 4), (3.5, 2.5), (1.8, 1.6)): est += spread(lr - est, ok, sx, sd)
    return base + est, ok, k, np.percentile(np.abs(lr - est)[ok], [50, 90])


def normals(l):          # of a log depth, in the camera's own axes, towards it
    B = cv2.GaussianBlur(ray * np.exp(l)[..., None], (0, 0), 2.); n = np.cross(cv2.Sobel(B, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(B, cv2.CV_64F, 0, 1, ksize=3)); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12; return n * np.sign(-(n * ray).sum(-1, keepdims=True))


@nb.njit(fastmath=True, cache=True)
def one_place(ga, gb, y0, x0, d0, nx, ny, nz, Rab, tab, steps, f, w, h, half, out):
    m = 2 * half + 1; va = np.empty(m * m, np.float32); s1 = 0.; s2 = 0.; top = nx * (x0 + .5 - w / 2) / f + ny * (y0 + .5 - h / 2) / f + nz
    for j in range(m):
        for i in range(m): v = ga[min(max(y0 + j - half, 0), h - 1), min(max(x0 + i - half, 0), w - 1)]; va[j * m + i] = v; s1 += v; s2 += v * v
    ma = s1 / (m * m); da = s2 / (m * m) - ma * ma
    if da < 2. or abs(top) < .08: return
    for k in range(len(steps)):
        d = d0 * np.exp(steps[k]); s1 = 0.; s2 = 0.; s3 = 0.; bad = False
        for j in range(m):
            for i in range(m):
                rx, ry = (x0 + i - half + .5 - w / 2) / f, (y0 + j - half + .5 - h / 2) / f; t = d * top / (nx * rx + ny * ry + nz); t = min(max(t, .8 * d), 1.25 * d); px, py, pz = rx * t, ry * t, t; qx = Rab[0, 0] * px + Rab[0, 1] * py + Rab[0, 2] * pz + tab[0]; qy = Rab[1, 0] * px + Rab[1, 1] * py + Rab[1, 2] * pz + tab[1]; qz = Rab[2, 0] * px + Rab[2, 1] * py + Rab[2, 2] * pz + tab[2]
                if qz < .3: bad = True; break
                u, v = qx / qz * f + w / 2 - .5, qy / qz * f + h / 2 - .5; iu, iv = int(np.floor(u)), int(np.floor(v))
                if iu < 0 or iv < 0 or iu >= w - 1 or iv >= h - 1: bad = True; break
                fu, fv = u - iu, v - iv; b = (gb[iv, iu] * (1 - fu) + gb[iv, iu + 1] * fu) * (1 - fv) + (gb[iv + 1, iu] * (1 - fu) + gb[iv + 1, iu + 1] * fu) * fv; s1 += b; s2 += b * b; s3 += b * va[j * m + i]
            if bad: break
        if bad: continue
        mb = s1 / (m * m); db = s2 / (m * m) - mb * mb
        if db > 1.: out[k] = (s3 / (m * m) - ma * mb) / np.sqrt(da * db)


@nb.njit(parallel=True, cache=True)
def sweep(ga, gb, ys, xs, dep, nor, Rab, tab, steps, f, w, h, half):          # how well patches of A look the same in B, for each step nearer or farther. (The work of one place in a function of its own: written into the parallel loop, whole rows of places got the first one's values)
    out = np.full((len(ys), len(steps)), -1., np.float32)
    for q in nb.prange(len(ys)): one_place(ga, gb, ys[q], xs[q], dep[q], nor[q, 0], nor[q, 1], nor[q, 2], Rab, tab, steps, f, w, h, half, out[q])
    return out


@nb.njit(fastmath=True, cache=True)
def one_line(cost, link, L, y, x, dy, dx, p1, p2):
    gh, gw, K = cost.shape; prev = np.zeros(K, np.float32); q = np.zeros(K, np.float32); first = True
    while 0 <= y < gh and 0 <= x < gw:
        if first: L[y, x] = cost[y, x]; first = False
        else:
            e = p2 if link[y, x] > 0 and link[y - dy, x - dx] > 0 and abs(link[y, x] - link[y - dy, x - dx]) < .06 else .05; m = prev.min(); q[:] = prev
            for k in range(1, K): q[k] = min(q[k], q[k - 1] + p1)
            for k in range(K - 2, -1, -1): q[k] = min(q[k], q[k + 1] + p1)
            for k in range(K): L[y, x, k] = cost[y, x, k] + min(q[k], m + e) - m
        prev[:] = L[y, x]; y += dy; x += dx


@nb.njit(parallel=True, cache=True)
def smooth(cost, link, p1, p2):          # semi-global: along eight directions, `link` 0 where the shape itself leaps
    gh, gw, K = cost.shape; tot = np.zeros_like(cost); dirs = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1))
    for r in range(8):
        dy, dx = dirs[r]; L = np.zeros_like(cost); starts = [(y, x) for y in range(gh) for x in range(gw) if not (0 <= y - dy < gh and 0 <= x - dx < gw)]
        for s in nb.prange(len(starts)): one_line(cost, link, L, starts[s][0], starts[s][1], dy, dx, p1, p2)
        tot += L
    return tot


T = {}
for i in I:
    u, v = places(i); im = cv2.imread(os.path.join(str(c["photos"]), names[i])); oh, ow = im.shape[:2]; k = ow / w; im = cv2.GaussianBlur(im, (0, 0), .4 * k); im = cv2.remap(im, (u * ow - .5).astype(np.float32), (v * oh - .5).astype(np.float32), cv2.INTER_LINEAR); q = np.load(f"{D}/{a.mono}/{names[i][:-4]}.npz"); key = next(s for s in q.files if s.startswith("d0_")); m = q[key].astype(np.float32); sk = q["s" + key[1:]]; mh, mw = m.shape; at = [(u * mw - .5).astype(np.float32), (v * mh - .5).astype(np.float32)]; m = cv2.remap(m, *at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float); sky = cv2.remap(sk.astype(np.float32), *at, cv2.INTER_LINEAR) > .5 if np.ndim(sk) else np.zeros((h, w), bool)
    x = (P - C[i]) @ R[i].T; d = x[:, 2]; vw = C[i] - P; r = np.linalg.norm(vw, axis=1); face = (vw * N).sum(1) / r; j = np.flatnonzero((d > 1) & (r < 60) & (face > .1)); x, d = x[j], d[j]; pu, pv = x[:, 0] / d * f + w / 2, x[:, 1] / d * f + h / 2; e = (pu >= 0) & (pv >= 0) & (pu < w) & (pv < h); j, d, pu, pv = j[e], d[e], pu[e].astype(int), pv[e].astype(int)
    zb = np.full((h, w), 1e9); np.minimum.at(zb, (pv, pu), d); near = cv2.erode(zb.astype(np.float32), np.ones((7, 7), np.uint8)); e = d < 1.03 * near[pv, pu]; A, B = np.zeros((h, w)), np.zeros((h, w)); np.add.at(A, (pv[e], pu[e]), np.log(d[e])); np.add.at(B, (pv[e], pu[e]), 1); meas = np.where(B > 0, np.exp(A / np.maximum(B, 1)), 0); wt = (B > 0).astype(float); l, on, k, er = tie(m, meas, wt, sky); T[i] = dict(im=im, gray=cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), m=m, sky=sky, meas=meas, wt=wt, l=l, l0=l, on=on); print(f"{names[i][4:8]}: {(meas > 0).sum():,} pixels with a measured point, {on.sum():,} used; depth = {k[0]:.2f} x model {k[1]:+.2f}; after the tie off by {er.round(4)} (half, nine of ten)", flush=True)
step = .0015; steps = np.arange(-80, 81) * step; G = 4; ys, xs = np.arange(G // 2, h, G), np.arange(G // 2, w, G); gh, gw = len(ys), len(xs)
for turn in range(2):
    new = {}
    for i in I:
        t = T[i]; l = t["l"]; n = normals(l); gl = l[np.ix_(ys, xs)]; held = np.zeros((gh, gw)); hy, hx = np.nonzero(t["on"]); np.add.at(held, ((hy // G).clip(0, gh - 1), (hx // G).clip(0, gw - 1)), 1); held = held > 0; use = (np.exp(gl) < a.near) & ~t["sky"][np.ix_(ys, xs)]; todo = use & ~held; qy, qx = np.nonzero(todo); vol = np.zeros((gh, gw, len(steps)), np.float32); have = np.zeros((gh, gw)); best = np.full((len(qy), len(steps)), 0., np.float32); two = best.copy(); cnt = np.zeros(len(qy))
        if len(qy) < 50: new[i] = l; t.update(ncc=np.zeros((h, w)), pairs=np.zeros((h, w))); continue
        py, px = ys[qy].astype(np.int64), xs[qx].astype(np.int64); dep = np.exp(l[py, px]); nn = n[py, px]; Pw = (ray[py, px] * dep[:, None]) @ R[i] + C[i]; nw = nn @ R[i]
        for o in I:
            if o == i or np.linalg.norm(C[o] - C[i]) < .8: continue
            x = (Pw - C[o]) @ R[o].T; zz = np.maximum(x[:, 2], .1); u, v = x[:, 0] / zz * f + w / 2, x[:, 1] / zz * f + h / 2; e = (x[:, 2] > .5) & (u > 8) & (v > 8) & (u < w - 8) & (v < h - 8); vv = C[o] - Pw; rr = np.linalg.norm(vv, axis=1); e &= ((vv * nw).sum(1) / rr > .15) & (rr < 2.2 * dep); s = np.flatnonzero(e); s = s[zz[s] < np.exp(T[o]["l"][v[s].astype(int), u[s].astype(int)]) * 1.12]          # (not hidden there, as far as its own shape says)
            if len(s) < 30: continue
            Rab = R[o] @ R[i].T; tab = (C[i] - C[o]) @ R[o].T; nc = sweep(t["gray"], T[o]["gray"], py[s], px[s], dep[s], nn[s], Rab, tab, steps, f, w, h, 5).clip(0, 1); cnt[s] += 1; b0 = best[s]; best[s] = np.maximum(b0, nc); two[s] = np.maximum(two[s], np.minimum(b0, nc))
        many = np.maximum(cnt, 1)[:, None]; score = np.where(many > 1, (best + .5 * two) / 1.5, best); vol[qy, qx] = 1 - score; vol[~todo] = .5; z0 = len(steps) // 2; vol[held] = np.minimum(np.abs(np.arange(len(steps)) - z0) * .1, 3.)[None]; none = todo.copy(); none[qy, qx] = cnt == 0; vol[none] = .5
        link = np.where(use, gl, 0).astype(np.float32); tot = smooth(vol, link, .012, .6); k = tot.argmin(-1); k1 = k.clip(1, len(steps) - 2); yy_, xx_ = np.mgrid[:gh, :gw]; l0, l1, l2 = tot[yy_, xx_, k1 - 1], tot[yy_, xx_, k1], tot[yy_, xx_, k1 + 1]; fine = np.where((l0 + l2 - 2 * l1) > 1e-6, .5 * (l0 - l2) / np.maximum(l0 + l2 - 2 * l1, 1e-6), 0).clip(-1, 1); ds = (k1 - z0 + fine) * step; nccb = np.zeros((gh, gw)); nccb[qy, qx] = best[np.arange(len(qy)), k[qy, qx]]; good = todo & (nccb > .5) & (k > 1) & (k < len(steps) - 2)
        meas = t["meas"] * t["on"]; wt = (meas > 0).astype(float); my, mx = np.nonzero(good); meas[ys[my], xs[mx]] = np.exp(gl[my, mx] + ds[my, mx]); wt[ys[my], xs[mx]] = 2 * nccb[my, mx]; ln, on, _, er = tie(np.exp(l), meas, wt, t["sky"]); kept = np.zeros((gh, gw), bool); kept[my, mx] = on[ys[my], xs[mx]]; new[i] = ln; t.update(ncc=cv2.resize(np.where(kept, nccb, 0).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST), pairs=cv2.resize(have.astype(np.float32), (w, h)))
        print(f"  round {turn + 1}, {names[i][4:8]}: {todo.sum() * G * G:,} pixels to match, {(cnt > 0).mean():.0%} of them in view of another; matched {good.sum() / max(todo.sum(), 1):.0%} (likeness {np.median(nccb[good]) if good.any() else 0:.2f}), kept {kept.sum() / max(todo.sum(), 1):.0%}; moved by {np.percentile(np.abs(ds[kept]) * 100, [50, 90]).round(1) if kept.any() else ''} %", flush=True)
    for i in I: T[i]["l"] = new[i]
# do they agree with each other?
out = []
for i in I:
    t = T[i]; l = t["l"]; q = (np.exp(l) < a.near) & ~t["sky"]; jump = cv2.dilate(l, np.ones((3, 3))) - cv2.erode(l, np.ones((3, 3))); q &= jump < .09; n = normals(l); cosv = -(n * ray).sum(-1) / np.linalg.norm(ray, axis=-1); q &= cosv > .12; qy, qx = np.nonzero(q); p = (ray[qy, qx] * np.exp(l[qy, qx])[:, None]) @ R[i] + C[i]; e = np.hypot(*(p[:, :2] - mid).T) < a.radius; qy, qx, p = qy[e], qx[e], p[e]; agree = np.zeros(len(p), int); against = np.zeros(len(p), int); d = np.exp(l[qy, qx])
    for o in I:
        if o == i: continue
        x = (p - C[o]) @ R[o].T; zz = np.maximum(x[:, 2], .1); u, v = x[:, 0] / zz * f + w / 2, x[:, 1] / zz * f + h / 2; s = np.flatnonzero((x[:, 2] > .5) & (u > 1) & (v > 1) & (u < w - 2) & (v < h - 2)); lo = np.exp(T[o]["l"][v[s].astype(int), u[s].astype(int)]); near_ = np.abs(lo - zz[s]) < .05 + .006 * zz[s]; agree[s] += near_; against[s] += (lo > zz[s] * 1.05 + .15) & (T[o]["ncc"][v[s].astype(int), u[s].astype(int)] > 0)
    sure = (t["ncc"][qy, qx] > 0) | (t["meas"][qy, qx] * t["on"][qy, qx] > 0); out.append(dict(p=p, k=t["im"][qy, qx][:, ::-1].astype(float), n=n[qy, qx] @ R[i], q=d / cosv[qy, qx], i=np.full(len(p), i), agree=agree, against=against, sure=sure)); print(f"{names[i][4:8]}: {len(p):,} pixels of near ground; another photo's shape within 5 cm at {np.mean(agree > 0):.0%}, it sees past them at {np.mean(against > 0):.0%}")
A = {k: np.concatenate([o[k] for o in out]) for k in out[0]}; dist, _ = cKDTree(P).query(A["p"], distance_upper_bound=a.apart, workers=6); far = ~np.isfinite(dist); ok = far & (A["against"] == 0) & ((A["agree"] > 0) | A["sure"] | a.alone); print(f"{far.sum():,} pixels lie where nothing is measured; {ok[far].mean():.0%} of them taken (two photos agree {np.mean(A['agree'][far] > 0):.0%}, matched {A['sure'][far].mean():.0%}, looked past {np.mean(A['against'][far] > 0):.0%})"); A = {k: v[ok] for k, v in A.items()}
# one photo a place: the one that shows it largest and straightest
key = np.floor(A["p"] / .25).astype(np.int64); _, vox = np.unique(key, axis=0, return_inverse=True); vox = vox.ravel(); nv = vox.max() + 1; bestq = np.full(nv, 1e9); who = np.zeros(nv, int)
for i in I: m = A["i"] == i; s_, n_ = np.bincount(vox[m], A["q"][m], nv), np.bincount(vox[m], minlength=nv); q = np.where(n_ >= 12, s_ / np.maximum(n_, 1) / np.minimum(n_ / 60, 1) ** .25, 1e8); b = q < bestq; bestq[b], who[b] = q[b], i
m = A["i"] == who[vox]; A = {k: v[m] for k, v in A.items()}; key = np.floor(A["p"] / (.8 * a.fine)).astype(np.int64); _, one = np.unique(key, axis=0, return_index=True); A = {k: v[one] for k, v in A.items()}
d, _ = cKDTree(A["p"]).query(A["p"], k=7, workers=6); lone = d[:, 6] > 4 * a.fine; A = {k: v[~lone] for k, v in A.items()}; n1 = len(A["p"]); np.savez(a.out, p=A["p"].astype(np.float32), k=A["k"].astype(np.float32), n=A["n"].astype(np.float32), c=np.where(A["agree"] > 0, 2, 1).astype(np.int64), s=np.full(n1, a.fine, np.float32), photo=A["i"]); cell = np.unique(np.floor(A["p"][:, :2] / .1).astype(int), axis=0); print(f"{n1:,} points, over {len(cell) * .01:.0f} m2 (from above) -> {a.out}; {time.time() - t0:.0f} s")
for q in filter(None, a.test.split(";")):
    e_, n_, r_ = map(float, q.split(",")); m = np.hypot(A["p"][:, 0] - e_, A["p"][:, 1] - n_) < r_ - .15; h_ = np.hypot(Pt[:, 0] - e_, Pt[:, 1] - n_) < r_
    if m.sum() < 50: print(f"test {q}: nothing made there ({m.sum()} points)"); continue
    d, j = cKDTree(Pt[h_]).query(A["p"][m], k=6); w_ = d[:, 0] < 1; v = ((A["p"][m][w_, None] - Pt[h_][j[w_]]) * Nt[h_][j[w_]]).sum(-1); v = np.median(v, 1); cov = (cKDTree(A["p"][m]).query(Pt[h_][np.hypot(*(Pt[h_][:, :2] - (e_, n_)).T) < r_ - .3])[0] < .1).mean(); two = A["agree"][m][w_] > 0; print(f"test {q}: {m.sum()} points made, {cov:.0%} of the hidden ground has one within 10 cm; off by {np.percentile(np.abs(v), [50, 80, 95]).round(3)} m (half, 80, 95 %), lying {np.median(v):+.3f} m off as a whole; where two photos agree {np.percentile(np.abs(v[two]), [50, 80, 95]).round(3) if two.any() else ''}, nearest measured point {np.percentile(d[:, 0], [50, 95]).round(3)}")
if a.pic:
    os.makedirs(a.pic, exist_ok=True)
    for i in I:
        t = T[i]; n = normals(t["l"]) @ R[i]; s_ = cv2.cvtColor((np.clip(n @ np.array([-.45, -.5, .74]), 0, 1) * 235).astype(np.uint8), cv2.COLOR_GRAY2BGR); s_[t["sky"]] = 0; hm = cv2.applyColorMap((255 * np.clip((np.log(24) - t["l"]) / np.log(24 / 4), 0, 1)).astype(np.uint8), cv2.COLORMAP_TURBO); hm[t["sky"]] = 0; mv = cv2.applyColorMap((np.clip((t["l"] - t["l0"]) / .16 + .5, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TWILIGHT_SHIFTED); mv[t["sky"]] = 0; mk = t["im"].copy(); mk[t["on"]] = (0, 220, 0); mk[t["ncc"] > 0] = (255, 80, 0); cv2.imwrite(f"{a.pic}/{names[i][4:8]}.jpg", np.vstack([np.hstack([t["im"], mk]), np.hstack([hm, s_]), np.hstack([mv, np.where((t["ncc"] > 0)[..., None], cv2.applyColorMap((t["ncc"] * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS), 0)])]), [1, 88])

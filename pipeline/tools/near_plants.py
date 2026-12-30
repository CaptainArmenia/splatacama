"""near_plants.py <scene> <points.npz> <out.npz> [--reach 14] [--mid e,n] [--fine .024] [--fine-to 5] [--slope .0016] [--gains ...] [--not ...]
More starting points where the ground is rough: plants, above all. near_seeds.py trusts a pixel only where the depth is smooth and others agree to half a percent, so a bush gets a sixth of the points it takes to
be opaque, and the training, which adds splats where there are many, never makes up for it: the bush is see-through and blurred (Ña María's trial, 26 Dec 2026; the old model's was better). Here a pixel counts
where at least --agree other photos have a surface at about that place (1.2% and 3 cm) and no more of them look through it, away from outlines against something far behind (there the depth has a rim of the
background's colour). One point per cube as in near_seeds.py, none where <points.npz> has one already, thinned to about --cover layers of discs."""
import argparse, json, os, sys
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import near_sky
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "src", "out")]; ap.add_argument("--reach", type=float, default=14); ap.add_argument("--mid", default="0,0"); ap.add_argument("--fine", type=float, default=.024); ap.add_argument("--fine-to", type=float, default=5); ap.add_argument("--slope", type=float, default=.0016); ap.add_argument("--gains"); ap.add_argument("--not", dest="without", default=""); ap.add_argument("--agree", type=int, default=2); ap.add_argument("--least", type=int, default=3, help="measurements a cube needs"); ap.add_argument("--cover", type=float, default=2.5); ap.add_argument("--most", type=int, default=400_000); ap.add_argument("--step", type=int, default=2); a = ap.parse_args()
W0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); D = f"{W0}/env2/{a.scene}"; c = np.load(f"{D}/cameras.npz", allow_pickle=True); names = [str(n) for n in c["names"]]; R, C = c["R"].astype(np.float64), c["C"].astype(np.float64); F, W, H = float(c["F"]), int(c["W"]), int(c["H"]); mid = np.array([float(v) for v in a.mid.split(",")])
out_ = set(a.without.split(",")); ids = [n[:-4] for n in sorted(os.listdir(f"{D}/near_a")) if n.endswith(".npz") and n[:-4] not in out_]; G = json.load(open(a.gains)) if a.gains else None; G = dict(zip(G["names"], G["rgb"])) if G else {}
def read(n):          # (single wrong pixels all over a bush: each of them would count as an outline; the middle of what is round a pixel tells them apart)
    d = near_sky.clear(D, n, np.load(f"{D}/near_a/{n}.npz")["depth"].astype(np.float32)); m = cv2.medianBlur(cv2.medianBlur(d, 5), 5); return n, np.where(np.abs(d - m) < .03 * m, d, 0), m
with ThreadPoolExecutor(8) as ex: L = list(ex.map(read, ids))
Z = {n: d for n, d, _ in L}; M = {n: m for n, _, m in L}
near = [n for n in ids if np.hypot(*(C[names.index(n)][:2] - mid)) < a.reach + 45]; ax = {n: R[names.index(n)][2] for n in ids}
dec = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4); enc = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - .055)
x, y = np.meshgrid((np.arange(W) + .5 - W / 2) / F, (np.arange(H) + .5 - H / 2) / F); ray = np.stack([x, y, np.ones_like(x)], -1); S = (slice(1, None, a.step),) * 2
def colour(n):
    i = names.index(n); im = cv2.imread(os.path.join(str(c["photos"]), n)); fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][i]; im = cv2.GaussianBlur(im, (0, 0), .8); X, Y = x[S], y[S]; r2 = X * X + Y * Y; rad = 1 + k1 * r2 + k2 * r2 * r2; u = fx * (X * rad + 2 * p1 * X * Y + p2 * (r2 + 2 * X * X)) + ox; v = fy * (Y * rad + p1 * (r2 + 2 * Y * Y) + 2 * p2 * X * Y) + oy
    return cv2.remap(im, (u - .5).astype(np.float32), (v - .5).astype(np.float32), cv2.INTER_LINEAR)[..., ::-1]
def beside(n): i = names.index(n); s = {k: np.linalg.norm(C[names.index(k)] - C[i]) / 10 + 2 * (1 - ax[k] @ ax[n]) for k in ids if k != n and ax[k] @ ax[n] > .35}; return sorted(s, key=s.get)[:12]
def one(n):
    i = names.index(n); d, m_ = Z[n], M[n]; ker = np.ones((5, 5), np.uint8); lo, hi = cv2.erode(m_, ker), cv2.dilate(m_, ker); edge = cv2.dilate(((hi - lo > .06 * m_) | (lo == 0)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0; lo, hi = cv2.erode(d, ker), cv2.dilate(d, ker); flat = (lo > 0) & (hi - lo < .025 * m_)
    X = ((ray * d[..., None]) @ R[i] + C[i])[S]; m = (d > 0)[S] & ~edge[S] & ~flat[S] & (np.hypot(X[..., 0] - mid[0], X[..., 1] - mid[1]) < a.reach); P = X[m]; v = np.zeros(len(P), int); o = np.zeros(len(P), int)
    if not len(P): return P.astype(np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
    for k in beside(n):
        j = names.index(k); p = (P - C[j]) @ R[j].T; z = np.maximum(p[:, 2], 1e-3); u, w = (p[:, 0] / z * F + W / 2).astype(int), (p[:, 1] / z * F + H / 2).astype(int); ok = (p[:, 2] > .5) & (u >= 2) & (u < W - 2) & (w >= 2) & (w < H - 2); e = np.zeros(len(P)); e[ok] = M[k][w[ok], u[ok]]; v += ok & (np.abs(e - z) < .012 * z + .03); o += ok & (e > z * 1.02 + .06)
    g = (v >= a.agree) & (o <= v); col = colour(n)[m][g].astype(np.float64)
    if n in G: col = enc(dec(col / 255) * np.array(G[n])).clip(0, 1) * 255
    look = C[i] - P[g]; look /= np.linalg.norm(look, axis=1, keepdims=True) + 1e-9; return P[g].astype(np.float32), col.astype(np.float32), look.astype(np.float32), (1 / d[S][m][g] ** 2).astype(np.float32)
with ThreadPoolExecutor(5) as ex: L = list(ex.map(one, near))
P, K, N, w = (np.concatenate([q[k] for q in L]) for k in range(4)); side = a.fine + a.slope * np.maximum(np.hypot(P[:, 0] - mid[0], P[:, 1] - mid[1]) - a.fine_to, 0); lev = np.ceil(np.log2(side / a.fine) * 2).clip(0); s = a.fine * 2 ** (lev / 2); key = np.concatenate([np.floor(P / s[:, None]).astype(np.int64), lev[:, None].astype(np.int64)], 1); h = (key[:, 0] * 73856093) ^ (key[:, 1] * 19349663) ^ (key[:, 2] * 83492791) ^ (key[:, 3] * 2654435761)
_, inv, cnt = np.unique(h, return_inverse=True, return_counts=True); inv = inv.ravel(); W_ = np.bincount(inv, w); mean = lambda V: np.stack([np.bincount(inv, V[:, k] * w) for k in range(3)], 1) / W_[:, None]; p, k, n = mean(P), mean(K), mean(N); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9; sz = np.bincount(inv, s) / cnt; g = cnt >= a.least
old = np.load(a.src); T = cKDTree(old["p"]); dd = T.query(p, distance_upper_bound=.5, workers=6)[0]; g &= dd > .8 * sz; alone = cKDTree(p[g]).query(p[g], k=5, workers=6)[0][:, 4] > 3 * sz[g]; g[np.flatnonzero(g)[alone]] = False
m = np.flatnonzero(g); layers = cKDTree(p[m]).query_ball_point(p[m], .12, workers=6, return_length=True) * sz[m] ** 2 / (np.pi * .12 ** 2); go = np.random.default_rng(2).random(len(m)) < a.cover / np.maximum(layers, 1e-6); m = m[go]
if len(m) > a.most: m = np.random.default_rng(3).choice(m, a.most, replace=False)
put = dict(p=p[m], k=k[m], n=n[m], c=cnt[m], s=sz[m]); np.savez(a.out, **{q: np.concatenate([old[q], put[q].astype(old[q].dtype)]) for q in "pkncs"}); r = np.hypot(p[m, 0] - mid[0], p[m, 1] - mid[1])
print(f"{len(P) / 1e6:.1f}M rough measurements that agree, {int(g.sum()):,} cubes without a point yet, {np.median(layers) if len(layers) else 0:.1f} layers -> {len(m):,} points on plants and other rough places: " + ", ".join(f"{lo_}-{hi_} m {((r >= lo_) & (r < hi_)).sum() / 1e3:.0f}k" for lo_, hi_ in ((0, 5), (5, 10), (10, 20), (20, 40))) + f"; {len(old['p']):,} -> {len(old['p']) + len(m):,}")

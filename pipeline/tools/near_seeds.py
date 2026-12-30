"""near_seeds.py <scene> <out.npz> [--reach 28] [--fine .016] [--fine-to 5] [--slope .0022] [--gains <scene dir>/gains.json] [--mid e,n]
The site's surfaces as measured in its photos (tools/near_stereo.sh), as starting points for a training: a pixel counts where the depth has no step and at least
three other photos' depths agree to 0.5%; then one averaged point (and colour, exposure evened out) per cube, whose side grows from --fine near the middle by --slope a metre.
p: metres east, north, up of the scene's centre; k: colours; n: the surface's direction; c: how many measurements.
The cubes are averaged in parts (--parts): 69 million measurements at once took 19 GB (Pirca del Rubio Mugre, 27 Dec 2026); in parts it's 7 to 8, the same points to the last bit."""
import argparse, json, os, sys
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import near_sky
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("out"); ap.add_argument("--reach", type=float, default=28); ap.add_argument("--fine", type=float, default=.016); ap.add_argument("--fine-to", type=float, default=5); ap.add_argument("--slope", type=float, default=.0022)
ap.add_argument("--gains"); ap.add_argument("--mid", default="0,0"); ap.add_argument("--step", type=int, default=2); ap.add_argument("--agree", type=int, default=3); ap.add_argument("--parts", type=int, default=10); ap.add_argument("--not", dest="without", default="", help="photos left out (held out of the training)"); a = ap.parse_args()
W0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); D = f"{W0}/env2/{a.scene}"; c = np.load(f"{D}/cameras.npz", allow_pickle=True); names = [str(n) for n in c["names"]]; R, C = c["R"].astype(np.float64), c["C"].astype(np.float64); F, W, H = float(c["F"]), int(c["W"]), int(c["H"]); mid = np.array([float(v) for v in a.mid.split(",")])
out_ = set(a.without.split(",")); ids = [n[:-4] for n in sorted(os.listdir(f"{D}/near_a")) if n.endswith(".npz") and n[:-4] not in out_]; G = json.load(open(a.gains)) if a.gains else None; G = dict(zip(G["names"], G["rgb"])) if G else {}
Z = {}; NB = {}
def read(n):
    z = np.load(f"{D}/near_a/{n}.npz"); return n, near_sky.clear(D, n, z["depth"].astype(np.float32)), z["cost"], [names[j] for j in z["neighbours"]]
with ThreadPoolExecutor(8) as ex:
    for n, d, q, nb in ex.map(read, ids): Z[n] = (d, q[1::a.step, 1::a.step].copy()); NB[n] = nb
dec = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4); enc = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - .055)
x, y = np.meshgrid((np.arange(W) + .5 - W / 2) / F, (np.arange(H) + .5 - H / 2) / F); ray = np.stack([x, y, np.ones_like(x)], -1); S = (slice(1, None, a.step),) * 2; reach_ = a.reach
def colour(n):
    i = names.index(n); im = cv2.imread(os.path.join(str(c["photos"]), n)); fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][i]; im = cv2.GaussianBlur(im, (0, 0), .8); X, Y = x[S], y[S]; r2 = X * X + Y * Y; rad = 1 + k1 * r2 + k2 * r2 * r2; u = fx * (X * rad + 2 * p1 * X * Y + p2 * (r2 + 2 * X * X)) + ox; v = fy * (Y * rad + p1 * (r2 + 2 * Y * Y) + 2 * p2 * X * Y) + oy
    return cv2.remap(im, (u - .5).astype(np.float32), (v - .5).astype(np.float32), cv2.INTER_LINEAR)[..., ::-1]
ax = {n: R[names.index(n)][2] for n in Z}
def beside(n): i = names.index(n); s = {k: np.linalg.norm(C[names.index(k)] - C[i]) / 10 + 2 * (1 - ax[k] @ ax[n]) for k in Z if k != n and ax[k] @ ax[n] > .35}; return sorted(s, key=s.get)[:12]          # (those nearest to it that look the same way)
def one(n):
    i = names.index(n); d, q = Z[n]; ker = np.ones((5, 5), np.uint8); lo, hi = cv2.erode(d, ker), cv2.dilate(d, ker); flat = (d > 0) & (lo > 0) & (hi - lo < .025 * d); edge = cv2.dilate(((hi - lo > .06 * d) | (lo == 0)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; flat &= ~edge          # (by an outline the pixels have what's behind it in their colour)
    X = (ray * d[..., None]) @ R[i] + C[i]
    gx, gy = cv2.Sobel(X, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(X, cv2.CV_64F, 0, 1, ksize=3); nor = np.cross(gx, gy); nor /= np.linalg.norm(nor, axis=-1, keepdims=True) + 1e-12; nor *= np.sign(((C[i] - X) * nor).sum(-1, keepdims=True))
    X, nor = X[S], nor[S]; m = flat[S] & (q < 70) & (np.hypot(X[..., 0] - mid[0], X[..., 1] - mid[1]) < reach_); P = X[m]; v = np.zeros(len(P), int); t = np.zeros(len(P), int)
    for k in beside(n):
        if k not in Z: continue
        j = names.index(k); p = (P - C[j]) @ R[j].T; z = np.maximum(p[:, 2], 1e-3); u, w = (p[:, 0] / z * F + W / 2).astype(int), (p[:, 1] / z * F + H / 2).astype(int); ok = (p[:, 2] > .5) & (u >= 0) & (u < W) & (w >= 0) & (w < H); e = np.zeros(len(P)); e[ok] = Z[k][0][w[ok], u[ok]]; v += ok & (np.abs(e - z) < .005 * z)
    g = v >= a.agree; col = colour(n)[m][g].astype(np.float64)
    if n in G: col = enc(dec(col / 255) * np.array(G[n])).clip(0, 1) * 255
    dist = d[S][m][g]; P = P[g].astype(np.float32); lev, _, h = cubes(P); return n, P, col.astype(np.float32), nor[m][g].astype(np.float32), (1 / dist ** 2).astype(np.float32), lev.astype(np.uint8), h, g.mean() if len(g) else 0
def cubes(P):          # (each measurement's cube: its size's number, its side, its name)
    side = a.fine + a.slope * np.maximum(np.hypot(P[:, 0] - mid[0], P[:, 1] - mid[1]) - a.fine_to, 0); lev = np.ceil(np.log2(side / a.fine) * 2).clip(0) ; s = a.fine * 2 ** (lev / 2); key = np.concatenate([np.floor(P / s[:, None]).astype(np.int64), lev[:, None].astype(np.int64)], 1); return lev, s, (key[:, 0] * 73856093) ^ (key[:, 1] * 19349663) ^ (key[:, 2] * 83492791) ^ (key[:, 3] * 2654435761)
with ThreadPoolExecutor(5) as ex: L = list(ex.map(one, ids))
print("agreeing pixels by photo:", " ".join(f"{n[4:8]}:{100 * s:.0f}%" for n, *_, s in L)); total = sum(len(q[1]) for q in L); print(f"{total / 1e6:.1f}M agreeing measurements within {a.reach:g} m"); Z.clear()
some = np.sort(np.concatenate([q[6][::97] for q in L])); cut = [None] + [some[len(some) * k // a.parts] for k in range(1, a.parts)] + [None]; out = []          # (by the cubes' names, in their order: every cube whole in one part)
for lo, hi in zip(cut[:-1], cut[1:]):
    M = [np.flatnonzero((True if lo is None else q[6] >= lo) & (True if hi is None else q[6] < hi) & np.ones(len(q[6]), bool)) for q in L]; P, K, N, w, lev, h = (np.concatenate([q[k][m] for q, m in zip(L, M)]) for k in range(1, 7)); del M
    _, inv, cnt = np.unique(h, return_inverse=True, return_counts=True); inv = inv.ravel(); W_ = np.bincount(inv, w); mean = lambda V: np.stack([np.bincount(inv, V[:, k] * w) for k in range(3)], 1) / W_[:, None]; p, k, n = mean(P), mean(K), mean(N); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9; g = cnt >= 2
    out.append((p[g], k[g], n[g], cnt[g], (np.bincount(inv, a.fine * 2 ** (lev.astype(np.float64) / 2)) / cnt)[g]))
del L; p, k, n, cnt, sz = (np.concatenate([q[i] for q in out]) for i in range(5)); del out
from scipy.spatial import cKDTree          # a point alone, or of another colour or height than all round it, is a slip
tr = cKDTree(p); bad_ = []
for i in range(0, len(p), 400000):
    q = slice(i, i + 400000); dd, nn = tr.query(p[q], k=12, workers=6); med = np.median(k[nn], 1); dev = np.abs(k[q] - med).max(1); mad = np.median(np.abs(k[nn] - med[:, None]).max(2), 1); bad_.append((dd[:, 6] > 3.2 * sz[q]) | (dev > np.maximum(3.5 * mad, 45)))
bad_ = np.concatenate(bad_); g = ~bad_; print(f"{bad_.mean():.1%} left out as slips")
np.savez(a.out, p=p[g].astype(np.float32), k=k[g].astype(np.float32), n=n[g].astype(np.float32), c=cnt[g], s=sz[g].astype(np.float32)); d = np.hypot(p[g, 0] - mid[0], p[g, 1] - mid[1]); print(f"-> {g.sum():,} points:", ", ".join(f"{lo}-{hi} m {((d >= lo) & (d < hi)).sum() / 1e3:.0f}k" for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 80))))

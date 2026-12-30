"""middle.py <scene> <points.npz> <out.npz> --in "e,n;e,n;..." [--not 0571,0588] [--z lo,hi] [--colour 40,36,36] [--pic out.jpg]
Step 1b. A slope or flank that many photos see, but all at a flat angle: near_seeds.py finds no two that agree there and leaves it bare. Each photo's distances give one height per 20 cm cell (seen from above); where at least three photos and 45 % of those that show the cell lie within 40 cm of the middle one, that middle height is taken.
Adds points only where <points> has none, inside the outline; holes between them are bridged smoothly (made up: it says how many m2). For slopes, not for overhangs: one height per cell. --not: photos whose distances are noise. 1 minute, 1.5 GB."""
import argparse, sys, os, warnings; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from of_lib import *; import near_sky; warnings.filterwarnings('ignore')
from scipy import ndimage as ni; from scipy.spatial import cKDTree; from shore_lib import Shore
a = argparse.ArgumentParser(); [a.add_argument(k) for k in ('scene', 'points', 'out')]; a.add_argument('--in', dest='inn', required=True); a.add_argument('--not', dest='no', default=''); a.add_argument('--z'); a.add_argument('--colour', default='40,36,36'); a.add_argument('--pic'); a = a.parse_args()
A = dict(np.load(a.points)); P = A['p'].astype(float); poly = outline(a.inn); c = .2; lo = poly.min(0) - 2; n = tuple(np.ceil((poly.max(0) + 2 - lo) / c).astype(int)); E = Shore(a.scene); D = f'env2/{a.scene}'; NO = {q for q in a.no.split(',') if q}
near = ((P[:, :2] > lo - 3) & (P[:, :2] < poly.max(0) + 5)).all(1); assert near.any(), 'no measured point near the outline'; z0, z1 = [float(v) for v in a.z.split(',')] if a.z else (np.percentile(P[near, 2], 1) - 4, P[near, 2].max() + 3); C_ = np.r_[poly.mean(0), np.median(P[near, 2])]
x, y = np.meshgrid((np.arange(E.W) + .5 - E.W / 2) / E.F, (np.arange(E.H) + .5 - E.H / 2) / E.F); ray = np.stack([x, y, np.ones_like(x)], -1); V = []; used = []
def middles(K, Z):          # the middle height per cell
    f = K[:, 0] * n[1] + K[:, 1]; o = np.lexsort((Z, f)); f, Z = f[o], Z[o]; s = np.flatnonzero(np.r_[True, f[1:] != f[:-1]]); G = np.full(n, np.nan); G.ravel()[f[s]] = Z[s + np.diff(np.r_[s, len(f)]) // 2]; return G
for i, nm in enumerate(E.names):
    f = f'{D}/near_a/{nm}.npz'
    if not os.path.exists(f) or nm[4:8] in NO: continue
    p = E.R[i] @ (C_ - E.C[i])
    if p[2] < 3 or abs(p[0] / p[2] * E.F) > E.W / 2 + 200 or abs(p[1] / p[2] * E.F) > E.H / 2 + 200: continue
    z = np.load(f); d = near_sky.clear(D, nm, z['depth'].astype(np.float32)); d[z['cost'] > 75] = 0; ker = np.ones((3, 3), np.uint8); l_, h_ = cv2.erode(d, ker), cv2.dilate(d, ker); d[(l_ <= 0) | (h_ - l_ > .02 * d)] = 0; ok = d > 0; X = (ray[ok] * d[ok][:, None]) @ E.R[i] + E.C[i]
    k = np.floor((X[:, :2] - lo) / c).astype(int); g = (k >= 0).all(1) & (k[:, 0] < n[0]) & (k[:, 1] < n[1]) & (X[:, 2] > z0) & (X[:, 2] < z1)
    if g.sum() >= 300: V.append(middles(k[g], X[g, 2])); used.append(nm[4:8])
assert len(V) >= 3, f'only {len(V)} photos show it'
Q = np.stack(V); cnt = np.isfinite(Q).sum(0); med = np.nanmedian(Q, 0); agree = (np.abs(Q - med) < .4).sum(0); good = (agree >= 3) & (agree >= .45 * cnt); Hm = np.where(good, med, np.nan)
k = np.floor((P[:, :2] - lo) / c).astype(int); i = (k >= 0).all(1) & (k[:, 0] < n[0]) & (k[:, 1] < n[1]); B = middles(k[i], P[i, 2]); have = np.isfinite(B) & (np.bincount(k[i, 0] * n[1] + k[i, 1], minlength=n[0] * n[1]).reshape(n) >= 4); both = have & good
print(f'{len(V)} photos; in the outline and round it {good.mean():.0%} of the cells have a middle height; against the measured points beside it (10, 50, 90 %):', np.percentile((Hm - B)[both], [10, 50, 90]).round(2).tolist() if both.any() else '-')
F = np.where(have, B, Hm); ok = np.isfinite(F); W = ni.median_filter(F[tuple(ni.distance_transform_edt(~ok, return_distances=False, return_indices=True))], 5); xc, yc = (lo[j] + (np.arange(n[j]) + .5) * c for j in (0, 1)); XX, YY = np.meshgrid(xc, yc, indexing='ij'); inp = inside(poly, np.c_[XX.ravel(), YY.ravel()]).reshape(n)
use = inp & ~have & (ni.uniform_filter(ok.astype(float), 5) > .35); full = ni.binary_fill_holes(use | have) & inp & ~have; hole = full & ~use; W[hole] = np.nan; W = W[tuple(ni.distance_transform_edt(np.isnan(W), return_distances=False, return_indices=True))]
for _ in range(600 if hole.any() else 0): W = np.where(hole, ni.uniform_filter(W, 3), W)
gx, gy = np.gradient(W, c); st = .06; u_, v_ = np.meshgrid(np.arange(lo[0], lo[0] + n[0] * c, st), np.arange(lo[1], lo[1] + n[1] * c, st), indexing='ij'); q = [(u_ - lo[0]) / c - .5, (v_ - lo[1]) / c - .5]; m = lambda f: ni.map_coordinates(f, q, order=1, mode='nearest'); u = m(full.astype(float)) > .5; z_, gx, gy = m(W), m(gx), m(gy); sl = np.sqrt(1 + gx ** 2 + gy ** 2)[u]
X = np.c_[u_[u], v_[u], z_[u]]; N = np.c_[-gx[u], -gy[u], np.ones(u.sum())]; N /= np.linalg.norm(N, axis=1, keepdims=True); ext, en = [X], [N]
for s in (1, 2, 3):          # steep: more points up the slope
    w = sl > 1.3 * s
    if w.any(): j = np.random.default_rng(s).uniform(-.5, .5, (w.sum(), 2)) * st; ext.append(np.c_[X[w, :2] + j, X[w, 2] + gx[u][w] * j[:, 0] + gy[u][w] * j[:, 1]]); en.append(N[w])
X, N = np.concatenate(ext), np.concatenate(en); w = cKDTree(P).query(X)[0] > .05; X, N = X[w], N[w]; add = dict(p=X, k=np.tile([float(v) for v in a.colour.split(',')], (len(X), 1)), n=N, c=np.full(len(X), 3), s=np.full(len(X), .055)); np.savez(a.out, **{q_: np.concatenate([A[q_], add[q_].astype(A[q_].dtype)]) for q_ in A})
print(f'{len(X):,} points added on {full.sum() * c * c:.1f} m2 (plan), {hole.sum() * c * c:.1f} m2 of them bridged (made up); slope {np.percentile(np.degrees(np.arccos(N[:, 2])), [10, 50, 90]).round().tolist() if len(X) else "-"} degrees; {len(P):,} -> {len(P) + len(X):,}')
if a.pic: cv2.imwrite(a.pic, plan(np.concatenate([P[near], X]), np.r_[np.zeros(near.sum()), np.ones(len(X))]))

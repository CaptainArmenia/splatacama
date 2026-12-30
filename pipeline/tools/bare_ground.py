"""bare_ground.py <scene> <version> --at "e,n,r;..." --points shore/<scene>/f.npz --out points.npz --into in.splat out.splat [--also in_light.splat out_light.splat]
A slope that visitors look at from the side and that has no splats, only the painted ground, which there is a smear (second Pirca Las Locitas, the slope beside the far ridge, 28 Dec 2026). Inside the discs, wherever no splat covers it, this lays small plain discs on the painted ground (every 8 cm) and
adds them to the shore's points as made-up ones; then `shore_stamp.py <scene> points.npz out.splat new.splat --also ... --land <version>` puts real ground of the scene, with its stones and its relief, in their place. In that order: the stamping replaces discs, it doesn't fill empty ground.
INVENTED ground. First the painted ground's own picture there: land_patch.py --at (the discs take their colour from it)."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor, near_middle as nm
from scipy.spatial import cKDTree
from near_mend import discs
from shore_lib import Land
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("version"); ap.add_argument("--at", required=True); ap.add_argument("--points", required=True); ap.add_argument("--out", required=True); ap.add_argument("--into", nargs=2, required=True); ap.add_argument("--also", nargs=2); ap.add_argument("--step", type=float, default=.08); a = ap.parse_args()
D = np.array([[float(v) for v in q.split(",")] for q in a.at.strip().split(";")]); s = a.step; lo, hi = (D[:, :2] - D[:, 2:]).min(0) - 1, (D[:, :2] + D[:, 2:]).max(0) + 1; side = float((hi - lo).max()); px = .05; M = int(side / px); g = visitor.load(a.scene, a.into[0]); solid = nm.above(g, (lo[0] + side / 2, lo[1] + side / 2), side, M)[1]
whole = cv2.morphologyEx((solid > .85).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); whole = cv2.morphologyEx(whole, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)); app, name = f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.version}"; h = nm.painted(app, name)
x = np.arange(lo[0], lo[0] + side, s) + s / 2; X, Y = [q.ravel() for q in np.meshgrid(x, x - lo[0] + lo[1])]; X = X + (np.floor((Y - lo[1]) / s) % 2) * s / 2; m = (np.hypot(X[:, None] - D[:, 0], Y[:, None] - D[:, 1]) < D[:, 2]).any(1); i, j = ((lo[1] + side - Y) / px).astype(int).clip(0, M - 1), ((X - lo[0]) / px).astype(int).clip(0, M - 1); m &= whole[i, j] == 0; X, Y = X[m], Y[m]
Z = h(X, Y); d = .3; gx, gy = (h(X + d, Y) - h(X - d, Y)) / 2 / d, (h(X, Y + d) - h(X, Y - d)) / 2 / d; N = np.stack([-gx, -gy, np.ones(len(X))], 1); N /= np.linalg.norm(N, axis=1, keepdims=True); T = cv2.imread(f"{app}/{name}_above.webp"); L = Land(app, name); R, row = L.R[L.inner:], L.row[L.inner:]


def paint(x, y, T):          # the picture's colour at places on the ground
    H, W = T.shape[:2]; r, c = np.hypot(x, y), (np.arctan2(x, y) % (2 * np.pi)) / (2 * np.pi) * L.cols; b = np.floor(c).astype(int); f = c - b; b0, b1 = b % L.cols, (b + 1) % L.cols; at = lambda M, i: M[i, b0] * (1 - f) + M[i, b1] * f; i0, i1 = np.zeros(len(r), int), np.full(len(r), len(R) - 1)
    while (i1 - i0 > 1).any(): k = (i0 + i1) // 2; q = at(R, k) <= r; i0, i1 = np.where(q, k, i0), np.where(q, i1, np.maximum(k, i0 + 1))
    a0 = at(R, i0); w = np.clip((r - a0) / np.maximum(at(R, i1) - a0, 1e-9), 0, 1); v = at(row, i0) * (1 - w) + at(row, i1) * w; n = len(x) // 1000 + 1; pad = lambda q: np.pad(q, (0, n * 1000 - len(q)), mode="edge").reshape(n, 1000).astype(np.float32); return cv2.remap(T, pad(c / L.cols * W - .5), pad(v * H - .5), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:len(x)]


z = dict(np.load(a.points)); P = z["p"]; old = (z["v"] == 0) & (np.hypot(P[:, None, 0] - D[:, 0], P[:, None, 1] - D[:, 1]) < D[:, 2]).any(1); dd = cKDTree(P[old]).query(np.stack([X, Y, Z], 1), distance_upper_bound=.12)[0] if old.any() else np.full(len(X), 9.); k = dd > .1; X, Y, Z, N = X[k], Y[k], Z[k], N[k]
if old.any(): z["k"][old] = paint(P[old, 0].astype(float), P[old, 1].astype(float), cv2.GaussianBlur(T, (0, 0), 6))[:, ::-1]
z["v"][(z["v"] == 0) & ~old] = 1          # (what else is made up stays as it was stamped)
n = len(X); K = paint(X, Y, T)[:, ::-1]; add = dict(p=np.stack([X, Y, Z], 1).astype(np.float32), k=K.astype(np.float32), n=N.astype(np.float32), c=np.full(n, -1, np.int64), s=np.full(n, s, np.float32), v=np.zeros(n, np.uint8), firm=np.zeros(n, bool)); np.savez(a.out, **{q: np.concatenate([z[q], add[q]]).astype(z[q].dtype) for q in z}); print(f"{n} discs on {n * s * s:.0f} m2 of bare ground, {old.sum()} made-up points there already -> {a.out}")
at, no, co = np.stack([X, Y, Z], 1).astype(float), N.astype(float), K.astype(float)          # (the made-up points that were there have their splats already)
for (src, out), every in ((a.into, 1), *(((a.also, 2),) if a.also else ())):
    g = visitor.load(a.scene, src); o = np.concatenate([g["b"], np.asarray(discs(g, at[::every], no[::every], np.full(len(at[::every]), .055 * every ** .5), co[::every]), np.uint8).reshape(-1, 32)]); o.tofile(out); print(f"{out}: {len(o):,} splats")

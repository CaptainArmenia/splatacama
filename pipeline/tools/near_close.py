"""near_close.py <seeds.npz> <out.npz> [--reach 31.5] [--area 2] [--wide .7] [--rough .25] [--pic f]
Closes the small holes near_fill.py left in even ground (where a photo's faulty depth said it could look through, or no photo was sure): holes up to --area m2 and --wide metres from their rim, whose rim is even to
within --rough metres. Points go in at the height of the rim, coloured like the nearest. Real pits and cracks have an uneven rim or are larger: they stay open."""
import argparse
import cv2, numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, find_objects, gaussian_filter, label
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument("seeds"); ap.add_argument("out"); ap.add_argument("--reach", type=float, default=31.5); ap.add_argument("--area", type=float, default=2); ap.add_argument("--wide", type=float, default=.7); ap.add_argument("--rough", type=float, default=.25); ap.add_argument("--mid", default="0,0"); ap.add_argument("--above", type=float, default=-1e9, help="points lower than this are left out: surf between rocks, which moves from photo to photo"); ap.add_argument("--pic"); a = ap.parse_args()
z = np.load(a.seeds); Q = {k: z[k] for k in ("p", "k", "n", "c", "s")}; p = Q["p"].astype(float); mid = np.array([float(v) for v in a.mid.split(",")]); cs = .04; B = a.reach + 1; n = int(2 * B / cs); x = p[:, :2] - mid; ok = (np.abs(x) < B - .05).all(1); i, j = ((B - x[ok, 1]) / cs).astype(int), ((x[ok, 0] + B) / cs).astype(int); pz = p[ok, 2]; sd_ = Q["s"][ok]
any_ = np.zeros((n, n), bool); any_[i, j] = True; low = np.full((n, n), 1e9); np.minimum.at(low, (i, j), pz); S = np.zeros((n, n), np.float32); S[i, j] = sd_; e_, n_ = np.meshgrid((np.arange(n) + .5) * cs - B, B - (np.arange(n) + .5) * cs); rr = np.hypot(e_, n_)
d, near_ = distance_transform_edt(~any_, return_indices=True); d *= cs; sd = S[near_[0], near_[1]]; hole = (d > 1.15 * sd + .03) & (rr < a.reach); grown = binary_dilation(hole, iterations=2) & ~any_; lab, m = label(grown, np.ones((3, 3))); new = []; left = 0; done = np.zeros((n, n), bool)
for k, s in enumerate(find_objects(lab), 1):
    s = tuple(slice(max(q.start - 6, 0), q.stop + 6) for q in s); g = lab[s] == k; hs = g & hole[s]
    if not hs.any(): continue
    ar = g.sum() * cs * cs; rim = binary_dilation(g, iterations=4) & any_[s]; e, nn, h = e_[s][rim], n_[s][rim], low[s][rim]
    if len(h) < 8: continue
    A = np.stack([np.ones(len(h)), e, nn], 1); q = np.linalg.lstsq(A, h, rcond=None)[0]; r = h - A @ q; keep = np.abs(r) < .4
    if keep.sum() > 8: q = np.linalg.lstsq(A[keep], h[keep], rcond=None)[0]; r = h - A @ q
    if ar > a.area or d[s][hs].max() > a.wide or np.percentile(r, 92) - np.percentile(r, 8) > a.rough or np.hypot(*q[1:]) > .7: left += ar; continue
    st = float(np.median(sd[s][hs])); gg = np.arange(0, 1e-9 + max(g.shape) * cs + st, st); y0, x0 = n_[s][0, 0], e_[s][0, 0]; X, Y = np.meshgrid(x0 + gg, y0 - gg); ii, jj = ((n_[s][0, 0] + cs / 2 - Y) / cs).astype(int), ((X - e_[s][0, 0] + cs / 2) / cs).astype(int); u = (ii < g.shape[0]) & (jj < g.shape[1]); X, Y, ii, jj = X[u], Y[u], ii[u], jj[u]; u = g[ii, jj] & (d[s][ii, jj] > .55 * st); X, Y = X[u], Y[u]
    if not len(X): continue
    T = cKDTree(np.c_[e, nn]); dd, w = T.query(np.c_[X, Y], k=min(12, len(e))); w_ = 1 / (dd + .02) ** 2; res = (np.clip(r, -.12, .12)[w] * w_).sum(1) / w_.sum(1); new.append(np.c_[X, Y, q[0] + q[1] * X + q[2] * Y + res, np.full(len(X), st), np.tile(np.r_[-q[1], -q[2], 1] / np.sqrt(1 + q[1] ** 2 + q[2] ** 2), (len(X), 1))]); done[s] |= g
new = np.concatenate(new) if new else np.zeros((0, 7)); new[:, :2] += mid; print(f"{done.sum() * cs * cs:.1f} m2 of small holes in even ground closed with {len(new):,} points; {left:.1f} m2 left open (large, or at steps, rocks and pits)")
if len(new): k = cKDTree(p).query(new[:, :3], k=4)[1]; Q = {"p": np.concatenate([Q["p"], new[:, :3]]).astype(np.float32), "k": np.concatenate([Q["k"], np.median(Q["k"][k], 1)]).astype(np.float32), "n": np.concatenate([Q["n"], new[:, 4:7]]).astype(np.float32), "c": np.concatenate([Q["c"], np.zeros(len(new), Q["c"].dtype)]), "s": np.concatenate([Q["s"], new[:, 3]]).astype(np.float32)}
if a.above > -1e8: k = Q["p"][:, 2] > a.above; print(f"{(~k).sum():,} points lower than {a.above:g} m left out (water)"); Q = {q: v[k] for q, v in Q.items()}
np.savez(a.out, **Q)
if a.pic: im = np.full((n, n, 3), 40, np.uint8); im[any_] = (170, 170, 170); im[grown & ~done] = (60, 60, 255); im[done] = (80, 230, 80); cv2.imwrite(a.pic, im)

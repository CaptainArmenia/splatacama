"""near_pick.py: which of a training set's views to keep where there are more than memory holds (near_tiles.py --most N).

The trainer keeps all views in memory, some 20 MB each: 180 photos make 830 views and 20 GB (Pirca del Chango Amaro), the two flights over Ña María together some 1,300. Many of them show the same ground from nearly the same
place. One after the other the view is taken that adds most: a surface point counts for it by how sharply it shows it, against the sharpest of all views that do (what stands before it hides it: the photo's own depth), and less
the more chosen views show the point already; from a side it hasn't been seen from yet (eight of them) it counts half as much again. So every place keeps its sharpest views and as many sides as there are.
Pirca del Chango Amaro, 420 of 835 views: every point keeps a view at least three quarters as sharp as its sharpest, 86% two (of 88% that have two), and is in 35 views (of 85). With sharp=1.5, less=1.3 a quarter of the points lost their
sharpest view to wide ones that show much at half the size."""
import heapq, os
import numpy as np
from concurrent.futures import ThreadPoolExecutor


def pick(J, most, P, N, R, C, names, F, size, D, f0, wh, own=1.5, sharp=5, less=2, depths="near_a"):
    """J: (photo, k, j, A) as in near_tiles.py; P, N: measured points and their directions; F[k]: a view's focal length; size: (w, h) of a view; D: env2/<scene>, with the photos' own depths in `depths`; f0, wh: the depth maps' focal length and size. -> the chosen ones, in the old order"""
    w, h = size; I = sorted({q[0] for q in J}); W, H = wh
    def seen(i):
        q = (P - C[i]) @ R[i].T; z = q[:, 2]; ok = z > .4; u, v = np.zeros(len(P), int), np.zeros(len(P), int); u[ok], v[ok] = (q[ok, 0] / z[ok] * f0 + W / 2).astype(int), (q[ok, 1] / z[ok] * f0 + H / 2).astype(int); ok &= (u >= 0) & (v >= 0) & (u < W) & (v < H); f = f"{D}/{depths}/{names[i]}.npz"
        if os.path.exists(f): d = np.load(f)["depth"].astype(np.float32); d = d[np.clip(v, 0, H - 1), np.clip(u, 0, W - 1)]; ok &= (d <= 0) | (np.abs(d - z) < .03 * z + .08)
        e = P - C[i]; r = np.linalg.norm(e, axis=1); cos = np.maximum(-(e * N).sum(1) / r, .12); return i, np.flatnonzero(ok), (cos / r).astype(np.float32), ((np.arctan2(e[:, 0], e[:, 1]) / (2 * np.pi) + 1) % 1 * 8).astype(np.uint8)
    with ThreadPoolExecutor(6) as ex: S = {i: (k, r, s) for i, k, r, s in ex.map(seen, I)}
    def shows(q):
        i, k, _, A = q; at, r, s = S[i]; x = (P[at] - C[i]) @ (A @ R[i]).T; z = x[:, 2]; ok = z > .4; ok[ok] &= (np.abs(x[ok, 0]) < z[ok] * w / 2 / F[k]) & (np.abs(x[ok, 1]) < z[ok] * h / 2 / F[k]); at = at[ok]; return at.astype(np.int32), r[at] * F[k], s[at]
    with ThreadPoolExecutor(6) as ex: V = list(ex.map(shows, J))
    best = np.zeros(len(P), np.float32); [np.maximum.at(best, at, r) for at, r, _ in V]; V = [(at, np.minimum(r / (.75 * np.maximum(best[at], 1e-9)), 1) ** sharp, np.left_shift(1, s).astype(np.uint8)) for at, r, s in V]
    n, sides = np.zeros(len(P), np.float32), np.zeros(len(P), np.uint8); worth = lambda q: float((q[1] / (1 + n[q[0]]) ** less * np.where(sides[q[0]] & q[2], 1, own)).sum())
    Q = [(-worth(q), a) for a, q in enumerate(V)]; heapq.heapify(Q); took = []
    while Q and len(took) < most:          # (what a view is worth only falls as others are taken: the first whose worth still holds is the best)
        g, a = heapq.heappop(Q); now = worth(V[a])
        if Q and now < -Q[0][0] - 1e-9: heapq.heappush(Q, (-now, a)); continue
        took.append(a); at, q, s = V[a]; n[at] += q; sides[at] |= s
    top = np.zeros(len(P), np.float32); all_ = np.zeros(len(P)); [np.maximum.at(all_, at, 0) or np.add.at(all_, at, 1) for at, _, _ in V]; few = np.zeros(len(P))
    two, all2 = np.zeros(len(P)), np.zeros(len(P)); [np.add.at(all2, at, q > .99) for at, q, _ in V]
    for a in took: at, q, _ = V[a]; np.maximum.at(top, at, q); np.add.at(few, at, 1); np.add.at(two, at, q > .99)
    two = (two > 1).astype(float)
    k = all_ > 0; print(f"{len(J)} views, {len(took)} taken: a measured point is in {np.median(few[k]):.0f} of them (of {np.median(all_[k]):.0f}), one in twenty in {np.percentile(few[k], 5):.0f} or fewer (of {np.percentile(all_[k], 5):.0f}); {(top[k] > .99).mean():.0%} keep a view at least three quarters as sharp as their sharpest, {(two[k] > .99).mean():.0%} two such (of {(all2[k] > 1).mean():.0%} that have two); from {np.unpackbits(sides[k, None], axis=1).sum(1).mean():.1f} sides of eight on average")
    return [J[a] for a in sorted(took)]

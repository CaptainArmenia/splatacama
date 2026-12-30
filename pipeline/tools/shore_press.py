"""shore_press.py <points.npz> <out.npz> [--slope .0018] [--least .08] [--rounds 3] [--wide 5]
Presses measured points onto the surface they scatter about: at 80 m the photos' depths differ by half a metre, so that a rock's face came out several layers thick, each layer costing splats and none of them sharp. Each point goes, along the
surface's own direction, to the mean plane of those round it that look the same way (--wide spacings); then one point per cube again, but for those that end up by themselves.
What stands on a plain (`still` 1, shore_stand.py) isn't pressed: tufts would be flattened onto the ground round them. Nor is anything shore_stand.py made mixed with what was measured (1, 2)."""
import argparse
import numpy as np
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--slope", type=float, default=.0018); ap.add_argument("--least", type=float, default=.08); ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--wide", type=float, default=5); ap.add_argument("--k", type=int, default=40); a = ap.parse_args()
z = np.load(a.src); p, n, k, c, s, v = z["p"].astype(np.float64), z["n"].astype(np.float64), z["k"].astype(np.float64), z["c"].astype(np.float64), z["s"].astype(np.float64), z["v"]; firm = z["firm"] if "firm" in z.files else np.ones(len(p), bool); kind = z["still"].astype(np.uint8) if "still" in z.files else np.zeros(len(p), np.uint8); still = kind == 1; w = np.minimum(c, 60.) * np.where(firm, 1, .1); p0 = p.copy()


def groups(p):
    side = np.maximum(a.slope * np.hypot(p[:, 0], p[:, 1]), a.least); lev = np.round(np.log2(side / a.least) * 2).clip(0); s = a.least * 2 ** (lev / 2); q = np.floor(p / s[:, None]).astype(np.int64); lev = lev + 100 * kind; _, inv, m = np.unique((((q[:, 0] + 32768) << 40) | ((q[:, 1] + 32768) << 24) | ((q[:, 2] + 32768) << 8) | lev.astype(np.int64)), return_inverse=True, return_counts=True); return inv.ravel(), m, s


before = len(np.unique(groups(p)[0])); BL = 40000
for r in range(a.rounds):
    lie = np.flatnonzero(~still); tr = cKDTree(p[lie]); q = p.copy(); m = n.copy()
    for b in range(0, len(lie), BL):
        i = lie[b:b + BL]; d, j = tr.query(p[i], k=min(a.k, len(lie)), workers=6); j = lie[j]; g = np.exp(-(d / (a.wide * s[i][:, None] / 2)) ** 2) * w[j] * np.clip((n[j] * n[i][:, None]).sum(-1), 0, 1) ** 2; g[:, 0] += 1e-6; W = g.sum(1, keepdims=True); m_ = (g[..., None] * n[j]).sum(1) / W; m_ /= np.linalg.norm(m_, axis=1, keepdims=True) + 1e-9; c_ = (g[..., None] * p[j]).sum(1) / W; q[i] = p[i] - m_ * ((p[i] - c_) * m_).sum(1, keepdims=True); m[i] = m_
    p, n = q, m
inv, m, sd = groups(p); W = np.bincount(inv, w); mean = lambda V: np.stack([np.bincount(inv, V[:, t] * w) for t in range(3)], 1) / W[:, None]; P, K, N = mean(p), mean(k), mean(n); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9; C = np.bincount(inv, c).astype(np.int64); vm = np.zeros(len(P), np.uint8); np.maximum.at(vm, inv, v); fm = np.bincount(inv, firm) > 0; sm = np.zeros(len(P), np.uint8); np.maximum.at(sm, inv, kind)
S = np.bincount(inv, sd) / m; n0 = len(P)
for _ in range(4):          # discs that ended up by themselves are specks in the air
    ok = cKDTree(P).query(P, k=min(6, len(P)), workers=6)[0][:, -1] < 4.5 * S; P, K, N, C, vm, fm, S, sm = (v[ok] for v in (P, K, N, C, vm, fm, S, sm))
    if ok.all(): break
np.savez(a.out, p=P.astype(np.float32), k=K.astype(np.float32), n=N.astype(np.float32), c=C, s=S.astype(np.float32), v=vm, firm=fm, **(dict(still=sm) if kind.any() else {})); r = np.hypot(P[:, 0], P[:, 1]); mv = np.linalg.norm(p - p0, axis=1); print(f"{len(p0):,} points moved by {np.percentile(mv, [50, 90, 99]).round(2)} m; at this spacing {before:,} -> {n0:,}, {n0 - len(P):,} of them by themselves and left out:", ", ".join(f"{lo}-{hi} m {((r >= lo) & (r < hi)).sum() / 1e3:.0f}k" for lo, hi in ((20, 40), (40, 60), (60, 90), (90, 130), (130, 180), (180, 270), (270, 450))))

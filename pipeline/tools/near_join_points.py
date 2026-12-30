"""near_join_points.py <patch points.npz> <other points.npz> <out.npz> --mid=e,n --radius 17 [--apart .14] [--fine .045] [--not-within 0,0,16]
A patch's own measured points (near_seeds.py, near_fill.py) and, where it has none, those another step measured there (the shore's f.npz, 8 cm apart), made as fine as the patch's: each with neighbours in its own plane. For slopes the near
photos' depths cover only in part (Pirca Las Locitas, 27 Dec 2026: beyond 20 m only half)."""
import argparse, numpy as np
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("a", "b", "out")]; ap.add_argument("--mid", default="0,0"); ap.add_argument("--radius", type=float, default=17); ap.add_argument("--apart", type=float, default=.14); ap.add_argument("--fine", type=float, default=.045); ap.add_argument("--not-within", default=""); a = ap.parse_args()
A, B = ({f: v[f] for f in ("p", "k", "n", "c", "s")} for v in (np.load(a.a), np.load(a.b))); m = np.array([float(v) for v in a.mid.split(",")]); p = B["p"].astype(float); k = np.hypot(*(p[:, :2] - m).T) < a.radius
if a.not_within: e, n, r = map(float, a.not_within.split(",")); k &= np.hypot(p[:, 0] - e, p[:, 1] - n) > r
d, _ = cKDTree(A["p"].astype(float)).query(p[k], distance_upper_bound=a.apart); i = np.flatnonzero(k)[~np.isfinite(d)]; rng = np.random.default_rng(8); s = B["s"][i].astype(float); more = np.maximum(np.round((s / a.fine) ** 2).astype(int), 1); j = np.repeat(i, more); first = np.r_[True, j[1:] != j[:-1]]
n = B["n"][j].astype(float); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6); t = np.cross(n, np.where(np.abs(n[:, 2:]) < .9, [[0, 0, 1.]], [[1., 0, 0]])); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6); u = np.cross(n, t); w = rng.uniform(-.5, .5, (len(j), 2)) * B["s"][j].astype(float)[:, None] * ~first[:, None]; q = B["p"][j] + t * w[:, :1] + u * w[:, 1:]
new = dict(p=q, k=B["k"][j], n=B["n"][j], c=B["c"][j], s=np.minimum(B["s"][j].astype(float), a.fine)); out = {f: np.concatenate([A[f], new[f].astype(A[f].dtype)]) for f in ("p", "k", "n", "c", "s")}
with np.load(a.a) as v:          # (what near_behind.py wrote goes along: which points are made up, where people stood)
    for f in v.files:
        if f not in out: x = v[f]; out[f] = np.concatenate([x, np.full(len(j), 255 if f == "v" else 1).astype(x.dtype)]) if f in ("v", "firm") else x
np.savez(a.out, **out); print(f"{len(A['p']):,} points of the patch, {len(i):,} places it has none: {len(j):,} from the other file -> {len(out['p']):,}: {a.out}; colours {np.percentile(A['k'], [5, 50, 95]).round(2)} and {np.percentile(new['k'], [5, 50, 95]).round(2) if len(j) else ''}")

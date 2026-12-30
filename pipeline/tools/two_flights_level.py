"""two_flights_level.py <fit.npz: B in A> <A's tone.npz> <B's tone.npz> [--least 4]   how much brighter scene A shows the same ground than scene B: what two_flights_splats.py --odds wants, printed as r,g,b

Each scene's near ground is trained at the level of its own live version (near_tone.py --like), and those were made from different photos: at Ña María one was a stop brighter than the other. Taken where both evened-out
photo sets show the same place (within 35 cm, seen in --least photos in each). LOOK at the lines by distance and by brightness: if they differ by more than .1, one shift isn't enough."""
import argparse, sys
import numpy as np
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("fit", "a", "b")]; ap.add_argument("--least", type=int, default=4); q = ap.parse_args(); f = np.load(q.fit); k, R, t = float(f["k"]), f["R"].astype(float), f["t"].astype(float); a, b = np.load(q.a), np.load(q.b)
assert bool(a["odds"]) and bool(b["odds"]), "made before near_tone.py counted in log-odds: make both again"; ua, ub = a["seen"] >= q.least, b["seen"] >= q.least; pa, la, lb = a["places"][ua].astype(float), a["light"][ua], b["light"][ub]; pb = b["places"][ub].astype(float) @ (k * R).T + t
d, i = cKDTree(pa).query(pb, distance_upper_bound=.35); ok = np.isfinite(d); D = la[i[ok]] - lb[ok]; p = pb[ok]; assert ok.sum() > 200, f"only {ok.sum()} places in common"; r = np.hypot(p[:, 0], p[:, 1]); m = np.median(D, 0); g = lb[ok].mean(1); cut = np.percentile(g, [0, 25, 50, 75, 100])
for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 60)): w = (r >= lo) & (r < hi); w.sum() > 50 and print(f"  {lo}-{hi} m from A's middle: {np.round(np.median(D[w], 0), 2).tolist()} ({w.sum():,})")
for lo, hi in zip(cut, cut[1:]): w = (g >= lo) & (g <= hi); print(f"  ground of brightness {lo:+.1f} to {hi:+.1f}: {np.round(np.median(D[w], 0), 2).tolist()}")
print(f"{ok.sum():,} places in common, half of them within {np.median(np.abs(D - m)):.2f} of this:"); print(",".join(f"{v:.3f}" for v in m))

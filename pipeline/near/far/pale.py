"""pale.py <scene> <file.splat> <points.npz>[,more.npz] <out.splat> --at=e,n,r[;e,n,r] [--also light.splat out_light.splat]   a white blob at a place you have found: its splats take the colour measured there
Behind a plant, or on the far side of what photos saw only from above, nothing in the training holds a splat's colour back, and some went pure white (Aguada Panucillo, 28 Dec 2026: half a metre of white on a green cushion plant 20 m away). Within r metres of the place, whatever is lighter than nine tenths of the measured points there gets the colour of the measured point nearest to it.
Only by hand: looked for in visitors' views by itself (lighter than all that was measured within 60 cm), it found sunlit pale stones near the middle, 27 places, and tinted them pink and blue."""
import argparse, os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools")); import numpy as np, visitor; from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "file", "points", "out")]; ap.add_argument("--at", required=True); ap.add_argument("--also", nargs=2); a = ap.parse_args(); Y = np.float32([.299, .587, .114]); P, K = [], []
for f in a.points.split(","):
    q = np.load(f); m = q["firm"] if "firm" in q.files else np.ones(len(q["p"]), bool); k = q["k"].astype(np.float32); P.append(q["p"][m]); K.append(k[m] * 255 if k.max() <= 1.01 else k[m])
P, K = np.concatenate(P), np.concatenate(K)
for f, out in [(a.file, a.out)] + ([tuple(a.also)] if a.also else []):
    X = visitor.load(a.scene, f); e = X["enu"]; b = X["b"].copy(); L = b[:, 24:27] @ Y
    for s in a.at.split(";"):
        x, y, r = map(float, s.split(",")); m = np.hypot(P[:, 0] - x, P[:, 1] - y) < r; hi = np.quantile(K[m] @ Y, .9); i = np.flatnonzero((np.hypot(e[:, 0] - x, e[:, 1] - y) < r) & (L > hi)); n = cKDTree(P[m]).query(e[i])[1]; b[i, 24:27] = np.round(K[m][n]).clip(0, 255); print(f"{os.path.basename(f)}: at {x}, {y}: {m.sum()} measured points, nine tenths darker than {hi:.0f}; {len(i)} splats lighter than that, {np.mean(L[i]):.0f} on average -> {np.mean(b[i, 24:27] @ Y):.0f}")
    b.tofile(out + ".new"); os.replace(out + ".new", out)

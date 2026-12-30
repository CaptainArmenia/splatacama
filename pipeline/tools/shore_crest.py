"""shore_crest.py <scene> <in.splat> <out.splat> [--high 4] [--least 20] [--dry]   the crest of a far hill that lies above every photo's edge (used by shore_rocks.py after the training)
A headland is often cut off by the upper edge of the only photos that show it. The few measured places just beyond that edge are in no photo's frame, so nothing teaches them: at Pirca Las Locitas they stayed a row of soft dark discs, two metres high along the skyline,
over rock that was sharp by then. Such discs are replaced by the trained splats right below them, turned about the photo's edge (as far above it as they were below, and as far behind it as they were in front: the slope goes on, and each keeps its size, colour and lie).
Only where something was measured, so the outline stays the measured one. **Made up:** the rock drawn there is the rock below it."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shore_lib import Shore
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "src", "out")]; ap.add_argument("--high", type=float, default=4, help="metres above the photo's edge at most: more is no crest"); ap.add_argument("--least", type=int, default=20); ap.add_argument("--near", type=float, default=40); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
E = Shore(a.scene); g = visitor.load(a.scene, a.src); P = g["enu"]; r = np.hypot(P[:, 0], P[:, 1]); on = np.flatnonzero((r > a.near) & (g["opacity"] > .1)); n = np.zeros(len(on), np.int16); h, w = cv2.imread(os.path.join(str(E.c["photos"]), E.names[E.have[0]])).shape[:2]
for i in E.have:          # how many photos have the place in their frame, lens and all
    fx, fy, ox, oy, k1, k2, p1, p2 = E.c["orig"][i]; q = (P[on] - E.C[i]) @ E.R[i].T; d = np.maximum(q[:, 2], .1); X, Y = q[:, 0] / d, q[:, 1] / d; r2 = X * X + Y * Y; b = 1 + k1 * r2 + k2 * r2 * r2; U, V = fx * (X * b + 2 * p1 * X * Y + p2 * (r2 + 2 * X * X)) + ox, fy * (Y * b + p1 * (r2 + 2 * Y * Y) + 2 * p2 * X * Y) + oy; n += (q[:, 2] > 1) & (r2 < 1.4) & (U > 10) & (V > 10) & (U < w - 10) & (V < h - 10)
no, yes = on[n == 0], on[n > 0]; out = [g["b"]]; gone = np.zeros(len(P), bool); done = 0
if len(no) >= a.least:
    e = cKDTree(P[no]).query_pairs(1.5, output_type="ndarray"); m, lab = connected_components(coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(len(no), len(no))), directed=False)
    for t in np.flatnonzero(np.bincount(lab) >= a.least):
        u = no[lab == t]; c = P[u].mean(0); R = np.hypot(c[0], c[1]); f, s = c[:2] / R, np.array([c[1], -c[0]]) / R; x, y = P[u, :2] @ s, P[u, :2] @ f; k = yes[(np.abs(P[yes, :2] @ s - x.mean()) < np.ptp(x) / 2 + 3) & (np.abs(P[yes, :2] @ f - y.mean()) < np.ptp(y) / 2 + 8)]
        if len(k) < 50: print(f"{len(u)} at {c.round(0).tolist()}: hardly anything trained below: left"); continue
        X, Y, Z = P[k, :2] @ s, P[k, :2] @ f, P[k, 2]; B = .5; lo = min(X.min(), x.min()) - 1; nb = int((max(X.max(), x.max()) - lo) / B) + 2; ze, ye = np.full(nb, np.nan), np.full(nb, np.nan); bk, bu = ((X - lo) / B).astype(int), ((x - lo) / B).astype(int)
        for j in range(nb):          # the photo's edge, from below: the highest trained ones of each half metre along the hill
            o = np.flatnonzero(np.abs(bk - j) <= 1)
            if len(o) > 5: q = o[Z[o] >= np.percentile(Z[o], 97)]; ze[j], ye[j] = Z[q].mean(), Y[q].mean()
        ok = ~np.isnan(ze); ze, ye = (np.interp(np.arange(nb), np.flatnonzero(ok), v[ok]) for v in (ze, ye)); smooth = lambda v: np.convolve(np.pad(v, 3, mode="edge"), np.ones(7) / 7, "valid"); ze, ye = smooth(ze), smooth(ye); up = float(np.percentile(P[u, 2] - ze[bu], 98))
        if up > a.high: print(f"{len(u)} at {c.round(0).tolist()}: {up:.1f} m above the photos' edge: no crest, left"); continue
        z2, y2 = 2 * ze[bk] - Z, 2 * ye[bk] - Y; tree = cKDTree(P[u]); new = P[k].copy(); new[:, :2] = X[:, None] * s + y2[:, None] * f; new[:, 2] = z2; dist = tree.query(new, distance_upper_bound=.45)[0]; use = np.isfinite(dist) & (Z > ze[bk] - up - .5) & (z2 > ze[bk] - .25)
        if use.sum() < 10: print(f"{len(u)} at {c.round(0).tolist()}: only {use.sum()} from below fit: left"); continue
        bare = cKDTree(new[use]).query(P[u], distance_upper_bound=.6)[0]; go = u[np.isfinite(bare)]; gone[go] = True; add = g["b"][k[use]].copy(); d_ = (new[use] - P[k[use]]); done += len(go)
        # the file's own coordinates: moved by the same step (visitor.load's turn and scale, backwards)
        cfg = g["cfg"]; h_ = np.radians(cfg["heading"]); Rv = np.array([[np.cos(h_), 0, np.sin(h_)], [0, 1, 0], [-np.sin(h_), 0, np.cos(h_)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]); xyz = add[:, :12].copy().view(np.float32).reshape(-1, 3) + (d_ @ Rv.T * (.8 / cfg["diameter"])).astype(np.float32); add[:, :12] = np.ascontiguousarray(xyz).view(np.uint8).reshape(-1, 12); out.append(add)
        print(f"a crest at {c.round(0).tolist()}, {np.ptp(x):.0f} m long, {up:.1f} m above the photos' edge: {len(go)} of {len(u)} soft discs replaced by {use.sum()} splats from right below")
if not done: print(f"no crest above the photos' edge ({len(no):,} splats beyond {a.near:.0f} m are in no photo's frame)")
out[0] = g["b"][~gone]
if not a.dry and (done or a.src != a.out): np.concatenate(out).tofile(a.out + ".new"); os.replace(a.out + ".new", a.out)

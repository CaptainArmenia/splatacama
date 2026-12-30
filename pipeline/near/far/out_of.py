"""out_of.py <scene> <in.splat> <out.splat> --in "e,n;e,n;..." [--below z] [--above z]    splats inside an outline (metres east, north) and under or over a height go: what was laid on painted ground that has since been put elsewhere (land_drop.py)
--not-in <file>: what that file has as well stays (what was brought back from the live version); --keep "B>R+30": what looks like that stays too (R, G, B, L the brightness, 0 to 255); --only "L>158": nothing but such splats go; --edges 5: a splat with a dark one (L<128) so many centimetres off stays, the sunlit upper side of a rail (all of Las Pircas' hut and gates, 29 Dec 2026). Several outlines: joined with /. LOOK afterwards."""
import argparse, os, sys
sys.path.insert(0, "tools"); import cv2, numpy as np, visitor
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--in", dest="within", required=True); ap.add_argument("--below", type=float, default=1e9); ap.add_argument("--above", type=float, default=-1e9); ap.add_argument("--not-in", nargs="+", default=[]); ap.add_argument("--keep"); ap.add_argument("--only"); ap.add_argument("--edges", type=float, default=0); a = ap.parse_args()
g = visitor.load(a.scene, a.src); e = g["enu"]; hit = np.zeros(len(e), bool)
for o in a.within.strip().split("/"):
    W = np.array([[float(v) for v in q.split(",")] for q in o.strip().split(";")], np.float32); k = np.flatnonzero((e[:, :2] >= W.min(0)).all(1) & (e[:, :2] <= W.max(0)).all(1) & (e[:, 2] < a.below) & (e[:, 2] > a.above)); hit[k[[cv2.pointPolygonTest(W.reshape(-1, 1, 2), (float(x), float(y)), False) >= 0 for x, y in e[k, :2]]] if len(k) else k] = True
k = np.flatnonzero(hit); c = g["rgb"]; D = dict(R=c[k, 0], G=c[k, 1], B=c[k, 2], L=c[k] @ np.array([.3, .59, .11]))
rule = lambda t: eval(t, {"__builtins__": {}, "abs": np.abs}, D); stay = np.zeros(len(k), bool)
if a.not_in: key = lambda b: np.ascontiguousarray(b[:, :24]).view("V24").ravel(); stay |= np.isin(key(g["b"][k]), np.concatenate([key(np.fromfile(f, np.uint8).reshape(-1, 32)) for f in a.not_in]))
if a.keep: stay |= rule(a.keep)
if a.only: stay |= ~rule(a.only)
if a.edges:
    from scipy.spatial import cKDTree
    lo, hi = e[k].min(0) - .2, e[k].max(0) + .2; q = np.flatnonzero(((e > lo) & (e < hi)).all(1) & (c @ np.array([.3, .59, .11]) < 128) & (g["opacity"] > .4)); stay |= cKDTree(e[q]).query(e[k], distance_upper_bound=a.edges / 100)[0] < a.edges / 100 if len(q) else False
k = k[~stay]; keep = np.ones(len(e), bool); keep[k] = False; b = g["b"][keep]; b.tofile(a.out + ".new"); os.replace(a.out + ".new", a.out); print(f"{len(k)} splats taken out ({stay.sum()} stay there), {len(b):,} left -> {a.out}")

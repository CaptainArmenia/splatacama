"""out_of.py <scene> <in.splat> <out.splat> --in "e,n;e,n;..." [--below z] [--above z]    splats inside an outline (metres east, north) and under or over a height go: what was laid on painted ground that has since been put elsewhere (land_drop.py)"""
import argparse, sys
sys.path.insert(0, "tools"); import cv2, numpy as np, visitor
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--in", dest="within", required=True); ap.add_argument("--below", type=float, default=1e9); ap.add_argument("--above", type=float, default=-1e9); a = ap.parse_args()
g = visitor.load(a.scene, a.src); e = g["enu"]; W = np.array([[float(v) for v in q.split(",")] for q in a.within.strip().split(";")], np.float32); k = np.flatnonzero((e[:, :2] >= W.min(0)).all(1) & (e[:, :2] <= W.max(0)).all(1) & (e[:, 2] < a.below) & (e[:, 2] > a.above)); k = k[[cv2.pointPolygonTest(W.reshape(-1, 1, 2), (float(x), float(y)), False) >= 0 for x, y in e[k, :2]]] if len(k) else k
keep = np.ones(len(e), bool); keep[k] = False; b = g["b"][keep]; b.tofile(a.out); print(f"{len(k)} splats taken out, {len(b):,} left -> {a.out}")

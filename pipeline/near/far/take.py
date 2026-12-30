"""take.py <scene> <from.splat> <into.splat> <out.splat> --in "e,n;e,n;..." [--above z] [--below z]     everything inside an outline (metres east, north) and between two heights out of one file into another, whose own splats there go
For thin things that are right in the live version and torn in the new one: a gate of poles, a sign, a fence. (shore_spare.py brings back only what is solid: a gate isn't, and was left out. Las Pircas, 29 Dec 2026.) Several outlines: joined with /."""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools")); import cv2, numpy as np, visitor
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "source", "into", "out")]; ap.add_argument("--in", dest="within", required=True); ap.add_argument("--above", type=float, default=-1e9); ap.add_argument("--below", type=float, default=1e9); a = ap.parse_args()


def inside(f):
    g = visitor.load(a.scene, f); e = g["enu"]; hit = np.zeros(len(e), bool)
    for o in a.within.strip().split("/"):
        W = np.array([[float(v) for v in q.split(",")] for q in o.strip().split(";")], np.float32); k = np.flatnonzero((e[:, :2] >= W.min(0)).all(1) & (e[:, :2] <= W.max(0)).all(1) & (e[:, 2] < a.below) & (e[:, 2] > a.above)); hit[k[[cv2.pointPolygonTest(W.reshape(-1, 1, 2), (float(x), float(y)), False) >= 0 for x, y in e[k, :2]]] if len(k) else k] = True
    return np.array(g["b"]), hit


s, ks = inside(a.source); d, kd = inside(a.into); b = np.concatenate([d[~kd], s[ks]]); b.tofile(a.out + ".new"); os.replace(a.out + ".new", a.out); print(f"{kd.sum():,} splats out, {ks.sum():,} in from {os.path.basename(a.source)} -> {len(b):,}: {a.out}")

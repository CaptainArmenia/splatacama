"""near_ghost.py <scene> <tiles dir> <seeds.npz> [--wide .75]                       where the people in the photos stand (one line per place)
near_ghost.py <scene> <tiles dir> <seeds.npz> --clear in.splat out.splat [--clear ...] [--skip n,n] [--also e,n ...]       the same, and takes away what stands there
Someone who stays on one spot through several photos gets measured like a thing, and near_people.py misses views that cut them in two, so a pale figure remains. Each found person's feet are put on the measured
ground; places within a metre are one. What goes: splats within --wide of the place, from a hand above its ground to 2.2 m. Look at each place first (near/crop_at.py): is there a plant or a stone too?"""
import argparse, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, visitor
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "tiles", "seeds")]; ap.add_argument("--wide", type=float, default=.75); ap.add_argument("--clear", nargs=2, action="append", default=[]); ap.add_argument("--skip", default=""); ap.add_argument("--also", action="append", default=[]); ap.add_argument("--what", default="person"); a = ap.parse_args(); D = a.tiles; ctr = np.load(f"{D}/views.npz")["ctr"].astype(float); p = np.load(a.seeds)["p"].astype(float)
K = {l.split()[0]: [float(v) for v in l.split()[4:]] for l in open(f"{D}/txt/cameras.txt") if l[0] != "#"}; I = {l.split()[9]: l.split() for l in open(f"{D}/txt/images.txt") if re.search(r"\.JPG$", l.strip(), re.I)}; F = []
for l in filter(str.strip, open(f"{D}/people.txt")):
    n = l.split()[0]; q = I.get(n)
    if q is None: continue
    w, x, y, z = (float(v) for v in q[1:5]); R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]); t = np.array([float(v) for v in q[5:8]]); k = K[q[8]]; fx, fy, cx, cy = k if len(k) == 4 else (k[0], k[0], k[1], k[2]); c = (p + ctr) @ R.T + t; u, v = c[:, 0] / np.maximum(c[:, 2], .01) * fx + cx, c[:, 1] / np.maximum(c[:, 2], .01) * fy + cy
    for kind, sc, box in re.findall(r"(\w+) ([\d.]+) \[([^\]]+)\]", l):
        if kind != a.what: continue
        b = [int(s) for s in box.split(",")]; cut = b[3] > 2 * cy - 4; m = (c[:, 2] > .5) & (np.abs(u - (b[0] + b[2]) / 2) < max(6, (b[2] - b[0]) * .35)) & (np.abs(v - b[3]) < max(5, (b[3] - b[1]) * .06))
        if m.sum() < 3: print(f"   {n} {kind} {sc} {b}: no measured ground at the feet"); continue
        z_ = c[m, 2]; near_ = np.percentile(z_, 30); g = p[m][z_ < near_ * 1.05 + .2]; F.append((n, float(sc), *np.median(g, 0), near_, (b[3] - b[1]) / fy * near_, cut))
P = np.array([f[2:5] for f in F]).reshape(-1, 3); G = []; left = np.ones(len(P), bool)
while left.any(): i = np.flatnonzero(left)[0]; m = left & (np.hypot(*(P[:, :2] - P[i, :2]).T) < 1); G.append(np.flatnonzero(m)); left &= ~m
low = cKDTree(p[:, :2]); S = []
for j, m in enumerate(G):
    e = np.median(P[m], 0); h = p[low.query_ball_point(e[:2], 1.0), 2]; z0 = np.percentile(h, 25) if len(h) else e[2]; S.append((*e[:2], z0)); print(f"{j}: {e[0]:.1f} E, {e[1]:.1f} N, ground {z0:.2f}; {np.hypot(*e[:2]):.0f} m out; {len(m)} views ({', '.join(F[i][0][4:-4] for i in m[:6])}), tall as seen {np.median([F[i][6] for i in m]):.1f} m; measured points standing there: {(h > z0 + .25).sum()}")
skip = {int(v) for v in a.skip.split(",") if v}; go_ = [s for j, s in enumerate(S) if j not in skip]
for q in a.also: e = np.array([float(v) for v in q.split(",")]); h = p[low.query_ball_point(e[:2], 1.0), 2]; go_.append((*e[:2], np.percentile(h, 25) if len(h) else e[2]))
for src, out in a.clear:
    g = visitor.load(a.scene, src); e = g["enu"]; raw = np.fromfile(src, "u1").reshape(-1, 32); go = np.zeros(len(e), bool)
    for s in go_: m = (np.hypot(e[:, 0] - s[0], e[:, 1] - s[1]) < a.wide) & (e[:, 2] > s[2] + .12) & (e[:, 2] < s[2] + 2.2); go |= m; print(f"   at {s[0]:.1f} E, {s[1]:.1f} N: {m.sum()} splats")
    raw[~go].tofile(out); print(f"{src}: {go.sum()} out -> {out}")

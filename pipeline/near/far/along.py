"""along.py <scene> <splat> <first new index> "<e,n,u>e,n,u>" <x,y> ...   the splats a view's pixel looks through (shares of width and height, 16:9, 50 degrees high): where, how large, how opaque, old or new, and how far the nearest measured shore point (POINTS=f.npz) is"""
import os, sys; sys.path.insert(0, 'tools'); import numpy as np, visitor; from scipy.spatial import cKDTree
s, f, n0, view, *P = sys.argv[1:]; n0 = int(n0); g = visitor.load(s, f); a, b = (np.array([float(v) for v in q.split(",")]) for q in view.split(">")); w = b - a; w /= np.linalg.norm(w); r = np.cross(w, [0, 0, 1.]); r /= np.linalg.norm(r); u = np.cross(r, w); T = np.tan(np.radians(25)); v = g["enu"] - a; z = v @ w; x = .5 + v @ r / np.maximum(z, 1e-3) / T / 16 * 9 / 2; y = .5 - v @ u / np.maximum(z, 1e-3) / T / 2
tr = None
if os.environ.get("POINTS"): q = np.load(os.environ["POINTS"]); pts = q["p"].astype(float); firm = q["firm"] if "firm" in q.files else None; tr = cKDTree(pts)
sg = np.sort(g["sig"], 1)
for q in P:
    px, py = map(float, q.split(",")[:2]); ra = float(q.split(",")[2]) if q.count(",") > 1 else .006; m = np.flatnonzero((z > .5) & (np.abs(x - px) < ra) & (np.abs(y - py) < ra * 16 / 9)); o = m[np.argsort(z[m])]
    print(f"{q}: {len(m)} splats, new {(m >= n0).sum()}, farthest {z[m].max() if len(m) else 0:.0f} m")
    for k in o[:14]: d, i = (tr.query(g["enu"][k]) if tr else (0, 0)); print(f"   {z[k]:6.1f} m  e {g['enu'][k,0]:6.1f} n {g['enu'][k,1]:6.1f} u {g['enu'][k,2]:5.1f}  {'new' if k >= n0 else 'old'}  size {sg[k,2]*100:.1f} x {sg[k,1]*100:.1f} cm  opacity {g['opacity'][k]:.2f}  nearest point {d:.2f} m" + (f" firm {bool(firm[i])}" if tr is not None and firm is not None else ""))

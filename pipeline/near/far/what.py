"""what.py <scene> <land version> "<e,n,u>e,n,u>" <x,y> ...   what the painted ground is where a view's pixel (shares of width and height, 16:9, 50 degrees high) meets it: place, height over the sea, slope, water or not, and the splats before it (SPLAT=<file>)"""
import os, sys; sys.path.insert(0, 'tools'); import numpy as np, visitor
from shore_lib import Shore, Land
s, ver, view, *P = sys.argv[1:]; E = Shore(s); L = Land(f"{visitor.WORK}/env2/app", f"{visitor.site(s)}_land_{ver}"); a, b = (np.array([float(v) for v in q.split(",")]) for q in view.split(">")); f = b - a; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r); u = np.cross(r, f); T = np.tan(np.radians(25))
def at(e, n):          # the mesh's height, and its cell
    R = np.hypot(e, n); c = (np.arctan2(e, n) / 2 / np.pi % 1) * L.cols; c0 = int(c) % L.cols; w = c - int(c); z = 0
    for q, g in ((c0, 1 - w), ((c0 + 1) % L.cols, w)): z += g * np.interp(R, L.R[:, q], L.Z[:, q])
    return z, int(np.searchsorted(L.R[:, c0], R)), c0
sp = visitor.load(s, os.environ["SPLAT"]) if os.environ.get("SPLAT") else None
for q in P:
    x, y = map(float, q.split(",")); d = f + (2 * x - 1) * T * 16 / 9 * r + (1 - 2 * y) * T * u; d /= np.linalg.norm(d); t = 1.
    while t < 900:
        p = a + d * t; z, k, c = at(p[0], p[1])
        if p[2] < z: break
        t *= 1.0015; t += .01
    if t >= 900: print(q, "sky"); continue
    p = a + d * t; ov = lambda e, n, z: z - E.sea - np.array([e, n]) @ E.lean
    print(f"{q}: {t:.1f} m away at e {p[0]:.1f} n {p[1]:.1f} u {p[2]:.2f} (r {np.hypot(*p[:2]):.1f}), {ov(*p):.2f} m over the sea; column {c}")
    for kk in range(max(k - 4, 0), min(k + 4, L.rows)):
        print("    " + "  ".join(f"{L.R[kk, (c + dc) % L.cols]:6.1f} m {ov(L.R[kk, (c + dc) % L.cols] * np.sin((c + dc) / L.cols * 2 * np.pi), L.R[kk, (c + dc) % L.cols] * np.cos((c + dc) / L.cols * 2 * np.pi), L.Z[kk, (c + dc) % L.cols]):6.2f}{'~' if L.wet[kk, (c + dc) % L.cols] else ' '}" for dc in (-2, -1, 0, 1, 2, 3)))
    if sp is not None:
        v = sp["enu"] - a; tt = v @ d; off = np.linalg.norm(v - tt[:, None] * d, axis=1); m = (off < .004 * tt + .05) & (tt > .5) & (tt < t + 3); o = np.argsort(tt[m])[:400]; print(f"    splats along it: {m.sum()}; first at", np.round(tt[m][o][:6], 1), "opacity", np.round(sp["opacity"][m][o][:6], 2))

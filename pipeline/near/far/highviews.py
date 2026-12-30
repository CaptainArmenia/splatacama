"""highviews.py <scene> <file.splat> <land version> [n=6] [least height above the middle=8]   views the app's camera can really take from as high up as the horizon still shows, spread all round.
For judging what only shows from high up (the far painted ground, the satellite's, the dressing): the lines it prints go straight into landview.py, cpu.py, lookp.sh or a both.sh AT= file (they begin with a space, for the
minus sign). From higher or looking farther out no visitor ever sees the scene. 5 s, 3 GB."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools")); import numpy as np, visitor, near_keep, near_middle
s, f, v = sys.argv[1:4]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 6; least = float(sys.argv[5]) if len(sys.argv) > 5 else 8
g = visitor.load(s, f); L = visitor.limits(s); print({k: (round(x, 2) if isinstance(x, float) else x) for k, x in L.items()} if isinstance(L, dict) else L, file=sys.stderr); land = near_middle.painted(f"{visitor.WORK}/env2/app", f"{visitor.site(s)}_land_{v}")
V = near_keep.stands(g, 6000, L, seed=5, land=land); o = []
for e, t in V:
    d = np.asarray(t) - e; p = np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1]))); b = np.degrees(np.arctan2(d[0], d[1])) % 360
    if e[2] >= least and p > -22: o.append((b, e[2], p, e, t))
print(len(V), "views,", len(o), "of them high with the horizon in the picture; highest", round(max([q[1] for q in o], default=0), 1), "m", file=sys.stderr)
for k in range(n):
    c = [q for q in o if (q[0] - k * 360 / n + 180 / n) % 360 < 360 / n]
    if c: b, h, p, e, t = max(c, key=lambda q: q[1]); print(" " + ",".join(f"{x:.2f}" for x in e) + ">" + ",".join(f"{x:.2f}" for x in t))

"""lone_swap.py <file.splat> <old lone.splat>[,<another>…] <new lone.splat | -> <out.splat> [--most 2440000] [--whole shore/<scene>/_s.splat]   the small rocks of shore_lone.py in a finished file exchanged for others: the old ones are known by their places (refitting leaves those as they are).
In a thinned file many were merged into others, somewhere between: with --whole (the file it was thinned from) those go too that lie within 12 cm of an old one and are in no other place of the whole"""
import os, sys; import numpy as np
A = sys.argv[1:]; opt = {}
for k in ("--most", "--whole"):
    if k in A: i = A.index(k); opt[k] = A[i + 1]; del A[i:i + 2]
f, old, new, out = A; rd = lambda p: np.fromfile(p, np.uint8).reshape(-1, 32); key = lambda b: b[:, :12].copy().view("V12").ravel(); at = lambda b: b[:, :12].copy().view("<f4").reshape(-1, 3)
b = rd(f); gone = np.zeros(len(b), bool); O = [rd(p) for p in old.split(",")]
for p, o in zip(old.split(","), O): m = np.isin(key(b), key(o)); print(f"{p}: {len(o):,} splats, {m.sum():,} of them in {os.path.basename(f)}"); gone |= m
if "--whole" in opt:
    from scipy.spatial import cKDTree
    w = rd(opt["--whole"]); lost = ~np.isin(key(b), key(w)) & ~gone; o = np.concatenate(O); q = at(b)[lost]; d = cKDTree(at(o)).query(q, distance_upper_bound=.05)[0]; unit = float(os.environ.get("UNIT", 0)) or None
    import json; name = opt["--whole"].split("shore/")[1].split("/")[0]; k = .8 / json.load(open("scenes.json"))[name]["diameter"]; near = d < .12 * k; m = np.zeros(len(b), bool); m[np.flatnonzero(lost)[near]] = True; print(f"  and {m.sum():,} that such were merged into"); gone |= m
n = rd(new) if new != "-" else b[:0]; r = np.concatenate([b[~gone], n]); most = int(opt.get("--most", 0))
if most and len(r) > most:          # room: of the others every place's smallest go, the same share of each (least.py)
    import json; sys.path.insert(0, 'tools'); from least import least; k_ = .8 / json.load(open('scenes.json'))[old.split('shore/')[1].split('/')[0]]['diameter']; k = len(r) - most; s = np.sort(r[:, 12:24].copy().view("<f4").reshape(-1, 3), 1); r = r[~least(at(r) / k_, s[:, 1] * s[:, 2] * r[:, 27], k, np.arange(len(r)) >= len(r) - len(n))]; print(f"{k:,} of the smallest others out, to stay at {most:,}")
t = out + ".new"; r.tofile(t); os.replace(t, out); print(f"{len(b):,} - {gone.sum():,} + {len(n):,} -> {len(r):,}: {out}")

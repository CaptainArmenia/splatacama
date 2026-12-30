"""follow.py <scene> " e,n[,r]" ...   how many of the shore step's points are left round a place after each of its stages (w measured, s picked, p pressed, g gaps closed, f full, l light), and the trained splats (x, xl), the scene's files if named with --files"""
import argparse, os, sys; sys.path.insert(0, 'tools'); import numpy as np, visitor
from shore_lib import Shore
ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('at', nargs='+'); ap.add_argument('--files', nargs='*', default=[]); a = ap.parse_args(); E = Shore(a.scene); D = f'shore/{a.scene}'; G = {n: np.load(f'{D}/{n}.npz') for n in 'wspgfl' if os.path.exists(f'{D}/{n}.npz')}; X = {n: visitor.load(a.scene, n if '/' in n else f'{D}/{n}.splat') for n in ['x', 'xl', *a.files] if os.path.exists(n if '/' in n else f'{D}/{n}.splat')}
for q in a.at:
    v = [float(x) for x in q.split(',')]; r = v[2] if len(v) > 2 else 3; o = []
    for n, z in G.items(): p = z['p']; m = np.hypot(p[:, 0] - v[0], p[:, 1] - v[1]) < r; o.append(f"{n} {m.sum()}" + (f" (firm {int(z['firm'][m].sum())}, over the sea {np.percentile(E.over(p[m].astype(float)), [2, 50, 98]).round(2).tolist()})" if m.any() and 'firm' in z.files else ''))
    for n, g in X.items(): p = g['enu']; m = (np.hypot(p[:, 0] - v[0], p[:, 1] - v[1]) < r) & (g['opacity'] > .3); o.append(f"{os.path.basename(n)} {m.sum()}")
    print(q, '|', ' | '.join(o))

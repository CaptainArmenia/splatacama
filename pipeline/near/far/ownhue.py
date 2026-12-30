"""ownhue.py <scene> <e,n,r[;e,n,r]> [--over .15] [--dry] <file.splat> ...   a rock that one photo caught at its edge: its made-up parts (f.npz, not `firm`) took the colour of the pale road behind it (shore_close.py takes the nearest measured colour, whatever that lies on). Those splats get the colour of the rock's own measured ones, the nearest eight mixed at random.
Pirca del chango Amaro, a black boulder by the road 37 m to the west with a white side"""
import argparse, os, sys; sys.path.insert(0, 'tools'); import numpy as np, visitor
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('at'); ap.add_argument('files', nargs='+'); ap.add_argument('--over', type=float, default=.15); ap.add_argument('--dry', action='store_true'); a = ap.parse_args()
q = np.load(f'shore/{a.scene}/f.npz'); p, k, firm = q['p'].astype(float), q['k'].astype(float), q['firm']; rng = np.random.default_rng(5)
for f in a.files:
    b = np.fromfile(f, np.uint8).reshape(-1, 32).copy(); e = visitor.load(a.scene, f)['enu']; n = 0
    for c in a.at.split(';'):
        x, y, r = map(float, c.split(',')); m = np.hypot(p[:, 0] - x, p[:, 1] - y) < r; own = m & firm; L = k[own].mean(1); mid = np.median(k[own], 0); far = np.percentile(np.abs(k[own] - mid).max(1), 80); T, A = cKDTree(p[own]), cKDTree(p[m]); s = np.flatnonzero(np.hypot(e[:, 0] - x, e[:, 1] - y) < r); d, j = A.query(e[s]); made = (d < .5) & ~firm[m][j]; col = b[s, 24:27].astype(float); pale = (col.mean(1) > np.percentile(L, 75) + 12) & (np.abs(col - mid).max(1) > .8 * far); t = s[made & pale]
        if len(t): _, g = T.query(e[t], k=8); w = g[np.arange(len(t)), rng.integers(0, 8, len(t))]; o = k[own][w]; o = np.where((o.mean(1) > np.percentile(L, 75) + 12)[:, None], mid, o); b[t, 24:27] = (o * rng.uniform(.88, 1.1, (len(t), 1))).round().clip(0, 255); n += len(t)
        print(f'{os.path.basename(f)} {x},{y}: {own.sum()} of {m.sum()} points measured, their middle {mid.round()}; {len(s)} splats, {made.sum()} made up, {len(t)} of these too pale')
    if not a.dry and n: b.tofile(f + '.new'); os.replace(f + '.new', f)

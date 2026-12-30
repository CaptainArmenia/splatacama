"""lonefoam.py <scene> [--over 22] [--within .12] [--dry] <file.splat> ...   surf that lies on the small rocks in the sea. Where the near ground's own model had only surf, its white discs stay where they were when shore_lone.py puts a rock there, and cross it as white stripes.
Out go those within --within metres of a rock's surface (or inside it) that are lighter than the rock beside them by more than --over. The rocks are those of shore/<scene>/lone.splat and lone_light.splat, known by their places.
Pirca del Rubio Mugre, the rock 20 m off the beach (-14,25)"""
import argparse, os, sys; sys.path.insert(0, 'tools'); import numpy as np, visitor
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('files', nargs='+'); ap.add_argument('--over', type=float, default=22); ap.add_argument('--within', type=float, default=.12); ap.add_argument('--dry', action='store_true'); a = ap.parse_args(); D = f'shore/{a.scene}'
G = [visitor.load(a.scene, f'{D}/{f}.splat') for f in ('lone', 'lone_light') if os.path.exists(f'{D}/{f}.splat')]; P = np.concatenate([g['enu'] for g in G]).astype(float); C = np.concatenate([g['rgb'] for g in G]).astype(float).mean(1); T = cKDTree(P); lo, hi = P.min(0) - .5, P.max(0) + .5
for f in a.files:
    b = np.fromfile(f, np.uint8).reshape(-1, 32); g = visitor.load(a.scene, f); e = g['enu'].astype(float); j = np.flatnonzero((e > lo).all(1) & (e < hi).all(1)); d, k = T.query(e[j], k=8, distance_upper_bound=a.within + .25); ok = np.isfinite(d); mine = d[:, 0] < .004
    near = ok[:, 0] & ~mine & (ok.sum(1) >= 5); c = np.where(ok, C[np.minimum(k, len(C) - 1)], np.nan); own = np.full(len(j), 1e9); own[near] = np.nanmedian(c[near], 1); r = np.sort(g['sig'][j], 1)[:, 1] * .7          # (a wide disc reaches the rock from farther off)
    q = np.where(ok, 0., np.nan); top = np.full(len(j), -1e9); z = np.where(ok, P[np.minimum(k, len(P) - 1), 2], np.nan); top[near] = np.nanmedian(z[near], 1)
    out = near & (d[:, 0] < a.within + np.minimum(r, .1)) & (g['rgb'][j].astype(float).mean(1) > own + a.over) & (e[j, 2] > top - .5); at = e[j[out]]
    say = ''
    if out.any(): u, n = np.unique(np.round(at[:, :2] / 3) * 3, axis=0, return_counts=True); o = np.argsort(-n)[:12]; say = '; '.join(f'{u[i][0]:.0f},{u[i][1]:.0f} {n[i]:,}' for i in o)
    print(f'{os.path.basename(f)}: {int(mine.sum()):,} splats of small rocks, {int((near & (d[:, 0] < a.within)).sum()):,} others on them, {int(out.sum()):,} of these light: out. {say}')
    if not a.dry and out.any(): m = np.ones(len(b), bool); m[j[out]] = False; b[m].tofile(f + '.new'); os.replace(f + '.new', f)

"""lone_mix.py <scene> <out.splat> [--near 45] [--leave=e,n,r[;…]]   the small rocks of shore_lone.py for a computer's file: in full near the middle, the phone's coarser cubes beyond --near metres (24 m past the visitors' circle, if not given: farther off a cube of 6 cm is one pixel). They go into a finished file with lone_swap.py: thinning leaves them full of little holes (Pirca 1 of Caleta Ardiles: 13 of 18 rocks, 74 to 88 % closed; near/far/lonefull.py measures it)"""
import argparse, sys; sys.path.insert(0, 'tools'); import numpy as np, visitor
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('out'); ap.add_argument('--near', type=float, default=0); ap.add_argument('--leave', default=''); a = ap.parse_args(); D = f'shore/{a.scene}'; T = []; a.near = a.near or visitor.limits(a.scene)['around'] + 24
for f in ('lone', 'lone_light'):
    b = np.fromfile(f'{D}/{f}.splat', np.uint8).reshape(-1, 32); e = visitor.load(a.scene, f'{D}/{f}.splat')['enu'].astype(float); p = cKDTree(e).query_pairs(.45, output_type='ndarray'); n, lab = connected_components(coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(len(e),) * 2), directed=False); T.append((b, e, lab, n))
(b, e, lab, n), (bl, el, ll, nl) = T; mid = np.array([e[lab == k].mean(0) for k in range(n)]); ml = np.array([el[ll == k].mean(0) for k in range(nl)]); out = []; say = []; used = np.zeros(nl, bool); t = cKDTree(ml[:, :2])
for k in range(n):
    r = np.hypot(*mid[k][:2])
    if any(np.hypot(*(mid[k][:2] - np.array([float(x) for x in v.split(',')[:2]]))) < float(v.split(',')[2]) for v in a.leave.split(';') if v): continue
    j = [i for i in t.query_ball_point(mid[k][:2], 1.2) if not used[i]]
    if r < a.near or not j: out.append(b[lab == k]); say.append(f'{mid[k][0]:.0f},{mid[k][1]:.0f} full {len(out[-1]):,}'); used[j] = True
    else: used[j] = True; out.append(bl[np.isin(ll, j)]); say.append(f'{mid[k][0]:.0f},{mid[k][1]:.0f} coarse {len(out[-1]):,} of {(lab == k).sum():,}')
o = np.concatenate(out); o.tofile(a.out); print(f'{a.scene}: {len(o):,} splats of {len(b):,} (phone {len(bl):,}): ' + '; '.join(say))

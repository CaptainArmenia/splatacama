"""lonefull.py <scene> <land version> <thinned.splat>[,<another>…] [--least .9]   do the small rocks in the sea (shore/<scene>/lone.splat) still cover what's behind them after the thinning? Each rock drawn alone from where visitors stand (4, 14 and 30 m up, three bearings): how much of its whole shape is closed, whole and thinned. Prints the ones with holes"""
import argparse, sys; sys.path.insert(0, 'tools'); import numpy as np, visitor, near_middle
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('land'); ap.add_argument('files'); ap.add_argument('--least', type=float, default=.9); ap.add_argument('--lone', default=''); a = ap.parse_args()
L = visitor.load(a.scene, a.lone or f'shore/{a.scene}/lone.splat'); e = L['enu'].astype(float); p = cKDTree(e).query_pairs(.4, output_type='ndarray'); n, lab = connected_components(coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(len(e),) * 2), directed=False); size = np.bincount(lab); G = near_middle.painted('env2/app', f'{visitor.site(a.scene)}_land_{a.land}'); R0 = visitor.limits(a.scene)['around']
F = {f: visitor.load(a.scene, f) for f in a.files.split(',')}; W = 220; out = []


def cover(Z, m, eye, at, wide):
    R, t, *_ = visitor.camera(eye, at, W, W); f = W / 2 / (wide * .75) * np.linalg.norm(eye - at); q = lambda k: np.ascontiguousarray(Z[k][m].astype(float)); return 1 - np.asarray(visitor.draw(q('enu'), q('cov6'), q('opacity'), q('rgb'), np.ones(m.sum(), bool), np.ascontiguousarray(R), np.ascontiguousarray(t), f, W / 2., W / 2., W, W, .3, 0.)[1])


for l in np.argsort(-size):
    if size[l] < 60: break
    m = lab == l; c = e[m].mean(0); w = max(np.ptp(e[m, :2], 0).max(), .6); r = np.hypot(*c[:2]); az = np.arctan2(c[0], c[1]); T = cKDTree(e[m]); v = {k: [] for k in F}; n_ = {}
    near = {k: np.flatnonzero(np.hypot(Z['enu'][:, 0] - c[0], Z['enu'][:, 1] - c[1]) < w) for k, Z in F.items()}; near = {k: np.isin(np.arange(len(F[k]['enu'])), i[T.query(F[k]['enu'][i])[0] < .12 + .02 * w]) for k, i in near.items()}
    for db in (-.35, 0, .35):
        for up in (4, 14, 30):
            q = np.array([np.sin(az + db), np.cos(az + db)]) * min(R0 * .95, r - 4); eye = np.array([*q, G(q[:1], q[1:])[0] + up]); A = cover(L, m, eye, c, w); s = A > .5
            for k, Z in F.items(): v[k].append(cover(Z, near[k], eye, c, w)[s].mean() if near[k].any() else 0.)
    out.append((c, w, size[l], {k: (min(v[k]), float(np.mean(v[k])), int(near[k].sum())) for k in F}))
for k in F: b = [o for o in out if o[3][k][0] < a.least]; print(f"{k}: {len(out)} rocks, {sum(o[3][k][2] for o in out):,} splats ({sum(o[2] for o in out):,} whole); with holes: {len(b)}: " + '; '.join(f"{o[0][0]:.0f},{o[0][1]:.0f} {o[1]:.1f} m, {o[3][k][0]:.0%} closed at worst, {o[3][k][2]} of {o[2]}" for o in b[:14]))

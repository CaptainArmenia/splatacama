"""tight.py <scene> <land version> <zone.npz> <open.npz> <file.splat>[,<file.splat>...] [--mid e,n,u] [--views 32]
Step 8. How much of the rebuilt surface visitors still see through, per file: put the live one first. El Aguilucho's hill: 43 % before, .5 % after (computers), .8 % (phones); the border round it 6 % before, 1.6 % after. 25 s a file. Names the worst cubic metres: draw them (lookp.sh) before calling it done."""
import argparse, sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from of_lib import *
from scipy.spatial import cKDTree
a = argparse.ArgumentParser(); [a.add_argument(k) for k in ('scene', 'land', 'zone', 'open', 'files')]; a.add_argument('--mid'); a.add_argument('--views', type=int, default=32); a = a.parse_args()
o = np.load(a.open); P, N = o['p'].astype(float), o['n'].astype(float); core = np.load(a.zone)['core'].astype(float); d = cKDTree(core).query(P, distance_upper_bound=.45, workers=8)[0]; k = np.isfinite(d); P, N, zone = P[k], N[k], d[k] < .15; mid = [float(v) for v in a.mid.split(',')] if a.mid else core.mean(0); F = a.files.split(','); V = places(a.scene, F[0], a.land, a.views, 23, mid)
for f in F:
    seen, bad, thru = looked_through(a.scene, f, P, N, V); k = seen >= 2; pc = lambda x, m: 100 * x[m & k].sum() / max(seen[m & k].sum(), 1); hot = k & (bad / np.maximum(seen, 1) > .4); q, c = np.unique(np.floor(P[hot]).astype(int), axis=0, return_counts=True); j = np.argsort(-c)[:6]
    print(f"{os.path.basename(f)}: zone {pc(bad, zone):.1f} % open ({pc(thru, zone):.1f} % light through), border {pc(bad, ~zone):.1f} %; {len(V)} places. Worst:", ' '.join(f'{tuple((q[i] + .5).tolist())}:{c[i]}' for i in j), flush=True)

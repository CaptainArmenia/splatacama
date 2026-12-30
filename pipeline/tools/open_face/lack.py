"""lack.py <scene> <file.splat> <out.jpg> <points.npz>... [--zone z.npz] [--share .5]
Step 1. Where a measured surface has no fine splats: a live model can be closed there and still be a dark smear. Counts the fine splats (middle width under 7 cm, opacity over .4) within 25 cm of every fourth point. Map from above (yellow: 16 and more; violet: none); <out>.npz keeps the counts (p, cnt)."""
import argparse, sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from of_lib import *
from scipy.spatial import cKDTree
a = argparse.ArgumentParser(); [a.add_argument(k) for k in ('scene', 'splats', 'out')]; a.add_argument('points', nargs='+'); a.add_argument('--zone'); a = a.parse_args()
P = np.concatenate([np.load(f)['p'][::4] for f in a.points]).astype(float); g = visitor.load(a.scene, a.splats); e = g['enu']; lo, hi = P.min(0) - 1, P.max(0) + 1; m = ((e > lo) & (e < hi)).all(1); fine = m & (np.sort(g['sig'], 1)[:, 1] < .07) & (g['opacity'] > .4)
cnt = cKDTree(e[fine]).query_ball_point(P, .25, workers=8, return_length=True); core = np.load(a.zone)['core'].astype(float) if a.zone else None; print(f'{len(P):,} points asked, {fine.sum():,} fine splats; within 25 cm of a point (10, 25, 50, 75 %):', np.percentile(cnt, [10, 25, 50, 75]), f'; fewer than 6 at {(cnt < 6).mean():.0%}')
if a.zone: z = np.isfinite(cKDTree(core).query(P, distance_upper_bound=.3, workers=8)[0]); print('  in the zone', np.percentile(cnt[z], [5, 25, 50]) if z.any() else '-', 'outside', np.percentile(cnt[~z], [5, 25, 50]) if (~z).any() else '-')
cv2.imwrite(a.out, plan(P, np.minimum(cnt, 24), top=16, zone=core)); np.savez_compressed(os.path.splitext(a.out)[0] + '.npz', p=P.astype(np.float32), cnt=cnt.astype(np.int32))

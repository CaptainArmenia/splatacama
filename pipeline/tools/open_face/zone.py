"""zone.py <points.npz> <out.npz> --in "e,n;e,n;..." [--open open.npz] [--lack lack.npz] [--beyond e,n,r] [--no "outline"] [--all] [--pic out.jpg]
Step 2. What is made anew: of the measured points inside --in (an outline seen from above), those that lie open (open.py) or without fine splats (lack.py); --all: everything inside it; --beyond: what lies more than r metres from a place (what an earlier patch's training did not reach). --no: an outline left out. <out>: core.
Small islands go, gaps between close. Take only what is seen from where visitors can be: a hill's back, trained from a few photos, came out 40 cm too far forward and showed as a pale rim over the crest."""
import argparse, sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from of_lib import *
from scipy.spatial import cKDTree; from scipy import ndimage as ni
a = argparse.ArgumentParser(); a.add_argument('points'); a.add_argument('out'); a.add_argument('--in', dest='inn', required=True); a.add_argument('--open'); a.add_argument('--lack'); a.add_argument('--beyond'); a.add_argument('--no', action='append', default=[]); a.add_argument('--all', action='store_true'); a.add_argument('--pic'); a = a.parse_args()
P = np.load(a.points)['p'].astype(float); i = np.unique(np.floor(P / .1).astype(np.int64) @ [1, 100003, 100003 ** 2], return_index=True)[1]; P = P[i]; inn = inside(outline(a.inn), P)
for o in a.no: inn &= ~inside(outline(o), P)
hot = np.full(len(P), a.all)
def spread(Q, bad, r):          # the share of bad ones within r metres
    t = cKDTree(Q); n = t.query_ball_point(P, r, workers=8, return_length=True); return cKDTree(Q[bad]).query_ball_point(P, r, workers=8, return_length=True) / np.maximum(n, 1) if bad.any() else np.zeros(len(P))
if a.open: z = np.load(a.open); k = z['seen'] >= 2; hot |= spread(z['p'][k].astype(float), z['bad'][k] / z['seen'][k] >= .4, .35) > .4
if a.lack: z = np.load(a.lack); hot |= spread(z['p'].astype(float), z['cnt'] < 6, .35) > .5
if a.beyond: e, n, r = (float(v) for v in a.beyond.split(',')); hot |= np.hypot(P[:, 0] - e, P[:, 1] - n) > r
hot &= inn; c = .3; lo = P.min(0) - 1; K = np.floor((P - lo) / c).astype(int); G = np.zeros(K.max(0) + 3, bool); G[tuple(K[hot].T)] = True; G = ni.binary_closing(np.pad(G, 3), np.ones((3, 3, 3)), iterations=2)[3:-3, 3:-3, 3:-3]; lab, _ = ni.label(G, np.ones((3, 3, 3))); s = np.bincount(lab.ravel()); big = np.flatnonzero(s >= 40); Z = np.isin(lab, big[big > 0]); core = P[Z[tuple(K.T)] & inn]
print(f'{inn.sum():,} points in the outline, {hot.sum():,} of them open or without detail; zone {len(core):,} points in {len(big) - 1} pieces' + (f', from {core.min(0).round(1)} to {core.max(0).round(1)}' if len(core) else '')); np.savez_compressed(a.out, core=core.astype(np.float32))
if a.pic: cv2.imwrite(a.pic, plan(P, hot.astype(float), zone=core))

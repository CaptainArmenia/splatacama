"""shore_lone.py <scene> <measured points .npz> <out.splat> --land v2 [--tone tone.npz] [--from 20] [--reach 160] [--pic out.jpg] [--dry]   (before the sea is painted; shore_join.py --also puts them in)   small rocks in the sea that nobody measured
A low rock that the swell runs over is dark and wet, and stands alone: too small for shore_mask.py's rules (300 pixels that agree and lie 35 cm and more over the sea), and too low for shore_points.py (12 cm over it), so its photos call it water or half of it, no splats are made of it, and
shore_join.py took the old model's away with everything else that lay on the sea. The rock in the middle of the bay at Pirca Las Locitas, 3 m wide with a gull on it, became a painted smear. The scene's sea level is the middle of the waves, and at that rock the water stood 60 cm lower in sixteen photos.
The depth maps know it, though: moving water gives each photo another depth, a rock the same one to all. So where the painted ground is sea and no measured point is near, each photo is asked what there is unlike the water round it (its colour, against that of the water within a metre or three), and at which of those
pixels at least two other photos have the same surface. Where three photos and more, from places --apart metres from each other, agree, there's a rock, if it's about as wide in most of them and has water all round (wet ground along a beach hasn't).
Such a rock is carved: of a block of small cubes, those stay that lie inside its outline in half of the photos and more, under a round back over its outline on the water; the cubes' outside becomes discs in the colours of the photo that sees them best. What no photo shows, mostly the side away from them, takes the
other side's colours as in a mirror (made up). <out>_light.splat: the same of larger cubes, for phones. (Until the morning of 28 Dec 2026 each photo's pixels were laid on what all had measured there, a metre of noise from far off: from another side than the photo's such a rock had spikes and combs, and where one
photo's outline had a wave's shadow or a cleft behind it, that became rock too: blue lace, 4 m wide, before Pirca 1 of Caleta Ardiles. It looked right in this tool's picture, which showed the photos' own sides alone.)
A rock that one photo shows, or two from quite different sides, has no measured depth at all: the black boulder in the surf under the second Pirca Las Locitas, 4 m wide, was gone, its dark rim left on the painted foam (28 Dec 2026). Where a photo's mask has an island of rock with water all round it and nothing is
measured there, it stands where its foot meets the sea, and is carved from that one outline (as deep as it's wide: made up); two photos place it better. Only dark rock, at least --one metres wide (and 1/45 of its distance): wet sand and weed are darker than foam too. near/far/lost.py lists what a finished scene still lacks.
In the masks such a place becomes "can't be told", so that shore_water.py doesn't paint the rock onto the sea: it lays small rocks flat on it.
LOOK at the picture: photo, outline (yellow) and what was measured (green), and the rock as it's put in, before plain blue; two photos for each, and then the rock from where visitors stand, 4, 14 and 30 m up. A dark patch under water isn't a rock: --leave=e,n,r. The last ones aren't rocks, and why."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, near_tone, numba as nb, numpy as np, visitor
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as ni
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from shore_lib import Land, Shore
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "points", "out")]; ap.add_argument("--land", required=True, help="the painted ground: only where it's sea"); ap.add_argument("--tone", help="near_tone.py's: the photos evened out"); ap.add_argument("--from", dest="near", type=float, default=20); ap.add_argument("--reach", type=float, default=160); ap.add_argument("--under", type=float, default=.9, help="metres under the scene's sea level that a rock may reach down"); ap.add_argument("--apart", type=float, default=5); ap.add_argument("--votes", type=int, default=3); ap.add_argument("--vox", type=float, default=.4); ap.add_argument("--least", type=float, default=.6, help="metres across"); ap.add_argument("--most", type=float, default=16)
ap.add_argument("--isle", type=float, default=60, help="m2: painted islands smaller than this count as sea"); ap.add_argument("--unlike", type=float, default=2.6, help="how far from the water's colours, in its own spread"); ap.add_argument("--one", type=float, default=1.5, help="metres: rocks at least this wide that one photo shows, or two from different sides, and nobody measured (0: none)"); ap.add_argument("--not", dest="without", default=""); ap.add_argument("--leave", action="append", default=[], help="e,n,r: nothing there"); ap.add_argument("--pic"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args(); t0 = time.time()
E = Shore(a.scene); no = set(a.without.split(",")); ids = [i for i in E.have if E.names[i] not in no]; Z = E.depths(ids); STACK = np.empty((len(ids), E.H, E.W), np.float32)
for k, i in enumerate(ids): STACK[k] = Z[i]; Z[i] = STACK[k]          # (once in memory, not twice)
M = {i: E.mask(i) for i in ids}; F, W, H, X, Y = E.F, E.W, E.H, E.X, E.Y; k3 = np.ones((3, 3), np.uint8); el = lambda q: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(q) + 1,) * 2); land = Land(f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.land}"); z = np.load(a.points); known = cKDTree(z["p"][z["firm"].astype(bool)].astype(np.float64)); TN = dict(np.load(a.tone)) if a.tone else None; at_ = {str(n): k for k, n in enumerate(TN["names"])} if TN else {}
c_ = .5; B = a.reach + 5; g_ = np.arange(-B, B, c_) + c_ / 2; GX, GY = np.meshgrid(g_, g_, indexing="ij"); r_ = np.hypot(GX, GY); q = (np.arctan2(GX, GY) / 2 / np.pi % 1 * land.cols + .5).astype(int) % land.cols; SEA = np.zeros(GX.shape, bool)          # where the painted ground is sea, on a half-metre grid
for k in np.unique(q): m = q == k; SEA[m] = land.wet[np.clip(np.searchsorted(land.R[:, k], r_[m]), 0, land.rows - 1), k]
lab, m = ni.label(~SEA); SEA |= (np.bincount(lab.ravel()) * c_ * c_ < a.isle)[lab]          # (it has such a rock as a small dry island, with the rock painted flat on it)
for v in a.leave: x, y, r = map(float, v.split(",")); SEA &= np.hypot(GX - x, GY - y) > r


@nb.njit(parallel=True, fastmath=True, cache=True)
def agree(d, r, cc, ds, rs, cs, F, tol, js):          # shore_lib.py's, for the photos js: in how many of them each pixel's surface is at the same place, and how many look on through it
    h, w = d.shape; o = np.zeros((h, w), np.uint8); th = np.zeros((h, w), np.uint8)
    for y in nb.prange(h):
        for x in range(w):
            t = d[y, x]
            if t <= 0: continue
            a_, b_ = (x + .5 - w / 2) / F * t, (y + .5 - h / 2) / F * t; p0 = r[0, 0] * a_ + r[1, 0] * b_ + r[2, 0] * t + cc[0]; p1 = r[0, 1] * a_ + r[1, 1] * b_ + r[2, 1] * t + cc[1]; p2 = r[0, 2] * a_ + r[1, 2] * b_ + r[2, 2] * t + cc[2]
            for j in js:
                q0, q1, q2 = p0 - cs[j, 0], p1 - cs[j, 1], p2 - cs[j, 2]; z = rs[j, 2, 0] * q0 + rs[j, 2, 1] * q1 + rs[j, 2, 2] * q2
                if z < 1: continue
                u = int((rs[j, 0, 0] * q0 + rs[j, 0, 1] * q1 + rs[j, 0, 2] * q2) / z * F + w / 2); v = int((rs[j, 1, 0] * q0 + rs[j, 1, 1] * q1 + rs[j, 1, 2] * q2) / z * F + h / 2)
                if u < 0 or v < 0 or u >= w or v >= h: continue
                e = ds[j, v, u]
                if e <= 0: continue
                if abs(e - z) < tol * z: o[y, x] += 1
                elif e > z * 1.04: th[y, x] += 1
    return o, th


def cand(i):          # an even bit of surface about the sea's level or over it, where the painted ground is sea and nothing is measured
    d = Z[i]; ok = (d > 0) & (M[i] != 1); P = np.stack([X * d, Y * d, d], -1).astype(np.float32) @ E.R[i].astype(np.float32) + E.C[i].astype(np.float32); up, r = E.over(P), np.hypot(P[..., 0], P[..., 1]); lo, hi = cv2.erode(d, k3), cv2.dilate(d, k3); ok &= (lo > 0) & (hi - lo < .05 * d) & (up > -a.under) & (up < 6) & (r > a.near) & (r < a.reach); y, x = np.nonzero(ok); p = P[y, x]; k = SEA[((p[:, 0] + B) / c_).astype(int), ((p[:, 1] + B) / c_).astype(int)]; y, x, p = y[k], x[k], p[k]
    if len(y) < 30: return None
    k = known.query(p, distance_upper_bound=.7)[0] > .69; y, x = y[k], x[k]; o = np.zeros((H, W), np.float32); o[y, x] = d[y, x]; return o if len(y) >= 30 else None


with ThreadPoolExecutor(6) as ex: D_ = {i: v for i, v in zip(ids, ex.map(cand, ids)) if v is not None}
AG = {}
for i in D_: js = [k for k, j in enumerate(ids) if np.linalg.norm(E.C[j] - E.C[i]) > .7]; A, T = agree(D_[i], E.R[i], E.C[i], STACK, E.R[ids], E.C[ids], F, .012, np.array(js)); AG[i] = (A >= 2) & (2 * A >= T)
print(f"{len(D_)} photos have an unknown surface over the painted sea; {sum(int(v.sum()) for v in AG.values()):,} pixels borne out by two others and more; {time.time() - t0:.0f} s", flush=True)


def unlike(i):          # which pixels aren't the water's colour, against the water round each (1: unlike it; 2: whiter: foam); only near what others bear out
    if AG[i].sum() < 25: return None
    y, x = np.nonzero(AG[i]); y0, y1, x0, x1 = max(y.min() - 70, 0), min(y.max() + 70, H), max(x.min() - 70, 0), min(x.max() + 70, W); w = np.s_[y0:y1, x0:x1]; f = ((cv2.cvtColor(cv2.GaussianBlur(E.photo(i), (0, 0), 1.), cv2.COLOR_BGR2LAB).astype(np.float32) - [0, 128, 128]) * [100 / 255, 1, 1])[w].astype(np.float32); s = ((M[i][w] == 2) & (cv2.dilate(AG[i][w].astype(np.uint8), el(4)) == 0)).astype(np.float32); zone = cv2.dilate(AG[i][w].astype(np.uint8), el(40)) > 0; o = np.zeros((H, W), np.uint8); mean = None
    for size in (61, 141, 301):          # (the water within 30 pixels; where there's hardly any, farther round)
        n = cv2.boxFilter(s, -1, (size, size)); b = lambda v: cv2.boxFilter(v * s, -1, (size, size)) / np.maximum(n, 1e-6); mu = np.stack([b(f[..., k]) for k in range(3)], -1); C = np.stack([b(f[..., p] * f[..., q]) - mu[..., p] * mu[..., q] for p, q in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))], -1); few = n < .12
        if mean is None: mean, cov, bad = mu, C, few
        else: mean[bad], cov[bad] = mu[bad], C[bad]; bad = bad & few
        if not (bad & zone).any(): break
    q = zone & ~bad; e = (f - mean)[q].astype(np.float64); C = cov[q][:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(-1, 3, 3).astype(np.float64) + np.diag([4., 1.5, 1.5]); d = np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", e, np.linalg.inv(C), e), 0)); v = np.where(d > a.unlike, np.where(e[:, 0] > 9, 2, 1), 0).astype(np.uint8); t = np.zeros(q.shape, np.uint8); t[q] = v; o[w] = t; g = np.zeros(q.shape, np.float16); g[q] = d; return o, (y0, y1, x0, x1), f.astype(np.float16), g


with ThreadPoolExecutor(5) as ex: R_ = {i: v for i, v in zip(D_, ex.map(unlike, D_)) if v is not None}
U = {i: v[0] for i, v in R_.items()}
L = []
for i in U:
    y, x = np.nonzero(AG[i] & (cv2.morphologyEx((U[i] == 1).astype(np.uint8), cv2.MORPH_OPEN, k3) > 0)); t = D_[i][y, x].astype(np.float64)
    if len(y): L.append((np.stack([X[y, x] * t, Y[y, x] * t, t], 1) @ E.R[i] + E.C[i], np.full(len(y), i), np.stack([y, x], 1)))
print(f"  {sum(len(q[0]) for q in L):,} of them unlike the water round them; {time.time() - t0:.0f} s", flush=True); ROCKS = []
if L:
    P, I, XY = (np.concatenate([q[k] for q in L]) for k in range(3)); q = np.floor(P / a.vox).astype(np.int64); lo = q.min(0) - 1; n = q.max(0) - lo + 2; code = (q - lo) @ np.array([n[1] * n[2], n[2], 1]); pair, cnt = np.unique(np.stack([code, I], 1), axis=0, return_counts=True); pair = pair[cnt >= 3]; vx, votes = np.unique(pair[:, 0], return_counts=True); far = np.zeros(len(vx))
    for k, s in enumerate(np.searchsorted(pair[:, 0], vx)): C_ = E.C[pair[s:s + votes[k], 1]]; far[k] = np.linalg.norm(C_ - C_.mean(0), axis=1).max() * 2
    vx = vx[(votes >= a.votes) & (far >= a.apart)]
    if len(vx):
        at = np.stack([vx // (n[1] * n[2]), vx // n[2] % n[1], vx % n[2]], 1); e = cKDTree(at).query_pairs(1.8, output_type="ndarray"); m_, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(at),) * 2), directed=False); w = np.searchsorted(vx, code).clip(0, len(vx) - 1); own = np.where(vx[w] == code, lab[w], -1)
        for l in range(m_):
            s = own == l; p = P[s]; lo_, hi_ = np.percentile(p, [3, 97], 0); wide = float(np.hypot(*(hi_ - lo_)[:2])); up = np.percentile(E.over(p), [3, 97]); ph, c = np.unique(I[s], return_counts=True)
            if wide >= a.least and len(p) >= 60 and len(ph) >= a.votes: ROCKS.append(dict(p=p, i=I[s], xy=XY[s], mid=np.median(p, 0), wide=wide, low=float(up[0]), top=float(up[1]), ph=ph[np.argsort(-c)], V=[]))
ROCKS.sort(key=lambda r: -len(r["p"])); print(f"{len(ROCKS)} clumps {a.least} m across and more in which {a.votes} photos agree; {time.time() - t0:.0f} s", flush=True)


def shape(r, i):          # a rock's outline in one photo
    s = r["i"] == i; y, x = r["xy"][s].T
    if len(y) < 15: return None
    d = float(np.median(Z[i][y, x])); m = F / d; h = int(max(.6 * r["wide"] * m, 2.2 * m, 14)); y0, y1, x0, x1 = max(y.min() - h, 0), min(y.max() + h, H), max(x.min() - h, 0), min(x.max() + h, W); w = np.s_[y0:y1, x0:x1]; got = np.zeros((y1 - y0, x1 - x0), np.uint8); got[y - y0, x - x0] = 1; u = U[i][w]; zone = cv2.dilate(cv2.morphologyEx(got, cv2.MORPH_CLOSE, el(max(.2 * m, 3))), el(max(.3 * m, 4))) > 0; o = cv2.morphologyEx(((u == 1) & zone).astype(np.uint8), cv2.MORPH_CLOSE, k3); lb, n = ni.label(o); hit = np.bincount(lb[(got > 0) & (o > 0)], minlength=n + 1); hit[0] = 0; o = ni.binary_fill_holes(np.isin(lb, np.flatnonzero(hit > max(6, .1 * hit.max())))); lb, n = ni.label(o); size = np.bincount(lb.ravel()); size[0] = 0
    if n == 0: return None
    o = np.isin(lb, np.flatnonzero(size > .12 * size.max())); b0, b1, c0, c1 = R_[i][1]; f = np.zeros((y1 - y0, x1 - x0, 3), np.float32); has = np.zeros(o.shape, bool); p0, p1, q0, q1 = max(y0, b0), min(y1, b1), max(x0, c0), min(x1, c1); f[p0 - y0:p1 - y0, q0 - x0:q1 - x0] = R_[i][2][p0 - b0:p1 - b0, q0 - c0:q1 - c0]; far_ = np.zeros(o.shape, np.float32); far_[p0 - y0:p1 - y0, q0 - x0:q1 - x0] = R_[i][3][p0 - b0:p1 - b0, q0 - c0:q1 - c0]; has[p0 - y0:p1 - y0, q0 - x0:q1 - x0] = True
    return edge(i, d, m, (y0, y1, x0, x1), o, got, u, zone, f, has, far_)


def edge(i, d, m, box, o, got, u, zone, f, has, far_, grow=0):          # where in the photo it ends, by its colours, and what it's like
    y0, y1, x0, x1 = box; w = np.s_[y0:y1, x0:x1]; core = cv2.erode(o.astype(np.uint8), k3) > 0; core = core if core.sum() > 8 else o; rim = (cv2.dilate(o.astype(np.uint8), el(max(.4 * m, 5))) > 0) & (cv2.dilate(o.astype(np.uint8), el(2)) == 0) & (u != 1) & has; dark = 0.
    if grow: rim = (cv2.dilate(o.astype(np.uint8), el(grow + max(.5 * m, 6))) > 0) & (cv2.dilate(o.astype(np.uint8), el(grow + 1)) == 0) & (M[i][w] == 2)          # (an outline from the mask: rounder and smaller than the rock)
    if rim.sum() > 12:          # (its rim runs where the colour is halfway from the rock's own, its darker half, to the water's beside it, or where it's quite unlike the water: at 100 m a pale fringe of water came along)
        l = f[core][:, 0]; own_ = np.median(f[core][l <= np.median(l)], 0); sea_ = np.median(f[rim], 0); dark = float(sea_[0] - np.median(l)); ax = own_ - sea_; s_ = ((f - sea_) @ ax) / max(float(ax @ ax), 1.); o2 = ni.binary_fill_holes((cv2.erode(o.astype(np.uint8), el(int(np.clip(.12 * m, 1, 3)))) > 0) | (cv2.dilate(o.astype(np.uint8), k3) > 0) & ((s_ > .42) | (far_ > 2 * a.unlike) & (f[..., 0] < sea_[0] + 4))); lb, n = ni.label(o2); size = np.bincount(lb.ravel()); size[0] = 0
        if grow and dark > 10: o3 = cv2.morphologyEx(((s_ > .5) & (cv2.dilate(o.astype(np.uint8), el(grow)) > 0)).astype(np.uint8), cv2.MORPH_OPEN, k3); o3 |= (cv2.erode(o.astype(np.uint8), el(int(np.clip(.15 * m, 1, 5)))) > 0) & (s_ > .3); o3 = cv2.morphologyEx(np.pad(o3.astype(np.uint8), 20), cv2.MORPH_CLOSE, el(np.clip(.12 * np.sqrt(o.sum()), 1, 18)))[20:-20, 20:-20]; lb, n = ni.label(ni.binary_fill_holes(o3)); size = np.bincount(lb.ravel()); size[0] = 0
        if n and size.max() > 8: o = np.isin(lb, np.flatnonzero(size > (.5 if grow else .12) * size.max()))
    yy, xx = np.nonzero(o); ring = (cv2.dilate(o.astype(np.uint8), el(max(.35 * m, 4))) > 0) & (cv2.dilate(o.astype(np.uint8), el(2)) == 0); other = (u == 1) | (u == 0) & (M[i][w] == 0) & ~zone; cut = xx.min() + x0 <= 2 or xx.max() + x0 >= W - 3 or yy.max() + y0 >= H - 3 or yy.min() + y0 <= 2
    return dict(i=i, d=d, m=m, box=(y0, y1, x0, x1), o=o, got=got > 0, n=len(yy), w=float((np.percentile(xx, 98) - np.percentile(xx, 2) + 1) / m), h=float((np.percentile(yy, 98) - np.percentile(yy, 2) + 1) / m), water=float(1 - other[ring].mean()) if ring.sum() > 10 else 0., cut=cut, dark=dark, tone=float(np.median(f[o][:, 0])), lab=np.median(f[o], 0), area=len(yy) / m / m, foam=float(((u == 2) | (f[..., 0] > max(sea_[0] - 2, 62) if rim.sum() > 12 else u == 2))[o].mean()))


for r in ROCKS:
    r["V"] = [v for v in (shape(r, i) for i in r["ph"][:16]) if v is not None]; V = [v for v in r["V"] if not v["cut"]] or r["V"]; w = np.array([v["w"] for v in V]) if V else np.zeros(1); mid = float(np.median(w)); r["ok"] = [v for v in V if abs(v["w"] / max(mid, 1e-3) - 1) < .4 and v["foam"] < .35]; r["w"] = mid; r["h"] = float(np.median([v["h"] for v in V])) if V else 0.; r["water"] = float(np.median([v["water"] for v in V])) if V else 0.; r["dark"] = float(np.median([v["dark"] for v in V])) if V else 0.; r["why"] = "too few photos show it" if len(V) < a.votes else "another size in each photo" if len(r["ok"]) < max(a.votes, .5 * len(V)) else "not in the water: ground or another rock round it" if r["water"] < .62 else "no darker than the water: sand or foam" if r["dark"] < 8 else "too small" if mid < a.least else "too wide" if mid > a.most else "flat" if r["h"] < .07 * mid or r["top"] - r["low"] < .2 else ""
rock = [r for r in ROCKS if not r["why"]]; print(f"{len(rock)} of them are rocks: " + "; ".join(f"{r['mid'][0]:.0f},{r['mid'][1]:.0f} {r['w']:.1f} m wide, {r['low']:+.1f} to {r['top']:+.1f} m, {len(r['ok'])} of {len(r['V'])} photos" for r in rock[:60]) + f"; {time.time() - t0:.0f} s", flush=True)
for r in [r for r in ROCKS if r["why"]][:12]: print(f"   not {r['mid'][0]:.0f},{r['mid'][1]:.0f}: {r['why']} ({r['w']:.1f} m wide, {r['h']:.1f} high in the photos, {r['low']:+.1f} to {r['top']:+.1f} m, water round {r['water']:.0%} of it, darker by {r['dark']:.0f}, {len(r['ok'])} of {len(r['V'])} photos)")


AROUND = visitor.limits(a.scene)["around"]


def isles(i):          # rocks with water all round them in a photo's mask, and where each stands: its foot at the water line, on the sea's plane
    m = M[i]; n, lab, st, _ = cv2.connectedComponentsWithStats(((m == 0) | (m == 3)).astype(np.uint8)); out = []; lb_ = near_ = None

    def stands(o, y0, x0):          # an outline's foot: the ray through it, how far, how wide, where the rock's middle is
        x_ = np.flatnonzero(o.any(0)); v = np.array([np.flatnonzero(o[:, k]).max() for k in x_]); w_ = x_.max() - x_.min() + 1; k = (x_ - x_.min() > .2 * w_) & (x_ - x_.min() < .8 * w_); k = k if k.any() else np.ones(len(x_), bool); u_, v_ = x0 + x_[k].mean() + .5, y0 + np.percentile(v[k], 75) + 1.; q = np.array([(u_ - W / 2) / F, (v_ - H / 2) / F, 1.]) @ E.R[i]; t = (E.sea + E.C[i][:2] @ E.lean - E.C[i][2]) / (q[2] - q[:2] @ E.lean)
        if not 3 < t < 600: return None
        g = float(np.hypot(*q[:2])); ahead = q[:2] / g; wide = w_ * t / F; X_ = E.C[i] + q * t; X_[:2] += .4 * wide * ahead; return q, float(t), float(wide), ahead, float(np.arctan2(-q[2], g)), X_
    for l in range(1, n):
        x, y, w_, h_, s = st[l]
        if not 60 <= s <= 90000 or x < 3 or y < 3 or x + w_ > W - 4 or y + h_ > H - 4: continue
        q = lab[y - 3:y + h_ + 3, x - 3:x + w_ + 3] == l; ring = (cv2.dilate(q.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~q
        if (m[y - 3:y + h_ + 3, x - 3:x + w_ + 3][ring] == 2).mean() < .85: continue
        p_ = stands(q, y - 3, x - 3); big = lambda p_: p_ and (r := float(np.hypot(*p_[5][:2]))) > a.near and r < a.reach and max(a.one, r / 45) <= p_[2] <= a.most and p_[4] > .03 and SEA[int((p_[5][0] + B) / c_), int((p_[5][1] + B) / c_)]
        if not big(p_): continue
        if near_ is None: P_ = known.data; e = (P_ - E.C[i]) @ E.R[i].T; k = e[:, 2] > 1; u, v = (e[k, 0] / e[k, 2] * F + W / 2) // 4, (e[k, 1] / e[k, 2] * F + H / 2) // 4; j = (u >= 0) & (v >= 0) & (u < W // 4) & (v < H // 4); near_ = np.full((H // 4, W // 4), np.inf); np.minimum.at(near_, (v[j].astype(int), u[j].astype(int)), e[k, 2][j]); mids = [(r, (r["mid"] - E.C[i]) @ E.R[i].T) for r in rock]
        c4 = np.unique(np.stack(np.nonzero(lab[y:y + h_, x:x + w_] == l), 1) // 4 + np.array([y, x]) // 4, axis=0); c4 = c4[(c4[:, 0] < H // 4) & (c4[:, 1] < W // 4)]; z_ = near_[c4[:, 0], c4[:, 1]]
        if ((z_ > .5 * p_[1]) & (z_ < 1.8 * p_[1])).mean() > .25: continue          # (measured there, whatever its distance: shore_points.py has it)
        if any(e[2] > 1 and x - .3 * w_ - 4 < e[0] / e[2] * F + W / 2 < x + 1.3 * w_ + 4 and y - .5 * h_ - 6 < e[1] / e[2] * F + H / 2 < y + 1.5 * h_ + 6 for _, e in mids): continue          # (one of the rocks above)
        mm = F / p_[1]; p = int(max(.6 * p_[2] * mm, 2.2 * mm, 14)); box = max(y - p, 0), min(y + h_ + p, H), max(x - p, 0), min(x + w_ + p, W); w = np.s_[box[0]:box[1], box[2]:box[3]]; o = ni.binary_fill_holes(lab[w] == l); lb_ = lb_ if lb_ is not None else ((cv2.cvtColor(cv2.GaussianBlur(E.photo(i), (0, 0), 1.), cv2.COLOR_BGR2LAB).astype(np.float32) - [0, 128, 128]) * [100 / 255, 1, 1]).astype(np.float32)
        for g_ in (1, .5, .2):          # (as far as its colour goes; where that runs on into the rock beside it, less far)
            grow = int(np.clip(.33 * p_[2] * mm, 4, 18) * g_) + 1; e = edge(i, p_[1], mm, box, o, o, o.astype(np.uint8), cv2.dilate(o.astype(np.uint8), el(4)) > 0, lb_[w], np.ones(o.shape, bool), np.zeros(o.shape, np.float32), grow); end = e["o"] & ~ni.binary_erosion(e["o"]); edge_ = cv2.erode((cv2.dilate(o.astype(np.uint8), el(grow)) > 0).astype(np.uint8), k3) == 0
            if (end & edge_).sum() < .2 * end.sum() and e["n"] < 2.2 * s: break
        p_ = stands(e["o"], box[0], box[2])
        if big(p_): out.append(dict(X=p_[5], ahead=p_[3], tilt=p_[4], wide=p_[2], v=dict(e, d=p_[1], m=F / p_[1], w=e["w"] * mm * p_[1] / F, h=e["h"] * mm * p_[1] / F, area=e["area"] * (mm * p_[1] / F) ** 2), foot=(E.C[i], p_[0])))
    return out


if a.one > 0:
    with ThreadPoolExecutor(5) as ex: I_ = sorted((q for v in ex.map(isles, ids) for q in v), key=lambda q: -q["v"]["n"])
    G_ = []
    for q in I_:          # the same rock in several photos
        g = next((g for g in G_ if np.linalg.norm(g[0]["X"][:2] - q["X"][:2]) < max(2., .6 * g[0]["wide"], .03 * q["v"]["d"]) and q["v"]["i"] not in [o["v"]["i"] for o in g]), None); g.append(q) if g else G_.append([q])
    few = []
    for g in G_:
        if any(np.linalg.norm(g[0]["X"][:2] - r["mid"][:2]) < .5 * (g[0]["wide"] + r["w"]) + .7 + .015 * g[0]["v"]["d"] for r in rock): continue
        A_, b_ = np.zeros((2, 2)), np.zeros(2)          # across its ray each photo knows the place well, along it by the water line only
        for q in g: ac = np.array([-q["ahead"][1], q["ahead"][0]]); J = np.outer(ac, ac) / .3 ** 2 + np.outer(q["ahead"], q["ahead"]) / (.4 / np.tan(q["tilt"])) ** 2; A_ += J; b_ += J @ q["X"][:2]
        at = np.linalg.solve(A_, b_); lev = []
        for q in g: C_, q_ = q["foot"]; s = ((at - C_[:2]) @ q["ahead"] - .4 * q["wide"]) / np.hypot(*q_[:2]); lev.append(C_[2] + s * q_[2] - E.sea - at @ E.lean)
        low = float(np.clip(np.median(lev), -.75, .2)); wide = float(np.median([q["wide"] for q in g])); V = [q["v"] for q in g]; top_ = max(v["area"] for v in V); g = [q for q in g if q["v"]["area"] > .55 * top_]; V = [q["v"] for q in g]; wide = float(np.median([v["w"] for v in V])); high = float(np.median([np.clip((q["v"]["h"] - .7 * wide * np.sin(q["tilt"])) / np.cos(q["tilt"]), .25 * q["v"]["h"], q["v"]["h"]) for q in g])); dark = float(np.median([v["dark"] for v in V])); foam = float(np.median([v["foam"] for v in V])); r = dict(mid=np.array([*at, E.sea + at @ E.lean + low]), wide=wide, w=wide, h=float(np.median([v["h"] for v in V])), low=low - .15, top=low + high, V=V, ok=[v for v in V if v["foam"] < .35] or V[:1], few=True, water=1., dark=dark, p=np.zeros((0, 3)))
        tone = float(np.median([v["tone"] for v in V])); r["why"] = "one photo: no darker than the water" if dark < 14 else "one photo: too pale for wet rock: sand, weed on it, foam" if tone > 36 or foam > .35 else ""; few.append(r)
    ROCKS += few; rock += [r for r in few if not r["why"]]; print(f"{len(few)} more that nobody measured, seen by one photo or two; rocks: " + "; ".join(f"{r['mid'][0]:.0f},{r['mid'][1]:.0f} {r['w']:.1f} m wide, {r['top'] - r['low']:.1f} high, photos " + ",".join(E.names[v["i"]][4:8] for v in r["ok"][:4]) for r in few if not r["why"]) + f"; {time.time() - t0:.0f} s", flush=True)


def pixels(i, P, wide):          # a photo's colours (as it was taken, evened out) at places, each averaged over `wide` metres
    q = (P - E.C[i]) @ E.R[i].T; x_, y_ = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]; fx, fy, ox, oy, k1, k2, p1, p2 = E.c["orig"][i]; r2 = x_ * x_ + y_ * y_; rad = 1 + k1 * r2 + k2 * r2 * r2; u = fx * (x_ * rad + 2 * p1 * x_ * y_ + p2 * (r2 + 2 * x_ * x_)) + ox; v = fy * (y_ * rad + p1 * (r2 + 2 * y_ * y_) + 2 * p2 * x_ * y_) + oy; im = cv2.imread(os.path.join(str(E.c["photos"]), E.names[i])); h, w = im.shape[:2]; u0, v0, u1, v1 = max(int(u.min()) - 12, 0), max(int(v.min()) - 12, 0), min(int(u.max()) + 12, w), min(int(v.max()) + 12, h)
    if u1 - u0 < 4 or v1 - v0 < 4: return np.zeros((len(P), 3))
    im = cv2.GaussianBlur(im[v0:v1, u0:u1], (0, 0), max(.4 * wide * fx / float(np.median(q[:, 2])), .3)); f = lambda e: e.astype(np.float32).reshape(-1, 1); out = []
    for k in range(0, len(P), 30000): out.append(cv2.remap(im, f(u[k:k + 30000] - .5 - u0), f(v[k:k + 30000] - .5 - v0), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0, ::-1])
    c = np.concatenate(out).astype(np.float64)
    return near_tone.enc(near_tone.even(near_tone.dec(c[None] / 255.), x_[None], y_[None], TN, at_[E.names[i]])).clip(0, 1)[0] * 255 if TN and E.names[i] in at_ else c


def carved(r, coarse=1.):          # the rock as one closed shape: of a block of small cubes, those that lie inside its outline in at least half of the photos that see them
    half = max(r["w"], r["wide"], .8) * .75 + .5; e = float(np.clip((np.hypot(*r["mid"][:2]) - AROUND) / 900, .025, .06)); e = max(e, 2 * half / 300) * coarse; sea = lambda x, y: E.sea + x * E.lean[0] + y * E.lean[1]; base = float(np.clip(r["low"] + .15, -.75, 0)); low, high = base - .5, max(r["top"], .1) + .6          # (base: where the water stood in the photos, against the scene's sea)
    gx, gy, gz = np.arange(-half, half, e), np.arange(-half, half, e), np.arange(low, high, e); N = (len(gx), len(gy), len(gz)); x, y, h = (q.ravel() for q in np.meshgrid(gx + r["mid"][0], gy + r["mid"][1], gz, indexing="ij")); P = np.stack([x, y, h + sea(x, y)], 1); inn, all_ = np.zeros(len(P), np.float32), np.zeros(len(P), np.float32)
    for v in r["ok"]:
        q = (P - E.C[v["i"]]) @ E.R[v["i"]].T; u, w = q[:, 0] / q[:, 2] * F + W / 2, q[:, 1] / q[:, 2] * F + H / 2; y0, y1, x0, x1 = v["box"]; on = (u >= 0) & (w >= 0) & (u < W) & (w < H); a_, b_ = np.floor(u).astype(int) - x0, np.floor(w).astype(int) - y0; k = on & (a_ >= 0) & (b_ >= 0) & (a_ < x1 - x0) & (b_ < y1 - y0); t = np.zeros(len(P), np.float32); t[k] = v["o"][b_[k], a_[k]]; inn += t; all_ += on
    f = np.where(all_ >= (1 if "few" in r else max(a.votes, .4 * len(r["ok"]))), (inn / np.maximum(all_, 1)) ** (2 if "few" in r else 1), 0).reshape(N); f = ni.gaussian_filter(f, 1.1); solid = f >= .5; lb, n = ni.label(solid)
    if not n: return None
    foot = solid[:, :, (gz > base - .15) & (gz < base + .25)].any(2); C_ = np.array([E.C[v["i"]][:2] - r["mid"][:2] for v in r["ok"]]); to = C_ / np.linalg.norm(C_, axis=1, keepdims=True); main = to.mean(0)          # (its outline on the water)
    if np.linalg.norm(main) > .87 and foot.any():          # all its photos look from one side: how far it reaches behind isn't known; as far as it's wide
        main /= np.linalg.norm(main); ax, ay = np.meshgrid(gx, gy, indexing="ij"); t = ax * main[0] + ay * main[1]; c_t = 0 if "few" in r else np.median(t[foot]); foot &= np.abs(t - c_t) < .5 * r["w"]
    k = int(.15 * r["w"] / e); foot = cv2.morphologyEx(foot.astype(np.uint8), cv2.MORPH_OPEN, el(k)) > 0 if k else foot; fl, m = ni.label(foot)          # (no spurs)
    if not m: return None
    dt = ni.distance_transform_edt(foot) * e; wide_ = ni.maximum(dt, fl, np.arange(m + 1)); wide_[0] = 1; big = wide_[fl]; tall = np.minimum(max(r["top"] - base, .12) + .25, (2.4 if "few" in r else 1.1) * big); dome = np.where(foot, base + tall * np.sqrt(np.maximum(1 - (1 - np.minimum(dt / np.maximum(big, 1e-6), 1)) ** 2, 0)), -9)          # (nor how high, from far off: never higher than a round back over that outline)
    solid &= gz[None, None] <= dome[..., None]; f = np.where(gz[None, None] <= dome[..., None], f, 0); lb, n = ni.label(solid)
    if not n: return None
    size = np.bincount(lb.ravel()); size[0] = 0; good = size > max(.06 * size.max(), 60); solid = good[lb]
    if not solid.any(): return None
    f = ni.gaussian_filter(np.where(solid, np.maximum(f, .5), np.minimum(f, .49)), .8); skin = solid & ~ni.binary_erosion(solid, border_value=1) & (gz > base - .05); g = np.stack(np.gradient(ni.gaussian_filter(f, 1.)), -1)[skin]; m = np.linalg.norm(g, axis=1, keepdims=True); n_ = -g / np.maximum(m, 1e-6); at = P.reshape(*N, 3)[skin] + n_ * np.clip((f[skin][:, None] - .5) / np.maximum(m, 1e-3), -1, 1) * e
    return (at, n_, e) if len(at) > 60 else None          # (from the photos' water line up. The app draws splats over the painted sea, whatever lies deeper: one photographed at lower water is seen, and looks right where it was; raised to the scene's sea it floated in the air)


def coloured(r, use, G):          # each of its cubes' colour, from the photo that sees it best
    at, n, e = G; col, wt = np.zeros((len(use), len(at), 3)), np.zeros((len(use), len(at)))
    for k, v in enumerate(use):
        i = v["i"]; ray = at - E.C[i]; q = ray @ E.R[i].T; cos = -(n * ray).sum(1) / np.linalg.norm(ray, axis=1); u, w = q[:, 0] / q[:, 2] * F + W / 2, q[:, 1] / q[:, 2] * F + H / 2; y0, y1, x0, x1 = v["box"]; a_, b_ = np.floor(u).astype(int) - x0, np.floor(w).astype(int) - y0; ok = (a_ >= 0) & (b_ >= 0) & (a_ < x1 - x0) & (b_ < y1 - y0) & (u >= 1) & (w >= 1) & (u < W - 1) & (w < H - 1); o = np.zeros(len(at), bool); o[ok] = (cv2.erode(v["o"].astype(np.uint8), k3) if v["n"] > 150 else v["o"])[b_[ok], a_[ok]] > 0
        c = max(1.7 * e * F / v["d"], 1.); key = (np.floor(u / c).astype(np.int64) + 5000) * 100000 + np.floor(w / c).astype(np.int64) + 5000; _, inv = np.unique(key, return_inverse=True); inv = inv.ravel(); first = np.full(inv.max() + 1, np.inf); np.minimum.at(first, inv, q[:, 2]); see = o & (q[:, 2] < first[inv] + 3 * e)          # (what stands in front of it is seen, not it)
        col[k] = pixels(i, at, e); wt[k] = see * np.clip((cos - .08) / .35, 0, 1) ** 2; lum = col[k].mean(1); q = wt[k] > .1
        if q.sum() > 30: wt[k] *= lum < np.percentile(lum[q], 35) + 45          # (foam on it, or beside it)
    for k in range(1, len(use)):          # the others are brought to the first one's colours, where both see the rock
        b = (wt[0] > .1) & (wt[k] > .1); m = [np.median(col[q][b if b.sum() > 60 else wt[q] > .1], 0) if (b.sum() > 60 or (wt[q] > .1).sum() > 20) else None for q in (0, k)]
        if m[0] is not None and m[1] is not None: col[k] *= np.clip((m[0] + 4) / (m[1] + 4), .4, 2.)
    p_ = wt * (.12 ** np.arange(len(use)))[:, None]; s = p_.sum(0); has = s > 1e-5
    if has.sum() < 30: return None
    K = (col * p_[..., None]).sum(0) / np.maximum(s, 1e-9)[:, None]
    if not has.all():          # a side that no photo shows: the other side's, as in a mirror, a little darker (made up)
        to = E.C[use[0]["i"]][:2] - r["mid"][:2]; to = to / np.linalg.norm(to); c = at[has][:, :2].mean(0); m = at[~has].copy(); m[:, :2] -= 2 * np.outer((m[:, :2] - c) @ to, to); K[~has] = K[has][cKDTree(at[has]).query(m)[1]] * .88
    K[:, 2] -= np.maximum(K[:, 2] - K[:, :2].mean(1) - 8, 0) * .8; K[:, 1] -= np.maximum(K[:, 1] - (K[:, 0] + K[:, 2]) / 2 + 1, 0) * .9; return K, has.mean()          # (wet rock mirrors the sky, and evening out the photos' colours makes that bluer still)


OUT = []; LIGHT = []
for r in rock:
    full = .75 * np.percentile([v["area"] for v in r["ok"]], 80); dry = np.percentile([v["tone"] for v in r["ok"]], 30); V = sorted(r["ok"], key=lambda v: (v["cut"], v["d"] / min(v["area"] / full, 1) ** 1.5 * (1 + 3 * v["foam"] + max(v["tone"] - dry, 0) / 6)))          # (near, showing most of it, and no wave running over it: a film of water makes it pale)
    lab = np.median([v["lab"] for v in r["ok"]], 0); V = [v for v in V if abs(v["lab"][0] - lab[0]) < 13 and np.abs(v["lab"][1:] - lab[1:]).max() < 6.5] or V          # (one that shows it in another colour than most: beach or bushes in front of it)
    use, way = [], lambda v: np.arctan2(*(E.C[v["i"]] - r["mid"])[:2])
    for v in V:          # the nearest, and those that see it from another side
        if len(use) < 6 and all(abs((way(v) - way(o) + np.pi) % (2 * np.pi) - np.pi) > np.radians(20) for o in use): use.append(v)
    for coarse in (1., 1.7):          # (the computer's, and the phone's)
        G = carved(r, coarse); C = coloured(r, use, G) if G is not None else None
        if C is None: r["why"] = r["why"] or ("no shape that half of its photos agree on" if G is None else "no photo sees its shape"); continue
        at, n, e = G; d = (at, C[0], (.74 * e) ** 2 * (np.eye(3) - n[:, :, None] * n[:, None, :]) + (.2 * e) ** 2 * n[:, :, None] * n[:, None, :])
        if coarse > 1: LIGHT.append(d)
        else: r["d"] = d; r["at"] = at; r["from"] = [E.names[v["i"]][4:8] for v in use] + [f"{C[1]:.0%} seen, cubes of {e * 100:.1f} cm"]; OUT.append(r)
n_ = sum(len(r["d"][0]) for r in OUT); print(f"{n_:,} splats for {len(OUT)} rocks" + "".join(f"\n   {r['mid'][0]:.0f},{r['mid'][1]:.0f}: {len(r['d'][0]):,} from {', '.join(r['from'])}" for r in OUT[:40]) + f"\n  {time.time() - t0:.0f} s", flush=True)
def written(D, path):
    if not D: np.zeros((0, 32), np.uint8).tofile(path); return
    P_, K_, V_ = (np.concatenate([d[k] for d in D]) for k in range(3)); cfg = visitor.load.__globals__["json"].load(open(f"{visitor.WORK}/scenes.json"))[a.scene]; h_ = np.radians(cfg["heading"]); Rv = np.array([[np.cos(h_), 0, np.sin(h_)], [0, 1, 0], [-np.sin(h_), 0, np.cos(h_)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]); kf = .8 / cfg["diameter"]; w, Q = np.linalg.eigh(V_); Q[np.linalg.det(Q) < 0, :, 0] *= -1; sc = np.sqrt(np.maximum(w, 1e-10)); qt = Rotation.from_matrix(Rv @ Q).as_quat()[:, [3, 0, 1, 2]]; b = np.zeros((len(P_), 32), np.uint8); b[:, :12] = (P_ @ Rv.T * kf).astype("<f4").view(np.uint8).reshape(-1, 12); b[:, 12:24] = (sc * kf).astype("<f4").view(np.uint8).reshape(-1, 12); b[:, 24:27] = K_.round().clip(0, 255); b[:, 27] = 245; b[:, 28:32] = (qt * 128 + 128).round().clip(0, 255); b.tofile(path)


written([r["d"] for r in OUT], a.out); written(LIGHT, a.out[:-6] + "_light.splat"); print(f"  {sum(len(d[0]) for d in LIGHT):,} for phones"); P_ = np.concatenate([r["at"] for r in OUT]) if OUT else np.zeros((0, 3))
if OUT and not a.dry:          # in every photo: neither water nor land there, rim and all
    for i in ids:
        m = M[i]; new = m.copy(); q = (P_ - E.C[i]) @ E.R[i].T; k = q[:, 2] > 1; u, v = (q[k, 0] / q[k, 2] * F + W / 2).astype(int), (q[k, 1] / q[k, 2] * F + H / 2).astype(int); k = (u >= 0) & (v >= 0) & (u < W) & (v < H)
        if k.sum() < 10: continue
        h = np.zeros((H, W), np.uint8); h[v[k], u[k]] = 1; h = cv2.morphologyEx(h, cv2.MORPH_CLOSE, k3); new[(cv2.dilate(h, el(3)) > 0) & (m != 1)] = 3
        for r in OUT:
            for s in r["V"]:
                if s["i"] == i: y0, y1, x0, x1 = s["box"]; c = new[y0:y1, x0:x1]; c[(cv2.dilate(s["o"].astype(np.uint8), el(3)) > 0) & (c != 1)] = 3
        cv2.imwrite(f"{E.D}/shore_mask/{E.names[i]}.png", new)
if a.pic and ROCKS:
    pick = OUT[:40] + [r for r in rock if "d" not in r][:4] + [r for r in ROCKS if r["why"]][:12]; pair = {id(r): ((r["ok"] or r["V"])[:1] + (r["ok"] or r["V"])[-1:]) for r in pick}; need = sorted({v["i"] for p in pair.values() for v in p}); T = []
    with ThreadPoolExecutor(6) as ex: im_ = dict(zip(need, ex.map(E.photo, need)))
    for r in pick:
        row = []
        for v in pair[id(r)]:
            y0, y1, x0, x1 = v["box"]; i = v["i"]; im = im_[i][y0:y1, x0:x1]; s = 200 / max(im.shape[:2]); t = im.copy(); t[v["got"]] = t[v["got"]] * .6 + np.array([60, 220, 60]) * .4; f = lambda q: cv2.resize(q, (max(int(q.shape[1] * s), 1), max(int(q.shape[0] * s), 1)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC); t, im = f(t), f(im); c, _ = cv2.findContours(cv2.resize(v["o"].astype(np.uint8), (t.shape[1], t.shape[0]), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(t, c, -1, (0, 255, 255), 1); put = [im, t]
            if "d" in r:
                p, k, C = r["d"]; o, th, *_ = visitor.draw(np.ascontiguousarray(p), np.ascontiguousarray(C.reshape(-1, 9)[:, [0, 1, 2, 4, 5, 8]]), np.full(len(p), .96), np.ascontiguousarray(k), np.ones(len(p), bool), E.R[i].astype(float), np.ascontiguousarray(-E.R[i].astype(float) @ E.C[i]), F * s, (W / 2 - x0) * s, (H / 2 - y0) * s, im.shape[1], im.shape[0], .3, 0.); o = np.asarray(o, float); o = o if o.max() > 2 else o * 255; put.append(np.clip(o[..., ::-1] + np.asarray(th)[..., None] * np.array([150, 105, 60.]), 0, 255).astype(np.uint8))
            else: put.append(np.zeros((10, 10, 3), np.uint8))
            for q in put: p_ = np.zeros((200, 200, 3), np.uint8); p_[:q.shape[0], :q.shape[1]] = q[:200, :200]; row.append(p_)
            cv2.putText(row[-2], f"{E.names[i][4:8]} {v['d']:.0f} m", (4, 194), 0, .42, (255, 255, 255), 1)
        row += [np.zeros((200, 200, 3), np.uint8)] * (6 - len(row))
        for up_ in (4, 14, 30):          # and from where a visitor can stand
            if "d" not in r: row.append(np.zeros((200, 200, 3), np.uint8)); continue
            p, k, C = r["d"]; m_ = r["mid"]; e_ = np.array([*(m_[:2] / np.hypot(*m_[:2]) * min(AROUND, np.hypot(*m_[:2]) - 3)), up_ * 1.]); R0, t0_, *_ = visitor.camera(e_, m_, 200, 200); fz = 100 / (max(r["w"], r["wide"]) * .75) * np.linalg.norm(e_ - m_); o, th, *_ = visitor.draw(np.ascontiguousarray(p), np.ascontiguousarray(C.reshape(-1, 9)[:, [0, 1, 2, 4, 5, 8]]), np.full(len(p), .96), np.ascontiguousarray(k), np.ones(len(p), bool), np.ascontiguousarray(R0), np.ascontiguousarray(t0_), fz, 100., 100., 200, 200, .3, 0.); o = np.asarray(o, float); o = o if o.max() > 2 else o * 255; row.append(np.clip(o[..., ::-1] + np.asarray(th)[..., None] * np.array([150, 140, 110.]), 0, 255).astype(np.uint8)); cv2.putText(row[-1], f"visitor {np.linalg.norm(e_ - m_):.0f} m, {up_} up", (4, 194), 0, .42, (255, 255, 255), 1)
        c = np.hstack(row); l = f"{'ROCK' if not r['why'] else r['why']} {r['mid'][0]:.0f},{r['mid'][1]:.0f} {r['w']:.1f} m"; [cv2.putText(c, l, (4, 14), 0, .46, *v) for v in (((0, 0, 0), 3), ((0, 255, 255) if not r["why"] else (200, 200, 200), 1))]; T.append(c)
    cv2.imwrite(a.pic, np.vstack(T), [1, 88]); print(f"-> {a.pic}; {time.time() - t0:.0f} s")

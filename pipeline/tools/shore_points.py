"""shore_points.py <scene> <out.npz> [--reach 450] [--slope .0011] [--least .06] [--over .12] [--from 20]
The rocks on the shore and in the sea as measured in the photos (stereo_full, every photo), as starting points for a training: only what shore_mask.py calls land, where at least --agree photos agree on the surface to 1.2% and no more
photos look through it, and that stands over the sea. One averaged point per cube, whose side grows with the distance from where visitors stand (--slope a metre, never under --least).
What that leaves open gets a second look (--second): those photos were only compared with others that look the same way, and a hilltop is seen from its two sides. There a place counts when any photo at all, from whatever side, measured it at the same spot
(to 2%, half a metre at most), and no more than half as many look through it, with 35 cm to spare all round: past the edge of a crest a photo from the other side sees the beach behind. On Pircas de Amaro's hill four photos agreed to 10 cm and had all been dropped; the gap closer then made up a surface a metre too low.
At the end every photo is asked about every point: what two photos look through, and as many as measured it, was a slip of a few look-alike photos (four photos that all look the same way had agreed on a dark clump hanging over the sea). Water behind a point only counts when the point is more than
2 m over the sea, or white: the swell covers low rocks in one photo and not in the next.
Bare white sand has nothing to measure by: two photos in a row agreed on a slope a metre too high at Pozo de Agua Dulce, ten others put it 2 to 4 m farther off, each by another amount, and none by the 5% that counts as looking through. So 2.5% farther is an objection too; what has four and three times as many as measured it goes (specks hung before the quarry's dark wall).
p: metres east, north, up of the scene's centre; k: colours; n: the surface's direction; c: how many measurements; s: the cube's side; v: in how many photos it was measured."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from shore_lib import Shore, agree, below, ground
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("out"); ap.add_argument("--reach", type=float, default=450); ap.add_argument("--from", dest="near", type=float, default=20); ap.add_argument("--slope", type=float, default=.0011); ap.add_argument("--least", type=float, default=.06); ap.add_argument("--over", type=float, default=.12); ap.add_argument("--agree", type=int, default=2); ap.add_argument("--tol", type=float, default=.012); ap.add_argument("--second", type=float, default=130, help="metres from the middle up to which gaps get the second look; 0: none"); ap.add_argument("--beside", help="the near ground's points (near_ground.py), which these begin round: a line of sight can't pass under it either"); ap.add_argument("--gains"); ap.add_argument("--not", dest="without", default=""); ap.add_argument("--wrong", default="", help="boxes 'e0,e1,n0,n1,u0,u1;...': what was measured in them is a slip and goes. A piece of one thing matched at the distance of another by a few look-alike photos: at Pirca del Chango Amaro a sheet of a boat's bow hung behind a sign's upper edge, 3 m long, 2.6 m over the gravel (28 Dec 2026)"); a = ap.parse_args(); t0 = time.time()
E = Shore(a.scene); no = set(a.without.split(",")); ids = [i for i in E.have if E.names[i] not in no]; G = json.load(open(a.gains)) if a.gains else None; G = dict(zip(G["names"], G["rgb"])) if G else {}; Z = E.depths(ids); F, W, H, X, Y = E.F, E.W, E.H, E.X, E.Y
dec = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4); enc = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - .055)


def cubes(P):          # which cube each point falls into, and the cube's side
    side = np.maximum(a.slope * np.hypot(P[:, 0], P[:, 1]), a.least); lev = np.round(np.log2(side / a.least) * 2).clip(0); s = a.least * 2 ** (lev / 2); q = np.floor(P / s[:, None]).astype(np.int64); return (((q[:, 0] + 32768) << 40) | ((q[:, 1] + 32768) << 24) | ((q[:, 2] + 32768) << 8) | lev.astype(np.int64)), s          # (no two cubes alike)


def one(q):
    i, (A, T) = q; d = Z[i]; m_ = E.mask(i); ker = np.ones((3, 3), np.uint8); lo, hi = cv2.erode(d, ker), cv2.dilate(d, ker); land = cv2.erode((m_ == 0).astype(np.uint8), ker) > 0
    P = np.stack([X * d, Y * d, d], -1).astype(np.float64) @ E.R[i] + E.C[i]; gx, gy = cv2.Sobel(P, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(P, cv2.CV_64F, 0, 1, ksize=3); n = np.cross(gx, gy); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12; n *= np.sign(((E.C[i] - P) * n).sum(-1, keepdims=True)); r = np.hypot(P[..., 0], P[..., 1]); up = E.over(P)
    ok = land & (d > 0) & (lo > 0) & (hi - lo < .05 * d) & ((A >= a.agree) & (A >= T) | (A < a.agree) & (T == 0) & (hi - lo < .025 * d)) & (r > a.near) & (r < a.reach) & (up > a.over); im = E.crests(i, m_)[..., ::-1]; col = im[ok].astype(np.float64)
    if E.names[i] in G: col = enc(dec(col / 255) * np.array(G[E.names[i]])).clip(0, 1) * 255
    more = None; loose = land & (d > 0) & (lo > 0) & (hi - lo < .05 * d) & ~ok & (r > a.near) & (r < min(a.reach, a.second)) & (up > a.over)
    if loose.sum() > 50:
        c2 = im[loose].astype(np.float64); c2 = enc(dec(c2 / 255) * np.array(G[E.names[i]])).clip(0, 1) * 255 if E.names[i] in G else c2; P2, n2, w2 = P[loose], n[loose], 1 / d[loose].astype(np.float64) ** 2; h, s = cubes(P2); u, inv, cnt = np.unique(h, return_inverse=True, return_counts=True); inv = inv.ravel(); W_ = np.bincount(inv, w2); mean = lambda V: np.stack([np.bincount(inv, V[:, k] * w2) for k in range(3)], 1) / W_[:, None]; more = (u, mean(P2).astype(np.float32), mean(c2).astype(np.float32), mean(n2).astype(np.float32), W_.astype(np.float32), cnt.astype(np.int32), (np.bincount(inv, s) / cnt).astype(np.float32), np.full(len(u), i, np.int32))
    MORE.append(more)
    if not ok.any(): return None
    P, n, w = P[ok], n[ok], 1 / d[ok].astype(np.float64) ** 2 * np.where(A[ok] >= a.agree, 1, .05); h, s = cubes(P); u, inv, cnt = np.unique(h, return_inverse=True, return_counts=True); inv = inv.ravel(); W_ = np.bincount(inv, w); mean = lambda V: np.stack([np.bincount(inv, V[:, k] * w) for k in range(3)], 1) / W_[:, None]          # (one point per cube and photo: all measurements at once took 16 GB)
    return u, mean(P).astype(np.float32), mean(col).astype(np.float32), mean(n).astype(np.float32), W_.astype(np.float32), cnt.astype(np.int32), (np.bincount(inv, s) / cnt).astype(np.float32), np.bincount(inv, A[ok] >= a.agree).astype(np.int32)


L = []; MORE = []
for k in range(0, len(ids), 8):
    B = [(i, E.count(i, Z, ids, a.tol)) for i in ids[k:k + 8]]
    with ThreadPoolExecutor(6) as ex: L += [q for q in ex.map(one, B) if q is not None]
    B = None
h, P, K, N, w, n_, s, g_ = (np.concatenate([q[k] for q in L]) for k in range(8)); print(f"{n_.sum() / 1e6:.1f}M agreeing measurements from {len(L)} photos; {time.time() - t0:.0f} s"); del L
_, inv, nv = np.unique(h, return_inverse=True, return_counts=True); inv = inv.ravel(); W_ = np.bincount(inv, w); mean = lambda V: np.stack([np.bincount(inv, V[:, k] * w) for k in range(3)], 1) / W_[:, None]; p, k, n = mean(P), mean(K), mean(N); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9; cnt = np.bincount(inv, n_).astype(np.int64); firm = (np.bincount(inv, g_) >= 3) & (nv >= 2); g = firm | (cnt >= 4); sz = np.bincount(inv, s) / nv
from scipy.spatial import cKDTree          # a point alone, or of another colour than all round it, is a slip
ix = np.flatnonzero(g); tr = cKDTree(p[ix]); dd, nn = tr.query(p[ix], k=12, workers=6); med = np.median(k[ix][nn], 1); dev = np.abs(k[ix] - med).max(1); mad = np.median(np.abs(k[ix][nn] - med[:, None]).max(2), 1); bad = (dd[:, 6] > 3.2 * sz[ix]) | (dev > np.maximum(4 * mad, 60)); g[ix[bad]] = False


def ask(j, P, own=None, high=None):          # each photo about all of them: measured there too (1), or looked through (-1, and as an objection already when it's 2.5% farther there and 12 cm round it: at something farther, water or sky, and nothing nearer within 35 cm of the line of sight). own: the photo a point came from; high: the points for which water behind them counts
    M_ = E.mask(j); e_ = np.where((Z[j] > 0) & (M_ == 0), Z[j], 1e6).astype(np.float32); LEV = (3, 6, 12, 24, 48); free = [cv2.erode(e_, np.ones((2 * q + 1, 2 * q + 1), np.uint8)) for q in (1,) + LEV]
    x = (P - E.C[j]) @ E.R[j].T; z_ = x[:, 2]; o = np.zeros(len(P), np.int8); t_ = np.zeros(len(P), bool); v_ = np.flatnonzero(z_ > 2); x_, y_ = (x[v_, 0] / z_[v_] * F + W / 2).astype(int), (x[v_, 1] / z_[v_] * F + H / 2).astype(int); ok = (x_ >= 0) & (y_ >= 0) & (x_ < W) & (y_ < H)
    if own is not None: ok &= own[v_] != j
    v_ = v_[ok]; e = Z[j][y_[ok], x_[ok]]; m_ = M_[y_[ok], x_[ok]]; z_ = z_[v_]; lv = np.searchsorted(LEV[:-1], .35 / z_ * F); near = np.choose(lv, [q[y_[ok], x_[ok]] for q in free[1:]]); close = np.choose(np.searchsorted((1,) + LEV[:-1], .12 / z_ * F), [q[y_[ok], x_[ok]] for q in free]); past = (m_ == 1) | (m_ == 0) & (e > 0) | (m_ == 2) & (True if high is None else high[v_])
    o[v_] = np.where((m_ == 0) & (e > 0) & (np.abs(e - z_) < np.minimum(.02 * z_, .5)), 1, np.where(past & (near > 1.05 * z_), -1, 0)); t_[v_] = (m_ == 0) & (e > 1.025 * z_) & (close > 1.012 * z_) & (o[v_] != 1); return o, t_


MORE = [m for m in MORE if m is not None]
if MORE:
    h2, P2, K2, N2, w2, m2, s2, i2 = (np.concatenate([q[k] for q in MORE]) for k in range(8)); fx = np.flatnonzero(g & firm); far = cKDTree(p[fx]).query(P2, distance_upper_bound=12, workers=6)[0]; q = (far > 1.6 * s2) & np.isfinite(far); h2, P2, K2, N2, w2, m2, s2, i2 = (v[q] for v in (h2, P2, K2, N2, w2, m2, s2, i2)); A2, T2 = np.zeros(len(P2), np.int32), np.zeros(len(P2), np.int32)
    with ThreadPoolExecutor(6) as ex:
        for o, _ in ex.map(lambda j: ask(j, P2, i2), ids): A2 += o > 0; T2 += o < 0
    q = (A2 >= 1) & (2 * T2 <= A2); print(f"in the gaps: {len(q):,} places of single photos looked at again, {q.sum():,} of them borne out by another photo ({(A2[q] >= 2).mean() if q.any() else 0:.0%} by two or more); {time.time() - t0:.0f} s"); h2, P2, K2, N2, w2, m2, s2, A2 = (v[q] for v in (h2, P2, K2, N2, w2, m2, s2, A2))
    if len(h2) > 50:
        _, inv, nv2 = np.unique(h2, return_inverse=True, return_counts=True); inv = inv.ravel(); W_ = np.bincount(inv, w2); mean = lambda V: np.stack([np.bincount(inv, V[:, k] * w2) for k in range(3)], 1) / W_[:, None]; p2, k2, n2 = mean(P2), mean(K2), mean(N2); n2 /= np.linalg.norm(n2, axis=1, keepdims=True) + 1e-9; c2, z2 = np.bincount(inv, m2).astype(np.int64), np.bincount(inv, s2) / nv2; f2 = np.bincount(inv, A2) / nv2 >= 1.5; nb_ = cKDTree(np.concatenate([p2, p[fx]])); dd, nn = nb_.query(p2, k=9, workers=6); al = np.concatenate([k2, k[fx]]); med = np.median(al[nn], 1); good = (dd[:, 6] < 3.2 * z2) & (np.abs(k2 - med).max(1) < np.maximum(4 * np.median(np.abs(al[nn] - med[:, None]).max(2), 1), 60)); print(f"  -> {good.sum():,} points in them, {len(good) - good.sum():,} more were alone or of an odd colour")
        p, k, n, cnt, sz, nv = (np.concatenate([u_, v_[good]]) for u_, v_ in ((p, p2), (k, k2), (n, n2), (cnt, c2), (sz, z2), (nv, nv2))); firm = np.concatenate([firm, np.ones(good.sum(), bool)]); g = np.concatenate([g, np.ones(good.sum(), bool)])
# what no other photo's depth bears out nor denies: only to close gaps, near firm points but not among them, and not alone
fx = np.flatnonzero(g & firm); lx = np.flatnonzero(g & ~firm); tf = cKDTree(p[fx]); d1 = tf.query(p[lx], distance_upper_bound=6, workers=6)[0]; keep = (d1 > 2.2 * sz[lx]) & (d1 < 2.5 + .02 * np.hypot(p[lx, 0], p[lx, 1])); lx2 = lx[keep]; g[lx] = False
if len(lx2) > 20: q9 = cKDTree(p[lx2]).query(p[lx2], k=9, workers=6)[0][:, -1]; g[lx2[q9 < 3.5 * sz[lx2]]] = True
ix = np.flatnonzero(g); A3, T3, S3 = (np.zeros(len(ix), np.int32) for _ in range(3)); high = E.over(p[ix]) > 2; high |= (k[ix].min(1) > 165) & (k[ix].max(1) - k[ix].min(1) < 30)          # (white and low is surf rather than rock: a few photos in a row had measured the foam along Aguada Panucillo's beach)
with ThreadPoolExecutor(6) as ex:
    for o, t_ in ex.map(lambda j: ask(j, p[ix], None, high), ids): A3 += o > 0; T3 += o < 0; S3 += t_
q = (T3 >= 2) & (T3 >= A3); q2 = (S3 >= 4) & (S3 >= 3 * A3) & ~q; g[ix[q | q2]] = False; print(f"{q.sum():,} points that as many photos look through as measured them, {q2.sum():,} that three times as many put farther off: left out; {time.time() - t0:.0f} s")
# nor what a photo could only have seen through the ground: on Ña María's plain photos from 1 m up gave their own foreground a depth far behind it, a floor 5 to 20 m down that nothing contradicts, because the true ground stands before it in every photo.
# Only what one or two photos measured, and only if the line of sight runs under the ground that three and more measured for a quarter of its way: a cove behind an edge, which only photos from high up look into, stays
ix = np.flatnonzero(g & (nv <= 2)); sure = g & (nv >= 3); B = int(np.hypot(p[g, 0], p[g, 1]).max()) + 4 if g.any() else 0; on, under = np.zeros(len(ix), np.int32), np.zeros(len(ix), np.int32)
if len(ix) and sure.sum() > 100:
    T = ground(p[sure], nv[sure], B); P = p[ix].astype(np.float64)
    if a.beside: b_ = np.load(a.beside)["p"].astype(float); b_ = b_[np.hypot(b_[:, 0], b_[:, 1]) < min(40, B - 2)]; T = np.where(T > -1e8, T, ground(b_, np.ones(len(b_)), B))

    def own(j):          # the points this photo measured
        x = (P - E.C[j]) @ E.R[j].T; k = np.flatnonzero(x[:, 2] > 2); u, w = (x[k, 0] / x[k, 2] * F + W / 2).astype(int), (x[k, 1] / x[k, 2] * F + H / 2).astype(int); ok = (u >= 0) & (w >= 0) & (u < W) & (w < H); k = k[ok]; e = Z[j][w[ok], u[ok]]; return k[(e > 0) & (np.abs(e - x[k, 2]) < np.minimum(.02 * x[k, 2], .5))]
    with ThreadPoolExecutor(6) as ex:
        for j, m_ in zip(ids, ex.map(own, ids)):
            if len(m_): on[m_] += 1; under[m_] += below(P[m_], E.C[j], T, B, .8, .015) >= np.maximum(3, .25 * np.linalg.norm(P[m_] - E.C[j], axis=1))
q = (on > 0) & (under == on); g[ix[q]] = False; print(f"{q.sum():,} points that a photo could only have seen through the ground: left out; {time.time() - t0:.0f} s")
for b in filter(None, a.wrong.split(";")): c_ = np.array([float(v) for v in b.split(",")]).reshape(3, 2); q = g & ((p >= c_[:, 0]) & (p <= c_[:, 1])).all(1); g &= ~q; print(f"{q.sum()} points in {b} left out as wrong (scenes.json)")
np.savez(a.out, p=p[g].astype(np.float32), k=k[g].astype(np.float32), n=n[g].astype(np.float32), c=cnt[g], s=sz[g].astype(np.float32), v=np.minimum(nv[g], 255).astype(np.uint8), firm=firm[g]); d = np.hypot(p[g, 0], p[g, 1]); print(f"{bad.mean():.1%} left out as slips -> {g.sum():,} points, {(g & ~firm).sum():,} of them in gaps, from one photo:", ", ".join(f"{lo}-{hi} m {((d >= lo) & (d < hi)).sum() / 1e3:.0f}k" for lo, hi in ((20, 40), (40, 60), (60, 90), (90, 130), (130, 180), (180, 260), (260, 450))), f"; {time.time() - t0:.0f} s")

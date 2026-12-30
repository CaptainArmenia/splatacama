"""sky_scraps.py <scene> <in.splat> [out.splat] [--also light.splat light_out.splat] [--like 45] [--photos 2] [--to 150]   scraps of sky among the splats
Between two rocks, or over a saddle, some photos show the sky and others the ground behind. Where the sky was taken for land for a few pixels, the training put up a small sheet in the sky's colour: from the photos' side nobody can tell it from the sky, from above it is a white patch on the ground
(first pirca of Ña María, 29 Dec 2026: 40 cm of pure white, 16 m from the middle). By colour alone such scraps can't be told from pale stones and lichen (near/far/pale.py). By the photos they can: a stone is never where a photo looks through to open sky. So a splat goes when, in at least --photos photos, its middle lies well inside
the open sky, in that sky's colour (within --like levels), and more photos say so than have measured something right there. Without an out file it only lists them.
--any 4 (0: not): splats of ANY colour go as well, when at least so many photos look past them to open sky that is as bright as the sky is there (a twig is not), and three times as many as have measured something there. shore_stand.py had taken the flat top of a rock 31 m off for plain and stood two tufts on it: brown lumps
in the sky at the second pirca (29 Dec 2026). Where such splats are the only ground there is (a gap between two rocks at the first pirca, closed half a metre too high), they aren't taken away, which would leave a hole seen from above, but let down to the skyline those photos show.
--made e,n,r (several): the near ground, made from close photos and checked by its own steps: there only the sky's own colour goes. That gap, let down, showed the rock face behind it that nobody ever photographed."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
from shore_lib import Shore
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("src"); ap.add_argument("out", nargs="?"); ap.add_argument("--also", nargs=2); ap.add_argument("--like", type=float, default=45); ap.add_argument("--photos", type=int, default=2); ap.add_argument("--to", type=float, default=150); ap.add_argument("--room", type=int, default=5, help="pixels the middle must lie inside the sky"); ap.add_argument("--any", type=int, default=4, help="photos that must look past a splat of any colour; 0: only the sky's own colour"); ap.add_argument("--made", action="append", default=[], help="e,n,r: the near ground, where splats of other colours stay"); a = ap.parse_args(); t0 = time.time()
E = Shore(a.scene); L = []
for i in E.have[::max(len(E.have) // 24, 1)]:          # how dark the sky gets here: whatever is darker can't be a scrap of it
    m = E.mask(i) == 1
    if m.mean() > .02: L.append(np.median(E.photo(i)[m].mean(1)))
if not L: print("no photo shows the sky"); sys.exit(0)
LOW = np.percentile(L, 10) - a.like; print(f"the sky's brightness in {len(L)} photos: {min(L):.0f} to {max(L):.0f}; looked at: splats over {LOW:.0f}"); FILES = [(a.src, a.out)] + ([tuple(a.also)] if a.also else []); G, J, Q, K, ALL = [], [], [], [], []; HALF = .15; SKY = {}


def clear(i):          # how many pixels inside the open sky every pixel of a photo lies (outside: minus), and the sky's brightness in it
    if i not in SKY:
        m = (E.mask(i) == 1).astype(np.uint8); SKY[i] = None if m.mean() < .02 else ((cv2.distanceTransform(np.pad(m, 1, constant_values=1), cv2.DIST_L2, 3)[1:-1, 1:-1] - cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)).clip(-30, 30).astype(np.int8), float(np.median(E.photo(i)[::4, ::4][m[::4, ::4] > 0].mean(1))))
    return SKY[i]


def past(q):          # which of these places may stand in the sky of --any photos: by cells
    key = np.floor(q / (2 * HALF)).astype(np.int32); u, inv = np.unique(key, axis=0, return_inverse=True); u = (u + .5) * 2 * HALF; n = np.zeros(len(u), np.int32)
    for i in E.have:
        if clear(i) is None: continue
        x = (u - E.C[i]) @ E.R[i].T; k = np.flatnonzero(x[:, 2] > 1.5); w, v = x[k, 0] / x[k, 2] * E.F + E.W / 2, x[k, 1] / x[k, 2] * E.F + E.H / 2; ok = (w >= 0) & (v >= 0) & (w < E.W) & (v < E.H); k, w, v = k[ok], w[ok].astype(int), v[ok].astype(int); n[k] += clear(i)[0][v, w] > np.maximum(a.room - 1.75 * HALF * E.F / x[k, 2], -29)
    return (n >= a.any)[inv.ravel()]


for f, _ in FILES:
    g = visitor.load(a.scene, f); q = np.asarray(g["enu"], np.float64); c = np.asarray(g["rgb"], np.float32); c = c * 255 if c.max() <= 1.5 else c; j = np.hypot(q[:, 0], q[:, 1]) < a.to; pale = c.mean(1) > LOW
    if a.any: j[j] = pale[j] | past(q[j])
    else: j &= pale
    j = np.flatnonzero(j); s = np.sort(g["sig"], 1); ALL.append((q.astype(np.float32), (np.minimum(s[:, 1] * s[:, 2] * 6.3, .05) * (g["opacity"] > .4)).astype(np.float32))); G.append(g["b"]); J.append(j); Q.append(q[j]); K.append(c[j]); del g, q, c, s
A = np.cumsum([0] + [len(q) for q in Q]); q, c = np.concatenate(Q), np.concatenate(K); hit, open_, land, bare = (np.zeros(len(q), np.int32) for _ in range(4)); pale = c.mean(1) > LOW; fall = np.zeros(len(q), np.float32)
for i in E.have:          # one photo after the other: 300 of them at once are 5 GB
    x = (q - E.C[i]) @ E.R[i].T; k = np.flatnonzero(x[:, 2] > 1.5); u, v = x[k, 0] / x[k, 2] * E.F + E.W / 2, x[k, 1] / x[k, 2] * E.F + E.H / 2; ok = (u >= 6) & (v >= 6) & (u < E.W - 6) & (v < E.H - 6); k, u, v = k[ok], u[ok].astype(int), v[ok].astype(int)
    if not len(k): continue
    m = E.mask(i); d = E.depths([i])[i][v, u]; land[k] += (m[v, u] == 0) & (d > 0) & (np.abs(d - x[k, 2]) < .02 * x[k, 2]); s = cv2.erode((m == 1).astype(np.uint8), np.ones((2 * a.room + 1,) * 2, np.uint8), borderValue=1)[v, u] > 0
    if s.any():
        o = E.photo(i)[v[s], u[s], ::-1].astype(np.float32); open_[k] += s; hit[k[s]] += np.abs(o - c[k[s]]).max(1) < a.like
        if a.any and clear(i) is not None:
            w = o.mean(1) > clear(i)[1] - a.like; bare[k[s]] += w; r = np.where(m == 1, 10 ** 6, np.arange(E.H)[:, None]); r = np.minimum.accumulate(r[::-1], 0)[::-1][v[s][w], u[s][w]]; down = np.where(r < 10 ** 6, r - v[s][w] + 1, 0) / E.F * x[k[s][w], 2]          # (metres down to where this photo shows land)
            fall[k[s][w]] = np.maximum(fall[k[s][w]], down)
BAD = pale & (hit >= a.photos) & (open_ > land); LUMP = ~BAD & (bare >= a.any) & (bare > 3 * land) if a.any else np.zeros(len(q), bool)
for o in a.made: m_ = [float(v) for v in o.split(",")]; LUMP &= np.hypot(q[:, 0] - m_[0], q[:, 1] - m_[1]) > m_[2]
BAD |= LUMP


for n, (f, out) in enumerate(FILES):
    w_ = slice(A[n], A[n + 1]); B = BAD[w_]; bad = J[n][B]; p, hits, lands = q[w_][B], open_[w_][B], land[w_][B]; print(f"{os.path.basename(f)}: {len(G[n]):,} splats, {len(B):,} looked at within {a.to:.0f} m; {len(bad):,} of them hang where photos look through to the sky, {LUMP[w_].sum():,} of these in another colour than the sky's ({time.time() - t0:.0f} s)")
    if len(bad):          # by places: 1 m cells that touch
        key = np.floor(p / 1.).astype(int); u, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel(); at = {tuple(k): i for i, k in enumerate(u)}; lab = -np.ones(len(u), int); m = 0
        for s in range(len(u)):
            if lab[s] >= 0: continue
            st = [s]; lab[s] = m
            while st:
                k = u[st.pop()]
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            t = at.get((k[0] + dx, k[1] + dy, k[2] + dz))
                            if t is not None and lab[t] < 0: lab[t] = m; st.append(t)
            m += 1
        L = lab[inv]; print(f"   {m} places; the largest:")
        for s in np.argsort(-np.bincount(L))[:18]: w = L == s; e = p[w]; print(f"   {w.sum():5d} at {e.mean(0).round(1).tolist()}, {np.hypot(*e.mean(0)[:2]):.0f} m off, {np.ptp(e, 0).round(1).tolist()} m; colour {np.median(G[n][bad[w], 24:27], 0).astype(int).tolist()}; sky in {np.median(hits[w]):.0f} photos, measured in {np.median(lands[w]):.0f}")
    # where they are all the ground there is, seen from above, they come down to the skyline instead
    lump = J[n][LUMP[w_]]; drop = fall[w_][LUMP[w_]]; keep = np.ones(len(G[n]), bool); keep[bad] = False; e, area = ALL[n]
    if len(lump):
        S = .25; low = e[lump, :2].min(0) - S; key = lambda v: (lambda t: t[:, 0] * 100003 + t[:, 1])(np.floor((v[:, :2] - low) / S).astype(np.int64)); kl = key(e[lump]); u, inv = np.unique(kl, return_inverse=True); inv = inv.ravel(); rest = np.full(len(u), 1e9); np.minimum.at(rest, inv, e[lump, 2] - drop); box = np.flatnonzero(keep & (e[:, :2] >= low).all(1) & (e[:, :2] <= e[lump, :2].max(0) + S).all(1)); kb = key(e[box]); at_ = np.searchsorted(u, kb).clip(0, len(u) - 1); ok = (u[at_] == kb) & (e[box, 2] < rest[at_] + .3) & (e[box, 2] > rest[at_] - .5); cover = np.bincount(at_[ok], area[box[ok]], len(u)); only = (cover < .5 * S * S)[inv]          # (ground right where they would come to rest: a rock face two metres below had passed for it, and a slit stayed open)
        print(f"   of those in another colour {(~only).sum():,} stand over other ground and go; {only.sum():,} are all the ground there is ({np.unique(kl[only]).size * S * S:.1f} m2) and come down by {np.median(drop[only]) if only.any() else 0:.2f} m (most {drop[only].max() if only.any() else 0:.2f})")
        if only.any():          # the file's own axes, found from what visitor.load() makes of them
            b = G[n]; f3 = b[:, :12].copy().view(np.float32).astype(np.float64); t = np.linspace(0, len(b) - 1, 4000).astype(int); M = np.linalg.lstsq(np.c_[f3[t], np.ones(len(t))], e[t].astype(np.float64), rcond=None)[0]; j_ = lump[only]; to = np.zeros((len(j_), 3)); to[:, 2] = -drop[only]; keep[j_] = True; b = b.copy(); b[j_, :12] = (f3[j_] + to @ np.linalg.inv(M[:3])).astype(np.float32).view(np.uint8).reshape(-1, 12); G[n] = b
    if out: G[n][keep].tofile(out + ".new"); os.replace(out + ".new", out); print("   ->", out, f"{keep.sum():,}")

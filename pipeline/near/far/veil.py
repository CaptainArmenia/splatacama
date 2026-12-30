"""veil.py <scene> <file.splat> <land version> [out.jpg] [--take <new.splat>] [--also <in.splat> <out.splat> ...] [--to 45] [--worse 1.5] [--photos 36]     sheets between the rails of a gate, the posts of a fence, the twigs of a bush
Comparing photos gives the gaps of anything thin the distance of the thing itself: the road seen through a gate is measured at the gate, and the training makes it solid there. From the photos' own places nobody sees that, for the sheet has the colours of what lies behind it. A visitor stands lower, and there is
road-coloured cloth hanging between the posts, or a grey veil before a car (Las Pircas, three gates, 29 Dec 2026).
The photos know: looked at from the other side of the gap, most of them measured what lies behind. A splat counts as a veil when three photos and more look through it, half as many again as measured something at its place, AND taking it out makes no photo's picture worse (drawn from the photos' places with it and without). A rail is looked through as well,
but without it the photos are missed by a lot, so it stays. So does what has nothing behind it, for that would leave a hole.
Listed: every veil larger than a hand, where it is, how many splats, and by how many grey levels the photos are missed more (+) or less (-) without it. LOOK at out.jpg: a photo, then what a visitor sees there before and after. Rails must still be there.
--take writes the file without them; --also does the same in other files of the scene (the phone's, the thinned ones), by the same places. Processor only: about a minute and 5 GB for eight million splats."""
import argparse, os, sys, time; os.environ.setdefault("NUMBA_NUM_THREADS", "6"); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools")); import cv2, numba, numpy as np, visitor, near_middle
from concurrent import futures
from scipy.spatial import cKDTree
from shore_lib import Shore
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("splat"); ap.add_argument("land"); ap.add_argument("out", nargs="?"); ap.add_argument("--take"); ap.add_argument("--also", nargs="*", default=[]); ap.add_argument("--to", type=float, default=45, help="metres from the middle"); ap.add_argument("--low", type=float, default=.25, help="metres above the painted ground that are left alone"); ap.add_argument("--worse", type=float, default=1.5, help="so many grey levels may a photo be missed more"); ap.add_argument("--photos", type=int, default=36); ap.add_argument("--box", type=float, default=.1); ap.add_argument("--most", type=int, default=12, help="how many are listed"); a = ap.parse_args(); t0 = time.time()
A = f"{visitor.WORK}/env2/app"; g = visitor.load(a.scene, a.splat); P, C6, O, K = (np.ascontiguousarray(g[k].astype(np.float64)) for k in ("enu", "cov6", "opacity", "rgb")); K = K / 255 if K.max() > 3 else K; ground = near_middle.painted(A, f"{visitor.site(a.scene)}_land_{a.land}"); E = Shore(a.scene)
draw = visitor.draw; say = lambda *s: print(*s, f"; {time.time() - t0:.0f} s", flush=True)


@numba.njit(parallel=True, cache=True)
def pairs(P, C6, O, K, keeps, Rs, ts, fl, cx, cy, W, H, Cs, Ts, seen, pu, pv):          # each photo's view with two choices of splats
    for q in numba.prange(2 * len(Rs)):
        j, w = q // 2, q % 2; r = draw(P, C6, O, K, keeps[w], Rs[j], ts[j], fl, cx, cy, W, H, .3, .01); Cs[j, w] = r[0]; Ts[j, w] = r[1]
        if w == 0: seen[j] = r[3]; pu[j] = r[4]; pv[j] = r[5]


# what stands there, in boxes of ten centimetres
r = np.hypot(P[:, 0], P[:, 1]); near = np.flatnonzero((r < a.to) & (O > .25)); near = near[P[near, 2] - ground(P[near, 0], P[near, 1]) > a.low]; key = np.floor(P[near] / a.box).astype(np.int64) + 5000; key = key[:, 0] * 10 ** 8 + key[:, 1] * 10 ** 4 + key[:, 2]; uq, own = np.unique(key, return_inverse=True); own = own.ravel(); n = len(uq); cnt = np.bincount(own, minlength=n); mid = np.stack([np.bincount(own, P[near, k], n) / cnt for k in range(3)], 1)
through, hit = np.zeros(n, np.int32), np.zeros(n, np.int32); ids = [i for i in E.have if np.linalg.norm(E.C[i][:2]) < a.to + 60]


def votes(i, d):
    x = (mid - E.C[i]) @ E.R[i].T; o = x[:, 2]; z = np.maximum(o, .1); u, v = x[:, 0] / z * E.F + E.W / 2, x[:, 1] / z * E.F + E.H / 2; k = np.flatnonzero((o > 2) & (o < 90) & (u > 5) & (v > 5) & (u < E.W - 5) & (v < E.H - 5)); m = cv2.erode((E.mask(i) != 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0; q = (v[k].astype(int), u[k].astype(int)); e, o = d[q], o[k]
    return k[m[q] | (e > 1.02 * o + .4)], k[(e > 0) & (np.abs(e - o) < .015 * o + .1)]


for b in range(0, len(ids), 24):
    Z = E.depths(ids[b:b + 24])
    with futures.ThreadPoolExecutor(6) as ex:
        for t, h in ex.map(lambda i: votes(i, Z[i]), ids[b:b + 24]): through[t] += 1; hit[h] += 1
    del Z
cand = (through >= 3) & (through >= 1.5 * hit); say(f"{a.scene}: {len(near):,} splats stand within {a.to:.0f} m, in {n:,} boxes; {cand.sum():,} of those are looked through")

# drawn from the places of the photos that look at them: with them, without
P32 = mid[cand]; left = np.ones(cand.sum()); cover = {}
for i in ids:
    x = (P32 - E.C[i]) @ E.R[i].T; z = np.maximum(x[:, 2], .1); u, v = x[:, 0] / z * E.F + E.W / 2, x[:, 1] / z * E.F + E.H / 2; cover[i] = (x[:, 2] > 3) & (x[:, 2] < 70) & (u > 8) & (v > 8) & (u < E.W - 8) & (v < E.H - 8), np.minimum(1., 20 / z)
pick = []
while len(pick) < min(a.photos, len(ids)):
    i = max((i for i in ids if i not in pick), key=lambda i: float((left * cover[i][0] * cover[i][1]).sum())); pick.append(i); left *= np.where(cover[i][0], .6, 1)


def judged(keepB, who):          # by how many grey levels each photo is missed more without them, at each splat of `who` that is in sight in it
    s, w = np.zeros(len(P)), np.zeros(len(P)); keeps = np.stack([np.ones(len(P), bool), keepB]); tot, ar = 0., 0.
    for b in range(0, len(pick), 3):
        ii = pick[b:b + 3]; R = np.stack([np.ascontiguousarray(E.R[i].astype(np.float64)) for i in ii]); t = np.stack([-E.R[i] @ E.C[i] for i in ii]).astype(np.float64); C, T = np.zeros((len(ii), 2, E.H, E.W, 3), np.float32), np.zeros((len(ii), 2, E.H, E.W), np.float32); S, U, V = (np.zeros((len(ii), len(P)), np.float32) for _ in range(3)); pairs(P, C6, O, K, keeps, R, t, float(E.F), E.W / 2, E.H / 2, E.W, E.H, C, T, S, U, V)
        for j, i in enumerate(ii):
            im = E.photo(i)[..., ::-1].astype(np.float32) / 255; ok = E.inside(i) & (T[j, 0] < .3); ch = (np.abs(C[j, 0] - C[j, 1]).sum(2) + np.abs(T[j, 0] - T[j, 1])) > .04
            for x0, y0, x1, y1 in [q[2:6] for q in E.people.get(E.names[i], [])] if hasattr(E, "people") else []: ok[max(int(y0) - 8, 0):int(y1) + 9, max(int(x0) - 8, 0):int(x1) + 9] = False
            c = ok & ~ch; off = np.median((im - C[j, 0])[c][::7], 0) if c.sum() > 5000 else 0.; f = cv2.GaussianBlur(im, (0, 0), .8); back = np.array([1., 0., 1.], np.float32)          # (where the scene has nothing behind it: magenta, so it counts as much worse)
            d = np.stack([np.abs(cv2.GaussianBlur(C[j, k] + T[j, k][..., None] * back, (0, 0), .8) + off - f).mean(2) for k in (0, 1)]) * 255; e = np.where(ok & ch, d[1] - d[0], 0); tot += float(e[ok & ch].sum()); ar += float((ok & ch).sum()); e = cv2.blur(e, (3, 3))
            q = who[S[j, who] > .25]; y, x = V[j, q].astype(int), U[j, q].astype(int); g_ = ok[y, x] & ch[y, x]; q, y, x = q[g_], y[g_], x[g_]; s[q] += S[j, q] * e[y, x]; w[q] += S[j, q]
    return s, w, tot / max(ar, 1), ar


def around(v):          # the sum over a box and its 26 neighbours
    o = np.zeros(n)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1): k = uq + dx * 10 ** 8 + dy * 10 ** 4 + dz; p = np.searchsorted(uq, k).clip(0, n - 1); o += np.where(uq[p] == k, v[p], 0)
    return o


E.depths([]); who = near[cand[own]]; keep = np.ones(len(P), bool); keep[who] = False; s, w, m, ar = judged(keep, who); bs, bw = np.bincount(own, s[near], n), np.bincount(own, w[near], n); S, W = around(bs), around(bw); loss = np.where(W > 0, S / np.maximum(W, 1e-9), 99.); say(f"without all of them {len(pick)} photos are missed by {m:+.1f} grey levels more where they were")
veil = cand & (loss < a.worse) & (W > .5); veil &= around(veil.astype(float)) >= .45 * around(np.ones(n))
# whole pieces; what is only a crumb stays, and so does a piece that hurts when only the veils go
tree = cKDTree(mid[veil]); pr = tree.query_pairs(1.8 * a.box, output_type="ndarray"); from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
nv = int(veil.sum()); lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), (nv, nv)), directed=False)[1] if nv else np.zeros(0, int); size = np.bincount(lab, cnt[veil], lab.max() + 1 if nv else 0); boxes = np.bincount(lab, minlength=len(size)); part = np.full(n, -1); part[veil] = lab; part[(part >= 0) & ((boxes[part] < 6) | (size[part] < 20))] = -1; which = part[own]; who = near[which >= 0]; keep[:] = True; keep[who] = False; s, w, m, ar = judged(keep, who); L = which[which >= 0]; ls, lw = np.bincount(L, s[who], len(size)), np.bincount(L, w[who], len(size)); each = ls / np.maximum(lw, 1e-9); bad = (each > a.worse) & (lw > 0)
for l in np.flatnonzero(bad): part[part == l] = -1
which = part[own]; gone = near[which >= 0]; T = sorted(set(part[part >= 0]), key=lambda l: -boxes[l]); print(f"{len(T)} veils, {len(gone):,} splats; without them the photos are missed by {m:+.1f} grey levels more where they were ({bad.sum()} pieces stay after all); {time.time() - t0:.0f} s")
for l in T[:a.most]: q = mid[part == l]; c = np.median(q, 0); print(f"  {c[0]:6.1f},{c[1]:6.1f},{c[2]:5.1f}  {np.hypot(*c[:2]):3.0f} m off, {np.linalg.norm((q.max(0) - q.min(0))[:2]):4.1f} m wide, {q[:, 2].max() - q[:, 2].min():.1f} high, {int(size[l]):,} splats, {each[l]:+.1f} levels; {int(np.median(through[part == l]))} photos look through, {int(np.median(hit[part == l]))} measured something")
if a.out and T:
    keep = np.ones(len(P), bool); keep2 = keep.copy(); keep2[gone] = False; rows = []; w_, h_ = 460, 300
    for l in T[:a.most]:
        c = np.median(mid[part == l], 0); d = np.hypot(*c[:2]); e = c[:2] * max(1 - 9 / max(d, .1), 0) if d > 3 else c[:2] + np.array([0, -7.]); z = ground(np.array([e[0]]), np.array([e[1]]))[0]; b = (np.abs(P[:, 0] - e[0]) < .7) & (np.abs(P[:, 1] - e[1]) < .7) & (O > .5); z = max(z, np.percentile(P[b, 2], 60)) if b.sum() > 20 else z; R, t, fl, cx, cy = visitor.camera((e[0], e[1], z + 1.65), tuple(c), w_, h_, 32.); f = 1.
        two = [draw(P, C6, O, K, k, R, t, fl, cx, cy, w_, h_, .3, .01) for k in (keep, keep2)]; two = [((q[0] + q[1][..., None] * np.array([.8, .86, .93])).clip(0, 1)[..., ::-1] * 255).astype(np.uint8) for q in two]; j = min((i for i in ids), key=lambda i: (np.linalg.norm(E.C[i] - c) + (0 if (lambda x: x[2] > 3 and abs(x[0] / x[2] * E.F) < E.W * .4 and abs(x[1] / x[2] * E.F) < E.H * .4)((c - E.C[i]) @ E.R[i].T) else 1e3))); x = (c - E.C[j]) @ E.R[j].T; u, v = x[0] / x[2] * E.F + E.W / 2, x[1] / x[2] * E.F + E.H / 2; s_ = min(max(5.2 * E.F / x[2], 60), E.W / 2 - 1); im = cv2.warpAffine(E.photo(j), np.float32([[w_ / s_, 0, w_ / 2 - u * w_ / s_], [0, w_ / s_, h_ / 2 - v * w_ / s_]]), (w_, h_), flags=cv2.INTER_CUBIC); row = np.hstack([im] + two); cv2.putText(row, f"{c[0]:.0f},{c[1]:.0f},{c[2]:.1f}  {E.names[j][4:8]} | before | after", (6, 18), 0, .5, (0, 0, 255), 1, cv2.LINE_AA); rows.append(row)
    cv2.imwrite(a.out, np.vstack(rows), [1, 90]); print("->", a.out)
if a.take or a.also:
    from_ = [(a.splat, a.take)] if a.take else []; rest = [(a.also[k], a.also[k + 1]) for k in range(0, len(a.also) - 1, 2)]; tr = cKDTree(mid); isv = part >= 0
    for i_, o_ in from_ + rest:
        if i_ == a.splat: b, out = np.array(g["b"]), np.zeros(len(P), bool); out[gone] = True
        else:          # another file of the scene: a splat goes when the nearest box of the first one is a veil's, and near
            h = visitor.load(a.scene, i_); b, q = np.array(h["b"]), h["enu"]; out = np.zeros(len(q), bool); k = np.flatnonzero((np.hypot(q[:, 0], q[:, 1]) < a.to + 1)); k = k[q[k, 2] - ground(q[k, 0], q[k, 1]) > a.low]; d, w = tr.query(q[k], distance_upper_bound=1.6 * a.box); m_ = np.isfinite(d); out[k[m_]] = isv[w[m_]]
        b[~out].tofile(o_ + ".new"); os.replace(o_ + ".new", o_); print(f"  {out.sum():,} splats out -> {(~out).sum():,}: {o_}")
say("done")

"""shore_tops.py   one surface over the patches on top of hills and ledges that no two photos measured (used by shore_close.py, before it closes what is left as seen from each visitor's place)
A hilltop is seen from its two sides, each photo to the crest and no farther, so patches of it have no measured point. Closed separately for each viewpoint they became thin layers that didn't agree: shards on the skyline. Here such a patch
(up to --hill metres from measured rock on both sides) gets one height for each place: evenly across from rim to rim, with the relief and the colours of measured ground near by, a piece of some three metres at a time, at its true size.
Where the photos look past it, it's lowered until they don't, or left open. Never over water, nor where it would be steeper than a slope (that is a cliff: faces() in shore_close.py). Made up, but for its rims."""
import cv2, numba as nb, numpy as np
from scipy import ndimage as ni
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


@nb.njit(cache=True)
def lay(x, y, z, k, r, Z, F):          # the points from above, the highest on top
    n, m = Z.shape
    for i in range(len(x)):
        for b in range(max(int(y[i] - r[i] + .5), 0), min(int(y[i] + r[i] + .5) + 1, n)):
            for a in range(max(int(x[i] - r[i] + .5), 0), min(int(x[i] + r[i] + .5) + 1, m)):
                if z[i] > Z[b, a]: Z[b, a] = z[i]; F[b, a] = k[i]


def shut(has, R):          # has and every gap in it less than 2 R cells wide
    p = int(R) + 2; h = np.pad(has, p); d = cv2.distanceTransform((~h).astype(np.uint8), cv2.DIST_L2, 5) <= R; return (cv2.distanceTransform(d.astype(np.uint8), cv2.DIST_L2, 5) > R)[p:-p, p:-p] | has


def sheet(top, has, gap):          # evenly across the gaps, from rim to rim (free where a gap is open)
    ids = np.full(gap.shape, -1); ids[gap] = np.arange(gap.sum()); n = gap.sum(); I, J, V = [], [], []; b = np.zeros(n); w = np.zeros(n)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        y, x = np.nonzero(gap); y2, x2 = y + dy, x + dx; ok = (y2 >= 0) & (x2 >= 0) & (y2 < gap.shape[0]) & (x2 < gap.shape[1]); y, x, y2, x2 = y[ok], x[ok], y2[ok], x2[ok]; i = ids[y, x]; g = gap[y2, x2]; h = has[y2, x2] & ~g; I.append(i[g]); J.append(ids[y2, x2][g]); V.append(np.full(g.sum(), -1.)); np.add.at(w, i[g | h], 1); np.add.at(b, i[h], top[y2, x2][h])
    w = np.maximum(w, 1e-6); A = coo_matrix((np.concatenate(V + [w + 1e-9]), (np.concatenate(I + [np.arange(n)]), np.concatenate(J + [np.arange(n)]))), shape=(n, n)).tocsr(); o = np.where(has, top, 0.); o[gap] = spsolve(A, b); return o


def quilt(F, V, U, src, q=2, s=14, step=8, seed=5, trace=None, pool=6, fresh=0., wide=False):          # U filled in pieces of s x s cells (of q x q pixels) from where src holds, each the one whose rim goes best with what is there; joined softly. trace: a dict with arrays "at" (rows, columns, 2) and "add" (rows, columns, channels), which get the pixel each one was taken from, and what was added to its colour. pool, fresh: for a large even surface (pebbles): one of so many of the best, and each use of a place makes it so much dearer (wide: from anywhere, not first from close by); with the six best alone one bright pebble came back in rows
    n, m = U.shape[0] // q * q, U.shape[1] // q * q; F, V, U, src = F[:n, :m].copy(), V[:n, :m], U[:n, :m], src[:n, :m]; F[~V] = 0; i_ = ni.distance_transform_edt(~V, return_distances=False, return_indices=True); G = F[i_[0], i_[1]]; ch = F.shape[2]; small = lambda v: cv2.resize(v.astype(np.float32), (m // q, n // q), interpolation=cv2.INTER_AREA); v4 = small(V); M4 = small(F) / np.maximum(v4, 1e-3)[..., None]; V4 = v4 > .6; U4 = small(U) > .02; S = F.copy(); C4 = np.where(V4[..., None], M4, 0).astype(np.float32); K4 = V4.copy(); N, M = n // q, m // q; box = lambda v: cv2.boxFilter(v.astype(np.float32), -1, (s, s), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT); ok_ = box(small(src) > .6) > .97; ok_[N - s:] = 0; ok_[:, M - s:] = 0; rng = np.random.default_rng(seed); lead = (s - step) // 2
    T = np.array([(i, j) for i in range(0, N - s, step) for j in range(0, M - s, step) if U4[i + lead:i + lead + step, j + lead:j + lead + step].any()]); done = np.zeros((n, m), bool); used = 0
    if not len(T) or not ok_.any(): return S, done, 0
    left = np.ones(len(T), bool); share = np.array([K4[i:i + s, j:j + s].mean() for i, j in T]); taken = np.zeros(ok_.shape, np.float32)
    while left.any():
        k = int(np.where(left, share, -1).argmax()); i, j = T[k]; left[k] = False; K = K4[i:i + s, j:j + s]; w_ = (slice(i * q, (i + s) * q), slice(j * q, (j + s) * q)); u = U[w_] & ~done[w_]
        if not u.any(): continue
        for win in (max(N, M),) if wide else (60, 150, max(N, M)):
            i0, i1, j0, j1 = max(i - win, 0), min(i + win, N - s), max(j - win, 0), min(j + win, M - s); ok = ok_[i0:i1 + 1, j0:j1 + 1]
            if ok.sum() > 40: break
        if not ok.any(): continue
        I, J = np.mgrid[i0:i1 + 1, j0:j1 + 1]; cost = (.2 if wide else 3.) * np.hypot(I - i, J - j)
        if K.sum() > 8: cost = cost + sum(cv2.matchTemplate(M4[i0:i1 + s, j0:j1 + s, c].astype(np.float32), C4[i:i + s, j:j + s, c], cv2.TM_SQDIFF, mask=K.astype(np.float32)) for c in range(ch)) / (ch * K.sum())
        if fresh: cost = cost + fresh * taken[i0:i1 + 1, j0:j1 + 1]
        cost = np.where(ok, cost, 1e12); best = np.argpartition(cost.ravel(), min(pool, cost.size - 1))[:pool]; best = best[cost.ravel()[best] < 1.35 * cost.min() + 60 * pool / 6]; c_ = int(rng.choice(best)); y, x = I.ravel()[c_] * q, J.ravel()[c_] * q; taken[max(y // q - s // 2, 0):y // q + s // 2, max(x // q - s // 2, 0):x // q + s // 2] += 1; piece = G[y:y + s * q, x:x + s * q]; cur = S[w_];          # (small holes in a piece have the colour beside them: they came out as black dashes on El Meteorito's plain)
        have = (V[w_] | done[w_]).astype(np.float32); bl = lambda v: cv2.GaussianBlur(v, (0, 0), s * q / 7); hb = bl(have); d_ = (cur - piece) * have[..., None]; add = np.stack([bl(d_[..., c]) for c in range(ch)], -1) / np.maximum(hb, 1e-3)[..., None] * np.clip(hb * 2, 0, 1)[..., None]; piece = piece + add.clip(-45, 45)
        d = cv2.distanceTransform((~u).astype(np.uint8), cv2.DIST_L2, 3); al = (np.clip(1 - d / 5, 0, 1) * (done[w_] | U[w_]))[..., None]; S[w_] = cur * (1 - al) + piece * al; done[w_] |= u; k4 = u.reshape(s, q, s, q).any((1, 3))
        if trace is not None: trace["at"][w_][u] = np.stack(np.mgrid[y:y + s * q, x:x + s * q], -1)[u]; trace["add"][w_][u] = add.clip(-45, 45)[u]
        K4[i:i + s, j:j + s] |= k4; C4[i:i + s, j:j + s] = np.where(K4[i:i + s, j:j + s][..., None], cv2.resize(S[w_], (s, s), interpolation=cv2.INTER_AREA), 0); used += 1; near = left & (np.abs(T - T[k]).max(1) < s); share[near] = [K4[a:a + s, b:b + s].mean() for a, b in T[near]]
    return S, done, used


def tops(P, S, K, E, zone, photos, near, hill=7., low=1.2, steep=1.3, say=lambda *q: None):          # points for them: where, spacing, colour, which way they face, how many photos show the place
    good, half = zone["good"], float(zone["half"]); got = []; r = np.hypot(P[:, 0], P[:, 1]); least = S.min(); lev = lambda v: least * 2 ** (np.round(np.log2(np.maximum(v / least, 1)) * 2) / 2)
    for px, r0, r1 in ((.1, near, 92.), (.2, 92., 200.), (.4, 200., 460.)):
        m = (r > r0 - 8) & (r < r1 + 8)
        if m.sum() < 500: continue
        lo, hi = P[m, :2].min(0) - 1, P[m, :2].max(0) + 1; W, H = (np.ceil((hi - lo) / px / 8).astype(int) * 8 + 8); Z = np.full((H, W), -1e9, np.float32); F = np.zeros((H, W, 3), np.float32); lay((P[m, 0] - lo[0]) / px, (P[m, 1] - lo[1]) / px, P[m, 2].astype(np.float32), K[m].astype(np.float32), np.maximum(.75 * S[m] / px, .5), Z, F); V = Z > -1e8
        c = 4; h4, w4 = H // c, W // c; v4 = V.reshape(h4, c, w4, c).mean((1, 3)); has = v4 > .25; t4 = np.where(V, Z, 0).reshape(h4, c, w4, c).sum((1, 3)) / np.maximum(V.reshape(h4, c, w4, c).sum((1, 3)), 1); g = px * c; X, Y = np.meshgrid(lo[0] + (np.arange(w4) + .5) * g, lo[1] + (np.arange(h4) + .5) * g); R_ = np.hypot(X, Y); sea = E.sea + X * E.lean[0] + Y * E.lean[1]
        big, m_ = ni.label(has); size = ni.sum(has, big, np.arange(m_ + 1)); firm = np.isin(big, np.flatnonzero(size * g * g > 6)); gap = shut(firm & (t4 - sea > low), hill / g) & ~has; gap &= (R_ > max(r0, near)) & (R_ < r1) & ~good[(X + half).astype(int).clip(0, len(good) - 1), (Y + half).astype(int).clip(0, len(good) - 1)]
        if gap.sum() < 6: continue
        o = sheet(t4, has, gap); full = (has | gap).astype(np.float32); sg = 1. / g; bl = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), sg); base = bl(o * full) / np.maximum(bl(full), 1e-3); gy, gx = np.gradient(np.where(full > 0, base, np.nan)); sl = np.nan_to_num(np.hypot(gx, gy) / g, nan=0.); gap &= (sl < steep) & (base - sea > low); lab, m_ = ni.label(gap); size = ni.sum(gap, lab, np.arange(m_ + 1)); gap = np.isin(lab, np.flatnonzero(size * g * g > .8)) & gap
        if gap.sum() < 6: continue
        up = lambda v, how=cv2.INTER_LINEAR: cv2.resize(v.astype(np.float32), (W, H), interpolation=how); B = up(base); U = (up(gap) > .5) & ~V; rel = np.where(V, (Z - B).clip(-.9, .9), 0).astype(np.float32); w_ = cv2.boxFilter(V.astype(np.float32), -1, (5, 5)); fl = cv2.boxFilter(rel, -1, (5, 5)) / np.maximum(w_, .04); rel = np.where(V, cv2.medianBlur(np.where(V, rel, fl).astype(np.float32), 5), 0); src = V & (up(sl) < .9) & (np.abs(np.where(V, Z - B, 9)) < .85); q, done, used = quilt(np.concatenate([F, rel[..., None] * 120], 2), V, U, src, **({} if px < .3 else dict(s=8, step=5))); y, x = np.nonzero(U & (done | (cv2.dilate(done.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))); i_ = ni.distance_transform_edt(~(done | V), return_distances=False, return_indices=True); q = np.where((done | V)[..., None], q, q[i_[0], i_[1]]);          # (a seam no piece reached has the colour beside it: it was black)
        rz = np.where(V, rel, 0).astype(np.float32); rz[y, x] = q[y, x, 3] / 120; z = B[y, x] + np.minimum(rz, cv2.medianBlur(rz, 5) + .12)[y, x];          # (no lone pixel sticks up)
        if not len(y): continue
        pt = np.stack([lo[0] + (x + .5) * px, lo[1] + (y + .5) * px, z], 1).astype(np.float64); col = q[y, x, :3].clip(0, 255)
        # lowered where the photos look past it
        need = np.full(len(pt), np.nan); left = np.arange(len(pt)); shown = np.zeros(len(pt), np.int16)
        for dz in (0, .3, .6, 1., 1.5, 2.2):
            if not len(left): break
            v = pt[left] - np.array([0, 0, dz]); bad, sh = photos(v); ok = (bad < 2) & (E.over(v) > low * .6); need[left[ok]] = dz; shown[left[ok]] = sh[ok]; left = left[~ok]
        D = np.zeros((H, W), np.float32); D[y, x] = np.nan_to_num(need, nan=2.2); D = np.maximum(D, cv2.GaussianBlur(D, (0, 0), .35 / px)); ok = ~np.isnan(need); pt[:, 2] -= D[y, x]; Zf = np.where(V, Z, B); Zf[y, x] = pt[:, 2]; Zg = cv2.GaussianBlur(Zf, (0, 0), 1.5); gy, gx = np.gradient(Zg); n = np.stack([-gx[y, x] / px, -gy[y, x] / px, np.ones(len(y))], 1); n /= np.linalg.norm(n, axis=1, keepdims=True); pt, col, n, sh = pt[ok], col[ok], n[ok], shown[ok]
        side = lev(least * np.maximum(np.hypot(pt[:, 0], pt[:, 1]) / 44, 1)); k = np.floor(pt / side[:, None]).astype(np.int64); _, inv, cnt = np.unique(np.concatenate([k, np.round(np.log2(side / least) * 2).astype(np.int64)[:, None]], 1), axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); mean = lambda v: np.stack([np.bincount(inv, v[:, t]) for t in range(3)], 1) / cnt[:, None]; nn = mean(n); got.append((mean(pt), np.bincount(inv, side) / cnt, mean(col), nn / np.linalg.norm(nn, axis=1, keepdims=True), (np.bincount(inv, sh) / cnt).astype(np.int16)))
        print(f"on hilltops and ledges {r0:.0f} to {r1:.0f} m out: {gap.sum() * g * g:.0f} m2 without a point, in {used} pieces from beside them; lowered where photos look past: {np.mean(D[y, x] > .05):.0%}; left open: {np.mean(~ok):.0%}", flush=True)
    if not got: return np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, np.int16)
    return tuple(np.concatenate([q[k] for q in got]) for k in range(5))

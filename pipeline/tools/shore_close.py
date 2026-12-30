"""shore_close.py <scene> <points.npz> <out.npz> [--land v2] [--gap 1.6] [--pic out.jpg]
Closes the gaps a visitor would see in the measured rock (shore_press.py's points). A cliff photographed from above has its upper edge and patches of its face, and nothing between: from below the edge hung in the air as flecks. The points are
drawn as seen from all round the visitor's circle, at three heights, one range of distances at a time; a gap narrower than --gap metres with rock on both sides is filled between them. Then the photos are asked: a place that one of them looks
through, to sky or water, or two of them to something behind it, stays open. First the tops of hills (shore_tops.py). Then the upright faces: where the top of a cliff was measured and nothing under its edge, from below it was a thin crust in the air. So the sea between two rocks stays, and what is filled is what no photo contradicts. Where a photo does show it, the training gives it its colour; where none does it keeps
that of the rock round it (made up, though not where the rock is)."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numba as nb, numpy as np, visitor, near_middle
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from shore_lib import Shore
from shore_tops import tops
from shore_slopes import dress, slopes, tone
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "points", "out")]; ap.add_argument("--land", help="the painted ground visitors stand on (a version, live)"); ap.add_argument("--gap", type=float, default=1.6, help="metres; as much again at 90 m"); ap.add_argument("--from", dest="near", type=float, default=22); ap.add_argument("--step", type=float, default=.0012, help="radians a pixel"); ap.add_argument("--wide", type=float, default=1.6, help="what lies within so many spacings of a point is no gap: its disc covers that"); ap.add_argument("--jump", type=float, default=.07, help="the sides of a gap lie at most so far apart in depth, of the distance"); ap.add_argument("--high", type=float, default=16, help="metres: under an edge that was measured only from above, the face down to what stands before it is closed, up to so high; 0: not"); ap.add_argument("--hill", type=float, default=7, help="metres: patches on top of hills up to twice as wide get one surface first (shore_tops.py); 0: not"); ap.add_argument("--patch", type=float, default=4, help="m2: smaller lone pieces get no face"); ap.add_argument("--flake", type=float, default=.25, help="metres, half: what is thinner than twice this against the sky, and stands out farther than 1.5 times this, goes; 0: nothing"); ap.add_argument("--sure", type=float, default=.013, help="a photo looks through a place when what it measured there lies farther than this share of the distance (and 15 cm) behind it. Single photos are good to half a percent; at 3% and 30 cm pieces stayed that hung a metre over a slab three photos had measured"); ap.add_argument("--stick", type=float, default=.6, help="metres, half: the same for points that were made up, which go already when they stand out a quarter of this; 0: not"); ap.add_argument("--rim", type=float, default=3, help="metres: so wide a strip of measured flat ground goes along beside a face that was made up; 0: none"); ap.add_argument("--steep", type=int, default=1, help="0: no splats on steep painted ground that no photo measured"); ap.add_argument("--dry", type=float, default=40, help="metres from the water: farther inland nothing is made up under the painted ground; 0: it is"); ap.add_argument("--reach", type=float, default=450); ap.add_argument("--at", help="e,n,r: say what became of the upright faces round this place"); ap.add_argument("--all", help="all that was measured (shore_points.py's): what was not picked is no gap either"); ap.add_argument("--pic"); a = ap.parse_args(); t0 = time.time()
def say(what, q):
    if a.at: e, n, r = map(float, a.at.split(",")); m = np.hypot(q[:, 0] - e, q[:, 1] - n) < r; print(f"  at {a.at}: {m.sum():,} {what}" + (f", {q[m, 2].min():.1f} to {q[m, 2].max():.1f} m high" if m.any() and q.shape[1] > 2 else ""))
E = Shore(a.scene); z = np.load(a.points); KEYS = ("p", "k", "n", "c", "s", "v") + (("still",) if "still" in z.files else ()); p, s = z["p"].astype(np.float64), z["s"].astype(np.float64); L = visitor.limits(a.scene); ground = near_middle.painted(f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.land}")
eyes = [(0., 0., h) for h in (2, 10, 30)] + [(q * np.sin(b), q * np.cos(b), h) for h, q, o in ((1.7, .95 * L["around"], 0), (7, .8 * L["around"], .5), (18, .7 * L["around"], .25)) for b in (np.arange(8) + o) * np.pi / 4]; eyes = np.array(eyes); eyes[:, 2] += np.maximum(ground(eyes[:, 0], eyes[:, 1]), E.sea)
W, up0, H = int(round(2 * np.pi / a.step)), np.radians(35), int(np.radians(95) / a.step); SH = [(18 * 1.33 ** k, 18 * 1.33 ** (k + 1)) for k in range(12)]


@nb.njit(fastmath=True, cache=True)
def draw(p, s, eye, lo, hi, W, H, up0, step, o, wide):          # the nearest measured surface within lo to hi metres, as one over its distance
    n = 0
    for i in range(len(p)):
        x, y, z = p[i, 0] - eye[0], p[i, 1] - eye[1], p[i, 2] - eye[2]; d = np.sqrt(x * x + y * y + z * z)
        if d < lo or d > hi: continue
        u = (np.arctan2(x, y) / 6.283185307179586 % 1.) * W; v = (up0 - np.arcsin(z / d)) / step; r = max(wide * s[i] / d / step, .8); q = 1 / d; n += 1
        for b in range(int(v - r), int(v + r) + 1):
            if b < 0 or b >= H: continue
            for a in range(int(u - r), int(u + r) + 1):
                c = a % W
                if o[b, c] < q: o[b, c] = q
    return n


def gaps(eye, p, s):
    got = []
    for lo, hi in SH:
        o = np.zeros((H, W), np.float32)
        if draw(p, s, eye, lo / 1.25, hi * 1.4, W, H, up0, a.step, o, a.wide) < 200: continue          # (wider than the range looked at: ground just beyond it is no gap)
        rows = np.flatnonzero(o.any(1)); g = a.gap * (1 + max(lo - 45, 0) / 90) / 2; k = max(int(round(g / lo / a.step)), 1); y0, y1 = max(rows[0] - k - 2, 0), min(rows[-1] + k + 3, H); o = o[y0:y1]; o = np.concatenate([o[:, -2 * k - 2:], o, o[:, :2 * k + 2]], 1); m = (o > 0).astype(np.uint8)
        near = cv2.morphologyEx(cv2.copyMakeBorder(m, 2 * k, 2 * k, 0, 0, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)) if k < 12 else np.ones((2 * int(k * .85) + 1,) * 2, np.uint8))[2 * k:-2 * k]; f = (near > 0) & (m == 0)
        if not f.any(): continue
        mf = m.astype(np.float32); sg = max(k / 2.2, .8); b = lambda v: cv2.GaussianBlur(v, (0, 0), sg); w = np.maximum(b(mf), 1e-4); mu = b(o) / w; sd = np.sqrt(np.maximum(b(o * o) / w - mu * mu, 0)); f &= (sd < a.jump * mu) & (w > .02) & (mu > 1 / hi) & (mu <= 1 / lo); y, x = np.nonzero(f)
        if not len(y): continue
        d = 1 / mu[y, x]; az, el = ((x - 2 * k - 2 + .5) / W) * 2 * np.pi, up0 - (y + y0 + .5) * a.step; got.append(np.stack([eye[0] + d * np.cos(el) * np.sin(az), eye[1] + d * np.cos(el) * np.cos(az), eye[2] + d * np.sin(el)], 1).astype(np.float32))
    return np.concatenate(got) if got else np.zeros((0, 3), np.float32)


def cubes(q, side):          # one per cube, their mean
    k = np.floor(q / side[:, None]).astype(np.int64); lev = np.round(np.log2(side / side.min()) * 4).astype(np.int64); _, inv, n = np.unique(((k[:, 0] + 32768) << 40) | ((k[:, 1] + 32768) << 24) | ((k[:, 2] + 32768) << 8) | lev, return_inverse=True, return_counts=True); inv = inv.ravel(); return np.stack([np.bincount(inv, q[:, t]) for t in range(3)], 1) / n[:, None], n


zone = np.load(f"{E.D}/shore_zone.npz"); leave = zone["leave"] if "leave" in zone.files else np.zeros(zone["good"].shape, bool); core = binary_erosion(zone["good"], iterations=1); b_ = float(zone["half"]); least = s.min(); lev = lambda v: least * 2 ** (np.round(np.log2(np.maximum(v / least, 1)) * 2) / 2); near_far = lambda q: lev(least * np.maximum(np.hypot(q[:, 0], q[:, 1]) / 44, 1))
def closing(P, S, K, N):          # points for the gaps in P; what the photos don't look through of them; their colours from those round them
    with ThreadPoolExecutor(6) as ex: got = list(ex.map(lambda e: gaps(e, P, S), eyes))
    q = np.concatenate(got).astype(np.float64); px = len(q); tr = cKDTree(P); r = np.hypot(q[:, 0], q[:, 1]); q = q[(r > a.near) & (E.over(q) > .15)]; q, _ = cubes(q, near_far(q)); d, _ = tr.query(q, workers=6); side = near_far(q); wide = a.gap * (1 + np.maximum(np.hypot(q[:, 0], q[:, 1]) - 45, 0) / 90); m = (d > a.wide * side) & (d < .6 * wide)          # (along flat ground seen at a slant a narrow gap in the picture is many metres long)
    m &= ~core[(q[:, 0] + b_).astype(int).clip(0, len(core) - 1), (q[:, 1] + b_).astype(int).clip(0, len(core) - 1)]; q, side = q[m], side[m]; bad, shown = photos(q); ok = bad < 2; q, side, shown = q[ok], side[ok], shown[ok]
    print(f"from {len(eyes)} places: {px:,} gap pixels; {len(ok):,} points for them, {(~ok).sum():,} of which stay open: photos look through; {time.time() - t0:.0f} s", flush=True)
    if not len(q): return q, side, np.zeros((0, 3)), np.zeros((0, 3)), shown
    d, j = tr.query(q, k=12, workers=6); g = 1 / (d + .3 * side[:, None]) ** 2; g /= g.sum(1, keepdims=True); k = (g[..., None] * K[j]).sum(1); n = (g[..., None] * N[j]).sum(1); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9; return q, side, k, n, shown


@nb.njit(fastmath=True, cache=True)
def vote(p, eye, W, up0, step, o, thin, lo, hi, a_, b_):          # which of the points that show in a view lie in its thin parts
    H = o.shape[0]
    for i in range(len(p)):
        x, y, z = p[i, 0] - eye[0], p[i, 1] - eye[1], p[i, 2] - eye[2]; d = np.sqrt(x * x + y * y + z * z)
        if d < lo or d >= hi: continue
        u = int((np.arctan2(x, y) / 6.283185307179586 % 1.) * W) % W; v = int((up0 - np.arcsin(z / d)) / step)
        if v < 0 or v >= H or d > 1.02 / max(o[v, u], 1e-9) + .2: continue
        b_[i] += 1; a_[i] += thin[v, u]


def flakes(P, S, size, far=1.5, only=None):          # thin plates that stand out into the sky or before something far behind them: flying pixels of the depths at a cliff's edge. Not what lies on the ground or barely over the sea. only: which points may go (what was made up is judged more strictly: a lobe left standing where all round it was lowered)
    A, B = np.zeros(len(P), np.int32), np.zeros(len(P), np.int32)
    def one(eye):
        a_, b = np.zeros(len(P), np.int32), np.zeros(len(P), np.int32); o = np.zeros((H, W), np.float32); draw(P, S, eye, 2., 650., W, H, up0, a.step, o, 1.)
        for lo, hi in SH:
            if lo > 150: break
            k = max(int(round(size / lo / a.step)), 1); m = (o > 1 / (hi * 1.1)).astype(np.uint8); m = np.concatenate([m[:, -3 * k:], m, m[:, :3 * k]], 1)
            if only is None: op = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2)); away = cv2.distanceTransform(1 - op, cv2.DIST_L2, 3)
            else: in_ = cv2.distanceTransform(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), cv2.DIST_L2, 5) > k; away = cv2.distanceTransform((~in_).astype(np.uint8), cv2.DIST_L2, 5) - k          # (the same with a large disc, by distances)
            th = ((m > 0) & (away > max(far * k, 2.))).astype(np.uint8)[:, 3 * k:-3 * k]
            if th.any(): vote(P, eye, W, up0, a.step, o, np.ascontiguousarray(th), lo, hi, a_, b)
        return a_, b
    with ThreadPoolExecutor(6) as ex:
        for x, y in ex.map(one, eyes): A += x; B += y
    if only is not None: return only & ((A >= 2) | (A >= 1) & (A > .34 * B)) & (E.over(P) > 1.2)
    c = np.flatnonzero((A >= 2) & (A > .5 * B) & (E.over(P) > 1.2)); q = P[c]; top = np.max([ground(q[:, 0] + dx, q[:, 1] + dy) for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))], 0) if len(c) else np.zeros(0); o = np.zeros(len(P), bool); o[c[q[:, 2] > top + .5]] = True; return o


def hover(q, P, N, most=2.5):          # filled points in the air, up to `most` metres over a measured surface that faces up, with nothing measured as high right beside them
    from scipy import ndimage as ni
    o = np.zeros(len(q), bool); r, rP = np.hypot(q[:, 0], q[:, 1]), np.hypot(P[:, 0], P[:, 1])
    for c, r0, r1 in ((.2, 0., 90.), (.45, 90., 260.), (.9, 260., 480.)):
        m, k = np.flatnonzero((r >= r0) & (r < r1)), (rP > r0 - 3) & (rP < r1 + 3)
        if not len(m) or k.sum() < 50: continue
        n = int(2 * (r1 + 4) / c); at = lambda v: ((v[:, :2] + r1 + 4) / c).astype(int).clip(0, n - 1); ij = at(P[k]); z = P[k, 2]; top = np.full((n, n), -1e9); np.maximum.at(top, (ij[:, 0], ij[:, 1]), z); near = ni.maximum_filter(top, 3); up = (N[k, 2] > .3) & (z > top[ij[:, 0], ij[:, 1]] - .5); low = np.zeros((n, n)); np.add.at(low, (ij[up, 0], ij[up, 1]), 1); low = ni.uniform_filter(low, 3) * 9
        u, v = at(q[m]).T; d = q[m, 2] - near[u, v]; o[m] = (low[u, v] >= 3) & (d > .2 + .002 * r[m]) & (d < most)
    return o


def lie(q, side, n, P, k=28, wide=3.5):          # which way filled points face: as the surface through those round them. The mean of their neighbours' directions made level discs of a steep fill under a flat top, one above the other: a fir tree against the sky
    A = np.concatenate([P, q]); T = cKDTree(A); o = n.copy()
    for b in range(0, len(q), 40000):
        i = slice(b, b + 40000); d, j = T.query(q[i], k=min(k, len(A)), workers=6); w = wide * side[i][:, None]; g = np.exp(-(1.5 * d / w) ** 2) * (d < 1.5 * w); W_ = g.sum(1, keepdims=True); x = A[j] - ((g[..., None] * A[j]).sum(1) / W_)[:, None]; e, v = np.linalg.eigh(np.einsum("nk,nki,nkj->nij", g, x, x) / W_[..., None]); m = v[:, :, 0]; flat = 1 - e[:, 0] / np.maximum(e[:, 1], 1e-12)
        dot, out = (m * n[i]).sum(1), -(q[i][:, :2] * m[:, :2]).sum(1); s = np.where(np.abs(dot) > .3, np.sign(dot), np.where(np.abs(m[:, 2]) > .7, np.sign(m[:, 2]), np.sign(out))); s[s == 0] = 1; o[i] = np.where((flat > .35)[:, None], m * s[:, None], n[i])          # (its two sides look alike to it: the one its neighbours face, else up, else towards the middle, where visitors stand)
    return o


@nb.njit(cache=True)
def patches(top, jump):          # cells that hang together, neighbours at most `jump` apart in height; how many cells each cell's patch has
    n = top.shape[0]; par = np.arange(n * n); size = np.zeros(n * n, np.int32)
    def root(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(n):
        for j in range(n):
            if top[i, j] < -1e8: continue
            for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
                a_, b_ = i + di, j + dj
                if a_ < n and 0 <= b_ < n and top[a_, b_] > -1e8 and abs(top[a_, b_] - top[i, j]) < jump: par[root(a_ * n + b_)] = root(i * n + j)
    for i in range(n * n):
        if top[i // n, i % n] > -1e8: size[root(i)] += 1
    o = np.zeros((n, n), np.int32)
    for i in range(n * n):
        if top[i // n, i % n] > -1e8: o[i // n, i % n] = size[root(i)]
    return o


def faces(P, S, K, N):          # upright walls under edges that were measured only from above
    from scipy import ndimage as ni
    zone = np.load(f"{E.D}/shore_zone.npz"); good, B = zone["good"], float(zone["half"]); got = []; cols = 0; r = np.hypot(P[:, 0], P[:, 1])
    for c, r0, r1 in ((.3, a.near, 90.), (.6, 90., 240.), (1.2, 240., 480.)):
        m = (r > r0 - 2) & (r < r1 + 2); H_ = r1 + 4; n = int(2 * H_ / c); ij = ((P[m, :2] + H_) / c).astype(int); top = np.full(n * n, -1e9); np.maximum.at(top, ij[:, 0] * n + ij[:, 1], P[m, 2]); top = top.reshape(n, n); has = top > -1e8
        if has.sum() < 50: continue
        k = max(int(round(.9 / c)), 1); disk = np.hypot(*np.mgrid[-k:k + 1, -k:k + 1]) <= k; h = has.astype(float); b = lambda v: ni.gaussian_filter(v, k * .6); w = np.maximum(b(h), 1e-3); mu = b(np.where(has, top, 0)) / w; sd = np.sqrt(np.maximum(b(np.where(has, top, 0) ** 2) / w - mu * mu, 0)); fill = ni.binary_closing(np.pad(has, k), disk)[k:-k, k:-k] & ~has & (sd < .5); top[fill] = mu[fill]; has |= fill          # (small gaps in the upper side)
        size = patches(top, 1.) * c * c; x = (np.arange(n) + .5) * c - H_; ring = ni.binary_dilation(has, iterations=1) & ~has; i, j = np.nonzero(ring); base = np.where(has, top, np.nan); base[i, j] = np.maximum(ground(x[i], x[j]), E.sea + x[i] * E.lean[0] + x[j] * E.lean[1]); X_, Y_ = np.meshgrid(x, x, indexing="ij"); g = good[(X_ + B).astype(int).clip(0, len(good) - 1), (Y_ + B).astype(int).clip(0, len(good) - 1)] | (np.hypot(X_, Y_) < r0) | (np.hypot(X_, Y_) > r1); base[g & ~has] = np.nan
        say(f"cells of {c} m with a measured top", np.stack([X_[has], Y_[has], top[has]], 1)); say("of them in pieces large enough", np.stack([X_[has & (size >= a.patch)], Y_[has & (size >= a.patch)]], 1)); say("of them where near_ground.py has been, or out of this ring", np.stack([X_[has & g], Y_[has & g]], 1))
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb_ = np.roll(base, (-di, -dj), (0, 1)); d = top - nb_; i, j = np.nonzero(has & ~g & (size >= a.patch) & (d > .5) & (d < a.high)); st = S.min() * np.maximum(np.hypot(x[i], x[j]) / 44, 1)
            for sp in np.unique(np.round(np.log2(st / S.min()) * 2) / 2):
                q_ = np.round(np.log2(st / S.min()) * 2) / 2 == sp; sp = S.min() * 2 ** sp; ii, jj = i[q_], j[q_]; dd = d[ii, jj]; m_ = max(int(round(c / sp)), 1); steps = np.maximum((dd / sp).astype(int), 1); rep = np.repeat(np.arange(len(ii)), steps); lvl = np.arange(steps.sum()) - np.repeat(np.cumsum(steps) - steps, steps); zz = top[ii, jj][rep] - (lvl + .5) * dd[rep] / steps[rep]
                for t in range(m_): f = ((t + .5) / m_ - .5) * c; got.append(np.stack([x[ii][rep] + di * c / 2 + abs(dj) * f, x[jj][rep] + dj * c / 2 + abs(di) * f, zz, np.full(len(rep), sp), np.full(len(rep), di), np.full(len(rep), dj), rep + cols, (lvl + .5) * dd[rep] / steps[rep]], 1))
                cols += len(ii)
    none = (np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, np.int16))
    if not got: return none
    w = np.concatenate(got); say("points of upright faces to begin with", w); f = np.array([1, 1, 3.5]); d, _ = cKDTree(P * f).query(w[:, :3] * f, distance_upper_bound=1.5, workers=6); free = d > 1.4; c_ = w[:, 6].astype(int); just = np.zeros(cols, bool); just[c_[free & (w[:, 7] >= .45) & (w[:, 7] < 1.1)]] = True; w = w[np.where(w[:, 7] < .45, just[c_], free) & (E.over(w[:, :3]) > .1)]; cand = len(w); say("not beside a measured face, and above the sea", w)          # (none where a face was measured, up to 1.5 m before or behind; right under the edge, whose own points are that near, as further down)
    if not len(w): return none
    bad, shw = photos(w[:, :3]); w, shw = w[bad < 2], shw[bad < 2]; say("left after asking the photos", w); lab = np.zeros(len(w), int); print(f"{len(w):,} points for upright faces under measured edges ({(w[:, 3] ** 2).sum():.0f} m2; {(shw == 0).mean():.0%} of it in no photo); {cand - len(w):,} left open: photos look through; {time.time() - t0:.0f} s", flush=True)
    if not len(w): return none
    # their direction, evened out; their look: a piece of measured face from near by, 2 m at a time, turned the same way
    t = cKDTree(w[:, :3]); j = t.query(w[:, :3], k=min(60, len(w)), workers=6)[1].reshape(len(w), -1); nn = np.concatenate([w[:, 4:6][j].mean(1), np.zeros((len(w), 1))], 1); nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9; KK = np.zeros((len(w), 3)); st = np.abs(N[:, 2]) < .55; Pq, Kq, Nq = P[st], K[st], N[st]; key = np.unique(np.floor(w[:, :3] / 2 + np.sin(w[:, [2, 2, 0]] * .9) * .2).astype(int), axis=0, return_inverse=True)[1].ravel(); rng = np.random.default_rng(4)
    moved, look = dress(w[:, :3], w[:, 3], nn, P, S, K, N)
    if look is not None: return moved, w[:, 3], look, nn, shw
    if len(Pq) < 500: d, i = cKDTree(P).query(w[:, :3], k=8, workers=6); return w[:, :3], w[:, 3], K[i].mean(1) * .85, nn, shw
    ts = cKDTree(Pq); mid = rng.choice(len(Pq), min(4000, len(Pq)), replace=False); cov = np.array([len(v) for v in ts.query_ball_point(Pq[mid], 1.6, workers=6)]) * S[st][mid] ** 2 / 8.; best = mid[cov > min(max(np.percentile(cov, 80), .6), np.percentile(cov, 95))]; best = best if len(best) else mid; az = lambda v: np.arctan2(v[..., 0], v[..., 1])
    for g in np.unique(key):
        i = np.flatnonzero(key == g); c = w[i, :3].mean(0); a0 = az(nn[i].mean(0)); turn = np.abs((az(Nq[best]) - a0 + np.pi) % (2 * np.pi) - np.pi); m = best[(np.linalg.norm(Pq[best] - c, axis=1) + 12 * turn + 6 * rng.random(len(best))).argmin()]; t_ = az(Nq[m]) - a0; e, n_, u = (w[i, :3] - c).T; o = np.stack([e * np.cos(t_) + n_ * np.sin(t_), -e * np.sin(t_) + n_ * np.cos(t_), u], 1) + Pq[m]; dq, iq = ts.query(o, k=2, workers=6); thin = dq[:, 0] > 2.5 * w[i, 3]; iq[thin] = rng.choice(np.array(ts.query_ball_point(Pq[m], 1.2)), (thin.sum(), 2)) if thin.any() else iq[thin]; KK[i] = Kq[iq].mean(1)          # (past the piece's end any of its colours, not the last one stretched into a slab)
    return w[:, :3], w[:, 3], KK, nn, shw


# what the photos say
Z = E.depths(E.have)
def ask(i, q):
    x = (q - E.C[i]) @ E.R[i].T; w = np.maximum(x[:, 2], 1e-3); u, v = x[:, 0] / w * E.F + E.W / 2, x[:, 1] / w * E.F + E.H / 2; j = np.flatnonzero((x[:, 2] > 3) & (u > 2) & (v > 2) & (u < E.W - 3) & (v < E.H - 3)); b, g = np.zeros(len(q), np.int16), np.zeros(len(q), np.int16)
    if not len(j): return b, g, b
    f = b.copy(); ui, vi, t = u[j].astype(int), v[j].astype(int), x[j, 2]; m, d = E.mask(i), Z[i]; k5 = np.ones((5, 5), np.uint8); sky, sea = cv2.erode((m == 1).astype(np.uint8), k5)[vi, ui] > 0, cv2.erode((m == 2).astype(np.uint8), k5)[vi, ui] > 0; dn = cv2.erode(np.where(d > 0, d, 1e6), k5)[vi, ui]; dx = cv2.dilate(d, k5)[vi, ui]; ray = q[j] - E.C[i]; gr = ray[:, 2] - ray[:, :2] @ E.lean; h = E.C[i][2] - E.sea - E.C[i][:2] @ E.lean; far = np.where(gr < -1e-6, h / np.maximum(-gr, 1e-6), 1e9)          # (how many times as far as the point the line meets the sea)
    b[j] = np.where(sky | (sea & (far > 1.02)), 2, np.where((m[vi, ui] == 0) & (dn < 1e5) & (dn > t * (1 + a.sure) + .15), 1, 0)); g[j] = (m[vi, ui] == 0) & ((dx <= 0) | (np.abs(d[vi, ui] - t) < .02 * t + .3)); f[j] = (m[vi, ui] == 0) & (dx > 0) & (dx < t * .98 - .3)
    for _, _, x0, y0, x1, y1, *_ in E.people.get(E.names[i], []): gx, gy = .3 * (x1 - x0) + 3, .15 * (y1 - y0) + 3; g[j[(ui >= x0 - gx - 2) & (ui <= x1 + gx + 2) & (vi >= y0 - gy - 2) & (vi <= y1 + gy + 2)]] = 0          # (where someone stood, or a car, nothing is shown. Their depths are empty, and empty counted as shown: so shore_stamp.py left the ground behind the car at Pirca del chango Amaro as it was, soap bubbles)
    return b, g, f


def photos(q):          # how strongly the photos say that each place is open; and how many show it. None, where in more than twice as many something stands before it: the few catch it past the edge of a rock, each somewhere else, and taught it blotches
    bad, shown, front = (np.zeros(len(q), np.int16) for _ in range(3))
    with ThreadPoolExecutor(6) as ex:
        for b, g, f in ex.map(lambda i: ask(i, q), E.have): bad += b; shown += g; front += f
    shown[front > 2 * shown] = 0; return bad, shown


K0, N0 = z["k"].astype(np.float64), z["n"].astype(np.float64); xp, xs, xk, xn = np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)); cell = lambda q: ((q[:, 0] + b_).astype(int).clip(0, len(core) - 1), (q[:, 1] + b_).astype(int).clip(0, len(core) - 1))
if a.all:          # measured, but left to the old splats or the painted ground: beside it nothing is missing (half a boulder was made up where the other half stayed)
    from scipy.ndimage import binary_dilation
    w_ = np.load(a.all); m = (~zone["want"] & binary_dilation(zone["want"], iterations=15))[cell(w_["p"])]; xp, xs, xk, xn = (w_[f][m].astype(np.float64) for f in ("p", "s", "k", "n")); stay = np.zeros(core.shape, int); np.add.at(stay, cell(xp), 1); stay = (stay >= 2) & ~binary_dilation(zone["want"], iterations=1) | (core & ~binary_dilation(zone["want"], iterations=1)) | leave; print(f"{len(xp):,} measured points beside them stay as they are")          # (leave: made earlier from a single photo, shore_pick.py)
wide_ = lambda P, S, K, N: (np.concatenate([P, xp]), np.concatenate([S, xs]), np.concatenate([K, xk]), np.concatenate([N, xn]))
def mine(b):          # nothing is put where the rest stays
    if not a.all or not len(b[0]): return b
    m = ~stay[cell(b[0])]; return tuple(v[m] for v in b)
P_, S_, K_, N_ = wide_(p, s, K0, N0); q, side, k, n, shown = mine(tops(P_, S_, K_, E, zone, photos, a.near, a.hill)) if a.hill > 0 else (np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, np.int16)); add = lambda b: [np.concatenate(v) for v in zip((q, side, k, n, shown), b)]; print(f"{len(q):,} points on hilltops; {time.time() - t0:.0f} s", flush=True)
q, side, k, n, shown = add(mine(closing(*wide_(np.concatenate([p, q]), np.concatenate([s, side]), np.concatenate([K0, k]), np.concatenate([N0, n])))))
if a.high > 0:
    q, side, k, n, shown = add(mine(faces(*wide_(np.concatenate([p, q]), np.concatenate([s, side]), np.concatenate([K0, k]), np.concatenate([N0, n])))))
    q, side, k, n, shown = add(mine(closing(*wide_(np.concatenate([p, q]), np.concatenate([s, side]), np.concatenate([K0, k]), np.concatenate([N0, n])))))          # (the slits that are left between a face and what it was put under)
if a.steep:          # and the painted ground itself where it's steep and nothing was measured
    al = [np.concatenate(v) for v in zip((p, s, K0, N0), (q, side, k, n))]; w_ = np.load(a.all) if a.all else None; al = [np.concatenate([v, w_[f].astype(np.float64)]) for v, f in zip(al, "pskn")] if a.all else al; al[1] = np.maximum(al[1], least); land_ = f"{visitor.site(a.scene)}_land_{a.land}"; app_ = f"{visitor.WORK}/env2/app"; b = mine(slopes(*al, E, ground, photos, eyes, a.near, a.reach, tone(app_, land_) if os.path.exists(f"{app_}/{land_}_land.webp") else None)); q, side, k, n, shown = add(b)
if a.dry > 0 and len(q):          # inland the painted ground stays where nothing was measured: what was made up under it would lie hidden, or have the ground dug away for its sake, and that stood round the hole in walls (the hills behind Pozo de Agua Dulce). Whether a photo shows them doesn't count: at 80 m that is good to two metres
    from shore_lib import Land
    L_ = Land(f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.land}"); c_ = np.arange(L_.cols) / L_.cols * 2 * np.pi; m = L_.wet & (L_.R < a.reach + a.dry); far = cKDTree(np.stack([(L_.R * np.sin(c_))[m], (L_.R * np.cos(c_))[m]], 1)).query(q[:, :2], workers=6)[0] > a.dry; o = far & (q[:, 2] < ground(q[:, 0], q[:, 1]) - .4 - .003 * np.hypot(q[:, 0], q[:, 1])); q, side, k, n, shown = (v[~o] for v in (q, side, k, n, shown)); print(f"{o.sum():,} filled points lay under the painted ground, over {a.dry:g} m from the water: left out; {time.time() - t0:.0f} s", flush=True)
if len(q): o = hover(q, *wide_(p, s, K0, N0)[::3]); q, side, k, n, shown = (v[~o] for v in (q, side, k, n, shown)); print(f"{o.sum():,} filled points in the air over a measured surface: left out; {time.time() - t0:.0f} s", flush=True)
if a.flake > 0:
    for _ in range(2):
        o = flakes(np.concatenate([p, q]), np.concatenate([s, side]), a.flake); print(f"{o[:len(p)].sum():,} measured points and {o[len(p):].sum():,} filled ones on thin flakes in the air: left out; {time.time() - t0:.0f} s", flush=True); m = ~o[:len(p)]; p, s, K0, N0 = p[m], s[m], K0[m], N0[m]; z = {f: z[f][m] for f in KEYS}; m = ~o[len(o) - len(q):]; q, side, k, n, shown = q[m], side[m], k[m], n[m], shown[m]
if a.stick > 0 and len(q):
    for _ in range(2):
        al, sa = np.concatenate([p, q, xp]), np.concatenate([s, side, xs]); only = np.zeros(len(al), bool); only[len(p):len(p) + len(q)] = True; o = flakes(al, sa, a.stick, .25, only)[len(p):len(p) + len(q)]; q, side, k, n, shown = (v[~o] for v in (q, side, k, n, shown)); print(f"{o.sum():,} filled points that stood out from all round them: left out; {time.time() - t0:.0f} s", flush=True)
        if o.sum() < 200: break
for _ in range(3):          # a point or a few by themselves become specks against the sky
    al, sa = np.concatenate([p, q]), np.concatenate([s, side]); lone = cKDTree(np.concatenate([al, xp])).query(al, k=6, workers=6)[0][:, 5] > 4.5 * sa; m, m2 = ~lone[:len(p)], ~lone[len(p):]; p, s, K0, N0 = p[m], s[m], K0[m], N0[m]; z = {f: z[f][m] for f in KEYS}; q, side, k, n, shown = q[m2], side[m2], k[m2], n[m2], shown[m2]; print(f"{(~m).sum():,} measured points and {(~m2).sum():,} filled ones with fewer than five others near: left out")
    if lone.sum() < 50: break
if a.all and len(q) and len(xp) and a.rim > 0:          # a face hung under an edge whose flat top stays painted: a strip of that top goes along, or a slit opens between the two
    up = np.abs(n[:, 2]) < .3; w_ = np.load(a.all); m = (~zone["want"] & ~leave & binary_dilation(zone["want"], iterations=15) & ~(core & ~binary_dilation(zone["want"], iterations=1)))[cell(w_["p"])]; i = np.flatnonzero(m)
    if up.any() and len(i):
        d, j = cKDTree(q[up][:, :2]).query(w_["p"][i][:, :2].astype(np.float64), distance_upper_bound=a.rim, workers=6); ok = np.isfinite(d); ok[ok] = w_["p"][i][ok, 2] > q[up][j[ok], 2] - .3; i = i[ok]; free = cKDTree(p).query(w_["p"][i].astype(np.float64), workers=6)[0] > .5 * w_["s"][i] if len(i) else np.zeros(0, bool); i = i[free]; i = i[cKDTree(w_["p"]).query(w_["p"][i], k=6, workers=6)[0][:, 5] < 4.5 * w_["s"][i]] if len(i) else i; z = {f: np.concatenate([z[f], w_[f][i].astype(z[f].dtype)]) for f in KEYS}; p, s = z["p"].astype(np.float64), z["s"].astype(np.float64); print(f"{len(i):,} measured points on the flat top beside such faces go along")
if len(q): n0 = n; n = lie(q, side, n, np.concatenate([p, xp])); print(f"filled points turned along the surface they make: half of them by {np.degrees(np.arccos(np.abs((n * n0).sum(1)).clip(0, 1))).mean():.0f} degrees or more; {time.time() - t0:.0f} s")
firm = np.concatenate([np.ones(len(p), bool), np.zeros(len(q), bool)]); new = dict(p=q, k=k, n=n, c=np.ones(len(q)), s=side, v=np.minimum(shown, 255), still=np.zeros(len(q), bool)); np.savez(a.out, firm=firm, **{f: np.concatenate([z[f], new[f].astype(z[f].dtype)]) for f in KEYS})
r = np.hypot(q[:, 0], q[:, 1]); print(f"{len(p):,} points and {len(q):,} in their gaps ({(side ** 2).sum():.0f} m2; {(shown == 0).mean():.0%} of it in no photo):", ", ".join(f"{lo}-{hi} m {((r >= lo) & (r < hi)).sum() / 1e3:.1f}k" for lo, hi in ((20, 40), (40, 60), (60, 90), (90, 130), (130, 180), (180, 270), (270, 450))), f"; {time.time() - t0:.0f} s")
if a.pic:          # from one place at eye height, before and after
    T = []; e = eyes[3 + 8 + 4]
    for P, S in ((np.load(a.points)["p"].astype(np.float64), np.load(a.points)["s"].astype(np.float64)), (np.concatenate([p, q]), np.concatenate([s, side]))): o = np.zeros((H, W), np.float32); draw(P, S, e, 15, 500, W, H, up0, a.step, o, .75); T.append((np.clip(np.log(np.where(o > 0, 1 / np.maximum(o, 1e-6), 1) / 15) / np.log(18), 0, 1) * 255 * (o > 0)).astype(np.uint8))
    rows = np.flatnonzero(T[0].any(1)); im = np.vstack([cv2.applyColorMap(t[rows[0]:rows[-1]], cv2.COLORMAP_TURBO) * (t[rows[0]:rows[-1], :, None] > 0) for t in T]); cv2.imwrite(a.pic, im, [1, 85])

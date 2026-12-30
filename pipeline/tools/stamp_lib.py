"""stamp_lib.py   finished splats copied onto what no photo teaches (used by shore_stamp.py)
Such a patch is closed by made-up points, but no photo teaches its splats any detail: they stay as large as they were given, and the patch is a smooth smear in sharp ground. So after the training finished splats are copied onto it, a piece at a time
(stitch() below), as seen from straight in front of it: from right beside it, or, where nothing good is beside it, from the scene's best measured rock or ground, turned to face the same way. A piece is moved onto the patch's own surface with its relief;
the patch keeps its own colours but for what is finer than a metre (on the ground: than 12 cm, where the painted ground shows it), in its own light. No plants. The old discs stay a little beneath, in the copies' colours, so that nothing is open between the copies. All versions of a scene (computer's, phone's) get
the same pieces from the same places. Made up, like the patch itself."""
import heapq, math
import cv2, numba as nb, numpy as np, visitor
from scipy import ndimage as ni
from scipy.spatial import cKDTree
KEEP = .12          # metres
KEYS = ("b", "enu", "cov6", "opacity", "rgb", "big", "gone"); tidy = lambda m, k: ni.binary_closing(np.pad(m, k + 3), iterations=k)[k + 3:-k - 3, k + 3:-k - 3]; blur = lambda v, m: cv2.GaussianBlur(v.astype(np.float32), (0, 0), m); lum = lambda c: c @ np.float32([.3, .59, .11])


@nb.njit(cache=True, nogil=True)
def front(q, s, F, W, H):          # the nearest point at each pixel
    d = np.full((H, W), 1e9, np.float32); o = np.full((H, W), -1, np.int64)
    for i in range(len(q)):
        if q[i, 2] < .4: continue
        u = q[i, 0] / q[i, 2] * F + W / 2; v = q[i, 1] / q[i, 2] * F + H / 2; r = min(max(.75 * s[i] / q[i, 2] * F, .6), 60)
        for y in range(max(int(v - r), 0), min(int(v + r) + 1, H)):
            for x in range(max(int(u - r), 0), min(int(u + r) + 1, W)):
                if q[i, 2] < d[y, x]: d[y, x] = q[i, 2]; o[y, x] = i
    return d, o


@nb.njit(cache=True)
def seam(err, new, old):          # what lies in both pieces, shared out so that the line between them runs where they differ least: flooded from both sides, the places that differ most first
    n, m = err.shape; lab = np.zeros((n, m), np.int8); hq = [(0., np.int64(0), np.int64(0), np.int64(0))]; hq.pop()
    for y in range(n):
        for x in range(m):
            if new[y, x]: lab[y, x] = 1
            elif old[y, x]: lab[y, x] = 2
    for y in range(n):
        for x in range(m):
            if lab[y, x]:
                for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                    b, a = y + dy, x + dx
                    if 0 <= b < n and 0 <= a < m and not lab[b, a]: heapq.heappush(hq, (-err[b, a], np.int64(b), np.int64(a), np.int64(lab[y, x])))
    while hq:
        _, y, x, l = heapq.heappop(hq)
        if lab[y, x]: continue
        lab[y, x] = l
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            b, a = y + dy, x + dx
            if 0 <= b < n and 0 <= a < m and not lab[b, a]: heapq.heappush(hq, (-err[b, a], np.int64(b), np.int64(a), np.int64(l)))
    return lab == 1


def stitch(F, V, U, src, wide, grain, W0, others, q=2, sizes=((24, 14), (16, 9), (10, 6)), seed=5, again=60., tint=.05, guide=None, like=2., whole=.97):
    """U filled in pieces from where src holds, each the one whose rim goes best with what is there and whose broad colour (wide) is most like the patch's, as large as the ground there allows (sizes: cells of q x q pixels, and how far one is from the next). Two pieces meet
    along the line where they differ least, not along a straight edge; and a place already taken from costs `again` more each time: otherwise a patch in the plain came out as rows of the same few plants. Columns up to W0 are the place itself, `others` (from, to) samples from
    elsewhere. guide: what a photo shows there (light and dark, where it does): each piece then is one with its dark things where the photo has them. grain: how rough each place is, as a share of what is usual round the patch (a piece that goes well with any rim is a smooth one: without this the patches came out softer than the ground beside them). Returns what is filled, the pixel each one was taken from, how many pieces."""
    n, m = U.shape[0] // q * q, U.shape[1] // q * q; F, V, U, src = np.where(V[:n, :m, None], F[:n, :m], 0).astype(np.float32), V[:n, :m], U[:n, :m], src[:n, :m]; i_ = ni.distance_transform_edt(~V, return_distances=False, return_indices=True); G = F[i_[0], i_[1]]; ch = F.shape[2]; N, M = n // q, m // q; small = lambda v: cv2.resize(v.astype(np.float32), (M, N), interpolation=cv2.INTER_AREA)
    v4 = small(V); M4 = small(F) / np.maximum(v4, 1e-3)[..., None]; V4 = v4 > .6; U4 = small(U) > .02; S = F.copy(); C4 = np.where(V4[..., None], M4, 0).astype(np.float32); K4 = V4.copy(); at = np.full((n, m, 2), -1, np.int32); done = np.zeros((n, m), bool); used = 0; rng = np.random.default_rng(seed); s4 = small(src) > .6; w4 = small(wide[:n, :m]); g4 = small(grain[:n, :m])
    for s, step in sizes:
        if s >= min(N, M): continue
        ok_ = cv2.boxFilter(s4.astype(np.float32), -1, (s, s), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT) > whole; ok_[N - s:] = 0; ok_[:, M - s:] = 0
        if ok_.sum() >= 300: break
    else: return done, at, 0
    if not ok_.any(): return done, at, 0
    m4 = cv2.boxFilter(w4, -1, (s, s), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_REFLECT); gm_ = cv2.boxFilter(g4, -1, (s, s), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_REFLECT); rough = 150 * np.log(np.maximum(gm_, .05)) ** 2; even = gm_ < .6; bright = np.log(m4 @ np.float32([.3, .59, .11]) + 15); lead = (s - step) // 2; N0 = W0 // q; T = np.array([(i, j) for i in range(0, N - s + step, step) for j in range(0, N0 - s + step, step) if U4[max(i + lead - 1, 0):i + lead + step + 1, max(j + lead - 1, 0):j + lead + step + 1].any()]).reshape(-1, 2); T = np.minimum(T, [N - s, max(N0 - s, 0)]); left = np.ones(len(T), bool); share = np.array([K4[i:i + s, j:j + s].mean() for i, j in T])
    if guide is not None: g_ = small(guide[1]); on4 = g_ > .5; G4 = np.where(on4, small(np.where(guide[1], guide[0], 0)) / np.maximum(g_, 1e-3), 0).astype(np.float32); L4 = lum(M4[..., :3]).astype(np.float32); G4 *= np.float32(np.clip(L4[s4].std() / max(G4[on4].std(), 1e-3), 1, 3)) if on4.any() and s4.any() else 1          # (its tufts are softer than measured ones: as strong as those)
    taken = np.zeros((N, M), np.float32); t_ = 1 - np.abs(np.arange(-s + 1, s)) / s; hat = np.outer(t_, t_) * again; edge = np.zeros((s * q, s * q), bool); edge[:2] = edge[-2:] = True; edge[:, :2] = edge[:, -2:] = True; far = [(a // q, max(b // q - s, a // q + 1)) for a, b in others]
    while left.any():
        k = int(np.where(left, share, -1).argmax()); i, j = T[k]; left[k] = False; K = K4[i:i + s, j:j + s]; w_ = (slice(i * q, (i + s) * q), slice(j * q, (j + s) * q)); u = U[w_] & ~done[w_]
        if not u.any(): continue
        best = []
        for i0, i1, j0, j1, more in [(max(i - 75, 0), min(i + 75, N - s), max(j - 75, 0), min(j + 75, N0 - s), 0)] + [(0, N - s, a, b, 50) for a, b in far]:
            ok = ok_[i0:i1 + 1, j0:j1 + 1]
            if not ok.any(): continue
            cost = more + taken[i0:i1 + 1, j0:j1 + 1] + rough[i0:i1 + 1, j0:j1 + 1] + tint * ((m4[i0:i1 + 1, j0:j1 + 1] - m4[i, j]) ** 2).sum(-1)
            cost = cost + 4000. * (even[i0:i1 + 1, j0:j1 + 1] & (np.abs(bright[i0:i1 + 1, j0:j1 + 1] - bright[i, j]) > .15))          # (something smooth only where the patch is as bright: a dirt road on a road. Before, 300 m2 of stony hilltop behind the pirca of the chango Amaro were filled with it: most of what was free of plants was the road)
            if not more: I, J = np.mgrid[i0:i1 + 1, j0:j1 + 1]; cost = cost + .4 * np.hypot(I - i, J - j)
            if K.sum() > 8: cost = cost + sum(cv2.matchTemplate(M4[i0:i1 + s, j0:j1 + s, c], C4[i:i + s, j:j + s, c], cv2.TM_SQDIFF, mask=K.astype(np.float32)) for c in range(ch)) / (ch * K.sum())
            if guide is not None and (g_ := on4[i:i + s, j:j + s]).sum() > .3 * s * s: cost = cost + like * cv2.matchTemplate(L4[i0:i1 + s, j0:j1 + s], G4[i:i + s, j:j + s], cv2.TM_SQDIFF, mask=g_.astype(np.float32)) / g_.sum()
            cost = np.where(ok, cost, 1e12).ravel(); b = np.argpartition(cost, min(5, cost.size - 1))[:5]; best += [(cost[v], i0 + v // ok.shape[1], j0 + v % ok.shape[1]) for v in b if cost[v] < 1e11]
        if not best: continue
        c0 = min(best)[0]; best = [v for v in best if v[0] < 1.2 * c0 + 8]; _, y, x = best[int(rng.integers(len(best)))]; y0, x0 = max(y - s + 1, 0), max(x - s + 1, 0); y1, x1 = min(y + s, N), min(x + s, M); taken[y0:y1, x0:x1] += hat[y0 - y + s - 1:y1 - y + s - 1, x0 - x + s - 1:x1 - x + s - 1]
        y, x = y * q, x * q; piece = G[y:y + s * q, x:x + s * q]; cur = S[w_]; both = done[w_] & ~edge          # (a filled place at the window's rim stays as it is)
        if both.any(): u = seam(cv2.GaussianBlur(((cur - piece) ** 2).sum(-1), (0, 0), 1.2).astype(np.float64), u, ~both & ~u) & U[w_]
        S[w_][u] = piece[u]; done[w_] |= u; at[w_][u] = np.stack(np.mgrid[y:y + s * q, x:x + s * q], -1)[u]; used += 1
        k4 = done[w_].reshape(s, q, s, q).any((1, 3)); K4[i:i + s, j:j + s] |= k4; C4[i:i + s, j:j + s] = np.where(K4[i:i + s, j:j + s][..., None], cv2.resize(S[w_], (s, s), interpolation=cv2.INTER_AREA), 0); near = left & (np.abs(T - T[k]).max(1) < s); share[near] = [K4[a:a + s, b:b + s].mean() for a, b in T[near]]
    return done, at, used


def looking(eye, to):          # a camera there: right, down, forward
    w = np.asarray(to, float) - eye; w /= np.linalg.norm(w); r = np.cross(w, [0, 0, 1.]) if abs(w[2]) < .999 else np.array([1., 0, 0]); r /= np.linalg.norm(r); return np.stack([r, np.cross(w, r), w])


def turned(b, cov6, R, Rv):          # splats turned by R (metres' frame): their rotation as the file has it, and their shape
    V = Rv @ R @ Rv.T; w = math.sqrt(max(1 + V[0, 0] + V[1, 1] + V[2, 2], 1e-12)) / 2
    if w < 1e-4: return b, cov6
    x, y, z = (V[2, 1] - V[1, 2]) / (4 * w), (V[0, 2] - V[2, 0]) / (4 * w), (V[1, 0] - V[0, 1]) / (4 * w); q = (b[:, 28:32].astype(np.float64) - 128) / 128; q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12; a, i, j, k = q.T
    q = np.stack([w * a - x * i - y * j - z * k, w * i + x * a + y * k - z * j, w * j - x * k + y * a + z * i, w * k + x * j - y * i + z * a], 1); b = b.copy(); b[:, 28:32] = np.clip(np.round(q * 128 + 128), 0, 255).astype(np.uint8)
    C = cov6[:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(-1, 3, 3); C = np.einsum("ij,njk,lk->nil", R, C, R); return b, C[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]


def straight(im, on, px, least=1.2):          # straight lines over a metre long in the picture of a piece of ground: a road's markings and edges, a wall, a car. Bare ground and plants have none (none at all in 48 places of three scenes); a road 50 m and more on 14 x 14 m
    L = cv2.createLineSegmentDetector().detect(cv2.GaussianBlur(np.clip(lum(im), 0, 255).astype(np.uint8), (0, 0), 1.))[0]; m = np.zeros(on.shape, np.uint8); far = cv2.erode(on.astype(np.uint8), np.ones((7, 7), np.uint8)); q = np.linspace(0, 1, 12)
    for x0, y0, x1, y1 in ([] if L is None else np.asarray(L).reshape(-1, 4)):
        if np.hypot(x1 - x0, y1 - y0) >= max(least / px, 28) and far[(y0 + (y1 - y0) * q).astype(int).clip(0, m.shape[0] - 1), (x0 + (x1 - x0) * q).astype(int).clip(0, m.shape[1] - 1)].mean() > .8: cv2.line(m, (int(x0), int(y0)), (int(x1), int(y1)), 1, 1)
    return m > 0


class Block:          # a place as seen from far in front of it: the surface of the given points, the finished splats on it, and what of it is fit to be copied
    def __init__(s, K, P, S, fit, eye, M, F, W, H, px, skin, big, box, broad=1., plain=False):
        q = (P - eye) @ M.T; dep, who = front(q, S, F, W, H); hit = dep < 1e8; s.empty = hit.sum() < 200; s.M, s.eye, s.F, s.W, s.H, s.px, s.skin = M, eye, F, W, H, px, skin
        if s.empty: return
        i_ = tuple(ni.distance_transform_edt(~hit, return_distances=False, return_indices=True)); has = tidy(hit, 4); dep, who = dep[i_], who[i_]; even = lambda v, m, on: blur(np.where(on if v.ndim == 2 else on[..., None], v, 0), m) / np.maximum(blur(on, m), 1e-3)[(...,) + (None,) * (v.ndim - 2)]; base = even(dep, 5, has); s.has, s.who, s.base, s.lot = has, who, base, []
        for v, g in enumerate(K.G):          # the splats that lie on this surface
            j = K.near(v, *box); q = (g["enu"][j] - eye) @ M.T; z = np.maximum(q[:, 2], 1e-3); u, w = q[:, 0] / z * F + W / 2, q[:, 1] / z * F + H / 2; m = (q[:, 2] > 2) & (u >= 0) & (w >= 0) & (u < W) & (w < H); j, u, w, z = j[m], u[m], w[m], z[m]; iu, iw = u.astype(int), w.astype(int); off = z - base[iw, iu]; m = np.abs(off) < max(6 * skin, .7); o = np.argsort(iw[m] * W + iu[m], kind="stable"); s.lot.append(tuple(a[m][o] for a in (j, u, w, iu, iw, off)) + ((g["big"][j[m][o]] < big) & (g["opacity"][j[m][o]] > .04) & has[iw[m][o], iu[m][o]],))
        j = s.lot[0][0]; g = K.G[0]; im, T_, *_ = visitor.draw(g["enu"][j], g["cov6"][j], g["opacity"][j], g["rgb"][j], np.ones(len(j), bool), np.ascontiguousarray(M), np.ascontiguousarray(-M @ eye), F, W / 2, H / 2, W, H, .3, .01); s.im = im = np.asarray(im, np.float32); s.solid = solid = np.asarray(T_) < .1
        g3 = np.stack([(np.arange(W) + .5 - W / 2)[None] / F * base, (np.arange(H) + .5 - H / 2)[:, None] / F * base, base], -1) @ M; nn = np.cross(np.gradient(g3, axis=1), np.gradient(g3, axis=0)); s.flat = blur(np.abs(nn[..., 2]) / (np.linalg.norm(nn, axis=-1) + 1e-9), 21)
        s.broad = even(im, max(broad / px, 8), has & solid); s.rel = dep - even(dep, 12.5, has); gr = lum(im); s.fine = np.sqrt(blur((gr - cv2.GaussianBlur(gr, (0, 0), 1.3)) ** 2, 4.2)) / (blur(gr, 4.2) + 12); s.fit = fit[who] & has & solid; green = im[..., 1] - im[..., [0, 2]].mean(-1); s.usual = np.median(s.fine[s.fit]) if s.fit.sum() > 300 else None
        s.good = s.fit & (np.abs(s.rel) < 1.7 * skin)
        if s.usual is not None: s.good &= ~ni.binary_dilation(blur(green - np.median(green[s.fit]) > 9, 1.7) > .25, iterations=2)
        if plain: m = straight(im, has & solid, px); s.good &= cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * px > 2 if m.any() else True          # (nothing of a road: its white stripes lay in the stone bank by the sea at Pozo de Agua Dulce, for the road was the best measured ground there)
        s.look = np.concatenate([(im - s.broad) * (60 / (lum(s.broad) + 15))[..., None], (s.rel.clip(-2.5 * skin, 2.5 * skin) * 24 / skin)[..., None]], -1)

    def rough(s, usual): return cv2.blur(np.where(s.has & s.solid, s.fine, 0).astype(np.float32), (13, 13)) / np.maximum(cv2.blur((s.has & s.solid).astype(np.float32), (13, 13)), 1e-3) > .6 * usual

    def finer(s, m):          # its colours, blurred over so many metres
        on = s.has & s.solid; return blur(np.where(on[..., None], s.im, 0), m / s.px) / np.maximum(blur(on, m / s.px), 1e-3)[..., None]

    def cut(s, y0, y1, x0, x1):          # only a part of it
        for k in ("has", "who", "base", "im", "solid", "flat", "broad", "rel", "fine", "fit", "good", "look"): setattr(s, k, getattr(s, k)[y0:y1, x0:x1])
        lot = []
        for j, u, w, iu, iw, off, ok in s.lot: m = (iu >= x0) & (iu < x1) & (iw >= y0) & (iw < y1); lot.append((j[m], u[m] - x0, w[m] - y0, iu[m] - x0, iw[m] - y0, off[m], ok[m]))
        s.lot, s.H, s.W = lot, y1 - y0, x1 - x0; return s


class Stamp:
    def __init__(s, scene, files):
        s.G, s.n0, s.m, s.put = [], [], [], []
        for f in files:
            X = visitor.load(scene, f); n = len(X["b"]); room = n // 3 + 200_000; g = {k: np.concatenate([X[k], np.zeros((room,) + X[k].shape[1:], X[k].dtype)]) for k in ("b", "enu", "cov6", "opacity", "rgb")}; g["big"] = np.concatenate([X["sig"].max(1), np.zeros(room)]); g["gone"] = np.zeros(n + room, bool); s.G.append(g); s.n0.append(n); s.m.append(n); s.put.append(0)
        k = .8 / X["cfg"]["diameter"]; h = math.radians(X["cfg"]["heading"]); s.Rv = Rv = np.array([[math.cos(h), 0, math.sin(h)], [0, 1, 0], [-math.sin(h), 0, math.cos(h)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]); s.place = lambda p: (p * k @ Rv.T).astype(np.float32).view(np.uint8).reshape(-1, 12)          # (visitor.load's own frame, the other way)

    def add(s, v, rows):
        g, m, n = s.G[v], s.m[v], len(rows["enu"])
        if m + n > len(g["enu"]): more = max(n, len(g["enu"]) // 3); s.G[v] = g = {k: np.concatenate([g[k], np.zeros((more,) + g[k].shape[1:], g[k].dtype)]) for k in g}
        for k in KEYS: g[k][m:m + n] = rows[k]
        s.m[v] += n; s.put[v] += n

    def near(s, v, mid, r, flat=False):          # the splats of a version round a place
        g = s.G[v]; e = g["enu"][:s.m[v]]; ok = ~g["gone"][:s.m[v]]
        for c in range(2 if flat else 3): ok &= np.abs(e[:, c] - mid[c]) < r
        return np.flatnonzero(ok)

    def view(s, P, S, todo, fit, eye, M, F, W, H, px, box, skin, big, under, samples=(), least=.1, soft=.5, room=20, ground=None, seed=5, paint=None, laid=None):
        """P, S: the given points of this place and their spacing; todo: those no photo teaches; fit: those that may be copied. px: metres a pixel there. samples: Blocks of the scene's best measured surfaces at the same size. A patch may grow into what is as smooth, `room` pixels at most.
        ground: only what is flat (True). paint(east, north): the painted ground's colours there (blue, green, red): bushes, a road's edge, whatever is between a hand and a metre wide, stays as the photos have it, and only what is finer is copied. laid: the points shore_stand.py laid from a single low photo: their tufts are in the right places, but soft; the pieces are chosen by them. Returns the points stamped, a line to print, three pictures."""
        none = (np.zeros(0, int), "", None); A = Block(s, P, S, fit, eye, M, F, W, H, px, skin, big, box, plain=bool(ground))
        if A.empty: return none
        part = A.has & (A.flat > .6) if ground else A.has; U = todo[A.who] & part & tidy(A.solid, 4)          # (where the training left nothing the photos show none: a rock awash that was only water came back as a black lump)
        if U.sum() * px * px < least: return none
        LA = laid[A.who] & part if laid is not None else np.zeros_like(U)
        blocks = [A] + list(samples); usual = [b.usual for b in blocks if b.usual is not None]
        if not usual: return none[0], "nothing to take", None
        usual = A.usual if A.usual is not None else float(np.median(usual)); smooth = ni.binary_opening(tidy(part & (A.fine < soft * usual), 3), iterations=3); zone = cv2.distanceTransform((~U).astype(np.uint8), cv2.DIST_L2, 5) <= room; U = ni.binary_opening(tidy(U, 4) & part, iterations=2); lab, n = ni.label((smooth | U) & part & zone); U = np.isin(lab, np.setdiff1d(np.unique(lab[U]), 0)); U = ni.binary_dilation(tidy(U, 4), iterations=2) & part; lab, n = ni.label(U); area = ni.sum(U, lab, np.arange(n + 1)) * px ** 2; area[0] = 0; U = (area > least)[lab]
        if not U.any(): return none
        A.good = A.good & ~ni.binary_dilation(U, iterations=3) & ~smooth & (part if ground else True); gap = 48; h = max(b.H for b in blocks); h += h % 2; x0, at0 = [], 0
        for b in blocks: x0.append(at0); at0 += b.W + b.W % 2 + gap
        def side(f, fill=0):          # the place, and to its right the samples
            o = np.full((h, at0) + f(A).shape[2:], fill, f(A).dtype)
            for b, x in zip(blocks, x0): v = f(b); o[:v.shape[0], x:x + v.shape[1]] = v
            return o
        U_ = np.zeros((h, at0), bool); U_[:H, :W] = U; V = side(lambda b: b.has & b.solid) & ~U_; by_ = {}
        if (LA & U).sum() > .1 * U.sum(): g_, m_ = np.zeros((h, at0), np.float32), np.zeros((h, at0), bool); g_[:H, :W] = lum(A.look[..., :3]); m_[:H, :W] = LA & U; by_ = dict(guide=(g_, m_), q=4, sizes=((7, 4), (6, 4), (5, 3)), whole=.6)          # (pieces as large as a tuft with its surroundings, or none would have its tufts in the right places; and behind each measured tuft is a spot no photo saw: wholly measured pieces have no tufts)
        ok, at, used = stitch(side(lambda b: b.look), V, U_, side(lambda b: b.good), side(lambda b: b.broad), side(lambda b: b.fine / usual, 1.), W, [(x, x + b.W) for b, x in zip(blocks[1:], x0[1:])], seed=seed, **by_); ok = ok[:H, :W] & U[:ok.shape[0], :ok.shape[1]]
        if not ok.any(): return none[0], "nothing to take", None
        ty, tx = np.nonzero(ok); sy, sx = at[ty, tx].T; IM = side(lambda b: b.im); own = A.broad
        if paint is not None:          # the painted ground's own detail between .12 and 1 m, on the patch's broad colours; of the copies only what is finer
            g3 = np.stack([(np.arange(W) + .5 - W / 2)[None] / F * A.base, (np.arange(H) + .5 - H / 2)[:, None] / F * A.base, A.base], -1) @ M + eye; p_ = np.asarray(paint(g3[..., 0], g3[..., 1]), np.float32)[..., ::-1]; wide_ = blur(p_, 1. / px); q_ = np.log((blur(p_, KEEP / px) + 15) / (wide_ + 15)); mine_ = np.log((A.finer(KEEP) + 15) / (A.broad + 15)); d_ = np.log((lum(wide_) + 15) / (lum(A.broad) + 15)); d_ = d_ - np.median(d_[U]); w_ = blur(np.exp(-(d_ / .18) ** 2), .5 / px)[..., None]          # (where the painted ground's broad colours aren't the patch's it shows something else there: a road whose picture is put together from two photos gave a white stripe. Then the patch's own detail, soft as it is)
            q_ = np.exp((w_ * q_ + (1 - w_) * mine_).clip(-.8, .15)); q_[LA] = 1; own = ((A.broad + 15) * q_ - 15).clip(0, 255)
            band = lambda v, on: np.sqrt(blur(np.where(on, np.log(lum(v).clip(.2, 5)) ** 2, 0), 1. / px) / np.maximum(blur(on, 1. / px), 1e-3)); usual_ = [np.median(band((b.finer(KEEP) + 15) / (b.broad + 15), b.good)[b.good]) for b in blocks if b.good.sum() > 300]; share_ = (band(q_, A.has) / max(float(np.median(usual_)), 1e-3)).clip(0, 1) if usual_ else np.ones((H, W)); share_[LA] = 0          # (where the painted ground is soft too, the copies keep more of theirs; and all of it where they were chosen by the photo)
            BR, BR_ = side(lambda b: b.finer(KEEP)), side(lambda b: b.broad); mix = share_[ty, tx][:, None].astype(np.float32); low_ = np.zeros((H, W, 3), np.float32); low_[ty, tx] = BR_[sy, sx] + mix * (BR[sy, sx] - BR_[sy, sx])
        else: low_ = np.zeros((H, W, 3), np.float32); low_[ty, tx] = side(lambda b: b.broad)[sy, sx]
        l0, l1 = lum(own)[ty, tx] + 15, lum(low_)[ty, tx] + 15; gain = np.zeros((H, W), np.float32); gain[ty, tx] = (l0 / l1).clip(.35, 1.5); shift = np.zeros((H, W, 3), np.float32); shift[ty, tx] = own[ty, tx] - gain[ty, tx][:, None] * low_[ty, tx]; full = A.im.copy(); full[ty, tx] = gain[ty, tx][:, None] * IM[sy, sx] + shift[ty, tx]; low = cv2.GaussianBlur(full, (0, 0), 2); which = np.full((H, W), -1)
        kinds, inv = np.unique(np.stack([np.searchsorted(x0, sx, "right") - 1, sy - ty, sx - tx], 1), axis=0, return_inverse=True); inv = inv.ravel(); which[ty, tx] = inv; y0, y1 = np.full(len(kinds), H), np.zeros(len(kinds), int); np.minimum.at(y0, inv, ty); np.maximum.at(y1, inv, ty); turn = [None] + [M.T @ b.M for b in blocks[1:]]; note = []
        held, loose = cKDTree(P), max(.25, 2.5 * float(np.median(S[todo])) if todo.any() else .25)          # (where the surface steps back the evened-out one hangs between the two: copies on it were black leaves in the air)
        for v in range(len(s.G)):          # the same pieces for each version
            g = s.G[v]; rows = {k: [] for k in KEYS}; got = 0
            for k, (b, oy, ox) in enumerate(kinds):
                j, u, w, iu, iw, off, fair = blocks[b].lot[v]; bw = blocks[b].W; ox = ox - x0[b]; r0, r1 = np.searchsorted(iw, [y0[k] + oy, y1[k] + oy + 1]); i = np.arange(r0, r1); i = i[fair[i] & (np.abs(off[i]) < skin)]; y, x = iw[i] - oy, iu[i] - ox; m = (y >= 0) & (x >= 0) & (y < H) & (x < W); m[m] = which[y[m], x[m]] == k; i, y, x = i[m], y[m], x[m]
                if not len(i): continue
                d_ = A.base[y, x] + off[i]; p = np.stack([(u[i] - ox - W / 2) / F * d_, (w[i] - oy - H / 2) / F * d_, d_], 1) @ M + eye; m = held.query(p, workers=2)[0] < loose; i, y, x, p = i[m], y[m], x[m], p[m]
                if not len(i): continue
                row, cov = g["b"][j[i]].copy(), g["cov6"][j[i]]; row, cov = turned(row, cov, turn[b], s.Rv) if b else (row, cov); c = (gain[y, x][:, None] * row[:, 24:27] + shift[y, x]).clip(0, 255); row[:, :12] = s.place(p); row[:, 24:27] = c.round().astype(np.uint8); got += len(i)
                for k2, v2 in dict(b=row, enu=p, cov6=cov, opacity=g["opacity"][j[i]], rgb=c.astype(np.float64), big=g["big"][j[i]], gone=np.zeros(len(i), bool)).items(): rows[k2].append(v2)
            j, u, w, iu, iw, off, fair = A.lot[v]; out = ok[iw, iu] & (off > -2.5 * skin) & (off < skin); b_ = out & (off > -.85 * skin); back = j[b_]; und = {k: g[k][back].copy() for k in KEYS}; ray = und["enu"] - eye; und["enu"] = und["enu"] + under * ray / np.linalg.norm(ray, axis=1, keepdims=True); c_ = low[iw[b_], iu[b_]].clip(0, 255); und["b"][:, :12] = s.place(und["enu"]); und["b"][:, 24:27] = c_.round().astype(np.uint8); und["rgb"] = c_.astype(np.float64)
            g["gone"][j[out]] = True; s.add(v, {k: np.concatenate(rows[k] + [und[k]]) for k in KEYS}); note.append(f"{out.sum():,} splats out, {got:,} in, {len(back):,} under them")
        mark = A.im.copy(); mark[U & ~ni.binary_erosion(U, iterations=2)] = (255, 60, 60); there = np.bincount(np.searchsorted(x0, sx, "right") - 1, minlength=len(blocks)) / len(sx); return np.unique(A.who[ok]), f"{U.sum() * px ** 2:.1f} m2, {used} pieces, {there[0]:.0%} of it from beside it: " + "; the lighter one: ".join(note), (A.im, mark, full)

    def save(s, outs):
        for v, to in enumerate(outs): g, m, n = s.G[v], s.m[v], s.n0[v]; res = g["b"][:m][~g["gone"][:m]]; res.tofile(to); print(f"{n:,} splats, {g['gone'][:n].sum():,} out, {s.put[v]:,} put in -> {len(res):,}: {to}")

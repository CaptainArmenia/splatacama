"""skyline.py <scene> [<splats version or file.splat>] [--land <version>] [--fill out.splat [--also light.splat out_light.splat]] [--out checks/skyline/<site>_<version>.jpg]     what stands against the sea and the sky, compared with every photo
taken where visitors stand. Six faults that no other check knows (Pirca 2 of Caleta Ardiles, 30 Dec 2026: a finished scene had them all):
 TOO MUCH  splats where photos show open sea or sky: a grey wedge on top of a rock 95 m off, brown balls on a crest 45 m off. (sky_scraps.py asks for the sky only, and for four photos; beside a rock by the sea it is the water that shows it.)
 BLURRED   far splats with less than half of the photo's detail: a grey slab, puffs. The training makes them where it got only a few points to begin with.
 UNTAUGHT  large far splats at the edge of every photo that has them: soft balls on top of rocks that the frame cuts off (El aguilucho, 205 m off).
 MISSING   land in the photo, and the scene has the sea or the sky there: no splats, and the painted sheet doesn't stand before either. A ridge 190 m off and a headland 650 m off, which only the higher photos show over the crest before them: shore_points.py compares
           each photo with ten that look the same way, most of them stood too low to see that far, and the few points left made the slab. painted_hills.py can't know it (nothing is painted there), nor lost.py (it wants water all round a rock).
 SHEET     the painted ground sticking out beside a rock into the open: a smooth pillar behind a rock of which only the front was measured.
 SLITS     thin lines of sea or sky between two pieces of rock, because the farther one ends where the nearer one hid it from its photo: from higher up a crack opens. No photo can show them; they are looked for from places visitors reach.
Without --fill it only says so, and draws the worst (photo, the same with the fault in red, the scene; blue: sea or sky, brown: painted land). LOOK at the picture.
--fill makes them right. What is too much goes (what only reaches out is made smaller); the sheet comes down until no two photos contradict it (--sheet); slits are closed with a few pixels more of what stands farther back (--slits, INVENTED). What is blurred or untaught goes and is made anew like what is missing: splats from ONE photo for each place, the one that shows it best (one_splats.py). REAL picture. The distance
is measured anew for these pixels alone, against the other photos (the depth maps compare whole squares of a photo: beside a nearer edge they give the edge's distance to what lies behind it); between the blocks measured it is carried on. A new splat that two other photos look past goes again. INVENTED is only the foot (--foot):
behind a nearer edge a slope goes on down to the painted ground, its own picture mirrored, or water would show under it from higher up. The distances used stay in env2/<scene>/skyline/. Nothing within --from metres of the middle is touched.
--whole all.splat --fill out.splat --cap 1999000: for a finished computer's file. Thinning chooses by what a page shows, and there a crest 185 m off is ten pixels high: it keeps a third of its splats and half of its detail (El aguilucho, 30 Dec 2026: 2.6 square
degrees, none in the whole file). So the farthest splats (--ring) are the whole file's own again, and those of nearer places that are blurred in the thinned file only; as many of the smallest others go as the limit asks for. Refitting the few that were left closed
their holes and made them softer still."""
import argparse, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault("NUMBA_NUM_THREADS", "8")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "../../tools"))
import cv2, numba, numpy as np, scene_check, visitor
from scipy import ndimage as nd
from shore_lib import Shore, Land, plates
ONE = os.path.join(HERE, "../../tools/one_splats.py"); BATCH = 5
box = lambda n: np.ones((n, n), np.uint8)


@numba.njit(parallel=True, cache=True)
def walk(P, c, R, Z, W, far):          # where each line of sight meets the painted sheet: 0 nowhere, 1 land, 2 water
    n, cols, rows = len(P), R.shape[1], R.shape[0]; o = np.zeros(n, np.uint8)
    for i in numba.prange(n):
        d = P[i]; t = 3.
        while t < far:
            x, y, z = c[0] + d[0] * t, c[1] + d[1] * t, c[2] + d[2] * t; r = np.hypot(x, y); g = int((np.arctan2(x, y) % (2 * np.pi)) / (2 * np.pi) * cols + .5) % cols; a, b = 0, rows - 1
            if r > R[b, g]: break
            while b - a > 1:
                m = (a + b) // 2
                if R[m, g] > r: b = m
                else: a = m
            f = (r - R[a, g]) / max(R[b, g] - R[a, g], 1e-6); q = Z[a, g] * (1 - f) + Z[b, g] * f
            if z < q: o[i] = 2 if (W[a, g] if f < .5 else W[b, g]) else 1; break
            t += max(.25, min(.004 * t, .3 * (z - q) / max(-d[2], .02)) if z - q > 1 else .004 * t)
    return o


@numba.njit(parallel=True, cache=True)
def meet(P, c, R, Z, far):          # how far along each line of sight the painted sheet is met (0: nowhere)
    n, cols, rows = len(P), R.shape[1], R.shape[0]; o = np.zeros(n, np.float32)
    for i in numba.prange(n):
        d = P[i]; t = 3.
        while t < far:
            x, y, z = c[0] + d[0] * t, c[1] + d[1] * t, c[2] + d[2] * t; r = np.hypot(x, y); g = int((np.arctan2(x, y) % (2 * np.pi)) / (2 * np.pi) * cols + .5) % cols; a, b = 0, rows - 1
            if r > R[b, g]: break
            while b - a > 1:
                m = (a + b) // 2
                if R[m, g] > r: b = m
                else: a = m
            q = Z[a, g] + (Z[b, g] - Z[a, g]) * (r - R[a, g]) / max(R[b, g] - R[a, g], 1e-6)
            if z < q: o[i] = t; break
            t += max(.25, min(.004 * t, .3 * (z - q) / max(-d[2], .02)) if z - q > 1 else .004 * t)
    return o


@numba.njit(parallel=True, cache=True)
def many(P, C, O, K, on, Rs, ts, F, W, H, Im, T, Z):          # several photos' views at once
    for j in numba.prange(len(Rs)):
        im, t, z, _, _, _ = visitor.draw(P, C, O, K, on, Rs[j], ts[j], F, W / 2, H / 2, W, H, .3, 0.); Im[j] = im; T[j] = t; Z[j] = z


@numba.njit(parallel=True, cache=True)
def reach(pts, R, c, F, W, H, deep, n):          # which of each splat's points (its middle, or that and the ends of its two longer axes) lie in this photo's open sea or sky: n counts them up
    for i in numba.prange(len(pts)):
        for k in range(pts.shape[1]):
            x, y, z = pts[i, k, 0] - c[0], pts[i, k, 1] - c[1], pts[i, k, 2] - c[2]; q = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z
            if q < 2: continue
            u, v = (R[0, 0] * x + R[0, 1] * y + R[0, 2] * z) / q * F + W / 2, (R[1, 0] * x + R[1, 1] * y + R[1, 2] * z) / q * F + H / 2
            if 0 <= u < W and 0 <= v < H and deep[int(v), int(u)]: n[i, k] += 1


@numba.njit(parallel=True, cache=True)
def sweep(ray, c, a, B, zs, Rs, Cs, F, W, H, G, inside, who):          # how well a few pixels of one photo (their lines of sight, their greys) match each other photo, at each distance: correlation over these pixels alone, so that a near edge beside them doesn't count, and without the slope of
    n, S = len(ray), np.full((len(zs), len(who)), -1., np.float32)          # light to dark across them (B: 1, right, down, made orthonormal; a: the greys without it, of length 1), which matches anywhere
    for k in numba.prange(len(zs)):
        for m in range(len(who)):
            j = who[m]; R, ab, bb, b0, b1, b2, t = Rs[j], 0., 0., 0., 0., 0., 0
            for q in range(n):
                x, y, z = c[0] + ray[q, 0] * zs[k] - Cs[j, 0], c[1] + ray[q, 1] * zs[k] - Cs[j, 1], c[2] + ray[q, 2] * zs[k] - Cs[j, 2]; d = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z
                if d < 2: break
                u, v = (R[0, 0] * x + R[0, 1] * y + R[0, 2] * z) / d * F + W / 2 - .5, (R[1, 0] * x + R[1, 1] * y + R[1, 2] * z) / d * F + H / 2 - .5
                if not (0 <= u < W - 1 and 0 <= v < H - 1): break
                iu, iv = int(u), int(v)
                if not inside[j, iv, iu]: break
                fu, fv = u - iu, v - iv; b = (G[j, iv, iu] * (1 - fu) + G[j, iv, iu + 1] * fu) * (1 - fv) + (G[j, iv + 1, iu] * (1 - fu) + G[j, iv + 1, iu + 1] * fu) * fv; ab += a[q] * b; bb += b * b; b0 += b * B[q, 0]; b1 += b * B[q, 1]; b2 += b * B[q, 2]; t += 1
            if t == n:
                w = bb - b0 * b0 - b1 * b1 - b2 * b2
                if w > 4. * n: S[k, m] = ab / np.sqrt(w)
    return S


class Scene:
    def __init__(s, scene, land_folder, land):
        s.scene, s.E = scene, Shore(scene); E = s.E; s.L = Land(land_folder, land); s.far = float(s.L.R.max()) * 1.02; s.around = visitor.limits(scene)["around"]; near = [i for i in E.have if np.hypot(*E.C[i][:2]) < s.around + 8]
        s.ids, s.only_far = near or list(E.have), not near; s.X, s.Y = np.meshgrid((np.arange(E.W) + .5 - E.W / 2) / E.F, (np.arange(E.H) + .5 - E.H / 2) / E.F); s.deg = np.degrees(1 / E.F) ** 2; s.kept = {}; s.D = {}; s.sea = None; s.grey = np.zeros((len(E.names), E.H, E.W), np.uint8); s.full = np.zeros((len(E.names), E.H, E.W), bool); s.open_ = {}; s.found = {}; s.ready()

    def ready(s, room=4, like=30):          # every photo once: its greys, where it has a picture, and where it shows nothing but the open: well inside, and as the open looks round there (a thin twig doesn't, though the mask has it so)
        E = s.E

        def one(i):
            im, inside, m = E.photo(i), E.inside(i, edge=8), E.mask(i); s.grey[i] = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), .7); s.full[i] = inside; o = (m != 0) & inside; land = (m == 0) & inside; d = cv2.distanceTransform(o.astype(np.uint8), cv2.DIST_L2, 3)
            if i in s.ids: s.kept[i] = (im, land, d.clip(0, 40).astype(np.uint8), inside, m)
            if o.mean() < .002: return
            if i in s.ids:          # the masks take a corner of water between rocks for land here and there: what has the colour of the sea or the sky close by isn't missing land
                h, w = E.H // 4, E.W // 4; q = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32); like_ = np.zeros((E.H, E.W), bool); G = lambda a: cv2.GaussianBlur(a, (0, 0), 12); up_ = lambda a: cv2.resize(a, (E.W, E.H), interpolation=cv2.INTER_LINEAR)
                for kind in (1, 2):
                    k = cv2.resize(cv2.erode(((m == kind) & inside).astype(np.uint8), box(9)).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
                    if k.sum() < 30: continue
                    n = G(k); mean = G(q * k[..., None]) / np.maximum(n, 1e-4)[..., None]; dev = np.sqrt(np.maximum(G(((q - mean) ** 2).mean(-1) * k) / np.maximum(n, 1e-4), 1)); like_ |= (up_(n) > .004) & (np.abs(im - up_(mean)).max(2) < np.clip(2.5 * up_(dev), 14, 30))
                s.kept[i] = (im, land & ~cv2.morphologyEx(like_.astype(np.uint8), cv2.MORPH_OPEN, box(3)).astype(bool), *s.kept[i][2:])
            f = cv2.resize(im, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA).astype(np.float32); k = cv2.resize(o.astype(np.float32), (f.shape[1], f.shape[0]), interpolation=cv2.INTER_AREA); mean = cv2.GaussianBlur(f * k[..., None], (0, 0), 4) / np.maximum(cv2.GaussianBlur(k, (0, 0), 4), 1e-3)[..., None]; s.open_[i] = ((d > room) & (np.abs(im - cv2.resize(mean, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR)).max(2) < like)).astype(np.uint8)
        E.mask(E.have[0])          # (loads what the threads share)
        with ThreadPoolExecutor(5) as ex: list(ex.map(one, E.have))

    def votes(s, pts):          # in how many photos each of these points (n, k, 3) lies in the open
        n = np.zeros(pts.shape[:2], np.int16)
        for i, q in s.open_.items(): reach(pts, s.E.R[i].astype(float), s.E.C[i].astype(float), s.E.F, s.E.W, s.E.H, q, n)
        return n

    def far_off(s, i, v, u, wide=22, high=15, nearest=40, farthest=1700):          # how far off these pixels of photo i are, block by block: middles, distances, how sure (0 to 1). Each block is tried upright and as a slope; how strongly the other photos agree is added up over them, the ones
        # taken close by counting most (a ridge that only two others show was lost in the mean of the best three: photos that can't even see it matched somewhere by chance); the depth map gives a hint, no more
        E = s.E; o = []; base = np.linalg.norm(E.C - E.C[i], axis=1); zs = np.exp(np.arange(np.log(nearest), np.log(farthest), .01)); rng = np.random.default_rng(0); R, C = E.R.astype(float), E.C.astype(float); D = s.depth(i)[v, u]; near = np.array([j for j in E.have if 2.5 < base[j] < 60]); near = near[np.argsort(base[near])]
        hint = lambda d: (lambda h: np.convolve(np.pad(h, 4, mode="edge"), np.hanning(7) / np.hanning(7).sum(), "same")[4:-4])(np.histogram(np.log(d), np.append(np.log(zs) - .005, np.log(zs[-1]) + .005))[0] / len(d)) * 8 if len(d) > 15 else np.zeros(len(zs))
        whole = hint(D[D > 0]).clip(0, 1); bv = (v - v.min()) * max(round((np.ptp(v) + 1) / high), 1) // (np.ptp(v) + 1)
        for r in range(bv.max() + 1):
            row = np.flatnonzero(bv == r); n = max(round((np.ptp(u[row]) + 1) / wide), 1) if len(row) else 0
            for b in range(n):
                k = row[(u[row] - u[row].min()) * n // (np.ptp(u[row]) + 1) == b]
                if len(k) < 30: continue
                k = k if len(k) < 330 else rng.choice(k, 330, replace=False); a = s.grey[i][v[k], u[k]].astype(np.float64); mid = (u[k].mean(), v[k].mean())
                Q = np.linalg.qr(np.c_[np.ones(len(k)), u[k] - mid[0], v[k] - mid[1] + 1e-6 * np.arange(len(k)) ** 2])[0]; a = a - Q @ (Q.T @ a); size = np.linalg.norm(a)
                if size < 3 * len(k) ** .5: continue
                a = a / size; ray = np.stack([(u[k] + .5 - E.W / 2) / E.F, (v[k] + .5 - E.H / 2) / E.F, np.ones(len(k))], 1) @ R[i]; x = np.einsum("nij,nj->ni", R[near], C[i] + ray.mean(0) * 300 - C[near]); who = near[(x[:, 2] > 5) & (np.abs(x[:, 0]) < .52 * E.W / E.F * x[:, 2]) & (np.abs(x[:, 1]) < .52 * E.H / E.F * x[:, 2])]; who = np.concatenate([who[:8], who[8:][::max(len(who[8:]) // 6, 1)][:6]])
                if not len(who): continue
                w = 1 / (1 + (base[who] / 20) ** 2); down = -ray[:, 2] / np.hypot(ray[:, 0], ray[:, 1]); t0 = np.median(down); S = np.zeros(len(zs)); d = D[k]; d = d[d > 0]
                for slope in (None, .3, .08): f = np.ones(len(k)) if slope is None else ((max(t0, .02) + slope) / np.maximum(down - t0 + max(t0, .02) + slope, 1e-3)).clip(.75, 1.33); S = np.maximum(S, (np.maximum(sweep(ray * f[:, None], C[i], a, Q, zs, R, C, E.F, E.W, E.H, s.grey, s.full, who) - .5, 0) * w).sum(1))
                S = S * (.8 if len(who) == 1 else 1) + .12 * hint(d).clip(0, 1) + .06 * whole; peaks = []; q = S.copy()          # (one other photo alone can agree by chance: it counts for less)
                for _ in range(5): j = int(q.argmax()); peaks.append((np.log(zs[j]), S[j])); q[max(j - 7, 0):j + 8] = -1
                o.append((mid, np.array(peaks), size / len(k) ** .5, S.max()))
        if not o: return np.zeros((0, 6))
        M = np.array([q[0] for q in o]); P = np.stack([q[1] for q in o]); at = np.zeros(len(o), int); d = np.hypot(M[:, None, 0] - M[None, :, 0], M[:, None, 1] - M[None, :, 1]); beside = [np.flatnonzero((d[k] < 48) & (d[k] > 0)) for k in range(len(o))]; clear = (P[:, 0, 1] - P[:, 1, 1]).clip(0, .3) + .05
        for _ in range(8):          # neighbours decide together: of its five best distances each block takes one that both the photos and the blocks beside it speak for
            before = at.copy()
            for k in np.argsort(clear):
                n = beside[k]
                if len(n): z = P[n, at[n], 0]; at[k] = int((P[k, :, 1] - .3 * np.average(np.minimum(np.abs(P[k, :, 0][:, None] - z), .25) / .25, axis=1, weights=clear[n])).argmax())
            if (at == before).all(): break
        got = P[np.arange(len(o)), at]; other = np.where(np.arange(5)[None] == at[:, None], -1, P[:, :, 1]).max(1); return np.c_[M, np.exp(got[:, 0]), np.clip((got[:, 1] - .2) / .3, 0, 1) * np.clip(.4 + (got[:, 1] - other) / .15, .15, 1), [q[2] for q in o], got[:, 1]]          # (and how many grey levels its picture varies by, how strongly the photos agree)

    arrays = staticmethod(lambda g: tuple(np.ascontiguousarray(g[k].astype(np.float64)) for k in ("enu", "cov6", "opacity", "rgb")))

    def splats(s, path): s.S = s.arrays(visitor.load(s.scene, path)); return s

    def photo(s, i):          # the photo, its land, how far inside the open (sea or sky) each pixel lies, where the photo has a picture at all; kept as bytes
        if i not in s.kept:
            E = s.E; inside = E.inside(i, edge=8); m = E.mask(i); land = (m == 0) & inside; s.kept[i] = (E.photo(i), land, cv2.distanceTransform(((m != 0) & inside).astype(np.uint8), cv2.DIST_L2, 3).clip(0, 40).astype(np.uint8), inside, m)
        return s.kept[i]

    def depth(s, i):
        if i not in s.D: s.D[i] = s.E.depths([i])[i].astype(np.float16)
        return s.D[i].astype(np.float32)

    def views(s, ids, S=None):          # photo, the splats' picture, how open they leave it, their distance
        S = S or s.S; E = s.E; on = np.ones(len(S[0]), bool)
        for k in range(0, len(ids), BATCH):
            q = ids[k:k + BATCH]; Im, T, Z = np.zeros((len(q), E.H, E.W, 3), np.float32), np.ones((len(q), E.H, E.W), np.float32), np.zeros((len(q), E.H, E.W), np.float32); R = np.stack([E.R[i] for i in q]).astype(float); many(*S[:3], S[3], on, R, np.stack([-E.R[i] @ E.C[i] for i in q]).astype(float), E.F, E.W, E.H, Im, T, Z)
            for j, i in enumerate(q): yield i, Im[j], T[j], np.where(T[j] < .5, Z[j] / np.maximum(1 - T[j], 1e-3), 0)

    def sheet(s, i, q):          # what the painted sheet has at these pixels
        o = np.ones(q.shape, np.uint8); at = np.nonzero(q)
        if len(at[0]): d = np.stack([s.X[at], s.Y[at], np.ones(len(at[0]))], 1) @ s.E.R[i]; d /= np.linalg.norm(d, axis=1, keepdims=True); o[at] = walk(np.ascontiguousarray(d), s.E.C[i].astype(float), s.L.R, s.L.Z, s.L.wet, s.far)
        return o

    def water(s, i, v, u):          # the colours (blue, green, red) the scene's own painted sea has along these lines of sight: at the sea's height, as the app looks them up
        d = np.stack([(u + .5 - s.E.W / 2) / s.E.F, (v + .5 - s.E.H / 2) / s.E.F, np.ones(len(u))], 1) @ s.E.R[i]; return s.paint(i, d, (s.E.C[i][2] - s.E.sea) / np.maximum(-d[:, 2], 1e-4))

    def paint(s, i, d, t):          # what is painted on the sheet as far as t along these lines of sight
        if s.sea is None: s.sea = cv2.imread(f"{s.L.app}/{s.L.name}_land.webp"); s.sea = cv2.resize(s.sea, (s.sea.shape[1] // 4, s.sea.shape[0] // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
        E, L = s.E, s.L; x, y = E.C[i][0] + d[:, 0] * t, E.C[i][1] + d[:, 1] * t; r = np.hypot(x, y).clip(5, L.R.max() * .98); g = np.arctan2(x, y) % (2 * np.pi) / (2 * np.pi); col = (g * L.cols).astype(int) % L.cols; row = np.zeros(len(d))
        for c in np.unique(col): k = col == c; row[k] = np.interp(r[k], L.R[:, c], L.row[:, c])
        h, w = s.sea.shape[:2]; return s.sea[(row * h).astype(int).clip(0, h - 1), (g * w).astype(int) % w]

    def place(s, i, v, u, z): return (np.stack([(u + .5 - s.E.W / 2) / s.E.F, (v + .5 - s.E.H / 2) / s.E.F, np.ones(len(u))], 1) * z[:, None]) @ s.E.R[i] + s.E.C[i]


# ---- too much

def ends(g, at):          # each splat's five points: its middle, and the ends of its two longer axes
    c = g["cov6"][at].astype(np.float64); A = np.empty((len(at), 3, 3))
    for k, (a, b) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))): A[:, a, b] = A[:, b, a] = c[:, k]
    w, V = np.linalg.eigh(A); w = 1.3 * np.sqrt(np.maximum(w, 0)); p = g["enu"][at].astype(np.float64); a1, a2 = V[:, :, 2] * w[:, 2:], V[:, :, 1] * w[:, 1:2]; return np.stack([p, p + a1, p - a1, p + a2, p - a2], 1)


def too_much(s, path, near, photos=2):          # splats that lie in, or reach into, the open of --photos photos and more
    g = visitor.load(s.scene, path); at = np.flatnonzero(np.hypot(g["enu"][:, 0], g["enu"][:, 1]) > near); n = s.votes(ends(g, at)); out = n[:, 0] >= photos; rim = ~out & (n.max(1) >= photos); return g, at[out], at[rim], n[out, 0]


def clean(s, src, out, near):          # the file without them
    g, bad, rim, n = too_much(s, src, near); b = g["b"].copy(); z = b[rim, 12:24].copy().view("<f4").reshape(-1, 3); o = np.argsort(z, 1)[:, 1:]; np.put_along_axis(z, o, np.take_along_axis(z, o, 1) * .5, 1); b[rim, 12:24] = z.view(np.uint8).reshape(-1, 12); keep = np.ones(len(b), bool); keep[bad] = False; b[keep].tofile(out); e = g["enu"][bad]; return e, n, len(rim)


def groups(e, link):          # places: points nearer to each other than `link`
    if not len(e): return np.zeros(0, int)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    q = cKDTree(e).query_pairs(link, output_type="ndarray"); return connected_components(coo_matrix((np.ones(len(q)), (q[:, 0], q[:, 1])), (len(e), len(e))), directed=False)[1]


# ---- the painted sheet in the open

def sheet_open(s, near, photos=2, farthest=900, only=None):          # the sheet's points, and three places along each of its edges, that stand where --photos photos and more look through to the open: which of the two ends is the higher one, and how many photos
    L = s.L; g = np.arange(L.cols) / L.cols * 2 * np.pi; V = np.stack([L.R * np.sin(g), L.R * np.cos(g), L.Z], -1); on = (L.R > near) & (L.R < farthest) & ~L.wet; I = np.arange(L.R.size).reshape(L.R.shape); a, b, f = [], [], []
    for q in ((np.roll(I, -1, 1), np.roll(on, -1, 1)), (np.vstack([I[1:], I[-1:]]), np.vstack([on[1:], on[-1:] & False]))):
        w = on & q[1]
        if only is not None: w &= only.ravel()[I] | only.ravel()[q[0]]
        for t in (0., .25, .5, .75): a.append(I[w]); b.append(q[0][w]); f.append(np.full(w.sum(), t))
    a, b, f = (np.concatenate(q) for q in (a, b, f)); P = V.reshape(-1, 3); n = s.votes((P[a] * (1 - f)[:, None] + P[b] * f[:, None])[:, None].astype(np.float64))[:, 0]; k = n >= photos; top = np.where(f == 0, a, np.where(P[a, 2] > P[b, 2], a, b)); return top[k], n[k], P


def lower(s, near, step=.25, most=16.):          # they come down until no two photos contradict them, not under the sea. Behind a rock that only its front was measured of, the sheet stood on at the rock's height and stuck out beside it: a smooth beige pillar 97 m off, before the sea that 55 photos show there
    L = s.L; z0 = L.Z.copy(); sea = s.E.sea + np.stack([L.R * np.sin(np.arange(L.cols) / L.cols * 2 * np.pi), L.R * np.cos(np.arange(L.cols) / L.cols * 2 * np.pi)], -1) @ s.E.lean + .05; only = None
    for turn in range(int(most / step)):
        top, n, _ = sheet_open(s, near, only=only); top = np.unique(top); z = L.Z.ravel(); top = top[(z[top] > sea.ravel()[top]) & (z0.ravel()[top] - z[top] < most)]
        if not len(top): break
        z = z.copy(); z[top] = np.maximum(z[top] - step, sea.ravel()[top]); L.Z = z.reshape(L.Z.shape); only = np.zeros(L.R.size, bool); only[top] = True; only = nd.binary_dilation(only.reshape(L.R.shape), np.ones((3, 3), bool)); only[:, 0] |= only[:, -1]; only[:, -1] |= only[:, 0]
    return z0 - L.Z


# ---- blurred

def blurred(s, i, im, T, Z, far, ratio=.45, grow=.65, least=.03):          # the pixels where far splats against the sea or the sky show less than half the detail of photo i, grown over what hangs together with them: all of a slab, also where it stands before the sea
    ph, land, open_, inside, _ = s.photo(i); P = np.stack([s.X * Z, s.Y * Z, Z], -1) @ s.E.R[i] + s.E.C[i]; d = np.hypot(P[..., 0], P[..., 1]); g = (Z > 0) & (d > far) & (T < .4) & (cv2.erode(land.astype(np.uint8), box(5)) > 0)
    if g.sum() < 60: return None
    grey = np.float32([.11, .59, .3]); a = ph.astype(np.float32) @ grey; b = im[..., ::-1] @ grey * (255 if im.max() <= 1.6 else 1) + T * 120; k = g.astype(np.float32); fine = []; w = np.maximum(cv2.GaussianBlur(k, (0, 0), 6), 1e-3)
    for q in (a, b): q = np.where(g, q, cv2.GaussianBlur(q * k, (0, 0), 6) / w).astype(np.float32); q -= cv2.GaussianBlur(q, (0, 0), 2.5); fine.append(np.sqrt(cv2.GaussianBlur(q * q, (0, 0), 5)))
    core = cv2.morphologyEx((g & (fine[1] < ratio * fine[0]) & (fine[0] > 4)).astype(np.uint8), cv2.MORPH_OPEN, box(3)); over = cv2.morphologyEx(((Z > 0) & (d > far) & (T < .8) & (open_ > 2)).astype(np.uint8), cv2.MORPH_OPEN, box(7)); wide = cv2.morphologyEx((g & (fine[1] < grow * fine[0]) & (fine[0] > 3)).astype(np.uint8) | over, cv2.MORPH_CLOSE, box(7)); n, lab = cv2.connectedComponents(wide)
    good = np.flatnonzero(np.bincount(lab[core > 0], minlength=n) * s.deg >= least); good = good[good > 0]
    rim = np.bincount(lab[cv2.dilate((open_ > 2).astype(np.uint8), box(17)) > 0], minlength=n); good = good[rim[good] > 30]          # (inland, before the painted ground, a blur is no hole: far ground that the training left soft)
    return (np.isin(lab, good), Z.astype(np.float32)) if len(good) else None


def lie_in(s, e, marks):          # which splats make them
    out = np.zeros(len(e), bool); E = s.E
    for i, (m, Z) in marks.items():
        x = (e - E.C[i]) @ E.R[i].T; z = np.maximum(x[:, 2], .1); u, v = np.floor(x[:, 0] / z * E.F + E.W / 2).astype(int), np.floor(x[:, 1] / z * E.F + E.H / 2).astype(int); k = np.flatnonzero((x[:, 2] > 20) & (u >= 0) & (v >= 0) & (u < E.W) & (v < E.H)); wide = cv2.dilate(m.astype(np.uint8), box(9)) > 0; q = np.where(m, Z, 0).astype(np.float32); q = np.where(q > 0, q, cv2.dilate(q, box(9))); k = k[wide[v[k], u[k]]]; out[k[np.abs(z[k] - q[v[k], u[k]]) < .06 * z[k]]] = True
    return out


def untaught(s, g, far, inside=16, more=1.5):          # far splats much larger than those round them that no photo has seen well inside its frame: nothing told them how large to be. Rocks 205 m off, cut off by the upper edge of three photos, ended in soft balls against the sky (El aguilucho: 121 of 250,000 far splats, and no other one).
    # Which, how large those round them are against them, and the photos that have them at their edge. (Taken out, the rocks ended in a straight cut, the photo's own edge. As large as their neighbours they are a crest)
    from scipy.spatial import cKDTree
    e = g["enu"]; r = np.hypot(e[:, 0], e[:, 1]); wide = np.sort(g["sig"], 1)[:, 1]; k = np.flatnonzero((r > far) & (wide > np.maximum(.3, .0016 * r))); best = np.full(len(k), -1.); at = {}
    for j in s.E.have if len(k) else []:
        x = (e[k] - s.E.C[j]) @ s.E.R[j].T; z = np.maximum(x[:, 2], .1); u, v = np.floor(x[:, 0] / z * s.E.F + s.E.W / 2).astype(int), np.floor(x[:, 1] / z * s.E.F + s.E.H / 2).astype(int); m = np.flatnonzero((x[:, 2] > 2) & (u >= 0) & (v >= 0) & (u < s.E.W) & (v < s.E.H))
        if len(m): d = cv2.distanceTransform(np.pad(s.full[j].astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1][v[m], u[m]]; best[m] = np.maximum(best[m], d); at[j] = m
    low = best < inside; rest = np.setdiff1d(np.flatnonzero(r > far * .9), k[low])
    if not low.any() or len(rest) < 40: return k[:0], np.zeros(0), []
    size = np.median(wide[rest][cKDTree(e[rest]).query(e[k[low]], k=24)[1]], 1); big = wide[k[low]] > more * size; ok = np.flatnonzero(low)[big]; return k[ok], (size / wide[k[low]])[big], sorted(j for j, m in at.items() if np.isin(m, ok).any())


# ---- slits

@numba.njit(parallel=True, cache=True)
def behind(v, u, Z, T, r):          # for open pixels between land: the pixel nearest to each that shows what stands farthest back within r pixels (the third farthest value: one odd pixel doesn't count), and the one its colour comes from (the same picture, mirrored)
    n, H, W = len(v), Z.shape[0], Z.shape[1]; q = np.full((n, 2), -1, np.int64); m = np.full((n, 2), -1, np.int64)
    for i in numba.prange(n):
        a, b, c, d = max(v[i] - r, 0), min(v[i] + r + 1, H), max(u[i] - r, 0), min(u[i] + r + 1, W); far = np.zeros(3)
        for y in range(a, b):
            for x in range(c, d):
                if T[y, x] < .5 and Z[y, x] > far[2]:
                    k = 2
                    while k > 0 and Z[y, x] > far[k - 1]: far[k] = far[k - 1]; k -= 1
                    far[k] = Z[y, x]
        if far[2] <= 0: continue
        best = 1e9
        for y in range(a, b):
            for x in range(c, d):
                e = (y - v[i]) ** 2 + (x - u[i]) ** 2
                if T[y, x] < .5 and .97 * far[2] < Z[y, x] < 1.03 * far[0] and e < best: best = e; q[i, 0], q[i, 1] = y, x
        if q[i, 0] < 0: continue
        y, x = 2 * q[i, 0] - v[i], 2 * q[i, 1] - u[i]; m[i] = q[i]
        if 0 <= y < H and 0 <= x < W and T[y, x] < .5 and abs(Z[y, x] - Z[q[i, 0], q[i, 1]]) < .05 * far[0]: m[i, 0], m[i, 1] = y, x
    return q, m


def slits(s, now, a, take, seed=5, n=40, wide=7, W=1600, H=900):          # what opens between two pieces when one stands elsewhere than the photo did: open sea or sky up to `wide` pixels of the page wide, land on both sides. Looked for from n places visitors reach, in all directions, low and high, with the horizon in the
    import near_keep, near_middle          # picture. take: they are closed, with what stands farther back beside them, a few pixels further than any photo shows it (INVENTED), unless two photos see the open there. Returns the places that were open: metres, how many pixels, in how many of the views
    g = visitor.load(s.scene, now[0]); V = near_keep.stands(g, 6000, visitor.limits(s.scene), seed=seed, land=near_middle.painted(s.L.app, s.L.name)); C = []; every, put = [], 0
    for e, t in V: d = np.asarray(t) - e; C.append((np.degrees(np.arctan2(d[0], d[1])) % 360, e[2], np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))))
    C = np.array(C); ok = np.abs(C[:, 2] + 8) < 14; pick = []
    for k in range(n // 4):
        c = np.flatnonzero(ok & (np.floor(C[:, 0] * (n // 4) / 360) == k)); c = c[np.argsort(C[c, 1])]
        if len(c): pick += [int(c[int(q * (len(c) - 1))]) for q in (.1, .5, .85, 1.)]
    S = s.arrays(g); xx, yy = np.meshgrid(np.arange(W) + .5 - W / 2, np.arange(H) + .5 - H / 2); disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (wide, wide))
    for a_ in range(0, len(pick), BATCH):
        q = [visitor.camera(*V[k], W, H, 50.) for k in pick[a_:a_ + BATCH]]; F = q[0][2]; R = np.stack([c[0] for c in q]); ts = np.stack([c[1] for c in q]); Im, T, Z = np.zeros((len(q), H, W, 3), np.float32), np.ones((len(q), H, W), np.float32), np.zeros((len(q), H, W), np.float32); many(*S[:3], S[3], np.ones(len(S[0]), bool), R, ts, F, W, H, Im, T, Z); new = []
        for j in range(len(q)):
            t = T[j]; z = np.where(t < .5, Z[j] / np.maximum(1 - t, 1e-3), 0).astype(np.float32); c = -R[j].T @ ts[j]; zone = cv2.dilate((z > 30).astype(np.uint8), box(4 * wide + 1)) > 0; o = zone & (t > .3); at = np.nonzero(o)
            if not len(at[0]): continue
            d = np.stack([xx[at] / F, yy[at] / F, np.ones(len(at[0]))], 1) @ R[j]; d /= np.linalg.norm(d, axis=1, keepdims=True); hit = np.zeros((H, W), np.uint8); hit[at] = walk(np.ascontiguousarray(d), np.ascontiguousarray(c), s.L.R, s.L.Z, s.L.wet, s.far); land = ((t <= .3) | (hit == 1)).astype(np.uint8); gap = (cv2.morphologyEx(land, cv2.MORPH_CLOSE, disc) > 0) & o & (hit != 1); gap[:wide] = gap[-wide:] = gap[:, :wide] = gap[:, -wide:] = False; v, u = np.nonzero(gap)
            if not len(v): continue
            p, m = behind(v, u, z, t, wide); k = p[:, 0] >= 0; v, u, p, m = v[k], u[k], p[k], m[k]; zz = z[p[:, 0], p[:, 1]].astype(np.float64); P = (np.stack([xx[v, u] / F, yy[v, u] / F, np.ones(len(v))], 1) * zz[:, None]) @ R[j] + c; r = np.hypot(P[:, 0], P[:, 1]); k = (r > max(a.near, 45)) & (r < a.reach)
            if not k.any(): continue
            see = s.votes(P[:, None])[:, 0] >= 2; lab = cv2.connectedComponents(gap.astype(np.uint8))[1][v, u]; size = np.bincount(lab); k &= ~see & (size[lab] >= 4) & (np.bincount(lab, see)[lab] < .2 * size[lab])          # (a strip of water between a crest and the coast beyond the bay is real: where photos see a good part of a gap open, all of it stays)
            if not k.any(): continue
            v, u, m, zz, P = v[k], u[k], m[k], zz[k], P[k]; col = Im[j][m[:, 0], m[:, 1]] / np.maximum(1 - t[m[:, 0], m[:, 1]], .05)[:, None]; col = col * (255 if Im[j].max() <= 1.6 else 1); px = (zz / F)[:, None] * .7; new.append((P, R[j][0] * px, R[j][1] * px, col)); every.append(np.c_[P, np.full(len(P), a_ + j)])
        if new and take:
            b = plates(g, *(np.concatenate(x) for x in zip(*new))); put += len(b); b.tofile(now[0] + ".slits"); x = s.arrays(visitor.load(s.scene, now[0] + ".slits")); os.remove(now[0] + ".slits"); S = tuple(np.concatenate([p, q_]) for p, q_ in zip(S, x))
            for f in now:
                with open(f, "ab") as h: b.tofile(h)
    P = np.concatenate(every) if every else np.zeros((0, 4)); L = groups(P[:, :3], 3.); O = sorted([(int(max(np.bincount(P[L == k, 3].astype(int)))), np.median(P[L == k, :3], 0), len(np.unique(P[L == k, 3]))) for k in range(L.max() + 1)], key=lambda o: -o[0]) if len(P) else []; return O, put, len(pick)


# ---- missing

def pieces(s, i, T, Z, near, least, again=None):          # the places missing in one photo: how large, how far, how much of it is measured, and which 4 m of the ground they stand on. again: where blurred ones went, which count as missing even with painted land behind
    im, land, _, _, _ = s.photo(i); q = (T > .5) & (cv2.erode(land.astype(np.uint8), box(3)) > 0); hit = s.sheet(i, q); no = cv2.morphologyEx((q & ((hit != 1) | (again if again is not None else False))).astype(np.uint8), cv2.MORPH_OPEN, box(3)); o = []
    if no.any():          # a strip of the bay, or its glitter, that the photo's mask calls land: what looks like the scene's own painted sea along the same lines of sight isn't missing land. (El aguilucho: 10 square degrees in one photo, and a "rock" would have been built out of water. Water there: at least .73 of the
        v, u = np.nonzero((no > 0) & (hit != 1)); w = s.water(i, v, u); c = cv2.blur(im, (3, 3))[v, u].astype(np.float32); m = np.zeros(no.shape, np.float32); m[v, u] = ((c / np.maximum(w, 1)).min(1) > .69) & (c[:, 2] - c[:, 0] - w[:, 2] + w[:, 0] < 21)          # painted sea's light in each colour and up to 18 levels redder; land: at most .66, or 24 and more)
        no = cv2.morphologyEx((no.astype(bool) & (cv2.blur(m, (9, 9)) < .5 * cv2.blur((no > 0).astype(np.float32), (9, 9)))).astype(np.uint8), cv2.MORPH_OPEN, box(3))
    if not no.any(): return o, hit
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(no, box(5)))
    for k in range(1, n):
        x, y, w, h = st[k, :4]; c = slice(y, y + h), slice(x, x + w); g = (lab[c] == k) & (no[c] > 0); size = g.sum() * s.deg
        if size < least: continue
        v, u = np.nonzero(g); v, u = v + y, u + x; key = (i, x, y, w, h, len(v))
        if key not in s.found: s.found[key] = s.far_off(i, v, u)
        B = s.found[key]
        if len(B): d = np.log(s.depth(i)[v, u].clip(1e-3)); agree = np.array([(np.abs(d - np.log(z)) < .04).mean() for z in B[:, 2]]); B = B.copy(); B[:, 3] = np.maximum(B[:, 3], np.where(agree > .15, .35, 0)); B = B[B[:, 3] > .3]          # (one that agrees with a good part of the depth map counts too)
        mid = float(np.exp(np.average(np.log(B[:, 2]), weights=B[:, 3]))) if len(B) else 0.; at = s.place(i, B[:, 1], B[:, 0], B[:, 2]) if len(B) else None; b = s.place(i, np.array([v.mean()]), np.array([u.mean()]), np.ones(1))[0] - s.E.C[i]
        if len(B) == 1 and B[0, 3] < .5 and size < .15: B, mid, at = B[:0], 0., None          # (a small thing on one uncertain distance would float somewhere: a ball in the air)
        if len(B) and np.median(np.hypot(at[:, 0], at[:, 1])) < near: continue
        cells = {tuple(t) for t in np.floor(at[:, :2] / 6).astype(int)} if len(B) else set(); o.append(dict(i=i, size=size, box=(x, y, w, h), g=g, z=mid, share=min(22 * 15 * len(B) / max(len(v), 1), 1) if len(B) else 0., blocks=B, at=np.median(at, 0) if len(B) else None, cells=cells, wide={(a + p, b_ + q_) for a, b_ in cells for p in (-1, 0, 1) for q_ in (-1, 0, 1)}, bearing=float(np.degrees(np.arctan2(b[0], b[1])) % 360)))
    return o, hit


def same(p, q): return p["i"] != q["i"] and bool(p["cells"]) and bool(q["cells"]) and len(p["wide"] & q["cells"]) >= .4 * min(len(p["cells"]), len(q["cells"]))


def sum_(q, good, m, r):          # q's and good's own sums round each pixel, over pixels of the same layer (within 6 % of its distance)
    lo = np.round(m / .06); n, k = np.zeros(q.shape, np.float32), np.zeros(q.shape, np.float32)
    for t in np.unique(lo[good]) if good.any() else []: w = good & (np.abs(m - t * .06) < .06); a, b = cv2.GaussianBlur(np.where(w, q, 0).astype(np.float32), (0, 0), r), cv2.GaussianBlur(w.astype(np.float32), (0, 0), r); j = lo == t; n[j], k[j] = a[j], b[j]
    return n, k


def under(s, i, g, a, b, Z):          # the painted ground right below a piece against the photo there: how much lighter or darker it is (blue, green, red). For a piece with no splats beside it, which otherwise stands out from the paint it continues: a flat crest 531 m off looked like a hedge
    E = s.E; c = np.flatnonzero(g.any(0)); low = g.shape[0] - 1 - g[::-1][:, c].argmax(0); v, u = ((low + a)[:, None] + np.arange(3, 19)).ravel(), np.repeat(c + b, 16); k = v < E.H; v, u = v[k], u[k]; k = (Z[v, u] == 0) & s.photo(i)[1][v, u]; v, u = v[k], u[k]
    if len(v) < 60: return None
    d = np.stack([(u + .5 - E.W / 2) / E.F, (v + .5 - E.H / 2) / E.F, np.ones(len(u))], 1) @ E.R[i]; d /= np.linalg.norm(d, axis=1, keepdims=True); t = meet(np.ascontiguousarray(d), E.C[i].astype(float), s.L.R, s.L.Z, s.far); k = t > 0
    return (np.median(s.paint(i, d[k], t[k]), 0) - np.median(cv2.blur(s.photo(i)[0], (3, 3))[v[k], u[k]].astype(np.float32), 0)).clip(-45, 45) if k.sum() >= 60 else None


def measured(s, i, Z, hit, P, reach_, near, folder):          # how far off these pieces of photo i stand, pixel by pixel, as one_splats.py wants it. Returns an outline round them
    E = s.E; land = s.photo(i)[1]; D = s.depth(i); out, cost, foot, told = np.zeros_like(D), np.full_like(D, 999.), np.zeros(D.shape, bool), []; tone = np.full((*D.shape, 3), np.nan, np.float16)
    for p in P:
        x, y, w, h = p["box"]; a, b = max(y - 12, 0), max(x - 12, 0); c = slice(a, y + h + 12), slice(b, x + w + 12); g = np.zeros(D[c].shape, bool); g[y - a:y - a + h, x - b:x - b + w] = p["g"]; d, size, B = D[c], int(g.sum()), p["blocks"]
        if not len(B): told.append((size, "no distance found")); continue
        r = np.median(np.hypot(*s.place(i, B[:, 1], B[:, 0], B[:, 2])[:, :2].T)) if len(B) else 0
        if not near < r < reach_: told.append((size, f"{r:.0f} m off")); continue
        v, u = np.mgrid[a:a + g.shape[0], b:b + g.shape[1]]; far = np.hypot(u[..., None] - B[:, 0], (v[..., None] - B[:, 1]) * 1.4); l = np.log(B[:, 2]); own = far.argmin(-1); ld = np.log(np.maximum(d, 1e-3))          # near and far things stay apart: each pixel goes with the block it lies in, or, where the depth map says so, with one right beside it
        fits = np.where((np.abs(ld[..., None] - l) < .05) & (d[..., None] > 0) & (far < np.minimum(1.7 * far.min(-1, keepdims=True) + 4, 40)), far, 1e9); own = np.where(fits.min(-1) < 1e9, fits.argmin(-1), own); w_ = np.exp(-far ** 2 / (2 * 16. ** 2)) * B[:, 3] * (np.abs(l[own][..., None] - l) < .08) + 1e-12; m = np.where(w_.max(-1) > 1e-6, (w_ * l).sum(-1) / w_.sum(-1), l[own])
        good = g & (d > 0) & (np.abs(ld - m) < .05); step = lambda q, r: (lambda n_, k_: np.where(k_ > .08, n_ / np.maximum(k_, 1e-3), m))(*(sum_(q, good, m, r))); m = step(np.where(good, ld, 0), 2.5); q = cv2.dilate(g.astype(np.uint8), box(5)) > 0
        near_ = Z[c]; at_ = np.log(np.maximum(near_, 1e-3)) - m; e = cv2.dilate(g.astype(np.uint8), box(9)).astype(bool) & ~g & (near_ > 0) & (np.abs(at_) < .1)          # where it meets something at nearly its own distance, both must be at the same, or a slit opens between them from everywhere else
        if e.sum() > 10: G = lambda q_: cv2.GaussianBlur(q_.astype(np.float32), (0, 0), 9); m = m + G(np.where(e, at_, 0)) / (G(e) + .02)
        out[c][q] = np.exp(m[q]); cost[c][q] = np.where(far.min(-1)[q] < 22, 10, 30); w_ = under(s, i, g, a, b, Z)
        if w_ is not None: tone[c][q] = w_
        v, u = np.nonzero(q); v, u = v + a, u + b; end = np.full(E.W, -1); np.maximum.at(end, u, v); u = np.unique(u); v = end[u]; below = np.minimum(v + 3, E.H - 1); hides = np.where(Z[below, u] > 0, Z[below, u] < .85 * out[v, u], hit[below, u] == 1) & land[below, u] & (v + 3 < E.H); foot[v[hides], u[hides]] = True          # (what stands well before it hides its foot; the plain right at its foot, seen at a flat angle, doesn't)
        told.append((size, f"{p['z']:.0f} m from the photo ({len(B)} blocks measured)"))
    if not (out > 0).any(): return "", told
    os.makedirs(folder, exist_ok=True); np.savez_compressed(f"{folder}/{E.names[i]}.npz", depth=out, cost=cost, foot=foot, tone=tone); v, u = np.nonzero(out); q = s.place(i, v, u, out[v, u])[:, :2]; a, b = q.min(0) - 4, q.max(0) + 4; return f"{a[0]:.0f},{a[1]:.0f};{b[0]:.0f},{a[1]:.0f};{b[0]:.0f},{b[1]:.0f};{a[0]:.0f},{b[1]:.0f}", told


def fill(s, a, files, outs, land):
    E = s.E; name = lambda i: E.names[i][4:8]; tmp = tempfile.mkdtemp(prefix="skyline_"); now = [f"{tmp}/{k}.splat" for k in range(len(files))]; t0 = time.time(); folder = f"{E.D}/skyline"
    for f, o in zip(files, now):
        e, n, small = clean(s, f, o, a.near); L = groups(e, 1.5); big = np.argsort(-np.bincount(L))[:5] if len(L) else []; print(f"{os.path.basename(f)}: {len(e):,} splats stood where photos show open sea or sky: out; {small:,} reached into it: made smaller" + ("; the largest: " + "; ".join(f"{(L == k).sum()} at {','.join(f'{v:.0f}' for v in np.median(e[L == k], 0))}" for k in big) if len(big) else ""), flush=True)
    if a.sheet:
        d = lower(s, a.near); f = f"{s.L.app}/{s.L.name}_land.bin"; k = d > .01; os.path.exists(f + ".before_skyline") or os.link(f, f + ".before_skyline")
        if k.any(): s.L.save(s.L.name)
        print(f"the painted sheet: {k.sum():,} of its points stood where photos show open sea or sky: down by {np.median(d[k]) if k.any() else 0:.1f} m, {d.max():.1f} at most (before: {os.path.basename(f)}.before_skyline)", flush=True)
    s.splats(now[0]); all_, gone, look_, n_ = {}, [], s.ids, []
    for k, q in enumerate(now if a.blurred else []):
        g = visitor.load(s.scene, q); w, f_, at = untaught(s, g, a.blurred); n_.append(len(w))
        if k == 0 and len(w): gone.append(tuple(v[w] for v in s.S)); all_ = {i: 0 for i in at if i in s.ids}; where = np.median(g["enu"][w], 0)
        if len(w): b = g["b"]; c = b[:, 12:24].copy().view("<f4").reshape(-1, 3); c[w] *= f_[:, None]; b[:, 12:24] = c.view(np.uint8).reshape(-1, 12); b.tofile(q)
    if n_ and n_[0]: print(f"{' and '.join(f'{n:,}' for n in n_)} splats beyond {a.blurred:.0f} m that no photo has seen well inside its frame, much larger than those round them: made as small (round {','.join(f'{v:.0f}' for v in where)})", flush=True); s.splats(now[0])
    for turn in range(4 if a.blurred else 0):          # (behind one puff there may be another)
        marks = {i: q for i, q in ((i, blurred(s, i, im, T, Z, a.blurred)) for i, im, T, Z in s.views(look_)) if q}; look_ = sorted(marks); out = []
        if not marks: break
        for k, q in enumerate(now):
            b = np.fromfile(q, np.uint8).reshape(-1, 32); x_ = visitor.load(s.scene, q); w = lie_in(s, x_["enu"], marks); b[~w].tofile(q); out.append(int(w.sum()))
            if k == 0: gone.append(tuple(v[w] for v in s.S))
        for i, q in marks.items(): all_[i] = max(all_.get(i, 0), q[0].sum() * s.deg)
        print(f"{' and '.join(f'{n:,}' for n in out)} splats beyond {a.blurred:.0f} m were a blur where a photo shows more: out" + ("; the largest: " + "; ".join(f"{v:.2f} square degrees in photo {name(i)}" for i, v in sorted(all_.items(), key=lambda t: -t[1])[:5]) if turn == 0 else ""), flush=True); s.splats(now[0])
        if out[0] < 20: break
    gone = tuple(np.concatenate(v) for v in zip(*gone)) if gone else None
    base = [os.path.getsize(q) // 32 for q in now]          # (what one_splats.py makes comes after these)
    again = {i: T < .6 for i, _, T, _ in s.views(sorted(all_), gone)} if gone and len(gone[0]) else {}; view, P, tried = {}, {}, {i: np.zeros((E.H, E.W), bool) for i in s.ids}; cut = lambda p: (slice(p["box"][1], p["box"][1] + p["box"][3]), slice(p["box"][0], p["box"][0] + p["box"][2]))

    def look(ids):
        for i, _, T, Z in s.views(ids): P[i], hit = pieces(s, i, T, Z, a.near, a.least, again.get(i)); view[i] = (T > .5, Z.astype(np.float16), hit) if P[i] else None
    look(s.ids)
    for turn in range(a.rounds):
        every = [p for q in P.values() for p in q if p["z"] and np.hypot(*p["at"][:2]) < a.reach and tried[p["i"]][cut(p)][p["g"]].mean() < .6]; worth = lambda p: p["size"] * min(p["share"] + .3, 1); best = {}
        for p in every:
            if max([worth(q) for q in every if same(p, q)], default=0) <= 1.33 * worth(p): best.setdefault(p["i"], []).append(p)
        best = {i: q for i, q in best.items() if max(p["size"] for p in q) >= a.worth}
        if not best: break
        i = max(best, key=lambda i: sum(p["size"] for p in best[i])); Q = best[i]; T, Z, hit = view[i]
        for p in Q: tried[i][cut(p)] |= p["g"]          # (what is still open there after this photo's turn, it can't close: water that its mask calls land came up four times)
        line, told = measured(s, i, Z.astype(np.float32), hit, Q, a.reach, a.near, folder); print(f"photo {name(i)}: {sum(p['size'] for p in Q):.2f} square degrees that it shows best; " + "; ".join(f"{p} pixels {w}" for p, w in sorted(told, reverse=True)[:5]), flush=True)
        if not line: continue
        new = [q + ".new" for q in now]; r = subprocess.run([sys.executable, ONE, s.scene, "--photo", name(i), f"--in={line}", "--depth", "skyline", "--land", "--step", "1"] + ([f"--foot={a.foot:g},{land}"] if a.foot else []) + ["--over", now[0], "--out", new[0]] + (["--also", now[1], new[1]] if len(now) > 1 else []) + ["--pic", f"{folder}/{name(i)}.jpg"], capture_output=True, text=True)
        if r.returncode: sys.exit(r.stdout + r.stderr)
        print("\n".join(q if q.startswith("   ") else "   " + q.split(": ", 1)[1] for q in r.stdout.splitlines() if ".new: " in q or q.startswith("   ")), flush=True)
        for p, q in zip(now, new):          # each new splat against all photos: where two and more look through to the open, it doesn't stand
            n0 = os.path.getsize(p) // 32; g = visitor.load(s.scene, q); at = np.arange(n0, len(g["b"])); bad = s.votes(g["enu"][at][:, None].astype(np.float64))[:, 0] >= 2 if len(at) else np.zeros(0, bool); keep = np.ones(len(g["b"]), bool); keep[at[bad]] = False; g["b"][keep].tofile(p); print(f"   {bad.sum():,} of them stood where other photos show the open: out" if bad.any() else "   none against another photo", flush=True); os.remove(q)
        s.splats(now[0]); look([j for j in s.ids if P[j]])
    for seed in (5, 6, 7) if a.slits else ():          # (each time from other places)
        O, k, m = slits(s, now, a, True, seed=seed); print(f"slits between the pieces, seen from {m} places visitors reach: {len(O)}, closed with {k:,} splats of what stands beside them (invented)" + ("; the widest: " + "; ".join(f"{p} pixels at {','.join(f'{v:.0f}' for v in at)}" for p, at, _ in O[:5]) if O else ""), flush=True)
    for q, o, cap, n0 in zip(now, outs, ([int(c) for c in a.cap.split(",")] if a.cap else []) + [0, 0], base):
        b = np.fromfile(q, np.uint8).reshape(-1, 32)
        if cap and len(b) > cap:          # what fills least of a picture goes, nothing new
            e = visitor.load(s.scene, q)["enu"]; z = np.sort(b[:, 12:24].copy().view("<f4"), 1); w = z[:, 1] * z[:, 2] * b[:, 27] / np.maximum(np.hypot(e[:, 0], e[:, 1]) - s.around, 6) ** 2; w[n0:] = np.inf; k = len(b) - cap; b[np.sort(np.argpartition(w, k)[k:])].tofile(q); print(f"   {k:,} of the least ones out for the limit")
        shutil.move(q, o); print(f"-> {o}: {os.path.getsize(o) // 32:,} splats", flush=True)
    shutil.rmtree(tmp); print(f"({time.time() - t0:.0f} s)"); return outs[0]


def restore(s, a, path, out):          # what only thinning blurred: the whole file's own splats
    t0 = time.time(); b, G = np.fromfile(path, np.uint8).reshape(-1, 32), visitor.load(s.scene, a.whole); B, E_ = G["b"], G["enu"]; e = visitor.load(s.scene, path)["enu"]; n0 = len(b); w, f_, _ = untaught(s, G, a.blurred or 90); del G; now = tempfile.mkdtemp(prefix="skyline_") + "/0.splat"
    if len(w): c = B[:, 12:24].copy().view("<f4").reshape(-1, 3); c[w] *= f_[:, None]; B[:, 12:24] = c.view(np.uint8).reshape(-1, 12)
    r, r_ = np.hypot(e[:, 0], e[:, 1]), np.hypot(E_[:, 0], E_[:, 1]); far = max(np.sort(r_)[-min(a.ring, len(r_))], a.blurred or 90) if a.ring else np.inf; taken = r_ >= far; q = r < far
    if a.ring: print(f"from {far:.0f} m on the whole file's own {taken.sum():,} splats instead of {(~q).sum():,}", flush=True)
    b, e, new = np.concatenate([b[q], B[taken]]), np.concatenate([e[q], E_[taken]]), np.r_[np.zeros(q.sum(), bool), np.ones(taken.sum(), bool)]; b.tofile(now); s.splats(now); look_ = s.ids
    for turn in range(3):
        marks = {i: q for i, q in ((i, blurred(s, i, im, T, Z, a.blurred or 90)) for i, im, T, Z in s.views(look_)) if q}; look_ = sorted(marks)
        if not marks: break
        w, W = lie_in(s, e, marks) & ~new, lie_in(s, E_, marks) & ~taken; size = max(q[0].sum() for q in marks.values()) * s.deg
        if W.sum() <= w.sum(): break          # (as blurred in the whole one)
        taken |= W; b, e, new = np.concatenate([b[~w], B[W]]), np.concatenate([e[~w], E_[W]]), np.concatenate([new[~w], np.ones(W.sum(), bool)]); b.tofile(now); s.splats(now); print(f"blurred by thinning, {size:.2f} square degrees in the worst of {len(marks)} photos: {W.sum():,} of the whole file's splats instead of {w.sum():,}", flush=True)
    k = len(b) - int(a.cap.split(",")[0]) if a.cap else 0
    if k > 0: z = np.sort(b[:, 12:24].copy().view("<f4"), 1); w = z[:, 1] * z[:, 2] * b[:, 27] / np.maximum(np.hypot(e[:, 0], e[:, 1]) - s.around, 6) ** 2; w[new] = np.inf; b = b[np.sort(np.argpartition(w, k)[k:])]; print(f"   {k:,} of the least other ones out for the limit")
    b.tofile(out + ".new"); os.replace(out + ".new", out); shutil.rmtree(os.path.dirname(now)); print(f"-> {out}: {n0:,} -> {len(b):,} splats ({time.time() - t0:.0f} s)", flush=True); return out


def tell(s, a, path, title, out):          # what is still wrong
    E = s.E; name = lambda i: E.names[i][4:8]; t0 = time.time(); _, bad, rim, n = too_much(s, path, a.near); e = visitor.load(s.scene, path)["enu"][bad]; L = groups(e, 1.5); s.splats(path); rows, B, M = [], [], []

    def strip(i, x, y, w, h, red, im, T, hit, kind, k):
        x0, x1, y0, y1 = max(x - 90, 0), min(x + w + 90, E.W), max(y - 60, 0), min(y + h + 60, E.H); c = slice(y0, y1), slice(x0, x1); p = s.photo(i)[0][c].copy(); r = p.copy(); r[red[c]] = r[red[c]] // 3 + np.array([0, 0, 170], np.uint8); q = im[c] * (255 if im.max() <= 1.6 else 1); back = np.where((hit[c] == 1)[..., None], (90, 110, 130), (235, 190, 140)).astype(np.float32); row = np.hstack([p, r, (q[..., ::-1] + back * T[c][..., None]).clip(0, 255).astype(np.uint8)]); f = min(1500 / row.shape[1], 2.5); row = cv2.resize(row, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC); row = cv2.copyMakeBorder(row, 0, 6, 0, max(1500 - row.shape[1], 0), cv2.BORDER_CONSTANT, value=(255, 255, 255))[:, :1500]
        for col, th in (((0, 0, 0), 4), ((255, 255, 255), 2)): cv2.putText(row, f"{kind} {k}: photo {name(i)}", (8, 22), 0, .65, col, th)
        return row
    over = []
    for k in np.argsort(-np.bincount(L)) if len(L) else []:
        q = e[L == k]
        if len(q) >= 8: over.append((np.median(q, 0), len(q), int(np.median(n[L == k]))))
    for i, im, T, Z in s.views(s.ids):
        P, hit = pieces(s, i, T, Z, a.near, a.least); b = blurred(s, i, im, T, Z, a.blurred or 90)
        M += [dict(p, row=None) for p in P]
        if b:
            n_, lab, st, _ = cv2.connectedComponentsWithStats(b[0].astype(np.uint8))
            for k in range(1, n_):
                g = lab == k; at = s.place(i, *np.nonzero(g), Z[g]); B.append(dict(i=i, size=st[k, 4] * s.deg, at=np.median(at, 0), z=float(np.median(Z[g])), row=strip(i, *st[k, :4], g, im, T, hit, "blurred", len(B) + 1) if st[k, 4] * s.deg > .1 else None))
        big = max(P, key=lambda p: p["size"], default=None)
        if big is not None and big["size"] > .06: x, y, w, h = big["box"]; r = np.zeros((E.H, E.W), bool); r[y:y + h, x:x + w] = big["g"]; next(m for m in M if m["i"] == i and m["box"] == big["box"])["row"] = strip(i, x, y, w, h, r, im, T, hit, "missing", len(M))

    def places(S):          # the same place in several photos
        O = []
        for q in sorted(S, key=lambda q: -q["size"]):
            for o in O:
                if q["at"] is not None and o[0]["at"] is not None and np.linalg.norm(q["at"][:2] - o[0]["at"][:2]) < max(6, .08 * q["z"]) or (q["at"] is None or o[0]["at"] is None) and abs((q.get("bearing", 0) - o[0].get("bearing", 0) + 180) % 360 - 180) < 4: o.append(q); break
            else: O.append([q])
        return sorted(O, key=lambda o: -o[0]["size"] * min(len({q["i"] for q in o}), 4))
    w, *_ = untaught(s, visitor.load(s.scene, path), a.blurred or 90); soft = visitor.load(s.scene, path)["enu"][w]; Lw = groups(soft, 3.); soft = sorted([(int((Lw == k).sum()), np.median(soft[Lw == k], 0)) for k in range(Lw.max() + 1)], key=lambda t: -t[0]) if len(w) else []
    B, M = places(B), places(M); two = lambda O, least: [o for o in O if len({q["i"] for q in o}) >= 2 and o[0]["size"] >= least]; bad_ = [o for o in over if o[1] >= 20]; look = bool(two(M, .1) or two(B, .1) or bad_ or any(k >= 20 for k, _ in soft))
    top, n_, P_ = sheet_open(s, a.near); u, k_ = np.unique(top, return_index=True); up = P_[u]; Ls = groups(up, 4.); stands = sorted([(int((Ls == k).sum()), np.median(up[Ls == k], 0), int(np.median(n_[k_][Ls == k]))) for k in range(Ls.max() + 1)], key=lambda t: -t[0]) if len(u) else []; look = look or any(k >= 4 for k, *_ in stands)
    O, _, eyes = slits(s, [path], a, False, seed=11); O = [o for o in O if o[0] >= 6]; look = look or sum(o[0] >= 15 for o in O) > 2
    print(f"{'LOOK ' if look else '     '}{title}, {len(s.ids)} photos from where visitors stand: too much in {len(over)} places, the painted sheet in the open in {len(stands)}, blurred in {len(B)} ({len(two(B, .1))} of them large and in two photos or more), missing in {len(M)} ({len(two(M, .1))}), untaught in {len(soft)}, slits in {len(O)} (from {eyes} places visitors reach); {time.time() - t0:.0f} s"); w_ = lambda v: ",".join(f"{x:.1f}" for x in v)
    for at, k, m in over[:8]: print(f"   too much  {k} splats at {w_(at)}, {np.hypot(*at[:2]):.0f} m off: {m} photos show the open there")
    for k, at, m in stands[:6]: print(f"   sheet     {k} points at {w_(at)}, {np.hypot(*at[:2]):.0f} m off: {m} photos show the open there")
    for k, at in soft[:4]: print(f"   untaught  {k} large splats at {w_(at)}, {np.hypot(*at[:2]):.0f} m off: no photo has them well inside its frame")
    for k, at, m in O[:6]: print(f"   slit      {k} pixels of the page at {w_(at)}, {np.hypot(*at[:2]):.0f} m off, from {m} of the places")
    for kind, O in (("blurred ", B), ("missing ", M)):
        for o in O[:a.most]: q = o[0]; who = sorted({x["i"] for x in o}); print(f"   {kind}  {q['size']:.2f} square degrees, " + (f"{q['z']:.0f} m from the photo, at {w_(q['at'])}" if q["at"] is not None else f"not measured, bearing {q['bearing']:.0f}") + f"; {len(who)} photos: " + ", ".join(name(i) for i in who[:8]))
    R = [next(q["row"] for q in o if q.get("row") is not None) for O in (B, M) for o in O[:6] if any(q.get("row") is not None for q in o)]
    if R: os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); cv2.imwrite(out, np.vstack(R), [1, 88]); print(f"   -> {out}")
    return look


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); add = ap.add_argument; add("scene"); add("version", nargs="?"); add("--land"); add("--out"); add("--from", dest="near", type=float, default=24, help="metres from the middle: nearer than that nothing is looked at or touched"); add("--least", type=float, default=.02, help="square degrees: smaller places don't count"); add("--most", type=int, default=8, help="places told of each kind")
    add("--fill"); add("--also", nargs=2); add("--reach", type=float, default=900, help="--fill: as far as this"); add("--rounds", type=int, default=12, help="--fill: from so many photos at most"); add("--worth", type=float, default=.05, help="--fill: a photo needs a place this large (square degrees)"); add("--blurred", type=float, default=90, help="--fill: blurred splats farther than this go and are made anew (0: they stay)"); add("--foot", type=float, default=6, help="--fill: metres that a slope goes on down behind a nearer edge at most (0: not). INVENTED"); add("--slits", action="store_true", help="--fill: slits of open sea or sky between the pieces, which only show from elsewhere than the photo, are closed (INVENTED, a few pixels each)"); add("--sheet", action="store_true", help="--fill: the painted sheet comes down where it stands in the open (writes the land version in place, the first one stays as ..._land.bin.before_skyline)"); add("--cap", default="", help="--fill: how many splats the files may hold (computer,phone)"); add("--whole", help="--fill: the file this one was thinned from: what thinning blurred comes back from there, nothing else is done, not even the check"); add("--ring", type=int, default=45000, help="--whole: so many of the farthest splats are the whole file's own in any case (0: none)"); a = ap.parse_args()
    A = f"{visitor.WORK}/env2/app"; site = visitor.site(a.scene); v, l = scene_check.versions(scene_check.deployed(), site); v = a.version or v; path = v if v.endswith(".splat") else f"{A}/{site}_land_{v}.splat"; l = a.land or (v if os.path.exists(f"{A}/{site}_land_{v}_land.bin") else l); s = Scene(a.scene, A, f"{site}_land_{l}"); v = os.path.basename(v).replace(".splat", "")
    if s.only_far: print("no photo was taken where visitors stand: all of them count")
    if a.whole: restore(s, a, path, a.fill or sys.exit("--whole needs --fill out.splat")); sys.exit()
    if a.fill: path = fill(s, a, [path] + ([a.also[0]] if a.also else []), [a.fill] + ([a.also[1]] if a.also else []), l)
    tell(s, a, path, f"{site} {os.path.basename(path).replace('.splat', '')} on {l}", a.out or f"{visitor.WORK}/checks/skyline/{site}_{v}.jpg")

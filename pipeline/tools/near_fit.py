"""near_fit.py <scene> <tiles dir> <seeds.npz> <context.ply> <out.splat> --radius 15 [--mid e,n] [--steps 12000] [--budget 1500000] [--round 3] [--every 100]
Trains the ground near a site without needles. near_seeds.py's measured points become flat round discs lying on the surface they were measured on; the old model (context.ply) stands for everything beyond --radius.
Training is msplat's (tools/ext/msplat, with the splats' arrays opened to Python: near_param), but every --every steps each near splat is brought back within what the photos can tell: at most --round times longer than
wide, never narrower than half a pixel of the nearest photo, never larger than --big metres; and splats that have faded away are put to use where the photos still show detail the model lacks (up to --budget near
splats). The steps are millimetres (msplat's own are 8 mm at first, half the points' spacing: that scattered them). The trainer widens every splat by .3 pixel^2: the same is written into the file, so that a visitor
who stands nearer than the photos does not see the splats come apart. Open sky is learned as
nothing at all (SKY below). Run it through tools/capped.sh."""
import argparse, json, math, os, sys, time
import numba as nb, numpy as np
from plyfile import PlyData
import scene_level, near_sky
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
import msplat
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "tiles", "seeds", "context", "out")]; ap.add_argument("--radius", type=float, default=15); ap.add_argument("--mid", default="0,0"); ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--budget", type=int, default=1500000); ap.add_argument("--round", type=float, default=2.5); ap.add_argument("--every", type=int, default=100); ap.add_argument("--big", type=float, default=.12)
ap.add_argument("--still-back", action="store_true", help="the trainer's own fixed magenta background; otherwise each step has one of its own colour: with a fixed one, ground a little too bright learns to be a little transparent instead, and turns green against the magenta"); ap.add_argument("--aside", type=float, default=0, help="metres before the camera within which what is outside its picture is hidden from it (0: not at all)"); ap.add_argument("--inner", help="near_old.py's choice of the old model's splats that may stand in where nothing was measured"); ap.add_argument("--lr", default=".0008,.00002", help="metres a step, first and last"); ap.add_argument("--floor", type=float, default=.8, help="smallest half-width, in pixels of the nearest photo"); ap.add_argument("--thin", type=float, default=.25, help="smallest thickness, of the width"); ap.add_argument("--ssim", type=float, default=.2); ap.add_argument("--firm", type=float, default=.2, help="push towards solid or gone"); ap.add_argument("--grow-to", type=float, default=.6); ap.add_argument("--grow-every", type=int, default=100); ap.add_argument("--old-colours", action="store_true", help="start from the points' own colours, not from what the training photos show there"); ap.add_argument("--edge-on", type=float, default=.12, help="ground seen flatter than this (cosine to its normal) by a photo, and --worse times better by another, isn't painted by the first (0: all paint)"); ap.add_argument("--worse", type=float, default=4); ap.add_argument("--faded", type=float, default=.05, help="a splat fainter than this is put to use elsewhere")
ap.add_argument("--solid", type=int, default=4, help="after every so many photos a view from where visitors stand (near_eyes.py; without them in the set: none): where the given points say there is a surface, nothing behind it may shine through. 0: never"); ap.add_argument("--wide", type=float, default=1.3, help="largest half-width, in spacings of the given points there (and never over --big)"); ap.add_argument("--laid", type=float, default=.62, help="half-width, in spacings, of what shore_stand.py laid: it isn't trained, and must be closed as it is")
ap.add_argument("--cloth", help="near_bled.py's --whole file: a tent's cloth, which the points know nothing of. The trainer's own drawing goes over it in every view: what lies behind took its colour (a deck at Pirca 1 of Caleta Ardiles, 28 Dec 2026)"); ap.add_argument("--bits", help="file with what is open in each view (nothing may stand there) and what teaches nothing, a bit a pixel: `open`, `other` (pano_hills.py)"); ap.add_argument("--shore", action="store_true", help="rocks by the sea (shore_points.py): sea and sky are open (shore_mask.py), and what the photos show besides the given points, before or behind them, teaches nothing. Context `-`: no old model"); a = ap.parse_args()
W0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); cfg = json.load(open(f"{W0}/scenes.json"))[a.scene]; V = np.load(f"{a.tiles}/views.npz"); ctr = V["ctr"].astype(float); mid = np.array([float(v) for v in a.mid.split(",")]); t0 = time.time(); C0 = .28209479177387814; rng = np.random.default_rng(1)
sig = lambda x: 1 / (1 + np.exp(-x)); logit = lambda p: np.log(p / (1 - p)); say = lambda *q: print(f"[{time.time() - t0:5.0f} s]", *q, flush=True)
@nb.njit(parallel=True, cache=True)
def footprint(p, R, C, f, w, h):          # metres a pixel of the nearest photo that sees each point covers (0: none does)
    o = np.zeros(len(p), np.float32)
    for i in nb.prange(len(p)):
        b = 1e9
        for v in range(len(C)):
            x, y, z = p[i, 0] - C[v, 0], p[i, 1] - C[v, 1], p[i, 2] - C[v, 2]; r = R[v]; d = r[2, 0] * x + r[2, 1] * y + r[2, 2] * z
            if d < .3: continue
            if abs(r[0, 0] * x + r[0, 1] * y + r[0, 2] * z) / d * f[v] < w / 2 and abs(r[1, 0] * x + r[1, 1] * y + r[1, 2] * z) / d * f[v] < h / 2: b = min(b, d / f[v])
        if b < 1e8: o[i] = b
    return o
@nb.njit(parallel=True, cache=True)
def tame(sc, near, lmin, lround, lthin, lbigs):          # within what the photos can tell; how many had to be
    n = 0
    for i in nb.prange(len(sc)):
        if not near[i]: continue
        x, y, z = sc[i, 0], sc[i, 1], sc[i, 2]; o = np.argsort(np.array([x, y, z])); s0, s1, s2 = sc[i, o[0]], sc[i, o[1]], sc[i, o[2]]; lbig = lbigs[i]; k = min(max(s1, lmin[i]), lbig); l = min(max(s2, k), min(k + lround, lbig)); m = min(max(s0, k + lthin), k)
        if s2 > l + 1e-3: n += 1
        sc[i, o[0]] = m; sc[i, o[1]] = k; sc[i, o[2]] = l
    return n
@nb.njit(parallel=True, cache=True)
def aside(p, r, c, f, w, h, deep):          # splats near the camera, before it, but well out of its picture
    o = np.zeros(len(p), np.bool_)
    for i in nb.prange(len(p)):
        x, y, z = p[i, 0] - c[0], p[i, 1] - c[1], p[i, 2] - c[2]; d = r[2, 0] * x + r[2, 1] * y + r[2, 2] * z
        if d < -.02 * deep or d > deep: continue
        o[i] = abs(r[0, 0] * x + r[0, 1] * y + r[0, 2] * z) * f > 1.2 * d * w / 2 or abs(r[1, 0] * x + r[1, 1] * y + r[1, 2] * z) * f > 1.2 * d * h / 2
    return o
@nb.njit(parallel=True, fastmath=True, cache=True)
def onto(p, nor, r, c, f, w, h, q, uv, dep, cos):          # each point in a view: where, how deep, how squarely it is seen; and the nearest depth per q x q pixels
    zb = np.full((h // q, w // q), np.float32(1e9))
    for i in nb.prange(len(p)):
        x, y, z = p[i, 0] - c[0], p[i, 1] - c[1], p[i, 2] - c[2]; d = r[2, 0] * x + r[2, 1] * y + r[2, 2] * z; dep[i] = 0
        if d < .4: continue
        u = (r[0, 0] * x + r[0, 1] * y + r[0, 2] * z) / d * f + w / 2; v = (r[1, 0] * x + r[1, 1] * y + r[1, 2] * z) / d * f + h / 2
        if u < 1 or v < 1 or u >= w - 1 or v >= h - 1: continue
        uv[i, 0] = u; uv[i, 1] = v; dep[i] = d; cos[i] = -(nor[i, 0] * x + nor[i, 1] * y + nor[i, 2] * z) / np.sqrt(x * x + y * y + z * z)
    for i in range(len(p)):
        if dep[i] > 0: a_, b_ = int(uv[i, 1]) // q, int(uv[i, 0]) // q; zb[a_, b_] = min(zb[a_, b_], dep[i])
    for i in nb.prange(len(p)):
        if dep[i] > 0 and dep[i] > zb[int(uv[i, 1]) // q, int(uv[i, 0]) // q] * 1.03 + .05: dep[i] = 0          # (behind something)
@nb.njit(parallel=True, fastmath=True, cache=True)
def tint(uv, dep, cos, gap, f, mip, off, wh, best, K, W_):          # adds what the view shows at each point, by how finely it shows it
    for i in nb.prange(len(dep)):
        if dep[i] <= 0 or cos[i] < .02: continue
        fine = f * cos[i] / dep[i]; best[i] = max(best[i], fine); lv = 0; s = dep[i] / f
        while lv < len(off) - 1 and s * 1.5 < gap[i] * .7: lv += 1; s *= 2
        k = .5 ** lv; ww = wh[lv, 0]; a_, b_ = min(int(uv[i, 1] * k), wh[lv, 1] - 1), min(int(uv[i, 0] * k), ww - 1); t = off[lv] + (a_ * ww + b_) * 3; g = min(fine * gap[i], 3.) ** 2
        for ch in range(3): K[i, ch] += g * mip[t + ch]
        W_[i] += g
@nb.njit(cache=True)
def flat_on(uv, dep, cos, f, best, w, h, q, edge, worse):          # q x q pixel fields of a view that show ground edge-on which another view shows much better
    bad = np.zeros((h // q, w // q), np.int32); good = np.zeros((h // q, w // q), np.int32)
    for i in range(len(dep)):
        if dep[i] <= 0 or cos[i] < -edge: continue          # (it faces away: the far side of a wall two hands thick, through the gaps between the near side's points. Counted as edge-on it hid the walls' own faces from the lesson, and Pircas de Amaro's best walls stayed blurred)
        a_, b_ = int(uv[i, 1]) // q, int(uv[i, 0]) // q
        if cos[i] < edge and f * max(cos[i], 0.) / dep[i] * worse < best[i]: bad[a_, b_] += 1
        else: good[a_, b_] += 1
    return bad, good
@nb.njit(fastmath=True, cache=True)
def front(p, s, r, c, f, w, h, q, D, I):          # the nearest given point per q x q pixels of a view, each as large as its spacing
    D[:] = 1e9; I[:] = -1
    for i in range(len(p)):
        x, y, z = p[i, 0] - c[0], p[i, 1] - c[1], p[i, 2] - c[2]; d = r[2, 0] * x + r[2, 1] * y + r[2, 2] * z
        if d < .3: continue
        u = (r[0, 0] * x + r[0, 1] * y + r[0, 2] * z) / d * f + w / 2; v = (r[1, 0] * x + r[1, 1] * y + r[1, 2] * z) / d * f + h / 2; g = max(.9 * s[i] / d * f / q, .5)
        if u < -g * q or v < -g * q or u >= w + g * q or v >= h + g * q: continue
        for b in range(max(int(v / q - g + .5), 0), min(int(v / q + g + .5), D.shape[0])):
            for t in range(max(int(u / q - g + .5), 0), min(int(u / q + g + .5), D.shape[1])):
                if d < D[b, t]: D[b, t] = d; I[b, t] = i
@nb.njit(parallel=True, fastmath=True, cache=True)
def behind(p, r, c, f, w, h, q, D, o):          # splats behind the surface that is given there
    for i in nb.prange(len(p)):
        x, y, z = p[i, 0] - c[0], p[i, 1] - c[1], p[i, 2] - c[2]; d = r[2, 0] * x + r[2, 1] * y + r[2, 2] * z; o[i] = False
        if d <= 0: continue
        u = (r[0, 0] * x + r[0, 1] * y + r[0, 2] * z) / d * f + w / 2; v = (r[1, 0] * x + r[1, 1] * y + r[1, 2] * z) / d * f + h / 2
        if 0 <= u < w and 0 <= v < h: o[i] = d > D[min(int(v) // q, D.shape[0] - 1), min(int(u) // q, D.shape[1] - 1)]
@nb.njit(parallel=True, fastmath=True, cache=True)
def filled(im, A, B, bg, L, I, KC, q):          # the lesson of such a view: its own drawing, without what shines through; elsewhere its own drawing as it is
    h_, w_ = im.shape[0], im.shape[1]; sh = np.zeros(h_); ho = np.zeros(h_); n = np.zeros(h_)
    for y in nb.prange(h_):
        for x in range(w_):
            t = ((B[y, x, 0] - A[y, x, 0]) + (B[y, x, 1] - A[y, x, 1]) + (B[y, x, 2] - A[y, x, 2])) / 3; t = min(max(t, 0.), 1.); b_, a_ = min(y // q, L.shape[0] - 1), min(x // q, L.shape[1] - 1)
            if L[b_, a_]:
                n[y] += 1; sh[y] += t; ho[y] += t > .3; e = .2 * t; k = I[b_, a_]
                for c_ in range(3): im[y, x, c_] = np.uint8(min(max((A[y, x, c_] + e * KC[k, c_]) / (1 - t + e), 0.), 1.) * 255 + .5)
            else:
                for c_ in range(3): im[y, x, c_] = np.uint8(min(max(A[y, x, c_] + (B[y, x, c_] - A[y, x, c_]) * bg[c_], 0.), 1.) * 255 + .5)
    return sh.sum(), ho.sum(), n.sum()
def turned(q, k):          # the k-th axis of each splat
    q = q / np.linalg.norm(q, axis=1, keepdims=True); w, x, y, z = q.T; M = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3); return np.take_along_axis(M, k[:, None, None], 2)[..., 0]
z = np.load(a.seeds); p, col, nor = (z[k].astype(np.float64) for k in ("p", "k", "n")); drawn = z["c"] == 0 if "c" in z.files else np.zeros(len(p), bool); m = np.hypot(p[:, 0] - mid[0], p[:, 1] - mid[1]) < a.radius; p, col, nor, drawn = p[m], col[m], nor[m], drawn[m]; hide = z["v"][m] == 0 if "v" in z.files else np.zeros(len(p), bool); laid = z["still"][m] > 0 if "still" in z.files else np.zeros(len(p), bool); hide = hide | laid; sure = z["firm"][m] if "firm" in z.files else np.ones(len(p), bool); tree = cKDTree(p); dd = tree.query(p, k=5, workers=6)[0][:, 1:]; gap = np.median(dd, 1)
if "s" in z.files: gap = np.where(laid, np.minimum(gap, .35), np.minimum(gap, 1.4 * z["s"].astype(np.float64)[m]))          # (a point by itself is no larger than the others: soft balls stood on a cliff's edge)
# laid: a plain that only one low side shows (shore_stand.py): given as it is, it stays as it is, place, size and colour (only as bright as what is round it, like what no photo shows). Trained on, it matched that side and was pale, coloured and black blotches from above (Ña María, 29 Dec 2026)
bare = np.zeros(0, dtype=[(k, "f4") for k in ("x", "y", "z", "opacity", *(f"rot_{k}" for k in range(4)), *(f"scale_{k}" for k in range(3)), *(f"f_dc_{k}" for k in range(3)))])
v = bare if a.context == "-" else PlyData.read(a.context)["vertex"].data; e, vq = scene_level.with_scene(a.scene, np.stack([v["x"], v["y"], v["z"]], -1).astype(float) - ctr, np.stack([v[f"rot_{k}"] for k in range(4)], -1)); al = sig(v["opacity"].astype(float)); r = np.hypot(e[:, 0] - mid[0], e[:, 1] - mid[1]); far = (r >= a.radius) & (al > .02); gone = np.flatnonzero((r < a.radius) & (al > .3)); d, j_ = tree.query(e[gone], distance_upper_bound=1.5, workers=6); lim = .05 + 1.5 * np.where(np.isfinite(d), gap[np.minimum(j_, len(gap) - 1)], 0); ls = np.stack([v[f"scale_{k}"] for k in range(3)], -1).astype(float); inner = np.zeros(len(e), bool); inner[gone[(d > lim) & (d < 1.5) & (np.exp(ls[gone]).max(1) < .3)]] = True; k_ = np.load(a.inner)["keep"] if a.inner else np.ones(len(e), bool); inner &= k_; far &= k_; use = far | inner
say(f"{len(p):,} measured points {np.percentile(gap, [5, 50, 95]).round(4)} m apart; from the old model {far.sum():,} splats beyond {a.radius:g} m and {inner.sum():,} within it where nothing was measured")
q0 = np.stack([1 + nor[:, 2], -nor[:, 1], nor[:, 0], np.zeros(len(p))], 1); bad = nor[:, 2] < -.999; q0[bad] = [0, 1, 0, 0]; q0 /= np.linalg.norm(q0, axis=1, keepdims=True)
E = np.concatenate([p, e[use]]); wd_ = gap * np.where(laid, a.laid, .62); LS = np.concatenate([np.log(np.stack([wd_, wd_, gap * .2], 1)), ls[use]]); Q = np.concatenate([q0, vq[use]]); DC = np.concatenate([(col / 255 - .5) / C0, np.stack([v[f"f_dc_{k}"] for k in range(3)], -1)[use]]); O = np.concatenate([np.where(laid, logit(.97), logit(.8)), v["opacity"][use].astype(float)]); near = np.zeros(len(E), bool); near[:len(p)] = True; near[len(p):] = inner[use]; n = len(E)
EY = np.load(f"{a.tiles}/eyes.npz") if os.path.exists(f"{a.tiles}/eyes.npz") else None; nv = len(V["f"]); cc = (np.concatenate([V["C"], EY["C"]]) if EY is not None else V["C"]) + ctr; mean = cc.mean(0); S = 1 / np.abs(cc - mean).max(); fv, (w, h) = V["f"].astype(float), V["size"]; ds = msplat.Dataset(a.tiles); lr = [float(q) for q in a.lr.split(",")]
T = msplat.GaussianTrainer(ds, msplat.TrainingConfig(iterations=a.steps + (a.steps // a.solid if a.solid and EY is not None else 0), sh_degree=1, sh_degree_interval=10 ** 9, num_downscales=0, warmup_length=10 ** 9, ssim_weight=a.ssim, keep_crs=True)); P = T.near_param
chk = np.array([[float(q) for q in l.split()[1:4]] for l in open(f"{a.tiles}/txt/points3D.txt")]); assert np.abs(P("means") / S + mean - chk).max() < .003, "the trainer's frame isn't what it was taken for"
room = a.budget - near.sum(); T.near_resize(int(n + max(room, 0))); T.near_resize(n); P("means")[:] = (E + ctr - mean) * S; P("scales")[:] = LS + math.log(S); P("quats")[:] = Q; P("dc")[:] = DC; P("rest")[:] = 0; P("opacity")[:] = O[:, None]; NAMES = ("means", "scales", "quats", "dc", "rest", "opacity")
for k in NAMES: P("m_" + k)[:] = 0; P("v_" + k)[:] = 0
T.near_means_lr(lr[0] * S, lr[1] * S); T.near_lr(0, lr[0] * S); px = footprint(E, V["R"], V["C"], fv, w, h); px[px == 0] = np.median(px[(px > 0) & near]); least = np.zeros(n, np.float32); least[:len(p)] = np.where(drawn, .52 * np.minimum(gap, .12), 0); most = np.full(n, a.big, np.float32); most[:len(p)] = np.minimum(a.big, np.maximum(a.wide * gap, .03));          # (drawn ground stays closed: its discs may not shrink away from each other)
say(f"{nv} views; a pixel of the nearest photo covers {np.percentile(px[near], [5, 50, 95]).round(4)} m; {n:,} splats, {near.sum():,} of them near, up to {a.budget:,}")
def hold(): return tame(P("scales"), near, (np.log(np.maximum(np.maximum(px, 1e-5) * a.floor, least)) + math.log(S)).astype(np.float32), math.log(a.round), math.log(a.thin), (np.log(most) + math.log(S)).astype(np.float32))
def grow(last):
    global near, px, n, least, most, still
    g, s = P("grad"), P("seen")
    if g is None: return
    g = np.where(s >= 2, g / np.maximum(s, 1), 0).astype(np.float64); al = sig(P("opacity")[:, 0]); sc = P("scales"); wide = np.sort(sc, 1)[:, 1:]; free = np.flatnonzero(near & ((al < a.faded) | ~np.isfinite(al))); ok = near & ~still & (al > .15) & (wide[:, 1] > np.log(px * a.floor * 1.5) + math.log(S)); ids = np.flatnonzero(ok); left = max(int(a.steps * a.grow_to) // a.grow_every - (last + 1) // a.grow_every, 1); room = math.ceil(max(a.budget - int(near.sum()), 0) / left * 1.3); want = min(len(free) + room, int(.12 * near.sum()), len(ids) // 3)          # (spread over the rounds that are left)
    if want < 10: return T.near_clear_stats()
    pr = g[ids] ** 1.5; pr /= pr.sum(); pick = rng.choice(ids, want, replace=False, p=pr) if (pr > 0).sum() > want else ids[np.argsort(-pr)[:want]]; reuse = free[:min(len(free), want)]; new = want - len(reuse); keep = {k: (P(k)[pick].copy()) for k in NAMES}
    if new > 0: T.near_resize(n + new); near = np.concatenate([near, np.ones(new, bool)]); px = np.concatenate([px, np.zeros(new, np.float32)]); least = np.concatenate([least, np.zeros(new, np.float32)]); most = np.concatenate([most, np.zeros(new, np.float32)]); still = np.concatenate([still, np.zeros(new, bool)])
    slot = np.concatenate([reuse, np.arange(n, n + new)]).astype(int); n += new; k = keep["scales"].argmax(1); ax = turned(keep["quats"], k); big = np.exp(keep["scales"].max(1)); off = ax * (big * .55)[:, None]; sc2 = keep["scales"].copy(); sc2[np.arange(want), k] -= math.log(1.55)
    for t, sgn in ((pick, 1), (slot, -1)):
        P("means")[t] = keep["means"] + sgn * off; P("scales")[t] = sc2
        for q in ("quats", "dc", "rest", "opacity"): P(q)[t] = keep[q]
        for q in NAMES: P("m_" + q)[t] = 0; P("v_" + q)[t] = 0
    still[slot] = False; px[slot] = px[pick]; least[pick] /= 1.4; least[slot] = least[pick]; most[slot] = most[pick]; T.near_clear_stats(); return len(free), want, new
SKY = {}          # open sky (surround_open.py's mask, where it's nearly as bright as the sky round it, so that twigs against it stay): each step paints it in its own background colour, and what stands before it learns to be transparent. With the photo's white there, white puffs grew behind the rocks (Ña María)
@nb.njit(parallel=True, cache=True)
def wash(im, bits, r, g, b):
    h_, w_ = im.shape[0], im.shape[1]
    for y in nb.prange(h_):
        for x in range(w_):
            k = y * w_ + x
            if bits[k >> 3] >> (7 - (k & 7)) & 1: im[y, x, 0] = r; im[y, x, 1] = g; im[y, x, 2] = b
def skies():
    import cv2, re
    D_ = f"{W0}/env2/{a.scene}"; c_ = np.load(f"{D_}/cameras.npz", allow_pickle=True); at_ = {str(q): k for k, q in enumerate(c_["names"])}; F_, W_, H_ = float(c_["F"]), int(c_["W"]), int(c_["H"]); X, Y = np.meshgrid(np.arange(0, w, 4) + 2 - w / 2, np.arange(0, h, 4) + 2 - h / 2)
    for i, q in enumerate(V["names"]):
        n_ = re.sub(r"_[^_.]+(\.JPG)$", r"\1", str(q)); o = near_sky.sky(D_, n_) if n_ in at_ else None
        if o is None or not o.any(): continue
        d = np.stack([X / fv[i], Y / fv[i], np.ones_like(X)], -1) @ (V["R"][i].astype(float) @ c_["R"][at_[n_]].astype(float).T); m = cv2.remap(cv2.erode(o, np.ones((3, 3), np.uint8)), ((d[..., 0] / d[..., 2] * F_ + W_ / 2) / 2 - .5).astype(np.float32), ((d[..., 1] / d[..., 2] * F_ + H_ / 2) / 2 - .5).astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        if m.mean() < .001: continue
        L_ = np.asarray(T.near_image(i)).max(2); top = cv2.dilate(np.where(m > 0, cv2.resize(L_, m.shape[::-1], interpolation=cv2.INTER_AREA), 0).astype(np.uint8), np.ones((9, 9), np.uint8)); SKY[i] = np.packbits((cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0) & (L_.astype(int) > cv2.resize(top, (w, h), interpolation=cv2.INTER_NEAREST).astype(int) - 30))
    say(f"open sky in {len(SKY)} views, on {np.mean([np.unpackbits(b).mean() for b in SKY.values()]) if SKY else 0:.0%} of them: nothing may stand before it")
OTHER = {}          # --shore: what a view shows besides the rocks being trained
if a.bits: B_ = np.load(a.bits); SKY, OTHER = ({i: b for i, b in enumerate(B_[k]) if b.any()} for k in ("open", "other"))
elif a.shore: import shore_views; SKY, OTHER = shore_views.bits(a.scene, V, p, say, col if len(col) == len(p) else None)
elif not a.still_back: skies()
BOX = {}          # people and cars (near_people.py): the trainer's own drawing goes over them, so that there is nothing to learn there
if os.path.exists(f"{a.tiles}/people.txt"):
    import re
    at_ = {str(q): i for i, q in enumerate(V["names"])}
    for l in open(f"{a.tiles}/people.txt"):
        f_ = l.split(" ")[0]
        for k, s_, b in re.findall(r"(\w+) ([\d.]+) \[([\d, -]+)\]", l[len(f_):]):
            x0, y0, x1, y1 = (int(q) for q in b.split(","))
            if f_ in at_ and k in ("person", "car", "truck", "bus") and (a.shore or x1 - x0 < 330 and y1 - y0 < 330): gx, gy = int(.35 * (x1 - x0)) + 12, int(.2 * (y1 - y0)) + 12; BOX.setdefault(at_[f_], []).append((max(x0 - gx, 0), max(y0 - gy, 0), min(x1 + gx, w), min(y1 + gy, h)))
@nb.njit(parallel=True, cache=True)
def lay(im, bits, d):          # the trainer's own drawing where there is nothing to learn
    h_, w_ = im.shape[0], im.shape[1]
    for y in nb.prange(h_):
        for x in range(w_):
            k = y * w_ + x
            if bits[k >> 3] >> (7 - (k & 7)) & 1:
                for c_ in range(3): im[y, x, c_] = np.uint8(min(max(d[y, x, c_], 0.), 1.) * 255 + .5)
def cover():
    if not a.still_back: P("background")[:] = .5
    for i in sorted(set(BOX) | set(EDGE)):
        d = T.render(i); im = T.near_image(i)
        for x0, y0, x1, y1 in BOX.get(i, []): im[y0:y1, x0:x1] = (np.clip(d[y0:y1, x0:x1], 0, 1) * 255).round().astype(np.uint8)
        if i in EDGE: m = np.repeat(np.repeat(EDGE[i], 8, 0), 8, 1)[:h, :w] > 0; im[:m.shape[0], :m.shape[1]][m] = (np.clip(d[:m.shape[0], :m.shape[1]][m], 0, 1) * 255).round().astype(np.uint8)
        T.near_fresh(i)
CLOTH = {}          # its outline in each view, in blocks of 8 pixels, and how far off it hangs there
if a.cloth and len(np.load(a.cloth)["at"]):
    import cv2
    z_ = np.load(a.cloth); e_, s_ = z_["at"].astype(np.float64), z_["wide"].astype(np.float64)
    for i in range(len(fv)):
        x_ = (e_ - V["C"][i].astype(np.float64)) @ V["R"][i].astype(np.float64).T; j_ = np.flatnonzero(x_[:, 2] > .4); j_ = j_[np.argsort(-x_[j_, 2])]; d_ = x_[j_, 2]; u_, v_, r_ = x_[j_, 0] / d_ * fv[i] + w / 2, x_[j_, 1] / d_ * fv[i] + h / 2, s_[j_] * 1.4 * fv[i] / d_; k = (u_ + r_ > 0) & (v_ + r_ > 0) & (u_ - r_ < w) & (v_ - r_ < h); m = np.zeros((h // 8 * 2, w // 8 * 2), np.float32)
        for q in np.flatnonzero(k): cv2.circle(m, (int(u_[q] / 4), int(v_[q] / 4)), max(int(round(r_[q] / 4)), 1), float(d_[q]), -1)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); m = cv2.dilate(m.reshape(h // 8, 2, w // 8, 2).max((1, 3)), np.ones((3, 3), np.uint8))
        if (m > 0).any(): CLOTH[i] = m
    say(f"a cloth covered in {len(CLOTH)} views, on {np.mean([(m > 0).mean() for m in CLOTH.values()]) if CLOTH else 0:.0%} of them")
EDGE = {}
def first_look():          # the points' colours from the photos that show them best; and which parts of which photos see their ground edge-on
    import cv2
    dec = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4).astype(np.float32); enc = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - .055); lut = dec(np.arange(256) / 255.); N_ = len(p); X = p.astype(np.float64); nr = nor.astype(np.float64); uv = np.zeros((N_, 2), np.float32); dep, cos = np.zeros(N_, np.float32), np.zeros(N_, np.float32); best, W_ = np.zeros(N_, np.float32), np.zeros(N_, np.float32); all_, free_ = np.zeros(N_, np.int32), np.zeros(N_, np.int32); K = np.zeros((N_, 3), np.float32); g_ = gap.astype(np.float32)
    for i in range(len(fv)):
        onto(X, nr, V["R"][i].astype(np.float64), V["C"][i].astype(np.float64), float(fv[i]), w, h, 8, uv, dep, cos)
        dep[hide] = 0
        for bits_ in (SKY, OTHER):
            if i in bits_: k = np.where(dep > 0, uv[:, 1].astype(int) * w + uv[:, 0].astype(int), 0); dep[(dep > 0) & (bits_[i][k >> 3] >> (7 - (k & 7)) & 1 > 0)] = 0
        if i in CLOTH: k = np.flatnonzero(dep > 0); m_ = CLOTH[i][np.minimum(uv[k, 1].astype(int) // 8, h // 8 - 1), np.minimum(uv[k, 0].astype(int) // 8, w // 8 - 1)]; dep[k[(m_ > 0) & (dep[k] > m_ + .2)]] = 0          # (behind the cloth)
        all_ += dep > 0
        for x0, y0, x1, y1 in BOX.get(i, []): dep[(uv[:, 0] > x0) & (uv[:, 0] < x1) & (uv[:, 1] > y0) & (uv[:, 1] < y1)] = 0
        free_ += dep > 0
        if not (dep > 0).any(): continue
        im = lut[np.asarray(T.near_image(i))[..., :3]]; m_, off, wh, k = [], [], [], 0
        for _ in range(5): m_.append(im.ravel()); off.append(k); wh.append((im.shape[1], im.shape[0])); k += im.size; im = cv2.resize(im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        tint(uv, dep, cos, g_, float(fv[i]), np.concatenate(m_), np.array(off), np.array(wh), best, K, W_)
    if a.edge_on:
        for i in range(len(fv)):
            onto(X, nr, V["R"][i].astype(np.float64), V["C"][i].astype(np.float64), float(fv[i]), w, h, 8, uv, dep, cos); bad, good = flat_on(uv, dep, cos, float(fv[i]), best, w, h, 8, a.edge_on, a.worse); m = cv2.morphologyEx((bad > 2 * good).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            if m.mean() > .002: EDGE[i] = m
    ok = W_ > .02; K[ok] /= W_[ok, None]; W_[ok] = 1; rest = ~ok & ~hide; dn_, jn_ = cKDTree(X[ok]).query(X[rest], k=5, distance_upper_bound=.6, workers=6); hv = np.isfinite(dn_).sum(1) >= 3; bare = np.flatnonzero(rest)[hv]; K[bare] = np.median(K[ok][np.minimum(jn_[hv], ok.sum() - 1)], 1); W_[bare] = 1          # (no photo reaches it: like those beside it)
    def round_about(P_, V_, up_, Q_, q_=2., s_=5.):          # how much brighter the ground is made round about, over some ten metres: from its nearest neighbours a plain without a photo of its own took another shift on either side of a line, and one half of it was 15 levels paler
        lo_ = Q_[:, :2].min(0) - 40; n_ = np.ceil((Q_[:, :2].max(0) + 40 - lo_) / q_).astype(int); c_ = ((P_[:, :2] - lo_) / q_).astype(int); m_ = (P_[:, :2] >= lo_).all(1) & (c_ < n_).all(1) & (up_ if up_.sum() > 200 else True)
        if m_.sum() < 50: return np.tile(np.median(V_, 0), (len(Q_), 1))
        c_, v_ = c_[m_], V_[m_].clip(-.2, .2); key_ = c_[:, 0] * n_[1] + c_[:, 1]; k_ = np.bincount(key_, minlength=n_[0] * n_[1]); w_ = np.minimum(k_, 20) / 20; g_ = lambda f: gaussian_filter(f.reshape(n_), s_); den_, all_ = g_(w_) + .002, np.median(v_, 0); at_ = ((Q_[:, :2] - lo_) / q_ - .5).T
        return np.stack([map_coordinates((g_(np.bincount(key_, v_[:, t], len(k_)) / np.maximum(k_, 1) * w_) + .002 * all_[t]) / den_, at_, order=1, mode="nearest") for t in range(3)], 1)

    if hide.any() and ok.sum() > 200:          # (what no photo shows was given the look of a piece of ground near by: that stays, only as bright as what is round it. Taken from its nearest neighbours it became one smooth smear, dark behind a cactus. How much brighter, by what was measured: what was made up beside it had other colours to begin with, and dark rock behind a boulder became pale blobs)
        near_ok = np.flatnonzero(ok & sure if (ok & sure).sum() > 200 else ok); near_ok = near_ok[::max(len(near_ok) // 400000, 1)]; d_, j_ = cKDTree(X[near_ok]).query(X[hide], k=40, workers=6); own_, seen_ = col[near_ok] / 255, enc(K[near_ok]); sh_ = np.median(seen_[j_] - own_[j_], 1); wide_ = np.where(laid[hide], 1, np.clip((d_[:, 0] - 1) / 2, 0, 1))[:, None]; sh_ = sh_ * (1 - wide_) + round_about(X[near_ok], seen_ - own_, nor[near_ok][:, 2] > .8, X[hide]) * wide_; K[hide] = lut[((col[hide] / 255 + sh_.clip(-.2, .2)).clip(0, 1) * 255).round().astype(int)]; W_[hide] = 1; say(f"{hide.mean():.1%} of the points are in no photo: they keep the look they were given, {np.median(sh_, 0).round(3)} brighter")
    say(f"colours from the photos for {ok.mean():.1%} of the points, from those beside them for {len(bare) / len(ok):.1%}; ground seen edge-on in {len(EDGE)} views, on {np.mean([m.mean() for m in EDGE.values()]) if EDGE else 0:.0%} of them: not painted from there"); ok = ok | (W_ > .02); SHY[:] = (all_ >= 3) & (free_ <= .35 * all_) & ok; SHY.any() and say(f"{SHY.sum():,} points are behind people in most photos: they keep the colours of the few that show them"); return ok, enc(K / np.maximum(W_, 1e-9)[:, None]).clip(0, 1)
SHY = np.zeros(len(p), bool)
if BOX: say(f"people and cars covered in {len(BOX)} views")
if not a.old_colours: ok_, k_ = first_look(); P("dc")[:len(p)][ok_] = ((k_[ok_] - .5) / C0).astype(np.float32)
for i, m in CLOTH.items(): EDGE[i] = np.maximum(EDGE.get(i, np.zeros_like(m, np.uint8)), (m > 0).astype(np.uint8))
still = np.zeros(n, bool); still[:len(p)] = hide | SHY; KEEP = P("dc")[:len(p)].copy() if still.any() else None; LAID = np.flatnonzero(laid); FAST = {k: P(k)[LAID].copy() for k in NAMES} if len(LAID) else {}; FAST and say(f"{len(LAID):,} points of a plain that only one low side shows: held as they are")
def keep_still():          # in the photos these lie behind something, and every step told them to look a little more like that
    if KEEP is not None: k = np.flatnonzero(still[:len(p)]); P("dc")[k] = KEEP[k]
    for q in FAST: P(q)[LAID] = FAST[q]
full = np.flatnonzero(fv > fv.min() + 1) if fv.max() > fv.min() + 1 else np.arange(len(fv)); whole = np.setdiff1d(np.arange(len(fv)), full); names = [str(q) for q in V["names"]]; assert os.path.basename(ds.camera_name(0)) == names[0]; bag = []; hold(); cover(); last = None
CT = ((cc - mean) * S).astype(np.float64); RT = V["R"].astype(np.float64); assert all(os.path.basename(ds.camera_name(nv + k)) == str(q) for k, q in enumerate(EY["names"])) if EY is not None else True; LOW = np.flatnonzero([(aside(P("means"), RT[i], CT[i], fv[i], w, h, a.aside * S) & near).sum() > 40 for i in range(len(fv))]) if a.aside else np.array([], int); say(f"{len(LOW)} views with ground right by the camera, outside the picture: hidden from them"); LOW = set(LOW.tolist())          # (a trainer throws what lies beside the camera across the whole picture, and then learns to fade it: thin streaks of ground along the drone's own path)
def step(i):
    if not a.still_back:
        b = rng.random(3); P("background")[:] = b
        if i in OTHER: lay(T.near_image(i), OTHER[i], np.ascontiguousarray(T.render(i))); T.near_fresh(i)
        if i in SKY: wash(T.near_image(i), SKY[i], *(np.uint8(round(255 * v)) for v in b)); T.near_fresh(i)
    if i not in LOW: return T.near_step(i)
    k = np.flatnonzero(aside(P("means"), RT[i], CT[i], fv[i], w, h, a.aside * S)); o = P("opacity"); was = o[k].copy(); o[k] = -12; T.near_step(i); P("opacity")[k] = was
EYES = []          # what each of the visitors' views should be closed with
if EY is not None and a.solid:
    import cv2
    ew, eh = (int(v) for v in EY["size"]); eq = 3; ER, EC, eF = EY["R"].astype(np.float64), ((EY["C"] + ctr - mean) * S).astype(np.float64), EY["f"].astype(float); KC = (P("dc")[:len(p)].astype(np.float32) * C0 + .5).clip(0, 1); k3, k5 = np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8); D_, I_ = np.empty((eh // eq, ew // eq), np.float32), np.empty((eh // eq, ew // eq), np.int32)
    for i in range(len(EC)): front(p, gap, ER[i], EY["C"][i].astype(np.float64), eF[i], ew, eh, eq, D_, I_); M_ = (D_ < 1e8).astype(np.uint8); hi_, lo_ = cv2.dilate(D_, k3), cv2.erode(D_, k3); EYES.append(((cv2.dilate(D_, k5) * 1.015 + .2) * S, I_.copy(), (cv2.erode(M_, k3) > 0) & (hi_ < lo_ * 1.08 + .3)))
LEARN = [k for k in range(len(EYES)) if not EY["held"][k]]; HELD = [k for k in range(len(EYES)) if EY["held"][k]]; ebag = []
def stand(k, learn=True):          # one of the visitors' views: how much shines through its surfaces, and a step against that
    D, I, L = EYES[k]; i = nv + k; hid = np.zeros(n, np.bool_); behind(P("means"), ER[k], EC[k], eF[k], ew, eh, eq, D, hid); hid = np.flatnonzero(hid); o = P("opacity"); was = o[hid].copy(); o[hid] = -12; bg = rng.random(3)
    P("background")[:] = 0; A = np.array(T.render(i)); P("background")[:] = 1; B = np.array(T.render(i)); r_ = filled(T.near_image(i), A, B, bg, L, I, KC, eq)
    if learn:          # (the colours stay as the photos made them: a dark rock with a brighter colour shining through it is told to be darker as well, and where no photo looks nothing told it otherwise: black)
        T.near_fresh(i); P("background")[:] = bg; own = {q: P(q).copy() for q in ("dc", "m_dc", "v_dc")}; T.near_step(i)
        for q in own: P(q)[:] = own[q]
    P("opacity")[hid] = was; T.near_fresh(i); return r_
def through(what):
    if HELD: q = np.array([stand(k, False) for k in HELD]).sum(0); say(f"{what}: {q[0] / q[2]:.1%} of what is behind the given surfaces shines through them where visitors stand; {q[1] / q[2]:.1%} of their pictures open")
through("at first")
for s in range(a.steps):
    if LEARN and (s + 1) % a.solid == 0:
        if not ebag: ebag = list(rng.permutation(LEARN))
        stand(int(ebag.pop()))
    if not bag: bag = list(rng.permutation(np.concatenate([full, whole])))
    step(int(bag.pop()))
    if (s + 1) % 10 == 0: keep_still()
    if (s + 1) % 400 == 0: cover()
    if (s + 1) % a.every == 0:
        k = hold()
        if a.firm and s > a.steps * .3: o = P("opacity"); m = near[:, None]; o += np.where(m, np.clip(o, -1, 1) * a.firm, 0).astype(np.float32); np.clip(o, -8, 6, out=o)
        if (s + 1) % 1000 == 0: al = sig(P("opacity")[:, 0][near]); say(f"step {s + 1}: {n:,} splats, near {near.sum():,}; held back {k / near.sum():.1%}; opacity {np.percentile(al, [10, 25, 50]).round(2)}, faded {(al < .05).mean():.1%}; widths {(np.exp(np.percentile(np.sort(P('scales')[near][::7], 1), [10, 50, 90], axis=0)) / S * 1000).round(1).tolist()} mm", last); through(f"step {s + 1}")
    if (s + 1) % a.grow_every == 0 and s + 1 >= 300 and s + 1 < a.steps * a.grow_to: last = grow(s)
if os.environ.get("NEAR_ASK"):          # which photos push the ground at a place to fade: NEAR_ASK="e,n,r"
    qe, qn, qr = (float(v) for v in os.environ["NEAR_ASK"].split(",")); E_ = P("means").astype(float) / S + mean - ctr; ks = np.flatnonzero((np.hypot(E_[:, 0] - qe, E_[:, 1] - qn) < qr) & (np.abs(E_[:, 2] - np.median(E_[np.hypot(E_[:, 0] - qe, E_[:, 1] - qn) < qr, 2])) < .15)); out_ = []
    for i in range(len(fv)):
        P("m_opacity")[ks] = 0; hid = aside(P("means"), RT[i], CT[i], fv[i], w, h, a.aside * S)[ks].mean(); step(i); g_ = P("m_opacity")[ks][:, 0] / .1; X_ = (E_[ks] + ctr - cc[i]) @ RT[i].T; out_.append((float(g_.sum()), names[i], round(float(hid), 2), round(float(np.abs(g_).sum()), 6), np.median(X_, 0).round(1).tolist(), round(float((np.abs(X_[:, 0] / X_[:, 2]) * fv[i] < w / 2).mean() * (np.abs(X_[:, 1] / X_[:, 2]) * fv[i] < h / 2).mean()), 2)))
    out_.sort(reverse=True); say(f"{len(ks)} splats there, opacity {np.percentile(sig(P('opacity')[ks, 0]), [10, 50, 90]).round(2)}; push to fade: (sum, view, hidden share, size, middle in its axes, share in the picture)"); [print("   ", q) for q in out_[:12]]; print("    ... to firm:"); [print("   ", q) for q in out_[-6:]]
hold(); keep_still()
if os.environ.get("EYES_PIC") and HELD:          # what still shines through, in magenta, in the visitors' views kept out of the training; where a closed surface is given its outline
    T_ = []
    for k in HELD[:8]:
        D, I, L = EYES[k]; hid = np.zeros(n, np.bool_); behind(P("means"), ER[k], EC[k], eF[k], ew, eh, eq, D, hid); hid = np.flatnonzero(hid); o = P("opacity"); was = o[hid].copy(); o[hid] = -12; P("background")[:] = (1, 0, 1); A = np.array(T.render(nv + k)); P("opacity")[hid] = was; m_ = cv2.resize(L.astype(np.uint8), (ew, eh), interpolation=cv2.INTER_NEAREST); A[m_ == 0] = A[m_ == 0] * .35 + .65 * np.array([.75, .8, .85]) * (1 - .0); T_.append((np.clip(A, 0, 1) * 255).astype(np.uint8)[..., ::-1])
    cv2.imwrite(os.environ["EYES_PIC"], np.vstack([np.hstack(T_[q:q + 2]) for q in range(0, len(T_) - 1, 2)]), [1, 85])
msplat.sync(); e = P("means").astype(float) / S + mean - ctr; sc = np.exp(P("scales").astype(float)) / S; al = sig(P("opacity")[:, 0].astype(float)); q = P("quats").astype(float); rgb = (P("dc") * C0 + .5).clip(0, 1) * 255; mv = near & (al > .03); moved = tree.query(e[mv][::11], workers=6)[0]; say(f"how far from the nearest measured point: {np.percentile(moved, [50, 90, 99]).round(3)} m")
px = footprint(e, V["R"], V["C"], fv, w, h); sc = np.sqrt(sc ** 2 + .3 * (np.where(near, px, 0) ** 2)[:, None]); ok = (al > .03) & np.isfinite(e).all(1) & np.isfinite(sc).all(1)
hd = math.radians(cfg["heading"]); Rv = np.array([[math.cos(hd), 0, math.sin(hd)], [0, 1, 0], [-math.sin(hd), 0, math.cos(hd)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]); kf = .8 / cfg["diameter"]; tq = np.linalg.eigh(np.array([[Rv[0, 0] - Rv[1, 1] - Rv[2, 2], 0, 0, 0], [Rv[0, 1] + Rv[1, 0], Rv[1, 1] - Rv[0, 0] - Rv[2, 2], 0, 0], [Rv[0, 2] + Rv[2, 0], Rv[1, 2] + Rv[2, 1], Rv[2, 2] - Rv[0, 0] - Rv[1, 1], 0], [Rv[2, 1] - Rv[1, 2], Rv[0, 2] - Rv[2, 0], Rv[1, 0] - Rv[0, 1], Rv[0, 0] + Rv[1, 1] + Rv[2, 2]]]) / 3)[1][:, 3]; aw, ax, ay, az = tq[3], tq[0], tq[1], tq[2]
q /= np.linalg.norm(q, axis=1, keepdims=True); bw, bx, by, bz = q.T; q = np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], 1); b = np.zeros((int(ok.sum()), 32), np.uint8)
b[:, :12] = (e[ok] @ Rv.T * kf).astype("<f4").view(np.uint8).reshape(-1, 12); b[:, 12:24] = (sc[ok] * kf).astype("<f4").view(np.uint8).reshape(-1, 12); b[:, 24:27] = rgb[ok].round(); b[:, 27] = (al[ok] * 255).round(); b[:, 28:32] = (q[ok] * 128 + 128).round().clip(0, 255); b.tofile(a.out); np.save(a.out.replace(".splat", "_near.npy"), near[ok]); say(f"{ok.sum():,} splats, {near[ok].sum():,} near -> {a.out}")
os._exit(0)

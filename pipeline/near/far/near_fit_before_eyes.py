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
from scipy.spatial import cKDTree
import msplat
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "tiles", "seeds", "context", "out")]; ap.add_argument("--radius", type=float, default=15); ap.add_argument("--mid", default="0,0"); ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--budget", type=int, default=1500000); ap.add_argument("--round", type=float, default=2.5); ap.add_argument("--every", type=int, default=100); ap.add_argument("--big", type=float, default=.12)
ap.add_argument("--still-back", action="store_true", help="the trainer's own fixed magenta background; otherwise each step has one of its own colour: with a fixed one, ground a little too bright learns to be a little transparent instead, and turns green against the magenta"); ap.add_argument("--aside", type=float, default=0, help="metres before the camera within which what is outside its picture is hidden from it (0: not at all)"); ap.add_argument("--inner", help="near_old.py's choice of the old model's splats that may stand in where nothing was measured"); ap.add_argument("--lr", default=".0008,.00002", help="metres a step, first and last"); ap.add_argument("--floor", type=float, default=.8, help="smallest half-width, in pixels of the nearest photo"); ap.add_argument("--thin", type=float, default=.25, help="smallest thickness, of the width"); ap.add_argument("--ssim", type=float, default=.2); ap.add_argument("--firm", type=float, default=.2, help="push towards solid or gone"); ap.add_argument("--grow-to", type=float, default=.6); ap.add_argument("--grow-every", type=int, default=100); ap.add_argument("--old-colours", action="store_true", help="start from the points' own colours, not from what the training photos show there"); ap.add_argument("--edge-on", type=float, default=.12, help="ground seen flatter than this (cosine to its normal) by a photo, and --worse times better by another, isn't painted by the first (0: all paint)"); ap.add_argument("--worse", type=float, default=4); ap.add_argument("--faded", type=float, default=.05, help="a splat fainter than this is put to use elsewhere")
ap.add_argument("--shore", action="store_true", help="rocks by the sea (shore_points.py): sea and sky are open (shore_mask.py), and what the photos show besides the given points, before or behind them, teaches nothing. Context `-`: no old model"); a = ap.parse_args()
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
def tame(sc, near, lmin, lround, lthin, lbig):          # within what the photos can tell; how many had to be
    n = 0
    for i in nb.prange(len(sc)):
        if not near[i]: continue
        x, y, z = sc[i, 0], sc[i, 1], sc[i, 2]; o = np.argsort(np.array([x, y, z])); s0, s1, s2 = sc[i, o[0]], sc[i, o[1]], sc[i, o[2]]; k = min(max(s1, lmin[i]), lbig); l = min(max(s2, k), min(k + lround, lbig)); m = min(max(s0, k + lthin), k)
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
        if dep[i] <= 0: continue
        a_, b_ = int(uv[i, 1]) // q, int(uv[i, 0]) // q
        if cos[i] < edge and f * max(cos[i], 0.) / dep[i] * worse < best[i]: bad[a_, b_] += 1
        else: good[a_, b_] += 1
    return bad, good
def turned(q, k):          # the k-th axis of each splat
    q = q / np.linalg.norm(q, axis=1, keepdims=True); w, x, y, z = q.T; M = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3); return np.take_along_axis(M, k[:, None, None], 2)[..., 0]
z = np.load(a.seeds); p, col, nor = (z[k].astype(np.float64) for k in ("p", "k", "n")); drawn = z["c"] == 0 if "c" in z.files else np.zeros(len(p), bool); m = np.hypot(p[:, 0] - mid[0], p[:, 1] - mid[1]) < a.radius; p, col, nor, drawn = p[m], col[m], nor[m], drawn[m]; tree = cKDTree(p); dd = tree.query(p, k=5, workers=6)[0][:, 1:]; gap = np.median(dd, 1)
bare = np.zeros(0, dtype=[(k, "f4") for k in ("x", "y", "z", "opacity", *(f"rot_{k}" for k in range(4)), *(f"scale_{k}" for k in range(3)), *(f"f_dc_{k}" for k in range(3)))])
v = bare if a.context == "-" else PlyData.read(a.context)["vertex"].data; e, vq = scene_level.with_scene(a.scene, np.stack([v["x"], v["y"], v["z"]], -1).astype(float) - ctr, np.stack([v[f"rot_{k}"] for k in range(4)], -1)); al = sig(v["opacity"].astype(float)); r = np.hypot(e[:, 0] - mid[0], e[:, 1] - mid[1]); far = (r >= a.radius) & (al > .02); gone = np.flatnonzero((r < a.radius) & (al > .3)); d, j_ = tree.query(e[gone], distance_upper_bound=1.5, workers=6); lim = .05 + 1.5 * np.where(np.isfinite(d), gap[np.minimum(j_, len(gap) - 1)], 0); ls = np.stack([v[f"scale_{k}"] for k in range(3)], -1).astype(float); inner = np.zeros(len(e), bool); inner[gone[(d > lim) & (d < 1.5) & (np.exp(ls[gone]).max(1) < .3)]] = True; k_ = np.load(a.inner)["keep"] if a.inner else np.ones(len(e), bool); inner &= k_; far &= k_; use = far | inner
say(f"{len(p):,} measured points {np.percentile(gap, [5, 50, 95]).round(4)} m apart; from the old model {far.sum():,} splats beyond {a.radius:g} m and {inner.sum():,} within it where nothing was measured")
q0 = np.stack([1 + nor[:, 2], -nor[:, 1], nor[:, 0], np.zeros(len(p))], 1); bad = nor[:, 2] < -.999; q0[bad] = [0, 1, 0, 0]; q0 /= np.linalg.norm(q0, axis=1, keepdims=True)
E = np.concatenate([p, e[use]]); LS = np.concatenate([np.log(np.stack([gap * .62, gap * .62, gap * .2], 1)), ls[use]]); Q = np.concatenate([q0, vq[use]]); DC = np.concatenate([(col / 255 - .5) / C0, np.stack([v[f"f_dc_{k}"] for k in range(3)], -1)[use]]); O = np.concatenate([np.full(len(p), logit(.8)), v["opacity"][use].astype(float)]); near = np.zeros(len(E), bool); near[:len(p)] = True; near[len(p):] = inner[use]; n = len(E)
cc = V["C"] + ctr; mean = cc.mean(0); S = 1 / np.abs(cc - mean).max(); fv, (w, h) = V["f"].astype(float), V["size"]; ds = msplat.Dataset(a.tiles); lr = [float(q) for q in a.lr.split(",")]
T = msplat.GaussianTrainer(ds, msplat.TrainingConfig(iterations=a.steps, sh_degree=1, sh_degree_interval=10 ** 9, num_downscales=0, warmup_length=10 ** 9, ssim_weight=a.ssim, keep_crs=True)); P = T.near_param
chk = np.array([[float(q) for q in l.split()[1:4]] for l in open(f"{a.tiles}/txt/points3D.txt")]); assert np.abs(P("means") / S + mean - chk).max() < .003, "the trainer's frame isn't what it was taken for"
room = a.budget - near.sum(); T.near_resize(int(n + max(room, 0))); T.near_resize(n); P("means")[:] = (E + ctr - mean) * S; P("scales")[:] = LS + math.log(S); P("quats")[:] = Q; P("dc")[:] = DC; P("rest")[:] = 0; P("opacity")[:] = O[:, None]; NAMES = ("means", "scales", "quats", "dc", "rest", "opacity")
for k in NAMES: P("m_" + k)[:] = 0; P("v_" + k)[:] = 0
T.near_means_lr(lr[0] * S, lr[1] * S); T.near_lr(0, lr[0] * S); px = footprint(E, V["R"], V["C"], fv, w, h); px[px == 0] = np.median(px[(px > 0) & near]); least = np.zeros(n, np.float32); least[:len(p)] = np.where(drawn, .52 * np.minimum(gap, .12), 0);          # (drawn ground stays closed: its discs may not shrink away from each other)
say(f"{ds.num_train} views; a pixel of the nearest photo covers {np.percentile(px[near], [5, 50, 95]).round(4)} m; {n:,} splats, {near.sum():,} of them near, up to {a.budget:,}")
def hold(): return tame(P("scales"), near, (np.log(np.maximum(np.maximum(px, 1e-5) * a.floor, least)) + math.log(S)).astype(np.float32), math.log(a.round), math.log(a.thin), math.log(a.big * S))
def grow(last):
    global near, px, n, least
    g, s = P("grad"), P("seen")
    if g is None: return
    g = np.where(s >= 2, g / np.maximum(s, 1), 0).astype(np.float64); al = sig(P("opacity")[:, 0]); sc = P("scales"); wide = np.sort(sc, 1)[:, 1:]; free = np.flatnonzero(near & ((al < a.faded) | ~np.isfinite(al))); ok = near & (al > .15) & (wide[:, 1] > np.log(px * a.floor * 1.5) + math.log(S)); ids = np.flatnonzero(ok); left = max(int(a.steps * a.grow_to) // a.grow_every - (last + 1) // a.grow_every, 1); room = math.ceil(max(a.budget - int(near.sum()), 0) / left * 1.3); want = min(len(free) + room, int(.12 * near.sum()), len(ids) // 3)          # (spread over the rounds that are left)
    if want < 10: return T.near_clear_stats()
    pr = g[ids] ** 1.5; pr /= pr.sum(); pick = rng.choice(ids, want, replace=False, p=pr) if (pr > 0).sum() > want else ids[np.argsort(-pr)[:want]]; reuse = free[:min(len(free), want)]; new = want - len(reuse); keep = {k: (P(k)[pick].copy()) for k in NAMES}
    if new > 0: T.near_resize(n + new); near = np.concatenate([near, np.ones(new, bool)]); px = np.concatenate([px, np.zeros(new, np.float32)]); least = np.concatenate([least, np.zeros(new, np.float32)])
    slot = np.concatenate([reuse, np.arange(n, n + new)]).astype(int); n += new; k = keep["scales"].argmax(1); ax = turned(keep["quats"], k); big = np.exp(keep["scales"].max(1)); off = ax * (big * .55)[:, None]; sc2 = keep["scales"].copy(); sc2[np.arange(want), k] -= math.log(1.55)
    for t, sgn in ((pick, 1), (slot, -1)):
        P("means")[t] = keep["means"] + sgn * off; P("scales")[t] = sc2
        for q in ("quats", "dc", "rest", "opacity"): P(q)[t] = keep[q]
        for q in NAMES: P("m_" + q)[t] = 0; P("v_" + q)[t] = 0
    px[slot] = px[pick]; least[pick] /= 1.4; least[slot] = least[pick]; T.near_clear_stats(); return len(free), want, new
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
if a.shore: import shore_views; SKY, OTHER = shore_views.bits(a.scene, V, p, say)
elif not a.still_back: skies()
BOX = {}          # people and cars (near_people.py): the trainer's own drawing goes over them, so that there is nothing to learn there
if os.path.exists(f"{a.tiles}/people.txt"):
    import re
    at_ = {str(q): i for i, q in enumerate(V["names"])}
    for l in open(f"{a.tiles}/people.txt"):
        f_ = l.split(" ")[0]
        for k, s_, b in re.findall(r"(\w+) ([\d.]+) \[([\d, -]+)\]", l[len(f_):]):
            x0, y0, x1, y1 = (int(q) for q in b.split(","))
            if f_ in at_ and k in ("person", "car", "truck", "bus") and x1 - x0 < 330 and y1 - y0 < 330: gx, gy = int(.35 * (x1 - x0)) + 12, int(.2 * (y1 - y0)) + 12; BOX.setdefault(at_[f_], []).append((max(x0 - gx, 0), max(y0 - gy, 0), min(x1 + gx, w), min(y1 + gy, h)))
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
EDGE = {}
def first_look():          # the points' colours from the photos that show them best; and which parts of which photos see their ground edge-on
    import cv2
    dec = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4).astype(np.float32); enc = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - .055); lut = dec(np.arange(256) / 255.); N_ = len(p); X = p.astype(np.float64); nr = nor.astype(np.float64); uv = np.zeros((N_, 2), np.float32); dep, cos = np.zeros(N_, np.float32), np.zeros(N_, np.float32); best, W_ = np.zeros(N_, np.float32), np.zeros(N_, np.float32); K = np.zeros((N_, 3), np.float32); g_ = gap.astype(np.float32)
    for i in range(len(fv)):
        onto(X, nr, V["R"][i].astype(np.float64), V["C"][i].astype(np.float64), float(fv[i]), w, h, 8, uv, dep, cos)
        for bits_ in (SKY, OTHER):
            if i in bits_: k = np.where(dep > 0, uv[:, 1].astype(int) * w + uv[:, 0].astype(int), 0); dep[(dep > 0) & (bits_[i][k >> 3] >> (7 - (k & 7)) & 1 > 0)] = 0
        for x0, y0, x1, y1 in BOX.get(i, []): dep[(uv[:, 0] > x0) & (uv[:, 0] < x1) & (uv[:, 1] > y0) & (uv[:, 1] < y1)] = 0
        if not (dep > 0).any(): continue
        im = lut[np.asarray(T.near_image(i))[..., :3]]; m_, off, wh, k = [], [], [], 0
        for _ in range(5): m_.append(im.ravel()); off.append(k); wh.append((im.shape[1], im.shape[0])); k += im.size; im = cv2.resize(im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        tint(uv, dep, cos, g_, float(fv[i]), np.concatenate(m_), np.array(off), np.array(wh), best, K, W_)
    if a.edge_on:
        for i in range(len(fv)):
            onto(X, nr, V["R"][i].astype(np.float64), V["C"][i].astype(np.float64), float(fv[i]), w, h, 8, uv, dep, cos); bad, good = flat_on(uv, dep, cos, float(fv[i]), best, w, h, 8, a.edge_on, a.worse); m = cv2.morphologyEx((bad > 2 * good).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            if m.mean() > .002: EDGE[i] = m
    ok = W_ > .02; K[ok] /= W_[ok, None]; W_[ok] = 1; dn_, jn_ = cKDTree(X[ok]).query(X[~ok], k=5, distance_upper_bound=.6, workers=6); hv = np.isfinite(dn_).sum(1) >= 3; bare = np.flatnonzero(~ok)[hv]; K[bare] = np.median(K[ok][np.minimum(jn_[hv], ok.sum() - 1)], 1); W_[bare] = 1          # (no photo reaches it: like those beside it)
    say(f"colours from the photos for {ok.mean():.1%} of the points, from those beside them for {len(bare) / len(ok):.1%}; ground seen edge-on in {len(EDGE)} views, on {np.mean([m.mean() for m in EDGE.values()]) if EDGE else 0:.0%} of them: not painted from there"); ok = ok | (W_ > .02); return ok, enc(K / np.maximum(W_, 1e-9)[:, None]).clip(0, 1)
if BOX: say(f"people and cars covered in {len(BOX)} views")
if not a.old_colours: ok_, k_ = first_look(); P("dc")[:len(p)][ok_] = ((k_[ok_] - .5) / C0).astype(np.float32)
full = np.flatnonzero(fv > fv.min() + 1) if fv.max() > fv.min() + 1 else np.arange(len(fv)); whole = np.setdiff1d(np.arange(len(fv)), full); names = [str(q) for q in V["names"]]; assert os.path.basename(ds.camera_name(0)) == names[0]; bag = []; hold(); cover(); last = None
CT = ((cc - mean) * S).astype(np.float64); RT = V["R"].astype(np.float64); LOW = np.flatnonzero([(aside(P("means"), RT[i], CT[i], fv[i], w, h, a.aside * S) & near).sum() > 40 for i in range(len(fv))]) if a.aside else np.array([], int); say(f"{len(LOW)} views with ground right by the camera, outside the picture: hidden from them"); LOW = set(LOW.tolist())          # (a trainer throws what lies beside the camera across the whole picture, and then learns to fade it: thin streaks of ground along the drone's own path)
def step(i):
    if not a.still_back:
        b = rng.random(3); P("background")[:] = b
        if i in OTHER: lay(T.near_image(i), OTHER[i], np.ascontiguousarray(T.render(i))); T.near_fresh(i)
        if i in SKY: wash(T.near_image(i), SKY[i], *(np.uint8(round(255 * v)) for v in b)); T.near_fresh(i)
    if i not in LOW: return T.near_step(i)
    k = np.flatnonzero(aside(P("means"), RT[i], CT[i], fv[i], w, h, a.aside * S)); o = P("opacity"); was = o[k].copy(); o[k] = -12; T.near_step(i); P("opacity")[k] = was
for s in range(a.steps):
    if not bag: bag = list(rng.permutation(np.concatenate([full, whole])))
    step(int(bag.pop()))
    if (s + 1) % 400 == 0: cover()
    if (s + 1) % a.every == 0:
        k = hold()
        if a.firm and s > a.steps * .3: o = P("opacity"); m = near[:, None]; o += np.where(m, np.clip(o, -1, 1) * a.firm, 0).astype(np.float32); np.clip(o, -8, 6, out=o)
        if (s + 1) % 1000 == 0: al = sig(P("opacity")[:, 0][near]); say(f"step {s + 1}: {n:,} splats, near {near.sum():,}; held back {k / near.sum():.1%}; opacity {np.percentile(al, [10, 25, 50]).round(2)}, faded {(al < .05).mean():.1%}; widths {(np.exp(np.percentile(np.sort(P('scales')[near][::7], 1), [10, 50, 90], axis=0)) / S * 1000).round(1).tolist()} mm", last)
    if (s + 1) % a.grow_every == 0 and s + 1 >= 300 and s + 1 < a.steps * a.grow_to: last = grow(s)
if os.environ.get("NEAR_ASK"):          # which photos push the ground at a place to fade: NEAR_ASK="e,n,r"
    qe, qn, qr = (float(v) for v in os.environ["NEAR_ASK"].split(",")); E_ = P("means").astype(float) / S + mean - ctr; ks = np.flatnonzero((np.hypot(E_[:, 0] - qe, E_[:, 1] - qn) < qr) & (np.abs(E_[:, 2] - np.median(E_[np.hypot(E_[:, 0] - qe, E_[:, 1] - qn) < qr, 2])) < .15)); out_ = []
    for i in range(len(fv)):
        P("m_opacity")[ks] = 0; hid = aside(P("means"), RT[i], CT[i], fv[i], w, h, a.aside * S)[ks].mean(); step(i); g_ = P("m_opacity")[ks][:, 0] / .1; X_ = (E_[ks] + ctr - cc[i]) @ RT[i].T; out_.append((float(g_.sum()), names[i], round(float(hid), 2), round(float(np.abs(g_).sum()), 6), np.median(X_, 0).round(1).tolist(), round(float((np.abs(X_[:, 0] / X_[:, 2]) * fv[i] < w / 2).mean() * (np.abs(X_[:, 1] / X_[:, 2]) * fv[i] < h / 2).mean()), 2)))
    out_.sort(reverse=True); say(f"{len(ks)} splats there, opacity {np.percentile(sig(P('opacity')[ks, 0]), [10, 50, 90]).round(2)}; push to fade: (sum, view, hidden share, size, middle in its axes, share in the picture)"); [print("   ", q) for q in out_[:12]]; print("    ... to firm:"); [print("   ", q) for q in out_[-6:]]
hold(); msplat.sync(); e = P("means").astype(float) / S + mean - ctr; sc = np.exp(P("scales").astype(float)) / S; al = sig(P("opacity")[:, 0].astype(float)); q = P("quats").astype(float); rgb = (P("dc") * C0 + .5).clip(0, 1) * 255; mv = near & (al > .03); moved = tree.query(e[mv][::11], workers=6)[0]; say(f"how far from the nearest measured point: {np.percentile(moved, [50, 90, 99]).round(3)} m")
px = footprint(e, V["R"], V["C"], fv, w, h); sc = np.sqrt(sc ** 2 + .3 * (np.where(near, px, 0) ** 2)[:, None]); ok = (al > .03) & np.isfinite(e).all(1) & np.isfinite(sc).all(1)
hd = math.radians(cfg["heading"]); Rv = np.array([[math.cos(hd), 0, math.sin(hd)], [0, 1, 0], [-math.sin(hd), 0, math.cos(hd)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]); kf = .8 / cfg["diameter"]; tq = np.linalg.eigh(np.array([[Rv[0, 0] - Rv[1, 1] - Rv[2, 2], 0, 0, 0], [Rv[0, 1] + Rv[1, 0], Rv[1, 1] - Rv[0, 0] - Rv[2, 2], 0, 0], [Rv[0, 2] + Rv[2, 0], Rv[1, 2] + Rv[2, 1], Rv[2, 2] - Rv[0, 0] - Rv[1, 1], 0], [Rv[2, 1] - Rv[1, 2], Rv[0, 2] - Rv[2, 0], Rv[1, 0] - Rv[0, 1], Rv[0, 0] + Rv[1, 1] + Rv[2, 2]]]) / 3)[1][:, 3]; aw, ax, ay, az = tq[3], tq[0], tq[1], tq[2]
q /= np.linalg.norm(q, axis=1, keepdims=True); bw, bx, by, bz = q.T; q = np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], 1); b = np.zeros((int(ok.sum()), 32), np.uint8)
b[:, :12] = (e[ok] @ Rv.T * kf).astype("<f4").view(np.uint8).reshape(-1, 12); b[:, 12:24] = (sc[ok] * kf).astype("<f4").view(np.uint8).reshape(-1, 12); b[:, 24:27] = rgb[ok].round(); b[:, 27] = (al[ok] * 255).round(); b[:, 28:32] = (q[ok] * 128 + 128).round().clip(0, 255); b.tofile(a.out); np.save(a.out.replace(".splat", "_near.npy"), near[ok]); say(f"{ok.sum():,} splats, {near[ok].sum():,} near -> {a.out}")
os._exit(0)

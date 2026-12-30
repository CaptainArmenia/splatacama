"""near_student.py <scene> <teacher.splat> <few.splat> <out.splat> --land <version> [--views 640] [--steps 8000] [--still 90] [--lose .35] [--most 1000000] [--plain] [--check 128] [--pic out.jpg]
The phones' file, after near_keep.py: its million splats learn from pictures of the finished computer's file to look like it. near_refit.py fits their colour, opacity and size; here they may move, turn and change their shape as well, and those that hardly
show are put to use where most is missing. A pirca whose visitors can walk 26 m from its middle (El aguilucho, 30 Dec 2026) had 249,000 splats within 15 m on phones, half as many as before its far ground was made of splats: from 3 m away its walls were specks on
a blur. No photo takes part: the teacher is the finished scene, with every repair, from where the app lets a visitor's camera be (near_keep.stands), every other view twice as large. So nothing new can come in, and nothing that was put right gets lost.
Nothing may be taken from where it is needed (30 Dec 2026, the first files it made: behind El aguilucho's hill and in fields 35 to 90 m from Pirca 2 of Caleta Ardiles the ground had dissolved into blobs. They show in few of 448 random views, only a third of those was asked each
time what hardly shows, and what hardly showed went, down to the last splat; the test views, as random as the others, said that all was well). So the views are chosen now: half of them as visitors stand, the others so that between them all of them show every place at its best twice,
out of 1,400 visitors' views, 200 of a headset's and the near ground piece by piece from above and from eight sides. All of them are asked. No spot of 2 m ever loses more than --lose of its splats (until the afternoon of 30 Dec 2026 a place of 4 to 8 m, and spots inside were emptied: near/far/giveback.py looks for such spots afterwards). Beyond the near ground a splat goes only if it shows far less than its own neighbours do (measured by all splats, a field 57 m off, made of a few large discs, got a hole of 4 m), and what shows in none of the views stays. At the end the ground is looked at
from above and from four sides out to --still metres: what is worse than before is named.
The trainer is msplat, as in near_fit.py (tools/ext/msplat, its arrays open to Python: near_param). It draws every splat widened by .3 pixel^2; the app makes it fainter by as much as well (faded). So before each step each splat gets the opacity the app would
draw it with in that view, and afterwards what the step has changed is given back to its own. --plain: the app draws this scene plain.
Each step has another colour behind everything, so that nothing learns to be a little transparent instead of a little darker. No needles: at most --round times longer than wide. Run it through tools/capped.sh, alone on the graphics chip."""
import argparse, hashlib, json, math, os, shutil, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numba as nb, numpy as np, visitor
C0 = .28209479177387814; sig = lambda x: 1 / (1 + np.exp(-x)); NAMES = ("means", "scales", "quats", "dc", "rest", "opacity")


@nb.njit(parallel=True, cache=True)
def tame(sc, lmin, lround, lthin, lbig):          # near_fit.py's: within what is allowed
    for i in nb.prange(len(sc)):
        x, y, z = sc[i, 0], sc[i, 1], sc[i, 2]; o = np.argsort(np.array([x, y, z])); s0, s1, s2 = sc[i, o[0]], sc[i, o[1]], sc[i, o[2]]; k = min(max(s1, lmin[i]), lbig[i]); l = min(max(s2, k), min(k + lround, lbig[i])); sc[i, o[0]] = min(max(s0, k + lthin), k); sc[i, o[1]] = k; sc[i, o[2]] = l


@nb.njit(parallel=True, fastmath=True, cache=True)
def faint(p, ls, q, o, R, c, f, w, h, was):          # what the app does to small splats: each one's opacity as it draws it in this view, written over the trainer's; its own is kept in `was`. Returns the logit it was given too
    n = len(p); put = np.empty(n, np.float32)
    for i in nb.prange(n):
        was[i] = o[i, 0]; put[i] = o[i, 0]; x, y, z = p[i, 0] - c[0], p[i, 1] - c[1], p[i, 2] - c[2]; d = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z
        if d <= 1e-4: continue
        px, py = R[0, 0] * x + R[0, 1] * y + R[0, 2] * z, R[1, 0] * x + R[1, 1] * y + R[1, 2] * z
        if abs(px) * f > d * w or abs(py) * f > d * h: continue
        a, b = f / d, 0.; j0, j1 = -f * px / (d * d), -f * py / (d * d)
        m0, m1, m2 = a * R[0, 0] + j0 * R[2, 0], a * R[0, 1] + j0 * R[2, 1], a * R[0, 2] + j0 * R[2, 2]; n0, n1, n2 = a * R[1, 0] + j1 * R[2, 0], a * R[1, 1] + j1 * R[2, 1], a * R[1, 2] + j1 * R[2, 2]
        g = 1 / np.sqrt(q[i, 0] ** 2 + q[i, 1] ** 2 + q[i, 2] ** 2 + q[i, 3] ** 2); qw, qx, qy, qz = q[i, 0] * g, q[i, 1] * g, q[i, 2] * g, q[i, 3] * g; sxx = sxy = syy = 0.
        for k in range(3):
            if k == 0: e0, e1, e2 = 1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + qw * qz), 2 * (qx * qz - qw * qy)
            elif k == 1: e0, e1, e2 = 2 * (qx * qy - qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz + qw * qx)
            else: e0, e1, e2 = 2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)
            s = np.exp(ls[i, k]); u, v = (m0 * e0 + m1 * e1 + m2 * e2) * s, (n0 * e0 + n1 * e1 + n2 * e2) * s; sxx += u * u; sxy += u * v; syy += v * v
        dim = np.sqrt(max(sxx * syy - sxy * sxy, 0.) / ((sxx + .3) * (syy + .3) - sxy * sxy)); al = min(max(dim / (1 + np.exp(-was[i])), 1e-5), .9999); put[i] = np.log(al / (1 - al)); o[i, 0] = put[i]
    return put


@nb.njit(parallel=True, cache=True)
def back(o, was, put):
    for i in nb.prange(len(was)): o[i, 0] = min(max(was[i] + o[i, 0] - put[i], -9.), 6.)


@nb.njit(parallel=True, cache=True)
def behind(goal, bg, out):          # the teacher's picture with this colour behind it
    for y in nb.prange(goal.shape[0]):
        for x in range(goal.shape[1]):
            t = goal[y, x, 3] / 255.
            for c in range(3): out[y, x, c] = np.uint8(min(goal[y, x, c] + t * bg[c] * 255 + .5, 255.))


def times(a, b):          # quaternions, one after the other
    aw, ax, ay, az = np.moveaxis(np.broadcast_to(a, b.shape), -1, 0); bw, bx, by, bz = b.T; return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], 1)


def frame(cfg):          # the file's axes, and as a quaternion
    h = math.radians(cfg["heading"]); R = np.array([[math.cos(h), 0, math.sin(h)], [0, 1, 0], [-math.sin(h), 0, math.cos(h)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]); K = np.linalg.eigh(np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0], [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0], [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0], [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]]]) / 3)[1][:, 3]; return R, np.array([K[3], K[0], K[1], K[2]]), .8 / cfg["diameter"]


def data(folder, cams, W, H):          # the views as the trainer reads them; no pictures yet
    import pycolmap
    os.makedirs(f"{folder}/images"); os.makedirs(f"{folder}/sparse/0"); os.makedirs(f"{folder}/txt"); grey = np.full((H, W, 3), 128, np.uint8); rows, fs = [], sorted({round(c[2], 6) for c in cams})
    for k, c in enumerate(cams): n = f"v_{k:04d}.JPG"; r, t = c[0], c[1]; q = pycolmap.Rotation3d(r).quat; rows.append(f"{k + 1} {q[3]} {q[0]} {q[1]} {q[2]} {t[0]} {t[1]} {t[2]} {fs.index(round(c[2], 6)) + 1} {n}\n\n"); cv2.imwrite(f"{folder}/images/{n}", grey)
    open(f"{folder}/txt/cameras.txt", "w").write("".join(f"{k + 1} PINHOLE {W} {H} {f} {f} {W / 2} {H / 2}\n" for k, f in enumerate(fs))); open(f"{folder}/txt/images.txt", "w").write("".join(rows)); p = np.random.default_rng(0).normal(0, 5, (4000, 3)).round(4); open(f"{folder}/txt/points3D.txt", "w").write("".join(f"{k + 1} {x} {y} {z} 128 128 128 1\n" for k, (x, y, z) in enumerate(p)))
    r = pycolmap.Reconstruction(); r.read_text(f"{folder}/txt"); r.write_binary(f"{folder}/sparse/0"); return p


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "teacher", "few", "out")]; add = ap.add_argument; add("--land"); add("--views", type=int, default=640); add("--steps", type=int, default=8000); add("--size", default="1200x700"); add("--check", type=int, default=128); add("--plain", action="store_true"); add("--same", help="a folder: the views and the teacher's pictures are kept there (3 GB) for the next file that learns from the same teacher, which then needn't draw them (3 to 15 minutes)"); add("--threads", type=int, default=12); add("--pic")
    add("--lr", default=".001,.00004", help="metres a step, first and last"); add("--round", type=float, default=3.); add("--thin", type=float, default=.2, help="smallest thickness, of the width"); add("--ssim", type=float, default=.2); add("--reuse", type=float, default=.02, help="share of the splats that are put to use elsewhere at most, every --every steps of the first six tenths (0: none)"); add("--ask", type=int, default=200, help="so many views at a time say what hardly shows, all of them in turn"); add("--lose", type=float, default=.35, help="no spot of 2 m loses more than this share of its splats. Counted in places as wide as 4 m at 57 m and 8 m at 85, as it was until the afternoon of 30 Dec 2026, a spot of 2 m went from 81 splats to 7: a hole in the ground"); add("--every", type=int, default=200); add("--slack", type=float, default=.12, help="a splat that fills less than this share of what the middle one of all does is free for use elsewhere"); add("--beside", type=float, default=.36, help="beyond the near ground it also has to fill less than this share of what the middle one of its own place does"); add("--most", type=int, default=1_000_000, help="more splats than this the file may not hold: those that show least go"); add("--still", type=float, default=90, help="splats farther out than this (metres) stay as they are, and none of them is put to use elsewhere: small on the page as they are, a crest's splats hardly show, and more than half of them had gone"); a = ap.parse_args(); t0 = time.time(); say = lambda *q: print(f"[{time.time() - t0:5.0f} s]", *q, flush=True)
    import msplat, near_keep, near_refit as NR; from scipy.stats import rankdata
    nb.set_num_threads(min(a.threads, nb.config.NUMBA_NUM_THREADS)); W, H = (int(v) for v in a.size.split("x")); L = visitor.limits(a.scene); fade = not a.plain; g = visitor.load(a.scene, a.few); land = None; rng = np.random.default_rng(4); n = len(g["enu"]); cfg = g["cfg"]
    if a.land: import near_middle; land = near_middle.painted(f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.land}")
    near_ = L["around"] + 3; r_ = lambda s: np.hypot(s["enu"][:, 0], s["enu"][:, 1]); side = 2 ** np.round(np.log2(np.maximum(2, .07 * r_(g)))); cell = np.unique(np.column_stack([side, np.floor(g["enu"] / side[:, None])]), axis=0, return_inverse=True)[1].ravel(); cells = int(cell.max()) + 1; spot = np.unique(np.floor(g["enu"] / 2.), axis=0, return_inverse=True)[1].ravel()          # (`spot`: two metres everywhere, for --lose)
    look = lambda eyes: [(lambda c, k: (c[0], c[1], c[2] * k, c[3], c[4], np.linalg.norm(np.subtract(e, t))))(visitor.camera(e, t, W, H), 1 + i % 2) for i, (e, t) in enumerate(eyes)]
    kept_ = None if not a.same else f"{a.same}/" + hashlib.md5(json.dumps([os.path.abspath(a.teacher), os.path.getsize(a.teacher), int(os.path.getmtime(a.teacher)), a.land, W, H, a.views, a.check, a.still, fade]).encode()).hexdigest()[:12] + ".npz"; wide = views_above(a.still)
    if kept_ and os.path.exists(kept_): K = np.load(kept_); cams, test = ([(np.ascontiguousarray(r), np.ascontiguousarray(v[:3]), *map(float, v[3:])) for r, v in zip(K[q + "R"], K[q + "v"])] for q in ("c", "t")); goal, want, G0 = K["goal"], K["want"], K["G0"]; say(f"{len(cams)} views and the teacher's pictures as the last file had them ({kept_})")
    else:
        T0 = visitor.load(a.scene, a.teacher); F0 = NR.FIELD(T0, slice(None)); T0 = {q: T0[q] for q in ("enu", "opacity")}          # (nine million splats: 1.2 GB less)
        many = look(near_keep.stands(T0, 1400, L, seed=21, land=land)); near_keep.HEAD = 1.; many += [(*c[:2], c[2] / (1 + i % 2), *c[3:]) for i, c in enumerate(look(near_keep.stands(T0, 200, L, seed=22, land=land)))]; near_keep.HEAD = 0.; page = len(many) - 200; e = T0["enu"][(T0["opacity"] > .5) & (r_(T0) < near_)]; many += tiles(e[rng.permutation(len(e))[:400_000]], .0085, W, H)
        F_ = NR.FIELD(g, slice(None)); M = np.concatenate([fills(*F_[:3], cell, cells, *NR.stack(many, np.arange(k, min(k + a.threads, len(many)))), W // 3, H // 3, fade) for k in range(0, len(many), a.threads)]); pick, full_, got = choose(M, a.views // 2, a.views, page); cams = [many[k] for k in pick]; M = F_ = None
        say(f"{len(many)} views to choose from: {sum(k < page for k in pick)} of the page's, {sum(page <= k < page + 200 for k in pick)} of a headset's and {sum(k >= page + 200 for k in pick)} of {len(many) - page - 200} pieces of the near ground are taken ({got} because they show something best); they show {full_:.1%} of {cells:,} places at their best"); test = look(near_keep.stands(T0, a.check, L, seed=902, land=land)); k_ = r_(T0) < a.still + 12; G0 = NR.aims(tuple(v[k_] for v in F0), wide, WIDE, WIDE, fade, len(wide), fine=2)
        n0 = len(F0[0]); T0 = None; goal, want = (NR.aims(F0, c, W, H, fade, a.threads) for c in (cams, test)); F0 = None; say(f"{len(cams)} views of the teacher ({n0:,} splats) and {len(test)} to measure with")
        if kept_: os.makedirs(a.same, exist_ok=True); [os.remove(f"{a.same}/{f}") for f in os.listdir(a.same) if f.endswith(".npz")]; np.savez(kept_[:-4] + ".part.npz", goal=goal, want=want, G0=G0, **{q + "R": np.stack([c[0] for c in v]) for q, v in (("c", cams), ("t", test))}, **{q + "v": np.array([[*c[1], *c[2:]] for c in v]) for q, v in (("c", cams), ("t", test))}); os.replace(kept_[:-4] + ".part.npz", kept_)
    say(f"{n:,} splats learn")
    air = np.array([115, 150, 172], np.float32); full = lambda o: o[..., :3] + o[..., 3:] / 255. * air; bl = lambda i: i[:H // 8 * 8, :W // 8 * 8].reshape(H // 8, 8, W // 8, 8, 3).mean((1, 3)); every = np.arange(n); dark = np.concatenate([32 / np.minimum(8 + .17 * (bl(full(w)) @ np.array([.3, .59, .11])), 32) for w in want]).ravel()          # (near_keep.py's dim(): how much more a level counts in the shade)

    def score(what, keep=False):
        P = NR.aims(NR.FIELD(g, every), test, W, H, fade, a.threads, fine=1); d, px = [], []
        for k in range(len(test)): e = full(P[k]) - full(want[k]); px.append(np.abs(e).mean()); d.append(np.abs(bl(e)).mean(-1).ravel())
        q, e = np.concatenate(d), np.concatenate(d) * dark; say(f"{what}: {np.mean(px):.2f} grey levels a pixel; blocks of 8 differ by {q.mean():.2f}, {(q > 12).mean():.2%} by more than 12, {(q > 25).mean():.3%} by more than 25; dark places counted by contrast: {e.mean():.2f}, {(e > 12).mean():.2%}, {(e > 25).mean():.3%}"); return P if keep else None
    before = score("before", bool(a.pic)); G1 = NR.aims(NR.FIELD(g, r_(g) < a.still + 12), wide, WIDE, WIDE, fade, len(wide), fine=1); Rv, tq, kf = frame(cfg); tmp = tempfile.mkdtemp(prefix="student_"); pts = data(tmp, cams, W, H); C = np.array([-c[0].T @ c[1] for c in cams]); mean = C.mean(0); S = 1 / np.abs(C - mean).max(); ds = msplat.Dataset(tmp); lr = [float(v) for v in a.lr.split(",")]
    T = msplat.GaussianTrainer(ds, msplat.TrainingConfig(iterations=a.steps, sh_degree=1, sh_degree_interval=10 ** 9, num_downscales=0, warmup_length=10 ** 9, ssim_weight=a.ssim, keep_crs=True)); P = T.near_param; assert all(os.path.basename(ds.camera_name(k)) == f"v_{k:04d}.JPG" for k in range(len(cams))); assert np.abs(P("means") / S + mean - pts).max() < .003, "the trainer's frame isn't what it was taken for"
    b = g["b"]; q = (b[:, 28:32].astype(np.float64) - 128) / 128; q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12; q = times(tq * [1, -1, -1, -1], q); w0 = np.sort(g["sig"], 1); T.near_resize(n); P("means")[:] = (g["enu"] - mean) * S; P("scales")[:] = np.log(np.maximum(g["sig"], 1e-5) * S); P("quats")[:] = q; P("dc")[:] = (g["rgb"] / 255 - .5) / C0; P("rest")[:] = 0; al = g["opacity"].clip(.004, .995); P("opacity")[:] = np.log(al / (1 - al))[:, None]
    for k in NAMES: P("m_" + k)[:] = 0; P("v_" + k)[:] = 0
    T.near_means_lr(lr[0] * S, lr[1] * S); T.near_lr(0, lr[0] * S); least = (np.log(np.maximum(.35 * w0[:, 1], .0025)) + math.log(S)).astype(np.float32); most = (np.log(np.clip(2.2 * w0[:, 2], .02, 1.5)) + math.log(S)).astype(np.float32); hold = lambda: tame(P("scales"), least, math.log(a.round), math.log(a.thin), most); hold(); was = np.empty(n, np.float32); RT = [c[0].astype(np.float64) for c in cams]; CT = ((C - mean) * S).astype(np.float64); still = np.flatnonzero(np.hypot(g["enu"][:, 0], g["enu"][:, 1]) > a.still); kept = {k: P(k)[still].copy() for k in NAMES}; rates = (None, .005, .001, .0025, None, .05); bag, moved, asked = [], 0, []

    def now():          # the trainer's splats as the app gets them
        msplat.sync(); e = P("means").astype(np.float64) / S + mean; s = np.exp(P("scales").astype(np.float64)) / S; q = P("quats").astype(np.float64); q /= np.linalg.norm(q, axis=1, keepdims=True); o = np.zeros((n, 32), np.uint8); o[:, :12] = (e @ Rv.T * kf).astype("<f4").view(np.uint8).reshape(-1, 12); o[:, 12:24] = (s * kf).astype("<f4").view(np.uint8).reshape(-1, 12); o[:, 24:27] = ((P("dc") * C0 + .5).clip(0, 1) * 255).round(); o[:, 27] = (sig(P("opacity")[:, 0].astype(np.float64)) * 255).round().clip(1, 255); o[:, 28:32] = (times(tq, q) * 128 + 128).round().clip(0, 255)
        return o

    def load(o): f = f"{tmp}/now.splat"; o.tofile(f); return visitor.load(a.scene, f)

    turns = max(1, round(len(cams) / a.ask)); held = np.zeros((turns, n), np.float32); asks = 0; there = np.bincount(spot); had = there.copy(); rad0 = r_(g)

    def reuse():          # splats that hardly show go where most is missing: one beside each of those that were pushed about most
        nonlocal moved, asks
        gr, se = P("grad"), P("seen")
        if gr is None: return
        gr = np.where(se >= 2, gr / np.maximum(se, 1), 0).astype(np.float64).ravel(); x = load(now()); E, C6, op = x["enu"], x["cov6"], x["opacity"]
        for w in range(turns) if asks == 0 else [asks % turns]: u = np.arange(w, len(cams), turns); held[w] = sum(shows(E, C6, op, *NR.stack(cams, u[k:k + a.threads]), W // 2, H // 2, fade) for k in range(0, len(u), a.threads))
        asks += 1; val = held.sum(0, dtype=np.float64) ** .25; loose = (val > 0) | (rad0 < near_); loose[still] = False; u = np.flatnonzero((val > 0) & loose); u = u[np.lexsort((val[u], cell[u]))]; c = cell[u]; at = np.flatnonzero(np.r_[True, c[1:] != c[:-1]]); many_ = np.diff(np.r_[at, len(c)]); mid = np.zeros(cells); mid[c[at]] = np.where(many_ >= 8, val[u[at + many_ // 2]], 0)          # (what the middle one of each place shows; none is free where only a few make the ground)
        free = np.flatnonzero(loose & ((val < np.minimum(np.where(rad0 < near_, np.inf, a.beside * mid[cell]), a.slack * np.median(val[u]))) | ((sig(P("opacity")[:, 0]) < .05) & (mid[cell] > 0))))
        o = free[np.lexsort((val[free], spot[free]))]; c = spot[o]; at = np.flatnonzero(np.r_[True, c[1:] != c[:-1]]) if len(c) else np.zeros(0, int); nth = np.arange(len(c)) - np.repeat(at, np.diff(np.r_[at, len(c)])); free = o[there[c] - nth - 1 >= (1 - a.lose) * had[c]]; free = free[np.argsort(val[free])]; sc = P("scales"); wide = np.sort(sc, 1)[:, 2]; ok = (sig(P("opacity")[:, 0]) > .15) & (wide > least + .5) & loose; ok[free] = False; ids = np.flatnonzero(ok); k = min(len(free), int(a.reuse * n), len(ids) // 3)
        if k < 100: return T.near_clear_stats()
        pr = gr[ids] ** 1.5; pr /= pr.sum(); pick = rng.choice(ids, k, replace=False, p=pr); slot = free[:k]; keep = {q: P(q)[pick].copy() for q in NAMES}; j = keep["scales"].argmax(1); qn = keep["quats"] / np.linalg.norm(keep["quats"], axis=1, keepdims=True); w, x_, y, z = qn.T; M = np.stack([1 - 2 * (y * y + z * z), 2 * (x_ * y - w * z), 2 * (x_ * z + w * y), 2 * (x_ * y + w * z), 1 - 2 * (x_ * x_ + z * z), 2 * (y * z - w * x_), 2 * (x_ * z - w * y), 2 * (y * z + w * x_), 1 - 2 * (x_ * x_ + y * y)], 1).reshape(-1, 3, 3); off = np.take_along_axis(M, j[:, None, None], 2)[..., 0] * (np.exp(keep["scales"].max(1)) * .55)[:, None]; keep["scales"][np.arange(k), j] -= math.log(1.55)
        for t, sign in ((pick, 1), (slot, -1)):
            P("means")[t] = keep["means"] + sign * off
            for q in NAMES[1:]: P(q)[t] = keep[q]
            for q in NAMES: P("m_" + q)[t] = 0; P("v_" + q)[t] = 0
        np.subtract.at(there, spot[slot], 1); np.add.at(there, spot[pick], 1); cell[slot] = cell[pick]; spot[slot] = spot[pick]; rad0[slot] = rad0[pick]; held[:, slot] = held[:, pick]; least[pick] -= .35; least[slot] = least[pick]; most[slot] = most[pick]; moved += k; T.near_clear_stats(); asked.append((len(free), k))
    for s in range(a.steps):
        if not bag: bag = list(rng.permutation(len(cams)))
        i = int(bag.pop()); bg = rng.random(3); P("background")[:] = bg; behind(goal[i], bg, T.near_image(i)); T.near_fresh(i); slow = 1 if s < .5 * a.steps else .1 ** ((s - .5 * a.steps) / (.5 * a.steps))
        for k, v in enumerate(rates):
            if v: T.near_lr(k, v * slow)
        if fade: put = faint(P("means"), P("scales"), P("quats"), P("opacity"), RT[i], CT[i], float(cams[i][2]), W, H, was)
        T.near_step(i)
        if fade: back(P("opacity"), was, put)
        if (s + 1) % 50 == 0:
            hold()
            for k in kept if len(still) else (): P(k)[still] = kept[k]
        if a.reuse and (s + 1) % a.every == 0 and 300 <= s + 1 < .6 * a.steps: reuse()
        if (s + 1) % 1000 == 0: g = load(now()); score(f"step {s + 1}, {moved:,} put to use elsewhere (of {'; '.join(f'{x:,}' for x, _ in asked[-3:])} that hardly showed)")
    hold()
    for k in kept if len(still) else (): P(k)[still] = kept[k]
    g = load(now()); ok = g["opacity"] > .03
    if ok.sum() > a.most: val = sum(shows(g["enu"], g["cov6"], g["opacity"], *NR.stack(cams, np.arange(k, min(k + a.threads, len(cams)))), W // 2, H // 2, fade) for k in range(0, len(cams), a.threads)); val[~ok] = np.inf; ok[np.argsort(val)[:int(ok.sum()) - a.most]] = False
    g["b"][ok].tofile(a.out); say(f"{ok.sum():,} splats -> {a.out}"); shutil.rmtree(tmp, ignore_errors=True)
    worse(G0, G1, NR.aims(NR.FIELD(visitor.load(a.scene, a.out), slice(None)), wide, WIDE, WIDE, fade, len(wide), fine=1), a.still, near_, say, a.pic)
    if a.pic:
        P_ = NR.aims(NR.FIELD(g, every), test, W, H, fade, a.threads, fine=1); d = [np.abs(bl(full(before[k]) - full(want[k]))).mean() for k in range(len(test))]; rows = [np.hstack([full(v[k]) for v in (want, before, P_)]) for k in np.argsort(d)[::-1][:: max(len(d) // 16, 1)][:8]]; cv2.imwrite(a.pic, np.vstack(rows)[..., ::-1].clip(0, 255).astype(np.uint8), [1, 88]); say(f"{a.pic}: teacher, before, after")
    sys.stdout.flush(); os._exit(0)          # (the trainer hangs when Python takes it down)


WIDE = 2800


def tiles(e, px, W, H, off=40.):          # the ground at these points, piece by piece from above and from eight sides, `off` metres away
    V = []; s = np.array([W, H]) * px
    for az, el in [(0, 90)] + [(q + 11, 40) for q in range(0, 360, 45)]:
        x, y = np.radians(az), np.radians(el); f = -np.array([np.cos(y) * np.sin(x), np.cos(y) * np.cos(x), np.sin(y)]); r = np.cross(f, [0, 0, 1.]) if el < 89 else np.array([1., 0, 0]); r /= np.linalg.norm(r); m = np.ascontiguousarray(np.stack([r, -np.cross(r, f), f])); p = e @ m.T; q, j, c = np.unique(np.floor(p[:, :2] / s), axis=0, return_inverse=True, return_counts=True); o = np.lexsort((p[:, 2], j.ravel())); z = p[o, 2][np.r_[0, np.cumsum(c)[:-1]] + c // 2]
        for k in np.flatnonzero(c > .1 * np.median(c)): eye = m.T @ np.array([*((q[k] + .5) * s), z[k] - off]); V.append((m, np.ascontiguousarray(-m @ eye), off / px, W / 2, H / 2, off))
    return V


def views_above(R):          # everything within R metres, from above and from four sides, without perspective
    V = []; px = 2 * R / WIDE
    for az, el in [(0, 90)] + [(q, 40) for q in (30, 120, 210, 300)]:
        x, y = np.radians(az), np.radians(el); f = -np.array([np.cos(y) * np.sin(x), np.cos(y) * np.cos(x), np.sin(y)]); r = np.cross(f, [0, 0, 1.]) if el < 89 else np.array([1., 0, 0]); r /= np.linalg.norm(r); m = np.ascontiguousarray(np.stack([r, -np.cross(r, f), f])); V.append((m, np.array([0, 0, 3000.]), 3000 / px, WIDE / 2, WIDE / 2, 3000 / px * 1.9 * METRE))
    return V


def worse(G0, G1, G2, R, near, say, pic):          # the ground from above and from four sides: teacher, before, after
    air = np.array([115, 150, 172], np.float32); c = 7; n = WIDE // c; b = lambda o: (o[..., :3] + o[..., 3:] / 255. * air).reshape(n, c, n, c, 3).mean((1, 3)); q = max(2, n // int(2 * R / 5)); m = n // q; out = []; yy, xx = np.mgrid[:n, :n]; rad = np.hypot(xx + .5 - n / 2, yy + .5 - n / 2) * 2 * R / n; names = "from above", "from the north-east", "from the south-east", "from the south-west", "from the north-west"
    for k in range(len(G0)):
        t, u, v = b(G0[k]), b(G1[k]), b(G2[k]); on = G0[k][..., 3].reshape(n, c, n, c).mean((1, 3)) < 60; d = [np.abs(w - t).mean(-1) for w in (u, v)]; sh = [((e > 25) & on)[:m * q, :m * q].reshape(m, q, m, q).mean((1, 3)) for e in d]; out.append((d, on, sh, t, v))
        say(f"  {names[k]}, out to {R:.0f} m, by more than 25 levels before and after: " + "; ".join(f"{a_} {(d[0][z] > 25).mean():.2%}, {(d[1][z] > 25).mean():.2%}" for a_, z in (("near", on & (rad < near)), ("beyond", on & (rad >= near))) if z.any()))
    gain = out[0][2][1] - out[0][2][0]; bad = np.argwhere(gain > .12); bad = bad[np.argsort(-gain[tuple(bad.T)])][:12]; say("  LOOK, worse than before, seen from above (east,north): " + "; ".join(f"{(j + .5) * q * 2 * R / n - R:.0f},{R - (i + .5) * q * 2 * R / n:.0f}" for i, j in bad) if len(bad) else "  no place is worse than before, seen from above")
    if pic:
        rows = []
        for k in (0, 1, 3): d, on, _, t, v = out[k]; red = np.where(((d[1] > 25) & on)[..., None], [0, 0, 255.], np.where(((d[1] > 12) & on)[..., None], [0, 200, 255.], t[..., ::-1] * .6)); rows.append(np.hstack([t[..., ::-1], v[..., ::-1], red]))
        f = pic.rsplit(".", 1)[0] + "_ground.jpg"; cv2.imwrite(f, np.vstack(rows).clip(0, 255).astype(np.uint8), [1, 90]); say(f"  {f}: teacher, after, what is off (yellow over 12, red over 25)")


@nb.njit(cache=True)
def filled(enu, cov6, opacity, Rc, tc, fl, cx, cy, W, H, fade):          # the splats of a view and how many pixels each of them fills, what lies before it taken into account
    ids, E, B = seen_(enu, cov6, Rc, tc, fl, cx, cy, W, H); T = np.ones((H, W), np.float32); S = np.zeros(len(ids), np.float32)
    for k in range(len(ids)):
        u, v, ca, cb, cc = E[k, 0], E[k, 1], E[k, 2], E[k, 3], E[k, 4]; op = opacity[ids[k]] * (E[k, 6] if fade else 1.); s = 0.
        for yy in range(B[k, 0], B[k, 1]):
            dy = yy + .5 - v
            for xx in range(B[k, 2], B[k, 3]):
                t = T[yy, xx]
                if t < .004: continue
                dx = xx + .5 - u; p = -.5 * (ca * dx * dx + cc * dy * dy) - cb * dx * dy
                if p < -4.5: continue
                al = min(op * np.exp(p), .99); s += al * t; T[yy, xx] = t * (1 - al)
        S[k] = s
    return ids, S


@nb.njit(parallel=True, cache=True)
def fills(enu, cov6, opacity, cell, cells, Rcs, tcs, fls, cx, cy, W, H, fade):          # how many pixels each place fills in each view, drawn at a third of the size
    O = np.zeros((Rcs.shape[0], cells), np.float32)
    for q in nb.prange(Rcs.shape[0]):
        ids, S = filled(enu, cov6, opacity, Rcs[q], tcs[q], fls[q] / 3, cx / 3, cy / 3, W, H, fade)
        for k in range(len(ids)): O[q, cell[ids[k]]] += S[k]
    return O


@nb.njit(parallel=True, cache=True)
def gains(A, have, imp, need):
    o = np.zeros(len(A))
    for v in nb.prange(len(A)):
        s = 0.
        for j in range(A.shape[1]): s += (min(need, have[j] + A[v, j]) - have[j]) * imp[j]
        o[v] = s
    return o


def choose(M, first, n, page, need=2.):          # views (rows; the pixels each place fills in them): the first so many, as visitors stand, then those that between them all show every place at its best, `need` times; once they do, more of the page's
    best = M.max(0); ok = best >= 3; A = np.minimum(M[:, ok] / (.7 * best[ok]), 1).astype(np.float32); imp = np.sqrt(M[:, ok].mean(0)) + 1e-3; have = np.minimum(A[:first].sum(0), need); out = list(range(first)); left = np.ones(len(M), bool); left[:first] = False
    while len(out) < n:
        w = np.where(left, gains(A, have, imp, need), -1); v = int(w.argmax())
        if w[v] <= 1e-5 * imp.sum(): break
        out.append(v); left[v] = False; have = np.minimum(need, have + A[v])
    got = len(out) - first; out += [k for k in range(page) if left[k]][:n - len(out)]; return out, float((have >= .99).mean()), got


@nb.njit(parallel=True, cache=True)
def shows(enu, cov6, opacity, Rcs, tcs, fls, cx, cy, W, H, fade):          # how many pixels each splat fills in these views (drawn at half the size), what lies before it taken into account: the sum of the fourth powers, so that what shows fully in three views counts nearly as much as what shows in a hundred
    n = len(enu); O = np.zeros((Rcs.shape[0], n), np.float32)
    for q in nb.prange(Rcs.shape[0]):
        ids, S = filled(enu, cov6, opacity, Rcs[q], tcs[q], fls[q] / 2, cx / 2, cy / 2, W, H, fade)
        for k in range(len(ids)): O[q, ids[k]] = min(S[k], 64.) ** 4
    o = np.zeros(n)
    for i in nb.prange(n):
        for q in range(Rcs.shape[0]): o[i] += O[q, i]
    return o


from near_refit import METRE, seen as seen_          # noqa: E402
if __name__ == "__main__": main()

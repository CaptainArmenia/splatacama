"""near_refit.py <scene> <whole.splat> <thinned.splat> <out.splat> [--rounds 5] [--parts 3] [--reach 17] [--looks 140] [--tiles 200] [--land v6] [--check 96]
After near_keep.py: the splats that stay take over what those that went had drawn. A white shell that lay half under four clear red splats shines by itself once they are gone (the red trail at Pirca del Chango Amaro turned white), and
where a dark one went from between two stones there is a hole. So the whole scene is drawn from many places (the near ground in a scanner's tiles from seventeen sides, near_keep.py's tiles(); everything from where the app lets a visitor's
camera be, its stands()), the thinned one from the same, and what differs is shared out among the splats that show there: a little of it to each one's colour, its opacity and its size. As many splats as before, where they were, turned as
they were. Each sample has another colour behind it all, so that no splat learns to be a little transparent instead of a little darker.
The colours themselves are fitted to the whole scene's own colour in each pixel, whatever is behind (since the morning of 28 Dec 2026). Before, they followed that random colour behind wherever the thinned scene let a little more through than the whole: each place kept the hue of the
last ones drawn. A grey rock on the shore of Pirca 1 of Caleta Ardiles got purple edges; 0 to 24 squares of 2 m in each scene made before were off by 3 to 6 levels. `--rounds 2` on a finished file takes most of it away.
The app draws in one of two ways. Plain: every splat is widened by .3 pixel^2. That's what the trainers do, at the photos' own size. But from farther away than the photos the smallest splats come out many times too large, and what lies on top
drowns the rest: from 45 m the red trail was white, the ground 7 levels too bright, at an eighth of the photos' size 13. Faded (--fade, the default; landmarks.json without `plainBlur`): widened, and fainter by as much. near_fit.py's splats
have the photos' .3 pixel^2 in their own size, so they lose nothing near by. At the photos' size both are as good (16.5 grey levels off the photos), at a quarter of it 11.4 against 16.0, at an eighth 10.1 against 20.2 (27 Dec 2026, Pirca del
Chango Amaro). An older model (msplat's or Brush's own) is better plain near by. What the fit aims at is the whole scene drawn up to four times as fine and averaged, as a camera sees it; so the thinned one makes up for what fading takes.
The steps are those of a least-squares fit in which every pixel's error is shared among those that draw it by how much they can do about it (the sums can't overshoot, whatever lies over whatever). --check: views and tiles that had no
part in it, before and after.
Until 30 Dec 2026 a splat covered at most 240 pixels of a picture, so one right before the camera came out as a square: in 9 of 48 visitors' views at Pirca del Rubio Mugre more than a hundredth of the picture was off. near_student.py's teacher
is drawn with this too."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numba, numpy as np
FIELDS = ("enu", "cov6", "opacity", "rgb")


@numba.njit(cache=True)
def seen(enu, cov6, Rc, tc, fl, cx, cy, W, H, fine=1):          # the splats in a view, the nearest first, and each one's ellipse in the picture (near_keep.py's picture() draws the same); how much of its size is its own (the rest is the .3 pixel^2 every splat is widened by), and how much fainter that makes it if it's faded. fine: so many times finer than the picture is wanted
    n = enu.shape[0]; sel = np.empty(n, np.int32); dep = np.empty(n, np.float32); m = 0
    for i in range(n):
        pz = Rc[2, 0] * enu[i, 0] + Rc[2, 1] * enu[i, 1] + Rc[2, 2] * enu[i, 2] + tc[2]
        if pz < .2: continue
        px = Rc[0, 0] * enu[i, 0] + Rc[0, 1] * enu[i, 1] + Rc[0, 2] * enu[i, 2] + tc[0]; py = Rc[1, 0] * enu[i, 0] + Rc[1, 1] * enu[i, 1] + Rc[1, 2] * enu[i, 2] + tc[1]; u = fl * px / pz + cx; v = fl * py / pz + cy
        far = min(max(40. * fine, 3 * abs(fl) * np.sqrt(cov6[i, 0] + cov6[i, 3] + cov6[i, 5]) / pz), max(.2 * W, 40. * fine))          # (a large one close to the camera reaches in from outside; the app leaves out what stands farther out than this, too)
        if u < -far or u > W + far or v < -far or v > H + far: continue
        sel[m] = i; dep[m] = pz; m += 1
    order = np.argsort(dep[:m]); ids = np.empty(m, np.int32); E = np.empty((m, 7), np.float32); B = np.empty((m, 4), np.int32); j = 0
    for k in range(m):
        i = sel[order[k]]; x, y, z = enu[i, 0], enu[i, 1], enu[i, 2]; pz = Rc[2, 0] * x + Rc[2, 1] * y + Rc[2, 2] * z + tc[2]; px = Rc[0, 0] * x + Rc[0, 1] * y + Rc[0, 2] * z + tc[0]; py = Rc[1, 0] * x + Rc[1, 1] * y + Rc[1, 2] * z + tc[1]; u = fl * px / pz + cx; v = fl * py / pz + cy
        j00 = fl / pz; j02 = -fl * px / (pz * pz); j12 = -fl * py / (pz * pz); m0 = j00 * Rc[0, 0] + j02 * Rc[2, 0]; m1 = j00 * Rc[0, 1] + j02 * Rc[2, 1]; m2 = j00 * Rc[0, 2] + j02 * Rc[2, 2]; n0 = j00 * Rc[1, 0] + j12 * Rc[2, 0]; n1 = j00 * Rc[1, 1] + j12 * Rc[2, 1]; n2 = j00 * Rc[1, 2] + j12 * Rc[2, 2]
        a, b, c, d, e, f = cov6[i, 0], cov6[i, 1], cov6[i, 2], cov6[i, 3], cov6[i, 4], cov6[i, 5]; t0 = a * m0 + b * m1 + c * m2; t1 = b * m0 + d * m1 + e * m2; t2 = c * m0 + e * m1 + f * m2; sxx = m0 * t0 + m1 * t1 + m2 * t2 + .3; sxy = n0 * t0 + n1 * t1 + n2 * t2
        t0 = a * n0 + b * n1 + c * n2; t1 = b * n0 + d * n1 + e * n2; t2 = c * n0 + e * n1 + f * n2; syy = n0 * t0 + n1 * t1 + n2 * t2 + .3; det = sxx * syy - sxy * sxy
        if det <= 1e-9: continue
        r = int(min(np.ceil(3 * np.sqrt(max(sxx, syy))), 700. * fine)); iu, iv = int(u), int(v); y0, y1, x0, x1 = max(0, iv - r), min(H, iv + r + 1), max(0, iu - r), min(W, iu + r + 1)
        if y0 >= y1 or x0 >= x1: continue
        ids[j] = i; E[j, 0], E[j, 1], E[j, 2], E[j, 3], E[j, 4], E[j, 5] = u, v, syy / det, -sxy / det, sxx / det, 1 - .6 / (sxx + syy); E[j, 6] = np.sqrt(max((sxx - .3) * (syy - .3) - sxy * sxy, 0.) / det); B[j, 0], B[j, 1], B[j, 2], B[j, 3] = y0, y1, x0, x1; j += 1
    return ids[:j], E[:j], B[:j]


@numba.njit(cache=True)
def drawn(ids, E, B, opacity, rgb, fade, C, T):          # the picture without anything behind it (C), and what is left open (T)
    C[:] = 0; T[:] = 1
    for k in range(len(ids)):
        i = ids[k]; u, v, ca, cb, cc = E[k, 0], E[k, 1], E[k, 2], E[k, 3], E[k, 4]; op = opacity[i] * (E[k, 6] if fade else 1.); r0, r1, r2 = rgb[i, 0], rgb[i, 1], rgb[i, 2]
        for yy in range(B[k, 0], B[k, 1]):
            dy = yy + .5 - v
            for xx in range(B[k, 2], B[k, 3]):
                t = T[yy, xx]
                if t < .004: continue
                dx = xx + .5 - u; p = -.5 * (ca * dx * dx + cc * dy * dy) - cb * dx * dy
                if p < -4.5: continue
                al = min(op * np.exp(p), .99); w = al * t; C[yy, xx, 0] += w * r0; C[yy, xx, 1] += w * r1; C[yy, xx, 2] += w * r2; T[yy, xx] = t * (1 - al)


@numba.njit(parallel=True, cache=True)
def pictures(enu, cov6, opacity, rgb, Rcs, tcs, fls, cx, cy, W, H, fade, fine, out):          # as bytes: red, green, blue without what is behind, and how open it is; drawn `fine` times as fine and averaged
    for q in numba.prange(Rcs.shape[0]):
        w, h = W * fine, H * fine; ids, E, B = seen(enu, cov6, Rcs[q], tcs[q], fls[q] * fine, cx * fine, cy * fine, w, h, fine); C, T = np.empty((h, w, 3), np.float32), np.empty((h, w), np.float32); drawn(ids, E, B, opacity, rgb, fade, C, T); k = 1. / fine ** 2
        for y in range(H):
            for x in range(W):
                s0 = s1 = s2 = s3 = 0.
                for b in range(y * fine, (y + 1) * fine):
                    for a in range(x * fine, (x + 1) * fine): s0 += C[b, a, 0]; s1 += C[b, a, 1]; s2 += C[b, a, 2]; s3 += T[b, a]
                out[q, y, x, 0] = np.uint8(min(s0 * k + .5, 255.)); out[q, y, x, 1] = np.uint8(min(s1 * k + .5, 255.)); out[q, y, x, 2] = np.uint8(min(s2 * k + .5, 255.)); out[q, y, x, 3] = np.uint8(min(s3 * k * 255 + .5, 255.))


@numba.njit(cache=True)
def lesson(enu, cov6, opacity, rgb, Rc, tc, fl, cx, cy, W, H, back, goal, unit, fade, g, d, px):          # one view: what each splat's colour, opacity and size should do about the difference (g: how much, d: against what), and the pixels it fills
    ids, E, B = seen(enu, cov6, Rc, tc, fl, cx, cy, W, H); I, T = np.empty((H, W, 3), np.float32), np.empty((H, W), np.float32); drawn(ids, E, B, opacity, rgb, fade, I, T); D = np.empty((H, W, 3), np.float32); Q = np.empty((H, W, 3), np.float32); err = 0.
    for y in range(H):
        for x in range(W):
            full = 1 - goal[y, x, 3] / 255.          # (how much of the pixel the whole scene fills)
            for c in range(3):
                Q[y, x, c] = goal[y, x, c] / full * (1 - T[y, x]) - I[y, x, c] if full > .15 else 0.          # what the colours should do about it: be the whole scene's own colour there, whatever is behind and however open each of the two is
                I[y, x, c] += T[y, x] * back[c]; D[y, x, c] = goal[y, x, c] + goal[y, x, 3] / 255. * back[c] - I[y, x, c]; err += abs(D[y, x, c])
    S = np.zeros((H, W, 3), np.float32); A = np.empty((H, W, 3), np.float32); uc, uo, us = unit[0], unit[1], unit[2]
    for again in range(2):          # first how much those that draw a pixel could do about it, all together; then each one's share
        A[:] = 0; T[:] = 1
        for k in range(len(ids)):
            i = ids[k]; u, v, ca, cb, cc, own = E[k, 0], E[k, 1], E[k, 2], E[k, 3], E[k, 4], E[k, 5]; dim = E[k, 6] if fade else 1.; op = opacity[i] * dim
            for yy in range(B[k, 0], B[k, 1]):
                dy = yy + .5 - v
                for xx in range(B[k, 2], B[k, 3]):
                    t = T[yy, xx]
                    if t < .004: continue
                    dx = xx + .5 - u; p = -.5 * (ca * dx * dx + cc * dy * dy) - cb * dx * dy
                    if p < -4.5: continue
                    e = np.exp(p); al = min(op * e, .99); w = al * t; after = t * (1 - al); T[yy, xx] = after; jo = dim * e * t if op * e < .99 else 0.; js = w * (-2 * p * own + (2 * (1 - own) if fade else 0.))
                    for c in range(3):
                        A[yy, xx, c] += w * rgb[i, c]; than = rgb[i, c] - (I[yy, xx, c] - A[yy, xx, c]) / after          # (against what lies behind it there)
                        if again == 0: S[yy, xx, c] += w * uc + abs(than) * (jo * uo + js * us)
                        else: s = S[yy, xx, c] + 1e-3; e_ = D[yy, xx, c]; g[i, c] += w * Q[yy, xx, c]; d[i, c] += w * s / uc; g[i, 3] += jo * than * e_; d[i, 3] += jo * abs(than) * s / uo; g[i, 4] += js * than * e_; d[i, 4] += js * abs(than) * s / us
                    if again: px[i] += w
    return err / (3 * H * W)


@numba.njit(parallel=True, cache=True)
def lessons(enu, cov6, opacity, rgb, Rcs, tcs, fls, cx, cy, W, H, backs, goals, unit, fade, G, D, P, errs):
    for q in numba.prange(Rcs.shape[0]): errs[q] = lesson(enu, cov6, opacity, rgb, Rcs[q], tcs[q], fls[q], cx, cy, W, H, backs[q], goals[q], unit, fade, G[q], D[q], P[q])


METRE = .012
FIELD = lambda s, i: (s["enu"][i], s["cov6"][i].astype(np.float32), s["opacity"][i].astype(np.float32), s["rgb"][i].astype(np.float32))
def aims(s, cams, W, H, fade, threads, fine=4, metre=METRE, room=1.3e9):
    """The scene s from those places [(R, t, f, cx, cy, metres to what is looked at)], as fine as it takes for a pixel to cover no more than `metre` there (at most `fine` times as fine), averaged. room: bytes for all threads' pictures together."""
    out = np.empty((len(cams), H, W, 4), np.uint8); k = np.clip(np.ceil([c[5] / c[2] / metre for c in cams]), 1, fine).astype(int)
    for q in np.unique(k):
        u = np.flatnonzero(k == q); m = max(1, min(threads, int(room / (W * H * q * q * 16))))
        for a in range(0, len(u), m): v = u[a:a + m]; o = np.empty((len(v), H, W, 4), np.uint8); pictures(*s, *stack(cams, v), W, H, fade, int(q), o); out[v] = o
    return out
def stack(cams, v): return np.ascontiguousarray([cams[i][0] for i in v]), np.ascontiguousarray([cams[i][1] for i in v]).astype(np.float64), np.array([cams[i][2] for i in v], np.float64), float(cams[0][3]), float(cams[0][4])


def refit(was, g, sets, fade=True, rounds=5, parts=3, threads=10, unit=(15., .15, .12), pace=.9, colour=70., wide=(.75, 1.4), least=4., say=print):
    """was, g: the whole scene and the thinned one (visitor.load's fields; g is changed in place, its bytes `b` too). sets: [(cameras [(R, t, f, cx, cy, metres to what is looked at)], W, H, reach or None)]: views of one size; reach: only splats within so many metres are drawn in them."""
    t0 = time.time(); n = len(g["enu"]); rng = np.random.default_rng(11); E, C6 = g["enu"], g["cov6"].astype(np.float32).copy(); op, rgb = g["opacity"].astype(np.float32).copy(), g["rgb"].astype(np.float32).copy(); rgb0, op0, grown = rgb.copy(), op.copy(), np.ones(n, np.float32); unit = np.array(unit, np.float32); J = []
    for cams, W, H, reach in sets:
        near = lambda s: np.flatnonzero(np.hypot(s["enu"][:, 0], s["enu"][:, 1]) < reach) if reach else np.arange(len(s["enu"]))
        J.append((cams, W, H, near(g), aims(FIELD(was, near(was)), cams, W, H, fade, threads)))
    say(f"[{time.time() - t0:.0f} s] {sum(len(j[0]) for j in J)} views of the whole scene, {sum(j[4].nbytes for j in J) / 1e9:.1f} GB")
    for r in range(rounds * parts):          # (a part of the views at a time: as good a step from a third of them, and three for the same work)
        G, D, P = np.zeros((n, 5), np.float32), np.zeros((n, 5), np.float32), np.zeros(n, np.float32); err = []
        for cams, W, H, idx, goal in J:
            a, b, c, d = E[idx], C6[idx], op[idx], rgb[idx]; g_, d_, p_ = np.zeros((threads, len(idx), 5), np.float32), np.zeros((threads, len(idx), 5), np.float32), np.zeros((threads, len(idx)), np.float32)
            u = np.arange(r % parts, len(cams), parts)
            for k in range(0, len(u), threads):
                v = u[k:k + threads]; m = len(v); e = np.zeros(m); lessons(a, b, c, d, *stack(cams, v), W, H, rng.uniform(20, 235, (m, 3)).astype(np.float32), goal[v], unit, fade, g_, d_, p_, e); err += list(e)
            G[idx] += g_.sum(0); D[idx] += d_.sum(0); P[idx] += p_.sum(0)
        firm = (pace * P / (P + least))[:, None]; X = firm * G / np.maximum(D, 1e-6); rgb = np.clip(np.clip(rgb + X[:, :3], rgb0 - colour, rgb0 + colour), 0, 255); op = np.clip(op + X[:, 3], np.minimum(op0, .3), 1.); f = np.clip(grown * np.exp(np.clip(X[:, 4], -.2, .2)), *wide); C6 *= ((f / grown) ** 2)[:, None]; grown = f
        if (r + 1) % parts == 0: say(f"[{time.time() - t0:.0f} s] round {r // parts + 1}: {np.mean(err):.2f} grey levels apart; colours moved by {np.abs(rgb - rgb0).mean():.1f}, opacity {np.mean(op - op0):+.3f}, size x{grown.mean():.3f}")
    b = g["b"]; b[:, 24:27] = np.clip(np.round(rgb), 0, 255).astype(np.uint8); b[:, 27] = np.clip(np.round(op * 255), 1, 255).astype(np.uint8); b[:, 12:24] = np.ascontiguousarray(b[:, 12:24].copy().view(np.float32).reshape(-1, 3) * grown[:, None]).astype(np.float32).view(np.uint8).reshape(-1, 12); g["rgb"] = b[:, 24:27].astype(g["rgb"].dtype); g["opacity"] = (b[:, 27] / 255.).astype(g["opacity"].dtype); g["cov6"] = C6.astype(g["cov6"].dtype); return g


def places(was, L, land, tiles, stands, camera, reach, n_tiles, n_looks, turn=0., seed=77, px=.006, N=1000, W=1200, H=700):
    """What a fit or a check looks at: tiles of the near ground (near_keep.py's tiles(), out to `reach` metres) and visitors' places (its stands())."""
    rng = np.random.default_rng(3); V = tiles(was, reach, turn, px, N); scan = [(*V[i], 3000 / px, N / 2, N / 2, 1.9 * METRE * 3000 / px) for i in rng.permutation(len(V))[:n_tiles]]; out = [(scan, N, N, reach + 12)] if scan else []          # (a tile is looked at from 3 km off; drawn twice as fine)
    eyes = stands(was, n_looks, L, seed=seed, land=land); see = [(lambda c, k: (c[0], c[1], c[2] * k, c[3], c[4], np.linalg.norm(np.subtract(e, t))))(camera(e, t, W, H), 1 + i % 2) for i, (e, t) in enumerate(eyes)]; return out + [(see, W, H, None)]          # (every other one as sharp as on a screen of twice as many pixels: its middle)


def part_of_keep():          # near_keep.py runs as soon as it's imported: its functions by themselves
    import tempfile; here = os.path.dirname(os.path.abspath(__file__)); src = open(f"{here}/near_keep.py").read().split('if __name__ == "__main__":')[0]; i = src.index("\nap = argparse"); j = src.index("\n@numba.njit"); d = tempfile.mkdtemp(); open(f"{d}/near_keep_part.py", "w").write((src[:i] + "\n" + src[j:]).replace("os.path.dirname(os.path.abspath(__file__))", repr(here))); sys.path.insert(0, d); import near_keep_part; return near_keep_part


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "whole", "thin", "out")]; ap.add_argument("--rounds", type=int, default=5); ap.add_argument("--parts", type=int, default=3); ap.add_argument("--reach", type=float, default=-1, help="how far out the near ground is scanned; -1: as far as a visitor's camera comes, and 3 m"); ap.add_argument("--looks", type=int, default=140); ap.add_argument("--tiles", type=int, default=200); ap.add_argument("--land"); ap.add_argument("--threads", type=int, default=10); ap.add_argument("--px", type=float, default=.006); ap.add_argument("--check", type=int, default=96); ap.add_argument("--plain", action="store_true", help="the app draws it plain (landmarks.json: plainBlur)")
    a = ap.parse_args(); import visitor; nk = part_of_keep(); a.threads = min(a.threads, numba.config.NUMBA_NUM_THREADS); numba.set_num_threads(a.threads); was, g = visitor.load(a.scene, a.whole), visitor.load(a.scene, a.thin); L = visitor.limits(a.scene); reach = a.reach if a.reach > 0 else L["around"] + 3; land = None; fade = not a.plain
    if a.land: import near_middle; land = near_middle.painted(f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.land}")
    back = np.array([115, 150, 172], np.float32)
    at = lambda n, m, turn, seed: places(was, L, land, nk.tiles, nk.stands, visitor.camera, reach, n, m, turn, seed, a.px); test = at(a.check, a.check, 7., 902); near = lambda s, r: np.flatnonzero(np.hypot(s["enu"][:, 0], s["enu"][:, 1]) < r) if r else slice(None); goal = [aims(FIELD(was, near(was, r)), c, w, h, fade, a.threads) for c, w, h, r in test]
    def score(g, what, fade):
        for (cams, w, h, r), A, name in zip(test, goal, ("near ground, scanned", "from visitors' places")):
            P = aims(FIELD(g, near(g, r)), cams, w, h, fade, a.threads, fine=1); d, px, lean, hue = [], [], [], []; bl = lambda i: i[:h // 8 * 8, :w // 8 * 8].reshape(h // 8, 8, w // 8, 8, 3).mean((1, 3)); full = lambda o: o[..., :3] + o[..., 3:] / 255. * back
            for q in range(len(cams)): e = full(P[q]) - full(A[q]); px.append(np.abs(e).mean()); lean.append(e.mean()); m = bl(e); d.append(np.abs(m).mean(-1).ravel()); hue.append(np.abs(m - m.mean(-1, keepdims=True)).max(-1).ravel())
            d = np.concatenate(d); print(f"{what}, {name}: {np.mean(px):.2f} grey levels a pixel ({np.mean(lean):+.1f}); blocks of 8 differ by {d.mean():.2f}, {(d > 12).mean():.2%} by more than 12, {(d > 25).mean():.3%} by more than 25; their hue by {np.concatenate(hue).mean():.2f}, {(np.concatenate(hue) > 6).mean():.3%} by more than 6", flush=True)
    if fade: score(g, "drawn plain", False)
    score(g, "before", fade); refit(was, g, at(a.tiles, a.looks, 0., 77), fade, a.rounds, a.parts, a.threads); score(g, "after ", fade); g["b"].tofile(a.out); print(f"-> {a.out}: {len(g['b']):,} splats")

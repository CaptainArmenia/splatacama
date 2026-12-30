"""near_keep.py <scene> <in.splat> <out.splat> --total 1990000 [--most 3200000] [--rounds 0] [--views 96] [--look 512] [--again .22] [--pits 17] [--check 256] [--land v6] [--even .005] [--to 48] [--merge 10] [--pic out.jpg] [--always e,n,r[,below what height];...]
Brings a joined scene down to --total splats by what visitors would notice.
  --most    --total is too few for a plain full of small tufts and stones, and nobody sees it before the scene is finished. So: if the places had lost more than 8% in their worst view before the last round, or the last scan is still off by
            more than 25 levels in more than 6% of its pixels, it begins again with as many as its own curve asks for, up to --most. Measured on nine files of five scenes (29 Dec 2026): above those marks the first round
            of colours began 6 to 10 grey levels off the whole scene, below them 2 to 4. The Cactus's plain with 1.99 million: 10.6% lost, 10.3% of the scan, 6.7 levels off; with 3.1 million 3.0%, .7% and 1.9 levels. Not for phones: a million is their limit.
  --look    so many views from everywhere the app lets the camera be (visitor.limits: the site's own `view` in landmarks.json, from eye height over the ground up to straight above, all ways round) are drawn by the processor. In each,
            a splat weighs what the picture would change without it: the pixels it fills times how different what lies behind it looks (32 grey levels = 1), plus a tenth of its pixels, all as m2 at its own distance, so that near and
            far views count alike. In the shade fewer levels make as much: 15 where the picture is at 40 (dim(), since 30 Dec 2026). Until then stones in shaded walls went first, for they are all within 20 levels of each other, and the dark behind them showed as blotches; the check, in levels as well,
            didn't see it. It has a line of its own for that now: `dark places counted by contrast`. Its weight is the fourth-power mean over the views: what shows fully in three of them counts nearly as much as what shows in a hundred.
  places    of 2 m, farther out 7% of the distance: each gives up the same share of its own weight. What shows from no particular place (from above and four sides, within --to metres) counts a little too.
  --views   of the looks, so many are drawn again after each round: those that between them show every place at its best, twice if they can. A place that has lost more than the others there, in its worst view, is spared from then on.
  unseen    outside the visitors' circle (and --merge metres more), what lies behind something in every look (the foot of a rock just behind the plain's edge: hidden in 512 looks, a hole in the 513th) is thinned first, to one splat in
            four or so, grown to cover for the rest, and then left alone. "Hidden" is less than a quarter of it in a single look: soft edges let a little through, and a splat that showed by a trace weighed next to nothing and went.
  --merge   metres outside the visitors' circle from where on a splat that goes becomes part of the nearest one like it that stays (splat_merge.py), if it showed: no gap opens. (Everything merged, near ground too: blurred by a tenth.)
  --again   the rounds take away so much more than they must, and what turns out to be missing gets that room back in seven helpings, for two or three splats that lie over each other could each be spared, but not all of them:
            three times whole and thinned are drawn from 192 visitors' places of their own, and the splats that had covered what differs return, the topmost first;
  --pits    and four times the near ground is scanned, as far as a visitor's camera comes: from straight above and from sixteen sides, without perspective, in tiles of 5 mm a pixel (tiles()). No sample of visitors' places comes close to
            every square metre: the trails round El Meteorito were full of dark pits, 2 to 5 cm wide, where the checks from 256 places said 0.02%. With the scans, at the same number of splats: 0.10% of the near ground differs by more
            than 12 grey levels instead of 2.6%, and from the 256 places 0.02% instead of 0.24%. Two scans were not enough (1.7%). near/far/pits.py measures it from sides of its own.
            Beyond the circle visitors stand in the scan gets coarser: 8 mm a pixel from 8 m on, 13 mm from 16 m on (RINGS_), still finer than a screen shows them from there.
            --pits-at: other places as well. El Meteorito's ravine begins 14 m from the middle and ends at 60: beyond the scan its shaded walls lost half their splats, and the painted ground showed through in streaks (v11, never published).
  --refit   and at last those that stay take over what the others drew: colour, opacity and size are fitted until the thinned scene looks like the whole one (near_refit.py). At Pirca del Chango Amaro, where 5 million had to become 2: 0.7% of a
            visitor's picture off by more than 12 levels instead of 9.6%. The whole one is drawn fine and averaged, as a camera sees it, and the thinned one as the app does, faded: landmarks.json without `plainBlur` (--plain: with it).
  --headset so much of all these looks is taken at eye level, from anywhere in the circle, looking all round and level, as someone with a headset does; on the page the camera always looks inward. Tried with .3 on 28 Dec 2026 for the file that
            phones and headsets share, and not used: at Pirca del Rubio Mugre 1.5% of the page's pictures were off by more than 25 levels instead of 1.3%, a headset's 2.4% instead of 2.3%; at Pirca 1 of Caleta Ardiles .42% instead of .35%, and
            1.2% instead of 1.4%. A million splats is what limits it, not where it looks from.
  --check   so many views that had no part in the choice: whole and thinned are drawn from there, and compared in blocks of 8 pixels. READ THIS LINE. --pic: the worst places, whole on the left, thinned on the right.
Until the morning of 2026-12-27 the weights were summed over the 96 views of a round. The low reefs off El Meteorito show only from 14 m up and higher, in three views of a hundred: in a round without one of those they weighed nothing, and
all of them went at once. The report, made from the same views, said that nothing was missing. Before that: by pixels alone (a rock 80 m off kept its large plain discs and lost the small ones that draw its cracks); by rings of distance
(rocks at 80 to 110 m lost 15% and a ravine's walls nothing); by size and distance from the middle, near_graft.py --total (the ground beyond 31 m went down to a sixth). --always: these stay whatever they carry."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numba, numpy as np, visitor
from splat_merge import absorb
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "src", "out")]; ap.add_argument("--total", type=int, required=True); ap.add_argument("--views", type=int, default=96); ap.add_argument("--rounds", type=int, default=0, help="0: as many as there is to take away, 4 to 8 (one for every 6%%)"); ap.add_argument("--always", default=""); ap.add_argument("--far", type=float, default=70, help="the scenery beyond this many metres stays whole: few splats, seen from everywhere")
ap.add_argument("--even", type=float, default=.05, help="what an area that shows from no particular place counts, against the same area in a visitor's picture"); ap.add_argument("--to", type=float, default=48); ap.add_argument("--px", type=float, default=.015); ap.add_argument("--land", help="the painted ground's version: where a visitor stands beyond the splats"); ap.add_argument("--threads", type=int, default=15); ap.add_argument("--look", type=int, default=512); ap.add_argument("--check", type=int, default=256)
ap.add_argument("--merge", type=float, default=10, help="metres beyond the visitor's circle from where on a splat that goes is taken over by its nearest neighbour (splat_merge.py); 0: nowhere"); ap.add_argument("--near-first", type=float, default=.3, help="0: every place loses the same share of what it shows; more: what fills more of the visitors' pictures loses less"); ap.add_argument("--pic")
ap.add_argument("--pits", type=float, default=-1, help="how far out the near ground is scanned for pits (from above and sixteen sides, 5 mm a pixel); -1: as far as a visitor's camera comes, 0: not at all"); ap.add_argument("--pits-at", default="", help="e,n,r;...: other places to scan as well: a ravine that visitors look into from its edge"); ap.add_argument("--plain", action="store_true", help="the app draws it plain (landmarks.json: plainBlur): an older model's own splats"); ap.add_argument("--refit", type=int, default=5, help="rounds of near_refit.py afterwards: colour, opacity and size of what stays make up for what went (0: none)"); ap.add_argument("--headset", type=float, default=0, help="share of all the looks that are a headset's: at eye level, looking all round (tried: no gain)")
ap.add_argument("--again", type=float, default=.22, help="share of --total that is kept for what turns out to be missing (0: none)"); ap.add_argument("--most", type=int, default=0, help="if --total turns out to be too few, it begins again with as many as it needs, up to this (0: never)")


@numba.njit(cache=True)
def carried(enu, cov6, opacity, Rc, tc, fl, cx, cy, W, H, out, fade=False):          # adds, for each splat, what it puts into one view (in pixels), what lies before it taken into account
    n = enu.shape[0]; sel = np.empty(n, np.int32); dep = np.empty(n, np.float32); m = 0
    for i in range(n):
        pz = Rc[2, 0] * enu[i, 0] + Rc[2, 1] * enu[i, 1] + Rc[2, 2] * enu[i, 2] + tc[2]
        if pz < .2: continue
        px = Rc[0, 0] * enu[i, 0] + Rc[0, 1] * enu[i, 1] + Rc[0, 2] * enu[i, 2] + tc[0]; py = Rc[1, 0] * enu[i, 0] + Rc[1, 1] * enu[i, 1] + Rc[1, 2] * enu[i, 2] + tc[1]; u = fl * px / pz + cx; v = fl * py / pz + cy
        if u < -40 or u > W + 40 or v < -40 or v > H + 40: continue
        sel[m] = i; dep[m] = pz; m += 1
    order = np.argsort(dep[:m]); T = np.ones((H, W), np.float32)
    for k in range(m):
        i = sel[order[k]]; x, y, z = enu[i, 0], enu[i, 1], enu[i, 2]; pz = Rc[2, 0] * x + Rc[2, 1] * y + Rc[2, 2] * z + tc[2]; px = Rc[0, 0] * x + Rc[0, 1] * y + Rc[0, 2] * z + tc[0]; py = Rc[1, 0] * x + Rc[1, 1] * y + Rc[1, 2] * z + tc[1]; u = fl * px / pz + cx; v = fl * py / pz + cy
        j00 = fl / pz; j02 = -fl * px / (pz * pz); j12 = -fl * py / (pz * pz); m0 = j00 * Rc[0, 0] + j02 * Rc[2, 0]; m1 = j00 * Rc[0, 1] + j02 * Rc[2, 1]; m2 = j00 * Rc[0, 2] + j02 * Rc[2, 2]; n0 = j00 * Rc[1, 0] + j12 * Rc[2, 0]; n1 = j00 * Rc[1, 1] + j12 * Rc[2, 1]; n2 = j00 * Rc[1, 2] + j12 * Rc[2, 2]
        a, b, c, d, e, f = cov6[i, 0], cov6[i, 1], cov6[i, 2], cov6[i, 3], cov6[i, 4], cov6[i, 5]; t0 = a * m0 + b * m1 + c * m2; t1 = b * m0 + d * m1 + e * m2; t2 = c * m0 + e * m1 + f * m2; sxx = m0 * t0 + m1 * t1 + m2 * t2 + .3; sxy = n0 * t0 + n1 * t1 + n2 * t2
        t0 = a * n0 + b * n1 + c * n2; t1 = b * n0 + d * n1 + e * n2; t2 = c * n0 + e * n1 + f * n2; syy = n0 * t0 + n1 * t1 + n2 * t2 + .3; det = sxx * syy - sxy * sxy
        if det <= 1e-9: continue
        r = min(int(np.ceil(3 * np.sqrt(max(sxx, syy)))), 120); iu, iv = int(u), int(v); ca, cb, cc = syy / det, -sxy / det, sxx / det; s = 0.; op = opacity[i] * (np.sqrt(max((sxx - .3) * (syy - .3) - sxy * sxy, 0.) / det) if fade else 1.)
        for yy in range(max(0, iv - r), min(H, iv + r + 1)):
            dy = yy + .5 - v
            for xx in range(max(0, iu - r), min(W, iu + r + 1)):
                t = T[yy, xx]
                if t < .004: continue
                dx = xx + .5 - u; p = -.5 * (ca * dx * dx + cc * dy * dy) - cb * dx * dy
                if p < -4.5: continue
                al = min(op * np.exp(p), .99); s += al * t; T[yy, xx] = t * (1 - al)
        out[i] += s
    return T.mean()


@numba.njit(cache=True)
def dim(y):          # how much more a grey level counts where the picture is this bright: as many as it takes to see it. 1 from 141 levels on, 1.4 at 90, 2.2 at 40, 3.4 at 8. (Until 30 Dec 2026 a level was a level: in El aguilucho's shaded walls all stones are within 20 of each other, so they went first, and the dark behind them showed)
    return 32. / min(8. + .17 * y, 32.)


@numba.njit(cache=True)
def changes(enu, cov6, opacity, rgb, Rc, tc, fl, cx, cy, W, H, back, out, err, fade=False):          # carried(), and by how much the picture would change without each splat: pixels times grey levels, against what lies behind it. back: the colour behind them all
    n = enu.shape[0]; own = np.zeros(n, np.float32); carried(enu, cov6, opacity, Rc, tc, fl, cx, cy, W, H, own, fade); m = 0; sel = np.empty(n, np.int32); dep = np.empty(n, np.float32)
    for i in range(n):
        out[i] += own[i]
        if own[i] > .002: sel[m] = i; dep[m] = Rc[2, 0] * enu[i, 0] + Rc[2, 1] * enu[i, 1] + Rc[2, 2] * enu[i, 2] + tc[2]; m += 1
    order = np.argsort(-dep[:m]); L, B = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32); C = np.empty((H, W, 3), np.float32); C[:] = back; box = np.empty((m, 4), np.int32); q = np.empty((m, 6), np.float32)
    for k in range(m):
        i = sel[order[k]]; x, y, z = enu[i, 0], enu[i, 1], enu[i, 2]; pz = Rc[2, 0] * x + Rc[2, 1] * y + Rc[2, 2] * z + tc[2]; px = Rc[0, 0] * x + Rc[0, 1] * y + Rc[0, 2] * z + tc[0]; py = Rc[1, 0] * x + Rc[1, 1] * y + Rc[1, 2] * z + tc[1]; u = fl * px / pz + cx; v = fl * py / pz + cy
        j00 = fl / pz; j02 = -fl * px / (pz * pz); j12 = -fl * py / (pz * pz); m0 = j00 * Rc[0, 0] + j02 * Rc[2, 0]; m1 = j00 * Rc[0, 1] + j02 * Rc[2, 1]; m2 = j00 * Rc[0, 2] + j02 * Rc[2, 2]; n0 = j00 * Rc[1, 0] + j12 * Rc[2, 0]; n1 = j00 * Rc[1, 1] + j12 * Rc[2, 1]; n2 = j00 * Rc[1, 2] + j12 * Rc[2, 2]
        a, b, c, d, e, f = cov6[i, 0], cov6[i, 1], cov6[i, 2], cov6[i, 3], cov6[i, 4], cov6[i, 5]; t0 = a * m0 + b * m1 + c * m2; t1 = b * m0 + d * m1 + e * m2; t2 = c * m0 + e * m1 + f * m2; sxx = m0 * t0 + m1 * t1 + m2 * t2 + .3; sxy = n0 * t0 + n1 * t1 + n2 * t2
        t0 = a * n0 + b * n1 + c * n2; t1 = b * n0 + d * n1 + e * n2; t2 = c * n0 + e * n1 + f * n2; syy = n0 * t0 + n1 * t1 + n2 * t2 + .3; det = max(sxx * syy - sxy * sxy, 1e-9); r = min(int(np.ceil(3 * np.sqrt(max(sxx, syy)))), 120); iu, iv = int(u), int(v)
        box[k, 0], box[k, 1], box[k, 2], box[k, 3] = max(0, iv - r), min(H, iv + r + 1), max(0, iu - r), min(W, iu + r + 1); q[k, 0], q[k, 1], q[k, 2], q[k, 3], q[k, 4] = u, v, syy / det, -sxy / det, sxx / det; q[k, 5] = opacity[i] * (np.sqrt(max((sxx - .3) * (syy - .3) - sxy * sxy, 0.) / det) if fade else 1.)
        for yy in range(box[k, 0], box[k, 1]):
            dy = yy + .5 - v
            for xx in range(box[k, 2], box[k, 3]):
                dx = xx + .5 - u; p = -.5 * (q[k, 2] * dx * dx + q[k, 4] * dy * dy) - q[k, 3] * dx * dy
                if p > -4.5: L[yy, xx] += np.log(1 - min(q[k, 5] * np.exp(p), .99))
    for k in range(m):          # from the back: what is behind each, and how much of it what stands before lets through
        i = sel[order[k]]; u, v = q[k, 0], q[k, 1]; s = 0.; r0, r1, r2 = rgb[i, 0], rgb[i, 1], rgb[i, 2]
        for yy in range(box[k, 0], box[k, 1]):
            dy = yy + .5 - v
            for xx in range(box[k, 2], box[k, 3]):
                dx = xx + .5 - u; p = -.5 * (q[k, 2] * dx * dx + q[k, 4] * dy * dy) - q[k, 3] * dx * dy
                if p < -4.5: continue
                al = min(q[k, 5] * np.exp(p), .99); B[yy, xx] += np.log(1 - al); c0, c1, c2 = C[yy, xx, 0], C[yy, xx, 1], C[yy, xx, 2]; s += al * np.exp(min(L[yy, xx] - B[yy, xx], 0.)) * (.3 * abs(r0 - c0) + .59 * abs(r1 - c1) + .11 * abs(r2 - c2)) * dim(.15 * (r0 + c0) + .295 * (r1 + c1) + .055 * (r2 + c2)); C[yy, xx, 0], C[yy, xx, 1], C[yy, xx, 2] = c0 + al * (r0 - c0), c1 + al * (r1 - c1), c2 + al * (r2 - c2)
        err[i] += s


@numba.njit(parallel=True, cache=True)
def many2(enu, cov6, opacity, rgb, Rcs, tcs, fl, cx, cy, W, H, back, outs, errs, fade=False):
    for q in numba.prange(outs.shape[0]):
        for j in range(q, Rcs.shape[0], outs.shape[0]): changes(enu, cov6, opacity, rgb, Rcs[j], tcs[j], fl, cx, cy, W, H, back, outs[q], errs[q], fade)


@numba.njit(parallel=True, cache=True)
def many(enu, cov6, opacity, Rcs, tcs, fl, cx, cy, W, H, outs, fade=False):
    for q in numba.prange(outs.shape[0]):
        for j in range(q, Rcs.shape[0], outs.shape[0]): carried(enu, cov6, opacity, Rcs[j], tcs[j], fl, cx, cy, W, H, outs[q], fade)


@numba.njit(parallel=True, cache=True)
def each(enu, cov6, opacity, rgb, Rcs, tcs, fl, cx, cy, W, H, back, outs, errs, fade=False):          # changes(), a row for each view
    for q in numba.prange(Rcs.shape[0]): outs[q] = 0; errs[q] = 0; changes(enu, cov6, opacity, rgb, Rcs[q], tcs[q], fl, cx, cy, W, H, back, outs[q], errs[q], fade)


@numba.njit(parallel=True, cache=True)
def gather(outs, errs, enu, eyes, fl, cell, m, s4, px):          # those views' share in the fourth-power sums (m2 at the splat's own distance), and the pixels each place fills in each view
    for i in numba.prange(outs.shape[1]):
        for q in range(m):
            if outs[q, i] > 0: d2 = (enu[i, 0] - eyes[q, 0]) ** 2 + (enu[i, 1] - eyes[q, 1]) ** 2 + (enu[i, 2] - eyes[q, 2]) ** 2; w = (.1 * outs[q, i] + errs[q, i] / 32) * d2 / fl ** 2; s4[i] += w ** 4
    for q in numba.prange(m):
        for i in range(outs.shape[1]): px[q, cell[i]] += outs[q, i]


@numba.njit(cache=True)
def picture(enu, cov6, opacity, rgb, Rc, tc, fl, cx, cy, W, H, back, I, D, fade=False):          # the view itself, and how far off what shows is
    n = enu.shape[0]; sel = np.empty(n, np.int32); dep = np.empty(n, np.float32); m = 0
    for i in range(n):
        pz = Rc[2, 0] * enu[i, 0] + Rc[2, 1] * enu[i, 1] + Rc[2, 2] * enu[i, 2] + tc[2]
        if pz < .2: continue
        px = Rc[0, 0] * enu[i, 0] + Rc[0, 1] * enu[i, 1] + Rc[0, 2] * enu[i, 2] + tc[0]; py = Rc[1, 0] * enu[i, 0] + Rc[1, 1] * enu[i, 1] + Rc[1, 2] * enu[i, 2] + tc[1]; u = fl * px / pz + cx; v = fl * py / pz + cy
        if u < -40 or u > W + 40 or v < -40 or v > H + 40: continue
        sel[m] = i; dep[m] = pz; m += 1
    order = np.argsort(dep[:m]); T = np.ones((H, W), np.float32); I[:] = 0; D[:] = 0
    for k in range(m):
        i = sel[order[k]]; x, y, z = enu[i, 0], enu[i, 1], enu[i, 2]; pz = Rc[2, 0] * x + Rc[2, 1] * y + Rc[2, 2] * z + tc[2]; px = Rc[0, 0] * x + Rc[0, 1] * y + Rc[0, 2] * z + tc[0]; py = Rc[1, 0] * x + Rc[1, 1] * y + Rc[1, 2] * z + tc[1]; u = fl * px / pz + cx; v = fl * py / pz + cy
        j00 = fl / pz; j02 = -fl * px / (pz * pz); j12 = -fl * py / (pz * pz); m0 = j00 * Rc[0, 0] + j02 * Rc[2, 0]; m1 = j00 * Rc[0, 1] + j02 * Rc[2, 1]; m2 = j00 * Rc[0, 2] + j02 * Rc[2, 2]; n0 = j00 * Rc[1, 0] + j12 * Rc[2, 0]; n1 = j00 * Rc[1, 1] + j12 * Rc[2, 1]; n2 = j00 * Rc[1, 2] + j12 * Rc[2, 2]
        a, b, c, d, e, f = cov6[i, 0], cov6[i, 1], cov6[i, 2], cov6[i, 3], cov6[i, 4], cov6[i, 5]; t0 = a * m0 + b * m1 + c * m2; t1 = b * m0 + d * m1 + e * m2; t2 = c * m0 + e * m1 + f * m2; sxx = m0 * t0 + m1 * t1 + m2 * t2 + .3; sxy = n0 * t0 + n1 * t1 + n2 * t2
        t0 = a * n0 + b * n1 + c * n2; t1 = b * n0 + d * n1 + e * n2; t2 = c * n0 + e * n1 + f * n2; syy = n0 * t0 + n1 * t1 + n2 * t2 + .3; det = sxx * syy - sxy * sxy
        if det <= 1e-9: continue
        r = min(int(np.ceil(3 * np.sqrt(max(sxx, syy)))), 120); iu, iv = int(u), int(v); ca, cb, cc = syy / det, -sxy / det, sxx / det; op = opacity[i] * (np.sqrt(max((sxx - .3) * (syy - .3) - sxy * sxy, 0.) / det) if fade else 1.)
        for yy in range(max(0, iv - r), min(H, iv + r + 1)):
            dy = yy + .5 - v
            for xx in range(max(0, iu - r), min(W, iu + r + 1)):
                t = T[yy, xx]
                if t < .004: continue
                dx = xx + .5 - u; p = -.5 * (ca * dx * dx + cc * dy * dy) - cb * dx * dy
                if p < -4.5: continue
                al = min(op * np.exp(p), .99); w = al * t; I[yy, xx, 0] += w * rgb[i, 0]; I[yy, xx, 1] += w * rgb[i, 1]; I[yy, xx, 2] += w * rgb[i, 2]; T[yy, xx] = t * (1 - al)
                if t > .5 and T[yy, xx] <= .5: D[yy, xx] = pz
    for yy in range(H):
        for xx in range(W):
            for c_ in range(3): I[yy, xx, c_] += T[yy, xx] * back[c_]


@numba.njit(cache=True)
def owing(enu, cov6, opacity, lost, Rc, tc, fl, cx, cy, W, H, A, B, out, fade=False):          # for each splat that went (lost): how much of the difference between the whole picture A and the thinned one B it had covered; pixels times grey levels / 32, only what differs over 5 x 5 pixels by more than 5 levels: a gap, not grain
    D = np.zeros((H, W), np.float32); S = np.zeros((H + 1, W + 1, 4), np.float64)
    for y in range(H):
        for c in range(3):
            q = 0.
            for x in range(W): q += A[y, x, c] - B[y, x, c]; S[y + 1, x + 1, c] = S[y, x + 1, c] + q
        q = 0.
        for x in range(W): q += .3 * A[y, x, 0] + .59 * A[y, x, 1] + .11 * A[y, x, 2]; S[y + 1, x + 1, 3] = S[y, x + 1, 3] + q          # (and how bright it is there)
    for y in range(H):
        y0, y1 = max(y - 2, 0), min(y + 3, H)
        for x in range(W): x0, x1 = max(x - 2, 0), min(x + 3, W); n_ = (y1 - y0) * (x1 - x0); D[y, x] = max((abs(S[y1, x1, 0] - S[y0, x1, 0] - S[y1, x0, 0] + S[y0, x0, 0]) + abs(S[y1, x1, 1] - S[y0, x1, 1] - S[y1, x0, 1] + S[y0, x0, 1]) + abs(S[y1, x1, 2] - S[y0, x1, 2] - S[y1, x0, 2] + S[y0, x0, 2])) / 3 / n_ * dim((S[y1, x1, 3] - S[y0, x1, 3] - S[y1, x0, 3] + S[y0, x0, 3]) / n_) - 5, 0) / 32
    n = enu.shape[0]; sel = np.empty(n, np.int32); dep = np.empty(n, np.float32); m = 0
    for i in range(n):
        pz = Rc[2, 0] * enu[i, 0] + Rc[2, 1] * enu[i, 1] + Rc[2, 2] * enu[i, 2] + tc[2]
        if pz < .2: continue
        px = Rc[0, 0] * enu[i, 0] + Rc[0, 1] * enu[i, 1] + Rc[0, 2] * enu[i, 2] + tc[0]; py = Rc[1, 0] * enu[i, 0] + Rc[1, 1] * enu[i, 1] + Rc[1, 2] * enu[i, 2] + tc[1]; u = fl * px / pz + cx; v = fl * py / pz + cy
        if u < -40 or u > W + 40 or v < -40 or v > H + 40: continue
        sel[m] = i; dep[m] = pz; m += 1
    order = np.argsort(dep[:m]); T = np.ones((H, W), np.float32)
    for k in range(m):
        i = sel[order[k]]; x, y, z = enu[i, 0], enu[i, 1], enu[i, 2]; pz = Rc[2, 0] * x + Rc[2, 1] * y + Rc[2, 2] * z + tc[2]; px = Rc[0, 0] * x + Rc[0, 1] * y + Rc[0, 2] * z + tc[0]; py = Rc[1, 0] * x + Rc[1, 1] * y + Rc[1, 2] * z + tc[1]; u = fl * px / pz + cx; v = fl * py / pz + cy
        j00 = fl / pz; j02 = -fl * px / (pz * pz); j12 = -fl * py / (pz * pz); m0 = j00 * Rc[0, 0] + j02 * Rc[2, 0]; m1 = j00 * Rc[0, 1] + j02 * Rc[2, 1]; m2 = j00 * Rc[0, 2] + j02 * Rc[2, 2]; n0 = j00 * Rc[1, 0] + j12 * Rc[2, 0]; n1 = j00 * Rc[1, 1] + j12 * Rc[2, 1]; n2 = j00 * Rc[1, 2] + j12 * Rc[2, 2]
        a, b, c, d, e, f = cov6[i, 0], cov6[i, 1], cov6[i, 2], cov6[i, 3], cov6[i, 4], cov6[i, 5]; t0 = a * m0 + b * m1 + c * m2; t1 = b * m0 + d * m1 + e * m2; t2 = c * m0 + e * m1 + f * m2; sxx = m0 * t0 + m1 * t1 + m2 * t2 + .3; sxy = n0 * t0 + n1 * t1 + n2 * t2
        t0 = a * n0 + b * n1 + c * n2; t1 = b * n0 + d * n1 + e * n2; t2 = c * n0 + e * n1 + f * n2; syy = n0 * t0 + n1 * t1 + n2 * t2 + .3; det = sxx * syy - sxy * sxy
        if det <= 1e-9: continue
        r = min(int(np.ceil(3 * np.sqrt(max(sxx, syy)))), 120); iu, iv = int(u), int(v); ca, cb, cc = syy / det, -sxy / det, sxx / det; s = 0.; op = opacity[i] * (np.sqrt(max((sxx - .3) * (syy - .3) - sxy * sxy, 0.) / det) if fade else 1.); went = lost[i]
        for yy in range(max(0, iv - r), min(H, iv + r + 1)):
            dy = yy + .5 - v
            for xx in range(max(0, iu - r), min(W, iu + r + 1)):
                tt = T[yy, xx]
                if tt < .004: continue
                dx = xx + .5 - u; p = -.5 * (ca * dx * dx + cc * dy * dy) - cb * dx * dy
                if p < -4.5: continue
                al = min(op * np.exp(p), .99); T[yy, xx] = tt * (1 - al)
                if went: s += al * tt * D[yy, xx]
        out[i] = s


@numba.njit(parallel=True, cache=True)
def owings(enu, cov6, opacity, lost, Rcs, tcs, fl, cx, cy, W, H, A, B, outs, eyes, s4, fade=False):          # owing() for a few views at once, added up as fourth powers of m2 at the splat's own distance
    for q in numba.prange(Rcs.shape[0]): outs[q] = 0; owing(enu, cov6, opacity, lost, Rcs[q], tcs[q], fl, cx, cy, W, H, A[q], B[q], outs[q], fade)
    for i in numba.prange(outs.shape[1]):
        for q in range(Rcs.shape[0]):
            if outs[q, i] > 0: s4[i] += (outs[q, i] * ((enu[i, 0] - eyes[q, 0]) ** 2 + (enu[i, 1] - eyes[q, 1]) ** 2 + (enu[i, 2] - eyes[q, 2]) ** 2) / fl ** 2) ** 4


@numba.njit(parallel=True, cache=True)
def pictures(enu, cov6, opacity, rgb, Rcs, tcs, fl, cx, cy, W, H, back, I, D, fade=False):
    for q in numba.prange(Rcs.shape[0]): picture(enu, cov6, opacity, rgb, Rcs[q], tcs[q], fl, cx, cy, W, H, back, I[q], D[q], fade)


FADE = True          # how the app draws it (near_refit.py says why); --plain: with landmarks.json's plainBlur, for an older model. Only the refit and the check draw like that: chosen by plain pictures and refitted for faded ones, 0.74% of a visitor's picture was off by more than 12 levels at Pirca del Chango Amaro; chosen by faded ones too, 1.47%


def everywhere(g, idx, to, px, threads):
    """The same from no particular place: how many cm2 of each splat (idx) within `to` metres show, from straight above and from four sides 40 degrees up, middle of the five."""
    n = int(2 * to / px); D = [(0, 90)] + [(q, 40) for q in (20, 110, 200, 290)]; Rs, ts = [], []
    for az, el in D: az, el = np.radians(az), np.radians(el); f = -np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)]); r = np.cross(f, [0, 0, 1.]) if el < 1.5 else np.array([1., 0, 0]); r /= np.linalg.norm(r); R = np.ascontiguousarray(np.stack([r, -np.cross(r, f), f])); Rs.append(R); ts.append(R @ f * 3000)
    outs = np.zeros((len(D), len(idx)), np.float32); numba.set_num_threads(min(threads, len(D))); many(g["enu"][idx], g["cov6"][idx], g["opacity"][idx], np.ascontiguousarray(Rs), np.ascontiguousarray(ts), 3000 / px, n / 2, n / 2, n, n, outs); numba.set_num_threads(threads); return outs.mean(0) * (px * 100) ** 2


def within(p, reach, more, extra=0.):          # near the middle, or in one of the other places that are scanned
    o = np.hypot(p[:, 0], p[:, 1]) < reach + extra
    for e, n, r in more: o |= np.hypot(p[:, 0] - e, p[:, 1] - n) < r + extra
    return o


RINGS_ = ((-1e9, 8, .005), (8, 16, .008), (16, 1e9, .013))          # how fine the near ground is scanned, by metres beyond the circle visitors stand in: a screen's pixel is 6 mm wide at 8 m and 13 mm at 16 m. (Until 29 Dec 2026 all of it at 5 mm: Ña María's second pirca, 3,000 m2 that begin where the visitors' circle ends, took six times as many tiles as the circle itself, and the thinning half an hour)


def tiles(g, reach, turn=0, px=.005, N=1200, more=(), ring=None):
    """The near ground as a scanner sees it: from straight above and from sixteen sides, eight 50 and eight 20 degrees up, without perspective (3 km off), in tiles of N x N pixels of px metres. (R, t) of each tile that shows something."""
    e = g["enu"][(g["opacity"] > .5) & within(g["enu"], reach, more)]; s = N * px; V = []
    if ring: d = np.hypot(e[:, 0], e[:, 1]) - reach; e = e[(d >= ring[0]) & (d < ring[1])]
    if len(e) < 100: return V
    for az, el in [(turn, 90)] + [(q + turn, 50) for q in range(0, 360, 45)] + [(q + turn + 22.5, 20) for q in range(0, 360, 45)]:
        az, el = np.radians(az), np.radians(el); f = -np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)]); r = np.cross(f, [0, 0, 1.]) if el < 1.5 else np.array([1., 0, 0]); r /= np.linalg.norm(r); R = np.ascontiguousarray(np.stack([r, -np.cross(r, f), f])); q = np.floor(e @ R[:2].T / s + turn / 90).astype(int)          # (turn: other sides and other edges)
        q0 = q.min(0); w = int(np.ptp(q[:, 1])) + 1; u, c = np.unique((q[:, 0] - q0[0]) * w + q[:, 1] - q0[1], return_counts=True); u = np.stack([u // w + q0[0], u % w + q0[1]], 1)          # (the same as unique(q, axis=0), thirty times as fast)
        V += [(R, np.array([-(x + .5 - turn / 90) * s, -(y + .5 - turn / 90) * s, 3000.])) for (x, y), k in zip(u, c) if k > 100]
    return V


HEAD = 0.          # the share of the views that are a headset's (--headset)


def stands(g, n, L, seed=5, land=None):
    """n views from where the app lets a visitor's camera be (L: visitor.limits, metres), spread evenly over near and far, low and high: the app's own rule, so a camera that is zoomed out
    low down is pulled in to the edge of its circle, as there."""
    import warnings; from scipy.stats import qmc; warnings.filterwarnings("ignore", message="The balance properties")
    firm = g["opacity"] > .5; e = g["enu"][firm]; cell = 1.; H = L["around"] + 4; k = int(2 * H / cell); q = np.floor((e[:, :2] + H) / cell).astype(int); ok = ((q >= 0) & (q < k)).all(1); q = q[ok, 0] * k + q[ok, 1]; z = e[ok, 2]; o = np.lexsort((z, q)); q, z = q[o], z[o]; s = np.flatnonzero(np.r_[True, q[1:] != q[:-1]]); c = np.diff(np.r_[s, len(q)]); G = np.full(k * k, np.nan); G[q[s]] = z[s + (c * .6).astype(int)]; G[q[s][c < 20]] = np.nan; top = np.nanmedian(G)
    if land is not None: x = (np.arange(k) + .5) * cell - H; X, Y = [v.ravel() for v in np.meshgrid(x, x, indexing="ij")]; Z = land(X, Y); G = np.fmax(G, Z)          # (where there are no splats a visitor stands on the painted ground)
    at = lambda p: G[int(np.clip((p[0] + H) / cell, 0, k - 1)) * k + int(np.clip((p[1] + H) / cell, 0, k - 1))]; U = qmc.Sobol(6, seed=seed).random(n); V = []
    for i, (a, b, c_, d, f, u) in enumerate(U):
        if HEAD and int((i + 1) * HEAD) > int(i * HEAD):          # someone with a headset: on their feet, anywhere in the circle, looking all round
            r = .95 * L["around"] * np.sqrt(a); eye = np.array([r * np.cos(2 * np.pi * b), r * np.sin(2 * np.pi * b), 0.]); h = at(eye); eye[2] = (h if np.isfinite(h) else top) + 1.65; el = np.radians(-14 + 22 * f); V.append((eye, eye + 12 * np.array([np.sin(2 * np.pi * d) * np.cos(el), np.cos(2 * np.pi * d) * np.cos(el), np.sin(el)]))); continue
        r = L["target"] * np.sqrt(a); t = np.array([r * np.cos(2 * np.pi * b), r * np.sin(2 * np.pi * b), u * L["target_up"]]); lo, hi = max(L["near"], 1.5), L["away"]; dist = lo * (hi / lo) ** (2 * c_) if c_ < .5 else lo + (hi - lo) * (2 * c_ - 1)          # (half of them evenly over the metres: people zoom out as far as it goes)
        el = np.radians(2 + 83 * f ** 1.7); eye = t + dist * np.array([np.cos(el) * np.cos(2 * np.pi * d), np.cos(el) * np.sin(2 * np.pi * d), np.sin(el)]); far = np.hypot(eye[0], eye[1]); eye[:2] *= min(1, L["around"] / max(far, 1e-6)); h = at(eye); eye[2] = max(eye[2], (h if np.isfinite(h) else top) + 1.5); V.append((eye, t))
    return V


def cover(M, n, need=2):          # n of the views (rows; what each place fills in them) that between them show every place at its best, `need` times if they can
    best = M.max(0); ok = best >= 3; A = np.minimum(M[:, ok] / (.7 * best[ok]), 1); imp = np.sqrt(M[:, ok].mean(0)) + 1e-3; have = np.zeros(ok.sum(), np.float32); left = np.ones(len(M), bool); out = []
    for _ in range(min(n, len(M))): gain = np.where(left, (np.minimum(need, have + A) - have) @ imp, -1); v = int(gain.argmax()); out.append(v); left[v] = False; have = np.minimum(need, have + A[v])
    return np.sort(out), (have >= .99).mean() if ok.any() else 1.


def compare(g, was, V, back, threads, pic=None, cell=8):          # whole (was: the same fields; drawn fine and averaged, as a camera sees it) and thinned (as the app draws it) from views that had no part in the choice, in blocks of cell x cell pixels: the grey levels between the blocks' own colours; the worst places. V: (R, t, f, cx, cy, metres to what is looked at)
    import near_refit; W, H = int(V[0][3] * 2), int(V[0][4] * 2); K = []; T = threads; bl = lambda i: i[:H // cell * cell, :W // cell * cell].reshape(H // cell, cell, W // cell, cell, -1).mean((1, 3)); all_, keep, dim_ = [], [], []; A_, B_ = near_refit.FIELD(was, slice(None)), near_refit.FIELD(g, slice(None)); full = lambda o: o[..., :3] + o[..., 3:] / 255. * back
    for a in range(0, len(V), T):
        v = V[a:a + T]; R, t = np.ascontiguousarray([q[0] for q in v]), np.ascontiguousarray([q[1] for q in v]); I, D = np.zeros((len(v), H, W, 3), np.float32), np.zeros((len(v), H, W), np.float32); pictures(*A_, R, t, *v[0][2:5], W, H, back, I, D, FADE); P = [(full(near_refit.aims(A_, v, W, H, FADE, threads)), D), (full(near_refit.aims(B_, v, W, H, FADE, threads, fine=1)), D)]
        for q in range(len(v)):
            d = np.abs(bl(P[0][0][q]) - bl(P[1][0][q])).mean(-1); z = P[0][1][q][cell // 2::cell, cell // 2::cell][:d.shape[0], :d.shape[1]]; all_.append(d[z > 0]); dim_.append((d * 32 / np.minimum(8 + .17 * (bl(P[0][0][q]) @ np.array([.3, .59, .11])), 32))[z > 0]); r, c = np.where((d > 12) & (z > 0)); o = np.argsort(-d[r, c])[:400]; r, c = r[o], c[o]
            if len(r): x = np.stack([((c + .5) * cell - v[q][3]) / v[q][2], ((r + .5) * cell - v[q][4]) / v[q][2], np.ones(len(r))], 1) * z[r, c][:, None]; K += [(float(d[i, j]), a + q, int(i), int(j), *p) for i, j, p in zip(r, c, (x - v[q][1]) @ v[q][0])]
            if pic and len(r): i, j = r[0] * cell + cell // 2, c[0] * cell + cell // 2; y0, x0 = int(np.clip(i - 60, 0, H - 120)), int(np.clip(j - 100, 0, W - 200)); keep.append((float(d[r[0], c[0]]), a + q, np.hstack([P[k][0][q][y0:y0 + 120, x0:x0 + 200] for k in (0, 1)])))
    d = np.concatenate(all_); K.sort(key=lambda k: -k[0]); far = []
    for k in K:
        p = np.array(k[4:]); side = max(3, .07 * np.hypot(p[0], p[1]))
        for f in far:
            if np.linalg.norm(p - f[0]) < side: f[2] += 1; f[3].add(k[1]); break
        else: far.append([p, k[0], 1, {k[1]}])
    far.sort(key=lambda f: -f[1] * np.sqrt(f[2])); print(f"from {len(V)} views that had no part in the choice: blocks of {cell} pixels differ by {d.mean():.1f} grey levels on average, {(d > 12).mean():.2%} by more than 12, {(d > 25).mean():.3%} by more than 25 (a gap)"); e = np.concatenate(dim_); print(f"  dark places counted by contrast: {e.mean():.1f} on average, {(e > 12).mean():.2%} by more than 12, {(e > 25).mean():.3%} by more than 25")
    for p, w, n, vs in far[:8]: print(f"  {'LOOK ' if n >= 6 and w > 25 else ''}{p[0]:.0f},{p[1]:.0f},{p[2]:.0f} ({np.hypot(p[0], p[1]):.0f} m off): up to {w:.0f} levels, {n} blocks in {len(vs)} views")
    if pic and keep: import cv2; keep.sort(key=lambda k: -k[0]); im = [cv2.resize(k[2][..., ::-1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC) for k in keep[:12]]; im += [np.zeros_like(im[0])] * (-len(im) % 3); cv2.imwrite(pic, np.vstack([np.hstack(im[i:i + 3]) for i in range(0, len(im), 3)]).clip(0, 255).astype(np.uint8), [1, 90]); print(f"  {pic}: the worst place of each of the {min(12, len(keep))} worst views, whole and thinned")


if __name__ == "__main__":
    a = ap.parse_args(); FADE = not a.plain; HEAD = a.headset; t0 = time.time(); g = visitor.load(a.scene, a.src); n = len(g["enu"]); W, H = 1200, 700; L = visitor.limits(a.scene); a.threads = min(a.threads, numba.config.NUMBA_NUM_THREADS); numba.set_num_threads(a.threads); always = np.zeros(n, bool); rng = np.random.default_rng(6); half = a.out + ".half"; import hashlib; key = hashlib.md5(open(a.src, "rb").read()).hexdigest() + " " + " ".join(sys.argv[1:]); again = bool(a.refit) and os.path.exists(half) and os.path.exists(a.out) and open(half).read() == key; raised = a.out + ".more"; was_ = open(raised).read().rsplit(" ", 1) if a.most > a.total and os.path.exists(raised) else ("", 0); a.total = int(was_[1]) if was_[0] == key else a.total; note = open(a.out + ".log", "a" if again or was_[0] == key else "w"); say = lambda q: [print(f"[{time.time() - t0:.0f} s] {q}", flush=True, file=f) for f in (None, note)]          # (<out>.log: to see how far it is while it runs)
    if a.pits < 0: a.pits = L["around"]
    AT = [tuple(float(v) for v in q.split(",")) for q in a.pits_at.split(";") if q]
    if n <= a.total: g["b"].tofile(a.out); print(f"{n:,} splats: no more than {a.total:,}, all stay"); sys.exit()
    for q in filter(None, a.always.split(";")): c = [float(v) for v in q.split(",")]; always |= (np.hypot(g["enu"][:, 0] - c[0], g["enu"][:, 1] - c[1]) < c[2]) & (g["enu"][:, 2] < (c[3] if len(c) > 3 else 1e9))
    r = np.hypot(*g["enu"][:, :2].T); always |= r > a.far; land = None; was = None if not (a.check or a.again) else {k: g[k] if again else g[k].copy() for k in ("enu", "cov6", "opacity", "rgb")}
    if a.land: import near_middle; land = near_middle.painted(f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.land}")
    back = np.array([115, 150, 172], np.float32) if again else None

    def rest(h):          # those that stay take over what the others drew: colour, opacity and size; and how far the thinned scene is from the whole one
        import near_refit; near_refit.refit(was, h, near_refit.places(was, L, land, tiles, stands, visitor.camera, a.pits + 3 if a.pits > 0 else 0, 200, 140), FADE, a.refit, threads=min(a.threads, 8), say=lambda q: [print("  refit " + q, flush=True, file=f) for f in (None, note)]); h["b"].tofile(a.out + ".new"); os.replace(a.out + ".new", a.out); check(h)
        if os.path.exists(half): os.remove(half)
        say("done")
    check = lambda h: compare(h, was, [(*visitor.camera(e, t, W, H), np.linalg.norm(np.subtract(e, t))) for e, t in stands(was, a.check, L, seed=901, land=land)], back, a.threads, a.pic) if a.check else None
    def more(T, why): T = int(min(a.most, max(T, 1.15 * a.total))); say(f"{why}: {a.total:,} splats are too few, once more with {T:,}"); open(raised, "w").write(f"{key} {T}"); note.close(); sys.stdout.flush(); os.execv(sys.executable, [sys.executable, *sys.argv])
    if again: say("chosen before: on with the colours"); rest(visitor.load(a.scene, a.out)); sys.exit()
    side = 2 ** np.round(np.log2(np.maximum(2, .07 * r))); q_ = np.floor(g["enu"] / side[:, None]).astype(np.int64) + 2048; cell = np.unique((np.log2(side).astype(np.int64) << 48) | (q_[:, 0] << 32) | (q_[:, 1] << 16) | q_[:, 2], return_inverse=True)[1].ravel(); cells = int(cell.max()) + 1; over = n - a.total + int(a.again * a.total); a.rounds = a.rounds or int(np.clip(np.ceil(np.log(n / a.total) / .06), 4, 8))
    ST = stands(g, a.look, L, seed=60, land=land); CAM = [visitor.camera(e, t, W, H) for e, t in ST]; EYE = np.array([e for e, _ in ST]); back = np.array([115, 150, 172], np.float32); rgbf = g["rgb"].astype(np.float32)          # (back: sea or sky behind them all)
    def looks(which, idx):          # what each splat (idx) carries of these views; the pixels each place fills in each
        s4, M = np.zeros(len(idx)), np.zeros((len(which), cells)); E, C6, OP, RG, ce = g["enu"][idx], g["cov6"][idx], g["opacity"][idx], rgbf[idx], cell[idx]; o, e = (np.empty((a.threads, len(idx)), np.float32) for _ in range(2))
        for k in range(0, len(which), a.threads): w = which[k:k + a.threads]; each(E, C6, OP, RG, np.ascontiguousarray([CAM[v][0] for v in w]), np.ascontiguousarray([CAM[v][1] for v in w]), *CAM[0][2:], W, H, back, o, e); gather(o, e, E, EYE[w], CAM[0][2], ce, len(w), s4, M[k:k + len(w)])
        out = np.zeros(n); out[idx] = (s4 / len(which)) ** .25; return out, M
    seen, M0 = looks(np.arange(a.look), np.arange(n)); still, full = cover(M0, a.views); base = M0[still]; prom = M0.mean(0); blind = M0.max(0) < 1; out_ = r > L["around"] + max(a.merge, 0); none_ = seen == 0; RINGS = (0, 8, 16, 25, 31, 36, 42, 50, 65, 80, 110, 150, 250, 900); say(f"{a.look} looks; {none_.mean():.0%} of the splats show in none; {len(still)} of the views show {full:.0%} of the places at their best; {blind.sum():,} of {cells:,} places show in none, with {blind[cell].sum():,} splats")
    c_ = g["cfg"]; h_ = np.radians(c_["heading"]); Rv = np.array([[np.cos(h_), 0, np.sin(h_)], [0, 1, 0], [-np.sin(h_), 0, np.cos(h_)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]); vu = .8 / c_["diameter"]; sg = np.sort(g["sig"], 1)[:, 1:]; flat = g["opacity"] * sg.prod(1) * 2 * np.pi; keep, w, must = np.ones(n, bool), seen, always.copy(); far = np.flatnonzero(out_ & ~always); part = seen[far] / flat[far]; u = far[part < .25 * a.look ** -.25 * np.percentile(part, 75)] if len(far) else far
    if a.merge > 0 and len(u):          # one for each cube of four widths; the others go into it, if they are like it
        lv = np.round(np.log2(4 * np.sqrt(sg[u].prod(1)))).astype(np.int64); q_ = np.floor(g["enu"][u] / (2. ** lv)[:, None]).astype(np.int64); o = np.lexsort((-flat[u], q_[:, 2], q_[:, 1], q_[:, 0], lv)); K = np.stack([lv, *q_.T], 1)[o]; new = np.r_[True, (K[1:] != K[:-1]).any(1)]; stay, gone, lone = u[o[new]], u[o[~new]], []; absorb(g, gone, stay, Rv, vu, most=3.2, none=lone, grow=1.4); keep[gone] = False; keep[lone[0]] = True; must[u] = True; rgbf = g["rgb"].astype(np.float32); say(f"{len(u):,} farther out than {L['around'] + a.merge:.0f} m barely show in any look: {int(keep[u].sum()):,} of them stay for all")
    good = base >= np.maximum(3, .25 * base.max(0)); rate = (np.maximum(prom, np.percentile(prom[~blind], 2)) / prom.sum()) ** a.near_first; p_ = np.sqrt(prom)
    curve = []
    for k in range(a.rounds):
        idx = np.flatnonzero(keep)
        if k: now, M = looks(still, idx); w = np.maximum(now, seen); lost = np.where(good, 1 - M / np.maximum(base, 1e-9), 0).max(0)
        else: lost = np.zeros(cells)
        ev = np.zeros(n)
        if a.even: ev[idx] = everywhere(g, idx, a.to, a.px, a.threads) * 1e-4
        mean = (np.maximum(lost, 0) * p_).sum() / p_.sum(); curve.append((len(idx), max(mean, 1e-5)))
        if 0 < k == a.rounds - 1 and mean > .08 and a.most > a.total: c_, m_ = np.log(np.array(curve[1:], float).T); more((a.rounds * np.exp(np.interp(np.log(.033), np.maximum.accumulate(m_), c_)) - n) / ((a.rounds - 1) * (1 - a.again)), f"places have lost {mean:.1%} in their worst view")
        go = max(over * (k + 1) // a.rounds - (n - len(idx)), 0); fb = np.where(good.any(0), np.clip((np.maximum(lost, 0) + .003) / (mean + .003), .3, 30) ** 1.5, 1.); wt = w + a.even * ev; noisy = wt * np.exp(rng.normal(0, .5, n))
        j = np.flatnonzero(keep & ~must); j = j[np.lexsort((noisy[j], cell[j]))]; tot = np.bincount(cell[idx], wt[idx], cells); c = np.cumsum(wt[j]); at = np.flatnonzero(np.r_[True, cell[j][1:] != cell[j][:-1]]); c -= np.repeat(np.r_[0, c[at[1:] - 1]], np.diff(np.r_[at, len(j)])); rank = c / np.maximum(tot[cell[j]], 1e-12) * rate[cell[j]] * fb[cell[j]]          # by how much of what its own few metres show would be gone: every place loses the same share
        if go > 0: keep[j[np.argpartition(rank, min(go, len(j)) - 1)[:go]]] = False
        say(f"round {k + 1} of {a.rounds}: {int(keep.sum()):,} left; before it places had lost {mean:.1%} in their worst view, a hundredth of them more than {np.percentile(lost[good.any(0)], 99):.1%}")
    if a.again:          # what turns out to be missing comes back: two or three splats that lie over each other could each be spared, but not all of them; seen from places of their own, and twice by a scan of the near ground (tiles())
        passes = [333, 334, 335]; scans = 0
        if a.pits > 0: passes = [333, "scan", 334, "scan", 335, "scan", "scan"]          # (few at a time: once the topmost disc is back, those under it are no longer missed)
        for k, seed in enumerate(passes):
            scan = seed == "scan"; s4 = np.zeros(n); idx = np.flatnonzero(keep); bad = []
            if scan: W_ = H_ = 1200; sets = [(tiles(was, a.pits, 11.25 * scans, px_, W_, AT, (r0, r1)), px_, r0 - W_ * px_ - 14, r1 + W_ * px_ + 14) for r0, r1, px_ in RINGS_]; scans += 1
            else: W_, H_ = W, H; sets = [(stands(was, 192, L, seed=seed, land=land), 0, -1e9, 1e9)]
            shots = sum(len(q[0]) for q in sets)
            for ST_, px_, r0, r1 in sets:
                if not ST_: continue
                if scan: cam = lambda j: (*ST_[j], 3000 / px_, W_ / 2, H_ / 2); eye_ = np.array([-R_.T @ t_ for R_, t_ in ST_]); on = np.flatnonzero(within(was["enu"], a.pits, AT, 14) & (r - a.pits > r0) & (r - a.pits < r1))          # (only what is near: a tile takes no view of the far ones)
                else: cam = lambda j: visitor.camera(*ST_[j], W, H); eye_ = np.array([e for e, _ in ST_]); on = np.arange(n)
                A_ = {q: was[q][on] for q in was}; B_ = {q: g[q][on[keep[on]]] for q in was}; lost_ = ~keep[on]; outs = np.empty((a.threads, len(on)), np.float32); part_ = np.zeros(len(on))
                for j in range(0, len(ST_), a.threads):
                    v = [cam(q) for q in range(j, min(j + a.threads, len(ST_)))]; R_, t_ = np.ascontiguousarray([q[0] for q in v]), np.ascontiguousarray([q[1] for q in v]); P = []
                    for s in (A_, B_): I, D = np.zeros((len(v), H_, W_, 3), np.float32), np.zeros((len(v), H_, W_), np.float32); pictures(s["enu"], s["cov6"], s["opacity"], s["rgb"].astype(np.float32), R_, t_, *v[0][2:], W_, H_, back, I, D); P.append(I)
                    owings(A_["enu"], A_["cov6"], A_["opacity"], lost_, R_, t_, *v[0][2:], W_, H_, P[0], P[1], outs[:len(v)], eye_[j:j + a.threads], part_); bad.append((np.abs(P[0] - P[1]).mean(-1) > 25).mean())
                s4[on] += part_ * within(was["enu"][on], a.pits, AT, 1) if scan else part_
            w_ = s4 ** .25; w_[keep] = 0; room = a.total - int(keep.sum()); back_ = np.argsort(-w_)[:room // (len(passes) - k)]; back_ = back_[w_[back_] > 0]; keep[back_] = True; rb = r[back_]; say(f"{'scanned' if scan else 'missing'}: {np.mean(bad):.2%} of the pixels off by more than 25 levels in {shots} {'tiles of the near ground' if scan else 'other views'}; {len(back_):,} splats put back, {w_[back_].sum() / max(w_.sum(), 1e-9):.0%} of what is owed, by metres from the centre: " + "; ".join(f"{p}-{q} {((rb >= p) & (rb < q)).sum():,}" for p, q in zip(RINGS[:-1], RINGS[1:]) if ((rb >= p) & (rb < q)).any()))
        if a.most > a.total and np.mean(bad) > .06: more(1.3 * a.total, f"still {np.mean(bad):.1%} of the pixels off by more than 25 levels")
    if a.merge > 0:          # what goes farther off is taken over by what stays beside it (only what showed a third as much as those that stay there: what was all but hidden would only blur them)
        show = np.bincount(cell, seen * keep, cells) / np.maximum(np.bincount(cell, keep & (seen > 0), cells), 1); into, none = absorb(g, np.flatnonzero(~keep & (seen > .3 * show[cell]) & out_), np.flatnonzero(keep & (r > L["around"] + a.merge - 2)), Rv, vu); rgbf = g["rgb"].astype(np.float32); say(f"beyond {L['around'] + a.merge:.0f} m {into:,} of those that went are part of the nearest that stays, {none:,} had none near")
    g["b"][keep].tofile(a.out); _, M = looks(still, np.flatnonzero(keep)); left = np.where(good, M / np.maximum(base, 1e-9), np.inf).min(0); ok = good.any(0); say(f"{n:,} splats -> {keep.sum():,}")
    cm = np.array([np.bincount(cell, r, cells) / np.maximum(np.bincount(cell, minlength=cells), 1)])[0]; print("kept (left of what shows in its places' worst views, on average), by metres from the centre: " + "; ".join(f"{p}-{q} {keep[m].mean():.0%}" + (f" ({(left[d] * p_[d]).sum() / p_[d].sum():.1%})" if d.any() else "") for p, q in zip(RINGS[:-1], RINGS[1:]) for m, d in [((r >= p) & (r < q), ok & (cm >= p) & (cm < q))] if m.any())); print(f"{ok.sum():,} places; in its worst view a tenth of them has under {np.percentile(left[ok], 10):.1%} left, a hundredth under {np.percentile(left[ok], 1):.1%}")
    if a.refit and was:          # (in a process of its own: the choice held 3 GB that this doesn't need, and a run stopped here for memory takes up again here. 29 Dec 2026: the second Ña María pirca was stopped twice in its last minutes, 15 minutes lost each time)
        open(half, "w").write(key); note.close(); sys.stdout.flush(); os.execv(sys.executable, [sys.executable, *sys.argv])
    check({k: g[k][keep] for k in was}) if was else None; say("done")

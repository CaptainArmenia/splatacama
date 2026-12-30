"""shore_carve.py <scene> <shore points .npz> <old land version> <new land version> [--pic out.jpg]
The painted ground by the sea, set right where shore_points.py's rocks take over: it may not stand before them, nor where the photos see water or sky. Three limits for its height, each only downwards:
 - the photos' lines of sight: whatever lies between a camera and what the photo shows there (rock by its measured depth, water by where the line meets the sea, open sky) is air. A place counts once two photos say so.
 - under the measured rocks: the lowest of them within a metre, and a hand's breadth less, so that the ground is the dark inside that shows through a gap and never the front.
 - beyond a few metres from those rocks only what comes down to the sea.
 - first its own slips are mended: trenches in even ground, and thin fins, that no photo measured.
 - what comes down to the sea's level becomes water (roughness 255): shore_water.py paints it.
 - low ground beside the water that no photo measured rises from it gently, like a beach, instead of standing there as a wall.
 - the one step upwards: where a measured beach ends in the wash of the waves, which can't be measured, the ground goes on down at the beach's own slope to the sea, and lies under the beach itself where it was painted as sea (foreshore()).
Everything beyond the shore's reach stays as it is. The new version's other files are links to the old one's."""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numba as nb, numpy as np, visitor
from scipy import ndimage as ni
from concurrent.futures import ThreadPoolExecutor
from shore_lib import Shore, Land
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "points", "old", "new")]; ap.add_argument("--dry-islets", action="store_true", help="leave them"); ap.add_argument("--beside", help="the near ground's points (near_ground.py's b.npz): beaches go on from there, too"); ap.add_argument("--ground", help="all that was measured (shore_points.py's, before shore_pick.py): a line of sight that runs under it is wrong, and ends there"); ap.add_argument("--from", dest="near", type=float, default=24); ap.add_argument("--reach", type=float, default=460); ap.add_argument("--says", type=int, default=2, help="so many photos must look through a place"); ap.add_argument("--round", type=float, default=6, help="metres round the rocks within which the ground is touched"); ap.add_argument("--wet", type=float, default=.35, help="metres over the sea under which ground that was cut down is water"); ap.add_argument("--under", type=float, default=.15); ap.add_argument("--pic"); a = ap.parse_args(); t0 = time.time()
E = Shore(a.scene); A = f"{visitor.WORK}/env2/app"; site = visitor.site(a.scene); L = Land(A, f"{site}_land_{a.old}"); Z0 = L.Z.copy(); NR, NB = 560, 2048; l0 = math.log(8.); st = (math.log(a.reach + 60) - l0) / NR          # the limits on a finer polar grid than the ground's own


@nb.njit(parallel=True, fastmath=True, cache=True)
def through(r, c, F, w, h, end, q, l0, st, NR, NB, hard):          # the least height at which each place is looked through, for one photo; end: how far each q-th pixel's line of sight is free
    parts = 8; o = np.full((parts, NR, NB), np.float32(1e6)); hh, ww = end.shape
    for t_ in nb.prange(parts):
        for y in range(t_ * hh // parts, (t_ + 1) * hh // parts):
            for x in range(ww):
                e_ = end[y, x]
                if e_ < 6: continue
                a_, b_ = ((x + .5) * q - w / 2) / F, ((y + .5) * q - h / 2) / F; d0, d1, d2 = r[0, 0] * a_ + r[1, 0] * b_ + r[2, 0], r[0, 1] * a_ + r[1, 1] * b_ + r[2, 1], r[0, 2] * a_ + r[1, 2] * b_ + r[2, 2]; t = 5.
                while t < e_:
                    e, n, z = c[0] + d0 * t, c[1] + d1 * t, c[2] + d2 * t; k = int((.5 * np.log(e * e + n * n + 1e-6) - l0) / st)
                    if k >= NR: break
                    if k >= 0:
                        j = int((np.arctan2(e, n) / 6.283185307179586 + 1) * NB) % NB
                        if z < hard[k, j]: break
                        o[t_, k, j] = min(o[t_, k, j], z)
                    t = t * 1.0045 + .02
    m = o[0]
    for t_ in range(1, parts):
        for k in range(NR):
            for j in range(NB): m[k, j] = min(m[k, j], o[t_, k, j])
    return m


r = np.exp(l0 + (np.arange(NR) + .5) * st); th = (np.arange(NB) + .5) / NB * 2 * np.pi; gx, gy = r[:, None] * np.sin(th), r[:, None] * np.cos(th); plane = E.sea + gx * E.lean[0] + gy * E.lean[1]


def cells(p, share):          # the height that `share` of the points in each cell stay under
    k = ((np.log(np.hypot(p[:, 0], p[:, 1])) - l0) / st).astype(int); j = ((np.arctan2(p[:, 0], p[:, 1]) / 2 / np.pi + 1) * NB).astype(int) % NB; ok = (k >= 0) & (k < NR); key = (k * NB + j)[ok]; z = p[ok, 2]; o = np.lexsort((z, key)); u, at, n = np.unique(key[o], return_index=True, return_counts=True); f = np.full(NR * NB, np.nan); f[u] = z[o][at + (n * share).astype(int)]; return f.reshape(NR, NB)


hard = np.full((NR, NB), -1e6)
if a.ground:          # (gaps up to a metre between measured places count as measured: a line of sight slipped through one and dug a pit)
    q_ = cells(np.concatenate([np.load(a.ground)["p"], np.load(a.points)["p"]]).astype(np.float64), .5); w3 = np.concatenate([q_[:, -64:], q_, q_[:, :64]], 1); d_, i_ = ni.distance_transform_edt(np.isnan(w3), sampling=1, return_indices=True); w3 = np.where(d_ * np.maximum(r * st, r * 2 * np.pi / NB)[:, None] < 1.5, w3[tuple(i_)], np.nan); q_ = w3[:, 64:-64]; hard = np.where(np.isnan(q_), -1e6, q_ - .3 - .003 * r[:, None])
for c in range(NB):          # (near the middle: the ground as it is painted)
    k = np.flatnonzero(r < 26); m_ = int((c + .5) / NB * L.cols) % L.cols; hard[k, c] = np.maximum(hard[k, c], np.interp(r[k], L.R[:, m_], L.Z[:, m_]) - .6)
hard = hard.astype(np.float32); Q = 4; wide = [i for i in E.have if os.path.exists(f"{E.D}/shore_mask/{E.names[i]}.png")]; Z = E.depths(E.have); low = []; X, Y = (v[Q // 2::Q, Q // 2::Q] for v in (E.X, E.Y))
for i in wide:
    m = E.mask(i); d = Z[i]; T, _ = E.count(i, Z, E.have); ray = np.stack([X, Y, np.ones_like(X)], -1) @ E.R[i]; g = ray[..., 2] - ray[..., :2] @ E.lean; up = E.C[i][2] - E.sea - E.C[i][:2] @ E.lean; sea = np.where(g < -1e-6, up / np.maximum(-g, 1e-6), 1e9)
    k = np.ones((5, 5), np.uint8); water, sky = (cv2.erode((m == v).astype(np.uint8), k)[Q // 2::Q, Q // 2::Q] > 0 for v in (2, 1)); near = cv2.erode(np.where(d > 0, d, 1e6), k)[Q // 2::Q, Q // 2::Q]; rock = (cv2.erode(((m == 0) & (T >= 2)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)[Q // 2::Q, Q // 2::Q]
    end = np.where(water, np.minimum(sea, 4e3) * .997, np.where(sky, 4e3, np.where(rock & (near < 1e5), near * .985 - .2, 0))); low.append(through(E.R[i], E.C[i], E.F, E.W, E.H, end.astype(np.float32), Q, l0, st, NR, NB, hard))
low = np.partition(np.stack(low), a.says - 1, axis=0)[a.says - 1]; print(f"lines of sight of {len(wide)} photos: {time.time() - t0:.0f} s")
p = np.load(a.points)["p"].astype(np.float64); p = p[np.hypot(p[:, 0], p[:, 1]) < a.reach]; f = cells(p, .1)          # the rocks' low side in each cell
has = ~np.isnan(f)


def disc(metres):          # a metre is more cells near by than far out: ring by ring, how many bearings and rings it spans
    return [(max(1, int(round(metres / (r[k] * st)))), max(1, int(round(metres / (r[k] * 2 * np.pi / NB))))) for k in range(NR)]


def least(v, metres):          # the least within so many metres
    o = np.full_like(v, 1e6); D = disc(metres)
    for k in range(NR): dk, dj = D[k]; row = np.nanmin(np.where(np.isnan(v[max(0, k - dk):k + dk + 1]), 1e6, v[max(0, k - dk):k + dk + 1]), 0); o[k] = ni.minimum_filter1d(row, 2 * dj + 1, mode="wrap")
    return o


def shut(v, metres):          # without cuts narrower than this: a single line of sight is no proof
    v = np.where(v > 1e5, np.nan, v); hole = np.isnan(v); D = disc(metres); b = np.where(hole, 1e6, v); o = np.empty_like(b)
    for k in range(NR): dk, dj = D[k]; o[k] = ni.maximum_filter1d(b[max(0, k - dk):k + dk + 1].max(0), 2 * dj + 1, mode="wrap")
    q = np.empty_like(b)
    for k in range(NR): dk, dj = D[k]; q[k] = ni.minimum_filter1d(o[max(0, k - dk):k + dk + 1].min(0), 2 * dj + 1, mode="wrap")
    return q


most = lambda v, m: -least(-v, m)
def gridded(Z):          # the ground's own points onto the finer grid
    C = L.cols; zc = np.stack([np.interp(r, L.R[:, c], Z[:, c]) for c in range(C)], 1); t = th / 2 / np.pi * C; c0 = t.astype(int) % C; g = t - t.astype(int); return zc[:, c0] * (1 - g) + zc[:, (c0 + 1) % C] * g


def teeth(new):          # once the ground lies under the rocks: what is left standing between them, narrower than 2.5 m, is no rock but a tooth of the old sheet. (Only between rocks, and no deeper than their feet: where no rock covers it, the sheet is all there is, and cut it is a hole in the hill)
    zg = gridded(np.concatenate([L.Z[:L.inner], new])); feet = least(f, 2.) - a.under - .002 * r[:, None]; bare = np.maximum(most(least(zg, 1.25), 1.25), feet); between = least(most(np.where(has, 1., 0.), 1.5), 1.5) > .5; k = between & (feet < 1e5) & (zg - bare > .25 + .003 * r[:, None]); C = L.cols; R_ = L.R[L.inner:]; kk = ((np.log(np.maximum(R_, 8.01)) - l0) / st).astype(int).clip(0, NR - 1); at = np.arange(C) * NB // C; n = 0
    for j in (at, (at - 1) % NB): v = bare[kk, j]; m = k[kk, j] & (v < new - .05) & (R_ > a.near) & (R_ < a.reach); new[m] = v[m]; n += m.sum()
    top = most(cells(p, .9), 2.5); k = ~between & (top > -1e5) & (zg - bare > .25 + .003 * r[:, None]) & (zg > top + .05); v_ = np.maximum(bare, top); e = 0          # along a crest there are measured points on one side only, and the last half metre under the sky is hardly ever measured: the sheet behind it stood over the new crest as a comb of narrow teeth (the hilltops round Pirca del Rubio Mugre, 28 Dec 2026): down to the crest beside them, never lower
    for j in (at, (at - 1) % NB): v = v_[kk, j]; m = k[kk, j] & (v < new - .05) & (R_ > a.near) & (R_ < a.reach); new[m] = v[m]; e += m.sum()
    print(f"{n:,} teeth of the old ground between the rocks cut down, {e:,} along crests"); return new


def mend():          # trenches in even ground and thin fins that no photo measured: the painted ground's own slips, a 3 m deep ditch right across El Meteorito's plain
    C = L.cols; zg = gridded(L.Z); q = np.load(a.ground)["p"].astype(np.float64); q = q[np.hypot(q[:, 0], q[:, 1]) < a.reach]; lo, hi = least(cells(q, .1), .8), most(cells(q, .9), .8); w = r[:, None]
    full, bare = least(most(zg, 1.2), 1.2), most(least(zg, .8), .8); even = most(full, 1.5) - least(full, 1.5) < 1.6 + .01 * w; far = w > a.near - 4
    trench = far & even & (full - zg > .35 + .004 * w) & ~(lo < full - .35 - .004 * w) & (full - plane > 3); fin = far & (zg - bare > .6 + .006 * w) & ~(hi > bare + .4 + .004 * w); n = np.zeros(2, int); R_, Z_ = L.R, L.Z; kk = ((np.log(np.maximum(R_, 8.01)) - l0) / st).astype(int).clip(0, NR - 1); at = np.arange(C) * NB // C
    for d, k in enumerate((trench, fin)):
        for j in (at, (at - 1) % NB): m = k[kk, j] & (R_ > a.near - 4) & (R_ < a.reach) & (np.arange(L.rows)[:, None] >= L.inner); v = (full if d == 0 else bare)[kk, j]; m &= (v > Z_ + .1) if d == 0 else (v < Z_ - .1); Z_[m] = v[m]; n[d] += m.sum()
    zg = gridded(Z_); brim = least(most(zg, 6.), 6.); flat = most(q_, 1.2) - least(q_, 1.2) < 1.2 + .01 * w; pit = far & flat & (hard > zg + .4 + .003 * w) & (brim > q_ - .7 - .006 * w) & (zg - plane > 1.); lift = q_ - .05 - .001 * w; up_ = np.zeros(Z_.shape, bool)          # (even ground was measured well over it: a slip of the painted ground, 10 m deep and five wide on El Meteorito's headland. Only where the ground all round, within 6 m, is as high: a few stray points over the water raised its floor to a dark box in the sea)
    for j in (at, (at - 1) % NB): v = lift[kk, j]; m = pit[kk, j] & (R_ > a.near - 4) & (R_ < a.reach) & (np.arange(L.rows)[:, None] >= L.inner) & (v > Z_ + .1) & ~L.wet; Z_[m] = v[m]; up_ |= m
    print(f"{up_.sum():,} of its points raised to even ground measured well over them")
    print(f"the painted ground mended: {n[0]:,} of its points in {trench.sum():,} cells of trenches, {n[1]:,} on fins"); return trench, fin


if a.ground: mend()
def soft(bed, wide=2.5):          # where the new splats end on gentle ground: over the last metres the sheet comes up to them, no step
    zg = gridded(L.Z); top = cells(p, .5); full = least(most(np.where(has, 1., 0.), .6), .6) > .5; x = np.concatenate([full[:, -200:], full, full[:, :200]], 1); d = ni.distance_transform_edt(np.pad(x, ((1, 1), (0, 0)), constant_values=False), sampling=(st, 2 * np.pi / NB))[1:-1, 200:-200] * r[:, None]; i_ = ni.distance_transform_edt(np.isnan(top), return_distances=False, return_indices=True); top = top[tuple(i_)]; even = most(zg, 1.5) - least(zg, 1.5) < 1.2 + .012 * r[:, None]; k = full & even & (np.abs(zg - top) < .5 + .006 * r[:, None]) & (d < wide) & (bed < zg) & (zg - plane > 1.); w = np.clip(d / wide, 0, 1); o = np.where(k, zg * (1 - w) + bed * w, bed); print(f"{(k & (r[:, None] < a.reach)).sum():,} cells along the new splats' edge on gentle ground: the painted ground comes up to them"); return o


def goes_on():          # where the sheet goes on beyond the new splats at their own height (the flat top of a cliff, a plain) it isn't touched: lowered to the cliff's foot like what lies under the splats beside it, it was a trench round the headland, 10 m deep, black seen from above
    zg = gridded(L.Z); top = cells(p, .9); full = least(most(np.where(has, 1., 0.), .6), .6) > .5; x = np.concatenate([full[:, -200:], full, full[:, :200]], 1); sm = (st, 2 * np.pi / NB); d_in = ni.distance_transform_edt(np.pad(x, ((1, 1), (0, 0)), constant_values=False), sampling=sm)[1:-1, 200:-200] * r[:, None]; d_out, i_ = ni.distance_transform_edt(np.isnan(np.concatenate([top[:, -200:], top, top[:, :200]], 1)), sampling=sm, return_indices=True); t3 = np.concatenate([top[:, -200:], top, top[:, :200]], 1)[tuple(i_)][:, 200:-200]
    same = np.abs(zg - t3) < .7 + .008 * r[:, None]; k = same & (d_in < .009 * r[:, None]) & (zg - plane > 1.); print(f"{(k & (d_out[:, 200:-200] * r[:, None] < 3) & (r[:, None] < a.reach)).sum():,} cells beside the new splats where the ground goes on at their height: left as they are"); return k


def stray(q, d, i):          # single points under ground that all round them was measured where it was painted: each would sink a box four metres wide
    from scipy.spatial import cKDTree
    o = np.zeros(len(q), bool)
    if len(i): e, j = cKDTree(q[:, :2]).query(q[i, :2], k=24, distance_upper_bound=1.8, workers=6); v = np.where(np.isfinite(e), np.append(d, np.nan)[j], np.nan); o[i] = np.nanmedian(v, 1) > -.15
    return o


def lower(bed):          # where the old ground is no cliff it goes down with its own shape, by as much as brings it under all that was measured within a metre, and not to the lowest of that: on a hillside this was a metre and more, and where the splats on it had gaps the ground stood there in grey walls (the hills behind Pozo de Agua Dulce, which had been right to a few centimetres)
    zg = gridded(L.Z); w = np.concatenate([zg, zg[:, :1]], 1); q = p[np.hypot(p[:, 0], p[:, 1]) > 8.1]; z_ = ni.map_coordinates(w, [((np.log(np.hypot(q[:, 0], q[:, 1])) - l0) / st - .5).clip(0, NR - 1), (np.arctan2(q[:, 0], q[:, 1]) / 2 / np.pi % 1 * NB - .5) % NB], order=1); d_ = q[:, 2] - z_; i_ = np.flatnonzero(d_ < -.35); d_ = np.where(stray(q, d_, i_), 0, d_); off = least(cells(np.column_stack([q[:, :2], d_]), .1), 1.); gr_ = np.hypot(np.gradient(zg, axis=0) / (r[:, None] * st), (np.roll(zg, -1, 1) - np.roll(zg, 1, 1)) / (r[:, None] * 4 * np.pi / NB)); s_ = np.clip((1.5 - most(gr_, 1.)) / .5, 0, 1); k = bed < 1e5; up = np.where(k & (off < 1e5), np.maximum(bed, zg + np.minimum(off, 0)), bed); o = np.where(k, bed + s_ * (up - bed), bed); print(f"{(k & (o > bed + .3) & (r[:, None] < a.reach)).sum():,} cells where the old ground keeps its shape under the new splats, {np.median((o - bed)[k & (o > bed + .3)]) if (k & (o > bed + .3)).any() else 0:.1f} m higher than their lowest point within a metre"); return o


def by_sea(within=40.):          # farther from the water no line of sight cuts the ground: two or three per cent out at 130 m, a pair of them sank a shaft 8 m deep into a hilltop
    from scipy.spatial import cKDTree
    c = np.arange(L.cols) / L.cols * 2 * np.pi; m = L.wet & (L.R < a.reach + within); return cKDTree(np.stack([(L.R * np.sin(c))[m], (L.R * np.cos(c))[m]], 1)).query(np.stack([gx.ravel(), gy.ravel()], 1), distance_upper_bound=within, workers=6)[0].reshape(NR, NB) < 1e9


low = shut(low, .6); bed = lower(least(f, 1.)); reach = -least(np.where(has, -1., 0.), a.round) > .5; bed = np.where(bed < 1e5, bed - a.under - .002 * r[:, None], 1e6); bed = soft(bed); limit = np.minimum(bed, np.where((low < 1e5) & (by_sea() | (low < plane + a.wet)), least(low, .5) - .03, 1e6)); limit = np.maximum(limit, plane); limit[goes_on()] = 1e6; limit[~reach & ~((low < plane + a.wet) & (r[:, None] > 40))] = 1e6          # (away from the new rocks only what turns out to be sea: elsewhere the lines of sight, two or three per cent out at 200 m, cut notches into good painted slopes)
# onto the ground's own vertices: the least between each and its neighbours, so that the straight pieces between them keep to it, too
water = np.where((low < 1e5) & (low < plane + a.wet), 1., 0.); dry = least(np.where(has & (f > plane + .1), 0., 1.), .8) < .5; water = (water > 0) | ~dry          # (a low place between measured rocks is ground, unless the photos see water in it)
inn = L.inner; R_, Z_ = L.R[inn:], L.Z[inn:].copy(); cols = L.cols; far = R_ < a.reach; c_ = np.arange(cols); new = Z_.copy(); may = np.zeros(Z_.shape, bool); lr = (np.log(R_) - l0) / st; was_wet = L.wet[inn:].copy()
for c in range(cols):
    b = (np.arange(-1, 2 * NB // cols // 2 + 1) + int(c * NB / cols)) % NB; col = limit[:, b].min(1); K = np.flatnonzero(far[:, c] & (R_[:, c] > a.near))
    wc = water[:, b[1:-1]].any(1); may[K, c] = wc[lr[K, c].astype(int).clip(0, NR - 1)]
    for k in K:
        lo = lr[k - 1, c] if k else lr[k, c]; hi = lr[k + 1, c] if k + 1 < len(R_) else lr[k, c]; s = col[max(0, int((lo + lr[k, c]) / 2)):int((hi + lr[k, c]) / 2) + 1]
        if len(s): new[k, c] = min(new[k, c], s.min())
new = teeth(new); fade = np.clip((R_ - a.near) / 4, 0, 1); new = Z_ + (new - Z_) * fade; E_, N_ = R_ * np.sin(c_ / cols * 2 * np.pi), R_ * np.cos(c_ / cols * 2 * np.pi); level = E.sea + E_ * E.lean[0] + N_ * E.lean[1]; down = Z_ - new; wet = (down > .1) & (new < level + a.wet) & ~was_wet & may; new[wet] = level[wet]
def islets(new, water_):          # small low dry patches out in the sea where nothing was ever measured: bumps of the old sheet, painted in the land's colour (a pale disc in El Meteorito's sea, behind the plateau's edge). Sea now, if the photos with an open view of them show water, or none has one; a rock awash that a photo measured stays
    from scipy.spatial import cKDTree
    g = cKDTree(np.load(a.ground)["p"][:, :2].astype(float)); dA = R_ * 2 * np.pi / cols * np.gradient(R_, axis=0); L_ = []; seen_ = np.zeros_like(water_); rng = np.random.default_rng(3)
    for t in (0, cols // 2):          # (twice, so that no patch is cut where the bearings begin)
        lab, m = ni.label(np.roll(~water_ & (R_ < a.reach + 60), t, 1), np.ones((3, 3))); at = np.arange(m + 1); size, top = ni.sum(np.roll(dA, t, 1), lab, at), ni.maximum(np.roll(new - level, t, 1), lab, at); edge = np.unique(np.concatenate([lab[:, 0], lab[:, -1], lab[0], lab[-1]]))
        for i in np.setdiff1d(np.flatnonzero((size < 150) & (top < 1.6)), np.append(edge, 0)):
            k = np.flatnonzero(np.roll(lab == i, -t, 1))
            if not seen_.flat[k].any() and g.query(np.stack([E_.flat[k], N_.flat[k]], 1))[0].min() > 1: seen_.flat[k] = True; L_.append(k)
    o = np.zeros_like(water_)
    if not L_: return o
    pick_ = [rng.permutation(k)[:8] for k in L_]; who = np.repeat(np.arange(len(L_)), [len(k) for k in pick_]); k = np.concatenate(pick_); q = np.stack([E_.flat[k], N_.flat[k], np.maximum(new.flat[k], level.flat[k])], 1); sea_, rock_ = np.zeros(len(L_)), np.zeros(len(L_))
    for i in E.have:
        x = (q - E.C[i]) @ E.R[i].T; w = np.maximum(x[:, 2], 1e-3); u, v = (x[:, 0] / w * E.F + E.W / 2).astype(int), (x[:, 1] / w * E.F + E.H / 2).astype(int); c = np.flatnonzero((x[:, 2] > 3) & (u > 2) & (v > 2) & (u < E.W - 2) & (v < E.H - 2))
        if len(c): M_ = E.mask(i); m = M_[v[c], u[c]]; d = Z[i][v[c], u[c]]; by = cv2.blur((M_ == 2).astype(np.float32), (161, 161))[v[c], u[c]] > .15; np.add.at(sea_, who[c], m == 2); np.add.at(rock_, who[c], (m == 0) & np.where(d > 0, np.abs(d - w[c]) < .04 * w[c] + .5, by))          # (a rock awash seldom has a depth, but water round it)
    go = sea_ >= 2 * rock_
    for k, y in zip(L_, go): o.flat[k] = y
    print(f"{go.sum()} low islets that no photo measured are sea now ({dA[o].sum():.0f} m2); {(~go).sum()} stay, for photos show rock there"); return o


if a.ground and not a.dry_islets: k = islets(new, was_wet | wet); wet |= k; new[k] = level[k]
def beach(new, water_, rise=.22):          # low ground that no photo measured (wet sand, mostly: too even for that) ended in a wall a metre high where the water begins, dark and ragged from above (Pozo de Agua Dulce): it rises from there gently. Not where rock was measured, and less and less from 1.6 m over the sea up to 3 m: a cliff stays one
    from scipy.spatial import cKDTree
    up = new - level; k = np.flatnonzero(~water_ & (up > .06) & (up < 3) & (R_ > a.near) & (R_ < a.reach)); w_ = np.flatnonzero(water_ & (R_ < a.reach + 15)); at_ = lambda i: np.stack([E_.flat[i], N_.flat[i]], 1)
    if not len(k) or not len(w_): return new
    d = cKDTree(at_(w_)).query(at_(k), distance_upper_bound=12, workers=6)[0]; q = np.concatenate([np.load(a.ground)["p"], np.load(a.points)["p"]])[:, :2].astype(float); m = cKDTree(q[np.hypot(*q.T) < a.reach + 5]).query(at_(k), distance_upper_bound=3, workers=6)[0]; u = up.flat[k]; down = np.clip(u - .05 - rise * d, 0, None) * np.clip((3 - u) / 1.4, 0, 1) * np.clip((np.minimum(m, 3) - .6) / (2 * np.clip(u, .25, 1)), 0, 1); down[~np.isfinite(d)] = 0
    o = new.copy(); o.flat[k] -= down; j = down > .1; print(f"{j.sum():,} of its points on low ground by the water let down to a beach, by {np.percentile(down[j], [50, 90, 99]).round(2) if j.any() else 0} m"); return o


sea_at = lambda water_, up: water_ | (up < .5)


def seen_as(p):          # for places: in how many photos there is land, in how many water (none where something measured stands in front)
    ids = [i for i in E.have if os.path.exists(f"{E.D}/shore_mask/{E.names[i]}.png") and np.hypot(*(E.C[i][:2] - p[:, :2].mean(0))) < 400]; D_ = E.depths(ids)

    def one(i):
        x = (p - E.C[i]) @ E.R[i].T; z = x[:, 2]; g = np.maximum(z, 1e-3); u, v = x[:, 0] / g * E.F + E.W / 2, x[:, 1] / g * E.F + E.H / 2; q = np.flatnonzero((z > 1) & (u >= 3) & (v >= 3) & (u < E.W - 3) & (v < E.H - 3)); c = v[q].astype(int), u[q].astype(int); m, d = E.mask(i)[c], D_[i][c]; o = np.zeros((2, len(p)), np.int32); o[0, q] = (m == 0) & ~((d > 0) & (d < z[q] * .97 - .2)); o[1, q] = m == 2; return o
    from concurrent.futures import ThreadPoolExecutor
    s = np.zeros((2, len(p)), np.int32)
    with ThreadPoolExecutor(6) as ex:
        for o in ex.map(one, ids): s += o
    return s


def foreshore(new, water_, reach=14., C=.5, out=70):          # a beach is measured as far as the waves come up. The painted sea began right there, up to two metres lower: from above the wet gravel was missing, and from the ground the last pebbles hung over the water (Pirca Las Locitas). From each measured beach (even, at most as steep as gravel lies, 60 m2 or more of it, within 70 m) the ground goes on down at the slope it has there
    from scipy.spatial import cKDTree
    q = np.concatenate([np.load(f)["p"].astype(np.float64) for f in (a.ground, a.beside) if f]); u = q[:, 2] - E.sea - q[:, :2] @ E.lean; k = (u > -.2) & (u < 3.2) & (np.hypot(q[:, 0], q[:, 1]) < out + 20); q, u = q[k], u[k]; none = np.zeros(new.shape, bool)
    if len(q) < 400: return new, none
    c_, at, n = np.unique(np.floor(q[:, :2] / C).astype(int), axis=0, return_inverse=True, return_counts=True); at = at.ravel(); o = np.lexsort((u, at)); med = u[o][np.cumsum(n) - n + n // 2]; k = n >= 2; c_, X, U = c_[k], (c_[k] + .5) * C, med[k]; T = cKDTree(X)
    if len(X) < 100: return new, none
    d, j = T.query(X, k=48, distance_upper_bound=2.2, workers=6); w = np.isfinite(d); far_ = np.append(X, [[0, 0]], 0)[j] - X[:, None]; h = np.append(U, 0)[j] * w; M_ = np.concatenate([far_, np.ones(w.shape + (1,))], -1) * w[..., None]; sol = np.linalg.solve(np.einsum("nki,nkj->nij", M_, M_) + 1e-6 * np.eye(3), np.einsum("nki,nk->ni", M_, h)[..., None])[..., 0]; off = np.sqrt((((M_ @ sol[..., None])[..., 0] - h) ** 2).sum(1) / np.maximum(w.sum(1), 1)); s = np.hypot(sol[:, 0], sol[:, 1]); is_ = (w.sum(1) >= 12) & (off < .12) & (s > .03) & (s < .5) & (U > .05)
    lo = c_.min(0); pic = np.zeros(c_.max(0) - lo + 3, bool); pic[tuple((c_[is_] - lo + 1).T)] = True; lab, m = ni.label(pic, np.ones((3, 3))); mine = lab[tuple((c_ - lo + 1).T)] * is_; size = np.bincount(mine, minlength=m + 1); size[0] = 0; even_ = np.array([np.median(off[mine == i]) if size[i] >= 60 / C ** 2 else 9 for i in range(m + 1)]); is_ &= even_[mine] < .055          # (gravel: large and even to 4 cm; flat rock is uneven by 6 cm and more, and lies in small pieces)
    rough = (w.sum(1) >= 12) & ~is_ & (U > .3); TR = cKDTree(X[rough] if rough.any() else [[1e6, 1e6]])
    if is_.sum() < 100: print("no measured beach by the water"); return new, none
    B, Ub = X[is_], U[is_]; TB = cKDTree(B); d, j = TB.query(B, k=60, distance_upper_bound=4, workers=6); w = np.isfinite(d); G = (np.append(sol[is_, :2], [[0, 0]], 0)[j] * w[..., None]).sum(1) / w.sum(1)[:, None]; s = np.hypot(*G.T); G *= (np.clip(s, .07, .35) / np.maximum(s, 1e-6))[:, None]
    up = new - level; i_ = np.flatnonzero((R_ < out) & (up < 3)); V = np.stack([E_.flat[i_], N_.flat[i_]], 1); d1 = TB.query(V, distance_upper_bound=reach, workers=6)[0]; k = np.isfinite(d1); i_, V, d1 = i_[k], V[k], d1[k]; k = d1 < TR.query(V, workers=6)[0] + 4.5; i_, V, d1 = i_[k], V[k], d1[k]; d0, j0 = T.query(V, workers=6)          # (not in the middle of rock; a heap of kelp on the beach has beach under it: with 2.5 m a hollow stayed in the middle of a belt of it)
    d, j = TB.query(V, k=10, workers=6); g = V[:, None] - B[j]; fall = -(G[j] * g).sum(-1); cos = fall / np.maximum(np.hypot(*G.T)[j] * d, 1e-6); w = 1 / (d ** 2 + .2) * np.where(d < C, 1, np.clip((cos - .3) / .35, 0, 1)); h = np.where(w.sum(1) > 1e-6, ((Ub[j] - np.where(d < C, .12 + .002 * R_.flat[i_][:, None], .05 + fall)) * w).sum(1) / np.maximum(w.sum(1), 1e-6), 0) * np.where(d1 < 1.5 * C, 1, np.clip(w.sum(1) / (1 / (d ** 2 + .2)).sum(1) * 2, 0, 1))
    h = np.where(d0 < 1.5 * C, np.minimum(h, U[j0] - .12 - .002 * R_.flat[i_]), h); sea_ = water_.flat[i_] | (up.flat[i_] < .5); k = (h > .03) & (h > up.flat[i_] + np.where((d1 < C) & (up.flat[i_] > .08), .4, .03)) & sea_          # (right under what is measured it may lie lower, but never show the sea: a teal hollow, three metres wide, lay in the gravel of Pirca Las Locitas)
    i_, h, V = i_[k], h[k], V[k]; land_, wash_ = seen_as(np.concatenate([V, (level.flat[i_] + h)[:, None]], 1)); f_ = np.clip((land_ / np.maximum(land_ + wash_, 1) - .15) / .35, 0, 1); h = h * np.where(land_ >= 2, f_ * f_ * (3 - 2 * f_), 0); k = h > .03          # (only where photos show land there, and down to the sea where they begin to show water: without asking them it laid whole blocks of beach into the sea off Pozo de Agua Dulce, and slopes round every islet)
    if not k.any(): print("a beach by the water, and nothing missing of it"); return new, none
    z = none.copy(); z.flat[i_[k]] = True; H_ = np.zeros(new.shape); H_.flat[i_[k]] = h[k]; row_ = np.flatnonzero(z.any(1))
    if not len(row_): return new, none
    n_ = slice(0, min(row_[-1] + 40, len(z))); ro = R_[n_]; px = float(np.median(np.gradient(ro, axis=0))), float(np.median(ro[z[n_]]) * 2 * np.pi / cols); P = 60; wr = lambda v: np.concatenate([v[:, -P:], v, v[:, :P]], 1); zz, hh = wr(z[n_]), wr(H_[n_]); dry = wr(~sea_at(water_, up)[n_] & ~z[n_])
    grown = ni.distance_transform_edt(~np.pad(zz, ((P, 0), (0, 0)), "edge"), sampling=px) <= 1.7; full = (ni.distance_transform_edt(grown, sampling=px) > 1.7)[P:] & ~dry | zz; g = lambda v, s: ni.gaussian_filter(v.astype(float), (s / px[0], s / px[1]), mode="nearest"); hh = np.where(zz, hh, g(hh * zz, .6) / np.maximum(g(zz, .6), 1e-3))          # (small holes in it closed)
    even = g(np.where(full, hh, 0) * ~dry, .45) / np.maximum(g(~dry, .45), 1e-3); hh = np.where(full, np.where(zz, np.minimum(even, hh + .05), even), 0)[:, P:-P]; full = full[:, P:-P] & (hh > .02); o = new.copy(); z = none.copy(); z[n_] = full & (hh > up[n_] + .02); o[z] = level[z] + np.pad(hh, ((0, len(z) - len(hh)), (0, 0)))[z]
    by = ni.distance_transform_edt(~wr(z[n_]), sampling=px)[:, P:-P] < 2; u_ = (o - level)[n_]; top_ = np.full(u_.shape, 9.); m_ = np.flatnonzero(by); d, j = T.query(np.stack([E_[n_].flat[m_], N_[n_].flat[m_]], 1), distance_upper_bound=1.5 * C, workers=6); top_.flat[m_] = np.where(np.isfinite(d), np.append(U, 9)[j] - .12 - .002 * R_[n_].flat[m_], 9)          # (never over what is measured there)
    for _ in range(2): u_ = np.where(by & (u_ < 2.5), np.minimum(ni.median_filter(wr(u_), size=(5, 5), mode="nearest")[:, P:-P], np.maximum(top_, u_)), u_)          # (along its rim: spikes and notches a vertex or two wide, which stood on the beach as grey thorns and streaks)
    q = by & (np.abs(u_ - (o - level)[n_]) > .03); o[n_] = np.where(q, level[n_] + u_, o[n_]); z[n_] |= q & (u_ > .02) & (z[n_] | sea_at(water_, up)[n_]); dA = R_ * 2 * np.pi / cols * np.gradient(R_, axis=0); print(f"{is_.sum() * C * C:.0f} m2 of measured beach, falling {np.percentile(s, [10, 50, 90]).round(2)} a metre: the painted ground goes on from it to the sea, {dA[z].sum():.0f} m2 raised by {np.percentile((o - new)[z], [50, 90]).round(2) if z.any() else 0} m"); return o, z


if a.ground: new = beach(new, was_wet | wet)
ramp = np.zeros(new.shape, bool)
if a.ground: new, ramp = foreshore(new, was_wet | wet); wet &= ~ramp; L.wet[inn:] &= ~ramp
zone_ = np.load(f"{E.D}/shore_zone.npz")
if "leave" in zone_.files and zone_["leave"].any():          # made earlier from a single photo (shore_pick.py): the ground under it was laid for it, and stays
    b_ = float(zone_["half"]); n_ = len(zone_["leave"]); k = zone_["leave"][(E_ + b_).astype(int).clip(0, n_ - 1), (N_ + b_).astype(int).clip(0, n_ - 1)] & (R_ < a.reach); new[k] = Z0[inn:][k]; wet[k] = ramp[k] = False; print(f"{k.sum():,} of its points under what was made from single photos stay as they were")
L.Z[inn:] = new; L.wet[inn:] |= wet; L.save(f"{site}_land_{a.new}"); w = down > .1; print(f"{w.sum():,} of the ground's points lowered, by {np.percentile(down[w], [50, 90, 99]).round(1)} m; {wet.sum():,} of them are water now (it had {was_wet[far].sum():,} within {a.reach:g} m); {time.time() - t0:.0f} s"); np.savez(f"{E.D}/shore_carve.npz", wet=wet, down=down.astype(np.float32), reach=reach, low=low, ramp=ramp)
if a.pic:
    B = 150.; N = 1000; x = (np.arange(N) + .5) / N * 2 * B - B; X, Y = np.meshgrid(x, -x); rr = np.hypot(X, Y); cc = ((np.arctan2(X, Y) / 2 / np.pi + 1) * cols).astype(int) % cols; T = []
    for v in (Z_ - level, new - level): im = np.zeros((N, N)); [im.__setitem__(cc == c, np.interp(rr[cc == c], R_[:, c], v[:, c])) for c in range(cols)]; g = cv2.applyColorMap((np.clip(im, 0, 20) / 20 * 255).astype(np.uint8), cv2.COLORMAP_TURBO); g[im < .05] = (200, 160, 90); T.append(g)
    cv2.imwrite(a.pic, np.hstack(T), [1, 88])

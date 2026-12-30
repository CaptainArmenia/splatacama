"""shore_whole.py <scene> <points.npz> <out.npz> --live file.splat --land v2 [--pic out.jpg] [--dry]   (after shore_known.py and the second shore_wet.py and shore_points.py)   the parts of a far rock that only photos from low down show
A photo from eye height shows a rock in the sea whole, as visitors see it. The photos from above cut its top off or see it from another side, and two photos from low down stand too near each other to measure anything at 150 m. So such a rock was measured in parts: the big one off
Pircas de Amaro had lost its second tower, a boulder and its foot, with a hole one saw the sea through; and what wasn't measured was "water" in the masks, which taught the training the hole. Here each low photo is asked: what is as dark (light, coloured) as the measured rock it touches, and unlike the sky,
the sea and the hills behind, is that rock. Its mask is mended, and it gets the distance of the measured rock beside it, carried on evenly; a piece whose foot in the water says otherwise goes where its foot is. From the places visitors stand at, all near those photos, a few metres more or less at 150 m don't show.
Only where the scene would show the sea, the sky or the rock's own painted cone there: not on hills behind it (they're painted well) nor on what stands before it. What two other photos look through goes again.
Written as measured points (firm; v: the photos that show it), so that the training learns its looks from those photos.
LOOK at the picture: left the photo, right in red what was water or nothing and is rock now, in green what had been measured."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, near_middle, numpy as np, visitor
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as ni
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree
from shore_lib import Land, Shore
from stamp_lib import front
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "points", "out")]; ap.add_argument("--live", required=True); ap.add_argument("--land", required=True, help="the ground as it was first painted"); ap.add_argument("--low", type=float, default=5, help="degrees: photos that look down on a rock more steeply than that are left out"); ap.add_argument("--from", dest="near", type=float, default=45, help="metres from the photo"); ap.add_argument("--round", dest="wide", type=float, default=12, help="metres from measured rock"); ap.add_argument("--slope", type=float, default=.0016); ap.add_argument("--least", type=float, default=.075); ap.add_argument("--gains"); ap.add_argument("--pic"); ap.add_argument("--show", help="photos for the picture, by their numbers"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args(); t0 = time.time()
E = Shore(a.scene); z = np.load(a.points); z = {f: z[f] for f in z.files}; Q = 2; F, W, H = E.F / Q, E.W // Q, E.H // Q; X, Y = np.meshgrid((np.arange(W) + .5 - W / 2) / F, (np.arange(H) + .5 - H / 2) / F); some = lambda v, k, s=0: v[np.random.default_rng(s).permutation(len(v))[:k]]
A_, nm = f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.land}"; ground = near_middle.painted(A_, nm); g = visitor.load(a.scene, a.live); s_ = np.sort(g["sig"], 1); k_ = (g["opacity"] > .5) & (np.hypot(g["enu"][:, 0], g["enu"][:, 1]) < 40) & (s_[:, 1] > .01); NEAR, NS = g["enu"][k_].astype(np.float64), np.maximum(s_[k_, 1] * 2.2, .03).astype(np.float64); del g
L = Land(A_, nm); B_, cz = 460., 2.; n_ = int(2 * B_ / cz); m = (L.R < B_ - 3) & ~L.wet; th = np.broadcast_to(np.arange(L.cols) / L.cols * 2 * np.pi, L.R.shape); dry_ = np.zeros((n_, n_), np.uint8); dry_[((L.R * np.cos(th))[m] / cz + B_ / cz).astype(int), ((L.R * np.sin(th))[m] / cz + B_ / cz).astype(int)] = 1; ISLE, m = ni.label(cv2.morphologyEx(dry_, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), np.ones((3, 3))); area = np.bincount(ISLE.ravel(), minlength=m + 1) * cz * cz; area[0] = 0; ISLE = (area < 4000)[ISLE]          # rocks in the sea by the painted ground, or no painted land at all; the rest is the mainland
P, SP, over, V = z["p"].astype(np.float64), z["s"].astype(np.float64), E.over(z["p"].astype(np.float64)), z["firm"] & (z["v"] >= 2); ids = [i for i in E.have if os.path.exists(f"{E.D}/shore_mask/{E.names[i]}.png")]


def cast(i, on, step=4):          # what the painted ground shows at these pixels (every fourth, spread to the others): how far off, and whether it's dry
    y, x = np.nonzero(on[step // 2::step, step // 2::step]); y, x = y * step + step // 2, x * step + step // 2; ray = np.stack([X[y, x], Y[y, x], np.ones(len(x))], 1) @ E.R[i]; t = np.full(len(x), 4.); far, dry = np.full(len(x), 1e4), np.zeros(len(x), bool); left = np.arange(len(x))
    while len(left) and t[left[0]] < 1500:
        p = E.C[i] + ray[left] * t[left, None]; h = ground(p[:, 0], p[:, 1]); hit = p[:, 2] < h; far[left[hit]] = t[left[hit]]; dry[left[hit]] = (h - E.sea - p[:, :2] @ E.lean)[hit] > .5; t[left] = t[left] * 1.02; left = left[~hit]
    f, d = np.full((H // step + 1, W // step + 1), 1e4, np.float32), np.zeros((H // step + 1, W // step + 1), np.uint8); f[y // step, x // step] = far; d[y // step, x // step] = dry; up = lambda v: cv2.resize(v, None, fx=step, fy=step, interpolation=cv2.INTER_NEAREST)[:H, :W]; return up(f), up(d) > 0


def drawn(i, P, S, firm, more=None):          # the measured points in this photo, and what of the scene's near ground stands before them
    q = (P - E.C[i]) @ E.R[i].T; ok = (q[:, 2] > 3) & (np.abs(q[:, 0]) < q[:, 2] * (W / 2 / F + .02)) & (np.abs(q[:, 1]) < q[:, 2] * (H / 2 / F + .02)) & firm; j = np.flatnonzero(ok); d, w = front(q[j], S[j] * 1.15, F, W, H); n = (NEAR - E.C[i]) @ E.R[i].T; k = np.flatnonzero((n[:, 2] > .5) & (np.abs(n[:, 0]) < n[:, 2] * (W / 2 / F + .1)) & (np.abs(n[:, 1]) < n[:, 2] * (H / 2 / F + .1))); dn, _ = front(n[k], NS[k], F, W, H); return d, (np.where(w >= 0, j[w], -1) if len(j) else w), cv2.morphologyEx(np.where(dn < 1e8, dn, 1e4).astype(np.float32), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def folk(i):          # where someone stands, or a car (shore_people.py): dark clothes are as dark as rock
    o = np.zeros((H, W), bool)
    for _, _, x0, y0, x1, y1, *_ in E.people.get(E.names[i], []): gx, gy = .3 * (x1 - x0) + 3, .15 * (y1 - y0) + 3; o[max(int((y0 - gy) / Q), 0):max(int((y1 + gy) / Q) + 2, 0), max(int((x0 - gx) / Q), 0):max(int((x1 + gx) / Q) + 2, 0)] = True
    return o


def one(i):
    h = float(E.over(E.C[i][None])[0]); d, w, dn = drawn(i, P, SP, V); known = (w >= 0) & (dn > .8 * d); hit = known & (d > a.near) & (h < np.tan(np.radians(a.low)) * d) & (over[w] > .3)
    if hit.sum() < 150: return None
    c = E.mask(i)[Q // 2::Q, Q // 2::Q][:H, :W]; im = cv2.resize(cv2.GaussianBlur(E.photo(i), (0, 0), .8), (W, H), interpolation=cv2.INTER_AREA); f = (cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), .7) * [.6, 2, 2]).astype(np.float32); core = cv2.erode(hit.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    near_, (iy, ix) = ni.distance_transform_edt(~hit, return_indices=True); at = d[iy, ix]; zone = near_ < a.wide / at * F; before = (dn < .8 * at) | (w >= 0) & (d < .8 * at); far, dry = cast(i, zone & ~hit & ~before); seed = P[w[iy, ix]]; cell = lambda v: ((v + B_) / cz).astype(int).clip(0, n_ - 1); mine = ~dry | (np.abs(far / at - 1) < .15) & ISLE[cell(seed[..., 1]), cell(seed[..., 0])]; ask = zone & ~before & ~core & (mine & ~known | hit) & ~folk(i)
    wet, sky, land = c == 2, c == 1, c == 0; A = f[core & land]; A = A if len(A) > 200 else f[hit]; B = np.concatenate([some(f[sky & ~zone], 700), some(f[wet & ~zone], 1300), some(f[sky & zone], 400), some(f[wet & zone], 900), some(f[land & zone & ~before & dry & (far > 1.3 * at)], 600)]); A = some(A, 3000)
    if len(A) < 100 or len(B) < 300: return None
    # what counts as background but looks like the rock is rock that was taken for water: left out of the lesson
    mu, iv = A.mean(0), np.linalg.inv(np.cov(A.T) + np.eye(3) * 4); B = B[np.sqrt((((B - mu) @ iv) * (B - mu)).sum(1)) > 2.2]
    if len(B) < 200: return None
    n = min(len(A), len(B)); A, B = some(A, n, 1), some(B, n, 2); p = np.zeros((H, W), np.float32); p[ask] = (cKDTree(np.concatenate([A, B])).query(f[ask], k=15)[1] < n).mean(1); p[core] = 1; k = ask | core; p = np.where(k, cv2.blur(p, (3, 3)) / np.maximum(cv2.blur(k.astype(np.float32), (3, 3)), 1e-3), 0); rock = cv2.medianBlur(((p > .5) & k).astype(np.uint8), 5) > 0
    lab, _ = ni.label(rock | hit); keep = np.unique(lab[hit]); rock = np.isin(lab, keep[keep > 0]) & (rock | hit); lab, m_ = ni.label(ni.binary_fill_holes(rock) & ~rock); size = np.bincount(lab.ravel(), minlength=m_ + 1); size[0] = 1 << 30; rock |= size[lab] < 120; new = rock & ~hit & ask
    lab, m_ = ni.label(new); size = np.bincount(lab.ravel(), minlength=m_ + 1); size[0] = 0; new &= size[lab] >= 25; return dict(i=i, w=w, up=np.where(w >= 0, over[w], 99), im=im, hit=hit, new=new, hit0=hit.copy(), new0=new.copy(), d=np.where(hit, d, 0).astype(np.float32), at=at, c=c, p=p, before=before, n=int(new.sum()), wet=int((new & (c != 0)).sum()))


D = E.depths(ids)
with ThreadPoolExecutor(5) as ex: R = [r for r in ex.map(one, ids) if r is not None]
print(f"{len(R)} of {len(ids)} photos see measured rock from low down; {time.time() - t0:.0f} s"); T = sorted(R, key=lambda r: -r["n"]); print("; ".join(f"{E.names[r['i']][4:8]}: {r['hit'].sum()} measured, {r['n']} more are rock, {r['wet']} of them were water or sky" for r in T[:14]))



def carried(r, foot):          # the measured rock's distance carried on over the rest of it: as even as can be, meeting what was measured, and the sea at its foot
    on = r["hit"] | r["new"]; k = np.full(on.shape, -1); k[on] = np.arange(on.sum()); d = np.where(r["hit"], cv2.medianBlur(np.where(r["hit"], r["d"], r["at"]).astype(np.float32), 5), 0); e = [(k[u][m], k[v][m]) for u, v in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])) for m in ((k[u] >= 0) & (k[v] >= 0),)]; i_, j_ = (np.concatenate(v) for v in zip(*e)); n = on.sum(); A = coo_matrix((np.ones(len(i_)), (i_, j_)), (n, n)).tocsr(); A = A + A.T; w = r["hit"][on] * 4.; d[foot > 0] = foot[foot > 0]; w[k[foot > 0]] = 4.; x0 = np.log(r["at"][on]); x, _ = cg(diags(np.asarray(A.sum(1)).ravel() + w + 1e-6) - A, w * np.log(np.maximum(d[on], 1)) + 1e-6 * x0, x0=x0, rtol=1e-6, maxiter=4000); o = np.zeros(on.shape); o[on] = np.exp(x); return np.where(r["hit"], r["d"], o)


def feet(r):          # where a column of rock ends at the water, and how far off the sea is there. The water stands where it stood in that photo at that rock: between two waves it was 80 cm lower at the big rock off Pircas de Amaro than the scene has it, which at 150 m made its foot 25 m nearer
    m = r["hit"] | r["new"]; below = np.zeros_like(m); below[:-3] = (r["c"][3:] == 2) & ~m[3:] & ~r["before"][3:]; foot = m & below & ~np.roll(m, -1, 0) & ~np.roll(m, -2, 0); y, x = np.nonzero(foot); o = np.argsort(x); y, x = y[o], x[o]; i = r["i"]; ray = np.stack([X[y, x], (y + 1.5 - H / 2) / F, np.ones(len(x))], 1) @ E.R[i]; lev = np.full(len(x), np.nan)
    for q, (v, u) in enumerate(zip(y, x)):          # columns in which measured rock comes down nearly to the sea
        w = np.flatnonzero(r["hit"][max(v - 24, 0):v + 1, u])
        if len(w) and r["up"][max(v - 24, 0) + w[-1], u] < 1.3: lev[q] = E.over(E.C[i] + ray[q] * r["d"][max(v - 24, 0) + w[-1], u])
    k = np.flatnonzero(np.isfinite(lev))
    if len(k) < 8: return y, x, np.full(len(x), np.nan), None
    at = np.interp(x, x[k], ni.median_filter(lev[k], 25, mode="nearest")).clip(-2., 1.); t = (at - E.over(E.C[i][None])[0]) / (ray[:, 2] - ray[:, :2] @ E.lean); return y, x, np.where(t > 0, t, np.nan), at


def objections(Q_, i, js):          # how many of the other photos look through each place: at the sky, at water though it stands 1.5 m over it, or at something measured farther off
    o = np.zeros(len(Q_), np.int32); yes = np.zeros(len(Q_), np.int32); up = E.over(Q_)
    for j in js:
        if j == i: continue
        x = (Q_ - E.C[j]) @ E.R[j].T; v = np.flatnonzero(x[:, 2] > 3); u_, v_ = (x[v, 0] / x[v, 2] * E.F + E.W / 2).astype(int), (x[v, 1] / x[v, 2] * E.F + E.H / 2).astype(int); ok = (u_ >= 6) & (v_ >= 6) & (u_ < E.W - 6) & (v_ < E.H - 6); v, u_, v_ = v[ok], u_[ok], v_[ok]
        if not len(v): continue
        m = M[j][v_, u_]; e = D[j][v_, u_]; o[v] += SURE[j][v_, u_] & ((m == 1) | (m == 2) & (up[v] > 1.5)) | (m == 0) & (e > 1.06 * x[v, 2]); yes[v] += (m == 0) & ~((e > 0) & (np.abs(e / x[v, 2] - 1) > .06))
    return o, yes


# the masks first: every photo's own, then what they say of each other's
def mend(r):
    m = E.mask(r["i"]); big = cv2.resize(r["new"].astype(np.uint8), (E.W, E.H), interpolation=cv2.INTER_NEAREST); big = cv2.morphologyEx(big, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0; new = m.copy(); new[big & (m != 0)] = 0; lab, st = cv2.connectedComponentsWithStats((new == 2).astype(np.uint8), connectivity=8)[1:3]; new[(st[:, 4] < 60)[lab] & (new == 2)] = 0; return r["i"], new


M = {i: E.mask(i) for i in ids}; M.update(dict(map(mend, R))); SURE = {i: cv2.erode((M[i] != 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0 for i in ids}; got = []
side_ = lambda q: a.least * 2 ** (np.round(np.log2(np.maximum(a.slope * np.hypot(q[:, 0], q[:, 1]), a.least) / a.least) * 2).clip(0) / 2)
for r in T:
    i = r["i"]
    if r["n"] < 40: continue
    if got:          # what an earlier photo gave already isn't given twice
        G_ = np.concatenate([q[0] for q in got]); S_ = np.concatenate([q[3] for q in got]); d2, w2, _ = drawn(i, G_, S_, np.ones(len(G_), bool)); had = (w2 >= 0) & (np.abs(d2 / np.maximum(r["at"], 1) - 1) < .2); r["d"] = np.where(had & ~r["hit"], d2, r["d"]).astype(np.float32); r["hit"] = r["hit"] | had & (r["new"] | r["hit"]); r["new"] = r["new"] & ~had
        lab, m_ = ni.label(r["new"]); size = np.bincount(lab.ravel(), minlength=m_ + 1); size[0] = 0; r["new"] &= size[lab] >= 25
        if r["new"].sum() < 40: continue
    y, x, t, level = feet(r); plain = carried(r, np.zeros((H, W))); ok = (level is not None) & np.isfinite(t) & r["new"][y, x] & (t > .8 * plain[y, x]) & (t < 1.06 * plain[y, x]); foot = np.zeros((H, W)); foot[y[ok], x[ok]] = t[ok]
    if ok.sum() > 6: o = np.argsort(x[ok]); xs, ts = x[ok][o], t[ok][o]; ts = ni.median_filter(ts, 9, mode="nearest"); foot[y[ok][o], xs] = ts          # (one pixel up or down is six metres at 150: what most round it say)
    dep = carried(r, foot); lab, m_ = ni.label(r["new"], np.ones((3, 3))); note = []; low = [j for j in ids if j != i and E.over(E.C[j][None])[0] < np.tan(np.radians(a.low + 1)) * np.median(r["at"][r["new"]])]; high = [j for j in ids if j != i and j not in low]; K_ = z["k"]; had_ = r["hit0"] & (r["w"] >= 0); tone = np.median(K_[r["w"][had_]].astype(np.float32) - r["im"][had_][:, ::-1].astype(np.float32), 0).clip(-40, 40)
    for l in range(1, m_ + 1):
        yy, xx = np.nonzero(lab == l); dl = dep[yy, xx]; ray = np.stack([X[yy, xx], Y[yy, xx], np.ones(len(xx))], 1) @ E.R[i]; k = some(np.arange(len(xx)), 1500); best = (0, 1.)
        if not (foot[yy, xx] > 0).any():          # nothing says how far it is but its neighbours: a little nearer or farther if more photos can live with it there
            for g_ in (1, .98, 1.02, .96, 1.04, .94, 1.06):
                o, yes = objections(E.C[i] + ray[k] * (dl[k] * g_)[:, None], i, ids); c_ = (o >= 1).mean() + .4 * (o >= 2).mean() - .1 * (yes >= 1).mean() + .6 * abs(g_ - 1)
                if g_ == 1 or c_ < best[0] - 1e-6: best = (c_, g_)
        sub = np.stack(np.meshgrid([-1 / 3, 0, 1 / 3], [-1 / 3, 0, 1 / 3], indexing="ij"), -1).reshape(-1, 2); yf, xf = (yy[:, None] + sub[:, 0]).ravel(), (xx[:, None] + sub[:, 1]).ravel(); on_ = (r["hit"] | r["new"]).astype(np.float64); y0, y1, x0, x1 = max(yy.min() - 3, 0), yy.max() + 4, max(xx.min() - 3, 0), xx.max() + 4; w_ = on_[y0:y1, x0:x1]; at_ = [yf - y0, xf - x0]; ip = lambda v: ni.map_coordinates(v * w_, at_, order=1, mode="nearest") / np.maximum(ni.map_coordinates(w_, at_, order=1, mode="nearest"), 1e-6)          # (nine points a pixel: where the surface runs away from the photo its rows lie metres apart)
        dl = ip(dep[y0:y1, x0:x1]); im_ = np.stack([ip(r["im"][y0:y1, x0:x1, c].astype(np.float64)) for c in range(3)], 1); ray = np.stack([(xf + .5 - W / 2) / F, (yf + .5 - H / 2) / F, np.ones(len(xf))], 1) @ E.R[i]; q3 = E.C[i] + ray * (dl * best[1])[:, None]; (o, yes), (oh, yh) = objections(q3, i, low), objections(q3, i, high); isle = ISLE[((q3[:, 1] + B_) / cz).astype(int).clip(0, n_ - 1), ((q3[:, 0] + B_) / cz).astype(int).clip(0, n_ - 1)]; bad = (o >= 2) | (o > yes) | np.where(isle, oh >= 5, oh >= 2) & (oh > yh) & (yes < 2); ok = ~bad & (E.over(q3) > -.1); note.append((len(xx), int(np.median(dl)), int((foot[yy, xx] > 0).sum()), best[1], round(float(bad.mean()), 2), round(float(((o >= 2) | (o > yes)).mean()), 2)))          # (what the photos from low down show counts for more: they stand where visitors do)
        if ok.sum() < 20: continue
        col = (im_[:, ::-1].astype(np.float32) + tone).clip(0, 255)[ok]; nn = -ray[ok] / np.linalg.norm(ray[ok], axis=1, keepdims=True); got.append((q3[ok], col, nn, side_(q3[ok]), (1 + yes[ok]).clip(1, 128)))
    note.sort(reverse=True); print(f"  {E.names[i][4:8]}: the water at the feet {'unknown' if level is None else f'{level.min():+.1f} to {level.max():+.1f} m'}; colours {tone.round().astype(int)}; pieces (pixels, metres off, feet in the water, nearer or farther, dropped, of it by low photos): {note[:4]}")
if got:
    p, k, n, s, v = (np.concatenate([q[j] for q in got]).astype(np.float64) for j in range(5)); lev = np.round(np.log2(s / a.least) * 2).astype(np.int64); h = np.concatenate([np.floor(p / s[:, None]).astype(np.int64), lev[:, None]], 1); _, inv, c = np.unique(h, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); mean = lambda u: np.stack([np.bincount(inv, u[:, j]) for j in range(3)], 1) / c[:, None]; new = dict(p=mean(p), k=mean(k), n=mean(n), c=np.full(len(c), 6), s=np.bincount(inv, s) / c, v=np.maximum(np.bincount(inv, v) / c, 1).round(), firm=np.ones(len(c), bool)); new["n"] /= np.linalg.norm(new["n"], axis=1, keepdims=True); far = np.hypot(new["p"][:, 0], new["p"][:, 1]); print(f"{len(c):,} points added to {len(P):,}: " + ", ".join(f"{lo}-{hi} m {((far >= lo) & (far < hi)).sum():,}" for lo, hi in ((20, 60), (60, 100), (100, 150), (150, 200), (200, 300), (300, 450))) + f"; {time.time() - t0:.0f} s")
    if not a.dry: np.savez(a.out, **{f: np.concatenate([z[f], new[f].astype(z[f].dtype)]) for f in z}); [cv2.imwrite(f"{E.D}/shore_mask/{E.names[r['i']]}.png", M[r["i"]]) for r in R]
    elif a.out.endswith("try.npz"): np.savez(a.out, **{f: np.concatenate([z[f], new[f].astype(z[f].dtype)]) for f in z})
elif not a.dry and a.out != a.points: np.savez(a.out, **z)
if a.pic and T:
    O = []; T = [r for r in T if any(q in E.names[r["i"]] for q in a.show.split(","))] if a.show else T[:8]
    for r in T:
        o = r["im"].copy(); r = {**r, "hit": r["hit0"], "new": r["new0"]}; o[r["hit"]] = o[r["hit"]] * .7 + np.array([60, 200, 60]) * .3; o[r["new"]] = o[r["new"]] * .5 + np.array([0, 0, 255]) * .5; y, x = np.nonzero(r["hit"] | r["new"]); y0, y1, x0, x1 = max(y.min() - 20, 0), min(y.max() + 20, H), max(x.min() - 20, 0), min(x.max() + 20, W); t = np.hstack([r["im"][y0:y1, x0:x1], o[y0:y1, x0:x1]]); t = cv2.resize(t, (1800, int(1800 * t.shape[0] / t.shape[1])), interpolation=cv2.INTER_AREA); cv2.putText(t, E.names[r["i"]][4:8], (10, 30), 0, 1, (255, 255, 255), 3); O.append(t)
    cv2.imwrite(a.pic, np.vstack(O), [1, 88])

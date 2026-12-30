"""shore_water.py <scene> <land version> [--tone tone.npz] [--gains f] [--reach 450] [--most 12] [--pic out.jpg]
Paints the sea near a site anew, on the version's own ground (shore_carve.py), from as few photos as will do: no two photos show the same wave, and surf put together from dozens of them (surround_paint.py) came out as patches with
grey seams. A photo may paint where shore_mask.py says it shows water, or a rock so low that it lies flat in the picture. Of the photos that see a stretch, those that see it from a visitor's side and finely count; a few are chosen so that
each paints a wide stretch; their joins are blended by scales (broad tones over many metres, single waves over a few). What no photo saw is filled with pieces of sea from beside it (made up, then, but at their true size). From above the sea looks the same as from the ground: both pictures get it.
The wet slope of a beach that shore_carve.py led down to the sea (its `ramp`) is painted along with it, from the same photos: gravel or foam, whatever they show there. Nobody is painted: where someone stood or swam in a photo it paints nothing (shore_people.py's boxes and sea_people.py's;
two people at the water's edge lay in the sea off Pirca Las Locitas). Where there is no sea at all it only gives steep painted ground behind the new splats its broad colours (--under, --rock): what shows through a gap in them is plain rock colour then, not a picture pulled into streaks."""
import argparse, json, math, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numba as nb, numpy as np, visitor
from concurrent.futures import ThreadPoolExecutor
from shore_lib import Shore, Land
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "ver")]; ap.add_argument("--gains", help="photo_gains.py's, instead of the exposures the rest of the sea was painted with"); ap.add_argument("--reach", type=float, default=450); ap.add_argument("--edge", type=float, default=50, help="metres before --reach over which the old picture comes back"); ap.add_argument("--from", dest="near", type=float, default=22); ap.add_argument("--most", type=int, default=12, help="photos at most"); ap.add_argument("--price", type=float, default=.012, help="what one photo more must save, of the whole"); ap.add_argument("--eye", type=float, default=9); ap.add_argument("--flat", type=float, default=.9, help="rocks up to so many metres over the sea are painted flat"); ap.add_argument("--hidden", type=float, default=4, help="metres: ground as low as the sea that isn't water, so far from any, and where no photo shows water, stays ground (0: it becomes sea, as before 28 Dec 2026)"); ap.add_argument("--drop", default=""); ap.add_argument("--under", help="the shore rocks' points: behind them the painted ground shows only through gaps, and steep parts get their broad colour, darker, instead of a picture pulled long"); ap.add_argument("--beside", help="the near ground's points (near_ground.py's b.npz): what they hide of a beach's slope"); ap.add_argument("--rock", help="the trained shore rocks (.splat): steep painted ground near them takes their colours, not those of the surf that was painted on it"); ap.add_argument("--dark", type=float, default=.62); ap.add_argument("--pic"); a = ap.parse_args(); t0 = time.time()
E = Shore(a.scene); SWIM = json.load(open(f"{E.D}/sea_people.json")) if os.path.exists(f"{E.D}/sea_people.json") else {}; A = f"{visitor.WORK}/env2/app"; name = f"{visitor.site(a.scene)}_land_{a.ver}"; L = Land(A, name); inn, cols = L.inner, L.cols; T = cv2.imread(f"{A}/{name}_land.webp"); H, W = T.shape[:2]; dec = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4); enc = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - .055)
no = {q if q.endswith("JPG") else f"DJI_{q}.JPG" for q in a.drop.split(",") if q}; G = {n: g for n, g in zip(E.names, np.load(f"{E.D}/tone.npz")["gain"].astype(float))}
if a.gains: g = json.load(open(a.gains)); G = dict(zip(g["names"], g["rgb"]))
row = L.row.copy(); row[:inn + 1] = np.linspace(-1e-3, 0, inn + 1)[:, None]; top = int(np.ceil(max(np.interp(a.reach, L.R[inn:, c], row[inn:, c]) for c in range(cols)) * H)) + 2; top = min(top, H)


@nb.njit(parallel=True, cache=True)
def fields(row, R, V, H, W, top, inn, q):          # a per-vertex field (V) and the distance (R) at the middles of q x q texels, straight between vertices
    rows, cols = R.shape; h, w = top // q, W // q; r_ = np.zeros((h, w), np.float32); v_ = np.zeros((h, w), np.float32)
    for x in nb.prange(w):
        g = (x * q + q / 2) / W * cols; c0 = int(g) % cols; c1 = (c0 + 1) % cols; f = g - int(g)
        for c, wt in ((c0, 1 - f), (c1, f)):
            k = inn
            for y in range(h):
                t = (y * q + q / 2) / H
                while k < rows - 2 and row[k + 1, c] < t: k += 1
                d = row[k + 1, c] - row[k, c]; s = min(max((t - row[k, c]) / d, 0.), 1.) if d > 1e-9 else 0.; r_[y, x] += wt * (R[k, c] * (1 - s) + R[k + 1, c] * s); v_[y, x] += wt * (V[k, c] * (1 - s) + V[k + 1, c] * s)
    return r_, v_


th = np.arange(cols) / cols * 2 * np.pi; over = L.Z - (E.sea + L.R * np.sin(th) * E.lean[0] + L.R * np.cos(th) * E.lean[1])          # each vertex's height over the sea
ramp = np.zeros(L.Z.shape); f_ = f"{E.D}/shore_carve.npz"
if os.path.exists(f_):
    z_ = np.load(f_)
    if "ramp" in z_.files and z_["ramp"].shape == L.Z[inn:].shape: ramp[inn:] = z_["ramp"] & (over[inn:] > 0)
def ground(q):          # (the wet slope of a beach counts as sea, at its own height)
    r, o = fields(row, L.R, over, H, W, top, inn, q); b = (np.arange(W // q) + .5) * q / W * 2 * np.pi; e, n = r * np.sin(b), r * np.cos(b); s = fields(row, L.R, ramp, H, W, top, inn, q)[1] > .5 if ramp.any() else np.zeros(r.shape, bool); return r, np.where(s, 0, o), np.stack([e, n, E.sea + e * E.lean[0] + n * E.lean[1] + np.where(s, o, 0)], -1).astype(np.float64), s
Q = 8; r8, o8, X8, s8 = ground(Q); zone = (o8 < .35) & ((r8 > a.near) | s8) & (r8 < a.reach); print(f"the sea within {a.reach:g} m: {zone.mean():.0%} of {W} x {top} texels; {time.time() - t0:.0f} s")
ids = [i for i in E.have if os.path.exists(f"{E.D}/shore_mask/{E.names[i]}.png") and E.names[i] not in no]; Z = E.depths(ids)


def may(i):          # where this photo may paint: water, and what lies low in it
    m, d = E.mask(i), Z[i]; k = lambda n: np.ones((n, n), np.uint8); P = np.stack([E.X * d, E.Y * d, d], -1).astype(np.float64) @ E.R[i] + E.C[i]; up = E.over(P); low = (m == 0) & (d > 0) & (np.abs(up) < a.flat); ray = np.stack([E.X, E.Y, np.ones_like(E.X)], -1) @ E.R[i]; g = ray[..., 2] - ray[..., :2] @ E.lean; t = np.where(g < -1e-6, (E.C[i][2] - E.sea - E.C[i][:2] @ E.lean) / np.maximum(-g, 1e-6), 1e9)
    low &= np.abs(d - t) < .05 * t; low = cv2.morphologyEx(low.astype(np.uint8), cv2.MORPH_OPEN, k(3)); n, lab, st, _ = cv2.connectedComponentsWithStats((m == 0).astype(np.uint8), connectivity=8); lone = np.flatnonzero((st[:, 4] < 6000) & (st[:, 3] * np.interp(st[:, 1] + st[:, 3] / 2, np.arange(E.H), np.median(np.minimum(t, 1e4), 1)) / E.F < 1.6)); lone = np.isin(lab, lone[lone > 0])          # (a small rock by itself, hardly higher than a metre and a half)
    ok = ((m == 2) | (low > 0) | lone).astype(np.uint8); ok = cv2.erode(ok, k(5)); ok[:6] = ok[-6:] = 0; ok[:, :6] = ok[:, -6:] = 0; full = (m != 1).astype(np.uint8)
    for what, _, x0, y0, x1, y1, *_ in E.people.get(E.names[i], []) + SWIM.get(E.names[i], []): gx, gy = (1, 1) if what == "swimmer" else (.4 * (x1 - x0) + 4, .25 * (y1 - y0) + 4); b = slice(max(int(y0 - gy), 0), max(int(y1 + gy) + 1, 0)), slice(max(int(x0 - gx), 0), max(int(x1 + gx) + 1, 0)); ok[b] = 0; full[b] = 0
    return np.stack([ok, full])          # (full: what may paint a beach's wet slope: all but sky and people, if nothing stands before it)


def shows(i, v, u, z, s):          # whether the photo may paint there: s, on a wet slope
    o = OK[i][0][v, u] > 0
    if s.any(): d = Z[i][v, u]; o = np.where(s, (OK[i][1][v, u] > 0) & ((d <= 0) | (d > z * .97 - .2)), o)
    return o


with ThreadPoolExecutor(6) as ex: OK = dict(zip(ids, ex.map(may, ids)))


@nb.njit(parallel=True, cache=True)
def behind(p, c, Hh, C, R):          # does the ground stand between the camera and each place
    o = np.zeros(len(p), nb.boolean); n = Hh.shape[0]
    for i in nb.prange(len(p)):
        d = np.sqrt((p[i, 0] - c[0]) ** 2 + (p[i, 1] - c[1]) ** 2 + (p[i, 2] - c[2]) ** 2)
        for k in range(1, int(d / .25)):
            f = k * .25 / d
            if (1 - f) * d < 1: break
            y, x = int((c[1] + (p[i, 1] - c[1]) * f + R) / C), int((c[0] + (p[i, 0] - c[0]) * f + R) / C)
            if 0 <= x < n and 0 <= y < n and Hh[y, x] > c[2] + (p[i, 2] - c[2]) * f + .05: o[i] = True; break
    return o


def crest(C=.25, R=80.):          # the ground as it stands, from above: the sheet, and what was measured on it
    n = int(2 * R / C); g = (np.arange(n) + .5) * C - R; e, n_ = np.meshgrid(g, g); r = np.hypot(e, n_); c = (np.arctan2(e, n_) / (2 * np.pi) % 1 * cols).astype(int) % cols; o = np.zeros((n, n))
    for k in range(cols): m = c == k; o[m] = np.interp(r[m], L.R[:, k], L.Z[:, k])
    for f in (a.beside, a.under):
        if not f: continue
        q = np.load(f)["p"].astype(np.float64); y, x = ((q[:, 1] + R) / C).astype(int), ((q[:, 0] + R) / C).astype(int); k = (y >= 0) & (x >= 0) & (y < n) & (x < n) & (np.abs(q[:, :2]) < R).all(1); np.maximum.at(o, (y[k], x[k]), q[k, 2] - .1)
    return o, C, R
def at(X, i):          # where on the photo (camera units), how far
    x = (X - E.C[i]) @ E.R[i].T; z = x[..., 2]; g = np.maximum(z, 1e-3); return x[..., 0] / g, x[..., 1] / g, z


S_ = np.zeros(zone.shape + (len(ids),), np.float32); cz = X8[zone]; sz = s8[zone]; fine = np.full((int(sz.sum()), len(ids)), np.inf, np.float32); rim = np.zeros_like(fine); eye = cz - np.array([0, 0, a.eye]); eye /= np.linalg.norm(eye, axis=1, keepdims=True)
for k, i in enumerate(ids):
    x, y, z = at(cz, i); u, v = x * E.F + E.W / 2, y * E.F + E.H / 2; ok = (z > 3) & (u >= 1) & (v >= 1) & (u < E.W - 1) & (v < E.H - 1); see = np.zeros(len(cz)); see[ok] = shows(i, v[ok].astype(int), u[ok].astype(int), z[ok], sz[ok]); l = cz - E.C[i]; dist = np.linalg.norm(l, axis=1); l /= dist[:, None]; ang = np.degrees(np.arccos((l * eye).sum(1).clip(-1, 1))); low_ = np.maximum(0, -np.log2(np.maximum(np.abs(l[:, 2]) / np.maximum(np.abs(eye[:, 2]), .02), .05))); c = 1.2 * (ang / 25) ** 2 + .35 * low_ + .3 * np.maximum(0, np.log2(dist / np.maximum(np.hypot(cz[:, 0], cz[:, 1]), 20))) + .8 * np.maximum(0, .12 - np.minimum(np.minimum(u / E.W, 1 - u / E.W), np.minimum(v / E.H, 1 - v / E.H))) / .12; S_[zone, k] = np.where(see > 0, np.minimum(c, 9), 12)
    if sz.any(): TOP = TOP if k else crest(); see[np.flatnonzero(sz)[behind(cz[sz], E.C[i], *TOP)]] = 0; fine[:, k] = np.where(see[sz] > 0, dist[sz] / np.maximum(np.abs(l[sz, 2]), .02), np.inf); rim[:, k] = np.maximum(0, .06 - np.minimum(np.minimum(u / E.W, 1 - u / E.W), np.minimum(v / E.H, 1 - v / E.H))[sz]) / .06
if sz.any():          # a beach's slope: from the photo that shows its gravel finest, not from the one that looks at it as a visitor does; and only from those that see over the beach's crest. (Most see the slope hidden behind it: the pebbles in front of the crest were laid on it, pulled into streaks metres long.)
    q = np.where(zone)[0][sz], np.where(zone)[1][sz]; S_[q] = np.where(np.isfinite(fine), np.minimum(1.6 * np.log2(np.maximum(fine / np.maximum(fine.min(1, keepdims=True), 1e-3), 1)) + rim, 9), 12)
S_[~zone] = 12; seen = S_.min(-1) < 11; print(f"some photo shows {seen[zone].mean():.0%} of it; {time.time() - t0:.0f} s"); kept = np.zeros(zone.shape, bool)
if a.hidden:          # ground hidden behind a crest lies as low as the lines of sight allow, the sea's level at the lowest: it isn't sea for that. (Behind the hill of Pirca del Chango Amaro 25,000 m2 of it; the flat where grass grows by the cove got the pebbles and the glitter of the shore beside it, in stripes)
    q = zone & ~s8 & ~seen & (fields(row, L.R, L.wet.astype(np.float64), H, W, top, inn, Q)[1] < .5); far_ = zone & ~q
    if q.any() and far_.any():
        from scipy.spatial import cKDTree
        kept[q] = cKDTree(X8[far_][:, :2]).query(X8[q][:, :2], distance_upper_bound=a.hidden, workers=6)[0] > a.hidden; zone &= ~kept; S_[~zone] = 12; sz = s8[zone]; b_ = np.gradient(r8, axis=0) * r8 * 2 * np.pi / r8.shape[1]; print(f"hidden ground as low as the sea, and no photo shows water there: {b_[kept].sum():,.0f} m2 stay ground")
# few photos: each next one is the one that saves most
C_ = S_[zone].copy(); C_[sz] = 12; best = np.full(len(C_), 12., np.float32); use = []
while zone.any() and len(use) < a.most:          # (a place without a sea, Ña María: nothing to paint, but the steep ground behind the new splats below still gets its broad colours)
    gain = np.maximum(best[:, None] - C_, 0).sum(0); k = int(gain.argmax())
    if use and gain[k] < a.price * 12 * len(C_) * .25: break
    use.append(k); best = np.minimum(best, C_[:, k])
sea_only = len(use)
if sz.any():          # and a few more for the slope alone
    R_ = S_[zone][sz]; best_ = R_[:, use].min(1) if use else np.full(len(R_), 12., np.float32)
    while len(use) < sea_only + 5:
        gain = np.maximum(best_[:, None] - R_, 0).sum(0); k = int(gain.argmax())
        if k in use or gain[k] < .12 * len(R_): break
        use.append(k); best_ = np.minimum(best_, R_[:, k])
    slope = cv2.dilate(s8.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    for k in use[sea_only:]: S_[~slope, k] = 12
    print("the beach's slope:", f"{len(R_)} cells; for it alone", " ".join(E.names[ids[k]][4:8] for k in use[sea_only:]) or "none")
print("photos:", " ".join(E.names[ids[k]][4:8] for k in use), f"; what they leave open {((best > 11) & seen[zone]).mean():.1%}"); wrap = lambda v, n: np.concatenate([v[:, -n:], v, v[:, :n]], 1); soft = lambda v, s: (lambda n: cv2.GaussianBlur(wrap(v, n), (0, 0), s)[:, n:-n])(int(4 * s) + 1)
if not use: lab = np.full(zone.shape, -1)
else:
    U = S_[..., use]; av = (U < 11).astype(np.float32); sm = np.stack([soft(np.where(av[..., k] > 0, U[..., k], 0), 5) / np.maximum(soft(av[..., k], 5), 1e-2) for k in range(len(use))], -1); lab = np.where(av > 0, sm, 99).argmin(-1); lab[av.max(-1) == 0] = -1
    for _ in range(6):          # (single cells go with those round them, where that photo shows them too)
        n_ = np.stack([soft((lab == k).astype(np.float32), 2.) for k in range(len(use))], -1); n_[av == 0] = -1; l2 = n_.argmax(-1); lab = np.where(lab >= 0, l2, -1)
    print("each paints:", " ".join(f"{(lab == k).sum() / max((lab >= 0).sum(), 1):.0%}" for k in range(len(use))))
_, o1, X1, s1 = ground(1); r1 = np.hypot(X1[..., 0], X1[..., 1]); wet = (o1 < .3) & ((r1 > a.near) | s1) & (r1 < a.reach); LV = 6; k_ = cv2.resize(wrap(kept.astype(np.float32), 2), ((W // Q + 4) * Q, top // Q * Q), interpolation=cv2.INTER_LINEAR)[:, 2 * Q:-2 * Q] > .5; wet[:len(k_)] &= ~k_; h_ = int(np.ceil(top / 2 ** LV)) * 2 ** LV; PAD = 2 ** (LV + 2)


def pyramid(im, m):          # broad to fine; where the photo shows nothing, what lies round it carried on
    f, w = [im * m[..., None]], [m]
    for _ in range(LV + 3): f.append(cv2.pyrDown(f[-1])); w.append(cv2.pyrDown(w[-1]))
    o = f[-1] / np.maximum(w[-1], 1e-6)[..., None]
    for k in range(LV + 2, -1, -1): o = cv2.pyrUp(o, dstsize=f[k].shape[1::-1]); t = np.clip(w[k], 0, 1)[..., None]; o = o * (1 - t) + f[k] / np.maximum(w[k], 1e-6)[..., None] * t
    P = []; g = o
    for _ in range(LV): d = cv2.pyrDown(g); P.append(g - cv2.pyrUp(d, dstsize=g.shape[1::-1])); g = d
    return P + [g]


def paint(i):          # the photo laid out on the sea
    x, y, z = at(X1, i); u, v = x * E.F + E.W / 2, y * E.F + E.H / 2; ok = wet & (z > 3) & (u > 2) & (v > 2) & (u < E.W - 3) & (v < E.H - 3); s = np.zeros(wet.shape, np.float32); s[ok] = shows(i, v[ok].astype(int), u[ok].astype(int), z[ok], s1[ok]); im = cv2.imread(os.path.join(str(E.c["photos"]), E.names[i])); im = cv2.GaussianBlur(im, (0, 0), .7); fx, fy, ox, oy, k1, k2, p1, p2 = E.c["orig"][i]; x, y = np.clip(x, -1.2, 1.2), np.clip(y, -1.2, 1.2); r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2; uu = fx * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + ox - .5; vv = fy * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + oy - .5
    o = cv2.remap(im, uu.astype(np.float32), vv.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[..., ::-1]; b = o[s > 0].astype(np.float64) / 255; out = np.zeros(o.shape, np.float32)
    l = dec(b) * np.array(G.get(E.names[i], [1, 1, 1]))
    out[s > 0] = enc(l).clip(0, 3) * 255
    if max(G.get(E.names[i], [1, 1, 1])) > 1.05:          # a photo against the sun is dark, and was made up to 2.6 times as bright to go with the others: glittering water became a white hole (the cove of Pirca del Chango Amaro). Broad tones over 205 rise ever less, to 240 at most; what is finer keeps its contrast
        m = (s > 0).astype(np.float32); f = lambda v: cv2.GaussianBlur(wrap(v, 100), (0, 0), 24)[:, 100:-100]; b_ = f(out.mean(-1) * m) / np.maximum(f(m), 1e-3); out += (np.where(b_ > 205, 205 + 35 * (1 - np.exp(-(b_ - 205) / 35)) - b_, 0) * m)[..., None]
    return out.clip(0, 306), s


big = lambda v: np.concatenate([v, np.zeros((h_ - top,) + v.shape[1:], v.dtype)]) if h_ > top else v; up = lambda m: cv2.resize(wrap(m.astype(np.float32), 2), ((W // Q + 4) * Q, top // Q * Q), interpolation=cv2.INTER_LINEAR)[:, 2 * Q:-2 * Q]; SUM = None; ANY = np.zeros(wet.shape, np.float32)
for k, kk in enumerate(use):
    if not (lab == k).any(): continue
    im, s = paint(ids[kk]); m = np.zeros(wet.shape, np.float32); t = up(lab == k); m[:t.shape[0]] = t; m *= s; ANY = np.maximum(ANY, s); P = pyramid(wrap(big(im), PAD), wrap(big(s), PAD)); M = [wrap(big(m), PAD)]
    for _ in range(LV): M.append(cv2.pyrDown(M[-1]))
    if SUM is None: SUM = [np.zeros_like(p) for p in P]; WT = [np.zeros_like(q) for q in M]
    for j in range(LV + 1): SUM[j] += P[j] * M[j][..., None]; WT[j] += M[j]
    print(f"  {E.names[ids[kk]][4:8]} painted; {time.time() - t0:.0f} s", flush=True)
if SUM is None: o = np.zeros((top, W, 3), np.float32); hole = np.zeros((top, W), bool); print("no sea here to paint")
else:
    hole = WT[0] < .02          # what none of them shows: from round it, coarse to fine
    o = SUM[LV] / np.maximum(WT[LV], 1e-3)[..., None]; bad = WT[LV] < .02
    if bad.any(): from scipy.ndimage import distance_transform_edt; o = o[tuple(distance_transform_edt(bad, return_distances=False, return_indices=True))]
    for j in range(LV - 1, -1, -1): o = cv2.pyrUp(o, dstsize=SUM[j].shape[1::-1]) + SUM[j] / np.maximum(WT[j], .05)[..., None] * np.clip(WT[j] / .05, 0, 1)[..., None]
    o = o[:top, PAD:-PAD]; hole = hole[:top, PAD:-PAD]; print(f"no photo shows {(hole & wet).sum() / wet.sum():.1%} of it: from round it; {time.time() - t0:.0f} s")
hw = hole & wet
if (hw & s1).any():          # of a beach's slope: the gravel beside it, mirrored
    from scipy.ndimage import distance_transform_edt
    known, want = wrap(s1 & wet & ~hole, 400), wrap(hw & s1, 400)
    if known.any():
        y_, x_ = distance_transform_edt(~known, return_distances=False, return_indices=True); y, x = np.nonzero(want); b, c = y_[y, x], x_[y, x]; y2, x2 = (2 * b - y).clip(0, known.shape[0] - 1), (2 * c - x).clip(0, known.shape[1] - 1); k = known[y2, x2]; y2, x2 = np.where(k, y2, b), np.where(k, x2, c); v = wrap(o, 400); v[y, x] = v[y2, x2]; seam = cv2.GaussianBlur(want.astype(np.float32), (0, 0), 1.5)[..., None] * want[..., None]; v = v * (1 - .5 * seam) + cv2.GaussianBlur(v, (0, 0), 1.) * .5 * seam; o = v[:, 400:-400]; print(f"{(hw & s1).sum() / max((s1 & wet).sum(), 1):.0%} of the beach's slope is in no photo's sight: the gravel beside it, mirrored"); hw &= ~s1


@nb.njit(parallel=True, cache=True)
def rows_at(r1, b, r):          # how far down the picture a distance lies, on its bearing
    out = np.empty(r.shape, np.float32); h, w = r1.shape
    for y in nb.prange(r.shape[0]):
        for x in range(r.shape[1]):
            c = int(b[y, x] + .5) % w; lo, hi = 0, h - 1
            if r[y, x] <= r1[0, c] or r[y, x] >= r1[h - 1, c]: out[y, x] = -9; continue
            while hi - lo > 1:
                m = (lo + hi) // 2
                if r1[m, c] <= r[y, x]: lo = m
                else: hi = m
            out[y, x] = lo + (r[y, x] - r1[lo, c]) / max(r1[hi, c] - r1[lo, c], 1e-6)
    return out


def borrow(o, see, hw, px=.1, q=4, s=18, step=11, B=190.):          # sea that no photo shows (behind a rock, mostly), from pieces of sea that one does, at their true size: each piece the one whose rim goes best with what is there. Mirrored, as before, the surf ran down between the rocks in long streaks
    B = min(a.reach, B); n = int(2 * B / px) // q * q; g = ((np.arange(n) + .5) * px - n * px / 2).astype(np.float32); EE, NN = np.meshgrid(g, -g); b = (np.arctan2(EE, NN) / (2 * np.pi) % 1).astype(np.float32) * W - .5; y = rows_at(r1.astype(np.float32), b, np.hypot(EE, NN)); P = 3; b += P
    get = lambda v, how: cv2.remap(wrap(v, P), b, y, how, borderMode=cv2.BORDER_CONSTANT, borderValue=0); F = get(o.astype(np.float32), cv2.INTER_LINEAR); V, U = get(see.astype(np.float32), cv2.INTER_NEAREST) > 0, get(hw.astype(np.float32), cv2.INTER_NEAREST) > 0; V &= ~U; F[~V] = 0
    rock = V & ((F.sum(-1) < 190) | ((F[..., 2] - F[..., 0] < 14) & (F.mean(-1) < 85))); far = px > .2          # (a piece with a stone or a bird in it comes last: the same three stood in the sea forty times over, in a grid)
    if far and V.any(): l_ = F.mean(-1).astype(np.float32); rock |= V & (cv2.morphologyEx(l_, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) - l_ > 28) & (l_ < np.median(l_[V][::17]) - 22)
    small = lambda v: cv2.resize(v.astype(np.float32), (n // q, n // q), interpolation=cv2.INTER_AREA); v4 = small(V); M4 = small(F) / np.maximum(v4, 1e-3)[..., None]; V4 = v4 > .6; U4 = (small(U) > .02); dark = small(rock) / np.maximum(v4, 1e-3); S = F.copy(); C4 = np.where(V4[..., None], M4, 0).astype(np.float32); K4 = V4.copy(); N = n // q; box = lambda v: cv2.boxFilter(v.astype(np.float32), -1, (s, s), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT); okV = box(V4) > .985; okV[N - s:] = 0; okV[:, N - s:] = 0; dk = box(dark); often = np.zeros((N, N), np.float32); rng = np.random.default_rng(3)
    lead = (s - step) // 2; tiles = [(i, j) for i in range(0, N - s, step) for j in range(0, N - s, step) if U4[i + lead:i + lead + step, j + lead:j + lead + step].any()]; T = np.array(tiles); left = np.ones(len(T), bool); print(f"{U4.sum() * (px * q) ** 2:,.0f} m2 of it in {len(T)} pieces from elsewhere", flush=True); done = np.zeros((n, n), bool); used = 0
    share = np.array([K4[i:i + s, j:j + s].mean() for i, j in T]) if len(T) else np.zeros(0)
    while left.any():
        k = int(np.where(left, share, -1).argmax()); i, j = T[k]; left[k] = False; K = K4[i:i + s, j:j + s]; u = U[i * q:(i + s) * q, j * q:(j + s) * q] & ~done[i * q:(i + s) * q, j * q:(j + s) * q]
        if not u.any(): continue
        for win in ((200, N) if far else (90, 200, N)):
            i0, i1, j0, j1 = max(i - win, 0), min(i + win, N - s), max(j - win, 0), min(j + win, N - s); ok = okV[i0:i1 + 1, j0:j1 + 1]
            if ok.sum() > 60: break
        if not ok.any(): continue
        I, J = np.mgrid[i0:i1 + 1, j0:j1 + 1]; cost = 9000 * dk[i0:i1 + 1, j0:j1 + 1] + 3000 * (dk[i0:i1 + 1, j0:j1 + 1] > .001) + (.8 if far else 2.5) * np.hypot(I - i, J - j)
        if K.sum() > 12: cost = cost + cv2.matchTemplate(M4[i0:i1 + s, j0:j1 + s].astype(np.float32), C4[i:i + s, j:j + s], cv2.TM_SQDIFF, mask=np.repeat(K[..., None], 3, 2).astype(np.float32)) / (3 * K.sum())
        n_ = often[i0:i1 + 1, j0:j1 + 1]; cost = np.where(ok, cost * (1 + .4 * n_) + 60 * n_, 1e12); best = np.argpartition(cost.ravel(), 6)[:6]; best = best[cost.ravel()[best] < 1.35 * cost.min() + 60]; m = int(rng.choice(best)); a_, b_ = I.ravel()[m], J.ravel()[m]; often[max(a_ - s // 2, 0):a_ + s // 2 + 1, max(b_ - s // 2, 0):b_ + s // 2 + 1] += 1; a_, b_ = a_ * q, b_ * q; src = F[a_:a_ + s * q, b_:b_ + s * q]; wh = (slice(i * q, (i + s) * q), slice(j * q, (j + s) * q)); cur = S[wh]; have = (V[wh] | done[wh]).astype(np.float32); bl = lambda v: cv2.GaussianBlur(v, (0, 0), 10.); hb = bl(have); add = bl((cur - src) * have[..., None]) / np.maximum(hb, 1e-3)[..., None] * np.clip(hb * 2, 0, 1)[..., None]; piece = src + add.clip(-70, 70)
        d = cv2.distanceTransform((~u).astype(np.uint8), cv2.DIST_L2, 3); al = np.clip(1 - d / 12, 0, 1) * np.where(V[wh], np.clip(1 - d / 4, 0, 1), 1) * (V[wh] | U[wh]); S[wh] = cur * (1 - al[..., None]) + piece * al[..., None]; done[wh] |= u; K4[i:i + s, j:j + s] |= small_any(u, q); C4[i:i + s, j:j + s] = np.where(K4[i:i + s, j:j + s][..., None], cv2.resize(S[wh], (s, s), interpolation=cv2.INTER_AREA), 0); used += 1; near = left & (np.abs(T - T[k]).max(1) < s); share[near] = [K4[p:p + s, r_:r_ + s].mean() for p, r_ in T[near]]
    e, n_ = X1[..., 0], X1[..., 1]; x_, y_ = ((e + n * px / 2) / px - .5).astype(np.float32), ((n * px / 2 - n_) / px - .5).astype(np.float32); t = cv2.remap(done.astype(np.float32), x_, y_, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) * cv2.dilate(hw.astype(np.uint8), np.ones((5, 5), np.uint8)); t = np.clip(t, 0, 1)[..., None]; return o * (1 - t) + cv2.remap(S, x_, y_, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) * t, used


small_any = lambda v, q: v.reshape(v.shape[0] // q, q, v.shape[1] // q, q).any((1, 3))
if hw.any():          # (farther out in larger pieces: at 300 m the picture's own dots are that coarse)
    in_, used = hw & (r1 < 186), 0
    if in_.any(): o, used = borrow(o, wet & ~hole, in_)
    if (hw & ~in_).any(): o, n_ = borrow(o, wet & ~(hw & ~in_), hw & ~in_, px=.3, B=a.reach); used += n_
    print(f"{used} pieces laid; {time.time() - t0:.0f} s")
def settle(o, B, A_=72, K=12):          # on the way out its broad tones go over to the old picture's: blended over the last 50 m alone, which is a hair's breadth in a visitor's picture, the new water ended in a line right across the sea
    if not wet.any(): return o
    lo, hi = np.log(a.reach / 5), np.log(a.reach); k_ = (np.log(np.maximum(r1, 1)) - lo) / (hi - lo) * K; m = np.zeros(wet.shape, bool); m[::3, ::3] = True; m &= wet & (k_ >= 0) & (k_ < K); y, x = np.nonzero(m); c = k_[y, x].astype(int) * A_ + x * A_ // W; s = np.argsort(c, kind="stable"); at_ = np.searchsorted(c[s], np.arange(K * A_ + 1)); D = np.full((K * A_, 3), np.nan, np.float32); p, q = B[y, x][:, ::-1], o[y, x]
    for n in range(K * A_):
        i = s[at_[n]:at_[n + 1]]
        if len(i) > 40: D[n] = np.median(p[i], 0) - np.median(q[i], 0)
    warnings.filterwarnings("ignore", "All-NaN"); D = D.reshape(K, A_, 3); P = np.concatenate([D[:, -3:], D, D[:, :3]], 1); mid = np.stack([np.nanmedian(np.stack([np.roll(np.roll(P, dy, 0), dx, 1) for dy in (0,) for dx in (-3, -2, -1, 0, 1, 2, 3)]), 0)])[0][:, 3:-3]; D[(np.abs(D - mid) > 14).any(-1)] = np.nan          # (a rock that is gone now, or one painted there)
    g = np.isfinite(D[..., 0]).astype(np.float32); D = np.where(g[..., None] > 0, D, 0).clip(-50, 50); wr = lambda v: np.concatenate([v[:, -8:], v, v[:, :8]], 1); bl = lambda v: cv2.GaussianBlur(wr(v), (0, 0), sigmaX=1.6, sigmaY=.9, borderType=cv2.BORDER_REPLICATE)[:, 8:-8]; far = bl(g); D = bl(D) / np.maximum(far, 1e-3)[..., None] * np.clip(far * 5, 0, 1)[..., None]; print("the new water's broad tones against the old picture's, at", " ".join(f"{np.exp(lo + (k + .5) / K * (hi - lo)):.0f} m {np.abs(D[k][far[k] > .1]).mean() if (far[k] > .1).any() else 0:.0f}" for k in range(1, K, 2)))
    xx = np.broadcast_to(((np.arange(W) + .5) / W * A_ - .5 + 8).astype(np.float32), wet.shape); d = cv2.remap(wr(D), xx, np.clip(k_ - .5, 0, K - 1).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); f = np.clip((np.log(np.maximum(r1, 1)) - np.log(a.reach / 4)) / np.log(.8 * 4), 0, 1); f = f * f * (3 - 2 * f); foam = np.clip((o.mean(-1) - 175) / 60, 0, 1); return o + d * (f * (1 - .7 * foam))[..., None]


dz = np.zeros_like(L.Z); dr = np.abs(np.diff(L.Z, axis=0)) / np.maximum(np.diff(L.R, axis=0), 1e-3); dz[:-1] = dr; dz[1:] = np.maximum(dz[1:], dr); dt = np.abs(np.roll(L.Z, -1, 1) - L.Z) / (L.R * 2 * np.pi / cols); steep = np.clip((np.hypot(dz, np.maximum(dt, np.roll(dt, 1, 1))) - .7) / .7, 0, 1)          # how steep the ground is at each vertex: 0 below 35 degrees, 1 above 54
def whole(v, q=2): t = cv2.resize(wrap(fields(row, L.R, v.astype(np.float64), H, W, top, inn, q)[1], 2), ((W // q + 4) * q, top // q * q), interpolation=cv2.INTER_LINEAR)[:, 2 * q:-2 * q]; o_ = np.zeros((top, W), np.float32); o_[:t.shape[0]] = t; return o_          # (a wall by the sea is two to five of the picture's rows: no coarser)
hid = None
if a.under:
    from scipy.spatial import cKDTree; from scipy import ndimage as ni
    p = np.load(a.under)["p"][:, :2].astype(float); e_, n_ = L.R * np.sin(th), L.R * np.cos(th); d_ = cKDTree(p).query(np.stack([e_.ravel(), n_.ravel()], 1), distance_upper_bound=9, workers=6)[0].reshape(e_.shape); by = 1 - np.clip((d_ - 3 - .012 * L.R) / 3, 0, 1); side = lambda m: np.maximum.reduce([np.roll(np.roll(m, dx, 1), dy, 0) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]); foot = steep * side(L.wet) * side(~L.wet & (steep > .3)); foot[:inn + 1] = 0; gap_ = np.maximum(np.gradient(L.R, axis=0), 1e-3); tall = np.zeros_like(L.Z)
    for n_ in (1, 2, 3, 4): m_ = (np.ceil(1.2 / gap_).clip(1, 4) == n_); tall = np.where(m_, ni.maximum_filter(L.Z, (2 * n_ + 1, 3), mode=("nearest", "wrap")) - ni.minimum_filter(L.Z, (2 * n_ + 1, 3), mode=("nearest", "wrap")), tall)
    hid = whole(np.maximum(by * steep * np.clip(tall - 1.1, 0, 1) * ~L.wet, foot * np.clip(tall / .4 - 1, 0, 1)))          # (only what is a wall: a half metre step beside new splats was painted grey right across a trail)
    # (foot: where it rises straight out of the sea, whatever stands near: the surf before it ran up its side. Not a step of less than half a metre: on Pozo de Agua Dulce's beach those stood out as dark marks)
    hid *= np.clip((r1 - a.near) / 2, 0, 1) * np.clip((a.reach - r1) / 20, 0, 1) * (1 - wet); dry_ = (~wet).astype(np.float32)[..., None]; print(f"steep ground behind the rocks: {(hid > .5).mean():.1%} of the picture in its broad colours")
face = None
if hid is not None and a.rock:
    g = visitor.load(a.scene, a.rock); ok = (g["opacity"] > .5) & (np.hypot(g["enu"][:, 0], g["enu"][:, 1]) > a.near); q2 = 2; r2_, o2_, X2, _ = ground(q2); z2 = fields(row, L.R, L.Z, H, W, top, inn, q2)[1]; m2 = cv2.resize(hid, (W // q2, top // q2), interpolation=cv2.INTER_AREA) > .02; X2 = np.concatenate([X2[m2][:, :2], z2[m2][:, None]], 1); d2, i2 = cKDTree(g["enu"][ok]).query(X2, k=3, distance_upper_bound=16, workers=6); got = np.isfinite(d2).all(1); c2 = np.zeros((len(X2), 3), np.float32); c2[got] = g["rgb"][ok][i2[got]].mean(1); F2 = np.zeros((top // q2, W // q2, 3), np.float32); F2[m2] = c2; M2 = np.zeros((top // q2, W // q2), np.float32); M2[m2] = got; big2 = lambda v: cv2.copyMakeBorder(cv2.resize(v, (W, top // q2 * q2), interpolation=cv2.INTER_LINEAR), 0, top - top // q2 * q2, 0, 0, cv2.BORDER_REPLICATE); face = (big2(F2), big2(M2))
w = np.clip((a.reach - r1) / a.edge, 0, 1) * np.maximum(np.clip((r1 - a.near) / 3, 0, 1), cv2.GaussianBlur(s1.astype(np.float32), (0, 0), 2.) if s1.any() else 0) * cv2.GaussianBlur(cv2.dilate(wet.astype(np.float32), np.ones((3, 3), np.uint8)), (0, 0), 1.) * np.where(wet, 1, 1 - whole(steep).clip(0, 1)); w = w[..., None]          # (a steep side is a few of these pixels high: the sea ends at its foot)
for f in ("land", "above"):
    path = f"{A}/{name}_{f}.webp"
    if not os.path.exists(path): continue
    B = cv2.imread(path)
    if B.shape != T.shape: B = cv2.resize(B, (W, H), interpolation=cv2.INTER_CUBIC)
    B = B.astype(np.float32); q = settle(o, B[:top])
    if hid is not None: m_ = cv2.GaussianBlur(np.repeat(dry_, 3, 2), (0, 0), 28); B[:top] = B[:top] * (1 - hid[..., None]) + cv2.GaussianBlur(B[:top] * dry_, (0, 0), 28) / np.maximum(m_, .02) * a.dark * hid[..., None]
    if face is not None: t_ = (hid * np.clip(face[1], 0, 1))[..., None]; B[:top] = B[:top] * (1 - t_) + face[0][..., ::-1] / np.maximum(face[1], .05)[..., None] * .8 * t_
    B[:top] = B[:top] * (1 - w) + q[..., ::-1].clip(0, 255) * w; B = B.round().clip(0, 255).astype(np.uint8); size = cv2.imread(path).shape[:2]
    from PIL import Image
    im = Image.fromarray(B[..., ::-1]); im = im if size == (H, W) else im.resize(size[::-1], Image.BOX); im.save(path + ".new", format="webp", quality=90 if f == "land" else 86, method=4); os.replace(path + ".new", path); p4 = path.replace(".webp", "_4k.webp")
    if os.path.exists(p4): Image.fromarray(B[..., ::-1]).resize((W // 2, H // 2), Image.BOX).save(p4 + ".new", format="webp", quality=88 if f == "land" else 84, method=4); os.replace(p4 + ".new", p4)
lab_ = np.full((H // Q, W // Q), -1); lab_[:lab.shape[0]] = lab; vy = (row[inn:] * H / Q).astype(int).clip(0, H // Q - 1); vx = ((np.arange(cols) + .001) / cols * W / Q).astype(int) % (W // Q); lv = lab_[vy, vx]; Lp = L.photo[inn:]; g = (L.wet[inn:] | (ramp[inn:] > 0)) & (lv >= 0); Lp[g] = np.array([ids[k] for k in use])[lv[g]]; L.save(name); print(f"{name}: written; {time.time() - t0:.0f} s")
if a.pic: x0, x1 = 0, W; im = cv2.imread(f"{A}/{name}_land.webp")[:top][::-1]; cv2.imwrite(a.pic, im, [1, 88])

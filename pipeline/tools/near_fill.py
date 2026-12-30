"""near_fill.py <scene> <strict.npz> <loose.npz> <out.npz> [--reach 32] [--mid e,n] [--fine .024 --fine-to 5 --slope .0016] [--span 2.5] [--gains <scene dir>/gains.json]
Closes the holes between near_seeds.py's measured points, before a training. First with looser measurements (near_seeds.py --agree 1) where there is no strict one near; then with ground drawn on smoothly from the
measured ground round each hole (at most --span metres from it, farther only where the photos' own depth confirms the height; not at steps and rims). A drawn point stays only if no two photos look through it to something farther away; its colour is what the photos show there
(the training goes on from that). Points no photo sees are kept only right beside measured ones.
By the sea (env2/<scene>/shore_mask, shore_rocks.py's step `mask`): what a photo shows as water confirms no height, gives no colour, and a drawn point may not stand before it. It goes down until fewer than three photos see water behind it, or no more
than twice as many as measured the ground there; at the sea's level it goes. Without that, waves that ran up the beach at Pirca Las Locitas became a ragged grey fringe over the water, a metre and a half too high: a photo's own depth, however unsure, is
there for moving water too, and two photos in a row agree."""
import argparse, json, os, sys
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter, minimum_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import near_sky
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "strict", "loose", "out")]; ap.add_argument("--reach", type=float, default=32); ap.add_argument("--fine", type=float, default=.024); ap.add_argument("--fine-to", type=float, default=5); ap.add_argument("--slope", type=float, default=.0016); ap.add_argument("--span", type=float, default=2.5); ap.add_argument("--far-span", type=float, default=7, help="the same where the photos' own depth confirms the height"); ap.add_argument("--gains"); ap.add_argument("--mid", default="0,0", help="the middle of the area (metres east,north), for a patch farther out"); a = ap.parse_args(); mid = np.array([*map(float, a.mid.split(",")), 0.])
D = f"{os.path.dirname(os.path.abspath(__file__))}/../env2/{a.scene}"; c = np.load(f"{D}/cameras.npz", allow_pickle=True); names = [str(n) for n in c["names"]]; R, C = c["R"].astype(float), c["C"].astype(float) - mid;          # (everything here is measured from --mid)
F, W, H = float(c["F"]), int(c["W"]), int(c["H"])
G = json.load(open(a.gains)) if a.gains else None; G = dict(zip(G["names"], G["rgb"])) if G else {}
dec = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4); enc = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - .055)
side = lambda r: a.fine + a.slope * np.maximum(r - a.fine_to, 0); s, l = ({k: v - mid.astype(np.float32) if k == "p" and mid.any() else v for k, v in np.load(f).items()} for f in (a.strict, a.loose)); far = lambda q: np.hypot(q[:, 0], q[:, 1])
d = cKDTree(s["p"]).query(l["p"], distance_upper_bound=1, workers=6)[0]; add = (d > 1.5 * side(far(l["p"]))) & (l["c"] >= 3); Q = {k: np.concatenate([s[k], l[k][add]]) for k in ("p", "k", "n", "c", "s")}; p = Q["p"].astype(float); print(f"{len(s['p']):,} strict points, {add.sum():,} looser ones where there was none")
B = a.reach + 1; cs = .03; n = int(2 * B / cs); rc = lambda q, cell: (((B - q[:, 1]) / cell).astype(int), ((q[:, 0] + B) / cell).astype(int)); inside = (np.abs(p[:, :2]) < B - .01).all(1); p = p[inside]
def fill(v, w):          # what is known stays; the rest smoothly from it, coarse to fine
    if min(v.shape) <= 2: return np.full_like(v, (v * w).sum() / max(w.sum(), 1e-9))
    h, k = v.shape; h2, k2 = h + h % 2, k + k % 2; vv, ww = np.zeros((h2, k2), np.float32), np.zeros((h2, k2), np.float32); vv[:h, :k] = v * w; ww[:h, :k] = w; q = lambda m: m.reshape(h2 // 2, 2, k2 // 2, 2).sum((1, 3)); sv, sw = q(vv), q(ww); up = cv2.resize(fill(np.where(sw > 0, sv / np.maximum(sw, 1e-9), 0), np.minimum(sw, 1)), (k2, h2), interpolation=cv2.INTER_LINEAR)[:h, :k]; return w * v + (1 - w) * up
m_ = int(2 * B / .4); i, j = rc(p, .4); key = np.minimum(i, m_ - 1) * m_ + np.minimum(j, m_ - 1); o = np.lexsort((p[:, 2], key)); u, at, cnt = np.unique(key[o], return_index=True, return_counts=True); low = np.zeros(m_ * m_, np.float32); w = np.zeros(m_ * m_, np.float32); low[u] = p[o, 2][at + (cnt * .15).astype(int)]; w[u] = cnt >= 6; low = gaussian_filter(fill(low.reshape(m_, m_), w.reshape(m_, m_)), .8)
lz = cv2.resize(low, (n, n), interpolation=cv2.INTER_LINEAR); i, j = rc(p, cs); i, j = np.minimum(i, n - 1), np.minimum(j, n - 1); g = p[:, 2] < lz[i, j] + .25; h = np.zeros((n, n), np.float32); w = np.zeros((n, n), np.float32); np.add.at(h, (i[g], j[g]), p[g, 2]); np.add.at(w, (i[g], j[g]), 1); any_ = np.zeros((n, n), bool); any_[i, j] = True
z = fill(np.where(w > 0, h / np.maximum(w, 1), 0), np.minimum(w, 1)); z = np.where(w > 0, z, gaussian_filter(z, 2)); e_, n_ = np.meshgrid((np.arange(n) + .5) * cs - B, B - (np.arange(n) + .5) * cs); rr = np.hypot(e_, n_); sd = side(rr); dist = distance_transform_edt(~any_) * cs
smooth = gaussian_filter(z, 4); gy, gx = np.gradient(smooth, cs); step = maximum_filter(smooth, 21) - minimum_filter(smooth, 21); hole = (rr < a.reach) & (dist > 1.25 * sd + .4 * cs); ok = hole & (dist < max(a.span, a.far_span)) & (np.hypot(gx, gy) < 1) & (step < .55)
k = np.maximum(np.round(sd / cs), 1).astype(int); ii, jj = np.mgrid[:n, :n]; ok &= (ii % k == 0) & (jj % k == 0); sel = np.flatnonzero(ok); rng = np.random.default_rng(3); jit = (rng.random((len(sel), 2)) - .5) * .5 * sd.ravel()[sel][:, None]; P = np.stack([e_.ravel()[sel] + jit[:, 0], n_.ravel()[sel] + jit[:, 1], z.ravel()[sel]], 1); N = np.stack([-gx.ravel()[sel], gy.ravel()[sel], np.ones(len(sel))], 1); N /= np.linalg.norm(N, axis=1, keepdims=True)
print(f"holes: {hole.sum() * cs * cs:.0f} m2 of {(rr < a.reach).sum() * cs * cs:.0f}; {len(P):,} points drawn on in them")
near_ = {f[:-4]: near_sky.clear(D, f[:-4], np.load(f"{D}/near_a/{f}")["depth"].astype(np.float32), True) for f in sorted(os.listdir(f"{D}/near_a"))}; ZS = np.linspace(-.8, .8, 17)
WET = {nm: cv2.erode((cv2.imread(f"{D}/shore_mask/{nm}.png", 0) == 2).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 for nm in near_ if os.path.exists(f"{D}/shore_mask/{nm}.png")} if os.path.exists(f"{D}/surface.npz") else {}
for nm, w in WET.items(): near_[nm] = np.where(w, 0, near_[nm]).astype(np.float32)
if WET: s_ = np.load(f"{D}/surface.npz"); lean = s_["lean"].astype(float); sea = float(s_["sea"]) + mid[:2] @ lean; over = lambda q: q[:, 2] - sea - q[:, :2] @ lean          # metres over the sea
def before_water(q):          # which places have the sea behind them, in the photos
    def one(nm):
        k_ = names.index(nm); x = (q - C[k_]) @ R[k_].T; zz = np.maximum(x[:, 2], 1e-3); u, v = x[:, 0] / zz * F + W / 2, x[:, 1] / zz * F + H / 2; m = np.flatnonzero((x[:, 2] > 1) & (u >= 3) & (v >= 3) & (u < W - 3) & (v < H - 3)); at_ = v[m].astype(int), u[m].astype(int); o = np.zeros((2, len(q)), np.int16); d_ = near_[nm][at_]; o[0, m] = WET[nm][at_]; o[1, m] = (d_ > 0) & (np.abs(d_ - zz[m]) < np.maximum(.012 * zz[m], .12)); return o
    with ThreadPoolExecutor(6) as ex: w, g = sum(ex.map(one, WET))
    return (w >= 3) & (w > 2 * g)
def heights(nm):          # where the plumb line through each drawn point meets the surface as this photo's own depth has it (however unsure it was of it)
    q = names.index(nm); dm = near_[nm]; o = np.full(len(P), np.nan, np.float32); x0 = (P - C[q]) @ R[q].T; m = np.flatnonzero((x0[:, 2] > .5) & (x0[:, 2] < 60)); u, v = x0[m, 0] / x0[m, 2] * F + W / 2, x0[m, 1] / x0[m, 2] * F + H / 2; m = m[(u > 0) & (u < W) & (v > 0) & (v < H)]
    if not len(m): return o
    up = R[q][:, 2]; last = None
    for s in ZS:
        x = x0[m] + s * up; zz = np.maximum(x[:, 2], .1); u, v = (x[:, 0] / zz * F + W / 2).astype(int), (x[:, 1] / zz * F + H / 2).astype(int); ok = (u >= 0) & (u < W) & (v >= 0) & (v < H); d = np.zeros(len(m)); d[ok] = dm[v[ok], u[ok]]; df = np.where(d > 0, d - zz, np.nan)          # (above the surface: it sees farther)
        if last is not None: g = (last <= 0) & (df > 0) & (df - last < .05 * zz + .35) & np.isnan(o[m]); o[m[g]] = (s - (ZS[1] - ZS[0]) * df[g] / (df[g] - last[g]))
        last = df
    return o
with ThreadPoolExecutor(6) as ex: S_ = np.stack(list(ex.map(heights, near_)), 1)
import warnings; warnings.simplefilter("ignore"); by = np.nanmedian(S_, 1); n_at = (np.abs(S_ - by[:, None]) < .1).sum(1); good = n_at >= 2; lone = (n_at == 1) & ~good; z1 = P[:, 2] + np.where(good | lone, by, np.nan); g_ = np.flatnonzero(good); print(f"heights of the drawn points from the photos' own depth: {good.mean():.0%} by two or more, {lone.mean():.0%} by one; moved by {np.percentile(np.abs(by[good]), [50, 90]).round(2)} m")
if len(g_) > 50:          # one that stands out from those round it goes to their height, and all are evened out a little
    tg = cKDTree(P[g_, :2]); dg, ng = tg.query(P[:, :2], k=16, distance_upper_bound=.8, workers=6); zn = np.where(np.isfinite(dg), z1[g_][np.minimum(ng, len(g_) - 1)], np.nan); md = np.nanmedian(zn, 1); z2 = np.where(np.isfinite(md) & ~(np.abs(z1 - md) < .1), md, z1); P[:, 2] = np.where(np.isfinite(z2), z2, P[:, 2]); tg = cKDTree(P[:, :2]); dg, ng = tg.query(P[:, :2], k=9, distance_upper_bound=.35, workers=6); w = np.isfinite(dg); P[:, 2] = (np.where(w, P[np.minimum(ng, len(P) - 1), 2], 0)).sum(1) / w.sum(1)
    dg, ng = tg.query(P[:, :2], k=12, distance_upper_bound=.5, workers=6); w = np.isfinite(dg)[..., None]; X = P[np.minimum(ng, len(P) - 1)]; mu = (X * w).sum(1) / w.sum(1); Y = (X - mu[:, None]) * w; ev, vec = np.linalg.eigh(np.einsum("nki,nkj->nij", Y, Y)); nn_ = vec[..., 0] * np.sign(vec[:, 2, 0])[:, None]; fine_ = (w[..., 0].sum(1) >= 6) & (nn_[:, 2] > .5); N[fine_] = nn_[fine_]
sunk = np.zeros(len(P), bool)
if WET:          # down to where no photo sees water behind it: twice, for between the two each goes to the middle of those round it, but never up
    k_ = np.flatnonzero((over(P) < 3.2) & (over(P) > -1.5)); was_ = P[:, 2].copy()
    for turn in range(2):
        b_ = k_[before_water(P[k_])]; sunk[b_] = True
        for _ in range(32):
            if not len(b_): break
            P[b_, 2] -= .08; b_ = b_[over(P[b_]) > .05]; b_ = b_[before_water(P[b_])]
        i_ = np.flatnonzero(sunk)
        if turn == 0 and len(i_): tg = cKDTree(P[:, :2]); dg, ng = tg.query(P[i_, :2], k=12, distance_upper_bound=.5, workers=6); P[i_, 2] = np.minimum(P[i_, 2], np.nanmedian(np.where(np.isfinite(dg), P[np.minimum(ng, len(P) - 1), 2], np.nan), 1))
    gone_ = sunk & (over(P) < .06); print(f"by the sea: {sunk.sum():,} drawn points stood where the photos show water: let down by {np.percentile((was_ - P[:, 2])[sunk & ~gone_], [50, 90]).round(2) if (sunk & ~gone_).any() else 0} m, {gone_.sum():,} of them into it: out")
def look(f):
    nm = f[:-4]; q = names.index(nm); x = (P - C[q]) @ R[q].T; zz = np.maximum(x[:, 2], 1e-3); u, v = x[:, 0] / zz * F + W / 2, x[:, 1] / zz * F + H / 2; m = np.flatnonzero((x[:, 2] > .5) & (u > 3) & (u < W - 4) & (v > 3) & (v < H - 4))
    if not len(m): return m, m, m, None, None
    dm = near_[nm]; iu, iv = u[m].astype(int), v[m].astype(int); dd = dm[iv, iu]; t = zz[m]; lo = cv2.erode(dm, np.ones((5, 5), np.uint8))[iv, iu]; through = (lo > t * 1.015 + .05); hidden = (dd > 0) & (dd < t * .985 - .05); wet = WET[nm][iv, iu] if nm in WET else np.zeros(len(m), bool); see = ~through & ~hidden & (dd >= 0) & ~wet; ms = m[see]
    if not len(ms): return m[through], ms, ms, None, None
    im = cv2.GaussianBlur(cv2.imread(os.path.join(str(c["photos"]), nm)), (0, 0), 1.0); fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][q]; X, Y = x[ms, 0] / zz[ms], x[ms, 1] / zz[ms]; r2 = X * X + Y * Y; rad = 1 + k1 * r2 + k2 * r2 * r2; uu = fx * (X * rad + 2 * p1 * X * Y + p2 * (r2 + 2 * X * X)) + ox; vv = fy * (Y * rad + p1 * (r2 + 2 * Y * Y) + 2 * p2 * X * Y) + oy
    col = np.concatenate([cv2.remap(im, uu[b:b + 30000, None].astype(np.float32) - .5, vv[b:b + 30000, None].astype(np.float32) - .5, cv2.INTER_LINEAR)[:, 0, ::-1] for b in range(0, len(ms), 30000)]).astype(float) / 255; col = dec(col); col = col * np.array(G[nm]) if nm in G else col
    return m[through], ms, m[see & (np.abs(dd - t) < .015 * t + .05)], col, 1 / t[see] ** 4
through, same, W_ = np.zeros(len(P)), np.zeros(len(P)), np.zeros(len(P)); K = np.zeros((len(P), 3))
with ThreadPoolExecutor(6) as ex:
    for th, ms, sm, col, wt in ex.map(look, sorted(os.listdir(f"{D}/near_a"))):
        through[th] += 1; same[sm] += 1
        if col is not None: K[ms] += col * wt[:, None]; W_[ms] += wt
tr = cKDTree(Q["p"]); dn, nn = tr.query(P, workers=6); seen = W_ > 0; air = (through >= 2) & (through > .34 * same) & ~good; dp = dist.ravel()[sel]; keep = ~air & (seen | (dn < .3)) & ((dp < a.span) | good | lone); keep &= ~sunk | (over(P) >= .06) if WET else True; col = np.where(seen[:, None], enc(K / np.maximum(W_, 1e-12)[:, None]).clip(0, 1) * 255, Q["k"][nn])
print(f"{air.sum():,} stand where photos look through; {(~seen & ~air).sum():,} seen by none ({(~seen & keep).sum():,} of them right beside measured ones: kept) -> {keep.sum():,} added"); r = far(P)
np.savez(a.out, p=(np.concatenate([Q["p"], P[keep]]) + mid).astype(np.float32), k=np.concatenate([Q["k"], col[keep]]).astype(np.float32), n=np.concatenate([Q["n"], N[keep]]).astype(np.float32), c=np.concatenate([Q["c"], np.zeros(keep.sum(), int)]), s=np.concatenate([Q["s"], side(r[keep])]).astype(np.float32)); print("added by distance:", ", ".join(f"{lo}-{hi} m {((r >= lo) & (r < hi) & keep).sum():,}" for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 40))), f"-> {len(Q['p']) + keep.sum():,} points")

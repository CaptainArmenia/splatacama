"""shore_foam.py <scene> <land version> [--pic f.jpg] [--least 40] [--reach 200] [--level 234]
Surf that burnt out in the photos. shore_water.py paints the sea from few photos, taken low over the water: at Aguada Panucillo their surf is pure white, 750 m2 of it, and lay on the sea like cut-out paper (28 Dec 2026). A photo taken
from above, exposed for the ground, shows the same kind of surf with its creases. Where the painted sea is flat white in patches wider than half a metre, that relief is laid in: the outline of the foam stays what the photo showed, the
creases inside are real foam from another photo of the same scene (of a neighbouring one where it has none: env2/foam_sample.npz, --save), in an arrangement of their own (made up, say so). Pieces of it are blended on a grid of triangles, each from a random spot of the foam (Heitz and Neyret's way: no seams, no
repeats). Pale even water (--pale, --even) is treated like burnt-out water and keeps its own tone. Nothing happens when less than --least m2 are flat white, or no photo shows foam from above that isn't burnt out. Changes <site>_land_<version>_land.webp, _above.webp and their _4k in place; 10 s, 2 GB."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
from scipy import ndimage as ni
from shore_lib import Shore, Land
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "ver")]; ap.add_argument("--least", type=float, default=40); ap.add_argument("--reach", type=float, default=200); ap.add_argument("--level", type=float, default=234, help="how bright foam is on average (0 to 255)"); ap.add_argument("--burnt", type=int, default=243); ap.add_argument("--pale", type=float, default=206, help="water at least this bright in all colours, and even over three quarters of a metre, counts like burnt-out water"); ap.add_argument("--even", type=float, default=4.5); ap.add_argument("--pic"); ap.add_argument("--save", action="store_true", help="only keep this scene's foam as the sample for scenes without any"); a = ap.parse_args(); SAMPLE = f"{visitor.WORK}/env2/foam_sample.npz"; t0 = time.time()
E = Shore(a.scene); A = f"{visitor.WORK}/env2/app"; name = f"{visitor.site(a.scene)}_land_{a.ver}"; L = Land(A, name); inn, cols = L.inner, L.cols; T = cv2.imread(f"{A}/{name}_land.webp"); H, W = T.shape[:2]; R, row = L.R[inn:], L.row[inn:]; C = .05
top = min(int(np.ceil(max(np.interp(a.reach, R[:, c], row[:, c]) for c in range(cols)) * H)) + 2, H); y = (np.arange(top) + .5) / H; rr = np.stack([np.interp(y, row[:, c], R[:, c]) for c in range(cols)], 1).astype(np.float32); at = np.stack([np.searchsorted(row[:, c], y).clip(0, len(row) - 1) for c in range(cols)], 1); wet_ = np.take_along_axis(L.wet[inn:], at, 0)          # each row's distance and whether it's sea, bearing by bearing
g = (np.arange(W) + .5) / W * cols; c0 = g.astype(int) % cols; f = (g - g.astype(int)).astype(np.float32); r1 = rr[:, c0] * (1 - f) + rr[:, (c0 + 1) % cols] * f; wet = wet_[:, c0] & wet_[:, (c0 + 1) % cols]; b = (np.arange(W) + .5) / W * 2 * np.pi; e1, n1 = r1 * np.sin(b).astype(np.float32), r1 * np.cos(b).astype(np.float32)
z_ = np.take_along_axis(L.Z[inn:], at, 0); low = (np.maximum(z_[:, c0], z_[:, (c0 + 1) % cols]) < E.sea + e1 * E.lean[0] + n1 * E.lean[1] + .7) & (T[:top].min(2) >= a.pale) & (T[:top].max(2).astype(int) - T[:top].min(2) < 22)          # (and white wash painted on low ledges and wet beaches beside it)
q = cv2.dilate((wet & (T[:top].min(2) >= a.pale)).astype(np.uint8), np.ones((3, 9), np.uint8)) > 0; n, lab = cv2.connectedComponents(low.astype(np.uint8)); on = np.zeros(n, bool); on[np.unique(lab[low & q])] = True; wet = wet | (low & on[lab])
pale = np.where(wet & (r1 < a.reach), T[:top].min(2), 0).astype(np.uint8); white = pale >= a.burnt; tall = np.gradient(r1, axis=0); area = np.abs(tall) * r1 * (2 * np.pi / W); m2 = float((area * white).sum()); print(f"{name}: {m2:.0f} m2 of the sea within {a.reach:g} m are burnt to white")
if (area * (pale >= a.pale - 6)).sum() < a.least: print("too little to do anything about"); sys.exit()
# the same patches on a plan, 5 cm a dot: only what is wider than half a metre
k = (pale >= a.pale - 6) & (area > 0); lo = np.floor([e1[k].min() - 1, n1[k].min() - 1]); hi = np.ceil([e1[k].max() + 1, n1[k].max() + 1]); w_, h_ = ((hi - lo) / C).astype(int); x_, y_ = lo[0] + (np.arange(w_) + .5) * C, hi[1] - (np.arange(h_) + .5) * C; plan, tone = np.zeros((h_, w_), np.uint8), np.zeros((h_, w_), np.uint8); step = 500
for i in range(0, h_, step):          # (in strips: a bay is 100 million dots)
    X, Y = np.meshgrid(x_, y_[i:i + step]); r = np.hypot(X, Y); u = (np.arctan2(X, Y) / 2 / np.pi % 1) * W - .5; c = ((u + .5) / W * cols).astype(int) % cols; q = np.zeros(X.shape, np.float32)
    for v in np.unique(c): m = c == v; q[m] = np.interp(r[m], R[:, v], row[:, v]) * H - .5
    plan[i:i + step] = cv2.remap(white.astype(np.uint8), (u % W).astype(np.float32), q, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT); tone[i:i + step] = cv2.remap(pale, (u % W).astype(np.float32), q, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
disc = lambda metres: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(metres / C)) + 1,) * 2)
z = tone.astype(np.float32); mu = cv2.blur(z, (15, 15)); z = cv2.blur(z * z, (15, 15)) - mu * mu; plan |= cv2.dilate(((mu >= a.pale) & (z < a.even ** 2)).astype(np.uint8), disc(.35)) & (tone >= a.pale - 6); del z, mu          # (since 28 Dec 2026 shore_water.py rolls the highlights off, so burnt surf arrives at 220 to 242: as flat as before, a shade darker)
plan = cv2.morphologyEx(cv2.morphologyEx(plan, cv2.MORPH_CLOSE, disc(.1)), cv2.MORPH_OPEN, disc(.25)); n, lab, st, _ = cv2.connectedComponentsWithStats(plan, connectivity=8); big = np.flatnonzero(st[:, 4] * C * C >= 1); plan = np.isin(lab, big[big > 0]); print(f"{plan.sum() * C * C:.0f} m2 of them in {len(big[big > 0])} patches of a square metre and more; {time.time() - t0:.0f} s")
if plan.sum() * C * C < a.least: print("too little to do anything about"); sys.exit()
# foam with its creases, from photos that look down on the sea
S = []; PX = C
for i in E.have:
    f_ = f"{E.D}/shore_mask/{E.names[i]}.png"
    if not os.path.exists(f_): continue
    ray = np.array([[0, 0, 1.]]) @ E.R[i]; up = E.C[i][2] - E.sea
    if ray[0, 2] > -.45 or not 4 < up < 120: continue          # (looks down by 27 degrees or more in its middle)
    fx, fy, ox, oy, k1, k2, p1, p2 = (float(v) for v in E.c["orig"][i]); q = E.C[i] + ray[0] * up / -ray[0, 2]; half = min(up * 1.1, 60); N = int(2 * half / PX); X, Y = np.meshgrid(q[0] - half + (np.arange(N) + .5) * PX, q[1] + half - (np.arange(N) + .5) * PX); P = np.stack([X, Y, E.sea + X * E.lean[0] + Y * E.lean[1]], -1) - E.C[i]; c = P @ E.R[i].T; z = np.maximum(c[..., 2], 1e-3); x, y = c[..., 0] / z, c[..., 1] / z; steep = -P[..., 2] / np.linalg.norm(P, axis=-1) > .55; r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2; u, v = fx * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + ox - .5, fy * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + oy - .5
    photo = cv2.imread(os.path.join(str(E.c["photos"]), E.names[i])); fine = max(int(round(PX / (up / fx) / 1.5)), 1); im = cv2.remap(cv2.blur(photo, (fine, fine)) if fine > 1 else photo, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT); see = steep & (c[..., 2] > 1) & (u > 8) & (v > 8) & (u < photo.shape[1] - 9) & (v < photo.shape[0] - 9)
    rq = np.hypot(X, Y); cq = ((np.arctan2(X, Y) / 2 / np.pi % 1) * cols).astype(int) % cols; sea = np.zeros(X.shape, bool)
    for v_ in np.unique(cq): m = cq == v_; sea[m] = L.wet[inn:][np.searchsorted(R[:, v_], rq[m]).clip(0, len(R) - 1), v_]
    grey, tint = im.mean(-1), im.max(-1).astype(int) - im.min(-1); foam = see & sea & (cv2.GaussianBlur(im, (0, 0), 3).mean(-1) > 178) & (tint < 48); foam = cv2.morphologyEx(cv2.morphologyEx(foam.astype(np.uint8), cv2.MORPH_CLOSE, disc(.15)), cv2.MORPH_OPEN, disc(.4)); d = cv2.distanceTransform(foam, cv2.DIST_L2, 5) * PX; burnt = cv2.blur((im.min(-1) >= 250).astype(np.float32), (41, 41))
    S.append((float((d > .6).sum() * PX * PX), E.names[i], im, foam, d, burnt)); print(f"  {E.names[i]}: {foam.sum() * PX * PX:.0f} m2 of foam from above, {(foam.astype(bool) & (im.min(-1) >= 250)).sum() * PX * PX:.0f} of it burnt out")
S = [s for s in sorted(S, key=lambda s: -s[0]) if s[0] >= 1.5][:3]
RAD = .9; src, D_ = [], []
for k, (_, nm, im, foam, d, burnt) in enumerate(S):
    m = foam.astype(np.float32); s = .8 / PX; low = cv2.GaussianBlur(im.astype(np.float32) * m[..., None], (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)[..., None]; D_.append((np.log(np.maximum(im, 8.)) - np.log(np.maximum(low, 8.))).astype(np.float32)); ok = (d > RAD * .75) & (burnt < .12); y, x = np.nonzero(ok[::3, ::3]); src += [(k, p * 3, q * 3) for p, q in zip(y, x)]
if a.save:
    q = np.array(src); m = 3 * int(RAD / PX); y0, y1, x0, x1 = max(q[:, 1].min() - m, 0), q[:, 1].max() + m, max(q[:, 2].min() - m, 0), q[:, 2].max() + m; assert len(D_) == 1 and len(q) >= 200; np.savez_compressed(SAMPLE, relief=D_[0][y0:y1, x0:x1].astype(np.float16), src=q - np.array([0, y0, x0]), scene=a.scene, photo=S[0][1]); print(f"{len(q)} places of {S[0][1]} kept in {SAMPLE}"); sys.exit()
if len(src) < 40:
    if not os.path.exists(SAMPLE): print(f"only {len(src)} places to take foam from: left as it is"); sys.exit()
    q = np.load(SAMPLE, allow_pickle=False); D_, src, S = [q["relief"].astype(np.float32)], q["src"], [(0, f"{q['photo']} of {q['scene']} (this scene has none)")]
src = np.array(src); rng = np.random.default_rng(5); print(f"foam from {', '.join(s[1] for s in S)}: {len(src):,} places to take it from; {time.time() - t0:.0f} s")
# blended on a grid of triangles
iy, ix = np.nonzero(cv2.dilate(plan.astype(np.uint8), np.ones((3, 3), np.uint8))); X, Y = x_[ix], y_[iy]; side = RAD; a_ = X / side - Y / side / np.sqrt(3); b_ = Y / side * 2 / np.sqrt(3); i0, j0 = np.floor(a_).astype(int), np.floor(b_).astype(int); fa, fb = a_ - i0, b_ - j0; upper = fa + fb > 1; V = [(i0 + upper, j0 + upper, np.where(upper, fa + fb - 1, 1 - fa - fb)), (i0 + 1, j0, np.where(upper, 1 - fb, fa)), (i0, j0 + 1, np.where(upper, 1 - fa, fb))]; out = np.zeros((len(X), 3), np.float32); sq = np.zeros(len(X), np.float32)
for i, j, w in V:
    key = (i - i.min()) * 100003 + (j - j.min()); uq, inv = np.unique(key, return_inverse=True); pick = src[rng.integers(0, len(src), len(uq))][inv.ravel()]; turn = rng.integers(0, 2, len(uq))[inv.ravel()] * 2 - 1; vx, vy = (i + j * .5) * side, j * side * np.sqrt(3) / 2; dx, dy = (X - vx) / PX * turn, -(Y - vy) / PX; w = w.astype(np.float32); val = np.zeros((len(X), 3), np.float32)
    for k in range(len(D_)):
        m = pick[:, 0] == k
        if m.any(): u, v = (pick[m, 2] + dx[m]).astype(np.float32), (pick[m, 1] + dy[m]).astype(np.float32); n_ = 30000; val[m] = np.concatenate([cv2.remap(D_[k], u[q:q + n_][None], v[q:q + n_][None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[0] for q in range(0, m.sum(), n_)])
    out += val * w[:, None]; sq += w * w
out /= np.sqrt(sq)[:, None]; m = out.mean(1, keepdims=True); out = m + .35 * (out - m)          # (its colours held back: they are those of another light)
F = np.zeros((h_, w_, 3), np.float32); F[iy, ix] = out.clip(-.5, .2); w2 = np.clip(cv2.distanceTransform(plan.astype(np.uint8), cv2.DIST_L2, 5) * C / .4, 0, 1).astype(np.float32)
# onto the picture's own dots: farther out they are coarser than the creases, so those are evened out first
big_ = np.maximum(np.abs(tall), r1 * 2 * np.pi / W); u, v = (e1 - lo[0]) / C - .5, (hi[1] - n1) / C - .5; near = (r1 < a.reach) & (u > -1) & (v > -1) & (u < w_) & (v < h_); hy, hx = np.nonzero(near); u, v, big_ = u[near].astype(np.float32), v[near].astype(np.float32), big_[near]; fw, ff = np.zeros(len(u), np.float32), np.zeros((len(u), 3), np.float32); n_ = 30000; samp = lambda im, m: np.concatenate([cv2.remap(im, u[m][q:q + n_][None], v[m][q:q + n_][None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[0] for q in range(0, max(m.sum(), 1), n_)]) if m.any() else np.zeros((0,) + im.shape[2:], np.float32)
for k, (p, q) in enumerate(((0, .07), (.07, .14), (.14, .28), (.28, 1e9))):
    m = (big_ >= p) & (big_ < q); s = (0, 1., 2., 4.)[k]; fw[m] = samp(w2, m); ff[m] = samp(F if not s else cv2.GaussianBlur(F, (0, 0), s), m)
k = fw > .004; hy, hx, fw, ff = hy[k], hx[k], fw[k][:, None], ff[k]; own = cv2.GaussianBlur(T[:top], (0, 0), 4)[hy, hx].astype(np.float32); new = (np.minimum(own, a.level * np.array([1.004, 1., .99], np.float32)) * np.exp(ff)).clip(0, 252); before = None
for f in ("land", "above"):
    path = f"{A}/{name}_{f}.webp"
    if not os.path.exists(path): continue
    B = cv2.imread(path); size = B.shape[:2]
    if size != (H, W): B = cv2.resize(B, (W, H), interpolation=cv2.INTER_CUBIC)
    if before is None: before = B[:top].copy()
    old = B[hy, hx].astype(np.float32); t = fw * np.clip((old.min(1) - a.pale + 14) / 12, 0, 1)[:, None]; B[hy, hx] = (old * (1 - t) + new * t).round().clip(0, 255).astype(np.uint8)          # (only where it is white: the edges stay as they are)
    from PIL import Image
    if os.path.islink(path): os.remove(path)          # (another version's file)
    im = Image.fromarray(B[..., ::-1]); im = im if size == (H, W) else im.resize(size[::-1], Image.BOX); im.save(path + ".new", format="webp", quality=90 if f == "land" else 86, method=4); os.replace(path + ".new", path); p4 = path.replace(".webp", "_4k.webp")
    if os.path.exists(p4): os.path.islink(p4) and os.remove(p4); Image.fromarray(B[..., ::-1]).resize((W // 2, H // 2), Image.BOX).save(p4 + ".new", format="webp", quality=88 if f == "land" else 84, method=4); os.replace(p4 + ".new", p4)
    if a.pic and f == "land": x0, x1 = max(hx.min() - 40, 0), min(hx.max() + 40, W); y1 = min(hy.max() + 40, top); q = np.vstack([before[:y1, x0:x1], np.zeros((8, x1 - x0, 3), np.uint8), B[:y1, x0:x1]]); cv2.imwrite(a.pic, q if q.shape[1] < 2600 else cv2.resize(q, None, fx=2600 / q.shape[1], fy=2600 / q.shape[1], interpolation=cv2.INTER_AREA), [1, 90])
print(f"{name}: foam with creases on {len(hy):,} of the picture's dots; {time.time() - t0:.0f} s")

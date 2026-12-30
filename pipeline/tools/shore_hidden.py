"""shore_hidden.py <scene> <points.npz> <out.npz> --land <version> --into in.splat out.splat [--also in_light.splat out_light.splat] [--from 12] [--to 110] [--outside] [--alone] [--pic f.jpg]
Hollows that no photo shows and a visitor does. The camera of the site goes higher than the drone did on its low rounds (at the Cactus: 48 of 51 photos from under 6 m, visitors up to 25 m), so a visitor looks into what lies behind every hump. There is no splat there; the painted sheet shows, and as no photo painted it, it is a smooth brown smear in the
middle of sharp ground (the Cactus, 29 Dec 2026: 60 and 80 m out, seen from 6 m up). This finds such places by looking from where visitors stand (near_keep.stands), lays small plain discs on the painted sheet there, in its colours, joined to the height of the ground at the rim, and adds them to the points as made up ("v" 0). Then

    shore_stamp.py <scene> <out points> <out.splat> <stamped.splat> --also <out_light.splat> <its stamped> --land <version>

copies measured ground from beside them onto them, as with everything no photo shows. far_ground.py does both in `stamp` (shore.hidden: options of this; null: not done). INVENTED ground: say so (it prints the square metres). Only level ground up to a slope of --steep; never water; not what a photo saw from high enough (its pixels less than --coarse metres long on the ground: a drone 2 m over a plain paints it 80 m away with pixels of 1.3 m); not the cracks (--least m2, and --size: pixels of 1600 x 900 in some visitor's
picture). --alone: for a scene that was stamped already: only the new places are marked as made up.
HOLLOWS only, since 30 Dec 2026: ground with splats behind it, farther out on the same line. Where the splats end the painted plain begins, and that is a photo's own picture: at El aguilucho 5,400 m2 of it, 75 to 110 m out, had been covered with bare gravel, a smooth brown band across a slope that is full of bushes in every photo and in the paint
under it. No check had said so (all of them ask whether there are splats, and how sharp); it showed at eye height, live beside new. --outside lays it there too: LOOK at both, at eye height and from high up (lookp.sh; an L before the view shows the painted ground alone)."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor, near_keep, near_middle
from scipy import ndimage as ni
from shore_lib import Land
from near_mend import discs
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "points", "out")]; ap.add_argument("--land", required=True); ap.add_argument("--into", nargs=2, required=True); ap.add_argument("--also", nargs=2); ap.add_argument("--from", dest="r0", type=float, default=12); ap.add_argument("--to", type=float, default=110); ap.add_argument("--views", type=int, default=240); ap.add_argument("--least", type=float, default=1.5, help="m2"); ap.add_argument("--size", type=float, default=120, help="pixels of 1600 x 900"); ap.add_argument("--steep", type=float, default=1.); ap.add_argument("--rim", type=float, default=1.5, help="metres"); ap.add_argument("--coarse", type=float, default=.3, help="metres: what a photo painted with shorter pixels than this stays painted"); ap.add_argument("--outside", action="store_true", help="also beyond the outermost splats, over the painted plain"); ap.add_argument("--alone", action="store_true"); ap.add_argument("--pic"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args(); t0 = time.time()
A, name = f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.land}"; ground = near_middle.painted(A, name); L = Land(A, name); g = visitor.load(a.scene, a.into[0]); near_keep.numba.set_num_threads(6)

# what is open, seen from straight above: 10 cm a pixel
px, M = .1, int(2 * (a.to + 2) / .1) // 2 * 2; im, solid, top = near_middle.above(g, (0., 0.), M * px, M, heights=True); u = (np.arange(M) + .5 - M / 2) * px; X, Y = np.meshgrid(u, -u); r = np.hypot(X, Y); ring = (r > a.r0) & (r < a.to); Z = np.zeros((M, M), np.float32)
q = 4; xs, ys = X[::q, ::q], Y[::q, ::q]; Z = cv2.resize(ground(xs.ravel(), ys.ravel()).reshape(xs.shape).astype(np.float32), (M, M), interpolation=cv2.INTER_LINEAR); gy, gx = np.gradient(cv2.GaussianBlur(Z, (0, 0), 5), px); slope = np.hypot(gx, gy)
full = cv2.morphologyEx((solid > .5).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0; gap = ~full & ring & (slope < a.steep)
c = ((np.arctan2(X, Y) % (2 * np.pi)) / (2 * np.pi) * L.cols).astype(np.int32) % L.cols; wet = np.zeros((M, M), bool); o = np.flatnonzero(gap.ravel()); o = o[np.argsort(c.ravel()[o], kind="stable")]
for w in np.split(o, np.flatnonzero(np.diff(c.ravel()[o])) + 1):
    if len(w): k = c.ravel()[w[0]]; wet.ravel()[w] = L.wet[np.clip(np.searchsorted(np.maximum.accumulate(L.R[:, k]), r.ravel()[w]), 0, L.rows - 1), k]
gap &= ~cv2.dilate(wet.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool); gap = ni.binary_opening(gap, np.ones((3, 3))); print(f"{a.scene}: {gap.sum() * px ** 2:.0f} m2 of level ground without splats, {a.r0:.0f} to {a.to:.0f} m out; {time.time() - t0:.0f} s", flush=True)

if not a.outside:          # where the splats end, by bearing: the last place with three metres of them within the next twelve (a lone rock or bush farther out isn't ground: pieces under 60 m2 don't count, or a strip of gravel is laid out to each of them)
    lb, nb = ni.label(cv2.dilate(full.astype(np.uint8), np.ones((9, 9), np.uint8))); whole_ = full & (np.bincount(lb[full], minlength=nb + 1)[lb] * px ** 2 >= 60)
    t_ = np.radians((np.arange(1440) + .5) / 4); r_ = np.arange(0, a.to + 1, .25); i_, j_ = (M / 2 - r_[:, None] * np.cos(t_) / px).astype(int).clip(0, M - 1), (M / 2 + r_[:, None] * np.sin(t_) / px).astype(int).clip(0, M - 1); on_ = whole_[i_, j_]; k_ = np.cumsum(np.vstack([np.zeros((1, 1440), int), on_]), 0); ahead = k_[np.minimum(np.arange(len(r_)) + 48, len(r_))] - k_[:-1]; ok = on_ & (ahead >= 12); end = np.where(ok.any(0), r_[len(r_) - 1 - ok[::-1].argmax(0)], 0); past = gap & (r > end[(np.degrees(np.arctan2(X, Y)) % 360 * 4).astype(int) % 1440]); gap &= ~past; print(f"  {past.sum() * px ** 2:.0f} m2 of it lie beyond the last splats: the painted plain, it stays as it is")

# which of it a visitor sees, and how large
B = 5; h_ = M // B; cell = gap[:h_ * B, :h_ * B].reshape(h_, B, h_, B).mean((1, 3)) > .4; ri, ci = np.nonzero(cell); mid = lambda v: v[:h_ * B, :h_ * B].reshape(h_, B, h_, B).mean((1, 3))[ri, ci]; P = np.stack([mid(X), mid(Y), mid(Z) + .05], 1); N_ = np.stack([-mid(gx), mid(gy), np.ones(len(ri))], 1); N_ /= np.linalg.norm(N_, axis=1, keepdims=True); photos = L.j["photos"]; C_ = np.frombuffer(bytes(L.raw[7 * L.n:7 * L.n + 6 * photos]), "<i2").reshape(-1, 3) * .01; k_ = ((np.arctan2(P[:, 0], P[:, 1]) % (2 * np.pi)) / (2 * np.pi) * L.cols).round().astype(int) % L.cols; q_ = np.hypot(P[:, 0], P[:, 1]); who = np.zeros(len(P), int)
for k in np.unique(k_): w = k_ == k; who[w] = L.photo[np.clip(np.searchsorted(np.maximum.accumulate(L.R[:, k]), q_[w]), 0, L.rows - 1), k]
ok = who < photos; v = C_[np.minimum(who, photos - 1)] - P; d = np.linalg.norm(v, axis=1); long_ = np.where(ok, .0004 * d * d / np.maximum((v * N_).sum(1), 1e-3), 99.); well = long_ < a.coarse; cell[ri[well], ci[well]] = False; print(f"  {well.sum() * (B * px) ** 2:.0f} m2 of it a photo painted with pixels shorter than {a.coarse} m on the ground: it stays as it is"); P, ri, ci = P[~well], ri[~well], ci[~well]
lab, n = ni.label(cell, np.ones((3, 3))); own = lab[ri, ci]; W, H = 480, 270; V = near_keep.stands(g, a.views, visitor.limits(a.scene), seed=41, land=ground); cam = [visitor.camera(e, t, W, H) for e, t in V]; fl, cx, cy = cam[0][2:]; on = np.ones(len(g["enu"]), bool); best = np.zeros(n + 1); often = np.zeros(len(P), int); where = np.zeros(n + 1, int)
for b in range(0, len(V), 6):
    m = len(cam[b:b + 6]); Rs, ts = (np.ascontiguousarray([k[j] for k in cam[b:b + 6]]) for j in (0, 1)); T, D = np.empty((m, H, W), np.float32), np.empty((m, H, W), np.float32); s_ = [np.empty((m, len(on)), np.float32) for _ in range(3)]; visitor.draw_views(g["enu"], g["cov6"], g["opacity"], g["rgb"], on, Rs, ts, fl, cx, cy, W, H, T, D, *s_); del s_
    for k in range(m):
        q = P @ Rs[k].T + ts[k]; z = np.maximum(q[:, 2], 1e-3); x, y = q[:, 0] / z * fl + cx, q[:, 1] / z * fl + cy; ok = (q[:, 2] > .5) & (x >= 0) & (y >= 0) & (x < W) & (y < H); j = np.flatnonzero(ok); t = T[k][y[j].astype(int), x[j].astype(int)]; d = D[k][y[j].astype(int), x[j].astype(int)] / np.maximum(1 - t, 1e-3); j = j[(t > .5) | (d > z[j] - .5)]; sin = np.abs((V[b + k][0][2] - P[j, 2]) / np.linalg.norm(P[j] - V[b + k][0], axis=1)); area = (B * px / z[j] * fl * 1600 / W) ** 2 * sin; often[j] += 1; tot = np.bincount(own[j], area, n + 1); up = tot > best; best[up] = tot[up]; where[up] = b + k
seen = np.bincount(own, (often >= 2).astype(float), n + 1); m2 = np.bincount(own, minlength=n + 1) * (B * px) ** 2; take = (best > a.size) & (m2 >= a.least) & (seen > 0); take[0] = False; print(f"{n} places, {take.sum()} of them large enough in a visitor's picture: {m2[take].sum():.0f} m2; {time.time() - t0:.0f} s"); mids = ni.center_of_mass(cell, lab, np.arange(1, n + 1)); order = np.flatnonzero(take)[np.argsort(-best[take])]
for i in order[:12]: y, x = mids[i - 1]; e, w_ = V[where[i]]; print(f"  {m2[i]:6.1f} m2 at {(x + .5) * B * px - M * px / 2:.0f},{M * px / 2 - (y + .5) * B * px:.0f}: {best[i]:.0f} pixels from " + ",".join(f"{v:.1f}" for v in e) + ">" + ",".join(f"{v:.1f}" for v in w_))
z = np.load(a.points); z = {f: z[f] for f in z.files}
if a.alone: old = (z["v"] == 0) | (z.get("still", np.zeros(len(z["v"]), np.uint8)) > 0); z["v"] = np.where(old, 1, z["v"]).astype(z["v"].dtype); z["firm"] = z["firm"] & ~old; z["still"] = np.zeros(len(z["v"]), np.uint8)
if not take.any():
    np.savez(a.out, **z); [open(o, "wb").write(open(i, "rb").read()) for i, o in filter(None, (a.into, a.also)) if i != o]; print("nothing to lay"); sys.exit()
eyes = np.zeros(cell.shape, np.uint8); eyes[ri, ci] = often >= 2; eyes = cv2.morphologyEx(eyes, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)); k_ = int(2 * a.rim / (B * px)) | 1; eyes = cv2.dilate(eyes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_, k_))) > 0          # (of a large one only what somebody sees, and --rim metres round that: behind a hill there are thousands of square metres nobody looks at)
want = np.zeros((M, M), bool); want[:h_ * B, :h_ * B] = np.repeat(np.repeat(take[lab] & eyes, B, 0), B, 1); want = cv2.dilate(want.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~full & ring & ~wet

# the sheet's height, brought to the ground's at the rim (under the splats the sheet lies lower than they do) within three metres
rim = full & cv2.dilate(want.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & (solid > .8); off = np.where(rim, np.clip(top - Z, -.6, 1.2), 0).astype(np.float32); f = rim.astype(np.float32); near = np.zeros_like(off); wt = np.zeros_like(off)
for s in (.25, .6, 1.4): k = 1 / s ** 2; near += k * cv2.GaussianBlur(off, (0, 0), s / px) ; wt += k * cv2.GaussianBlur(f, (0, 0), s / px)
d = ni.distance_transform_edt(~rim) * px; Z2 = Z + near / np.maximum(wt, 1e-6) * np.exp(-(d / 1.8) ** 2) * (wt > 1e-6); Z2 = np.where(want | rim, Z2, Z); gy, gx = np.gradient(cv2.GaussianBlur(Z2.astype(np.float32), (0, 0), 3), px)
def painter():          # the painted ground's colours from its picture for high views (as in shore_stamp.py)
    T = cv2.imread(f"{A}/{name}_above.webp"); h, w = T.shape[:2]; n_ = L.inner; R_, V_ = np.maximum.accumulate(L.R[n_:], 0), L.row[n_:]
    def at(e, k):
        b = np.arctan2(e, k) % (2 * np.pi); r_ = np.hypot(e, k); q = b / (2 * np.pi) * L.cols; c = q.astype(int); f = q - c; v = np.zeros(r_.shape)
        for d_, wt_ in ((0, 1 - f), (1, f)):
            o = (c + d_) % L.cols; s_ = np.argsort(o, kind="stable"); u_, i_ = np.unique(o[s_], return_index=True)
            for x, j in zip(u_, np.split(s_, i_[1:])): v[j] += wt_[j] * np.interp(r_[j], R_[:, x], V_[:, x])
        o = np.zeros((len(e), 3), np.uint8)
        for i in range(0, len(e), 30000): s_ = slice(i, i + 30000); o[s_] = cv2.remap(T, (b[s_] / (2 * np.pi) * w - .5).astype(np.float32)[None], (v[s_] * h - .5).astype(np.float32)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
        return o[:, ::-1].astype(float)
    return at
paint = painter(); new = {f: [] for f in ("p", "k", "n", "s")}; rng = np.random.default_rng(3)
for lo, hi, st in ((0, 50, .08), (50, 80, .113), (80, 400, .16)):
    x_ = np.arange(-a.to, a.to, st); PX, PY = (v.ravel() for v in np.meshgrid(x_, x_)); PX = PX + (np.floor((PY + a.to) / st) % 2) * st / 2; c_, r_ = ((PX + M * px / 2) / px).astype(int).clip(0, M - 1), ((M * px / 2 - PY) / px).astype(int).clip(0, M - 1); ok = want[r_, c_] & (r[r_, c_] >= lo) & (r[r_, c_] < hi)
    if not ok.any(): continue
    PX, PY, r_, c_ = PX[ok] + rng.uniform(-.2, .2, ok.sum()) * st, PY[ok] + rng.uniform(-.2, .2, ok.sum()) * st, r_[ok], c_[ok]; N = np.stack([-gx[r_, c_], gy[r_, c_], np.ones(ok.sum())], 1); N /= np.linalg.norm(N, axis=1, keepdims=True); new["p"].append(np.stack([PX, PY, ni.map_coordinates(Z2, [(M * px / 2 - PY) / px - .5, (PX + M * px / 2) / px - .5], order=1)], 1)); new["n"].append(N); new["k"].append(paint(PX, PY)); new["s"].append(np.full(ok.sum(), st))
new = {f: np.concatenate(v) for f, v in new.items()}; n1 = len(new["p"]); print(f"INVENTED: {want.sum() * px ** 2:.0f} m2 of ground, {n1:,} discs on the painted sheet, brought up by {np.percentile((Z2 - Z)[want], [50, 95]).round(2)} m to the ground at the rim; {time.time() - t0:.0f} s")
if a.pic:
    q = 2 if M > 2600 else 1; I = np.clip(im / np.maximum(solid, .4)[..., None] * (solid > .3)[..., None], 0, 255); J = I.copy(); J[want] = J[want] * .3 + np.array([255, 0, 200]) * .7; J[gap & ~want] = (90, 90, 200); cv2.imwrite(a.pic, np.hstack([I, J]).astype(np.uint8)[::q, ::q, ::-1], [1, 88]); print(f"  -> {a.pic}: from straight above, before; pink: laid now; blue: open, but no visitor sees it well")
if a.dry: sys.exit()
add = {"p": new["p"], "k": new["k"] / (255 if z["k"].max() <= 1.01 else 1), "n": new["n"], "s": new["s"], "v": np.zeros(n1), "firm": np.zeros(n1, bool), "still": np.zeros(n1), "c": np.full(n1, int(z["c"].max()) + 1 if "c" in z else 0)}
np.savez(a.out, **{f: np.concatenate([v, add[f].astype(v.dtype)]) for f, v in z.items()})
for (i, o), wide in filter(None, ((a.into, .75), (a.also, 1.5) if a.also else None)):          # (the phone's file: a quarter as many, twice as wide)
    m = np.arange(n1) if wide < 1 else np.arange(0, n1, 4); s = np.fromfile(i, np.uint8); b = discs(g, new["p"][m], new["n"][m], wide * new["s"][m], new["k"][m]); open(o + ".part", "wb").write(s.tobytes() + b.tobytes()); os.replace(o + ".part", o); print(f"  {o}: {len(s) // 32:,} + {len(b):,} splats")
print(f"{time.time() - t0:.0f} s")

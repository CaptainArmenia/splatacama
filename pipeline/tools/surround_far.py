"""Surroundings from the photos: the far ground of a site whose photos were taken low, from beside its walls (Majada Tia Elsa).

surround_paint.py takes a far patch from a photo only if the photo's own depth proves it, and photos taken from the height of the walls, all about the same
place, prove nothing beyond some 50 m. So hills that thirteen photos show plainly had been smooth domes in satellite colours. Here those photos count:

  shots   each photo's far view put to metres: its depth (mono_depth.py, <dir>/mono/) to the land's lie (elevation data) where nothing of the model stands before it
  lift    the far land's height, bearing by bearing, brought to the skyline the photos show (elevation data 30 m a point have no crests)
  start   a panorama from above the middle, in strips: the page as it is, over it the photos' pixels where they show that ground; what is left is to be painted
  fit     the painted strips (surround_paintin.py) laid back, only where no photo shows anything
  place   the strips' depth put to metres
  land    the land's own colours from the strips (paint.npz; "again": above.npz)
WHAT IS PAINTED IS INVENTED: ground hidden behind the walls from every photo, guided by the ground beside it.

scenes.json, "far": {"photos": [...], "up": metres of the panorama's place over the centre, "pitch": degrees, "looks": [bearing of each strip], "cars": {photo: [[x0, y0, x1, y1] in shares]}, "from": metres from where on}

usage: python tools/surround_far.py <step> <scene> <dir> ...
"""
import json, math, os, sys
import cv2
import numba
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, minimum_filter1d

HERE = os.path.dirname(os.path.abspath(__file__)); step, scene, D = sys.argv[1:4]; cfg = json.load(open(os.path.join(HERE, "../scenes.json")))[scene]; g = cfg["far"]; M = os.path.join(D, "far"); os.makedirs(M, exist_ok=True)
c = np.load(os.path.join(D, "cameras.npz"), allow_pickle=True); cam = {str(n): (c["R"][i].astype(float), c["C"][i].astype(float), c["orig"][i], c["size"][i]) for i, n in enumerate(c["names"])}
if os.path.exists(os.path.join(D, "extra.npz")): x_ = np.load(os.path.join(D, "extra.npz")); cam.update({str(n): (x_["R"][i], x_["C"][i], x_["orig"][i], x_["size"][i]) for i, n in enumerate(x_["names"])})
f32 = lambda m: m.astype(np.float32); blur = lambda m, s: cv2.GaussianBlur(f32(m), (0, 0), s); FP, WP, HP = 1860.0, 2640, 1486          # the photos, as pinhole pictures of half their size
k_, Y0, X0, W, H = 1.6, 96, 5, 2448, 864; F = 432 / math.tan(math.radians(25)) * k_; cx, cy = 768 * k_ - X0, 432 * k_ - Y0; CV = np.array([0, 0, float(g["up"])])          # the strips (as in surround_made.py)


def turned(b, p): b, p = math.radians(b), math.radians(p); f_ = np.array([math.sin(b) * math.cos(p), math.cos(b) * math.cos(p), math.sin(p)]); r_ = np.cross(f_, [0, 0, 1.0]); r_ /= np.linalg.norm(r_); return np.stack([r_, -np.cross(r_, f_), f_])


@numba.njit(parallel=True, fastmath=True)
def cast(rays, C, r0, st, zw, nb, nr, t0, t1, n):
    """How far along each ray the land is (0: none)."""
    out = np.zeros(rays.shape[0], np.float32); ks = (t1 / t0) ** (1 / n)
    for i in numba.prange(rays.shape[0]):
        t, was, tw = t0, -1.0, t0; d0, d1, d2 = rays[i]
        for _ in range(n):
            X, Y, Zz = C[0] + d0 * t, C[1] + d1 * t, C[2] + d2 * t; q = min(max(math.log(max(math.hypot(X, Y), r0) / r0) / st, 0.0), nr - 1.001); a = math.atan2(X, Y) / (2 * math.pi) * nb
            if a < 0: a += nb
            y0, x0 = int(q), int(a); fy, fx = q - y0, a - x0; gap = Zz - ((zw[y0, x0] * (1 - fx) + zw[y0, x0 + 1] * fx) * (1 - fy) + (zw[y0 + 1, x0] * (1 - fx) + zw[y0 + 1, x0 + 1] * fx) * fy)
            if gap < 0 and was >= 0: out[i] = tw + (t - tw) * was / (was - gap); break
            was, tw = gap, t; t *= ks
    return out


def land(s, ray, C, t0=20.0, t1=4000.0, n=900): z = s["z"].astype(np.float32); return cast(ray.reshape(-1, 3).astype(np.float64), C.astype(np.float64), float(s["r"][0]), float(s["step"]), np.concatenate([z, z[:, :2]], 1), z.shape[1], z.shape[0], t0, t1, n).reshape(ray.shape[:-1])


def rays(R, f, w, h, ox, oy): x, y = np.meshgrid((np.arange(w) + .5 - ox) / f, (np.arange(h) + .5 - oy) / f); return np.stack([x, y, np.ones_like(x)], -1) @ R


surface = lambda name="surface.npz": dict(np.load(os.path.join(D, name)))
if step == "shots":
    s = surface(); mod = None; mz = np.load(os.path.join(D, "model_depth.npz")); names = [str(n) for n in c["names"]]
    for name in g["photos"]:
        R, C, o, size = cam[name]; x, y = np.meshgrid((np.arange(WP) + .5 - WP / 2) / FP, (np.arange(HP) + .5 - HP / 2) / FP); r2 = x * x + y * y; rad = 1 + o[4] * r2 + o[5] * r2 * r2; u, v = o[0] * (x * rad + 2 * o[6] * x * y + o[7] * (r2 + 2 * x * x)) + o[2], o[1] * (y * rad + o[6] * (r2 + 2 * y * y) + 2 * o[7] * x * y) + o[3]
        z = np.load(os.path.join(D, "mono", name + ".npz")); key = max((q for q in z if q.startswith("d0_")), key=lambda q: int(q[3:])); d, sk = z[key], z["s" + key[1:]]; hh, ww = d.shape; x0, y0, x1, y1 = z["b0"]; to = lambda m, o_=cv2.INTER_LINEAR: cv2.remap(f32(m), f32((u / size[0] - x0) / (x1 - x0) * ww - .5), f32((v / size[1] - y0) / (y1 - y0) * hh - .5), o_, borderValue=0); d, sk = to(d), to(sk); frame = (u > 8) & (v > 8) & (u < size[0] - 8) & (v < min(size[1] - 8, y1 * size[1] - 20)) & (d > 0)
        im = cv2.imread(os.path.join(os.path.expanduser(str(c["photos"])), name)); rgb = cv2.remap(cv2.GaussianBlur(im, (0, 0), .7), f32(u - .5), f32(v - .5), cv2.INTER_LINEAR)
        if name in names: i = names.index(name); clear, near = (cv2.resize(f32(m), (WP, HP)) for m in (mz["clear"][i], mz["depth"][i]))
        else:
            sys.path.insert(0, HERE); import visitor; mod = mod or visitor.load(scene, os.path.join(HERE, "..", g["model"])); w_, h_ = WP // 3, HP // 3; Rc = np.ascontiguousarray(R); _, T, dep, *_ = visitor.draw(mod["enu"], mod["cov6"], mod["opacity"], mod["rgb"], np.hypot(*mod["enu"][:, :2].T) < 30, Rc, np.ascontiguousarray(-Rc @ C), FP / 3, w_ / 2, h_ / 2, w_, h_, .3, 0.0); clear, near = (cv2.resize(f32(m), (WP, HP)) for m in (T * 255, dep / np.maximum(1 - T, 1e-3)))
        ray = rays(R, FP, WP, HP, WP / 2, HP / 2); T = np.zeros((HP, WP), np.float32); T[::2, ::2] = land(s, ray[::2, ::2], C, 24.0); T = cv2.resize(T[::2, ::2], (WP, HP), interpolation=cv2.INTER_NEAREST); b_ = f32(rgb); blue = (b_[..., 0] - b_[..., 2] > 25) & (b_[..., 0] > 120); pale = (b_.min(-1) > 150); sky = frame & ((sk > .5) | ((blue | pale) & (cv2.dilate((sk > .3).astype(np.uint8), np.ones((9, 9))) > 0)))
        # its depths to metres, from both ends: near by the model's own measured depths, far off the land's lie; in between a curve that only rises
        lt = np.log(np.maximum(T, 1)); steep = np.hypot(cv2.Sobel(lt, 5, 1, 0) / 8, cv2.Sobel(lt, 5, 0, 1) / 8) > .03; ld = np.log(np.maximum(d, 1e-6)); near_ = frame & ~sky & (clear < 30) & (near > 1.5) & (near < 18); x_, t_ = ld[near_][::23], np.log(near[near_])[::23]; A = np.stack([x_, np.ones(len(x_))], 1); w = np.ones(len(x_))
        for _ in range(25): fit = np.linalg.lstsq(A * w[:, None], t_ * w, rcond=None)[0]; w = 1 / np.sqrt(np.maximum(np.abs(t_ - A @ fit), .04))
        fit[0] = np.clip(fit[0], .7, 2); fit[1] = np.median(t_ - x_ * fit[0]); wall = frame & ~sky & (clear < 60) & (near > 1) & (near < 12); beyond = np.percentile(ld[wall], 98) if wall.sum() > 5000 else -9; ties = frame & ~sky & (T > 30) & (T < 900) & ~cv2.dilate(steep.astype(np.uint8), np.ones((5, 5))).astype(bool) & ~((clear < 60) & (near < 14)) & (ld > beyond); ok_ = np.abs(t_ - A @ fit) < .35; xs, ts, ws = [], [], []
        for q_, m_, share in ((x_[ok_], t_[ok_], 1.0), (ld[ties][::23], lt[ties][::23], 1.0)):
            if len(q_) < 400: continue
            for part in np.array_split(np.argsort(q_), 30): xs.append(np.median(q_[part])); ts.append(np.median(m_[part])); ws.append(share)
        o_ = np.argsort(xs); xs, ts = np.array(xs)[o_], np.array(ts)[o_]; blocks = []
        for q_ in ts:          # (the rising curve nearest to them)
            blocks.append([q_, 1])
            while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]: b_, a_ = blocks.pop(), blocks.pop(); n_ = a_[1] + b_[1]; blocks.append([(a_[0] * a_[1] + b_[0] * b_[1]) / n_, n_])
        ts = np.concatenate([[q_[0]] * q_[1] for q_ in blocks]); base = np.interp(ld, xs, gaussian_filter1d(ts, 1.5)) + np.where(ld < xs[0], (ld - xs[0]) * fit[0], np.where(ld > xs[-1], (ld - xs[-1]) * .8, 0)); e = np.where(ties, lt - base, 0); good = ties & (np.abs(e) < .6); out_ = 0
        for sg in (160, 60): n_ = blur(good, sg); q = blur(np.where(good, e - out_, 0), sg) / np.maximum(n_, 1e-4) * np.clip(n_ / .06, 0, 1); out_ = out_ + q
        far0 = np.exp(base) > g["from"]; Z = np.exp(base + np.where(far0, out_, 0)); is_far = frame & ~sky & (Z > g["from"]); is_far = cv2.morphologyEx(is_far.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))) > 0; lab_, st_ = cv2.connectedComponentsWithStats(is_far.astype(np.uint8))[1:3]
        for q_ in range(1, len(st_)): m_ = lab_ == q_; is_far &= ~m_ if st_[q_, 4] < 3000 or np.percentile(Z[m_], 95) < 60 else True          # (a bush over the wall)
        for x0, y0, x1, y1 in g.get("cars", {}).get(name, []): is_far[int(y0 * HP):int(y1 * HP), int(x0 * WP):int(x1 * WP)] = False
        Z = np.where(sky, 1e6, Z); np.savez(os.path.join(M, name + ".npz"), Z=f32(Z), rgb=rgb, far=is_far, sky=sky, frame=frame, R=R, C=C); print(f"  {name}: near by {np.median(np.abs(t_ - np.interp(x_, xs, ts))):.0%} off the model, {good.sum() / 1e3:.0f}k pixels of the land put the far part to scale, {np.median(np.abs((e - out_)[good])) if good.any() else 0:.1%} left over; {is_far.mean():.0%} of it is far ground, {np.percentile(Z[is_far], [5, 50, 95]).round() if is_far.any() else '-'} m", flush=True)
        cv2.imwrite(os.path.join(M, name[:-4] + "_look.jpg"), cv2.resize(np.concatenate([np.where(is_far[..., None], rgb, rgb // 4), cv2.applyColorMap((np.clip(np.log(np.maximum(Z, 1) / 20) / math.log(40), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)], 1), None, fx=.34, fy=.34, interpolation=cv2.INTER_AREA))

if step == "lift":
    f0 = os.path.join(D, "surface_before_far.npz")
    if not os.path.exists(f0): np.savez(f0, **surface())
    s = surface("surface_before_far.npz"); r, z = s["r"].astype(float), s["z"].astype(float); nr, nb = z.shape; top = np.full((len(g["photos"]), nb), np.nan); dist = np.full_like(top, np.nan)
    for j, name in enumerate(g["photos"]):
        q = np.load(os.path.join(M, name + ".npz")); far, sky, Z = q["far"], q["sky"], q["Z"].astype(float); line = far & np.roll(sky, 4, 0) & np.roll(sky, 9, 0); line[:12] = False; v, u = np.nonzero(line); ray = np.stack([(u + .5 - WP / 2) / FP, (v + .5 - 3 - HP / 2) / FP, np.ones(len(u))], 1) @ q["R"]; P = ray * Z[v, u][:, None] + q["C"]; d = np.hypot(P[:, 0], P[:, 1]); b = (np.degrees(np.arctan2(P[:, 0], P[:, 1])) % 360 / 360 * nb).astype(int); e = P[:, 2] / d; hill = d > 110
        for k in np.unique(b[hill]): m = hill & (b == k); top[j, k] = np.median(e[m]); dist[j, k] = np.median(d[m])
    import warnings; warnings.simplefilter("ignore"); photo = np.nanmedian(top, 0); rest = np.abs(top - photo); print(f"  the photos' skyline: {np.isfinite(photo).mean():.0%} of the circle, they agree to {np.degrees(np.nanmedian(rest[np.isfinite(top).sum(0) > 1] if (np.isfinite(top).sum(0) > 1).any() and False else rest[:, np.isfinite(top).sum(0) > 1])):.2f} degrees")
    e = z / r[:, None]; e[r < 90] = -9; at = e.argmax(0); mine = e.max(0); rc = r[at]; close_ = z / r[:, None]; close_[(r < 20) | (r >= 90)] = -9; close_ = np.maximum.reduce([np.roll(close_.max(0), q) for q in range(-6, 7)]); ok = np.isfinite(photo) & (close_ < photo - .012) & (np.abs(photo - mine) < .035); gap = np.where(ok, photo - mine, 0); x3 = np.concatenate([gap] * 3); w3 = np.concatenate([ok.astype(float)] * 3); near = gaussian_filter1d(w3, 3); fill = gaussian_filter1d(x3 * w3, 3) / np.maximum(near, 1e-4); wide = gaussian_filter1d(w3, 60); far_ = gaussian_filter1d(x3 * w3, 60) / np.maximum(wide, 1e-4) * np.clip(wide / .3, 0, 1); g3 = np.where(near > .5, fill, far_); g3 = gaussian_filter1d(minimum_filter1d(g3, 5), 1.5)[nb:2 * nb] - .0012; print(f"  the land's skyline was {np.degrees(np.percentile(gap[ok], [5, 50, 95])).round(2)} degrees under theirs; its crest {np.percentile(rc[ok], [5, 50, 95]).round()} m off")
    up = np.clip((np.log(r)[:, None] - np.log(70)) / (np.log(np.maximum(.7 * rc, 110)) - np.log(70)), 0, 1); up = up * up * (3 - 2 * up); by = g3 * np.where(g3 > 0, np.minimum(r[:, None], rc), np.minimum(r[:, None], 6000)) * up; by[:, ] *= ~s["sea_mask"]; s["z"] = f32(z + by); s["ground"] = f32(s["ground"] + by); np.savez(os.path.join(D, "surface.npz"), **s); np.savez(os.path.join(M, "skyline.npz"), photo=photo, land=mine, crest=rc, gap=g3)


@numba.njit(parallel=True, fastmath=True)
def warp(rays_, T, Cv, R, C, Z, good, f, w, h, lo, hi, n):
    """For each ray from Cv, where along it (near T, the land) a photo's own measured ground is, and which of its pixels shows it."""
    N = rays_.shape[0]; out = np.zeros((N, 3), np.float32); ks = (hi / lo) ** (1 / n)
    for i in numba.prange(N):
        if T[i] <= 0: continue
        t = T[i] * lo; before = np.nan; tb = t; ub = vb = 0.0
        for _ in range(n):
            X = Cv + rays_[i] * t - C; zc = R[2, 0] * X[0] + R[2, 1] * X[1] + R[2, 2] * X[2]; gap = np.nan
            if zc > 1:
                u, v = (R[0, 0] * X[0] + R[0, 1] * X[1] + R[0, 2] * X[2]) / zc * f + w / 2, (R[1, 0] * X[0] + R[1, 1] * X[1] + R[1, 2] * X[2]) / zc * f + h / 2; x, y = int(u), int(v)
                if x >= 1 and y >= 1 and x < w - 2 and y < h - 2:
                    gap = math.log(Z[y, x] / zc)
                    if before > 0 and gap <= 0 and before < .12 and gap > -.12 and good[y, x]: a = before / (before - gap); out[i, 0] = tb + (t - tb) * a; out[i, 1] = ub + (u - ub) * a; out[i, 2] = vb + (v - vb) * a; break
                    ub, vb = u, v
            before, tb = gap, t; t *= ks
    return out


def strip(k): b = g["looks"][k]; R = turned(b, g["pitch"]); return R, rays(R, F, W, H, cx, cy)


where = lambda P: (np.hypot(P[..., 0], P[..., 1]), np.degrees(np.arctan2(P[..., 0], P[..., 1])) % 360)
if step == "views":
    for k in range(len(g["looks"])): f_ = turned(g["looks"][k], g["pitch"])[2]; print(",".join(f"{q:.3f}" for q in CV) + ">" + ",".join(f"{q:.3f}" for q in CV + 40 * f_))

if step == "real":          # the photos' far ground in every strip, one tone
    s = surface(); n = len(g["looks"]); shots = [np.load(os.path.join(M, q + ".npz")) for q in g["photos"]]; shots = [dict(Z=q["Z"], rgb=q["rgb"], far=q["far"], R=q["R"], C=q["C"], sky=q["sky"]) for q in shots]; got = []
    for q in shots: q["good"] = cv2.erode(q["far"].astype(np.uint8), np.ones((5, 5))) > 0; q["good"] |= q["far"] & (cv2.dilate(q["sky"].astype(np.uint8), np.ones((9, 9))) > 0) & (cv2.erode((q["far"] | q["sky"]).astype(np.uint8), np.ones((5, 5))) > 0); q["edge"] = cv2.distanceTransform(cv2.copyMakeBorder((q["far"] | q["sky"]).astype(np.uint8)[1:-1, 1:-1], 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)
    for k in range(n):
        R, ray = strip(k); T = land(s, ray, CV); up = T.copy(); up[up == 0] = np.nan; rows = np.where(np.isfinite(up).any(0), np.isfinite(up).argmax(0), -1)
        for x in np.flatnonzero(rows > 0): up[max(rows[x] - 60, 0):rows[x], x] = up[min(rows[x] + 2, H - 1), x]
        up = np.nan_to_num(up); layers = []
        for q in shots:
            o = warp(ray.reshape(-1, 3), up.ravel().astype(np.float64), CV, q["R"].astype(float), q["C"].astype(float), q["Z"], q["good"], FP, WP, HP, .5, 1.8, 360).reshape(H, W, 3); t, u, v = o[..., 0], o[..., 1], o[..., 2]; col = cv2.remap(q["rgb"], u - .5, v - .5, cv2.INTER_LINEAR, borderValue=0); hit = t > 0; e = cv2.remap(f32(q["edge"]), u - .5, v - .5, cv2.INTER_LINEAR); P = ray * t[..., None] + CV; A = P - q["C"]; ang = np.degrees(np.arccos(np.clip((A * ray).sum(-1) / np.maximum(np.linalg.norm(A, axis=-1) * np.linalg.norm(ray, axis=-1), 1e-6), -1, 1)))
            du, dv = [[cv2.Sobel(q_, cv2.CV_32F, *a_, ksize=3) / 8 for a_ in ((1, 0), (0, 1))] for q_ in (u, v)]; sharp = dv[1]; a_, b_ = du[0] ** 2 + du[1] ** 2 + dv[0] ** 2 + dv[1] ** 2, np.abs(du[0] * dv[1] - du[1] * dv[0]); least = b_ / np.sqrt(np.maximum(a_, 1e-6)); fine = f32(hit & (least > .3) & (np.sqrt(a_) < 9)); hit &= (blur(fine, 2.5) > .55); hit = cv2.morphologyEx(hit.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7))) > 0; n_c, lab_, st_, _ = cv2.connectedComponentsWithStats(hit.astype(np.uint8)); hit &= np.where(np.arange(n_c) > 0, st_[:, 4] > 900, False)[lab_]; t = np.where(hit, t, 0)          # (a photo's pixel drawn out over several isn't worth having)
            cost = (ang / 6) ** 2 + 1.5 * np.exp(-e / 60) + .7 * np.maximum(-np.log2(np.clip(np.abs(sharp), .02, 4)), 0) + 1.2 * np.abs(np.log(np.maximum(t, 1) / np.maximum(up, 1))); layers.append((t, col, np.where(hit, cost, 1e3)))
        got.append((T, layers)); print(f"  strip {k} ({g['looks'][k]}): " + ", ".join(f"{q[4:8]} {(l[0] > 0).mean():.0%}" for q, l in zip(g["photos"], layers) if (l[0] > 0).mean() > .004), flush=True)
    J = len(shots); lin = lambda q: (np.maximum(q, 0) / 255) ** 2.2; A, y = [], []          # tones: what two photos both show has to look alike
    for T, L in got:
        for i in range(J):
            for j in range(i):
                m = (L[i][0] > 0) & (L[j][0] > 0) & (np.abs(np.log(np.maximum(L[i][0], 1) / np.maximum(L[j][0], 1))) < .12)
                if m.sum() > 3000: a = np.zeros(J); a[i], a[j] = 1, -1; w = math.sqrt(m.sum() / 1e4); A.append(a * w); y.append(-w * (np.log(lin(L[i][1][m]).mean(0)) - np.log(lin(L[j][1][m]).mean(0))))
    A.append(np.ones(J) * .3); y.append(np.zeros(3)); A = np.concatenate([np.array(A), .15 * np.eye(J)]); gain = np.exp(np.linalg.lstsq(A, np.concatenate([np.array(y), np.zeros((J, 3))]), rcond=None)[0]); print("  tones (b g r):", {q[4:8]: gain[j].round(2).tolist() for j, q in enumerate(g["photos"])})
    for k, (T, L) in enumerate(got):
        cost = np.stack([l[2] for l in L]); smooth = np.stack([blur(np.minimum(q, 12), 6) for q in cost]) + np.where(cost < 900, 0, 1e3); lab = smooth.argmin(0); has = (cost < 900).any(0); W_ = np.stack([blur((lab == j) & has, 5) * (cost[j] < 900) for j in range(J)]); W_ /= np.maximum(W_.sum(0), 1e-6); col = sum(W_[j][..., None] * lin(L[j][1]) * gain[j] for j in range(J)); Z = np.take_along_axis(np.stack([l[0] for l in L]), lab[None], 0)[0]; np.savez(os.path.join(M, f"real{k}.npz"), rgb=(np.clip(col, 0, 1) ** (1 / 2.2) * 255).round().astype(np.uint8), has=has, Z=f32(Z), T=T, lab=lab.astype(np.uint8)); cv2.imwrite(os.path.join(M, f"real{k}.jpg"), np.where(has[..., None], np.clip(col, 0, 1) ** (1 / 2.2) * 255, np.where((T > 0)[..., None], 90, 200)).astype(np.uint8))


# --- the strips: all from one point, so one strip's picture lies on another's by a mere turn
lin = lambda q: (np.maximum(f32(q), 0) / 255) ** 2.2; gam = lambda q: np.maximum(q, 0) ** (1 / 2.2) * 255; w8 = lambda n, q: cv2.imwrite(os.path.join(M, n), np.clip(q, 0, 255).round().astype(np.uint8)); grey = lambda q: cv2.cvtColor(np.clip(q, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)


def at_strip(j, dirs):
    """Where directions from the panorama's place fall in strip j, and whether they do."""
    q = dirs @ turned(g["looks"][j], g["pitch"]).T; z_ = np.maximum(q[..., 2], 1e-3); u, v = q[..., 0] / z_ * F + cx, q[..., 1] / z_ * F + cy; return u, v, (q[..., 2] > .2) & (u > 6) & (v > 6) & (u < W - 6) & (v < H - 6)


def sample(m, u, v, o=cv2.INTER_LINEAR): return cv2.remap(m, f32(u - .5), f32(v - .5), o, borderValue=0)


FROM = g.get("paint_from", g["from"])
if step == "start":
    k = int(sys.argv[4]); q = np.load(os.path.join(M, f"real{k}.npz")); has, T = q["has"], q["T"]; R, ray = strip(k); s = surface(); pk = np.load(os.path.join(D, "paint.npz")); TH, TW = pk["filled"].shape; ring = np.load(os.path.join(D, "layout.npz"))["ring"]
    P = ray * T[..., None] + CV; d = np.hypot(P[..., 0], P[..., 1]); a_ = np.arctan2(P[..., 0], P[..., 1]) % (2 * np.pi) / (2 * np.pi); row = np.interp(np.log(np.maximum(d, 1)), np.log(s["r"]), np.arange(len(s["r"]))); rg = ring[:, (a_[0] * 0).astype(int)] if False else ring; nb = ring.shape[1]; mean_ = rg.mean(1); y_ = np.interp(row, mean_, np.arange(len(mean_)))          # (which row of the land's picture lies there: each bearing's own rows, found from the mean ones by two corrections)
    for _ in range(4): at_ = cv2.remap(f32(np.concatenate([rg, rg[:, :1]], 1)), f32(a_ * nb), f32(y_), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); y_ = np.clip(y_ + (row - at_) / np.interp(y_, np.arange(len(mean_)), np.maximum(np.gradient(mean_), .05)), 0, len(mean_) - 1)
    pick = lambda m, o_=cv2.INTER_LINEAR: cv2.remap(m, f32(a_ * TW - .5), f32(y_ / 1024 * TH - .5), o_, borderMode=cv2.BORDER_REPLICATE); page = np.where((T > 0)[..., None], f32(pick(pk["rgb"])[..., ::-1]), np.array([225, 190, 150.], np.float32)); proven = (T > 0) & (cv2.erode((pick(f32(pk["filled"])) < .3).astype(np.uint8), np.ones((5, 5))) > 0) & (d > FROM); proven = cv2.morphologyEx(proven.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9))) > 0; near_ = proven & (d < g.get("proven_to", 60)); has = has & ~near_; bit = has & (d < 75); n_c, lab_, st_, _ = cv2.connectedComponentsWithStats(bit.astype(np.uint8)); has &= ~(bit & np.where(np.arange(n_c) > 0, st_[:, 4] < 45000, False)[lab_])          # (scraps between walls and bushes say little and stand in the way)
    raw = np.where(has[..., None], f32(q["rgb"]), page); known = has | proven
    for j in range(k):          # what is painted already stays
        f_ = os.path.join(M, f"picture{j}.png")
        if not os.path.exists(f_): continue
        u, v, on = at_strip(j, ray); edge = np.minimum(np.minimum(u, W - u), 200) > 40; done = sample(f32((lambda z_: z_["done"] | z_["plain"])(np.load(os.path.join(M, f"mask{j}.npz")))), u, v) > .99; new = on & edge & done & ~known; raw = np.where(new[..., None], sample(cv2.imread(f_), u, v, cv2.INTER_CUBIC), raw); known |= new
    m = ((T > 0) & ~known & (d > FROM) & (d < g.get("till", {}).get(str(g["looks"][k]), 1e9))).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5))); m = (cv2.morphologyEx(np.pad(m, 40, mode="edge"), cv2.MORPH_CLOSE, np.ones((15, 15)))[40:-40, 40:-40] > 0) & ~known & (T > 0)
    ref = f32(known & (T > 0)); tone, sure = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32); L = lin(raw)          # its tone: that of what is known about it, first close by, then farther off
    for sx, sy in ((25, 10), (90, 25), (320, 60), (900, 200)): b2 = lambda q_: cv2.GaussianBlur(q_, (0, 0), sx, sigmaY=sy); n_ = b2(ref); w = np.clip(n_ / .15, 0, 1) * (1 - sure); tone += (np.stack([b2(L[..., j] * ref) for j in range(3)], -1) / np.maximum(n_, 1e-5)[..., None]) * w[..., None]; sure += w
    tone = np.where(sure[..., None] > .02, tone / np.maximum(sure, 1e-3)[..., None], L); rng = np.random.default_rng(3 + k); n2 = lambda a, b_: (lambda q_: q_ / q_.std())(cv2.GaussianBlur(f32(rng.standard_normal((H, W))), (0, 0), a, sigmaY=b_)); mottle = (.16 * n2(16, 6) + .14 * n2(6, 3) + .12 * n2(2, 1.3))[..., None]; soft = blur(m, 3)[..., None]; out = raw * (1 - soft) + gam(tone * np.exp(mottle)) * soft; out = np.where(known[..., None], raw, out)
    w8(f"start{k}.png", out); w8(f"raw{k}.png", raw); np.savez(os.path.join(M, f"mask{k}.npz"), paint=m, has=has, known=known, plain=proven & (d < 40)); print(f"  strip {k} ({g['looks'][k]}): the five photos {has.mean():.0%}, proven before {(proven & ~has).mean():.0%}, painted before {(known & ~has & ~proven).mean():.0%}, to paint {m.mean():.0%}")

if step == "fit":
    k = int(sys.argv[4]); q = np.load(os.path.join(M, f"mask{k}.npz")); m, has, known = q["paint"], q["has"], q["known"]; plain = q["plain"]; raw, got = (f32(cv2.imread(f)) for f in (os.path.join(M, f"raw{k}.png"), sys.argv[5])); keep = cv2.erode((~m).astype(np.uint8), np.ones((9, 9))) > 0; sure = cv2.erode(known.astype(np.uint8), np.ones((7, 7))) > 0; A = np.eye(2, 3, dtype=np.float32); best = -1
    for way in (None, cv2.MOTION_TRANSLATION, cv2.MOTION_AFFINE):          # (the simplest that fits: with little known ground an affine one can run off)
        a_ = np.eye(2, 3, dtype=np.float32)
        if way is not None:
            try: _, a_ = cv2.findTransformECC(grey(raw), grey(got), a_, way, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), sure.astype(np.uint8) * 255, 5)
            except cv2.error: continue
        ends = np.array([[0, 0, 1], [W, 0, 1], [0, H, 1], [W, H, 1]], float); off = np.linalg.norm(ends @ a_.T - ends[:, :2], axis=1).max(); p_, q_ = f32(grey(raw))[sure], f32(grey(cv2.warpAffine(got, a_, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)))[sure]; like = np.corrcoef(p_, q_)[0, 1]; print(f"    {way}: alike {like:.3f}, off by {off:.0f} at worst")
        if off < 30 and like > best + .01: best, A = like, a_
    got = cv2.warpAffine(got, A, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(grey(raw), grey(got), None); w_ = f32(keep & (np.linalg.norm(flow, axis=-1) < 14)) * np.where(sure, 1, .1); n_ = blur(w_, 25); flow = np.stack([blur(flow[..., j] * w_, 25) / (n_ + .02) for j in (0, 1)], -1); xx, yy = np.meshgrid(np.arange(W), np.arange(H)); got = cv2.remap(got, f32(xx + flow[..., 0]), f32(yy + flow[..., 1]), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    ref = f32(known & (raw.max(-1) < 235)); a_, b_ = lin(raw), lin(got); gain = np.stack([(blur(a_[..., j] * ref, 120) + 2e-3 * (a_[..., j] * ref).mean() / ref.mean()) / (blur(b_[..., j] * ref, 120) + 2e-3 * (b_[..., j] * ref).mean() / ref.mean()) for j in range(3)], -1).clip(.55, 1.8); got = b_ * gain; a0 = lin(cv2.imread(os.path.join(M, f"start{k}.png"))); body = f32(m & (raw.max(-1) < 240)); n_ = blur(body, 70) + 1e-4; low = lambda q_: np.stack([blur(q_[..., j] * body, 70) for j in range(3)], -1) / n_[..., None]; pull = np.clip((low(a0) + .004) / (low(got) + .004), .4, 1.6) ** g.get("pull", .75); got = gam(got * pull)          # (its broad colours: those of the real ground beside it)
    s_ = np.maximum(blur(m, 2.5) * ~known, m)[..., None]; out = got * s_ + raw * (1 - s_); w8(f"picture{k}.png", out); np.savez(os.path.join(M, f"mask{k}.npz"), paint=m, has=has, known=known, plain=plain, done=(m | known) & ~plain)
    print(f"  strip {k}: laid back by {np.abs(A[:, 2]).max():.1f} pixels, then by {np.percentile(np.linalg.norm(flow, axis=-1)[m], [50, 98]).round(1)}; colour times {np.median(gain[m], 0)[::-1].round(2)} (r g b)")

if step == "land":
    again = "again" in sys.argv; f_ = os.path.join(D, "above.npz" if again else "paint.npz"); pk = dict(np.load(f_)); s = surface(); r, z = s["r"].astype(float), s["z"]; nr, nb = z.shape; TH, TW = pk["rgb"].shape[:2]; ring = np.load(os.path.join(D, "layout.npz"))["ring"]; wr = lambda m_: f32(np.concatenate([m_, m_[:, :2]], 1)); xx, yy = np.meshgrid(f32((np.arange(TW) + .5) / TW * nb), f32((np.arange(TH) + .5) / TH * 1024)); at = cv2.remap(wr(ring), xx, yy, cv2.INTER_LINEAR); dist = np.exp(np.interp(at, np.arange(nr), np.log(r))); zt = cv2.remap(wr(z), xx, at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); az = xx / nb * 2 * np.pi
    P = np.stack([dist * np.sin(az), dist * np.cos(az), zt], -1) - CV; sum_, wt, real, whole = np.zeros((TH, TW, 3), np.float32), *(np.zeros((TH, TW), np.float32) for _ in range(3))
    for k in range(len(g["looks"])):
        q, o = np.load(os.path.join(M, f"mask{k}.npz")), np.load(os.path.join(M, f"real{k}.npz")); u, v, on = at_strip(k, P); T = o["T"]; Tn = cv2.dilate(T, np.ones((3, 3))); see = sample(Tn, u, v, cv2.INTER_NEAREST); deep = (P @ turned(g["looks"][k], g["pitch"]).T)[..., 2]; see = on & (see > 0) & (deep < see * 1.06 + .3); use = sample(f32(cv2.erode(q["done"].astype(np.uint8), np.ones((3, 3)))), u, v); w = np.clip(np.minimum(u, W - u) / 260, .01, 1) ** 2 * (use > .5) * see * np.clip((dist - FROM) / 3, 0, 1); pic = cv2.imread(os.path.join(M, f"picture{k}.png"))[..., ::-1]; sum_ += lin(sample(pic, u, v)) * w[..., None]; wt += w; whole += np.clip(np.minimum(u, W - u) / 300 - .05, 0, 1) * (use > .5) * see; real += sample(f32(o["has"]), u, v) * w
    put = gam(sum_ / np.maximum(wt, 1e-6)[..., None]); real /= np.maximum(wt, 1e-6); sea = np.load(os.path.join(D, "paint.npz"))["sea"]; on = (wt > 1e-3) & ~sea; mix = gaussian_filter(f32(on), 2.0) * 2 - 1; mix = (np.clip(mix, 0, 1) * np.clip(gaussian_filter(whole, 2) * 1.1, 0, 1) * on * np.clip((dist - FROM) / 3, 0, 1))[..., None]
    G = P + CV; du, dv = np.roll(G, -4, 1) - np.roll(G, 4, 1), np.empty_like(G); dv[4:-4] = G[8:] - G[:-8]; dv[:4], dv[-4:] = dv[4], dv[-5]; nrm = np.cross(du, dv); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-9; nrm *= np.sign(nrm[..., 2:]) + (nrm[..., 2:] == 0); faces = -(P * nrm).sum(-1) / np.maximum(np.linalg.norm(P, axis=-1), 1); del du, dv, nrm; faces = gaussian_filter(f32(faces), 3); level = np.clip((faces / np.maximum((CV[2] + 1) / np.maximum(dist, 1), 1e-3) - .25) / .3, 0, 1); level = np.where(dist < 90, level, 1); mix *= gaussian_filter(f32(level), 3)[..., None]          # (a slope that turns away shows from there only in streaks)
    away = np.ones((TH, TW), np.float32); deg = az * 180 / np.pi          # (what the land had better already: "leave", [bearing, bearing, metres, metres])
    for b0, b1, d0, d1 in g.get("leave", []): away *= 1 - np.clip(np.minimum(deg - b0, b1 - deg) / 3, 0, 1) * np.clip(np.minimum(dist - d0, d1 - dist) / 4, 0, 1)
    mix *= gaussian_filter(away, 1.5)[..., None]; own = mix[..., 0] > .85; first = np.where(own.any(0), own.argmax(0), 0); first = np.round(gaussian_filter1d(np.minimum.reduce([np.roll(first, q_) for q_ in range(-12, 13, 4)]).astype(float) + 14, 20, mode="wrap")).astype(int); ri = np.arange(TH)[:, None]; free = np.load(os.path.join(D, "paint.npz"))["filled"]          # nearer than the strips reach: the ground mirrored at their lower edge
    src = np.clip(2 * first[None] - ri, 0, TH - 1); ci = np.broadcast_to(np.arange(TW)[None], (TH, TW)); src = np.broadcast_to(src, (TH, TW)); ahead = (ri < first[None]) & (dist > FROM) & (dist < 40) & free & ~sea & own[src, ci]; w2 = gaussian_filter(f32(ahead), 2.5) * ahead * np.clip((dist - FROM) / 3, 0, 1) * away * (1 - mix[..., 0]); put = np.where((w2 > mix[..., 0])[..., None], put[src, ci], put); mix = np.maximum(mix, w2[..., None]); print(f"  mirrored at the strips' lower edge: {w2.mean():.2%}")
    # what the panorama's place can't see (behind an outcrop, over a brow) shows from higher up: ground of the same distance from beside it, so that its plants have the right size
    for b0, d0, r0 in g.get("wipe", []): mix *= np.clip((np.hypot(G[..., 0] - d0 * math.sin(math.radians(b0)), G[..., 1] - d0 * math.cos(math.radians(b0))) - r0) / .6, 0, 1)[..., None]
    q4 = 4; small = lambda m: cv2.resize(f32(m), (TW // q4, TH // q4), interpolation=cv2.INTER_AREA); reach = np.interp(deg, *zip(*g.get("clone_to", [[0, 400], [360, 400]]))); hole = small(free & ~sea & (dist > FROM + 1) & (dist < reach) & (mix[..., 0] < .6) & ((away > .5) | (dist > 40))) > .5; have = small((mix[..., 0] > .85) & ~sea) > .95; have &= small(np.linalg.norm(np.stack([np.zeros_like(dist), dist]), axis=0) < 420) > .5; h_, w_ = hole.shape; ys, xs = np.arange(h_)[:, None], np.arange(w_)[None]; tint = cv2.resize(put, (w_, h_), interpolation=cv2.INTER_AREA); move = np.zeros((h_, w_), np.int32); filled_ = np.zeros((h_, w_), bool); gains = np.ones((h_, w_, 3), np.float32)
    n_c, lab_ = cv2.connectedComponents(cv2.dilate(hole.astype(np.uint8), np.ones((3, 3))))
    for q_ in range(1, n_c):
        yy, xx_ = np.nonzero((lab_ == q_) & hole)
        if len(yy) < 6: continue
        for x0 in range(xx_.min(), xx_.max() + 1, 170):          # (wide ones in parts of 30 degrees)
            m_ = (xx_ >= x0) & (xx_ < x0 + 170); y_, x_ = yy[m_], xx_[m_]
            for _ in range(5):
                if len(y_) < 6: break
                best, bs = 0, 0
                for s_ in sorted((k_ * d_ for k_ in range(6, 620, 6) for d_ in (1, -1)), key=abs):
                    c_ = have[y_, (x_ + s_) % w_].mean() - abs(s_) / 6000
                    if c_ > best + .005: best, bs = c_, s_
                    if best > .97: break
                if best < .1: break
                ok_ = have[y_, (x_ + bs) % w_]; a_, b_ = y_[ok_], x_[ok_]; move[a_, b_] = bs; filled_[a_, b_] = True; ring_ = have & (cv2.dilate(np.isin(np.arange(h_ * w_).reshape(h_, w_), a_ * w_ + b_).astype(np.uint8), np.ones((9, 13))) > 0)
                if ring_.sum() > 30: gains[a_, b_] = np.clip(lin(np.median(tint[ring_], 0)) / np.maximum(lin(np.median(tint[a_, (b_ + bs) % w_], 0)), 1e-3), .6, 1.5)
                y_, x_ = y_[~ok_], x_[~ok_]
    far_ = cv2.resize(filled_.astype(np.uint8), (TW, TH), interpolation=cv2.INTER_NEAREST) > 0; mv = cv2.resize(move.astype(np.float32), (TW, TH), interpolation=cv2.INTER_NEAREST).astype(int) * q4; gn = cv2.GaussianBlur(cv2.resize(gains, (TW, TH), interpolation=cv2.INTER_NEAREST), (0, 0), 6); take = gam(lin(put[ri, (np.arange(TW)[None] + mv) % TW]) * gn); w3 = np.clip(gaussian_filter(f32(far_), 3) * 2.2 - .4, 0, 1) * cv2.dilate(far_.astype(np.uint8), np.ones((3, 3))) * (1 - mix[..., 0]); put = put * (1 - w3[..., None]) + take * w3[..., None] if False else np.where((far_ & (w3 > 0))[..., None], (put * mix + take * w3[..., None]) / np.maximum(mix + w3[..., None], 1e-3), put); mix = np.clip(mix + w3[..., None], 0, 1); print(f"  hidden from there, laid with ground from beside: {w3.mean():.2%} ({hole.mean():.2%} was bare)")
    tone = lambda im: np.stack([gaussian_filter(im[..., j] * f32(on), (30, 60), mode=("nearest", "wrap")) for j in range(3)], -1) / np.maximum(gaussian_filter(f32(on), (30, 60), mode=("nearest", "wrap")), 1e-3)[..., None]; near = np.clip(gaussian_filter(f32(on), (30, 60), mode=("nearest", "wrap")) / .2, 0, 1)[..., None] * np.clip((900 - dist) / 500, 0, 1)[..., None]; near *= (~sea & np.load(os.path.join(D, "paint.npz"))["filled"])[..., None] * away[..., None]; near = gaussian_filter(near, (1.5, 1.5, 0))

    def laid(base): base = f32(base); shift = np.clip((tone(put) + 4) / (tone(base) + 4), .5, 2) ** near; return (base * shift * (1 - mix) + put * mix).clip(0, 255).round().astype(np.uint8)          # (what no strip shows, behind a brow, takes its surroundings' tone)
    for name in ("rgb", "eye") if again else ("rgb",): pk[name] = laid(pk[name])
    np.savez(f_, **pk); land_ = (dist > FROM) & (dist < 400) & ~sea; print(f"  the land's texture from {g['from']} to 400 m: {(mix[..., 0] * real)[land_].mean():.0%} photos' pixels, {(mix[..., 0] * (1 - real))[land_].mean():.0%} painted, the rest as it was")

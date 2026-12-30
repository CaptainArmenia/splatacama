"""land_dress.py <scene> <version> --over <file.splat> [--from 20] [--to 600] [--gain 1] [--pic out.jpg] [--dry]   the plain beyond the splats gets the grain of the plain that was measured
Round Ña María the splats end 75 m out. Beyond, the ground is the painted sheet, and its picture for looking down (_above) is smooth there: photos from low down show tufts and stones only as streaks along their line of sight. From 15 m up the plain ended in a line, textured on this side, grey paint on the other (29 Dec 2026).
The splats are drawn from straight above; what is level and has no boulder on it is the pattern. Its fine part alone (brighter and darker than the 1.2 m round it, in stops) is laid over the picture beyond, and into the gaps between the splats: pieces of some five metres, each from another place of the pattern, blended so that neither
seams nor a softer strip between them show (three pieces at each spot, their sum divided by the root of their squared weights). The picture keeps its own broad colours, its bushes and stones; where it has as much contrast of its own nothing is added, nor on slopes, on the sea, or on
tracks (paler than the ground on both sides of them). Green and pink patches of single photos (their light, not the ground) are taken back by --even. A second run starts from the picture as it was before the first (shore/<scene>/undressed_*). INVENTED: that such ground goes on there is what the photos show; which tuft stands where is made up. Only the picture for looking down, so nothing changes near the line of the photo that painted a place. No splats, but the file grows. The version must not be live. LOOK at the picture (before, after) and at the page from 15 m up."""
import argparse, json, os, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numba as nb, numpy as np, visitor
from near_middle import above
from shore_lib import Land
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("version"); ap.add_argument("--over", required=True); ap.add_argument("--from", dest="r0", type=float, default=20); ap.add_argument("--to", type=float, default=600); ap.add_argument("--square", type=float, default=76, help="metres from the middle to each side that the pattern is taken from"); ap.add_argument("--gain", type=float, default=1); ap.add_argument("--piece", type=float, default=5); ap.add_argument("--wide", type=float, default=1.2); ap.add_argument("--even", type=float, default=.7, help="so much of a 5 m patch's own tint goes"); ap.add_argument("--pic"); ap.add_argument("--mid", default="", help="the picture's middle, e,n"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args(); t0 = time.time()
A, name, px = f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.version}", .05; L = Land(A, name); from_ = f"{A}/{name}_above.webp"; keep_ = f"{visitor.WORK}/shore/{a.scene}"; os.makedirs(keep_, exist_ok=True); note, kept = f"{keep_}/undressed.json", f"{keep_}/undressed_{a.version}.webp"; was_ = json.load(open(note)) if os.path.exists(note) else {}; again = was_.get(a.version) == [os.path.getsize(from_), int(os.path.getmtime(from_))] and os.path.exists(kept); T = cv2.imread(kept if again else from_); H, W = T.shape[:2]
if not a.dry:
    from scene_check import deployed, versions
    if a.version in versions(deployed(), visitor.site(a.scene))[:2]: sys.exit(f"{a.version} is live: copy it to a new version first")
bl = lambda v, m: cv2.GaussianBlur(v.astype(np.float32), (0, 0), m / px)

# the pattern
n = int(2 * a.square / px); g = visitor.load(a.scene, a.over); im, solid, top = above(g, (0., 0.), 2 * a.square, n, heights=True); del g; ok = solid > .93; E = np.log2(np.maximum(im[..., ::-1] / np.maximum(solid, .5)[..., None], 2)).astype(np.float32); del im; q = np.where(ok, top, 0).astype(np.float32); m = lambda v, s, k: bl(np.where(k, v, 0), s) / np.maximum(bl(k, s), 1e-3)
low = m(q, .6, ok); gy, gx = np.gradient(low, px); base = m(q, 2., ok); x = (np.arange(n) + .5) * px - a.square; r = np.hypot(x[None], -x[:, None]); lum = E.mean(-1); broad = m(lum, 1.5, ok); plain = ok & (np.hypot(gx, gy) < .3) & (np.abs(q - base) < .35) & (r > 12); mid = np.median(broad[plain][::97]); plain &= np.abs(broad - mid) < .45; plain = cv2.morphologyEx(plain.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
F = np.stack([np.where(ok, E[..., k] - m(E[..., k], a.wide, ok), 0) for k in range(3)], -1).clip(-2.2, 1.2).astype(np.float32); del E, q, low, base, gx, gy
good = cv2.boxFilter(plain.astype(np.float32), -1, (int(1.5 * a.piece / px),) * 2, borderType=cv2.BORDER_CONSTANT); h_ = int(.8 * a.piece / px); good[:h_] = good[-h_:] = 0; good[:, :h_] = good[:, -h_:] = 0; least = .985
while (good > least).sum() < 40 * (a.piece / px) ** 2 / 4 and least > .9: least -= .01
C = np.argwhere(good > least)[::53].astype(np.float32)
if len(C) < 30: sys.exit(f"{a.scene}: no level measured ground large enough for a pattern ({len(C)} places); nothing done")
F[~plain] *= .5; mean = float(np.log2(np.mean(2 ** F.mean(-1)[plain][::31]))); rms = float(F.mean(-1)[plain].std()); LEV = [F] + [cv2.GaussianBlur(F, (0, 0), s) for s in (1., 2., 4., 8.)]; print(f"{name}: pattern of {plain.sum() * px ** 2:.0f} m2, {len(C)} places to take a piece from ({least:.0%} whole), {rms:.2f} stops of contrast; {time.time() - t0:.0f} s")


@nb.njit(parallel=True, fastmath=True, cache=True)
def lay(X, Y, size, F0, F1, F2, F3, F4, C, piece, px):          # three pieces at each spot: the corners of a grid of triangles, each with a place of the pattern of its own
    h, w = X.shape; o = np.zeros((h, w, 3), np.float32); lv = (F0, F1, F2, F3, F4); N, M = F0.shape[:2]
    for i in nb.prange(h):
        for j in range(w):
            u = X[i, j] / piece; v = Y[i, j] / piece; sv = v * 1.1547005; su = u - .57735027 * v; a0, b0 = np.floor(su), np.floor(sv); fa, fb = su - a0, sv - b0
            if fa + fb < 1: V = ((a0, b0, 1 - fa - fb), (a0 + 1, b0, fa), (a0, b0 + 1, fb))
            else: V = ((a0 + 1, b0 + 1, fa + fb - 1), (a0 + 1, b0, 1 - fb), (a0, b0 + 1, 1 - fa))
            s = max(size[i, j] / px, 1.); f = min(max(np.log2(s), 0.), 3.999); l0 = int(f); f -= l0; sw = 0.; acc0 = acc1 = acc2 = 0.
            for (p, q, b) in V:
                k = b ** 5
                if k < 1e-4: continue
                z = (int(p) * 73856093) ^ (int(q) * 19349663); z = (z ^ (z >> 13)) * 1274126177 & 0x7fffffff; c = C[z % len(C)]; vx, vy = (p + .5 * q) * piece, q * .8660254 * piece; y_, x_ = c[0] - (Y[i, j] - vy) / px, c[1] + (X[i, j] - vx) / px; yi, xi = int(np.floor(y_)), int(np.floor(x_))
                if yi < 0 or xi < 0 or yi >= N - 1 or xi >= M - 1: continue
                fy, fx = y_ - yi, x_ - xi; sw += k * k
                for d, wd in ((0, 1 - f), (1, f)):
                    G = lv[l0 + d]
                    for dy, wy in ((0, 1 - fy), (1, fy)):
                        for dx, wx in ((0, 1 - fx), (1, fx)): e = k * wd * wy * wx; t = G[yi + dy, xi + dx]; acc0 += e * t[0]; acc1 += e * t[1]; acc2 += e * t[2]
            if sw > 0: k = 1 / np.sqrt(sw); o[i, j, 0] = acc0 * k; o[i, j, 1] = acc1 * k; o[i, j, 2] = acc2 * k
    return o


# where it goes: places of the picture, a row at a time in metres
SUB = 3; row = L.row[L.inner:]; R = L.R[L.inner:]; rr = np.stack([np.interp((np.arange(H) + .5) / H, row[:, j], R[:, j]) for j in range(0, L.cols, max(L.cols // 256, 1))], 1); rows = np.flatnonzero(((rr > a.r0) & (rr < a.to)).any(1)); y0, y1 = rows[0], rows[-1] + 1
Zr = L.Z[L.inner:]; dr = np.maximum(np.gradient(R, axis=0), 1e-3); sl = np.hypot(np.gradient(Zr, axis=0) / dr, (np.roll(Zr, -1, 1) - np.roll(Zr, 1, 1)) / (4 * np.pi * R / L.cols)); sl = cv2.blur(np.concatenate([sl[:, -4:], sl, sl[:, :4]], 1).astype(np.float32), (5, 3))[:, 4:-4]; wet = L.wet[L.inner:].astype(np.float32)
new, put, cover = T.copy(), np.zeros((H, W), np.float32), 0; own = np.log2(np.maximum(T[y0:y1].astype(np.float32), 2)); ol = own.mean(-1); wrap = lambda v, k: np.concatenate([v[:, -k:], v, v[:, :k]], 1); step = 2 * np.pi * np.median(rr[y0:y1], 1) / W          # (metres a pixel is wide, for each row)
def fine(v, s):          # contrast finer than s metres along each row: a photo's own streaks run the other way
    o = np.zeros_like(v); K = 600; z = wrap(v, K)
    for y in range(len(v)): k = min(max(int(s / step[y]) | 1, 3), 2 * K - 1); d = z[y] - cv2.blur(z[y][None], (k, 1))[0]; o[y] = np.sqrt(cv2.blur((d * d)[None], (min(3 * k, 2 * K - 1) | 1, 1))[0])[K:-K]
    return cv2.blur(o, (1, 9))
def wide_(v, s):          # the mean over s metres, along the row and across it
    o = np.zeros_like(v); K = 900; z = wrap(v, K)
    for y in range(len(v)): o[y] = cv2.blur(z[y][None], (min(max(int(s / step[y]) | 1, 3), 2 * K - 1), 1))[0][K:-K]
    d = np.maximum(np.gradient(rr[y0:y1].mean(1)), 1e-3); c = np.concatenate([[0], np.cumsum(o, 0)[:, 0] * 0 + 1]); q = np.concatenate([np.zeros((1, W)), np.cumsum(o.astype(np.float64), 0)]); y = np.arange(len(v)); k = np.maximum((s / 2 / d).astype(int), 0); lo, hi = np.maximum(y - k, 0), np.minimum(y + k + 1, len(v)); return ((q[hi] - q[lo]) / (hi - lo)[:, None]).astype(np.float32)
mine = wide_(fine(ol, a.wide), 5.); track = wide_(ol, 1.) - wide_(ol, 14.); tint = np.stack([wide_(own[..., k] - ol, 5.) - wide_(own[..., k] - ol, 60.) for k in range(3)], -1) * a.even
for c0 in range(0, W, 512):
    cols = np.arange(c0, min(c0 + 512, W)); P = L.texels(H, W, cols, SUB)[y0 * SUB:y1 * SUB]; X, Y = P[..., 0].astype(np.float64), P[..., 1].astype(np.float64); r = np.hypot(X, Y); long_ = np.maximum(np.gradient(r, axis=0), 1e-3); size = np.sqrt(np.maximum(2 * np.pi * r / W, px) * np.maximum(long_, px)).astype(np.float32); f = lay(X, Y, np.maximum(np.maximum(2 * np.pi * r / W, .7 * size), .45 * long_).astype(np.float32), *LEV, C, a.piece, px).reshape(y1 - y0, SUB, len(cols), 3).mean(1)
    rm = r.reshape(y1 - y0, SUB, -1).mean(1); g_ = (cols + .5) / W * L.cols; b = np.floor(g_).astype(int) % L.cols; at = lambda v: np.stack([np.interp(rm[:, k], R[:, j], v[:, j]) for k, j in enumerate(b)], 1); S = lambda v, lo, hi: (lambda c: c * c * (3 - 2 * c))(np.clip((v - lo) / (hi - lo), 0, 1)); w = S(rm, a.r0, a.r0 + 3) * (1 - S(rm, .8 * a.to, a.to)) * (1 - S(at(sl), .28, .5)) * (1 - S(at(wet), .02, .3)); have = np.sqrt((f.mean(-1) ** 2).mean(1, keepdims=True)); w *= (1 - S(mine[:, cols] / np.maximum(have, .05), 1., 2.)) * (1 - S(track[:, cols], .12, .3))
    w = cv2.GaussianBlur(w.astype(np.float32), (0, 0), 2) * a.gain; new[y0:y1][:, cols] = (2 ** (own[:, cols] + w[..., None] * (f - mean - tint[:, cols]))).round().clip(0, 255).astype(np.uint8); put[y0:y1][:, cols] = w; cover += float((w * 2 * np.pi * rm / W * np.gradient(rm, axis=0)).sum())
print(f"laid over {cover:,.0f} m2, by metres from the middle:", {f"{p}-{q}": f"{put[y0:y1][(rr[y0:y1].mean(1) >= p) & (rr[y0:y1].mean(1) < q)].mean():.0%}" for p, q in ((20, 40), (40, 75), (75, 120), (120, 200), (200, 300), (300, 420)) if ((rr[y0:y1].mean(1) >= p) & (rr[y0:y1].mean(1) < q)).any()}, f"; {time.time() - t0:.0f} s")
if a.pic:
    e, u = map(float, a.mid.split(",")) if a.mid else (0., -110.); s = 45.; N = 1100; gx, gy = np.meshgrid(e - s + (np.arange(N) + .5) * 2 * s / N, u + s - (np.arange(N) + .5) * 2 * s / N); r = np.hypot(gx, gy); c = (np.arctan2(gx, gy) % (2 * np.pi)) / (2 * np.pi); k = np.floor(c * L.cols).astype(int) % L.cols; v = np.zeros(r.shape)
    for j in np.unique(k): z = k == j; v[z] = np.interp(r[z], R[:, j], row[:, j])
    draw = lambda t: cv2.remap(np.concatenate([t, t[:, :8]], 1), (c * W - .5).astype(np.float32), (v * H - .5).astype(np.float32), cv2.INTER_LINEAR); cv2.imwrite(a.pic, np.hstack([draw(T), draw(new)]), [1, 88]); cv2.imwrite(a.pic[:-4] + "_where.jpg", cv2.resize((put[y0:y1][::-1] * 255).clip(0, 255).astype(np.uint8), (2400, 500), interpolation=cv2.INTER_AREA)); print(f"{a.pic}: before, after; {2 * s:.0f} m wide, north up")
if not a.dry:
    if not again: shutil.copyfile(from_, kept)
    for f, t, qy in ((from_, new, 80), (from_[:-5] + "_4k.webp", None, 80)):
        if t is None: t = cv2.resize(new, cv2.imread(f).shape[1::-1], interpolation=cv2.INTER_AREA)
        was = os.path.getsize(f); cv2.imwrite(f[:-5] + ".new.webp", t, [cv2.IMWRITE_WEBP_QUALITY, qy]); os.replace(f[:-5] + ".new.webp", f); print(f"  {os.path.basename(f)}: {was / 1e6:.1f} -> {os.path.getsize(f) / 1e6:.1f} MB")          # (a new file: the old name may be a link to the live one's)
    was_[a.version] = [os.path.getsize(from_), int(os.path.getmtime(from_))]; json.dump(was_, open(note, "w"))

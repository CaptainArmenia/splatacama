"""land_photo.py <scene> <version> --photo 0072 --in "e,n;e,n;..." --tone file.splat --pic out.jpg [--soft 1] [--dry]
A stretch of the painted ground painted anew from ONE photo, at the height the sheet has now (after land_drop.py put it where it belongs). For ground that only one or two photos show, which the depth maps therefore never measured: at the second Pirca Las Locitas (28 Dec 2026) a whole pebble beach with its
boulders was sea and a smeared ramp, though a photo from 26 m up shows it sharp. --in: its outline on the ground (metres east, north), as far as the photo really sees it: nothing here knows what stands in front, so LOOK at the photo laid flat first (--dry draws it) and leave out whatever stands up. --tone:
the photo's colours are brought to those of the splats that it shows. Both pictures (the one for eye height, the one from above) get it. REAL ground, but for flat boulders. The version must not be live."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
from shore_lib import Land, Shore
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("version"); ap.add_argument("--photo", required=True); ap.add_argument("--in", dest="within", required=True); ap.add_argument("--tone"); ap.add_argument("--soft", type=float, default=1.); ap.add_argument("--see", help="folder of depths (one_depth.py): only what this photo really sees there, nothing that stands behind something"); ap.add_argument("--mask", help="out.npz: which ground got the picture, for land_patch.py --keep"); ap.add_argument("--dry-water", dest="dry_water", action="store_true", help="not where the photo shows water"); ap.add_argument("--px", type=float, default=.05); ap.add_argument("--pic", required=True); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
A, name = f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.version}"
from scene_check import deployed, versions
if a.version in versions(deployed(), visitor.site(a.scene))[:2]: sys.exit(f"{a.version} is live: copy it to a new version first")
E = Shore(a.scene); i = next(k for k, n in enumerate(E.names) if a.photo in n); L = Land(A, name); im = cv2.imread(os.path.join(str(E.c["photos"]), E.names[i])); P = np.array([[float(v) for v in q.split(",")] for q in a.within.strip().split(";")])


def pixel(X):          # where in the photo, with its own lens; and how far
    x = (X - E.C[i]) @ E.R[i].T; z = np.maximum(x[..., 2], .1); p, q = x[..., 0] / z, x[..., 1] / z; fx, fy, ox, oy, k1, k2, p1, p2 = E.c["orig"][i]; r2 = p * p + q * q; rad = 1 + k1 * r2 + k2 * r2 * r2; return fx * (p * rad + 2 * p1 * p * q + p2 * (r2 + 2 * p * p)) + ox - .5, fy * (q * rad + p1 * (r2 + 2 * q * q) + 2 * p2 * p * q) + oy - .5, x[..., 2]


def sees(X):          # 1 where nothing stands before that place in the photo
    if not a.see: return np.ones(X.shape[:-1], np.float32)
    x = (X - E.C[i]) @ E.R[i].T; z = np.maximum(x[..., 2], .1); u, v = x[..., 0] / z * E.F + E.W / 2 - .5, x[..., 1] / z * E.F + E.H / 2 - .5; m = (lambda q: lambda D: cv2.remap(D, u.astype(np.float32), v.astype(np.float32), q, borderMode=cv2.BORDER_CONSTANT, borderValue=0))(cv2.INTER_NEAREST); s = m(SEE); ok = (s > 0) & (z < s * 1.012 + .7) & (z > s * .97 - .5)
    if a.dry_water: ok &= m(WATER) != 2
    return ok.astype(np.float32)


if a.see: SEE = np.load(f"{E.D}/{a.see}/{E.names[i]}.npz"); SEE = np.where(SEE["cost"] < 100, SEE["depth"], 0).astype(np.float32); f_ = f"{E.D}/shore_mask/{E.names[i]}.png"; WATER = cv2.imread(f_, 0) if os.path.exists(f_) else np.zeros(SEE.shape, np.uint8)


def take(im, u, v): return cv2.remap(im, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


fit = np.array([[1., 0.]] * 3)
if a.tone:          # its colours against those of the splats it shows
    g = visitor.load(a.scene, a.tone); D = np.load(f"{E.D}/stereo_full/{E.names[i]}.npz")["depth"]; x = (g["enu"] - E.C[i]) @ E.R[i].T; z = x[:, 2]; ok = (z > 20) & (g["opacity"] > .6) & (g["sig"].max(1) < .12); q = np.flatnonzero(ok); s, t = x[q, 0] / z[q] * E.F + E.W / 2, x[q, 1] / z[q] * E.F + E.H / 2; m = (s > 2) & (s < E.W - 3) & (t > 2) & (t < E.H - 3); q, s, t = q[m], s[m], t[m]; m = np.abs(D[t.astype(int), s.astype(int)] - z[q]) < .006 * z[q]; q = q[m][::max(1, m.sum() // 200000)]; q = q[:len(q) // 500 * 500]; u, v, _ = pixel(g["enu"][q].reshape(-1, 500, 3)); k = im.shape[1] / E.W; c = take(cv2.GaussianBlur(im, (0, 0), k), u, v).reshape(-1, 3); rgb = g["rgb"][q][:, ::-1] * (255 if g["rgb"].max() < 3 else 1)
    for n in range(3): f = np.array([1., 0.]); w = np.ones(len(q), bool); [None for _ in range(6) if (f.__setitem__(slice(None), np.polyfit(c[w, n], rgb[w, n], 1)), w.__setitem__(slice(None), np.abs(rgb[:, n] - np.polyval(f, c[:, n])) < 25))[0]]; fit[n] = f
    print(f"tone from {len(q)} splats (blue, green, red): " + "; ".join(f"{p:.2f} x + {o:.0f}" for p, o in fit))
tone = lambda c: c * fit[:, 0] + fit[:, 1]
lo, hi = P.min(0) - 4, P.max(0) + 4; M, N = ((hi - lo) / a.px).astype(int); q = np.stack([(P[:, 0] - lo[0]) / a.px, (hi[1] - P[:, 1]) / a.px], 1).round().astype(np.int32); m = cv2.fillPoly(np.zeros((N, M), np.uint8), [q], 1); deep = cv2.distanceTransform(m, cv2.DIST_L2, 5) * a.px; pics = []
for f in ("land", "above"):
    t = cv2.imread(f"{A}/{name}_{f}.webp")
    if t is None: continue
    H, W = t.shape[:2]; az = np.unwrap(np.arctan2(P[:, 0], P[:, 1])); c0, c1 = int(az.min() / 2 / np.pi * W) - 3, int(az.max() / 2 / np.pi * W) + 4; cols = np.arange(c0, c1); X = L.texels(H, W, cols, 2); d = cv2.remap(deep.astype(np.float32), ((X[..., 0] - lo[0]) / a.px - .5).astype(np.float32), ((hi[1] - X[..., 1]) / a.px - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0); rows = np.flatnonzero((d.reshape(H, 2, -1).max(1) > 0).any(1)); y0, y1 = rows[0], rows[-1] + 1; X, d = X[y0 * 2:y1 * 2], d[y0 * 2:y1 * 2]; u, v, z = pixel(X); new = tone(take(im, u, v)); w = np.clip(d / a.soft, 0, 1); w = w * cv2.GaussianBlur(sees(X), (3, 3), 0) if a.see else w; w = (w * w * (3 - 2 * w) * ((z > 1) & (u > 0) & (u < im.shape[1] - 1) & (v > 0) & (v < im.shape[0] - 1)))[..., None]
    old = t[y0:y1][:, cols % W].astype(np.float32); half = lambda q: q.reshape(y1 - y0, 2, len(cols), -1).mean(1); w1 = half(w); n = (old * (1 - w1) + half(new * w)).round().clip(0, 255).astype(np.uint8); keep = t[y0:y1].copy(); keep[:, cols % W] = n; t[y0:y1] = keep; pics += [old, n]
    if a.dry: continue
    for g_, small in ((f, 0), (f"{f}_4k", 1)):
        p = f"{A}/{name}_{g_}.webp"
        if os.path.exists(p): o = t if not small else cv2.resize(t, cv2.imread(p).shape[1::-1], interpolation=cv2.INTER_AREA); cv2.imwrite(p[:-5] + ".new.webp", o, [cv2.IMWRITE_WEBP_QUALITY, (90 if not small else 88) if f == "land" else 84]); os.replace(p[:-5] + ".new.webp", p); print(f"  {os.path.basename(p)}: {os.path.getsize(p) / 1e6:.1f} MB")
Gx, Gy = np.meshgrid(lo[0] + (np.arange(M) + .5) * a.px, hi[1] - (np.arange(N) + .5) * a.px); from near_middle import painted; u, v, z = pixel(np.stack([Gx, Gy, painted(A, name)(Gx.ravel(), Gy.ravel()).reshape(N, M)], -1)); flat = tone(take(im, u, v)).clip(0, 255).astype(np.uint8); cv2.polylines(flat, [q], True, (0, 0, 255), 1)
for e in range(int(np.ceil(lo[0] / 5)) * 5, int(hi[0]), 5): flat[:, min(int((e - lo[0]) / a.px), M - 1)] //= 2; cv2.putText(flat, str(e), (int((e - lo[0]) / a.px) + 2, N - 4), 0, .45, (0, 255, 255), 1)
for n in range(int(np.ceil(lo[1] / 5)) * 5, int(hi[1]), 5): flat[min(int((hi[1] - n) / a.px), N - 1)] //= 2; cv2.putText(flat, str(n), (2, int((hi[1] - n) / a.px) - 2), 0, .45, (0, 255, 255), 1)
cv2.imwrite(a.pic, flat, [1, 92]); print(f"{a.pic}: {E.names[i]} laid on the ground as it is now, {lo.round(1).tolist()} to {hi.round(1).tolist()}, north up; {m.sum() * a.px ** 2:.0f} m2")
if a.mask: G_ = np.stack([Gx, Gy, painted(A, name)(Gx.ravel(), Gy.ravel()).reshape(N, M)], -1); s_ = (sees(G_) > 0) & (deep > .3); np.savez_compressed(a.mask, lo=lo, px=a.px, top=hi[1], seen=s_); print(f"{s_.sum() * a.px ** 2:.0f} of {m.sum() * a.px ** 2:.0f} m2 seen by it -> {a.mask}")

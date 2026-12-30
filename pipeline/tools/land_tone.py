"""land_tone.py <scene> <version> --over <file.splat> [--reach 90] [--most .3] [--pic out.jpg] [--mid e,n] [--dry]   the painted ground beside the splats takes their tone
The painted sheet got its colours from other photos, and against another model, than the splats that lie on it now. Round Ña María it was 8 % brighter than the plain of splats and a little greener: from 18 m up the plain ended in a tint, and where it shows between the splats and in hollows without any it lay there as a pale patch
(29 Dec 2026). Only level ground is compared, without its boulders and bushes: the splats seen from straight above against the picture under them, each averaged over 3 m, colour by colour. That difference goes onto the sheet, under the splats and beyond them, less and less until --reach metres past their edge, where the picture keeps
its own tone (it is the photos'). At most --most stops. Both pictures, the one for eye height and the one from above. Not on the sea. Before land_satellite.py and land_dress.py: if they have worked on the picture from above already it starts from the one before them, and they have to follow. A second run finds nothing left to do. The version must not be live."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
from near_middle import above
from shore_lib import Land, above_before, above_forget
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("version"); ap.add_argument("--over", required=True); ap.add_argument("--reach", type=float, default=90); ap.add_argument("--most", type=float, default=.3); ap.add_argument("--wide", type=float, default=3); ap.add_argument("--least", type=float, default=300, help="square metres of level ground to compare, or nothing is done"); ap.add_argument("--pic"); ap.add_argument("--mid", default="0,0"); ap.add_argument("--half", type=float, default=60, help="the picture's half width, metres"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args(); t0 = time.time()
A, name, px, big = f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.version}", .25, 4; L = Land(A, name); R, row, C = L.R[L.inner:], L.row[L.inner:], L.cols
if not a.dry:
    from scene_check import deployed, versions
    if a.version in versions(deployed(), visitor.site(a.scene))[:2]: sys.exit(f"{a.version} is live: copy it to a new version first")
keep_ = f"{visitor.WORK}/shore/{a.scene}"; from_ = f"{A}/{name}_above.webp"
T = {"land": cv2.imread(f"{A}/{name}_land.webp"), "above": cv2.imread(above_before(keep_, a.version, from_))}


def flat(t, X, Y):          # a picture of the sheet laid out as seen from above
    H, W = t.shape[:2]; t = cv2.resize(t, (W // 4, H), interpolation=cv2.INTER_AREA).astype(np.float32); W //= 4; r = np.hypot(X, Y); c = (np.arctan2(X, Y) % (2 * np.pi)) / (2 * np.pi); k = np.floor(c * C).astype(int) % C; v = np.zeros(r.shape); o = np.argsort(k.ravel(), kind="stable"); kk = k.ravel()[o]; cut = np.searchsorted(kk, np.arange(C + 1)); rf, vf = r.ravel(), v.ravel()
    for j in range(C): z = o[cut[j]:cut[j + 1]]; vf[z] = np.interp(rf[z], R[:, j], row[:, j])
    return cv2.remap(np.concatenate([t[:, -1:], t, t[:, :1]], 1), (c * W + .5).astype(np.float32), (vf.reshape(r.shape) * H - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# level ground of the splats
g = visitor.load(a.scene, a.over); half = float(np.ceil(min(np.quantile(np.hypot(g["enu"][::7, 0], g["enu"][::7, 1]), .995), 160.))); n = int(2 * half / px) // big * big; im, solid, top = above(g, (0., 0.), n * px, n, heights=True); del g; im = im[..., ::-1].astype(np.float32); x = (np.arange(n) + .5) * px - n * px / 2; X, Y = np.meshgrid(x, -x)
bl = lambda v, m, p=px: cv2.GaussianBlur(v.astype(np.float32), (0, 0), m / p); ok = solid > .9; m = lambda v, s, k: bl(np.where(k, v, 0), s) / np.maximum(bl(k, s), 1e-3); q = np.where(ok, top, 0); low, base = m(q, .6, ok), m(q, 2., ok); gy, gx = np.gradient(low, px); lum = np.log2(np.maximum(im.mean(-1) / np.maximum(solid, .5), 2)); broad = m(lum, 1.5, ok); level = ok & (np.hypot(gx, gy) < .3) & (np.abs(q - base) < .35) & (np.hypot(X, Y) > 14)
if level.sum() * px * px < a.least: sys.exit(f"{name}: {level.sum() * px * px:.0f} m2 of level ground to compare; nothing done")
level &= np.abs(broad - np.median(broad[level][::17])) < .5; den = bl(level, a.wide); there = den > .35; out = {}
for k, t in T.items():
    p = flat(t, X, Y); s_, p_ = (np.stack([bl(np.where(level, v[..., c], 0), a.wide) for c in range(3)], -1) / np.maximum(den, 1e-3)[..., None] for v in (im / np.maximum(solid, .5)[..., None], p)); d = np.log2(np.maximum(s_, 2) / np.maximum(p_, 2)); mid = np.median(d[there][::17], 0); good = there & (np.abs(d - mid).max(-1) < .4); d = np.clip(d, -a.most, a.most)
    # the field: coarser and coarser means, out to `reach` past the splats
    M = int((half + a.reach) / (px * big)) * 2; o = (M - n // big) // 2; pad = lambda v: cv2.copyMakeBorder(v, o, M - n // big - o, o, M - n // big - o, cv2.BORDER_CONSTANT, value=0); w0 = pad(cv2.resize((good * den).astype(np.float32), (n // big,) * 2, interpolation=cv2.INTER_AREA)); wd = pad(cv2.resize((good * den)[..., None].astype(np.float32) * d.astype(np.float32), (n // big,) * 2, interpolation=cv2.INTER_AREA)); f = np.zeros((M, M, 3), np.float32); left = np.ones((M, M), np.float32)
    for s in (2, 4, 8, 16, 32, 64): b = bl(w0, s, 1.); c = np.clip(b * 6, 0, 1); f += (left * c)[..., None] * bl(wd, s, 1.) / np.maximum(b, 1e-6)[..., None]; left *= 1 - c
    f /= np.maximum(1 - left, 1e-3)[..., None]; cover = pad(cv2.resize((solid > .5).astype(np.float32), (n // big,) * 2, interpolation=cv2.INTER_AREA)) > .5; cover = cv2.morphologyEx(cover.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); away = cv2.distanceTransform(1 - cover, cv2.DIST_L2, 5) / a.reach; f *= (1 - (lambda c: c * c * (3 - 2 * c))(np.clip(away, 0, 1)))[..., None] * (left < .98)[..., None]; f = bl(f, 2, 1.)
    H, W = t.shape[:2]; new = t.copy(); wet = cv2.resize(cv2.GaussianBlur(L.wet[L.inner:].astype(np.float32), (3, 3), 0), (C, len(R)))
    for c0 in range(0, W, 512):
        cols = np.arange(c0, min(c0 + 512, W)); P = L.texels(H, W, cols, 1); r = np.hypot(P[..., 0], P[..., 1]); y = np.flatnonzero((r < half + a.reach).any(1)); y1 = y[-1] + 1; b = np.floor((cols + .5) / W * C).astype(int) % C; dry = 1 - np.clip(np.stack([np.interp(r[:y1, i], R[:, j], wet[:, j]) for i, j in enumerate(b)], 1) * 4, 0, 1); e = cv2.remap(f, (P[:y1, :, 0] + M / 2 - .5).astype(np.float32), (M / 2 - P[:y1, :, 1] - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0); new[:y1, cols] = (new[:y1, cols].astype(np.float32) * 2 ** (e * dry[..., None].astype(np.float32))).round().clip(0, 255).astype(np.uint8)
    out[k] = new; ring = lambda p, q: (lambda z: " ".join(f"{2 ** v - 1:+.0%}" for v in np.median(f[z], 0)[::-1]))((np.hypot(*np.meshgrid(np.arange(M) - M / 2 + .5, np.arange(M) - M / 2 + .5)) >= p) & (np.hypot(*np.meshgrid(np.arange(M) - M / 2 + .5, np.arange(M) - M / 2 + .5)) < q)); print(f"{name}_{k}: {good.sum() * px * px:,.0f} m2 of level ground compared; the splats against the picture (red green blue): " + " ".join(f"{2 ** v - 1:+.1%}" for v in mid[::-1]) + "; laid on it: " + ", ".join(f"{p}-{q} m {ring(p, q)}" for p, q in ((20, 40), (40, 60), (60, 90), (90, 130), (130, 200)) if p < half + a.reach) + f"; {time.time() - t0:.0f} s")
if a.pic:
    e, u = map(float, a.mid.split(",")); N = 1000; h = 2 * a.half / N; gx, gy = np.meshgrid(e - a.half + (np.arange(N) + .5) * h, u + a.half - (np.arange(N) + .5) * h); mp = lambda v: cv2.remap(v.astype(np.float32), ((gx + n * px / 2) / px - .5).astype(np.float32), ((n * px / 2 - gy) / px - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0); i_, s_ = mp(im), mp(solid)[..., None]; cv2.imwrite(a.pic, np.vstack([np.hstack([i_ + (1 - s_) * flat(v[k], gx, gy) for v in (T, out)]) for k in T]).clip(0, 255).astype(np.uint8), [1, 88]); print(f"{a.pic}: before, after (above: the picture for eye height, below: the one from above), the splats on it; {2 * a.half:.0f} m wide, north up")
if not a.dry:
    for k, new in out.items():
        for f, t in ((f"{A}/{name}_{k}.webp", new), (f"{A}/{name}_{k}_4k.webp", None)):
            if t is None: t = cv2.resize(new, cv2.imread(f).shape[1::-1], interpolation=cv2.INTER_AREA)
            was = os.path.getsize(f); cv2.imwrite(f[:-5] + ".new.webp", t, [cv2.IMWRITE_WEBP_QUALITY, 84 if k == "above" else 88 if t is not new else 90]); os.replace(f[:-5] + ".new.webp", f); print(f"  {os.path.basename(f)}: {was / 1e6:.1f} -> {os.path.getsize(f) / 1e6:.1f} MB")          # (a new file: the old name may be a link to the live one's)
    gone = above_forget(keep_, a.version, "unsat", "undressed")
    if gone: print("the picture from above is as it was before the later steps; next:", ", ".join(gone))

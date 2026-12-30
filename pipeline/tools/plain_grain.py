"""plain_grain.py <app folder> <land name> <new land name> <sheets folder> [--near 40] [--far 1500] [--also "e,n,radius;..."] [--look out.jpg]
Even ground far off that the photos saw almost edge-on: from above it is soft lens shapes and long blades. There the painting (the one for high views, _above) gets real sand and scrub, as measured from above somewhere
near by (sand.npy, scrub.npy: tools/pano_hills/sheet.py, shrubs.py), under the place's own broad colour; where that is darker there is more scrub, not darker sand. Kept as it is: whatever still has its detail along the
line of sight, rock, slopes, water. The grain is INVENTED (real ground, but not of this place): say so. The painting for low views (_land), which is the photo itself, only gives way where it's nothing but blades (--low)."""
import sys, os, argparse, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, cv2
from scipy.ndimage import gaussian_filter
from shore_lib import Land
a = argparse.ArgumentParser(); [a.add_argument(k) for k in ("app", "old", "new", "sheets")]; a.add_argument("--near", type=float, default=40); a.add_argument("--far", type=float, default=1500); a.add_argument("--look", default=""); a.add_argument("--dark", type=float, default=.45, help="how much of the broad light and dark stays as such"); a.add_argument("--blades", type=float, default=.62); a.add_argument("--low", type=float, default=.45, help="the painting for low views takes this one's ground where its detail along the line of sight is less than this share of that across it; 0: leave it alone"); a.add_argument("--even", type=float, default=5., help="slopes are taken over so many metres"); a.add_argument("--also", default="", help="places to do in any case: e,n,radius;..."); a.add_argument("--maps", default="", help="write what was measured, to look at"); a = a.parse_args(); t0 = time.time()
L = Land(a.app, a.old); T = cv2.imread(f"{a.app}/{a.old}_above.webp").astype(np.float32); h, w = T.shape[:2]; c = (np.arange(w) + .5) / w * L.cols; c0 = c.astype(int) % L.cols; c1 = (c0 + 1) % L.cols; fc = c - c.astype(int); v = (np.arange(h) + .5) / h; inn = L.inner
row = lambda M: (lambda q: (q[:, c0] * (1 - fc) + q[:, c1] * fc).astype(np.float32))(np.stack([np.interp(v, L.row[inn:, q], M[inn:, q]) for q in range(L.cols)], 1))
r, z, wet = row(L.R), row(L.Z), row(L.wet.astype(float)); th = (np.arange(w) + .5) / w * 2 * np.pi; ex, ny = r * np.sin(th), r * np.cos(th); fr, fa = np.abs(np.gradient(r, axis=0)), r * 2 * np.pi / w; fp = np.maximum(np.minimum(fr, fa), np.maximum(fr, fa) / 2.5)


def g(M, along, across):          # blurred over so many pixels, round the circle
    p = int(4 * across) + 2; q = np.concatenate([M[:, -p:], M, M[:, :p]], 1); return cv2.GaussianBlur(q.astype(np.float32), (0, 0), sigmaX=across, sigmaY=along, borderType=cv2.BORDER_REPLICATE)[:, p:-p]


def sizes(nm):          # the sheet, and smaller and smaller, for pixels that cover more ground
    m = np.load(f"{a.sheets}/{nm}.npy")[..., ::-1].astype(np.float32); o = [m / np.median(m)]
    while o[-1].shape[0] > 32: o.append(cv2.resize(o[-1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
    return o


def lay(T_, px=.03125):
    l = np.log2(np.maximum(fp / px, 1.)).clip(0, len(T_) - 1.001); o = np.zeros(r.shape + (3,), np.float32); l0 = l.astype(int)
    for q in range(len(T_)):
        k = np.where(l0 == q, 1 - (l - l0), np.where(l0 == q - 1, l - l0, 0.)); on = k > 0
        if not on.any(): continue
        n = T_[q].shape[0]; s = px * 2 ** q; i = np.where(on.any(1))[0]; i = slice(i[0], i[-1] + 1); o[i] += cv2.remap(T_[q], ((ex[i] / s - .5) % n).astype(np.float32), ((ny[i] / s - .5) % n).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * k[i][..., None].astype(np.float32)
    return o


sand, scrub = lay(sizes("sand")), lay(sizes("scrub")); lum = T.mean(-1)
# detail along the line of sight, against what real ground of that kind has in pixels of that size
D = lambda M: np.sqrt(g((lambda q: (q - g(q, 3, .6)) ** 2)(np.log(M + 1e-3)), 14, 40)); have = D((lum + 12) / 100) / np.maximum(D((scrub.mean(-1) + .1)), 1e-3)
dry = (wet < .02).astype(np.float32); dry = np.clip(g(dry, 5, 12) * 2.2 - 1.2, 0, 1) * dry
far = np.clip((r - a.near) / (.35 * a.near), 0, 1) * np.clip((a.far - r) / (.4 * a.far), 0, 1)
# the broad colour: over some metres, only of even dry ground
def bands(M, by, edges, sig):          # blurred by sig(pixels chosen) (along, across), each pixel in the band its own value of `by` falls in: a row of the picture isn't at one distance
    o = np.zeros_like(M)
    for e0, e1 in zip(edges[:-1], edges[1:]):
        on = (by >= e0) & (by < e1); i = np.flatnonzero(on.any(1))
        if not len(i): continue
        sa, sc = sig(on); p = int(3 * sa) + 2; s = slice(max(i[0] - p, 0), i[-1] + p + 1); q = np.stack([g(M[s][..., k], sa, sc) for k in range(M.shape[-1])], -1); k = on[i[0]:i[-1] + 1]; o[i[0]:i[-1] + 1][k] = q[i[0] - s.start:i[-1] + 1 - s.start][k]
    return o
rings = np.r_[0, np.geomspace(20, 6000, 24), 1e9]; broad = lambda M, m: bands(M, r, rings, lambda on: (np.clip(m / max(np.median(fr[on]), 1e-3), 1, 60), np.clip(m / np.median(fa[on]), 2, 160)))
zs, rs = broad(np.stack([z, np.log(r)], -1), a.even).transpose(2, 0, 1); rs = np.exp(rs); da = np.gradient(zs, axis=0) / np.maximum(np.gradient(rs, axis=0), 1e-3); slope = np.hypot(da, (np.gradient(zs, axis=1) - da * np.gradient(rs, axis=1)) / np.maximum(fa, 1e-3)); even = np.clip((.4 - slope) / .14, 0, 1)          # (over metres: from column to column the land's mesh is rough)
ok = dry * even
sandy = ok * np.clip((lum - 45) / 30, 0, 1); near_ = np.concatenate([T * sandy[..., None], sandy[..., None]], -1); b1 = broad(near_, 7.); b2 = broad(near_, 34.); k1, k2 = b1[..., 3:], b2[..., 3:]; B1, B2 = b1[..., :3] / np.maximum(k1, 1e-3), b2[..., :3] / np.maximum(k2, 1e-3); s1 = np.clip(k1 / .25, 0, 1); B1 = B1 * s1 + B2 * (1 - s1)
l1, l2 = B1.mean(-1, keepdims=True), np.maximum(B2.mean(-1, keepdims=True), 1); rel = np.clip(l1 / l2, .4, 1.6); more = np.clip((1.04 - rel) / .3, 0, 1); hue = B1 / np.maximum(l1, 1) * .5 + B2 / l2 * .5; tint = l2 * rel ** a.dark * hue
far_ = np.clip((r - 90) / 90, 0, 1)[..., None]; share = np.clip(.35 * far_ + .75 * more, 0, 1); tex = sand * (1 - share) + scrub * share; tex = 1 + (tex - 1) * (1 + .35 * more); new = tint * tex
# blades: sharp across the line of sight, drawn out along it (a pixel of a photo that looked almost edge-on, laid over many metres)
longer = fr / np.maximum(fa, 1e-3); e_ = np.r_[0, np.geomspace(1.2, 40, 11), 1e9]; rounded = lambda M: bands(M[..., None], longer, e_, lambda on: (.7, max(.7, .7 * float(np.median(longer[on])))))[..., 0]          # each blurred to pixels as wide as they are long
rms = lambda M: np.sqrt(g(M ** 2, 12, 60))
def draw_out(l): q = rounded(np.log((l + 12) / 100)); return rms(np.gradient(q, axis=0) / np.maximum(fr, 1e-3)) / np.maximum(rms(np.gradient(q, axis=1) / np.maximum(fa, 1e-3)), 1e-5)          # detail along, over detail across, in metres: 1 for real ground
drawn = draw_out(lum); blades = np.clip((a.blades - drawn) / .22, 0, 1) * np.clip((r - 110) / 30, 0, 1)
soft = np.maximum(np.clip((.82 - have) / .3, 0, 1), blades)
for q in filter(None, a.also.split(";")): x_, y_, r_ = map(float, q.split(",")); soft = np.maximum(soft, np.clip((r_ - np.hypot(ex - x_, ny - y_)) / (.3 * r_) + .5, 0, 1))
W = g(soft * ok * far * np.clip(k2[..., 0] / .1, 0, 1), 3, 9) * dry; W = np.clip(W * 1.25, 0, 1) * np.clip(ok * 1.5, 0, 1); T2 = (T * (1 - W[..., None]) + new * W[..., None]).clip(0, 255).round().astype(np.uint8)
print("share made anew, by metres from the middle:", {f"{int(p)}-{int(q)}": round(float(W[(r >= p) & (r < q) & (dry > .5)].mean()), 2) for p, q in ((40, 60), (60, 90), (90, 140), (140, 200), (200, 300), (300, 500), (500, 900), (900, 1500)) if ((r >= p) & (r < q)).any()})
if a.new != "-":
    if a.new != a.old: L.save(a.new)
    for f, im in ((f"{a.app}/{a.new}_above.webp", T2), (f"{a.app}/{a.new}_above_4k.webp", cv2.resize(T2, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))): cv2.imwrite(f[:-5] + ".new.webp", im, [cv2.IMWRITE_WEBP_QUALITY, 88]); os.replace(f[:-5] + ".new.webp", f)          # (a new file: the old name may be a link)
    print(f"{os.path.getsize(f'{a.app}/{a.new}_above.webp') / 1e6:.1f} MB (before {os.path.getsize(f'{a.app}/{a.old}_above.webp') / 1e6:.1f})")
# the painting for low views (_land): the same places are blades there, 10 to 30 m long, right only from the photo's own place. The app shows it up to some 5 degrees down, and from 15 m up that is this ground: it takes the other painting's pixels
if a.low:
    N_ = a.old if a.new == "-" else a.new; TL = cv2.imread(f"{a.app}/{a.old}_land.webp").astype(np.float32); dl = draw_out(TL.mean(-1)); WL = g(np.clip((a.low - dl) / .15, 0, 1) * np.clip((drawn - dl) / .12, 0, 1) * ok * np.clip((r - 55) / 25, 0, 1) * np.clip((a.far - r) / (.4 * a.far), 0, 1), 3, 9) * dry; WL = np.clip(WL * 1.3, 0, 1); T3 = (TL * (1 - WL[..., None]) + T2 * WL[..., None]).clip(0, 255).round().astype(np.uint8)
    print("low views, share that takes the other painting's ground:", {f"{int(p)}-{int(q)}": round(float(WL[(r >= p) & (r < q) & (dry > .5)].mean()), 2) for p, q in ((40, 60), (60, 90), (90, 140), (140, 200), (200, 300), (300, 500), (500, 900), (900, 1500)) if ((r >= p) & (r < q)).any()})
    if a.new != "-":
        for f, im in ((f"{a.app}/{a.new}_land.webp", T3), (f"{a.app}/{a.new}_land_4k.webp", cv2.resize(T3, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))): cv2.imwrite(f[:-5] + ".new.webp", im, [cv2.IMWRITE_WEBP_QUALITY, 88]); os.replace(f[:-5] + ".new.webp", f)
        print(f"low: {os.path.getsize(f'{a.app}/{a.new}_land.webp') / 1e6:.1f} MB (before {os.path.getsize(f'{a.app}/{a.old}_land.webp') / 1e6:.1f})")
    if a.look: cv2.imwrite(a.look[:-4] + "_low.jpg", np.vstack([cv2.resize(q, (2048, 512), interpolation=cv2.INTER_AREA) for q in (TL.astype(np.uint8), T3, np.repeat((WL * 255).astype(np.uint8)[..., None], 3, -1))]), [1, 90])
if a.look: cv2.imwrite(a.look, np.vstack([cv2.resize(q, (2048, 512), interpolation=cv2.INTER_AREA) for q in (T.astype(np.uint8), T2, np.repeat((W * 255).astype(np.uint8)[..., None], 3, -1), np.repeat((np.clip(have, 0, 2) * 127).astype(np.uint8)[..., None], 3, -1), np.repeat((np.clip(drawn, 0, 1) * 255).astype(np.uint8)[..., None], 3, -1))]), [1, 90])
if a.maps: np.savez(a.maps, have=have[::4, ::8].astype(np.float32), drawn=drawn[::4, ::8].astype(np.float32), W=W[::4, ::8].astype(np.float32), r=r[::4, ::8], th=th[::8], ok=ok[::4, ::8].astype(np.float32))
print(f"{time.time() - t0:.0f} s")

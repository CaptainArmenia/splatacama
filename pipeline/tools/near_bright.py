"""near_bright.py <scene> <like.splat> <new.splat> --to a.splat,b.splat [--middle c.webp] [--out 26,34] [--least .3] [--pic f.jpg] [--dry]
A new near ground at the brightness the scene had. Both files are drawn from straight above; how much brighter or darker the new one is, evened out over some four metres so that only the broad level goes over and no stain of the old one, is taken off every splat of the files after --to
(the scene's own, and its lighter one) and off the picture of the ground that shows through gaps (--middle, near_middle.py). Whole within --out's first distance, nothing past its second: farther out the shore and the painted ground have their own level.
Pircas de Amaro had come out 0.6 stops brighter than before and than its photos, like under a lamp: near_tone.py --like read the old splats' own colours, and what one sees is darker than those, because half-clear splats let dark ones behind them through. It reads the drawn picture now, so a scene
trained from here on shouldn't need this; the last line says what is left. --least: nothing is done unless the middle is off by so many stops (the scenes made before were within 0.25, some of it better than before: let those be). Files are replaced: never a live one."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
from near_middle import above
dec = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4); enc = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - .055)


def light(scene, f, H, px=.05, cell=.5):          # stops, in cells as seen from above; and where it is solid
    g = visitor.load(scene, f); n = int(round(2 * H / px)); im, s = above(g, (0, 0), 2 * H, n)[:2]; q = int(round(cell / px)); m = n // q; box = lambda v: v[:m * q, :m * q].reshape(m, q, m, q).mean((1, 3)); return np.log2(np.maximum(box(dec(np.clip(im / np.maximum(s, .5)[..., None] / 255, 0, 1)).mean(-1)), 1e-4)), box(s), (im, s)


def field(scene, like, new, H, sigma=4., cell=.5):          # what the new one needs, in stops, evened out
    a, b = light(scene, like, H), light(scene, new, H); d = a[0] - b[0]; w = ((a[1] > .93) & (b[1] > .93) & (np.abs(d) < 2)).astype(np.float32); d = np.where(w > 0, d, 0).astype(np.float32); bl = lambda v, s: cv2.GaussianBlur(v.astype(np.float32), (0, 0), s / cell); f = bl(d * w, sigma) / np.maximum(bl(w, sigma), 1e-3)
    for _ in range(3): k = w * (np.abs(d - f) < .5); f = bl(d * k, sigma) / np.maximum(bl(k, sigma), 1e-3)          # (a bush that stood only in one of them has no say)
    return f * np.clip(bl(w, sigma) / .12, 0, 1), d, w, a, b


def at(f, x, y, H, cell=.5):          # the field at places
    n = len(f); u, v = (np.clip(q / cell - .5, 0, n - 1.001) for q in (np.asarray(x) + H, H - np.asarray(y))); c, r = u.astype(int), v.astype(int); u, v = u - c, v - r; return (f[r, c] * (1 - u) + f[r, c + 1] * u) * (1 - v) + (f[r + 1, c] * (1 - u) + f[r + 1, c + 1] * u) * v



def rings(d, w, H, cell=.5): n = len(d); u = (np.arange(n) + .5) * cell - H; r = np.hypot(*np.meshgrid(u, u)); return " ".join(f"{a}-{b} m {np.median(d[(r >= a) & (r < b) & (w > 0)]):+.2f}" for a, b in ((0, 6), (6, 12), (12, 18), (18, 24), (24, 30), (30, 36)) if ((r >= a) & (r < b) & (w > 0)).sum() > 15)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "like", "new")]; ap.add_argument("--to", required=True); ap.add_argument("--middle"); ap.add_argument("--out", default="26,34"); ap.add_argument("--least", type=float, default=0); ap.add_argument("--pic"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args(); r0, r1 = map(float, a.out.split(",")); H = r1 + 4
    f, d, w, A, B = field(a.scene, a.like, a.new, H); far = lambda r: np.clip((r1 - r) / (r1 - r0), 0, 1); print("the old one's level against the new one's (stops):", rings(d, w, H)); done = None; u = (np.arange(len(d)) + .5) * .5 - H; r = np.hypot(*np.meshgrid(u, u)); off = float(np.median(d[(r < 18) & (w > 0)])); print(f"the middle is off by {off:+.2f}" + (": left as it is" if abs(off) < a.least else ""))
    if abs(off) < a.least: sys.exit()
    for p in a.to.split(","):
        b = np.fromfile(p, np.uint8).reshape(-1, 32); e = visitor.load(a.scene, p)["enu"]; assert len(e) == len(b); k = at(f, e[:, 0], e[:, 1], H) * far(np.hypot(e[:, 0], e[:, 1])); m = np.abs(k) > .004; c = b[m, 24:27] / 255.; b[m, 24:27] = (enc(dec(c) * 2 ** k[m][:, None]) * 255).round().clip(0, 255).astype(np.uint8); print(f"{os.path.basename(p)}: {m.sum():,} of {len(b):,} splats, by {np.percentile(k[m], [5, 50, 95]).round(2)} stops")
        if not a.dry: b.tofile(p + ".new"); os.replace(p + ".new", p)
    if a.middle:
        im = cv2.imread(a.middle); n = im.shape[0]; M = 40.; u = (np.arange(n) + .5) / n * M - M / 2; X, Y = np.meshgrid(u, -u); k = (at(f, X.ravel(), Y.ravel(), H) * far(np.hypot(X, Y).ravel())).reshape(n, n, 1); im = (enc(dec(im / 255.) * 2 ** k) * 255).round().clip(0, 255).astype(np.uint8)
        if not a.dry: cv2.imwrite(a.middle + ".new.webp", im, [cv2.IMWRITE_WEBP_QUALITY, 88]); os.replace(a.middle + ".new.webp", a.middle)
        print(f"{os.path.basename(a.middle)}: with it")
    if not a.dry: g = field(a.scene, a.like, a.to.split(",")[0], H); done = g[4][2]; print("and now:", rings(g[1], g[2], H))
    if a.pic: sky = lambda q: (q[0] + (1 - q[1])[..., None] * np.array([170, 205, 235.])).clip(0, 255).astype(np.uint8)[..., ::-1]; cv2.imwrite(a.pic, np.hstack([sky(q) for q in (A[2], B[2], done) if q is not None]), [1, 90]); print(f"{a.pic}: as it was, new, evened out")

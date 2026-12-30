"""near_middle.py <scene> <model.splat> <land version> <new version> [--size 1024] [--pic f.jpg]
Repaints the middle picture of the app's painted ground (what shows through every small gap between the splats, as far as 18 m out) from the model itself, seen from straight above; where the splats end before that, from the land's own picture beyond, carried on inwards. The old one comes from before
the near ground was redone: at Pirca 3 of Caleta Ardiles the wide road was a brown smudge in it, and each gap in the grey road a brown speck. Where that ground lies deep under what is seen from above (in a pit, under an overhang) it gets the colour of what is round it down there instead: the pale plateau showed
through a gap in the pit's dark wall. Run it last, on the finished model, after near_sink.py; the new version's other files stay."""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "src", "old", "new")]; ap.add_argument("--size", type=int, default=1024); ap.add_argument("--pic")
def above(g, mid, metres, size, high=3000.0, heights=False):          # from so high that nothing leans: picture (0-255), how solid (and how high); north up
    e = g["enu"]; keep = (np.abs(e[:, 0] - mid[0]) < metres / 2 + 1) & (np.abs(e[:, 1] - mid[1]) < metres / 2 + 1) & (e[:, 2] < 40) & (g["sig"].max(1) < 1); Rc = np.array([[1., 0, 0], [0, -1, 0], [0, 0, -1]]); C = np.array([mid[0], mid[1], high]); im, T, dep, *_ = visitor.draw(e, g["cov6"], g["opacity"], g["rgb"], keep, Rc, np.ascontiguousarray(-Rc @ C), size / metres * high, size / 2, size / 2, size, size, .3, 0.)
    return (im, 1 - T, high - dep / np.maximum(1 - T, 1e-3)) if heights else (im, 1 - T)
def painted(app, name):          # the painted ground's height as the app draws it: straight between its rings and bearings
    j = json.load(open(f"{app}/{name}.json")); rows, cols, inner = j["rows"] + 1 + j["inner"], j["columns"], j["inner"]; v = np.frombuffer(open(f"{app}/{name}_land.bin", "rb").read(rows * cols * 4), "<u2").reshape(rows, cols, 2).astype(float) / 65535; R = j["near"] * np.exp(v[..., 0] * math.log(j["far"] / j["near"])); up = v[..., 1] - .5; Z = np.where(np.arange(rows)[:, None] < inner, up * 40, up * j["rise"] * R)
    def height(x, y):
        r, b = np.hypot(x, y), (np.arctan2(x, y) % (2 * np.pi)) / (2 * np.pi) * cols; b0 = np.floor(b).astype(int); f = b - b0; z = np.zeros(len(x))
        for bb, w in ((b0 % cols, 1 - f), ((b0 + 1) % cols, f)):
            o = np.argsort(bb, kind="stable"); cut = np.flatnonzero(np.diff(bb[o])) + 1
            for q in np.split(o, cut): z[q] += w[q] * np.interp(r[q], R[:, bb[q[0]]], Z[:, bb[q[0]]])
        return z
    return height
def carried(app, name, size, metres, deep=4.):
    """The land's own picture begins where this one ends (18 m out). As seen from above, and carried on inwards from there as its mirror image, so that nothing shows at the line; and how far to believe it: all of it at the line, nothing `deep` metres
    further in, nothing of the sea."""
    j = json.load(open(f"{app}/{name}.json")); rows, cols, inner = j["rows"] + 1 + j["inner"], j["columns"], j["inner"]; b = open(f"{app}/{name}_land.bin", "rb").read(); n = rows * cols; v = np.frombuffer(b[:4 * n], "<u2").reshape(rows, cols, 2)[..., 0] / 65535; R = (j["near"] * np.exp(v * math.log(j["far"] / j["near"])))[inner:]
    wet = np.frombuffer(b[6 * n:7 * n], np.uint8).reshape(rows, cols)[inner:] == 255; at = 7 * n + 6 * j["photos"]; V = np.frombuffer(b[at:at + 2 * n], "<u2").reshape(rows, cols)[inner:] / 65535 if j.get("evenRows") else np.repeat(np.arange(rows - inner)[:, None] / j["rows"], cols, 1); V = V.copy(); V[0] = 0
    T = cv2.GaussianBlur(cv2.imread(f"{app}/{j['texture']}"), (0, 0), 1.2); H, W = T.shape[:2]; u = (np.arange(size) + .5) / size * metres - metres / 2; X, Y = np.meshgrid(u, -u); r = np.hypot(X, Y); c = (np.arctan2(X, Y) % (2 * np.pi)) / (2 * np.pi) * cols; line = float(R[0].mean()); far = np.where(r < line, 2 * line - r, r)
    y = np.zeros_like(r); sea = np.zeros(r.shape, bool); k = c.astype(int) % cols; o = np.argsort(k.ravel(), kind="stable")
    for q in np.split(o, np.flatnonzero(np.diff(k.ravel()[o])) + 1): m = k.flat[q[0]]; y.flat[q] = np.interp(far.flat[q], R[:, m], V[:, m]); sea.flat[q] = wet[np.clip(np.searchsorted(R[:, m], far.flat[q]), 0, len(R) - 1), m]
    im = cv2.remap(T, (c / cols * W).astype(np.float32), (y * H).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., ::-1].astype(np.float32); return im, np.clip((r - line + deep) / (deep / 2), 0, 1) * (1 - cv2.GaussianBlur(sea.astype(np.float32), (0, 0), 3))
def filled(g, mids, reach, wide=12., cell=.5):
    """The surface the ground would have if its hollows (up to `wide` metres across) were filled up to their rims, as a function of east and north: heights of the solid splats (middle one per cell), then a closing."""
    from scipy.ndimage import grey_closing, median_filter
    H = reach + wide + 4; n = int(2 * H / cell); i = (g["opacity"] > .5) & (np.abs(g["enu"][:, :2]) < H - 1).all(1); q = ((g["enu"][i, :2] + H) / cell).astype(int) @ [n, 1]; z = g["enu"][i, 2]; o = np.lexsort((z, q)); q, z = q[o], z[o]; s = np.flatnonzero(np.r_[True, q[1:] != q[:-1]]); k = np.diff(np.r_[s, len(q)])
    T = np.full(n * n, -60.); ok = k >= 25; T[q[s[ok]]] = z[(s + k // 2)[ok]]; y, x = np.mgrid[-1:1.01:cell / wide * 2, -1:1.01:cell / wide * 2]; T = median_filter(grey_closing(T.reshape(n, n), footprint=np.hypot(y, x) <= 1), 5)          # (nothing drawn there: a hole as deep as can be, which the closing fills like the others)
    return lambda e, m: T[np.clip(((e + H) / cell).astype(int), 0, n - 1), np.clip(((m + H) / cell).astype(int), 0, n - 1)]
if __name__ == "__main__":
    a = ap.parse_args(); app = f"{visitor.WORK}/env2/app"; j = json.load(open(f"{app}/{visitor.site(a.scene)}_land_{a.old}.json")); M = j["middle"]["metres"]; S = visitor.load(a.scene, a.src); im, solid, top = above(S, (0, 0), M, a.size, heights=True); fill = im.copy(); w = solid.copy(); out = np.zeros_like(im); left = np.ones(solid.shape, np.float32)
    for s in (1.5, 4, 12, 40): b, bw = cv2.GaussianBlur(im, (0, 0), s), cv2.GaussianBlur(solid, (0, 0), s); t = np.clip(bw / .5, 0, 1) * left; out += t[..., None] * b / np.maximum(bw, 1e-4)[..., None]; left = left - t          # (gaps: like what is round them)
    out = im + (1 - solid)[..., None] * out / np.maximum(1 - left, 1e-3)[..., None]
    # where the splats end before the land's own picture begins: that picture carried on inwards (a blur of what is round it was a smooth grey ring at the foot of Ña María's hill)
    ring, sure = carried(app, f"{visitor.site(a.scene)}_land_{a.old}", a.size, M); bare = np.clip((.5 - cv2.GaussianBlur(solid.astype(np.float32), (0, 0), .35 / M * a.size)) / .35, 0, 1) * sure; bare = cv2.GaussianBlur(bare.astype(np.float32), (0, 0), 2)[..., None]; out = out * (1 - bare) + ring * bare
    u = (np.arange(a.size) + .5) / a.size * M - M / 2; r = np.hypot(*np.meshgrid(u, u)); print(f"without splats and within 18 m: {(bare[..., 0] > .5)[r < 18].sum() * (M / a.size) ** 2:.0f} m2 painted like the land beyond")
    # where the painted ground lies deep under what is seen from above
    from scipy.ndimage import distance_transform_edt; from scipy.spatial import cKDTree
    top = top[tuple(distance_transform_edt(solid < .6, return_distances=False, return_indices=True))]; u = (np.arange(a.size) + .5) / a.size * M - M / 2; X, Y = np.meshgrid(u, -u); z = painted(app, f"{visitor.site(a.scene)}_land_{a.new}")(X.ravel(), Y.ravel()).reshape(X.shape); w = np.clip((top - z - .6) / .5, 0, 1); w = cv2.GaussianBlur(w.astype(np.float32), (0, 0), 1.2)[..., None]; q = np.flatnonzero(w.ravel() > .01)
    if len(q): firm = (S["opacity"] > .6) & (S["sig"].max(1) < .12); d, i = cKDTree(S["enu"][firm]).query(np.stack([X.ravel()[q], Y.ravel()[q], z.ravel()[q]], 1), k=24, workers=6); c = np.median(S["rgb"][firm][i], 1) * .85; far = np.clip(d[:, 0] / 1.5 - .3, 0, 1)[:, None]; low = out.copy().reshape(-1, 3); low[q] = c * (1 - far) + np.array([19., 17, 15]) * far; low = cv2.GaussianBlur(low.reshape(out.shape).astype(np.float32), (0, 0), 1.5); out = out * (1 - w) + low * w; print(f"deep under the surface: {(w > .5).mean() * M * M:.0f} m2, brightness there {np.percentile(low[w[..., 0] > .5] @ np.array([.3, .59, .11]), [10, 50, 90]).round()} (0-255)")
    f = f"{app}/{visitor.site(a.scene)}_land_{a.new}_middle.webp"
    if os.path.exists(f): os.remove(f)          # (near_sink.py makes the new version's files links to the old one's: writing into it would change both)
    cv2.imwrite(f, out[..., ::-1].clip(0, 255).round().astype(np.uint8), [cv2.IMWRITE_WEBP_QUALITY, 88]); print(f"{f}: {a.size} px for {M:g} m, {os.path.getsize(f) / 1e3:.0f} kB; the model covers {(solid > .9).mean():.1%} of it, open {(solid < .5).mean():.2%}")
    if a.pic: old = cv2.resize(cv2.imread(f"{app}/{j['middle']['url']}"), (a.size, a.size)); cv2.imwrite(a.pic, np.hstack([old, cv2.imread(f)]), [1, 90])

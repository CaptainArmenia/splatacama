"""land_sharp.py <scene> <version> [--look depths.npz] [--reach 22,170] [--dry] [--pic out.jpg]
The painted ground's smooth places get their real detail back from the photos. Its picture from above is laid from photos that saw the ground steeply AND measured it (surround_ortho.py); a plain that is only seen flat, over a hill's shoulder, by one photo or two, was measured by none, so it was filled with
the first model's blur: smooth grey blotches round Ña María's hill, beside sharp stones, though single photos show every tuft of it (29 Dec 2026). The app shows that picture to everyone who looks down from more than a few degrees. Here what a photo sees is asked of the finished scene (surround_second.py's
depths: its splats and its painted land), not of the photo's own measuring; each spot takes the photo that shows it largest, best from a visitor's side; only the detail comes from it, the broad colours stay the painted ground's own, and only where the ground is smoother than the photo. REAL detail, on a
height that is levelled, not measured. The eye-height picture gets it too, in its smooth patches. The version must not be live. LOOK at --pic (before, after, which photo) and at the page. ITS LIMIT, seen the same day: a tuft laid flat on the ground comes out three to six times too long, combed away from the photo; from the hill no difference, from 15 m up strokes. Between 24 and 75 m use shore_stand.py (far_ground.py does, by itself), this at most beyond 70 m. Holds one photo at a time: about 3 GB."""
import argparse, os, resource, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
from shore_lib import Land, Shore
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("version"); ap.add_argument("--look", help="what every photo sees of the scene (default env2/<scene>/second_depth.npz)"); ap.add_argument("--reach", default="22,170"); ap.add_argument("--flat", type=float, default=.05, help="a photo that sees a spot flatter than this (sine) isn't asked"); ap.add_argument("--slope", type=float, default=.7); ap.add_argument("--broad", type=float, default=.12, help="colours broader than this share of the distance stay the painted ground's own"); ap.add_argument("--much", default="1.15,1.9", help="the photo's detail against the painted ground's: from here on it counts, from there on all of it"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--pic"); a = ap.parse_args(); t0 = time.time()
A, name = f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.version}"
from scene_check import deployed, versions
if a.version in versions(deployed(), visitor.site(a.scene))[:2]: sys.exit(f"{a.version} is live: copy it to a new version first")
E = Shore(a.scene); L = Land(A, name); r0, r1 = map(float, a.reach.split(",")); look = np.load(a.look or f"{E.D}/second_depth.npz")["depth"]; E.depths([]); T = cv2.imread(f"{A}/{name}_above.webp"); H, W = T.shape[:2]; h, w = look.shape[1:]; pix = E.W / w / E.F
say = lambda *q: print(*q, f"; {time.time() - t0:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB", flush=True); G = lambda m, s: cv2.GaussianBlur(m, (0, 0), sigmaX=s[0], sigmaY=s[1], borderType=cv2.BORDER_REPLICATE); step = lambda x, lo, hi: (lambda t: t * t * (3 - 2 * t))(np.clip((x - lo) / (hi - lo), 0, 1))
def wide(m, s):          # a broad blur, made small first
    k = max(1, int(min(s) // 4)); q = cv2.resize(m, (m.shape[1] // k, m.shape[0] // k), interpolation=cv2.INTER_AREA) if k > 1 else m; q = G(q, (s[0] / k, s[1] / k)); return cv2.resize(q, m.shape[1::-1], interpolation=cv2.INTER_LINEAR) if k > 1 else q

# which photo for which spot, every 16 columns and 8 rows
cc, rr = np.arange(8, W, 16), np.arange(4, H, 8); X = L.texels(H, W, cc)[rr]; R = np.hypot(X[..., 0], X[..., 1]); use = (R > r0) & (R < r1); dn = np.hypot(np.gradient(X[..., 0], axis=0), np.gradient(X[..., 1], axis=0)); slope = np.abs(np.gradient(X[..., 2], axis=0)) / np.maximum(dn, 1e-3); side = np.abs(np.gradient(X[..., 2], axis=1)) / np.maximum(R * 2 * np.pi * 16 / W, 1e-3); use &= np.maximum(slope, side) < a.slope
vc = np.clip(((cc + .5) / W * L.cols).astype(int), 0, L.cols - 1); wet = np.zeros(use.shape, bool)
for k, c in enumerate(vc): wet[:, k] = np.interp(R[:, k], np.maximum.accumulate(L.R[:, c]), L.wet[:, c].astype(float)) > 0
use &= ~wet; best, pick = np.zeros(use.shape, np.float32), np.full(use.shape, -1, np.int16); V = X / np.maximum(np.linalg.norm(X[..., :2], axis=-1, keepdims=True), 1e-6)
def sight(i, X, near):          # where a place lies in photo i, and whether the finished scene leaves it in sight (a flat look crosses much ground within one pixel of the depths)
    q = X - E.C[i]; x = q @ E.R[i].T; z = np.maximum(x[..., 2], .1); u, v = x[..., 0] / z * E.F + E.W / 2, x[..., 1] / z * E.F + E.H / 2; ok = (x[..., 2] > 2) & (u > 6) & (v > 6) & (u < E.W - 6) & (v < E.H - 6); d = near[np.clip(v / E.H * h, 0, h - 1).astype(int), np.clip(u / E.W * w, 0, w - 1).astype(int)]; sine = -q[..., 2] / np.maximum(np.linalg.norm(q, axis=-1), .1)
    return u, v, sine, ok & (d > z * (.96 - 2.5 * pix / np.maximum(sine, .04)) - .4)
def screen(i):          # the nearest thing round each pixel; and what stood there for a moment (people, cars) hides everything
    d = look[i].astype(np.float32); d = np.where(d > 0, d, 6e4); d = cv2.erode(d, np.ones((3, 3), np.uint8))
    for _, _, x0, y0, x1, y1, *_ in E.people.get(E.names[i], []): d[max(int(y0 / E.H * h) - 3, 0):int(y1 / E.H * h) + 4, max(int(x0 / E.W * w) - 3, 0):int(x1 / E.W * w) + 4] = 0
    return d
for i in range(len(E.names)):
    u, v, sine, ok = sight(i, X, screen(i)); ok &= use & (sine > a.flat)
    if ok.sum() < 6: continue
    q = X - E.C[i]; far = np.linalg.norm(q, axis=-1); along = (q[..., :2] * V[..., :2]).sum(-1) / np.maximum(np.linalg.norm(q[..., :2], axis=-1), 1e-6)          # (1: the photo looks at it from the visitor's side, so what a tuft hides lies behind it for both)
    s = (E.F ** 2 * np.maximum(sine, 0) / far ** 2 * (.35 + .65 * np.clip(along, 0, 1)) * ok).astype(np.float32); s = G(s, (3, 3)) * ok; m = s > best; best[m] = s[m]; pick[m] = i
n = np.bincount(pick[pick >= 0], minlength=len(E.names)); say(f"{name}: {use.sum():,} spots of gentle ground between {r0:.0f} and {r1:.0f} m, {(pick >= 0)[use].mean():.0%} of them in free sight of a photo; {(n > 0).sum()} photos, most from {' '.join(E.names[i][4:8] for i in np.argsort(-n)[:8])}")

# their picture, on the land's own picture (two places above each other for each of its rows)
P, seen = np.zeros((2 * H, W, 3), np.uint8), np.zeros((2 * H, W), np.uint8); lab = cv2.resize(pick, (W, H), interpolation=cv2.INTER_NEAREST); lab2 = np.repeat(lab, 2, 0); by = {i: ([], []) for i in np.unique(pick[pick >= 0])}
for b in range(0, W, 1024):
    X2 = L.texels(H, W, np.arange(b, b + 1024), 2).astype(np.float32); l = lab2[:, b:b + 1024]; f = np.flatnonzero(l.ravel() >= 0); f = f[np.argsort(l.ravel()[f], kind="stable")]; v = l.ravel()[f]; cut = np.flatnonzero(np.diff(v)) + 1
    for g in np.split(f, cut) if len(f) else []: i = int(l.ravel()[g[0]]); by[i][0].append((g // 1024) * W + b + g % 1024); by[i][1].append(X2.reshape(-1, 3)[g])
for i, (at, x) in by.items():
    at, x = np.concatenate(at), np.concatenate(x); im = cv2.GaussianBlur(E.photo(i), (0, 0), .3); u, v, _, ok = sight(i, x, screen(i))
    for k in range(0, len(at), 32000): q = slice(k, k + 32000); P.reshape(-1, 3)[at[q]] = cv2.remap(im, (u[None, q] - .5).astype(np.float32), (v[None, q] - .5).astype(np.float32), cv2.INTER_LINEAR)[0]
    seen.reshape(-1)[at] = ok; by[i] = None
P = np.log2(np.maximum(P.astype(np.float32), 1.5)); P = (P[::2] * seen[::2, :, None] + P[1::2] * seen[1::2, :, None]) / np.maximum(seen[::2].astype(np.float32) + seen[1::2], 1)[..., None]; ok_ = np.minimum(seen[::2], seen[1::2]).astype(np.float32); del seen, by; say(f"the photos' picture of it, {ok_.sum() / 1e6:.1f} million places")
rad = L.texels(H, W, np.array([0, W // 4, W // 2, 3 * W // 4])); rad = np.hypot(rad[..., 0], rad[..., 1]).mean(1); y0, y1 = np.searchsorted(rad, [r0, r1]); per = (y1 - y0) / np.log(r1 / r0); broad = (a.broad * W / 2 / np.pi, a.broad * per); fine = (5., 2.); print(f"  rows {y0}-{y1}: a row is {100 / per:.2f} % of the distance; broad colours over {a.broad:.0%} of it")
y0, y1 = max(0, y0 - 120), min(H, y1 + 120); wrap = lambda m: np.concatenate([m[y0:y1, -600:], m[y0:y1], m[y0:y1, :600]], 1); un = lambda m: m[:, 600:-600]; k = wrap(ok_); p = wrap(P); del P; lb = wrap(np.where(ok_ > 0, lab, -1).astype(np.int16)); lum = lambda q: q @ np.array([.114, .587, .299], np.float32); kb = np.maximum(wide(k, broad), 1e-3); amount = lambda q: np.sqrt(np.maximum(G(lum(q - G(q, fine)) ** 2, (24, 8)), 1e-9))
out = {}
for f in ("above", "land"):
    t = T if f == "above" else cv2.imread(f"{A}/{name}_{f}.webp"); old = np.log2(np.maximum(wrap(t.astype(np.float32)), 1.5)); lo = wide(old * k[..., None], broad) / kb[..., None]; new = p.copy()
    for i in np.unique(lb[lb >= 0]): m = lb == i; new[m] += np.median((lo - p)[m][::7], 0)          # (each photo at the painted ground's brightness, so that no step stays where two meet)
    new = np.where(k[..., None] > 0, new, old); new += lo - wide(new * k[..., None], broad) / kb[..., None]; new = np.where(k[..., None] > 0, new, old); e1, e0 = amount(new), amount(old); lo_, hi_ = map(float, a.much.split(","))
    g = step(e1 / np.maximum(e0, 1e-3), lo_, hi_); inner = np.clip(cv2.distanceTransform((k > 0).astype(np.uint8), cv2.DIST_L2, 5) / 7, 0, 1); g = G(g, (8, 3)) * inner; z = old + g[..., None] * (new - old); after = amount(z); z = np.exp2(un(z)).round().clip(0, 255).astype(np.uint8); g = un(g)
    n = t.copy(); m = g > .01; n[y0:y1][m] = z[m]; out[f] = (t, n, g); say(f"{f}: the photo's detail on {g[ok_[y0:y1] > 0].mean():.0%} of what a photo sees; how much there is, before and after (stops, middle place): {np.median(e0[k > 0]):.3f} -> {np.median(after[k > 0]):.3f}")
    if a.dry: continue
    for g_, small in ((f, 0), (f"{f}_4k", 1)):
        path = f"{A}/{name}_{g_}.webp"
        if os.path.exists(path): o = n if not small else cv2.resize(n, cv2.imread(path).shape[1::-1], interpolation=cv2.INTER_AREA); cv2.imwrite(path[:-5] + ".new.webp", o, [cv2.IMWRITE_WEBP_QUALITY, (90 if not small else 88) if f == "land" else 84]); was = os.path.getsize(path); os.replace(path[:-5] + ".new.webp", path); print(f"  {os.path.basename(path)}: {was / 1e6:.1f} -> {os.path.getsize(path) / 1e6:.1f} MB")
if a.pic:
    rng = np.random.default_rng(3); pal = rng.integers(60, 255, (len(E.names) + 1, 3)).astype(np.uint8); pal[-1] = 40; sh = lambda im: cv2.resize(im[y0:y1][::-1], (3000, int((y1 - y0) * 3000 / W * 2)), interpolation=cv2.INTER_AREA); cv2.imwrite(a.pic, np.vstack([sh(out["above"][0]), sh(out["above"][1]), sh(pal[np.where(ok_ > 0, lab, -1)]), sh(out["land"][0]), sh(out["land"][1])]), [1, 90])
say("done")

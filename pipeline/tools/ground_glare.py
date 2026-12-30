"""ground_glare.py <scene> <land version> <file.splat> [--from 200] [--reach 450] [--dry] [--pic out.jpg]
Pale ground burnt white in the painted ground's pictures, beside splats that show it in its own colour: a photo against the sun is dark and was made up to 2.6 times as bright to go with the others, and a cream-coloured dirt road became white
where the splats end (Pirca del Chango Amaro, 28 Dec 2026). Splats lie on the painted ground in many places: there the two are compared, by the painting's brightness. Where its bright parts are more than 12 grey levels over the splats',
they are brought down to the splats' own colour, broad tones only (the grain stays); what is under --from stays as it is, and so does water. 15 s. Changes the version's pictures in place (_land, _above and their small ones)."""
import argparse, os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
from PIL import Image
from shore_lib import Land
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "ver", "splat")]; ap.add_argument("--from", dest="lo", type=float, default=200); ap.add_argument("--reach", type=float, default=450); ap.add_argument("--dry", action="store_true"); ap.add_argument("--pic"); a = ap.parse_args()
A = f"{visitor.WORK}/env2/app"; name = f"{visitor.site(a.scene)}_land_{a.ver}"; L = Land(A, name); g = visitor.load(a.scene, a.splat); p = g["enu"]; r = np.hypot(p[:, 0], p[:, 1]); k = (r > 25) & (r < 200) & (g["opacity"] > .6); p, r, C = p[k], r[k], g["rgb"][k].astype(np.float32); th = np.arctan2(p[:, 0], p[:, 1]) % (2 * np.pi); i0, n = L.inner, L.cols
ci = (th / 2 / np.pi * n).astype(int) % n; lo, hi = np.full(len(p), i0), np.full(len(p), L.rows - 1)
for _ in range(11): m = (lo + hi) // 2; q = L.R[m, ci] > r; hi = np.where(q, m, hi); lo = np.where(q, lo, m)
f = ((r - L.R[lo, ci]) / np.maximum(L.R[hi, ci] - L.R[lo, ci], 1e-6)).clip(0, 1); at = lambda M: M[lo, ci] * (1 - f) + M[hi, ci] * f; on = (np.abs(p[:, 2] - at(L.Z) - .15) < .35) & ~L.wet[lo, ci]; row = at(L.row)[on]; th, C = th[on], C[on]          # (splats that lie on the painted ground)
wrap = lambda v, s=64: np.concatenate([v[:, -s:], v, v[:, :s]], 1); soft = lambda v, s: cv2.GaussianBlur(wrap(v), (0, 0), s)[:, 64:-64]


def over(W, H):          # for each dot of a picture: land (1) or water (0), and less and less from two thirds of --reach on
    c = (np.arange(W) + .5) / W * n; c0 = c.astype(int) % n; v = (np.arange(H) + .5) / H; o = np.zeros((H, n), np.float32)
    for x in range(n): j = np.searchsorted(L.row[i0:, x], v).clip(0, L.rows - i0 - 1) + i0; o[:, x] = np.where(L.wet[j, x] | L.wet[np.maximum(j - 1, i0), x], 0, np.clip((a.reach - L.R[j, x]) / (a.reach / 3), 0, 1))
    return soft(o[:, c0], 2.)


for part in ("land", "above"):
    path = f"{A}/{name}_{part}.webp"
    if not os.path.exists(path): continue
    T = cv2.imread(path)[..., ::-1].astype(np.float32); H, W = T.shape[:2]; B = soft(T, 4.); y, x = (row * (H - 1)).astype(int).clip(0, H - 1), (th / 2 / np.pi * W).astype(int) % W; q = B[y, x]; b = q.mean(1); K, D, N = [a.lo], [np.zeros(3)], [0]
    for z in np.arange(a.lo + 6, 256, 8):
        s = (b >= z - 4) & (b < z + 4)
        if s.sum() >= 250: K.append(z); D.append(np.median(C[s], 0) - np.median(q[s], 0)); N.append(int(s.sum()))
    D = np.array(D); K = np.array(K, float); t = np.array([d.mean() for d in D]); big = K >= a.lo + 12; most = float(np.average(t[big], weights=np.array(N)[big])) if big.any() else 0
    print(f"{part}: the splats against the painting, by its brightness: " + (", ".join(f"{z:.0f}: {d:+.0f} ({c})" for z, d, c in zip(K[1:], t[1:], N[1:])) or "too few bright places"))
    if most > -12 or np.array(N)[big].sum() < 1500: print("  its bright parts are right, or too few of the splats lie there to tell: left as they are"); continue
    D = np.minimum(np.minimum.accumulate(D, 0), 0); land = over(W, H); bb = B.mean(-1); d = np.stack([np.interp(bb, K, D[:, j]) for j in range(3)], -1) * land[..., None]; O = (T + d).clip(0, 255); m = (d.mean(-1) < -8); print(f"  bright ground brought down by {-d.mean(-1)[m].mean() if m.any() else 0:.0f} on average, {m.mean():.2%} of the picture" + (" (dry)" if a.dry else ""))
    if a.pic and part == "land": ys = np.flatnonzero(m.any(1)); y0, y1 = (max(ys[0] - 40, 0), min(ys[-1] + 40, H)) if len(ys) else (0, 100); cv2.imwrite(a.pic, cv2.resize(np.vstack([T[y0:y1], O[y0:y1]])[..., ::-1], None, fx=.35, fy=.35, interpolation=cv2.INTER_AREA), [1, 88])
    if a.dry: continue
    im = Image.fromarray(O.round().astype(np.uint8)); im.save(path + ".new", format="webp", quality=90 if part == "land" else 86, method=4); os.replace(path + ".new", path); p4 = path.replace(".webp", "_4k.webp")
    if os.path.exists(p4): z4 = Image.open(p4).size; im.resize(z4, Image.BOX).save(p4 + ".new", format="webp", quality=88 if part == "land" else 84, method=4); os.replace(p4 + ".new", p4)

"""two_photos.py <scene> <photo A> <photo B> e0,n0,e1,n1 out.jpg [z0,z1=-30,-10] [--least .5] [--window .85]   the height of ground that only two photos show (or that the depth maps missed because these two were never compared)
Both photos are laid flat at one height after the other; where they show the same, that's where the ground is. Prints the places that agree well and the plane through them (for land_drop.py --to and --slope), and draws both photos at that plane, the heights and how well they agree (yellow: well). Even
sand agrees nowhere; pebbles and boulders do. A few seconds. Second Pirca Las Locitas, 28 Dec 2026: the beach of a cove that was sea and a smeared ramp in the scene. No good where the two look from the same side (nothing moves between the heights) or more than about 40 degrees apart."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools")); import argparse, cv2, numpy as np
from shore_lib import Shore
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "a", "b", "box", "pic")]; ap.add_argument("heights", nargs="?", default="-30,-10"); ap.add_argument("--least", type=float, default=.5); ap.add_argument("--window", type=float, default=.85, help="metres (sigma)"); ap.add_argument("--px", type=float, default=.06); ap.add_argument("--draw", type=float, help="draw both at this height, level, instead of on the plane found"); a = ap.parse_args()
E = Shore(a.scene); e0, n0, e1, n1 = map(float, a.box.split(",")); lo, hi = np.array([min(e0, e1), min(n0, n1)]), np.array([max(e0, e1), max(n0, n1)]); c = a.px; M, N = ((hi - lo) / c).round().astype(int); X, Y = np.meshgrid(lo[0] + (np.arange(M) + .5) * c, hi[1] - (np.arange(N) + .5) * c); ids = [next(k for k, n in enumerate(E.names) if q in n) for q in (a.a, a.b)]; IM = {i: cv2.imread(os.path.join(str(E.c["photos"]), E.names[i])) for i in ids}; G = {i: cv2.GaussianBlur(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2) for i, v in IM.items()}


def flat(i, z, im):          # the photo at places of that height
    x = (np.stack([X, Y, np.broadcast_to(z, X.shape)], -1) - E.C[i]) @ E.R[i].T; d = np.maximum(x[..., 2], .1); p, q = x[..., 0] / d, x[..., 1] / d; fx, fy, ox, oy, k1, k2, p1, p2 = E.c["orig"][i]; r2 = p * p + q * q; rad = 1 + k1 * r2 + k2 * r2 * r2; u = fx * (p * rad + 2 * p1 * p * q + p2 * (r2 + 2 * p * p)) + ox - .5; v = fy * (q * rad + p1 * (r2 + 2 * q * q) + 2 * p2 * p * q) + oy - .5; h, w = im.shape[:2]; return cv2.remap(im, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderValue=(0, 0, 0)), (x[..., 2] > 1) & (u > 0) & (u < w - 1) & (v > 0) & (v < h - 1)


s = a.window / c; b = lambda v: cv2.GaussianBlur(v, (0, 0), s); best, at = np.full(X.shape, -1., np.float32), np.zeros(X.shape, np.float32); z0, z1 = map(float, a.heights.split(","))
for z in np.arange(z0, z1, .15):
    (p, mp), (q, mq) = (flat(i, z, G[i]) for i in ids); m = (mp & mq).astype(np.float32); p, q = p - cv2.GaussianBlur(p, (0, 0), 1.8 * s), q - cv2.GaussianBlur(q, (0, 0), 1.8 * s); ap_, aq = b(p), b(q); n = (b(p * q) - ap_ * aq) / np.sqrt(np.maximum((b(p * p) - ap_ ** 2) * (b(q * q) - aq ** 2), 4)); n[b(m) < .98] = -1; w = n > best; best, at = np.where(w, n, best), np.where(w, z, at)
k = best > a.least; print(f"{E.names[ids[0]]} and {E.names[ids[1]]}: agree over {k.sum() * c * c:.0f} m2"); plane = None
if k.sum() > 200:
    lab, num = cv2.connectedComponents(k.astype(np.uint8))[1], 0
    for q in np.argsort(-np.bincount(lab[k]))[:8]:
        m = lab == q
        if q and m.sum() * c * c > .5: print(f"  round {X[m].mean():.1f},{Y[m].mean():.1f}: {m.sum() * c * c:.1f} m2 at {np.median(at[m]):.2f} m (agreement {best[m].max():.2f})")
    w = k.copy()
    for _ in range(6): J = np.stack([X[w] - X[k].mean(), Y[w] - Y[k].mean(), np.ones(w.sum())], 1); f = np.linalg.lstsq(J, at[w], rcond=None)[0]; r = at - (f[0] * (X - X[k].mean()) + f[1] * (Y - Y[k].mean()) + f[2]); w = k & (np.abs(r) < max(.4, 1.5 * np.median(np.abs(r[w]))))
    plane = f; print(f"  plane through {w.sum() / k.sum():.0%} of it: --to={X[k].mean():.1f},{Y[k].mean():.1f},{f[2]:.2f} --slope={f[0]:.3f},{f[1]:.3f} (LOOK whether it's plausible: a small patch says little about the slope)")
zz = a.draw if a.draw is not None else f[0] * (X - X[k].mean()) + f[1] * (Y - Y[k].mean()) + f[2] if plane is not None else (z0 + z1) / 2; T = [flat(i, zz, IM[i])[0] for i in ids]; q = cv2.applyColorMap(np.clip((at - z0) / (z1 - z0) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO); q[best < .35] //= 4; T += [q, cv2.applyColorMap(np.clip(best * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)]; T = [t.copy() for t in T]
for t in T:
    for e in range(int(np.ceil(lo[0] / 5)) * 5, int(hi[0]) + 1, 5): x = min(int((e - lo[0]) / c), M - 1); t[:, x] = t[:, x] // 2 + 60; cv2.putText(t, str(e), (x + 2, N - 4), 0, .45, (0, 255, 255), 1)
    for n in range(int(np.ceil(lo[1] / 5)) * 5, int(hi[1]) + 1, 5): y = min(int((hi[1] - n) / c), N - 1); t[y] = t[y] // 2 + 60; cv2.putText(t, str(n), (2, y - 2), 0, .45, (0, 255, 255), 1)
cv2.imwrite(a.pic, np.vstack([np.hstack(T[:2]), np.hstack(T[2:])]), [1, 90]); print(a.pic)

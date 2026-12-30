"""lumps.py <scene> <new version> [--firm .15] [--most 40] [--save f.npy]   lone lumps in the measured points (f.npz) that are mostly filled in: shore_close.py builds a body round a scrap of rock at the edge of a photo, and it stands on open ground like a ball (Pirca del chango Amaro, on the road, 23 of 1,280 points measured). Which: place, size, height over the ground, share measured"""
import argparse, sys; sys.path.insert(0, "tools"); import numpy as np, near_middle, visitor
from scipy import ndimage as ni
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("new"); ap.add_argument("--firm", type=float, default=.15); ap.add_argument("--most", type=float, default=40); ap.add_argument("--save"); a = ap.parse_args()
site = visitor.site(a.scene); q = np.load(f"shore/{a.scene}/f.npz"); p, firm = q["p"].astype(float), q["firm"]; G = near_middle.painted("env2/app", f"{site}_land_{a.new}"); r = np.hypot(p[:, 0], p[:, 1]); out = []; ids = []
for c, r0, r1 in ((.5, 0, 90), (1., 90, 220), (2., 220, 460)):          # (cells grow with the distance, as the points' spacing does)
    k = np.floor(p[:, :2] / c).astype(int); lo = k.min(0) - 3; k -= lo; g = np.zeros(k.max(0) + 4, bool); g[k[:, 0], k[:, 1]] = True; lab, n = ni.label(ni.binary_dilation(g, iterations=1), np.ones((3, 3))); l = lab[k[:, 0], k[:, 1]]; cells = np.bincount(lab[g], minlength=n + 1); N = np.bincount(l, minlength=n + 1); F = np.bincount(l, firm, minlength=n + 1)
    for i in np.flatnonzero((cells > 0) & (cells * c * c < a.most) & (F < a.firm * N) & (N > 30)):
        m = np.flatnonzero(l == i); e, n_ = p[m, :2].mean(0); d = np.hypot(e, n_)
        if not r0 <= d < r1: continue
        h = p[m, 2].max() - G(np.array([e]), np.array([n_]))[0]; w = np.ptp(p[m, :2], 0).max()
        if h > .4: out.append((d, e, n_, w, h, len(m), F[i] / N[i])); ids.append(m)
o = np.argsort([v[0] / max(v[3] * v[4], .1) for v in out]); print(f"{a.scene}: {len(out)} lone lumps, mostly filled in; the plainest first (as large as it looks from the middle)")
for i in o[:14]: d, e, n_, w, h, k, f = out[i]; print(f"   {e:.1f},{n_:.1f}  {d:.0f} m off, {w:.1f} m wide, {h:.1f} m over the ground, {k} points, {f:.0%} measured")
if a.save: np.save(a.save, np.concatenate(ids) if ids else np.zeros(0, int))

"""along.py <place>          step 3, after field.py. How many metres along the shore each place in the sea is

From each place it goes straight to the beach, down the distances of field.py, and reads where on the shoreline that lands. It grows to the left of the way the waves run (north, where they run east), is 0 before the site, and is evened out, the more the farther out.
What a wave is like changes along the shore, so its pieces must follow the shore's own curve: with metres north instead, the fronts bent the wrong way in the bay's south.
Adds along to field.npz; along.jpg shows lines every 50 m along (yellow) and out (blue). It prints how much the metres along grow in a metre: near 1 is right, and it may not pass 2, the most the app's file can hold.
"""
import sys
import cv2, numpy as np
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as gf, map_coordinates as mc
from scipy.spatial import cKDTree
from place import Place, evened

p = Place(sys.argv[1]); f = dict(np.load(p.at("field.npz"))); P, X = float(f["P"]), float(f["X"]); off = f["off"].astype(np.float32); H, W = off.shape; gy, gx = np.gradient(gf(off, 6 / P)); l = np.hypot(gx, gy) + 1e-6; gx /= l; gy /= l
# the shoreline: the longest line 3 m out
lines, _ = cv2.findContours((off > 3).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); c = max(lines, key=len)[:, 0].astype(float); inside = (c[:, 0] > 2) & (c[:, 0] < W - 3) & (c[:, 1] > 2) & (c[:, 1] < H - 3)
k = int(np.argmin(inside)); c = np.roll(c, -k, 0); inside = np.roll(inside, -k); i = np.where(inside)[0]; c = c[max(np.split(i, np.where(np.diff(i) > 1)[0] + 1), key=len)]; c = np.stack([gf(c[:, 0], 6, mode="nearest"), gf(c[:, 1], 6, mode="nearest")], 1); s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))] * P
mid = len(c) // 2; run = c[mid + 20] - c[mid - 20]; i = c[mid]; way = -np.array([gx[int(i[1]), int(i[0])], gy[int(i[1]), int(i[0])]]); s = s if run @ np.array([-way[1], way[0]]) > 0 else -s
s -= s[np.argmin(np.hypot(c[:, 0] * P + P / 2 - X, c[:, 1] * P + P / 2 - X))]; print(f"shoreline: {np.ptp(s):.0f} m, from {s.min():.0f} to {s.max():.0f}")

q = 2; J, I = np.mgrid[0:H:q, 0:W:q]; o = off[::q, ::q]; use = (o > 3) & (o < 720); y, x = J[use].astype(np.float32), I[use].astype(np.float32); going = np.arange(y.size)
for _ in range(420):
    at = [y[going], x[going]]; d = mc(off, at, order=1, mode="nearest"); on = d > 4; going = going[on]
    if not going.size: break
    at = [y[going], x[going]]; h = np.minimum(2., .35 * d[on] / P + .2); y[going] -= h * mc(gy, at, order=1, mode="nearest"); x[going] -= h * mc(gx, at, order=1, mode="nearest")
d, n = cKDTree(c).query(np.stack([x, y], 1), workers=8); print(f"{going.size} of {y.size} places never got there; the others landed within {np.percentile(d * P, 95):.1f} m of it")
a = np.full(o.shape, np.nan, np.float32); a[use] = np.where(d * P < 30, s[n], np.nan); ok = np.isfinite(a); w = ok.astype(np.float32); z = np.nan_to_num(a)
levels = [(2., 3.), (5., 40.), (10., 150.), (20., 350.)]; out = evened(o, levels, [gf(z, k) / np.maximum(gf(w, k), 1e-6) for k, _ in levels]); near = edt(~ok, return_distances=False, return_indices=True); full = cv2.resize(np.where(ok, out, out[near[0], near[1]]).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR); gy2, gx2 = np.gradient(full, P); rate = np.hypot(gx2, gy2)[::q, ::q]
for lo, hi in ((5, 50), (50, 150), (150, 300), (300, 470)): print(f"  {lo}-{hi} m out: a metre along is {', '.join('%.2f' % v for v in np.percentile(rate[ok & (o > lo) & (o < hi)], [5, 50, 95]))} m of shore (5, 50, 95 %)")
f["along"] = full.astype(np.float32); np.savez(p.at("field.npz"), **f); im = cv2.cvtColor(np.clip(off / 700 * 200, 0, 200).astype(np.uint8), cv2.COLOR_GRAY2BGR); im[~f["wet"]] = (60, 80, 90)
for v, colour in ((full, (0, 200, 255)), (off, (255, 120, 0))): im[(np.abs((v / 50 + .5) % 1 - .5) < .045) & f["wet"] & (off < 500)] = colour
cv2.imwrite(p.at("along.jpg"), im[::-1])

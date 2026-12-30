"""travel.py <place> [heading]          step 4, after along.py. When a wave gets to each place of the bay, and which way it runs there

A swell comes from the open sea as straight fronts that run towards the heading (place.json's, or the one given to try it). Over shallow water it is slower: its pace squared is 6.37 + 0.06076 for each metre from the shore, fitted to how far the fronts of the site's photos come between one photo and the next. So it bends towards the beach and round a headland: the eikonal equation, solved by sweeping over the bay.
Adds to field.npz: arrival (how much later than at the site a wave ends its run on the shore, in seconds), runE and runN (the way it runs). Evened out, the more the farther out: where two parts of a front meet there would be a kink.
**To find the heading, and the seconds between waves: travel.jpg.** Its red lines are fronts 14.5 s apart over the land's own picture. They must lie along the picture's white bands and as far apart. At Pozo de Agua Dulce 52 degrees did, 65 didn't.
"""
import sys
import cv2, numba as nb, numpy as np
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as gf
from place import Place, evened, to_go

p = Place(sys.argv[1]); f = dict(np.load(p.at("field.npz"))); P0, X = float(f["P"]), float(f["X"]); q = 2; P = P0 * q; off = f["off"][::q, ::q].astype(float); H, W = off.shape; heading = np.radians(float(sys.argv[2]) if len(sys.argv) > 2 else p.heading)
sea = f["wet"][::q, ::q] & (off > 1.); slow = 1 / np.sqrt(np.maximum(np.minimum(6.37 + .06076 * off, np.maximum(.6 * off, .3)), .3)); E, N = np.meshgrid(np.arange(W) * P - X, np.arange(H) * P - X)
T = np.full((H, W), 1e9); plane = (E * np.sin(heading) + N * np.cos(heading)) / np.sqrt(6.37 + .06076 * 1100); rim = np.zeros((H, W), bool); rim[:, :2] = rim[:2] = rim[-2:] = True; rim &= sea; far = sea & (off > 1000); given = rim | far; T[given] = plane[given] - plane[rim].min()


@nb.njit(cache=False)
def sweep(T, sea, given, slow, h, rounds):
    H, W = T.shape
    for r in range(rounds):
        most = 0.
        for d in range(4):
            for y in (range(H) if d < 2 else range(H - 1, -1, -1)):
                for i in range(W):
                    x = i if d % 2 == 0 else W - 1 - i
                    if not sea[y, x] or given[y, x]: continue
                    a = min(T[y, x - 1] if x else 1e9, T[y, x + 1] if x < W - 1 else 1e9); b = min(T[y - 1, x] if y else 1e9, T[y + 1, x] if y < H - 1 else 1e9); s = slow[y, x] * h
                    t = min(a, b) + s if abs(a - b) >= s else .5 * (a + b + np.sqrt(2 * s * s - (a - b) ** 2))
                    if t < T[y, x]: most = max(most, T[y, x] - t); T[y, x] = t
        if most < 1e-3: return r + 1
    return rounds


sweep(T, sea, given, slow, P, 60); ok = sea & (T < 1e8); A = np.where(ok, T + to_go(off), 0); w = ok.astype(float); levels = [(5., 3.), (10., 40.), (20., 150.), (35., 350.)]
out = evened(off, levels, [gf(A, k / P) / np.maximum(gf(w, k / P), 1e-6) for k, _ in levels]); j = edt(~ok, return_distances=False, return_indices=True); out = np.where(ok, out, out[j[0], j[1]]); T2 = out - to_go(np.maximum(off, 1.))
gy, gx = np.gradient(gf(T2, 8 / P), P); l = np.hypot(gx, gy) + 1e-9; runE, runN = (np.where(ok, v, v[j[0], j[1]]) for v in (gx / l, gy / l)); up = lambda a: cv2.resize(a.astype(np.float32), (W * q, H * q), interpolation=cv2.INTER_LINEAR)
here = int(X / P); out -= out[here, np.where(ok[here])[0].max()]; f["arrival"], f["runE"], f["runN"] = up(out), up(runE), up(runN); np.savez(p.at("field.npz"), **f)
for north in (600, 300, 100, 0, -100, -300, -500, -700):
    y = int((north + X) / P); xs = np.where(ok[y] & (off[y] > 100) & (off[y] < 250))[0]
    if len(xs): x = xs[len(xs) // 2]; print(f"  {north:5d} m north, {off[y, x]:.0f} m out: a wave comes {out[y, x]:+.0f} s after the site's, and runs towards {np.degrees(np.arctan2(runE[y, x], runN[y, x])):.0f} degrees")
west, east, south, north = (int(v) for v in p.waters); E2, N2 = np.meshgrid(np.arange(west, east, 1.2), np.arange(north, south, -1.2)); im = p.from_above(E2, N2).astype(np.uint8); at = lambda a: cv2.remap(a.astype(np.float32), ((E2 + X) / P0 - .5).astype(np.float32), ((N2 + X) / P0 - .5).astype(np.float32), cv2.INTER_LINEAR)
t, o = at(up(T2)), at(f["off"]); im[(np.abs(((t - 3) / 14.5 + .5) % 1 - .5) < .012) & (o > 2) & (o < 600)] = (0, 0, 255); cv2.imwrite(p.at("travel.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88])

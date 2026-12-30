"""field.py <place>          step 2. How far each place in the sea is from the water's edge, and the water's colour without its foam, both from the land's own picture

The edge is where the sand turns wet in that picture (place.json may give other limits for dry sand, "dry": [blue less red, light]). The distance is evened out, the more the farther out: a front far out doesn't follow every bend of the beach.
The colour: in a window 28 m along the shore and 12 across, the darker pixels; on the wet sand the middling ones. Writes field.npz (off: metres from the edge; wet: where there is sea; water: the colour) and field.jpg to look at: the picture, lines at 0, 20, 40, 100, 200 and 400 m, the colour.
"""
import sys
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import binary_closing, binary_opening, distance_transform_edt as edt, gaussian_filter as gf
from place import LIGHT, Place, linear, srgb

p = Place(sys.argv[1]); m = p.mesh(); C, last = m["C"], m["R"] - 1; P, X = 2., 1500; at = np.arange(-X, X, P) + P / 2; E, N = np.meshgrid(at, at); d = np.hypot(E, N); c = np.round((np.arctan2(E, N) % (2 * np.pi)) / (2 * np.pi) * C).astype(int) % C; blue_less_red, light = getattr(p, "dry", (2, 222))
ld = np.log(np.maximum(d, .05)); wet = np.zeros(E.shape, bool)          # what the land's mesh says is water
for q in range(C): s = c == q; lo = np.log(m["d"][:, q]); r = np.searchsorted(lo, ld[s]).clip(1, last); r = np.where(ld[s] - lo[r - 1] < lo[r] - ld[s], r - 1, r); wet[s] = m["water"][r, q]


def without_islands(a, metres=1500): k, lab, st, _ = cv2.connectedComponentsWithStats((~a).astype(np.uint8)); return a | np.isin(lab, [i for i in range(1, k) if st[i, 4] * P * P < metres])


wet = without_islands(wet); pic = p.from_above(E, N).astype(np.float32)[..., ::-1]
blue = gf(pic[..., 2] - pic[..., 0], .8); lumi = gf(pic.mean(-1), .8); dry = binary_opening((d < 420) & (blue < blue_less_red) & (lumi < light), iterations=1)
sea = binary_closing(np.pad(wet & ~dry, 6, mode="edge"), iterations=2)[6:-6, 6:-6] & wet; k, lab, st, _ = cv2.connectedComponentsWithStats(sea.astype(np.uint8)); sea = without_islands(lab == 1 + st[1:, 4].argmax())
sd = (edt(sea) - edt(~sea)) * P; sd = np.where(sd > 0, sd - P / 2, sd + P / 2); levels = [(.5, sd)] + [(s, gf(sd, s / P, mode="nearest")) for s in (4, 10, 25, 60, 120)]; want = np.clip(.45 * np.maximum(sd, 0) + 3, 3, 120); off = levels[0][1].copy()
for (a, x), (b, y) in zip(levels, levels[1:]): f = np.clip((np.log(want) - np.log(a)) / (np.log(b) - np.log(a)), 0, 1); off = np.where(want >= a, x * (1 - f) + y * f, off)

west, east, south, north = p.waters; box = (slice(int((X + south) / P), int((X + north) / P)), slice(int((X + west) / P), int((X + east) / P))); hn, he, step = 7, 3, 2; lin = linear(pic / 255); y, l, s, o = (lin @ LIGHT.astype(np.float32))[box], lin[box], sea[box], off[box]; h, w = y.shape
py = np.pad(np.where(s, y, np.inf), ((hn, hn), (he, he)), constant_values=np.inf); pl = np.pad(l, ((hn, hn), (he, he), (0, 0))); window = (2 * hn + 1, 2 * he + 1); size = window[0] * window[1]


def row(j):
    out = np.full((w // step, 3), np.nan, np.float32); v = np.lib.stride_tricks.sliding_window_view(py[j:j + window[0]], window)[0, ::step].reshape(-1, size); q = np.lib.stride_tricks.sliding_window_view(pl[j:j + window[0]], window, axis=(0, 1))[0, ::step].transpose(0, 2, 3, 1).reshape(v.shape[0], -1, 3)
    by = np.argsort(v, 1); have = np.isfinite(v).sum(1); t = np.clip((o[j, ::step][:v.shape[0]] - 14) / 16, 0, 1); lo = .30 * (1 - t) + .08 * t; hi = .60 * (1 - t) + .30 * t
    for i in range(v.shape[0]):
        if have[i] >= 12: a, b = int(have[i] * lo[i]), max(int(have[i] * hi[i]), int(have[i] * lo[i]) + 3); out[i] = q[i, by[i, a:b]].mean(0)
    return out


with ThreadPoolExecutor(10) as ex: water = np.stack(list(ex.map(row, range(0, h, step))))
ok = np.isfinite(water[..., 0]); weight = gf(ok.astype(float), (3, 1.2)); water = np.stack([gf(np.where(ok, np.nan_to_num(water[..., i]), 0), (3, 1.2)) / np.maximum(weight, 1e-4) for i in range(3)], -1); water[weight < .02] = np.nan
np.savez(p.at("field.npz"), off=off.astype(np.float32), wet=sea, P=P, X=X, water=water.astype(np.float32), wE=at[box[1]][::step], wN=at[box[0]][::step])
u = pic[box][::-step, ::step, ::-1].astype(np.uint8); g = u.copy(); far = off[box][::-step, ::step]
for q, colour in ((0, (0, 0, 255)), (20, (0, 255, 255)), (40, (255, 255, 0)), (100, (255, 0, 255)), (200, (0, 255, 0)), (400, (0, 128, 255))): g[np.abs(far - q) < 1.5] = colour
cv2.imwrite(p.at("field.jpg"), np.concatenate([u, g, np.nan_to_num(srgb(water))[::-1, :, ::-1].astype(np.uint8)], 1), [cv2.IMWRITE_JPEG_QUALITY, 90]); print(f"sea out to {off.max():.0f} m from the shore; its colour known in {100 * ok.mean():.0f} % of the waters")

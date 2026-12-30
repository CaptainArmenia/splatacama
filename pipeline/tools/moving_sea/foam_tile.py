"""foam_tile.py <video folder>          a tile of real foam, from a still of the drone's video laid flat, as a height field: cut at any height, what stands out is that foam at some share of cover

video.json's foam says where: second (one of the stills), centre (metres on the plane) and waves (which way they run there, in degrees from x). It must be foam all over, some seconds after a front, seen from close by: 24 x 24 m here, 2.3 cm a pixel.
Its edges are joined along the line that shows least (the cheapest path through an overlap of 4 m), so that it can lie side by side with itself. Then the light and age that change slowly across it are evened out, and its brightness is put in order: the brightest pixel is the highest, with heights spread like chance (a normal distribution).
Foam that opens into lace keeps its threads and loses the thin film between them. The same happens here when the water rises over the heights: the shader needs one texture for foam of every age.
Writes tex/L.npy (the heights) and tex/tile.png (the foam itself), which tiles.py packs; tex/levels.jpg: the tile, and its foam at 90, 70, 50, 30 and 12 % of cover; tex/tiled.jpg: two by two, to look for seams.
"""
import math, os, sys
import cv2, numpy as np
from scipy.ndimage import gaussian_filter as gf
from scipy.special import erfinv
from video_lib import Video, ways

N, METRES, OVERLAP = 1024, 24., 170


def seam(cost):          # the cheapest path down the rows
    c = cost.copy(); H = len(c); path = np.zeros(H, int)
    for r in range(1, H): up = c[r - 1]; best = up.copy(); best[1:] = np.minimum(best[1:], up[:-1]); best[:-1] = np.minimum(best[:-1], up[1:]); c[r] += best
    path[-1] = c[-1].argmin()
    for r in range(H - 2, -1, -1): lo = max(0, path[r + 1] - 1); path[r] = lo + c[r, lo:path[r + 1] + 2].argmin()
    return path


def joined(m):          # what lies beyond the right edge goes over the left one
    a, b = m[:, N:N + OVERLAP].astype(np.float32), m[:, :OVERLAP].astype(np.float32); at = seam(cv2.GaussianBlur(((a - b) ** 2).sum(-1), (5, 5), 1.2)); share = np.clip((np.arange(OVERLAP)[None] - at[:, None]) / 2.0 + .5, 0, 1)[..., None]; out = m[:, :N].astype(np.float32); out[:, :OVERLAP] = a * (1 - share) + b * share; return out


v = Video(sys.argv[1]); s = v.set["foam"]; os.makedirs(v.at("tex"), exist_ok=True); u, w = ways(s["waves"]); px = METRES / N; size = (N + OVERLAP) * px; along, out = np.meshgrid(np.arange(-size / 2, size / 2, px) + px / 2, np.arange(-size / 2, size / 2, px) + px / 2)
m = v.flat(v.nearest(s["second"]), s["centre"][0] + w[0] * along + u[0] * out, s["centre"][1] + w[1] * along + u[1] * out, cv2.imread(v.at(f"full/f_{s['second']}.jpg")), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
tile = np.transpose(joined(np.transpose(joined(m.astype(np.float32)), (1, 0, 2))), (1, 0, 2)); cv2.imwrite(v.at("tex/tile.png"), np.clip(tile, 0, 255).astype(np.uint8))
g = lambda a, s: gf(a, s, mode="wrap"); fine = g(tile.mean(-1), .8); mean = g(fine, 90); z = (fine - mean) / np.sqrt(np.maximum(g(fine ** 2, 90) - mean ** 2, 1)); order = z.ravel().argsort().argsort().reshape(z.shape) / z.size; L = math.sqrt(2) * erfinv(np.clip(2 * order - 1, -.9995, .9995)); np.save(v.at("tex/L.npy"), L.astype(np.float32))
looks = [np.clip(tile, 0, 255)]
for cover in (.9, .7, .5, .3, .12): level = -math.sqrt(2) * erfinv(2 * cover - 1); a = 1 / (1 + np.exp(-(L - level) / .12))[..., None]; looks.append(np.array([105, 82, 62], np.float32) * (1 - a) + np.array([238, 228, 218], np.float32) * (.86 + .14 * np.clip((L - level) / 1.6, 0, 1))[..., None] * a)
looks = [cv2.resize(q.astype(np.float32), (620, 620), interpolation=cv2.INTER_AREA) for q in looks]; cv2.imwrite(v.at("tex/levels.jpg"), np.concatenate([np.concatenate(looks[:3], 1), np.concatenate(looks[3:], 1)]).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])
cv2.imwrite(v.at("tex/tiled.jpg"), np.tile(cv2.resize(tile.astype(np.float32), (500, 500), interpolation=cv2.INTER_AREA), (2, 2, 1)).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88]); print("tex/L.npy, tex/tile.png")

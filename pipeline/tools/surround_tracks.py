"""Surroundings from the photos: the tracks, for the picture from above (surround_above.py).

Told from colour alone, a streak behind a bright stone looks like a path. So the tracks of a scene are marked once by eye,
roughly, on its plan (<dir>/tracks.json: [{"name", "w": metres wide, "p": [[east, north], ...]}, ...]); here they are
brought onto the bright ground of the picture, carried over the stretches the land hides, and drawn.

- trace(im, seen, half, paths): lists of points (metres east, north), half a metre apart, down the middle of each track
- draw(im, seen, half, lines, widths): (picture, how much each pixel is track 0-1): the photo's own ground where it
  shows the track, its colour carried along the line where it doesn't (plain: only that colour, everywhere, evened out over a longer stretch)
"""
import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
f32 = lambda m: m.astype(np.float32); lum = lambda m: m @ np.array([.3, .59, .11], np.float32)


def route(cost, a, b):
    """The cheapest way from a to b (rows, columns) over a picture of costs."""
    h, w = cost.shape; ids = np.arange(h * w).reshape(h, w); I, J, V = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        p = ids[:h - dy, max(0, -dx):w - max(0, dx)].ravel(); o = ids[dy:, max(0, dx):w - max(0, -dx)].ravel(); I.append(p); J.append(o); V.append((cost.ravel()[p] + cost.ravel()[o]) / 2 * np.hypot(dy, dx))
    _, pre = dijkstra(coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(h * w,) * 2).tocsr(), directed=False, indices=ids[a], return_predecessors=True); way = [ids[b]]
    while way[-1] != ids[a]: way.append(pre[way[-1]])
    return np.stack(np.unravel_index(way[::-1], (h, w)), 1)


def even(p, m):
    """A line smoothed over m points each way, its ends held."""
    k = np.hanning(2 * m + 3)[1:-1]; k /= k.sum(); return np.stack([np.convolve(np.concatenate([np.repeat(p[:1, i], m), p[:, i], np.repeat(p[-1:, i], m)]), k, "valid") for i in range(p.shape[1])], 1)


def bright(im, seen, px, over=6.0):
    """How much brighter (and greyer) than the ground around."""
    w = f32(seen); mean = cv2.GaussianBlur(im * w[..., None], (0, 0), over / px) / np.maximum(cv2.GaussianBlur(w, (0, 0), over / px), 1e-3)[..., None]; return np.where(seen, lum(im - mean) - .35 * np.clip((im.max(-1) - im.min(-1)) - 26, 0, 40), 0)


def trace(im, seen, half, paths, cell=.55):
    N = len(im); k = max(1, int(round(cell * N / (2 * half)))); M = N // k; px = 2 * half / M; small = lambda m: cv2.resize(f32(m), (M, M), interpolation=cv2.INTER_AREA); im = small(im); ok = small(seen) > .5; up = f32(bright(im, ok, px)); yy, xx = np.mgrid[0:M, 0:M].astype(np.float32); out = []; m4 = int(round(4 / px)); n_ = int(2.5 / px); gy, gx = np.mgrid[-n_:n_ + 1, -n_:n_ + 1]; far = np.hypot(gy, gx)
    for t in paths:
        wide = t["w"] / px; soft = cv2.GaussianBlur(up, (0, 0), .32 * wide); cost = np.where(ok, .06 + np.exp(-soft / 6), .8).clip(.06, 6); P = np.array(t["p"], float); at = np.stack([(half - P[:, 1]) / px - .5, (P[:, 0] + half) / px - .5], 1).round().astype(int); pts = []
        for j, (y, x) in enumerate(at): c = cost[y - n_:y + n_ + 1, x - n_:x + n_ + 1] + .04 * far + 9 * (far > n_); i = np.unravel_index(c.argmin(), c.shape); at[j] = y + i[0] - n_, x + i[1] - n_
        for a, b in zip(at[:-1], at[1:]): m = int(8 / px); lo = np.minimum(a, b) - m; hi = np.maximum(a, b) + m + 1; seg = route(cost[lo[0]:hi[0], lo[1]:hi[1]], tuple(a - lo), tuple(b - lo)) + lo; pts.append(seg if not pts else seg[1:])
        p = even(np.concatenate(pts).astype(float), m4); m = int(np.ceil(1.1 * wide))
        for _ in range(3):                                                # to the middle of the bright strip
            q = p.copy()
            for j, (y, x) in enumerate(p): y0, x0 = int(y) - m, int(x) - m; c = (slice(y0, y0 + 2 * m + 2), slice(x0, x0 + 2 * m + 2)); g = np.clip(soft[c] - 2, 0, None) * np.exp(-((yy[c] - y) ** 2 + (xx[c] - x) ** 2) / (.9 * wide) ** 2); q[j] = (np.array([(g * yy[c]).sum(), (g * xx[c]).sum()]) + .8 * p[j]) / (g.sum() + .8)
            p = even(q, m4)
        out.append(np.stack([(p[:, 1] + .5) * px - half, half - (p[:, 0] + .5) * px], 1))
    return out


def draw(im, seen, half, lines, widths, seed=3, plain=False):
    N = len(im); px = 2 * half / N; rng = np.random.default_rng(seed); up = bright(im, seen, px); own = seen & (cv2.GaussianBlur(f32(up), (0, 0), .25 / px) > 5); out = im.copy(); much = np.zeros((N, N), np.float32); broad = cv2.GaussianBlur(im, (0, 0), .4 / px)
    grain = lambda size: cv2.resize(f32(rng.normal(size=(int(2 * half / size) + 2,) * 2)), (N, N), interpolation=cv2.INTER_CUBIC); wob, fine = grain(1.6), grain(.35) + grain(1.1)
    for l, w in sorted(zip(lines, widths), key=lambda t: t[1]):
        x, y = (l[:, 0] + half) / px - .5, (half - l[:, 1]) / px - .5; k = (x > 2) & (y > 2) & (x < N - 3) & (y < N - 3)
        if k.sum() < 3: continue
        # the track's colour along the line, from where the photo shows it
        n = max(1, int(np.ceil(np.median(np.hypot(np.diff(x), np.diff(y)))))); t = np.arange(0, len(x) - 1 + 1e-6, 1 / n); x, y = np.interp(t, np.arange(len(x)), x), np.interp(t, np.arange(len(l)), y); inside = (x > 1) & (y > 1) & (x < N - 2) & (y < N - 2); xi, yi = x.round().astype(int).clip(0, N - 1), y.round().astype(int).clip(0, N - 1); g = own[yi, xi] & inside & ((not plain) | (up[yi, xi] > 12)); c = broad[yi, xi]; d = np.hypot(np.diff(x), np.diff(y)).mean() * px; tint = np.zeros_like(c); got = np.zeros(len(c), bool)
        for sg in ((14, 40, 120, 400) if plain else (2.5, 12, 60, 400)): m = int(min(2.5 * sg / d, len(c) * 2)); ker = np.exp(-(np.arange(-m, m + 1) * d / sg) ** 2 / 2); ww = np.convolve(f32(g), ker, "full")[m:m + len(c)]; now = ~got & (ww * d > .8); tint[now] = np.stack([np.convolve(c[:, i] * g, ker, "full")[m:m + len(c)] for i in range(3)], 1)[now] / ww[now, None]; got |= now
        if not got.any(): continue
        if plain and g.sum() > 20: sure = g & (up[yi, xi] >= np.percentile(up[yi[g], xi[g]], 60)); tint = np.where(got[:, None], .3 * tint, 0) + (1 - .3 * got[:, None]) * np.median(c[sure], 0)          # mostly the track's usual colour
        m = int(np.ceil((w + 1.5) / px)); x0, x1, y0, y1 = max(0, xi[inside].min() - m), min(N, xi[inside].max() + m + 1), max(0, yi[inside].min() - m), min(N, yi[inside].max() + m + 1); s = (slice(y0, y1), slice(x0, x1)); z = np.full((y1 - y0, x1 - x0), 255, np.uint8); z[yi[inside] - y0, xi[inside] - x0] = 0
        dist, near = cv2.distanceTransformWithLabels(z, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); who = np.zeros(near.max() + 1, int); j = np.flatnonzero(inside); who[near[yi[j] - y0, xi[j] - x0]] = j; dist = dist * px; cc = tint[who[near]] + (0 if plain else 2.2) * fine[s][..., None]
        e = np.clip((w / 2 * (1 + .22 * wob[s]) - dist) / .5 + .5, 0, 1); mine = own[s] & (dist < .75 * w); pic = np.where(mine[..., None] & (not plain), im[s], cc); e = np.maximum(e, cv2.GaussianBlur(f32(mine), (0, 0), .12 / px)); out[s] = out[s] * (1 - e[..., None]) + pic * e[..., None]; much[s] = np.maximum(much[s], e)
    return out, much

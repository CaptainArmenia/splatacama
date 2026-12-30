"""Surroundings from the photos: the sky's edge, for the steps that come before surround_open.py.

- sky(im, up): where a photo (BGR, 8 bit) shows sky: joined to the top of the frame by pixels coloured like sky (blue, or
  bright and grey); up: each pixel's direction, how far up it looks (its sine).
- hills(c, dem): how far a scene leans, from the hills: the photos' skyline against the elevation data's. Whatever stands near
  (walls, bushes, rocks) can only raise the photos' skyline; so the right lean is the one that brings the most of it onto the
  elevation data's while hardly any of it falls below.
"""
import os
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from scipy.ndimage import map_coordinates


def sky(im, up, floor=-.09):
    b, g, r = (im[..., k].astype(np.float32) for k in range(3)); lum = .3 * r + .59 * g + .11 * b
    s = (((b > r + 4) & (lum > 105)) | ((lum > 165) & (np.abs(b - r) < 26))) & (up > floor)
    n, lab = cv2.connectedComponents(s.astype(np.uint8), connectivity=4); top = np.unique(lab[:3][s[:3]]); s = np.isin(lab, top[top > 0]) & s
    return cv2.morphologyEx(s.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0


def sure(p):
    """Which of surround_points.py's points to go by: three photos agree, or two that stand well apart as the point sees them.
    (Under a degree a distance is a guess: a quarter of those points lay 26 m under the elevation data, the rest within a metre or two.)"""
    return p["views"] >= 3 if "angle" not in p.files else ((p["views"] >= 2) & (p["angle"] > 1)) | (p["angle"] > 2.5)


def undistorted(c, i, W, H, F):
    """Photo i as a pinhole picture W x H, focal length F; and how far up each pixel looks."""
    im = cv2.imread(os.path.join(str(c["photos"]), str(c["names"][i]))); fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][i]; f = max(1, int(im.shape[1] // (W * 1.3))); im = cv2.resize(im, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA) if f > 1 else im
    x, y = np.meshgrid((np.arange(W) + .5 - W / 2) / F, (np.arange(H) + .5 - H / 2) / F); r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2
    u = fx * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + ox; v = fy * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + oy
    ray = np.stack([x, y, np.ones_like(x)], -1); ray /= np.linalg.norm(ray, axis=-1, keepdims=True); return cv2.remap(im, (u / f - .5).astype(np.float32), (v / f - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), ray @ c["R"][i].astype(float)


def edges(c, i):
    """The skyline in photo i: bearing and elevation (degrees, in the scene's own frame), a pixel column each."""
    k = 2; W, H, F = int(c["W"]) // k, int(c["H"]) // k, float(c["F"]) / k; im, w = undistorted(c, i, W, H, F); s = sky(im, w[..., 2])
    if s.mean() < .01: return np.zeros((0, 2))
    first = np.where(s.all(0), H, (~s).argmax(0)); cols = np.flatnonzero((first > 6) & (first < H - 6)); rows = first[cols]          # going down from the top, the first pixel that isn't sky
    p = .5 * (w[rows - 1, cols] + w[rows, cols]); p /= np.linalg.norm(p, axis=1, keepdims=True); return np.stack([np.degrees(np.arctan2(p[:, 0], p[:, 1])) % 360, np.degrees(np.arcsin(p[:, 2]))], 1)


def hills(c, dem, reach=4.0, least=350.0, most=6000.0):
    """How far the scene leans, from the hills: (lean toward east and north in degrees, or None; a line on how good it is)."""
    C = c["C"].astype(float); half, step = float(dem["far_half"]), float(dem["far_step"]); hn, sn = float(dem["half"]), float(dem["step"]); sea = float(dem["sea_dem"] if "sea_dem" in dem.files else dem["sea"])
    with ThreadPoolExecutor(8) as ex: got = list(ex.map(lambda i: edges(c, i), range(len(C))))
    az = np.radians(np.arange(0, 360, .5)); r = np.exp(np.arange(np.log(least), np.log(40000), .02))[:, None]; rows = []
    for i, g in enumerate(got):
        if not len(g): continue
        e, n = C[i][0] + r * np.sin(az), C[i][1] + r * np.cos(az); m = np.maximum(np.abs(e), np.abs(n)) < hn - 20
        z = np.where(m, map_coordinates(dem["z"], [(hn - n) / sn, (e + hn) / sn], order=1, mode="nearest"), map_coordinates(dem["far_z"], [(half - n) / step, (e + half) / step], order=1, mode="nearest")); z = np.maximum(z, sea - r * r / (2 * 6371000 * 1.15))
        up = np.degrees(np.arctan2(z - C[i][2], r)); line = up.max(0); at_ = r[:, 0][up.argmax(0)]; line[(line < .25) | (at_ > most)] = np.nan          # (not the sea's horizon and what hardly stands over it, nor far ranges, blue with haze: from sky to those there is no edge in colour)
        b = (g[:, 0] / .5).astype(int) % len(az); u, s = np.unique(b, return_index=True); rows += [np.stack([g[s, 0], g[s, 1], line[u], at_[u]], 1)]
    q = np.concatenate(rows) if rows else np.zeros((0, 4)); q = q[np.isfinite(q[:, 2])]
    if len(q) < 50: return None, "no hills over the horizon in the photos"
    if len(q) > 5000: q = q[np.random.default_rng(1).permutation(len(q))[:5000]]
    b = np.radians(q[:, 0]); d = q[:, 1] - q[:, 2]; M = np.stack([np.sin(b), np.cos(b), np.degrees(1 / q[:, 3])], 1); bin_ = (q[:, 0] // 2).astype(int); w = 1 / np.bincount(bin_, minlength=180)[bin_]          # every two degrees of bearing count the same
    # (measured minus the elevation data's, less what the lean makes, and the scene's own height being a few metres off: near things give more than 0, hardly anything less)
    def score(L, tight): e = d[None] - L @ M.T; return (w * np.exp(-(e / tight) ** 2)).sum(1) - 1.5 * (w * (e < -2.5 * tight)).sum(1) - .02 * w.sum() * (L[:, 2] / 4) ** 2
    def search(at, spans, tight): L = np.stack(np.meshgrid(*[a + k for a, k in zip(at, spans)], indexing="ij"), -1).reshape(-1, 3); v = np.concatenate([score(L[k:k + 400], tight) for k in range(0, len(L), 400)]); return L, v
    g = np.arange(-reach, reach + .01, .25); L, v = search(np.zeros(3), (g, g, np.arange(-9, 9.1, 3)), .3); at = L[v.argmax()]; other = v[np.hypot(*(L - at)[:, :2].T) > .8].max() / max(v.max(), 1e-9)
    for s_, h_, t_ in ((.08, 1.0, .2), (.03, .4, .15)): k = np.arange(-4, 5); L, v = search(at, (k * s_, k * s_, k * h_), t_); at = L[v.argmax()]
    e = d - M @ at; on = np.abs(e) < .3; arc = len(np.unique(bin_[on])) * 2; all_ = len(np.unique(bin_)) * 2; low = (w * (e < -.4)).sum() / w.sum(); A = (M[on, :2] * w[on, None]).T @ M[on, :2]; weak = np.linalg.eigvalsh(A)[0] / max(w[on].sum(), 1e-9)
    line = f"hills: skyline over {all_} degrees, on the elevation data's over {arc}; leans {at[0]:.2f} east, {at[1]:.2f} north, the scene {at[2]:+.1f} m; {np.median(np.abs(e[on])):.2f} to either side; {low:.0%} under it; both directions held {weak:.2f} of .5; the next best {other:.0%} as good"
    return (at[:2] if arc >= 50 and low < .12 and weak > .06 and other < .8 else None), line


def sea_line(c, dem, about=(0.0, 0.0), wide=5.0, fine=False):
    """Pieces of the sea's horizon in the photos: bearing, elevation less the horizon's dip (degrees), strength, photo. Coarse:
    up to three candidates to a piece, `wide` degrees up and down of the plane `about` leans to; fine: the best one."""
    R, C = c["R"].astype(float), c["C"].astype(float); sea = float(dem["sea_dem"] if "sea_dem" in dem.files else dem["sea"]); half, step = float(dem["far_half"]), float(dem["far_step"])
    r = np.exp(np.arange(np.log(150), np.log(40000), .02))[:, None]; az = np.radians(np.arange(0, 360, 1.0) + .5); z = map_coordinates(dem["far_z"], [(half - r * np.cos(az)) / step, (r * np.sin(az) + half) / step], order=1, mode="nearest")
    top = np.where(z + r * r / (2 * 6371000 * 1.15) > sea + 1.5, np.degrees(np.arctan2(z - 8, r)), -90).max(0).reshape(-1, 2).max(1); open_ = [2 * i for i in range(180) if top[i] < -.5]; st = .01 if fine else .025; el = np.arange(-wide, wide, st)

    def one(j):
        out = []; im = None
        for b in open_ if abs(R[j][2][2]) < .5 else []:
            E, A = np.meshgrid(el, np.radians(np.arange(b, b + 2, .08)), indexing="ij"); E = np.radians(E + about[0] * np.sin(A) + about[1] * np.cos(A)); d = np.stack([np.cos(E) * np.sin(A), np.cos(E) * np.cos(A), np.sin(E)], -1) @ R[j].T; w = d[..., 2]
            if w.min() < .3: continue
            x, y = d[..., 0] / w, d[..., 1] / w; fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][j]; q = x * x + y * y; rad = 1 + k1 * q + k2 * q * q; u = fx * (x * rad + 2 * p1 * x * y + p2 * (q + 2 * x * x)) + ox; v = fy * (y * rad + p1 * (q + 2 * y * y) + 2 * p2 * x * y) + oy
            if im is None: im = cv2.imread(os.path.join(str(c["photos"]), str(c["names"][j]))).astype(np.float32)
            inside = (u > 20) & (v > 20) & (u < im.shape[1] - 20) & (v < im.shape[0] - 20); rows = inside.all(1)
            if rows.sum() < min(1.0, 1.2 * wide) / st: continue
            p = cv2.remap(im, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR) @ np.array([.7, .3, 0], np.float32); m = np.median(np.diff(cv2.GaussianBlur(p, (1, 0), sigmaX=.1, sigmaY=.03 / st), axis=0), 1) / st; m[~(rows[1:] & rows[:-1])] = 0
            flat = p.std(1); flat = np.maximum(flat[1:], flat[:-1]); m[flat > 14] = 0; dip = np.degrees(np.sqrt(2 * max(C[j][2] - sea, 0) * .87 / 6371000)); n_ = int(.2 / st)
            for _ in range(1 if fine else 3):
                k = int(m.argmax())
                if m[k] < 25: break
                out.append((b + 1, el[k] + .5 * st + dip, m[k], j)); m[max(0, k - n_):k + n_ + 1] = 0
        return out

    with ThreadPoolExecutor(8) as ex: return np.array([o for g in ex.map(one, range(len(R))) for o in g]).reshape(-1, 4)


def horizon(c, dem, reach=4.5):
    """How far the scene leans, from the sea's horizon: (lean in degrees, or None; how well each direction is held; a line on it)."""
    q = sea_line(c, dem, wide=reach + .5)
    if len(q) < 12: return None, 0, f"sea: {len(q)} pieces of horizon, too few"
    b = np.radians(q[:, 0]); M = np.stack([np.sin(b), np.cos(b)], 1); w = 1 / np.bincount((q[:, 0] // 2).astype(int), minlength=180)[(q[:, 0] // 2).astype(int)]; g = np.arange(-reach, reach + .01, .1); L = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    v = np.concatenate([(w * np.exp(-((q[:, 1] - L[k:k + 500] @ M.T) / .1) ** 2)).sum(1) for k in range(0, len(L), 500)]) - .15 * np.hypot(*L.T); at = L[v.argmax()]; other = v[np.hypot(*(L - at).T) > .6].max() / max(v.max(), 1e-9)
    q = sea_line(c, dem, about=at, wide=.6, fine=True)
    if len(q) < 12: return None, 0, f"sea: {len(q)} pieces of horizon about {at.round(1)}, too few"
    b = np.radians(q[:, 0]); M = np.stack([np.sin(b), np.cos(b)], 1); g = np.arange(-.6, .601, .02); G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2); on = np.abs(q[:, 1] - (G @ M.T)[np.array([(np.abs(q[:, 1] - k @ M.T) < .05).sum() - 1e-3 * np.hypot(*k) for k in G]).argmax()]) < .06
    for _ in range(6): d = np.linalg.lstsq(M[on], q[on, 1], rcond=None)[0]; e = q[:, 1] - M @ d; on = np.abs(e) < max(.03, 2.5 * np.median(np.abs(e[on])))
    arc = len(np.unique(q[on, 0])) * 2; held = np.linalg.eigvalsh(M[on].T @ M[on])[0] / on.sum(); lean = at + d; good = on.mean() > .5 and arc >= 16 and other < .85
    return (lean if good else None), held, f"sea: {len(q)} pieces of horizon over {arc} degrees; leans {lean[0]:.3f} east, {lean[1]:.3f} north; {np.median(np.abs(e[on])):.3f} to either side ({on.mean():.0%} of them); both directions held {held:.2f} of .5; the next best {other:.0%} as good"

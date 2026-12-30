"""Surroundings from the photos: the ground's fine grain, for a visitor standing close.

The land's pictures have 3 to 10 cm to a pixel near the site; two or three metres from the eye that's a blur. The drone's
lowest photos show the same ground at half a centimetre. Two flat pieces of it, one of bare gravel and one of low plants,
marked by eye in <dir>/grain.json ([{"photo", "at": [east, north]}, {...}]), are laid flat, evened out until only what's
finer than a hand's width is left, and closed into a tile. The app multiplies it over the land, close by, as strongly as
the ground varies there (surround_above.py).
A third piece, {"photo", "box": [left, top, right, bottom] in shares of the photo, "metres": its width}, square and full
of rock face seen straight on, does the same for steep faces, which the land's pictures are stretched over: what's finer
than half a metre is kept.

usage: tools/dap/.venv/bin/python tools/surround_grain.py <scene id> <dir> [--metres 4.4] [--find]      -> <dir>/grain.png: red the gravel, green the plants, blue the rock face (128: no change)
--find lists the places the photos saw closely and steeply, and draws the best of them on <dir>/grain_find.jpg.
"""
import argparse, json, os
import cv2
import numpy as np
import patchfill, scene_level
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("dir"); ap.add_argument("--metres", type=float, default=4.4); ap.add_argument("--pixels", type=int, default=1024); ap.add_argument("--cm", type=float, default=2.2, help="the blur whose rest is kept: sizes under about 5 times this"); ap.add_argument("--find", action="store_true"); a = ap.parse_args(); D = a.dir
c = np.load(os.path.join(D, "cameras.npz"), allow_pickle=True); R, C, F, W, H = c["R"], c["C"], float(c["F"]), int(c["W"]), int(c["H"]); s = np.load(os.path.join(D, "surface.npz")); r = s["r"].astype(float); nb = s["z"].shape[1]; step = float(s["step"])
g_ = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"../actual/{a.scene}_actual.npz")); inner = scene_level.level_ground(a.scene, g_["ground"].astype(float)).astype(np.float32); inner = np.where(np.isfinite(inner), inner, np.nanmedian(inner)); half = int(g_["half"]); f32 = lambda m: m.astype(np.float32)


def ground(e, n, m=s["ground"]):
    d = np.hypot(e, n); out = cv2.remap(f32(np.concatenate([m, m[:, :4]], 1)), f32((np.arctan2(e, n) % (2 * np.pi)) / (2 * np.pi) * nb), f32(np.log(np.maximum(d, r[0]) / r[0]) / step), cv2.INTER_LINEAR); return np.where(d < r[0] + 1, cv2.remap(inner, f32(e + half - .5), f32(n + half - .5), cv2.INTER_LINEAR), out)


def flat(j, e0, n0, size, pixels):
    """A square of ground, north up, out of one photo."""
    y, x = np.mgrid[0:pixels, 0:pixels]; e, n = e0 + ((x + .5) / pixels - .5) * size, n0 - ((y + .5) / pixels - .5) * size; p = (np.stack([e, n, ground(e, n)], -1) - C[j]) @ R[j].T; u, v = p[..., 0] / p[..., 2], p[..., 1] / p[..., 2]
    fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][j]; q = u * u + v * v; rad = 1 + k1 * q + k2 * q * q; im = cv2.imread(os.path.join(str(c["photos"]), str(c["names"][j])))
    return cv2.remap(im, f32(fx * (u * rad + 2 * p1 * u * v + p2 * (q + 2 * u * u)) + ox - .5), f32(fy * (v * rad + p1 * (q + 2 * v * v) + 2 * p2 * u * v) + oy - .5), cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)


if a.find:
    h = a.metres / 2; gy, gx = np.mgrid[-h:h + .01:h / 4, -h:h + .01:h / 4]; out = []
    for e0 in np.arange(-50, 51, 2.0):
        for n0 in np.arange(-50, 51, 2.0):
            e, n = gx + e0, gy + n0; Z = ground(e, n)
            if np.hypot(e0, n0) > r[0] + 3 and (ground(e, n, s["z"]) - Z).max() > .22: continue
            for j in range(len(C)):
                v = np.stack([e, n, Z], -1).reshape(-1, 3) - C[j]; d = np.linalg.norm(v, axis=1); up = -v[:, 2] / d; p = v @ R[j].T; u, w = F * p[:, 0] / p[:, 2] + W / 2, F * p[:, 1] / p[:, 2] + H / 2
                if up.min() > .33 and d.max() < 20 and p[:, 2].min() > .5 and min(u.min(), w.min(), W - u.max(), H - w.max()) > 10: out.append((d.mean() / (2 * F) * 1000 / up.mean() ** .5, e0, n0, j, up.mean()))
    out.sort(); best = []
    for o in out:
        if all(np.hypot(o[1] - q[1], o[2] - q[2]) > 4 for q in best) and len(best) < 12: best.append(o); print(f"{len(best)}: photo {o[3]} at {o[1]:.0f},{o[2]:.0f}: {o[0]:.1f} mm a pixel, sine {o[4]:.2f}")
    t = [flat(o[3], o[1], o[2], a.metres, 500) for o in best]; t += [np.zeros_like(t[0])] * (-len(t) % 4); cv2.imwrite(os.path.join(D, "grain_find.jpg"), np.concatenate([np.concatenate(t[k:k + 4], 1) for k in range(0, len(t), 4)])); raise SystemExit
N = a.pixels; tile = []
for q in json.load(open(os.path.join(D, "grain.json"))):
    rock, wide, fine = "box" in q, q.get("metres", a.metres), 35 if "box" in q else a.cm
    if rock: im = cv2.imread(os.path.join(str(c["photos"]), str(c["names"][q["photo"]]))); h, w = im.shape[:2]; x0, y0, x1, y1 = (int(v * k) for v, k in zip(q["box"], (w, h, w, h))); assert abs((x1 - x0) / (y1 - y0) - 1) < .06, f"the box isn't square: {x1 - x0} x {y1 - y0}"; im = cv2.resize(im[y0:y1, x0:x1], (N, N), interpolation=cv2.INTER_CUBIC)
    else: im = flat(q["photo"], *q["at"], a.metres, N); assert (im.max(-1) > 0).mean() > .999, "the photo doesn't cover the piece"
    v = np.log(((f32(im) / 255 + .055) / 1.055) ** 2.4 @ np.array([.07, .72, .21], np.float32) + .004); blur = lambda m, cm: cv2.GaussianBlur(m, (0, 0), cm / 100 / wide * N, borderType=cv2.BORDER_REFLECT)
    v = v - blur(v, fine); v = v / np.sqrt(blur(v * v, 60 if rock else 45)); v = np.clip(v, -2.6, 2.6)
    if not rock:                                                           # closed into a tile: toward its edges it goes over to its own middle, as strong as before
        k = np.clip(np.minimum(np.arange(N), N - 1 - np.arange(N)) / (N * .16), 0, 1).astype(np.float32); k = k * k * (3 - 2 * k)
        for axis in (0, 1): w = k[None] if axis else k[:, None]; v = (w * v + (1 - w) * np.roll(v, N // 2, axis)) / np.sqrt(w * w + (1 - w) ** 2)
        tile.append(v * 40 + 128); continue
    # large shapes would show double: turned so that its edges meet in the middle, and a cross there laid anew
    v = np.roll(v, (N // 2, N // 2), (0, 1)); x = np.abs(np.arange(N) - N // 2); m = np.minimum(*np.meshgrid(x, x)) < 40 + 14 * np.sin(np.arange(N) / 23)[:, None]; pic = np.repeat((v * 40 + 128)[..., None], 3, -1)
    done = patchfill.fill(np.where(m[..., None], 0, f32(pic)), ~m, reach=(.5, .5), levels=((8, 14), (4, 8), (2, 4), (1, 2)), wrap=True, quiet=True, crisp=(8.0, .5), even=.5, lead=0); tile.append(np.where(m, done[..., 0], pic[..., 0]))
tile = np.stack([tile[2] if len(tile) > 2 else np.full((N, N), 128.0), tile[1], tile[0]], -1); tile -= tile.mean((0, 1)) - 128; cv2.imwrite(os.path.join(D, "grain.png"), tile.round().clip(0, 255).astype(np.uint8)); print("spread", tile.std((0, 1)).round(1))

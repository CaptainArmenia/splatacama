"""sea_hue.py <land name> <land name to take it from> [--dry] [--pic before_after.jpg] [--most 1.4]
The far sea's colour in the painted ground (env2/app/<name>_land, _above and their small copies), brought to that of another version of the same place, normally the live one: broad colours only, by bearing and distance; the waves and the glitter stay.
Why: far water has no measurable points, so its colour is a mean over photos whose exposures were levelled on the land. With a second flight at another hour in it, the sea round Ña Maria came out a seventh too green and a tenth too blue: cyan under a sky that had stayed the same (29 Dec 2026).
Writes the pictures as new files (they are often links to another version's). Run it before the `ground` step copies them."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
from scipy import ndimage as ni
from shore_lib import Land
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("model"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--pic"); ap.add_argument("--most", type=float, default=1.4); a = ap.parse_args(); A = f"{visitor.WORK}/env2/app"
NB, ND = 180, 24; D0, D1 = np.log(300), np.log(60000)
lin = lambda t: np.where(t <= .04045, t / 12.92, ((t + .055) / 1.055) ** 2.4); srgb = lambda t: np.where(t <= .0031308, t * 12.92, 1.055 * np.maximum(t, 1e-9) ** (1 / 2.4) - .055); TAB = lin(np.arange(256) / 255.).astype(np.float32)


def where(L, H, W, x):          # of some columns of a picture: how far away each pixel lies and how much of it is water
    g = (np.asarray(x) + .5) / W * L.cols; b = np.floor(g).astype(int); f = g - b; v = (np.arange(H) + .5) / H; R, V, Q = L.R[L.inner:], L.row[L.inner:], L.wet[L.inner:].astype(float); r, w = np.empty((H, len(x))), np.empty((H, len(x)))
    for k, (i, t) in enumerate(zip(b, f)): i %= L.cols; j = (i + 1) % L.cols; q = V[:, i] * (1 - t) + V[:, j] * t; r[:, k] = np.interp(v, q, R[:, i] * (1 - t) + R[:, j] * t); w[:, k] = np.interp(v, q, Q[:, i] * (1 - t) + Q[:, j] * t)
    return r, w


def broad(name, f):          # mean colour of the water, by bearing and distance
    L = Land(A, name); im = cv2.imread(f"{A}/{name}_{f}.webp"); H, W = im.shape[:2]; S, C = np.zeros((NB, ND, 3)), np.zeros((NB, ND))
    for x0 in range(0, W, 512):
        x = np.arange(x0, min(x0 + 512, W), 2); r, w = where(L, H, W, x); m = (w > .99) & (r > 300); i = np.broadcast_to((x / W * NB).astype(int), m.shape)[m]; j = ((np.log(r[m]) - D0) / (D1 - D0) * ND).astype(int).clip(0, ND - 1); c = TAB[im[:, x][m]]
        for k in range(3): np.add.at(S[..., k], (i, j), c[:, k])
        np.add.at(C, (i, j), 1)
    return S, C


def main():
    for f in ("land", "above"):
        if not os.path.exists(f"{A}/{a.name}_{f}.webp"): continue
        (S, C), (S2, C2) = broad(a.name, f), broad(a.model, f)
        if min(C.sum(), C2.sum()) < 500: print(f"{f}: no water to speak of ({C.sum():.0f} and {C2.sum():.0f} pixels): nothing done"); continue
        G = lambda q: ni.gaussian_filter(q, (3, 1.2), mode=("wrap", "nearest")); both = (C > 20) & (C2 > 20); w = np.sqrt(np.minimum(C, C2)) * both; W_ = G(w) + 1e-9
        g = np.stack([G(np.where(both, np.log((S2[..., k] / np.maximum(C2, 1) + 1e-4) / (S[..., k] / np.maximum(C, 1) + 1e-4)), 0) * w) / W_ for k in range(3)], -1)
        i = ni.distance_transform_edt(W_ < 1e-3, return_distances=False, return_indices=True); g = np.exp(g[tuple(i)]).clip(1 / a.most, a.most); m = w > 0; now, then = (q[m].sum(0)[::-1] / c[m].sum() for q, c in ((S, C), (S2, C2)))
        print(f"{f}: sea {np.round(255 * srgb(now)).astype(int).tolist()} -> {np.round(255 * srgb(then)).astype(int).tolist()} (as in {a.model}); times {np.round(np.median(g[m], 0)[::-1], 2).tolist()}, from {np.round(g[m].min(0)[::-1], 2).tolist()} to {np.round(g[m].max(0)[::-1], 2).tolist()}")
        if a.dry: continue
        L = Land(A, a.name); p = f"{A}/{a.name}_{f}.webp"; im = cv2.imread(p); H, W = im.shape[:2]; old = im.copy() if a.pic and f == "land" else None
        for x0 in range(0, W, 512):
            x = np.arange(x0, min(x0 + 512, W)); r, w = where(L, H, W, x); u = np.clip(w * 1.5 - .25, 0, 1) * np.clip((r - 300) / 200, 0, 1); y0 = max(int(np.argmax((u > 0).any(1))), 0)
            if not (u > 0).any(): continue
            b = np.broadcast_to((x + .5) / W * NB - .5, r[y0:].shape); d = (np.log(np.maximum(r[y0:], 1)) - D0) / (D1 - D0) * ND - .5; q = np.stack([ni.map_coordinates(np.pad(g[..., k], ((2, 2), (0, 0)), mode="wrap"), [b + 2, d.clip(0, ND - 1)], order=1) for k in range(3)], -1)
            im[y0:, x] = (255 * srgb(TAB[im[y0:, x]] * (1 + (q - 1) * u[y0:, :, None]))).round().clip(0, 255).astype(np.uint8)
        for t in (p, p.replace(".webp", "_4k.webp")):
            if os.path.exists(t):
                small = t != p; o = cv2.resize(im, cv2.imread(t).shape[1::-1], interpolation=cv2.INTER_AREA) if small else im; cv2.imwrite(t[:-5] + ".new.webp", o, [cv2.IMWRITE_WEBP_QUALITY, (88 if small else 90) if f == "land" else 84]); os.replace(t[:-5] + ".new.webp", t); print(f"  {os.path.basename(t)}: {os.path.getsize(t) / 1e6:.2f} MB")
        if old is not None: k = slice(H // 2, H); cv2.imwrite(a.pic, cv2.resize(np.concatenate([old[k][::-1], np.zeros((12, W, 3), np.uint8), im[k][::-1]]), (W // 3, (H + 12) // 3), interpolation=cv2.INTER_AREA), [1, 90])


main()

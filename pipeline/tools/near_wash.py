"""near_wash.py <scene> <points.npz | model.splat> ... [--least 3] [--times 2] [--up 3.2] [--dry] [--pic out.jpg]
Takes measured points, or splats, out of the files where the photos show water. On a beach the waves run up the wet gravel; a few photos in a row see the same wash and agree on it, up to a metre and a half too high, and what was trained from that
hung over the sea as a ragged grey fringe (Pirca Las Locitas, December 2026: the beach falls evenly to 2.3 m under the pirca, and from there on the points rose again by a metre). A point no more than --up metres over the sea goes if in
at least --least photos its place shows water, with nothing measured in front of it, and in --times as many as measured the ground right there (1.2% of the distance, or 12 cm). Dry pebbles hide what is behind them, so no photo ever shows
water at their place. Which pixels are water says shore_mask.py (shore_rocks.py's step `mask`). Before the gaps are closed: near_fill.py then draws the real slope into the hole. A .splat file is for scenes trained before this was known: what hangs in the wash goes, the painted ground and sea behind it stay. Two to ten seconds a file, by the processor."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from shore_lib import Shore
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("files", nargs="+"); ap.add_argument("--least", type=int, default=3); ap.add_argument("--times", type=float, default=2); ap.add_argument("--up", type=float, default=3.2); ap.add_argument("--dry", action="store_true"); ap.add_argument("--pic"); a = ap.parse_args(); t0 = time.time()
E = Shore(a.scene); ids = [i for i in E.have if os.path.exists(f"{E.D}/shore_mask/{E.names[i]}.png")]
if not ids: sys.exit(f"{a.scene}: no photo has a mask of its water (env2/{a.scene}/shore_mask): shore_rocks.py {a.scene} --from mask --to mask, first")
Z = E.depths(ids); K = np.ones((5, 5), np.uint8); M = dict(zip(ids, ThreadPoolExecutor(6).map(lambda i: (lambda m: (cv2.erode((m == 2).astype(np.uint8), K) > 0, m == 0))(E.mask(i)), ids)))


def votes(p):          # in how many photos each place shows water, in how many the ground that was measured there
    def one(i):
        x = (p - E.C[i]) @ E.R[i].T; z = x[:, 2]; g = np.maximum(z, 1e-3); u, v = x[:, 0] / g * E.F + E.W / 2, x[:, 1] / g * E.F + E.H / 2; q = np.flatnonzero((z > 1) & (u >= 3) & (v >= 3) & (u < E.W - 3) & (v < E.H - 3)); c = v[q].astype(int), u[q].astype(int); w, land = M[i]; d = Z[i][c]; o = np.zeros((2, len(p)), np.int16)
        o[0, q] = w[c]; o[1, q] = land[c] & (d > 0) & (np.abs(d - z[q]) < np.maximum(.012 * z[q], .12)); return o
    s = np.zeros((2, len(p)), np.int32)
    with ThreadPoolExecutor(6) as ex:
        for o in ex.map(one, ids): s += o
    return s


L = []
for f in a.files:
    model = f.endswith(".splat")
    if model: import visitor; d = visitor.load(a.scene, f); p = d["enu"].astype(np.float64); colour = d["rgb"]
    else: d = np.load(f); d = {k: d[k] for k in d.files}; p = d["p"].astype(np.float64); colour = d.get("k")
    up = E.over(p); k = np.flatnonzero((up < a.up) & (up > -1.5)); out = np.zeros(len(p), bool)
    if len(k): w, g = votes(p[k]); out[k] = (w >= a.least) & (w > a.times * g)
    r = np.hypot(p[out, 0], p[out, 1]); print(f"{f}: {out.sum():,} of {len(k):,} low {'splats' if model else 'points'} by the sea lie where the photos show water" + (f", {np.percentile(r, [5, 50, 95]).round()} m from the middle, {np.percentile(up[out], [5, 50, 95]).round(1)} m over the sea" if out.any() else "") + f": {'only looked' if a.dry else 'out'}; {time.time() - t0:.0f} s"); L.append((p[k], out[k], colour[k] if colour is not None else None))
    if not out.any() or a.dry: continue
    if model: np.fromfile(f, np.uint8).reshape(-1, 32)[~out].tofile(f + ".tmp"); os.replace(f + ".tmp", f)
    else: np.savez(f + ".tmp.npz", **{q: v[~out] if v.ndim and len(v) == len(p) else v for q, v in d.items()}); os.replace(f + ".tmp.npz", f)
if a.pic and len(L[0][0]):          # from above: the first file's low points in their colours, what goes in red
    p, o, c = L[0]; far = np.hypot(p[:, 0], p[:, 1]) < (np.percentile(np.hypot(p[o, 0], p[o, 1]), 98) + 6 if o.any() else 40); far = far if far.any() else np.ones(len(p), bool); p, o, c = p[far], o[far], c[far] if c is not None else np.full((far.sum(), 3), 128); lo, hi = p[:, :2].min(0), p[:, :2].max(0); px = max((hi - lo).max() / 1100, .02); im = np.zeros((int((hi - lo)[1] / px) + 3, int((hi - lo)[0] / px) + 3, 3), np.uint8); y, x = ((hi[1] - p[:, 1]) / px).astype(int), ((p[:, 0] - lo[0]) / px).astype(int); im[y, x] = np.clip(c[:, ::-1], 0, 255).astype(np.uint8); j = im.copy(); j[y[o], x[o]] = (0, 0, 255); cv2.imwrite(a.pic, cv2.dilate(np.hstack([im, j]), np.ones((2, 2), np.uint8)), [1, 88])

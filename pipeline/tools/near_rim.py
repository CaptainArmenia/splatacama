"""near_rim.py <scene> <land version> <new.splat> <out.splat> --radius 31 [--mid e,n] [--deep 10] [--ring 5] [--most .6]
Before near_graft.py: eases the new ground's colour into that of the painted land (the app's *_land.bin and *_land.webp) towards the rim, so that the photos' evened-out light (near_tone.py) doesn't end in a line there. In the outermost --ring metres both
show the same ground: how much brighter, redder, bluer the painted one is there, direction by direction, is laid on the new one, fully at the rim and fading to nothing --deep metres inside it."""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
from scipy.ndimage import gaussian_filter1d
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "land", "new", "out")]; ap.add_argument("--radius", type=float, default=31); ap.add_argument("--mid", default="0,0"); ap.add_argument("--deep", type=float, default=10); ap.add_argument("--ring", type=float, default=5); ap.add_argument("--most", type=float, default=.6); a = ap.parse_args()
dec = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4); enc = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - .055); mid = [float(v) for v in a.mid.split(",")]; K = 72; n_ = 36
N = visitor.load(a.scene, a.new); S = []
app = f"{visitor.WORK}/env2/app"; j = json.load(open(f"{app}/{visitor.site(a.scene)}_land_{a.land}.json")); rows, cols, inner = j["rows"] + 1 + j["inner"], j["columns"], j["inner"]; raw = open(f"{app}/{j['mesh']}", "rb").read(); nv = rows * cols; v = np.frombuffer(raw, "<u2", nv * 2).reshape(rows, cols, 2).astype(float); R_ = j["near"] * np.exp(v[..., 0] / 65535 * math.log(j["far"] / j["near"])); Z_ = (v[..., 1] / 65535 - .5) * j["rise"] * R_; row = np.arange(rows)[:, None] * np.ones(cols)
at = np.where(row > inner, np.frombuffer(raw, "<u2", nv, nv * 7 + j["photos"] * 6).reshape(rows, cols) / 65535, (row - inner) / j["rows"]) if j.get("evenRows") else (row - inner) / j["rows"]; im = cv2.imread(f"{app}/{j['texture']}")[..., ::-1]; h, w_ = im.shape[:2]; th = (np.arange(cols)[None] / cols) * 2 * np.pi * np.ones((rows, 1)); m = (row > inner) & (R_ > a.radius - a.ring - 1) & (R_ < a.radius + 1); pts = np.stack([R_ * np.sin(th), R_ * np.cos(th), Z_], -1)[m]; small = cv2.GaussianBlur(im, (0, 0), 1.2); iv, iu = np.clip((at[m] * h).astype(int), 0, h - 1), np.clip((np.arange(cols)[None] * np.ones((rows, 1)))[m] / cols * w_, 0, w_ - 1).astype(int)
L = {"enu": pts, "sig": np.full((len(pts), 3), .1), "opacity": np.ones(len(pts)), "rgb": small[iv, iu]}
def like(rgb):          # is the picture this way up: does its brightness go with the new ground's?
    from scipy.spatial import cKDTree
    q = N["opacity"] > .5; d, k = cKDTree(N["enu"][q][:, :2]).query(pts[:, :2], distance_upper_bound=.15); o = np.isfinite(d); return np.corrcoef(rgb[o].astype(float).mean(1), np.asarray(N["rgb"])[q][k[o]].astype(float).mean(1))[0, 1]
up, down = like(small[iv, iu]), like(small[h - 1 - iv, iu]); print(f"the painted land goes with the new ground: {up:.2f} (upside down {down:.2f})")
if down > up: L["rgb"] = small[h - 1 - iv, iu]
for g in (L, N):
    x = g["enu"][:, :2] - mid; r = np.hypot(*x.T); th = np.arctan2(x[:, 1], x[:, 0]) % (2 * np.pi); s = np.sort(g["sig"], 1); m = (r > a.radius - a.ring) & (r < a.radius + .5) & (g["opacity"] > .3) & (s[:, 2] < .5); k = (th[m] / (2 * np.pi) * K).astype(int) % K; w = g["opacity"][m] * np.minimum(s[m, 1] * s[m, 2], .02); c = dec(np.asarray(g["rgb"])[m] / 255.)
    # the same small fields for both, so that a bush only one of them has doesn't count: mean of the fields' own means
    f = k * 10000 + ((r[m] - a.radius + a.ring) / .5).astype(int) * 100 + (th[m] * a.radius / .5).astype(int) % 100; S.append((f, w, c))
F = np.unique(np.concatenate([S[0][0], S[1][0]])); M = []
for f, w, c in S: i = np.searchsorted(F, f); W = np.bincount(i, w, len(F)); M.append((W, np.stack([np.bincount(i, w * c[:, j], len(F)) for j in range(3)], 1) / np.maximum(W, 1e-12)[:, None]))
ok = (M[0][0] > .002) & (M[1][0] > .002); d = np.log2(np.maximum(M[0][1], .003) / np.maximum(M[1][1], .003))[ok]; k = F[ok] // 10000; g = np.full((K, 3), np.nan)
for q in range(K):
    if (k == q).sum() >= 6: g[q] = np.median(d[k == q], 0)
have = np.isfinite(g[:, 0]); g0 = np.where(have[:, None], g, 0); w = gaussian_filter1d(have.astype(float), 2, mode="wrap"); g = np.clip(gaussian_filter1d(g0, 2, axis=0, mode="wrap") / np.maximum(w, 1e-3)[:, None], -a.most, a.most) * (w > .02)[:, None]
x = N["enu"][:, :2] - mid; r = np.hypot(*x.T); th = np.arctan2(x[:, 1], x[:, 0]) % (2 * np.pi) / (2 * np.pi) * K - .5; i = np.floor(th).astype(int); u = (th - i)[:, None]; t = np.clip((r - a.radius + a.deep) / a.deep, 0, 1); t = (t * t * (3 - 2 * t))[:, None]; e = (g[i % K] * (1 - u) + g[(i + 1) % K] * u) * t; b = N["b"].copy(); b[:, 24:27] = (enc(dec(np.asarray(N["rgb"]) / 255.) * 2 ** e).clip(0, 1) * 255).round().astype(np.uint8); b.tofile(a.out)
print(f"{ok.sum():,} fields of half a metre compared in {have.sum()} of {K} directions; the painted ground at the rim is brighter by {np.percentile(g.mean(1), [5, 50, 95]).round(2)} stops (5, 50, 95% of the directions), redder by {np.median(g[:, 0] - g[:, 1]):.2f}, bluer by {np.median(g[:, 2] - g[:, 1]):.2f} -> {a.out}")

"""Surroundings from the photos: the satellite picture of the land around a scene, in the photos' own colours.

For the broad colours of what no photo shows (backs of ridges, the shore below a cliff). The picture (Sentinel-2, 10 m
bands brought to 2.5 m by a super-resolution model, region/src/s2_sr_*.tif) is lined up with the painted surface where
the photos see it from steep enough, by the shift that matches best, and its colours are carried over to theirs by the
nearest-in-colour places seen in both.

usage: uvp (with rasterio, opencv-python-headless) tools/surround_sat.py <scene id> <dir> [--picture region/src/...tif] [--paint paint_raw.npz]
Writes <dir>/sat.npz: rgb (n x n, north up, `half` metres each way), shift, half
"""
import argparse, json, os
import cv2
import numpy as np
import rasterio
from rasterio.warp import transform
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("dir"); ap.add_argument("--picture", default="region/src/s2_sr_19JBH_20260321_rgbn.tif"); ap.add_argument("--paint", default="paint_raw.npz"); ap.add_argument("--half", type=float, default=4000.0); ap.add_argument("--check", default="checks/env2")
a = ap.parse_args(); W = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); cfg = json.load(open(os.path.join(W, "scenes.json")))[a.scene]; lat, lng = cfg["lat"], cfg["lng"]
step = 2.5; n = int(2 * a.half / step); yy, xx = np.mgrid[0:n, 0:n]; e = (xx + .5) * step - a.half; no = a.half - (yy + .5) * step
la = lat + no / 110850.0; lo = lng + e / (111320.0 * np.cos(np.radians(lat)))                                             # (metres to degrees at this latitude: under 0.2% off)
with rasterio.open(os.path.join(W, a.picture)) as f:
    k = slice(None, None, 50); X, Y = transform("EPSG:4326", f.crs, lo[k, k].ravel(), la[k, k].ravel()); inv = ~f.transform; cx, cy = inv * (np.array(X), np.array(Y)); m = lo[k, k].shape
    up = lambda q: cv2.resize(q.reshape(m).astype(np.float32), (n, n), interpolation=cv2.INTER_LINEAR)
    A = np.stack([e[k, k].ravel(), no[k, k].ravel(), np.ones(m[0] * m[1])], 1); px, *_ = np.linalg.lstsq(A, cx, rcond=None); py, *_ = np.linalg.lstsq(A, cy, rcond=None); c = (A @ px, A @ py); print("the picture's grid is straight within", round(float(np.abs(c[0] - cx).max()), 3), "pixels; bands", f.count, f.dtypes[0], f.descriptions)
    u, v = px[0] * e + px[1] * no + px[2], py[0] * e + py[1] * no + py[2]; x0, y0 = int(max(u.min() - 4, 0)), int(max(v.min() - 4, 0)); w = rasterio.windows.Window(x0, y0, int(u.max() - x0 + 8), int(v.max() - y0 + 8)); raw = f.read(window=w).astype(np.float32)
sat = cv2.remap(raw[:3].transpose(1, 2, 0), (u - x0 - .5).astype(np.float32), (v - y0 - .5).astype(np.float32), cv2.INTER_LINEAR); print("values", np.percentile(sat.reshape(-1, 3), [1, 50, 99], axis=0).round(0).tolist())
# the painted surface from above, at the same scale
s = np.load(os.path.join(a.dir, "surface.npz")); r = s["r"].astype(float); nr, nb = s["z"].shape; ring = np.load(os.path.join(a.dir, "layout.npz"))["ring"]; q = np.load(os.path.join(a.dir, a.paint)); rgb = q["rgb"].astype(np.float32); TH, TW = rgb.shape[:2]
cam = np.load(os.path.join(a.dir, "cameras.npz"), allow_pickle=True); C = np.concatenate([cam["C"], np.full((256 - len(cam["C"]), 3), np.nan)]); lab = q["label"].astype(int)
i_ = np.interp((np.arange(TH) + .5) / TH * 1024, np.arange(1025), np.arange(1025)); at = cv2.resize(ring.astype(np.float32), (TW, 1025), interpolation=cv2.INTER_LINEAR); at = cv2.remap(at, np.broadcast_to(np.arange(TW, dtype=np.float32), (TH, TW)), np.broadcast_to(i_[:, None].astype(np.float32), (TH, TW)), cv2.INTER_LINEAR)
R = np.exp(np.interp(at, np.arange(nr), np.log(r))); B = (np.arange(TW) + .5) / TW * 2 * np.pi; E, N_ = R * np.sin(B), R * np.cos(B); zz = cv2.remap(np.concatenate([s["z"], s["z"][:, :2]], 1).astype(np.float32), np.broadcast_to(((np.arange(TW) + .5) / TW * nb).astype(np.float32), (TH, TW)), at, cv2.INTER_LINEAR)
d = np.sqrt((E - C[lab, 0]) ** 2 + (N_ - C[lab, 1]) ** 2 + (zz - C[lab, 2]) ** 2); steep = (C[lab, 2] - zz) / d
ok = (lab < 255) & (R < 420) & (steep > .035); area = R * np.gradient(R, axis=0) * 2 * np.pi / TW                         # square metres a texel covers
def grid(half, st):
    g = int(2 * half / st); j, i = ((E + half) / st).astype(int), ((half - N_) / st).astype(int); t = ok & (j >= 0) & (j < g) & (i >= 0) & (i < g); f = (i * g + j)[t]; w = area[t]; sw = np.bincount(f, w, g * g)
    return np.stack([np.bincount(f, w * rgb[..., k][t], g * g) for k in range(3)], -1).reshape(g, g, 3) / np.maximum(sw, 1e-9)[:, None].reshape(g, g, 1), sw.reshape(g, g) / st ** 2
half = 400.0; P, cover = grid(half, step); good = cover > .5; g = P.shape[0]; o = (n - g) // 2; lum = lambda m: m @ np.array([.3, .59, .11]); hp = lambda m, k: m - cv2.GaussianBlur(m * k, (0, 0), 8) / np.maximum(cv2.GaussianBlur(k, (0, 0), 8), 1e-3)
gk = good.astype(np.float64); a1 = hp(lum(P), gk) * gk; best = []
S = lum(sat)
for dy in np.arange(-8, 8.01, .5):
    for dx in np.arange(-8, 8.01, .5):
        t = cv2.warpAffine(S[o - 12:o + g + 12, o - 12:o + g + 12], np.float32([[1, 0, dx], [0, 1, dy]]), (g + 24, g + 24), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)[12:-12, 12:-12].astype(np.float64); b = hp(t, gk) * gk
        best.append(((a1 * b).sum() / np.sqrt((a1 ** 2).sum() * (b ** 2).sum()), dx * step, dy * step))
best.sort(reverse=True); print("shift (metres the satellite's features lie east, south of the photos') and correlation:", [(round(c_, 3), x_, y_) for c_, x_, y_ in best[:4]], "unshifted", round(next(c_ for c_, x_, y_ in best if x_ == y_ == 0), 3))
dx, dy = best[0][1] / step, best[0][2] / step; sat = cv2.warpAffine(sat, np.float32([[1, 0, dx], [0, 1, dy]]), (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
# its colours into the photos', land and water each by themselves (one fit for both turned the land round Las Locitas orange: the
# photos' sea is blue where the satellite's is black). The plainest one: the middle colours laid on each other, and lighter and
# darker as the satellite has it, to one power for all three. A small piece of ground says little about how colours go together
sm = cv2.GaussianBlur(sat, (0, 0), .8); out = np.zeros((n, n, 3)); sea_ = np.concatenate([s["sea_mask"], s["sea_mask"][:, :2]], 1).astype(np.float32); sea_ = cv2.remap(sea_, np.broadcast_to(((np.arange(TW) + .5) / TW * nb).astype(np.float32), (TH, TW)), at, cv2.INTER_LINEAR) > .5
wet = np.zeros((n, n), bool); p_ = os.path.join(a.dir, "shore.npz")
if os.path.exists(p_): q_ = np.load(p_); k = int(round((float(q_["half"]) - a.half) / step)); assert abs(float(q_["step"]) - step) < 1e-6; wet = q_["water"][k:k + n, k:k + n] > .5
painted = ok; weigh = np.array([.3, .59, .11])
for name, water in (("land", False), ("water", True)):
    ok = painted & (sea_ == water); P_, cover_ = grid(half, step); g_ = (cover_ > .5) & (wet[o:o + g, o:o + g] == water)
    if g_.sum() < 60:
        if water: out[wet] = sm[wet] * (dst.mean() / sm[~wet].mean()); continue
        g_ = good; P_ = P
    src, dst = np.maximum(sm[o:o + g, o:o + g][g_], 20), P_[g_]; m0, m1 = np.median(src, 0), np.median(dst, 0); w = np.abs(dst - m1).max(1) < 90; src, dst = src[w], dst[w]; ls, ld = np.log(src @ weigh), np.log(np.maximum(dst @ weigh, 8)); r_ = np.corrcoef(ls, ld)[0, 1]
    power = float(np.clip(np.std(ld) / max(np.std(ls), 1e-6) * np.clip(r_, .45, 1) * 1.3, .35, 1.25)); tone = lambda q: m1 * np.clip(np.maximum(q, 20) / m0, .2, 4) ** power; fit = tone(src)
    print(f"{name}: {len(src)} places, brightness correlation {r_:.2f}; error {np.abs(fit - dst).mean(0).round(1)} of a spread {dst.std(0).round(1)}; the photos' middle colour {m1.round()}, contrast to the power {power:.2f}"); there = wet == water if water else np.ones((n, n), bool); out[there] = tone(sm[there])
    if water: foam_ = np.clip((np.maximum(sm, 20) @ weigh / (m0 @ weigh)) ** power - 1.25, 0, 1)[there][:, None]; out[there] = out[there] * (1 - foam_) + np.array([214, 220, 224]) * foam_          # foam is white
np.savez(os.path.join(a.dir, "sat.npz"), rgb=out.clip(0, 255).astype(np.uint8), half=a.half, shift=np.array(best[0][1:]))
v = np.concatenate([np.where(good[..., None], P, 0), out[o:o + g, o:o + g], sat[o:o + g, o:o + g] / np.percentile(sat, 99.5) * 255], 1).clip(0, 255).astype(np.uint8); cv2.imwrite(os.path.join(a.check, "sat_fit.jpg"), cv2.resize(v[..., ::-1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 92])

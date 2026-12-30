"""Surroundings from the photos: the sky of that day, for the whole dome, and with it whatever lies far off.

- What's beyond 3 km (a far shore, hills in the haze, the sea's horizon) is in the dome as photographed, each photo moved by what
  its own place makes (half a degree at most). The far land and sea of the surface then take their colours from the dome (paint.npz), so
  ridge and sky are one photo's, and no edge shows that the haze had hidden.
- As far up as the photos see it (about 21 degrees where they look level, 13 where they look down): one photo to a
  patch, joined where their clouds agree (belief propagation), the joins evened out in the gradients (Poisson).
- Where no photo looks: another stretch of the same sky, moved along the horizon, joined where the two agree.
- The photos are brought to one tone first (each was exposed for what it looked at): the gains that make them agree where they overlap.
- Behind the land and a little below the horizon: the clear sky's own fading toward the horizon, as measured all round, the
  clouds left out; what's seen goes over into it, so nothing ends in an edge along a hill. (The lowest sky seen, carried down
  column by column, made streaks wherever hills stand over the horizon.)
- --also: other sites' domes of the same day (one or more, by commas), for what this one's photos don't show (Aguada Panucillo lies in a valley; the
  photos of Majada Tia Elsa, 900 m off and half an hour earlier, show the whole sky).
- Overhead: large pieces of the seen clouds, shifted over the flat layer the clouds lie on (so their size and lean stay
  right in perspective) and joined where they agree, with the blue between them deeper toward the zenith.

usage: tools/dap/.venv/bin/python tools/surround_sky.py <dir> [--zenith 96,138,200] [--also <another site's dir>]
Writes <dir>/sky.npz (rgb: 1024 rows from 90 degrees down to -2, 4096 bearings clockwise from north) and <dir>/sky.jpg; in
<dir>/paint.npz the far part of rgb (as it was: rgb0; how much of it is the dome's: dome); <dir>/sky_low.npz: the lower 21 degrees and what of them is seen (for --also)
"""
import argparse, os, time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import scipy.fft
import torch
from scipy.ndimage import distance_transform_edt

ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--zenith", help="the colour straight overhead; without it 96,138,200 on a blue day, on a grey one the clouds' own, a little darker")
ap.add_argument("--lean", type=float, default=-17.0, help="degrees: photos looking further down are used only where the others show no sky"); ap.add_argument("--check", default="checks/env2"); ap.add_argument("--far", type=float, default=3000.0, help="metres: what lies beyond is part of the dome"); ap.add_argument("--also", help="the folders of other sites, photographed the same day, whose sky fills what these photos don't show")
a = ap.parse_args(); t0 = time.time(); dev = torch.device("mps")
c = np.load(os.path.join(a.dir, "cameras.npz"), allow_pickle=True); R = c["R"].astype(np.float32); W, H, F = int(c["W"]), int(c["H"]), float(c["F"])
O = np.load(os.path.join(a.dir, "open.npz"))["open"]; pitch = np.degrees(np.arcsin(R[:, 2, 2])); share = (O == 1).mean((1, 2)); use = [i for i in range(len(R)) if pitch[i] > a.lean and share[i] > .1]
# where fewer than three of those show the sky over the horizon, photos that look further down do too
b_, e_ = np.radians(np.arange(1., 360, 2)), np.radians(np.array([1.2, 1.8, 2.4, 3., 3.6])); d_ = np.stack([np.cos(e_)[:, None] * np.sin(b_), np.cos(e_)[:, None] * np.cos(b_), np.repeat(np.sin(e_)[:, None], len(b_), 1)], -1); oh, ow = O.shape[1:]


def shows(i):
    q = d_ @ R[i].T; zc = np.maximum(q[..., 2], 1e-3); u, v = (F * q[..., 0] / zc / W + .5) * ow, (F * q[..., 1] / zc / H + .5) * oh; ok = (q[..., 2] > .2) & (u > 8) & (v > 4) & (u < ow - 8) & (v < oh - 8)
    return (ok & (O[i][np.clip(v, 0, oh - 1).astype(int), np.clip(u, 0, ow - 1).astype(int)] == 1)).mean(0) > .55


seen_by = {i: shows(i) for i in range(len(R)) if share[i] > .03}; count = sum((seen_by[i].astype(int) for i in use if i in seen_by), np.zeros(len(b_), int)); first = len(use)
for i in sorted((i for i in seen_by if i not in use and pitch[i] > a.lean - 10), key=lambda i: -share[i]):
    if (seen_by[i] & (count < 3)).sum() >= 3: use.append(i); count += seen_by[i]
use.sort(); J = len(use); print(f"{first} photos look level enough, {J - first} more for the bearings those miss; no sky over the horizon at {(count < 1).sum() * 2} degrees")
PW, PH, D, EL0, Q = 4096, 256, 360 / 4096, -1.5, 8                       # the seen part: rows up from EL0, D degrees each
az = np.radians((np.arange(PW) + .5) * D); el = np.radians(EL0 + (np.arange(PH) + .5) * D)
ray = np.stack([np.cos(el)[:, None] * np.sin(az)[None], np.cos(el)[:, None] * np.cos(az)[None], np.broadcast_to(np.sin(el)[:, None], (PH, PW))], -1).astype(np.float32)
q_ = np.load(os.path.join(a.dir, "surface.npz")); r_, z_, step_ = q_["r"].astype(np.float32), q_["z"].astype(np.float32), float(q_["step"]); C_ = c["C"].astype(np.float32); near_ = np.load(os.path.join(a.dir, "model_depth.npz"))["depth"]


def skyline(eye, reach, bearings=1024):
    """How far up the land nearer than `reach` metres stands, seen from there, in degrees, by bearing."""
    b = np.radians((np.arange(bearings) + .5) * 360 / bearings).astype(np.float32); d = np.geomspace(3, reach, 700).astype(np.float32)[:, None]; e, n = eye[0] + d * np.sin(b), eye[1] + d * np.cos(b); m = np.hypot(e, n)
    h = cv2.remap(np.concatenate([z_, z_[:, :2]], 1), ((np.arctan2(e, n) % (2 * np.pi)) / (2 * np.pi) * z_.shape[1]).astype(np.float32), (np.log(np.maximum(m, r_[0]) / r_[0]) / step_).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.degrees(np.arctan2(np.where(m > r_[0], h - eye[2], -1e3), d)).max(0)


# how far off what a direction shows is, from a little over the site: the far land, or the sky (as good as endless)
EYE = np.array([0, 0, 8.0], np.float32); far_r = r_[r_ > a.far]; far_z = cv2.remap(np.concatenate([z_, z_[:, :2]], 1), np.broadcast_to(((np.arange(PW) + .5) / PW * z_.shape[1]).astype(np.float32), (len(far_r), PW)).copy(), np.broadcast_to(np.flatnonzero(r_ > a.far).astype(np.float32)[:, None], (len(far_r), PW)).copy(), cv2.INTER_LINEAR)
rise_ = np.maximum.accumulate(np.degrees(np.arctan2(far_z - EYE[2], far_r[:, None])), 0)


def reach(e):
    """Metres to what is seen at these elevations (degrees), rows x the PW bearings."""
    out = np.full((len(e), PW), 1e7, np.float32)
    for k, x in enumerate(e): hit = rise_ >= x; out[k] = np.where(hit.any(0), far_r[hit.argmax(0)], 1e7) / np.cos(np.radians(x))
    return out


away = reach(np.degrees(el))
# how far up what lies beyond stands: over that there's only sky
m_ = r_ > a.far; b_ = np.degrees(np.arctan2(z_[m_] - 8.0, r_[m_][:, None])).max(0); b_ = cv2.dilate(np.concatenate([b_] * 3)[None], np.ones((1, 9)))[0, len(b_):2 * len(b_)]; far_up = np.interp((np.arange(PW) + .5) / PW * len(b_) - .5, np.arange(len(b_)), b_)
thrice = lambda m: np.concatenate([m] * 3, 1); wrapped = lambda m: np.concatenate([m[:, -2:], m, m[:, :2]], 1)


LEAST = """
#include <metal_stdlib>
using namespace metal;
// what it costs at least to show picture a in patch p, whichever picture b the patch next to it shows: b's own cost G, and how differently a and b show the two patches
kernel void least(device float* out [[buffer(0)]], device const float* G [[buffer(1)]], device const float4* C [[buffer(2)]], device const int* next [[buffer(3)]], device const float* par [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  int n = int(par[0]), a = i % n, p = i / n, q = next[p]; float seam = par[1], most = par[2], best = INFINITY; float3 A = C[p * n + a].xyz, B = C[q * n + a].xyz;
  for (int b = 0; b < n; b++) { float3 d = fabs(A - C[p * n + b].xyz) + fabs(B - C[q * n + b].xyz); best = min(best, G[p * n + b] + (b == a ? 0.0f : min((d.x + d.y + d.z) / 18.0f, most) + seam)); }
  out[i] = best;
}
"""
sh = torch.mps.compile_shader(LEAST)


def join(I, M, E, Q, wrap=True, rounds=120, seam=.6, most=8.):
    """One of the pictures I (n x rows x columns x 3, seen where M, at a price E for each patch) to a patch of Q x Q, joined
    where they agree. Returns each pixel's label (-1: none). (What a join costs is worked out as it's needed: a table of it, all
    pictures against all in every patch, took 34 GB for the clouds overhead.)"""
    n, rows, cols = M.shape; h, w = rows // Q, cols // Q; cell = lambda m: m.reshape(h, Q, w, Q, -1).mean((1, 3), dtype=np.float32)
    m = np.stack([cell(q)[..., 0] for q in M]); col = np.stack([cell(I[j] * M[j][..., None]) for j in range(n)]) / np.maximum(m, 1e-6)[..., None]; far = torch.tensor(200., device=dev)
    C = torch.tensor(np.concatenate([col, np.zeros_like(col[..., :1])], -1).transpose(1, 2, 0, 3).copy(), device=dev); has = torch.tensor((m > .98).transpose(1, 2, 0).copy(), device=dev); cost = torch.where(has, torch.tensor(np.asarray(E, np.float32).transpose(1, 2, 0).copy(), device=dev), far); none = ~has.any(2); cost = torch.where(none[..., None], torch.zeros_like(cost), cost)          # (rows x columns x pictures)
    at = np.arange(h * w).reshape(h, w); right, down = (torch.tensor(np.roll(at, -1, k).ravel().copy(), dtype=torch.int32, device=dev) for k in (1, 0)); par = torch.tensor([n, seam, most], dtype=torch.float32, device=dev)

    def least(G, next_): out = torch.empty(h * w * n, device=dev); sh.least(out, G.contiguous(), C, next_, par, threads=h * w * n); return out.reshape(h, w, n)

    msg = {k: torch.zeros_like(cost) for k in "lrud"}
    for it in range(rounds):
        tot = cost + sum(msg.values()); new = {}
        new["l"] = torch.roll(least(tot - msg["r"], right), 1, 1); new["r"] = least(torch.roll(tot - msg["l"], -1, 1), right)
        new["u"] = torch.roll(least(tot - msg["d"], down), 1, 0); new["d"] = least(torch.roll(tot - msg["u"], -1, 0), down); new["u"][0] = 0; new["d"][-1] = 0
        if not wrap: new["l"][:, 0] = 0; new["r"][:, -1] = 0
        msg = {k: .5 * msg[k] + .5 * (new[k] - new[k].amin(2, keepdim=True)) for k in msg}
    lab = torch.where(none, torch.full_like(none, -1, dtype=torch.long), (cost + sum(msg.values()) + 1e3 * ~has).argmin(2)).cpu().numpy()
    return np.repeat(np.repeat(lab, Q, 0), Q, 1)


def even(im, L, keep, wrap=True):
    """The joins between labels L evened out: the picture rebuilt from its gradients, with none across a join."""
    rows, cols = L.shape; im = im.astype(np.float32); gy = np.zeros_like(im); gy[:-1] = im[1:] - im[:-1]; gy[:-1][L[1:] != L[:-1]] = 0
    gx = np.roll(im, -1, 1) - im; gx[L != np.roll(L, -1, 1)] = 0
    if not wrap: gx[:, -1] = 0
    div = gx - np.roll(gx, 1, 1); div[0] += gy[0]; div[1:] += gy[1:] - gy[:-1]; lam = 1 / keep ** 2; kv = (2 - 2 * np.cos(np.pi * np.arange(rows) / rows))[:, None]; out = np.empty_like(im)
    if wrap: ku = 2 - 2 * np.cos(2 * np.pi * np.fft.rfftfreq(cols)); go = lambda q: scipy.fft.rfft(q, axis=1, workers=8); back = lambda q: scipy.fft.irfft(q, n=cols, axis=1, workers=8)
    else: ku = 2 - 2 * np.cos(np.pi * np.arange(cols) / cols); go = lambda q: scipy.fft.dct(q, axis=1, type=2, norm="ortho", workers=8); back = lambda q: scipy.fft.idct(q, axis=1, type=2, norm="ortho", workers=8)
    for ch in range(3):
        f = scipy.fft.dct(go(lam * im[..., ch] - div[..., ch]), axis=0, type=2, norm="ortho", workers=8) / (ku[None] + kv + lam); out[..., ch] = back(scipy.fft.idct(f, axis=0, type=2, norm="ortho", workers=8))
    return out


def one(i):
    im = cv2.imread(os.path.join(str(c["photos"]), str(c["names"][i])))[..., ::-1]; fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][i]; h0, w0 = im.shape[:2]; im = cv2.resize(im, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    v_ = EYE + ray * away[..., None] - C_[i]; v_ /= np.linalg.norm(v_, axis=-1, keepdims=True); q = v_ @ R[i].T; zc = np.maximum(q[..., 2], 1e-3); x, y = q[..., 0] / zc, q[..., 1] / zc; ok = (q[..., 2] > .2) & (np.abs(x) < 1) & (np.abs(y) < .8); r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2
    u = fx * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + ox; v = fy * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + oy; ok &= (u > 60) & (v > 60) & (u < w0 - 60) & (v < h0 - 60)
    sky = cv2.erode((O[i] == 1).astype(np.uint8), np.ones((9, 9), np.uint8), borderType=cv2.BORDER_REPLICATE); s = cv2.remap(sky, (F / 2 * x + W / 4 - .5).astype(np.float32), (F / 2 * y + H / 4 - .5).astype(np.float32), cv2.INTER_NEAREST)
    col = cv2.remap(im, (u / 4 - .5).astype(np.float32), (v / 4 - .5).astype(np.float32), cv2.INTER_LINEAR); ok &= s > 0; lum = col @ np.array([.3, .59, .11], np.float32)
    ok &= (lum > 142) & (col[..., 2] > col[..., 0].astype(np.float32) - 4)                                                # (hills in the haze are blue too, but darker)
    # what lies far off, down to the skyline of what's nearer
    up = skyline(C_[i], a.far); up = cv2.dilate(thrice(up[None]), np.ones((1, 7)))[0, len(up):2 * len(up)]; up = np.interp((np.degrees(np.arctan2(v_[..., 0], v_[..., 1])) % 360) / 360 * len(up) - .5, np.arange(len(up)), up); bits = cv2.connectedComponentsWithStats((near_[i] > 0).astype(np.uint8), connectivity=8); own = cv2.dilate(((bits[1] > 0) & (bits[2][bits[1], cv2.CC_STAT_AREA] > 150)).astype(np.uint8), np.ones((13, 13), np.uint8)); own = cv2.remap(own, (F / 2 * x + W / 4 - .5).astype(np.float32), (F / 2 * y + H / 4 - .5).astype(np.float32), cv2.INTER_NEAREST) > 0
    beyond = (np.degrees(np.arcsin(v_[..., 2])) > up + .12) & (np.degrees(el)[:, None] < far_up[None] + .35) & ~own & (q[..., 2] > .2) & (u > 60) & (v > 60) & (u < w0 - 60) & (v < h0 - 60); only = beyond & ~ok; ok |= beyond
    ok = cv2.erode(ok.astype(np.uint8), np.ones((5, 5), np.uint8), borderType=cv2.BORDER_REPLICATE) > 0
    mean = cv2.blur(col, (25, 25)); blue_ = cv2.erode(cv2.GaussianBlur(np.where(ok, lum, 200).astype(np.float32), (0, 0), 6), np.ones((61, 61), np.uint8)); bird = cv2.dilate(((lum < cv2.blur(lum, (25, 25)) - 22) & (lum < blue_ - 10) & ok & ~(beyond & (far_up[None] > -.1))).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; bits = cv2.connectedComponentsWithStats(bird.astype(np.uint8), connectivity=8)
    bird &= bits[2][bits[1], cv2.CC_STAT_AREA] < 160; col[bird] = cv2.medianBlur(col, 25)[bird]                              # a bird, a speck on the lens: darker than the clear sky round it (the blue between two clouds isn't)
    return col, ok, only, np.minimum(np.minimum(u, w0 - u) / w0, np.minimum(v, h0 - v) / h0).astype(np.float32)


with ThreadPoolExecutor(8) as ex: got = list(ex.map(one, use))
I, M, X, E = (np.stack([g[k] for g in got]) for k in range(4))
own_photos = J
for also in (a.also or "").split(",") if a.also else []:
    q = np.load(os.path.join(also, "sky_low.npz")); I, M, X, E = (np.concatenate([m, n_[None]]) for m, n_ in ((I, q["rgb"]), (M, q["known"]), (X, np.zeros((PH, PW), bool)), (E, np.full((PH, PW), .03, np.float32)))); J += 1
# the photos in one tone: the gains (red, green, blue) that make them agree best where they overlap, over the horizon
g_ = lambda m: m[:, 24:].reshape(J, (PH - 24) // 8, 8, PW // 16, 16, -1); w_ = g_(M & ~X).mean((2, 4), dtype=np.float32)[..., 0]; col_ = (g_(I) * g_(M & ~X)).sum((2, 4), dtype=np.float32) / np.maximum(128 * w_, 1)[..., None]; w_ = (w_ > .9).reshape(J, -1).astype(np.float64); n_ = w_ @ w_.T; np.fill_diagonal(n_, 0); gain = np.zeros((J, 3), np.float32)
for ch in range(3): l_ = np.log(np.maximum(col_[..., ch], 1)).reshape(J, -1) * w_; b_ = (l_ @ w_.T - w_ @ l_.T); A_ = np.diag(n_.sum(1) * 1.03 + 1) - n_; np.fill_diagonal(b_, 0); gain[:, ch] = np.linalg.solve(A_, -b_.sum(1))
apart = lambda k: np.sqrt(np.mean([(((np.log(np.maximum(col_[i], 1)) + k * gain[i] - np.log(np.maximum(col_[j], 1)) - k * gain[j]) ** 2).mean(-1).ravel() * w_[i] * w_[j]).sum() / n_[i, j] for i in range(J) for j in range(i) if n_[i, j] > 20] or [0])); print(f"the photos' tones differ by {apart(0):.1%} where they overlap, brought to {apart(1):.1%}; gains {np.exp(gain.min()):.2f} to {np.exp(gain.max()):.2f}")
gain = np.exp(np.clip(gain, -.4, .4))
for j in range(J): I[j] = np.clip(I[j].astype(np.float32) * gain[j], 0, 255).round()
# far things look the same from every photo; what doesn't stood near the camera
rows_ = slice(0, 72); s_ = lambda m: m[:, rows_].reshape(J, 18, 4, PW // 4, 4, -1); w_ = s_(M).mean((2, 4), dtype=np.float32); q_ = np.where(w_ > .6, (s_(I) * s_(M)).sum((2, 4), dtype=np.float32) / np.maximum(16 * w_, 1), np.nan)
with np.errstate(all="ignore"): import warnings; warnings.simplefilter("ignore"); mid = np.nanmedian(q_, 0)
n_ = (w_[..., 0] > .6).sum(0); hazy = (np.abs(mid[..., 1] - mid[..., ::2].mean(-1)) < 7) & (mid[..., 0] - mid[..., 2] < 22) & (mid.mean(-1) > 85); mid = np.repeat(np.repeat(np.nan_to_num(mid), 4, 0), 4, 1); n_, hazy = (np.repeat(np.repeat(m, 4, 0), 4, 1) for m in (n_, hazy))
for j in range(J): v = cv2.blur(I[j, rows_].astype(np.float32), (3, 3)); odd = (np.abs(v - mid).max(-1) > 30) | (np.abs(v[..., 1] - v[..., ::2].mean(-1)) > 9) | ((n_ < 3) & ~hazy); M[j, rows_] &= ~(X[j, rows_] & (cv2.dilate(odd.astype(np.uint8), np.ones((3, 5), np.uint8)) > 0))
edge = E.reshape(J, PH // Q, Q, PW // Q, Q).mean((2, 4)); print(f"{J} photos; {time.time() - t0:.0f} s", flush=True)
L = join(I, M, 1.5 * np.clip(.08 - edge, 0, None) / .08, Q); L = np.where((L >= 0) & np.take_along_axis(M, np.maximum(L, 0)[None], 0)[0], L, -1); best = np.where(M, E, -1).argmax(0); any_ = M.any(0)
for k in range(PH - 2, -1, -1):                                          # patches no photo shows whole: the photo over them, as far down as it shows; else the one that shows it best
    miss = L[k] < 0; over = L[k + 1]; go = miss & (over >= 0) & M[np.maximum(over, 0), k, np.arange(PW)]; L[k][go] = over[go]; go = (L[k] < 0) & any_[k]; L[k][go] = best[k][go]
seen = L >= 0; row = lambda e: int((e - EL0) / D)
print(f"seen up to 13 degrees {seen[row(4):row(12)].mean():.0%}, to 21 {seen[row(14):row(20)].mean():.0%}; photos", " ".join(str(c["names"][use[k]])[4:8] if k < own_photos else "(another site's)" for k in np.unique(L[seen])), f"; {time.time() - t0:.0f} s", flush=True)
pan = np.take_along_axis(I, np.maximum(L, 0)[None, ..., None], 0)[0].astype(np.float32)
# bearings where the photos stop low over the horizon, or show no sky at all: over them another stretch of the same sky,
# moved along the horizon or turned round: the one that agrees best with what is seen beside and below, in its tone
gap = seen[row(4):row(12)].mean(0) < .5; gap = cv2.morphologyEx(thrice(gap[None].astype(np.uint8)), cv2.MORPH_CLOSE, np.ones((1, 91), np.uint8))[0, PW:2 * PW] > 0
if gap.any() and not gap.all():
    turn = int(np.flatnonzero(~gap)[0]); g_ = np.roll(gap, -turn); ends = np.flatnonzero(np.diff(np.r_[0, g_.astype(int), 0])); open_ = seen & ((EL0 + (np.arange(PH) + .5) * D)[:, None] > np.maximum(far_up + .5, 1.5)[None]) & ~gap[None]; rows_ = slice(row(3), row(12)); mg = int(14 / D)
    pan, seen, L, open_ = (np.roll(m, -turn, 1) for m in (pan, seen, L, open_)); src, had, own_ = pan.copy(), open_.copy(), seen.copy()
    for g0, g1 in ends.reshape(-1, 2):
        if (g1 - g0) * D < 15: continue                                   # (a narrow one closes from its sides and from overhead)
        cols = (np.arange(g0 - mg, g1 + mg)) % PW; tries = []; o_ = own_[:, cols]
        for turned in (False, True):
            for s in range(0, PW, 32):
                from_ = (cols[::-1] if turned else cols) + s; from_ %= PW; m = had[rows_][:, from_]
                apart = np.abs((from_[[mg, -mg - 1]] - cols[[mg, -mg - 1]] + PW // 2) % PW - PW // 2) * D          # (not the stretch right beside it turned round: a mirror)
                if m.mean() < .9 or apart.min() < 45: continue
                both = m & o_[rows_]; tries.append((float(np.abs(src[rows_][:, from_] - pan[rows_][:, cols])[both].mean()) + 60 * (1 - m.mean()) if both.any() else 99, s, turned))
        if not tries: print("no other stretch of sky is as wide as the gap"); continue
        off, s, turned = min(tries); from_ = ((cols[::-1] if turned else cols) + s) % PW; new, ok = src[:, from_].astype(np.float32), had[:, from_]
        # its tone: that of the sky seen next to it, near by first, then wider
        both = (o_ & ok).astype(np.float32); diff = (pan[:, cols] - new) * both[..., None]; num, den = np.zeros_like(diff), np.full_like(both, 1e-7)
        for sg, w_ in ((10, 1.), (30, .03), (90, .001)): num += w_ * cv2.GaussianBlur(diff.astype(np.float32), (0, 0), sg, borderType=cv2.BORDER_REPLICATE); den += w_ * cv2.GaussianBlur(both, (0, 0), sg, borderType=cv2.BORDER_REPLICATE)
        new = new + num / den[..., None]
        # clouds have no edges: the one fades into the other, over 3 degrees inside what's seen
        under_ = np.maximum.accumulate(o_[::-1], 0)[::-1]; in_ = distance_transform_edt(np.pad(under_, ((mg, 0), (mg, mg)), constant_values=True))[mg:, mg:-mg] / (3 / D); keep_ = np.clip(in_, 0, 1); keep_ = np.where(o_, np.where(ok, keep_ * keep_ * (3 - 2 * keep_), 1), 0)[..., None]
        pan[:, cols] = pan[:, cols] * keep_ + new * (1 - keep_); L[:, cols] = np.where(~o_ & ok, J + 1, L[:, cols]); seen[:, cols] = o_ | ok
        print(f"the photos show little sky over {(g1 - g0) * D:.0f} degrees at {((g0 + turn) % PW) * D:.0f}: the rest from {'(turned) ' if turned else ''}{((from_[mg] + turn) % PW) * D:.0f} on, {off:.0f} levels apart where both are seen", flush=True)
    pan, seen, L = (np.roll(m, turn, 1) for m in (pan, seen, L))
i_, j_ = distance_transform_edt(~thrice(seen), return_distances=False, return_indices=True); near = pan[i_[:, PW:2 * PW], j_[:, PW:2 * PW] % PW]; joined = np.where(seen[..., None], pan, near); pan = even(joined, L, 90.0); evened = pan - joined
# over the land's skyline what's seen; from there down the clear sky's fading toward the horizon: how it goes by height (the clouds
# left out), alike for wide stretches, in the tone of the sky over it. What's seen goes over into that within a degree or so
f_ = (r_ > 150) & (r_ < a.far); line = np.degrees(np.arctan2(z_[f_] - 5.0, r_[f_][:, None])).max(0); line = np.interp((np.arange(PW) + .5) / PW * len(line), np.arange(len(line)), line)
els = EL0 + (np.arange(PH) + .5) * D; line = cv2.dilate(thrice(line[None].astype(np.float32)), np.ones((1, 9)))[0, PW:2 * PW] + .1; seen &= els[:, None] > line[None]; own_sky = seen & (els[:, None] > np.maximum(far_up + .5, .3)[None])
k_ = 8; small_ = lambda m: cv2.resize(m.astype(np.float32), (PW // k_, PH // k_), interpolation=cv2.INTER_AREA); w_ = small_(own_sky); p_ = small_(pan * own_sky[..., None]) / np.maximum(w_, 1e-3)[..., None]; w_ = np.where(w_ > .6, w_, 0).astype(np.float32); e_ = EL0 + (np.arange(PH // k_) + .5) * D * k_; deg = PW // k_ / 360
def mean_(q, w, side, high): t = lambda m: cv2.GaussianBlur(thrice(m.astype(np.float32)), (0, 0), side * deg, sigmaY=high / (D * k_), borderType=cv2.BORDER_REPLICATE)[:, PW // k_:2 * PW // k_]; n_ = t(w); return t(q * w[..., None]) / np.maximum(n_, 1e-5)[..., None], n_
# (a cloud is less blue than most of its height all round, however far it reaches; under a grey sky nothing is)
tint_ = p_[..., 0] / np.maximum(p_[..., 2], 1); most_ = np.array([np.percentile(q[k > 0], 35) if (k > 0).sum() > 24 else np.nan for q, k in zip(tint_, w_)]); ok_ = np.isfinite(most_); most_ = np.interp(np.arange(len(most_)), np.flatnonzero(ok_), most_[ok_]) if ok_.any() else np.ones(len(most_)); plain_ = np.exp(-np.clip(tint_ - most_[:, None] - .08, 0, 1) / .06)
for _ in range(3): m_ = mean_(p_, w_, 14, .7)[0] if _ else mean_(p_, w_, 25, 1.4)[0]; white_ = p_[..., 0] - m_[..., 0]; w2 = w_ * np.exp(-np.clip(white_ - 2, 0, 60) / 6) * plain_ + 1e-4 * w_; m_ = mean_(p_, w2, 14, .7)[0]          # (red tells a cloud from the blue best)
def wide_(q, w, high, sides=((14, 1.), (35, .03), (90, 1e-3), (200, 1e-5))):
    """The mean of what's seen near by, and where nothing is, of what's seen ever further round (it ran to black there)."""
    t = lambda m, side: cv2.GaussianBlur(thrice(m.astype(np.float32)), (0, 0), side * deg, sigmaY=high / (D * k_), borderType=cv2.BORDER_REPLICATE)[:, PW // k_:2 * PW // k_].astype(np.float64)
    return sum(g * t(q * w[..., None], side) for side, g in sides) / np.maximum(sum(g * t(w, side) for side, g in sides), 1e-12)[..., None]
top_ = (e_ > 9) & (e_ < 15); top_ = top_ if (w2 * top_[:, None]).sum() > 40 else e_ > 4; tone_ = wide_(np.where(top_[:, None, None], p_, 0), w2 * top_[:, None], 40)[:1]; fade = np.zeros_like(p_); got_ = np.zeros(w_.shape, bool)
for side, high in ((8, .5), (20, .6), (50, .8), (90, 1.5), (90, 6)): m_, n_ = mean_(p_ - tone_, w2, side, high); now = ~got_ & (n_ > .04); fade[now] = m_[now]; got_ |= now
if not got_.all(): fade[~got_] = fade[got_].mean(0)
clear_ = cv2.GaussianBlur(thrice(tone_ + fade), (0, 0), 5 * deg, sigmaY=.6 / (D * k_), borderType=cv2.BORDER_REPLICATE); clear_ = cv2.resize(clear_, (3 * PW, PH), interpolation=cv2.INTER_CUBIC)[:, PW:2 * PW]
low = np.where(seen.any(0), seen.argmax(0), PH - 1); under = np.arange(PH)[:, None] < low[None]; closed = seen | ~(np.maximum.accumulate(seen, 0) & (np.arange(PH)[:, None] < PH - 1)); in_ = lambda m, **k: distance_transform_edt(np.pad(thrice(m), ((0, 40), (0, 0)), mode="edge"), **k)[:PH, PW:2 * PW]
ease = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1)); keep_ = np.where(els[:, None] > far_up[None] + .35, ease(in_(seen | (np.arange(PH)[:, None] > PH - 3)) * D / 1.4), ease(in_(seen, sampling=(8, 1)) * D / 1.4))[..., None]; keep_ = np.where(els[:, None, None] > 12, np.maximum(keep_, seen[..., None]), keep_)
pan = (pan * keep_ + clear_ * (1 - keep_)).clip(0, 255); cover = seen | under; np.savez(os.path.join(a.dir, "sky_low.npz"), rgb=pan.round().astype(np.uint8), known=seen & (keep_[..., 0] > .5) & (els[:, None] > .4))
# overhead, on the clouds' layer: a place there is cot(elevation) out, on its bearing
N, half = 2048, 6.6; yy, xx = np.mgrid[0:N, 0:N].astype(np.float32); X, Y = (xx + .5) / N * 2 * half - half, half - (yy + .5) / N * 2 * half; ev = np.degrees(np.arctan2(1.0, np.hypot(X, Y))); bz = np.degrees(np.arctan2(X, Y)) % 360
px, py = (bz / D + 1.5).astype(np.float32), ((ev - EL0) / D - .5).astype(np.float32); top = cv2.remap(wrapped(pan).astype(np.float32), px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
known = (cv2.remap(wrapped(cover).astype(np.uint8), px, py, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0) & (ev < EL0 + PH * D - .3)
small, Q2 = N // 4, 8; T4 = cv2.resize(top, (small, small), interpolation=cv2.INTER_AREA).astype(np.float32); K4 = known[2::4, 2::4]; S4 = K4 & (ev[2::4, 2::4] > 13.2); px4 = small / (2 * half); g = np.arange(-7.5, 7.51, .62)
pics, oks, moves = [T4], [K4], [(0, 0)]
for sx, sy in [(x + .11, y + .07) for x in g for y in g if np.hypot(x, y) > 2.2]:                                          # the layer moved: at a place, what lies (sx, sy) away
    dx, dy = round(sx * px4), round(-sy * px4); A = np.float32([[1, 0, dx], [0, 1, dy]]); o = cv2.warpAffine(S4.astype(np.uint8), A, (small, small), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    if (o & ~K4).mean() > .004: pics.append(cv2.warpAffine(T4, A, (small, small), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)); oks.append(o); moves.append((dx, dy))
own = np.zeros((len(pics), small // Q2, small // Q2), np.float32); own[1:] = np.where(K4.reshape(small // Q2, Q2, small // Q2, Q2).mean((1, 3)) > .98, 60, 0)[None]            # what's seen stays
L2 = join(pics, np.stack(oks), own, Q2, wrap=False, rounds=160, seam=1.0, most=40.); print(f"overhead: {len(np.unique(L2[L2 > 0]))} pieces of {len(pics)}, none for {(L2 < 0).mean():.1%}; {time.time() - t0:.0f} s", flush=True)
L2 = np.repeat(np.repeat(L2, 4, 0), 4, 1); full = top.copy()
for k in np.unique(L2[L2 > 0]):
    q = cv2.warpAffine(top, np.float32([[1, 0, 4 * moves[k][0]], [0, 1, 4 * moves[k][1]]]), (N, N), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE); full[L2 == k] = q[L2 == k]
full = even(full, L2, 260.0, wrap=False)
rim = ((L2 != np.roll(L2, 1, 0)) | (L2 != np.roll(L2, 1, 1))).astype(np.float32); rim[:2] = rim[-2:] = 0; rim[:, :2] = rim[:, -2:] = 0; rim = np.clip(cv2.GaussianBlur(cv2.dilate(rim, np.ones((9, 9))), (0, 0), 11) * 2.5, 0, 1)[..., None]; full = full * (1 - rim) + cv2.GaussianBlur(full.astype(np.float32), (0, 0), 16) * rim          # soft across the joins: clouds have no edges
# the dome
TW, TH = 4096, 1024; Ev, Bz = np.meshgrid(90 - (np.arange(TH) + .5) / TH * 92, (np.arange(TW) + .5) / TW * 360, indexing="ij"); rad = 1 / np.tan(np.radians(np.maximum(Ev, 4)))
u = (rad * np.sin(np.radians(Bz)) + half) / (2 * half) * N - .5; v = (half - rad * np.cos(np.radians(Bz))) / (2 * half) * N - .5; over = cv2.remap(full, u.astype(np.float32), v.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
qx, qy = (Bz / D + 1.5).astype(np.float32), ((Ev - EL0) / D - .5).astype(np.float32); direct = cv2.remap(wrapped(pan).astype(np.float32), qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
sure = distance_transform_edt(np.pad(thrice(cover), ((0, 1), (0, 0))))[:PH, PW:2 * PW] / 40; mix = cv2.remap(wrapped(np.minimum(sure, 1)).astype(np.float32), qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT); mix = np.maximum(mix, ease((13 - Ev) / 4))[..., None]          # (the layer overhead reaches down to 9 degrees; changed over at one height, the sky had a hard line there wherever the photos end lower)
sky = direct * mix + over * (1 - mix)
# deeper toward the zenith: what's blue of each pixel (against a white cloud) goes over to a deeper blue
band = next((b for lo, hi in ((14, 20), (9, 14), (4, 9), (1, 4)) if len(b := pan[row(lo):row(hi)][cover[row(lo):row(hi)]]) > 200), pan.reshape(-1, 3)); ref = np.percentile(band, 4, axis=0); white = np.array([236, 240, 246], np.float32); t = np.clip(((sky - ref) / (white - ref)).mean(-1, keepdims=True), 0, 1)
zenith_ = np.array([float(q) for q in a.zenith.split(",")] if a.zenith else (96, 138, 200) if ref[2] - ref[0] > 35 else ref * .88, np.float32); sky += (1 - t) * np.clip((Ev - 20) / 60, 0, 1)[..., None] ** .8 * (zenith_ - ref) * .8
sky = sky.clip(0, 255).round().astype(np.uint8); np.savez(os.path.join(a.dir, "sky.npz"), rgb=sky, top=90.0, bottom=-2.0); cv2.imwrite(os.path.join(a.dir, "sky.jpg"), sky[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
print("the seen sky's blue", ref.round(0), f"{time.time() - t0:.0f} s"); strip = np.where(seen[::-1, :, None], pan[::-1], pan[::-1] * .6).clip(0, 255).astype(np.uint8)
cv2.imwrite(os.path.join(a.check, "sky_sheet.jpg"), cv2.resize(np.concatenate([sky, strip], 0)[..., ::-1], (2048, 640), interpolation=cv2.INTER_AREA))
cv2.imwrite(os.path.join(a.check, "sky_top.jpg"), cv2.resize(np.concatenate([full, np.where(known[..., None], top, 0)], 1).clip(0, 255).astype(np.uint8)[..., ::-1], (2000, 1000), interpolation=cv2.INTER_AREA))
# along the horizon in twice the detail, for the far land: the same photos once more, in the evened tones
FW, d_ = 8192, .022; FH = int((max(float(far_up.max()), .6) + .4 - EL0) / d_); el2 = EL0 + (np.arange(FH) + .5) * d_; az2 = np.radians((np.arange(FW) + .5) * 360 / FW); k_, c_ = ((el2 - EL0) / D).astype(int).clip(0, PH - 1), np.arange(FW) * PW // FW
fine = cv2.remap(wrapped(pan).astype(np.float32), np.broadcast_to(((np.arange(FW) + .5) / FW * PW + 1.5).astype(np.float32), (FH, FW)).copy(), np.broadcast_to(((el2 - EL0) / D - .5).astype(np.float32)[:, None], (FH, FW)).copy(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
lab2 = np.where(seen, L, -1)[k_][:, c_]; more = evened[k_][:, c_]; away2 = reach(el2)[:, c_]; was = cv2.remap(wrapped(joined).astype(np.float32), np.broadcast_to(((np.arange(FW) + .5) / FW * PW + 1.5).astype(np.float32), (FH, FW)).copy(), np.broadcast_to(((el2 - EL0) / D - .5).astype(np.float32)[:, None], (FH, FW)).copy(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def closer(j):
    rows, cols = np.nonzero(lab2 == j); n = -(-len(rows) // 1024) * 1024; rows, cols = np.resize(rows, n), np.resize(cols, n); i = use[j]; im = cv2.resize(cv2.imread(os.path.join(str(c["photos"]), str(c["names"][i])))[..., ::-1], None, fx=.4, fy=.4, interpolation=cv2.INTER_AREA); fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][i]
    e, b = np.radians(el2[rows]), az2[cols]; v = EYE + np.stack([np.cos(e) * np.sin(b), np.cos(e) * np.cos(b), np.sin(e)], -1) * away2[rows, cols][:, None] - C_[i]; q = v @ R[i].T; x, y = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]; r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2
    u = fx * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + ox; w = fy * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + oy; col = cv2.remap(im, (u * .4 - .5).astype(np.float32).reshape(-1, 1024), (w * .4 - .5).astype(np.float32).reshape(-1, 1024), cv2.INTER_LINEAR).reshape(-1, 3).astype(np.float32)
    return rows, cols, (col * gain[j]).clip(0, 255)


with ThreadPoolExecutor(6) as ex:
    for rows, cols, col in ex.map(closer, [j for j in np.unique(lab2) if 0 <= j < own_photos]):
        ok = np.abs(col - was[rows, cols]).max(-1) < 45; fine[rows[ok], cols[ok]] = (col + more[rows, cols])[ok]                          # (not a bird)
print(f"the horizon, {FH} rows of {d_} degrees: {(lab2 >= 0).mean():.0%} from the photos; {time.time() - t0:.0f} s"); cv2.imwrite(os.path.join(a.check, "horizon.jpg"), fine[::-1, :, ::-1].clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
# the far land and sea take the dome's colours: each place that of its own direction, from a little over the site; the place being
# where the page draws it: on the flat faces between the mesh's points (surround_export.py)
pk = dict(np.load(os.path.join(a.dir, "paint.npz"))); rgb0 = pk.get("rgb0", pk["rgb"]); h_, w_ = rgb0.shape[:2]; ring = np.load(os.path.join(a.dir, "layout.npz"))["ring"]; gx, gy = np.meshgrid((np.arange(w_) + .5) / w_ * ring.shape[1], (np.arange(h_) + .5) / h_ * 1024); round_ = lambda m: np.concatenate([m, m[:, :2]], 1).astype(np.float32)
laid = os.path.join(a.dir, "mesh.npz"); laid = np.load(laid)["k"].astype(np.float32) if os.path.exists(laid) else np.repeat(np.linspace(0, 1024, 193, dtype=np.float32)[:, None], 1024, 1); MR, MC = len(laid) - 1, 1024; vj = np.repeat(np.arange(MC + 1)[None] * ring.shape[1] / MC, MR + 1, 0); vk = np.concatenate([laid, laid[:, :1]], 1); vg = cv2.remap(np.concatenate([ring] * 2, 1)[:, :ring.shape[1] + 2].astype(np.float32), vj.astype(np.float32), vk.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
vr = r_[0] * np.exp(vg * step_); va = vj / ring.shape[1] * 2 * np.pi; vz = cv2.remap(round_(z_), vj.astype(np.float32), vg, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); mesh = np.stack([vr * np.sin(va), vr * np.cos(va), vz], -1).astype(np.float32); dist, up, turn_ = (np.zeros((h_, w_), np.float32) for _ in range(3))
fx = (np.arange(w_) + .5) / w_ * MC; ci = fx.astype(int); fx = fx - ci; ky = (np.arange(h_) + .5) / h_ * 1024
# (two bearings are joined by a zigzag, surround_mesh.py; on any line outwards between them, places run evenly from one of its edges to the next)
joins = os.path.join(a.dir, "mesh.npz"); joins = np.load(joins)["left"].astype(int) if os.path.exists(joins) else np.tile([1, 0], (MC, MR)); own_ = np.concatenate([np.zeros((MC, 1), int), joins.cumsum(1)], 1); next_ = np.arange(2 * MR + 1) - own_
for x in range(w_):
    c, f = ci[x], fx[x]; P_ = mesh[own_[c], c] * (1 - f) + mesh[next_[c], c + 1] * f; v_ = vk[own_[c], c] * (1 - f) + vk[next_[c], c + 1] * f; e_, n_, u_ = (np.interp(ky, v_, P_[:, i]) for i in range(3)); dist[:, x] = np.hypot(e_, n_); up[:, x] = np.degrees(np.arctan2(u_ - EYE[2], dist[:, x])); turn_[:, x] = np.degrees(np.arctan2(e_, n_)) % 360
own = cv2.remap(wrapped(fine).astype(np.float32), (turn_ / 360 * FW + 1.5), ((up - EL0) / d_ - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); shown = cv2.erode(thrice(seen.astype(np.float32)), np.ones((3, 5)))[:, PW:2 * PW]; shown = cv2.GaussianBlur(thrice(shown), (0, 0), 2, sigmaY=.8)[:, PW:2 * PW]; shown = cv2.remap(wrapped(shown), (turn_ / 360 * PW + 1.5), ((up - EL0) / D - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); lo = np.where(pk["sea"], .7, .9) * a.far; t_ = np.clip((dist - lo) / (np.where(pk["sea"], 1.2, 1.25) * a.far - lo), 0, 1) * (up > EL0 + .1); t_ = (t_ * t_ * (3 - 2 * t_) * np.clip(1.5 * shown - .4, 0, 1))[..., None]
pk["rgb"], pk["rgb0"], pk["dome"] = (rgb0 * (1 - t_) + own * t_).clip(0, 255).round().astype(np.uint8), rgb0, (t_[..., 0] * 255).round().astype(np.uint8); np.savez(os.path.join(a.dir, "paint.npz"), **pk); print(f"far off, {t_.mean():.1%} of the land's picture is the dome's; {time.time() - t0:.0f} s")

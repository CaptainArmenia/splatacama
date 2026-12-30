"""Surroundings from the photos, step 2: the depth of every photo, by matching it against its neighbours.

PatchMatch stereo with slanted planes (as COLMAP's and ACMH), on the Mac's GPU: every pixel holds a plane, tries its
neighbours' planes and small changes to its own, and keeps the one that makes the photo agree best with the three
neighbours that agree best (normalised correlation of an 11 pixel patch, weighted by likeness to its middle pixel);
or, dearer, the two or the one: of a small site's photos few look far. It starts from the trained model's depth
(surround_prep.py) and from the elevation data's ground (surround_dem.py --first): a model trained on few photos has the
far ground painted on splats much too near. A last round (--geo) also asks that the neighbours' own depths agree.

usage: tools/dap/.venv/bin/python tools/surround_stereo.py <dir of surround_prep.py> [--out stereo] [--photos 3,17]
       ... --geo --init stereo --out stereo_geo [--scale 1]

Writes <dir>/<out>/<photo>.npz: depth (float32, 0 where the photo shows sky), normal
(int8, the camera's axes), cost (uint8, 100 = no correlation).
"""
import argparse
import os
import time

import cv2
import numpy as np
import surround_slim
import torch

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--photos"); ap.add_argument("--geo", action="store_true")
ap.add_argument("--scale", type=float, default=0.5); ap.add_argument("--iters", type=int, default=5)
ap.add_argument("--neighbours", type=int, default=8); ap.add_argument("--min-range", type=float, default=22.0,
                help="metres from the scene's centre: nearer ground isn't measured, the model has it")
ap.add_argument("--max-range", type=float, default=0.0, help="metres: the neighbours are picked for the ground nearer than this (0: for all of it)")
ap.add_argument("--geo-weight", type=float, default=0.12)
ap.add_argument("--two", type=float, default=0.15, help="what it costs a place that only two neighbours show it as the photo does, not three (few photos look far into the distance at a small site)")
ap.add_argument("--ground", type=int, default=1, help="start from the elevation data, too")
ap.add_argument("--one", type=float, default=0.3, help="... and only one")
ap.add_argument("--init", help="folder in <dir> with an earlier round's depths to start from (any scale)")
ap.add_argument("--among", help="neighbours only from these photos (numbers, as --photos): the few taken from high up, which alone look down into a gully or a cove. By themselves they are given low neighbours, for the ground near the middle, and what only they show is never measured")
ap.add_argument("--free", type=float, default=.5, help="a neighbour counts only for what it can see: not where the model has something in it nearer than this share of the distance (0: whatever lies inside its frame, as before 29 Dec 2026: at Ña María the photos circling the pirca got partners that look at its hill from below, and the plain behind it was never measured, though six photos show each spot)")
ap.add_argument("--high", type=int, default=3, help="of a photo's neighbours, at least so many from about as high up as itself, if it was taken from high above the others (0: as they come)")
ap.add_argument("--out", default="stereo"); ap.add_argument("--redo", action="store_true")
a = ap.parse_args()
AMONG = {int(x) for x in a.among.split(",")} if a.among else None
dev = torch.device("mps")
cams = np.load(os.path.join(a.dir, "cameras.npz"), allow_pickle=True)
names, R, C = cams["names"], cams["R"], cams["C"]
F, W, H = float(cams["F"]) * a.scale, int(cams["W"] * a.scale), int(cams["H"] * a.scale)
model = np.load(os.path.join(a.dir, "model_depth.npz"))
mdepth, clear = model["depth"].astype(np.float32), model["clear"]
if a.scale != 0.5:
    mdepth = np.stack([cv2.resize(z, (W, H), interpolation=cv2.INTER_NEAREST) for z in mdepth]); clear = np.stack([cv2.resize(z, (W, H)) for z in clear])
out = os.path.join(a.dir, a.out); os.makedirs(out, exist_ok=True)
GROUND = dict(np.load(p_)) if a.ground and os.path.exists(p_ := os.path.join(a.dir, "dem_patch.npz")) else None
cx, cy = W / 2, H / 2


def photo(i, scale=a.scale, colour=False):
    """The photo as a pinhole picture with square pixels."""
    w, h, f = int(cams["W"] * scale), int(cams["H"] * scale), float(cams["F"]) * scale
    im = cv2.imread(os.path.join(str(cams["photos"]), str(names[i])), cv2.IMREAD_COLOR if colour else cv2.IMREAD_GRAYSCALE)
    fx, fy, ox, oy, k1, k2, p1, p2 = cams["orig"][i]
    shrink = max(1, int(round(fx / f)))
    if shrink > 1:
        im = cv2.resize(im, (im.shape[1] // shrink, im.shape[0] // shrink), interpolation=cv2.INTER_AREA)
    x, y = np.meshgrid((np.arange(w) + .5 - w / 2) / f, (np.arange(h) + .5 - h / 2) / f)
    r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2
    u = fx * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + ox
    v = fy * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + oy
    return cv2.remap(im, ((u) / shrink - .5).astype(np.float32), ((v) / shrink - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def rays(i):
    x, y = np.meshgrid((np.arange(W) + .5 - cx) / F, (np.arange(H) + .5 - cy) / F)
    return np.stack([x, y, np.ones_like(x)], -1).astype(np.float32)


def neighbours(i, n):
    """The photos that see what photo i sees of the surroundings, from far enough aside to measure it."""
    d = mdepth[i][8::16, 8::16]; r = rays(i)[8::16, 8::16]
    ok = d > 0
    P = (r[ok] * d[ok][:, None]) @ R[i] + C[i]
    g = onto_ground(i, 16); q = (g > 0) & ((g > 1.3 * d) | ~ok); P = np.concatenate([P, (r[q] * g[q][:, None]) @ R[i] + C[i]])          # (where the ground is much farther than the model's splats)
    P = P[np.hypot(P[:, 0], P[:, 1]) > a.min_range]
    if a.max_range: P = P[np.hypot(P[:, 0], P[:, 1]) < a.max_range]          # (for the site itself: photos that show it, not the far ground)
    if len(P) < 20: return []
    score, wide, blind = np.zeros(len(names)), np.zeros(len(names)), np.zeros(len(names)); tall = C[:, 2] > max(15, np.median(C[:, 2]) + 8)          # (wide: the same, more lenient about how far apart they stand)
    for j in range(len(names)):
        if j == i or np.linalg.norm(C[j] - C[i]) < 1.0: continue
        if AMONG and j not in AMONG: continue
        q = (P - C[j]) @ R[j].T
        z = np.maximum(q[:, 2], 1e-3)
        inside = (q[:, 2] > 3) & (np.abs(q[:, 0] / z * F) < W / 2 - 6) & (np.abs(q[:, 1] / z * F) < H / 2 - 6)
        vi, vj = C[i] - P, C[j] - P
        li, lj = np.linalg.norm(vi, axis=1), np.linalg.norm(vj, axis=1)
        ang = np.degrees(np.arccos(np.clip((vi * vj).sum(1) / (li * lj), -1, 1)))
        wa = lambda soft: np.where(ang < 5, np.minimum(ang / 5, 1), np.exp(-((ang - 5) / soft) ** 2))
        ws = np.minimum(li / lj, lj / li) ** 1.0
        free = inside.copy()
        if a.free: u_, v_ = (q[inside, 0] / z[inside] * F + W / 2).astype(int), (q[inside, 1] / z[inside] * F + H / 2).astype(int); m_ = mdepth[j][v_, u_]; free[inside] = (m_ <= 0) | (m_ > a.free * z[inside])          # (it lies inside the frame, but does something much nearer stand before it there?)
        score[j] = (free * wa(28 if AMONG else 14) * ws).sum() / len(P); blind[j] = (inside * wa(28 if AMONG else 14) * ws).sum() / len(P)
        if tall[i] and tall[j]: wide[j] = (inside * wa(28) * ws).sum() / len(P)
    pick, s, least = [], score.copy(), 0.004 if AMONG else 0.02
    while len(pick) < n:
        if s.max() <= least:
            if not a.free: break
            s = blind.copy(); s[pick] = 0; blind[:] = 0          # (too few that see it for sure, where the model has the far ground much too near: the rest as before)
            if s.max() <= least: break
        j = int(np.argmax(s)); pick.append(j); s[j] = 0
        near = np.linalg.norm(C - C[j], axis=1) < 2.0     # not five photos from one spot
        s[near] *= 0.5
    if tall[i] and not AMONG and a.high:          # (the few photos from high up are scored by the ground near the middle, and got low partners only; the floor of a gully or a cove, which they alone look down into, was never measured. So some of a high photo's partners are high ones: 28 Dec 2026)
        w = wide.copy(); w[[j for j in pick if tall[j]]] = 0; more = max(a.high - sum(bool(tall[j]) for j in pick), 0); add = []
        while len(add) < more and w.max() > 0.004: j = int(np.argmax(w)); add.append(j); w[j] = 0; w[np.linalg.norm(C - C[j], axis=1) < 2.0] *= 0.5
        low = [j for j in pick if not tall[j]]; out = set(low[max(n - (len(pick) - len(low)) - len(add), 0):]); pick = [j for j in pick if j not in out] + add
    return pick


KERNEL = """
#include <metal_stdlib>
using namespace metal;
inline float sample(device const float* im, int W, int H, float u, float v) {
  u = clamp(u - 0.5f, 0.0f, float(W) - 1.01f); v = clamp(v - 0.5f, 0.0f, float(H) - 1.01f);
  int x = int(u), y = int(v); float fx = u - x, fy = v - y; device const float* p = im + y * W + x;
  return mix(mix(p[0], p[1], fx), mix(p[W], p[W + 1], fx), fy);
}
// How badly photo and neighbours agree at pixel idx[i] if the surface there is the plane (depth, normal):
// the mean of the three lowest of 1 - correlation. 2 and more: the plane isn't usable there.
kernel void cost(device float* out [[buffer(0)]], device const int* idx [[buffer(1)]], device const float* depth [[buffer(2)]],
                 device const float* normal [[buffer(3)]], device const float* ims [[buffer(4)]], device const float* pose [[buffer(5)]],
                 device const float* par [[buffer(6)]], device const float* gd [[buffer(7)]], uint i [[thread_position_in_grid]]) {
  float F = par[0], cx = par[1], cy = par[2]; int W = int(par[3]), H = int(par[4]), J = int(par[5]); float geo = par[6];
  int px = idx[i] % W, py = idx[i] / W; float d = depth[i]; float3 n = float3(normal[3 * i], normal[3 * i + 1], normal[3 * i + 2]);
  float3 rm = float3((px + 0.5f - cx) / F, (py + 0.5f - cy) / F, 1.0f);
  float c = dot(n, rm) * d;
  float w[36], pr[36]; float3 X[36]; float mid = ims[py * W + px], sw = 0, mr = 0, vr = 0, bad = 0;
  for (int k = 0; k < 36; k++) {
    int ox = -5 + 2 * (k % 6), oy = -5 + 2 * (k / 6); int x = clamp(px + ox, 0, W - 1), y = clamp(py + oy, 0, H - 1);
    float g = ims[y * W + x]; w[k] = exp(-fabs(g - mid) / 0.18f - float(ox * ox + oy * oy) / 50.0f); pr[k] = g; sw += w[k]; mr += w[k] * g;
    float3 r = float3((px + ox + 0.5f - cx) / F, (py + oy + 0.5f - cy) / F, 1.0f);
    float den = dot(n, r); float z = c / (fabs(den) < 1e-4f ? -1e-4f : den);
    if (z <= 0.3f || z > 3.0f * d + 1.0f) { bad += 1.0f; z = d; }
    X[k] = r * z;
  }
  mr /= sw;
  for (int k = 0; k < 36; k++) { w[k] /= sw; pr[k] -= mr; vr += w[k] * pr[k] * pr[k]; }
  if (vr < 2e-5f) { out[i] = 1.0f + bad / 72.0f; return; }
  float s1 = 2, s2 = 2, s3 = 2;
  for (int j = 0; j < J; j++) {
    device const float* q = pose + 12 * j; device const float* im = ims + (j + 1) * W * H;
    float3 a0 = float3(q[0], q[1], q[2]), a1 = float3(q[3], q[4], q[5]), a2 = float3(q[6], q[7], q[8]), t = float3(q[9], q[10], q[11]);
    float3 M = rm * d; float zm = dot(a2, M) + t.z; float um = F * (dot(a0, M) + t.x) / zm + cx, vm = F * (dot(a1, M) + t.y) / zm + cy;
    float e;
    if (zm < 0.3f || um < 4 || vm < 4 || um > W - 4 || vm > H - 4) e = 1.2f;
    else {
      float g[36], ms = 0, vs = 0, cv = 0;
      for (int k = 0; k < 36; k++) {
        float z = max(dot(a2, X[k]) + t.z, 0.05f);
        g[k] = sample(im, W, H, F * (dot(a0, X[k]) + t.x) / z + cx, F * (dot(a1, X[k]) + t.y) / z + cy); ms += w[k] * g[k];
      }
      for (int k = 0; k < 36; k++) { float h = g[k] - ms; vs += w[k] * h * h; cv += w[k] * h * pr[k]; }
      e = 1.0f - cv / sqrt(vr * max(vs, 2e-5f));
    }
    if (geo > 0) {
      float back = 3.0f;
      if (zm > 0.3f && um >= 0 && vm >= 0 && um < W && vm < H) {
        float dj = gd[j * W * H + int(vm) * W + int(um)];
        if (dj > 0) {
          float3 Y = float3((dot(a0, M) + t.x) / zm, (dot(a1, M) + t.y) / zm, 1.0f) * dj - t;
          float3 B = a0 * Y.x + a1 * Y.y + a2 * Y.z;
          back = min(3.0f, F * length(B.xy / max(B.z, 0.05f) - rm.xy));
        }
      }
      e += geo * back;
    }
    s3 = min(s3, max(s2, e)); s2 = min(s2, max(s1, e)); s1 = min(s1, e);
  }
  out[i] = (J > 2 ? min((s1 + s2 + s3) / 3, min((s1 + s2) / 2 + par[7], s1 + par[8])) : (s1 + s2) / 2) + bad / 72.0f;
}
"""
SHADER = torch.mps.compile_shader(KERNEL)


def grown(z, w, h):
    return cv2.resize(z, (w, h), interpolation=cv2.INTER_NEAREST)


def onto_ground(i, k=4):
    """How far off the elevation data's ground is along every k-th pixel of photo i: 0 where the line of sight passes over it."""
    w = rays(i)[k // 2::k, k // 2::k] @ R[i]
    if GROUND is None: return np.zeros(w.shape[:2], np.float32)
    z = GROUND["z"]; half, step, lean = float(GROUND["half"]), float(GROUND["step"]), GROUND["lean"]; s = np.exp(np.arange(np.log(8), np.log(6000), .035)); out_ = np.zeros(w.shape[:2], np.float32); was = np.full(w.shape[:2], np.nan)
    for j, t in enumerate(s):                                              # (t: the depth, along the photo's axis)
        P = C[i] + w * t; e, n = P[..., 0], P[..., 1]; g = cv2.remap(z, ((e + half) / step).astype(np.float32), ((half - n) / step).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); over = P[..., 2] - g - lean[0] * e - lean[1] * n
        hit = (over < 0) & (out_ == 0) & (was > 0); out_[hit] = (s[j - 1] + (t - s[j - 1]) * (was / np.maximum(was - over, 1e-6)))[hit]; was = np.where(over > 0, over, was if j else np.nan)
    return out_


def rim():
    """How high the ground lies at min_range from the centre, every ten degrees: the model's, low parts."""
    P = []
    for i in range(len(names)):
        d = mdepth[i][4::8, 4::8]; q = (rays(i)[4::8, 4::8][d > 0] * d[d > 0][:, None]) @ R[i] + C[i]; r = np.hypot(q[:, 0], q[:, 1]); P.append(q[(r > .8 * a.min_range) & (r < 1.05 * a.min_range)])
    P = np.concatenate(P); k = (np.degrees(np.arctan2(P[:, 0], P[:, 1])) % 360 // 10).astype(int) % 36; z = np.array([np.percentile(P[k == j, 2], 25) if (k == j).sum() > 30 else np.nan for j in range(36)])
    return np.where(np.isfinite(z), z, np.nanmedian(z) if np.isfinite(z).any() else -2.0)


def run(i, images):
    t0 = time.time()
    nb = neighbours(i, a.neighbours)
    if len(nb) < 2: return print(names[i], "skipped: nothing to match", flush=True)
    r_np = rays(i); d0 = mdepth[i]
    P0 = (r_np * np.maximum(d0, 1e-3)[..., None]) @ R[i] + C[i]
    sky = clear[i] > 128
    far = np.hypot(P0[..., 0], P0[..., 1]) > a.min_range
    up_dir = r_np @ R[i] / np.linalg.norm(r_np, axis=-1, keepdims=True)
    todo = (far & ~sky) | (sky & (up_dir[..., 2] < 0.05))         # the model is thin along the skyline: look there too
    # and wherever the photo looks over the ground at min_range: a model trained on few photos has the far ground painted on splats much too near
    q2 = np.maximum((up_dir[..., :2] ** 2).sum(-1), 1e-9); qb = (up_dir[..., :2] * C[i][:2]).sum(-1); disc = qb * qb - q2 * ((C[i][:2] ** 2).sum() - a.min_range ** 2); root = np.sqrt(np.maximum(disc, 0))

    def over(t):                                                          # how high over the ground at min_range the line of sight is there
        X = C[i] + (t / q2)[..., None] * up_dir; return X[..., 2] - RIM[(np.degrees(np.arctan2(X[..., 0], X[..., 1])) % 360 // 10).astype(int) % 36]

    beyond = over(root - qb) > -.3
    if np.hypot(*C[i][:2]) > a.min_range: beyond |= (disc <= 0) | (root - qb < 0) | ((-root - qb > 0) & (over(-root - qb) < .3))          # (a photo from outside that circle: what lies before it, or beside)
    todo |= beyond & (up_dir[..., 2] < 0.05)
    todo = cv2.dilate(todo.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    todo[:6] = todo[-6:] = False; todo[:, :6] = todo[:, -6:] = False
    ix = np.flatnonzero(todo); N = len(ix)
    if N < 2000: return print(names[i], "skipped: looks at the site only", flush=True)
    if a.init and not os.path.exists(os.path.join(a.dir, a.init, f"{names[i]}.npz")): return print(names[i], "skipped: so was it in the round before", flush=True)
    idx = torch.tensor(ix.astype(np.int32), device=dev); idl = idx.long()
    ims = torch.tensor(np.stack([images[i]] + [images[j] for j in nb]), device=dev).reshape(-1).contiguous()
    pose = torch.tensor(np.stack([np.concatenate([(R[j] @ R[i].T).reshape(-1), R[j] @ (C[i] - C[j])]) for j in nb]).astype(np.float32), device=dev)
    px, py = idl % W, idl // W
    rm = torch.stack([(px + .5 - cx) / F, (py + .5 - cy) / F, torch.ones(N, device=dev)], -1).float()
    gd = torch.zeros(1, device=dev)
    if a.geo:
        g = np.zeros((len(nb), H, W), np.float32)
        for k, j in enumerate(nb):
            q = os.path.join(a.dir, a.init, f"{names[j]}.npz")
            if os.path.exists(q):
                z = np.load(q); zd = z["depth"] * (z["cost"] < 60); g[k] = grown(zd, W, H)
        gd = torch.tensor(g, device=dev).reshape(-1).contiguous()
    par = torch.tensor([F, cx, cy, W, H, len(nb), a.geo_weight if a.geo else 0.0, a.two, a.one], dtype=torch.float32, device=dev)

    def cost(depth, normal):
        res = torch.empty(N, device=dev)
        SHADER.cost(res, idx, depth.contiguous(), normal.contiguous(), ims, pose, par, gd)
        return res

    face = -torch.nn.functional.normalize(rm, dim=1)

    def turned(n):                                                        # towards the camera, always
        n = torch.nn.functional.normalize(n, dim=1)
        s = (n * rm).sum(1)
        return torch.nn.functional.normalize(torch.where((s > -0.004)[:, None], n + (0.02 + s.clamp(min=0))[:, None] * face, n), dim=1)

    upc = torch.tensor(R[i] @ np.array([0, 0, 1.0]), dtype=torch.float32, device=dev)
    level = turned(upc[None].expand(N, 3))
    rnd = 1 / (torch.rand(N, device=dev) * (1 / 25 - 1 / 3000) + 1 / 3000)
    if a.init:
        prev = np.load(os.path.join(a.dir, a.init, f"{names[i]}.npz"))
        d = torch.tensor(grown(prev["depth"], W, H).reshape(-1)[ix], device=dev)
        n = turned(torch.tensor(cv2.resize(prev["normal"].astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).reshape(-1, 3)[ix] / 127, device=dev))
        n = torch.where((d > 0)[:, None], n, level); d = torch.where(d > 0, d, rnd)
        tries = ()
    else:
        prior = torch.tensor(np.where(d0 > 0, d0, 0).reshape(-1)[ix], device=dev)
        d = torch.where(prior > 0, prior, rnd); n = level.clone()
        tries = ((d, face), (d, turned(level + face)), (rnd, level), (d * (1 + .15 * torch.randn(N, device=dev)).clamp(.5, 2), level))
        if GROUND is not None:
            g = torch.tensor(grown(onto_ground(i), W, H).reshape(-1)[ix], device=dev); g = torch.where(g > 0, g, rnd); tries += ((g, level), *((g * (1 + q * torch.randn(N, device=dev)).clamp(.5, 2), level) for q in (.03, .1, .2)), (g * (1 + .1 * torch.randn(N, device=dev)).clamp(.5, 2), face))
    best = cost(d, n)

    def keep(best, d, n, hd, hn):
        c = cost(hd, hn); t = c < best
        return torch.where(t, c, best), torch.where(t, hd, d), torch.where(t[:, None], hn, n)

    for hd, hn in tries: best, d, n = keep(best, d, n, hd, hn)
    where = torch.full((H * W,), -1, dtype=torch.long, device=dev); where[idl] = torch.arange(N, device=dev)
    steps = [(0, -1), (0, 1), (-1, 0), (1, 0), (0, -4), (0, 4), (-4, 0), (4, 0), (-3, -11), (5, 13), (-13, 4), (11, -6)]
    for it in range(a.iters):
        for dy, dx in steps:
            y, x = (py + dy).clamp(0, H - 1), (px + dx).clamp(0, W - 1); q = where[y * W + x]
            has = q >= 0; q = q.clamp(min=0)
            hn = n[q]; den = (hn * rm).sum(1)
            hd = (hn * rm[q]).sum(1) * d[q] / torch.where(den.abs() < 1e-4, torch.full_like(den, -1e-4), den)
            good = has & (hd > 1) & (hd < 2e4)
            best, d, n = keep(best, d, n, torch.where(good, hd, d), torch.where(good[:, None], hn, n))
        amp = 0.5 ** it * (0.3 if a.init else 1.0)
        for kd, kn in ((0.06, 0.0), (0.02, 0.3), (0.0, 0.5), (0.006, 0.1), (0.002, 0.03)):
            hd = d * (1 + amp * kd * torch.randn(N, device=dev)).clamp(.6, 1.6); hn = turned(n + amp * kn * torch.randn(N, 3, device=dev))
            best, d, n = keep(best, d, n, hd, hn)
    dep = np.zeros(H * W, np.float32); nor = np.zeros((H * W, 3), np.int8); cst = np.full(H * W, 255, np.uint8)
    dep[ix] = d.cpu().numpy(); nor[ix] = (n.cpu().numpy() * 127).round().astype(np.int8); cst[ix] = (best.clamp(0, 2.5) * 100).cpu().numpy().astype(np.uint8)
    surround_slim.save(os.path.join(out, f"{names[i]}.npz"), depth=surround_slim.shorter(dep.reshape(H, W)) if a.scale == 1 else dep.reshape(H, W), cost=cst.reshape(H, W), neighbours=np.array(nb), **({} if a.scale == 1 else dict(normal=nor.reshape(H, W, 3))))          # (packed: 180 photos took 3 GB; the last round's normals nobody reads)
    print(f"{names[i]}: {N / 1e3:.0f}k pixels, {len(nb)} neighbours, cost median {np.median(cst[ix]) / 100:.2f}, {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    pick = [int(x) for x in a.photos.split(",")] if a.photos else range(len(names))
    images = {}; RIM = rim(); print("the ground at", a.min_range, "m:", RIM.round(1).tolist())
    need = set()
    for i in pick: need |= {i, *neighbours(i, a.neighbours)}
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        for i, g in zip(sorted(need), ex.map(photo, sorted(need))): images[i] = g.astype(np.float32) / 255
    with torch.no_grad():
        for i in pick:
            if a.redo or a.photos or not os.path.exists(os.path.join(out, f"{names[i]}.npz")): run(i, images)

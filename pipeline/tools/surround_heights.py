"""Surroundings from the photos, step 4: one height surface around the scene, from its photos and the elevation data.

A polar grid about the scene's centre: 2048 bearings (column c looks to c * 360 / 2048 degrees from north, clockwise)
by rings whose spacing grows with distance (0.35%). At every place the photos vote, height by height: a point in front
of what a photo shows there is free, one just behind is solid; the surface goes where the votes above are free and
those below solid. Places no photo sees, or where few agree, get the ground around them: the elevation data (Copernicus, 30 m),
first shifted to fit the photos' own points and then bent to meet them.

usage: tools/dap/.venv/bin/python tools/surround_heights.py <scene id> <dir>    (after surround_dem.py and surround_open.py)

Writes <dir>/votes.npz: r (rings, metres), z (rings x bearings, metres over the centre), seen (photos that show the surface
there), roof (the lowest height with only open space above: what isn't seen must stay under it), ground, sea (its level at the centre).
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter

import surround_skyline

ap = argparse.ArgumentParser()
ap.add_argument("scene"); ap.add_argument("dir"); ap.add_argument("--stereo", default="stereo_full")
ap.add_argument("--bearings", type=int, default=2048); ap.add_argument("--r0", type=float, default=18.0)
ap.add_argument("--r1", type=float, default=1500.0); ap.add_argument("--step", type=float, default=0.0035)
a = ap.parse_args()
dev = torch.device("mps")
c = np.load(os.path.join(a.dir, "cameras.npz"), allow_pickle=True); names, R, C = c["names"], c["R"].astype(np.float32), c["C"].astype(np.float32)
H, W = np.load(next(p for n in names if os.path.exists(p := os.path.join(a.dir, a.stereo, f"{n}.npz"))))["depth"].shape; F = float(c["F"]) * H / float(c["H"])
dem = np.load(os.path.join(a.dir, "dem_patch.npz"))      # z on a 10 m east-north grid, already shifted, level
sea = float(dem["sea"]); lean = dem["lean"]                # the scene leans: so do the elevation data and the sea in it


def dem_at(e, n):
    s = float(dem["step"]); h = float(dem["half"])
    return map_coordinates(dem["z"], [(h - n) / s, (e + h) / s], order=1, mode="nearest") + lean[0] * e + lean[1] * n


rings = np.exp(np.arange(np.log(a.r0), np.log(a.r1), a.step)); nr, nb = len(rings), a.bearings
az = np.arange(nb) * 2 * np.pi / nb
E, N = rings[:, None] * np.sin(az), rings[:, None] * np.cos(az)
base_dem = dem_at(E, N)

# the ground: the elevation data bent, smoothly, to the photos' own points (low ones: not the rocks and bushes)
p = np.load(os.path.join(a.dir, "points.npz")); x = p["xyz"].astype(np.float64); x = x[surround_skyline.sure(p)]
r = np.hypot(x[:, 0], x[:, 1]); k = (r > a.r0) & (r < a.r1); x, r = x[k], r[k]
q = 8; cn, cr = nb // q, nr // q + 1                                 # coarse cells: 1.4 degrees by 2.8%
ci = (np.log(r / a.r0) / a.step / q).astype(int).clip(0, cr - 1); cj = ((np.arctan2(x[:, 0], x[:, 1]) % (2 * np.pi)) / (2 * np.pi) * cn + .5).astype(int) % cn
dz = x[:, 2] - dem_at(x[:, 0], x[:, 1]); key = ci * cn + cj; o = np.lexsort((dz, key)); u, s, m = np.unique(key[o], return_index=True, return_counts=True)
low = np.zeros(cr * cn); wt = np.zeros(cr * cn); low[u] = dz[o][s + (m * .3).astype(int)]; wt[u] = np.minimum(m / 20, 1) * (m >= 5)
low, wt = low.reshape(cr, cn), wt.reshape(cr, cn)
most = max(6.0, 1.5 * float(np.percentile(np.abs(low[wt > .5]), 75)) if (wt > .5).any() else 6.0)          # (a valley's floor may lie well under what the elevation data make of the valley)
wt *= np.abs(low) < most + 0.02 * rings[np.minimum(np.arange(cr) * q, nr - 1)][:, None]
num, den = np.zeros_like(low), np.full_like(low, 1e-9)
for s_ in (1.5, 4, 12):                                              # near points first, then wider and wider; far from any, the elevation data
    w_ = {1.5: 1.0, 4: 0.03, 12: 0.0005}[s_]
    num += w_ * gaussian_filter(low * wt, (s_, s_), mode=("nearest", "wrap")); den += w_ * gaussian_filter(wt, (s_, s_), mode=("nearest", "wrap"))
bend = num / (den + 2e-6)
fade = np.clip((np.log(900) - np.log(rings)) / np.log(900 / 400), 0, 1)[:, None]          # the photos' heights end at 900 m
yy, xx = np.mgrid[0:nr, 0:nb].astype(np.float32)
bend_f = cv2.remap(np.concatenate([bend, bend[:, :2]], 1).astype(np.float32), xx / q, (yy - q / 2) / q, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
ground = base_dem + bend_f * fade
print(f"{nr} rings x {nb} bearings; the photos' ground minus the elevation data: median {np.median(low[wt > .5]):.2f}, 10-90% {np.percentile(low[wt > .5], [10, 90]).round(2)} m")

KERNEL = """
#include <metal_stdlib>
using namespace metal;
constant int K = 96;
kernel void votes(device float* out [[buffer(0)]], device const float* pos [[buffer(1)]], device const float* D [[buffer(2)]],
                  device const float* cam [[buffer(3)]], device const float* par [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  float F = par[0]; int W = int(par[1]), H = int(par[2]), J = int(par[3]);
  float e = pos[5 * i], n = pos[5 * i + 1], z0 = pos[5 * i + 2], dz = pos[5 * i + 3]; float S[96]; float seen = 0;
  for (int k = 0; k < K; k++) S[k] = 0;
  for (int j = 0; j < J; j++) {
    device const float* q = cam + 12 * j; float3 C = float3(q[9], q[10], q[11]);
    float3 r0 = float3(q[0], q[1], q[2]), r1 = float3(q[3], q[4], q[5]), r2 = float3(q[6], q[7], q[8]);
    float3 A = float3(e, n, z0) - C; float3 a = float3(dot(r0, A), dot(r1, A), dot(r2, A)), b = float3(r0.z, r1.z, r2.z) * dz;
    if (a.z < 4.0f) continue;
    float um = F * a.x / a.z + W * 0.5f; if (um < -60 || um > W + 60) continue;
    float w = 1.0f / (0.6f + 0.012f * a.z); float got = 0;
    for (int k = 0; k < K; k++) {
      float3 p = a + b * float(k); int u = int(floor(F * p.x / p.z + W * 0.5f)), v = int(floor(F * p.y / p.z + H * 0.5f));
      if (u < 0 || v < 0 || u >= W || v >= H) continue;
      float d = D[(j * H + v) * W + u];
      if (d <= 0) continue;                                     // the photo says nothing here
      float s = d - p.z, t = 0.2f + 0.010f * p.z;               // how sure a depth is
      if (s > t) S[k] += w; else if (s > -t) { S[k] += w * s / t; got = 1; } else if (s > -(1.2f + 0.02f * p.z)) S[k] -= w * 0.8f;
    }
    seen += got;
  }
  float above = 0, below = 0; for (int k = 0; k < K; k++) above += S[k];
  float best = above, at = -0.5f;                                // all free: the surface is below the lowest height
  for (int k = 0; k < K; k++) { above -= S[k]; below += S[k]; if (above - below > best) { best = above - below; at = k + 0.5f; } }
  int k1 = int(at + 0.5f), k0 = k1 - 1; float z = z0 + at * dz;
  if (k0 >= 0 && k1 < K && S[k0] < 0 && S[k1] > 0) z = z0 + (k0 + S[k0] / (S[k0] - S[k1])) * dz;
  int top = K; while (top > 0 && S[top - 1] > 0.25f) top--;       // the lowest height with nothing but open space above it
  out[3 * i] = z; out[3 * i + 1] = (at < 0 || at > K - 2) ? 0 : seen; out[3 * i + 2] = top == K ? 1e4f : z0 + float(top) * dz;
}
"""
shader = torch.mps.compile_shader(KERNEL)


opened = np.load(os.path.join(a.dir, "open.npz"))["open"]
gx, gy = np.meshgrid((np.arange(W) + .5 - W / 2) / F, (np.arange(H) + .5 - H / 2) / F); RAY = np.stack([gx, gy, np.ones_like(gx)], -1)


def depth_map(i):
    f = os.path.join(a.dir, a.stereo, f"{names[i]}.npz")
    if not os.path.exists(f): return np.zeros((H, W), np.float32)
    z = np.load(f); d = np.where(z["cost"] < 55, z["depth"], 0).astype(np.float32)
    # farther than sixty times the way to its farthest neighbour: under a degree between them, a guess
    d[d > 60 * (c["span"][i] if "span" in c.files else np.linalg.norm(C[z["neighbours"]] - C[i], axis=1).max())] = 0          # (span: surround_fewer.py's folders, where some neighbours are gone and the numbers in the depth files are the full folder's)
    # a pixel beside something much farther: the patch may have carried the near thing's depth past its edge
    far = cv2.dilate(d, np.ones((11, 11), np.uint8)); d[(far > 1.12 * d + .5)] = 0
    # alone in its depth: a mismatch
    med = cv2.medianBlur(d, 5); d[np.abs(med - d) > 0.05 * d + .2] = 0
    # open sky and sea (surround_open.py), except where the photos agree on something wider than a patch's overreach
    o = cv2.resize(opened[i], (W, H), interpolation=cv2.INTER_NEAREST)
    land = cv2.morphologyEx(((z["cost"] < 35) & (z["depth"] > 3) & (z["depth"] < 2500)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((13, 13), np.uint8))
    o[cv2.dilate(land, np.ones((3, 3), np.uint8)) > 0] = 0
    edge = cv2.dilate((o > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; d[edge] = 0; d[o == 1] = 1e5
    w = RAY @ R[i]; d = np.where(o == 2, np.minimum((sea + C[i][:2] @ lean - C[i][2]) / np.minimum(w[..., 2] - w[..., :2] @ lean, -1e-4), 1e5), d).astype(np.float32)
    return d


with ThreadPoolExecutor(8) as ex: D = np.stack(list(ex.map(depth_map, range(len(names)))))
D = torch.tensor(D, device=dev).reshape(-1).contiguous()
cam = torch.tensor(np.concatenate([R.reshape(-1, 9), C], 1).astype(np.float32), device=dev).contiguous()
par = torch.tensor([F, W, H, len(names)], dtype=torch.float32, device=dev)
dzs = np.maximum(0.1, 0.0016 * rings)[:, None] * np.ones(nb)
pos = np.stack([E, N, ground - 24 * dzs, dzs, 0 * E], -1).reshape(-1, 5).astype(np.float32)
z, seen, roof = (np.empty(nr * nb, np.float32) for _ in range(3))
for s in range(0, len(pos), 1 << 18):
    t = torch.tensor(pos[s:s + (1 << 18)], device=dev).contiguous(); res = torch.empty(len(t) * 3, device=dev)
    shader.votes(res, t, D, cam, par, threads=len(t)); g = res.cpu().numpy().reshape(-1, 3); z[s:s + len(g)], seen[s:s + len(g)], roof[s:s + len(g)] = g.T
z, seen, roof = z.reshape(nr, nb), seen.reshape(nr, nb), roof.reshape(nr, nb)
np.savez(os.path.join(a.dir, "votes.npz"), r=rings, z=z, seen=seen, roof=roof, ground=ground.astype(np.float32), dem=base_dem.astype(np.float32), sea=sea)
for lo, hi in ((20, 40), (40, 60), (60, 100), (100, 200), (200, 400), (400, 900)):
    j = (rings >= lo) & (rings < hi); print(f"{lo}-{hi} m: {(seen[j] >= 2).mean():.0%} seen by two photos or more")

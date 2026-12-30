"""Surroundings from the photos: the photos on the GPU, for the tools that take colours from them (surround_paint.py,
surround_ortho.py): undistorted at half size, with their exposures (surround_tone.py), their own measured depth
(surround_stereo.py), the trained model's depth, open sky and sea (surround_open.py), and the measured surface.

COMMON (Metal) has `sees`: whether a photo sees a place, and where on it. Its parameters: 0 focal length, 1 width,
2 height, 3 photos, 4 rings, 5 bearings, 6 first ring, 7 step, 12 strict (metres), 13 sea level, 14 whether what lies beside an edge in a photo counts too,
15-16 how the sea leans (metres up per metre east, north); the rest are the tool's.
"""
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import cv2
import numpy as np
import torch
dev = torch.device("mps")
P = lambda q: torch.tensor(np.ascontiguousarray(q), device=dev).reshape(-1).contiguous()


def load(d, stereo="stereo_full"):
    c = np.load(os.path.join(d, "cameras.npz"), allow_pickle=True); names, R, C = c["names"], c["R"].astype(np.float32), c["C"].astype(np.float32); J = len(names)
    W, H, F = int(c["W"]), int(c["H"]), float(c["F"]); gain = np.load(os.path.join(d, "tone.npz"))["gain"].astype(np.float32); OPEN = np.load(os.path.join(d, "open.npz"))["open"]
    s = np.load(os.path.join(d, "surface.npz")); r, z = s["r"], s["z"]; nr, nb = z.shape

    def photo(i):
        im = cv2.imread(os.path.join(str(c["photos"]), str(names[i]))); fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][i]
        im = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)
        x, y = np.meshgrid((np.arange(W) + .5 - W / 2) / F, (np.arange(H) + .5 - H / 2) / F); r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2
        u = fx * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + ox; v = fy * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + oy
        return cv2.remap(im, (u / 2 - .5).astype(np.float32), (v / 2 - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[..., ::-1]

    def depth(i):
        f = os.path.join(d, stereo, f"{names[i]}.npz")
        if not os.path.exists(f): return np.zeros((H // 2, W // 2), np.float32)
        q = np.load(f); m = np.where(q["cost"] < 50, q["depth"], 0).astype(np.float32); m[np.abs(cv2.medianBlur(m, 5) - m) > .05 * m + .2] = 0
        # beside a jump in depth, or open sky or sea, only what the photo surely shows counts: there the depth is marked negative
        k = np.ones((13, 13), np.uint8); lo = cv2.erode(np.where(m > 0, m, 1e6).astype(np.float32), k); hi = cv2.dilate(m, k); jump = (hi > 1.2 * lo + 1) & (lo < 400)
        o = cv2.dilate((cv2.resize(OPEN[i], (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        m = np.where(jump | o, -np.maximum(m, .01), m); return m[::2, ::2]

    with ThreadPoolExecutor(8) as ex: I = np.stack(list(ex.map(photo, range(J)))); D = np.stack(list(ex.map(depth, range(J))))
    near = np.load(os.path.join(d, "model_depth.npz")); N = np.where((near["depth"] > 0) & (near["clear"] < 100), near["depth"], 0).astype(np.float32)
    inner = np.stack([cv2.erode((o > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) * o | cv2.dilate((o > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) * 4 for o in OPEN]).astype(np.uint8); assert inner.shape == (J, H // 2, W // 2)
    return SimpleNamespace(names=names, R=R, C=C, J=J, W=W, H=H, F=F, s=s, r=r, z=z, nr=nr, nb=nb, r0=float(r[0]), step=float(s["step"]), sea=float(s["sea"]), lean=[float(v) for v in s["lean"]],
                           I=P(I), D=P(D), N=P(N), O=P(inner), surf=P(z), cam=P(np.concatenate([R.reshape(-1, 9), C], 1)), gain=P(gain))


COMMON = """
#include <metal_stdlib>
using namespace metal;
inline float lin(float v) { return v <= 0.04045f ? v / 12.92f : pow((v + 0.055f) / 1.055f, 2.4f); }
inline float enc(float v) { return v <= 0.0031308f ? v * 12.92f : 1.055f * pow(v, 1 / 2.4f) - 0.055f; }
inline float height(device const float* Z, device const float* par, float2 p) {
  int nr = int(par[4]), nb = int(par[5]); float i = clamp(log(max(length(p), par[6]) / par[6]) / par[7], 0.0f, nr - 1.01f);
  float j = atan2(p.x, p.y) / (2 * M_PI_F); j = (j - floor(j)) * nb; int i0 = int(i), j0 = int(j) % nb, j1 = (j0 + 1) % nb; float fi = i - i0, fj = j - floor(j);
  return mix(mix(Z[i0 * nb + j0], Z[i0 * nb + j1], fj), mix(Z[(i0 + 1) * nb + j0], Z[(i0 + 1) * nb + j1], fj), fi);
}
// 1 if photo j sees place X; uv gets where
inline float sees(float3 X, int j, device const float* cam, device const float* Z, device const float* D, device const float* N, device const uchar* O, device const float* par, thread float2& uv, thread float& dist) {
  device const float* q = cam + 12 * j; float3 C = float3(q[9], q[10], q[11]), A = X - C; float F = par[0]; int W = int(par[1]), H = int(par[2]);
  float3 p = float3(dot(float3(q[0], q[1], q[2]), A), dot(float3(q[3], q[4], q[5]), A), dot(float3(q[6], q[7], q[8]), A));
  dist = length(A); if (p.z < 2.0f) return 0;
  uv = float2(F * p.x / p.z + W * 0.5f, F * p.y / p.z + H * 0.5f);
  if (uv.x < 14 || uv.y < 14 || uv.x > W - 14 || uv.y > H - 14) return 0;
  if (X.z < par[13] + par[15] * X.x + par[16] * X.y - dot(X.xy, X.xy) * 6.825e-8f + 0.3f) {                                 // the sea: well inside what the photo shows as sea, a ridge line's pixels are land's too
    int o = O[(j * (H / 2) + int(uv.y) / 2) * (W / 2) + int(uv.x) / 2]; if (p.z < 1500 ? o % 4 != 2 : o < 4) return 0; }   // (toward the horizon, sea and sky are told apart by place)
  else if (p.z < 1500 && O[(j * (H / 2) + int(uv.y) / 2) * (W / 2) + int(uv.x) / 2] >= 4) return 0;   // land: never the sky or the sea beside it (a rock is measured a little fat; far hills look like sky)
  int k = (j * (H / 2) + int(uv.y) / 2) * (W / 2) + int(uv.x) / 2; float d = D[k], m = N[k]; bool edge = d < 0; d = fabs(d); if (d < 0.02f) d = 0;
  if (m > 0 && m < 24.0f && m < 0.85f * p.z - 1.0f) return 0;                               // something of the site in front
  if (p.z < par[12] && !(d > 0 && fabs(d - p.z) < 0.018f * p.z + 0.25f)) return 0;          // (from above: what stands in front mustn't smear out behind)
  if (d > 0 && d < 0.93f * p.z - 0.8f) return 0;                                             // the photo shows something nearer
  if (d > 0 && p.z < 300 && d > 1.10f * p.z + 1.5f) return 0;                                // it looks through here: the surface is wrong
  bool sure = d > 0 && p.z < 300 && fabs(d - p.z) < 0.03f * p.z + 0.3f;
  if (edge && !sure && p.z < 300 && length(X.xy) > 30 && par[14] == 0) return 0;                                         // beside an edge: not surely this surface
  if (!sure) {                                                                               // walk to the camera over the surface
    float t = max(0.6f, 0.008f * dist) / dist; float3 S = C - X;
    for (int s = 0; s < 40 && t < 0.97f; s++) {
      float3 y = X + S * t; if (length(y.xy) > par[6] && height(Z, par, y.xy) > y.z + 0.12f + 0.01f * t * dist * 0.2f) return 0;
      t = max(t * 1.16f, t + 0.8f / dist);
    }
  }
  return 1;
}
"""

"""Surroundings from the photos: the ground as an aerial photo would show it, wherever some photo really saw it.

surround_paint.py takes each place from the photo that looks along the visitor's line of sight, which is the one that
grazed the ground. Here each place comes from the photo that saw it most steeply and sharply, whichever way it looked;
joins fall where both photos are about as good, and the photos' broad colours are evened.

Heights are the measured surface's; inside its first ring, the trained model's (top.npz, surround_top.py).

usage: tools/dap/.venv/bin/python tools/surround_ortho.py <dir> [--half 64 140]
  -> <dir>/ortho.npz: for each half size h: rgb_h, sine_h (how steeply it was seen, x 255), label_h (photo; 255 none), and <dir>/ortho_h.jpg
"""
import argparse, os, time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch
import surround_photos
from surround_photos import COMMON, P
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--half", type=float, nargs="+", default=[64.0, 140.0]); ap.add_argument("--stereo", default="stereo_full")
a = ap.parse_args(); t0 = time.time(); dev = torch.device("mps"); n, K = 4096, 4; M = n // K; q = surround_photos.load(a.dir, a.stereo); f32 = lambda m: m.astype(np.float32); say = lambda *t: print(*t, f"; {time.time() - t0:.0f} s", flush=True)
KERNEL = COMMON + """
// as `sees`, and inside the first ring, where the land has no surface: the model's own depth decides
inline float shown(float3 X, int j, device const float* cam, device const float* Z, device const float* D, device const float* N, device const uchar* O, device const float* par, thread float2& uv, thread float& dist) {
  device const float* q = cam + 12 * j; float3 A = X - float3(q[9], q[10], q[11]); float z = dot(float3(q[6], q[7], q[8]), A); int W = int(par[1]), H = int(par[2]); dist = length(A); if (z < 0.8f) return 0;
  uv = float2(par[0] * dot(float3(q[0], q[1], q[2]), A) / z + W * 0.5f, par[0] * dot(float3(q[3], q[4], q[5]), A) / z + H * 0.5f); if (uv.x < 14 || uv.y < 14 || uv.x > W - 14 || uv.y > H - 14) return 0;
  float m = N[(j * (H / 2) + int(uv.y) / 2) * (W / 2) + int(uv.x) / 2]; if (length(X.xy) < par[6] + 0.5f) return m > 0 && fabs(m - z) < 0.02f * z + 0.12f;
  if (m > 0 && m < 0.97f * z - 0.3f) return 0;
  return sees(X, j, cam, Z, D, N, O, par, uv, dist);
}
kernel void rate(device float* out [[buffer(0)]], device const float* pos [[buffer(1)]], device const float* up [[buffer(2)]], device const float* cam [[buffer(3)]], device const float* Z [[buffer(4)]], device const float* D [[buffer(5)]],
                 device const float* N [[buffer(6)]], device const uchar* O [[buffer(7)]], device const float* par [[buffer(8)]], uint i [[thread_position_in_grid]]) {
  int M = int(par[8]), K = int(par[9]), n = M * K, cell = i % (M * M), j = i / (M * M), at = ((cell / M) * K + K / 2) * n + (cell % M) * K + K / 2; float3 X = float3(pos[3 * at], pos[3 * at + 1], pos[3 * at + 2]); float2 uv; float dist; out[i] = -9;
  if (shown(X, j, cam, Z, D, N, O, par, uv, dist) == 0) return;
  device const float* q = cam + 12 * j; float s = dot(float3(up[3 * at], up[3 * at + 1], up[3 * at + 2]), normalize(float3(q[9], q[10], q[11]) - X)); if (s < 0.04f) return;
  float foot = dist / par[0] / max(s, 0.05f); float2 e = min(uv, float2(par[1], par[2]) - uv) / float2(par[1], par[2]);      // metres of ground to a pixel of the photo, along the line of sight
  out[i] = min(s, 0.75f) - 0.12f * max(0.0f, log2(foot / 0.03f)) - 0.3f * max(0.0f, 0.06f - min(e.x, e.y)) / 0.06f;
}
kernel void compose(device float* out [[buffer(0)]], device const float* pos [[buffer(1)]], device const float* up [[buffer(2)]], device const float* cam [[buffer(3)]], device const float* Z [[buffer(4)]], device const float* D [[buffer(5)]],
                    device const float* N [[buffer(6)]], device const uchar* O [[buffer(7)]], device const float* par [[buffer(8)]], device const float* S [[buffer(9)]], device const uchar* I [[buffer(10)]], device const float* gain [[buffer(11)]], uint t [[thread_position_in_grid]]) {
  int M = int(par[8]), K = int(par[9]), n = M * K, J = int(par[3]), W = int(par[1]), H = int(par[2]); uint i = t + uint(par[10]) * n; device float* o = out + 5 * i; for (int k = 0; k < 5; k++) o[k] = 0; o[4] = -1;
  float x = clamp((i % n + 0.5f) / K - 0.5f, 0.0f, M - 1.01f), y = clamp((i / n + 0.5f) / K - 0.5f, 0.0f, M - 1.01f); int x0 = int(x), y0 = int(y); float fx = x - x0, fy = y - y0; float3 X = float3(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]), G = float3(up[3 * i], up[3 * i + 1], up[3 * i + 2]);
  const int C = 5; float bs[C]; int bj[C]; for (int k = 0; k < C; k++) { bs[k] = -8; bj[k] = -1; }
  for (int j = 0; j < J; j++) { device const float* p = S + (j * M + y0) * M + x0; float s = mix(mix(p[0], p[1], fx), mix(p[M], p[M + 1], fx), fy); if (s <= bs[C - 1]) continue; int k = C - 1; while (k > 0 && bs[k - 1] < s) { bs[k] = bs[k - 1]; bj[k] = bj[k - 1]; k--; } bs[k] = s; bj[k] = j; }
  float top = -9, sum = 0; float3 col = 0;
  for (int k = 0; k < C && bj[k] >= 0; k++) {
    if (top > -9 && bs[k] < top - par[11]) break; float2 uv; float dist; int j = bj[k]; if (shown(X, j, cam, Z, D, N, O, par, uv, dist) == 0) continue;
    device const float* q = cam + 12 * j; if (top == -9) { top = bs[k]; o[3] = dot(G, normalize(float3(q[9], q[10], q[11]) - X)); o[4] = j; } float w = top - bs[k]; w = 1 - w / par[11]; w *= w; uv -= 0.5f; int u = int(uv.x), v = int(uv.y); float gx = uv.x - u, gy = uv.y - v;
    device const uchar* p = I + 3 * ((j * H + v) * W + u); for (int c = 0; c < 3; c++) col[c] += w * lin(mix(mix(float(p[c]), float(p[3 + c]), gx), mix(float(p[3 * W + c]), float(p[3 * W + 3 + c]), gx), gy) / 255.0f) * gain[3 * j + c]; sum += w;
  }
  if (sum > 0) for (int c = 0; c < 3; c++) o[c] = enc(min(1.0f, col[c] / sum));
}
"""
sh = torch.mps.compile_shader(KERNEL); around = lambda m: np.concatenate([m, m[:, :4]], 1)
tp = np.load(os.path.join(a.dir, "top.npz")); th = float(tp["half"]); tn = tp["rgb"].shape[0]; solid = tp["clear"] < 115; g0 = q.s["ground"][0].astype(np.float32)
# the model's heights with its pinholes closed
h = np.where(solid, tp["high"], 0).astype(np.float32); got = solid.copy()
for sg in (1.0, 2, 4, 8, 16): c, w = cv2.GaussianBlur(f32(h * got), (0, 0), sg), cv2.GaussianBlur(f32(got), (0, 0), sg); now = ~got & (w > .2); h[now] = (c / np.maximum(w, 1e-6))[now]; got |= now
h = cv2.medianBlur(h, 5); save = {}
for half in a.half:
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32); px = 2 * half / n; e, no = (xx + .5) * px - half, half - (yy + .5) * px; Rr = np.hypot(e, no); az = f32((np.arctan2(e, no) % (2 * np.pi)) / (2 * np.pi)) * q.nb; gi = f32(np.log(np.maximum(Rr, q.r0) / q.r0) / q.step)
    z = cv2.remap(around(f32(q.z)), az, gi, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); inner = cv2.remap(h, f32((e + th) / (2 * th) * tn - .5), f32((th - no) / (2 * th) * tn - .5), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) + cv2.remap(around(np.stack([g0, g0])), az, 0 * gi, cv2.INTER_LINEAR)
    w = np.clip((Rr - q.r0) / .5, 0, 1); z = z * w + inner * (1 - w); s_ = cv2.GaussianBlur(z, (0, 0), max(.35 / px, .6)); gy, gx = np.gradient(s_, px); up = np.stack([-gx, gy, np.ones_like(gx)], -1); up /= np.linalg.norm(up, axis=-1, keepdims=True)
    pos, U = P(np.stack([e, no, z], -1).astype(np.float32)), P(up.astype(np.float32)); par = [q.F, q.W, q.H, q.J, q.nr, q.nb, q.r0, q.step, M, K, 0, .07, 0, q.sea, 0, *q.lean]; o = None; t = lambda p_: torch.tensor(p_, dtype=torch.float32, device=dev)
    for loose in (0, 1):                                                       # (then what only the edges of things in the photos show)
        par[14] = loose; S = torch.empty(M * M * q.J, device=dev); sh.rate(S, pos, U, q.cam, q.surf, q.D, q.N, q.O, t(par), threads=M * M * q.J); S = S.cpu().numpy().reshape(q.J, M, M)

        def even(j):
            ok = S[j] > -5
            if not ok.any(): return
            w = cv2.GaussianBlur(f32(ok), (0, 0), .35 / (px * K)); S[j] = np.where(ok, cv2.GaussianBlur(np.where(ok, S[j], 0).astype(np.float32), (0, 0), .35 / (px * K)) / np.maximum(w, 1e-6) - .25 * (1 - w), -9)      # (a photo that shows a place whole, before one that shows bits of it)
        with ThreadPoolExecutor(8) as ex: list(ex.map(even, range(q.J)))
        say(f"  {half:g} m: rated; seen by some photo {(S.max(0) > -5).mean():.0%}"); out = torch.empty(n * n * 5, device=dev); S_ = P(S)
        for k in range(0, n, 512): par[10] = k; sh.compose(out, pos, U, q.cam, q.surf, q.D, q.N, q.O, t(par), S_, q.I, q.gain, threads=512 * n); torch.mps.synchronize()
        o_ = out.cpu().numpy().reshape(n, n, 5); o = o_ if o is None else np.where(o[..., 4:] < 0, o_, o)
    rgb = (o[..., :3] * 255).round().astype(np.uint8); lab = np.where(o[..., 4] < 0, 255, o[..., 4]).astype(np.uint8); sine = (o[..., 3].clip(0, 1) * 255).astype(np.uint8); k = f"{half:g}"; save |= {f"rgb_{k}": rgb, f"sine_{k}": sine, f"label_{k}": lab}
    cv2.imwrite(os.path.join(a.dir, f"ortho_{k}.jpg"), rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92]); say(f"  {half:g} m: painted {(lab < 255).mean():.0%}, steeper than 17 degrees {(sine > 76).mean():.0%}, than 25 {(sine > 107).mean():.0%}; photos used {len(np.unique(lab)) - 1}")
np.savez(os.path.join(a.dir, "ortho.npz"), **save); say("done")

"""Fills the unknown parts of a picture with patches of its known ones (PatchMatch completion: Wexler 2007, Barnes 2009),
coarse to fine, on the Mac's GPU. Shared by the surround_*.py steps.

fill(rgb, known, guide=None, classes=None, reach=(1/8, .07), levels=..., wrap=True, source=None, guide_weight=5000) -> float32 picture

- guide: numbers a patch must match too (e.g. how tall the ground is), any number of channels, weighted by guide_weight.
- classes: a patch's place must be of the same class (land, water). What finds no patch keeps its first guess.
- reach: how far a patch may come from, as shares of the width and the height.
- source: where patches may come from (default: all that's known).
- lead: rounds at the coarsest level that look only at the guide and copy patches whole. Started from a blur instead,
  the matching settles on the smoothest patches there are.
- crisp: how narrow the mean over overlapping patches is, coarse levels and fine ones (smaller: closer to plain copying).
- even: what a place in the source costs for each time it's used beyond its share (as a multiple of the usual distance).
  Without it the same few patches repeat side by side, like knitting. With it, too, each finer level starts from the
  patches themselves rather than from the enlarged picture, which only smooth patches resemble.
"""
import time
import cv2
import numpy as np
import torch

dev = torch.device("mps")
KERNEL = """
#include <metal_stdlib>
using namespace metal;
inline uint hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
struct Par { int W, H, hop, su, sv; uint seed; float gw; int NG; float known; float classes; bool wrap; float iw; };
inline Par read(device const float* p) { Par q; q.W = int(p[0]); q.H = int(p[1]); q.hop = int(p[2]); q.su = int(p[3]); q.sv = int(p[4]); q.seed = uint(p[5]); q.gw = p[6]; q.NG = int(p[7]); q.known = p[8]; q.classes = p[9]; q.wrap = p[10] > 0; q.iw = p[13]; return q; }
inline int col(int x, thread const Par& P) { return P.wrap ? (x + 4 * P.W) % P.W : clamp(x, 0, P.W - 1); }
inline float dist(int2 p, int2 q, thread const Par& P, device const float* I, device const float* G, device const uchar* K, device const uchar* S, device const uchar* C, device const float* X, float best) {
  if (q.y < 3 || q.y >= P.H - 3 || (!P.wrap && (q.x < 3 || q.x >= P.W - 3))) return 1e9f; if (P.classes > 0 && C[p.y * P.W + p.x] != C[q.y * P.W + q.x]) return 1e9f; float s = 0; float n = 0; float extra = X[q.y * P.W + q.x];
  for (int y = -3; y <= 3; y++) { int py = clamp(p.y + y, 0, P.H - 1), qy = q.y + y;
    for (int x = -3; x <= 3; x++) { int a = py * P.W + col(p.x + x, P), b = qy * P.W + col(q.x + x, P); if (!S[b]) return 1e9f;
      float3 d = float3(I[3 * a] - I[3 * b], I[3 * a + 1] - I[3 * b + 1], I[3 * a + 2] - I[3 * b + 2]); float w = (K[a] ? P.known : 1.0f); float g = 0;
      for (int k = 0; k < P.NG; k++) { float e = G[P.NG * a + k] - G[P.NG * b + k]; g += e * e; }
      s += P.iw * w * dot(d, d) + P.gw * min(g, 4.0f) + (C[a] != C[b] ? P.classes : 0.0f); n += w; } if (s > best * 200) return 1e9f; }
  return s / n + extra;
}
kernel void match(device int* nn [[buffer(0)]], device float* bd [[buffer(1)]], device const int* on [[buffer(2)]], device const int* idx [[buffer(3)]], device const int* where [[buffer(4)]], device const float* I [[buffer(5)]],
                  device const float* G [[buffer(6)]], device const uchar* K [[buffer(7)]], device const uchar* S [[buffer(8)]], device const uchar* C [[buffer(9)]], device const float* par [[buffer(10)]], device const float* X [[buffer(11)]], uint i [[thread_position_in_grid]]) {
  Par P = read(par); int W = P.W, H = P.H, hop = P.hop, su = P.su, sv = P.sv; int2 p = int2(idx[i] % W, idx[i] / W); int2 b = int2(on[2 * i], on[2 * i + 1]);
  float d = dist(p, b, P, I, G, K, S, C, X, 1e9f);
  int2 o[4] = {int2(hop, 0), int2(-hop, 0), int2(0, hop), int2(0, -hop)};
  for (int k = 0; k < 4; k++) { int2 q = int2(col(p.x + o[k].x, P), p.y + o[k].y); if (q.y < 0 || q.y >= H) continue; int j = where[q.y * W + q.x]; if (j < 0) continue;
    int2 c = int2(col(on[2 * j] - o[k].x, P), on[2 * j + 1] - o[k].y); if (abs(c.y - p.y) > sv) continue; float e = dist(p, c, P, I, G, K, S, C, X, d); if (e < d) { d = e; b = c; } }
  uint h = hash(idx[i] * 9781u + P.seed * 6271u); int ru = su, rv = sv; bool fresh = d > 1e8f;
  for (int k = 0; k < (fresh ? 24 : 7); k++) { h = hash(h + k); int2 m = fresh ? p : b; int2 c = int2(m.x + int(h % uint(2 * ru + 1)) - ru, m.y + int((h >> 16) % uint(2 * rv + 1)) - rv); c.x = col(c.x, P); if (!fresh) { ru = max(1, ru / 3); rv = max(1, rv / 3); }
    if (abs(c.y - p.y) > sv) continue; float e = dist(p, c, P, I, G, K, S, C, X, d); if (e < d) { d = e; b = c; } }
  nn[2 * i] = b.x; nn[2 * i + 1] = b.y; bd[i] = d;
}
kernel void vote(device float* out [[buffer(0)]], device const int* nn [[buffer(1)]], device const float* bd [[buffer(2)]], device const int* idx [[buffer(3)]], device const int* where [[buffer(4)]], device const float* I [[buffer(5)]], device const float* par [[buffer(6)]], uint i [[thread_position_in_grid]]) {
  Par P = read(par); int W = P.W, H = P.H; float sharp = par[11]; int2 p = int2(idx[i] % W, idx[i] / W); float3 s = 0; float n = 1e-6f;
  for (int y = -3; y <= 3; y++) for (int x = -3; x <= 3; x++) { int2 q = int2(col(p.x + x, P), p.y + y); if (q.y < 0 || q.y >= H) continue; int j = where[q.y * W + q.x]; if (j < 0 || bd[j] > 1e8f) continue;
    int2 c = int2(col(nn[2 * j] - x, P), clamp(nn[2 * j + 1] - y, 0, H - 1)); float w = exp(-bd[j] / sharp) * exp(-(x * x + y * y) / par[12]) + 1e-5f; device const float* v = I + 3 * (c.y * W + c.x); s += w * float3(v[0], v[1], v[2]); n += w; }
  if (n < 2e-6f) { device const float* v = I + 3 * idx[i]; s = float3(v[0], v[1], v[2]); } else s /= n; out[3 * i] = s.x; out[3 * i + 1] = s.y; out[3 * i + 2] = s.z;
}
"""
B = lambda m: torch.tensor(np.ascontiguousarray(m), device=dev).reshape(-1).contiguous()


def fill(rgb, known, guide=None, classes=None, reach=(1 / 8, .07), levels=((32, 26), (16, 14), (8, 9), (4, 6), (2, 4), (1, 3)), wrap=True, source=None, guide_weight=5000.0, class_weight=9000.0,
         known_weight=3.0, first=None, seed=1, quiet=False, t0=None, lead=0, crisp=(18.0, 0.6), image_weight=1.0, even=0.0):
    t0 = t0 or time.time(); TH, TW = known.shape; sh = torch.mps.compile_shader(KERNEL)
    guide = np.zeros((TH, TW, 1), np.float32) if guide is None else guide.astype(np.float32); classes = np.zeros((TH, TW), np.uint8) if classes is None else classes; NG = guide.shape[-1]
    f0 = levels[0][0]; assert TH % f0 == 0 and TW % f0 == 0, (TH, TW, f0); source = known if source is None else source & known

    def shrink(m, f):
        return m.reshape(TH // f, f, TW // f, f, -1).mean((1, 3)).astype(np.float32)

    est, nn = None, None; tile = (lambda m: np.concatenate([m] * 3, 1)) if wrap else (lambda m: np.pad(m, ((0, 0), (m.shape[1], m.shape[1])) + ((0, 0),) * (m.ndim - 2)))
    for f, turns in levels:
        w, h = TW // f, TH // f; k = shrink(known.astype(np.float32), f)[..., 0]; im = shrink(rgb * known[..., None], f) / np.maximum(k, 1e-6)[..., None]; g = shrink(guide, f)
        cl = np.rint(shrink(classes.astype(np.float32), f)[..., 0]).astype(np.uint8); src = shrink(source.astype(np.float32), f)[..., 0] > (.5 if f > 1 else 0)
        kn = k > (.5 if f > 1 else 0); src &= kn; im[~kn] = 0; idx = np.flatnonzero(~kn).astype(np.int32); N = len(idx); wh = np.full(w * h, -1, np.int32); wh[idx] = np.arange(N)
        if not N: est = im; continue
        if est is None:                                                       # a smooth first guess
            if first is not None: im[~kn] = shrink(first.astype(np.float32), f)[~kn]
            else:
                e, m = im * kn[..., None], kn.astype(np.float32); empty = ~kn
                for one in np.unique(cl):                                     # (each class from its own: no water's blue on land)
                    in_ = cl == one; e1, m1 = e * in_[..., None], m * in_; e1, m1 = (e1, m1) if m1.any() else (e, m)
                    for sg in (2, 5, 12, 30, 90, 270):
                        b = cv2.GaussianBlur(tile(e1 * 1.0), (0, 0), sg)[:, w:2 * w]; bm = cv2.GaussianBlur(tile(m1), (0, 0), sg)[:, w:2 * w]; now = empty & in_ & (bm > .02); im[now] = (b / np.maximum(bm, 1e-6)[..., None])[now]; empty &= ~now
            rng = np.random.default_rng(seed); nn = np.stack([(idx % w + rng.integers(-max(1, w // 8), w // 8 + 1, N)) % w, np.clip(idx // w + rng.integers(-6, 7, N), 0, h - 1)], -1).astype(np.int32)
        else:
            up = cv2.resize(est, (w, h), interpolation=cv2.INTER_LINEAR); im[~kn] = up[~kn]
            yy, xx = idx // w, idx % w; j = pw[np.minimum(yy // 2, h // 2 - 1) * (w // 2) + xx // 2]; pp = np.where((j >= 0)[:, None], (nn[np.maximum(j, 0)] if len(nn) else 0) * 2 + np.stack([xx % 2, yy % 2], -1), np.stack([xx, yy], -1)); nn = pp.astype(np.int32)
        I, G, K, S, C, ix, whr = B(im), B(g), B(kn.astype(np.uint8)), B(src.astype(np.uint8)), B(cl), B(idx), B(wh); cur = B(nn); bd = torch.empty(N, device=dev)
        su, sv = max(4, int(w * reach[0])), max(4, int(h * reach[1])); par = lambda hop, sd, sharp=0, sp=0, iw=image_weight: torch.tensor([w, h, hop, su, sv, sd, guide_weight, NG, known_weight, class_weight, float(wrap), sharp, sp, iw], dtype=torch.float32, device=dev)
        blind = lead if f == levels[0][0] else 0; X = torch.zeros(w * h, device=dev); share = max(N / max(int(src.sum()), 1), 1.0); usual = 60.0
        if even and est is not None:                                          # the patches as they are, at this size
            o = torch.empty(N * 3, device=dev); sh.vote(o, cur, torch.zeros(N, device=dev), ix, whr, I, par(0, 0, 1.0, .3), threads=N); I = I.reshape(-1, 3); I[ix.long()] = o.reshape(-1, 3); I = I.reshape(-1).contiguous()
        for t in range(turns + blind):
            if even:
                at = cur.reshape(-1, 2).long(); used = torch.zeros(w * h, device=dev).index_add_(0, (at[:, 1].clamp(0, h - 1) * w + at[:, 0].clamp(0, w - 1)), torch.ones(N, device=dev)).reshape(1, 1, h, w)
                X = (torch.nn.functional.avg_pool2d(used, 5, 1, 2) / share - 1).clamp(0, 6).reshape(-1).contiguous() * even * usual
            for it, hop in enumerate((8, 4, 2, 1) if f >= 4 else (2, 1)):
                nx = torch.empty_like(cur); sh.match(nx, bd, cur, ix, whr, I, G, K, S, C, par(hop, t * 10 + it + f * 1000 + seed * 100000, iw=0 if t < blind else image_weight), X, threads=N); cur = nx
            o = torch.empty(N * 3, device=dev); good = bd[bd < 1e8]; sharp = (float(torch.quantile(good[:1000000], .5).item()) if len(good) else 100.) * .5 + 20; usual = 2 * (sharp - 20)
            sh.vote(o, cur, bd, ix, whr, I, par(0, 0, sharp, .15 if t < blind else crisp[1] if f <= 2 else crisp[0]), threads=N); I = I.reshape(-1, 3); I[ix.long()] = o.reshape(-1, 3); I = I.reshape(-1).contiguous()
        est = I.cpu().numpy().reshape(h, w, 3); nn = cur.cpu().numpy().reshape(-1, 2); pw = wh
        if not quiet: print(f"  1/{f}: {N / 1e3:.0f}k unknown, {time.time() - t0:.0f} s", flush=True)
    I = G = K = S = C = X = ix = whr = cur = nx = bd = o = at = used = None; torch.mps.empty_cache()          # (the GPU's share of the memory, gigabytes of it, back to the Mac)
    return est

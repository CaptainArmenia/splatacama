"""Surroundings from the photos, step 7: the surface's colours.

Every patch of the surface (surround_layout.py) takes its colours from one photo: one that sees it (nothing of the
surface, of the photo's own measured depth or of the site stands in between), sharply, from much the direction a
visitor would, and in colours like the other photos'. Neighbouring patches share a photo where they can (belief
propagation), exposures are evened (surround_tone.py), and the joins vanish in the gradients (a Poisson solve).
Waves move, so no two photos of the water agree: there a photo that differs isn't wrong, and changing photo costs more.

usage: tools/dap/.venv/bin/python tools/surround_paint.py <dir> [--width 8192]

Writes <dir>/paint.npz: rgb (rows x bearings, uint8), label (which photo; 255 none), and <dir>/paint.jpg
"""
import argparse, os, time
import cv2
import numpy as np
import scipy.fft
import torch
import surround_photos
from surround_photos import COMMON, P

ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--width", type=int, default=8192); ap.add_argument("--stereo", default="stereo_full")
ap.add_argument("--smooth", type=float, default=0.7); ap.add_argument("--out", default="paint_raw"); ap.add_argument("--eye", type=float, default=9.0)
ap.add_argument("--strict", type=float, default=0.0, help="metres: for the picture from above, nearer than this only what a photo's own depth puts right there, and steep photos first")
a = ap.parse_args(); dev = torch.device("mps"); t0 = time.time()
q = surround_photos.load(a.dir, a.stereo); names, R, C, J, W, H, F, s, nr, nb, r0, step = (getattr(q, k) for k in "names R C J W H F s nr nb r0 step".split()); I_, D_, N_, O_, surf, cam, gn = q.I, q.D, q.N, q.O, q.surf, q.cam, q.gain
ring = np.load(os.path.join(a.dir, "layout.npz"))["ring"]
TW, TH = a.width, a.width // 4; LW, LH, Q = TW // 8, TH // 8, 8
print(f"read {time.time() - t0:.0f} s", flush=True)
KERNEL = COMMON + """
kernel void place(device float* out [[buffer(0)]], device const float* ring [[buffer(1)]], device const float* Z [[buffer(2)]], device const float* par [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  int TW = int(par[8]), TH = int(par[9]), nb = int(par[5]), nr = int(par[4]); float x = (i % TW + 0.5f) / TW * nb, y = (i / TW + 0.5f) / TH * 1024.0f;   // a mesh vertex row k sits at k / 1024
  int x0 = int(x) % nb, x1 = (x0 + 1) % nb, y0 = min(int(y), 1023); float fx = x - floor(x), fy = y - y0;
  float g = mix(mix(ring[y0 * nb + x0], ring[y0 * nb + x1], fx), mix(ring[(y0 + 1) * nb + x0], ring[(y0 + 1) * nb + x1], fx), fy);
  float r = par[6] * exp(g * par[7]), az = x / nb * 2 * M_PI_F; g = clamp(g, 0.0f, nr - 1.01f); int i0 = int(g); float fi = g - i0;
  out[3 * i] = r * sin(az); out[3 * i + 1] = r * cos(az);
  out[3 * i + 2] = mix(mix(Z[i0 * nb + x0], Z[i0 * nb + x1], fx), mix(Z[(i0 + 1) * nb + x0], Z[(i0 + 1) * nb + x1], fx), fi);
}
// one patch in one photo: how much of it shows, how sharply, from which side, in which colour
kernel void look(device float* out [[buffer(0)]], device const float* pos [[buffer(1)]], device const float* cam [[buffer(2)]], device const float* Z [[buffer(3)]], device const float* D [[buffer(4)]],
                 device const float* N [[buffer(5)]], device const uchar* I [[buffer(6)]], device const float* gain [[buffer(7)]], device const float* par [[buffer(8)]], device const uchar* O [[buffer(9)]], uint i [[thread_position_in_grid]]) {
  int TW = int(par[8]), TH = int(par[9]), Q = int(par[10]), LW = TW / Q, J = int(par[3]), W = int(par[1]), H = int(par[2]); int j = i % J, cell = i / J; int cx = (cell % LW) * Q, cy = (cell / LW) * Q;
  float vis = 0; float3 col = 0; float2 uv; float dist = 1; 
  for (int k = 0; k < 5; k++) {
    int x = cx + (k == 0 ? Q / 2 : (k & 1 ? 1 : Q - 2)), y = cy + (k == 0 ? Q / 2 : (k > 2 ? 1 : Q - 2)); device const float* p = pos + 3 * (y * TW + x); float3 X = float3(p[0], p[1], p[2]);
    if (sees(X, j, cam, Z, D, N, O, par, uv, dist) > 0) { vis += 0.2f; device const uchar* c = I + 3 * ((j * H + int(uv.y)) * W + int(uv.x)); col += float3(c[0], c[1], c[2]) / 255.0f; }
  }
  device float* o = out + 5 * i; o[0] = 1e3f; o[1] = vis; o[2] = o[3] = o[4] = 0; if (vis < (par[14] > 0 ? 0.35f : 0.55f)) return;
  col /= vis * 5; for (int k = 0; k < 3; k++) o[2 + k] = enc(min(1.0f, lin(col[k]) * gain[3 * j + k]));
  int y0 = max(cy - Q / 2, 0), y1 = min(cy + Q + Q / 2, TH - 1); device const float* a0 = pos + 3 * ((cy + Q / 2) * TW + cx), *a1 = pos + 3 * ((cy + Q / 2) * TW + cx + Q - 1), *b0 = pos + 3 * (y0 * TW + cx + Q / 2), *b1 = pos + 3 * (y1 * TW + cx + Q / 2);
  device const float* q = cam + 12 * j; float3 C = float3(q[9], q[10], q[11]); float3 r0 = float3(q[0], q[1], q[2]), r1 = float3(q[3], q[4], q[5]), r2 = float3(q[6], q[7], q[8]); float2 g[4];
  for (int k = 0; k < 4; k++) { device const float* p = k == 0 ? a0 : k == 1 ? a1 : k == 2 ? b0 : b1; float3 A = float3(p[0], p[1], p[2]) - C; float zc = max(dot(r2, A), 0.5f); g[k] = par[0] * float2(dot(r0, A), dot(r1, A)) / zc; }
  float2 da = (g[1] - g[0]) / (Q - 1), db = (g[3] - g[2]) / (y1 - y0); float area = fabs(da.x * db.y - da.y * db.x);        // photo pixels to a texel
  device const float* m = pos + 3 * ((cy + Q / 2) * TW + cx + Q / 2); float3 X = float3(m[0], m[1], m[2]); float3 V = normalize(X - float3(0, 0, par[11])), L = normalize(X - C); float ang = acos(clamp(dot(V, L), -1.0f, 1.0f)) * 57.2958f;
  float2 e = min(uv, float2(W, H) - uv) / float2(W, H);
  if (par[12] > 0) { float up = max(0.01f, -L.z); ang = max(0.0f, 14.0f * log2(0.5f / min(up, 0.5f))); }   // steepness: each halving counts
  o[0] = 0.55f * max(0.0f, -log2(max(area, 1e-3f))) * 0.5f + (ang / 22) * (ang / 22) + 2.0f * (1 - vis) + 0.6f * max(0.0f, 0.06f - min(e.x, e.y)) / 0.06f;
}
kernel void fetch(device float* out [[buffer(0)]], device const float* pos [[buffer(1)]], device const float* cam [[buffer(2)]], device const float* Z [[buffer(3)]], device const float* D [[buffer(4)]],
                  device const float* N [[buffer(5)]], device const uchar* I [[buffer(6)]], device const float* gain [[buffer(7)]], device const float* par [[buffer(8)]], device const int* lab [[buffer(9)]], device const uchar* O [[buffer(10)]], uint i [[thread_position_in_grid]]) {
  device float* o = out + 4 * i; o[0] = o[1] = o[2] = 0; o[3] = 0; int j = lab[i]; if (j < 0) return; int W = int(par[1]), H = int(par[2]); float2 uv; float dist; float3 X = float3(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
  if (sees(X, j, cam, Z, D, N, O, par, uv, dist) == 0) return;
  uv -= 0.5f; int x = int(uv.x), y = int(uv.y); float fx = uv.x - x, fy = uv.y - y; device const uchar* p = I + 3 * ((j * H + y) * W + x);
  for (int k = 0; k < 3; k++) { float v = mix(mix(float(p[k]), float(p[3 + k]), fx), mix(float(p[3 * W + k]), float(p[3 * W + 3 + k]), fx), fy) / 255.0f; o[k] = enc(min(1.0f, lin(v) * gain[3 * j + k])); }
  o[3] = 1;
}
"""
sh = torch.mps.compile_shader(KERNEL)
par = torch.tensor([F, W, H, J, nr, nb, r0, step, TW, TH, Q, a.eye, a.strict, float(s["sea"]), 0, *map(float, s["lean"])], dtype=torch.float32, device=dev)
pos = torch.empty(TW * TH * 3, device=dev); sh.place(pos, P(ring), surf, par, threads=TW * TH)
res = torch.empty(LW * LH * J * 5, device=dev)
sh.look(res, pos, cam, surf, D_, N_, I_, gn, par, O_, threads=LW * LH * J)
res = res.reshape(LH, LW, J, 5); vis = res[..., 1] > .55; col = res[..., 2:]; cost = res[..., 0]
n = vis.sum(-1); print(f"looked {time.time() - t0:.0f} s; patches some photo sees: {(n > 0).float().mean().item():.0%}", flush=True)
# colours unlike the other photos': something passed, or sky showing past an edge
big = torch.where(vis[..., None], col, torch.full_like(col, float("nan"))).cpu().numpy()
with np.errstate(all="ignore"):
    import warnings; warnings.simplefilter("ignore"); med = np.nanmedian(big, 2)
dev_ = torch.tensor(np.nan_to_num(np.abs(big - med[:, :, None]).max(-1), nan=0), device=dev)
at_ = ring[((np.arange(LH) + .5) * Q / TH * 1024).astype(int)][:, ((np.arange(LW) + .5) * Q / TW * nb).astype(int)].astype(int); wet = torch.tensor(s["sea_mask"][at_, ((np.arange(LW) + .5) * Q / TW * nb).astype(int)[None]], device=dev)
# (waves differ from photo to photo. So on water it's not each patch that counts, but whether a photo's water is paler or darker all about there, and changing photo costs four times as much)
if wet.any():
    seen = (vis & (wet & (n > 2))[..., None]).float(); off = (col - torch.tensor(np.nan_to_num(med), device=dev, dtype=torch.float32)[:, :, None]) * seen[..., None]
    def about(x, ry=10, rx=20): return torch.nn.functional.avg_pool2d(torch.nn.functional.pad(torch.cat([x[..., -rx:], x, x[..., :rx]], -1), (0, 0, ry, ry)), (2 * ry + 1, 2 * rx + 1), stride=1)
    much = about(seen.permute(2, 0, 1)[:, None])[:, 0]; pale = torch.stack([(about(off[..., k].permute(2, 0, 1)[:, None])[:, 0] / much.clamp(min=1e-3)).abs() for k in range(3)]).amax(0).permute(1, 2, 0); dev_ = torch.where(wet[..., None], pale * 1.5, dev_)
cost = torch.where(vis, cost + torch.where((n > 2)[..., None], (dev_ / .12) ** 2, 0 * dev_).clamp(max=6), torch.full_like(cost, 12.0)); price = torch.where(wet, a.smooth * 4, a.smooth)[None]
h = cost.permute(2, 0, 1).contiguous(); none = (n == 0)[None]; h = torch.where(none, torch.zeros_like(h), h)
# belief propagation with a fixed price for changing photo
m = {k: torch.zeros_like(h) for k in "lrud"}
for it in range(70):
    tot = h + m["l"] + m["r"] + m["u"] + m["d"]; new = {}
    for k, back, dim, sft in (("l", "r", 2, 1), ("r", "l", 2, -1), ("u", "d", 1, 1), ("d", "u", 1, -1)):
        q = tot - m[back]; q = q - q.min(0, keepdim=True).values; q = torch.minimum(q, price); q = torch.roll(q, sft, dim)
        if dim == 1: q[:, 0 if sft == 1 else -1] = 0
        new[k] = 0.5 * q + 0.5 * m[k]
    m = new
tot = h + m["l"] + m["r"] + m["u"] + m["d"]; order = torch.where(vis.permute(2, 0, 1), tot, tot + 50)
lab = order.argmin(0); lab = torch.where(n > 0, lab, -torch.ones_like(lab)).cpu().numpy().astype(np.int32)
second = cost.permute(2, 0, 1).clone(); alt = []
for _ in range(3):
    b = second.argmin(0); alt.append(torch.where(second.gather(0, b[None])[0] < 11, b, -torch.ones_like(b)).cpu().numpy().astype(np.int32)); second.scatter_(0, b[None], 99.0)
w_ = wet.cpu().numpy(); print(f"photos used: {len(np.unique(lab[lab >= 0]))}; joins {(lab != np.roll(lab, 1, 1)).mean():.1%} of patches, {(lab != np.roll(lab, 1, 1))[w_].mean() if w_.any() else 0:.1%} of the water's; {time.time() - t0:.0f} s", flush=True)
grow = lambda q: np.repeat(np.repeat(q, Q, 0), Q, 1)


def fetch(l, par=par):
    o = torch.empty(TW * TH * 4, device=dev); sh.fetch(o, pos, cam, surf, D_, N_, I_, gn, par, torch.tensor(l.reshape(-1), device=dev).contiguous(), O_, threads=TW * TH); return o.cpu().numpy().reshape(TH, TW, 4)


full = grow(lab); o = fetch(full); rgb, ok = o[..., :3].copy(), o[..., 3] > 0; label = np.where(ok, full, -1)
for l in alt:                                                            # single texels the patch's photo doesn't show
    want = np.where(ok, -1, grow(l)); o = fetch(want.astype(np.int32)); t = o[..., 3] > 0; rgb[t] = o[t][:, :3]; label[t] = want[t]; ok |= t
# what only the edges of things in the photos show (rocks against the sky): better than a guess
par[14] = 1; res = torch.empty(LW * LH * J * 5, device=dev); sh.look(res, pos, cam, surf, D_, N_, I_, gn, par, O_, threads=LW * LH * J); res = res.reshape(LH, LW, J, 5); c2 = torch.where(res[..., 1] > .35, res[..., 0].clamp(max=50), torch.full_like(res[..., 0], 99.0)); before = ok.mean()
for _ in range(2):
    b = c2.argmin(-1, keepdim=True); l = torch.where(c2.gather(-1, b) < 90, b, -torch.ones_like(b))[..., 0].cpu().numpy().astype(np.int32); c2.scatter_(-1, b, 99.0); want = np.where(ok, -1, grow(l)); o = fetch(want.astype(np.int32), par); t = o[..., 3] > 0; rgb[t] = o[t][:, :3]; label[t] = want[t]; ok |= t
print(f"fetched {time.time() - t0:.0f} s; texels painted {before:.1%}, with what lies beside edges {ok.mean():.1%}", flush=True)
np.savez(os.path.join(a.dir, a.out + ".npz"), rgb=(rgb * 255).round().astype(np.uint8), label=np.where(label < 0, 255, label).astype(np.uint8))
cv2.imwrite(os.path.join(a.dir, a.out + ".jpg"), (rgb[..., ::-1] * 255).round().astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])

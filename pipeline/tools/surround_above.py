"""Surroundings from the photos: the land's second picture, as it looks from above.

The drone flew low (19 m at most). On the picture surround_paint.py makes, what stands up -- a bush, a rock -- is drawn
out behind itself along the photo's line of sight, which is right for an eye as low as the drone's and turns to brush
strokes for one looking down. The app fades to this picture as the eye rises over the photos' own angle.

What the ground looks like from straight above is known where a photo looked down on it steeply (surround_ortho.py) and,
in the middle, from the trained model (surround_top.py). Everywhere else its broad colours and heights are known, not its
detail: that is laid with small patches of the known ground (patchfill.py), picked for those colours and heights, and each used about as
often as the others. In three squares, each laid from the one before: 64 m each way at 3 cm, 140 m at 7 cm, 560 m at
27 cm. Beyond, and on steep faces, it is the first picture.

- Of an object (darker or greener than the ground around) only the near end counts for the broad colours, about as long
  as it is wide; the rest is its streak.
- The tracks (surround_tracks.py, marked in <dir>/tracks.json) are laid with the ground of the tracks.
- Houses, marked there too ({"name", "keep": [[east, north], ...]}), keep the first picture: they'd be lost.
- So do rocks in the sea that were built from their outlines (surround_stacks.py).
- Green on a tall rock face, a plant's before it, gives way to the bare rock's colour.
- Where no photo saw, the broad colours are the satellite's (sat.npz: carried over to the photos'), set right by how the
  two differ where the photos end; and the shore is dark rock (shore.npz). (Until 23 Dec 2026 it was the nearest seen
  colour: round Majada Tia Elsa, where few photos look away from the hut, that spread its red ground over 60 m of steppe.)

usage: tools/dap/.venv/bin/python tools/surround_above.py <dir>      -> <dir>/above.npz (rgb, rows and columns as paint.npz; eye: the first
picture, mended where no photo saw the ground well; rough: how much the ground varies over 6 to 12 cm, as a share of its
brightness), <dir>/above.jpg
"""
import argparse, json, os, time
import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
import patchfill, surround_tracks
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--fair", type=float, default=.3, help="sine of the angle from which a photo's view of the ground is as good as one from above"); ap.add_argument("--busy", type=float, default=1.3, help="how much a patch's contrast has to match"); ap.add_argument("--look", help="write the three squares there, to look at")
ap.add_argument("--core", type=float, default=64.0); ap.add_argument("--near", type=float, default=140.0); ap.add_argument("--far", type=float, default=560.0)
a = ap.parse_args(); t0 = time.time(); dev = torch.device("mps"); D = a.dir; N = 4096; say = lambda *t: print(*t, f"; {time.time() - t0:.0f} s", flush=True)
s = np.load(os.path.join(D, "surface.npz")); r = s["r"].astype(float); z, ground, seam = s["z"], s["ground"], s["sea_mask"]; nr, nb = z.shape; step = float(s["step"]); ring = np.load(os.path.join(D, "layout.npz"))["ring"]
pk = np.load(os.path.join(D, "paint.npz")); eye = pk["rgb"]; TH, TW = eye.shape[:2]; label = np.load(os.path.join(D, "paint_raw.npz"))["label"]; label = np.where(pk["filled"], 255, label); C = np.load(os.path.join(D, "cameras.npz"), allow_pickle=True)["C"].astype(np.float32); C = np.concatenate([C, np.zeros((256 - len(C), 3), np.float32)])
around = lambda m: np.concatenate([m, m[:, :4]], 1); inv = np.stack([np.interp(np.arange(nr), ring[:, c], np.arange(1025)) for c in range(nb)], 1).astype(np.float32); f32 = lambda m: m.astype(np.float32); lum = lambda m: m @ np.array([.3, .59, .11], np.float32); ramp = lambda v, a_, b_: np.clip((v - a_) / (b_ - a_), 0, 1)
W1 = np.ones((N, N), bool); START = r[0] + .4                             # (inside it the land has no first picture)
ORTHO = np.load(os.path.join(D, "ortho.npz"))
RUN = """
#include <metal_stdlib>
using namespace metal;
// how far a place lies behind the near end of the object it is part of, along the line from the photo's camera; and how wide the object is there
kernel void run(device float* out [[buffer(0)]], device const uchar* O [[buffer(1)]], device const float* way [[buffer(2)]], device const float* par [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  int N = int(par[0]); float reach = par[1], wide = par[2]; int gap = int(par[3]); out[2 * i] = out[2 * i + 1] = 0; if (!O[i]) return; float2 p = float2(i % N, i / N), u = float2(way[2 * i], way[2 * i + 1]), v = float2(-u.y, u.x);
  int miss = 0; float last = 0; for (int k = 1; k < reach; k++) { int2 q = int2(round(p + u * k)); if (q.x < 0 || q.y < 0 || q.x >= N || q.y >= N) break; if (O[q.y * N + q.x]) { last = k; miss = 0; } else if (++miss > gap) break; }
  float side = 1; for (int d = -1; d <= 1; d += 2) { miss = 0; float l = 0; for (int k = 1; k < wide; k++) { int2 q = int2(round(p + v * float(d * k))); if (q.x < 0 || q.y < 0 || q.x >= N || q.y >= N) break; if (O[q.y * N + q.x]) { l = k; miss = 0; } else if (++miss > 1) break; } side += l; }
  out[2 * i] = last; out[2 * i + 1] = side;
}
"""
sh = torch.mps.compile_shader(RUN)


def square(half, best=False):
    """The first picture and what's known of it on a square seen from above, north up; or (best) the aerial photo."""
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32); px = 2 * half / N; e = (xx + .5) * px - half; n = half - (yy + .5) * px; R = np.hypot(e, n); az = ((np.arctan2(e, n) % (2 * np.pi)) / (2 * np.pi)).astype(np.float32); gi = f32(np.log(np.maximum(R, r[0]) / r[0]) / step)
    row = cv2.remap(around(inv), az * nb, gi, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) / 1024; on = lambda im, mode=cv2.INTER_LINEAR: cv2.remap(around(im), f32((az * TW - .5).clip(0)), f32(row * TH - .5), mode, borderMode=cv2.BORDER_REPLICATE); of = lambda m: cv2.remap(around(f32(m)), az * nb, gi, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    im = f32(ORTHO[f"rgb_{half:g}"]) if best else f32(on(eye)) if half < 300 else f32(cv2.GaussianBlur(on(eye), (0, 0), .6))
    L = ORTHO[f"label_{half:g}"].astype(int) if best else on(label, cv2.INTER_NEAREST).astype(int); Z = of(z); cam = C[L]; dx, dy, dz = cam[..., 0] - e, cam[..., 1] - n, cam[..., 2] - Z; flat = np.hypot(dx, dy) + 1e-3
    gy, gx = np.gradient(cv2.GaussianBlur(Z, (0, 0), max(.35 / px, .6)), px); up = 1 / np.sqrt(1 + gx * gx + gy * gy); square_on = ORTHO[f"sine_{half:g}"] / np.float32(255) if best else np.where(L < 255, (dz - gx * dx + gy * dy) * up / np.hypot(flat, dz), 0); sea = of(seam) > .5
    return dict(half=half, px=px, R=R, e=e, n=n, im=im, seen=L < 255, usable=(L < 255) & ((R > START) | best) & ~sea, square_on=square_on, way=np.stack([dx / flat, -dy / flat], -1).astype(np.float32), tall=np.where(R > START, Z - of(ground), 0), sea=sea, Z=Z)


def drop(*names):                                                         # (a square and its pictures take gigabytes: what's done with goes)
    for k in names: globals().pop(k, None)
    torch.mps.empty_cache()


slim = lambda q: dict(half=q["half"], px=q["px"])


def soft(im, m, sg):
    """The mean of im where m, sg pixels round; and how much of it is known."""
    f = max(1, int(sg / 3)); q = np.concatenate([im * m[..., None], f32(m)[..., None]], -1); h = N // f; q = cv2.resize(f32(q), (h, h), interpolation=cv2.INTER_AREA) if f > 1 else f32(q); q = cv2.GaussianBlur(q, (0, 0), sg * h / N, borderType=cv2.BORDER_REPLICATE); q = cv2.resize(q, (N, N), interpolation=cv2.INTER_LINEAR) if f > 1 else q
    return q[..., :3] / np.maximum(q[..., 3:], 1e-6), q[..., 3]


def close(im, m, scales):
    """im where m; elsewhere the mean of what's nearest."""
    out = np.where(m[..., None], im, 0).astype(np.float32); got = m.copy()
    for sg in scales: c, w = soft(im, m, sg); now = ~got & (w > .06); out[now] = c[now]; got |= now
    if not got.all(): out[~got] = soft(im, m, scales[-1] * 4)[0][~got]
    return out


def streaks(q, wide, reach):
    """Where something stands on the ground, what of it is only its streak."""
    k = 2 if q["px"] < .05 else 1; M = N // k; small = lambda m, how=cv2.INTER_AREA: cv2.resize(m, (M, M), interpolation=how) if k > 1 else m; px, im = q["px"], q["im"]; m = q["usable"]
    for _ in range(4): c = soft(im, m, wide / px)[0]; d = im - c; dark = lum(d); green = d[..., 1] - .5 * (d[..., 0] + d[..., 2]); O = (dark < -13) | (green > 9); m = q["usable"] & ~O & ~(dark > 13)
    O &= q["usable"] & (q["tall"] < .5); O = small(cv2.morphologyEx(O.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.INTER_NEAREST) > 0; px *= k
    B = patchfill.B; res = torch.empty(M * M * 2, device=dev); sh.run(res, B(O.astype(np.uint8)), B(small(q["way"], cv2.INTER_NEAREST)), torch.tensor([M, reach / px, 4.0 / px, max(2, .25 / px)], dtype=torch.float32, device=dev), threads=M * M); res = res.cpu().numpy().reshape(M, M, 2) * px
    tail = O & (res[..., 0] > np.maximum(.45, .9 * res[..., 1])); tail = cv2.dilate(tail.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))); return cv2.resize(tail, (N, N), interpolation=cv2.INTER_NEAREST) > 0


def variety(q, low, known, road, where, size):
    """Where nothing is known but the broad colours: what the known ground varies by between `size` metres and a tenth of
    that, in pieces of it (turned any way, the tracks left out) from places of about the same colour."""
    k = 4; M = N // k; px = q["px"] * k; im = cv2.resize(f32(low), (M, M), interpolation=cv2.INTER_AREA); whole = cv2.resize(f32(known), (M, M), interpolation=cv2.INTER_AREA) > .99; src = whole & (cv2.resize(f32(road), (M, M), interpolation=cv2.INTER_AREA) < .05); want = cv2.resize(f32(where), (M, M), interpolation=cv2.INTER_AREA); rng = np.random.default_rng(5); sg = .6 * size / px
    w = f32(src); blur = lambda m, s_: cv2.GaussianBlur(m, (0, 0), s_, borderType=cv2.BORDER_REPLICATE); own = blur(im * w[..., None], sg) / np.maximum(blur(w, sg), 1e-3)[..., None]; rest = blur((im - own) * w[..., None], max(.05 * size / px, .6)); wide = blur(im, sg); m = int(np.ceil(size / px)); inside = cv2.distanceTransform(np.pad(whole, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1] > 1.05 * m
    ys, xs = np.nonzero(inside); assert len(ys) > 50, "too little known ground for variety"; out = np.zeros((M, M, 3), np.float32); sum_ = np.full((M, M), 1e-6, np.float32); gy, gx = np.mgrid[-m:m + 1, -m:m + 1].astype(np.float32); keep = np.exp(-6 * (gx * gx + gy * gy) / m ** 2); step_ = .75 * size / px
    for cy in np.arange(step_ / 2, M, step_):
        for cx in np.arange(step_ / 2, M, step_):
            y, x = int(np.clip(cy + rng.uniform(-.3, .3) * step_, m, M - m - 1)), int(np.clip(cx + rng.uniform(-.3, .3) * step_, m, M - m - 1)); part = (slice(y - m, y + m + 1), slice(x - m, x + m + 1))
            if want[part].max() < .05: continue
            j = rng.integers(0, len(ys), 60); j = j[np.argmin(np.abs(own[ys[j], xs[j]] - wide[y, x]).sum(1) + rng.uniform(0, 14, 60))]; c, s_ = np.cos(th_ := rng.uniform(0, 2 * np.pi)), np.sin(th_)
            piece = cv2.remap(rest, f32(xs[j] + c * gx - s_ * gy), f32(ys[j] + s_ * gx + c * gy), cv2.INTER_LINEAR); out[part] += piece * keep[..., None]; sum_[part] += keep
    return low + cv2.resize(out / np.maximum(sum_, .15)[..., None], (N, N), interpolation=cv2.INTER_LINEAR) * where[..., None]


def busy(im, ok, px, way=None):
    """How much the ground varies from spot to spot (12 to 24 cm apart, or 2 to 4 pixels), over a metre or so: log2 of
    it; and where that's known. A photo that grazed the ground shows it across its line of sight only (way)."""
    g = f32(lum(im)); yy, xx = np.mgrid[0:N, 0:N].astype(np.float32); ok = f32(ok); tot = np.zeros((N, N), np.float32); n_ = tot.copy(); d0 = max(.12 / px, 2)
    for u, v in ([(1, 0), (0, 1), (.71, .71), (.71, -.71)] if way is None else [(-way[..., 1], way[..., 0])]):
        for o in (d0 / 2, d0): at_ = lambda m, k: cv2.remap(m, f32(xx + k * o * u), f32(yy + k * o * v), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); w = f32((at_(ok, 1) > .99) & (at_(ok, -1) > .99)); tot += w * np.minimum((at_(g, 1) - at_(g, -1)) ** 2, 3600); n_ += w
    m = cv2.GaussianBlur(np.minimum(n_, 1), (0, 0), 6.5 * d0); return np.log2(np.sqrt(cv2.GaussianBlur(tot, (0, 0), 6.5 * d0) / np.maximum(cv2.GaussianBlur(n_, (0, 0), 6.5 * d0), 1e-3)) + 3), m


def lay(q, known, low, road, tall, reach, over, levels, name, source=None):
    """The picture `low` (its known part as it is) with the detail of the known ground, out to `reach` metres; `over` metres is what's meant by broad colours."""
    known = known & ((road < .02) | (road > .9)); sg = over / q["px"]; broad = soft(low, W1, sg)[0]; own = soft(low, known, sg)[0]; broad = np.where(known[..., None], own, broad); todo = ~known & (q["R"] < reach); src = known & ~q["sea"] & ((road < .02) | (road > .98)) & (W1 if source is None else source)
    e1, w1 = busy(low, known, q["px"]); e2, w2 = busy(q["im"], q["usable"] & ~q["tail"], q["px"], q["way"]); e = np.where(known & (w1 > .2), e1, e2 + .3); e = close(np.repeat(e[..., None], 3, 2), np.where(known, w1, w2) > .2, [m / q["px"] * q["half"] / 64 for m in (.6, 2, 6)])[..., 0]; new = todo & (road < .1); print(f"  contrast wanted {2 ** np.median(e[new]):.0f}, known ground's {2 ** np.median(e[src]):.0f}", end="")
    guide = np.stack([lum(broad) / 26, (broad[..., 0] - broad[..., 1]) * 1.7 / 26, (broad[..., 1] - broad[..., 2]) * 1.7 / 26, tall * 1.6 + road * 6, e * a.busy], -1)
    out = patchfill.fill(low, ~todo, guide, reach=(1, 1), levels=levels, wrap=False, source=src, first=low, quiet=True, t0=t0, lead=10, guide_weight=1500.0, crisp=(8.0, .5), even=1.0); out = np.where(todo[..., None], out, low)
    # ground of another colour can stand in for a colour the known ground hardly has: its broad colours are set right
    out = np.where(todo[..., None], out + np.clip(soft(low, W1, 3.5 * sg)[0] - soft(out, W1, 3.5 * sg)[0], -45, 45), out).clip(0, 255); say(f"  {name}: {todo.mean():.0%} laid from {src.mean():.0%}, contrast there {2 ** np.median(busy(out, W1, q['px'])[0][new]):.0f}"); return out


def back(im, half, mode=cv2.INTER_LINEAR):
    """A square's picture on the land's own rows and bearings."""
    return cv2.remap(im, f32((E + half) / (2 * half) * N - .5), f32((half - No) / (2 * half) * N - .5), mode, borderMode=cv2.BORDER_REPLICATE)


def within(big, small, im):
    """A square's picture in the next one's frame; and where that is."""
    k = int(round(N * small["half"] / big["half"])); o = (N - k) // 2; sub = (slice(o, o + k),) * 2; m = np.zeros((N, N), bool); m[sub] = True; out = np.zeros((N, N) + im.shape[2:], np.float32); out[sub] = cv2.resize(f32(im), (k, k), interpolation=cv2.INTER_AREA); return out, m


x_, y_ = np.meshgrid(f32((np.arange(TW) + .5) / TW * nb), f32((np.arange(TH) + .5) / TH * 1024)); at = cv2.remap(around(ring), x_, y_, cv2.INTER_LINEAR); Rt = np.exp(np.interp(at, np.arange(nr), np.log(r))); bz = x_ / nb * 2 * np.pi; E, No = Rt * np.sin(bz), Rt * np.cos(bz)
Q, A, A1, B = square(a.core, True), square(a.near, True), square(a.near), square(a.far); marks = os.path.join(D, "tracks.json"); marks = json.load(open(marks)) if os.path.exists(marks) else []; shapes = [t for t in marks if "keep" in t]; marks = [t for t in marks if "p" in t]; lines = surround_tracks.trace(B["im"], B["usable"], a.far, marks); widths = [t["w"] for t in marks]; say(f"{len(lines)} tracks")
LEVELS = ((8, 16), (4, 10), (2, 5), (1, 2)); opened = lambda m, k: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8)) > 0


SAT = np.load(p_) if os.path.exists(p_ := os.path.join(D, "sat.npz")) else None
SAT_LAND = None if SAT is None else SAT["rgb"]
if SAT is not None and os.path.exists(p_ := os.path.join(D, "shore.npz")):          # land by the water as the ground 10 m farther inland: the satellite's surf reaches over the shore and left a pale rim there
    q_ = np.load(p_); t_ = SAT["rgb"]; st_ = float(q_["step"]); k_ = int(round((float(q_["half"]) - float(SAT["half"])) / st_)); w_ = q_["water"][k_:k_ + len(t_), k_:k_ + len(t_)] > .5
    if w_.shape == t_.shape[:2] and w_.any() and not w_.all():
        far_ = cv2.distanceTransform(np.uint8(~w_), cv2.DIST_L2, 5) * st_ >= 10
        if far_.any(): i_, j_ = distance_transform_edt(~far_, return_distances=False, return_indices=True); SAT_LAND = t_[i_, j_]


def beyond(q, k, scales, near):
    """The ground's broad colours from what the photos show of it, k; farther than some `near` metres from that, the satellite's."""
    if SAT is None: return close(q["im"], k, scales)
    hf = float(SAT["half"]); t = SAT["rgb"]; n_ = t.shape[0]; o = int(max((hf - q["half"]) / (2 * hf) * n_ - 4, 0)); at_ = lambda t: cv2.remap(cv2.GaussianBlur(f32(t[o:n_ - o, o:n_ - o]), (0, 0), 1.2), f32((q["e"] + hf) / (2 * hf) * (n_ - 2 * o) - .5), f32((hf - q["n"]) / (2 * hf) * (n_ - 2 * o) - .5), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); hf *= 1 - 2 * o / n_; S = np.where(q["sea"][..., None], at_(SAT["rgb"]), at_(SAT_LAND))
    way = cv2.distanceTransform(np.uint8(cv2.blur(f32(k), (9, 9)) < .5), cv2.DIST_L2, 5) * q["px"]; return S + close(q["im"] - S, k, scales) * np.exp(-(way / near) ** 2)[..., None]


def ground_of(q, wide, reach, scales, near=14.0):
    """The broad colours of the ground, tracks and all; how much each pixel is track; and what the photos saw as from above."""
    plain, road = surround_tracks.draw(q["im"], q["usable"], q["half"], lines, widths, plain=True); tail = streaks(q, wide, reach) & (road < .3); q["tail"] = tail; ok = q["usable"] & ~tail & (road < .1); up = q["tall"] > .5; low = beyond(q, ok & ~up, [m / q["px"] for m in scales], near).clip(0, 255); rock = close(q["im"], ok & up, [m / q["px"] for m in scales]) if (ok & up).sum() > 500 else low; low = np.where((up & ~q["sea"])[..., None], rock, low); return low * (1 - road[..., None]) + plain * road[..., None], road, opened(q["usable"] & (q["square_on"] > a.fair) & ~tail, 15), tail


# the core: what the model shows from above, its pinholes closed, in the photos' colours
low, road, good, tail = ground_of(Q, 3.5, 14.0, (.3, .8, 2.5, 9)); tp = np.load(os.path.join(D, "top.npz")); th = float(tp["half"]); tn = tp["rgb"].shape[0]; tm = 2 * th / tn; w = f32(1 - tp["clear"] / 255.0); rgb = tp["rgb"].astype(np.float32); top = np.where(w[..., None] > .45, rgb, 0); got = w > .45
for sg in (.8, 1.6, 3.2, 6.4, 12): c = cv2.GaussianBlur(rgb * w[..., None], (0, 0), sg); m = cv2.GaussianBlur(w, (0, 0), sg); now = ~got & (m > .3); top[now] = (c / np.maximum(m, 1e-6)[..., None])[now]; got |= now
on = lambda m: cv2.remap(f32(m), f32((Q["e"] + th) / tm - .5), f32((th - Q["n"]) / tm - .5), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0); cover = on(cv2.GaussianBlur(np.minimum(w * 1.2, 1), (0, 0), .14 / tm)); high = on(np.where(w > .4, tp["high"], 0)); top = on(top); clear = (cover > .62) & (Q["R"] < th - 2)
both = clear & Q["usable"] & (Q["square_on"] > .18) & ~tail; c1, m1 = soft(top, both, 1.0 / Q["px"]); c2, _ = soft(Q["im"], both, 1.0 / Q["px"]); m = both & (m1 > .3) & (np.random.default_rng(1).random((N, N)) < .02); assert m.sum() > 300, "the model from above and the photos share too little ground"
for k in range(3): u, v = c1[..., k][m], c2[..., k][m]; g = np.clip(np.std(v) / np.std(u), .8, 1.35); top[..., k] = (top[..., k] * g + np.median(v) - g * np.median(u)).clip(0, 255); print(f"  the model's {'red green blue'.split()[k]} times {g:.2f}, {np.median(v) - g * np.median(u):+.0f}", end="")
clear &= road < .02; known = good | clear; low = np.where(good[..., None], Q["im"], np.where(clear[..., None], top, low))
tall = cv2.GaussianBlur(f32(np.where((clear & ~good) | (Q["R"] < START), np.clip(high, 0, 2), np.clip(Q["tall"], 0, 2))), (0, 0), .2 / Q["px"]); say(f"  core: {good.mean():.0%} seen from above by the photos, {clear.mean():.0%} by the model"); core = lay(Q, known & (Q["R"] < a.core), low, road, tall, a.core, .3, LEVELS, "core"); core_road = road
Q = slim(Q); drop("top", "got", "cover", "high", "clear", "both", "c1", "m1", "c2", "known", "rgb", "tp", "good", "tail", "tall", "low", "road", "m", "w", "u", "v", "c")
# the next one round it, laid from it
low, road, good, tail = ground_of(A, 3.5, 14.0, (.45, 1.2, 4, 14)); c, _ = within(A, Q, core); m = A["R"] < a.core - 2; low = np.where(m[..., None], c, np.where(good[..., None], A["im"], low)); road = np.where(m, within(A, Q, core_road)[0], road); tall = cv2.GaussianBlur(f32(np.clip(A["tall"], 0, 2)), (0, 0), .35 / A["px"])
unseen = 1 - np.clip(1.6 * soft(A["im"], (A["usable"] & ~tail) | m, 2.5 / A["px"])[1], 0, 1); low = variety(A, low, m, road, unseen * (road < .1), 9.0); near = lay(A, m | good, low, road, tall, a.near - 1, .6, LEVELS, "near"); near_road = road; A = slim(A); drop("good", "tail", "tall", "low", "road", "unseen", "m", "c")
# and the wide one
low, road, good, tail = ground_of(B, 11.0, 40.0, (1.6, 5, 16, 60), 30.0); on = lambda m, hf: cv2.remap(m, f32((B["e"] + hf) / (2 * hf) * m.shape[1] - .5), f32((hf - B["n"]) / (2 * hf) * m.shape[0] - .5), cv2.INTER_LINEAR); off = (road < .1)[..., None]; rocky = np.zeros((N, N), np.float32)
unseen = 1 - np.clip(1.6 * soft(B["im"], B["usable"] & ~tail & off[..., 0], 5 / B["px"])[1], 0, 1)[..., None]                               # (what no photo saw, a few metres round)
if os.path.exists(os.path.join(D, "shore.npz")):
    q_ = np.load(os.path.join(D, "shore.npz")); hf = float(q_["half"]); dry = cv2.distanceTransform((q_["water"] < .5).astype(np.uint8), cv2.DIST_L2, 5) * float(q_["step"]); isle = cv2.connectedComponentsWithStats((q_["water"] < .5).astype(np.uint8), connectivity=8); isle = f32(isle[2][isle[1], cv2.CC_STAT_AREA] < 9000 / float(q_["step"]) ** 2)
    rocky = np.clip(np.maximum(np.maximum(1.5 * on(q_["rock"], hf), 1.3 * on(isle, hf)), np.clip((11 - on(f32(dry), hf)) / 7, 0, 1)), 0, 1) * ~B["sea"] * unseen[..., 0]; g_ = lum(A1["im"]); stone = np.median(A1["im"][A1["usable"] & (A1["tall"] > .8) & (g_ > 45) & (g_ < 105)], 0); low = low * (1 - rocky[..., None]) + (stone * 1.05) * rocky[..., None]; print("  rock", stone.round(), f"on {rocky.mean():.1%}")
low = np.where(off, soft(low, W1, 2.0 / B["px"])[0], low); c, _ = within(B, A, near); m = B["R"] < a.near - 6; low = np.where((m | B["sea"])[..., None], np.where(m[..., None], c, B["im"]), low); road = np.where(m, within(B, A, near_road)[0], road)
tall = cv2.GaussianBlur(f32(np.maximum(np.clip(B["tall"], 0, 2), .9 * rocky)), (0, 0), 1.2 / B["px"]); low = variety(B, low, m, road, unseen[..., 0] * ~B["sea"] * (1 - rocky) * (road < .1), 34.0); lines_ = low; far = lay(B, m | B["sea"], low, road, tall, a.far * 1.5, 2.2, LEVELS, "far", source=m)
w = (road * ~m)[..., None]; fine = cv2.GaussianBlur(f32(np.random.default_rng(3).normal(size=(N, N, 1))), (0, 0), 1.0)[..., None] * 16; far = far * (1 - w) + (lines_ + fine).clip(0, 255) * w          # (tracks are too thin for patches of this size)
B = slim(B); drop("low", "lines_", "fine", "good", "tail", "tall", "road", "unseen", "rocky", "off", "m", "c", "w", "dry", "isle", "g_", "q_", "ORTHO", "W1_")
# all on the land's rows and bearings; steep faces, the sea and what lies beyond keep the first picture
w0 = ramp(Rt, a.core - 3, a.core - 12)[..., None]; w1 = ramp(Rt, a.near - 8, a.near - 30)[..., None]; w2 = ramp(Rt, a.far - 20, a.far - 150)[..., None]; out = back(core, a.core) * w0 + (back(near, a.near) * w1 + back(far, a.far) * (1 - w1)) * (1 - w0); out = out * w2 + eye * (1 - w2)
sl = cv2.GaussianBlur(z, (0, 0), 1.2); sl = cv2.remap(around(f32(np.hypot(np.gradient(sl, axis=0) / (r[:, None] * step), np.gradient(sl, axis=1) / (r[:, None] * 2 * np.pi / nb)))), x_, f32(at), cv2.INTER_LINEAR); keep = ramp(sl, .55, 1.05) * ramp(back(f32(A1["square_on"]), a.near), .16, .28); keep = cv2.GaussianBlur(f32(keep * (Rt < a.near - 5)), (0, 0), 3); keep = np.maximum(keep, f32(pk["sea"])); houses = np.zeros((N, N), np.uint8)
if "stacks" in s: keep = np.maximum(keep, cv2.remap(around(f32(s["stacks"] > .25)), x_, f32(at), cv2.INTER_LINEAR))          # (rocks in the sea, built from their outlines: they have one colour all round)
wipe = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../scenes.json"))).get(os.path.basename(os.path.normpath(D)), {}).get("ridge", {}).get("wipe"); hand = np.zeros((TH, TW), np.float32)          # (nor the end of a headland built by hand, where the satellite has sea: surround_ridge.py)
if wipe: bz_ = (np.arange(TW) + .5) / TW * 360; hand = f32((ramp(bz_, wipe[0] - .7, wipe[0] + .7) * ramp(bz_, wipe[1] + .7, wipe[1] - .7))[None] * ramp(Rt, wipe[2] - 2, wipe[2] + 2) * ramp(Rt, wipe[3] + 10, wipe[3])) * ~pk["sea"]; keep = np.maximum(keep, hand)
for t in shapes: cv2.fillPoly(houses, [np.round(np.stack([(np.array(t["keep"])[:, 0] + a.far) / B["px"], (a.far - np.array(t["keep"])[:, 1]) / B["px"]], 1)).astype(np.int32)], 1)
keep = np.maximum(keep, back(cv2.GaussianBlur(f32(houses), (0, 0), 6 / B["px"]), a.far))[..., None]; out = out * (1 - keep) + eye * keep
# the eye-level picture takes this one where it has nothing better: out of every photo's sight, and close by where a photo only grazed the ground (seen from beside, that's a smear)
# (what no photo shows but lies in plain sight of the site keeps, from some 60 to 95 m on, what surround_finish.py laid there: plants as they look from the side. In this picture's broad colours, so that nothing changes tone as one rises)
gone = (label == 255) & ~pk["sea"]; w3 = np.concatenate([gone[:, -64:], gone, gone[:, :64]], 1).astype(np.uint8); hid = ramp(cv2.distanceTransform(w3, cv2.DIST_L2, 5)[:, 64:-64], 3, 12) * w2[..., 0] * (1 - hand)
up_ = (z - (np.median(z[:8]) + 4.0)) / r[:, None]; sunk = (np.maximum.accumulate(up_, 0) - up_) * r[:, None]; sunk = cv2.GaussianBlur(np.concatenate([sunk[:, -8:], sunk, sunk[:, :8]], 1).astype(np.float32), (0, 0), 1.5)[:, 8:-8]; aside = np.maximum(ramp(cv2.remap(around(f32(sunk)), x_, f32(at), cv2.INTER_LINEAR), .4, 2.0), ramp(Rt, 95, 60))          # (metres under the line of sight from 4 m over the centre)
def broad_(im, w): k = 8; q = cv2.resize(np.concatenate([f32(im) * w[..., None], w[..., None]], -1), (TW // k, TH // k), interpolation=cv2.INTER_AREA); q = np.concatenate([q[:, -32:], q, q[:, :32]], 1); q = cv2.GaussianBlur(q, (0, 0), 6, sigmaY=3, borderType=cv2.BORDER_REPLICATE)[:, 32:-32]; return cv2.resize(q[..., :3] / np.maximum(q[..., 3:], 1e-4), (TW, TH), interpolation=cv2.INTER_LINEAR)
w_ = f32(hid); eye = f32(eye) + np.clip(broad_(out, w_) - broad_(eye, w_), -45, 45) * w_[..., None]; # (... nor what is drawn out into streaks over a degree or two: plants the photos saw from low down, copied up a slope)
l_ = cv2.GaussianBlur(f32(lum(f32(eye))), (0, 0), .8); l_ = np.concatenate([l_[:, -128:], l_, l_[:, :128]], 1); gx_, gy_ = (cv2.blur(np.abs(np.gradient(l_, axis=k)), (65, 41))[:, 128:-128] for k in (1, 0)); drawn = cv2.GaussianBlur(f32(ramp(gx_ / np.maximum(gy_, .6), 1.6, 2.3)), (0, 0), 14); aside = np.maximum(aside, drawn)
if "blank" in pk: aside = np.maximum(aside, cv2.GaussianBlur(f32(pk["blank"]), (0, 0), 10))          # (nor where the photos show no land like it: surround_finish.py)
hid = hid * aside; print(f"  no photo shows {gone.mean():.0%} of it; {(w_ * (1 - aside)).mean():.0%} lies in plain sight and keeps its own; streaks on {(w_ * drawn).mean():.0%}")
tail = streaks(A1, 3.5, 14.0) & (near_road < .3); grazed = np.maximum(1 - ramp(back(f32(A1["square_on"]), a.near), .07, .15), back(f32(tail), a.near)) * ramp(Rt, 95, 60); m = np.maximum(hid, grazed) * ~pk["sea"] * (1 - hand); m = cv2.GaussianBlur(np.concatenate([m[:, -64:], m, m[:, :64]], 1).astype(np.float32), (0, 0), 3)[:, 64:-64, None]; first = (eye * (1 - m) + out * m).clip(0, 255).round().astype(np.uint8); print(f"  of the eye-level picture {m.mean():.0%} is taken from this one", flush=True)
# no plant grows down a tall rock face: green there is that of one that stood before it or on its ledge, drawn down the rock. The face takes the colour of the bare rock about it
def bare(im):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(1.4 / A1["px"]) | 1,) * 2); Z = A1["Z"]; gy, gx = np.gradient(cv2.GaussianBlur(Z, (0, 0), .12 / A1["px"]), A1["px"]); face = (cv2.dilate(Z, k) - cv2.erode(Z, k) > 2.2) & (np.hypot(gx, gy) > .9) & (A1["R"] > START) & ~A1["sea"]
    pic = f32(cv2.remap(around(im), f32((np.arctan2(A1["e"], A1["n"]) % (2 * np.pi)) / (2 * np.pi) * TW - .5).clip(0), f32(cv2.remap(around(inv), f32((np.arctan2(A1["e"], A1["n"]) % (2 * np.pi)) / (2 * np.pi) * nb), f32(np.log(np.maximum(A1["R"], r[0]) / r[0]) / step), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) / 1024 * TH - .5), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    green = lambda m: m[..., 1] - .5 * (m[..., 0] + m[..., 2]); stone = face & (green(pic) < 2.5) & (lum(pic) < 150); tone = close(pic, cv2.erode(f32(stone), np.ones((3, 3))) > 0, [m / A1["px"] for m in (.5, 1.2, 3, 8)]); w = back(cv2.GaussianBlur(cv2.dilate(f32(face), np.ones((5, 5))), (0, 0), 1.5), a.near) * (Rt < a.near - 5)
    l_ = f32(lum(f32(im))); even = cv2.GaussianBlur(l_, (0, 0), 9); m = (w * ramp(cv2.GaussianBlur(f32(green(f32(im))), (0, 0), 3), 2, 7))[..., None]; return f32(im) * (1 - m) + back(tone, a.near) * np.clip(l_ / np.maximum(even, 12), .5, 1.7)[..., None] * m, float(m.mean()), float(face.mean())


first, m_, f_ = bare(first); first = first.clip(0, 255).round().astype(np.uint8); out = bare(out)[0]; print(f"  tall faces {f_:.2%} of the near square; green taken off {m_:.2%} of the picture", flush=True)
rough = lambda im, q: f32((2 ** busy(im, W1, q["px"])[0] - 3) / 1.41 / np.maximum(soft(im, W1, .8 / q["px"])[0].mean(-1), 20)); rough = cv2.resize(back(rough(core, Q), a.core) * w0[..., 0] + back(rough(near, A), a.near) * (1 - w0[..., 0]), (TW // 8, TH // 8), interpolation=cv2.INTER_AREA)
out = out.clip(0, 255).round().astype(np.uint8); np.savez(os.path.join(D, "above.npz"), rgb=out, eye=first, rough=rough); cv2.imwrite(os.path.join(D, "eye.jpg"), first[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92]); cv2.imwrite(os.path.join(D, "above.jpg"), out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92]); print(f"done {time.time() - t0:.0f} s")
if a.look: np.savez(a.look, core=core.astype(np.uint8), near=near.astype(np.uint8), far=far.astype(np.uint8))

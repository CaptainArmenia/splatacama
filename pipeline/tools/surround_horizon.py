"""Surroundings from the photos, step 8c: the far land and sea put right, after surround_sky.py.

What no photo saw out there had been filled by copying whatever was next to it: burnt white water out to the horizon, sea on
hills, grain that stood up as towers on a far slope (a row of the picture is tens of metres of ground there). From 600 m on:

- What is photographed stays, except spots that can't be right beside the rest at that distance: a town's roofs on an island,
  sea on land, white in the far sea.
- Colour out there is the ground's own, going over to the sky's with distance: colour = near * exp(-d/D) + sky * (1 - exp(-d/D)).
  near and D are fitted to the photographed far land, and to the sea by itself. What no photo saw is that, plus what the photographed
  land (or water) nearest to it differs from it; land also with the light and shade of its slopes under that day's sun.
- The far sea is even: photos differ in tone, and their edges showed as patches. Its waves stay, weaker.
- What is drawn above the water is land: the picture's water climbed the cliffs' feet. And joins between two photos in the sky go.
- The picture from above and the one at eye level (surround_above.py) take all this from 540 m on, without laying the near ground again.

usage: tools/dap/.venv/bin/python tools/surround_horizon.py <dir> [--sun bearing,elevation] [--check <jpg>]
changes <dir>/above.npz; <dir>/paint.npz gets the result as `far` (rgb stays surround_sky.py's, so both can run again)
"""
import argparse, os
import cv2
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--sun", default="0,50"); ap.add_argument("--check"); a = ap.parse_args(); D = a.dir
s = dict(np.load(os.path.join(D, "surface.npz"))); r = s["r"].astype(np.float32); nr, nb = s["z"].shape; ring = np.load(os.path.join(D, "layout.npz"))["ring"]
pk = dict(np.load(os.path.join(D, "paint.npz"))); TH, TW = pk["rgb"].shape[:2]
gx, gy = np.meshgrid((np.arange(TW) + .5) / TW * nb, (np.arange(TH) + .5) / TH * 1024); at = cv2.remap(np.concatenate([ring, ring[:, :2]], 1).astype(np.float32), gx.astype(np.float32), gy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
dist = np.exp(np.interp(at, np.arange(nr), np.log(r))).astype(np.float32)
y0 = int(np.flatnonzero((dist > 500).any(1))[0]); d, at, gx = dist[y0:], at[y0:], gx[y0:]; rgb = pk["rgb"][y0:].astype(np.float32); sea = pk["sea"][y0:]; H = len(d); deg = TW / 360
dome = pk["dome"][y0:] / 255. if "dome" in pk else np.clip(np.abs(rgb - pk["rgb0"][y0:]).max(-1) / 6, 0, 1)
known = ((~pk["filled"][y0:]) | (dome > .5)) & (d > 450)

# water is what is drawn as water: where the mesh already rises from it, the picture had water climb the foot of the cliffs
laid = os.path.join(D, "mesh.npz"); high = None
if os.path.exists(laid):
    laid = np.load(laid); k, left = laid["k"], laid["left"].astype(int); M, C = len(k) - 1, k.shape[1]; k = np.concatenate([k, k[:, :1]], 1); own_ = np.concatenate([np.zeros((C, 1), int), left.cumsum(1)], 1); next_ = np.arange(2 * M + 1) - own_; j_ = np.arange(C + 1) * nb // C % nb
    i_ = np.stack([np.interp(k[:, c], np.arange(1025), ring[:, j_[c]]) for c in range(C + 1)], 1); vz = np.stack([np.interp(i_[:, c], np.arange(nr), s["z"][:, j_[c]]) for c in range(C + 1)], 1); vr = np.exp(np.interp(i_, np.arange(nr), np.log(r))); wet = np.argwhere(s["sea_mask"] & (r[:, None] > 100) & (r[:, None] < 20000))
    if len(wet) > 500:
        # (the sea's level: a plane that may lean, pirca2-04 by 0.6 degrees, bent by the earth's roundness)
        wet = wet[np.random.default_rng(0).choice(len(wet), min(len(wet), 60000), replace=False)]; e_ = r[wet[:, 0]].astype(float); t_ = wet[:, 1] / nb * 2 * np.pi; A_ = np.stack([np.ones(len(e_)), e_ * np.sin(t_), e_ * np.cos(t_), e_ ** 2], 1); y_ = s["z"][wet[:, 0], wet[:, 1]].astype(float); w_ = 1 / np.maximum(e_, 300)
        for _ in range(6): sol = np.linalg.lstsq(A_ * w_[:, None], y_ * w_, rcond=None)[0]; miss = np.abs(A_ @ sol - y_); w_ = 1 / np.maximum(e_, 300) / np.maximum(miss / (.3 + e_ * 1e-4), 1)
        print(f"the sea leans {np.degrees(np.hypot(sol[1], sol[2])):.2f} degrees, off its plane by {np.median(miss):.2f} m, {np.quantile(miss / e_, .95) * 57.3:.3f} degrees at worst", end="; "); high = np.zeros((H, TW), np.float32); ky = (np.arange(y0, TH) + .5) / TH * 1024
        for x in range(TW):
            f = (x + .5) / TW * C; c = int(f); f -= c; a_, b_ = own_[c], next_[c]; v_ = k[a_, c] * (1 - f) + k[b_, c + 1] * f; h_ = np.interp(ky, v_, vz[a_, c] * (1 - f) + vz[b_, c + 1] * f); e_ = np.interp(ky, v_, vr[a_, c] * (1 - f) + vr[b_, c + 1] * f); t_ = (x + .5) / TW * 2 * np.pi; high[:, x] = h_ - (sol[0] + e_ * (np.sin(t_) * sol[1] + np.cos(t_) * sol[2]) + e_ ** 2 * sol[3])
        dry = sea & (d > 600) & (high > 1 + d * 2e-4); sea = sea & ~dry; known &= ~dry
wrap = lambda m, n: np.concatenate([m[:, -n:], m, m[:, :n]], 1)


def blur(m, sx, sy):
    """Gaussian, round the compass; wide ones on a coarser grid."""
    f = 2 ** int(np.log2(max(sx / 6, 1))); n = TW // f; q = cv2.resize(m.astype(np.float32), (n, H), interpolation=cv2.INTER_AREA) if f > 1 else m.astype(np.float32); k = min(n, int(4 * sx / f) + 2)
    q = cv2.GaussianBlur(wrap(q, k), (0, 0), sx / f, sigmaY=max(sy, .01), borderType=cv2.BORDER_REPLICATE)[:, k:-k]
    return cv2.resize(wrap(q, 1), (TW + 2 * f, H), interpolation=cv2.INTER_LINEAR)[:, f:f + TW] if f > 1 else q


def mean(v, w, sx, sy): n = blur(w, sx, sy); return blur(v * w[..., None], sx, sy) / np.maximum(n, 1e-6)[..., None], n


# the sky a little over the horizon, by bearing
sky = np.load(os.path.join(D, "sky.npz"))["rgb"].astype(np.float32); eye = float(np.median(s["z"][0])) + 5; line = np.degrees(np.arctan(((s["z"] - eye) / r[:, None]).max(0))); line = np.interp(np.arange(4096) / 2, np.arange(nb), line)
rows = lambda e: ((90 - e) / 92 * 1024); b_ = np.arange(4096); tone = np.stack([sky[np.clip(rows(np.clip(line, 0, 4) + e), 0, 1023).astype(int), b_] for e in (.5, .8, 1.2, 1.6)]).mean(0); w = np.where(line < 1.5, 1., .02); k = 1500
g = lambda m: cv2.GaussianBlur(np.concatenate([m[-k:], m, m[:k]])[None].astype(np.float32), (0, 0), 8 * 4096 / 360)[0, k:-k]; tone = g(tone * w[:, None]) / g(w)[..., None]; S = tone[(np.arange(TW) / 2).astype(int)][None]

# the sky's joins: where two photos meet in a cloud there was a straight upright edge. Its step is spread over 4 degrees on either side
def heal(sky, wide=46, least=11, much=3.):
    """An edge is a join if it is upright and straight for a degree, a pixel or two wide, with even sky on both sides of it."""
    found_ = []
    for _ in range(2):
        q = cv2.blur(np.concatenate([sky[:, -60:], sky, sky[:, :60]], 1).astype(np.float32), (1, 3)); g = q.mean(-1); d_ = lambda a_, b_: np.roll(g, -a_, 1) - np.roll(g, -b_, 1)          # (brightness at x + a less that at x + b)
        jump = d_(1, -1); slope = np.maximum(np.abs(d_(4, 1)), np.abs(d_(-1, -4))) * 2 / 3; sharp = (np.abs(jump) > much) & (np.abs(jump) > 3 * slope); sharp[1024 - 22:] = False; sharp[:, :60] = sharp[:, -60:] = False; out = sky.astype(np.float32); now = 0
        for sign in (1, -1):
            on = cv2.morphologyEx((sharp & (np.sign(jump) == sign)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8)); on = cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((least, 1), np.uint8)); num, lab, st, _c = cv2.connectedComponentsWithStats(on, connectivity=8)
            for x0, y_, w_, h_, _a in st[1:]:
                if w_ > 4: continue
                col = x0 + int(np.abs(jump[y_:y_ + h_, x0:x0 + w_]).sum(0).argmax()); y1, y2 = max(0, y_ - 3), y_ + h_ + 3; ramp = q[y1:y2, col + 1:col + 4].mean(1) - q[y1:y2, col - 3:col].mean(1); ramp *= np.interp(np.arange(y1, y2), [y_ - 4, y_, y_ + h_ - 1, y_ + h_ + 3], [0, 1, 1, 0])[:, None]
                x = np.arange(-wide, wide); go = np.where(x > 0, -.5 * (1 - np.abs(x) / wide) ** 2, .5 * (1 - np.abs(x) / wide) ** 2) * (x != 0); at_ = (col - 60 + x) % sky.shape[1]; out[y1:y2, at_] += ramp[:, None] * go[None, :, None]; out[y1:y2, (col - 60) % sky.shape[1]] = (out[y1:y2, (col - 61) % sky.shape[1]] + out[y1:y2, (col - 59) % sky.shape[1]]) / 2; now += 1; found_.append(((col - 60) / sky.shape[1] * 360, 90 - (y_ + h_ / 2) / 1024 * 92, h_ * 92 / 1024, float(np.abs(ramp).mean())))
        sky = out.clip(0, 255).round().astype(np.uint8)
        if not now: break
    return sky, found_


whole = dict(np.load(os.path.join(D, "sky.npz"))); whole["raw"] = whole.get("raw", whole["rgb"]); whole["rgb"], n = heal(whole["raw"])          # (raw: as surround_sky.py left it); print(f"{len(n)} joins in the sky" + "".join(f" ({b:.0f}, {e:.0f} up, {h:.0f} high, {v:.0f})" for b, e, h, v in n), end="; ")
# ... and the rim over far hills: a photo's own outline of an island or a ridge, a few hundredths of a degree higher than the land that is drawn
def rim(sky):
    q = sky.astype(np.float32); eye_ = float(np.median(s["z"][:8])) + 5; p = (s["z"] - eye_) / r[:, None]; top = p.argmax(0); far_off = r[top] > 1500; l_ = np.degrees(np.arctan(p.max(0))); x_ = np.arange(q.shape[1]) / 2; l_ = np.interp(x_, np.arange(nb), l_, period=nb); far_off = far_off[(x_ % nb).astype(int)]; y_ = (90 - l_) / 92 * 1024; c_ = np.arange(q.shape[1])
    row = lambda up: q[np.clip((y_ - up).round().astype(int), 0, 1023), c_]; end = np.zeros(q.shape[1], np.float32); tone_ = np.zeros((q.shape[1], 3), np.float32); L = np.stack([row(u) for u in range(14)])
    for u in range(9, 3, -1):          # (up to where the sky is clean: 0.4 to 0.8 degrees)
        ref = L[u + 2:u + 5].mean(0); ref = cv2.blur(np.concatenate([ref[-9:], ref, ref[:9]])[None], (7, 1))[0, 9:-9]; dark = np.abs(L - ref).mean(-1); ok = far_off & ((ref - L[:u]).mean(-1).max(0) > 3.5) & (dark[u:u + 2].max(0) < 2.5); end = np.where(ok, u, end); tone_ = np.where(ok[:, None], ref, tone_); end = np.where(far_off & (dark[:u + 2].max(0) <= 3.5) & (end > u), 0, end)
    # (as one stretch: what its neighbours have, a gap of half a degree has too)
    k = 9; ring_ = lambda m: np.concatenate([m[-60:], m, m[:60]]); w_ = ring_((end > 0).astype(np.float32)); blur_ = lambda m: cv2.GaussianBlur(m[None], (0, 0), 3)[0]; full_ = cv2.morphologyEx(w_[None], cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))[0]; n_ = np.maximum(blur_(w_), 1e-3); e_ = blur_(cv2.dilate((ring_(end) * w_)[None], np.ones((1, 5), np.uint8))[0] * (cv2.dilate(w_[None], np.ones((1, 5), np.uint8))[0])) / np.maximum(blur_(cv2.dilate(w_[None], np.ones((1, 5), np.uint8))[0]), 1e-3); t_ = np.stack([blur_(ring_(tone_[:, i]) * w_) / n_ for i in range(3)], -1)
    yes = blur_(full_)[60:-60]; yes = np.clip(yes * 1.6 - .3, 0, 1) * far_off; e_, t_ = e_[60:-60], t_[60:-60]; up = y_[None] - np.arange(1024)[:, None]; w = np.clip((e_ + 1.5 - up) / 2, 0, 1) * (up > -4) * yes; return (q * (1 - w[..., None]) + t_[None] * w[..., None]).round().astype(np.uint8), float((yes > .5).mean())


whole["rgb"], much = rim(whole["rgb"]); print(f"a rim over {much:.0%} of the skyline", end="; "); np.savez(os.path.join(D, "sky.npz"), **whole)

# haze: the ground's own colour and how far the eye reaches: least in blue (islands 7 to 9 km off are blue-grey in the photos of four sites, at a third of the land's own red and some 60% sky in blue)
TINT = np.float32([1, .72, .48])
def fit(who, what):
    q = known & who & (d > 500); x, c, sk = d[q], rgb[q], np.broadcast_to(S, rgb.shape)[q]
    if len(x) < 400: return None
    n = min(len(x), 60000); i = np.random.default_rng(0).choice(len(x), n, replace=False); x, c, sk = x[i], c[i], sk[i]; bin_ = np.clip((np.log(x / 500) / .35).astype(int), 0, 13); cnt = np.bincount(bin_, minlength=14); w0 = 1 / np.maximum(cnt, 200)[bin_]; best = None
    for reach in np.geomspace(6000, 60000, 14):
        e = np.exp(-x[:, None] / (reach * TINT)); w = w0.copy(); near = None
        for _ in range(8): near = ((c - sk * (1 - e)) * e * w[:, None]).sum(0) / (e * e * w[:, None]).sum(0); near = near.clip(5, 215); off = np.abs(c - sk * (1 - e) - near * e).max(1); w = w0 / np.maximum(off / 18, 1) ** 2
        loss = (w0 * np.minimum(off, 60)).sum() / w0.sum() + 4 * abs(np.log(reach / 20000))
        if best is None or loss < best[0]: best = loss, reach, near.clip(5, 215)
    print(f"{what}: {np.round(best[2]).astype(int)} near by, reach {best[1] / 1000:.0f} km, off by {best[0]:.0f}; {len(x)} of its spots photographed", end="; "); return best[1:]


lum = rgb @ np.float32([.3, .59, .11]); calm = sea.copy()
q = known & sea & (d > 500) & (d < 2500)
if q.sum() > 400: calm &= lum < np.percentile(lum[q], 65) + 8          # (surf and burnt water aside)
land_fit = fit(~sea, "land"); sea_fit = fit(calm, "sea")
if land_fit is None: land_fit = (20000., np.float32([112, 100, 92]))
elif (known & ~sea & (d > 1500)).sum() < 3000: land_fit = (land_fit[0], land_fit[1].mean() + .55 * (land_fit[1] - land_fit[1].mean()))          # (no far land in the photos: the near ground's colour is stronger than a coast's kilometres off)
if sea_fit is None: sea_fit = (20000., np.float32([70, 104, 134]))
fade = [np.exp(-d[..., None] / (f[0] * TINT)) for f in (land_fit, sea_fit)]; model = np.where(sea[..., None], sea_fit[1] * fade[1] + S * (1 - fade[1]), land_fit[1] * fade[0] + S * (1 - fade[0])).astype(np.float32)

# photographed, but impossible
chroma = lambda c: c - c.mean(-1, keepdims=True)
off = rgb - model; odd = np.zeros(known.shape, bool)
for who, wide in ((sea, 14), (~sea, 6)):
    w = (known & who).astype(np.float32)
    for _ in range(3): m, n = mean(off, w * ~odd, wide * deg, 6); e = off - m; tint = np.abs(chroma(e)).max(-1); up = e.mean(-1); bad = (tint > np.where(sea, 26, np.where(d > 2500, 45, 24))) | (np.abs(up) > np.where(sea, 34, 60)); odd = np.where(who, bad & known & (d > 750), odd)
blue = (rgb[..., 2] - rgb[..., 0] > (model[..., 2] - model[..., 0]) + 30) & ~sea; like_sea = np.abs(rgb - (sea_fit[1] * fade[1] + S * (1 - fade[1]))).max(-1) < 14; odd |= blue & known & (d > 750) & ((d < 2500) | like_sea)
white = sea & (lum > np.maximum(model.mean(-1) + 38, 150)) & (S.mean(-1) + 0 * d - lum < 40) & (d > 1100); odd |= white & known
odd = cv2.dilate(odd.astype(np.uint8), np.ones((3, 7))) > 0
lone = blur((known & ~odd & ~sea).astype(np.float32), 1.5 * deg, 5) / np.maximum(blur((~sea).astype(np.float32), 1.5 * deg, 5), 1e-3); odd |= ~sea & known & (d > 1000) & (lone < .4)          # (scraps: twigs of the near ground, laid on hills behind them)
good = known & ~odd

# what isn't photographed: the model, and what the nearest photographed land or water differs from it
rest = np.zeros_like(rgb)
for who, scale in ((~sea, 1.), (sea, 2.5)):
    w = (good & who).astype(np.float32); typical = np.median(off[good & who], 0) if (good & who).sum() > 400 else np.zeros(3, np.float32); got = np.broadcast_to(np.clip(typical, -14, 14), rgb.shape).astype(np.float32)
    for sx, sy in ((40, 40), (14, 18), (5, 8), (1.6, 3)): m, n = mean(off, w, sx * deg * scale, sy); f = np.clip(n / .12, 0, 1)[..., None]; got = got * (1 - f) + np.clip(m, -45, 45) * f
    rest = np.where(who[..., None], got, rest)
# (a few dark rocks standing out against the sky are all that is photographed of some rises: their darkness isn't the whole hill's)
usual = np.median(off[good & ~sea], 0).mean() if (good & ~sea).sum() > 400 else 0.; below = np.clip(usual, -14, 14) - rest.mean(-1); lift = np.maximum(below - 12, 0) * .8 * np.clip((3000 - d) / 1000, 0, 1); rest += np.where(sea, 0, lift)[..., None]
fill = model + rest

# light and shade of the slopes
z = s["z"].astype(np.float32); R = r[:, None]; out = np.gradient(z, axis=0) / np.gradient(r)[:, None]; side = (np.roll(z, -2, 1) - np.roll(z, 2, 1)) / (4 * 2 * np.pi / nb * R); th = np.arange(nb) / nb * 2 * np.pi
sb, se = np.radians([float(v) for v in a.sun.split(",")]); up = 1 / np.sqrt(1 + out ** 2 + side ** 2); toward = np.cos(th - sb); across = -np.sin(th - sb)          # (the sun's way, along the bearing and to its right)
light = (np.sin(se) - np.cos(se) * (out * toward + side * across)) * up / np.sin(se); light = cv2.GaussianBlur(np.concatenate([light[:, -40:], light, light[:, :40]], 1).astype(np.float32), (0, 0), 1.5)[:, 40:-40]
light = cv2.remap(np.concatenate([light, light[:, :2]], 1), gx.astype(np.float32), at.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); shade = np.clip(.45 + .55 * light, .5, 1.3)
rng = np.random.default_rng(1); noise = cv2.GaussianBlur(np.pad(rng.standard_normal((512, 512)).astype(np.float32), 8, mode="wrap"), (0, 0), 1.2)[8:-8, 8:-8]; noise /= noise.std(); east, north = d * np.sin(gx / nb * 2 * np.pi), d * np.cos(gx / nb * 2 * np.pi)
patchy = sum(cv2.remap(noise, ((east / m) % 512).astype(np.float32), ((north / m) % 512).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) for m in (45, 130, 400)) / 1.7          # (scrub and bare ground, a hundred metres and more)
own = np.where(sea, 1, shade * (1 + .1 * patchy))[..., None]; sky_part = S * (1 - fade[0]); fill = np.where(sea[..., None], fill, sky_part + np.maximum(fill - sky_part, 0) * own)

# photographed land as it is, water evened out
even, n = mean(off, (good & sea).astype(np.float32), 9 * deg, 8); local, _ = mean(off, (good & sea).astype(np.float32), 1.2 * deg, 2.5); wave = np.clip(off - local, -14, 14) * .6; far = np.clip((d - 700) / 600, 0, 1)[..., None]
kept = np.where(sea[..., None], rgb * (1 - far) + (model + np.clip(rest * .3 + even * .7, -45, 45) + wave) * far, rgb)
# (what is filled in has waves as strong as the photographed water at that distance)
w = (good & sea).astype(np.float32); size = np.sqrt(((wave.mean(-1) ** 2) * w).sum(1) / np.maximum(w.sum(1), 1)); size = np.where(w.sum(1) > 60, size, np.nan); ok = np.isfinite(size); size = np.interp(np.arange(H), np.flatnonzero(ok), size[ok]) if ok.sum() > 5 else 3 * np.exp(-np.median(d, 1) / 3000); swell = cv2.GaussianBlur(rng.standard_normal((H, TW)).astype(np.float32), (0, 0), 5, sigmaY=.7); swell *= (size / swell.std())[:, None]; fill = np.where(sea[..., None], fill + (swell * np.clip((d - 700) / 300, 0, 1))[..., None], fill)
soft = cv2.GaussianBlur(wrap(cv2.erode(good.astype(np.float32), np.ones((3, 5))), 60), (0, 0), 7, sigmaY=1.2)[:, 60:-60]; soft = np.clip(soft * 1.6 - .3, 0, 1) * good; wide = cv2.GaussianBlur(wrap(cv2.erode((good | ~sea).astype(np.float32), np.ones((9, 25))), 120), (0, 0), 24, sigmaY=5)[:, 120:-120]; soft = np.where(sea, np.minimum(soft, np.clip(wide * 2 - .5, 0, 1)), soft)[..., None]
new = kept * soft + fill * (1 - soft); start = np.where(sea, np.clip((d - 700) / 400, 0, 1), np.clip((d - 600) / 250, 0, 1))[..., None]; new = (rgb * (1 - start) + new * start).clip(0, 255)
if high is not None:          # the water's edge: a row of the picture can be metres of a cliff, and the edge fell on another one at every bearing, like teeth. So the row it falls in gets both, by their share
    edge = cv2.dilate(sea.astype(np.uint8), np.ones((5, 9), np.uint8)) & cv2.dilate((~sea).astype(np.uint8), np.ones((5, 9), np.uint8)); edge = (edge > 0) & (d > 600)
    a_row = np.abs(np.gradient(high, axis=0)); a_row = cv2.dilate(a_row, np.ones((3, 1), np.uint8)); part = np.clip(.5 + (high - .5) / (1.5 * a_row + .1), 0, 1)[..., None]; near_ = lambda who: (lambda w: cv2.GaussianBlur(wrap(new * w[..., None], 20), (0, 0), 3, sigmaY=1.3)[:, 20:-20] / np.maximum(cv2.GaussianBlur(wrap(w, 20), (0, 0), 3, sigmaY=1.3)[:, 20:-20], 1e-4)[..., None])((who & ~(cv2.dilate((~who).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)).astype(np.float32) + 1e-3 * who)
    new = np.where(edge[..., None], near_(~sea) * part + near_(sea) * (1 - part), new)
far_ = pk["rgb"].copy(); far_[y0:] = new.round().astype(np.uint8); pk["far"] = far_; np.savez(os.path.join(D, "paint.npz"), **pk)
q = dict(np.load(os.path.join(D, "above.npz"))); t = np.clip((dist - 540) / 20, 0, 1)[..., None]
for k in ("rgb", "eye"): q[k] = (q[k] * (1 - t) + far_ * t).round().astype(np.uint8)
np.savez(os.path.join(D, "above.npz"), **q); print(f"dropped {(odd & known).sum() / max(known.sum(), 1):.1%} of it, {1 - good[d > 900].mean():.0%} beyond 900 m not photographed")
if a.check:
    f = lambda m: np.repeat(m[::1, ::4], 3, 0); mark = rgb.copy(); mark[~known] = mark[~known] * .4 + np.float32([150, 0, 0]); mark[odd & known] = (0, 255, 0); cv2.imwrite(a.check, np.concatenate([f(rgb), f(mark), f(model), f(fill), f(new)])[..., ::-1])

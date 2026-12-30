"""Surroundings from the photos, step 5e: a headland that hardly any photo shows, measured from single photos.

Matching photos needs two that see the same rock from different sides. Where one alone shows a headland, a depth model reads its shape
from that one picture (mono_depth.py, Depth Anything 3): the depths come without a unit, but in proportion, a few percent off. They are
put to scale by what is measured in the same photo: matched ground (surround_stereo.py), the trained model, and the sea, whose level is
known. The other photos that show a bit of it (its foot, from above) follow the first one where they overlap, and fill in what it doesn't show.

The headland then becomes two things: the land's surface (surface.npz: the measured heights, the water the photo sees, and between them and the
land behind the smoothest ground that stays under the photo's skyline), and splats of its own, one a pixel, lying in the rock's faces:
seen from the side the land's picture runs down a cliff in streaks, splats don't.

scenes.json: "headland": {"photo": the one that shows it, "piece": which piece of its mono depth to use, "right": columns of the photo (share) it reaches to, "also": [others, for what the first doesn't show],
   "foot": [[bearing from the centre, metres], ...] where it begins, "left": [bearing, metres] where it ends inland, "behind": metres of ground made up behind what is measured, "rise": degrees a degree the skyline goes on rising past the photo's left edge,
   "dry": [[bearing from, to, metres from, to], ...] where there is no water, whatever the land says,
   "stand": [column from, to, row from, to] (shares of the photo) rocks alone in open water there, "dark": how dark they are (0-255),
   "made": {...} the ground past the photo's left edge, made up as a picture (surround_made.py): it joins in as one more photo, from the first one's place,
   "sea": [[east from, to, north from, to], ...] open water behind it, "reach": how far apart (metres) a crest and the land behind may be to be joined}

usage: python tools/surround_headland.py <scene id> <dir>            changes <dir>/surface.npz (after surround_flat.py, before surround_layout.py), writes <dir>/headland.npz
       python tools/surround_headland.py <scene id> <dir> --into <in.splat> <out.splat> [--light]      puts its splats into an exported file (--light: fewer, coarser ones)
"""
import argparse, json, math, os
import numpy as np
import cv2
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, label, map_coordinates, maximum_filter, median_filter, minimum_filter, grey_opening

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("dir"); ap.add_argument("--into", nargs=2); ap.add_argument("--light", action="store_true"); ap.add_argument("--look"); ap.add_argument("--one", action="store_true", help="only the first photo's depth, for surround_made.py")
a = ap.parse_args(); cfg = json.load(open(os.path.join(HERE, "../scenes.json")))[a.scene]; g = cfg.get("headland"); D = a.dir


def splats():
    """The headland's splats as the .splat file's own bytes, in the app's frame (as visitor.load reads them)."""
    q = np.load(os.path.join(D, "headland.npz")); k = "l" if a.light else "f"; P, T1, T2, K = (q[k + n].astype(float) for n in ("p", "t1", "t2", "k"))
    cov = T1[:, :, None] * T1[:, None] + T2[:, :, None] * T2[:, None]; w, ax = np.linalg.eigh(cov); w = np.sqrt(np.maximum(w, 0)); w[:, 0] = np.maximum(w[:, 0], .12 * w[:, 1]); ax[np.linalg.det(ax) < 0, :, 0] *= -1
    scale = .8 / cfg["diameter"]; h = math.radians(cfg["heading"]); Rv = np.array([[math.cos(h), 0, math.sin(h)], [0, 1, 0], [-math.sin(h), 0, math.cos(h)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]); R = Rv @ ax
    t = np.stack([1 + R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2], 1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2], 1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2], 1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2]], 1); best = t.argmax(1); s = 2 * np.sqrt(np.maximum(t.max(1), 1e-9)); quat = np.zeros((len(R), 4)); d_ = lambda i, j: R[:, i, j]
    forms = (lambda: (s / 4, (d_(2, 1) - d_(1, 2)) / s, (d_(0, 2) - d_(2, 0)) / s, (d_(1, 0) - d_(0, 1)) / s), lambda: ((d_(2, 1) - d_(1, 2)) / s, s / 4, (d_(0, 1) + d_(1, 0)) / s, (d_(0, 2) + d_(2, 0)) / s),
             lambda: ((d_(0, 2) - d_(2, 0)) / s, (d_(0, 1) + d_(1, 0)) / s, s / 4, (d_(1, 2) + d_(2, 1)) / s), lambda: ((d_(1, 0) - d_(0, 1)) / s, (d_(0, 2) + d_(2, 0)) / s, (d_(1, 2) + d_(2, 1)) / s, s / 4))
    for n, f in enumerate(forms): m = best == n; quat[m] = np.stack(f(), 1)[m]
    b = np.zeros((len(P), 32), np.uint8); b[:, :12] = (P @ Rv.T * scale).astype(np.float32).view(np.uint8).reshape(-1, 12); b[:, 12:24] = (w * scale).astype(np.float32).view(np.uint8).reshape(-1, 12)
    b[:, 24:27] = K.clip(0, 255).round(); b[:, 27] = 252; b[:, 28:32] = (quat * 128 + 128).round().clip(0, 255); return b


if a.into:
    import visitor
    m = visitor.load(a.scene, a.into[0]); q = np.load(os.path.join(D, "headland.npz")); h_ = float(q["half"]); e, n = m["enu"][:, 0], m["enu"][:, 1]; zone = q["zone"]; c_ = float(q["cell"]); i, j = ((h_ - n) / c_).astype(int), ((e + h_) / c_).astype(int); ok = (i >= 0) & (j >= 0) & (i < zone.shape[0]) & (j < zone.shape[1]); there = np.zeros(len(e), bool); there[ok] = zone[i[ok], j[ok]]
    b = splats(); old = m["b"][~there]
    if a.light and len(old) + len(b) > 1_000_000:          # (a light file's budget: the least of the others make room)
        s_ = np.sort(m["sig"][~there], 1); weight = m["opacity"][~there] * s_[:, 1] * s_[:, 2] / np.maximum(np.hypot(e, n)[~there], 12) ** 2; old = old[np.sort(np.argsort(-weight)[:1_000_000 - len(b)])]
    np.concatenate([old, b]).tofile(a.into[1]); print(f"{a.into[1]}: {there.sum()} splats of the model stood in the headland's place and go, {len(b)} of the headland's come in, {len(old) + len(b)} in all"); raise SystemExit

c = np.load(os.path.join(D, "cameras.npz"), allow_pickle=True); names = [str(n) for n in c["names"]]; OPEN = np.load(os.path.join(D, "open.npz"))["open"]; s = dict(np.load(os.path.join(D, "surface.npz"))); SEA, model = float(s["sea"]), np.load(os.path.join(D, "model_depth.npz"))
level = lambda e, n: SEA + e * s["lean"][0] + n * s["lean"][1]


class Shot:
    """A photo as a pinhole picture of focal length f, its depth in metres, and each pixel's place."""
    def __init__(self, name, piece, f, crop=None, follow=None):
        self.name, i = name, names.index(name); R, C = self.R, self.C = c["R"][i].astype(float), c["C"][i].astype(float); F0, W0, H0 = float(c["F"]), int(c["W"]), int(c["H"]); k = f / F0; self.f, self.W, self.H = f, int(W0 * k), int(H0 * k); W, H = self.W, self.H
        x, y = np.meshgrid((np.arange(W) + .5 - W / 2) / f, (np.arange(H) + .5 - H / 2) / f); fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][i]; r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2; u, v = fx * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + ox, fy * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + oy; w0, h0 = c["size"][i]
        z = np.load(os.path.join(D, "mono", name + ".npz")); key = max((q for q in z if q.startswith(f"d{piece}_")), key=lambda q: int(q.split("_")[1])); d, b = z[key], z[f"b{piece}"]; hh, ww = d.shape
        d = cv2.remap(d, ((u / w0 - b[0]) / (b[2] - b[0]) * ww - .5).astype(np.float32), ((v / h0 - b[1]) / (b[3] - b[1]) * hh - .5).astype(np.float32), cv2.INTER_LINEAR, borderValue=0); self.frame = (u > 10) & (v > 10) & (u < w0 - 10) & (v < h0 - 10) & (d > 0); big = lambda m: cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        self.open = big(OPEN[i]); ray = np.stack([x, y, np.ones_like(x)], -1) @ R; T = np.zeros((H, W), np.float32); m = big(np.where(model["clear"][i] < 30, model["depth"][i].astype(np.float32), 0)); T = np.where((m > 0) & (m < 45), m, T)
        for q in ("near1", "stereo_full"):
            p = os.path.join(D, q, name + ".npz")
            if os.path.exists(p): p = np.load(p); m = big(np.where(p["cost"] < 35, p["depth"], 0)); T = np.where(m > 0, m, T)
        down = np.where(ray[..., 2] < -1e-3, (level(*C[:2]) - C[2]) / np.minimum(ray[..., 2], -1e-3), 0); e_ = max(3, int(9 * k)); wet = (cv2.erode((self.open == 2).astype(np.uint8), np.ones((e_, e_), np.uint8)) > 0) & (down > 0) & (down < 250); T = np.where(wet, down, T); self.wet, self.down = (self.open == 2) & (down > 0) & (down < 400), down
        if follow is not None:                                               # the first photo's rock, as this one would see it
            X = (follow - C) @ R.T; X = X[X[:, 2] > 5]; uu, vv = (X[:, 0] / X[:, 2] * f + W / 2).astype(int), (X[:, 1] / X[:, 2] * f + H / 2).astype(int); ok = (uu >= 0) & (vv >= 0) & (uu < W) & (vv < H); zb = np.full((H, W), 1e9, np.float32); np.minimum.at(zb, (vv[ok], uu[ok]), X[ok, 2].astype(np.float32)); self.led = zb < 1e8; T = np.where(self.led, zb, T)
        ok = (T > 12) & self.frame; A = np.stack([np.log(d[ok]), np.ones(ok.sum())], 1); t = np.log(T[ok]); w = np.ones(len(t))
        for _ in range(20): fit = np.linalg.lstsq(A * w[:, None], t * w, rcond=None)[0]; w = 1 / np.maximum(np.abs(t - A @ fit), .02)
        base = fit[0] * np.log(np.maximum(d, 1e-6)) + fit[1]; e = np.where(ok, np.log(np.maximum(T, 1e-6)) - base, 0); good = ok & (np.abs(e) < .15); sg = 25 * k; n_ = gaussian_filter(good.astype(np.float32), sg); local = gaussian_filter(np.where(good, e, 0).astype(np.float32), sg) / np.maximum(n_, 1e-4) * np.clip(n_ / .05, 0, 1); Z = self.Z = np.exp(base + local)
        print(f"  {name}: {good.sum() / 1e3:.0f}k pixels put it to scale; left over {np.median(np.abs((e - local)[good])):.1%}")
        im = cv2.imread(os.path.join(str(c["photos"]), name))[..., ::-1]; self.rgb = cv2.remap(cv2.GaussianBlur(im, (0, 0), max(.35 * fx / f, .3)), (u - .5).astype(np.float32), (v - .5).astype(np.float32), cv2.INTER_LINEAR); self.P = ray * Z[..., None] + C; self.ray = ray
        # not at a step from near to far, nor sky at a skyline
        lz = np.log(Z).astype(np.float32); step = cv2.dilate(lz, np.ones((3, 3), np.uint8)) - cv2.erode(lz, np.ones((3, 3), np.uint8)); q = self.rgb.astype(int); near_sky = cv2.dilate((self.open == 1).astype(np.uint8), np.ones((2 * int(5 * k) + 3,) * 2, np.uint8)) > 0
        self.ok = self.frame & (self.open == 0) & (step < .035 / max(k, 1) ** .5 + .01) & ~(near_sky & (q[..., 2] > q[..., 0] + 14) & (q[..., 2] > 90))

    def tangents(self):
        """Each pixel's two sides, laid in the face of the rock: what one splat has to cover."""
        P = np.stack([gaussian_filter(self.P[..., j], 1.2) for j in range(3)], -1); out = []; px = (self.Z / self.f)[..., None]
        for ax in (1, 0): t = np.gradient(P, axis=ax); n = np.linalg.norm(t, axis=-1, keepdims=True); out.append(t * np.clip(n, px, 3.2 * px) / np.maximum(n, 1e-9) * .62)
        return out


class Made(Shot):
    """The made-up picture (surround_made.py): taken from the first photo's own place, so the two share an edge and never overlap."""
    def __init__(self, front=""):          # ("_front": the boulders that stand before its slope)
        q = np.load(os.path.join(D, "made", "made.npz")); self.name, self.R, self.C, self.f, self.Z, self.rgb = "made up", q["R"], q["C"], float(q["f"]), q["Z" + front], q["rgb" + front]; self.H, self.W = self.Z.shape; x, y = np.meshgrid((np.arange(self.W) + .5 - float(q["cx"])) / self.f, (np.arange(self.H) + .5 - float(q["cy"])) / self.f); self.c = float(q["cx"]), float(q["cy"])
        self.ray = np.stack([x, y, np.ones_like(x)], -1) @ self.R; self.P = self.ray * self.Z[..., None] + self.C; self.use, self.sky = q["front"] if front else q["use"], q["sky"]; lz = np.log(self.Z).astype(np.float32); step = cv2.dilate(lz, np.ones((3, 3), np.uint8)) - cv2.erode(lz, np.ones((3, 3), np.uint8)); c_ = self.rgb.astype(int); self.ok = self.use & (step < .06) & ~((cv2.dilate(self.sky.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (c_[..., 2] > c_[..., 0] + 10) & (c_[..., 2] > 90))

    def behind(self, P, by=1.5):
        """Whether a place is hidden by this picture's ground, or lies in it."""
        X = (P - self.C) @ self.R.T; u, v = (X[..., 0] / np.maximum(X[..., 2], 1) * self.f + self.c[0]).astype(int), (X[..., 1] / np.maximum(X[..., 2], 1) * self.f + self.c[1]).astype(int); in_ = (X[..., 2] > 1) & (u >= 0) & (v >= 0) & (u < self.W) & (v < self.H); u, v = u.clip(0, self.W - 1), v.clip(0, self.H - 1); return in_ & self.use[v, u] & (X[..., 2] > self.Z[v, u] - by)


# where the headland is, on a grid of a quarter of a metre
half, cell = 280.0, .25; N_ = int(2 * half / cell); ge = (np.arange(N_) + .5) * cell - half; E, N = np.meshgrid(ge, -ge); az, far = np.degrees(np.arctan2(E, N)) % 360, np.hypot(E, N); foot = np.array(sorted(g["foot"]), float); zone = (az > foot[0, 0]) & (az < 300) & (far > np.interp(az, foot[:, 0], foot[:, 1]))
at = lambda P: (((half - P[..., 1]) / cell).astype(int).clip(0, N_ - 1), ((P[..., 0] + half) / cell).astype(int).clip(0, N_ - 1))
print(f"{a.scene}: a headland from {g['photo']}"); one = Shot(g["photo"], g.get("piece", 0), 2400.0); ok = one.ok.copy(); ok[:, int(g["right"] * one.W):] = False; new_ = None
if g.get("made"): os.makedirs(os.path.join(D, "made"), exist_ok=True); np.savez(os.path.join(D, "made", "one.npz"), R=one.R, f=one.f, Z=one.Z, ok=ok)
if a.one: raise SystemExit
rock = lambda S, m, zone=zone: m & zone[at(S.P)] & (np.hypot(S.P[..., 0], S.P[..., 1]) < half - 5) & (S.P[..., 2] > level(S.P[..., 0], S.P[..., 1]) + .25) & ~((S.rgb.min(-1) > 150) & (S.P[..., 2] < SEA + 1.6)); ok = rock(one, ok)
shots = [(one, ok)]
if g.get("made"): new_ = Made(); wider = binary_dilation(zone, iterations=int(6 / cell)); clear = np.all([np.ones(new_.Z.shape, bool)] + [np.hypot(new_.P[..., 0] - e0, new_.P[..., 1] - n0) > r0 + g.get("clear", 3) for e0, n0, r0 in g.get("keep", [])], 0); shots.append((new_, rock(new_, new_.ok, wider) & clear)); b_ = Made("_front"); shots.append((b_, rock(b_, b_.use, wider) & (not g.get("keep"))))          # (a boulder the land itself has is kept there: "keep"); print(f"  the picture made up beside it: {shots[1][1].sum() / 1e3:.0f}k pixels, and {shots[2][1].sum() / 1e3:.0f}k of what stands before it")
vox, taken = .5, {}; key = lambda P: np.floor(P / vox).astype(np.int64) + 2000; pack = lambda v: v[..., 0] * 4000 * 4000 + v[..., 1] * 4000 + v[..., 2]
have = np.unique(np.concatenate([pack(key(S.P[m])) for S, m in shots]))
for n in g.get("also", []):          # what the first doesn't show, a metre and more away from what it does
    S = Shot(n, 0, float(c["F"]), follow=one.P[ok][::3]); m = rock(S, S.ok & (S.Z < 95)); v = key(S.P[m]); close = np.zeros(len(v), bool) if new_ is None else new_.behind(S.P[m])
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            for dz in range(-2, 3): w_ = pack(v + [dx, dy, dz]); p_ = np.searchsorted(have, w_).clip(0, len(have) - 1); close |= have[p_] == w_
    f_ = np.zeros_like(m); f_[m] = ~close; lab, n_l = label(f_); face = np.bincount(lab.ravel(), ((S.Z / S.f) ** 2).ravel(), n_l + 1); face[0] = 0; f_ &= (face > g.get("bits", 6))[lab]; print(f"    {m.sum() / 1e3:.0f}k of its pixels show the headland, {f_.sum() / 1e3:.0f}k of them new"); shots.append((S, f_)); have = np.unique(np.concatenate([have, pack(key(S.P[f_]))]))

# the surface: what is measured, the water, the land as it was; between them the smoothest ground, under the photo's skyline
top, water = np.full((N_, N_), np.nan), np.zeros((N_, N_), bool)
for S, m in shots:
    P = S.P[m]; i, j = at(P); o = np.argsort(P[:, 2]); new = np.full((N_, N_), np.nan); new[i[o], j[o]] = P[o, 2]; top = np.where(np.isnan(top), new, top)
w_ = one.wet & one.frame; P = one.ray[w_] * one.down[w_][:, None] + one.C; P = P[np.hypot(P[:, 0], P[:, 1]) < half - 5]; water[at(P)] = True
have = np.isfinite(top); full = gaussian_filter(have.astype(float), 1.2); top = np.where(have, top, gaussian_filter(np.where(have, top, 0), 1.2) / np.maximum(full, 1e-6)); known = have | (full > .12); water = (gaussian_filter(water.astype(float), 2) > .25) & ~binary_dilation(known, iterations=2) & zone
r, nb, st = s["r"].astype(float), s["z"].shape[1], float(s["step"]); wr = lambda m: np.concatenate([m, m[:, :2]], 1); polar = [np.log(np.maximum(far, r[0]) / r[0]) / st, az / 360 * nb]; was = map_coordinates(wr(s["z"].astype(float)), polar, order=1, mode="nearest"); was_sea = map_coordinates(wr(s["sea_mask"].astype(np.float32)), polar, order=1, mode="nearest") > .5
# from the first photo's place: the skyline over each bearing, and past its left edge as it goes on
bc, dc = np.degrees(np.arctan2(E - one.C[0], N - one.C[1])) % 360, np.hypot(E - one.C[0], N - one.C[1]); sb = np.degrees(np.arctan2(one.ray[..., 0], one.ray[..., 1])) % 360; se = one.ray[..., 2] / np.hypot(one.ray[..., 0], one.ray[..., 1]); land = (one.open == 0) & one.frame; col = np.flatnonzero(land.any(0)); row = np.array([np.flatnonzero(land[:, q])[0] for q in col]); q_ = row > 8; col, row = col[q_], row[q_]; q_ = (one.open[row - 6, col] == 1) & one.frame[row - 6, col]; col, row = col[q_], row[q_]; lb, le = sb[row, col], se[row, col]; o = np.argsort(lb); lb, le = lb[o], median_filter(le[o], 9); lb0 = lb[0]
if new_ is not None:          # (the made-up picture's skyline goes on from the photo's)
    top_ = new_.use.argmax(0); q_ = np.flatnonzero(new_.use.any(0) & (top_ > 6)); q_ = q_[new_.sky[top_[q_] - 5, q_]]; R_ = new_.ray[top_[q_], q_]; b_ = np.degrees(np.arctan2(R_[:, 0], R_[:, 1])) % 360; e_ = R_[:, 2] / np.hypot(R_[:, 0], R_[:, 1]); q_ = b_ < lb0; o = np.argsort(b_[q_]); lb, le = np.concatenate([b_[q_][o], lb]), np.concatenate([median_filter(e_[q_][o], 9), le])
past = np.clip(lb[0] - bc, 0, 60); sight = one.C[2] + dc * (np.interp(bc, lb, le) + np.tan(np.radians(g.get("rise", .6) * past)))
# crests: the last rock before the picture jumps to something farther, or to the sky. What lies behind them no photo shows: it goes on from their height to the land behind, not from the boulders at their foot
up = 5; Zu = np.full_like(one.Z, 1e6); Zu[up:] = np.where(one.open[:-up] == 0, one.Z[:-up], 1e6); crest_ = shots[0][1] & (Zu > 1.12 * one.Z); crest = np.zeros((N_, N_), bool); crest[at(one.P[crest_])] = True
if new_ is not None: Zu = np.full_like(new_.Z, 1e6); Zu[up:] = np.where(~new_.sky[:-up], new_.Z[:-up], 1e6); crest[at(new_.P[shots[1][1] & (Zu > 1.12 * new_.Z)])] = True
crest = binary_dilation(crest, iterations=3) & known
land_ = zone & (was - level(E, N) > .6) & ~was_sea & ~binary_dilation(known, iterations=int(g.get("behind", 25) / cell)); left = bc < lb0 + .4; hold = crest | land_ | (known & left) | (~zone & left & ~was_sea)
def smooth(fixed, put):
    fill = None
    for sg in (120, 60, 30, 14, 7, 3, 1.5):          # (from far to near)
        n_ = gaussian_filter(fixed.astype(np.float32), sg, truncate=3); m_ = gaussian_filter(np.where(fixed, put, 0).astype(np.float32), sg, truncate=3) / np.maximum(n_, 1e-5); fill = m_ if fill is None else fill + (m_ - fill) * np.clip(n_ / .12, 0, 1)
    return fill
joined = np.maximum(smooth(hold, np.where(known, top, np.where(land_, np.maximum(np.minimum(was, sight), level(E, N)), was))), np.where(was_sea, -1e3, np.minimum(was, sight)))
dk, nk = distance_transform_edt(~crest, return_indices=True); dl = distance_transform_edt(~(land_ | (~was_sea & zone & (was - level(E, N) > .6)))) * cell; dk = dk * cell; w_ = np.clip((g.get("reach", 75) - dk - dl) / 20, 0, 1); w_ = w_ * w_ * (3 - 2 * w_); back = top[tuple(nk)] - .8 * dk          # (a rock with no land near behind it: a back of its own)
made = np.where(w_ > 0, np.maximum(back, joined * w_ + level(E, N) * (1 - w_)), back); made = np.where(land_ | ~zone, np.where(zone, np.minimum(was, sight), was), made); fine = np.random.default_rng(7).standard_normal((N_, N_)); fine = sum(q * (lambda m: m / m.std())(gaussian_filter(fine, sg)) for q, sg in ((.4, 6), (.22, 2)))
for e0, e1, n0, n1 in g.get("sea", []): m_ = zone & (E > e0) & (E < e1) & (N > n0) & (N < n1) & ~known; made = np.where(m_, level(E, N), made); water |= m_
made = np.where(made > level(E, N) + .8, made + fine * np.clip((made - level(E, N) - .8) / 2, 0, 1) * np.clip(1 - distance_transform_edt(~binary_dilation(known, iterations=160)) / 80, 0, 1), made); made = np.minimum(made, np.maximum(sight, level(E, N))); made = np.where(known, top, np.where(water, level(E, N), np.where(zone, made, was)))
# the measured rock is drawn by its splats: the land keeps under and behind them, or its ramps (a metre or two between two rows of the mesh) stand in front of them as smeared walls
away = np.hypot(E, N); wide = lambda k: int(k / cell) | 1; H_ = np.where(known | zone, made, 1e3); lows = [minimum_filter(H_, wide(k)) for k in (g.get("under", 2.2), 6, 12)]          # (the farther out, the farther apart the rows)
ease = lambda q: np.where(away < 90, q[0] + (q[1] - q[0]) * np.clip((away - 60) / 30, 0, 1), q[1] + (q[2] - q[1]) * np.clip((away - 90) / 45, 0, 1)); low = ease(lows) - .3
if new_ is not None:          # (the open hillside: no cliffs in it, the land just under the splats)
    H_ = np.where(known | zone, made, was); q_ = np.clip((g["made"]["lie"] + 4 - az) / 8, 0, 1); low = low * (1 - q_) + q_ * (np.minimum(H_, gaussian_filter(grey_opening(H_, wide(8)), 1 / cell)) - .15)
    # what lies between two rocks, hidden from the pictures' place, is low ground, no wall from one to the other
    ib = (bc * 10).astype(int) % 3600; end = np.zeros(3600); np.maximum.at(end, ib[known], dc[known]); end = maximum_filter(end, 9, mode="wrap"); between = zone & ~known & ~water & (dc < end[ib] - .5) & (q_ < 1) & (bc < lb0 + 3); floor_ = minimum_filter(np.where(known, top, np.where(water, level(E, N) - .3, 1e3)), wide(g.get("between", 14))); floor_ = np.where(floor_ < 900, floor_, made); made = np.where(between, np.minimum(made, gaussian_filter(np.where(between, floor_, made), 1) - .3) * (1 - q_) + made * q_, made); print(f"  {between.sum() * cell ** 2:.0f} m2 hidden between rocks lowered")
made = np.where(known, np.maximum(low, level(E, N) - .5), made)
# and the made-up ground runs out into the land beside it, no step where the zone ends
shore = ~zone & ~was_sea; dz, nz_ = distance_transform_edt(~shore, return_indices=True); t_ = np.clip(dz * cell / g.get("blend", 10), 0, 1); t_ = t_ * t_ * (3 - 2 * t_); made = np.where(zone & ~known & ~water, gaussian_filter(np.where(shore, was, was[tuple(nz_)]), 3) * (1 - t_) + made * t_, made)
if new_ is not None:          # behind the open hillside's brow the ground is measured (elevation data): no humps over it
    q_ = np.clip((g["made"]["lie"] + 4 - az) / 8, 0, 1) * (zone & ~known & ~water); over = np.maximum(made - gaussian_filter(was, 2 / cell) - .1, 0) * q_ * np.clip(distance_transform_edt(~known) * cell / 12 - .2, 0, 1); made = made - over; print(f"  humps behind the brow: up to {over.max():.1f} m off")
soft = gaussian_filter(made, 1.5); rim = zone & ~known & ~water & (distance_transform_edt(~known) < 12); made = np.where(rim, soft, made); sea_far = zone & ~known & ~water & (made <= level(E, N) + .3); pools = np.zeros((N_, N_), bool)
# false pools inland, where the beach ends at the rock's foot: dry, as the ground round them
for b0, b1, f0, f1 in g.get("dry", []):
    area = (az > b0) & (az < b1) & (far > f0) & (far < f1); wet_ = np.where(zone, water | (made <= level(E, N) + .3), was_sea); pool = area & wet_; firm = ~wet_ & (made < level(E, N) + 3); sg = 3 / cell; fill = gaussian_filter(np.where(firm, np.where(zone, made, was) - level(E, N), 0), sg) / np.maximum(gaussian_filter(firm.astype(float), sg), 1e-3); fill = level(E, N) + np.clip(np.where(known, np.minimum(fill, top - level(E, N) - .1), fill), .4, 1.6); made = np.where(pool, fill, made); water &= ~pool; sea_far &= ~pool; pools |= pool; print(f"  {pool.sum() * cell ** 2:.0f} m2 of false pools dried")
# slivers narrower than the mesh can draw stand up as needles: off, and off the beach at its foot too
H_ = np.where(zone | pools, np.where(water | sea_far, level(E, N) - .5, made), np.where(was_sea, level(E, N) - .5, was)); thin = ease([gaussian_filter(grey_opening(H_, wide(k)), k / 3 / cell) for k in (3, 6, 10)]); wet = zone & (water | sea_far); near = np.clip(1.6 - distance_transform_edt(~wet) * cell / 10, 0, 1); near = near * near * (3 - 2 * near); band = ~zone & ~was_sea & binary_dilation(zone, iterations=int(15 / cell)) & (away > 30) & (was - level(E, N) < 3.5) & (was - thin > .35)
made = np.where(zone & ~known, H_ + (np.minimum(H_, thin + .15) - H_) * near, np.where(band, np.minimum(H_, thin + .15), made)); made = np.where(pools, H_, made); put = zone | band | pools; dry = band | pools | (zone & ~water & ~sea_far & (made > level(E, N) + .3)); print(f"  {(zone & ~known & (H_ - made > .35)).sum() * cell ** 2:.0f} m2 of slivers off the made-up ground, {band.sum() * cell ** 2:.0f} m2 off the land beside it")
# back onto the rings
Er, Nr = r[:, None] * np.sin(np.arange(nb) * 2 * np.pi / nb), r[:, None] * np.cos(np.arange(nb) * 2 * np.pi / nb); inside = (np.abs(Er) < half - 2) & (np.abs(Nr) < half - 2); q_ = [(half - Nr) / cell - .5, (Er + half) / cell - .5]; get = lambda m, o=1: map_coordinates(m.astype(np.float32), q_, order=o, mode="nearest"); zr = inside & (get(put, 0) > .5)
edge = np.clip((half - 2 - np.maximum(np.abs(Er), np.abs(Nr))) / 30, 0, 1); z = s["z"].astype(float); nz = get(made) * edge + z * (1 - edge); dryr = get(dry, 0) > .5; kept = np.zeros(z.shape)
for e0, n0, r0 in g.get("keep", []): kept = np.maximum(kept, np.clip((r0 - np.hypot(Er - e0, Nr - n0)) / .7 + .5, 0, 1))          # (real boulders of the land, not to be covered)
nz = nz * (1 - kept) + z * kept; dryr |= kept > 0; zr &= kept < 1
s["z"] = np.where(zr, np.where(dryr, nz, level(Er, Nr)), z).astype(np.float32); s["ground"] = np.where(zr, s["z"], s["ground"]).astype(np.float32); s["sea_mask"] = np.where(zr, ~dryr, s["sea_mask"]); s["seen"] = np.where(zr, np.where(get(known) > .5, 1, np.where(dryr, .4, s["seen"])), s["seen"]).astype(np.float32)
if "stacks" in s: s["stacks"] = np.where(zr, 0, s["stacks"]).astype(np.float32)
f = os.path.join(D, "surface.npz"); np.savez(f[:-4] + "_new.npz", **s); os.replace(f[:-4] + "_new.npz", f); print(f"  the land: {known.sum() * cell ** 2:.0f} m2 measured, up to {np.nanmax(np.where(known, top, np.nan)) - SEA:.1f} m over the sea; {(dry & ~known).sum() * cell ** 2:.0f} m2 made up between it and the land behind")

# rocks that stand alone in open water beyond the measured part: dark outlines, each as far off as its waterline
rocks = np.zeros((one.H, one.W), bool); stand = (np.zeros((0, 3)),) * 4
if g.get("stand"):
    x0, x1, y0, y1 = (int(v * k) for v, k in zip(g["stand"], (one.W, one.W, one.H, one.H))); q = cv2.GaussianBlur(one.rgb, (0, 0), 1.2); dark = np.zeros_like(rocks); dark[y0:y1, x0:x1] = q[y0:y1, x0:x1].max(-1) < g.get("dark", 78)
    dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); lab, n_l = label(dark); Zs = np.zeros(rocks.shape); told = []
    for i in range(1, n_l + 1):
        m_ = lab == i
        if m_.sum() < 120: continue
        yy, xx = np.nonzero(m_); low_ = int(np.percentile(yy, 99.5)); z0 = float(np.median(one.down[low_, xx.min():xx.max() + 1])); wide_ = np.ptp(xx) * z0 / one.f; d_ = distance_transform_edt(m_) * z0 / one.f; b_ = min(wide_ / 3, 3.0)
        if not 40 < z0 < 400: continue
        Zs[m_] = (z0 + b_ * (1 - np.sqrt(np.clip(d_ / b_, 0, 1) * (2 - np.clip(d_ / b_, 0, 1)))))[m_]; rocks |= m_; told.append(f"{wide_:.0f} m wide, {np.ptp(yy) * z0 / one.f:.0f} m high, {z0:.0f} m off")
    P_ = one.ray * Zs[..., None] + one.C; px_ = Zs[rocks] / one.f; right_ = one.R[0] * px_[:, None] * .62; down_ = one.R[1] * px_[:, None] * .62; stand = (P_[rocks], right_, down_, one.rgb[rocks]); shots = [(S_, m & ~rocks if S_ is one else m) for S_, m in shots]; print("  rocks in open water:", "; ".join(told))
out = {}
for k_, coarse in (("f", 1), ("l", 3)):          # every pixel a splat; for phones and headsets every third each way
    got = []
    for S, m in shots:
        c_ = coarse if S is one else max(1, coarse - 1); T1, T2 = S.tangents(); sel = np.zeros_like(m)
        if S is new_: q_ = 1 if coarse == 1 else 3; sel[::q_, ::q_] = True; sel[::2 * q_, q_::2 * q_] = sel[q_::2 * q_, ::2 * q_] = False; c_ = q_ * 1.35          # (every other pixel, like a chessboard)
        else: sel[c_ // 2::c_, c_ // 2::c_] = True
        sel &= m; rgb = S.rgb if c_ == 1 else cv2.GaussianBlur(S.rgb, (0, 0), .45 * c_); got.append((S.P[sel], T1[sel] * c_, T2[sel] * c_, rgb[sel]))
    if len(stand[0]): c_ = (coarse + 1) // 2; sel = np.zeros_like(rocks); sel[c_ // 2::c_, c_ // 2::c_] = True; sel = sel[rocks]; got.append(tuple(v[sel] * (c_ if n in (1, 2) else 1) for n, v in enumerate(stand)))
    for q, v in zip(("p", "t1", "t2", "k"), zip(*got)): out[k_ + q] = np.concatenate(v).astype(np.float32 if q != "k" else np.uint8)
np.savez(os.path.join(D, "headland.npz"), zone=zone & binary_dilation(known, iterations=8), half=half, cell=cell, **out); print(f"  {len(out['fp']) / 1e3:.0f}k splats, {len(out['lp']) / 1e3:.0f}k in the light file")
if a.look:
    H_ = np.where(dry, made, SEA) - SEA; gy, gx = np.gradient(H_); sh = np.clip(.6 - (gx + gy) * 1.5, 0, 1); pic = np.stack([np.clip(H_ / 30, 0, 1), np.clip(H_ / 60 + .25, 0, 1), np.clip(.6 - H_ / 30, 0, 1)], -1); pic[~dry & zone] = (.1, .3, .8); pic[known] = pic[known] * .6 + np.array([.4, .1, .1]); cv2.imwrite(a.look, (pic * sh[..., None] * 255)[int((half - 60) / cell):int((half + 130) / cell), int((half - 230) / cell):int((half + 10) / cell), ::-1].clip(0, 255))

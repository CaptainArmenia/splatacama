"""Surroundings from the photos: splats of the trained model that stand for nothing real, for surround_export.py.

- What stands on clear sky in the photos: in two of them or more and in half of those that look there (or in the only one),
  well inside the sky, not at a hill's or a bush's edge. A solid thing would have hidden that sky. Within some 10 m of the
  centre nothing is judged this way: there the photos stood among the splats.
- What the published "Burbuja" of the scene leaves out (splat_bubble.py's --drop, --plates, --scraps, --no-blue): plates the
  trainer hung in front of the cameras, bits of a badly seen cliff. scenes.json, per scene:
    "clean": {"drop": [[east0, east1, north0, north1, up], ...], "plates": 1.5, "scraps": 0.5, "blue": true, "mist": 10,
              "rim": [[east0, east1, north0, north1, height], ...],
              "cut": [[east0, east1, north0, north1, low, high], ...]}   ("rim" and "cut": in the level frame)
  with places and heights in the frame of the cut (before "level" turns it), as splat_bubble.py takes them. "mist" is new: from
  that many metres on, see-through veils standing over the ground, where few photos looked ("Burbuja" fades out there).
"""
import os
import numba
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, grey_opening, label, map_coordinates
import visitor


@numba.njit(parallel=True, cache=True)
def on_sky(x, R, C, F, W, H, clear, near, nw, nh):
    """For each place: in how many photos it is in the picture and not behind anything near, and in how many of those on clear sky."""
    n = x.shape[0]; seen = np.zeros(n, np.int32); sky = np.zeros(n, np.int32); h, w = clear.shape[1], clear.shape[2]
    for i in numba.prange(n):
        for j in range(R.shape[0]):
            a, b, c = x[i, 0] - C[j, 0], x[i, 1] - C[j, 1], x[i, 2] - C[j, 2]; z = R[j, 2, 0] * a + R[j, 2, 1] * b + R[j, 2, 2] * c
            if z < 1.5: continue
            u = (F * (R[j, 0, 0] * a + R[j, 0, 1] * b + R[j, 0, 2] * c) / z + W / 2) / W; v = (F * (R[j, 1, 0] * a + R[j, 1, 1] * b + R[j, 1, 2] * c) / z + H / 2) / H
            if u < .004 or v < .004 or u > .996 or v > .996: continue
            if clear[j, int(v * h), int(u * w)]: sky[i] += 1; seen[i] += 1; continue
            d = near[j, int(v * nh), int(u * nw)]
            if d == 0 or d > .7 * z: seen[i] += 1
    return seen, sky


def junk(scene, folder, enu, sig, rgb, opacity, near=10.0, tell=print):
    """Which of these splats (in the level frame; sig: their three sizes, the smallest first) stand for nothing real."""
    W_ = visitor.WORK; cfg = __import__("json").load(open(os.path.join(W_, "scenes.json")))[scene]; how = cfg.get("clean", {}); out = np.zeros(len(enu), bool); d = np.hypot(enu[:, 0], enu[:, 1])
    c = np.load(os.path.join(folder, "cameras.npz"), allow_pickle=True); O = np.load(os.path.join(folder, "open.npz"))["open"]; m = os.path.join(folder, "model_depth.npz")
    deep = np.load(m)["depth"].astype(np.float32) if os.path.exists(m) else np.zeros((len(O), 2, 2), np.float32); clear = np.stack([binary_erosion(o == 1, iterations=5, border_value=1) for o in O])
    ask = np.flatnonzero(d > near); seen, sky = on_sky(np.ascontiguousarray(enu[ask].astype(np.float64)), c["R"].astype(np.float64), c["C"].astype(np.float64), float(c["F"]), int(c["W"]), int(c["H"]), clear, deep, deep.shape[2], deep.shape[1])
    out[ask] = ((sky >= 2) & (sky >= .5 * seen)) | ((sky == 1) & (seen == 1)); tell(f"clear sky in the photos where {out.sum() / 1e3:.1f}k splats stand")
    if not how: return out
    Q = visitor.level_of(cfg); x = enu if Q is None else enu @ Q; g = np.load(f"{W_}/actual/{scene}_actual.npz"); H = int(g["half"]); solid = opacity > .16          # (back in the cut's own frame)
    if how.get("blue"): b = (rgb[:, 2] - rgb[:, 0] > 40) & (rgb[:, 2] - rgb[:, 1] > 12) & (rgb[:, 2] > 110); tell(f"{(b & ~out).sum() / 1e3:.1f}k sky-coloured splats"); out |= b
    inside = (np.abs(x[:, :2]) < H - 1).all(1); ci, cj = (np.clip((x[:, k] + H).astype(int), 0, 2 * H - 1) for k in (1, 0))
    if how.get("plates"):                                                  # (1 m columns, 0.25 m slots; a slot counts as filled from 2% of the column's fullest)
        S = .25; low = float(np.quantile(x[:, 2], .0005)) - 1; cz = np.clip(((x[:, 2] - low) / S).astype(int), 0, 255); full = np.zeros((4 * H * H, 256), np.int32); at = ci * 2 * H + cj; s = solid & inside & ~out; np.add.at(full, (at[s], cz[s]), 1)
        full = full >= np.maximum(full.max(1, keepdims=True) * .02, 3); need = int(how["plates"] / S); limit = np.full(len(full), 999)
        for col in np.flatnonzero(full.any(1)):
            z = np.flatnonzero(full[col]); gap = np.flatnonzero(np.diff(z) > need)
            if len(gap): limit[col] = z[gap[0]] + need // 2
        hung = inside & (cz > limit[at]); tell(f"{(hung & ~out).sum() / 1e3:.1f}k splats over {how['plates']} m of nothing"); out |= hung
    ground = grey_opening(g["ground"], size=9)
    for e0, e1, n0, n1, up in how.get("drop", []):
        over = x[:, 2] - map_coordinates(ground, [x[:, 1] + H - .5, x[:, 0] + H - .5], order=1, mode="nearest"); hung = (x[:, 0] > e0) & (x[:, 0] < e1) & (x[:, 1] > n0) & (x[:, 1] < n1) & (over > up)
        tell(f"{(hung & ~out).sum() / 1e3:.1f}k splats hanging more than {up} m up between {e0:g} and {e1:g} east, {n0:g} and {n1:g} north"); out |= hung
    for e0, e1, n0, n1, high in how.get("rim", []):                          # on a cliff's rim against the sky: what took on the sky's colours, by places and heights in the level frame
        q = rgb.astype(np.float32); tint = (q[:, 2] > q[:, 0] + 12) | (np.minimum(q[:, 1], q[:, 2]) > q[:, 0] + 10) | ((q[:, 1] > q[:, 0] + 25) & (q[:, 1] > q[:, 2]) & (q[:, 1] > 120)) | (q.min(1) > 175)
        hung = tint & (enu[:, 0] > e0) & (enu[:, 0] < e1) & (enu[:, 1] > n0) & (enu[:, 1] < n1) & (enu[:, 2] > high); tell(f"{(hung & ~out).sum() / 1e3:.1f}k splats in the sky's colours on a rim"); out |= hung
    for e0, e1, n0, n1, z0, z1 in how.get("cut", []):                       # single bits found by eye, by their box in the level frame
        hung = (enu[:, 0] > e0) & (enu[:, 0] < e1) & (enu[:, 1] > n0) & (enu[:, 1] < n1) & (enu[:, 2] > z0) & (enu[:, 2] < z1); tell(f"{(hung & ~out).sum() / 1e3:.1f}k splats cut at {e0:g}..{e1:g}, {n0:g}..{n1:g}, {z0:g}..{z1:g}"); out |= hung
    if how.get("mist"):                                                    # from that many metres on, what stands thin as a veil: half-metre blocks over the ground that hold too little to be anything
        r_ = np.hypot(x[:, 0], x[:, 1]); over = x[:, 2] - map_coordinates(grey_opening(g["ground"], size=5), [x[:, 1] + H - .5, x[:, 0] + H - .5], order=1, mode="nearest"); ring = inside & ~out & (r_ > how["mist"] - 1) & (r_ < 45) & (over > -1) & (over < 7)
        n = 368; v = np.floor((np.stack([x[:, 0] + 46, x[:, 1] + 46, over + 1], 1)) / .25).astype(int); face = 2 * np.pi * sig[:, 1] * sig[:, 2] * opacity; block = np.zeros((n, n, 34), np.float32); np.add.at(block, tuple(v[ring].T), np.minimum(face[ring], .1)); block = gaussian_filter(block, 1.0) / .0625
        thin = np.zeros(len(x), bool); thin[ring] = block[tuple(v[ring].T)] < .3; thin &= (over > .2) & (r_ > how["mist"]); tell(f"{thin.sum() / 1e3:.1f}k splats of mist"); out |= thin
    if how.get("scraps"):                                                  # what isn't joined to the main body, nor reaches down to the water
        S = how["scraps"]; R_ = min(float(how.get("within", 60)), H - 1.0); near_ = ~out & (np.abs(x[:, :2]).max(1) < R_); low, high = np.quantile(x[near_, 2], (.0001, .9999)); near_ &= (x[:, 2] > low) & (x[:, 2] < high); v = np.floor((x - [-R_, -R_, low]) / S).astype(int)
        shape = tuple(int(np.ceil(q / S)) + 1 for q in (2 * R_, 2 * R_, high - low)); count = np.zeros(shape, np.int32); np.add.at(count, tuple(v[near_ & solid].T), 1); lab, n = label(count >= 3, structure=np.ones((3, 3, 3))); size = np.bincount(lab.ravel(), weights=count.ravel(), minlength=n + 1); size[0] = 0
        stays = np.zeros(n + 1, bool); stays[size.argmax()] = True; lowest = np.full(n + 1, 1e9); zz = np.nonzero(lab); np.minimum.at(lowest, lab[zz], low + zz[2] * S); sea = float(how.get("sea", -1e9)); stays |= (lowest < sea + 1.5) & (size > 300)
        main = binary_dilation(stays[lab] & (lab > 0), structure=np.ones((3, 3, 3))); scrap = near_.copy(); scrap[near_] = ~main[tuple(v[near_].T)]; tell(f"{scrap.sum() / 1e3:.1f}k splats not joined to the main body, {n} pieces"); out |= scrap
    return out

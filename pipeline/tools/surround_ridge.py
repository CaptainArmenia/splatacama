"""Surroundings from the photos, step 5d: a headland too few photos show to be measured, from one photo's skyline.

Where hardly any photo looks, the depth step finds only the nearest faces of a dark rocky shore, and the satellite's coast (off by some
30 m) puts sea right behind them: a thin spiky ridge in the water. One photo that shows the whole headland is enough for its outline.
It rises from its foot (marked by eye) as a rough slope until the photo's line of sight to its skyline stops it, and goes on level from there
into the land behind. From near that photo's place it has the right outline; how deep it is, is a guess. Past the photo's edge its height goes on and fades.

scenes.json: "ridge": {"photo": "DJI_0259.JPG", "foot": [[bearing from the centre, metres], ...], "fade": degrees past either end, ["fade_right": past the end clockwise,] "steep": .7, "level": metres it goes on,
   "wipe": [bearings from, to, metres from, to, brightness]: brighter paint than this there is surf, and goes (surround_finish.py)}

usage: python tools/surround_ridge.py <scene id> <dir>      (after surround_flat.py, before surround_layout.py) changes <dir>/surface.npz
"""
import json, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter

sid, d = sys.argv[1:3]; g = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../scenes.json")))[sid].get("ridge")
if g:
    f = os.path.join(d, "surface.npz"); q = dict(np.load(f)); r, z = q["r"], q["z"].astype(float); nb = z.shape[1]; az = np.arange(nb) * 2 * np.pi / nb; E, N = r[:, None] * np.sin(az), r[:, None] * np.cos(az); level = float(q["sea"]) + E * q["lean"][0] + N * q["lean"][1]; sea = float(q["sea"])
    c = np.load(os.path.join(d, "cameras.npz"), allow_pickle=True); i = list(c["names"]).index(g["photo"]); R, C, F, W, H = c["R"][i].astype(float), c["C"][i].astype(float), float(c["F"]), int(c["W"]), int(c["H"]); land = np.load(os.path.join(d, "open.npz"))["open"][i] == 0; oh, ow = land.shape
    # the skyline as the photo has it: the highest land over each bearing, as a slope
    foot = np.array(sorted(g["foot"]), float); fe, fn = foot[:, 1] * np.sin(np.radians(foot[:, 0])), foot[:, 1] * np.cos(np.radians(foot[:, 0])); fb = np.degrees(np.arctan2(fe - C[0], fn - C[1])) % 360; fd = np.hypot(fe - C[0], fn - C[1])
    B = np.arange(fb.min() - g["fade"], fb.max() + g["fade"] + .1, .1); el = np.radians(np.arange(-8, 30, .05)); top = np.full(len(B), np.nan)
    for k, b in enumerate(np.radians(B)):
        v = np.stack([np.cos(el) * np.sin(b), np.cos(el) * np.cos(b), np.sin(el)], -1) @ R.T; x, y = (v[:, 0] / v[:, 2] * F / W + .5) * ow, (v[:, 1] / v[:, 2] * F / H + .5) * oh; ok = (v[:, 2] > .2) & (x > 2) & (x < ow - 2) & (y > 1) & (y < oh - 1)
        if ok.sum() > 20:
            m = land[np.clip(y, 0, oh - 1).astype(int), np.clip(x, 0, ow - 1).astype(int)] & ok; j = np.flatnonzero(m).max() if m.any() else 0; top[k] = el[j] if j and ok[j + 1:j + 9].sum() == 8 else np.nan          # (with sky over it, in the frame)
    has = np.isfinite(top); print(f"{sid}: {g['photo']} shows the skyline over {has.mean():.0%} of the headland, {np.degrees(np.nanmin(top)):.1f} to {np.degrees(np.nanmax(top)):.1f} degrees up"); top = np.tan(median_filter(np.interp(B, B[has], top[has]), 5))
    b_, d_ = np.degrees(np.arctan2(E - C[0], N - C[1])) % 360, np.hypot(E - C[0], N - C[1]); o = np.argsort(fb); front = np.interp(b_, fb[o], fd[o]); t = np.interp(b_, B, top); w = np.clip(1 - np.maximum((fb.min() - b_) / g["fade"], (b_ - fb.max()) / g.get("fade_right", g["fade"])), 0, 1); w = w * w * (3 - 2 * w)
    rng = np.random.default_rng(7); n_ = sum(a * (lambda m: m / m.std())(gaussian_filter(rng.standard_normal((500, 500)), s / .5)) for a, s in ((.5, 3.), (.3, 1.2))); rough = map_coordinates(n_, [(N % 250) / .5, (E % 250) / .5], order=1, mode="wrap")          # boulders, half a metre to a metre
    along = d_ - front; sight = C[2] + d_ * t - sea; stop = np.where(along > 0, sight, 0)
    # the height the slope meets the line of sight at, and level from there on
    meets = np.clip((C[2] + front * t - sea) / np.maximum(g["steep"] - t, .15), 0, 80); high = np.minimum(np.maximum(along, 0), meets) * g["steep"]; h = np.maximum(high + np.minimum(rough, .6) * np.clip(along / 2, 0, 1) * np.where(along < meets, 1, .3), .2); h = np.minimum(h, np.maximum(stop, .2)) * w
    into = np.clip((along - meets - g["level"]) / 40, 0, 1); into = into * into * (3 - 2 * into); base = np.maximum(z - level, 0); on = (along > 0) & (w > 0) & (along < meets + g["level"] + 40) & (d_ < 400)
    new = np.where(on, np.where(base > h, np.where(along < 12, h, base), h * (1 - into) + np.maximum(base, 0) * into), base); new = np.where((along <= 0) & (along > -9) & (w > .3), np.minimum(base, .5), new); keep = on & (new > .15)
    pond = q["sea_mask"] & (w > 0) & (b_ < fb.min() + 6) & (along > -12) & (along < 45); new = np.where(pond, np.maximum(new, .45), new); keep |= pond          # (the satellite's sea between the beach and a headland's inner end)
    print(f"  it rises to {new[on].max():.1f} m over the sea; {int((q['sea_mask'] & keep).sum())} places of sea become land"); changed = np.abs(new - base) > .01
    q["z"] = np.where(changed | keep, level + new, z).astype(np.float32); q["sea_mask"] = q["sea_mask"] & ~keep; q["ground"] = np.where(changed | keep, level + new, q["ground"]).astype(np.float32); q["seen"] = np.where(keep & (q["seen"] < .5), .5, q["seen"]).astype(np.float32); np.savez(f[:-4] + "_new.npz", **q); os.replace(f[:-4] + "_new.npz", f)

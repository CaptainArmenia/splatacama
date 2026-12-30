"""Surroundings from the photos, step 5c: places that are water whatever the photos' depths say (a wave caught breaking stands up as
a pale lump);
and rocks on a hilltop, measured from below only, that came out as separate pillars: the gaps between them are closed, up to a height
(the photos' skyline there). Marked by eye, in scenes.json: "flat": [[east from, to, north from, to], ...], "close": [[east from, to, north from, to,
widest gap, highest], ...], metres from the centre.

usage: python tools/surround_flat.py <scene id> <dir>      (after surround_stacks.py, before surround_layout.py) changes <dir>/surface.npz
"""
import json, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter, grey_closing, map_coordinates

sid, d = sys.argv[1:3]; cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../scenes.json")))[sid]; boxes, gaps = cfg.get("flat", []), cfg.get("close", [])
if boxes or gaps:
    f = os.path.join(d, "surface.npz"); q = dict(np.load(f)); r, nb = q["r"], q["z"].shape[1]; az = np.arange(nb) * 2 * np.pi / nb; E, N = r[:, None] * np.sin(az), r[:, None] * np.cos(az); level = float(q["sea"]) + E * q["lean"][0] + N * q["lean"][1]
    m = np.zeros(q["z"].shape, bool)
    for e0, e1, n0, n1 in boxes: m |= (E > e0) & (E < e1) & (N > n0) & (N < n1)
    for e0, e1, n0, n1, wide, top in gaps:
        g = .1; ge, gn = np.arange(e0 - wide, e1 + wide, g), np.arange(n0 - wide, n1 + wide, g); ee, nn = np.meshgrid(ge, gn); step = np.log(r[1] / r[0]); z_ = q["z"]
        flat_ = map_coordinates(np.concatenate([z_, z_[:, :2]], 1), [np.log(np.hypot(ee, nn) / r[0]) / step, (np.arctan2(ee, nn) % (2 * np.pi)) / (2 * np.pi) * nb], order=1, mode="nearest"); k = int(wide / 2 / g); disc = np.hypot(*np.mgrid[-k:k + 1, -k:k + 1]) <= k
        shut = np.minimum(gaussian_filter(grey_closing(flat_, footprint=disc), 2), top); at = (E > e0) & (E < e1) & (N > n0) & (N < n1); new = np.minimum(map_coordinates(shut, [(N[at] - gn[0]) / g, (E[at] - ge[0]) / g], order=1), top); had = q["z"][at]
        put = np.minimum(np.maximum(had, new), top); print(f"{sid}: {int((np.abs(put - had) > .1).sum())} places closed, by up to {(put - had).max():.1f} m, or cut to {top} m"); q["z"][at] = put; q["seen"][at] = np.maximum(q["seen"][at], .5)
    if m.any(): print(f"{sid}: {int((m & ~q['sea_mask']).sum())} places flattened to the sea, up to {float((q['z'] - level)[m].max()):.1f} m high"); q["z"] = np.where(m, level, q["z"]).astype(np.float32); q["ground"] = np.where(m, level, q["ground"]).astype(np.float32); q["sea_mask"] = q["sea_mask"] | m
    if "stacks" in q: q["stacks"] = np.where(m, 0, q["stacks"]).astype(np.float32)
    np.savez(f[:-4] + "_new.npz", **q); os.replace(f[:-4] + "_new.npz", f)

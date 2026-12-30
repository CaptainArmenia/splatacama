"""Near twigs that a photo painted onto far land: what a photo's measured depths miss is thin things in front of the view. Where
other photos look that way they are outvoted, but where a single one does, they stay, and the fill copies them about.

They show as small pieces of one photo, much darker than what is painted at that distance.

usage: from surround_twigs import twigs; mask = twigs(rgb, label, layout ring, surface r, sea mask)
       python tools/surround_twigs.py <dir> ...   says how much it would take there
"""
import sys
import cv2
import numpy as np


def twigs(rgb, label, ring, r, sea, beyond=700., small=4000, darker=.13):
    H, W = label.shape; y = np.clip((np.arange(H) + .5) / H * 1024, 0, ring.shape[0] - 1.001); i = y.astype(int); f = (y - i)[:, None]
    row = np.clip((ring[i] * (1 - f) + ring[np.minimum(i + 1, ring.shape[0] - 1)] * f), 0, len(r) - 1).astype(int); q = W // ring.shape[1]
    R = np.repeat(r[row], q, 1); wet = np.repeat(sea[row, np.arange(ring.shape[1])[None]] > 0, q, 1); on = (label < 255) & (R > beyond); lum = rgb.astype(np.float32).mean(-1) / 255
    out = np.zeros((H, W), bool); k = np.floor(np.log2(np.maximum(R, beyond) / beyond)).astype(int); med = np.full(k.max() + 1, np.nan)
    for b in range(len(med)):
        m = on & ~wet & (k == b)
        if m.sum() > 500: med[b] = np.median(lum[m])
    top = int(np.argmax(on.any(1))); off = lum - np.nan_to_num(med, nan=0)[k]                 # (each photo's own pieces: twigs of one touch the hills of the next)
    for q in np.unique(label[on]):
        m = (on & (label == q))[top:]; n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8); mean = np.bincount(lab.ravel(), off[top:].ravel(), n) / np.maximum(st[:, 4], 1)
        pick = (st[:, 4] < small) & (mean < -darker); pick[0] = False; out[top:] |= pick[lab]
    return out & ~wet


if __name__ == "__main__":
    for d in sys.argv[1:]:
        p = np.load(d + "/paint_raw.npz"); s = np.load(d + "/surface.npz"); g = np.load(d + "/layout.npz")["ring"]; t = twigs(p["rgb"], p["label"], g, s["r"], s["sea_mask"])
        x = np.flatnonzero(t.any(0)) * 360 / t.shape[1]; print(d, int(t.sum()), "texels", "bearings", np.unique((x // 10 * 10).astype(int)).tolist())

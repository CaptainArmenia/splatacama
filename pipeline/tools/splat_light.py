"""A lighter version of a scene's splat for phones, tablets and headsets (landmarks.json gsplatLightUrl): the splats that
count most for the picture, up to a budget.

A splat counts by what it covers for a visitor near the site: its opacity times its drawn cross-section, over the square
of its distance from the nearest place a visitor stands (inside --near metres of the centre all distances count as
that). The small faint ones that go leave their neighbours a little thin, so what stays is widened to cover for them:
in each 0.5 m cell by the square root of the coverage lost there, at most --widen.

Usage: uvp tools/splat_light.py <in.splat> <out.splat> <metres per file unit> [--keep 1000000]
"""
import argparse
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("scale", type=float)
ap.add_argument("--keep", type=int, default=1_000_000); ap.add_argument("--near", type=float, default=12.0)
ap.add_argument("--widen", type=float, default=1.25)
a = ap.parse_args()
b = np.fromfile(a.src, np.uint8).reshape(-1, 32)
if len(b) <= a.keep: b.tofile(a.dst); print(f"{len(b):,} splats: already within the budget"); raise SystemExit
pos = b[:, :12].copy().view(np.float32).reshape(-1, 3) * a.scale
sc = np.sort(b[:, 12:24].copy().view(np.float32).reshape(-1, 3) * a.scale, axis=1)
alpha = b[:, 27] / 255.0
area = sc[:, 1] * sc[:, 2]
r = np.maximum(np.hypot(pos[:, 0], pos[:, 2]), a.near)
weight = alpha * area / r ** 2
# (one huge splat counts no more than what a 40 cm one does at its distance: it is background either way)
weight = np.minimum(weight, 0.16 / r ** 2)
cut = np.partition(weight, len(b) - a.keep)[len(b) - a.keep]
keep = weight >= cut
cell = np.floor(pos / 0.5).astype(np.int64); cell -= cell.min(0)
key = (cell[:, 0] * (cell[:, 1].max() + 1) + cell[:, 1]) * (cell[:, 2].max() + 1) + cell[:, 2]
_, inv = np.unique(key, return_inverse=True)
cover = alpha * area
all_, kept = np.bincount(inv, cover), np.bincount(inv, cover * keep)
grow = np.clip(np.sqrt(all_ / np.maximum(kept, 1e-9)), 1, a.widen)[inv[keep]]
out = b[keep].copy()
s = out[:, 12:24].copy().view(np.float32).reshape(-1, 3) * grow[:, None].astype(np.float32)
out[:, 12:24] = s.astype(np.float32).view(np.uint8).reshape(-1, 12)
out.tofile(a.dst)
print(f"{keep.sum():,} of {len(b):,} splats, {out.nbytes / 1e6:.0f} MB; they carry {100 * cover[keep].sum() / cover.sum():.0f}% of the coverage, widened by {100 * (np.median(grow) - 1):.0f}% (median)")

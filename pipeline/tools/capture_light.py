"""Exposure settings and brightness of every photo of a capture, in the order taken, to find changes of light or of
camera settings before training (Gaussian splatting assumes one light and one exposure). From the EXIF: shutter time,
ISO, aperture, white balance mode. From the pixels (the photo shrunk 8 times): mean linear luminance. Prints the runs
of equal settings and the jumps of brightness between neighbours, and writes <out.json> with a row per photo:
name, time, shutter (s), iso, f, lum (0-1, linear), ev (exposure relative to the first photo, in stops).

Usage: uvp tools/capture_light.py <photo folder> <out.json>
"""
import json
import os
import sys

import numpy as np
from PIL import Image

folder, out = sys.argv[1:3]
rows = []
for name in sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg"))):
    im = Image.open(os.path.join(folder, name))
    ex = im.getexif().get_ifd(0x8769)
    im.draft("L", (im.width // 8, im.height // 8))
    v = np.asarray(im.convert("L"), dtype=np.float32) / 255
    lin = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    rows.append({"name": name, "time": str(ex.get(0x9003, "")), "shutter": float(ex.get(0x829A, 0) or 0),
                 "iso": int(ex.get(0x8827, 0) or 0), "f": float(ex.get(0x829D, 0) or 0), "wb": int(ex.get(0xA403, -1)),
                 "mode": int(ex.get(0x8822, -1)), "lum": round(float(lin.mean()), 4),
                 "clipped": round(float((v > 0.98).mean()), 4)})
first = rows[0]
for r in rows:
    r["ev"] = round(float(np.log2((r["shutter"] * r["iso"]) / (first["shutter"] * first["iso"]))), 2) if r["shutter"] and first["shutter"] else 0.0
json.dump(rows, open(out, "w"), indent=0)
runs, start = [], 0
for i in range(1, len(rows) + 1):
    if i == len(rows) or (rows[i]["shutter"], rows[i]["iso"], rows[i]["f"]) != (rows[start]["shutter"], rows[start]["iso"], rows[start]["f"]):
        g = rows[start:i]
        runs.append(f"  {g[0]['name']}-{g[-1]['name']} ({len(g)}): 1/{round(1 / g[0]['shutter']) if g[0]['shutter'] else 0} s, ISO {g[0]['iso']}, f/{g[0]['f']}, "
                    f"{g[0]['ev']:+.2f} stops, brightness {np.median([x['lum'] for x in g]):.3f}")
        start = i
lum = np.array([r["lum"] for r in rows])
print(f"{os.path.basename(folder.rstrip('/'))}: {len(rows)} photos, {rows[0]['time']} to {rows[-1]['time']}, exposure mode {sorted({r['mode'] for r in rows})}, "
      f"white balance {sorted({r['wb'] for r in rows})}, brightness median {np.median(lum):.3f} (5-95%: {np.percentile(lum, 5):.3f}-{np.percentile(lum, 95):.3f})")
print(f" settings: {len(runs)} run(s)"); print("\n".join(runs[:12]) + ("\n  ..." if len(runs) > 12 else ""))
# jumps: the median of the next 5 photos against the previous 5
jumps = []
for i in range(5, len(rows) - 4):
    a, b = np.median(lum[i - 5:i]), np.median(lum[i:i + 5])
    if abs(np.log2(b / a)) > 0.25: jumps.append((i, float(np.log2(b / a))))
merged = []
for i, s in jumps:
    if merged and i - merged[-1][0] <= 6:
        if abs(s) > abs(merged[-1][1]): merged[-1] = (i, s)
    else: merged.append((i, s))
print(" brightness jumps over 0.25 stops: " + (", ".join(f"at {rows[i]['name']} {s:+.2f}" for i, s in merged) or "none"))

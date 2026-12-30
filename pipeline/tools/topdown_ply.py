"""Top-down orthographic render of a trained .ply in ENU meters, north up, 1 m grid (red every 5 m), crosshair at center."""
import sys
import numpy as np
from plyfile import PlyData
from PIL import Image, ImageDraw

ply, cx, cy, half, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
res = 900
d = PlyData.read(ply)["vertex"].data
pos = np.stack([d["x"], d["y"], d["z"]], -1)
alpha = 1 / (1 + np.exp(-d["opacity"]))
rgb = np.clip(0.5 + 0.28209479177387814 * np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], -1), 0, 1)
m = (np.abs(pos[:, 0] - cx) < half) & (np.abs(pos[:, 1] - cy) < half) & (alpha > 0.3)
p, c = pos[m], rgb[m]
u = ((p[:, 0] - cx + half) / (2 * half) * (res - 1)).astype(int)
v = ((cy - p[:, 1] + half) / (2 * half) * (res - 1)).astype(int)
order = np.argsort(p[:, 2])  # low first, high overwrites
img = np.zeros((res, res, 3), np.uint8)
img[v[order], u[order]] = (c[order] * 255).astype(np.uint8)
im = Image.fromarray(img)
dr = ImageDraw.Draw(im)
for k in range(-int(half), int(half) + 1):
    g = (k + half) / (2 * half) * (res - 1)
    col = (220, 50, 50) if k % 5 == 0 else (70, 70, 70)
    dr.line([(g, 0), (g, res)], fill=col)
    dr.line([(0, g), (res, g)], fill=col)
mid = res / 2
dr.line([(mid - 15, mid), (mid + 15, mid)], fill=(0, 255, 255), width=3)
dr.line([(mid, mid - 15), (mid, mid + 15)], fill=(0, 255, 255), width=3)
im.save(out)
print("saved", out)

"""Bank of real top-down ground tiles for ground_gen.py, at 2 cm per pixel.

Two sources: square crops of near-vertical drone photos that show plain ground (picked by hand: no walls, rubbish or
the outcrop), and windows of the drone_ortho.py image that are almost fully covered (walls are masked out there); the
few uncovered pixels take the colour of the nearest covered one.

Usage: ground_tiles.py <scene dir> <out dir> --crops DJI_0227:0 DJI_0227:840 ... [--ortho drone_ortho.png]
"""
import argparse
import os

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

ap = argparse.ArgumentParser()
ap.add_argument("scene_dir")
ap.add_argument("out")
ap.add_argument("--crops", nargs="*", default=[], help="NAME:X: the 1080 px square of photo NAME from column X")
ap.add_argument("--gsd", type=float, default=10.0 / 1362, help="meters per pixel of the near-vertical photos")
ap.add_argument("--ortho", help="drone_ortho.py output (RGBA)")
ap.add_argument("--ortho-res", type=float, default=0.01)
ap.add_argument("--window", type=float, default=4.0, help="ortho window size, meters")
ap.add_argument("--min-cover", type=float, default=0.97, help="ortho windows need this much ground")
ap.add_argument("--res", type=float, default=0.02, help="meters per pixel of the bank")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)


def save(img, name, res):
    side = round(img.width * res / args.res)
    img.resize((side, side), Image.LANCZOS).save(os.path.join(args.out, name))


for c in args.crops:  # each square in four quarters (about 4 m), like the ortho windows
    name, x = c.split(":")
    im = Image.open(os.path.join(args.scene_dir, "dataset", "images", f"{name}.JPG")).convert("RGB")
    h = im.height // 2
    for qy in range(2):
        for qx in range(2):
            x0 = int(x) + qx * h
            save(im.crop((x0, qy * h, x0 + h, qy * h + h)), f"photo_{name}_{x}_{qx}{qy}.png", args.gsd)

if args.ortho:
    o = np.asarray(Image.open(args.ortho))
    ok = (o[..., 3] == 255).astype(np.int64)
    S = np.pad(ok.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    w = round(args.window / args.ortho_res)
    taken = np.zeros_like(ok, bool)
    n = 0
    for y in range(0, ok.shape[0] - w, w // 4):
        for x in range(0, ok.shape[1] - w, w // 4):
            cover = (S[y + w, x + w] - S[y, x + w] - S[y + w, x] + S[y, x]) / (w * w)
            if cover >= args.min_cover and taken[y:y + w, x:x + w].mean() < 0.5:  # at most half overlapping another
                win = o[y:y + w, x:x + w, :3]
                _, (iy, ix) = distance_transform_edt(ok[y:y + w, x:x + w] == 0, return_indices=True)
                save(Image.fromarray(win[iy, ix]), f"ortho_{x}_{y}.png", args.ortho_res)
                taken[y:y + w, x:x + w] = True
                n += 1
    print(f"{n} ortho windows")
print(f"{len(os.listdir(args.out))} tiles -> {args.out}")

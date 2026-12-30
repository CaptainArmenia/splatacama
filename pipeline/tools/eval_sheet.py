"""Side-by-side sheet of held-out views: one column per render folder (eval_views.py output), and per photo one row of
whole frames and one row of 1:1 crops from the frame centre. The first column is the photo itself.

Usage: eval_sheet.py <out.jpg> <dataset dir> --photos DJI_0043.JPG ... --cols "label=dir" ... [--crop 480]
"""
import argparse
import os

from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("dataset")
ap.add_argument("--photos", nargs="+", required=True)
ap.add_argument("--cols", nargs="+", required=True)
ap.add_argument("--crop", type=int, default=480)
args = ap.parse_args()
cols = [("photo", None)] + [tuple(c.split("=", 1)) for c in args.cols]
w = args.crop
h = w * 9 // 16
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
sheet = Image.new("RGB", (len(cols) * (w + 6), len(args.photos) * 2 * (h + 6) + 34), "white")
d = ImageDraw.Draw(sheet)
for j, (label, folder) in enumerate(cols):
    d.text((j * (w + 6) + 4, 6), label, fill="black", font=font)
    for i, name in enumerate(args.photos):
        stem = os.path.splitext(name)[0]
        im = Image.open(os.path.join(args.dataset, "images", name) if folder is None else os.path.join(folder, stem + ".png")).convert("RGB")
        W, H = im.size
        sheet.paste(im.resize((w, h), Image.LANCZOS), (j * (w + 6), 34 + 2 * i * (h + 6)))
        sheet.paste(im.crop(((W - w) // 2, (H - h) // 2, (W + w) // 2, (H + h) // 2)), (j * (w + 6), 34 + (2 * i + 1) * (h + 6)))
sheet.save(args.out, quality=92)
print(args.out, sheet.size)

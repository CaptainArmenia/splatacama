"""Two folders of renders of the same views side by side, one row per view: the first folder on the left, the second on
the right, each labelled with its folder and file name. For comparing two models of a scene rendered by render_views.py
with the same rings.

Usage: compare_sheet.py <out.jpg> <left folder> <right folder>"""
import os
import sys

from PIL import Image, ImageDraw

out, left, right = sys.argv[1:4]
names = sorted(f for f in os.listdir(left) if f.endswith(".png") and os.path.exists(os.path.join(right, f)))
W, H = 640, 360
sheet = Image.new("RGB", (2 * W, H * len(names)))
for i, name in enumerate(names):
    for j, folder in enumerate((left, right)):
        im = Image.open(os.path.join(folder, name)).convert("RGB").resize((W, H))
        ImageDraw.Draw(im).text((4, 4), f"{os.path.basename(folder.rstrip('/'))} {name}", fill=(255, 255, 0))
        sheet.paste(im, (j * W, i * H))
sheet.save(out, quality=85)

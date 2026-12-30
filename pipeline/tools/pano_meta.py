"""Print the pose metadata of DJI 360 panoramas (EXIF GPS and the DJI / GPano XMP fields).

usage: uvp tools/pano_meta.py <pano.jpg>... [--json out.json]
"""
import json
import re
import sys

from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def dms(v, ref):
    d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
    return -d if ref in ("S", "W") else d


def read(path):
    im = Image.open(path)
    exif = im.getexif()
    gps = exif.get_ifd(0x8825)
    sub = exif.get_ifd(0x8769)
    out = {"file": path.split("/")[-1], "size": im.size, "time": sub.get(36867) or exif.get(306)}
    if gps:
        out["lat"] = dms(gps[2], gps[1])
        out["lng"] = dms(gps[4], gps[3])
        out["alt"] = float(gps.get(6, 0))
    with open(path, "rb") as f:
        head = f.read(4_000_000)
    xmp = {}
    for m in re.finditer(rb'((?:drone-dji|GPano|crs|xmp|tiff|exif):[A-Za-z0-9_]+)\s*=\s*"([^"]*)"', head):
        xmp[m.group(1).decode()] = m.group(2).decode()
    for m in re.finditer(rb"<((?:drone-dji|GPano):[A-Za-z0-9_]+)>([^<]*)</", head):
        xmp[m.group(1).decode()] = m.group(2).decode()
    out["xmp"] = xmp
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    dest = None
    if "--json" in args:
        i = args.index("--json")
        dest = args[i + 1]
        del args[i:i + 2]
    rows = [read(p) for p in args]
    for r in rows:
        print(json.dumps(r, indent=1))
    if dest:
        json.dump(rows, open(dest, "w"), indent=1)

"""Remove the capture date from a folder of phone photos: from the file names (20250406_131440.jpg -> 131440.jpg, the
time of day stays) and from the metadata (EXIF DateTime, DateTimeOriginal, DateTimeDigitized, their OffsetTime and
SubSecTime tags, GPSDateStamp and GPSTimeStamp). Everything else stays: orientation, camera and lens tags, GPS
position, the embedded thumbnail. The picture itself is not re-compressed: only the EXIF block is rewritten, and each
result is checked (same pixels, no date left in the bytes, the other tags unchanged). The files get today's file dates.

Usage: strip_photo_dates.py <folder>      (uv run --with pillow --with piexif --with numpy)
"""
import os
import re
import sys

import numpy as np
import piexif
from PIL import Image

folder = sys.argv[1]
DROP = {"0th": [piexif.ImageIFD.DateTime],
        "Exif": [piexif.ExifIFD.DateTimeOriginal, piexif.ExifIFD.DateTimeDigitized, piexif.ExifIFD.OffsetTime,
                 piexif.ExifIFD.OffsetTimeOriginal, piexif.ExifIFD.OffsetTimeDigitized, piexif.ExifIFD.SubSecTime,
                 piexif.ExifIFD.SubSecTimeOriginal, piexif.ExifIFD.SubSecTimeDigitized],
        "GPS": [piexif.GPSIFD.GPSDateStamp, piexif.GPSIFD.GPSTimeStamp]}
DATE = re.compile(rb"(19|20)\d\d[:\-/.]\d\d[:\-/.]\d\d")
names = sorted(n for n in os.listdir(folder) if n.lower().endswith((".jpg", ".jpeg")))
plan = {}
for n in names:
    m = re.fullmatch(r"(?:19|20)\d{6}[_\- ](.+)", n)
    plan[n] = m.group(1) if m else n
if len(set(plan.values())) != len(plan):
    raise SystemExit("two photos would get the same name; nothing changed")
clash = [new for old, new in plan.items() if new != old and os.path.exists(os.path.join(folder, new))]
if clash:
    raise SystemExit(f"{clash[0]} exists already; nothing changed")
done = 0
for old, new in plan.items():
    src, tmp, dst = os.path.join(folder, old), os.path.join(folder, new + ".tmp"), os.path.join(folder, new)
    before = piexif.load(src)
    after = piexif.load(src)
    removed = [piexif.TAGS[ifd][t]["name"] for ifd, tags in DROP.items() for t in tags if after[ifd].pop(t, None) is not None]
    piexif.insert(piexif.dump(after), src, tmp)
    check = piexif.load(tmp)
    for ifd in ("0th", "Exif", "GPS", "1st", "Interop"):
        want = {t: v for t, v in before[ifd].items() if t not in DROP.get(ifd, []) and t not in (piexif.ImageIFD.ExifTag, piexif.ImageIFD.GPSTag, piexif.ExifIFD.InteroperabilityTag, piexif.ImageIFD.JPEGInterchangeFormat)}
        got = {t: v for t, v in check[ifd].items() if t in want}
        assert got == want, (old, ifd, set(want) - set(got))
    assert check["thumbnail"] == before["thumbnail"], old
    data = open(tmp, "rb").read()
    assert not DATE.search(data[:200_000]), (old, DATE.search(data[:200_000]).group())
    assert np.array_equal(np.asarray(Image.open(src)), np.asarray(Image.open(tmp))), old
    os.replace(tmp, dst)
    if dst != src:
        os.remove(src)
    done += 1
    if done == 1:
        print(f"first photo: {old} -> {new}; tags removed: {', '.join(removed)}")
print(f"{done} photos: dates removed from the names and the metadata, pictures unchanged")

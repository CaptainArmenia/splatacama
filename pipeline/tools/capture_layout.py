"""How a drone capture is laid out, from the photos' own metadata (no reconstruction needed): each photo's position
(GPS), height above take-off and heading. Estimates the point the photos look at (closest point to all heading lines),
then prints, per height band, how many photos there are, how far they stand from that point, how evenly they go round
it and how close each is to its nearest neighbour; draws a plan view (dot = photo, tick = heading, colour = height).
DJI Mini photos carry no gimbal pitch, so how steeply a photo looks down is not known here.

Usage: capture_layout.py <photo folder> <out.jpg>
"""
import csv, io, json, math, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

folder, out = sys.argv[1], sys.argv[2]
raw = subprocess.run(["exiftool", "-csv", "-n", "-DateTimeOriginal", "-ExposureTime", "-ISO", "-GPSLatitude", "-GPSLongitude",
                      "-RelativeAltitude", "-FlightYawDegree", "-GimbalPitchDegree", "-ext", "jpg", folder], capture_output=True, text=True).stdout
rows = sorted(csv.DictReader(io.StringIO(raw)), key=lambda r: r["SourceFile"])
rows = [r for r in rows if r["GPSLatitude"] not in ("", "0")]
# Photos taken somewhere else (more than 300 m from the middle of the set) are listed and left out
mlat = float(np.median([float(r["GPSLatitude"]) for r in rows])); mlon = float(np.median([float(r["GPSLongitude"]) for r in rows]))
far = [r for r in rows if math.hypot((float(r["GPSLatitude"]) - mlat) * 110540, (float(r["GPSLongitude"]) - mlon) * 111320 * math.cos(math.radians(mlat))) > 300]
if far:
    print(f"{len(far)} photos taken elsewhere, left out: {' '.join(os.path.basename(r['SourceFile'])[4:8] for r in far)}")
    rows = [r for r in rows if r not in far]
lat = np.array([float(r["GPSLatitude"]) for r in rows]); lon = np.array([float(r["GPSLongitude"]) for r in rows])
up = np.array([float(r["RelativeAltitude"]) for r in rows]); yaw = np.radians([float(r["FlightYawDegree"]) for r in rows])
x = (lon - lon.mean()) * 111320 * math.cos(math.radians(lat.mean())); y = (lat - lat.mean()) * 110540
d = np.stack([np.sin(yaw), np.cos(yaw)], 1)                     # heading, east and north
# The point closest to every heading line, robustly: drop the lines that miss it by most and solve again
keep = np.ones(len(rows), bool)
for _ in range(4):
    A = np.zeros((2, 2)); b = np.zeros(2)
    for i in np.where(keep)[0]:
        P = np.eye(2) - np.outer(d[i], d[i]); A += P; b += P @ np.array([x[i], y[i]])
    c = np.linalg.solve(A, b)
    rel = c - np.stack([x, y], 1)
    miss = np.abs(rel[:, 0] * d[:, 1] - rel[:, 1] * d[:, 0]); ahead = (rel * d).sum(1)
    keep = (miss < max(3.0, np.percentile(miss, 70))) & (ahead > 0)
dist = np.hypot(*(c - np.stack([x, y], 1)).T)
facing = (ahead > 0) & (miss < np.maximum(4.0, 0.35 * dist))
bearing = np.degrees(np.arctan2(x - c[0], y - c[1])) % 360       # where the photo stands, seen from the centre
P3 = np.stack([x, y, up], 1)
nn = np.array([np.sort(np.linalg.norm(P3 - p, axis=1))[1] for p in P3])
ground = up.min()
print(f"{os.path.basename(folder.rstrip('/'))}: {len(rows)} photos; looking at the centre: {int(facing.sum())}, past or away from it: {int((~facing).sum())}")
print(f"  lowest photo {ground:.1f} m relative to take-off; heights below are above that")
bands = [(0, 4), (4, 8), (8, 15), (15, 25), (25, 99)]
table = []
for lo, hi in bands:
    m = (up - ground >= lo) & (up - ground < hi)
    if not m.any(): continue
    b = np.sort(bearing[m & facing]); gaps = np.diff(np.concatenate([b, b[:1] + 360])) if len(b) > 1 else np.array([360.0])
    slant = np.hypot(dist[m], up[m] - ground)
    print(f"  {lo:>2}-{hi if hi < 99 else '+':<3} m up: {int(m.sum()):3d} photos, {np.median(dist[m]):5.1f} m out (median), about {np.median(slant):5.1f} m from the site, "
          f"largest gap round the site {gaps.max():3.0f} deg, median step {np.median(gaps):4.1f} deg, nearest photo {np.median(nn[m]):.1f} m away")
    table.append(dict(lo=lo, hi=hi, n=int(m.sum()), out=float(np.median(dist[m])), slant=float(np.median(slant)), max_gap=float(gaps.max())))
json.dump(dict(names=[os.path.basename(r["SourceFile"]) for r in rows], x=x.tolist(), y=y.tolist(), up=(up - ground).tolist(),
               yaw=np.degrees(yaw).tolist(), dist=dist.tolist(), facing=facing.tolist(), centre=c.tolist(), bands=table),
          open(os.path.splitext(out)[0] + ".json", "w"))
S = 900; R = max(np.abs(x - c[0]).max(), np.abs(y - c[1]).max()) * 1.12; k = S / 2 / R
im = Image.new("RGB", (S, S), "white"); dr = ImageDraw.Draw(im)
for r in (5, 10, 20, 40, 80):
    if r < R: dr.ellipse([S / 2 - r * k, S / 2 - r * k, S / 2 + r * k, S / 2 + r * k], outline=(215, 215, 215)); dr.text((S / 2 + r * k + 2, S / 2), f"{r} m", fill=(150, 150, 150))
dr.line([S / 2 - 8, S / 2, S / 2 + 8, S / 2], fill="black"); dr.line([S / 2, S / 2 - 8, S / 2, S / 2 + 8], fill="black")
hmax = max(up.max() - ground, 1)
for i in np.argsort(-up):
    px, py = S / 2 + (x[i] - c[0]) * k, S / 2 - (y[i] - c[1]) * k; t = (up[i] - ground) / hmax
    col = (int(255 * t), int(90 + 60 * (1 - t)), int(255 * (1 - t)))
    L = 16; dr.line([px, py, px + d[i, 0] * L, py - d[i, 1] * L], fill=col if facing[i] else (0, 0, 0), width=1)
    dr.ellipse([px - 3, py - 3, px + 3, py + 3], fill=col)
dr.text((8, 8), f"{os.path.basename(folder.rstrip('/'))}: {len(rows)} photos. Blue = low, red = {hmax:.0f} m up. Black tick = looks past the centre. North up.", fill="black")
im.save(out, quality=90)

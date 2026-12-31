"""beach_strips.py <place> <out.jpg> [photo ...] [--plan west,east,south,north | --heights] [--along from,to] [--out from,to] [--each 6]          the first look at a steep beach, before its numbers are in place.json: where its waves break and end, read off the site's own photos

Three uses, in this order:
1. --plan -90,20,-100,20   the land's picture from above, in metres east and north of the site's centre, with a grid and the places the photos were taken from. Read off some ten points of a line that runs along the beach about where the waves end, with the sea on its right-hand side, and write them into place.json as "beach": {"line": [[east, north], ...], "start": [one of them]}. An even curve: what is straightened along a line that bends as much as the water's edge folds up. Run it again to see the line, with its metres.
2. no flag                  every photo that shows the beach (or those that are named), laid on its ground and straightened along that line, in order of time, --each of them on a sheet: <out>_1.jpg, <out>_2.jpg ... To the right the metres along the beach, downwards the metres seaward. Drones take series of photos 4 to 6 seconds apart: that is one wave breaking, running up and sliding back. Read three lines off them, [along, seaward] in metres: "low", where usual waves break; "mean", where most of them end; "high", how far up the largest get (the edge of the dark wet gravel). In place.json they are drawn: low red, mean yellow, high green.
3. --heights                how high the ground lies over the sea along lines across the beach, and how light the land's picture is there: whether it is steep at all, and where its water begins
The times are the drone's clock. One second in a photo's time can be off, so take the pace of a front from several pairs.
"""
import argparse, os, sys
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from scipy.interpolate import LinearNDInterpolator
from beach import Beach, Laid
from place import LIGHT, Place, linear, srgb

ap = argparse.ArgumentParser(); ap.add_argument("place"); ap.add_argument("out"); ap.add_argument("photos", nargs="*"); ap.add_argument("--plan"); ap.add_argument("--heights", action="store_true"); ap.add_argument("--along"); ap.add_argument("--out", dest="seaward", default="-9,14"); ap.add_argument("--each", type=int, default=6); ap.add_argument("--shows", type=float, default=.12, help="how much of the strip a photo must show")
a = ap.parse_args(); p = Place(a.place); has = getattr(p, "beach", None); b = Beach(p) if has else None; pair = lambda t: [float(v) for v in t.split(",")]; ink = lambda im, s, x, y, size=.5, colour=(0, 255, 255): cv2.putText(im, s, (int(x), int(y)), 0, size, colour, 2 if size > .6 else 1, cv2.LINE_AA)
lines = lambda s: zip(b.lines(s), ((0, 0, 255), (0, 255, 255), (0, 255, 0)), ("low", "mean", "high"))

if a.plan:
    west, east, south, north = pair(a.plan); step = max(east - west, north - south) / 1800; E, N = np.meshgrid(np.arange(west, east, step), np.arange(north, south, -step)); im = p.from_above(E, N).astype(np.uint8); at = lambda e, n: ((np.asarray(e) - west) / step, (north - np.asarray(n)) / step); every = 10 if east - west < 300 else 50
    for g in range(int(np.ceil(west / every)) * every, int(east) + 1, every): x = at(g, 0)[0]; cv2.line(im, (int(x), 0), (int(x), im.shape[0]), (255, 255, 255) if g % (5 * every) == 0 else (150, 150, 150), 1); ink(im, str(g), x + 3, 14)
    for g in range(int(np.ceil(south / every)) * every, int(north) + 1, every): y = at(0, g)[1]; cv2.line(im, (0, int(y)), (im.shape[1], int(y)), (255, 255, 255) if g % (5 * every) == 0 else (150, 150, 150), 1); ink(im, str(g), 3, y - 3)
    for q, n in zip(p.cameras()["C"], p.cameras()["names"]): x, y = at(q[0], q[1]); (0 < x < im.shape[1] and 0 < y < im.shape[0]) and (cv2.circle(im, (int(x), int(y)), 3, (255, 0, 255), -1), ink(im, str(n)[4:8], x + 4, y + 4, .35, (255, 0, 255)))
    if has:
        fine = np.arange(b.s[0], b.s[-1], .5)
        for l, colour, k in lines(fine): x, y = at(*b.place(fine, l)); cv2.polylines(im, [np.stack([x, y], 1).round().astype(np.int32).reshape(-1, 1, 2)], False, colour, 1, cv2.LINE_AA)
        for s in range(int(np.ceil(b.s[0] / 10)) * 10, int(b.s[-1]), 10): x, y = at(*b.place(s, 0.)); cv2.circle(im, (int(x), int(y)), 4, (0, 140, 255), -1); ink(im, str(s), x + 6, y - 6, .6, (0, 140, 255))
    cv2.imwrite(a.out, im, [cv2.IMWRITE_JPEG_QUALITY, 90]); print(a.out, im.shape); sys.exit()

s0, s1 = pair(a.along) if a.along else (np.ceil(b.s[0]) + 1, np.floor(b.s[-1]) - 1); x0, x1 = pair(a.seaward)
if a.heights:
    m = p.mesh(); level, _ = p.sea(); k = m["d"] < np.hypot(*b.p.T).max() + 40; ground = LinearNDInterpolator(np.stack([m["E"][k], m["N"][k]], 1), m["U"][k]); outs = np.arange(np.floor(x1), x0 - .1, -1.); light = lambda s: np.mean([linear(p.from_above(*(v[None] for v in b.place(np.full(len(outs), s + da), outs + do)))[0, :, ::-1] / 255.) @ LIGHT for da in np.arange(-1, 1.1, .25) for do in np.arange(-.4, .5, .2)], axis=0); print("metres over the sea, and under it how light the land's picture is (1: white); columns: metres seaward of the line\nalong    low  mean  high | " + " ".join(f"{o:5.0f}" for o in outs))
    for s in np.arange(np.ceil(s0 / 5) * 5, s1, 5.): l = b.lines(s); e, n = b.place(np.full(len(outs), s), outs); print(f"{s:5.0f}  " + " ".join(f"{float(v):5.1f}" for v in l) + " | " + " ".join(f"{v:5.2f}" for v in np.round(ground(np.stack([e, n], 1)) - level, 2) + 0.) + "\n" + " " * 25 + "| " + " ".join(f"{v:5.2f}" for v in light(s)))
    sys.exit()

px = max((s1 - s0) / 1800, .04); s = np.arange(s0, s1, px); out = np.arange(x0, x1, px); laid = Laid(p, b, s); y = lambda v: (np.asarray(v) - x0) / px; coarse = Laid.__new__(Laid); coarse.__dict__.update(laid.__dict__); coarse.s = s[::20]


def when(n): return str(Image.open(f"{p.photos}/DJI_{n}.JPG").getexif().get_ifd(0x8769).get(36867))[11:]


def strip(n):
    light, ok = laid.take(n, out); im = srgb(light)[..., ::-1].astype(np.uint8).copy(); im[~ok] = 0
    for l, colour, _ in lines(s): cv2.polylines(im, [np.stack([np.arange(len(s)), y(l)], 1).round().astype(np.int32).reshape(-1, 1, 2)], False, colour, 1, cv2.LINE_AA)
    for g in range(int(np.ceil(s0 / 10)) * 10, int(s1) + 1, 10): x = (g - s0) / px; cv2.line(im, (int(x), 0), (int(x), 10), (0, 255, 255), 1); ink(im, str(g), x + 3, 12, .45)
    for g in range(int(np.ceil(x0 / 5)) * 5, int(x1) + 1, 5): cv2.line(im, (0, int(y(g))), (10, int(y(g))), (0, 255, 255), 1); ink(im, str(g), 13, y(g) + 5, .45)
    ink(im, f"{n}  {when(n)}", 60, 36, .7); return np.pad(im, ((0, 4), (0, 0), (0, 0)))


names = a.photos or [n for n in laid.names if (np.linalg.norm(p.cameras()["C"][laid.names.index(n)][:2] - b.p.mean(0)) < 400) and coarse.take(n, out[::20])[1].mean() >= a.shows]; names = sorted(names, key=when); print(len(names), "photos:", " ".join(names)); stem, end = os.path.splitext(a.out)
with ThreadPoolExecutor(3) as pool:
    for i in range(0, len(names), a.each): sheet = np.concatenate(list(pool.map(strip, names[i:i + a.each]))); f = a.out if len(names) <= a.each else f"{stem}_{i // a.each + 1}{end}"; cv2.imwrite(f, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]); print(f, sheet.shape, " ".join(names[i:i + a.each]))

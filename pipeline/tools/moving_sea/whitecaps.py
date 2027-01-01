"""whitecaps.py <place> [photo ...]          how many whitecaps its photos show on open water, how wide and high they look, and how bright: place.json's rocks.sea.caps comes from that

For each photo: what is clearly lighter than the water round it, on the sea out of reach of the surf, between 250 and 1500 m from the camera (farther off they are smaller than the camera's grain). A crest that breaks stands up, so what is seen of it has a width across the view and a height, not a length on the water.
--from 250 --to 1500   metres from the camera       --shore 120   metres off any land       --sheet <out.jpg>   the clearest ones, cut out
It prints for each photo and all together: whitecaps on a square kilometre at one moment; width and height in metres, as seen; how much lighter than the water they are at their middle, in parts of the way to white. Look at the sheet: a gull, a buoy and a rock's wet top look alike.
"""
import argparse, sys
import cv2, numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt as edt
from place import LIGHT, Place, linear

ap = argparse.ArgumentParser(); ap.add_argument("place"); ap.add_argument("photos", nargs="*"); ap.add_argument("--from", dest="near", type=float, default=250.); ap.add_argument("--to", dest="far", type=float, default=1500.); ap.add_argument("--shore", type=float, default=120.); ap.add_argument("--sheet"); a = ap.parse_args(); p = Place(a.place); cam = p.cameras(); names = [str(n) for n in cam["names"]]; level, lean = p.sea(); m = p.mesh()
# where the open sea is, on a grid of 4 m
X, P = 2600., 4.; at = np.arange(-X, X, P) + P / 2; E, N = np.meshgrid(at, at); wet = p.on_mesh(E, N, m["water"].astype(float)) > .5; off = (edt(wet) * P).astype(np.float32); every = []; cut = []
for name in names:
    if a.photos and name.split(".")[0][-4:] not in a.photos: continue
    i = names.index(name); R, C, (fx, fy, ox, oy, k1, k2, p1, p2) = cam["R"][i], cam["C"][i], cam["orig"][i]; raw = np.asarray(Image.open(f"{p.photos}/{name}").convert("RGB")); H, W = raw.shape[:2]
    # the way of each pixel, without the lens' bending (found by going back and forth a few times)
    v, u = np.mgrid[0:H, 0:W].astype(np.float32); x0, y0 = (u + .5 - ox) / fx, (v + .5 - oy) / fy; x, y = x0.copy(), y0.copy()
    for _ in range(4): r2 = x * x + y * y; g = 1 + k1 * r2 + k2 * r2 * r2; x, y = (x0 - 2 * p1 * x * y - p2 * (r2 + 2 * x * x)) / g, (y0 - p1 * (r2 + 2 * y * y) - 2 * p2 * x * y) / g
    d = np.stack([x, y, np.ones_like(x)], -1) @ R.astype(np.float32); down = d[..., 2]; t = np.where(down < -1e-4, (level - C[2]) / np.minimum(down, -1e-4), 1e9); e, n = C[0] + t * d[..., 0], C[1] + t * d[..., 1]; far = t * np.linalg.norm(d, axis=-1); sea = (far > a.near) & (far < a.far)
    if sea.sum() < 20000: continue
    sea &= cv2.remap(off, ((e + X) / P - .5).astype(np.float32), ((n + X) / P - .5).astype(np.float32), cv2.INTER_LINEAR, borderValue=0) > a.shore
    # what of it the photo shows as water: bluer than any land here, and no edge of land near
    f = raw.astype(np.float32); grey = f @ np.array([.299, .587, .114], np.float32); blue = cv2.GaussianBlur(f[..., 2] - f[..., 0], (0, 0), 4) > 18; use = cv2.erode((sea & blue).astype(np.uint8), np.ones((25, 41), np.uint8)) > 0
    if use.sum() < 15000: continue
    w = use.astype(np.float32); many = cv2.GaussianBlur(w, (0, 0), 14); mean = cv2.GaussianBlur(grey * w, (0, 0), 14) / np.maximum(many, 1e-3); r = cv2.GaussianBlur(grey, (0, 0), .8) - mean; grain = 1.48 * np.median(np.abs(r[use])); over = use & (r > max(6 * grain, 9))
    size = far / fx; area = float((size * size / np.maximum(-down / np.linalg.norm(d, axis=-1), 1e-3))[use].sum()) / 1e6; _, lab, st, mid = cv2.connectedComponentsWithStats((use & (r > max(3 * grain, 5))).astype(np.uint8)); peak = np.zeros(len(st)); np.maximum.at(peak, lab[over], r[over]); light = linear(f / 255.) @ LIGHT; some = []
    for j in np.flatnonzero(peak > 0):
        if j == 0: continue
        l, top, wide, high, n_ = st[j]; c = mid[j].astype(int); s = float(size[c[1], c[0]]); inside = lab[top:top + high, l:l + wide] == j; lit = light[top:top + high, l:l + wide]; water = float(np.median(light[max(top - 20, 0):top + high + 20, max(l - 40, 0):l + wide + 40])); q = float(np.percentile(lit[inside], 90)); some.append((float(far[c[1], c[0]]), wide * s, high * s, (q - water) / (.9 - water), e[c[1], c[0]], n[c[1], c[0]], n_)); cut.append((peak[j], raw[max(c[1] - 20, 0):c[1] + 20, max(c[0] - 40, 0):c[0] + 40], name[4:8], some[-1]))
    some = np.array(some).reshape(-1, 7); every.append((area, some)); print(f"{name[4:8]}  {area:.2f} km2 of water, grain {grain:.1f}: {len(some):3d} whitecaps, {len(some) / area:5.0f} on a km2" + (f"; {np.median(some[:, 1]):.1f} m wide, {np.median(some[:, 2]):.1f} m high, {np.median(some[:, 3]):.2f} of the way to white" if len(some) else ""), flush=True)
A = sum(q[0] for q in every); q = np.concatenate([q[1] for q in every]); print(f"all: {len(q)} on {A:.1f} km2, {len(q) / A:.0f} on a km2 at a time")
for lo, hi in ((250, 500), (500, 750), (750, 1000), (1000, 1500)):
    b = q[(q[:, 0] >= lo) & (q[:, 0] < hi)]
    if len(b) > 4: print(f"   {lo} to {hi} m: {len(b)}; width {np.percentile(b[:, 1], [10, 50, 90]).round(1)} m, height {np.percentile(b[:, 2], [10, 50, 90]).round(1)} m, lightness {np.percentile(b[:, 3], [10, 50, 90]).round(2)}")
if a.sheet and cut:
    cut.sort(key=lambda c: -c[0]); cells = []
    for _, c, name, w in cut[:60]: c = np.pad(c, ((0, 40 - c.shape[0]), (0, 80 - c.shape[1]), (0, 0))); c = cv2.resize(c, (320, 160), interpolation=cv2.INTER_NEAREST); cv2.putText(c, f"{name} {w[0]:.0f} m", (4, 14), 0, .45, (255, 255, 0), 1); cells.append(c)
    cells += [np.zeros_like(cells[0])] * (-len(cells) % 6); Image.fromarray(np.vstack([np.hstack(cells[i:i + 6]) for i in range(0, len(cells), 6)])).save(a.sheet, quality=90)

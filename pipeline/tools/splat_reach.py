"""How far a capture's splat is worth keeping in each direction: where its photos saw the ground well enough for the
splat to hold up, so the app's synthetic terrain can start only where the splat's own surroundings give out
(crop_center.py --reach). The older scenes were cut to a fixed circle just past the walls; the dense drone captures
of November 2026 hold good ground much farther out, and unevenly round the site.

A ground cell (1 m, heights from the model's points) counts as well seen by a photo that has it in frame from at
least --min-elevation degrees above the cell's horizon (default 15: shallower views give the needles and smears that
crop_center.py fights) and at --min-density pixels per metre of ground or more, foreshortening counted (default 12,
8 cm of ground a pixel, at the dataset's size). A cell is good with --min-views such photos (default 5) spread over
at least --min-spread degrees round it (default 40: the splat needs parallax). Per direction (5 degree wedges round
the centre) the reach is where good cells stop: the radius at which under 60% of the wedge's cells are good for 4 m
running. Smoothed round the circle. Writes <out.json>:
  {"azimuth_step": 5, "fade": [72 radii in metres, by compass bearing from north, clockwise], "cut": [...],
   "min": .., "median": .., "max": ..}   (cut = fade + a quarter of it, at least 4 m)
and <out>.jpg: the good cells (green), the reach (yellow), the cameras (blue), 10 m rings; north up.

With --renders <dir> --photos <names...> (eval_views.py renders of held-out photos) it also prints how sharp the
render is against the photo (ratio of local contrast, 1 = as sharp) inside the fade, between fade and cut and beyond:
the check that the rule finds where the splat is good.

Usage: uvp tools/splat_reach.py <scene dir> <frame.json> <out.json> [--keep list] [--renders dir --photos ...]
"""
import argparse
import json
import os

import numpy as np
import pycolmap
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, median_filter, uniform_filter1d

ap = argparse.ArgumentParser()
ap.add_argument("scene"); ap.add_argument("frame"); ap.add_argument("out")
ap.add_argument("--keep")
ap.add_argument("--half", type=int, default=140, help="metres: the grid's half side")
ap.add_argument("--min-elevation", type=float, default=15.0)
ap.add_argument("--min-density", type=float, default=12.0)
ap.add_argument("--min-views", type=int, default=5)
ap.add_argument("--min-spread", type=float, default=40.0)
ap.add_argument("--grid", help="also save the cell maps here (.npz: good, views, ground, points, half, xyz), for splat_only.py")
ap.add_argument("--renders"); ap.add_argument("--photos", nargs="+")
a = ap.parse_args()
frame = json.load(open(a.frame)); c0 = np.array(frame["center"], dtype=float)
rec = pycolmap.Reconstruction(os.path.join(a.scene, "dataset", "sparse", "0"))
keep = {l.strip() for l in open(a.keep)} if a.keep else None
ims = sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name)
train = [im for im in ims if keep is None or im.name in keep]
H = a.half; n = 2 * H
# ground heights: the model's points per 1 m cell (30th percentile), holes filled from the nearest cell, smoothed
pts = np.array([p.xyz for p in rec.points3D.values()]) - c0
m = (np.abs(pts[:, 0]) < H) & (np.abs(pts[:, 1]) < H); pts = pts[m]
ci = (pts[:, 1] + H).astype(int); cj = (pts[:, 0] + H).astype(int)   # row: north, column: east
order = np.lexsort((pts[:, 2], ci * n + cj)); key = (ci * n + cj)[order]; z = pts[order, 2]
start = np.r_[0, np.nonzero(np.diff(key))[0] + 1]; count = np.diff(np.r_[start, len(key)])
ground = np.full(n * n, np.nan); ground[key[start]] = z[start + (0.3 * (count - 1)).astype(int)]
ground = ground.reshape(n, n); have = ~np.isnan(ground)
idx = distance_transform_edt(~have, return_distances=False, return_indices=True)
ground = median_filter(ground[tuple(idx)], 5)
yy, xx = np.mgrid[0:n, 0:n]
cells = np.stack([xx + 0.5 - H, yy + 0.5 - H, ground], -1).reshape(-1, 3)   # east, north, up from the centre
views = np.zeros(len(cells), np.int32)
amin = np.full(len(cells), 1e9); amax = np.full(len(cells), -1e9); asum = np.zeros((len(cells), 2))
for im in train:
    cam = rec.cameras[im.camera_id]; fx, fy, cx, cy = cam.params[:4]
    M = im.cam_from_world().matrix(); C = im.projection_center() - c0
    v = cells - C; dist = np.linalg.norm(v, axis=1)
    pc = v @ M[:, :3].T
    ok = pc[:, 2] > 0.5
    u = fx * pc[:, 0] / np.maximum(pc[:, 2], 1e-6) + cx; w = fy * pc[:, 1] / np.maximum(pc[:, 2], 1e-6) + cy
    ok &= (u > 0.02 * cam.width) & (u < 0.98 * cam.width) & (w > 0.02 * cam.height) & (w < 0.98 * cam.height)
    sin_el = -v[:, 2] / np.maximum(dist, 1e-6)
    ok &= sin_el > np.sin(np.radians(a.min_elevation))
    ok &= fx * sin_el / np.maximum(dist, 1e-6) >= a.min_density
    views += ok
    az = np.arctan2(-v[:, 0], -v[:, 1])[ok]     # bearing of the camera from the cell
    asum[ok] += np.stack([np.sin(az), np.cos(az)], 1)
# spread of the viewing directions: from the mean resultant length (1 = all from one side)
R = np.linalg.norm(asum, axis=1) / np.maximum(views, 1)
spread = np.degrees(np.sqrt(np.maximum(-2 * np.log(np.clip(R, 1e-6, 1)), 0))) * 2   # about two circular standard deviations
good = ((views >= a.min_views) & (spread >= a.min_spread)).reshape(n, n)
if a.grid:   # 1 m cells, row: north, column: east, the centre at (half, half)
    npts = np.zeros(n * n, np.int32); np.add.at(npts, ci * n + cj, 1)
    np.savez_compressed(a.grid, good=good, views=views.reshape(n, n), ground=ground.astype(np.float32),
                        points=npts.reshape(n, n), half=H, xyz=pts.astype(np.float32))
# reach per 5 degree wedge
step = 5; nb = 360 // step
east, north = cells[:, 0].reshape(n, n), cells[:, 1].reshape(n, n)
r = np.hypot(east, north); bearing = (np.degrees(np.arctan2(east, north)) % 360)
wedge = (bearing // step).astype(int); ring = r.astype(int)
tot = np.zeros((nb, H)); gd = np.zeros((nb, H)); inr = ring < H
np.add.at(tot, (wedge[inr], ring[inr]), 1); np.add.at(gd, (wedge[inr], ring[inr]), good[inr])
# a wedge is thin near the centre: count its neighbours too
tot3 = tot + np.roll(tot, 1, 0) + np.roll(tot, -1, 0); gd3 = gd + np.roll(gd, 1, 0) + np.roll(gd, -1, 0)
frac = gd3 / np.maximum(tot3, 1)
fade = np.zeros(nb)
for b in range(nb):
    bad = 0; reach = 0
    for k in range(H):
        if frac[b, k] >= 0.6: reach = k + 1; bad = 0
        else:
            bad += 1
            if bad >= 4: break
    fade[b] = reach
raw = fade.copy()
fade = uniform_filter1d(median_filter(fade, 5, mode="wrap"), 3, mode="wrap")
fade = np.maximum(fade, 6.0)
cut = fade + np.maximum(4.0, 0.25 * fade)
json.dump({"azimuth_step": step, "fade": [round(float(x), 1) for x in fade], "cut": [round(float(x), 1) for x in cut],
           "min": round(float(fade.min()), 1), "median": round(float(np.median(fade)), 1), "max": round(float(fade.max()), 1),
           "rule": {"min_elevation": a.min_elevation, "min_density": a.min_density, "min_views": a.min_views, "min_spread": a.min_spread},
           "photos": len(train)}, open(a.out, "w"))
print(f"{os.path.basename(a.scene.rstrip('/'))}: {len(train)} photos; good ground {int(good.sum())} m2; reach by direction: "
      f"min {fade.min():.0f} m, median {np.median(fade):.0f} m, max {fade.max():.0f} m "
      f"(N {fade[0]:.0f}, E {fade[90 // step]:.0f}, S {fade[180 // step]:.0f}, W {fade[270 // step]:.0f})")
# picture
S = 4; img = Image.new("RGB", (n * S, n * S), (20, 20, 20)); px = img.load()
vv = views.reshape(n, n)
arr = np.zeros((n, n, 3), np.uint8); arr[..., 1] = np.where(good, 150, np.clip(vv * 12, 0, 70)); arr[..., 0] = np.where(good, 40, np.clip(vv * 12, 0, 70)); arr[..., 2] = 30
img = Image.fromarray(arr[::-1]).resize((n * S, n * S), Image.NEAREST); dr = ImageDraw.Draw(img)
P = lambda e, nn: ((e + H) * S, (H - nn) * S)
for rr in range(10, H, 10): dr.ellipse([P(-rr, rr), P(rr, -rr)], outline=(70, 70, 70))
for im in train:
    C = im.projection_center() - c0; x, y = P(C[0], C[1]); dr.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(60, 160, 255))
for prof, col in ((fade, (255, 230, 0)), (cut, (255, 120, 0))):
    poly = [P(prof[b] * np.sin(np.radians((b + 0.5) * step)), prof[b] * np.cos(np.radians((b + 0.5) * step))) for b in range(nb)]
    dr.line(poly + [poly[0]], fill=col, width=2)
dr.text((8, 8), f"{os.path.basename(a.scene.rstrip('/'))}: green = ground seen well, yellow = keep the splat to here (fade), orange = cut; rings 10 m; north up", fill="white")
img.save(os.path.splitext(a.out)[0] + ".jpg", quality=88)
if a.renders and a.photos:
    # sharpness of the render against the photo, by where each 32 px block's ray meets the ground
    sums = {k: [0.0, 0.0, 0] for k in ("inside the fade", "between fade and cut", "beyond the cut, to 1.5 times it", "farther")}
    byname = {im.name: im for im in ims}
    for name in a.photos:
        rp = os.path.join(a.renders, os.path.splitext(name)[0] + ".png")
        if name not in byname or not os.path.exists(rp): continue
        im = byname[name]; cam = rec.cameras[im.camera_id]; fx, fy, cx, cy = cam.params[:4]
        ph = np.asarray(Image.open(os.path.join(a.scene, "dataset", "images", name)).convert("L"), np.float32)
        rd = np.asarray(Image.open(rp).convert("L").resize((ph.shape[1], ph.shape[0])), np.float32)
        lap = lambda g: g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
        B = 32; hh, ww = (ph.shape[0] - 2) // B, (ph.shape[1] - 2) // B
        blk = lambda g: (lap(g)[:hh * B, :ww * B] ** 2).reshape(hh, B, ww, B).mean((1, 3))
        ep, er = blk(ph), blk(rd)
        Rw = im.cam_from_world().rotation.matrix().T; C = im.projection_center() - c0
        vs, us = np.mgrid[0:hh, 0:ww]; u = us * B + B / 2 + 1; w = vs * B + B / 2 + 1
        d = np.stack([(u - cx) / fx, (w - cy) / fy, np.ones_like(u, float)], -1) @ Rw.T
        t = np.where(d[..., 2] < -0.02, (0.0 - C[2]) / d[..., 2], np.nan)   # the plane at the centre's height
        for _ in range(3):   # then the ground's own height there
            e = C[0] + d[..., 0] * t; nn = C[1] + d[..., 1] * t
            gi = np.clip((nn + H).astype(int), 0, n - 1); gj = np.clip((e + H).astype(int), 0, n - 1)
            gz = np.where(np.isfinite(t) & (np.abs(e) < H) & (np.abs(nn) < H), ground[np.nan_to_num(gi, nan=0).astype(int), np.nan_to_num(gj, nan=0).astype(int)], np.nan)
            t = np.where(d[..., 2] < -0.02, (gz - C[2]) / d[..., 2], np.nan)
        e = C[0] + d[..., 0] * t; nn = C[1] + d[..., 1] * t; rr = np.hypot(e, nn)
        bb = ((np.degrees(np.arctan2(e, nn)) % 360) // step)
        okb = np.isfinite(rr) & (ep > 4.0)
        f_here = fade[np.nan_to_num(bb, nan=0).astype(int)]; c_here = cut[np.nan_to_num(bb, nan=0).astype(int)]
        for k, sel in (("inside the fade", rr < f_here), ("between fade and cut", (rr >= f_here) & (rr < c_here)),
                       ("beyond the cut, to 1.5 times it", (rr >= c_here) & (rr < 1.5 * c_here)), ("farther", rr >= 1.5 * c_here)):
            s = okb & sel; sums[k][0] += er[s].sum(); sums[k][1] += ep[s].sum(); sums[k][2] += int(s.sum())
    print("  render sharpness against the photos (local contrast, 1 = equal): " +
          "; ".join(f"{k} {v[0] / v[1]:.2f} ({v[2]} blocks)" for k, v in sums.items() if v[2]))

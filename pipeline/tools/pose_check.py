"""Looks for photos that would hurt a training, in a scene folder made by sfm.sh (GPS-aligned model, undistorted
dataset): the kinds found at earlier sites (README, "Troubleshooting" and the Pircas de Amaro notes).

  not placed   the mapper left the photo out (it is not in the training set anyway)
  no GPS       no fix in the EXIF (DJI writes 0, 0): the GPS check can't see it, so it is judged on the other tests
  misplaced    its position in the model is far from its GPS position, after fitting the model to the GPS
               (over --gps-max metres, default 4, and over 5 times the set's median)
  weak         few points (under a fifth of the set's median) or fewer than 5 photos sharing 50 points with it:
               the weakly connected close-ups that put haze over Pircas de Amaro
  error        mean reprojection error over twice the set's median and over 1.5 px
  blurred      sharpness (variance of the Laplacian over the mean, on the dataset image) under 0.3 of the median
  off-site     under 5% of its points lie within the site (--radius metres of the centre, default: analysis.json's
               centre and 1.5 times the median camera distance) and it is not aimed at the centre either (its axis
               passes over 3 m and over half the radius away): it looks at something else. A photo aimed at a thin
               subject (a cactus against the hills) has nearly all its points on the background and stays
Notes only (kept): close-up = its points are under 0.3 of the set's median distance away.

Photos flagged misplaced, weak, error, blurred or off-site are left out of <scene dir>/keep_checked.txt (one name a
line: the photos to train on). Writes <scene dir>/pose_check.json with every photo's numbers and flags.

Usage: uvp tools/pose_check.py <scene dir> <photo dir> [--gps-max 4] [--radius m] [--center x y z]
"""
import argparse
import json
import os

import numpy as np
import pycolmap
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("scene"); ap.add_argument("photos")
ap.add_argument("--gps-max", type=float, default=4.0)
ap.add_argument("--radius", type=float)
ap.add_argument("--center", type=float, nargs=3)
a = ap.parse_args()
rec = pycolmap.Reconstruction(os.path.join(a.scene, "dataset", "sparse", "0"))
all_names = sorted(f for f in os.listdir(a.photos) if f.lower().endswith((".jpg", ".jpeg")))
ims = {im.name: im for im in rec.images.values() if im.has_pose}
names = sorted(ims)
xyz = {pid: p.xyz for pid, p in rec.points3D.items()}


def gps(name):
    e = Image.open(os.path.join(a.photos, name)).getexif().get_ifd(0x8825)
    if 2 not in e or 4 not in e: return None
    d = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
    lat, lon = d(e[2]) * (-1 if e.get(1) == "S" else 1), d(e[4]) * (-1 if e.get(3) == "W" else 1)
    return None if abs(lat) < 1e-6 and abs(lon) < 1e-6 else (lat, lon)


pos = np.array([ims[n].projection_center() for n in names])
centre = np.array(a.center) if a.center else np.array(json.load(open(os.path.join(a.scene, "analysis.json")))["center_enu"])
out_dist = np.hypot(*(pos[:, :2] - centre[:2]).T)
radius = a.radius or 1.5 * float(np.median(out_dist))
rows, pts_of = {}, {}
for n in names:
    im = ims[n]; cam = rec.cameras[im.camera_id]
    m = im.cam_from_world().matrix()
    ids, uv = [], []
    for p2 in im.points2D:
        if p2.has_point3D() and p2.point3D_id in xyz: ids.append(p2.point3D_id); uv.append(p2.xy)
    if not ids:
        rows[n] = {"points": 0}; pts_of[n] = set(); continue
    X = np.array([xyz[i] for i in ids]); uv = np.array(uv)
    c = X @ m[:, :3].T + m[:, 3]
    fx, fy, cx, cy = cam.params[:4] if len(cam.params) >= 4 else (cam.params[0], cam.params[0], cam.params[1], cam.params[2])
    proj = np.stack([fx * c[:, 0] / c[:, 2] + cx, fy * c[:, 1] / c[:, 2] + cy], 1)
    g = Image.open(os.path.join(a.scene, "dataset", "images", n)).convert("L")
    g = np.asarray(g.resize((g.width // 2, g.height // 2), Image.BILINEAR), dtype=np.float32)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    axis = m[2, :3]; to_c = centre - im.projection_center()
    rows[n] = {"points": len(ids), "depth": float(np.median(c[:, 2])), "reproj": float(np.linalg.norm(proj - uv, axis=1).mean()),
               "axis_miss": float(np.linalg.norm(np.cross(to_c, axis))) if to_c @ axis > 0 else 1e3,
               "sharp": float(lap.var() / max(g.mean(), 1.0)),
               "on_site": float((np.hypot(*(X[:, :2] - centre[:2]).T) < radius).mean())}
    pts_of[n] = set(ids)
# photos sharing at least 50 points
owner = {}
for n in names:
    for i in pts_of[n]: owner.setdefault(i, []).append(n)
share = {n: {} for n in names}
for i, ns in owner.items():
    for x in ns:
        d = share[x]
        for y in ns:
            if y != x: d[y] = d.get(y, 0) + 1
for n in names: rows[n]["partners"] = sum(v >= 50 for v in share[n].values())
# GPS fit: the model is East-North-Up metres, so only an offset is unknown
g = {n: gps(n) for n in all_names}
have = [n for n in names if g[n]]
if have:
    lat0, lon0 = np.median([g[n][0] for n in have]), np.median([g[n][1] for n in have])
    en = {n: np.array([(g[n][1] - lon0) * 111_320.0 * np.cos(np.radians(lat0)), (g[n][0] - lat0) * 110_850.0]) for n in have}
    off = np.median([ims[n].projection_center()[:2] - en[n] for n in have], 0)
    for n in have: rows[n]["gps_error"] = float(np.linalg.norm(ims[n].projection_center()[:2] - en[n] - off))
med = lambda k: float(np.median([r[k] for r in rows.values() if k in r])) if any(k in r for r in rows.values()) else 0.0
M = {k: med(k) for k in ("points", "depth", "reproj", "sharp", "gps_error")}
report = {"medians": M, "radius": radius, "photos": {}}
drop_kinds = ("misplaced", "weak", "error", "blurred", "off-site")
for n in all_names:
    if n not in rows:
        report["photos"][n] = {"flags": ["not placed"] + ([] if g[n] else ["no GPS"])}; continue
    r, f = rows[n], []
    if not g[n]: f.append("no GPS")
    if r.get("gps_error", 0) > max(a.gps_max, 5 * M["gps_error"]): f.append("misplaced")
    if r["points"] < 0.2 * M["points"] or r["partners"] < 5: f.append("weak")
    if r.get("reproj", 0) > max(1.5, 2 * M["reproj"]): f.append("error")
    if r.get("sharp", M["sharp"]) < 0.3 * M["sharp"]: f.append("blurred")
    if r.get("on_site", 1) < 0.05 and r.get("axis_miss", 0) > max(3.0, 0.5 * radius): f.append("off-site")
    if r.get("depth", M["depth"]) < 0.3 * M["depth"]: f.append("close-up")
    report["photos"][n] = {**{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, "flags": f}
keep = [n for n in names if not set(report["photos"][n]["flags"]) & set(drop_kinds)]
json.dump(report, open(os.path.join(a.scene, "pose_check.json"), "w"), indent=0)
open(os.path.join(a.scene, "keep_checked.txt"), "w").write("\n".join(keep) + "\n")
count = lambda k: sum(k in p["flags"] for p in report["photos"].values())
print(f"{os.path.basename(a.scene.rstrip('/'))}: {len(all_names)} photos, {len(names)} placed, {len(keep)} kept; medians: {M['points']:.0f} points, "
      f"{M['depth']:.1f} m to its points, {M['reproj']:.2f} px, GPS error {M['gps_error']:.2f} m; site radius {radius:.0f} m")
print("  " + ", ".join(f"{k} {count(k)}" for k in ("not placed", "no GPS", "misplaced", "weak", "error", "blurred", "off-site", "close-up")))
for n in all_names:
    p = report["photos"][n]
    if set(p["flags"]) - {"close-up"}:
        print(f"  {n}: {', '.join(p['flags'])}" + (f" ({p.get('points', 0)} points, {p.get('partners', 0)} partners, {p.get('depth', 0):.1f} m, "
              f"{p.get('reproj', 0):.2f} px, GPS {p.get('gps_error', -1):.1f} m, sharp {p.get('sharp', 0) / max(M['sharp'], 1e-9):.2f}x, on site {p.get('on_site', 0):.0%})" if "points" in p else ""))

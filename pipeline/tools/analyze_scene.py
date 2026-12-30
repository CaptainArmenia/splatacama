"""Locate the pirca in a GPS-aligned (ENU, meters) COLMAP model and produce everything the later steps need.

- center: least-squares point closest to all camera viewing axes (the drone orbits the pirca),
  then dropped to local ground height.
- lat/lng of the center: from an affine fit of camera ENU positions to their EXIF GPS.
- a top-down render of sparse points with a 1 m grid, to read off the pirca diameter.
- a preview JPEG: the oblique photo whose viewing axis passes closest to the center, cropped square around it.

Usage: analyze_scene.py <scene dir, e.g. ~/datasets/pircas-work/Pirca_1> <original image dir>
"""
import json
import os
import sys

import numpy as np
import pycolmap
from PIL import Image, ImageDraw

scene_dir, image_dir = sys.argv[1], sys.argv[2]
rec = pycolmap.Reconstruction(os.path.join(scene_dir, "sparse_enu"))

images = list(rec.images.values())
centers = np.array([im.projection_center() for im in images])
# Viewing axis in world frame: third row of the world-to-camera rotation.
axes = np.array([im.cam_from_world().rotation.matrix()[2] for im in images])


def closest_point(c, d, w):
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for ci, di, wi in zip(c, d, w):
        P = np.eye(3) - np.outer(di, di)
        A += wi * P
        b += wi * P @ ci
    return np.linalg.solve(A, b)


# Iteratively reweighted so stray shots (looking at the horizon, mapping passes) don't pull the center.
w = np.ones(len(images))
for _ in range(10):
    p = closest_point(centers, axes, w)
    t = ((p - centers) * axes).sum(1)
    dist = np.linalg.norm(centers + t[:, None] * axes - p, axis=1)
    w = 1 / np.maximum(dist, 0.5)
    w[t < 0] = 0

pts = np.array([pt.xyz for pt in rec.points3D.values()])
cols = np.array([pt.color for pt in rec.points3D.values()])
horiz = np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1])
ring = (horiz > 4) & (horiz < 10)
ground_z = float(np.median(pts[ring, 2])) if ring.sum() > 50 else float(np.median(pts[horiz < 10, 2]))
center = np.array([p[0], p[1], ground_z])

# Affine ENU -> (lat, lng) from camera positions and their EXIF GPS.
def exif_latlng(path):
    g = Image.open(path).getexif().get_ifd(0x8825)
    if 2 not in g or 4 not in g:
        return None
    lat = sum(float(x) / 60 ** i for i, x in enumerate(g[2])) * (-1 if g.get(1) == "S" else 1)
    lng = sum(float(x) / 60 ** i for i, x in enumerate(g[4])) * (-1 if g.get(3) == "W" else 1)
    if abs(lat) < 1e-6 and abs(lng) < 1e-6:  # no fix: DJI writes 0, 0
        return None
    return lat, lng


gps, enu = [], []
for im, c in zip(images, centers):
    ll = exif_latlng(os.path.join(image_dir, im.name))
    if ll is None:
        continue
    gps.append(ll)
    enu.append(c[:2])
gps, enu = np.array(gps), np.array(enu)
# Some drone photos carry a wildly wrong GPS fix (Pirka 4 of the second batch had a few thousands of km off): fit,
# drop the photos more than 5 m off the fit (and at least the worst tenth), refit.
X = np.hstack([enu, np.ones((len(enu), 1))])
keep = np.ones(len(gps), bool)
for _ in range(3):
    coef, *_ = np.linalg.lstsq(X[keep], gps[keep], rcond=None)
    miss = np.abs(X @ coef - gps).max(axis=1) * 111_000
    keep = miss <= max(5.0, np.quantile(miss, 0.9))
coef, *_ = np.linalg.lstsq(X[keep], gps[keep], rcond=None)
lat, lng = np.array([center[0], center[1], 1.0]) @ coef
fit_err_m = float(np.abs(X[keep] @ coef - gps[keep]).max() * 111_000)
gps_dropped = int((~keep).sum())

# Top-down render of sparse points around the center, 1 m grid.
half, res = 12.0, 800
img = Image.new("RGB", (res, res), (0, 0, 0))
drw = ImageDraw.Draw(img)
sel = (np.abs(pts[:, 0] - center[0]) < half) & (np.abs(pts[:, 1] - center[1]) < half)
order = np.argsort(pts[sel, 2])
for (x, y, _), col in zip(pts[sel][order], cols[sel][order]):
    u = (x - center[0] + half) / (2 * half) * res
    v = (center[1] - y + half) / (2 * half) * res  # north up
    drw.point((u, v), tuple(int(c) for c in col))
for m in range(-int(half), int(half) + 1):
    g = (m + half) / (2 * half) * res
    shade = (90, 90, 90) if m % 5 else (200, 60, 60)
    drw.line([(g, 0), (g, res)], fill=shade, width=1)
    drw.line([(0, g), (res, g)], fill=shade, width=1)
img.save(os.path.join(scene_dir, "topdown_1m_grid.png"))

# Preview: an oblique shot (axis 25-55 degrees below horizontal) aimed closest at the center.
best = None
for im, c, a in zip(images, centers, axes):
    pitch = np.degrees(np.arcsin(-a[2]))
    if not 25 <= pitch <= 55:
        continue
    t = (center - c) @ a
    miss = np.linalg.norm(c + t * a - center)
    if t > 0 and (best is None or miss < best[0]):
        best = (miss, im)
preview = None
if best:
    im = best[1]
    cam = rec.cameras[im.camera_id]
    uv = cam.img_from_cam(im.cam_from_world() * center)
    src = Image.open(os.path.join(image_dir, im.name))
    sx, sy = src.width / cam.width, src.height / cam.height
    cx, cy = uv[0] * sx, uv[1] * sy
    side = min(src.width, src.height)
    left = int(np.clip(cx - side / 2, 0, src.width - side))
    top = int(np.clip(cy - side / 2, 0, src.height - side))
    out = src.crop((left, top, left + side, top + side)).resize((1024, 1024), Image.LANCZOS)
    preview = os.path.join(scene_dir, "preview.jpg")
    out.save(preview, quality=88)

def preview_direction(im):
    """Where the preview camera sits relative to the center, and the --heading for ply_to_splat.py that puts
    the viewer's fixed start camera [7, -2.5, 5] (azimuth atan2(7, 5) from north, toward east) on that side."""
    off = im.projection_center() - center
    azimuth = np.degrees(np.arctan2(off[0], off[1]))
    viewer_azimuth = np.degrees(np.arctan2(7, 5))
    return {
        "preview_camera_azimuth_deg": round(float(azimuth), 1),
        "preview_camera_horizontal_m": round(float(np.hypot(off[0], off[1])), 2),
        "preview_camera_height_m": round(float(off[2]), 2),
        "heading_for_viewer": round(float((viewer_azimuth - azimuth + 180) % 360 - 180), 1),
    }


print(json.dumps({
    "registered_images": len(images),
    "points": len(pts),
    "center_enu": center.round(3).tolist(),
    "ground_z": round(ground_z, 3),
    "lat": round(float(lat), 6),
    "lng": round(float(lng), 6),
    "gps_fit_max_error_m": round(fit_err_m, 2),
    "gps_dropped": gps_dropped,
    "median_axis_miss_m": round(float(np.median(dist[w > 0])), 2),
    "preview_from": best[1].name if best else None,
    "preview_axis_miss_m": round(float(best[0]), 2) if best else None,
    **(preview_direction(best[1]) if best else {}),
}, indent=2))

"""Compare a site's camera poses from different feature matchers: SIFT (<scene>_sift), ALIKED + LightGlue (<scene>)
and DISK + LightGlue (<scene>_dk), each folder's sparse_enu model. Per model: photos placed, points, mean
reprojection error and track length, and how far the photos sit from their GPS positions after a robust similarity
fit (median, 90th percentile, worst, and how many are more than 1 m and 3 m off; the drone's GPS itself wanders
about 0.3 m). Then, for each pair of models, how far the photos both placed are from each other after a similarity
fit, and which photos differ by more than 1 m.

Usage: sfm_compare.py <photo dir> <label=scene dir>...   e.g. sfm_compare.py ~/datasets/pircas2/"Pirka 8"
       SIFT=Pirka_8_sift ALIKED=Pirka_8 DISK=Pirka_8_dk
"""
import itertools
import os
import sys

import numpy as np
import pycolmap
from PIL import Image

photo_dir, specs = sys.argv[1], [s.split("=", 1) for s in sys.argv[2:]]
total = len([f for f in os.listdir(photo_dir) if f.lower().endswith((".jpg", ".jpeg"))])


def gps(name):
    e = Image.open(os.path.join(photo_dir, name)).getexif().get_ifd(0x8825)
    if 2 not in e or 4 not in e:
        return None
    deg = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
    lat, lon = deg(e[2]) * (-1 if e.get(1) == "S" else 1), deg(e[4]) * (-1 if e.get(3) == "W" else 1)
    alt = float(e.get(6, 0)) * (-1 if e.get(5) == b"\x01" else 1)
    return None if abs(lat) < 1e-6 and abs(lon) < 1e-6 else (lat, lon, alt)


def ecef(lat, lon, alt):
    a, e2 = 6378137.0, 6.69437999014e-3
    la, lo = np.radians(lat), np.radians(lon)
    n = a / np.sqrt(1 - e2 * np.sin(la) ** 2)
    return np.stack([(n + alt) * np.cos(la) * np.cos(lo), (n + alt) * np.cos(la) * np.sin(lo),
                     (n * (1 - e2) + alt) * np.sin(la)], -1)


def enu(llh, origin):
    la, lo = np.radians(origin[0]), np.radians(origin[1])
    rot = np.array([[-np.sin(lo), np.cos(lo), 0],
                    [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                    [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])
    return (ecef(*np.asarray(llh).T) - ecef(*origin)) @ rot.T


def fit(a, b):
    """Distances from a to b after the similarity that best maps a onto b, refitted twice on the closer 80%."""
    keep = np.ones(len(a), bool)
    for _ in range(3):
        ma, mb = a[keep].mean(0), b[keep].mean(0)
        u, s, vt = np.linalg.svd((b[keep] - mb).T @ (a[keep] - ma))
        d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
        r = u @ d @ vt
        scale = (s * np.diag(d)).sum() / ((a[keep] - ma) ** 2).sum()
        err = np.linalg.norm(scale * (a - ma) @ r.T + mb - b, axis=1)
        keep = err <= np.percentile(err, 80)
    return err


models = {}
for label, d in specs:
    path = os.path.join(d, "sparse_enu")
    if not os.path.isfile(os.path.join(path, "images.bin")):
        print(f"{label}: no model in {path}")
        continue
    rec = pycolmap.Reconstruction(path)
    c = {im.name: im.projection_center() for im in rec.images.values() if im.has_pose}
    models[label] = c
    fixes = {n: g for n in sorted(c) if (g := gps(n))}
    names = sorted(fixes)
    e = fit(np.array([c[n] for n in names]), enu([fixes[n] for n in names], np.array(fixes[names[0]])))
    worst = names[int(np.argmax(e))]
    print(f"{label} ({d}): {len(c)} of {total} photos, {rec.num_points3D():,} points, reprojection "
          f"{rec.compute_mean_reprojection_error():.2f} px, track length {rec.compute_mean_track_length():.2f}; from GPS "
          f"{np.median(e):.2f} m median, {np.percentile(e, 90):.2f} m 90th percentile, {e.max():.2f} m worst ({worst}), "
          f"{int((e > 1).sum())} over 1 m, {int((e > 3).sum())} over 3 m")
for (la, a), (lb, b) in itertools.combinations(models.items(), 2):
    common = sorted(set(a) & set(b))
    if len(common) < 4:
        print(f"{la} against {lb}: only {len(common)} photos in both")
        continue
    e = fit(np.array([a[n] for n in common]), np.array([b[n] for n in common]))
    far = [f"{n} {v:.1f} m" for n, v in sorted(zip(common, e), key=lambda t: -t[1]) if v > 1]
    print(f"{la} against {lb}: {len(common)} photos in both, {np.median(e):.3f} m apart (median), {e.max():.2f} m worst; "
          f"more than 1 m apart: {len(far)}" + (" (" + ", ".join(far[:8]) + (", ..." if len(far) > 8 else "") + ")" if far else ""))
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a or only_b:
        print(f"    only in {la}: {len(only_a)} {' '.join(only_a[:10])}; only in {lb}: {len(only_b)} {' '.join(only_b[:10])}")

"""How a site's photos are laid out for training: for every photo, where it stands (distance from the site's centre,
height above the site), how far it is from what it sees (median depth of its reconstructed points), how far off the
centre it looks, how many points it has and how many other photos share at least --shared of them. Draws a plan view
(circle = photo, line = where it looks, colour = height) and prints the groups.

Usage: camera_layout.py <scene dir with dataset/sparse/0> <scene id> <out.jpg> [--shared 50]
"""
import argparse
import json
import os

import numpy as np
import pycolmap
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("scene")
ap.add_argument("scene_id")
ap.add_argument("out")
ap.add_argument("--shared", type=int, default=50)
args = ap.parse_args()
cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scenes.json")))[args.scene_id]
centre = np.array(cfg["center"], float)
drop = set(cfg.get("exclude", []))
rec = pycolmap.Reconstruction(os.path.join(args.scene, "dataset", "sparse", "0"))
xyz = {pid: p.xyz for pid, p in rec.points3D.items()}
rows, sets = [], {}
for im in rec.images.values():
    if not im.has_pose or im.name in drop:
        continue
    T = im.cam_from_world()
    R = T.rotation.matrix()
    c = im.projection_center()
    # a dataset whose photos or points were cut down afterwards still lists the points that went
    ids = [p.point3D_id for p in im.points2D if p.has_point3D() and p.point3D_id in xyz]
    sets[im.name] = set(ids)
    X = np.array([xyz[i] for i in ids]) if ids else np.zeros((0, 3))
    depth = float(np.median((X @ R.T + T.translation)[:, 2])) if len(X) else float("nan")
    look = R[2]
    rel = c - centre
    to_centre = -rel / np.linalg.norm(rel)
    # where the optical axis passes the centre, horizontally: the miss distance tells "looks at the site" better
    # than the angle does for a photo standing inside it
    l2 = look[:2] / max(np.linalg.norm(look[:2]), 1e-9)
    along = -rel[:2] @ l2
    miss = float(np.linalg.norm(rel[:2] + along * l2)) if along > 0 else float(np.linalg.norm(rel[:2]))
    rows.append(dict(name=im.name, c=c, look=look, dist=float(np.hypot(*rel[:2])), up=float(rel[2]), depth=depth,
                     off=float(np.degrees(np.arccos(np.clip(look @ to_centre, -1, 1)))), away=bool(along <= 0), miss=miss,
                     pitch=float(np.degrees(np.arcsin(-look[2]))), points=len(ids)))
for r in rows:
    r["partners"] = sum(1 for n, s in sets.items() if n != r["name"] and len(s & sets[r["name"]]) >= args.shared)
rows.sort(key=lambda r: r["name"])
print(f"{len(rows)} photos; site diameter {cfg['diameter']} m; fade {cfg['build'].get('fade')} m, cut {cfg['build'].get('cut')} m")
print("photo            from centre  height  sees at  pitch  off centre  misses by  points  partners")
for r in rows:
    print(f"{r['name']:16s} {r['dist']:8.1f} m {r['up']:6.1f} m {r['depth']:6.1f} m {r['pitch']:5.0f}  {r['off']:7.0f}    "
          f"{r['miss']:6.1f} m{'*' if r['away'] else ' '} {r['points']:6d} {r['partners']:6d}")
json.dump([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in rows],
          open(os.path.splitext(args.out)[0] + ".json", "w"))

# plan view, north up
S, half = 1400, max(max(r["dist"] for r in rows) * 1.15, cfg["build"].get("cut", 10) * 1.1)
img = Image.new("RGB", (S, S), "white")
d = ImageDraw.Draw(img)
px = lambda e, n: (S / 2 + (e - centre[0]) / half * S / 2, S / 2 - (n - centre[1]) / half * S / 2)
P = np.array([p.xyz for p in rec.points3D.values()])
for e, n in P[::2, :2]:
    x, y = px(e, n)
    if 0 <= x < S and 0 <= y < S:
        img.putpixel((int(x), int(y)), (170, 170, 170))
for rad, col in ((cfg["diameter"] / 2, (0, 0, 0)), (cfg["build"].get("fade", 0), (90, 160, 90)), (cfg["build"].get("cut", 0), (200, 80, 80))):
    if rad:
        a, b = px(centre[0] - rad, centre[1] + rad), px(centre[0] + rad, centre[1] - rad)
        d.ellipse([a, b], outline=col, width=2)
hs = np.array([r["up"] for r in rows])
for r in rows:
    t = np.clip((r["up"] - hs.min()) / max(np.ptp(hs), 1e-6), 0, 1)
    col = (int(255 * (1 - t)), int(60 + 80 * t), int(255 * t))  # red = low, blue = high
    x, y = px(r["c"][0], r["c"][1])
    reach = min(r["depth"] if np.isfinite(r["depth"]) else 2, half) * max(np.linalg.norm(r["look"][:2]), 0.05)
    l2 = r["look"][:2] / max(np.linalg.norm(r["look"][:2]), 1e-9)
    x2, y2 = px(r["c"][0] + l2[0] * reach, r["c"][1] + l2[1] * reach)
    d.line([x, y, x2, y2], fill=col, width=2)
    d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=col, outline=(0, 0, 0))
d.text((12, 10), f"{args.scene_id}: {len(rows)} photos, north up; red = low, blue = high ({hs.min():.1f} to {hs.max():.1f} m above the centre); "
       f"line = look direction, as long as the distance to what it sees; black ring = site, green = fade, red = cut", fill=(0, 0, 0))
img.save(args.out, quality=90)

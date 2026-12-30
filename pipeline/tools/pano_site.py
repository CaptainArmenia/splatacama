"""A registered 360 panorama (tools/pano_register.py) as the app shows it: web-sized images and the site's
landmarks.json `pano` entry, in the viewer's frame.

usage: uvp tools/pano_site.py <scene id> <pano.jpg> <pose.json> <out dir>

Writes <out dir>/<id>_pano360.jpg (8192 x 4096) and <id>_pano360_4k.jpg (4096 x 2048, for phones) and prints the
entry. The viewer's frame is ply_to_splat.py's (x east, y down, z north, turned by the scene's heading, the site's
centre at the origin) in viewer units (metres / metersPerUnit). `quaternion` (x, y, z, w) turns the panorama's frame
(a three.js camera looking at the image centre: x right, y up, z back) into it.
"""
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

Image.MAX_IMAGE_PIXELS = None


def viewer_from_enu(heading):
    enu_to_view = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
    h = np.radians(heading)
    turn = np.array([[np.cos(h), 0, np.sin(h)], [0, 1, 0], [-np.sin(h), 0, np.cos(h)]])
    return turn @ enu_to_view


def main():
    scene_id, pano_path, pose_path, out = sys.argv[1:5]
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    scene = json.load(open(os.path.join(here, "scenes.json")))[scene_id]
    pose = json.load(open(pose_path))
    meters_per_unit = scene["diameter"] / 8
    r = viewer_from_enu(scene["heading"])
    offset = np.array(pose["center_enu"]) - np.array(scene["center"])
    position = r @ offset / meters_per_unit
    quaternion = Rotation.from_matrix(r @ np.array(pose["enu_from_pano"])).as_quat()

    os.makedirs(out, exist_ok=True)
    im = Image.open(pano_path).convert("RGB")
    for width, suffix in ((8192, ""), (4096, "_4k")):
        dest = os.path.join(out, f"{scene_id}_pano360{suffix}.jpg")
        if not os.path.exists(dest):
            im.resize((width, width // 2), Image.LANCZOS).save(dest, quality=88, progressive=True, optimize=True)
    entry = {
        "url": f"{scene_id}_pano360.jpg",
        "smallUrl": f"{scene_id}_pano360_4k.jpg",
        "position": [round(float(v), 4) for v in position],
        "quaternion": [round(float(v), 6) for v in quaternion],
    }
    print(json.dumps({"id": scene_id, "pano": entry, "east_north_up_from_centre_m": offset.round(2).tolist()}))


if __name__ == "__main__":
    main()

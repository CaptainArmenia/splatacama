"""The pose of every registered photo of a site, in the app's frame: for the viewer's "Cámaras de las fotos" toggle,
which draws each as a wireframe pyramid, as COLMAP's viewer does.

usage: uvp tools/site_cameras.py <scene id> <model dir> <out.json> [<frame.json>]

<frame.json> ({"center": [e, n, u], "heading": degrees, "diameter": metres}) stands in for the scenes.json entry, for
a model that is still in its own frame (a new capture not yet moved onto its site's scene).

<model dir> is the COLMAP model the site's live splat was trained from (its sparse_enu/, East-North-Up metres): for
a site redone since (the ALIKED rerun kept the earlier models in Pirka_N_sift/), that earlier one, because the splat
and its photos' poses must share a frame. Writes
  {"cameras": [{"aspect": width / height, "fovY": degrees}, ...],
   "poses": [[x, y, z, qx, qy, qz, qw, camera index], ...],   one per photo, sorted by name
   "names": ["DJI_0019.JPG", ...]}
in the viewer's frame and units (ply_to_splat.py's: x east, y down, z north, turned by the scene's heading, the site's
centre at the origin, metres / metersPerUnit). The quaternion turns a three.js camera (x right, y up, looking along
-z) to the photo's.
"""
import json
import os
import sys

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation


def viewer_from_enu(heading):
    enu_to_view = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
    h = np.radians(heading)
    turn = np.array([[np.cos(h), 0, np.sin(h)], [0, 1, 0], [-np.sin(h), 0, np.cos(h)]])
    return turn @ enu_to_view


def main():
    scene_id, model, out = sys.argv[1:4]
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    scene = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else json.load(open(os.path.join(here, "scenes.json")))[scene_id]
    meters_per_unit = scene["diameter"] / 8
    r = viewer_from_enu(scene["heading"])
    centre = np.array(scene["center"])
    rec = pycolmap.Reconstruction(model)
    camera_index, cameras, poses, names = {}, [], [], []
    flip = np.diag([1.0, -1.0, -1.0])   # COLMAP's camera (y down, looking along z) to three.js's
    for image in sorted(rec.images.values(), key=lambda im: im.name):
        if not image.has_pose:
            continue
        cam = rec.cameras[image.camera_id]
        if image.camera_id not in camera_index:
            camera_index[image.camera_id] = len(cameras)
            fy = cam.focal_length_y if hasattr(cam, "focal_length_y") else cam.params[1]
            cameras.append({"aspect": round(cam.width / cam.height, 4),
                            "fovY": round(float(np.degrees(2 * np.arctan(cam.height / 2 / fy))), 2)})
        m = image.cam_from_world().matrix()
        world_from_cam = m[:, :3].T
        position = r @ (image.projection_center() - centre) / meters_per_unit
        q = Rotation.from_matrix(r @ world_from_cam @ flip).as_quat()
        poses.append([round(float(v), 3) for v in position] + [round(float(v), 5) for v in q]
                     + [camera_index[image.camera_id]])
        names.append(image.name)
    json.dump({"cameras": cameras, "poses": poses, "names": names}, open(out, "w"), separators=(",", ":"))
    p = np.array(poses)[:, :3] * meters_per_unit
    height = -p[:, 1]
    print(f"{scene_id}: {len(poses)} photos, {len(cameras)} camera(s) {cameras}, "
          f"{np.percentile(np.hypot(p[:, 0], p[:, 2]), [5, 50, 95]).round(0).tolist()} m out, "
          f"{np.percentile(height, [5, 50, 95]).round(0).tolist()} m up, {os.path.getsize(out) // 1024} KB")


if __name__ == "__main__":
    main()

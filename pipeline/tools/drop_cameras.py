"""Remove misregistered photos from a scene's models (sparse_enu and the undistorted dataset/sparse/0).

COLMAP's global mapper now and then places a photo far from the rest (Pirka 4 of the second batch had one 70 km
away), which would wreck training. Find them with the camera distances from the median camera; remove them here.

Usage: drop_cameras.py <scene dir> <photo name>...
"""
import os
import sys

import pycolmap

scene, names = sys.argv[1], set(sys.argv[2:])
for model in ("sparse_enu", "dataset/sparse/0"):
    path = os.path.join(scene, model)
    rec = pycolmap.Reconstruction(path)
    gone = [image.frame_id for image in rec.images.values() if image.name in names]
    for frame_id in gone:
        rec.deregister_frame(frame_id)
    rec.write(path)
    print(f"{model}: removed {len(gone)}, {rec.num_reg_images()} photos and {rec.num_points3D()} points left")

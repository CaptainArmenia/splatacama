"""video_lib.py: the drone's video of real waves, laid flat, for video_waves.py and foam_tile.py

A video folder holds video.json (video_cameras.py says what is in it), the frames and what video_cameras.py made of them. On the plane of the beach x runs the way the drone flew and y to the left of it, both in metres.
"""
import json, math, os
import cv2, numpy as np


class Video:
    def __init__(self, folder):
        self.folder = os.path.abspath(folder); self.set = json.load(open(self.at("video.json"))); z = np.load(self.at("solved.npz")); s = float(z["scale"]); self.names, self.T, self.C, self.R, self.points, self.lens = z["names"], z["T"], z["C"] * s, z["R"], z["P"] * s, z["lens"]
        if os.path.exists(self.at("plane.npz")): q = np.load(self.at("plane.npz")); self.c0, self.n, self.x, self.y = (q[k] for k in ("c0", "n", "x", "y"))

    def at(self, name): return os.path.join(self.folder, name)

    def nearest(self, second): return int(np.argmin(abs(self.T - second)))

    def frame(self, k): return cv2.imread(self.at(f"fr/{self.names[k]}"))

    def seen(self, k, X, Y, wide=1600):
        """Where frame k shows these places of the plane, in pixels of a picture that wide (below 0: behind the camera)"""
        G = self.c0 + X[..., None] * self.x + Y[..., None] * self.y; A = (G - self.C[k]) @ self.R[k].T; ok = A[..., 2] > 1; fx, fy, cx, cy = self.lens; z = np.maximum(A[..., 2], .1); s = wide / 1600; return np.where(ok, fx * A[..., 0] / z + cx, -9) * s, np.where(ok, fy * A[..., 1] / z + cy, -9) * s

    def flat(self, k, X, Y, im=None, how=cv2.INTER_LINEAR, **more):
        im = self.frame(k) if im is None else im; u, v = self.seen(k, X, Y, im.shape[1]); return cv2.remap(im, (u - .5).astype(np.float32), (v - .5).astype(np.float32), how, **more)


def ways(degrees):          # on the plane: the way the waves run, and to the left of it along their fronts
    a = math.radians(degrees); u = np.array([math.cos(a), math.sin(a)]); return u, np.array([-u[1], u[0]])

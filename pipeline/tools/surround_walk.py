"""The ground under a scene photographed on foot (scenes.json "walk": how high the camera was held, metres).

A phone model has no clean ground: bush tops in one place, stray splats 20 m down in another. But whoever took the photos walked
round the site, so the cameras less that height trace it. A plane through them, in the scene's frame, checked at Quebrada
Cachinales (24 Dec 2026): 0.07 m left over (median), and within some 0.3 m of the land measured from the photos 18 m out.
"""
import json, os
import numpy as np
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def config(folder):
    return json.load(open(os.path.join(WORK, "scenes.json"))).get(os.path.basename(os.path.normpath(folder)), {})


def ground(folder):
    """None, or the plane as a function of east and north (metres from the centre)."""
    held = config(folder).get("walk")
    if not held: return None
    c = np.load(os.path.join(folder, "cameras.npz"), allow_pickle=True)["C"].astype(float); A = np.c_[c[:, :2], np.ones(len(c))]; z = c[:, 2] - held; ok = np.ones(len(c), bool)
    for _ in range(5): p = np.linalg.lstsq(A[ok], z[ok], rcond=None)[0]; e = np.abs(z - A @ p); ok = e < 2.5 * np.median(e[ok]) + .05
    return lambda e, n: p[0] * e + p[1] * n + p[2]

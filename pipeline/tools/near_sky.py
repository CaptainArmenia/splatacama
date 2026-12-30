"""near_sky.py: the near ground's depth maps (env2/<scene>/near_a) without what they show in open sky. In a sky without clouds the measuring carries the depth of an outline on, and every photo agrees, white against
white: at Ña María (26 Dec 2026) that gave thousands of "measured" points in the air, and white puffs stood behind the rocks. The sky comes from surround_open.py (env2/<scene>/open.npz); a scene without that file stays as it is."""
import json, os
import cv2, numpy as np
FAR = 1e4; _open = {}; _who = {}


def sky(D, name):
    """Where the photo shows sky: half the depth map's size, 1 or 0; None without a mask."""
    if D not in _open:
        f = f"{D}/open.npz"; _open[D] = {str(n): o for n, o in zip(np.load(f"{D}/cameras.npz", allow_pickle=True)["names"], np.load(f)["open"])} if os.path.exists(f) else {}
    o = _open[D].get(name); return None if o is None else (o == 1).astype(np.uint8)


def nobody(D, name, d, to=0):
    """d without the places where people, animals and vehicles are (near_nobody.py's list, if there is one)."""
    if D not in _who: f = f"{D}/near_people.json"; _who[D] = (json.load(open(f)), int(np.load(f"{D}/cameras.npz", allow_pickle=True)["W"])) if os.path.exists(f) else ({}, 1)
    L, W = _who[D]; q = d.shape[1] / W
    if name in L: d = d.copy()
    for _, _, x0, y0, x1, y1 in L.get(name, []): gx, gy = .25 * (x1 - x0) + 3, .12 * (y1 - y0) + 3; d[max(int((y0 - gy) * q), 0):max(int((y1 + gy) * q) + 1, 0), max(int((x0 - gx) * q), 0):max(int((x1 + gx) * q) + 1, 0)] = to
    return d


def clear(D, name, d, through=False):
    """d without the sky: 0 there (not measured), and in the 4 pixels round it. through: FAR in the open sky instead, so that whatever stands before it is looked through, and -1 in the seam between (nothing can be told there)."""
    d = nobody(D, name, d, -1 if through else 0); s = sky(D, name)
    if s is None or not s.any(): return d
    size = d.shape[::-1]; wide = cv2.resize(cv2.dilate(s, np.ones((5, 5), np.uint8)), size, interpolation=cv2.INTER_NEAREST) > 0; d = d.copy(); d[wide] = -1 if through else 0
    if through: d[cv2.resize(cv2.erode(s, np.ones((9, 9), np.uint8)), size, interpolation=cv2.INTER_NEAREST) > 0] = FAR
    return d

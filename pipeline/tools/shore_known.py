"""shore_known.py <scene> <points.npz> [--least 1.2] [--pic out.jpg] [--dry]   (after shore_wet.py and a first shore_points.py)   rock that other photos measured isn't water in this one
shore_wet.py asks each photo by itself whether its "water" looks like water. A dark rock 150 m off, blue with haze, does. At Pircas de Amaro two photos from eye height took half of the big rock in the sea for water, though four from higher up had measured it to a few centimetres;
the training believed the two, and the rock got an arch the sea shone through. So the measured points (two photos at least agree on each) are drawn into every photo, the nearest in front: where one that stands --least metres over the sea falls on "water", and the photo is about as
dark or light there as the point, it's rock. Low rocks are left alone: the swell covers them in one photo and not in the next. The outlines follow the photo. Afterwards shore_wet.py --points once more: the rest of such a rock, which nobody measured, looks like the part that now counts as
rock. Then shore_points.py again.
LOOK at the picture: red became land, blue stayed water."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as ni
from shore_lib import Shore
from stamp_lib import front
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("points"); ap.add_argument("--least", type=float, default=1.2); ap.add_argument("--pic"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args(); t0 = time.time()
E = Shore(a.scene); z = np.load(a.points); firm = z["firm"] & (z["v"] >= 2); P, S, K = z["p"][firm].astype(np.float64), z["s"][firm].astype(np.float64), z["k"][firm].astype(np.float32); high = E.over(P) > a.least; light = K @ np.float32([.3, .59, .11]); wide = [i for i in E.have if os.path.exists(f"{E.D}/shore_mask/{E.names[i]}.png")]; Q = 2; dep = E.depths(E.have)


def one(i):
    m = E.mask(i); wet = m == 2
    if wet.sum() < 200: return i, m, m
    q = (P - E.C[i]) @ E.R[i].T; ok = (q[:, 2] > 3) & (np.abs(q[:, 0]) < q[:, 2] * (E.W / 2 / E.F + .02)) & (np.abs(q[:, 1]) < q[:, 2] * (E.H / 2 / E.F + .02)); j = np.flatnonzero(ok)
    if len(j) < 50: return i, m, m
    d, w = front(q[j], S[j] * 1.15, E.F / Q, E.W // Q, E.H // Q); hit = (w >= 0) & high[j][w]; im = E.photo(i); g = cv2.resize(cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2), (E.W // Q, E.H // Q), interpolation=cv2.INTER_AREA); given = np.where(hit, light[j][w], 0).astype(np.float32); n = cv2.blur(hit.astype(np.float32), (7, 7)); given = cv2.blur(given, (7, 7)) / np.maximum(n, 1e-3); own = dep[i][Q // 2::Q, Q // 2::Q][:hit.shape[0], :hit.shape[1]]; low = cv2.resize(wet.astype(np.uint8), (E.W // Q, E.H // Q), interpolation=cv2.INTER_NEAREST) > 0
    rock = hit & low & (np.abs(g - given) < 30 + .25 * given) & ~((own > 0) & (own < .8 * d)); rock = ni.binary_closing(np.pad(rock, 6), iterations=3)[6:-6, 6:-6] & low; lab, st = cv2.connectedComponentsWithStats(rock.astype(np.uint8), connectivity=8)[1:3]; big = st[:, 4] >= 40; big[0] = False; rock = big[lab]
    if not rock.any(): return i, m, m
    # at the rock's outline each pixel goes with what it looks like: the rock beside it, or the water (the points stick out over a crest by a quarter of a metre)
    big_ = cv2.resize(rock.astype(np.uint8), (E.W, E.H), interpolation=cv2.INTER_NEAREST); lab_ = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 1) * [1, 2, 2]; b = lambda v: cv2.blur(v.astype(np.float32), (41, 41)); core = cv2.erode(big_, np.ones((13, 13), np.uint8)) > 0; dry, sea = (m == 0) | core, wet & (cv2.dilate(big_, np.ones((15, 15), np.uint8)) == 0); wd, ws = b(dry), b(sea); off = lambda on, w: np.abs(lab_ - np.stack([b(lab_[..., c] * on) for c in range(3)], -1) / np.maximum(w, 1e-4)[..., None]).sum(-1); keep = (ws < .03) | (off(dry, wd) < off(sea, ws)) | (wd < .03) & core; new = m.copy(); new[(big_ > 0) & wet & (cv2.medianBlur(keep.astype(np.uint8), 5) > 0)] = 0
    lab, st = cv2.connectedComponentsWithStats((new == 2).astype(np.uint8), connectivity=8)[1:3]; new[(st[:, 4] < 60)[lab] & (new == 2)] = 0
    if not a.dry: cv2.imwrite(f"{E.D}/shore_mask/{E.names[i]}.png", new)
    return i, m, new


with ThreadPoolExecutor(5) as ex: R = list(ex.map(one, wide))
gain = {i: ((m == 2) & (n == 0)).sum() for i, m, n in R}; T = sorted(R, key=lambda v: -gain[v[0]]); print(f"{sum(v > 0 for v in gain.values())} of {len(wide)} photos took measured rock for water, {sum(gain.values()) / max(sum((m == 2).sum() for _, m, _ in R), 1):.1%} of all the water; the most: " + ", ".join(f"{E.names[i][4:8]} {gain[i] / E.W / E.H:.1%} of the picture" for i, *_ in T[:8]) + f"; {time.time() - t0:.0f} s")
if a.pic:
    O = []
    for i, m, n in T[:8]:
        im = E.photo(i); o = im.copy(); o[n == 2] = o[n == 2] * .6 + np.array([200, 120, 0]) * .4; r = (m == 2) & (n == 0); o[r] = o[r] * .55 + np.array([0, 0, 255]) * .45; y, x = np.nonzero(r) if r.any() else (np.array([0]), np.array([0])); h, w = E.H * .45, E.W * .45; y0, x0 = int(np.clip(y.mean() - h / 2, 0, E.H - h)), int(np.clip(x.mean() - w / 2, 0, E.W - w)); c = np.hstack([v[y0:y0 + int(h), x0:x0 + int(w)] for v in (im, o)]); cv2.putText(c, E.names[i][4:8], (12, 34), 0, 1, (255, 255, 255), 3); O.append(cv2.resize(c, None, fx=.8, fy=.8, interpolation=cv2.INTER_AREA))
    cv2.imwrite(a.pic, np.vstack([np.hstack(O[k:k + 2]) for k in range(0, len(O) // 2 * 2, 2)]), [1, 86])

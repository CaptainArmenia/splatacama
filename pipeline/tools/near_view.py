"""near_view.py <scene> <out.jpg> <e,n,u> [--n 8] [--size .8] [--px 620] [--far 40]   the photos' own view of one place: crops (that many metres wide) from the photos that see it largest, spread over directions"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("out"); ap.add_argument("at"); ap.add_argument("--n", type=int, default=8); ap.add_argument("--size", type=float, default=.8); ap.add_argument("--px", type=int, default=620); ap.add_argument("--far", type=float, default=60); ap.add_argument("--apart", type=float, default=25); a = ap.parse_args()
W0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); c = np.load(f"{W0}/env2/{a.scene}/cameras.npz", allow_pickle=True); names = [str(n) for n in c["names"]]; P = np.array([float(v) for v in a.at.split(",")]); L = []
for i, n in enumerate(names):
    R, C = c["R"][i].astype(float), c["C"][i].astype(float); q = R @ (P - C)
    if q[2] < .3 or q[2] > a.far: continue
    fx, fy, cx, cy, k1, k2, p1, p2 = c["orig"][i]; x, y = q[0] / q[2], q[1] / q[2]; r2 = x * x + y * y
    if r2 > .55: continue
    rad = 1 + k1 * r2 + k2 * r2 * r2; u = fx * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + cx; v = fy * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + cy; d = (C - P) / np.linalg.norm(C - P); L.append((np.linalg.norm(C - P), i, u, v, fx * a.size / q[2], d))
L.sort(key=lambda l: l[0]); S = []
for l in L:
    if len(S) >= a.n: break
    im = None
    if any(np.degrees(np.arccos(np.clip(l[5] @ s[5], -1, 1))) < a.apart for s in S): continue
    S.append(l)
T = []
for D, i, u, v, w, d in S:
    im = cv2.imread(os.path.join(str(c["photos"]), names[i])); r = w / 2; M = np.float32([[a.px / w, 0, (r - u) * a.px / w], [0, a.px / w, (r - v) * a.px / w]]); t = cv2.warpAffine(im, M, (a.px, a.px), flags=cv2.INTER_AREA if w > a.px else cv2.INTER_CUBIC)
    cv2.putText(t, f"{names[i][4:8]} {D:.1f} m, {np.degrees(np.arctan2(d[0], d[1])) % 360:.0f} deg, up {np.degrees(np.arcsin(d[2])):.0f}, {w / a.size / 1000:.2f} px/mm", (8, 24), 0, .62, (0, 0, 0), 4); cv2.putText(t, f"{names[i][4:8]} {D:.1f} m, {np.degrees(np.arctan2(d[0], d[1])) % 360:.0f} deg, up {np.degrees(np.arcsin(d[2])):.0f}, {w / a.size / 1000:.2f} px/mm", (8, 24), 0, .62, (255, 255, 255), 1); T.append(t)
while len(T) % 4: T.append(np.zeros_like(T[0]))
cv2.imwrite(a.out, np.vstack([np.hstack(T[k:k + 4]) for k in range(0, len(T), 4)]), [1, 88]); print(len(L), "photos see it;", len(S), "shown")

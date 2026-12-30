"""kinds.py <out.jpg> <zoom> "<e,n,u>e,n,u" <points.npz> [...]   a scene's points as discs from a visitor's place, enlarged: their colours; measured (green), made up and seen by no photo (red), made up and seen (orange); which way they face (bright: up, dark: level)"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools")); import numpy as np, cv2, numba as nb, visitor
out, Q, view, *F = sys.argv[1:]; W, H = 900, 640; e, t = [[float(v) for v in x.split(",")] for x in view.split(">")]; Rc, tc, f, cx, cy = visitor.camera(e, t, W, H); Rc, tc, f = np.asarray(Rc), np.asarray(tc), f * float(Q); T = []
@nb.njit(cache=True)
def front(q, n, s, F, W, H, cx, cy):          # discs, nearest first at each pixel
    d = np.full((H, W), 1e9, np.float32); o = np.full((H, W), -1, np.int64)
    for i in range(len(q)):
        if q[i, 2] < .4: continue
        u = q[i, 0] / q[i, 2] * F + cx; v = q[i, 1] / q[i, 2] * F + cy; r = min(max(.8 * s[i] / q[i, 2] * F, .7), 80)
        if u < -r or v < -r or u > W + r or v > H + r: continue
        c = abs(n[i, 0] * q[i, 0] + n[i, 1] * q[i, 1] + n[i, 2] * q[i, 2]) / np.sqrt(q[i, 0] ** 2 + q[i, 1] ** 2 + q[i, 2] ** 2); m = np.hypot(n[i, 0], n[i, 1]) + 1e-6; a, b = n[i, 0] / m, n[i, 1] / m; c = max(c, .12)
        for y in range(max(int(v - r), 0), min(int(v + r) + 1, H)):
            for x in range(max(int(u - r), 0), min(int(u + r) + 1, W)):
                dx, dy = x + .5 - u, y + .5 - v; k = (dx * a + dy * b) / c; l = -dx * b + dy * a
                if k * k + l * l <= r * r and q[i, 2] < d[y, x]: d[y, x] = q[i, 2]; o[y, x] = i
    return o
for g in F:
    z = np.load(g); P, N, S, K = (z[k].astype(np.float64) for k in ("p", "n", "s", "k")); q = P @ Rc.T + tc; o = front(q, N @ Rc.T, S, f, W, H, cx, cy); hit = o >= 0; w = np.where(hit, o, 0); firm = z["firm"] if "firm" in z.files else np.ones(len(P), bool); v = z["v"] if "v" in z.files else np.ones(len(P), int)
    kind = np.where(firm[:, None], (70, 190, 70), np.where((v == 0)[:, None], (220, 60, 50), (240, 170, 40))); up = np.abs(N[:, 2:3]) * [255, 255, 255]; sky = np.array([170, 200, 235]); T.append(np.hstack([np.where(hit[..., None], c[w], sky) for c in (K, kind, up)]))
cv2.imwrite(out, np.vstack(T).clip(0, 255).astype(np.uint8)[..., ::-1], [1, 90])

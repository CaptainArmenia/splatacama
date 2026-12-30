"""topview.py <scene> <out.jpg> <e0,n0,e1,n1> <pixels a metre> <a.splat> ...     splat files straight from above, with a line every 2 m (the numbers are metres east and north)
Magenta: nothing there. Z=<lowest>,<highest>: only what lies between these heights (Z=-1.2,1 shows the ground's holes round a house without its roof). For outlines on the plan (facade.py, out_of.py, take.py) and to see where a wall runs."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../tools')); import numpy as np, cv2, visitor
s, out, box, k, *F = sys.argv[1:]; e0, n0, e1, n1 = [float(v) for v in box.split(',')]; k = float(k); W, H = int((e1 - e0) * k), int((n1 - n0) * k); R = np.array([[1., 0, 0], [0, -1, 0], [0, 0, -1]]); up = 500.; C = np.array([(e0 + e1) / 2, (n0 + n1) / 2, up]); T_ = []; lo, hi = [float(v) for v in os.environ.get('Z', '-99,99').split(',')]
for f in F:
    g = visitor.load(s, f); m = (g['enu'][:, 0] > e0 - 1) & (g['enu'][:, 0] < e1 + 1) & (g['enu'][:, 1] > n0 - 1) & (g['enu'][:, 1] < n1 + 1) & (g['enu'][:, 2] > lo) & (g['enu'][:, 2] < hi)
    img, T, *_ = visitor.draw(g['enu'], g['cov6'], g['opacity'], g['rgb'], m, R, -R @ C, k * up, W / 2, H / 2, W, H, .3, .01); a = np.asarray(img, np.float32); a = a * 255 if a.max() <= 1.5 else a; a = (a + T[..., None] * np.array([255, 0, 255], np.float32)).clip(0, 255).astype(np.uint8)[..., ::-1].copy()
    for x in np.arange(np.ceil(e0 / 2) * 2, e1, 2): u = int((x - e0) * k); cv2.line(a, (u, 0), (u, H), (0, 200, 255), 1); cv2.putText(a, f"{x:g}", (u + 2, 12), 0, .42, (0, 0, 255), 1)
    for y in np.arange(np.ceil(n0 / 2) * 2, n1, 2): v = int((n1 - y) * k); cv2.line(a, (0, v), (W, v), (0, 200, 255), 1); cv2.putText(a, f"{y:g}", (2, v - 2), 0, .42, (0, 0, 255), 1)
    cv2.putText(a, os.path.basename(f), (60, H - 8), 0, .6, (0, 0, 255), 2); T_.append(a)
cv2.imwrite(out, np.vstack([np.hstack(T_[i:i + 2] + [np.zeros_like(T_[0])] * (2 - len(T_[i:i + 2]))) for i in range(0, len(T_), 2)]), [1, 92]); print(out, W, H)

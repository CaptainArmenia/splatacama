"""near_plan.py <scene> <file.splat> <out.jpg> [half-width m=30] [seeds.npz]   a model seen straight down with a grid every 5 m (north up), beside where near_seeds.py's points are dense (points per 25 cm square) and where the photos were taken"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
sc, f, out = sys.argv[1:4]; H = float(sys.argv[4]) if len(sys.argv) > 4 else 30; g = visitor.load(sc, os.path.abspath(f)); w = 1100; up = 300.; R = np.array([[1., 0, 0], [0, -1, 0], [0, 0, -1]]); C = np.array([0, 0, up]); m = (np.abs(g["enu"][:, :2]) < H * 1.2).all(1) & (np.sort(g["sig"], 1)[:, 2] < 2.5); d, *_ = visitor.draw(g["enu"][m], g["cov6"][m], g["opacity"][m], g["rgb"][m], np.ones(m.sum(), bool), np.ascontiguousarray(R), np.ascontiguousarray(-R @ C), up * w / 2 / H, w / 2, w / 2, w, w, .3, .01); im = np.clip(np.asarray(d), 0, 255).astype(np.uint8)[..., ::-1].copy(); T = [im]
at = lambda e, n: (int((e / H + 1) * w / 2), int((1 - n / H) * w / 2))
if len(sys.argv) > 5:
    p = np.load(sys.argv[5])["p"]; n = int(8 * H); h = np.histogram2d(-p[:, 1], p[:, 0], bins=n, range=[[-H, H]] * 2)[0]; h = cv2.applyColorMap((np.clip(np.log2(h + 1) / 9, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS); T.append(cv2.resize(h, (w, w), interpolation=cv2.INTER_NEAREST))
c = np.load(f"{visitor.WORK}/env2/{sc}/cameras.npz", allow_pickle=True)["C"]
for t in T:
    for v in range(-int(H), int(H) + 1, 5): a, b = at(v, v); cv2.line(t, (a, 0), (a, w), (255, 255, 255) if v else (0, 0, 255), 1); cv2.line(t, (0, b), (w, b), (255, 255, 255) if v else (0, 0, 255), 1); cv2.putText(t, str(v), (a + 2, 12), 0, .4, (0, 255, 255), 1); cv2.putText(t, str(v), (2, b - 2), 0, .4, (0, 255, 255), 1)
for q in c:
    if np.abs(q[:2]).max() < H: cv2.circle(T[-1], at(q[0], q[1]), 4, (0, 0, 255), -1); cv2.putText(T[-1], f"{q[2]:.0f}", at(q[0] + .3, q[1]), 0, .4, (255, 255, 255), 1)
cv2.imwrite(out, np.hstack(T), [1, 85])

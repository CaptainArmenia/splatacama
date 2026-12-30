"""near_held.py <scene> <out.jpg> <photo>:<e,n,u>:<metres> ... -- name=file.splat ...   a photo the training never saw, cut to a place (so many metres wide), beside each model drawn from the same camera at the photo's own scale"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
a = sys.argv[1:]; k = a.index("--"); sc, out = a[:2]; W0 = visitor.WORK; c = np.load(f"{W0}/env2/{sc}/cameras.npz", allow_pickle=True); names = [str(n) for n in c["names"]]; w, h = 760, 620; V = []; f32 = np.float32
for q in a[2:k]:
    n, at, wide = q.split(":"); n = f"DJI_{n}.JPG"; i = names.index(n); P = np.array([float(v) for v in at.split(",")]); R, C = c["R"][i].astype(float), c["C"][i].astype(float); t = R @ (P - C); t /= np.linalg.norm(t); v = np.cross([0, 0, 1.], t); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); A = (np.eye(3) + K + K @ K / (1 + t[2])).T; f = w * np.linalg.norm(P - C) / float(wide); fx, fy, cx, cy, k1, k2, p1, p2 = c["orig"][i]
    X, Y = np.meshgrid((np.arange(w) + .5 - w / 2) / f, (np.arange(h) + .5 - h / 2) / f); d = np.stack([X, Y, np.ones_like(X)], -1) @ A; x, y = d[..., 0] / d[..., 2], d[..., 1] / d[..., 2]; r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2; u = fx * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + cx - .5; vv = fy * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + cy - .5; im = cv2.imread(os.path.join(str(c["photos"]), n)); im = cv2.GaussianBlur(im, (0, 0), .4 * fx / f) if fx > 1.4 * f else im; V.append((n, A @ R, C, f, cv2.remap(im, f32(u), f32(vv), cv2.INTER_CUBIC)))
cols = [np.vstack([v[4] for v in V])]; cv2.putText(cols[0], "photo", (10, 28), 0, .9, (0, 0, 0), 5); cv2.putText(cols[0], "photo", (10, 28), 0, .9, (255, 255, 255), 2)
for it in a[k + 1:]:
    n, file = it.split("="); g = visitor.load(sc, os.path.abspath(file)); keep = np.ones(len(g["enu"]), bool); col = []
    for nm, R, C, f, im in V:
        d, T, *_ = visitor.draw(g["enu"], g["cov6"], g["opacity"], g["rgb"], keep, np.ascontiguousarray(R), np.ascontiguousarray(-R @ C), f, w / 2, h / 2, w, h, .3, .01); d = f32(d).copy(); T = np.asarray(T); m = (T < .2) & (im.max(-1) > 4)          # (not where the photo ends)
        for j in range(3): s = np.linalg.lstsq(np.stack([d[m][:, j], np.ones(m.sum())], 1), f32(im)[..., 2 - j][m], rcond=None)[0]; d[..., j] = d[..., j] * s[0] + s[1] * (1 - T)
        d = np.clip(d + T[..., None] * np.array([255, 0, 255.]), 0, 255).astype(np.uint8)[..., ::-1].copy(); cv2.putText(d, n, (10, 28), 0, .9, (0, 0, 0), 5); cv2.putText(d, n, (10, 28), 0, .9, (255, 255, 255), 2); col.append(d)
    cols.append(np.vstack(col))
cv2.imwrite(out, np.hstack(cols), [1, 90]); print(np.hstack(cols).shape)

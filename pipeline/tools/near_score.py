"""near_score.py <scene> <seeds.npz> <photo,photo,...> [--reach 14] -- name=file.splat ...
How like the photos each model is, from places the training never saw (the held-out photos): only where near_seeds.py's points lie within --reach metres of the centre. Colours are matched first (one gain and
offset per colour), as the exposure differs. Per model: PSNR (higher is better), SSIM (1 = the same), sharpness (the model's fine detail over the photo's), see-through share."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
a = sys.argv[1:]; k = a.index("--"); reach = float(a[a.index("--reach") + 1]) if "--reach" in a[:k] else 14.0; scene, seeds, ph = a[:3]; items = [q.split("=") for q in a[k + 1:]]; D = f"{visitor.WORK}/env2/{scene}"; c = np.load(f"{D}/cameras.npz", allow_pickle=True); names = [str(n) for n in c["names"]]; w, h = 1440, 1080; f = float(c["F"]) / int(c["W"]) * w
z = np.load(seeds); P = z["p"]; P = P[np.hypot(P[:, 0], P[:, 1]) < reach]; V = []; f32 = np.float32; lum = lambda m: m @ np.array([.3, .59, .11], f32)
for n in ph.split(","):
    n = n if n.endswith("JPG") else f"DJI_{n}.JPG"; i = names.index(n); R, C = c["R"][i].astype(float), c["C"][i].astype(float); fx, fy, cx, cy, k1, k2, p1, p2 = c["orig"][i]; X, Y = np.meshgrid((np.arange(w) + .5 - w / 2) / f, (np.arange(h) + .5 - h / 2) / f); r2 = X * X + Y * Y; rad = 1 + k1 * r2 + k2 * r2 * r2
    u = fx * (X * rad + 2 * p1 * X * Y + p2 * (r2 + 2 * X * X)) + cx - .5; v = fy * (Y * rad + p1 * (r2 + 2 * Y * Y) + 2 * p2 * X * Y) + cy - .5; im = cv2.imread(os.path.join(str(c["photos"]), n)); im = cv2.GaussianBlur(im, (0, 0), .4 * im.shape[1] / w); im = cv2.remap(im, f32(u), f32(v), cv2.INTER_LINEAR)[..., ::-1]
    q = (P - C) @ R.T; ok = q[:, 2] > .3; q = q[ok]; x, y = (q[:, 0] / q[:, 2] * f + w / 2).astype(int), (q[:, 1] / q[:, 2] * f + h / 2).astype(int); m = np.zeros((h, w), np.uint8); ok = (x >= 0) & (y >= 0) & (x < w) & (y < h); m[y[ok], x[ok]] = 1; m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9))) > 0; V.append((n, R, C, f32(im), m))
for nm, file in items:
    g = visitor.load(scene, os.path.abspath(file)); keep = np.ones(len(g["enu"]), bool); S = []
    for n, R, C, im, m in V:
        d, T, *_ = visitor.draw(g["enu"], g["cov6"], g["opacity"], g["rgb"], keep, np.ascontiguousarray(R), np.ascontiguousarray(-R @ C), f, w / 2, h / 2, w, h, .3, .01); d = f32(d).copy()
        for j in range(3): A = np.stack([d[m][:, j], np.ones(m.sum())], 1); s = np.linalg.lstsq(A, im[m][:, j], rcond=None)[0]; d[..., j] = d[..., j] * s[0] + s[1]
        d = d.clip(0, 255); e = im - d; psnr = 10 * np.log10(255 ** 2 / np.mean(e[m] ** 2)); x, y = lum(im), lum(d); b = lambda t: cv2.GaussianBlur(t, (0, 0), 1.5); mx, my = b(x), b(y); sx, sy, sxy = b(x * x) - mx * mx, b(y * y) - my * my, b(x * y) - mx * my; ss = ((2 * mx * my + 6.5) * (2 * sxy + 58.5)) / ((mx * mx + my * my + 6.5) * (sx + sy + 58.5)); hi = lambda t: t - cv2.GaussianBlur(t, (0, 0), 2); S.append((psnr, ss[m].mean(), hi(y)[m].std() / hi(x)[m].std(), (T[m] > .15).mean()))
    print(f"{nm:>12}: PSNR {np.mean([s[0] for s in S]):.2f}  SSIM {np.mean([s[1] for s in S]):.3f}  sharpness {np.mean([s[2] for s in S]):.2f}  see-through {np.mean([s[3] for s in S]):.1%}   by photo: " + "  ".join(f"{V[i][0][4:8]} {s[0]:.1f}/{s[1]:.2f}" for i, s in enumerate(S)), flush=True)

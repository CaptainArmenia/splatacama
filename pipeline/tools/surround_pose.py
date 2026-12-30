"""Surroundings from the photos: the place of a photo that was left out of the reconstruction (something passing in it), so its far view can still be used.

Two things fix it. The far hills it shares with a neighbour say where it looks, for any place it may stand (their distance comes from the land). Where it
stands: the trained model, drawn from there, has to look like the photo (correlation, coarse to fine; near by, the model is too soft for matching features).

usage: python tools/surround_pose.py <scene id> <dir> <photo> <neighbour> <first guess: east,north,up> <the app's .splat>      adds it to <dir>/extra.npz (names, R, C, orig, size)
"""
import math, os, sys
import cv2
import numpy as np
import visitor
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

scene, D, name, like = sys.argv[1:5]; C0 = np.array([float(q) for q in sys.argv[5].split(",")]); c = np.load(os.path.join(D, "cameras.npz"), allow_pickle=True); i = [str(n) for n in c["names"]].index(like); size = c["size"][i]; o = c["orig"][i]; F, W, H = float(c["F"]), int(c["W"]), int(c["H"]); photos = str(c["photos"])


def pinhole(n, o):
    x, y = np.meshgrid((np.arange(W) + .5 - W / 2) / F, (np.arange(H) + .5 - H / 2) / F); r2 = x * x + y * y; rad = 1 + o[4] * r2 + o[5] * r2 * r2; u, v = o[0] * (x * rad + 2 * o[6] * x * y + o[7] * (r2 + 2 * x * x)) + o[2], o[1] * (y * rad + o[6] * (r2 + 2 * y * y) + 2 * o[7] * x * y) + o[3]
    return cv2.remap(cv2.GaussianBlur(cv2.imread(os.path.join(photos, n)), (0, 0), .9), (u - .5).astype(np.float32), (v - .5).astype(np.float32), cv2.INTER_LINEAR)


a, b = pinhole(name, o), pinhole(like, o); sift = cv2.SIFT_create(20000, contrastThreshold=.015); eq = cv2.createCLAHE(2.0, (8, 8)); find = lambda g: (lambda p, d: (np.array([q.pt for q in p]), np.sqrt(d / d.sum(1, keepdims=True)).astype(np.float32)))(*sift.detectAndCompute(eq.apply(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)), None)); (pa, da), (pb, db) = find(a), find(b)
m = [q for q, r in cv2.BFMatcher().knnMatch(da, db, k=2) if q.distance < .8 * r.distance]; A, B = pa[[q.queryIdx for q in m]], pb[[q.trainIdx for q in m]]; ok = cv2.findHomography(A.astype(np.float32), B.astype(np.float32), cv2.RANSAC, 6)[1].ravel() > 0; A, B = A[ok], B[ok]
s = np.load(os.path.join(D, "surface.npz")); r, z, nb = s["r"], s["z"], s["z"].shape[1]; zw = np.concatenate([z, z[:, :2]], 1).astype(np.float32); un = lambda p: np.concatenate([(p - [W / 2, H / 2]) / F, np.ones((len(p), 1))], 1); ray = un(B) @ c["R"][i].astype(float); Ci = c["C"][i].astype(float); Z = np.zeros(len(B))
for t in np.exp(np.linspace(np.log(60), np.log(1500), 900)):
    P = ray * t + Ci; h = map_coordinates(zw, [np.log(np.hypot(P[:, 0], P[:, 1]) / r[0]) / float(s["step"]), np.degrees(np.arctan2(P[:, 0], P[:, 1])) % 360 / 360 * nb], order=1, mode="nearest"); Z[(Z == 0) & (P[:, 2] < h)] = t
far = Z > 60; P, U = (ray * Z[:, None] + Ci)[far], un(A)[far]; U /= np.linalg.norm(U, axis=1, keepdims=True); print(f"  {len(A)} matches with {like}, {far.sum()} of them on the hills, {np.median(Z[far]):.0f} m away")


def direction(C):
    V = P - C; V /= np.linalg.norm(V, axis=1, keepdims=True); w = np.ones(len(V))
    for _ in range(15): R = Rotation.align_vectors(U, V, weights=w)[0].as_matrix(); e = np.linalg.norm(V @ R.T - U, axis=1); w = 1 / np.maximum(e, 5e-4)
    return R, np.median(e) * F


mod = visitor.load(scene, sys.argv[6]); x = mod["enu"]; keep = np.hypot(x[:, 0], x[:, 1]) < 20; k = .2; w_, h_ = int(W * k), int(H * k); grey = lambda g, sg: (lambda q: q - cv2.GaussianBlur(q, (0, 0), 14))(cv2.GaussianBlur(cv2.resize(cv2.cvtColor(g, cv2.COLOR_BGR2LAB), (w_, h_), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), sg)); runs = 0


def unlike(C, sg):
    global runs; runs += 1; R = np.ascontiguousarray(direction(C)[0]); col, T, dep, *_ = visitor.draw(x, mod["cov6"], mod["opacity"], mod["rgb"], keep, R, np.ascontiguousarray(-R @ C), F * k, w_ / 2, h_ / 2, w_, h_, .3, 0.0); g = cv2.GaussianBlur(cv2.cvtColor(col.clip(0, 255).astype(np.uint8)[..., ::-1], cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), sg); g -= cv2.GaussianBlur(g, (0, 0), 14); q = cv2.erode((T < .15).astype(np.uint8), np.ones((9, 9))) > 0; p = grey(a, sg)
    return -float(np.mean([np.corrcoef(g[..., j][q], p[..., j][q])[0, 1] for j in range(3)]))


C = C0
for sg, step in ((3, .35), (1.5, .12), (.8, .05)):
    fit = minimize(unlike, C, args=(sg,), method="Nelder-Mead", options=dict(initial_simplex=np.concatenate([C[None], C + np.eye(3) * step]), maxiter=45, xatol=.008, fatol=2e-4)); C = fit.x; print(f"  at {C.round(2)}: alike {-fit.fun:.3f}")
R, e = direction(C); print(f"{name}: at {C.round(2)}, bearing {np.degrees(np.arctan2(R[2, 0], R[2, 1])) % 360:.1f}, {np.degrees(np.arcsin(R[2, 2])):.1f} up; hills {e:.1f} pixels off (of {F:.0f} a radian), alike {-fit.fun:.2f}, {runs} pictures drawn")
Rc = np.ascontiguousarray(R); col, *_ = visitor.draw(x, mod["cov6"], mod["opacity"], mod["rgb"], keep, Rc, np.ascontiguousarray(-Rc @ C), F * .5, W / 4, H / 4, W // 2, H // 2, .3, 0.0); cv2.imwrite(os.path.join(D, "pose_check.jpg"), np.concatenate([cv2.resize(a, (W // 2, H // 2)), col.clip(0, 255).astype(np.uint8)[..., ::-1]], 1))
p = os.path.join(D, "extra.npz"); old = dict(np.load(p)) if os.path.exists(p) else {}; keep_ = [j for j, n in enumerate(old.get("names", [])) if str(n) != name]; add = dict(names=np.array([name]), R=R[None], C=C[None], orig=o[None], size=size[None]); np.savez(p, **{q: np.concatenate([old[q][keep_], add[q]]) if keep_ else add[q] for q in add})

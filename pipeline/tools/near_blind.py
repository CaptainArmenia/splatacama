"""near_blind.py <scene> <seeds.npz> <tiles dir> [--least .02]
Parts of a photo nearer to the ground than its depth could be measured (it says "far away" there): what stands there is not in the starting points, and the training would paint it on what lies behind. Finds them
(the starting points well in front of the photo's own depth) and writes them as boxes into <tiles>/blind.txt, in each view's own pixels; only to look at: near_fit.py doesn't read that file."""
import argparse, os, sys
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "seeds", "tiles")]; ap.add_argument("--least", type=float, default=.02); a = ap.parse_args()
D = f"{os.path.dirname(os.path.abspath(__file__))}/../env2/{a.scene}"; c = np.load(f"{D}/cameras.npz", allow_pickle=True); names = [str(n) for n in c["names"]]; R, C = c["R"].astype(float), c["C"].astype(float); F, W, H = float(c["F"]), int(c["W"]), int(c["H"]); z = np.load(a.seeds); P = z["p"].astype(float)
V = np.load(f"{a.tiles}/views.npz"); print({k: V[k].shape for k in V.files}); vn = [str(n) for n in V["names"]] if "names" in V.files else sorted(os.listdir(f"{a.tiles}/images")); s = 8; w_, h_ = W // s, H // s
def look(f):
    q = names.index(f[:-4]); x = (P - C[q]) @ R[q].T; m = (x[:, 2] > .4) & (x[:, 2] < 14); x = x[m]
    if not len(x): return f, None
    u, v = (x[:, 0] / x[:, 2] * F + W / 2) / s, (x[:, 1] / x[:, 2] * F + H / 2) / s; k = (u >= 0) & (u < w_) & (v >= 0) & (v < h_); zb = np.full(w_ * h_, np.inf); np.minimum.at(zb, v[k].astype(int) * w_ + u[k].astype(int), x[k, 2]); zb = zb.reshape(h_, w_); zb = cv2.erode(np.where(np.isfinite(zb), zb, 99).astype(np.float32), np.ones((3, 3))); d = np.load(f"{D}/near_a/{f}")["depth"].astype(np.float32); d = cv2.resize(d, (w_, h_), interpolation=cv2.INTER_NEAREST); bad = (zb < 14) & ((d > 1.35 * zb + .5) | (d <= 0)); bad = cv2.morphologyEx(bad.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))); return f, bad if bad.mean() > a.least else None
with ThreadPoolExecutor(6) as ex: L = {f[:-4]: b for f, b in ex.map(look, sorted(os.listdir(f"{D}/near_a"))) if b is not None}
for n, b in L.items(): q = np.argwhere(b); print(n, f"{b.mean():.0%} of the photo; rows {q[:, 0].min() / h_:.2f}-{q[:, 0].max() / h_:.2f} (median {np.median(q[:, 0]) / h_:.2f}), columns {q[:, 1].min() / w_:.2f}-{q[:, 1].max() / w_:.2f}")
np.savez(f"{a.tiles}/blind_photos.npz", names=np.array(list(L)), masks=np.array(list(L.values())) if L else np.zeros((0, h_, w_), np.uint8))

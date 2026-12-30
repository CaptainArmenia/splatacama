"""near_old.py <scene> <context.ply> <tiles dir> <seeds.npz> <out.npz> [--radius 32] [--hollow e,n,r,z ...]
Which of the old model's splats may stand in, within --radius, where nothing was measured (near_fit.py --inner). Only those that at least one photo's own depth has a surface at, and that not more photos look
through: the old model hangs junk in the air over the ground and lays second grounds under it, and a training that starts with those divides the picture between them and the right one, which then fades. In a dark
--hollow (below z) the photos' depth is not to be trusted: there all may stay. Runs with the trainer's own python (tools/ext/msplat/.venv2)."""
import argparse, os
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from plyfile import PlyData
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree
import scene_level, near_sky
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "context", "tiles", "seeds", "out")]; ap.add_argument("--radius", type=float, default=32); ap.add_argument("--hollow", action="append", default=[]); ap.add_argument("--mid", default="0,0", help="the middle of the replaced ground, metres east,north"); a = ap.parse_args(); mid = np.array([float(q) for q in a.mid.split(",")])
D = f"{os.path.dirname(os.path.abspath(__file__))}/../env2/{a.scene}"; c = np.load(f"{D}/cameras.npz", allow_pickle=True); names = [str(n) for n in c["names"]]; R, C = c["R"].astype(float), c["C"].astype(float); F, W, H = float(c["F"]), int(c["W"]), int(c["H"])
v = PlyData.read(a.context)["vertex"].data; e = scene_level.with_scene(a.scene, np.stack([v["x"], v["y"], v["z"]], -1).astype(float) - np.load(f"{a.tiles}/views.npz")["ctr"].astype(float)); al = 1 / (1 + np.exp(-v["opacity"].astype(float))); ix = np.flatnonzero((np.hypot(e[:, 0] - mid[0], e[:, 1] - mid[1]) < a.radius) & (al > .3)); P = e[ix]
def look(f):
    q = names.index(f[:-4]); x = (P - C[q]) @ R[q].T; z = np.maximum(x[:, 2], 1e-3); u, w = (x[:, 0] / z * F + W / 2).astype(int), (x[:, 1] / z * F + H / 2).astype(int); m = np.flatnonzero((x[:, 2] > .5) & (u >= 3) & (u < W - 3) & (w >= 3) & (w < H - 3)); d = near_sky.clear(D, f[:-4], np.load(f"{D}/near_a/{f}")["depth"].astype(np.float32), True); lo = minimum_filter(d, 5); t = z[m]; o = np.zeros((2, len(P)), np.int16); o[0, m] = lo[w[m], u[m]] > t * 1.015 + .05; o[1, m] = np.abs(d[w[m], u[m]] - t) < .012 * t + .04; return o
with ThreadPoolExecutor(6) as ex: S = sum(ex.map(look, sorted(os.listdir(f"{D}/near_a"))), np.zeros((2, len(P)), np.int32))
ok = (S[1] >= 1) & (S[0] <= S[1]); z_ = np.load(a.seeds)
if "stood" in z_.files and len(z_["stood"]):          # where people stood in the photos the old model has their remains; what was behind them is measured or closed (near_behind.py)
    d_, j_ = cKDTree(z_["stood"][:, :2]).query(P[:, :2], distance_upper_bound=.7); m_ = np.isfinite(d_); m_[m_] = np.abs(P[m_, 2] - z_["stood"][j_[m_], 2] - .9) < 1.25; ok &= ~m_; print(f"old splats where people stood: {m_.sum():,}: out")
for h in a.hollow: q = [float(t) for t in h.split(",")]; ok |= (np.hypot(P[:, 0] - q[0], P[:, 1] - q[1]) < q[2]) & (P[:, 2] < q[3])
fx_ = np.flatnonzero((np.hypot(e[:, 0] - mid[0], e[:, 1] - mid[1]) >= a.radius) & (al > .02)); Q = e[fx_]          # beyond the radius: what lies behind or under a surface in every photo that has it in its picture is junk, too: the trainer would let the ground before it fade
def hid(f):
    q = names.index(f[:-4]); x = (Q - C[q]) @ R[q].T; z = np.maximum(x[:, 2], 1e-3); u, w = (x[:, 0] / z * F + W / 2).astype(int), (x[:, 1] / z * F + H / 2).astype(int); m = np.flatnonzero((x[:, 2] > .5) & (u >= 3) & (u < W - 3) & (w >= 3) & (w < H - 3)); d = near_sky.clear(D, f[:-4], np.load(f"{D}/near_a/{f}")["depth"].astype(np.float32), True); hi = maximum_filter(d, 7)[w[m], u[m]]; t = z[m]; o = np.zeros((2, len(Q)), np.int16); o[0, m] = (hi > 0) & (hi < t * .95 - .4); o[1, m] = (d[w[m], u[m]] > 0) & (np.abs(d[w[m], u[m]] - t) < .04 * t + .3); return o
with ThreadPoolExecutor(5) as ex: B = sum(ex.map(hid, sorted(os.listdir(f"{D}/near_a"))), np.zeros((2, len(Q)), np.int32))
far_ok = (B[0] == 0) | (B[1] >= np.maximum(1, .15 * B[0])); print(f"beyond {a.radius:g} m: {len(Q):,}, of which behind or under something in the photos {(~far_ok).sum():,}: out")
keep = np.zeros(len(e), bool); keep[ix[ok]] = True; keep[fx_[far_ok]] = True; far = cKDTree(np.load(a.seeds)["p"]).query(P, distance_upper_bound=1.5, workers=6)[0] > .12
print(f"old splats within {a.radius:g} m: {len(ix):,}; away from measured ground {far.sum():,}, of which the photos bear out {(ok & far).sum():,}; looked through {((S[0] > S[1]) & far).sum():,}, never seen {((S[0] == 0) & (S[1] == 0) & far).sum():,}"); np.savez(a.out, keep=keep)

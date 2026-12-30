"""surround_fewer.py <folder> <new folder> [--most 250] [--from 18] [--to 150]   a scene's folder with fewer photos, those that show most of the land around: the painted ground's files count photos in one byte (255: none),
and the app's land file too, so two flights together (two_flights.py: 282 at Ña María) are too many. Close-ups of walls go first: the land has nothing from them. The near ground's trainings use the full folder.

Which: near_pick.py's rule, over places on the measured ground --from to --to metres from the middle: every place keeps its sharpest photos and as many sides as there are. Then tools/surround_points.py <new folder> and
near/far/ground_again.sh with it as the work folder. Run it with tools/uvp.sh."""
import argparse, json, os, shutil, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import near_pick
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--most", type=int, default=250); ap.add_argument("--from", dest="r0", type=float, default=18); ap.add_argument("--to", dest="r1", type=float, default=150); a = ap.parse_args()
D, O = a.src, a.out; assert os.path.realpath(D) != os.path.realpath(O); c = dict(np.load(f"{D}/cameras.npz", allow_pickle=True)); names = [str(n) for n in c["names"]]; n = len(names); R, C, F, W, H = c["R"].astype(float), c["C"].astype(float), float(c["F"]), int(c["W"]), int(c["H"]); S = f"{D}/stereo_full"; have = [i for i in range(n) if os.path.exists(f"{S}/{names[i]}.npz")]; rng = np.random.default_rng(0)
def ground(i):          # some places of each photo's, with the way the ground faces there
    d = np.load(f"{S}/{names[i]}.npz")["depth"].astype(np.float32); v, u = rng.integers(4, H - 4, 6000), rng.integers(4, W - 4, 6000); P = lambda v, u: (np.stack([(u + .5 - W / 2) / F, (v + .5 - H / 2) / F, np.ones(len(u))], 1) * d[v, u][:, None]) @ R[i] + C[i]; p, q, r = P(v, u), P(v, u + 3), P(v + 3, u); z = np.minimum(np.minimum(d[v, u], d[v, u + 3]), d[v + 3, u])
    k = np.cross(q - p, r - p); k /= np.linalg.norm(k, axis=1, keepdims=True) + 1e-9; k *= np.sign(((C[i] - p) * k).sum(1, keepdims=True)); e = np.hypot(p[:, 0], p[:, 1]); ok = np.flatnonzero((z > 0) & (e > a.r0) & (e < a.r1) & (np.abs(q - p).max(1) < .1 * d[v, u])); return p[ok[:400]], k[ok[:400]]
with ThreadPoolExecutor(6) as ex: G = list(ex.map(ground, have))
P, N = (np.concatenate([g[k] for g in G]) for k in (0, 1)); w = np.hypot(P[:, 0], P[:, 1]); cell = np.floor(P[:, :2] / np.maximum(.04 * w, .5)[:, None]).astype(int); _, one = np.unique(np.concatenate([cell, np.floor(np.log(w) * 12)[:, None].astype(int)], 1), axis=0, return_index=True); P, N = P[one], N[one]          # (evenly over the ground: a photo from close by has thousands of places on the same metre)
grain = json.load(open(f"{D}/grain.json")) if os.path.exists(f"{D}/grain.json") else []; must = sorted({q["photo"] for q in grain})          # (the ground's grain comes from these, straight down from close by)
took = must + [q[0] for q in near_pick.pick([(i, 0, 0, np.eye(3)) for i in have if i not in must], min(a.most - len(must), len(have)), P, N, R, C, names, {0: F}, (W, H), D, F, (W, H), depths="stereo_full")]; k = np.array(sorted(set(took))); left = [names[i][4:8] for i in range(n) if i not in set(took)]
os.makedirs(f"{O}/stereo_full", exist_ok=True); each = {q for q in c if hasattr(c[q], "shape") and c[q].shape[:1] == (n,) and q not in ("errors",)}; new = {q: (c[q][k] if q in each else c[q]) for q in c}; back = np.full(n, -1); back[k] = np.arange(len(k)); off = c["track_offs"]; m = back[c["tracks"]] >= 0; ends = np.concatenate([[0], np.cumsum(m)]); new["span"] = np.array([np.linalg.norm(C[np.load(f"{S}/{names[i]}.npz")["neighbours"]] - C[i], axis=1).max() if os.path.exists(f"{S}/{names[i]}.npz") else 0. for i in k], np.float32); new.update(tracks=back[c["tracks"]][m], track_offs=ends[off]); np.savez(f"{O}/cameras.npz", **new)
for e in ("open", "open_before", "model_depth", "tone"):
    if os.path.exists(f"{D}/{e}.npz"): z = np.load(f"{D}/{e}.npz"); np.savez_compressed(f"{O}/{e}.npz", **{q: z[q][k] for q in z.files})
for f in os.listdir(f"{O}/stereo_full"): os.remove(f"{O}/stereo_full/{f}")
for i in k:
    if os.path.exists(f"{S}/{names[i]}.npz"): os.link(f"{S}/{names[i]}.npz", f"{O}/stereo_full/{names[i]}.npz")          # (one that looks straight down at the middle has no far depths)
for e in ("dem_patch.npz", "sat.npz", "shore.npz", "model_top.npz", "level.npz", "tracks.json", "near_people.json", "people.json"):
    if os.path.exists(f"{D}/{e}"): shutil.copy2(f"{D}/{e}", f"{O}/{e}")
if grain: json.dump([dict(q, photo=int(back[q["photo"]])) for q in grain], open(f"{O}/grain.json", "w"))          # (its photos by their new numbers)
print(f"{O}: {len(k)} of {n} photos; without {' '.join(left)}")

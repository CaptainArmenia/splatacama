"""coarse.py <place> [--error .3] [--even 5] [--app <the app's folder>]          step 7, after values.py (or cove_values.py, or rocks_values.py). A mesh of its own for the sea that moves

The land's triangles are slivers over the sea: rings close together, seen flat. A headset by the well sees them 4 pixels wide and half a pixel high, and a graphics chip works in blocks of 2 x 2 pixels, whole ones for each triangle: every pixel of sea was worked out about 9 times. The open sea is flat, so far fewer do.
First it evens out how strong a wave must be to break, over --even metres (not at the shore): a crest far out went from white to green and back every few pixels, real ones are white over tens of metres.
Of a site far from the water (far_sea.py) it joins the points anew first: see rejoined().
Then meshoptimizer's simplifier (it comes with three.js, hence --app) takes away what the shader wouldn't miss. Each of a point's values has a tolerance, 'traits' below (of a steep beach and of a shore of boulders they are others: cove_values.py, rocks_values.py), and --error is how many of these it may be off by, more and more loosely from 120 m on (from 900 m where the sea only begins far off: far_sea.py). It works in three rounds of rings, and the border with the shore's triangles stays as it is.
Writes coarse.npz. It prints how large the triangles look and how often a pixel is worked out, before and after, from eye height by the site, and what the coarse triangles make of the values of all points that were dropped.
"""
import argparse, json, os, subprocess
import numpy as np
from scipy.spatial import cKDTree
from place import Place, smooth

ap = argparse.ArgumentParser(); ap.add_argument("place"); ap.add_argument("--error", type=float, default=.3); ap.add_argument("--even", type=float, default=5.); ap.add_argument("--app", default="~/repos/splatacama-publish"); a = ap.parse_args(); p = Place(a.place); m = p.mesh(); steep, rocky = (getattr(p, k, None) for k in ("beach", "rocks")); own = steep or rocky; reach = own["waves"]["reach"][1] if own else 470; C, R, inner = m["C"], m["R"], m["inner"]; got = np.load(p.at("values.npz")); tide, water, sea = got["tide"].reshape(-1, 3), got["water"].reshape(-1, 4).astype(float), got["sea"].reshape(-1, 4); E, N, U, d = (m[k].reshape(-1) for k in "ENUd"); P = np.stack([E, N], 1)

T = []          # the land's triangles, in the order photoLand.ts makes them: the app leaves out some of them by their number
for c, bits in enumerate(np.unpackbits(m["joins"], bitorder="little").reshape(C, -1)):
    n = (c + 1) % C; i = j = inner
    for r in range(inner): T += [(r * C + c, (r + 1) * C + c, r * C + n), (r * C + n, (r + 1) * C + c, (r + 1) * C + n)]
    for this in bits:
        if this: T.append((i * C + c, (i + 1) * C + c, j * C + n)); i += 1
        else: T.append((i * C + c, (j + 1) * C + n, j * C + n)); j += 1
T = np.array(T); is_sea = sea[:, 0]; afar = bool((rocky or {}).get("from_afar"))


def rejoined():
    """The sea's triangles, each strip between two bearings joined anew by how far out its points lie: those of the open sea, and those at its shore. The land joins them by what stands there: behind a house it goes far out on one bearing before it goes on at the next, and its picture is bent over such a long triangle (zigzags across rocks and foam, and streaks once it moves; and a wave's front gets a spike). Only steps that lead to a point of the sea are taken in another order: what is land stays as it is"""
    out = []; strip = (T % C).min(1); last = (T % C).max(1); strip = np.where((strip == 0) & (last == C - 1), C - 1, strip); edges = np.flatnonzero(np.diff(strip)) + 1; to_sea = (is_sea[T[:, 1]] == 255) & near & (T[:, 0] // C >= inner)
    for s, e in zip(np.r_[0, edges], np.r_[edges, len(T)]):
        c = strip[s]; n = (c + 1) % C; runs = np.flatnonzero(np.diff(np.r_[0, to_sea[s:e].astype(int), 0]))
        for a_, b_ in zip(runs[::2], runs[1::2]):
            one = T[s + a_:s + b_]; rings = one // C; i, i_ = rings[one % C == c].min(), rings[one % C == c].max(); j, j_ = rings[one % C == n].min(), rings[one % C == n].max()
            while i < i_ or j < j_:
                if i < i_ and (j == j_ or m["d"][i + 1, c] <= m["d"][j + 1, n]): out.append((i * C + c, (i + 1) * C + c, j * C + n)); i += 1
                else: out.append((i * C + c, (j + 1) * C + n, j * C + n)); j += 1
    out = np.array(out); whole = (is_sea[out] == 255).all(1); return out[whole], np.concatenate([out[~whole], T[touches & ~open_sea & ~to_sea]])


tx = tide[:, 0]; near = (tx[T] < reach).any(1); open_sea = (is_sea[T] == 255).all(1) & near; touches = (is_sea[T] > 0).any(1) & near; O, shore = (T[open_sea], T[touches & ~open_sea]) if not afar else rejoined(); print(f"{len(T)} triangles of the land; {open_sea.sum()} of them are open sea, {(touches & ~open_sea).sum()} lie on its shore")

# how strong a wave must be, evened out. (The points lie close together towards the site: first the mean of each metre or so)
v = np.unique(O); e1, e2 = P[O[:, 1]] - P[O[:, 0]], P[O[:, 2]] - P[O[:, 0]]; third = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 6; A = np.zeros(len(P))
for k in range(3): np.add.at(A, O[:, k], third)
q, need, w = P[v], water[v, 3].copy(), np.maximum(A[v], 1e-6); _, g = np.unique(np.floor(q / 1.25).astype(int), axis=0, return_inverse=True); g = g.ravel(); weight = np.bincount(g, w); D, I = cKDTree(np.stack([np.bincount(g, w * q[:, 0]) / weight, np.bincount(g, w * q[:, 1]) / weight], 1)).query(q, k=260, distance_upper_bound=2.6 * a.even, workers=2); ok = np.isfinite(D); I = np.where(ok, I, 0)
G = np.where(ok, np.exp(-.5 * (np.where(ok, D, 0) / a.even) ** 2) * np.maximum(weight[I], .05), 0); s = (G * (np.bincount(g, w * need) / weight)[I]).sum(1) / np.maximum(G.sum(1), 1e-9); k = 0 if own else smooth(tx[v], 8, 30); water[v, 3] = need * (1 - k) + s * k

# how the metres along the shore grow, a metre east and a metre north: from the fine triangles round each point
t0, t1, t2 = O.T; A = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; da, db = tide[t1, 1] - tide[t0, 1], tide[t2, 1] - tide[t0, 1]; ok = np.abs(A) > 1e-9; g = np.zeros((len(O), 2)); g[ok] = np.stack([(da * e2[:, 1] - db * e1[:, 1]) / np.where(ok, A, 1), (db * e1[:, 0] - da * e2[:, 0]) / np.where(ok, A, 1)], 1)[ok]; g /= np.maximum(1, np.hypot(*g.T) / 2)[:, None]; w = np.abs(A); grow = np.zeros((len(E), 2)); W = np.zeros(len(E))
for t in (t0, t1, t2): np.add.at(grow, t, g * w[:, None]); np.add.at(W, t, w)
grow /= np.maximum(W, 1e-9)[:, None]

still = np.maximum(1 - smooth(tx, 10, 26), smooth(tx, 320, 420)); row = m["row"].reshape(-1) / 65535. * 192; way = sea.astype(float) / 127.5 - 1          # still: how much of the still picture shows
traits = dict(edge=(tx, .12), along=(tide[:, 1], .6), late=(tide[:, 2], .03), red=(water[:, 0], 2), green=(water[:, 1], 2), blue=(water[:, 2], 2), need=(water[:, 3] / 255, .02), stays=(sea[:, 1] / 255 * still, .08), runE=(way[:, 2], .05), runN=(way[:, 3], .05), growE=(grow[:, 0], .06), growN=(grow[:, 1], .06),
              up=(U, .10), row=(row * still, .06), end=(smooth(d, 105, 140), .08), stand=(m["stand"].reshape(-1).astype(float) * .02, .15))
if own:          # (there the land's picture shows all the way out)
    clear = {k: (got["clear"].reshape(-1, 4)[:, i].astype(float), v) for i, (k, v) in enumerate((("red", 6), ("green", 6), ("blue", 6), ("stays", 22)))}; rest = {k: traits[k] for k in ("runE", "runN", "up", "end", "stand")}
if rocky: rest["up"] = (U + water[:, 0] / 80, .015); traits = dict(edge=(tx, .25), rise=(tide[:, 1], .04), hides=(water[:, 1] / 255, .015), late=(tide[:, 2], .06), rock=(np.minimum(water[:, 2], 80) / 10, .4), picture=(sea[:, 1] / 255, .06), row=(row, .06), **clear, **rest)
if steep:
    close = 1 - smooth(tx, 14, 30); traits = dict(edge=(tx, .10), along=(tide[:, 1], .4), late=(tide[:, 2], .04), breaks=(water[:, 0] / 20 * close, .10), ends=(water[:, 1] / 40 * close, .10), rock=(np.minimum(water[:, 2], 80) / 10, .4), beach=(water[:, 3] / 255, .06), picture=(sea[:, 1] / 255, .06), row=(row, .06), **clear, **rest)
bearing = (np.arctan2(E, N) - np.pi / 2) % (2 * np.pi); work = p.at("simplify"); os.makedirs(work, exist_ok=True); app = os.path.realpath(os.path.expanduser(a.app) + "/node_modules/three"); np.stack([bearing, .15 * np.log(np.maximum(d, 1)), np.zeros_like(d)], 1).astype(np.float32).tofile(work + "/place.f32"); np.stack([v / t for v, t in traits.values()], 1).astype(np.float32).tofile(work + "/traits.f32"); O.astype(np.uint32).tofile(work + "/index.u32"); d.astype(np.float32).tofile(work + "/ring.f32")
json.dump(dict(traits=len(traits), error=a.error, loose=900. if (rocky or {}).get("from_afar") else 120., rounds=[[0, 70, 130, 250, 500, 3000], [0, 95, 180, 350, 800, 3000], [0, 60, 150, 300, 600, 3000]]), open(work + "/info.json", "w")); subprocess.run(["node", os.path.join(os.path.dirname(os.path.abspath(__file__)), "simplify_sea.mjs"), work, app + "/examples/jsm/libs/meshopt_simplifier.module.js"], check=True)
K = np.fromfile(work + "/coarse.u32", np.uint32).reshape(-1, 3).astype(int); np.savez(p.at("coarse.npz"), T=T, K=K, shore=shore, open_sea=open_sea, touches=touches, water=water, grow=grow); print(f"{len(O)} triangles -> {len(K)}, {len(np.unique(O))} points -> {len(np.unique(K))}")

for device, deg in (("headset", 12.6), ("phone held upright", 22), ("computer", 36)):          # pixels a degree
    for what, t in (("before", O), ("after", K)):
        q = np.stack([E, N, U], 1)[t] - np.array([0, 0, 1.6]); el = np.degrees(np.arctan2(q[..., 2], np.hypot(q[..., 0], q[..., 1]))); az = np.degrees(np.unwrap(np.arctan2(q[..., 0], q[..., 1]), axis=1)); A = .5 * abs((az[:, 1] - az[:, 0]) * (el[:, 2] - el[:, 0]) - (az[:, 2] - az[:, 0]) * (el[:, 1] - el[:, 0])) * deg * deg; w, h = np.ptp(az, axis=1) * deg, np.ptp(el, axis=1) * deg
        cost = np.maximum(A + 1.5 * (w + h) + 1, 4 * (A > .02)); print(f"  {device:18s} {what:6s} {np.median(w):6.1f} x {np.median(h):5.2f} pixels (the median); a pixel is worked out about {cost.sum() / A.sum():.1f} times")

gone = np.setdiff1d(np.unique(O), np.unique(K)); q = P[gone]; of = np.full(len(gone), -1); share = np.zeros((len(gone), 3))
for i, t in enumerate(K):
    A = P[t]; near = np.where((q >= A.min(0) - 1e-6).all(1) & (q <= A.max(0) + 1e-6).all(1) & (of < 0))[0]; M = np.array([A[1] - A[0], A[2] - A[0]]).T
    if len(near) and abs(np.linalg.det(M)) > 1e-9: s = (np.linalg.inv(M) @ (q[near] - A[0]).T).T; s = np.stack([1 - s.sum(1), s[:, 0], s[:, 1]], 1); ok = (s > -1e-4).all(1); of[near[ok]] = i; share[near[ok]] = s[ok]
ok = of >= 0; print(f"what the {len(gone)} dropped points get instead ({(~ok).sum()} lie in no triangle), and how far that is off:")
for name, (v, t) in traits.items(): e = np.abs((v[K[of[ok]]] * share[ok]).sum(1) - v[gone[ok]]); print(f"  {name:6s} half of them under {np.median(e):.3f}, 90 % under {np.percentile(e, 90):.3f}, 99 % under {np.percentile(e, 99):.3f}")

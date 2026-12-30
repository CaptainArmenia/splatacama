"""two_flights.py <scene> <the other scene> <fit.npz> <new scene id>   two flights over neighbouring places, as if all photos had been taken for the first one.

Ña María's two pircas are 30 m apart and were photographed ten minutes from each other: the second flight looks from above on slopes that the first one shows from eye level only. Each photo's depth is measured in its camera's own
frame, so nothing has to be measured again: the other scene's cameras are turned and moved into the first one's frame and their depths multiplied by the scale between the two. (Its near depths, tools/near_stereo.sh, must be there: they fill the far ones' hole round its own middle.) <fit.npz> (tools/two_flights_fit.py) holds k, R, t:
a place x of the other scene lies at k*R@x + t in the first one. Both must be turned level already (cameras.npz).

Writes env2/<new>/: cameras.npz, photos/ (links to both folders), stereo_full/, near_a/, open.npz, model_depth.npz, tone.npz of both; what describes the place itself (elevation, satellite, shore) from the first one. Its heights,
surface and colours have to be made from there on: tools/surround_points.py, then near/far/ground_again.sh. scenes.json needs an entry <new> with "site": the first one's site. Run it with tools/uvp.sh."""
import json, os, shutil, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
W = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); os.chdir(W)
a, b, fit, new = sys.argv[1:5]; A, B, N = (f"env2/{s}" for s in (a, b, new)); f = np.load(fit); k, Q, t = float(f["k"]), f["R"].astype(float), f["t"].astype(float); os.makedirs(N, exist_ok=True)
assert os.path.realpath(N) not in (os.path.realpath(A), os.path.realpath(B)), "the new scene needs a folder of its own"
ca, cb = (dict(np.load(f"{D}/cameras.npz", allow_pickle=True)) for D in (A, B)); na, nb = ([str(n) for n in c["names"]] for c in (ca, cb)); both = set(na) & set(nb); assert not both, f"photos with the same name in both: {sorted(both)[:3]}"
assert ca["W"] == cb["W"] and ca["H"] == cb["H"], "their depths have different sizes"; off = abs(float(cb["F"]) / float(ca["F"]) - 1) * float(ca["W"]) / 2; assert off < .5, f"their focal lengths differ by {off:.2f} pixels at the edge: the depths would have to be drawn again"
C = cb["C"] @ (k * Q).T + t; R = cb["R"] @ Q.T; X = cb["points"] @ (k * Q).T + t          # (rows of R are the camera's axes: d = R @ (x - C))
import scene_level; L = scene_level.level_of({"level": [float(v) for v in ca["level"]]}) if "level" in ca else None; L = np.eye(3) if L is None else L; un = lambda P: P @ L          # (as they were before the scene was turned level: x0 @ L.T = x)
out = dict(ca); cat = lambda p, q: np.concatenate([p, q])
out.update(names=np.array(na + nb), R=cat(ca["R"], R), C=cat(ca["C"], C), points=cat(ca["points"], X), errors=cat(ca["errors"], cb["errors"]), orig=cat(ca["orig"], cb["orig"]), size=cat(ca["size"], cb["size"]))
out.update(track_offs=cat(ca["track_offs"], cb["track_offs"][1:] + ca["track_offs"][-1]), tracks=cat(ca["tracks"], cb["tracks"] + len(na)), photos=np.array(f"{W}/{N}/photos"))
if "R0" in ca: out.update(R0=cat(ca["R0"], R @ L), C0=cat(ca["C0"], un(C)), points0=cat(ca["points0"], un(X)))
np.savez(f"{N}/cameras.npz", **out); os.makedirs(f"{N}/photos", exist_ok=True)
for c, ns in ((ca, na), (cb, nb)):
    for n in ns:
        p = f"{N}/photos/{n}"
        if not os.path.lexists(p): os.symlink(os.path.join(str(c["photos"]), n), p)
def one(q):
    s, n = q; o = f"{N}/{s}/{n}.npz"
    if os.path.exists(f"{A}/{s}/{n}.npz"): (os.path.exists(o) and os.remove(o)); os.link(f"{A}/{s}/{n}.npz", o); return 1
    have = [f"{B}/{e}/{n}.npz" for e in ((s, "near_a") if s == "stereo_full" else (s,)) if os.path.exists(f"{B}/{e}/{n}.npz")]
    if not have: return 0
    z = dict(np.load(have[0]))
    if len(have) == 2: y = np.load(have[1]); q = (z["depth"] <= 0) & (y["depth"] > 0); z["depth"][q] = y["depth"][q]; z["cost"][q] = y["cost"][q]          # (the far depths have a hole of some 20 m round their own scene's middle, which here lies in the land around)
    z["depth"] = (z["depth"] * k).astype(z["depth"].dtype)
    if "neighbours" in z: z["neighbours"] = np.where(z["neighbours"] >= 0, z["neighbours"] + len(na), z["neighbours"])
    np.savez_compressed(o + ".part.npz", **z); os.replace(o + ".part.npz", o); return 1
for s in ("stereo_full", "near_a"):
    if not os.path.isdir(f"{A}/{s}") and not os.path.isdir(f"{B}/{s}"): continue
    os.makedirs(f"{N}/{s}", exist_ok=True)
    with ThreadPoolExecutor(6) as ex: g = list(ex.map(one, [(s, n) for n in na + nb]))
    print(f"{s}: {sum(g[:len(na)])} of {len(na)} and {sum(g[len(na):])} of {len(nb)} photos have a depth")
for e, keys in (("open", ("open",)), ("model_depth", ("depth", "clear")), ("tone", ("gain", "left"))):
    if all(os.path.exists(f"{D}/{e}.npz") for D in (A, B)): p, q = (np.load(f"{D}/{e}.npz") for D in (A, B)); np.savez_compressed(f"{N}/{e}.npz", **{x: cat(p[x], (q[x] * k).astype(q[x].dtype) if x == "depth" else q[x]) for x in keys})
for e in ("people.json", "near_people.json"):
    g = {}
    for D in (A, B): g.update(json.load(open(f"{D}/{e}")) if os.path.exists(f"{D}/{e}") else {})
    if g: json.dump(g, open(f"{N}/{e}", "w"))
for e in ("dem_patch.npz", "sat.npz", "shore.npz", "model_top.npz", "grain.json", "level.npz", "tracks.json"):
    if os.path.exists(f"{A}/{e}"): shutil.copy2(f"{A}/{e}", f"{N}/{e}")
if os.path.exists(f"{A}/grain.json"): print("grain.json names photos and places of the first scene: look at it")
print(f"env2/{new}: {len(na)} + {len(nb)} photos; scale {k:.4f}; the other scene's middle lies at {np.round(t, 2).tolist()}")

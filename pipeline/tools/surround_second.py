"""surround_second.py <scene> <out folder> --splats <file.splat> --land <version>
What every photo has in sight of the FINISHED scene (its splats and its painted land), as a depth per photo. shore_stand.py and land_sharp.py need it: they put a single photo's pixels onto ground whose height is known, and must not take the hill in front for that ground.
It was written as the start of a second measuring of all far depths (near/far/far_depths.sh with SECOND="<splats> <land>"). THAT GAINED NOTHING: at Ña María the share of ground with a right depth stayed the same to within two hundredths in every direction, after 35 minutes; what had helped was the better choice of partners (surround_stereo.py --free .5). Why it was tried:
The first time those came from the first trained model (surround_prep.py), which has the ground beyond the site at almost any depth, or none. Behind Ña María's hill the photos were then compared with ones that show something else, or searched at the wrong distance,
and a plain that four photos and more show was measured by none (29 Dec 2026). Writes <out folder>/model_depth.npz, with links to the scene's cameras.npz and dem_patch.npz beside it. near/far/far_depths.sh with SECOND="<splats> <land>" does this and the three passes after it."""
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, near_middle, surround_slim, visitor
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("out"); ap.add_argument("--splats", required=True); ap.add_argument("--land", required=True); ap.add_argument("--app", default=f"{visitor.WORK}/env2/app"); ap.add_argument("--photos", help="only these (numbers from 0, as in cameras.npz): a test; the others keep what they have"); ap.add_argument("--pic"); a = ap.parse_args(); t0 = time.time()
E = f"{visitor.WORK}/env2/{a.scene}"; os.makedirs(a.out, exist_ok=True)
for f in ("cameras.npz", "dem_patch.npz"):
    if not os.path.exists(f"{a.out}/{f}") and os.path.exists(f"{E}/{f}"): os.symlink(f"{E}/{f}", f"{a.out}/{f}")
c = np.load(f"{E}/cameras.npz", allow_pickle=True); R, C, n = c["R"], c["C"], len(c["names"]); w, h = int(c["W"]) // 2, int(c["H"]) // 2; Q = 2; W, H, F = w // Q, h // Q, float(c["F"]) / 2 / Q; pick = [int(v) for v in a.photos.split(",")] if a.photos else list(range(n))          # (drawn at half the size of the first measuring: a start is all it has to be)
name = f"{visitor.site(a.scene)}_land_{a.land}"; height = near_middle.painted(a.app, name); G = []
for half, step in ((300., .5), (6000., 10.)): q = np.arange(-half, half + step / 2, step); X, Y = np.meshgrid(q, -q); G.append((half, step, height(X.ravel(), Y.ravel()).reshape(X.shape).astype(np.float32)))
S = np.exp(np.arange(np.log(1.5), np.log(8000), .03)); x, y = np.meshgrid((np.arange(W) + .5 - W / 2) / F, (np.arange(H) + .5 - H / 2) / F); ray = np.stack([x, y, np.ones_like(x)], -1)


def land(i):          # where each line of sight meets the painted land (0: nowhere)
    v = ray @ R[i]; out = np.zeros((H, W), np.float32); was = np.full((H, W), np.nan)
    for j, t in enumerate(S):
        P = C[i] + v * t; half, step, z = G[0] if t < 260 and np.abs(C[i][:2]).max() + t < 299 else G[1]; over = P[..., 2] - cv2.remap(z, ((P[..., 0] + half) / step).astype(np.float32), ((half - P[..., 1]) / step).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        hit = (over < 0) & (out == 0) & (was > 0); out[hit] = (S[j - 1] + (t - S[j - 1]) * (was / np.maximum(was - over, 1e-6)))[hit]; was = np.where(over > 0, over, np.nan)
        if t > 60 and (out > 0)[H // 2:].all() and j % 20 == 0 and (out > 0).mean() > .98: break
    return out


m = visitor.load(a.scene, a.splats); e = m["enu"]; keep = m["opacity"] > .05; print(f"{name}: {keep.sum():,} splats, {len(pick)} photos of {W} x {H}; {time.time() - t0:.0f} s"); old = np.load(f"{E}/model_depth.npz"); D, K = old["depth"].astype(np.float32), old["clear"].copy()
with ThreadPoolExecutor(6) as ex: L = dict(zip(pick, ex.map(land, pick)))
print(f"the land in all of them; {time.time() - t0:.0f} s"); seen, pu, pv = (np.empty((8, len(keep)), np.float32) for _ in range(3)); far = lambda i, o: (cv2.resize(o, (w, h), interpolation=cv2.INTER_NEAREST))
for a_ in range(0, len(pick), 8):
    B = pick[a_:a_ + 8]; Rc = np.ascontiguousarray(R[B]); tc = np.ascontiguousarray(np.stack([-R[i] @ C[i] for i in B])); Ts, Ds = np.empty((len(B), H, W), np.float32), np.empty((len(B), H, W), np.float32); visitor.draw_views(m["enu"], m["cov6"], m["opacity"], m["rgb"], keep, Rc, tc, F, W / 2, H / 2, W, H, Ts, Ds, seen[:len(B)], pu[:len(B)], pv[:len(B)])
    for k, i in enumerate(B):
        s = np.where(Ts[k] < .5, Ds[k] / np.maximum(1 - Ts[k], 1e-6), 0); g = L[i]; d = np.where((s > 0) & ((g == 0) | (s < 1.02 * g + .3)), s, g); D[i] = far(i, d.astype(np.float32)); K[i] = far(i, np.where(d > 0, 0, 255).astype(np.uint8))          # (what the painted land hides of the splats isn't there in the app either)
D = np.minimum(D, 6e4); surround_slim.save(f"{a.out}/model_depth.npz", depth=D.astype(np.float16), clear=K); print(f"-> {a.out}/model_depth.npz; {time.time() - t0:.0f} s")
if a.pic: V = lambda z: cv2.applyColorMap(np.where(z > 0, 255 * np.clip(np.log(np.maximum(z, 1) / 2) / np.log(300), 0, 1), 0).astype(np.uint8), cv2.COLORMAP_TURBO); O = old["depth"].astype(np.float32); cv2.imwrite(a.pic, np.vstack([np.hstack([V(O[i]), V(D[i])]) for i in pick[:: max(1, len(pick) // 5)][:6]]))

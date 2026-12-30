"""near_eyes.py <scene> <seeds.npz> <tiles dir> [--splats live.splat] [--land v2] [--radius 32] [--mid e,n] [--n 48] [--size 1200x900]
Adds the views visitors have to a training set (near_tiles.py's), for near_fit.py: no photo looks at a cliff from the beach below it, or at the foot of a wall from a path, so there nothing kept the splats together, and one saw through
rock that was measured. These views have no picture. The training uses them for one thing only: where the given points say there is a surface, nothing behind it may shine through.
From the places the app lets a visitor's camera be (near_keep.stands, its own rule) those that between them see most of the given points, each point a few times. Eight more are kept out of the training, to measure what still shines through."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numba as nb, numpy as np, pycolmap, near_keep, near_middle, visitor
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "seeds", "tiles")]; ap.add_argument("--splats", required=True, help="the live scene: what visitors stand on"); ap.add_argument("--land", required=True); ap.add_argument("--radius", type=float, default=400); ap.add_argument("--mid", default="0,0"); ap.add_argument("--n", type=int, default=48); ap.add_argument("--held", type=int, default=8); ap.add_argument("--size", default="1200x900"); ap.add_argument("--clear", type=float, default=.8, help="metres from the eye to the nearest given point, at least"); a = ap.parse_args(); t0 = time.time()
@nb.njit(fastmath=True, cache=True)
def seen(p, s, r, c, f, w, h, q, out):          # the given points' weights in one view: how large each shows, 0 when hidden or outside
    D = np.full((h // q + 1, w // q + 1), np.float32(1e9)); k = np.empty((len(p), 3), np.float32); out[:] = 0
    for i in range(len(p)):
        x, y, z = p[i, 0] - c[0], p[i, 1] - c[1], p[i, 2] - c[2]; d = r[2, 0] * x + r[2, 1] * y + r[2, 2] * z; k[i, 2] = 0
        if d < .3: continue
        u = (r[0, 0] * x + r[0, 1] * y + r[0, 2] * z) / d * f + w / 2; v = (r[1, 0] * x + r[1, 1] * y + r[1, 2] * z) / d * f + h / 2
        if u < 0 or v < 0 or u >= w or v >= h: continue
        k[i, 0] = u; k[i, 1] = v; k[i, 2] = d; g = max(s[i] / d * f / q, .5)
        for b in range(max(int(v / q - g + .5), 0), min(int(v / q + g + .5), h // q) + 1):
            for t in range(max(int(u / q - g + .5), 0), min(int(u / q + g + .5), w // q) + 1):
                if d < D[b, t]: D[b, t] = d
    for i in range(len(p)):
        d = k[i, 2]
        if d > 0 and d < D[int(k[i, 1]) // q, int(k[i, 0]) // q] * 1.02 + .2: out[i] = min((s[i] / d * f) ** 2, 400.)
if __name__ == "__main__":
    z = np.load(a.seeds); mid = np.array([float(v) for v in a.mid.split(",")]); p, s = z["p"].astype(np.float64), z["s"].astype(np.float64); m = np.hypot(p[:, 0] - mid[0], p[:, 1] - mid[1]) < a.radius; p, s = p[m], s[m]; L = visitor.limits(a.scene); w, h = (int(v) for v in a.size.split("x")); ctr = np.load(f"{a.tiles}/views.npz")["ctr"]
    V = near_keep.stands(visitor.load(a.scene, a.splats), 8 * a.n, L, seed=11, land=near_middle.painted(f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.land}")); tr = cKDTree(p); near, _ = tr.query(np.array([v[0] for v in V]), workers=6); V = [v for v, d in zip(V, near) if d > a.clear]; cams = [visitor.camera(e, t, w, h) for e, t in V]
    few = np.random.default_rng(2).permutation(len(p))[:200000]; W = np.zeros((len(V), len(few)), np.float32); o = np.zeros(len(p), np.float32)
    for i, ((e, _), c) in enumerate(zip(V, cams)): seen(p, s, c[0], np.asarray(e, float), c[2], w, h, 8, o); W[i] = o[few]
    left = np.ones(len(few), np.float32); pick = []
    for _ in range(min(a.n, len(V))):          # what a view adds counts half as much for each view that has it already
        g = W @ left; g[pick] = -1; i = int(g.argmax())
        if g[i] <= 0: break
        pick.append(i); left[W[i] > 0] *= .5
    rest = [i for i in np.argsort(-W.sum(1)) if i not in pick and W[i].any()]; held = [rest[int(k)] for k in np.linspace(0, len(rest) * .7, a.held, endpoint=False)] if len(rest) >= a.held else []
    # into the training set, after its own views
    d = f"{a.tiles}/txt"; keep = [l for l in open(f"{d}/images.txt").read().split("\n") if l.strip() and " zz_" not in l]; cm = [l for l in open(f"{d}/cameras.txt").read().split("\n") if l.strip() and not l.startswith("3 ")]; f = cams[0][2]; rows = []
    for q in os.listdir(f"{a.tiles}/images"):
        if q.startswith("zz_"): os.remove(f"{a.tiles}/images/{q}")
    names = []
    for k, i in enumerate(pick + held):
        n = f"zz_{'eye' if k < len(pick) else 'test'}_{k:03d}.JPG"; r = cams[i][0]; t = -r @ (np.asarray(V[i][0], float) + ctr); q = pycolmap.Rotation3d(r).quat; rows.append(f"{len(keep) + k + 1} {q[3]} {q[0]} {q[1]} {q[2]} {t[0]} {t[1]} {t[2]} 3 {n}"); names.append(n); cv2.imwrite(f"{a.tiles}/images/{n}", np.full((h, w, 3), 128, np.uint8))
    open(f"{d}/images.txt", "w").write("".join(l + "\n\n" for l in keep + rows)); open(f"{d}/cameras.txt", "w").write("\n".join(cm + [f"3 PINHOLE {w} {h} {f} {f} {w / 2} {h / 2}"]) + "\n"); r = pycolmap.Reconstruction(); r.read_text(d); r.write_binary(f"{a.tiles}/sparse/0")
    np.savez(f"{a.tiles}/eyes.npz", names=names, R=np.array([cams[i][0] for i in pick + held]), C=np.array([V[i][0] for i in pick + held], float), f=np.full(len(names), f), held=np.arange(len(names)) >= len(pick), size=(w, h)); n = (W[pick] > 0).sum(0); r_ = np.array([np.hypot(*V[i][0][:2]) for i in pick]); u_ = np.array([V[i][0][2] for i in pick])
    print(f"{len(pick)} views from where visitors stand ({r_.min():.0f} to {r_.max():.0f} m from the middle, {u_.min():.0f} to {u_.max():.0f} m up) and {len(held)} to measure with; {(n > 0).mean():.0%} of the given points show in one of them, {(n > 2).mean():.0%} in three or more; {time.time() - t0:.0f} s")

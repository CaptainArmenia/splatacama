"""reachable.py <scene> <file.splat> <painted land's version> "<e,n,u>" ... [--whole unthinned.splat] [--r .8] [--of 384] [--head 128] [--pic out.jpg]
Can a visitor see these places at all? near_better.py's worse.jpg compares two files from all sides, also from where the app never lets a camera go: the outward side of an outcrop whose foot lies outside the visitors' circle looks bad
there and nobody ever sees it (the first Ña María pirca, 29 Dec 2026: six places; near_keep.py had thinned them on purpose).
  --of     so many views the page's camera can take (near_keep.stands: visitor.limits, the app's own rule), --head so many of someone with a headset, on their feet anywhere in the circle.
  Printed for each place (all splats within --r metres of it): in how many views it shows, the largest share of a picture it fills, and that view as "e,n,u>e,n,u" for lookp.sh and cpu.py.
  --whole  the same scene before thinning: the views in which the place shows most are drawn from both, and the grey levels between them, in blocks of 4 pixels where the place is, are printed. --pic: those pieces, whole left, thinned right.
Views given with a leading space (" -12,3,-1"): the minus."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools")); import argparse, numpy as np, visitor, near_keep, near_middle
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "src", "land")]; ap.add_argument("at", nargs="+"); ap.add_argument("--whole"); ap.add_argument("--r", type=float, default=.8); ap.add_argument("--of", type=int, default=384); ap.add_argument("--head", type=int, default=128); ap.add_argument("--pic"); a = ap.parse_args()
P = np.array([[float(v) for v in p.split(",")] for p in a.at]); L = visitor.limits(a.scene); land = near_middle.painted(f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.land}"); g = visitor.load(a.scene, a.src); W, H = 640, 360
near_keep.HEAD = 0; V = near_keep.stands(g, a.of, L, seed=91, land=land); kind = ["page"] * len(V)
if a.head: near_keep.HEAD = 1; V += near_keep.stands(g, a.head, L, seed=92, land=land); kind += ["headset"] * a.head; near_keep.HEAD = 0
cam = [visitor.camera(e, t, W, H) for e, t in V]; near_keep.numba.set_num_threads(6); near = [np.flatnonzero(((g["enu"] - p) ** 2).sum(1) < a.r ** 2) for p in P]; M = np.zeros((len(V), len(P)))
print(f"{a.scene}: the camera stays within {L['around']:.1f} m of the centre, measured on the ground; {a.of} views of the page, {a.head} of a headset")
for k in range(0, len(V), 6):
    c = cam[k:k + 6]; o = np.zeros((len(c), len(g["enu"])), np.float32); near_keep.many(g["enu"], g["cov6"], g["opacity"], np.ascontiguousarray([x[0] for x in c]), np.ascontiguousarray([x[1] for x in c]), *cam[0][2:], W, H, o)
    for j, q in enumerate(near): M[k:k + len(c), j] = o[:, q].sum(1)
S = M / (W * H); w = visitor.load(a.scene, a.whole) if a.whole else None; rows = []
def draw(f, c):
    I = np.zeros((1, H * 2, W * 2, 3), np.float32); D = np.zeros((1, H * 2, W * 2), np.float32); near_keep.pictures(f["enu"], f["cov6"], f["opacity"], f["rgb"], np.ascontiguousarray([c[0]]), np.ascontiguousarray([c[1]]), c[2], c[3], c[4], W * 2, H * 2, np.array([128., 128., 128.], np.float32), I, D); return I[0]
for j, p in enumerate(P):
    b = int(S[:, j].argmax()); n = int((S[:, j] > 5e-4).sum()); e, t = V[b]; line = f"  {p[0]:.1f},{p[1]:.1f},{p[2]:.1f} ({np.hypot(p[0], p[1]):.1f} m from the centre): shows in {n} of {len(V)} views (more than .05% of the picture); at most {S[b, j]:.2%}, {kind[b]}"
    if S[b, j] > 5e-4: line += ' " ' + ",".join(f"{v:.1f}" for v in e) + ">" + ",".join(f"{v:.1f}" for v in t) + '"'
    if w is not None and S[b, j] > 5e-4:
        best = np.argsort(-S[:, j])[:3]; lev = []
        for v in best:
            if S[v, j] <= 5e-4: continue
            c = visitor.camera(*V[v], W * 2, H * 2); A, B = draw(w, c), draw(g, c); q = near[j]; x = (g["enu"][q] - V[v][0]) @ c[0].T; ok = x[:, 2] > .1; u = c[2] * x[ok, 0] / x[ok, 2] + c[3]; vv = c[2] * x[ok, 1] / x[ok, 2] + c[4]; ok = (u > 0) & (u < W * 2) & (vv > 0) & (vv < H * 2)
            if ok.sum() < 5: continue
            x0, x1, y0, y1 = int(np.percentile(u[ok], 5)), int(np.percentile(u[ok], 95)) + 5, int(np.percentile(vv[ok], 5)), int(np.percentile(vv[ok], 95)) + 5; bl = lambda i: i[y0:y0 + (y1 - y0) // 4 * 4, x0:x0 + (x1 - x0) // 4 * 4].reshape((y1 - y0) // 4, 4, (x1 - x0) // 4, 4, 3).mean((1, 3)).mean(-1)
            d = np.abs(bl(A) - bl(B)); lev.append(((d > 12).mean(), d.mean())); len(lev) == 1 and rows.append((A, B, (x0, y0, x1, y1)))
        if lev: line += f"; whole and thinned there: {np.mean([q[1] for q in lev]):.1f} grey levels apart on average, {np.mean([q[0] for q in lev]):.1%} of the blocks by more than 12"
    print(line)
if a.pic and rows:
    import cv2; out = []
    for A, B, (x0, y0, x1, y1) in rows:
        cx, cy, h = (x0 + x1) / 2, (y0 + y1) / 2, max(90, (y1 - y0) * .8, (x1 - x0) * .5); X0, Y0 = int(np.clip(cx - 1.6 * h, 0, max(W * 2 - 3.2 * h, 0))), int(np.clip(cy - h, 0, max(H * 2 - 2 * h, 0))); f = lambda i: cv2.resize(np.clip(i[Y0:int(Y0 + 2 * h), X0:int(X0 + 3.2 * h)], 0, 255).astype(np.uint8), (720, 450), interpolation=cv2.INTER_AREA if h > 225 else cv2.INTER_CUBIC); out.append(np.hstack([f(A), f(B)]))
    cv2.imwrite(a.pic, np.vstack(out)[..., ::-1]); print("->", a.pic)

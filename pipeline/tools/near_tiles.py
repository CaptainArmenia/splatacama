"""near_tiles.py <scene> <seeds.npz> <out dir> --radius 15 [--mid e,n] [--far 35] [--whole 18] [--share .2] [--held a,b] [--drop a,b] [--keep list] [--gains f] [--tone near_tone.py's, better than the gains] [--most 420] [--depths near_a]
A training set at the photos' full size for near_fit.py: every photo within --far metres of the place is cut into four views, a wide photo (5280 x 2970) into six (turned pinhole cameras at the photo's own scale, overlapping, never past the photo's
edge; in the shore step, whose trainer leaves out what lies past it, right up to every edge: rims()), of which those that look at the measured ground (near_seeds.py's points within --radius, on at least --share of the view) are kept; photos within --whole metres go in whole at half size as well."""
import argparse, json, os, sys, math
import cv2, numpy as np, pycolmap
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("seeds"); ap.add_argument("out"); ap.add_argument("--radius", type=float, default=15); ap.add_argument("--mid", default="0,0"); ap.add_argument("--far", type=float, default=35); ap.add_argument("--whole", type=float, default=18); ap.add_argument("--depths", default="near_a", help="env2/<scene>/<folder> of the photos' own depths, by which --most tells what stands before what: stereo_full for the far ground"); ap.add_argument("--share", type=float, default=.2); ap.add_argument("--held", default=""); ap.add_argument("--drop", default=""); ap.add_argument("--keep"); ap.add_argument("--gains"); ap.add_argument("--tone"); ap.add_argument("--count", action="store_true", help="only say how many views there are, and which --most would keep; writes nothing"); ap.add_argument("--most", type=int, default=0, help="keep this many views at most, the most useful ones (near_pick.py): the trainer holds them all in memory, 20 MB each. 0: all"); ap.add_argument("--focal", type=float, default=0, help="pixels; 0: the photos' own scale, or a little less where that covers them without a gap"); a = ap.parse_args()
W0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); cfg = json.load(open(f"{W0}/scenes.json"))[a.scene]; ctr = np.array(cfg["center"]); c = np.load(f"{W0}/env2/{a.scene}/cameras.npz", allow_pickle=True); names = [str(n) for n in c["names"]]; R, C = c["R"].astype(float), c["C"].astype(float); mid = np.array([float(v) for v in a.mid.split(",")])
nm = lambda s: {q if q.endswith("JPG") else f"DJI_{q}.JPG" for q in s.split(",") if q}; no = nm(a.held) | nm(a.drop); keep = {l.strip() for l in open(a.keep)} if a.keep else set(names); G = json.load(open(a.gains)) if a.gains else None; G = dict(zip(G["names"], G["rgb"])) if G else {}
TN = None
if a.tone: sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import near_tone; TN = dict(np.load(a.tone)); TN["at"] = {str(n): k for k, n in enumerate(TN["names"])}
Z_ = np.load(a.seeds); P = Z_["p"].astype(float); in_ = np.flatnonzero(np.hypot(P[:, 0] - mid[0], P[:, 1] - mid[1]) < a.radius); in_ = in_[np.random.default_rng(0).permutation(len(in_))[:60000]]; NO_ = Z_["n"][in_].astype(float) if "n" in Z_.files else np.tile([0, 0, 1.], (len(in_), 1)); P = P[in_]; m3 = np.array([*mid, np.median(P[:, 2])]); w, h = 1920, 1440; W_, H_ = (int(v) for v in c["size"][0]); fx_, fy_ = c["orig"][0][:2]; nx, ny = max(2, math.ceil(W_ / w - .1)), max(2, math.ceil(H_ / h - .1)); F = {1: max(float(c["F"]), h * fy_ / H_), 2: a.focal or fx_ * min(1, 1.0044 * nx * w / W_, 1.0044 * ny * h / H_)}          # (4000 x 3000: two by two views; 5280 x 2970: three by two, and the half-size view is the photo's middle, as high as the photo)
dec = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4); enc = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - .055)
for d in ("images", "sparse/0", "txt"): a.count or os.makedirs(f"{a.out}/{d}", exist_ok=True)
RIMS = "/shore/" in os.path.realpath(a.out)          # (near_fit.py --shore learns nothing from what lies past a photo: shore_views.py. The near ground's trainer has no such mask, and there other photos cover what one leaves out)
for f in [] if a.count else os.listdir(f"{a.out}/images"): os.remove(f"{a.out}/images/{f}")
def turn(t): t = t / np.linalg.norm(t); v = np.cross([0, 0, 1.], t); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return (np.eye(3) + K + K @ K / (1 + t[2])).T
def where(i, A, f, X, Y):
    d = np.stack([X, Y, np.ones_like(X)], -1) @ A; x, y = d[..., 0] / d[..., 2], d[..., 1] / d[..., 2]; fx, fy, cx, cy, k1, k2, p1, p2 = c["orig"][i]; r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2
    u = fx * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + cx - .5; v = fy * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + cy - .5; return u, v
def views(i):          # the full-size views (four of a 4:3 photo, six of a wide one): turned out as far as the photo reaches
    f = F[2]; e = np.linspace(-1, 1, 25); X, Y = np.meshgrid(e * w / 2 / f, e * h / 2 / f); W, H = c["size"][i]; fx, fy = c["orig"][i][:2]
    for k in range(nx * ny):
        for s in np.arange(1.1, 0, -.02):
            A = turn(np.array([((k % nx + .5) / nx - .5) * s * W / fx, ((k // nx + .5) / ny - .5) * s * H / fy, 1])); u, v = where(i, A, f, X, Y)
            if (u >= 0).all() and (v >= 0).all() and (u <= W - 1).all() and (v <= H - 1).all(): break
        yield A
def rims(i):          # the shore step: the upper views begin exactly at the photo's upper edge, the lower ones end at its lower one, the outer ones reach its sides. Views that only had to lie within the photo left out a tenth of it, up to 176 rows along the upper edge, for turned views are slanted in it: a hill cut off by the frame kept a crest of big soft discs no photo had taught anything (Pirca Las Locitas)
    if ny != 2: yield from views(i); return
    f = F[2]; W, H = c["size"][i]; fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][i]; t = np.linspace(0, 1, 61); u, v = np.concatenate([[t * W, 0 * t], [t * W, 0 * t + H], [0 * t, t * H], [0 * t + W, t * H]], 1); qx, qy = (u - ox) / fx, (v - oy) / fy; x, y = qx, qy
    for _ in range(8): r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2; x, y = (qx - 2 * p1 * x * y - p2 * (r2 + 2 * x * x)) / rad, (qy - p1 * (r2 + 2 * y * y) - 2 * p2 * x * y) / rad
    E = np.stack([x, y, np.ones_like(x)], -1).reshape(4, 61, 3); al = math.atan(h / 2 / f)
    for k in range(nx * ny):
        up = k < nx; g = np.abs(E[0 if up else 1, :, 1]).max(); sg = -1 if up else 1; b = math.atan(g) - al; n_ = np.array([0, -sg, g]) / math.hypot(1, g); B = np.array([[1, 0, 0], [0, math.cos(b), sg * math.sin(b)], [0, -sg * math.sin(b), math.cos(b)]]); K = np.array([[0, -n_[2], n_[1]], [n_[2], 0, -n_[0]], [-n_[1], n_[0], 0]]) * -sg; j = 2 * (k % nx) / (nx - 1) - 1
        for z in np.radians(np.arange(0, 45, .25)):          # turned along that edge until the outer view holds the photo's side
            A = (np.eye(3) + math.sin(z * j) * K + (1 - math.cos(z * j)) * K @ K) @ B
            if j == 0: break
            s = E[2 if j < 0 else 3]; s = s[s[:, 1] * sg > -.02] @ ((np.eye(3) + math.sin(z * np.sign(j)) * K + (1 - math.cos(z)) * K @ K) @ B); s = s[np.abs(s[:, 1] / s[:, 2]) <= h / 2 / f]
            if len(s) and (np.abs(s[:, 0] / s[:, 2]) <= w / 2 / f).all(): break
        yield A.T
def share(A, i, f):
    q = (P - C[i]) @ (A @ R[i]).T; ok = q[:, 2] > .5; q = q[ok]; u, v = q[:, 0] / q[:, 2] * f + w / 2, q[:, 1] / q[:, 2] * f + h / 2; ok = (u >= 0) & (v >= 0) & (u < w) & (v < h); g = np.zeros((18, 24), bool); g[(v[ok] / h * 18).astype(int), (u[ok] / w * 24).astype(int)] = True; return g.mean(), float(np.median(q[ok, 2])) if ok.any() else 0
def make(q):
    i, k, j, A = q; f = F[k]; X, Y = np.meshgrid((np.arange(w) + .5 - w / 2) / f, (np.arange(h) + .5 - h / 2) / f); u, v = where(i, A, f, X, Y); im = cv2.imread(os.path.join(str(c["photos"]), names[i])); im = cv2.GaussianBlur(im, (0, 0), .82 * fx_ / 2 / f) if k == 1 else im
    im = cv2.remap(im, u.astype(np.float32), v.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    if TN and names[i] in TN["at"]:
        d = np.stack([X, Y, np.ones_like(X)], -1) @ A; im = (enc(near_tone.even(dec(im[..., ::-1] / 255.), d[..., 0] / d[..., 2], d[..., 1] / d[..., 2], TN, TN["at"][names[i]])).clip(0, 1) * 255).round().astype(np.uint8)[..., ::-1]
    elif TN: im = (enc(near_tone.shifted(dec(im[..., ::-1] / 255.), np.array(G.get(names[i], [1, 1, 1])), TN)).clip(0, 1) * 255).round().astype(np.uint8)[..., ::-1]
    elif names[i] in G and np.abs(np.log2(np.array(G[names[i]]))).max() > .02: im = (enc(dec(im[..., ::-1] / 255.) * np.array(G[names[i]])).clip(0, 1) * 255).round().astype(np.uint8)[..., ::-1]
    n = f"{names[i][:-4]}_{'w' if k == 1 else j}.JPG"; cv2.imwrite(f"{a.out}/images/{n}", im, [cv2.IMWRITE_JPEG_QUALITY, 97]); return n, k, A @ R[i], C[i]
J = []; dist = np.linalg.norm(C - m3, axis=1)
for i in np.argsort(dist):
    if names[i] in no or names[i] not in keep or dist[i] > a.far + a.radius: continue
    s1 = share(np.eye(3), i, F[1]); 
    if s1[0] > .1 and s1[1] < a.whole: J.append((i, 1, 0, np.eye(3)))
    for j, A in enumerate(rims(i) if RIMS else views(i)):
        s = share(A, i, F[2])
        if s[0] >= a.share and s[1] < a.far: J.append((i, 2, j, A))
if a.most and len(J) > a.most:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import near_pick; pick = lambda Q, n: near_pick.pick(Q, n, P, NO_, R, C, names, F, (w, h), f"{W0}/env2/{a.scene}", float(c["F"]), (int(c["W"]), int(c["H"])), depths=a.depths) if len(Q) > n else Q
    half = [q for q in J if q[1] == 1]; n1 = min(len(half), round(.12 * a.most)); J = pick(half, n1) + pick([q for q in J if q[1] == 2], a.most - n1)          # (whole photos at half size keep a part of the room: by sharpness alone none would be taken, and they teach how the place looks from twice as far)
if a.count: sys.exit(f"{len(J)} views")
with ThreadPoolExecutor(6) as ex: V = sorted(ex.map(make, J), key=lambda v: v[0])
with open(f"{a.out}/txt/cameras.txt", "w") as f:
    for k, g in F.items(): f.write(f"{k} PINHOLE {w} {h} {g} {g} {w / 2} {h / 2}\n")
with open(f"{a.out}/txt/images.txt", "w") as f:
    for i, (n, k, r, cc) in enumerate(V, 1): e = pycolmap.Rotation3d(r).quat; t = -r @ (cc + ctr); f.write(f"{i} {e[3]} {e[0]} {e[1]} {e[2]} {t[0]} {t[1]} {t[2]} {k} {n}\n\n")
with open(f"{a.out}/txt/points3D.txt", "w") as f:
    for i, p in enumerate(P[:2000] + ctr, 1): f.write(f"{i} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f} 128 128 128 .5\n")
r = pycolmap.Reconstruction(); r.read_text(f"{a.out}/txt"); r.write_binary(f"{a.out}/sparse/0"); np.savez(f"{a.out}/views.npz", names=[v[0] for v in V], R=np.array([v[2] for v in V]), C=np.array([v[3] for v in V]), f=np.array([F[v[1]] for v in V]), ctr=ctr, size=(w, h))
print(f"{len({v[0][:8] for v in V})} photos -> {sum(v[1] == 2 for v in V)} full-size views and {sum(v[1] == 1 for v in V)} whole photos at half size; middle of what they see {np.median([share(A, i, F[k])[1] for i, k, j, A in J]):.0f} m away (nearest {min(share(A, i, F[k])[1] for i, k, j, A in J):.0f})")

"""rocks_video.py <place> <video.MP4> --from 9 --for 25 --lens fx,fy,cx,cy,k1,k2,p1,p2 --near 0226-0236,0258-0306 [--again cameras|flat|white|front]          how white water comes and goes among boulders, on a drone's video of this very shore

The numbers in place.json's "rocks": "waves" (near, far, within, towards: rocks.py) and those of course.py come from here. For a shore like this one they can be taken over; its own video is better. The drone may fly along: every picture is laid flat on the sea in the site's own metres, and then only the water moves.
1 frames     ffmpeg takes --rate pictures a second out of it, 1600 pixels wide: <place>/video/fr/
2 cameras    where each was taken from: its features against those of the site's photos that have a measured place in space (--near: the photos that show the same shore). It prints how many it found; fewer than 25 don't count. --lens: the video's own, for pictures of that width
3 flat       laid flat at 0.1 m, north up, over --box west,east,south,north: <place>/video/flat/. From one to the next the rocks lie still
4 white      for every spot of 0.4 m and every picture its light and how much of it is white; when it first turned white, and for how long: white.jpg (above: when, below: how long)
5 front      how the white runs along the shore: a plane through the soonest of these. Then with which pace by the shore and in the open, and from which way, a swell that comes the shortest way through the water gets there at those times: the ten best, for place.json's "waves"
6            how white the water is by the seconds since the front, for spots grouped by how readily they turn white. In spreads of a height that is higher or lower from spot to spot (what share of a bell curve is that white?) all groups follow one line: the course in course.py
"""
import argparse, glob, itertools, os, subprocess, warnings
import cv2, numba as nb, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import binary_closing, distance_transform_edt as edt
from scipy.spatial import cKDTree
from scipy.special import ndtri
from place import LIGHT, Place, linear

ap = argparse.ArgumentParser(); [ap.add_argument(q) for q in ("place", "video")]; ap.add_argument("--from", dest="first", type=float, default=0.); ap.add_argument("--for", dest="seconds", type=float, default=25.); ap.add_argument("--rate", type=float, default=5.); ap.add_argument("--lens"); ap.add_argument("--near"); ap.add_argument("--box", default="-20,150,30,150"); ap.add_argument("--again", default="frames"); a = ap.parse_args()
warnings.simplefilter("ignore", RuntimeWarning); steps = ["frames", "cameras", "flat", "white", "front"]; does = lambda s: steps.index(s) >= steps.index(a.again); p = Place(a.place); d = p.at("video"); at = lambda n: os.path.join(d, n); cv2.setNumThreads(1); west, east, south, north = (float(v) for v in a.box.split(",")); px, many = .1, 4; level, lean = p.sea()
if does("frames"): os.makedirs(at("fr"), exist_ok=True); subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(a.first), "-t", str(a.seconds), "-i", os.path.expanduser(a.video), "-vf", f"fps={a.rate},scale=1600:-2", "-q:v", "2", at("fr/f_%03d.jpg")], check=True)
bent = lambda x, y, k: (lambda r2: (lambda f: (x * f + 2 * k[2] * x * y + k[3] * (r2 + 2 * x * x), y * f + k[2] * (r2 + 2 * y * y) + 2 * k[3] * x * y))(1 + k[0] * r2 + k[1] * r2 * r2))(x * x + y * y)          # the lens


def cameras():
    c = p.cameras(); c = {q: c[q] for q in ("names", "R", "C", "orig", "points", "track_offs", "tracks")}; names = [str(n) for n in c["names"]]; P = c["points"]; seen = [[] for _ in names]
    for i, (x, y) in enumerate(zip(c["track_offs"], c["track_offs"][1:])):
        for t in c["tracks"][x:y]: seen[t].append(i)
    want = [tuple(int(v) for v in q.split("-")) for q in a.near.split(",")]; use = [i for i, n in enumerate(names) if any(q[0] <= int(n[4:8]) <= q[-1] for q in want)]; sift = lambda im: cv2.SIFT_create(9000, contrastThreshold=.02).detectAndCompute(im, None); root = lambda v: np.sqrt(v / np.maximum(v.sum(1, keepdims=True), 1e-6)).astype(np.float32)
    def photo(i):          # its features that lie on a measured point
        im = cv2.imread(f"{p.photos}/{names[i]}", cv2.IMREAD_GRAYSCALE); s = 2000 / im.shape[1]; k, v = sift(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)); q = np.array([z.pt for z in k]) / s; ids = np.array(seen[i]); A = (P[ids] - c["C"][i]) @ c["R"][i].T; o = c["orig"][i]; x, y = bent(A[:, 0] / A[:, 2], A[:, 1] / A[:, 2], o[4:]); uv = np.stack([o[0] * x + o[2], o[1] * y + o[3]], 1)
        far, j = cKDTree(uv).query(q); return root(v[far < 2.5]), ids[j[far < 2.5]]
    with ThreadPoolExecutor(5) as ex: D, I = (np.concatenate(z) for z in zip(*ex.map(photo, use)))
    print(f"{len(use)} photos, {len(D)} of their features have a place in space"); tree = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=96)); tree.add([D]); tree.train(); fx, fy, cx, cy, *k = (float(v) for v in a.lens.split(",")); K, k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]), np.array(k); files = sorted(glob.glob(at("fr/*.jpg")))
    def frame(f): q, v = sift(cv2.imread(f, cv2.IMREAD_GRAYSCALE)); return np.array([z.pt for z in q]), root(v)
    R, C, N, off = [], [], [], []
    with ThreadPoolExecutor(5) as ex: found = list(ex.map(frame, files))
    for q, v in found:
        x, X = [], []
        for g in tree.knnMatch(v, k=6):          # (the second best is one of another point: several photos show the same)
            one = I[g[0].trainIdx]; other = next((h for h in g[1:] if I[h.trainIdx] != one), None)
            if other is None or g[0].distance < .82 * other.distance: x.append(q[g[0].queryIdx]); X.append(P[one])
        x, X = np.array(x), np.array(X); _, r, t, good = cv2.solvePnPRansac(X, x, K, k, iterationsCount=4000, reprojectionError=4., confidence=.9999, flags=cv2.SOLVEPNP_SQPNP); n = 0 if good is None else len(good)
        if n < 25: R.append(np.eye(3)); C.append(np.full(3, np.nan)); N.append(n); off.append(np.nan); continue
        g = good[:, 0]; r, t = cv2.solvePnPRefineLM(X[g], x[g], K, k, r, t); off.append(np.median(np.linalg.norm(cv2.projectPoints(X[g], r, t, K, k)[0][:, 0] - x[g], axis=1))); M = cv2.Rodrigues(r)[0]; R.append(M); C.append((-M.T @ t)[:, 0]); N.append(n)
    np.savez(at("cams.npz"), names=[os.path.basename(f) for f in files], R=np.array(R), C=np.array(C), n=N, off=off, lens=np.array([fx, fy, cx, cy, *k]))
    for i in range(0, len(files), max(len(files) // 12, 1)): print(f"  {os.path.basename(files[i])}: {N[i]} points, {off[i]:.2f} pixels off, taken from {np.round(C[i], 1)}")


def flat():
    os.makedirs(at("flat"), exist_ok=True); [os.remove(f) for f in glob.glob(at("flat/v*.jpg"))]; z = np.load(at("cams.npz"), allow_pickle=True); lens = z["lens"]; E, N = np.meshgrid(np.arange(west, east, px) + px / 2, np.arange(north, south, -px) - px / 2); G = np.stack([E, N, level + E * lean[0] + N * lean[1]], -1)
    def one(i):
        if not np.isfinite(z["C"][i]).all(): return 0
        im = cv2.imread(at(f"fr/{z['names'][i]}")); A = (G - z["C"][i]) @ z["R"][i].T; ok = A[..., 2] > 1; X, Y = (np.where(ok, A[..., j] / np.maximum(A[..., 2], 1e-3), 9) for j in (0, 1)); ok &= X * X + Y * Y < 1.4; x, y = bent(X, Y, lens[4:]); u, v = lens[0] * x + lens[2], lens[1] * y + lens[3]; ok &= (u > 0) & (v > 0) & (u < im.shape[1]) & (v < im.shape[0])
        g = cv2.remap(im, (u - .5).astype(np.float32), (v - .5).astype(np.float32), cv2.INTER_LINEAR); g[~ok] = 0; cv2.imwrite(at(f"flat/v{i:03d}.jpg"), g, [1, 90]); return ok.mean()
    with ThreadPoolExecutor(4) as ex: share = list(ex.map(one, range(len(z["names"]))))
    print(f"{(np.array(share) > .02).sum()} pictures laid flat; each covers {np.median(share) * 100:.0f} % of the box")


def white():
    files = sorted(glob.glob(at("flat/v*.jpg"))); t = np.array([int(os.path.basename(f)[1:4]) / a.rate for f in files])
    def one(f): im = cv2.imread(f); had = cv2.erode((im.max(-1) > 8).astype(np.uint8), np.ones((5, 5))); c = linear(im[..., ::-1] / 255.); light = c @ LIGHT; pale = c.min(-1) / np.maximum(c.max(-1), 1e-6); H, W = light.shape; mean = lambda v: v.astype(np.float32).reshape(H // many, many, W // many, many).mean((1, 3)); ok = mean(had) > .9; return [np.where(ok, mean(v), np.nan) for v in ((light > .36) & (pale > .55), light, pale)]
    with ThreadPoolExecutor(4) as ex: w, light, pale = (np.array(v, np.float32) for v in zip(*ex.map(one, files)))
    even = np.apply_along_axis(lambda v: np.convolve(np.nan_to_num(v), np.ones(5) / 5, "same"), 0, w); on, off = np.full(w.shape[1:], np.nan), np.full(w.shape[1:], np.nan)
    for i in range(6, len(t) - 3): on[np.isnan(on) & (even[i] > .45) & (even[max(i - 8, 0):max(i - 3, 1)].max(0) < .25) & np.isfinite(w[i])] = t[i]
    for i in range(len(t)): off[np.isfinite(on) & np.isnan(off) & (t[i] > on + .8) & (even[i] < .3) & np.isfinite(w[i])] = t[i]
    np.savez(at("white.npz"), w=w, light=light, pale=pale, t=t, on=on, off=off); back = np.max([cv2.resize(cv2.imread(f), (on.shape[1] * 8, on.shape[0] * 8)) for f in files[::max(len(files) // 6, 1)]], 0) * .5
    def paint(v, lo, hi): c = cv2.applyColorMap((np.nan_to_num((v - lo) / (hi - lo)).clip(0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO); big = lambda q: cv2.resize(q, None, fx=8, fy=8, interpolation=0); k = big(np.isfinite(v).astype(np.float32))[..., None] * .85; return (back * (1 - k) + big(c) * k).astype(np.uint8)
    cv2.imwrite(at("white.jpg"), np.concatenate([paint(on, np.nanpercentile(on, 2), np.nanpercentile(on, 90)), paint(off - on, 0, 6)]), [1, 90]); print(f"{np.isfinite(on).sum()} spots turned white; half of them stayed so for more than {np.nanmedian(off - on):.1f} s, a quarter for more than {np.nanpercentile(off - on, 75):.1f} s")


@nb.njit(cache=False)
def sweep(T, sea, slow, h, rounds):          # as in rocks.py: the soonest a front can be there
    H, W = T.shape
    for r in range(rounds):
        most = 0.
        for k in range(4):
            for y in (range(H) if k < 2 else range(H - 1, -1, -1)):
                for i in range(W):
                    x = i if k % 2 == 0 else W - 1 - i
                    if not sea[y, x]: continue
                    u, v = min(T[y, x - 1] if x else 1e9, T[y, x + 1] if x < W - 1 else 1e9), min(T[y - 1, x] if y else 1e9, T[y + 1, x] if y < H - 1 else 1e9); f = slow[y, x] * h; t = min(u, v) + f if abs(u - v) >= f else .5 * (u + v + np.sqrt(2 * f * f - (u - v) ** 2))
                    if t < T[y, x] - 1e-6: most = max(most, T[y, x] - t); T[y, x] = t
        if most < 1e-3: return r + 1
    return rounds


def front():
    z = np.load(at("white.npz")); w, light, pale, t, on = (z[k] for k in ("w", "light", "pale", "t", "on")); H, W = on.shape; cell = px * many; E, N = np.meshgrid(west + (np.arange(W) + .5) * cell, north - (np.arange(H) + .5) * cell)
    m = p.mesh(); C, last = m["C"], m["R"] - 1; X, P = 420, 1.; g = np.arange(-X, X, P) + P / 2; e, n = np.meshgrid(g, g); far = np.log(np.maximum(np.hypot(e, n), .05)); c = np.round((np.arctan2(e, n) % (2 * np.pi)) / (2 * np.pi) * C).astype(int) % C; wet = np.zeros(e.shape, bool)          # what the land's mesh says is water
    for q in range(C): s = c == q; lo = np.log(m["d"][:, q]); r = np.searchsorted(lo, far[s]).clip(1, last); r = np.where(far[s] - lo[r - 1] < lo[r] - far[s], r - 1, r); wet[s] = m["water"][r, q]
    wet |= binary_closing(wet); _, lab, st, _ = cv2.connectedComponentsWithStats((~wet).astype(np.uint8)); off = edt(~np.isin(lab, [i for i in range(1, len(st)) if st[i, 4] > 400])) * P; iy, ix = ((N + X) / P).astype(int).clip(0, len(g) - 1), ((E + X) / P).astype(int).clip(0, len(g) - 1); shore = off[iy, ix]
    k = np.isfinite(on) & (shore > .5) & (shore < 25) & (on > t[0] + 1.2); mid = np.array([np.median(E[k]), np.median(N[k])]).round(); A = np.stack([np.ones(k.sum()), (E[k] - mid[0]) / 10, (N[k] - mid[1]) / 10], 1); y = on[k]
    for share in (.1, .25, .5):
        x = np.linalg.lstsq(A, y, rcond=None)[0]
        for _ in range(200): r = y - A @ x; v = np.where(r > 0, share, 1 - share) / np.maximum(np.abs(r), .05); x = np.linalg.solve((A * v[:, None]).T @ A, (A * v[:, None]).T @ y)
        pace = 10 / np.hypot(*x[1:]); print(f"  {share * 100:.0f} in 100 of the {k.sum()} spots were sooner than: {pace:.1f} m/s towards {np.degrees(np.arctan2(x[1], x[2])) % 360:.0f} degrees"); plane = x if share == .25 else plane if share == .5 else None
    came = plane[0] + plane[1] * (E - mid[0]) / 10 + plane[2] * (N - mid[1]) / 10; some = k & (np.arange(W) % 8 == 0) & (np.arange(H)[:, None] % 5 == 0)
    def off_by(near, open_, within, towards):
        s, u = np.sin(np.radians(towards)), np.cos(np.radians(towards)); T = np.full(e.shape, 1e9); edge = np.zeros(e.shape, bool); edge[:, 0] = s > .01; edge[:, -1] = s < -.01; edge[-1] |= u < -.01; edge[0] |= u > .01; edge &= wet; T[edge] = ((e * s + n * u) / open_)[edge]; sweep(T, wet, 1 / (near + (open_ - near) * (1 - np.exp(-off / within))), P, 12); q = T[iy, ix][some]; ok = q < 1e8; return np.std((q - came[some])[ok]) if ok.mean() > .9 else 99.
    rough = sorted((off_by(4., 8., 25, b), b) for b in range(0, 360, 30)); ways = sorted({(b + v) % 360 for _, b in rough[:2] for v in (-15, 0, 15)}); fits = sorted((off_by(*q, b), *q, b) for q in itertools.product((3.2, 4., 5.), (6.5, 8., 10.), (12, 25, 45)) for b in ways)
    print("  what fits that best (seconds off, near, far, within, towards):"); [print(f"    {f[0]:.2f} s: near {f[1]}, far {f[2]}, within {f[3]}, towards {f[4]}") for f in fits[:10]]

    since = t[:, None, None] - came[None]; blue = np.nanmax(np.where(light < .2, 1 - pale, np.nan), 0); most = np.nanmax(np.where(np.abs(since - 4) < 4, w, np.nan), 0); k = (shore > .5) & (shore < 27) & (most > .25) & (blue > .45); mean = np.nanmean(np.where((since > 0) & (since < 8), w, np.nan), 0); ready = np.digitize(mean, [.1, .25, .4, .55, .7, .85]); print(f"  {k.sum()} spots that are dark water at one time and white at another, by how much of the first 8 seconds they are white: {np.bincount(ready[k], minlength=7)}")
    print("  seconds since the front: share of white, and that in spreads"); rows = []
    for b in range(-3, 11):
        now = (since >= b) & (since < b + 1) & np.isfinite(w) & k[None]; v = [w[now & (ready == i)[None]].mean() if (now & (ready == i)[None]).sum() > 60 else np.nan for i in range(7)]; rows.append(v); print(f"    {b + .5:5.1f}  " + " ".join(f"{q:5.2f}" for q in v) + "   " + " ".join(f"{q:5.1f}" for q in ndtri(np.clip(v, .005, .995))))


if does("cameras"): cameras()
if does("flat"): flat()
if does("white"): white()
front()

"""shore_stamp.py <scene> <points.npz> <joined.splat> <out.splat> [--also <lighter.splat> <its out>] [--near 34] [--reach 130] [--only e,n,r] [--pic folder]
What no photo shows on the shore (behind a rock, on a hilltop, a slope that faces away) got made-up points from shore_close.py, and the training leaves those as they were given: large soft discs, a smooth smear beside sharp measured ground; steep ones were smooth columns. Here
finished splats are copied onto them, a piece at a time (stamp_lib.py): the ground as seen from high above, tile by tile; what is steep as seen from in front of it, for each of eight directions it may face. From right beside the patch, or from the scene's best measured
ground and rock faces. The patch keeps its own broad colours, which came from the photos where they show the place at all, and what the painted ground (its picture for high views, from the photos too) shows there down to a hand's width: bushes, a road's edge. Only finer detail is new. Smooth ground (a dirt road) is only copied where the patch is as bright. Out to --reach metres from the middle: farther out a disc is smaller than a visitor's pixel. Runs on the
joined scene (shore_join.py): there the near ground's sharp splats are beside the patch too, and a patch may grow into the near ground's own smeared edge (3 m at most). --near: up to where the splats themselves tell where the near ground is; nothing is copied
from there: its splats are ten times as dense, and the patches took half a million more than they need. Both versions get the same pieces. Made up, like the points."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np
from scipy.spatial import cKDTree
import visitor
from shore_lib import Land
from stamp_lib import Block, Stamp, looking
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "points", "src", "out")]; ap.add_argument("--also", nargs=2, default=[]); ap.add_argument("--reach", type=float, default=130); ap.add_argument("--near", type=float, default=34); ap.add_argument("--only"); ap.add_argument("--steep", type=int, default=1); ap.add_argument("--bush", type=float, default=.8, help="metres: what stands taller than this on a laid plain stays as it is"); ap.add_argument("--ground", type=int, default=1); ap.add_argument("--pic"); ap.add_argument("--land", help="the painted ground's version (its picture for high views; the one painted last): what is between a hand and a metre wide comes from it"); a = ap.parse_args(); t0 = time.time()
z = np.load(a.points); z = {f: z[f] for f in z.files}; kind = z["still"].astype(int) if "still" in z else np.zeros(len(z["p"]), int)
if (kind == 2).any():          # a plain that one low photo shows (shore_stand.py): its tufts stand where they do, as wide and as tall, but of soft discs, for all the photos show of them are one side and a few pixels. Measured tufts and stones of this very plain take their places (stamp_lib.py, laid), chosen to lie where the photo has them; bushes stay
    p_ = z["p"].astype(np.float64); t_, g_ = np.flatnonzero(kind == 1), p_[kind == 2]; up_ = p_[t_, 2] - g_[cKDTree(g_[:, :2]).query(p_[t_, :2], workers=4)[1], 2]; tall = t_[up_ > a.bush]; low = np.isinf(cKDTree(p_[tall, :2]).query(p_[t_, :2], distance_upper_bound=.7, workers=4)[0]) if len(tall) else np.ones(len(t_), bool); k = np.ones(len(p_), bool); k[t_[low]] = False; z = {f: v[k] for f, v in z.items()}; kind = kind[k]; print(f"a plain laid from single photos: {(kind == 2).sum():,} points of its ground get measured tufts and stones, where the photos show {low.sum():,} points of them; {(~low).sum():,} points of bushes stay")
P, S, N = z["p"].astype(np.float64), z["s"].astype(np.float64), z["n"].astype(np.float64); laid = kind == 2; r = np.hypot(P[:, 0], P[:, 1]); fit = z["firm"] & (z["v"] > 0) & (kind == 0); todo = ((z["v"] == 0) | laid) & (r < a.reach); face = np.arctan2(N[:, 0], N[:, 1]); wall = np.abs(N[:, 2]) < .75; turn = lambda a_, b: np.abs((a_ - b + np.pi) % (2 * np.pi) - np.pi)
cars = f"{os.path.dirname(os.path.abspath(__file__))}/../env2/{a.scene}/parked.json"
if os.path.exists(cars):          # nothing of the ground is copied onto a parked car (shore_people.py): what hides behind someone leaning on it keeps the colour of the door beside it. It got gravel, and a foot of gravel under it (Pirca del Chango Amaro, 28 Dec 2026)
    from shore_lib import Shore
    E_ = Shore(a.scene); at_ = {k: i for i, k in enumerate(E_.names)}; C_ = np.array([np.array([((g[2] + g[4]) / 2 - E_.W / 2) / E_.F * g[6], (g[3] * .3 + g[5] * .7 - E_.H / 2) / E_.F * g[6], g[6]]) @ E_.R[at_[k]] + E_.C[at_[k]] for k, v in json.load(open(cars)).items() for g in v]); left_ = np.ones(len(C_), bool); n_ = 0
    while left_.any():
        i = np.flatnonzero(left_)[0]; g = left_ & (np.hypot(*(C_ - C_[i])[:, :2].T) < max(2.5, .03 * np.hypot(*C_[i, :2]))); left_ &= ~g; m = np.median(C_[g], 0); by = np.hypot(P[:, 0] - m[0], P[:, 1] - m[1]) < 2.8
        if by.sum() > 20: k = by & todo & (P[:, 2] > np.percentile(P[by, 2], 15) + .3); todo &= ~k; n_ += k.sum()
    print(f"{n_:,} points on parked cars: left as they are")
if a.only: e, n, q = map(float, a.only.split(",")); todo &= np.hypot(P[:, 0] - e, P[:, 1] - n) < q
K = Stamp(a.scene, [a.src] + a.also[:1])
def painter(app, name):          # the painted ground's colours at places east and north of the middle
    L = Land(app, name); T = cv2.imread(f"{app}/{name}_above.webp"); h, w = T.shape[:2]; n = L.inner; R_, V_ = np.maximum.accumulate(L.R[n:], 0), L.row[n:]
    def at(e, k):
        b = np.arctan2(e, k) % (2 * np.pi); r_ = np.hypot(e, k); q = b / (2 * np.pi) * L.cols; c = q.astype(int); f = q - c; v = np.zeros(r_.shape)
        for d_, wt in ((0, 1 - f), (1, f)):
            o = (c + d_) % L.cols; s_ = np.argsort(o, axis=None, kind="stable"); u, i_ = np.unique(o.ravel()[s_], return_index=True)
            for x, j in zip(u, np.split(s_, i_[1:])): v.ravel()[j] += wt.ravel()[j] * np.interp(r_.ravel()[j], R_[:, x], V_[:, x])
        return cv2.remap(T, (b / (2 * np.pi) * w - .5).astype(np.float32), (v * h - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return at
APP_ = f"{visitor.WORK}/env2/app"; own_ = f"{visitor.site(a.scene)}_land_"; a.land = a.land or max((f[len(own_):-9] for f in os.listdir(APP_) if f.startswith(own_) and f.endswith("_land.bin")), key=lambda v: os.path.getmtime(f"{APP_}/{own_}{v}_land.bin")); print(f"the painted ground {a.land}"); PAINT = painter(APP_, own_ + a.land)
if a.near:          # the near ground, from its splats: one point per cube, not where a shore point is
    g, n = K.G[0], K.n0[0]; e = g["enu"][:n]; j = np.flatnonzero((g["opacity"][:n] > .5) & (g["big"][:n] < .35) & (np.hypot(e[:, 0], e[:, 1]) < a.near)); c = np.floor(e[j] / .07).astype(np.int64); _, inv, cnt = np.unique((c[:, 0] + 4096 << 40) | (c[:, 1] + 4096 << 20) | (c[:, 2] + 4096), return_inverse=True, return_counts=True); inv = inv.ravel(); q = np.stack([np.bincount(inv, e[j, k]) for k in range(3)], 1) / cnt[:, None]; q = q[cKDTree(P).query(q, distance_upper_bound=.3, workers=4)[0] > .29]; k = len(q)
    P, S, N = np.concatenate([P, q]), np.concatenate([S, np.full(k, .075)]), np.concatenate([N, np.tile([0, 0, 1.], (k, 1))]); todo, fit, laid, wall, face, r = (np.concatenate([v, w]) for v, w in ((todo, np.zeros(k, bool)), (fit, np.zeros(k, bool)), (laid, np.zeros(k, bool)), (wall, np.zeros(k, bool)), (face, np.zeros(k)), (r, np.hypot(q[:, 0], q[:, 1])))); print(f"{k:,} points of the near ground, from its splats")
first = todo.sum(); m2 = [0., 0.]; bare = [0]; FAR = 300.; os.makedirs(a.pic, exist_ok=True) if a.pic else None; print(f"{first:,} points no photo teaches within {a.reach:.0f} m, {(S[todo] ** 2).sum():.0f} m2; {time.time() - t0:.0f} s", flush=True)
size = lambda s_: dict(skin=max(.12, 1.2 * s_), big=max(.2, 3 * s_)); UP = np.array([[1., 0, 0], [0, -1, 0], [0, 0, -1]]); ahead = lambda d: np.array([np.sin(d) * np.cos(.14), np.cos(d) * np.cos(.14), np.sin(.14)])


def best(steep, px, s_, n=3):          # the scene's best measured rock faces, or ground, at this size
    ok = fit & (r < 150) & (wall if steep else np.abs(N[:, 2]) > .85) & (S < 1.5 * s_ + .02); c = 14.; u, inv = np.unique(np.floor(P[ok, :2] / c).astype(int), axis=0, return_inverse=True); inv = inv.ravel(); idx = np.flatnonzero(ok); area = np.bincount(inv, S[ok] ** 2) if len(u) else np.zeros(0); L = []; n = n if steep else 2 * n; O = []
    for k in np.argsort(-area)[:40]:
        j = idx[inv == k]; mid = P[j].mean(0)
        if len(O) == (8 if steep else 14) or len(j) < 1500: continue
        if steep:          # the way most of it faces
            h = np.bincount(((face[j] + np.pi) / (np.pi / 4)).astype(int) % 8, S[j] ** 2, 8); h = h + np.roll(h, 1); d = h.argmax() * np.pi / 4 - np.pi; j = j[turn(face[j], d) < 1.05]
            if len(j) < 1000: continue
            mid = P[j].mean(0); eye = mid + FAR * ahead(d); M = looking(eye, mid); i = np.flatnonzero((np.abs(P[:, :2] - mid[:2]).max(1) < 9) & wall & (turn(face, d) < 1.05)); W, H, bw, bh = int(14 / px), int(min(max(np.ptp(np.percentile(P[j, 2], [1, 99])) + 2, 5), 16) / px), int(8 / px), int(5 / px)
        else: eye = mid + [0, 0, FAR]; M = UP; i = np.flatnonzero(np.abs(P[:, :2] - mid[:2]).max(1) < 9); W = H = int(14 / px); bw = bh = int(7 / px)
        W, H = W // 2 * 2, H // 2 * 2; b = Block(K, P[i], S[i], fit[i], eye, M, FAR / px, W, H, px, box=(mid, 12), plain=not steep, **size(s_))
        if b.empty or b.usual is None or bw >= W or bh >= H: continue
        O.append((b, bw, bh, W, H))
    stony = float(np.median([b.usual for b, *_ in O])) if O else 0
    for b, bw, bh, W, H in O:
        if not steep: b.good &= b.flat > .8
        f = cv2.boxFilter((b.good if steep else b.good & b.rough(stony)).astype(np.float32), -1, (bw, bh), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT); f[H - bh:] = 0; f[:, W - bw:] = 0; y, x = np.unravel_index(f.argmax(), f.shape)
        if f[y, x] < .1: continue          # (a road, a wall: nothing of it to copy)
        L.append((f[y, x] * min(b.usual / .1, 1), b, (y, y + bh // 2 * 2, x, x + bw // 2 * 2)))
    if not L: return []
    L.sort(key=lambda v: -v[0]); L = [v for v in L if v[0] > .5 * L[0][0]][:n]; print(f"  samples of {'rock faces' if steep else 'ground'} at {px * 100:.0f} cm: " + ", ".join(f"{v[0]:.2f}" for v in L), flush=True); o = [b.cut(*w) for _, b, w in L]
    if a.pic and o: h = max(b.H for b in o); cv2.imwrite(f"{a.pic}/samples_{'rock' if steep else 'ground'}_{px * 100:.0f}cm.jpg", np.hstack([cv2.copyMakeBorder(np.where(b.good[..., None], np.clip(b.im, 0, 255), np.clip(b.im, 0, 255) * .45).astype(np.uint8)[..., ::-1], 0, h - b.H, 0, 8, cv2.BORDER_CONSTANT) for b in o]), [1, 90])          # (darkened: what of it isn't fit to be copied)
    return o


MODELS = {}
def one(name, i, now, box, eye, M, F, W, H, px, steep):          # one view: stamped, counted, drawn. i: the points in it, now: those of them it is for
    s_ = float(np.median(S[i][now])); key = (steep, px)
    if key not in MODELS: MODELS[key] = best(steep, px, s_)
    got, note, pics = K.view(P[i], S[i], now, fit[i], eye, M, F, W, H, px, box, under=max(.08, .8 * s_), samples=MODELS[key], room=int(3. / px), ground=not steep, paint=None if steep else PAINT, laid=None if steep else laid[i], **size(s_)); bare[0] += note == "nothing to take"
    if not len(got): return
    m2[steep] += (S[i][got] ** 2 * todo[i][got]).sum(); todo[i[got]] = False; print(f"  {name}: {note}; {time.time() - t0:.0f} s", flush=True)
    if a.pic and pics: cv2.imwrite(f"{a.pic}/{name}.jpg", np.hstack([np.clip(q, 0, 255).astype(np.uint8)[..., ::-1] for q in pics]), [1, 90])


LEVELS = ((0, 50, .03), (50, 80, .042), (80, a.reach, .06))
if a.ground:
    for r0, r1, px in LEVELS:
        side = 760 * px; rim = 130 * px; W = int((side + 2 * rim) / px) // 4 * 4; m = todo & (r >= r0) & (r < r1) & (np.abs(N[:, 2]) > .5)
        u, n_ = np.unique(np.floor(P[m, :2] / side).astype(int), axis=0, return_counts=True)
        for c in u[np.argsort(-n_)]:
            mid = (c + .5) * side; i = np.flatnonzero(np.abs(P[:, :2] - mid).max(1) < side / 2 + rim); now = todo[i] & (np.abs(P[i, :2] - mid).max(1) < side / 2) & (r[i] >= r0) & (r[i] < r1)
            if now.sum() >= 12: mid = np.array([*mid, np.median(P[i][now, 2])]); one(f"ground_{mid[0]:.0f}_{mid[1]:.0f}", i, now, (mid, side / 2 + rim + 1, True), mid + [0, 0, FAR], UP, FAR / px, W, W, px, False)
if a.steep:
    for r0, r1, px in LEVELS:
        side = 700 * px; rim = 110 * px
        for turn_ in range(2):          # (twice: one face may stand before another)
            for d in np.arange(8) * np.pi / 4:
                m = todo & (r >= r0) & (r < r1) & (turn(face, d) <= np.pi / 8 + 1e-6) & (np.abs(N[:, 2]) < .97); u, n_ = np.unique(np.floor(P[m, :2] / side).astype(int), axis=0, return_counts=True)
                for c in u[n_ >= 12]:
                    own = m & (np.floor(P[:, :2] / side).astype(int) == c).all(1) & todo
                    if own.sum() < 12: continue
                    mid = (P[own].min(0) + P[own].max(0)) / 2; half = np.ptp(P[own], axis=0).max() / 2 + rim; i = np.flatnonzero((np.abs(P - mid).max(1) < half) & (own | (turn(face, d) < 1.05) & wall)); eye = mid + FAR * ahead(d); M = looking(eye, mid); q = (P[own] - mid) @ M.T; W, H = (int((np.abs(q[:, k]).max() + rim) * 2 / px) // 4 * 4 for k in (0, 1)); one(f"steep_{np.degrees(d):.0f}_{mid[0]:.0f}_{mid[1]:.0f}{'b' * turn_}", i, own[i], (mid, half + 2), eye, M, FAR / px, min(W, 1200), min(H, 1200), px, True)
print(f"{first - todo.sum():,} of {first:,} points covered ({m2[0]:.0f} m2 of ground, {m2[1]:.0f} m2 of steep rock); {bare[0]} places had nothing to take; {time.time() - t0:.0f} s"); K.save([a.out] + a.also[1:])

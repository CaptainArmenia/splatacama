"""shore_wet.py <scene> --land v6 [--points w.npz] [--pic out.jpg]   (after shore_mask.py)   is the "water" water?
shore_mask.py takes for water what lies below the sea's horizon and whose depth agrees with no other photo. That's true of the sea, but also of dark rock at its edge that few photos show, of rocks in the surf, of a hazy hill at 300 m, of sand right before the
camera: at Pircas de Amaro the whole rocky side of the cove and the beach across it were water in the photos from above. Such rock was never measured, and lines of sight "to the water" cut dents into what was.
Each piece of it is compared with certain sea and certain land in the same photo, by colour and roughness (its fifteen nearest of both, as many of each). Certain sea: the painted ground is sea there, and for 10 m all round (3 m in a photo that shows little of such: the dark churned water by the shore, compared with the blue open sea of other photos, looked like wet rock); those of it that look like land (rocks in the
surf) are left out and it's asked again. Certain land: where photos agree on a surface. A third of both comes from the other photos: where a photo's open sea had no surf in it, the surf at the rocks looked like the birds' white on the land. White low by the water stays water.
What looks like land becomes land; the outlines follow the photo. And the other way round: "land" beside water that looks like the sea, where no two photos agree on a surface, becomes water (surf at the inner end of an inlet).
--points: measured points, for a second time after shore_known.py: what a photo from low down sees within 8 m of measured rock, with the sea only far behind, isn't certain sea (the painted
ground has only sea where half of a rock was never measured), and only there anything changes: from above, the dark shallow water of a cove, all of it near rocks, turned into land.
LOOK at the picture: red became land, blue stayed water, yellow became water."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numba as nb, numpy as np, visitor, near_middle
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial import cKDTree
from shore_lib import Land, Shore
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--land", required=True, help="the ground as it was first painted"); ap.add_argument("--sure", type=float, default=.6, help="so much of what is most like it has to be land"); ap.add_argument("--points"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--pic"); ap.add_argument("--show", help="photos for the picture, by their numbers"); a = ap.parse_args(); Q = 4; t0 = time.time()
E = Shore(a.scene); A_, nm = f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.land}"; L = Land(A_, nm); ground = near_middle.painted(A_, nm); wide = [i for i in E.have if os.path.exists(f"{E.D}/shore_mask/{E.names[i]}.png")]
B, cz = 460., 2.; n = int(2 * B / cz); m = (L.R < B - 3) & ~L.wet; th = np.broadcast_to(np.arange(L.cols) / L.cols * 2 * np.pi, L.R.shape); dry = np.zeros((n, n), np.uint8); dry[((L.R * np.cos(th))[m] / cz + B / cz).astype(int), ((L.R * np.sin(th))[m] / cz + B / cz).astype(int)] = 1; away = cv2.distanceTransform(1 - cv2.morphologyEx(dry, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), cv2.DIST_L2, 5) * cz          # (metres from the nearest dry painted ground)

ROCK, ZONE = None, {}
if a.points:          # one point per 1.5 m of the rock that stands over the swell
    z_ = np.load(a.points); q_ = z_["p"][z_["firm"] & (z_["v"] >= 2)].astype(np.float64); q_ = q_[E.over(q_) > 1.2]; ROCK = q_[np.unique(np.floor(q_ / 1.5).astype(int), axis=0, return_index=True)[1]]


@nb.njit(cache=True, nogil=True)
def last(q, s, F, W, H):          # the farthest of the points whose square (s metres to each side) covers a pixel
    d = np.zeros((H, W), np.float32)
    for i in range(len(q)):
        u = q[i, 0] / q[i, 2] * F + W / 2; v = q[i, 1] / q[i, 2] * F + H / 2; r = min(s / q[i, 2] * F, 120)
        for y in range(max(int(v - r), 0), min(int(v + r) + 1, H)):
            for x in range(max(int(u - r), 0), min(int(u + r) + 1, W)): d[y, x] = max(d[y, x], q[i, 2])
    return d


def close_by(i, w, h):          # what this photo sees within 8 m of it where the line of sight, at the farthest such rock, still passes so high over the swell that it meets the sea 15 m farther on or not at all: it's rock, or the sea far behind it
    q = (ROCK - E.C[i]) @ E.R[i].T; f = E.F * w / E.W; d = last(q[q[:, 2] > 8], 8., f, w, h); u, v = np.meshgrid((np.arange(w) + .5 - w / 2) / f, (np.arange(h) + .5 - h / 2) / f); ray = np.stack([u, v, np.ones_like(u)], -1) @ E.R[i]; p = ray * d[..., None] + E.C[i]; return (d > 0) & (E.over(p.reshape(-1, 3)).reshape(h, w) > np.maximum(.8, -15 * ray[..., 2] / np.hypot(ray[..., 0], ray[..., 1])))


def look(i):          # every fourth pixel: what it's like; what the mask says; whether it's certainly sea
    m = E.mask(i); im = E.photo(i); c = m[Q // 2::Q, Q // 2::Q]; w = c[::2, ::2]; X, Y = E.X[Q // 2::2 * Q, Q // 2::2 * Q], E.Y[Q // 2::2 * Q, Q // 2::2 * Q]; ok = w == 2; ray = (np.stack([X, Y, np.ones_like(X)], -1) @ E.R[i])[ok]; t = np.full(len(ray), 6.); sea = np.full(len(ray), 999.); high = np.zeros(len(ray), bool); left = np.arange(len(ray))
    while len(left) and t[left].min() < 3000:          # what each line of sight meets first of the painted ground
        p = E.C[i] + ray[left] * t[left, None]; z = ground(p[:, 0], p[:, 1]); hit = p[:, 2] < z; q = p[hit]; in_ = np.abs(q[:, :2]).max(1) < B - 3 if len(q) else np.zeros(0, bool); far = np.full(len(q), 999.); far[in_] = away[((q[in_, 1] + B) / cz).astype(int), ((q[in_, 0] + B) / cz).astype(int)]; h = (z - E.sea - p[:, :2] @ E.lean)[hit]; sea[left[hit]] = np.where(h < .6, far, 0); high[left[hit]] = h > 2; t[left] = t[left] * 1.027; left = left[~hit]
    full = lambda v: (lambda s_: cv2.resize(s_, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_NEAREST) > 0)(np.where(ok, np.pad(v, (0, 1))[np.where(ok, np.cumsum(ok).reshape(ok.shape) - 1, len(v))], 0).astype(np.uint8)); off = 10 if (sea > 10).sum() > 700 else 3; s_, hi = full(sea > off), full(high); zone = close_by(i, c.shape[1], c.shape[0]) if ROCK is not None and len(ROCK) else None; s_ = s_ if zone is None else s_ & ~zone; ZONE[i] = zone; lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32); b = cv2.GaussianBlur(lab, (0, 0), 3); r = cv2.GaussianBlur(np.abs(lab[..., 0] - b[..., 0]), (0, 0), 5); return i, c, s_ & (c == 2), hi, np.concatenate([b * [.6, 2, 2], r[..., None] * 1.5], -1)[Q // 2::Q, Q // 2::Q].astype(np.float32)


NONE = []
some = lambda v, k, seed=0: v[np.random.default_rng(seed).permutation(len(v))[:k]]
with ThreadPoolExecutor(6) as ex: looks = {i: v for i, *v in ex.map(look, wide)}
Z = E.depths(E.have); AG = {i: E.count(i, Z, E.have)[0][Q // 2::Q, Q // 2::Q] >= 1 for i in wide}; SEA, SOIL = (np.concatenate([some(F[k(c, s)], 400, i) for i, (c, s, _, F) in looks.items()]) for k in (lambda c, s: s, lambda c, s: c == 0))


def one(i):
    c, sea, hi, F = looks[i]; ok = c == 2; m = E.mask(i)
    if ok.sum() < 20: return i, 0., m, m
    mix = lambda v, rest: some(np.concatenate([some(v, 3000), some(rest, 1500, 1)]) if len(v) > 800 else some(rest, 4500), 4500, 2); A, D = mix(F[sea], SEA), mix(F[c == 0], SOIL); k = min(len(A), len(D)); A, D = A[:k], D[:k]
    if k < 300: NONE.append(k); return i, 0., m, m          # (nothing certain to compare with: at Majada Tía Elsa the sea begins 460 m out, past where it's looked for, and all of it had become land)
    like = cKDTree(np.concatenate([A, D])).query(A, k=16)[1][:, 1:]; odd = (like >= k).mean(1) > .5
    if odd.mean() < .3: A = A[~odd]; D = D[:len(A)]
    p = np.zeros(c.shape, np.float32); tree = cKDTree(np.concatenate([A, D])); p[ok] = (tree.query(F[ok], k=15)[1] >= len(A)).mean(1); p = np.where(ok, cv2.blur(p, (5, 5)) / np.maximum(cv2.blur(ok.astype(np.float32), (5, 5)), 1e-3), 0); white = (F[..., 0] / .6 > 160) & (F[..., 2] / 2 < 128 + 7) & ~hi; soil = ((p > a.sure) & ~white & (True if ZONE[i] is None else ZONE[i])).astype(np.uint8); _, lab, st, _ = cv2.connectedComponentsWithStats(soil, connectivity=8); big = st[:, 4] >= 12; big[0] = False; soil = big[lab]
    im = E.photo(i); G = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255, (0, 0), 1); f = cv2.resize((soil | (c == 0)).astype(np.float32), (E.W, E.H), interpolation=cv2.INTER_LINEAR); r = 13; bx = lambda v: cv2.boxFilter(v, -1, (r, r)); mg, mf = bx(G), bx(f); al = (bx(G * f) - mg * mf) / (bx(G * G) - mg * mg + 4e-4); f = bx(al) * G + bx(mf - al * mg); near = cv2.dilate(cv2.resize(soil.astype(np.uint8), (E.W, E.H), interpolation=cv2.INTER_NEAREST), np.ones((9, 9), np.uint8)) > 0; new = m.copy(); new[(m == 2) & near & (f > .5)] = 0
    # land that is sea
    dry = c == 0; pd = np.zeros(c.shape, np.float32); pd[dry] = (tree.query(F[dry], k=15)[1] >= len(A)).mean(1); pd = np.where(dry, cv2.blur(pd, (5, 5)) / np.maximum(cv2.blur(dry.astype(np.float32), (5, 5)), 1e-3), 1); maybe = pd < .2
    if maybe.any():
        maybe &= cv2.blur(AG[i].astype(np.float32), (7, 7)) < .3; _, lab, st, _ = cv2.connectedComponentsWithStats(maybe.astype(np.uint8), connectivity=8); touch = np.zeros(len(st), bool); touch[np.unique(lab[cv2.dilate((c == 2).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0])] = True; good = (st[:, 4] >= 60) & touch; good[0] = False; new[(cv2.resize(good[lab].astype(np.uint8), (E.W, E.H), interpolation=cv2.INTER_NEAREST) > 0) & (m == 0)] = 2
    _, lab, st, _ = cv2.connectedComponentsWithStats((new == 2).astype(np.uint8), connectivity=8); new[(st[:, 4] < 60)[lab] & (new == 2)] = 0; a.dry or cv2.imwrite(f"{E.D}/shore_mask/{E.names[i]}.png", new); return i, ((m == 2) & (new == 0)).mean() / max((m == 2).mean(), 1e-9), m, new


with ThreadPoolExecutor(5) as ex: R = list(ex.map(one, wide))
T = sorted(R, key=lambda v: -((v[2] == 2) & (v[3] == 0)).mean()); print(f"{len(wide)} photos of the sea; {sum(((m == 2) & (new == 0)).sum() for *_, m, new in R) / max(sum((m == 2).sum() for *_, m, _ in R), 1):.1%} of their water was land by its looks, {sum(((m == 0) & (new == 2)).sum() for *_, m, new in R) / max(sum((m == 2).sum() for *_, m, _ in R), 1):.1%} as much land was sea; the most: " + ", ".join(f"{E.names[i][4:8]} {((m == 2) & (new == 0)).mean():.1%} of the picture" for i, _, m, new in T[:8]) + (f"; {len(NONE)} photos left as they were, with no certain sea to compare with" if NONE else "") + f"; {time.time() - t0:.0f} s")
if a.pic:
    O = []; T = [v for v in T if any(q in E.names[v[0]] for q in a.show.split(","))] if a.show else T[:8]
    for i, _, m, new in T: im = E.photo(i); o = im.copy(); o[new == 2] = o[new == 2] * .6 + np.array([200, 120, 0]) * .4; r = (m == 2) & (new == 0); o[r] = o[r] * .55 + np.array([0, 0, 255]) * .45; r = (m == 0) & (new == 2); o[r] = o[r] * .55 + np.array([0, 230, 255]) * .45; cv2.putText(im, E.names[i][4:8], (20, 60), 0, 2, (255, 255, 255), 4); O.append(cv2.resize(np.hstack([im, o]), None, fx=.36, fy=.36, interpolation=cv2.INTER_AREA))
    O += [np.zeros_like(O[0])] * (len(O) % 2); cv2.imwrite(a.pic, np.vstack([np.hstack(O[k:k + 2]) for k in range(0, len(O), 2)]), [1, 86])

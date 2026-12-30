"""hanging.py <scene> <file.splat> <land version> [out.jpg] [--take <new.splat>] [--least .04] [--from 18]     things that hang in the air, as a visitor sees them: a palm's crown over the sea, scraps of a white wall over a roof
Seen from nine places where a visitor can stand (the middle, eight on the circle the camera keeps to), at eye height and from higher up, all round: a piece of splats with nothing under it but what is much farther off (or the sky) isn't held up by anything.
Two causes at Las Pircas (29 Dec 2026): the mask had taken a grey shed for the sea, so only the palm behind it was taught; a white house was land in two photos and sky in two others, and the training faded it but for three puffs. And leftovers of the
near ground over the roofs behind it, which sky_scraps.py can't know: what the photos show there isn't sky, but the next roof.
Listed: the size in square degrees (a thing 5 m wide and 2 m high, 150 m off, is 1.5), where it is, from how many of the places it hangs, and what the photos say there:
  SCRAP  three photos or more look through it at what lies farther off, none or few measured anything there, and drawn from the places of those photos the scene is more like them without it: a leftover. --take <new.splat> writes the file without them
  THIN   the photos look through it, but they show it: a rail, a twig, too thin to be measured. It stays
  REAL   the photos measured it: what holds it up is missing. LOOK (near/far/seen.py <scene> " e,n,u"); one photo is enough to make it (near/far/village_02.sh). Many are no fault: a roof's edge, a branch
  ?      the photos say too little
Processor only: half a minute and 4 GB for eight million splats."""
import argparse, os, sys, time; os.environ.setdefault("NUMBA_NUM_THREADS", "6"); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools")); import cv2, numba, numpy as np, visitor, near_middle
from concurrent import futures
from scipy.spatial import cKDTree
from shore_lib import Shore
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("splat"); ap.add_argument("land"); ap.add_argument("out", nargs="?"); ap.add_argument("--least", type=float, default=.04, help="square degrees"); ap.add_argument("--from", dest="near", type=float, default=18, help="metres from the visitor"); ap.add_argument("--most", type=int, default=24, help="how many are listed"); ap.add_argument("--take", help="the file without the scraps"); a = ap.parse_args(); t0 = time.time()
A = f"{visitor.WORK}/env2/app"; g = visitor.load(a.scene, a.splat); P, C6, O, K = (np.ascontiguousarray(g[k].astype(np.float64)) for k in ("enu", "cov6", "opacity", "rgb")); K = K / 255 if K.max() > 3 else K; ground = near_middle.painted(A, f"{visitor.site(a.scene)}_land_{a.land}"); L = visitor.limits(a.scene); keep = np.ones(len(P), bool)
W, H, FOV = 1200, 640, 50.; DEG = FOV / H          # four pictures look all round: each 1200 pixels, 94 degrees wide
RS = np.concatenate([np.arange(2, 60, .4), 60 * 1.007 ** np.arange(0, 480)]); RS = RS[RS < 1600]          # where the sheet of land is asked for its height
vdraw = visitor.draw


@numba.njit(parallel=True, cache=True)
def views(P, C6, O, K, keep, Rs, ts, fl, cx, cy, W, H, Ts, Ds):
    for j in numba.prange(len(Rs)):
        q = vdraw(P, C6, O, K, keep, Rs[j], ts[j], fl, cx, cy, W, H, .3, .01); Ts[j] = q[1]; Ds[j] = q[2]


@numba.njit(parallel=True, cache=True)
def pair(P, C6, O, K, keeps, R, t, fl, cx, cy, W, H, Cs, Ts):          # one view with two choices of splats
    for j in numba.prange(2):
        q = vdraw(P, C6, O, K, keeps[j], R, t, fl, cx, cy, W, H, .3, .01); Cs[j] = q[0]; Ts[j] = q[1]


@numba.njit(cache=True, nogil=True)
def parts(D):          # pieces of the picture whose neighbours lie at nearly the same distance
    H, W = D.shape; lab = np.zeros((H, W), np.int32); n = 0; st = np.empty((H * W, 2), np.int32)
    for y in range(H):
        for x in range(W):
            if D[y, x] <= 0 or lab[y, x]: continue
            n += 1; lab[y, x] = n; st[0, 0], st[0, 1] = y, x; k = 1
            while k:
                k -= 1; i, j = st[k]
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        r, c = i + di, j + dj
                        if 0 <= r < H and 0 <= c < W and D[r, c] > 0 and not lab[r, c] and abs(D[r, c] - D[i, j]) < .05 * D[i, j] + .3: lab[r, c] = n; st[k, 0], st[k, 1] = r, c; k += 1
    return lab


def stand(x, y):          # what a visitor would stand on: the splats' upper side, or the painted ground
    k = (np.abs(P[:, 0] - x) < .8) & (np.abs(P[:, 1] - y) < .8) & (O > .5); q = ground(np.array([x]), np.array([y]))[0]; return max(q, np.percentile(P[k, 2], 70)) if k.sum() > 20 else q


def camera(job): (ex, ey, ez), b = job; return visitor.camera((ex, ey, ez), (ex + np.sin(b), ey + np.cos(b), ez - .12), W, H, FOV)


def one(q):          # the things that hang in one view
    ((ex, ey, ez), b0), T, dep = q; R, t, fl, cx, cy = camera(q[0]); D = np.where(T < .5, dep / np.maximum(1 - T, 1e-3), np.inf)
    # the painted ground's distance at each pixel: along each bearing the first ring that reaches as high as the line of sight
    u, v = np.meshgrid((np.arange(W) + .5 - cx) / fl, (np.arange(H) + .5 - cy) / fl); ray = np.stack([u, v, np.ones_like(u)], -1) @ R; flat = np.hypot(ray[..., 0], ray[..., 1]); el = ray[..., 2] / flat; be = np.arctan2(ray[..., 0], ray[..., 1]); ref = np.arctan2(np.sin(be - b0), np.cos(be - b0)); cb = np.linspace(ref.min() - .01, ref.max() + .01, 420)
    X, Y = ex + np.sin(b0 + cb)[:, None] * RS, ey + np.cos(b0 + cb)[:, None] * RS; up = np.maximum.accumulate((ground(X.ravel(), Y.ravel()).reshape(X.shape) - ez) / RS, 1); ci = np.clip(np.round((ref - cb[0]) / (cb[1] - cb[0])).astype(int), 0, 419); G = np.full((H, W), np.inf)
    for c in range(420):
        m = ci == c
        if m.any(): j = np.searchsorted(up[c], el[m]); G[m] = np.where(j < len(RS), RS[np.minimum(j, len(RS) - 1)], np.inf)
    G = G / flat; S = D < G * 1.01; V = np.where(S, D, G); lab = parts(np.where(S, D, 0.).astype(np.float32)); n = lab.max(); out = []          # (metres on the ground -> metres ahead, as the splats' depth)
    if n == 0: return out
    area = np.bincount(lab.ravel(), minlength=n + 1); edge = (lab[:-1] > 0) & (lab[1:] != lab[:-1]); free = edge & (V[1:] > V[:-1] * 1.12 + 1.); e_, f_ = (np.bincount(lab[:-1][q], minlength=n + 1) for q in (edge, free))
    for l in np.flatnonzero((area * DEG ** 2 >= a.least) & (e_ > 0)):
        if l == 0 or f_[l] < .97 * e_[l]: continue
        ys, xs = np.nonzero(lab == l)
        if xs.min() < 3 or ys.min() < 3 or xs.max() > W - 4 or ys.max() > H - 4 or np.median(D[ys, xs]) < a.near: continue
        p = np.array([ex, ey, ez]) + (np.stack([(xs + .5 - cx) / fl, (ys + .5 - cy) / fl, np.ones(len(xs))], 1) @ R) * D[ys, xs][:, None]; out.append(dict(size=area[l] * DEG ** 2, mid=np.median(p, 0), lo=p.min(0), hi=p.max(0), job=q[0], box=(xs.min(), ys.min(), xs.max(), ys.max()), pts=p[:: max(1, len(p) // 400)]))
    return out


def ask(Q):          # what the photos say of each thing (Q: points on it): how many look through it, how many measured it, in how many something stands before it; and which look through
    n = np.zeros((len(Q), 3), int); by = [[] for _ in Q]

    def photo(i):
        r = []; f = f"{E.D}/stereo_full/{E.names[i]}.npz"; X = [(q - E.C[i]) @ E.R[i].T for q in Q]; uv = [np.stack([x[:, 0] / np.maximum(x[:, 2], .1) * E.F + E.W / 2, x[:, 1] / np.maximum(x[:, 2], .1) * E.F + E.H / 2], 1) for x in X]; I = [np.flatnonzero((x[:, 2] > 3) & (w > 4).all(1) & (w[:, 0] < E.W - 4) & (w[:, 1] < E.H - 4)) for x, w in zip(X, uv)]
        if not os.path.exists(f) or not any(len(k) > .6 * len(q) for k, q in zip(I, Q)): return r
        z = np.load(f); d = np.where(z["cost"] > 100, 0, z["depth"]); m = E.mask(i)
        for j, (k, q) in enumerate(zip(I, Q)):
            if len(k) < .6 * len(q): continue
            u, v = uv[j][k].astype(int).T; o = X[j][k, 2]; e, s = d[v, u], m[v, u]; thr = (s != 0) | (e > 1.1 * o + .5); hit = (s == 0) & (e > 0) & (np.abs(e - o) < .05 * o + .3); bef = (s == 0) & (e > 0) & (e < .93 * o - .3)
            r.append((i, float(np.median(o)), j, 0 if thr.mean() > .6 else 1 if hit.mean() > .35 else 2 if bef.mean() > .5 else -1))
        return r

    with futures.ThreadPoolExecutor(6) as ex:
        for r in ex.map(photo, range(len(E.names))):
            for i, o, j, k in r:
                if k >= 0: n[j, k] += 1
                if k == 0: by[j].append((o, i))
    return n, by


def own(m):          # the splats a thing consists of
    q = np.concatenate([x["pts"] for x in m]); r = .12 + .004 * np.hypot(*q[:, :2].T).mean(); k = np.flatnonzero((P >= q.min(0) - r).all(1) & (P <= q.max(0) + r).all(1)); return k[cKDTree(q).query(P[k], distance_upper_bound=r)[0] < r] if len(k) else k


def without(k, by, most=8):          # drawn from the places of the nearest photos that look through it, with it and without: is the scene more like the photo without it? (in what share of them, by how many grey levels, how many)
    e = []; keeps = np.ones((2, len(P)), bool); keeps[1, k] = False
    for o, i in sorted(by)[:most]:
        x = (P[k] - E.C[i]) @ E.R[i].T; u, v = x[:, 0] / x[:, 2] * E.F + E.W / 2, x[:, 1] / x[:, 2] * E.F + E.H / 2; x0, y0 = max(int(u.min()) - 14, 0), max(int(v.min()) - 14, 0); x1, y1 = min(int(u.max()) + 15, E.W, x0 + 500), min(int(v.max()) + 15, E.H, y0 + 300)
        if x1 - x0 < 8 or y1 - y0 < 8: continue
        R = np.ascontiguousarray(E.R[i].astype(np.float64)); t = np.ascontiguousarray(-R @ E.C[i].astype(np.float64)); im = E.photo(i)[y0:y1, x0:x1, ::-1].astype(np.float32) / 255; Cs, Ts = np.zeros((2, y1 - y0, x1 - x0, 3), np.float32), np.zeros((2, y1 - y0, x1 - x0), np.float32); pair(P, C6, O, K, keeps, R, t, float(E.F), E.W / 2 - x0, E.H / 2 - y0, x1 - x0, y1 - y0, Cs, Ts)
        d = np.abs(Cs[0] - Cs[1]).sum(2) + np.abs(Ts[0] - Ts[1]); q = d > .12; same = d <= .01; far = same & (Ts[1] > .5)          # (where the scene draws nothing: the sky's or the far ground's colour from the photo beside it)
        if q.sum() < 6: continue
        back = np.median(im[far], 0) if far.sum() > 20 else np.median(im[same], 0) if same.sum() > 20 else None
        if back is None: continue
        A_, B_ = (c + T[..., None] * back for c, T in zip(Cs, Ts)); n = same & (Ts[1] < .3); off = np.median((im - B_)[n], 0) if n.sum() > 60 else 0.; f = lambda z: np.abs(cv2.GaussianBlur(z, (0, 0), .8) + off - cv2.GaussianBlur(im, (0, 0), .8))[q].mean() * 255; e.append(f(A_) - f(B_))
    return (float(np.mean(np.array(e) > 0)), float(np.median(e)), len(e)) if e else (0., 0., 0)


J = []
for x, y in [(0., 0.)] + [(L["around"] * .9 * np.sin(b), L["around"] * .9 * np.cos(b)) for b in np.arange(8) * np.pi / 4]:
    z = stand(x, y); J += [((x, y, z + up), b) for up in (1.65, max(3., min(9., .55 * L["away"]))) for b in np.arange(4) * np.pi / 2]
parts(np.zeros((4, 4), np.float32)); F = []
with futures.ThreadPoolExecutor(6) as ex:
    todo = []
    for b in range(0, len(J), 6):
        c = [camera(j) for j in J[b:b + 6]]; T, D = np.zeros((len(c), H, W), np.float32), np.zeros((len(c), H, W), np.float32); views(P, C6, O, K, keep, np.stack([q[0] for q in c]), np.stack([q[1] for q in c]), *c[0][2:], W, H, T, D); todo += [ex.submit(one, (j, T[k], D[k])) for k, j in enumerate(J[b:b + 6])]
    for q in todo: F += q.result()
F.sort(key=lambda q: -q["size"]); M = []          # the same thing seen from several places
for q in F:
    for m in M:
        if np.linalg.norm((q["mid"] - m[0]["mid"])[:2]) < 2.5 + .03 * np.hypot(*q["mid"][:2]) and abs(q["mid"][2] - m[0]["mid"][2]) < 4: m.append(q); break
    else: M.append([q])
have = [own(m) for m in M]; M, have = [m for m, k in zip(M, have) if len(k)], [k for k in have if len(k)]          # (no splats there: a picture's pixels between something near and something far)
E = Shore(a.scene); N, by = ask([m[0]["pts"] for m in M]) if M else (np.zeros((0, 3), int), []); R_ = []
for w, b, k in zip(N, by, have):
    s = "SCRAP" if w[0] >= 3 and w[1] <= .2 * w[0] else "REAL" if w[1] >= 2 and w[1] > .5 * w[0] else "?"; r = (0., 0., 0)
    if s == "SCRAP": r = without(k, b); s = "SCRAP" if r[0] >= .6 and r[1] > 1 else "THIN" if r[2] else "?"
    R_.append((s, r))
say = [s for s, _ in R_]; many = lambda s: say.count(s)
print(f"{a.scene}: {len(M)} things hang in the air, seen from {len(J) // 4} places: {many('SCRAP')} scraps, {many('REAL')} real ones without a foot, {many('THIN')} thin ones that the photos show, {many('?')} the photos say too little of; {time.time() - t0:.0f} s")
for m, w, (s, r), k in list(zip(M, N, R_, have))[:a.most]: q = m[0]; print(f"  {s:5s} {q['size']:5.2f} square degrees, {np.hypot(*q['mid'][:2]):4.0f} m off, at {q['mid'][0]:.1f},{q['mid'][1]:.1f},{q['mid'][2]:.1f}, {np.linalg.norm((q['hi'] - q['lo'])[:2]):.1f} m wide, {q['hi'][2] - q['lo'][2]:.1f} high, from {len({x['job'][0] for x in m})} places; photos: {w[0]} look through, {w[1]} measured it, {w[2]} have something before it; {len(k)} splats" + (f"; without it {r[1]:+.0f} grey levels nearer to the photos, in {r[0]:.0%} of {r[2]}" if r[2] else ""))
if a.out and M:
    T = []
    for m, s in list(zip(M, say))[:a.most]:
        q = m[0]; Rc, t, fl, cx, cy = camera(q["job"]); x0, y0 = (q["box"][0] + q["box"][2]) // 2 - 80, (q["box"][1] + q["box"][3]) // 2 - 60; c, tr, *_ = vdraw(P, C6, O, K, keep, Rc, t, fl, cx - x0, cy - y0, 160, 120, .3, .01); c = (c + tr[..., None] * np.array([.78, .82, .88])).clip(0, 1); c = cv2.resize((c[..., ::-1] * 255).astype(np.uint8), None, fx=2.6, fy=2.6, interpolation=cv2.INTER_CUBIC); b = [int(v * 2.6) for v in (q["box"][0] - x0, q["box"][1] - y0, q["box"][2] - x0, q["box"][3] - y0)]
        cv2.rectangle(c, (b[0] - 5, b[1] - 5), (b[2] + 5, b[3] + 5), (0, 0, 255), 1); cv2.putText(c, f"{s} {q['mid'][0]:.0f},{q['mid'][1]:.0f},{q['mid'][2]:.0f}  {np.hypot(*q['mid'][:2]):.0f} m", (6, 20), 0, .55, (0, 0, 255), 2); T.append(c)
    while len(T) % 4: T.append(np.zeros_like(T[0]))
    cv2.imwrite(a.out, np.vstack([np.hstack(T[i:i + 4]) for i in range(0, len(T), 4)]), [1, 90]); print("->", a.out)
if a.take:
    out = np.zeros(len(P), bool)
    for k, s in zip(have, say): out[k] |= s == "SCRAP"
    b = np.array(g["b"])[~out]; b.tofile(a.take + ".new"); os.replace(a.take + ".new", a.take); print(f"  {out.sum():,} splats of {many('SCRAP')} scraps out -> {len(b):,}: {a.take}")

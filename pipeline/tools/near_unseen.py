"""near_unseen.py <scene> <points.npz> <out points.npz> --into in.splat out.splat [--also in_light.splat out_light.splat] --radius 28 [--not "e,n,r;..."] [--pic f.jpg]
               <scene> <points.npz> --look [--radius 28] [--list photos.txt]          before the training: gaps in the measured ground, and which photos show them
Strips inside the newly trained ground where nothing was measured: the foot of a rock edge, the far side of a wall. **First ask whether photos show them** (--look, which near_ground.py does by itself in `fill`): along the whole western
foot of Ña María's rocks, two to three metres wide, nothing was measured, and I took it for unseen; six photos taken from 8 m away showed it, only too far apart for the matching. Such places go to near_mono.py.
What is left no photo shows, or only from afar. near_fill.py leaves it open on purpose: ground nobody photographed, drawn in smooth colours, was a smear. Now finished ground can be stamped onto it, so: this lays a surface from rim to rim (at most --wide metres from it; the heights of what is solid round the gap,
stretched like a skin; that is also where the photos' lowest lines of sight pass, so nothing stands in them), with small plain discs on it in the rim's colours, and adds them to the points as made up ("v" 0). Then

    shore_stamp.py <scene> <out points> <out.splat> <stamped.splat> --also <out_light.splat> <its stamped> --near 0 --reach <radius>

copies finished ground and rock from right beside it onto them. near_ground.py does both in `join`, unless "near": {"unseen": null}. INVENTED ground: say so. Pits, wells and ravines are no such gaps: --not (near.hollows).
Only what is really unseen is closed: places through which photos see farther ground however low the surface goes (a pit), those that many photos look at without a depth (a cloth, a black hollow: near_better.py's business) and water on the painted ground (--land) stay open."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor, near_middle as nm
from scipy import ndimage as ni
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from near_mend import discs
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "points")]; ap.add_argument("out", nargs="?"); ap.add_argument("--into", nargs=2); ap.add_argument("--look", action="store_true"); ap.add_argument("--list", help="--look: the photos for near_mono.py, comma-separated"); ap.add_argument("--close", type=float, default=16, help="metres: photos from farther away tell too little"); ap.add_argument("--also", nargs=2); ap.add_argument("--also-points", nargs=2, help="the phone's points, in and out"); ap.add_argument("--radius", type=float, default=28); ap.add_argument("--mid", default="0,0"); ap.add_argument("--not", dest="no", default=""); ap.add_argument("--least", type=float, default=.25, help="m2: smaller gaps are cracks between stones"); ap.add_argument("--wide", type=float, default=2.2, help="metres from the rim; what lies deeper inside a gap stays open"); ap.add_argument("--seen", type=int, default=3, help="so many photos that look past the surface push it down"); ap.add_argument("--deep", type=float, default=2.4, help="metres it may go down for them"); ap.add_argument("--land", help="the painted ground's version: what is water there stays open"); ap.add_argument("--px", type=float, default=.04); ap.add_argument("--step", type=float, default=.045); ap.add_argument("--pic"); a = ap.parse_args(); t0 = time.time()
mid = np.array([float(v) for v in a.mid.split(",")]); px = a.px; M = int((2 * a.radius + 4) / px) // 2 * 2; g = None
if a.look:          # nothing trained yet: the points themselves as small discs
    import tempfile
    q = np.load(a.points); like = dict(cfg=json.load(open(f"{visitor.WORK}/scenes.json"))[a.scene]); tmp = tempfile.NamedTemporaryFile(suffix=".splat"); tmp.write(discs(like, q["p"].astype(float), q["n"].astype(float), .75 * q["s"].astype(float), q["k"].astype(float) * (255 if q["k"].max() <= 1.01 else 1))); tmp.flush(); g = visitor.load(a.scene, tmp.name)
g = g if g is not None else visitor.load(a.scene, a.into[0]); im, solid, top = nm.above(g, mid, M * px, M, heights=True); u = (np.arange(M) + .5 - M / 2) * px; X, Y = np.meshgrid(u, -u); r = np.hypot(X, Y); k3 = np.ones((3, 3), np.uint8)
full = cv2.morphologyEx((solid > .6).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0; gap = ~full & (r < a.radius - .3); gap = ni.binary_opening(gap, np.ones((5, 5)))
for q in filter(None, a.no.split(";")): v = [float(w) for w in q.split(",")]; gap &= np.hypot(X + mid[0] - v[0], Y + mid[1] - v[1]) > v[2]
lab, n = ni.label(gap, np.ones((3, 3))); area = ni.sum(gap, lab, np.arange(n + 1)) * px ** 2; big = area >= a.least; big[0] = False; gap = big[lab]; firm = full & (solid > .8) & ~cv2.dilate(gap.astype(np.uint8), k3).astype(bool); deep = ni.distance_transform_edt(~firm) * px; gap &= deep < a.wide; lab, n = ni.label(gap, np.ones((3, 3)))
if not n and a.look: print("no strip without measured ground"); a.list and open(a.list, "w").write(""); sys.exit()
if not n: print("no strip that nobody saw"); [open(o, "wb").write(open(i, "rb").read()) for i, o in filter(None, (a.into, a.also))]; [np.savez(o, **dict(np.load(i))) for i, o in filter(None, ((a.points, a.out), a.also_points))]; sys.exit()
# the rim: a low height of what is solid round each place (a bush at the rim doesn't lift the ground beside it), and its colour
s = max(int(.24 / px), 1); rim = firm & (ni.distance_transform_edt(~gap) * px < .45); ry, rx = np.nonzero(rim); T = cKDTree(np.stack([ry, rx], 1)); d, j = T.query(np.stack([ry, rx], 1), k=40, distance_upper_bound=s, workers=4); zr = np.append(top[ry, rx], np.nan); lo = np.nanpercentile(zr[np.minimum(j, len(ry))], 35, axis=1); H0 = np.zeros((M, M)); H0[ry, rx] = lo; K0 = cv2.GaussianBlur(np.where(firm[..., None], im, 0).astype(np.float32), (0, 0), .12 / px) / np.maximum(cv2.GaussianBlur(firm.astype(np.float32), (0, 0), .12 / px), 1e-3)[..., None]
idx = np.full((M, M), -1); gy, gx = np.nonzero(gap); idx[gy, gx] = np.arange(len(gy)); rows, cols, val = [], [], []; b = np.zeros((len(gy), 4)); deg = np.zeros(len(gy))
for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):          # a skin stretched from rim to rim (where nothing solid and no gap is beside it, it ends freely)
    y, x = (gy + dy).clip(0, M - 1), (gx + dx).clip(0, M - 1); q = idx[y, x]; m = q >= 0; rows.append(np.flatnonzero(m)); cols.append(q[m]); val.append(np.full(m.sum(), -1.)); deg += m; e = ~m & firm[y, x]; near_ = ni.distance_transform_edt(~rim, return_distances=False, return_indices=True) if dy == 0 and dx == 1 else near_
    e = ~m; o = near_[:, y[e], x[e]]; ok = np.hypot(o[0] - y[e], o[1] - x[e]) * px < .2; w = np.flatnonzero(e)[ok]; b[w, 0] += H0[o[0][ok], o[1][ok]]; b[w, 1:] += K0[o[0][ok], o[1][ok]]; deg[w] += 1
i = np.arange(len(gy)); A = coo_matrix((np.concatenate(val + [deg + 1e-6]), (np.concatenate(rows + [i]), np.concatenate(cols + [i]))), (len(gy),) * 2).tocsr(); sol = np.stack([spsolve(A, b[:, k] + (1e-6 * np.median(lo) if k == 0 else 1e-6 * 128)) for k in range(4)], 1); z_ = sol[:, 0]; told = ""; away = np.zeros((M, M), bool); D = f"{visitor.WORK}/env2/{a.scene}"
if a.seen and os.path.isdir(f"{D}/near_a"):          # the photos' own depths: the skin lies along their lowest lines of sight; where they look past it, it goes down until they don't
    from concurrent.futures import ThreadPoolExecutor
    c = np.load(f"{D}/cameras.npz", allow_pickle=True); Rc, Cc, F, W, H = c["R"].astype(float), c["C"].astype(float), float(c["F"]), int(c["W"]), int(c["H"]); P0 = np.stack([X[gy, gx] + mid[0], Y[gy, gx] + mid[1], z_], 1); down = np.arange(0, a.deep + .01, .08)
    def look(i):
        f = f"{D}/near_a/{c['names'][i]}.npz"; o = np.zeros((len(down), len(P0)), np.uint8); none = np.zeros(len(P0), np.uint8)
        if not os.path.exists(f): return o, none
        d = cv2.medianBlur(np.load(f)["depth"].astype(np.float32), 3)
        for k, dz in enumerate(down):
            q = (P0 - (0, 0, dz) - Cc[i]) @ Rc[i].T; t = np.maximum(q[:, 2], 1e-3); x, y = q[:, 0] / t * F + W / 2, q[:, 1] / t * F + H / 2; j = np.flatnonzero((q[:, 2] > .5) & (x > 2) & (y > 2) & (x < W - 3) & (y < H - 3)); v = d[y[j].astype(int), x[j].astype(int)]; m = v > q[j, 2] + np.maximum(.2, .015 * q[j, 2]); w = j[m]; L_ = Cc[i] + ((q[w] / t[w, None]) @ Rc[i]) * v[m, None] - (*mid, 0); u_, v_ = ((L_[:, 0] + M * px / 2) / px).astype(int), ((M * px / 2 - L_[:, 1]) / px).astype(int); e = (u_ >= 0) & (v_ >= 0) & (u_ < M) & (v_ < M); w, u_, v_, L_ = w[e], u_[e], v_[e], L_[e]; o[k, w] = firm[v_, u_] & (np.abs(top[v_, u_] - L_[:, 2]) < .3)          # (it counts when it lands on known ground: at every height, even far below the ground, some ten photos of a hundred had a wrong depth "past" the place)
            if not k: none[j] = v <= 0
            if not len(j): break
        return o, none
    past, none = np.zeros((len(down), len(P0)), np.int32), np.zeros(len(P0), int)
    with ThreadPoolExecutor(6) as ex:
        for o, e in ex.map(look, range(len(Cc))): past += o; none += e
    ok = past < a.seen; k = np.where(ok.any(0), ok.argmax(0), len(down)); lost = k == len(down); z_ = z_ - down[np.minimum(k, len(down) - 1)]; away[gy[lost], gx[lost]] = True; told += f"; lowered by {np.median(down[k[~lost]]):.2f} m (half) and {np.percentile(down[k[~lost]], 95):.2f} m (95%) to where fewer than {a.seen} photos look past it" + (f"; {lost.sum() * px ** 2:.1f} m2 they look past all the way: left open" if lost.any() else "")
    blank = ni.mean(none >= 8, lab[gy, gx], np.arange(1, n + 1)) > .6
    if blank.any(): away |= (lab > 0) & np.r_[False, blank][lab]; told += f"; {blank.sum()} left open that 8 photos and more look at without a depth (cloth, a black hollow?): " + ", ".join(f"{(q[1] + .5 - M / 2) * px + mid[0]:.1f},{(M / 2 - q[0] - .5) * px + mid[1]:.1f}" for q in ni.center_of_mass(gap, lab, np.flatnonzero(blank)[:8] + 1))
Z = np.where(rim | firm, np.where(rim, H0, top), 0); Z[gy, gx] = z_; C = np.zeros((M, M, 3)); C[gy, gx] = sol[:, 1:]
has = (gap | firm).astype(np.float32); f = .12 / px; Zs = cv2.GaussianBlur((Z * has).astype(np.float32), (0, 0), f) / np.maximum(cv2.GaussianBlur(has, (0, 0), f), 1e-3); gN, gE = np.gradient(Zs, px); G = np.stack([-gE, gN, np.ones_like(Zs)], -1); G /= np.linalg.norm(G, axis=-1, keepdims=True)
st = a.step; x_ = np.arange(-a.radius, a.radius, st); PX, PY = (q.ravel() for q in np.meshgrid(x_, x_)); PX = PX + (np.floor((PY + a.radius) / st) % 2) * st / 2; ci, ri = ((PX + M * px / 2) / px).astype(int).clip(0, M - 1), ((M * px / 2 - PY) / px).astype(int).clip(0, M - 1); m = gap[ri, ci]; PX, PY, ri, ci = PX[m], PY[m], ri[m], ci[m]
steep = 1 / np.maximum(G[ri, ci, 2], .3); more = np.repeat(np.arange(len(PX)), np.ceil(steep - .35).astype(int).clip(1, 3)); jit = np.random.default_rng(1).uniform(-.5, .5, (len(more), 2)) * st * (np.r_[True, more[1:] != more[:-1]] == 0)[:, None]; PX, PY, ri, ci = PX[more] + jit[:, 0], PY[more] + jit[:, 1], ri[more], ci[more]          # (steep places have more surface than the plan shows)
N = G[ri, ci]; P = np.stack([PX + mid[0], PY + mid[1], Z[ri, ci] + 0.], 1); P[:, 2] += (-N[:, 0] * (PX - ((ci + .5) * px - M * px / 2)) - N[:, 1] * (PY - (M * px / 2 - (ri + .5) * px))) / np.maximum(N[:, 2], .3); K = C[ri, ci].clip(0, 255); 
def who_sees(P, N, near=1e9):          # photos with a free line of sight to these places, against the splats' own surface drawn from the photo's place: for each its share of them
    c = np.load(f"{visitor.WORK}/env2/{a.scene}/cameras.npz", allow_pickle=True); Rc, Cc, F, W, H = c["R"].astype(float), c["C"].astype(float), float(c["F"]), int(c["W"]), int(c["H"]); f = .25; w, h, ff = int(W * f), int(H * f), F * f; use = np.flatnonzero(np.linalg.norm(Cc[:, None, :2] - P[None, ::max(len(P) // 400, 1), :2], axis=2).min(1) < near); solid_ = np.ones(len(g["enu"]), bool); out = []
    for b in range(0, len(use), 8):
        I = use[b:b + 8]; m = len(I); R_ = np.ascontiguousarray(Rc[I]); t_ = np.ascontiguousarray(np.stack([-Rc[i] @ Cc[i] for i in I])); T_, D_ = np.empty((m, h, w), np.float32), np.empty((m, h, w), np.float32); se, pu, pv = (np.empty((m, len(solid_)), np.float32) for _ in range(3)); visitor.draw_views(g["enu"], g["cov6"], g["opacity"], g["rgb"], solid_, R_, t_, ff, w / 2, h / 2, w, h, T_, D_, se, pu, pv)
        for k, i in enumerate(I):
            q = (P - Cc[i]) @ Rc[i].T; zz = np.maximum(q[:, 2], 1e-3); u_, v_ = q[:, 0] / zz * ff + w / 2, q[:, 1] / zz * ff + h / 2; j = np.flatnonzero((q[:, 2] > .5) & (u_ >= 0) & (v_ >= 0) & (u_ < w) & (v_ < h)); d = np.where(T_[k] < .5, D_[k] / np.maximum(1 - T_[k], 1e-6), 1e3)[v_[j].astype(int), u_[j].astype(int)]; r = Cc[i] - P[j]; l = np.linalg.norm(r, axis=1); ok = (q[j, 2] < d * 1.03 + .25) & (l < near) & ((r * N[j]).sum(1) / l > .15); s_ = np.zeros(len(P), bool); s_[j[ok]] = True; out.append((i, s_))
    return [str(n) for n in c["names"]], out
if a.look:
    q = np.arange(0, len(P), max(len(P) // 12000, 1)); names, out = who_sees(P[q], N[q], a.close); seen = np.zeros(len(q), int)
    for i, s_ in out: seen += s_
    good = sorted(((s_.mean(), i) for i, s_ in out if s_.mean() > .02), reverse=True); one = (seen > 0).mean(); print(f"{gap.sum() * px ** 2:.1f} m2 in {n} strips without measured ground; {one:.0%} of it is in free sight of a photo within {a.close:.0f} m, {(seen > 1).mean():.0%} of two and more: " + ", ".join(f"{names[i][4:8]} {v:.0%}" for v, i in good[:16])); a.list and open(a.list, "w").write(",".join(names[i][4:8] for v, i in good) if one * gap.sum() * px ** 2 > 1.5 else ""); sys.exit()
keep = np.ones(len(P), bool)
if a.land:
    from shore_lib import Land
    L = Land(f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.land}"); q = np.hypot(P[:, 0], P[:, 1]); c = ((np.arctan2(P[:, 0], P[:, 1]) % (2 * np.pi)) / (2 * np.pi) * L.cols).astype(int) % L.cols; o = np.argsort(c, kind="stable"); wet = np.zeros(len(P), bool)
    for w in np.split(o, np.flatnonzero(np.diff(c[o])) + 1): k = c[w[0]]; wet[w] = L.wet[np.clip(np.searchsorted(np.maximum.accumulate(L.R[:, k]), q[w]), 0, L.rows - 1), k]
    keep &= ~wet; told += f"; {wet.sum():,} points on water left out" if wet.any() else ""
keep &= ~away[ri, ci]
P, N, K, ri, ci = P[keep], N[keep], K[keep], ri[keep], ci[keep]
n1 = len(P)
def more_points(src, out, every):
    z = dict(np.load(src)); n0 = len(z["p"]); m = len(P[::every]); extra = dict(p=P[::every].astype(np.float32), k=K[::every].astype(np.float32), n=N[::every].astype(np.float32), c=np.zeros(m, np.int64), s=np.full(m, st * every ** .5, np.float32), v=np.zeros(m, np.uint8), firm=np.zeros(m, bool)); z.setdefault("v", np.full(n0, 255, np.uint8)); z.setdefault("firm", np.ones(n0, bool)); odd = [q for q in z if q not in extra and np.ndim(z[q]) and len(z[q]) == n0]; assert not odd, f"{src}: no values for {odd}"; np.savez(out, **{q: (np.concatenate([z[q], extra[q].astype(z[q].dtype)]) if q in extra else z[q]) for q in z})
more_points(a.points, a.out, 1); a.also_points and more_points(*a.also_points, 3)
for (src, out), every in ((a.into, 1), *(((a.also, 3),) if a.also else ())):
    S = g if every == 1 else visitor.load(a.scene, src); o = np.concatenate([S["b"], np.asarray(discs(S, (P - .004 * N)[::every], N[::every], np.full(len(P[::every]), .75 * st * every ** .5), K[::every]), np.uint8).reshape(-1, 32)]); o.tofile(out); print(f"{out}: {len(S['b']):,} -> {len(o):,} splats")
c = ni.center_of_mass(gap, lab, np.arange(1, n + 1)); ar = ni.sum(gap, lab, np.arange(1, n + 1)) * px ** 2; big = np.argsort(-ar)[:12]; print(f"{gap.sum() * px ** 2:.1f} m2 in {n} strips that no photo sees, closed from rim to rim with {n1:,} points ({(N[:, 2] < .75).mean():.0%} of them steep); left open deeper inside {((~full) & (r < a.radius - .3) & (deep >= a.wide)).sum() * px ** 2:.1f} m2{told}; {time.time() - t0:.0f} s"); print("  the largest: " + "; ".join(f"{(c[k][1] + .5 - M / 2) * px + mid[0]:.1f},{(M / 2 - c[k][0] - .5) * px + mid[1]:.1f} ({ar[k]:.1f} m2)" for k in big))
if a.pic: v = im.clip(0, 255).astype(np.uint8)[..., ::-1].copy(); w = v.copy(); w[gap] = C[gap][:, ::-1].clip(0, 255); e = gap & ~ni.binary_erosion(gap, iterations=2); v[gap] = (255, 0, 255); h = Zs[gap | firm]; q = cv2.applyColorMap(((Zs - np.percentile(h, 2)) / np.ptp(np.percentile(h, [2, 98])) * 255).clip(0, 255).astype(np.uint8), cv2.COLORMAP_TURBO); q[~(gap | firm)] = 0; q[e] = (255, 255, 255); cv2.imwrite(a.pic, cv2.resize(np.hstack([v, w, q]), None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA), [1, 88])

"""find.py <scene>=<version or file.splat> ... [--out folder] [--views 48] [--top 12]
Which rock faces, walls and bushes do visitors look through? Draws a finished scene from places they can take and finds gaps with something nearer all round them (more than 1 m and 12 % nearer than what shows there, splats or painted ground), gathers them by place, and lists the worst: where, how far from the middle, in how many views, how many square metres open, how much what shows differs from the face.
<out>/<scene>_<version>.jpg: each place in the view that shows it worst, the gaps outlined; the list ends with that view, ready for tools/lookp.sh (black is where there are no splats: on the page the painted ground shows there, so look at the page before calling it a flaw). LOOK: gaps in a bush or between two rocks can be real. 40 s a scene, processor only. Made after a visitor found El Aguilucho's hill (28 Dec 2026), which no check had named."""
import argparse, sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from of_lib import *; import numba
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument('scenes', nargs='+'); ap.add_argument('--out', default='checks/open_face'); ap.add_argument('--views', type=int, default=48); ap.add_argument('--top', type=int, default=12); ap.add_argument('--land', help='the painted ground behind a file.splat (its version)'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); w, h = 960, 600; K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71))
def ground_grid(pl, half=110, c=.5):          # the painted ground's height every half metre
    x = np.arange(-half, half, c); X, Y = np.meshgrid(x, x, indexing='ij'); return pl(X.ravel(), Y.ravel()).reshape(X.shape).astype(np.float32), half, c

@numba.njit(parallel=True, fastmath=True, cache=True)
def march(Z, half, c, e, R, fl, cx, cy, need, st):          # how far along each needed pixel's line of sight the painted ground is, every st pixels (500: farther than the grid)
    h, w = need.shape; D = np.full((h, w), 500., np.float32); n = Z.shape[0]
    for y in numba.prange(h):
        for x in range(w):
            if not need[y, x]: continue
            a, b = (x * st + .5 - cx) / fl, (y * st + .5 - cy) / fl; dx, dy, dz = a * R[0, 0] + b * R[1, 0] + R[2, 0], a * R[0, 1] + b * R[1, 1] + R[2, 1], a * R[0, 2] + b * R[1, 2] + R[2, 2]; s = .5
            while s < 220:
                i, j = int((e[0] + dx * s + half) / c), int((e[1] + dy * s + half) / c)
                if i < 0 or j < 0 or i >= n or j >= n: break
                if e[2] + dz * s < Z[i, j]: D[y, x] = s; break
                s *= 1.02
    return D

for q in a.scenes:
    s, v = q.split('='); f = v if v.endswith('.splat') else f'env2/app/{land(s, v)}.splat'; g = visitor.load(s, f); keep = np.ones(len(g['enu']), bool); ver = v if not v.endswith('.splat') else None
    import near_keep, near_middle; pl = near_middle.painted('env2/app', land(s, a.land or ver)) if (a.land or ver) else None; G = ground_grid(pl) if pl else None
    V = near_keep.stands(g, max(300, 6 * a.views), visitor.limits(s), seed=5, land=pl); V = V[::max(1, len(V) // a.views)][:a.views]; F = []; pics = {}
    for i, (e, t) in enumerate(V):
        Rc, tc, fl, cx, cy = visitor.camera(np.array(e, float), np.array(t, float), w, h, 60); img, T, dep, *_ = visitor.draw(g['enu'], g['cov6'], g['opacity'], g['rgb'], keep, Rc, tc, fl, cx, cy, w, h, .3, .01); img = np.asarray(img, float) * (1 if np.nanmax(img) > 2 else 255); d = dep / np.maximum(1 - T, 1e-3); o = T > .5; d[o] = np.kron(march(*G, np.array(e, float), np.ascontiguousarray(Rc), fl, cx, cy, o[::2, ::2], 2), np.ones((2, 2), np.float32))[o] if G else 500.; d = d.astype(np.float32); d = cv2.medianBlur(np.log(np.maximum(d, .2)), 5)
        bg = cv2.morphologyEx(d, cv2.MORPH_OPEN, K); near = np.exp(bg); m = (np.exp(d) - near > 1) & (d - bg > .12) & (near < 90); m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); yy, xx = np.mgrid[0:h, 0:w]
        for k in np.flatnonzero(st[1:, 4] >= 30) + 1:
            x0, y0, bw, bh, ar = st[k]
            if x0 < 4 or y0 < 4 or x0 + bw > w - 4 or y0 + bh > h - 4: continue
            sl = np.s_[max(y0 - 9, 0):y0 + bh + 9, max(x0 - 9, 0):x0 + bw + 9]; c = lab[sl] == k; r = cv2.dilate(c.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~cv2.dilate(c.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool); dn = d[sl]; inner = np.median(dn[c]); rim = r & (dn < inner - .08)
            if rim.sum() < .8 * r.sum(): continue          # open to one side: the sky over a notch, the plain past a rock
            z = np.exp(np.median(dn[rim])); px, py = np.median(xx[sl][c]), np.median(yy[sl][c]); X = (np.array([(px + .5 - cx) / fl, (py + .5 - cy) / fl, 1.]) * z - tc) @ Rc; F.append((*X, i, ar * (z / fl) ** 2, ar, np.abs(np.median(img[sl][c], 0) - np.median(img[sl][rim], 0)).mean(), px, py))
        pics[i] = (img, m)
    F = np.array(F).reshape(-1, 9); print(f'== {s} {v}: {len(V)} places, {len(F)} gaps with something nearer all round, {F[:, 5].sum() / (len(V) * w * h):.2%} of the pictures', flush=True)
    if not len(F): continue
    left = np.ones(len(F), bool); worth = np.minimum(F[:, 5], 1500) * np.minimum(F[:, 6], 60); tiles = []; kd = cKDTree(F[:, :3])
    for _ in range(a.top):
        W = np.array([worth[j][left[j]].sum() for j in map(np.array, kd.query_ball_point(F[:, :3], 2.))]) * left; b = int(W.argmax())
        if not left[b] or W[b] <= 0: break
        j = np.array(kd.query_ball_point(F[b, :3], 3.)); j = j[left[j]]; left[j] = False; P = np.median(F[j, :3], 0); vs = np.unique(F[j, 3]); x = j[worth[j].argmax()]; print(f'  ({P[0]:.0f}, {P[1]:.0f}, {P[2]:.0f}) {np.hypot(P[0], P[1]):.0f} m out: in {len(vs)} of {len(V)} views, {sum(F[j][F[j, 3] == q_, 4].sum() for q_ in vs) / len(vs):.2f} m2 open in each, {np.average(F[j, 6], weights=F[j, 5]):.0f} levels apart, weight {W[b] / 1000:.0f}; look: "' + ' ' + '>'.join(','.join(f'{c_:.2f}' for c_ in q_) for q_ in V[int(F[x, 3])]) + '"')
        im, m = pics[int(F[x, 3])]; px, py = int(F[x, 7]), int(F[x, 8]); R_ = 120; y0, x0 = np.clip(py - R_, 0, h - 2 * R_), np.clip(px - R_, 0, w - 2 * R_); t = im[y0:y0 + 2 * R_, x0:x0 + 2 * R_, ::-1].clip(0, 255).astype(np.uint8).copy(); o = t.copy(); cv2.drawContours(o, cv2.findContours(m[y0:y0 + 2 * R_, x0:x0 + 2 * R_].copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 0, 255), 1); t = np.concatenate([t, o], 1); cv2.putText(t, f'{P[0]:.0f}, {P[1]:.0f}, {P[2]:.0f}', (5, 16), 0, .5, (255, 255, 255), 1); tiles.append(t)
    while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(f'{a.out}/{s}_{ver or os.path.basename(f)[:-6]}.jpg', np.concatenate([np.concatenate(tiles[i:i + 3], 1) for i in range(0, len(tiles), 3)], 0), [1, 88])

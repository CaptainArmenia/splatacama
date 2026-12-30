"""Shared by the scripts of tools/open_face: run them from ~/datasets/pircas-work with tools/uvp.sh."""
import sys; sys.path.insert(0, 'tools'); import numpy as np, cv2, visitor

def outline(t):          # "e,n;e,n;..." -> polygon
    return np.array([[float(v) for v in q.split(',')] for q in t.strip().split(';')], np.float32)

def inside(poly, P):          # which points lie in an outline (seen from above)
    return np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in P[:, :2]]) if len(P) else np.zeros(0, bool)

def land(scene, v): return f'{visitor.site(scene)}_land_{v}'

def places(scene, splat, v, n, seed, mid=None, near=5., far=60.):          # where visitors can be, looking at mid
    import near_keep, near_middle
    V = near_keep.stands(visitor.load(scene, splat), max(500, 6 * n), visitor.limits(scene), seed=seed, land=near_middle.painted('env2/app', land(scene, v)))
    if mid is None: return [(np.array(e, float), np.array(t, float)) for e, t in V][:n]
    mid = np.asarray(mid, float); return [(np.array(e, float), mid) for e, t in V if near < np.linalg.norm(np.array(e, float) - mid) < far][:n]

def looked_through(scene, splats, P, N, V, w=960, h=640, spot=.055, behind=.4, light=.15):          # per point: in how many of the views V it is in front, in how many something well behind it shows, in how many light comes through
    g = visitor.load(scene, splats); keep = np.ones(len(g['enu']), bool); seen, bad, thru = (np.zeros(len(P), int) for _ in range(3))
    for e, t in V:
        Rc, tc, fl, cx, cy = visitor.camera(e, t, w, h, 60); q = P @ Rc.T + tc; z = np.maximum(q[:, 2], .1); u = np.round(q[:, 0] / z * fl + cx).astype(int); v = np.round(q[:, 1] / z * fl + cy).astype(int); ok = (q[:, 2] > .5) & (u >= 3) & (u < w - 3) & (v >= 3) & (v < h - 3)
        face = ((e - P) * N).sum(1) / np.linalg.norm(e - P, axis=1); zb = np.full((h, w), np.inf); r = np.clip(np.ceil(spot * fl / np.maximum(q[:, 2], .3) * .6).astype(int), 0, 6)
        for du in range(-6, 7):
            for dv in range(-6, 7):
                m = ok & (r >= max(abs(du), abs(dv)))
                if m.any(): np.minimum.at(zb, (np.clip(v[m] + dv, 0, h - 1), np.clip(u[m] + du, 0, w - 1)), q[m, 2])
        img, T, dep, *_ = visitor.draw(g['enu'], g['cov6'], g['opacity'], g['rgb'], keep, Rc, tc, fl, cx, cy, w, h, .3, .01); d = dep / np.maximum(1 - T, 1e-3)
        i = np.flatnonzero(ok & (face > .2)); i = i[q[i, 2] < zb[v[i], u[i]] + .15]; T_, d_ = T[v[i], u[i]], d[v[i], u[i]]; seen[i] += 1; bad[i] += (T_ > light) | (d_ > q[i, 2] + behind); thru[i] += T_ > light
    return seen, bad, thru

def plan(P, value, cell=.15, top=1., cmap=cv2.COLORMAP_VIRIDIS, zone=None, k=4):          # a map from above: value per cell, the zone's outline in red, metres along the edges
    lo = np.floor(P[:, :2].min(0)) - 1; n = np.ceil((P[:, :2].max(0) + 1 - lo) / cell).astype(int); K = np.floor((P[:, :2] - lo) / cell).astype(int); A, B = np.zeros(n), np.zeros(n); np.add.at(A, tuple(K.T), value); np.add.at(B, tuple(K.T), 1)
    M = np.where(B > 0, A / np.maximum(B, 1), np.nan); im = cv2.applyColorMap((np.clip(np.nan_to_num(M) / top, 0, 1) * 255).astype(np.uint8), cmap); im[np.isnan(M)] = (70, 70, 70); im = cv2.resize(im.transpose(1, 0, 2)[::-1], None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    if zone is not None:
        Z = np.zeros(n, np.uint8); q = np.floor((zone[:, :2] - lo) / cell).astype(int); ok = ((q >= 0) & (q < n)).all(1); Z[tuple(q[ok].T)] = 255; Z = cv2.resize(cv2.morphologyEx(Z, cv2.MORPH_CLOSE, np.ones((3, 3))).T[::-1], None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST); cv2.drawContours(im, cv2.findContours(Z, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 0, 255), 1)
    for x in range(int(np.ceil(lo[0] / 5) * 5), int(lo[0] + n[0] * cell), 5): cv2.putText(im, str(x), (int((x - lo[0]) / cell * k), im.shape[0] - 6), 0, .45, (255, 255, 255), 1)
    for y in range(int(np.ceil(lo[1] / 5) * 5), int(lo[1] + n[1] * cell), 5): cv2.putText(im, str(y), (2, im.shape[0] - int((y - lo[1]) / cell * k)), 0, .45, (255, 255, 255), 1)
    return im

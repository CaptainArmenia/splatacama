"""shore_preview.py <scene> <points.npz> <land version> <live.splat or -> <out.jpg> [--picture land.webp] ["e,n,u>e,n,u[@x0,y0,x1,y1]" ...]
What a scene with new shore rocks will be put together from, before anything is trained: the new points, the painted ground as it is lowered under them, and the live scene's splats where those stay, all as plain discs, from visitors' places. A few seconds instead of a quarter of an hour: pits, steps, bare borders and hanging edges show here already (the sea isn't painted anew yet)."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, cv2, numba as nb, visitor, shore_places; from shore_lib import Shore, Land
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "points", "land", "live", "out")]; ap.add_argument("--picture"); a = ap.parse_args([v for v in sys.argv[1:] if ">" not in v]); a.views = [v for v in sys.argv[1:] if ">" in v]; s = a.scene; site = visitor.site(s); A = f"{visitor.WORK}/env2/app"; E = Shore(s); L = Land(A, f"{site}_land_{a.land}"); z = np.load(a.points); P, S, K = [z["p"].astype(float)], [z["s"].astype(float)], [z["k"].astype(np.float32)]
T = cv2.imread(a.picture or f"{A}/{site}_land_{a.land}_land.webp")[..., ::-1]; H, W = T.shape[:2]; inn = L.inner; R_, Z_, row = L.R[inn:], L.Z[inn:], L.row[inn:]; C = L.cols; k = np.flatnonzero(R_[:-1].min(1) < 520); c0 = np.arange(C); c1 = (c0 + 1) % C
for g in (0, .25, .5, .75):          # the sheet of land as discs, four across a column and six along a ring's width
    r, zz, rw = (M[:, c0] * (1 - g) + M[:, c1] * g for M in (R_, Z_, row)); th = (c0 + g) / C * 2 * np.pi; u = ((c0 + g) / C * W).astype(int) % W
    for f in np.arange(6) / 6: rr, hh, ww = (M[k] * (1 - f) + M[k + 1] * f for M in (r, zz, rw)); P.append(np.stack([(rr * np.sin(th)).ravel(), (rr * np.cos(th)).ravel(), hh.ravel()], 1)); S.append(np.maximum((r[k + 1] - r[k]) / 6, rr * 2 * np.pi / C / 4).ravel() * 1.25); K.append(T[(ww * H).astype(int).clip(0, H - 1), np.broadcast_to(u, ww.shape)].reshape(-1, 3).astype(np.float32))
if a.live != "-":
    g = visitor.load(s, a.live); good = np.load(f"{E.D}/shore_zone.npz"); b = float(good["half"]); G = good["good"]; e = g["enu"]; m = (g["opacity"] > .4) & (np.hypot(e[:, 0], e[:, 1]) < 120); m &= G[(e[:, 0] + b).astype(int).clip(0, len(G) - 1), (e[:, 1] + b).astype(int).clip(0, len(G) - 1)]; P.append(e[m]); S.append(np.sort(g["sig"][m], 1)[:, 1] * 2); K.append(g["rgb"][m].astype(np.float32))
P, S, K = np.concatenate(P), np.concatenate(S), np.concatenate(K)


@nb.njit(cache=True)
def draw(q, s, k, F, W, H, cx, cy):
    d = np.full((H, W), 1e9, np.float32); o = np.zeros((H, W, 3), np.float32); o[..., 0] = 150; o[..., 1] = 185; o[..., 2] = 215
    for i in range(len(q)):
        if q[i, 2] < 1: continue
        u = q[i, 0] / q[i, 2] * F + cx; v = q[i, 1] / q[i, 2] * F + cy; r = min(max(.75 * s[i] / q[i, 2] * F, .6), 60)
        for b in range(max(int(v - r), 0), min(int(v + r) + 1, H)):
            for a in range(max(int(u - r), 0), min(int(u + r) + 1, W)):
                if q[i, 2] < d[b, a]: d[b, a] = q[i, 2]; o[b, a] = k[i]
    return o


O = []
for v in a.views or shore_places.pick(s, 6, a.points, False):
    v, c = (v.split("@") + ["0,0,1,1"])[:2]; x0, y0, x1, y1 = map(float, c.split(",")); Z = 1 / (x1 - x0); p, t = (np.array([float(x) for x in y.split(",")]) for y in v.split(">")); w = t - p; w /= np.linalg.norm(w); r = np.cross(w, [0, 0, 1.]); r /= np.linalg.norm(r); O.append(draw((P - p) @ np.stack([r, -np.cross(r, w), w]).T, S, K, 360 / np.tan(np.radians(25)) * Z, 1280, int(720 * (y1 - y0) * Z), (.5 - x0) * 1280 * Z, (.5 - y0) * 720 * Z))
h = max(o.shape[0] for o in O); O = [cv2.copyMakeBorder(o, 0, h - o.shape[0], 0, 0, cv2.BORDER_CONSTANT) for o in O]; O += [np.zeros_like(O[0])] * (len(O) % 2); cv2.imwrite(a.out, np.vstack([np.hstack(O[i:i + 2]) for i in range(0, len(O), 2)])[..., ::-1].clip(0, 255).astype(np.uint8), [1, 88]); print(f"{a.out}: {len(P):,} discs from {len(O)} places: look for pits, steps, bare borders and edges that hang in the air")

"""sky_crumbs.py <scene> <in.splat> <out.splat> --land v11 [--from 20] [--pic out.jpg] [--dry]   what hangs in the sky from where visitors stand
Bits of a bush or of a rim, 20 to 60 cm over the ground, belong to it by any measure in space (shore_join.py joins what is within half a metre), but on a skyline they are dark specks in the air. So this looks as a visitor does, from places all over their circle, eye height and higher, all round: what the splats
draw there that touches neither the ground, nor the sea, nor anything that does, with sky on all sides, is taken out. Then once more, for what hung on by that. Nearer than --from metres from the middle nothing is touched: there it's twigs of a bush right before the camera.
LOOK at the picture: the places with most of it, before and after."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); ARGS, sys.argv = sys.argv[1:], ["near_keep.py"]; import cv2, near_middle, numba, numpy as np, visitor; from near_keep import pictures
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "src", "out")]; ap.add_argument("--land", required=True); ap.add_argument("--from", dest="near", type=float, default=20); ap.add_argument("--most", type=int, default=1500, help="pixels: larger pieces are named, not taken"); ap.add_argument("--threads", type=int, default=6); ap.add_argument("--pic"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args(ARGS); t0 = time.time(); numba.set_num_threads(a.threads)
g = visitor.load(a.scene, a.src); enu, cov, op, rgb = g["enu"], g["cov6"], g["opacity"], g["rgb"].astype(np.float32); G = near_middle.painted(f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.land}"); q = visitor.limits(a.scene); far = np.hypot(enu[:, 0], enu[:, 1]) > a.near; W, H, F = 1000, 330, 900 / 2 / np.tan(np.radians(25)); cx, cy = W / 2, H * .72; BLACK, ONE = np.zeros_like(rgb), np.ones(3, np.float32)
near = enu[~far & (op > .5)]; eyes = []
for k, r in ((1, 0.), (9, .35 * q["around"]), (13, .95 * q["around"])):
    for t in np.arange(k) / k * 2 * np.pi:
        x, y = r * np.sin(t), r * np.cos(t); n = near[(np.abs(near[:, :2] - [x, y]) < .6).all(1), 2]; z = max(float(G(np.array([x]), np.array([y]))[0]), float(np.percentile(n, 95)) if len(n) > 20 else -1e9); eyes += [(x, y, z + h) for h in (1.5, 4., 10.)]
AZ = np.arange(1440) / 1440 * 2 * np.pi; RR = 2.5 * 1.025 ** np.arange(285); GX, GY = np.sin(AZ)[:, None] * RR, np.cos(AZ)[:, None] * RR
UX, VY = np.meshgrid((np.arange(W) + .5 - cx) / F, (np.arange(H) + .5 - cy) / F)


def view(e, h):          # level, facing h
    f, r = np.array([np.sin(h), np.cos(h), 0.]), np.array([np.cos(h), -np.sin(h), 0.]); Rc = np.stack([r, [0, 0, -1.], f]); return Rc, -Rc @ np.asarray(e, float)


def look(gone, eyes, keep=None):          # the splats that hang in the sky from these places
    bad = np.zeros(len(enu), bool); on = np.flatnonzero(~gone); worst = []; big = []; P, C6, O, B = enu[on], cov[on], op[on], BLACK[on]; hs = np.arange(8) * np.pi / 4
    for e in eyes:
        L = line_(e); V = [view(e, h) for h in hs]; I, D = np.zeros((8, H, W, 3), np.float32), np.zeros((8, H, W), np.float32); pictures(P, C6, O, B, np.ascontiguousarray(np.stack([v[0] for v in V])), np.ascontiguousarray(np.stack([v[1] for v in V])), F, cx, cy, W, H, ONE, I, D)
        for (Rc, tc), h, T in zip(V, hs, I[..., 0]):
            az = (np.arctan2(UX, 1) + h) % (2 * np.pi); el = np.arctan2(-VY, np.hypot(UX, 1)); land = el < np.interp(az, AZ, L, period=2 * np.pi) + .7 / F; p = P @ Rc.T + tc; z = p[:, 2]; ok = z > 2; u, v = np.full(len(p), -1), np.full(len(p), -1); u[ok], v[ok] = np.floor(p[ok, 0] / z[ok] * F + cx), np.floor(p[ok, 1] / z[ok] * F + cy); ok &= (u >= 0) & (v >= 0) & (u < W) & (v < H)
            for th in (.15, .4):
                n, lab, st, _ = cv2.connectedComponentsWithStats(((1 - T > th) | land).astype(np.uint8), connectivity=8); held = np.zeros(n, bool); held[np.unique(lab[land])] = True; held[0] = True; x0, y0, w, hh, size = st.T; edge = (x0 <= 0) | (y0 <= 0) | (x0 + w >= W) | (y0 + hh >= H); air = ~held & ~edge; big += [(int(size[k]), e, h) for k in np.flatnonzero(air & (size > a.most))]; air &= size <= a.most
                if not air.any(): continue
                wide = cv2.dilate(np.where(air[lab], lab, 0).astype(np.uint16), np.ones((3, 3), np.uint8)); hit = ok & far[on]; hit[hit] = wide[v[hit], u[hit]] > 0; bad[on[hit]] = True; s_ = size[air & (st[:, 4] > 3)].sum(); worst.append((int(s_), e, h))
    return bad, sorted(worst, key=lambda w: -w[0]), big


def line_(e):          # how high the painted ground stands all round, as an angle
    z = G((GX + e[0]).ravel(), (GY + e[1]).ravel()).reshape(GX.shape); return np.arctan2(z - e[2], RR).max(1)


gone, tot = np.zeros(len(enu), bool), []; first = None
for k in range(2):
    bad, worst, big = look(gone, eyes if k == 0 else eyes[1::2]); tot.append((int(bad.sum()), sum(w[0] for w in worst))); first = first or worst
    if not k and big: b = max(big, key=lambda v: v[0]); print(f"LOOK a piece of {b[0]:,} pixels hangs in the air as seen from {np.round(b[1], 1).tolist()} facing {np.degrees(b[2]):.0f}: left as it is")
    gone |= bad
    if bad.sum() < 30: break
print(f"{len(eyes)} places, all round: {tot[0][0]:,} splats hung in the sky ({tot[0][1] / len(eyes):.0f} pixels of a visitor's panorama)" + (f"; then {tot[1][0]:,} more ({tot[1][1] / max(len(eyes) // 2, 1):.0f} pixels)" if len(tot) > 1 else "") + f": {gone.sum() / len(gone):.2%} of the file taken out; {time.time() - t0:.0f} s")
if a.pic and first:
    R, seen = [], []
    for s_, e, h in first:
        if len(R) >= 8: break
        if any(np.hypot(e[0] - f[0], e[1] - f[1]) < 6 and abs(h - k) < .1 for f, k in seen): continue
        seen.append((e, h)); Rc, tc = view(e, h); T = []
        for m in (np.ones(len(enu), bool), ~gone): I, D = np.zeros((1, H, W, 3), np.float32), np.zeros((1, H, W), np.float32); pictures(enu[m], cov[m], op[m], rgb[m], Rc[None].copy(), tc[None].copy(), F, cx, cy, W, H, np.array([185, 208, 230], np.float32), I, D); T.append(I[0][..., ::-1].clip(0, 255).astype(np.uint8))
        R.append(np.hstack([T[0], np.full((H, 6, 3), 255, np.uint8), T[1]]))
    cv2.imwrite(a.pic, np.vstack(R), [1, 88])
if not a.dry: g["b"][~gone].tofile(a.out + ".new"); os.replace(a.out + ".new", a.out)

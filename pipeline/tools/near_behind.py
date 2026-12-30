"""near_behind.py <scene> <points.npz> <out.npz> [--pic out.jpg]   the ground and rock behind people who stood on one spot in every photo
near_nobody.py keeps people out of the measuring. Where they hardly moved, no photo shows what is behind them, so a hole stays, as wide as a person; the old model's remains of them hung in it as a dark tangle (Pircas de Amaro, at the foot of the rock the
two people leant on). It's closed as seen from the side the photos were taken from: one surface from rim to rim, with the look and the relief of what is right beside it, a piece of a hand or two at a time (quilt() in shore_tops.py). Made up, so it keeps
that look in the training: "v", in how many photos a point shows, is 0 for these (near_fit.py). Where a photo without the people looks through, it stays open. "stood": where they were; near_old.py lets nothing of the old model stand in there."""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numba as nb, numpy as np, near_sky
from scipy import ndimage as ni
from scipy.spatial import cKDTree
from shore_tops import quilt, sheet, shut
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "points", "out")]; ap.add_argument("--pic"); ap.add_argument("--px", type=float, default=.012, help="metres"); ap.add_argument("--wide", type=float, default=.7, help="metres, half: wider holes stay open"); ap.add_argument("--reach", type=float, default=34); a = ap.parse_args()
D = f"{os.path.dirname(os.path.abspath(__file__))}/../env2/{a.scene}"; c = np.load(f"{D}/cameras.npz", allow_pickle=True); names = [str(n) for n in c["names"]]; Rs, C = c["R"].astype(float), c["C"].astype(float); F, W, H = float(c["F"]), int(c["W"]), int(c["H"]); z = np.load(a.points); f = f"{D}/near_people.json"; L = json.load(open(f)) if os.path.exists(f) else {}
P, K, N, S = (z[k].astype(np.float64) for k in "pkns"); add = {k: [] for k in "pkns"}; stood = []; shots = []


def raw(n): f = f"{D}/near_a/{n}.npz"; return np.load(f)["depth"].astype(np.float32) if os.path.exists(f) else None
for n, B in L.items():          # their feet, by the distance measured where they are
    if n not in names or (d := raw(n)) is None: continue
    i = names.index(n); q = d.shape[1] / W
    for kind, _, x0, y0, x1, y1 in B:
        if kind != "person" or y1 > H - 6: continue
        X0, Y0, X1, Y1 = (int(max(v * q, 0)) for v in (x0, y0, x1, y1)); m = d[Y0 + (Y1 - Y0) // 4:Y1, X0 + (X1 - X0) // 4:X1 - (X1 - X0) // 4 + 1]; m = m[m > 0]
        if len(m) < 6: continue
        t = float(np.percentile(m, 30)); e = np.array([((x0 + x1) / 2 - W / 2) / F * t, (y1 - H / 2) / F * t, t]) @ Rs[i] + C[i]
        if np.hypot(*e[:2]) < a.reach and .7 < (y1 - y0) / F * t < 2.6: stood.append(e); shots.append(i)
if stood and (z["c"] == 0).any():          # what near_fill.py drew there in smooth colours is made again
    d, _ = cKDTree(np.array(stood)[:, :2]).query(P[:, :2], distance_upper_bound=.9); keep_ = ~((z["c"] == 0) & np.isfinite(d)); z = {k: z[k][keep_] for k in z.files if len(z[k]) == len(P)}; P, K, N, S = P[keep_], K[keep_], N[keep_], S[keep_]
else: z = {k: z[k] for k in z.files}
stood, shots = np.array(stood).reshape(-1, 3), np.array(shots, int); groups = []; left = np.ones(len(stood), bool)
while left.any(): j = np.flatnonzero(left)[0]; m = left & (np.hypot(*(stood[:, :2] - stood[j, :2]).T) < 2); groups.append(np.flatnonzero(m)); left &= ~m


@nb.njit(cache=True)
def draw(q, s, F, W, H):          # the nearest point at each pixel
    d = np.full((H, W), 1e9, np.float32); o = np.full((H, W), -1, np.int64)
    for i in range(len(q)):
        if q[i, 2] < .4: continue
        u = q[i, 0] / q[i, 2] * F + W / 2; v = q[i, 1] / q[i, 2] * F + H / 2; r = min(max(.75 * s[i] / q[i, 2] * F, .6), 60)
        for b in range(max(int(v - r), 0), min(int(v + r) + 1, H)):
            for a in range(max(int(u - r), 0), min(int(u + r) + 1, W)):
                if q[i, 2] < d[b, a]: d[b, a] = q[i, 2]; o[b, a] = i
    return d, o


def through(q):          # in how many photos, people aside, something farther was measured at that pixel
    o = np.zeros(len(q), int)
    for i in np.argsort(np.linalg.norm(C - q.mean(0), axis=1))[:60]:
        if (d := raw(names[i])) is None: continue
        d = near_sky.clear(D, names[i], d, True); x = (q - C[i]) @ Rs[i].T; k = d.shape[1] / W; w = np.maximum(x[:, 2], 1e-3); u, v = ((x[:, 0] / w * F + W / 2) * k).astype(int), ((x[:, 1] / w * F + H / 2) * k).astype(int); m = (x[:, 2] > .5) & (u > 2) & (v > 2) & (u < d.shape[1] - 3) & (v < d.shape[0] - 3); lo = cv2.erode(d, np.ones((5, 5), np.uint8)); o[m] += lo[v[m], u[m]] > x[m, 2] * 1.02 + .08
    return o


pics = []; near_ = cKDTree(P); WI, HI = 640, 480; far = 7.
for g in groups:
    if len(g) < 3: continue          # (seen on the spot in one or two photos: the others show what is behind)
    mid = np.median(stood[g], 0); v = C[shots[g]] - mid; v /= np.linalg.norm(v, axis=1, keepdims=True); m_ = v.mean(0); az = math.atan2(m_[0], m_[1]); el = min(max(math.asin(min(max(m_[2], -1), 1)) * .5, math.radians(8)), math.radians(35)); done = 0
    for turn in (0, 40, -40, 80, -80):
        b = az + math.radians(turn); eye = mid + [0, 0, .7] + far * np.array([math.sin(b) * math.cos(el), math.cos(b) * math.cos(el), math.sin(el)]); w = mid + [0, 0, .7] - eye; w /= np.linalg.norm(w); r = np.cross(w, [0, 0, 1.]); r /= np.linalg.norm(r); M = np.stack([r, np.cross(w, r), w]); FI = far / a.px; pp, ss, kk = (np.concatenate([x] + add[y]) for x, y in ((P, "p"), (S, "s"), (K, "k"))); m = np.linalg.norm(pp - mid, axis=1) < 6.5; q = (pp[m] - eye) @ M.T; dep, who = draw(q, ss[m], FI, WI, HI); has = dep < far + 3.5
        man = np.zeros((HI, WI), np.uint8)
        for e in stood[g]:
            x = (np.array([e + [0, 0, h] for h in (-.25, 1.9)]) - eye) @ M.T; u, v_ = x[:, 0] / x[:, 2] * FI + WI / 2, x[:, 1] / x[:, 2] * FI + HI / 2; h_ = .6 / a.px; cv2.rectangle(man, (int(u.min() - h_), int(v_.min())), (int(u.max() + h_), int(v_.max())), 1, -1)
        U = shut(has, a.wide / a.px) & ~has & (man > 0); lab, n = ni.label(U); keep = np.zeros(n + 1, bool)
        for k in range(1, n + 1): B = lab == k; rim = ni.binary_dilation(B, iterations=2) & ~B; keep[k] = B.sum() * a.px ** 2 > .004 and has[rim].mean() > .85
        U = keep[lab]
        if not U.any(): continue
        col = np.where(has[..., None], kk[m][np.maximum(who, 0)], 0).astype(np.float32); base = sheet(np.where(has, dep, 0.), has, U).astype(np.float32); al = (has | U).astype(np.float32); bl = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), .12 / a.px); rel = np.where(has, dep - bl(np.where(has | U, base, 0)) / np.maximum(bl(al), 1e-3), 0); smooth = np.where(U, cv2.GaussianBlur(base, (0, 0), 2), base); src = has & (np.abs(rel) < .25)
        T, ok, used = quilt(np.concatenate([col, (rel.clip(-.3, .3) * 300)[..., None]], 2).astype(np.float32), has, U, src); ok &= U; y, x = np.nonzero(ok)
        if not len(y): continue
        edge = np.minimum(cv2.distanceTransform(U.astype(np.uint8), cv2.DIST_L2, 3) * a.px / .08, 1); dz = smooth + cv2.medianBlur((T[..., 3] / 300).astype(np.float32), 3) * edge * ok; pt = np.stack([(np.arange(WI) + .5 - WI / 2)[None] / FI * dz, (np.arange(HI) + .5 - HI / 2)[:, None] / FI * dz, dz], -1) @ M + eye; s_ = cv2.GaussianBlur(np.where(has | U, dz, 0), (0, 0), 3) / np.maximum(cv2.GaussianBlur(al, (0, 0), 3), 1e-3); g3 = np.stack([(np.arange(WI) + .5 - WI / 2)[None] / FI * s_, (np.arange(HI) + .5 - HI / 2)[:, None] / FI * s_, s_], -1) @ M; nn = np.cross(np.gradient(g3, axis=1), np.gradient(g3, axis=0)); nn /= np.linalg.norm(nn, axis=-1, keepdims=True) + 1e-9; nn *= np.where((nn * (g3)).sum(-1, keepdims=True) > 0, -1, 1)
        p, k, nr = pt[y, x], T[y, x, :3].clip(0, 255).astype(np.float64), nn[y, x]; op = through(p) >= 2; p, k, nr = p[~op], k[~op], nr[~op]
        if not len(p): continue
        side = float(np.median(S[near_.query(p[::50])[1]])); cell = np.floor(p / side).astype(np.int64); _, inv, cnt = np.unique(cell, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); mean = lambda v: np.stack([np.bincount(inv, v[:, t]) for t in range(3)], 1) / cnt[:, None]; nm = mean(nr); add["p"].append(mean(p)); add["k"].append(mean(k)); add["n"].append(nm / np.linalg.norm(nm, axis=1, keepdims=True)); add["s"].append(np.full(len(cnt), side)); done += U.sum() * a.px ** 2; print(f"{len(g)} times someone near {mid[0]:.1f} E, {mid[1]:.1f} N: from {math.degrees(b) % 360:.0f} degrees a hole of {U.sum() * a.px ** 2:.2f} m2 behind them, closed with {used} pieces from beside it, {len(cnt):,} points; {op.mean():.0%} left open: photos look through")
        if a.pic and turn == 0: before = np.where(has[..., None], col, (200, 200, 170)).astype(np.uint8); after = before.copy(); after[ok] = T[ok][:, :3].clip(0, 255); pics.append(np.hstack([before, after])[..., ::-1])
new = {k: np.concatenate(add[k]) if add[k] else np.zeros((0,) + z[k].shape[1:]) for k in "pkns"}; n = len(new["p"]); out = {k: np.concatenate([z[k], new[k].astype(z[k].dtype)]) for k in "pkns"}; out["c"] = np.concatenate([z["c"], np.ones(n, z["c"].dtype)]); out["v"] = np.concatenate([z["v"] if "v" in z else np.full(len(P), 255, np.uint8), np.zeros(n, np.uint8)]); out["firm"] = np.concatenate([z["firm"] if "firm" in z else np.ones(len(P), bool), np.zeros(n, bool)])
np.savez(a.out, **out, stood=stood[np.concatenate([g for g in groups if len(g) >= 3])] if any(len(g) >= 3 for g in groups) else np.zeros((0, 3))); print(f"{len(stood)} people in the photos within {a.reach:g} m, in {len(groups)} places, {sum(len(g) >= 3 for g in groups)} of them in three photos or more; {n:,} points for what is behind them")
if a.pic and pics: cv2.imwrite(a.pic, np.vstack(pics), [1, 90])

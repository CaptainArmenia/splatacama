"""near_tone.py <scene> <seeds.npz> <out.npz> [--gains f] [--like colours.splat] [--reach 33] [--cell .4] [--drop a,b]
Evens out the photos against each other before a near-ground training. The drone sets exposure and contrast anew for each photo, and ground looks different from one side than from another: photos of the same spot
differ by a stop and more, one gain a photo (gains.json, made for the far land) doesn't mend it, and a training with one colour per splat then fades the ground, or shows the outline of a single photo on it.
Here each photo gets a level, a contrast, a saturation and a gentle slope over the picture, so that all show the same at the points measured in them (near_seeds.py); light from all of them together. The common level
is that of --like (the scene as it is, so that the new ground fits what lies round it), else of the gains. Checked on places left out of the reckoning. near_tiles.py --tone uses the result.
A camera squeezes light tones towards white: half a stop more moves dark ground by half a stop and pale sand hardly. Reckoned with plain factors, pale sand went past white (the bank at Pirca Las Locitas: grey 201 in the photo, 236 evened out, a fifth of it burnt out). So brightness is counted here in log-odds
of the light, log2(l / (1 - l)): stops where it is dark, less and less towards white, and never past it. At places left out this is as good as plain factors on dark and middling ground and better on pale (3.6 against 4.5 grey levels there, 5.5 against 5.8 at Pozo de Agua Dulce). Files made before (without "odds") are read as they were made."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, near_sky
from concurrent.futures import ThreadPoolExecutor
dec = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4); enc = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - .055); L0 = np.array([-2.22, 0, 0]); TO = np.array([[1 / 3, 1 / 3, 1 / 3], [1, -1, 0], [0, -1, 1]]); BACK = np.linalg.inv(TO)          # brightness, red and blue against green (stops)
def fwd(l, odds=True): l = np.clip(l, 2 ** -9., 1 - 2 ** -9. if odds else None); return np.log2(l / (1 - l)) if odds else np.log2(l)          # linear light -> the scale that everything is evened out in
def inv(L, odds=True): return 1 / (1 + 2. ** -L) if odds else 2. ** L
def shifted(img, gain, t): o = bool(t.get("odds", False)); return inv(fwd(img * gain, o) + t["shift"], o)          # a photo that has no part in it: its gain and the common level alone
def basis(X, Y, box): X, Y = (np.clip(q, box[2 * k], box[2 * k + 1]) for k, q in enumerate((X, Y))); return np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y], -1)
def even(img, X, Y, t, i):          # img: linear light, X, Y: where in photo i (camera units) -> linear light, evened out
    o = bool(t.get("odds", False)); mid = L0[0] if o else -2.5; L = fwd(img, o) @ TO.T; S = basis(X, Y, t["box"][i]); y = np.clip(L[..., 0], t["lo"][i], t["hi"][i]); L = np.stack([y * t["b"][i, 0] + L[..., 0] - y + mid * (1 - t["b"][i, 0]), L[..., 1] * t["b"][i, 1], L[..., 2] * t["b"][i, 2]], -1) + np.stack([S @ t["s"][i, c] for c in range(3)], -1); return inv(L @ BACK.T, o)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "seeds", "out")]; ap.add_argument("--gains"); ap.add_argument("--like"); ap.add_argument("--reach", type=float, default=33); ap.add_argument("--cell", type=float, default=.4); ap.add_argument("--drop", default=""); ap.add_argument("--ground", action="store_true", help="the common level is that of the painted ground (surround_tone.py's exposures): for what lies far out, where --like has only a few pale splats"); ap.add_argument("--depths", default="near_a", help="which depth maps (stereo_full: those of the far ground)"); a = ap.parse_args()
    D = f"{os.path.dirname(os.path.abspath(__file__))}/../env2/{a.scene}"; c = np.load(f"{D}/cameras.npz", allow_pickle=True); names = [str(n) for n in c["names"]]; R, C = c["R"].astype(float), c["C"].astype(float); F, W, H = float(c["F"]), int(c["W"]), int(c["H"]); G = json.load(open(a.gains)) if a.gains else None; G = dict(zip(G["names"], G["rgb"])) if G else {}
    z = np.load(a.seeds); P = z["p"].astype(float); P = P[(z["c"] >= 3) & (np.hypot(P[:, 0], P[:, 1]) < a.reach)]; P = P[np.random.default_rng(0).permutation(len(P))[:700000]]; key = np.floor(P / a.cell).astype(int); _, cell = np.unique(key, axis=0, return_inverse=True); cell = cell.ravel(); nc = cell.max() + 1; full = np.bincount(cell, minlength=nc)
    no = {f"DJI_{q}.JPG" for q in a.drop.split(",") if q}; files = [f for f in sorted(os.listdir(f"{D}/{a.depths}")) if f.endswith(".npz") and f[:-4] not in no]
    def one(f):
        i = names.index(f[:-4]); dm = near_sky.clear(D, f[:-4], np.load(f"{D}/{a.depths}/{f}")["depth"].astype(np.float32)); x = (P - C[i]) @ R[i].T; zz = np.maximum(x[:, 2], 1e-3); u, v = x[:, 0] / zz * F + W / 2, x[:, 1] / zz * F + H / 2; m = np.flatnonzero((x[:, 2] > .5) & (u > 2) & (u < W - 3) & (v > 2) & (v < H - 3)); d = dm[v[m].astype(int), u[m].astype(int)]; m = m[np.abs(d - zz[m]) < .012 * zz[m] + .02]
        if len(m) < 500: return None
        im = cv2.GaussianBlur(cv2.imread(os.path.join(str(c["photos"]), names[i])), (0, 0), 1.5); fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][i]; X, Y = x[m, 0] / zz[m], x[m, 1] / zz[m]; r2 = X * X + Y * Y; rad = 1 + k1 * r2 + k2 * r2 * r2; uu = fx * (X * rad + 2 * p1 * X * Y + p2 * (r2 + 2 * X * X)) + ox; vv = fy * (Y * rad + p1 * (r2 + 2 * Y * Y) + 2 * p2 * X * Y) + oy
        k = np.concatenate([cv2.remap(im, uu[b:b + 30000, None].astype(np.float32) - .5, vv[b:b + 30000, None].astype(np.float32) - .5, cv2.INTER_LINEAR)[:, 0, ::-1] for b in range(0, len(m), 30000)]).astype(float) / 255; k = dec(k); n = np.bincount(cell[m], minlength=nc); q = np.flatnonzero((n >= 8) & (n > .5 * full)); s = lambda v: np.bincount(cell[m], v, nc)[q] / n[q]
        return i, q, fwd(np.stack([s(k[:, j]) for j in range(3)], 1)) @ TO.T, s(X), s(Y)
    with ThreadPoolExecutor(6) as ex: Q = [q for q in ex.map(one, files) if q is not None and len(q[1]) >= 40]
    seen = np.zeros(nc, int)
    for q in Q: seen[q[1]] += 1
    test = np.random.default_rng(1).random(nc) < .25; N = len(Q); print(f"{N} photos, {nc:,} places of {a.cell} m, {(seen >= 3).sum():,} of them in three photos or more")
    def solve(kind, use):          # kind: 0 the gains alone, 1 a level each, 2 and slopes, 3 and contrast
        b = np.ones((N, 3)); s = np.zeros((N, 3, 6)); box = np.zeros((N, 4)); lo, hi = np.zeros(N), np.zeros(N)
        for k, (i, q, L, X, Y) in enumerate(Q): box[k] = [*np.percentile(X, [1, 99]), *np.percentile(Y, [1, 99])]; lo[k], hi[k] = np.percentile(L[:, 0], [1, 99]); s[k, :, 0] = (TO @ np.log2(np.array(G.get(names[i], [1, 1, 1])))) * ([1, 1, 1] if kind == 0 else [1, 0, 0])          # (the camera's own white balance is right on grey ground: colours are only made stronger or weaker)
        cor = lambda k: np.stack([Q[k][2][:, j] * b[k, j] + L0[j] * (1 - b[k, j]) + basis(Q[k][3], Q[k][4], box[k]) @ s[k, j] for j in range(3)], 1); base = s[:, :, 0].mean(0)
        for it in range(40 if kind else 0):
            Z = np.zeros((nc, 3)); w_ = np.zeros((nc, 3)); Y_ = [cor(k) for k in range(N)]
            for k in range(N): Z[Q[k][1]] += Y_[k]; w_[Q[k][1]] += 1
            M = Z / np.maximum(w_, 1)
            for _ in range(2):          # (what stands out counts less)
                Z[:] = 0; w_[:] = 0
                for k in range(N): g = 1 / (1 + ((Y_[k] - M[Q[k][1]]) / .35) ** 2); Z[Q[k][1]] += g * Y_[k]; w_[Q[k][1]] += g
                M = Z / np.maximum(w_, 1e-9)
            for k, (i, q, L, X, Y) in enumerate(Q):
                g_ = (seen[q] >= 3) & use[q]; B = basis(X, Y, box[k])[g_]; T = M[q][g_]; n = g_.sum()
                if n < 40: continue
                for j in range(3):
                    r = T[:, j] - Y_[k][g_, j]; wt = 1 / (1 + (r / .35) ** 2)
                    if kind == 3 and n > 150:
                        dt = lambda v: v - B @ np.linalg.solve(B.T @ (B * wt[:, None]) + 1e-6 * np.eye(6), B.T @ (v * wt)); sa, sl = (np.sqrt((wt * (v if j else dt(v)) ** 2).sum() / wt.sum()) for v in (T[:, j], L[g_, j])); b[k, j] += .5 * (np.clip(sa / max(sl, .05), .6, 1.6) - b[k, j])
                    t = T[:, j] - (L[g_, j] * b[k, j] + L0[j] * (1 - b[k, j]))
                    if kind == 1: s[k, j, 0] = (wt * t).sum() / wt.sum(); continue
                    pen = np.diag([6 if j else 0, 1, 1, 4, 4, 4]) * (.05 if j else .004) * n; s[k, j] = np.linalg.solve(B.T @ (B * wt[:, None]) + pen, B.T @ (t * wt))
            if kind == 3: b /= np.exp(np.log(b).mean(0))
            lv = np.stack([[basis(X, Y, box[k]).mean(0) @ s[k, j] for j in range(3)] for k, (i, q, L, X, Y) in enumerate(Q)]); s[:, :, 0] -= lv.mean(0) - base
        Y_ = [cor(k) @ BACK.T for k in range(N)]; ck = test & (seen >= 3); S1, S2 = np.zeros((nc, 3)), np.zeros((nc, 3))
        for k in range(N): S1[Q[k][1]] += Y_[k]; S2[Q[k][1]] += Y_[k] ** 2
        n = np.maximum(seen, 1)[:, None]; sd = np.sqrt(np.maximum(S2 / n - (S1 / n) ** 2, 0) * n / np.maximum(n - 1, 1)); return dict(b=b, s=s, box=box, lo=lo, hi=hi), S1 / n @ TO.T, np.sqrt((sd[ck] ** 2).mean()), np.median(sd[ck].mean(1))
    for kind, t in enumerate(("the gains alone", "a level a photo", "and slopes", "and contrast, saturation")): e = solve(kind, ~test); print(f"{t}: at places left out, the photos differ by {e[2]:.2f} stops (typical place {e[3]:.2f})")
    t, M, *_ = solve(3, np.ones(nc, bool))
    off = np.zeros(3)
    if a.ground:
        g_ = np.load(f"{D}/tone.npz")["gain"].astype(float); e = np.concatenate([(fwd(inv(L @ BACK.T) * g_[i]) @ TO.T - M[q])[seen[q] >= 3] for i, q, L, X, Y in Q]); off = np.median(e, 0); t["s"][:, :, 0] += off; M += off; print(f"common level (brightness, red, blue) moved by {off.round(2)} stops to the painted ground's; its photos differ from it by {np.percentile(np.abs(e[:, 0] - off[0]), [50, 90]).round(2)} stops")
    if a.like:          # the common level: that of the scene as it is
        import visitor          # (as it is drawn, from straight above, and only where a point lies on top. The splats' own colours are brighter than the picture they make, for half-clear ones let dark ones behind them through: read from those, Pircas de Amaro's ground came out 0.6 stops too bright, like under a lamp)
        from near_middle import above
        M_ = 2 * min(a.reach, 40.) + 4; N_ = int(M_ / .05); im, sol, top = above(visitor.load(a.scene, a.like), (0, 0), M_, N_, heights=True); u, v = ((P[:, 0] + M_ / 2) / M_ * N_).astype(int), ((M_ / 2 - P[:, 1]) / M_ * N_).astype(int); h = (u >= 0) & (v >= 0) & (u < N_) & (v < N_); u, v = u.clip(0, N_ - 1), v.clip(0, N_ - 1); h &= (sol[v, u] > .9) & (np.abs(top[v, u] - P[:, 2]) < .25); k = np.clip(im[v, u] / np.maximum(sol[v, u], .5)[:, None] / 255, 0, 1); n = np.bincount(cell[h], minlength=nc); A = np.stack([np.bincount(cell[h], dec(k[h])[:, c_], nc) for c_ in range(3)], 1) / np.maximum(n, 1)[:, None]; w = (n > .5 * full) & (n >= 8) & (seen >= 3); e = fwd(A) @ TO.T - M; off = np.median(e[w], 0); t["s"][:, :, 0] += off; M += off; print(f"common level (brightness, red, blue) moved by {off.round(2)} stops to that of {os.path.basename(a.like)}; it differs from the evened-out photos by {np.percentile(np.abs(e[w] - off)[:, 0], [50, 90]).round(2)} stops from place to place")
    lv = np.stack([[basis(X, Y, t["box"][k]).mean(0) @ t["s"][k, j] for j in range(3)] for k, (i, q, L, X, Y) in enumerate(Q)])[:, 0]; print("most moved photos (stops, contrast, saturation):", ", ".join(f"{names[Q[k][0]][4:8]} {lv[k]:+.2f} x{t['b'][k, 0]:.2f} x{t['b'][k, 1:].mean():.2f}" for k in np.argsort(-np.abs(lv - np.median(lv)))[:10])); np.savez(a.out, odds=True, shift=BACK @ off, names=[names[q[0]] for q in Q], places=np.stack([np.bincount(cell, P[:, j], nc) for j in range(3)], 1) / full[:, None], light=M @ BACK.T, seen=seen, **t)

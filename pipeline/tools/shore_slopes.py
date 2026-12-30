"""shore_slopes.py   steep painted ground that no photo measured, as rock (used by shore_close.py, last)
The painted ground is a sheet seen from the middle: where it's steep a few rows of its picture cover many metres, so a cliff that no photo measured was a smooth brown wall or a row of streaks. Here it gets splats: on the sheet itself, where
visitors can see it, with the relief and the colours of measured steep rock, a piece at a time, the one whose rim goes best with what is there (quilt() in shore_tops.py). Drawn as a front view: bearing across, height up, one range of
distances at a time. Where two photos look through it, nothing. Made up, but for where the sheet stands. Its broad colours are those the painted ground has there, which came from the photos: only what is finer than a metre or two is the other
rock's. With that rock's own colours a brown slope got a bluish wall, with the white of the birds on it."""
import json, math
import cv2, numpy as np
from scipy import ndimage as ni
from scipy.spatial import cKDTree
from shore_tops import lay, quilt


def tone(app, name, small=8):          # the painted ground's colours at a place (red, green, blue), evened out: its picture made so many times smaller
    j = json.load(open(f"{app}/{name}.json")); rows, cols, inner = j["rows"] + 1 + j["inner"], j["columns"], j["inner"]; b = open(f"{app}/{name}_land.bin", "rb").read(); n = rows * cols; R = (j["near"] * np.exp(np.frombuffer(b[:4 * n], "<u2").reshape(rows, cols, 2)[..., 0] / 65535 * math.log(j["far"] / j["near"])))[inner:]
    at = 7 * n + 6 * j["photos"]; row = np.frombuffer(b[at:at + 2 * n], "<u2").reshape(rows, cols)[inner:] / 65535 if j.get("evenRows") else np.repeat(np.arange(rows - inner)[:, None] / j["rows"], cols, 1); T = cv2.imread(f"{app}/{name}_land.webp")[..., ::-1]; T = cv2.resize(T, None, fx=1 / small, fy=1 / small, interpolation=cv2.INTER_AREA).astype(np.float32); H, W = T.shape[:2]

    def of(x, y):
        r, c = np.hypot(x, y), (np.arctan2(x, y) % (2 * np.pi)) / (2 * np.pi) * cols; b_ = np.floor(c).astype(int) % cols; v = np.zeros(len(x)); o = np.argsort(b_, kind="stable")
        for q in np.split(o, np.flatnonzero(np.diff(b_[o])) + 1): v[q] = np.interp(r[q], R[:, b_[q[0]]], row[:, b_[q[0]]])
        u, v = c / cols * W - .5, (v * H - .5).clip(0, H - 1.001); u0, v0 = np.floor(u).astype(int), v.astype(int); fu, fv = (u - u0)[:, None], (v - v0)[:, None]; return (T[v0, u0 % W] * (1 - fu) + T[v0, (u0 + 1) % W] * fu) * (1 - fv) + (T[v0 + 1, u0 % W] * (1 - fu) + T[v0 + 1, (u0 + 1) % W] * fu) * fv
    return of


def seen(q, eyes, ground, steps=90):          # from how many of the places the ground leaves a place in view
    o = np.zeros(len(q), int)
    for e in eyes:
        ok = np.ones(len(q), bool)
        for t in np.linspace(.04, .985, steps):
            j = np.flatnonzero(ok)
            if not len(j): break
            s = e + (q[j] - e) * t; ok[j] = s[:, 2] > ground(s[:, 0], s[:, 1]) - .05
        o += ok
    return o


def steep(E, ground, have, eyes, near, reach, c=.5, angle=36, rise=1.1, least=4):          # cells of steep, dry ground with nothing measured on it that visitors see
    n = int(2 * reach / c); x = (np.arange(n) + .5) * c - reach; X, Y = np.meshgrid(x, x); Z = ground(X.ravel(), Y.ravel()).reshape(n, n).astype(np.float32); R = np.hypot(X, Y); over = Z - E.sea - X * E.lean[0] - Y * E.lean[1]
    gy, gx = np.gradient(cv2.GaussianBlur(Z, (0, 0), .6 / c), c); k = np.ones((2 * int(2.5 / c) + 1,) * 2, np.uint8); m = (np.hypot(gx, gy) > np.tan(np.radians(angle))) & (cv2.dilate(Z, k) - cv2.erode(Z, k) > rise) & (over > .3) & (R < reach) & (R > near + 3)
    y, x_ = np.nonzero(m); d = cKDTree(have).query(np.stack([X[m], Y[m], Z[m]], 1), distance_upper_bound=6, workers=6)[0]; free = np.zeros(m.shape, bool); free[y, x_] = d > .35 + .0015 * R[m]          # (what is really covered is seen in the front view below)
    free = cv2.morphologyEx(free.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    lab, k = ni.label(free, np.ones((3, 3))); area = ni.sum(np.sqrt(1 + gx ** 2 + gy ** 2) * free, lab, np.arange(k + 1)) * c * c; free &= area[lab] > least; q = np.stack([X[free], Y[free], Z[free] + .3], 1); s = np.zeros(m.shape, bool); s[free] = seen(q, eyes, ground) > 0
    return cv2.dilate(s.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, c


def slopes(P, S, K, N, E, ground, photos, eyes, near, reach, tint=None):          # points for it: where, spacing, colour, which way they face, how many photos show the place
    none = (np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, np.int16)); S0 = S.min(); lev = lambda v: S0 * 2 ** (np.round(np.log2(np.maximum(v / S0, 1)) * 2) / 2); space = lambda r: lev(S0 * np.maximum(r / 44, 1)); want, c = steep(E, ground, P, eyes, near, reach); n_ = len(want); is_ = lambda x, y: want[((y + reach) / c).astype(int).clip(0, n_ - 1), ((x + reach) / c).astype(int).clip(0, n_ - 1)]
    if want.sum() < 20: print("no steep ground without a measured point in sight"); return none
    rP, aP = np.hypot(P[:, 0], P[:, 1]), np.arctan2(P[:, 0], P[:, 1]) % (2 * np.pi); wall = np.abs(N[:, 2]) < .75; got = []; model = None
    def front(j, r_, px, A0, W, z0, H):          # points as seen from the middle: colour, how much nearer or farther than all round them, where there are any
        Zb, F = np.full((H, W), -1e9, np.float32), np.zeros((H, W, 4), np.float32); x = ((aP[j] - A0) % (2 * np.pi)) * r_ / px; y = (P[j, 2] - z0) / px; m = (x < W) & (y >= 0) & (y < H); j, x, y = j[m], x[m], y[m]; lay(x, y, -rP[j].astype(np.float32), np.concatenate([K[j], np.zeros((len(j), 1))], 1).astype(np.float32), np.maximum(.75 * S[j] / px, .5), Zb, F); V = Zb > -1e8; F[..., 3] = -Zb * V; b = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), .8 / px); w = np.maximum(b(V), 1e-3); rel = np.where(V, F[..., 3] - b(F[..., 3]) / w, 0); F[..., 3] = rel.clip(-.8, .8) * 120; return F, V, np.abs(rel) < .75, -Zb
    edges = near * 1.33 ** np.arange(12)
    for r0, r1 in zip(edges[:-1], edges[1:]):
        if r0 >= reach: break
        r_ = (r0 * r1) ** .5; px = max(float(space(np.array([r_]))[0]) / 1.4, .06); W = int(2 * np.pi * r_ / px); th = (np.arange(W) + .5) * px / r_; rr = np.arange(r0, min(r1, reach) + 1e-6, max(px * .6, .06)); G = np.stack([ground(q * np.sin(th), q * np.cos(th)) for q in rr]).astype(np.float32); on = np.stack([is_(q * np.sin(th), q * np.cos(th)) for q in rr]) & (G - (E.sea + rr[:, None] * (np.sin(th) * E.lean[0] + np.cos(th) * E.lean[1])) > .05)
        if on.sum() < 30: continue
        z0, z1 = G[on].min() - 3, G[on].max() + 3; H = int((z1 - z0) / px) // 2 * 2 + 2; B, U = np.full((H, W), 1e9, np.float32), np.zeros((H, W), bool); i, k = np.nonzero(on[:-1] & on[1:]); a_, b_ = G[i, k], G[i + 1, k]; m = b_ > a_ + 1e-4; i, k, a_, b_ = i[m], k[m], a_[m], b_[m]; v0, v1 = np.ceil((a_ - z0) / px - .5).astype(int), np.ceil((b_ - z0) / px - .5).astype(int); t = np.maximum(v1 - v0, 0); rep = np.repeat(np.arange(len(i)), t); v = np.arange(t.sum()) - np.repeat(np.cumsum(t) - t, t) + v0[rep]; ok = (v >= 0) & (v < H); rep, v = rep[ok], v[ok]
        if len(v) < 60: continue
        z = z0 + (v + .5) * px; f = ((z - a_[rep]) / (b_ - a_)[rep]).clip(0, 1); np.minimum.at(B, (v, k[rep]), (rr[i[rep]] + f * (rr[1] - rr[0])).astype(np.float32)); U = B < 1e8
        def fine(F, V):          # without its broad colours, and the brightest of what is left (birds' white, foam)
            if tint is None: return F
            w = cv2.GaussianBlur(V.astype(np.float32), (0, 0), 1.2 / px); F[..., :3] = np.where(V[..., None], (F[..., :3] - cv2.GaussianBlur(F[..., :3] * V[..., None], (0, 0), 1.2 / px) / np.maximum(w, 1e-3)[..., None]).clip(-60, 32) + 128, 0); return F
        # only the bearings there is something at, and beside each the measured rock that is there
        near_ = np.flatnonzero((rP > r0 / 1.15) & (rP < r1 * 1.15) & wall); F, V, src, D_ = front(near_, r_, px, 0., W, z0, H); full = cv2.boxFilter((V & (D_ < B + .5 + .003 * r_)).astype(np.float32), -1, (5, 5)) > .6; U &= ~full; V &= ~U; broad = cv2.GaussianBlur(F[..., :3] * V[..., None], (0, 0), .8 / px); held = cv2.GaussianBlur(V.astype(np.float32), (0, 0), .8 / px); F = fine(F, V); col = np.convolve(np.concatenate([U.any(0)] * 3).astype(float), np.ones(2 * int(12 / px) + 1), "same")[W:2 * W] > .5
        if model is None or model[0] != px:          # and to the right of it all the best measured steep rock of the scene, at the same size: where there is none beside it
            best = None
            for q0, q1 in ((near, 45), (45, 70), (70, 110), (110, 170)):
                j = np.flatnonzero((rP >= q0) & (rP < q1) & wall)
                if len(j) < 3000: continue
                q = (q0 * q1) ** .5; lo, hi = np.percentile(P[j, 2], [.5, 99.5]); h_ = int((hi - lo) / px) // 2 * 2 + 2; w_ = int(2 * np.pi * q / px); f_, v_, s_, _ = front(j, q, px, 0., w_, lo, h_); f_ = fine(f_, v_); bw, bh = min(max(int(14 / px), 60), w_ - 1), min(max(int(7 / px), 30), h_ - 1); full = cv2.boxFilter((v_ & s_).astype(np.float32), -1, (bw, bh), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT); full[h_ - bh:] = 0; full[:, w_ - bw:] = 0; y, x = np.unravel_index(full.argmax(), full.shape)
                if best is None or full[y, x] > best[0] + .03: best = (full[y, x], f_[y:y + bh, x:x + bw], v_[y:y + bh, x:x + bw], s_[y:y + bh, x:x + bw], q0)
            model = (px, best)
        F, V, src, U_, B_ = F[:, col], V[:, col], (src & V)[:, col], U[:, col], B[:, col]; cols = np.flatnonzero(col)
        if model[1] is not None:
            _, f_, v_, s_, _ = model[1]; h_, w_ = v_.shape; h2 = max(h_, H); pad = lambda a, h, w=0: np.pad(a, ((0, h - a.shape[0]), (0, w)) + ((0, 0),) * (a.ndim - 2)); gap_ = 24; F = np.concatenate([pad(F, h2, gap_), pad(f_, h2)], 1); V = np.concatenate([pad(V, h2, gap_), pad(v_, h2)], 1); src = np.concatenate([pad(src, h2, gap_), pad(s_ & v_, h2)], 1); U_ = np.concatenate([pad(U_, h2, gap_), np.zeros((h2, w_), bool)], 1)
        ev = lambda a, fill=0: np.pad(a, ((0, a.shape[0] % 2), (0, a.shape[1] % 2)) + ((0, 0),) * (a.ndim - 2)); F, V, src, U_ = map(ev, (F, V, src, U_)); q, done, used = quilt(F, V, U_, src, **({} if px < .2 else dict(s=8, step=5))); ok = (U_[:H, :len(cols)] & done[:H, :len(cols)])[:B_.shape[0]]; y, x = np.nonzero(ok)
        if not len(y): print(f"steep ground {r0:.0f} to {r1:.0f} m out: no measured rock to make it from"); continue
        rz = cv2.medianBlur((q[:H, :len(cols), 3] / 120).astype(np.float32), 5)[y, x]; edge = np.minimum(cv2.distanceTransform(np.pad(U_[:H, :len(cols)].astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1] * px / .8, 1)[y, x]; r = B_[y, x] + rz * edge - .05; t = th[cols[x]]; p = np.stack([r * np.sin(t), r * np.cos(t), z0 + (y + .5) * px], 1).astype(np.float64); k = q[y, x, :3].clip(0, 255)
        if tint is not None:          # the painted ground's colours, as bright as the photos have it (by what was measured within 30 m), and beside measured rock that rock's
            yy, xx = np.nonzero(U); at = np.stack([B[yy, xx] * np.sin(th[xx]), B[yy, xx] * np.cos(th[xx])], 1); j = np.flatnonzero((rP > r0 / 1.3) & (rP < r1 * 1.3)); j = j[np.random.default_rng(1).permutation(len(j))[:60000]]; j = j[(cKDTree(at[::7]).query(P[j, :2], distance_upper_bound=30)[0] < 30) & (np.abs(P[j, 2] - ground(P[j, 0], P[j, 1])) < .4 + .004 * rP[j])]; off, usual = (np.median(K[j] - tint(P[j, 0], P[j, 1]), 0).clip(-30, 30), np.median(K[j], 0)) if len(j) > 300 else (np.zeros(3), np.full(3, 255.))          # (measured right on the painted ground: a rock over it has another colour than what is painted behind it. What is painted darker than that rock usually is stays as it is: a hillside in shade, 160 m off Pircas de Amaro, went black)
            m_ = np.zeros((H, W, 3), np.float32); have_ = tint(at[:, 0], at[:, 1]); m_[yy, xx] = np.maximum(have_ + off, np.minimum(have_, usual)); b = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), 1.2 / px); m_ = b(m_) / np.maximum(b(U), 1e-3)[..., None]; w = (held * 2).clip(0, 1)[..., None] * .75; m_ = m_ * (1 - w) + broad / np.maximum(held, 1e-3)[..., None] * w; k = (k - 128 + m_[y, cols[x]]).clip(0, 255); print(f"  the photos have it {off.round().astype(int)} brighter there than the painted ground; its colour {m_[y, cols[x]].mean(0).round().astype(int)}")
        bad, shown = photos(p); ok = bad < 2; g = .35; nx = (ground(p[:, 0] + g, p[:, 1]) - ground(p[:, 0] - g, p[:, 1])) / 2 / g; ny = (ground(p[:, 0], p[:, 1] + g) - ground(p[:, 0], p[:, 1] - g)) / 2 / g; nn = np.stack([-nx, -ny, np.ones(len(p))], 1); nn /= np.linalg.norm(nn, axis=1, keepdims=True); p, k, nn, shown = p[ok], k[ok], nn[ok], shown[ok]
        if not len(p): continue
        side = space(np.hypot(p[:, 0], p[:, 1])); key = np.concatenate([np.floor(p / side[:, None]).astype(np.int64), np.round(np.log2(side / S0) * 2).astype(np.int64)[:, None]], 1); _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); mean = lambda v: np.stack([np.bincount(inv, v[:, t]) for t in range(3)], 1) / cnt[:, None]; nm = mean(nn); got.append((mean(p), np.bincount(inv, side) / cnt, mean(k), nm / np.linalg.norm(nm, axis=1, keepdims=True), (np.bincount(inv, shown) / cnt).astype(np.int16))); print(f"steep ground {r0:.0f} to {r1:.0f} m out that no photo measured: {U.sum() * px * px:.0f} m2 as seen from the middle, in {used} pieces of measured rock; {np.mean(~ok):.0%} left open: photos look through; {len(got[-1][0]):,} points", flush=True)
    return tuple(np.concatenate([q[k] for q in got]) for k in range(5)) if got else none


def dress(q, side, nn, P, S, K, N, most=.6):          # made-up upright walls (faces() in shore_close.py) get the look of measured rock: per direction they face, a picture of them as seen from in front, filled from measured rock beside them that faces the same way, or from the scene's best. Before, each 2 m got one place's colours, some of them flat grey: smooth walls
    out, col = q.copy(), np.zeros((len(q), 3)); done_ = np.zeros(len(q), bool); wall = np.abs(N[:, 2]) < .75; Pw, Sw, Kw, Nw = P[wall], S[wall], K[wall], N[wall]
    if len(Pw) < 3000: return out, None
    az, aw = np.arctan2(nn[:, 0], nn[:, 1]), np.arctan2(Nw[:, 0], Nw[:, 1]); tr = cKDTree(Pw[:, :2]); turn = lambda a, b: np.abs((a - b + np.pi) % (2 * np.pi) - np.pi); lev = np.round(np.log2(side / side.min()) * 2).astype(int); used = 0
    def picture(j, d, px, h0, W, z0, H):          # measured points j as seen by someone who looks at a wall facing d
        t = Pw[j, 0] * np.sin(d) + Pw[j, 1] * np.cos(d); x, y = (-Pw[j, 0] * np.cos(d) + Pw[j, 1] * np.sin(d) - h0) / px, (Pw[j, 2] - z0) / px; m = (x >= 0) & (x < W) & (y >= 0) & (y < H); j, x, y, t = j[m], x[m], y[m], t[m]; Z, F = np.full((H, W), -1e9, np.float32), np.zeros((H, W, 4), np.float32); lay(x, y, t.astype(np.float32), np.concatenate([Kw[j], np.zeros((len(j), 1))], 1).astype(np.float32), np.maximum(.75 * Sw[j] / px, .5), Z, F); V = Z > -1e8; T = np.where(V, Z, 0); b = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), .8 / px); rel = np.where(V, T - b(T) / np.maximum(b(V), 1e-3), 0); F[..., 3] = rel.clip(-.8, .8) * 120; return F, V, V & (np.abs(rel) < .75)
    models = {}
    def model(px):          # the scene's best measured walls at this size, from three places, one beside the other
        if px in models: return models[px]
        L_ = []; key = np.floor(Pw[:, :2] / 16).astype(int); u, inv, n = np.unique(key, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel()
        for c in np.argsort(-np.bincount(inv, Sw ** 2))[:14]:
            j = np.flatnonzero(inv == c); d = np.arctan2(Nw[j, 0].mean(), Nw[j, 1].mean()); j = j[turn(aw[j], d) < 1.05]
            if len(j) < 1500: continue
            h = -Pw[j, 0] * np.cos(d) + Pw[j, 1] * np.sin(d); z0 = np.percentile(Pw[j, 2], 1); W, H = int((h.max() - h.min()) / px) + 1, int((np.percentile(Pw[j, 2], 99) - z0) / px) + 1; bw, bh = min(max(int(9 / px), 44), W), min(max(int(6 / px), 30), H)
            if bw < 30 or bh < 24: continue
            F, V, ok = picture(j, d, px, h.min(), W, z0, H); f = cv2.boxFilter(ok.astype(np.float32), -1, (bw, bh), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT); f[H - bh + 1:] = 0; f[:, W - bw + 1:] = 0; y, x = np.unravel_index(f.argmax(), f.shape); w = (slice(y, y + bh), slice(x, x + bw)); g = F[w][..., :3].mean(2); g = g - cv2.GaussianBlur(g, (0, 0), 6); L_.append((f[y, x] * min(g[V[w]].std() / 9., 1.), F[w], V[w], ok[w]))
        L_.sort(key=lambda v: -v[0]); models[px] = [v[1:] for v in L_[:3]]; return models[px]
    for l in np.unique(lev):
        for b_ in range(8):
            d = b_ * np.pi / 4; i = np.flatnonzero((lev == l) & (turn(az, d) <= np.pi / 8 + 1e-9) & ~done_)
            if not len(i): continue
            px = float(round(side[i].mean() / 1.2, 4)); j = np.unique(np.concatenate([np.asarray(v, int) for v in tr.query_ball_point(np.unique(np.round(q[i, :2] / 3), axis=0) * 3, 9., workers=6)] + [np.zeros(0, int)])); j = j[turn(aw[j], d) < 1.05]; hq = -q[i, 0] * np.cos(d) + q[i, 1] * np.sin(d); o = np.argsort(hq); cut = np.flatnonzero(np.diff(hq[o]) > 24) + 1
            for g in np.split(o, cut):          # stretches far from each other: a picture each
                k = i[g]; h0, z0 = hq[g].min() - 6, q[k, 2].min() - 3; W, H = int((hq[g].max() + 6 - h0) / px) // 2 * 2 + 2, int((q[k, 2].max() + 4 - z0) / px) // 2 * 2 + 2; F, V, ok = picture(j, d, px, h0, W, z0, H); x, y = ((hq[g] - h0) / px).astype(int), ((q[k, 2] - z0) / px).astype(int); U = np.zeros((H, W), np.uint8); U[y, x] = 1; U = cv2.morphologyEx(U, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0; V = V & ~U; ok = ok & ~U
                for f_, v_, s_ in model(px):
                    h2 = max(F.shape[0], f_.shape[0]); h2 += h2 % 2; pad = lambda a, w: np.pad(a, ((0, h2 - a.shape[0]), (0, w)) + ((0, 0),) * (a.ndim - 2)); w1 = 24 + (F.shape[1] % 2); w2 = f_.shape[1] % 2; F = np.concatenate([pad(F, w1), pad(f_, w2)], 1); V = np.concatenate([pad(V, w1), pad(v_, w2)], 1); ok = np.concatenate([pad(ok, w1), pad(s_, w2)], 1); U = np.concatenate([pad(U, w1), np.zeros((h2, f_.shape[1] + w2), bool)], 1)
                c_, dn, n = quilt(F, V, U, ok, **({} if px < .2 else dict(s=8, step=5))); used += n; m = dn[y, x]; edge = np.minimum(cv2.distanceTransform(np.pad(U.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1] * px / .8, 1); rz = (cv2.medianBlur((c_[..., 3] / 120).astype(np.float32), 5) * edge).clip(-most, most)[y, x]; k_ = k[m]; col[k_] = c_[y, x, :3][m].clip(0, 255); out[k_, 0] += rz[m] * np.sin(d); out[k_, 1] += rz[m] * np.cos(d); done_[k_] = True
    if not done_.any(): return out, None
    left = np.flatnonzero(~done_)
    if len(left):          # small gaps from the dressed ones beside them; the rest, where no measured rock near by faces their way (a low edge far out), from what was measured right round them, two of the nearest thirty at random
        n_ = min(3, done_.sum()); d, j = cKDTree(q[done_]).query(q[left], k=n_, workers=6); col[left] = col[done_][j.reshape(len(left), -1)].mean(1); far = left[d.reshape(len(left), -1)[:, -1] > 3 * side[left]]          # (all of them from the nearest dressed ones, however far: over six thousand points on Ña María's far hills had the colour of the same three, slabs of flat beige)
        if len(far): n_ = min(30, len(P)); j = cKDTree(P).query(q[far], k=n_, workers=6)[1].reshape(len(far), -1); col[far] = K[np.take_along_axis(j, np.random.default_rng(6).integers(0, n_, (len(far), 2)), 1)].mean(1); print(f"  {len(far):,} points of upright faces that no measured rock near by could dress: from the ground and rock right round them", flush=True)
    print(f"  dressed with {used:,} pieces of measured rock that face the same way", flush=True); return out, col

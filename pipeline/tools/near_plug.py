"""near_plug.py <scene> <live.splat> <new.splat> <painted land's version> <out.npz> [--pic out.jpg] [--add <in.splat>,<out.splat>[,<at most>] ...] [--again]
Small holes in dark faces of the new near ground. A shaded overhang or the inside of a wall is measured with gaps of 5 to 25 cm; behind them the model is hollow, so sunlit ground 10 or 20 m farther off shines through as pale specks (the rock face
behind Pirca 1 of Caleta Ardiles, 28 Dec 2026). The photos' own places don't show it well: near_better.py compares broader cells. Here both models are drawn from --views places a visitor can really take (near_keep.stands). A hole is a speck
that is lighter than --dark in the new model and lies far behind the dark even surface round it, or shows nothing at all, where the live model is dark and closed: live is the witness that it isn't a real gap between two stones.
Each is closed with opaque discs --back metres behind the surface round it (a plane through that), in the colour of that surface's darkest third (its average came out as pale hatching in a black corner). A disc that would stand before something light in any other view stays out. The discs are made up, as shade is.
--add puts them into a file (with a number, as many of its least visible splats go out as it takes to stay under it), --again takes them from <out.npz>. LOOK at the picture: live, new, closed. About a minute, 6 GB, no graphics chip."""
import argparse, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor, near_keep, near_middle
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "live", "new", "land", "out")]; ap.add_argument("--views", type=int, default=150); ap.add_argument("--dark", type=float, default=45); ap.add_argument("--lighter", type=float, default=10); ap.add_argument("--wide", type=float, default=.6); ap.add_argument("--back", type=float, default=.05); ap.add_argument("--step", type=float, default=.02)
ap.add_argument("--pic"); ap.add_argument("--add", action="append", default=[]); ap.add_argument("--again", action="store_true"); a = ap.parse_args(); t0 = time.time(); W, H, B = 1120, 630, 6; near_keep.numba.set_num_threads(B); lum = np.array([.3, .59, .11], np.float32)


def holes(q, I1, D1, I0, D0, R, t, fl):          # one view's: places, normals, sizes, colours, which hole
    l1, l0 = I1 @ lum, I0 @ lum; m = ((l0 < a.dark) & (D0 > 0) & (l1 > l0 + a.lighter) & ((D1 <= 0) | (D1 > D0 + .5))).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), connectivity=8); out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 5 or max(w, h) > 110: continue
        x0, x1, y0, y1 = max(x - 12, 0), min(x + w + 12, W), max(y - 12, 0), min(y + h + 12, H); c = (lab[y0:y1, x0:x1] == i).astype(np.uint8); v, u = np.mgrid[y0:y1, x0:x1].astype(float) + .5; d, l = D1[y0:y1, x0:x1], l1[y0:y1, x0:x1]; ring = (cv2.dilate(c, np.ones((21, 21), np.uint8)) > 0) & (cv2.dilate(c, np.ones((5, 5), np.uint8)) == 0); on = ring & (d > 0) & (l < a.dark + 15)
        if on.sum() < .55 * ring.sum() or on.sum() < 30: continue
        A = np.stack([u - W / 2, v - H / 2, np.ones_like(u)], -1); k = on & (np.abs(d - np.median(d[on])) < .15 * np.median(d[on]))          # (a plane's 1 / distance is even across the picture)
        for _ in range(4):
            if k.sum() < 20: break
            f = np.linalg.lstsq(A[k], 1 / d[k], rcond=None)[0]; p = 1 / np.maximum(A @ f, 1e-3); k = on & (np.abs(d - p) < .12 + .01 * p)
        if k.sum() < max(20, .5 * ring.sum()): continue
        s = (cv2.dilate(c, np.ones((5, 5), np.uint8)) > 0) & ((d <= 0) | (d > p + .25)); at = p[c > 0]
        if s.sum() < .5 * c.sum() or at.min() < .8 or at.max() > 30 or max(w, h) * np.median(at) / fl > a.wide: continue
        z = p[s] + a.back; P = (np.stack([(u[s] - W / 2) / fl * z, (v[s] - H / 2) / fl * z, z], 1) - t) @ R; N = np.array([f[0] * fl, f[1] * fl, f[2]]); N = -(N / np.linalg.norm(N)) @ R; out.append((P, np.tile(N, (len(P), 1)), p[s] / fl, np.tile(I1[y0:y1, x0:x1][k][np.argsort(l[k])[: max(5, int(.3 * k.sum()))]].mean(0), (len(P), 1)), (q, x + w // 2, y + h // 2, max(w, h), float(np.median(l[c > 0])), float(np.median(at)))))
    return out


def discs(S, P, N, s, col):          # in the file's own form
    kf = .8 / S["cfg"]["diameter"]; hd = math.radians(S["cfg"]["heading"]); Rv = np.array([[math.cos(hd), 0, math.sin(hd)], [0, 1, 0], [-math.sin(hd), 0, math.cos(hd)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]); n = N @ Rv.T; q4 = np.stack([1 + n[:, 2], -n[:, 1], n[:, 0], np.zeros(len(n))], 1); bad = n[:, 2] < -.999; q4[bad] = [0, 1, 0, 0]; q4 /= np.linalg.norm(q4, axis=1, keepdims=True)
    b = np.zeros((len(P), 32), np.uint8); b[:, :12] = np.ascontiguousarray((P @ Rv.T * kf).astype("<f4")).view(np.uint8).reshape(-1, 12); b[:, 12:24] = np.ascontiguousarray((np.stack([s, s, s * .2], 1) * kf).astype("<f4")).view(np.uint8).reshape(-1, 12); b[:, 24:27] = (col + np.random.default_rng(1).normal(0, 1.5, (len(P), 1))).clip(0, 255); b[:, 27] = 255; b[:, 28:32] = (q4 * 128 + 128).round().clip(0, 255); return b


if not a.again:
    g, h = visitor.load(a.scene, a.live), visitor.load(a.scene, a.new); land = near_middle.painted(f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.land}"); V = near_keep.stands(h, a.views, visitor.limits(a.scene), seed=5, land=land); cam = [visitor.camera(e, t, W, H) for e, t in V]; fl = cam[0][2]; G = []
    for s, f in ((h, a.new), (g, a.live)): k = (np.linalg.norm(s["enu"], axis=1) < 70) & (s["opacity"] > .02); G.append([s["enu"][k], s["cov6"][k], s["opacity"][k], s["rgb"][k].astype(np.float32), visitor.fades(a.scene, f)])
    def draw(S, js, back=(205, 205, 205)): I, D = np.zeros((len(js), H, W, 3), np.float32), np.zeros((len(js), H, W), np.float32); near_keep.pictures(*S[:4], np.ascontiguousarray([cam[j][0] for j in js]), np.ascontiguousarray([cam[j][1] for j in js]), fl, W / 2, H / 2, W, H, np.array(back, np.float32), I, D, S[4]); return I, D
    found, keep = [], []
    with ThreadPoolExecutor(B) as ex:
        for b in range(0, len(V), B):
            js = list(range(b, min(b + B, len(V)))); (I1, D1), (I0, D0) = draw(G[0], js), draw(G[1], js); keep += [((I0[t] @ lum).astype(np.uint8), D1[t].astype(np.float16)) for t in range(len(js))]
            for o in ex.map(lambda t: holes(js[t], I1[t], D1[t], I0[t], D0[t], cam[js[t]][0], cam[js[t]][1], fl), range(len(js))): found += o
    print(f"{len(V)} visitors' views, {sum(len({o[4][0] for o in found if o[4][0] == j}) for j in range(len(V)))} of them with holes, {len(found)} specks in all; {time.time() - t0:.0f} s", flush=True)
    if not found: np.savez(a.out, b=np.zeros((0, 32), np.uint8)); print("nothing to close"); sys.exit()
    P, N, s, col = (np.concatenate([o[i] for o in found]) for i in range(4)); of = np.repeat(np.arange(len(found)), [len(o[0]) for o in found]); o = np.argsort(s, kind="stable"); key = np.floor(P[o] / a.step).astype(np.int64) @ [1, 1 << 20, 1 << 40]; o = o[np.unique(key, return_index=True)[1]]; P, N, s, col, of = P[o], N[o], np.maximum(s[o], a.step) * .8, col[o], of[o]; bad = np.zeros(len(P), int)
    for j, (l0, D1) in enumerate(keep):          # one that would stand before something light in another view
        X = P @ cam[j][0].T + cam[j][1]; z = np.maximum(X[:, 2], .1); u, v = (fl * X[:, 0] / z + W / 2).astype(int), (fl * X[:, 1] / z + H / 2).astype(int); k = np.flatnonzero((X[:, 2] > .3) & (u > 0) & (v > 0) & (u < W - 1) & (v < H - 1)); d = D1[v[k], u[k]].astype(np.float32); bad[k] += ((d <= 0) | (z[k] < d - .04)) & (l0[v[k], u[k]] > a.dark + 12)
    ok = bad < 2; print(f"{len(P):,} discs, {int((~ok).sum()):,} of them would hide something light: out"); P, N, s, col, of = P[ok], N[ok], s[ok], col[ok], of[ok]; b_ = discs(h, P, N, s, col); np.savez_compressed(a.out, b=b_, P=P.astype(np.float32))
    cell = np.unique(np.floor(P / .5).astype(int), axis=0, return_counts=True); o = np.argsort(-cell[1])[:14]; print("where: " + "; ".join(f"{(c + .5)[0] * .5:.1f},{(c + .5)[1] * .5:.1f},{(c + .5)[2] * .5:.1f} ({n})" for c, n in zip(cell[0][o].astype(float), cell[1][o])))
Z = np.load(a.out)["b"]
for q in a.add:
    f, o, *most = q.split(","); b = np.fromfile(f, np.uint8).reshape(-1, 32); out = len(b) + len(Z) - int(most[0]) if most and len(Z) else 0
    if out > 0: S = visitor.load(a.scene, f); w = np.sort(S["sig"], 1); size = w[:, 1] * w[:, 2] * S["opacity"] / np.maximum(np.linalg.norm(S["enu"], axis=1), 12) ** 2; k = np.ones(len(b), bool); k[np.argpartition(size, out)[:out]] = False; b = b[k]
    np.concatenate([b, Z]).tofile(o + ".new"); os.replace(o + ".new", o); print(f"{o}: {len(Z):,} added" + (f", {out:,} of its smallest out" if out > 0 else "") + f" -> {len(b) + len(Z):,}")
if a.pic and not a.again:          # the plainest ones, each place once: live, new, closed
    kf = .8 / h["cfg"]["diameter"]; big = sorted(found, key=lambda o: -(o[4][4] - 15) * o[4][3]); seen, rows = [], []
    from scipy.spatial import cKDTree
    full = [np.concatenate([G[0][0], P.astype(G[0][0].dtype)]), None, np.concatenate([G[0][2], np.ones(len(P), G[0][2].dtype)]), np.concatenate([G[0][3], col.astype(np.float32)]), G[0][4]]; c6 = (s ** 2)[:, None, None] * (np.eye(3) - .96 * N[:, :, None] * N[:, None, :]); full[1] = np.concatenate([G[0][1], np.stack([c6[:, 0, 0], c6[:, 0, 1], c6[:, 0, 2], c6[:, 1, 1], c6[:, 1, 2], c6[:, 2, 2]], 1).astype(G[0][1].dtype)])
    for o in big:
        c = o[0].mean(0)
        if any(np.linalg.norm(c - q) < .8 for q in seen): continue
        seen.append(c); j, x, y, w, *_ = o[4]; r = max(70, int(1.6 * w)); x0, y0 = min(max(x - int(1.5 * r), 0), W - 3 * r), min(max(y - r, 0), H - 2 * r); row = [cv2.resize(draw(S, [j])[0][0][y0:y0 + 2 * r, x0:x0 + 3 * r], (540, 360), interpolation=cv2.INTER_CUBIC) for S in (G[1], G[0], full)]; row = np.ascontiguousarray((np.hstack(row) * 1.35).clip(0, 255).astype(np.uint8)); cv2.putText(row, f"{c[0]:.1f},{c[1]:.1f},{c[2]:.1f}  from {o[4][5]:.1f} m", (8, 350), 0, .6, (255, 200, 60), 2); rows.append(row); print(f"  row {len(rows)}: {c[0]:.1f},{c[1]:.1f},{c[2]:.1f}, {o[4][3]} pixels wide, from " + ",".join(f"{v:.1f}" for v in V[j][0]) + ">" + ",".join(f"{v:.1f}" for v in V[j][1]) + f" at {x / W:.2f},{y / H:.2f}")
        if len(rows) == 8: break
    cv2.imwrite(a.pic, np.vstack(rows)[..., ::-1], [1, 90]); print(f"LOOK at {a.pic}: live, new, closed; {len(rows)} places, brightened")
print(f"{time.time() - t0:.0f} s")

"""pits.py <scene> <whole.splat> <thinned.splat>[,another] [--reach 17] [--pic out.jpg] [--px .004]
What thinning took from the near ground, looked at like with a scanner: whole and thinned drawn from straight above and from eight sides, 35 degrees up, without perspective, in tiles at --px metres a pixel, the whole one twice as fine, faded, and averaged, the thinned ones as the app draws them, each file faded or plain as it is there (visitor.fades; near_keep.py's own scan has other sides).
By distance from the middle: how much of the area differs by more than 12 and 25 grey levels, over blocks of 3 cm. The picture: the worst tiles' worst places (60 cm wide), whole, then each thinned one."""
import argparse, os, sys, time
sys.path.insert(0, os.path.expanduser("~/datasets/pircas-work/tools")); sys.argv, av = [sys.argv[0]] + sys.argv[1:], sys.argv[1:]
import numpy as np, cv2, numba, visitor, importlib.util as U
src = open(os.path.expanduser("~/datasets/pircas-work/tools/near_keep.py")).read().split('if __name__ == "__main__":')[0].split("ap = argparse.ArgumentParser()"); ns = {"__file__": os.path.expanduser("~/datasets/pircas-work/tools/near_keep.py"), "__name__": "near_keep_part"}
import types; body = src[0] + "\n" + "\n@numba.njit" + src[1].split("\n@numba.njit", 1)[1]; m = types.ModuleType("near_keep_part"); m.__file__ = ns["__file__"]
import tempfile; d = tempfile.mkdtemp(); open(d + "/near_keep_part.py", "w").write(body.replace('os.path.dirname(os.path.abspath(__file__))', repr(os.path.expanduser("~/datasets/pircas-work/tools")))); sys.path.insert(0, d); import near_keep_part as nk, near_refit as nr
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "whole", "thin")]; ap.add_argument("--reach", type=float, default=17); ap.add_argument("--pic"); ap.add_argument("--plain", action="store_true", help="as the app draws it with landmarks.json's plainBlur"); ap.add_argument("--px", type=float, default=.004); ap.add_argument("--threads", type=int, default=8); a = ap.parse_args(av); t0 = time.time(); numba.set_num_threads(a.threads)
back = np.array([115, 150, 172], np.float32); F = [a.whole] + a.thin.split(","); G = [visitor.load(a.scene, f) for f in F]; FD = [not a.plain and (k == 0 or visitor.fades(a.scene, f)) for k, f in enumerate(F)]; N = 1500; cell = max(4, int(round(.03 / a.px))); R = a.reach
def cut(g): r = np.hypot(g["enu"][:, 0], g["enu"][:, 1]); k = r < R + 12; return {q: g[q][k] for q in ("enu", "cov6", "opacity", "rgb")}
G = [cut(g) for g in G]; e = G[0]["enu"][(G[0]["opacity"] > .5) & (np.hypot(*G[0]["enu"][:, :2].T) < R)]; V = []
for az, el in [(0, 90)] + [(q + 11, 35) for q in range(0, 360, 45)]:
    az, el = np.radians(az), np.radians(el); f = -np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)]); r = np.cross(f, [0, 0, 1.]) if el < 1.5 else np.array([1., 0, 0]); r /= np.linalg.norm(r); M = np.ascontiguousarray(np.stack([r, -np.cross(r, f), f])); s = N * a.px; q = np.floor(e @ M[:2].T / s).astype(int); u, c = np.unique(q, axis=0, return_counts=True); V += [(M, np.array([-(x + .5) * s, -(y + .5) * s, 3000.])) for (x, y), k in zip(u, c) if k > 400]
print(f"{len(V)} tiles of {N * a.px:.0f} m"); D = [[] for _ in F[1:]]; RR = []; best = []
bl = lambda i: i[:N // cell * cell, :N // cell * cell].reshape(N // cell, cell, N // cell, cell, -1).mean((1, 3))
for k in range(0, len(V), a.threads):
    v = V[k:k + a.threads]; Rs, ts = np.ascontiguousarray([q[0] for q in v]), np.ascontiguousarray([q[1] for q in v]); P = []
    for i_, g in enumerate(G):
        s = nr.FIELD(g, slice(None)); I, Z = np.zeros((len(v), N, N, 3), np.float32), np.zeros((len(v), N, N), np.float32)
        if i_ == 0: nk.pictures(*s, Rs, ts, 3000 / a.px, N / 2, N / 2, N, N, back, I, Z, FD[0])          # (for the depths)
        o = nr.aims(s, [(*q, 3000 / a.px, N / 2, N / 2, 1.9 * nr.METRE * 3000 / a.px) for q in v], N, N, FD[i_], a.threads, fine=2 if i_ == 0 else 1); P.append((o[..., :3] + o[..., 3:] / 255. * back, Z))
    for q in range(len(v)):
        z = P[0][1][q][cell // 2::cell, cell // 2::cell][:N // cell, :N // cell]; yy, xx = np.mgrid[0:N // cell, 0:N // cell]; c = np.stack([((xx + .5) * cell - N / 2) * a.px, ((yy + .5) * cell - N / 2) * a.px, z], -1) - v[q][1]; p = c @ v[q][0]; r = np.hypot(p[..., 0], p[..., 1]); ok = (z > 0) & (r < R); RR.append(r[ok]); w = bl(P[0][0][q])
        for j in range(1, len(F)): dd = np.abs(bl(P[j][0][q]) - w).mean(-1); D[j - 1].append(dd[ok]); dd = np.where(ok, dd, 0); i = int(cv2.blur(dd.astype(np.float32), (3, 3)).argmax()) if j == 1 else 0; best += [(float(cv2.blur(dd.astype(np.float32), (3, 3)).max()), p[i // (N // cell), i % (N // cell)], i, [P[t][0][q].copy() for t in range(len(F))])] if j == 1 else []
    best = sorted(best, key=lambda b: -b[0])[:12]
RR = np.concatenate(RR)
for j, f in enumerate(F[1:]):
    d = np.concatenate(D[j]); print(os.path.basename(f) + ": " + f"{d.mean():.2f} grey levels on average; over 12: {(d > 12).mean():.2%}, over 25: {(d > 25).mean():.3%}; by metres from the middle, over 12 / over 25: " + "; ".join(f"{p}-{q} {(d[k] > 12).mean():.2%} / {(d[k] > 25).mean():.3%}" for p, q in ((0, 4), (4, 8), (8, 12), (12, 17), (17, 25)) for k in [(RR >= p) & (RR < q)] if k.any()))
if a.pic:
    im = []
    for b, p, i, ps in best: h = int(.3 / a.px); y, x = int(np.clip((i // (N // cell) + .5) * cell, h, N - h)), int(np.clip((i % (N // cell) + .5) * cell, h, N - h)); im.append(np.hstack([cv2.resize(q[y - h * 3 // 4:y + h * 3 // 4, x - h:x + h][..., ::-1], (320, 240), interpolation=cv2.INTER_CUBIC) for q in ps]).clip(0, 255).astype(np.uint8)); cv2.putText(im[-1], f"{p[0]:.1f},{p[1]:.1f},{p[2]:.1f}", (6, 18), 0, .5, (0, 255, 255), 1)
    w = 2 if len(F) > 2 else 3; im += [np.zeros_like(im[0])] * (-len(im) % w); cv2.imwrite(a.pic, np.vstack([np.hstack(im[k:k + w]) for k in range(0, len(im), w)]).clip(0, 255).astype(np.uint8), [1, 90])
print(f"{time.time() - t0:.0f} s")

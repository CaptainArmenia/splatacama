"""painted_hills.py <scene> [<splats version>] [--land <version>] [--out checks/hills/<site>.jpg]     which hills, rocks and cliffs round a scene are still only painted on the sheet of land
painted_hills.py --all [--jobs 2]                                                                      the live version of every scene, one line each

A hill that is only painted looks smooth and synthetic from beside the pirca: streaks down its sides, grey curtains where the photo's line of sight ends. The owner found Ña María's (29 Dec 2026).
Nobody had looked, because the step that makes splats of them (shore_rocks.py) was down in the playbook for scenes by the sea. This finds them by itself, in seconds, with the processor alone.

From nine places where a visitor can stand (the middle, and eight on the circle the camera keeps to), at eye height and from 6 m up, it looks along 720 bearings out to 450 m: what is seen of slopes and rocks from 24 m on, how much of it is
splats, and how much is the painted sheet. In degrees: how high the painted slopes stand in a visitor's picture, on average all round (a hill 6 m high, 50 m off, is 7 degrees high and some 8 wide). Then the places, the largest in the picture
first, each with how many photos show it, and which, nearest first: from three photos on it can be measured, so it should be splats (LOOK). What one or two show can't be matched, but the picture is there: a depth model tied to what is
measured round it gives the distances (one_depth.py, one_splats.py). What no photo shows is made up, painted or not."""
import argparse, json, multiprocessing as mp, os, sys, time
from concurrent import futures
os.environ.setdefault("NUMBA_NUM_THREADS", "3"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numba, numpy as np, visitor, near_middle, scene_check
from scipy import ndimage as nd
A = f"{visitor.WORK}/env2/app"; H, C = 460., .5; N = int(2 * H / C); NEAR, FAR, STEEP = 24., 450., .25


@numba.njit(parallel=True, cache=True)
def look(eyes, P, S, G, H, C, near, far, steep, nb):          # P painted heights, S the splats' top (-1e9 none), G how steep the land is there: per bearing, degrees of slope seen as splats and as paint; and where the paint was seen
    n = len(eyes); out = np.zeros((n, nb, 2)); m = P.shape[0]; at = np.zeros((n, m, m), np.float32)
    for i in numba.prange(n):
        ex, ey, ez = eyes[i]
        for b in range(nb):
            sx, sy = np.sin(2 * np.pi * b / nb), np.cos(2 * np.pi * b / nb); top = -1.5; d = 2.
            while d < far:
                x, y = ex + d * sx, ey + d * sy; c, r = int((x + H) / C), int((y + H) / C); d_ = d; d += max(.4, .004 * d)
                if c < 0 or r < 0 or c >= m or r >= m: break
                ap = np.arctan2(P[r, c] - ez, d_); as_ = np.arctan2(S[r, c] - ez, d_) if S[r, c] > -1e8 else -9.; a = max(ap, as_)
                if a <= top: continue
                if np.hypot(x, y) > near and G[r, c] > steep:
                    s = max(0., min(as_, a) - top) if as_ > top else 0.; p = a - top - s; out[i, b, 0] += s; out[i, b, 1] += p
                    if p > 0: at[i, r, c] += p
                top = a
    return np.degrees(out), at


def photos(scene, X):          # how many photos have the point in their frame with nothing of the sheet before it is asked by the caller; here only the frame and a distance of 250 m
    z = np.load(f"{visitor.WORK}/env2/{scene}/cameras.npz", allow_pickle=True); q = (X[None] - z["C"][:, None]) @ np.transpose(z["R"], (0, 2, 1)) if z["R"].ndim == 3 else None; o = z["orig"]; f, cx, cy = o[:, 0:1], o[:, 2:3], o[:, 3:4]
    d = q[..., 2]; u, v = f * q[..., 0] / np.maximum(d, .1) + cx, f * q[..., 1] / np.maximum(d, .1) + cy; return (d > 1) & (d < 250) & (u > 0) & (v > 0) & (u < 2 * cx) & (v < 2 * cy), z["C"], [os.path.splitext(str(n))[0].split("_")[-1] for n in z["names"]]


def measure(scene, splats, land):
    site = visitor.site(scene); h = near_middle.painted(A, f"{site}_land_{land}"); x = (np.arange(N) + .5) * C - H; X, Y = np.meshgrid(x, x); P = h(X.ravel(), Y.ravel()).reshape(N, N).astype(np.float32)
    g = visitor.load(scene, f"{A}/{site}_land_{splats}.splat"); e = g["enu"]; k = (g["opacity"] > .4) & (np.abs(e[:, :2]).max(1) < H - 3); e, s = e[k], np.sort(g["sig"][k], 1)[:, 1]; q = ((e[:, :2] + H) / C).astype(np.int64); S = np.full(N * N, -1e9, np.float32); n_ = np.zeros(N * N, np.int32); i = q[:, 1] * N + q[:, 0]; np.maximum.at(S, i, (e[:, 2] + .5 * s).astype(np.float32)); np.add.at(n_, i, 1); S = S.reshape(N, N)
    r = np.hypot(X, Y); wide = nd.grey_dilation(S, size=3); S = np.where((S < -1e8) & (r > 60), wide, S); wide = nd.grey_dilation(S, size=3); S = np.where((S < -1e8) & (r > 180), wide, S)          # (far splats are up to .8 m apart)
    T = np.maximum(P, np.where(S > P - 3, S, P)); smooth = cv2.GaussianBlur(T, (0, 0), 1.5); gy, gx = np.gradient(smooth, C); G = np.hypot(gx, gy).astype(np.float32); L = visitor.limits(scene); eyes = []
    for a, b in [(0., 0.)] + [(L["around"] * .9, t) for t in np.arange(8) * np.pi / 4]:
        ex, ey = a * np.sin(b), a * np.cos(b); near = np.hypot(X - ex, Y - ey) < 1.5; z = float(np.median(T[near])); eyes += [(ex, ey, z + 1.7), (ex, ey, z + 6)]
    out, at = look(np.array(eyes), P, S, G, H, C, NEAR, FAR, STEEP, 720); low = out[::2].mean((0, 1)); high = out[1::2].mean((0, 1)); w = np.degrees(at[::2].mean(0)) * .5          # square degrees, a place's share of an average picture all round (720 bearings of half a degree)
    big = cv2.boxFilter(w, -1, (9, 9), normalize=False); m = nd.binary_dilation(w > 0, iterations=3); lab, n = nd.label(m); sums = nd.sum(w, lab, np.arange(1, n + 1)); O = []
    for j in np.argsort(-sums)[:14]:
        if sums[j] < .15: break
        q = np.where(lab == j + 1, w, 0); xm, ym = (q * X).sum() / q.sum(), (q * Y).sum() / q.sum(); near = np.hypot(X - xm, Y - ym); c = np.unravel_index(np.argmax(np.where(q > 0, big, 0)), q.shape); p = np.array([X[c], Y[c], P[c] + .3]); F, cam, who = photos(scene, p[None]); F = F[:, 0]
        for t in np.flatnonzero(F):          # what stands between the photo and the place, the splats too: the pirca's own wall hid a rock from 19 of 20 photos that had it in their frame
            u = np.linspace(.03, .96, 200)[:, None]; l = cam[t] + u * (p - cam[t]); a, b = ((l[:, 0] + H) / C).astype(int).clip(0, N - 1), ((l[:, 1] + H) / C).astype(int).clip(0, N - 1); F[t] = not (T[b, a] > l[:, 2] + .3).any()
        k = np.flatnonzero(F); k = k[np.argsort(np.linalg.norm(cam[k] - p, axis=1))]; O.append((float(sums[j]), *p, float(np.hypot(p[0], p[1])), int(F.sum()), [who[t] for t in k]))
    return dict(splats=float(low[0]), paint=float(low[1]), high=float(high[1]), high_splats=float(high[0]), places=O, w=w, P=P, S=S)


def picture(r, out):          # from above: hills shaded, green where splats stand on them, red where a visitor sees paint
    P = r["P"]; gy, gx = np.gradient(cv2.GaussianBlur(P, (0, 0), 2), C); g = np.clip(150 + 110 * (gx - gy), 0, 255).astype(np.uint8); p = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR); m = r["S"] > -1e8; p[m] = (p[m] * .6 + np.array([60, 160, 60]) * .4).astype(np.uint8); m = cv2.dilate((r["w"] > 1e-3).astype(np.uint8), np.ones((3, 3))) > 0; p[m] = (p[m] * .3 + np.array([0, 0, 255]) * .7).astype(np.uint8); p = p[::-1].copy()
    for q in (24, 75, 180, 300, 450): cv2.circle(p, (N // 2, N // 2), int(q / C), (0, 200, 255), 1); cv2.putText(p, f"{q} m", (N // 2 + 4, N // 2 - int(q / C) - 4), 0, .5, (0, 200, 255), 1)
    for i, o in enumerate(r["places"], 1): cv2.putText(p, f"{i}", (int((o[1] + H) / C) + 8, int((H - o[2]) / C)), 0, .8, (0, 0, 0), 4); cv2.putText(p, f"{i}", (int((o[1] + H) / C) + 8, int((H - o[2]) / C)), 0, .8, (0, 255, 255), 2)
    os.makedirs(os.path.dirname(out), exist_ok=True); cv2.imwrite(out, p, [1, 88])


def bad(r): return [o for o in r["places"] if o[5] >= 3 and o[0] >= .6]          # what photos show and a visitor sees as paint


def line(name, r): t = r["splats"] + r["paint"]; return f"{name}: hills, rocks and slopes from {NEAR:.0f} m on stand {t:.2f} degrees high all round at eye height; splats {r['splats'] / max(t, 1e-9):.0%}, only painted {r['paint']:.2f} degrees ({r['high']:.2f} from 6 m up); {len(bad(r))} painted places that photos show"


def one(t):
    s, v, l = t
    try: return measure(s, v, l)
    except Exception as x: return f"{type(x).__name__}: {x}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("scene", nargs="?"); ap.add_argument("version", nargs="?"); ap.add_argument("--land"); ap.add_argument("--out"); ap.add_argument("--all", action="store_true"); ap.add_argument("--jobs", type=int, default=2); a = ap.parse_args(); t0 = time.time(); D = scene_check.deployed()
    if a.all:
        L = [(s, scene_check.scene_of(s["id"]), *scene_check.versions([s], s["id"])) for s in D]; L = [q for q in L if q[2] and q[3] and os.path.exists(f"{A}/{q[0]['id']}_land_{q[2]}.splat")]
        with futures.ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as pool:
            for q, r in zip(L, pool.map(one, [q[1:] for q in L])): print(f"{q[0]['id']}: {r}" if isinstance(r, str) else line(f"{q[0]['name']} ({q[0]['id']} {q[2]}/{q[3]})", r), flush=True)
        print(f"({time.time() - t0:.0f} s)"); sys.exit()
    site = visitor.site(a.scene); v, l = scene_check.versions(D, site); v = a.version or v; l = a.land or (v if os.path.exists(f"{A}/{site}_land_{v}_land.bin") else l); r = measure(a.scene, v, l); print(("LOOK " if bad(r) else "     ") + line(f"{site} {v} on {l}", r))
    for i, o in enumerate(r["places"], 1): print(f"  {i:2d}  {o[4]:4.0f} m off, bearing {np.degrees(np.arctan2(o[1], o[2])) % 360:3.0f} (east, north, up {o[1]:.0f},{o[2]:.0f},{o[3]:.1f}): {o[0]:5.2f} square degrees; {o[5]} photos show it" + (f": {', '.join(o[6][:6])}{' ...' if len(o[6]) > 6 else ''}" if o[6] else "") + ("" if o[5] >= 3 else "  (made up)" if not o[5] else "  (too few to measure it: from one photo with one_depth.py and one_splats.py)"))
    out = a.out or f"{visitor.WORK}/checks/hills/{site}_{v}.jpg"; picture(r, out); print(f"-> {out} (green: splats; red: seen as paint) in {time.time() - t0:.0f} s")

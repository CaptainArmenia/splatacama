"""facade.py <scene> <in.splat> <out.splat> --wall "e,n;e,n@low,high" ... [--also <in> <out>[@step] ...] [--pic out.jpg] [--dry]     a flat wall of a house, laid out of the photos' own pictures
Measuring by comparing photos fails on a wall that stands behind a gate, a person or a boat, and the training then leaves it open or hangs scraps before it (the hut at Las Pircas, 29 Dec 2026). But a wall is flat: once its line on the plan is known (draw the splats from above), each photo that looks at it
can be laid onto the plane, leaving out what stands in front of it in that photo (its measured distance is smaller), people and sky. What the best photos agree on becomes one layer of splats, `--step` apart.
--wall: its two ends as someone who stands before it sees them, left end first; heights in metres (absolute); more corners after the heights make an outline in the wall's own metres (counted from its left end and FROM ITS FOOT, not absolute), "@0,2.9|0,0;7,0;7,2.1;5.2,3;3.5,2.2;1.8,3;0,2.2". Splats of the file within --thick of the wall go where the new ones come.
--floor: an outline on the plan, "e,n;e,n;..." : level or evenly sloping ground, laid the same way on the plane the measured points there make (or "...@z", or "...@z;slope east;slope north"), and only where the file has nothing (behind a parked car, at the foot of a wall; what is there stays).
--sheet: the same for a roof or a road that is there but wrong (gravel copied onto what the photos show burnt white): unmeasured spots are taken too where the photo is burnt white ("free:" before the outline: whatever was measured there), the file's own splats within --deep of the plane go, and what no photo shows gets the nearest colour (made up). "keep:" before it: nothing goes, the sheet only closes what lies over it from below (a roof that is right but lets light through: its plane a few centimetres lower). "plain=240,238,236:" (blue, green, red) before it: this colour, for a side no photo looks at (made up). A brightness of its own for one of them: "...*1.12,1.12,1.13" at its end.
--fill also carries the boards on upwards where the eaves hide the wall (made up); --behind "<roof as for --sheet>" ...: from photos that look over the roof the wall's top is not taken (they show the roof there). Lay the roof first: --sheet clears --deep around its plane, the walls' tops too.
--also: other files of the scene (the phone's with its own step). REAL: the picture and the wall's place. LOOK at the picture: the wall from the photos | how many photos show each spot (black: none, stays empty) | what the file had there."""
import argparse, json, os, sys, time; os.environ.setdefault("NUMBA_NUM_THREADS", "6"); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools")); import cv2, math, numpy as np, visitor
from splat_merge import rows
from shore_lib import Shore
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("splat"); ap.add_argument("out"); ap.add_argument("--wall", nargs="+", default=[]); ap.add_argument("--floor", nargs="+", default=[]); ap.add_argument("--sheet", nargs="+", default=[]); ap.add_argument("--behind", nargs="*", default=[], help="roofs (outlines as for --sheet) that hide the walls' tops from photos that look over them"); ap.add_argument("--fat", type=float, default=.8, help="half-width over spacing. The page fades what is smaller than its dots: at .62 a wall 20 m off let 7 %% of the light behind it through, as a woven pattern"); ap.add_argument("--deep", type=float, default=.3, help="--sheet: the file's own splats this far under and over the plane go"); ap.add_argument("--close", action="store_true", help="--floor: what no photo shows gets the nearest colour too (made up), as with --sheet"); ap.add_argument("--dark", type=float, default=.6, help="--fill: darker than this share of the boards = a window: not carried on upwards"); ap.add_argument("--also", nargs="*", default=[]); ap.add_argument("--pic"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--step", type=float, default=.022); ap.add_argument("--photos", type=int, default=24); ap.add_argument("--thick", type=float, default=.14); ap.add_argument("--near", type=float, default=.25, help="metres (and 1 %% of the distance) by which a photo's distance may miss the wall"); ap.add_argument("--shift", type=float, default=0., help="metres the walls are moved towards the viewer"); ap.add_argument("--gains", help="the photos' exposure (photo_gains.py); else <the photos' folder>/gains.json"); ap.add_argument("--like", action="store_true", help="bring the walls to the brightness the file's own splats have there"); ap.add_argument("--gain", help="or so many times as bright as the photos, blue,green,red (what --like found on a wall in the same light)"); ap.add_argument("--fill", type=int, default=0, help="spots shown by fewer photos than this are copied from the same height beside them: boards run level (what stands there is then made up). 1: only what no photo shows"); a = ap.parse_args(); t0 = time.time(); E = Shore(a.scene); cfg = visitor.load(a.scene, a.splat); g = cfg
k = .8 / g["cfg"]["diameter"]; hd = math.radians(g["cfg"]["heading"]); Rv = np.array([[math.cos(hd), 0, math.sin(hd)], [0, 1, 0], [-math.sin(hd), 0, math.cos(hd)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]); gf = a.gains or next((q for q in (f"{visitor.WORK}/{g['cfg'].get(k_)}/gains.json" for k_ in ("lens", "source")) if os.path.exists(q)), None); GAIN = (lambda q: {os.path.splitext(os.path.basename(n))[0]: np.array(v[::-1], np.float32) for n, v in zip(q["names"], q["rgb"])})(json.load(open(gf))) if gf else {}
lin = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4); back = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - .055)
say = lambda *s: print(*s, f"; {time.time() - t0:.0f} s", flush=True)


def wall(text):
    text = text.split("*")[0]; plan, _, rest = text.partition("@"); h, _, poly = rest.partition("|"); A, B = (np.array([float(v) for v in p.split(",")]) for p in plan.split(";")); lo, hi = (float(v) for v in h.split(",")); d = (B - A) / np.linalg.norm(B - A); n = np.array([d[1], -d[0], 0.]); return A + a.shift * n[:2], np.array([d[0], d[1], 0.]), n, float(np.linalg.norm(B - A)), lo, hi, (np.array([[float(v) for v in p.split(",")] for p in poly.split(";")]) if poly else None)


def floor(text):
    text = text.split("*")[0]; plan, _, h = text.partition("@"); W = np.array([[float(v) for v in p.split(",")] for p in plan.split(";")]); lo, hi = W.min(0), W.max(0)
    if h: z, sx, sy = ([float(v) for v in h.split(";")] + [0., 0.])[:3]
    else:          # the plane of what the photos measured there: the middle one of many small patches' lowest third
        near = [i for i in E.have if np.linalg.norm(E.C[i][:2] - (lo + hi) / 2) < 60]; Q = []
        for b in range(0, len(near), 24):
            for i, D in E.depths(near[b:b + 24]).items():
                d = D[::3, ::3]; v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]] * 3; m = (d > 2) & (d < 80) & (E.mask(i)[::3, ::3] == 0); x = np.stack([(u[m] - E.W / 2) / E.F * d[m], (v[m] - E.H / 2) / E.F * d[m], d[m]], 1) @ E.R[i] + E.C[i]; Q.append(x[((x[:, :2] > lo - .5) & (x[:, :2] < hi + .5)).all(1)])
        q = np.concatenate(Q); c = np.floor((q[:, :2] - lo) / .5).astype(int); key = c[:, 0] * 1000 + c[:, 1]; low = np.array([[*(np.median(q[key == k_][:, :2], 0)), np.percentile(q[key == k_][:, 2], 30)] for k_ in np.unique(key) if (key == k_).sum() > 12]); m = np.ones(len(low), bool)
        for _ in range(8): A = np.c_[low[m][:, 0] - lo[0], low[m][:, 1] - lo[1], np.ones(m.sum())]; f = np.linalg.lstsq(A, low[m][:, 2], rcond=None)[0]; r = low[:, 2] - np.c_[low[:, 0] - lo[0], low[:, 1] - lo[1], np.ones(len(low))] @ f; m = np.abs(r) < max(1.5 * np.median(np.abs(r[m])), .05)
        sx, sy, z = f; print(f"floor: {z:+.2f} m at {lo[0]:.1f},{lo[1]:.1f}, {100 * sx:+.0f} % to the east, {100 * sy:+.0f} % to the north; {m.sum()} of {len(low)} patches agree to {np.median(np.abs(r[m])):.2f} m")
    d, t = np.array([1, 0, sx]), np.array([0, 1, sy]); n = np.cross(d, t); return lo, d, n / np.linalg.norm(n), float(hi[0] - lo[0]), 0., float(hi[1] - lo[1]), W - lo, z, t


def sheet(text): *how, text = text.split(":"); return (*floor(text), "free" if "free" in how else "burnt", "keep" in how, next(([float(v) for v in h[6:].split(",")] for h in how if h.startswith("plain=")), None))


def grid(w, step):
    if len(w) > 7: lo, d, n, L, _, M, W, z, t = w[:9]; x = (np.arange(int(L / step)) + .5) * step; y = M - (np.arange(int(M / step)) + .5) * step; X, Y = np.meshgrid(x, y); return np.stack([lo[0] + X, lo[1] + Y, z + d[2] * X + t[2] * Y], -1), cv2.fillPoly(np.zeros(X.shape, np.uint8), [np.round(np.stack([W[:, 0] / step, (M - W[:, 1]) / step], 1)).astype(np.int32)], 1) > 0
    A, d, n, L, lo, hi, poly = w[:7]; x = (np.arange(int(L / step)) + .5) * step; z = hi - (np.arange(int((hi - lo) / step)) + .5) * step; X, Z = np.meshgrid(x, z); return np.stack([A[0] + d[0] * X, A[1] + d[1] * X, Z], -1), (np.ones(X.shape, bool) if poly is None else cv2.fillPoly(np.zeros(X.shape, np.uint8), [np.round(np.stack([poly[:, 0] / step, (hi - lo - poly[:, 1]) / step], 1)).astype(np.int32)], 1) > 0)


def hidden(C, P):          # spots with a roof between them and the camera
    out = np.zeros(P.shape[:2], bool)
    for lo, d, n, L, _, M, W, z, t, *_ in ROOFS:
        v = P - C; s = ((np.array([lo[0], lo[1], z]) - C) @ n) / np.where(np.abs(v @ n) < 1e-6, 1e-6, v @ n); x, y = C[0] + s * v[..., 0] - lo[0], C[1] + s * v[..., 1] - lo[1]; m = np.zeros(x.shape, bool)
        for p, r in zip(W, np.roll(W, -1, 0)): m ^= ((p[1] > y) != (r[1] > y)) & (x < (r[0] - p[0]) * (y - p[1]) / (r[1] - p[1] if r[1] != p[1] else 1e-9) + p[0])
        out |= m & (s > 0) & (s < .9985)
    return out


def look(i, P, D=None, sure=False):          # where the wall's spots lie in photo i, how far, and whether nothing stands before them there
    x = (P - E.C[i]) @ E.R[i].T; o = np.maximum(x[..., 2], .1); X, Y = x[..., 0] / o, x[..., 1] / o; u, v = X * E.F + E.W / 2, Y * E.F + E.H / 2; ok = (x[..., 2] > 2) & (u > 6) & (v > 6) & (u < E.W - 6) & (v < E.H - 6)
    if D is None: return o, X, Y, ok
    q = v.astype(int).clip(0, E.H - 1), u.astype(int).clip(0, E.W - 1); e = D[q]; ok &= ~(hidden(E.C[i], P) if not sure and len(ROOFS) else np.zeros(ok.shape, bool)); ok &= E.inside(i, u.ravel(), v.ravel()).reshape(u.shape) & (E.mask(i)[q] == 0); see = np.where(np.abs(e - o) < a.near + .01 * o, 1., np.where((e == 0) & (not sure), .2, 0.)); see[~ok] = 0; return o, X, Y, see, (e > o + 2 * a.near + .02 * o) & ok


def have_plain(w): return len(w) > 9 and bool(w[11])          # a sheet of one colour needs no photo


def pictures(w, step):
    A, d, n, L, lo, hi = w[:6]; P, inn = grid(w, step)
    if len(w) > 9 and w[11]: return P, inn, np.full(P.shape, w[11], np.float32), inn.astype(int), np.zeros(P.shape[:2]), 0, []
    mid = P[::max(P.shape[0] // 6, 1), ::max(P.shape[1] // 8, 1)]; best = []
    for i in E.have:
        c = E.C[i] - mid.reshape(-1, 3); f = (c @ n) / np.linalg.norm(c, axis=1)
        if np.median(f) < (.2 if len(w) == 7 else .08): continue
        o, X, Y, ok = look(i, mid); best.append((float((np.clip(f, 0, 1).reshape(o.shape) * ok / o ** 2).sum()), i))
    ids = [i for s, i in sorted(best, reverse=True)[:a.photos] if s > 0]; Z = E.depths(ids); T, S, thr = [], [], np.zeros(P.shape[:2])
    for i in ids:
        o, X, Y, see, over = look(i, P, (Z[i] * 0 if len(w) > 9 and w[9] == "free" else Z[i]), len(w) == 9); thr += over; kk = np.ones((5, 5), np.uint8); see = np.where(cv2.erode((see > .5).astype(np.uint8), kk) > 0, 1., np.where(cv2.erode((see > 0).astype(np.uint8), kk) > 0, .2, 0.)) * inn
        if see.max() < (.1 if len(w) > 9 else .5): continue
        c = E.C[i] - P; f = (c @ n) / np.linalg.norm(c, axis=2); im = cv2.imread(os.path.join(str(E.c["photos"]), E.names[i])); u, v = E.lens(i, X, Y); px = step * E.c["orig"][i][0] / np.median(o); x0, y0 = max(int(u.min()) - 20, 0), max(int(v.min()) - 20, 0); im = im[y0:max(int(v.max()) + 20, y0 + 1), x0:max(int(u.max()) + 20, x0 + 1)]
        if min(im.shape[:2]) < 8: continue
        im = cv2.GaussianBlur(im, (0, 0), max(.42 * px, .3)); T.append(cv2.remap(im, (u - .5 - x0).astype(np.float32), (v - .5 - y0).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)); q_ = GAIN.get(os.path.splitext(E.names[i])[0]); T[-1] = T[-1] if q_ is None else (back(lin(T[-1] / 255) * q_) * 255).clip(0, 255).astype(np.float32); see = see * ((see > .5) | (cv2.erode(T[-1].mean(2), np.ones((3, 3))) > 215)) if len(w) > 9 and w[9] == "burnt" else see; S.append((see * np.clip(f, 0, 1) / o ** 2 * 1e3).astype(np.float32))
    if not T: return P, inn, np.zeros(P.shape, np.float32), np.zeros(P.shape[:2], int), thr, 0, []          # (no photo shows any of it)
    T, S = np.stack(T), np.stack(S); use = S > 0
    for _ in range(3):          # each photo's brightness, against what they agree on
        M = np.where(use[..., None], T, np.nan); med = np.nanmedian(M, 0)
        for j in range(len(T)):
            q = use[j] & (use.sum(0) >= 3)
            if q.sum() > 200: T[j] *= np.clip(np.median((med[q] + 4) / (T[j][q] + 4), 0), .5, 2)
    with np.errstate(all="ignore"): med = np.nanmedian(np.where(use[..., None], T, np.nan), 0)
    far = np.abs(cv2.blur(np.nan_to_num(T - med).reshape(-1, *T.shape[2:]).transpose(1, 2, 0) if False else np.nan_to_num(T - med).mean(-1).transpose(1, 2, 0), (3, 3))).reshape(*T.shape[1:3], -1).transpose(2, 0, 1); W = S ** 2 * (far < 26); col = (T * W[..., None]).sum(0) / np.maximum(W.sum(0), 1e-12)[..., None]; cnt = (W > 0).sum(0); return P, inn, col, cnt, thr, len(T), ids


ROOFS = [sheet(text) for text in a.behind]
G = {}
def old(f):
    if f not in G: G[f] = visitor.load(a.scene, f)
    return G[f]


def lie(w, enu):          # along the wall, up it, before it
    if len(w) > 7: lo, d, n, L, _, M, W, z, t = w[:9]; return enu[:, 0] - lo[0], enu[:, 1] - lo[1], (enu - np.array([lo[0], lo[1], z])) @ n
    A, d, n, L, lo, hi, _ = w; r = enu - np.array([A[0], A[1], 0]); return r @ d, enu[:, 2], r @ n


files = [(a.splat, a.out, a.step)] + [(a.also[j], a.also[j + 1].split("@")[0], float((a.also[j + 1].split("@") + [a.step])[1])) for j in range(0, len(a.also) - 1, 2)]; new = {f: [] for f, _, _ in files}; gone = {f: np.zeros(len(old(f)["enu"]), bool) for f, _, _ in files}; show = []; made_ = [(text, wall(text)) for text in a.wall] + [(text, floor(text)) for text in a.floor] + [(text, sheet(text)) for text in a.sheet]; made_ = [(t_, w, pictures(w, a.step)) for t_, w in made_]; ratio = []


def against(w, P, col, have):          # the file's own splats on the wall, and how bright they are against the photos
    A, d, n, L, lo, hi = w[:6]; q = old(a.splat); x, z, r = lie(w, q["enu"]); m = (np.abs(r) < a.thick) & (x > 0) & (x < L) & (z > lo) & (z < hi) & (q["opacity"] > .4); iy, ix = ((hi - z[m]) / a.step).astype(int).clip(0, P.shape[0] - 1), (x[m] / a.step).astype(int).clip(0, P.shape[1] - 1); h = have[iy, ix]; return m, iy, ix, h, (np.median((q["rgb"][m][h][:, ::-1] + 4) / (col[iy, ix][h] + 4), 0) if h.sum() > 300 else None)


for t_, w, (P, inn, col, cnt, *_) in made_: m, _, _, h, r_ = against(w, P, col, (cnt >= 5) & inn); ratio.append((int(h.sum()), r_))
best = max(ratio, key=lambda q: q[0]); gain = np.clip(best[1], .6, 1.7) if a.like and best[1] is not None else np.array([float(v) for v in a.gain.split(',')]) if a.gain else np.ones(3); print("the file's own splats against the photos (blue, green, red):", "; ".join(f"{t_.split('@')[0]} {np.round(r_, 2) if r_ is not None else '-'} ({c_:,})" for (t_, *_), (c_, r_) in zip(made_, ratio)), "-> the walls are laid", gain.round(2), "times as bright as in the photos")
for text, w, (P, inn, col, cnt, thr, nT, ids) in made_:
    if not nT and not have_plain(w): say(f"{text.split('@')[0]}: no photo shows any of it: nothing laid (closegaps.py closes a gap in open ground)"); continue
    A, d, n, L, lo, hi = w[:6]; flat = len(w) > 7; have = (cnt > 0) & inn; say(f"{text.split('@')[0]}: {L:.1f} m wide, {nT} photos, {100 * have.sum() / max(inn.sum(), 1):.0f} % of it seen, by {np.median(cnt[have]) if have.any() else 0:.0f} photos in the middle; photos {', '.join(E.names[i][4:8] for i in ids[:6])}")
    G0 = old(a.splat); m, iy, ix, h, _ = against(w, P, col, have); col = (col * (np.array([float(v) for v in text.split("*")[1].split(",")]) if "*" in text else gain)).clip(0, 255)
    if a.fill and not flat:          # what stood before the wall in most photos: from the same height, a piece as wide, where the wall is well seen
        few = min(a.fill, max(1, int(.7 * np.median(cnt[have])))) if have.any() else a.fill; many = 0. if a.fill == 1 else min(9., float(np.median(cnt[have]))) if have.any() else 9.; good = inn & (cnt >= few); row = np.array([np.median(col[j][good[j]], 0) if good[j].sum() > 12 else (np.nan,) * 3 for j in range(len(col))]); off = np.abs(cv2.blur(col, (5, 5)) - np.nan_to_num(row)[:, None]).max(2); hue = lambda q: np.stack([q[..., 0] - q[..., 1], q[..., 2] - q[..., 1]], -1); hb = hue(cv2.blur(col, (5, 5))); sure = inn & (cnt >= max(9, a.fill)); good &= ~((off > 20) & (cnt < many)); good &= np.abs(hb - np.median(hb[sure], 0)).max(-1) < 11 if sure.sum() > 200 else True; good = cv2.erode(good.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; bad = inn & ~good; bad0 = bad.copy(); bad &= ~np.isnan(row[:, :1]); W_ = col.shape[1]; made = np.zeros_like(bad); col = col.copy(); src = col.copy(); xs = np.arange(W_)
        for dx in sorted(range(-W_ + 1, W_), key=abs):          # (the nearest piece that is well seen)
            if abs(dx) < 12: continue
            q = xs + dx; ok = (q >= 0) & (q < W_); m_ = np.zeros_like(bad); m_[:, ok] = good[:, q[ok]]; m_ &= bad & ~made
            if m_.any(): y_, x_ = np.nonzero(m_); col[y_, x_] = src[y_, x_ + dx]; made |= m_
        lum = cv2.blur(src, (5, 5)).mean(2); boards = good & (lum > a.dark * np.median(lum[good])) if good.any() else good; top = np.where(boards.any(0), boards.argmax(0), 10 ** 6); yy_ = np.arange(col.shape[0])[:, None]; n1 = made.sum()
        for dx in sorted(range(-W_ + 1, W_), key=abs):          # (above all that is seen: what the eaves hide. The boards below it, turned upwards; not a window)
            q = xs + dx; ok = (q >= 0) & (q < W_); q = q.clip(0, W_ - 1); r_ = 2 * top[q][None] - yy_ + 4; m_ = bad0 & ~made & ok[None] & (r_ < col.shape[0]) & (yy_ < top[q][None]); r_ = r_.clip(0, col.shape[0] - 1); m_ &= boards[r_, np.broadcast_to(q, r_.shape)]
            if m_.any(): y_, x_ = np.nonzero(m_); col[y_, x_] = src[r_[y_, x_], q[x_]]; made |= m_
        soft = cv2.GaussianBlur(made.astype(np.float32), (0, 0), 1.5)[..., None]; col = np.where(made[..., None], col, src * (1 - soft) + cv2.blur(col, (3, 3)) * soft); have |= made; cnt = np.where(made, 0, cnt); print(f"   made up from beside: {100 * n1 / inn.sum():.0f} %, under the eaves: {100 * (made.sum() - n1) / inn.sum():.0f} %")
    if (len(w) > 9 or flat and a.close) and have.any():          # (spots no photo shows: under a parked car the shade beside it)
        from scipy import ndimage; ok_ = cv2.erode(have.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; ok_ = ok_ if ok_.any() else have; j_ = ndimage.distance_transform_edt(~ok_, return_distances=False, return_indices=True); f_ = inn & ~ok_; col = np.where(f_[..., None], cv2.GaussianBlur(col[j_[0], j_[1]].astype(np.float32), (0, 0), 3), col); print(f"   filled from the nearest spot seen: {100 * (inn & ~have).sum() / inn.sum():.0f} %"); have = inn.copy()
    had = np.zeros(P.shape, np.float32); hw = np.zeros(P.shape[:2], np.float32); np.add.at(had, (iy, ix), G0["rgb"][m][:, ::-1]); np.add.at(hw, (iy, ix), 1); had = cv2.blur(had, (3, 3)) / np.maximum(cv2.blur(hw, (3, 3)), 1e-6)[..., None]; had[cv2.blur(hw, (3, 3)) < .1] = (255, 0, 255); show.append(np.vstack([np.where(have[..., None], col, (255, 0, 255)), np.full((6, P.shape[1], 3), 255), np.repeat((cnt * 22).clip(0, 255)[..., None], 3, 2), np.full((6, P.shape[1], 3), 255), had]).astype(np.uint8))
    for f, _, step in files:
        if flat:          # what the file covers already, in squares of 10 cm
            o = old(f); x, z, r = lie(w, o["enu"]); m = (np.abs(r) < .4) & (x > 0) & (x < L) & (z > 0) & (z < hi) & (o["opacity"] > .3); sg = np.sort(o["sig"][m], 1); c_ = np.zeros((int(hi / .1) + 1, int(L / .1) + 1), np.float32); np.add.at(c_, (((hi - z[m]) / .1).astype(int), (x[m] / .1).astype(int)), (sg[:, 1] * sg[:, 2] * 6.3 * o["opacity"][m]).clip(0, .02)); c_ = cv2.GaussianBlur(c_, (0, 0), .8); bare = (c_ < .006) | (len(w) > 9); Q, in2 = grid(w, step); yy, xx = ((hi - (Q[..., 1] - A[1])) / .1).astype(int).clip(0, c_.shape[0] - 1), ((Q[..., 0] - A[0]) / .1).astype(int).clip(0, c_.shape[1] - 1); s_ = step / a.step; wide = lambda v: cv2.resize(cv2.GaussianBlur(v.astype(np.float32), (0, 0), max(.4 * s_, .3)), (Q.shape[1], Q.shape[0]), interpolation=cv2.INTER_AREA) if s_ != 1 else v.astype(np.float32)
            hv = wide(have); cc = wide(np.where(have[..., None], col, 0)) / np.maximum(hv, 1e-6)[..., None]; q = (hv > .5) & in2 & bare[yy, xx]; Q, c = Q[q], cc[q]; t2 = w[8] / np.linalg.norm(w[8]); d1 = d / np.linalg.norm(d); C = (a.fat * step) ** 2 * (np.outer(d1, d1) + np.outer(t2, t2)) + .006 ** 2 * np.outer(n, n); new[f].append(rows(Q, np.repeat(C[None], len(Q), 0), c[:, ::-1], np.full(len(Q), .98), Rv, k)); print(f"   {os.path.basename(f)}: bare {100 * bare[yy, xx][in2].mean():.0f} % of the floor, {len(Q):,} splats laid")
            if len(w) > 9 and not w[10]: in_ = cv2.erode(inn.astype(np.uint8), np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0; m = np.flatnonzero((np.abs(r) < a.deep) & (x > 0) & (x < L) & (z > 0) & (z < hi)); s2 = a.step; gone[f][m[in_[((hi - z[m]) / s2).astype(int).clip(0, inn.shape[0] - 1), (x[m] / s2).astype(int).clip(0, inn.shape[1] - 1)]]] = True
            continue
        if step == a.step: Q, q, c = P[have], None, col[have]
        else: Q, in2 = grid(w, step); s = step / a.step; c2 = cv2.resize(cv2.GaussianBlur(np.where(have[..., None], col, 0).astype(np.float32), (0, 0), .4 * s), (Q.shape[1], Q.shape[0]), interpolation=cv2.INTER_AREA); w2 = cv2.resize(cv2.GaussianBlur(have.astype(np.float32), (0, 0), .4 * s), (Q.shape[1], Q.shape[0]), interpolation=cv2.INTER_AREA); q = (w2 > .5) & in2; c = (c2 / np.maximum(w2, 1e-6)[..., None])[q]; Q = Q[q]
        t2 = np.array([0, 0, 1.]); C = (a.fat * step) ** 2 * (np.outer(d, d) + np.outer(t2, t2)) + .004 ** 2 * np.outer(n, n); new[f].append(rows(Q, np.repeat(C[None], len(Q), 0), c[:, ::-1], np.full(len(Q), .98), Rv, k))
        o = old(f); x, z, r = lie(w, o["enu"]); m = np.flatnonzero((np.abs(r) < a.thick) & (x > 0) & (x < L) & (z > lo) & (z < hi)); h = cv2.erode(have.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; gone[f][m[h[((hi - z[m]) / a.step).astype(int).clip(0, P.shape[0] - 1), (x[m] / a.step).astype(int).clip(0, P.shape[1] - 1)]]] = True
if a.pic and show:
    W = max(s.shape[1] for s in show); f = max(1, min(4, int(1500 / W))); cv2.imwrite(a.pic, cv2.resize(np.vstack([np.pad(s, ((0, 14), (0, W - s.shape[1]), (0, 0)), constant_values=255) for s in show]), None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST), [1, 93]); print("->", a.pic)
if not a.dry:
    for f, o, _ in files: b = np.concatenate([np.array(old(f)["b"])[~gone[f]]] + new[f]); b.tofile(o + ".new"); os.replace(o + ".new", o); print(f"{gone[f].sum():,} splats out, {sum(len(v) for v in new[f]):,} in -> {len(b):,}: {o}")
say("done")

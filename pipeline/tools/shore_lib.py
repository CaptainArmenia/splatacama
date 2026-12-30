"""What the shore tools share: a scene's photos, their measured depths (stereo_full), what they show (shore_mask.py) and the sea's plane."""
import json, math, os
import cv2, numba as nb, numpy as np
from concurrent.futures import ThreadPoolExecutor


@nb.njit(parallel=True, fastmath=True, cache=True)
def agree(d, r, cc, ds, rs, cs, F, tol):          # in how many of the other photos the surface each pixel shows is measured at the same place; and in how many the line of sight goes on through it
    h, w = d.shape; o = np.zeros((h, w), np.uint8); th = np.zeros((h, w), np.uint8)
    for y in nb.prange(h):
        for x in range(w):
            t = d[y, x]
            if t <= 0: continue
            a_, b_ = (x + .5 - w / 2) / F * t, (y + .5 - h / 2) / F * t; p = np.empty(3)
            for k in range(3): p[k] = r[0, k] * a_ + r[1, k] * b_ + r[2, k] * t + cc[k]
            for j in range(len(ds)):
                q0, q1, q2 = p[0] - cs[j, 0], p[1] - cs[j, 1], p[2] - cs[j, 2]; m = rs[j]; z = m[2, 0] * q0 + m[2, 1] * q1 + m[2, 2] * q2
                if z < 1: continue
                u = int((m[0, 0] * q0 + m[0, 1] * q1 + m[0, 2] * q2) / z * F + w / 2); v = int((m[1, 0] * q0 + m[1, 1] * q1 + m[1, 2] * q2) / z * F + h / 2)
                if u < 0 or v < 0 or u >= w or v >= h: continue
                e = ds[j, v, u]
                if e <= 0: continue
                if abs(e - z) < tol * z: o[y, x] += 1
                elif e > z * 1.04: th[y, x] += 1
    return o, th


@nb.njit(parallel=True, fastmath=True, cache=True)
def below(P, c, T, B, margin, lean):          # over how many metres the line of sight from c to each point runs under the measured ground T (1 m cells, B: the middle's): deeper than margin and lean times the way there. The last 2 m before the point don't count
    o = np.zeros(len(P), np.float32); N = T.shape[0]
    for i in nb.prange(len(P)):
        dx, dy, dz = P[i, 0] - c[0], P[i, 1] - c[1], P[i, 2] - c[2]; L = (dx * dx + dy * dy + dz * dz) ** .5; m = 0
        for k in range(4, int((L - 2) / .5)):
            s = k * .5; t = s / L; a, b = int(c[0] + t * dx + B), int(c[1] + t * dy + B)
            if a < 0 or b < 0 or a >= N or b >= N: continue
            if T[a, b] > c[2] + t * dz + margin + lean * s: m += 1
        o[i] = m * .5
    return o


def ground(p, v, B):          # the measured ground in 1 m cells, by votes (v: in how many photos each point was measured), a little below the middle one; -1e9 where nothing was
    from scipy import ndimage as ni
    N = 2 * B; key = (p[:, 0] + B).astype(int) * N + (p[:, 1] + B).astype(int); o = np.lexsort((p[:, 2], key)); u, at, c = np.unique(key[o], return_index=True, return_counts=True); w = v[o].astype(float); s = np.cumsum(w); i = np.minimum(np.searchsorted(s, s[at] - w[at] + .4 * np.add.reduceat(w, at), side="right"), at + c - 1); T = np.full(N * N, np.nan); ok = c >= 2; T[u[ok]] = p[o, 2][i][ok]; T = T.reshape(N, N); d, i_ = ni.distance_transform_edt(np.isnan(T), return_indices=True)
    return np.where(d < 1.5, ni.median_filter(T[tuple(i_)], 3), -1e9)


class Shore:
    merge = os.environ.get("MERGE", "1") != "0"          # (MERGE=0: the far depths alone, as before 29 Dec 2026)

    def __init__(s, scene):
        s.scene = scene; s.D = f"{os.path.dirname(os.path.abspath(__file__))}/../env2/{scene}"; c = s.c = np.load(f"{s.D}/cameras.npz", allow_pickle=True); s.names = [str(n) for n in c["names"]]; s.R, s.C = c["R"].astype(np.float64), c["C"].astype(np.float64); s.F, s.W, s.H = float(c["F"]), int(c["W"]), int(c["H"]); f_ = f"{s.D}/surface.npz"; S = np.load(f_ if os.path.exists(f_) else f"{s.D}/dem_patch.npz"); s.sea, s.lean = float(S["sea"]), S["lean"].astype(float)
        s.have = [i for i, n in enumerate(s.names) if os.path.exists(f"{s.D}/stereo_full/{n}.npz")]; s.X, s.Y = np.meshgrid((np.arange(s.W) + .5 - s.W / 2) / s.F, (np.arange(s.H) + .5 - s.H / 2) / s.F)

    def depths(s, ids):          # nothing where someone stood, or a car (shore_people.py); nor where a photo's two depths contradict each other within 40 m of it. The far depths compare each photo with others that suit the distance: what lies at its feet they put anywhere
        # behind. The near ones (near_a, tools/near_stereo.sh) know it. On Ña María's plain (29 Dec 2026) a row of photos from 1 m up had measured a floor of 60,000 points 5 to 20 m under the ground, two photos agreeing each time, and the painted ground was cut down to it: bands of holes
        if not hasattr(s, "people"): f = f"{s.D}/people.json"; s.people = json.load(open(f)) if os.path.exists(f) else {}

        def one(i):
            z = np.load(f"{s.D}/stereo_full/{s.names[i]}.npz"); d = z["depth"].astype(np.float32); f = f"{s.D}/near_a/{s.names[i]}.npz"
            if os.path.exists(f):
                q = np.load(f); e = q["depth"].astype(np.float32); fit = lambda v: v if v.shape == d.shape else cv2.resize(v, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST); e = fit(e); t = np.minimum(d, e); d[(d > 0) & (e > 0) & (t < 40) & (np.abs(d - e) > .1 * t)] = 0
                # And what only the near ones matched well (cost under 35; 54 to 110 is worthless) comes from them. The far depths pair a photo with others 10 m away that suit the distance; where a drone circles a pirca and looks inwards, those look at its hill from below and never see the plain
                # behind it, while the photo's next neighbours, 2 to 4 m away, do. Ña María's plain (29 Dec 2026): up to six photos show each spot, none of the far depths knew it (cost 66 to 94), the near ones did to 6 cm. It had stayed painted, smooth and grey beside sharp ground, and full of false dips
                if s.merge and "cost" in z.files and "cost" in q.files: m = (e > 0) & (fit(q["cost"]) < 35) & ((d <= 0) | (z["cost"] >= 35)); d[m] = e[m]
            for _, _, x0, y0, x1, y1, *_ in s.people.get(s.names[i], []): gx, gy = .3 * (x1 - x0) + 3, .15 * (y1 - y0) + 3; d[max(int(y0 - gy), 0):max(int(y1 + gy) + 1, 0), max(int(x0 - gx), 0):max(int(x1 + gx) + 1, 0)] = 0
            return d
        with ThreadPoolExecutor(8) as ex: return dict(zip(ids, ex.map(one, ids)))

    def mask(s, i):          # 0 land, 1 sky, 2 water. A photo with less than 0.3% of sea has no mask of its own (shore_mask.py): sky by surround_open.py, and strips of sea right under it by sea_strips.py. (Without these such a photo shows no sea: a strip between the rocks of a crest was measured as pale blue rock)
        f = f"{s.D}/shore_mask/{s.names[i]}.png"
        if os.path.exists(f): return cv2.imread(f, 0)
        if not hasattr(s, "O"): q = f"{s.D}/strips.npz"; s.STRIPS = np.load(q)["strips"] if os.path.exists(q) else None; s.O = np.load(f"{s.D}/open.npz")["open"]
        o = (s.O[i] == 1).astype(np.uint8)
        if s.STRIPS is not None: o[s.STRIPS[i] & (o == 0)] = 2
        return cv2.resize(o, (s.W, s.H), interpolation=cv2.INTER_NEAREST)

    def over(s, P): return P[..., 2] - s.sea - P[..., :2] @ s.lean

    def lens(s, i, X, Y):          # where a line of sight (right and down, per metre ahead) lands on the photo as it was taken
        fx, fy, ox, oy, k1, k2, p1, p2 = s.c["orig"][i]; r2 = X * X + Y * Y; rad = 1 + k1 * r2 + k2 * r2 * r2; return fx * (X * rad + 2 * p1 * X * Y + p2 * (r2 + 2 * X * X)) + ox, fy * (Y * rad + p1 * (r2 + 2 * Y * Y) + 2 * p2 * X * Y) + oy

    def photo(s, i):          # as large as the depth maps, straightened. Its frame comes out bent: along the edges it's black, see inside()
        im = cv2.imread(os.path.join(str(s.c["photos"]), s.names[i])); u, v = s.lens(i, s.X, s.Y)
        return cv2.remap(cv2.GaussianBlur(im, (0, 0), .45 * s.c["orig"][i][0] / s.F), (u - .5).astype(np.float32), (v - .5).astype(np.float32), cv2.INTER_LINEAR)

    def crests(s, i, m):          # the photo with the land's own colours right up to the sky and the water (m: its mask): the last few pixels of a crest are half what is behind it, and the mask is a little out. Points measured there took that colour, and pale blue tufts of sky lay along a ridge 120 m from Ña María (29 Dec 2026). A pixel within 4 of the sky or the water that is more like it than like the land just inside takes the land's colour
        im = s.photo(i); no = m != 0; near = cv2.dilate(no.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; rim = near & ~no; land, out = ~near, cv2.erode(no.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if not (rim.any() and land.any() and out.any()): return im
        f = im.astype(np.float32); q = np.nonzero(rim); side = []
        for g in (land, out):
            w_ = cv2.blur(g.astype(np.float32), (7, 7)); mean = cv2.blur(np.where(g[..., None], f, 0), (7, 7)) / np.maximum(w_, 1e-3)[..., None]; _, lab = cv2.distanceTransformWithLabels((~g).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); at = np.zeros(lab.max() + 1, np.int64); on = np.flatnonzero(g); at[lab.ravel()[on]] = on; side.append(mean.reshape(-1, 3)[at[lab[q]]])
        a, b = side; d = b - a; far = (d ** 2).sum(1); t = ((f[q] - a) * d).sum(1) / np.maximum(far, 1); bled = (t > .35) & (far > 40 ** 2); im[q[0][bled], q[1][bled]] = a[bled].round().clip(0, 255).astype(np.uint8); return im

    def inside(s, i, u=None, v=None, edge=5):          # where a straightened photo has a picture at all, `edge` pixels and more within it (u, v: its pixels, else all of them). The black outside it was taken for dark tufts: rows of black blobs on Ña María's plain (29 Dec 2026)
        X, Y = (s.X, s.Y) if u is None else ((np.asarray(u) - s.W / 2) / s.F, (np.asarray(v) - s.H / 2) / s.F); w, h = s.c["size"][i]; e = edge * s.c["orig"][i][0] / s.F; u, v = s.lens(i, X, Y); return (u > e) & (v > e) & (u < w - e) & (v < h - e)

    def beside(s, i, ids):          # photos that look the same way from somewhere else
        ax = s.R[:, 2]; k = [j for j in ids if j != i and ax[j] @ ax[i] > .55 and np.linalg.norm(s.C[j] - s.C[i]) > 1.2]; return sorted(k, key=lambda j: abs(np.linalg.norm(s.C[j] - s.C[i]) - 9) / 12 + 3 * (1 - ax[j] @ ax[i]))[:10]

    def count(s, i, Z, ids, tol=.012):
        k = s.beside(i, ids); return agree(Z[i], s.R[i], s.C[i], np.stack([Z[j] for j in k]), s.R[k], s.C[k], s.F, tol) if k else (np.zeros((s.H, s.W), np.uint8),) * 2


class Land:
    """The app's painted ground, <folder>/<name>_land.bin: R, Z (metres from the centre and up, a row per ring), wet (water), stand (metres), photo (which one painted it), row (where on the picture, 0 to 1). save() writes a new
    version; its other files are links to this one's until something writes them."""
    def __init__(s, app, name):
        s.app, s.name = app, name; j = s.j = json.load(open(f"{app}/{name}.json")); s.inner, s.cols = j["inner"], j["columns"]; s.rows = j["rows"] + 1 + s.inner; n = s.n = s.rows * s.cols; s.raw = bytearray(open(f"{app}/{name}_land.bin", "rb").read()); b = bytes(s.raw); v = np.frombuffer(b[:4 * n], "<u2").reshape(s.rows, s.cols, 2).astype(np.float64) / 65535; s.R = j["near"] * np.exp(v[..., 0] * math.log(j["far"] / j["near"])); s.ins = np.arange(s.rows)[:, None] < s.inner; s.Z = np.where(s.ins, (v[..., 1] - .5) * 40, (v[..., 1] - .5) * j["rise"] * s.R)
        by = lambda k: np.frombuffer(b[(4 + k) * n:(5 + k) * n], np.uint8).reshape(s.rows, s.cols).copy(); s.stand, s.photo, s.rough = by(0) * .02, by(1), by(2); s.wet = s.rough == 255; at = 7 * n + 6 * j["photos"]; s.row = np.frombuffer(b[at:at + 2 * n], "<u2").reshape(s.rows, s.cols) / 65535 if j.get("evenRows") else np.maximum(np.arange(s.rows)[:, None] - s.inner, 0) / j["rows"] * np.ones(s.cols)

    def texels(s, H, W, cols, sub=1):          # where the pixels of some columns of a picture lie (east, north, up), `sub` places down each: as the app draws the sheet, straight from column to column
        R, Z, V = s.R[s.inner:], s.Z[s.inner:], s.row[s.inner:]; g = (np.asarray(cols) % W + .5) / W * s.cols; b = np.floor(g).astype(int); g = g - b; v = (np.arange(H * sub) + .5) / H / sub; o = np.empty((H * sub, len(g), 3))
        for k, (i, f) in enumerate(zip(b, g)): j = (i + 1) % s.cols; q = V[:, i] * (1 - f) + V[:, j] * f; r = np.interp(v, q, R[:, i] * (1 - f) + R[:, j] * f); th = (i + f) / s.cols * 2 * np.pi; o[:, k] = np.stack([r * np.sin(th), r * np.cos(th), np.interp(v, q, Z[:, i] * (1 - f) + Z[:, j] * f)], 1)
        return o

    def save(s, name):
        n, j = s.n, s.j; up = np.where(s.ins, s.Z / 40, s.Z / (j["rise"] * s.R)) + .5; v = np.frombuffer(bytes(s.raw[:4 * n]), "<u2").reshape(s.rows, s.cols, 2).copy(); v[..., 1] = (up * 65535).round().clip(0, 65535); raw = bytearray(s.raw); raw[:4 * n] = v.tobytes(); raw[4 * n:5 * n] = (np.where(s.wet, 0, s.stand) / .02).round().clip(0, 255).astype(np.uint8).tobytes(); raw[5 * n:6 * n] = s.photo.astype(np.uint8).tobytes(); raw[6 * n:7 * n] = np.where(s.wet, 255, np.minimum(s.rough, 254)).astype(np.uint8).tobytes()
        for f in os.listdir(s.app):
            if f.startswith(s.name) and f[len(s.name)] in "._" and not f.endswith((".splat", ".psplat", "_land.bin", ".log", ".more", ".before_skyline")) and not os.path.exists(f"{s.app}/{name}{f[len(s.name):]}"): os.link(f"{s.app}/{f}", f"{s.app}/{name}{f[len(s.name):]}")
        t = f"{s.app}/{name}_land.bin"; open(t + ".new", "wb").write(raw); os.replace(t + ".new", t)          # (a new file: the old name may be a link)


# The painted ground's picture for looking down passes through land_tone.py, land_satellite.py and land_dress.py, in this order. The last two keep it as it was before them (shore/<scene>/unsat_<version>.webp, undressed_<version>.webp) and note the file they left (unsat.json, undressed.json: size and time)
def above_before(folder, version, file, step=None):          # which picture a step starts from (step: "unsat" or "undressed"; None: land_tone.py), so that a second run works neither on its own result nor on a later step's
    at = lambda f: [os.path.getsize(f), int(os.path.getmtime(f))]; now = file
    for k in ("undressed", "unsat"):
        note, kept = f"{folder}/{k}.json", f"{folder}/{k}_{version}.webp"; w = json.load(open(note)).get(version) if os.path.exists(note) else None
        if w and os.path.exists(kept) and (w == at(now) if now == file else w[0] == at(now)[0]): now = kept
        if k == step: break
    return now


def above_forget(folder, version, *steps):          # what a step laid on the picture is gone (an earlier one ran again); says which have to follow
    gone = []
    for k in steps:
        note = f"{folder}/{k}.json"; w = json.load(open(note)) if os.path.exists(note) else {}
        if w.pop(version, None): json.dump(w, open(note, "w")); gone.append({"unsat": "land_satellite.py", "undressed": "land_dress.py"}[k])
    return gone


def plates(S, P, A, B, col, opacity=.97):          # flat splats as the bytes of a .splat: places, two half-axes in their surface (metres east, north, up), colours
    kf = .8 / S["cfg"]["diameter"]; hd = math.radians(S["cfg"]["heading"]); Rv = np.array([[math.cos(hd), 0, math.sin(hd)], [0, 1, 0], [-math.sin(hd), 0, math.cos(hd)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]); la = np.linalg.norm(A, axis=1); ea = A / la[:, None]; n = np.cross(A, B); n /= np.linalg.norm(n, axis=1, keepdims=True); eb = np.cross(n, ea); lb = np.abs((B * eb).sum(1)); R = Rv @ np.stack([ea, eb, n], -1)
    r = lambda i, j: R[:, i, j]; t = np.stack([1 + r(0, 0) + r(1, 1) + r(2, 2), 1 + r(0, 0) - r(1, 1) - r(2, 2), 1 - r(0, 0) + r(1, 1) - r(2, 2), 1 - r(0, 0) - r(1, 1) + r(2, 2)], 1); best = t.argmax(1); s = 2 * np.sqrt(np.maximum(t.max(1), 1e-9)); q = np.zeros((len(P), 4))
    forms = ((s / 4, (r(2, 1) - r(1, 2)) / s, (r(0, 2) - r(2, 0)) / s, (r(1, 0) - r(0, 1)) / s), ((r(2, 1) - r(1, 2)) / s, s / 4, (r(0, 1) + r(1, 0)) / s, (r(0, 2) + r(2, 0)) / s), ((r(0, 2) - r(2, 0)) / s, (r(0, 1) + r(1, 0)) / s, s / 4, (r(1, 2) + r(2, 1)) / s), ((r(1, 0) - r(0, 1)) / s, (r(0, 2) + r(2, 0)) / s, (r(1, 2) + r(2, 1)) / s, s / 4))
    for k, f in enumerate(forms): m = best == k; q[m] = np.stack(f, 1)[m]
    b = np.zeros((len(P), 32), np.uint8); b[:, :12] = np.ascontiguousarray((P @ Rv.T * kf).astype("<f4")).view(np.uint8).reshape(-1, 12); b[:, 12:24] = np.ascontiguousarray((np.stack([la, lb, .2 * np.minimum(la, lb)], 1) * kf).astype("<f4")).view(np.uint8).reshape(-1, 12); b[:, 24:27] = col.clip(0, 255).round(); b[:, 27] = round(255 * opacity); b[:, 28:32] = (q * 128 + 128).round().clip(0, 255); return b

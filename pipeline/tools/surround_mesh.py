"""Surroundings from the photos, step 6b: where the mesh's rows lie, so that no skyline comes out cut.

surround_layout.py spreads the texture's rows by how large the ground looks. For the mesh that left some five rows between
3 km and the horizon: hills there were cut off up to 0.4 degrees below their tops, and where a ridge runs aslant over the
bearings its outline came out as saw teeth. Out to `--from` metres the mesh keeps the layout's rows (the splats were
judged against that). Beyond, each bearing spreads its rows itself:

one after the other goes where the flat pieces drawn so far put the ground (and the spot of the picture on it) farthest from
where it is seen, in degrees, from 2 to 40 m over the site. So crests get theirs first, slopes and the sea as many as keep
the picture from being pulled about (when crests alone counted, the surf had spikes), and what a ridge hides next to none.

Rows that lie differently on two neighbouring bearings can't be joined row to row: a crest that passes from one row to another
left a notch, with whatever lies behind showing through. So each pair of bearings is joined by the zigzag that follows the
measured ground between them best (dynamic programming over all monotone ones): a bit for every triangle, which side steps on.

usage: tools/dap/.venv/bin/python tools/surround_mesh.py <dir> [--rows 240] [--from 250]
Writes <dir>/mesh.npz: k (rows + 1 x 1024 bearings: the place down the layout, 0 to 1024), left (1024 x 2 rows: whether the
bearing itself steps on, or the next one). Without it surround_export.py spaces the rows evenly, as before.
"""
import argparse, heapq, os
import numpy as np

EYES = np.array([2., 4., 8., 16., 40.])


def rows_of(d, rows=240, start=250.0, columns=1024, even=192):
    s = np.load(os.path.join(d, "surface.npz")); r, z = s["r"].astype(float), s["z"].astype(float); nr, nb = z.shape; ring = np.load(os.path.join(d, "layout.npz"))["ring"].astype(float); half = (np.arange(columns) * nb // columns + nb // columns // 2) % nb
    j = np.arange(columns) * nb // columns; full, z, ring_, ring = z, z[:, j], ring, ring[:, j]; base = np.median(z[:8]); t = np.arange(nr); u = np.log(r); at = np.arange(1025.); k_even = np.linspace(0, 1024, even + 1); out = np.zeros((rows + 1, columns)); kept = np.zeros(columns, int); left_over = np.zeros(columns)
    for c in range(columns):
        g = np.interp(k_even, at, ring[:, c]); i0 = int(np.searchsorted(g, np.interp(np.log(start), u, t))); g0 = g[i0 - 1]; kept[c] = i0; first = int(np.ceil(g0 + .2)); i = np.arange(first, nr)
        K = np.concatenate([[k_even[i0 - 1]], np.interp(i, ring[:, c] + 1e-7 * at, at)]); R = np.concatenate([[np.exp(np.interp(g0, t, u))], r[i]]); Z = np.concatenate([[np.interp(g0, t, z[:, c])], z[i, c]]) - base; P = (Z[:, None] - EYES) / R[:, None]; near = ((z[:first, c, None] - base - EYES) / r[:first, None]).max(0); top = np.maximum(np.maximum.accumulate(P, 0), near)

        def worst(a, b):
            """The place between two rows that the flat piece from one to the other draws farthest from where it is seen."""
            if b - a < 2: return 0., a
            q = slice(a + 1, b); w = ((K[q] - K[a]) / max(K[b] - K[a], 1e-9))[:, None]; p = ((Z[a] + w * (Z[b] - Z[a])) - EYES) / (R[a] + w * (R[b] - R[a])); e = (np.abs(p - P[q]) * np.where(np.maximum(p, P[q]) >= top[q] - 2e-4, 1, .04)).max(1); m = int(e.argmax()); return float(e[m]), a + 1 + m
        n = len(K) - 1; e, m = worst(0, n); heap = [(-e, 0, n, m)]; have = [n]
        for _ in range(rows - i0):
            e, a, b, m = heapq.heappop(heap)
            if m <= a: heapq.heappush(heap, (0., a, b, a)); break
            have.append(m)
            for a_, b_ in ((a, m), (m, b)): e_, m_ = worst(a_, b_); heapq.heappush(heap, (-e_, a_, b_, m_))
        left_over[c] = -heap[0][0]; new = np.sort(K[np.array(have)]); assert len(new) == rows - i0 + 1; out[:i0, c] = k_even[:i0]; out[i0:, c] = new
    return out, dict(r=r, z=z, ring=ring, base=base, between=full[:, half], ring_between=ring_[:, half], kept=kept, left=np.degrees(left_over))


def points(k, m):
    """The mesh's vertices: distance and height, rows x bearings."""
    c = np.arange(k.shape[1]); f = np.stack([np.interp(k[:, j], np.arange(1025.), m["ring"][:, j]) for j in c], 1); i = np.clip(f.astype(int), 0, len(m["r"]) - 2); w = f - i; u = np.log(m["r"]); R = np.exp(u[i] * (1 - w) + u[i + 1] * w); return R, m["z"][i, c] * (1 - w) + m["z"][i + 1, c] * w


def middle(ra, za, rb, zb):
    """Where the line between two vertices crosses the bearing halfway between theirs."""
    f = ra / (ra + rb); return 2 * ra * rb / (ra + rb), za + f * (zb - za)


def join(R, Z, k, m, K=24, eyes=(4., 14., 40.)):
    """For each bearing, how it is joined to the next: 2 * rows steps, 1 where this one goes on to its next row, 0 where the other
    does. The path pays for ground shown too high or too low, and for every crest it passes without touching."""
    M, C = R.shape[0] - 1, R.shape[1]; R2, Z2 = np.roll(R, -1, 1), np.roll(Z, -1, 1); kept = np.minimum(m["kept"], np.roll(m["kept"], -1)); u = np.log(m["r"]); step = u[1] - u[0]; c = np.arange(C); O = np.arange(-K, K + 1); N = len(O)
    E = np.zeros((M + 1, N, C), np.float32); fromleft, fromright = np.zeros_like(E), np.zeros_like(E); bad = np.zeros(E.shape, bool); Q = np.zeros(E.shape, np.int32); rm, zm = np.ones_like(E), np.zeros_like(E); W = np.zeros_like(E); rows_k = k; rows_k2 = np.roll(k, -1, 1); rb = m["ring_between"]; QT = np.zeros(E.shape, np.int32); WT = np.zeros_like(E)          # (and where the picture has the spot that is drawn there)
    for n, o in enumerate(O):
        i = np.arange(M + 1); k = i + o; ok = (k >= 0) & (k <= M); k = np.clip(k, 0, M); rm[:, n], zm[:, n] = middle(R, Z, R2[k], Z2[k]); t = np.clip((np.log(rm[:, n]) - u[0]) / step, 0, len(u) - 1.001); Q[:, n] = t; W[:, n] = t - Q[:, n]
        km = (rows_k + rows_k2[k]) / 2; qk = np.clip(km, 0, 1023.999); iq = qk.astype(int); f_ = qk - iq; gm = rb[iq, c] * (1 - f_) + rb[iq + 1, c] * f_; QT[:, n] = np.clip(gm, 0, len(u) - 1.001); WT[:, n] = np.clip(gm, 0, len(u) - 1.001) - QT[:, n]
        near = (i[:, None] < kept) | (k[:, None] < kept); bad[:, n] = ~ok[:, None] | (near & (o not in (0, -1))); E[:, n] = 2e-5 * np.abs(np.log(R / R2[k]))
    for h in eyes:
        e = m["base"] + h; true = ((m["between"] - e) / m["r"][:, None]).astype(np.float32); top = np.maximum.accumulate(true, 0); T = [true]
        while 2 ** len(T) <= len(true): d = 2 ** (len(T) - 1); x = T[-1].copy(); x[:-d] = np.maximum(x[:-d], T[-1][d:]); T.append(x)
        T = np.stack(T); P = ((zm - e) / rm).astype(np.float32); at = true[Q, c] * (1 - W) + true[Q + 1, c] * W; seen = np.maximum(at, P) >= top[Q, c] - 3e-4; E += np.abs(P - at) * np.where(seen, 1, .06) + .5 * np.abs(P - (true[QT, c] * (1 - WT) + true[QT + 1, c] * WT)) * np.where(seen, 1, .02)

        def passed(qa, pa, qb, pb):
            lo, hi = np.minimum(qa, qb), np.maximum(qa, qb) + 1; l = np.log2(hi - lo + 1).astype(int); high = np.maximum(T[l, lo, c], T[l, hi + 1 - 2 ** l, c]); return np.where(high >= top[lo, c] - 1e-6, np.maximum(0, high - np.maximum(pa, pb)), 0)
        fromleft[1:, :-1] += passed(Q[:-1, 1:], P[:-1, 1:], Q[1:, :-1], P[1:, :-1]); fromright[:, 1:] += passed(Q[:, :-1], P[:, :-1], Q[:, 1:], P[:, 1:])
    E[bad] = np.inf; D = np.full(E.shape, np.inf); came = np.zeros(E.shape, bool); D[0, K] = 0; none = np.full(C, np.inf)
    for i in range(M + 1):
        for n in range(N):
            if i == 0 and O[n] <= 0: continue
            a = D[i - 1, n + 1] + fromleft[i, n] if i and n + 1 < N else none; b = D[i, n - 1] + fromright[i, n] if n else none; left = a <= b; came[i, n] = left; D[i, n] = np.minimum(a, b) + E[i, n]
    assert np.isfinite(D[M, K]).all(); out = np.zeros((C, 2 * M), np.uint8); i, n = np.full(C, M), np.full(C, K)
    for s_ in range(2 * M - 1, -1, -1): left = came[i, n, c]; out[:, s_] = left; i, n = np.where(left, i - 1, i), np.where(left, n + 1, n - 1)
    return out


def wrong(R, Z, k_, left, m, eye, span=(-3., 6.), fine=.03):
    """What a visitor sees halfway between two bearings, direction by direction: the share where the mesh shows something else
    than the measured ground does (over 1.35 times as far off or as near, or sky for land), beyond 250 m; the skyline's error;
    and how far the picture is drawn from its place (degrees, the worst thousandth of what is seen)."""
    M, C = R.shape[0] - 1, R.shape[1]; c = np.arange(C); R2, Z2 = np.roll(R, -1, 1), np.roll(Z, -1, 1); i, k = np.zeros(C, int), np.zeros(C, int); rs, ps, ks = [], [], []; kn = np.roll(k_, -1, 1)
    for s_ in range(2 * M + 1):
        rm, zm = middle(R[i, c], Z[i, c], R2[k, c], Z2[k, c]); rs.append(rm); ps.append((zm - eye) / rm); ks.append((k_[i, c] + kn[k, c]) / 2)
        if s_ < 2 * M: i, k = i + left[:, s_], k + 1 - left[:, s_]
    rs, ps, ks = np.stack(rs), np.stack(ps), np.stack(ks); el = np.tan(np.radians(np.arange(*span, fine)))[:, None]; tp = (m["between"] - eye) / m["r"][:, None]

    def first(r_, p_):
        top = np.maximum.accumulate(p_, 0); out = np.stack([np.searchsorted(top[:, j], el[:, 0]) for j in range(C)], 1); hit = out < len(top); return np.where(hit, np.take_along_axis(np.broadcast_to(r_, p_.shape), np.minimum(out, len(top) - 1), 0), 1e9)
    a, b = first(rs, ps), first(m["r"][:, None], tp); far = np.minimum(a, b) > 260; off = far & (np.abs(np.log(a / b)) > np.log(1.35)); sky = np.degrees(np.arctan(ps.max(0)) - np.arctan(tp.max(0))); f2 = np.asarray(m["r"])[tp.argmax(0)] > 260
    pulled = []
    for x in range(0, C, 2):
        g_ = np.interp(np.arange(len(m["r"])), m["ring_between"][:, x] + 1e-7 * np.arange(1025), np.arange(1025.)); vis = (tp[:, x] >= np.maximum.accumulate(tp[:, x]) - 1e-9) & (m["r"] > 260); pulled.append(np.abs(np.arctan(np.interp(g_[vis], ks[:, x], ps[:, x])) - np.arctan(tp[vis, x])))
    pulled = np.concatenate(pulled); return off.sum() / C * fine, np.abs(sky[f2]).max() if f2.any() else 0, np.degrees(np.quantile(pulled, .999)) if len(pulled) else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--rows", type=int, default=240); ap.add_argument("--from", dest="start", type=float, default=250.0); ap.add_argument("--try", dest="dry", action="store_true"); a = ap.parse_args()
    k, m = rows_of(a.dir, a.rows, a.start); assert (np.diff(k, axis=0) >= 0).all() and np.allclose(k[-1], 1024, atol=.01); R, Z = points(k, m); left = join(R, Z, k, m); line = []
    old = np.repeat(np.linspace(0, 1024, 193)[:, None], 1024, 1); Ro, Zo = points(old, m); straight = lambda n: np.tile(np.array([1, 0], np.uint8), (1024, n))
    for h in (2., 5., 12., 30.):
        eye = m["base"] + h; line.append(f"{h:.0f} m " + ", ".join("%s %.3f/%.2f/%.2f" % ((n,) + wrong(*q, m, eye)) for n, q in (("even", (Ro, Zo, old, straight(192))), ("joined", (R, Z, k, left)))))
    print(os.path.basename(os.path.normpath(a.dir)), "wrong (degrees up and down, mean over the bearings) / skyline at worst / picture off its place, from " + "; ".join(line) + f"; rows leave {np.median(m['left']):.3f} degrees, {m['left'].max():.3f} at worst")
    if not a.dry: np.savez_compressed(os.path.join(a.dir, "mesh.npz"), k=k.astype(np.float32), left=left)

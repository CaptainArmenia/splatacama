"""What each training view shows of the shore rocks (near_fit.py --shore), a bit a pixel: `open`, sea and sky (shore_mask.py), before which nothing may stand; `other`, all that isn't one of the given points' surfaces: the ground before
them, land behind them, rock no two photos agreed on, and a seam of two pixels along the outlines, where rock and water mix. There the trainer sees its own drawing, so that nothing is learnt from it."""
import re
import cv2, numba as nb, numpy as np
from concurrent.futures import ThreadPoolExecutor
from shore_lib import Shore


@nb.njit(fastmath=True, cache=True)
def nearest(P, r, c, F, w, h, q):          # the points' least depth per q x q pixels of a photo
    z_ = np.full((h // q, w // q), np.float32(1e9))
    for i in range(len(P)):
        x, y, z = P[i, 0] - c[0], P[i, 1] - c[1], P[i, 2] - c[2]; d = r[2, 0] * x + r[2, 1] * y + r[2, 2] * z
        if d < 1: continue
        u = int(((r[0, 0] * x + r[0, 1] * y + r[0, 2] * z) / d * F + w / 2) / q); v = int(((r[1, 0] * x + r[1, 1] * y + r[1, 2] * z) / d * F + h / 2) / q)
        if u >= 0 and v >= 0 and u < w // q and v < h // q: z_[v, u] = min(z_[v, u], d)
    return z_


@nb.njit(fastmath=True, cache=True, nogil=True)          # (called from several threads: not parallel itself)
def alone(z, ri, ci, R, C, F, w, h, q):          # per cell: whether no other photo has that place in its picture
    o = np.ones(z.shape, np.uint8)
    for v in range(z.shape[0]):
        for u in range(z.shape[1]):
            if z[v, u] > 1e8: continue
            x, y, d = ((u + .5) * q - w / 2) / F * z[v, u], ((v + .5) * q - h / 2) / F * z[v, u], z[v, u]; X = ri[0, 0] * x + ri[1, 0] * y + ri[2, 0] * d + ci[0]; Y = ri[0, 1] * x + ri[1, 1] * y + ri[2, 1] * d + ci[1]; Z = ri[0, 2] * x + ri[1, 2] * y + ri[2, 2] * d + ci[2]
            for j in range(len(C)):
                a, b, c = X - C[j, 0], Y - C[j, 1], Z - C[j, 2]; e = R[j, 2, 0] * a + R[j, 2, 1] * b + R[j, 2, 2] * c
                if e > 1 and abs((R[j, 0, 0] * a + R[j, 0, 1] * b + R[j, 0, 2] * c) / e * F) < w / 2 - 20 and abs((R[j, 1, 0] * a + R[j, 1, 1] * b + R[j, 1, 2] * c) / e * F) < h / 2 - 20: o[v, u] = 0; break
    return o


@nb.njit(fastmath=True, cache=True, nogil=True)
def drawn(P, K, r, c, F, w, h, q):          # the nearest points' colours per cell
    z = np.full((h // q, w // q), np.float32(1e9)); o = np.zeros((h // q, w // q, 3), np.float32)
    for i in range(len(P)):
        x, y, t = P[i, 0] - c[0], P[i, 1] - c[1], P[i, 2] - c[2]; d = r[2, 0] * x + r[2, 1] * y + r[2, 2] * t
        if d < 1: continue
        u = int(((r[0, 0] * x + r[0, 1] * y + r[0, 2] * t) / d * F + w / 2) / q); v = int(((r[1, 0] * x + r[1, 1] * y + r[1, 2] * t) / d * F + h / 2) / q)
        if u >= 0 and v >= 0 and u < w // q and v < h // q and d < z[v, u]: z[v, u] = d; o[v, u] = K[i]
    return z, o


def alike(E, i, P, K, land, q=6):          # per cell: do the given points look like what the photo shows there? (0.5 to 0.75 where they are its surface, 0.2 where something nobody measured stands in front of them)
    z, o = drawn(P, K, E.R[i], E.C[i], E.F, E.W, E.H, q); size = z.shape[::-1]; im = cv2.resize(E.photo(i), size, interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32); have = ((z < 1e8) & (cv2.resize(land.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0)).astype(np.float32); g = lambda x: cv2.GaussianBlur(x, (0, 0), 4); w = g(have) + 1e-6; L = np.array([.3, .59, .11], np.float32)
    A, B = o @ L * have, im @ L * have; a, b = g(A) / w, g(B) / w; r = (g(A * B) / w - a * b) / np.sqrt(np.maximum((g(A * A) / w - a * a) * (g(B * B) / w - b * b), 1)); ca, cb = (np.stack([g(x[..., k] * have) / w for k in range(3)], -1) for x in (o, im)); hue = np.abs(ca / np.maximum(ca.sum(-1, keepdims=True), 1) - cb / np.maximum(cb.sum(-1, keepdims=True), 1)).sum(-1)
    return (r > .35) & (np.abs(np.log2((b + 4) / (a + 4))) < .5) & (hue < .05)


def ours(E, i, P, d, q=6, seam=1, K=None):          # 0: other, 1: the points' surface, 2: open
    m = E.mask(i); z = nearest(P, E.R[i], E.C[i], E.F, E.W, E.H, q); k = np.ones((3, 3), np.uint8); z = np.where(z < 1e8, z, cv2.erode(z, k)); j = E.beside(i, E.have); only = cv2.resize(alone(z, E.R[i], E.C[i], E.R[j], E.C[j], E.F, E.W, E.H, q) if j else np.ones(z.shape, np.uint8), (E.W, E.H), interpolation=cv2.INTER_NEAREST) > 0; z = cv2.resize(z, (E.W, E.H), interpolation=cv2.INTER_NEAREST); land = m == 0; on = land & (z < 1e8) & (d > 0) & (np.abs(d - z) < .04 * z + .4); off = (d > 0) & ~on
    on = (cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0) & land & ~cv2.erode(off.astype(np.uint8), k).astype(bool); near = cv2.dilate(on.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; on |= near & land & (z < 1e8) & (d == 0)          # (along an outline nothing is measured, but it's the rock's)
    only &= land & (z < 1e8) & ~on
    if K is None: only[:] = False
    elif only.mean() > .0003: only &= cv2.resize(alike(E, i, P, K, land, q).astype(np.uint8), (E.W, E.H), interpolation=cv2.INTER_NEAREST) > 0
    B_ = np.ones((29, 29), np.uint8); on |= only | land & (z < 1e8) & (d == 0) & (cv2.dilate(on.astype(np.uint8), B_) > 0) & (cv2.dilate((m == 1).astype(np.uint8), B_) > 0)          # (where no other photo reaches, this one's own depth is a guess: 27 m on a crest 130 m away, which was taken for something in front of it, and the crest stayed a row of big soft discs, Pirca Las Locitas; only where the points look like the photo there, because something close to the drone may stand before them. And a rock's upper edge against the sky, where shore_whole.py went on by its colour)
    s = np.ones((2 * seam + 1,) * 2, np.uint8); o = np.zeros(m.shape, np.uint8); o[cv2.erode(on.astype(np.uint8), s) > 0] = 1; o[cv2.erode((m > 0).astype(np.uint8), s) > 0] = 2; return o


def bits(scene, V, P, say=print, K=None):
    E = Shore(scene); at = {n: k for k, n in enumerate(E.names)}; w, h = (int(q) for q in V["size"]); who = [at[re.sub(r"_[^_.]+(\.JPG)$", r"\1", str(n))] for n in V["names"]]; ids = sorted(set(who)); P = np.ascontiguousarray(P.astype(np.float64)); K = None if K is None else np.ascontiguousarray(np.asarray(K).astype(np.float32)); X, Y = np.meshgrid(np.arange(w) + .5 - w / 2, np.arange(h) + .5 - h / 2)
    with ThreadPoolExecutor(6) as ex: O = dict(zip(ids, ex.map(lambda i: ours(E, i, P, E.depths([i])[i] if i in E.have else np.zeros((E.H, E.W), np.float32), K=K), ids)))
    def one(v):
        i = who[v]; d = (np.stack([X / V["f"][v], Y / V["f"][v], np.ones_like(X)], -1) @ (V["R"][v].astype(float) @ E.R[i].T)).astype(np.float32); o = cv2.remap(O[i], d[..., 0] / d[..., 2] * np.float32(E.F) + np.float32(E.W / 2 - .5), d[..., 1] / d[..., 2] * np.float32(E.F) + np.float32(E.H / 2 - .5), cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0); return np.packbits(o == 2), np.packbits(o == 0), float((o == 1).mean()), float((o == 2).mean())
    with ThreadPoolExecutor(5) as ex: L = list(ex.map(one, range(len(who))))
    say(f"of the views' picture {np.mean([q[2] for q in L]):.0%} shows the rocks, {np.mean([q[3] for q in L]):.0%} open sea and sky, the rest teaches nothing"); return {v: q[0] for v, q in enumerate(L)}, {v: q[1] for v, q in enumerate(L)}

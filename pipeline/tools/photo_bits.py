"""photo_bits.py   loose pieces of a splat file, held against the photos (near_crumbs.py's)
cells() and together() find what hangs together; choose() the photos to look at; draw() makes a view with everything and without the pieces in one go; weigh() asks which of the two is nearer to the photo."""
import numba, numpy as np


@numba.njit(cache=True)
def both(enu, cov6, opacity, rgb, bit, Rc, tc, fl, cx, cy, W, H, back, I, J, N, Q):          # one view with everything, and without the bits, in one go (near_keep.py's picture(), with two layers of what is let through). N: the foremost bit in each pixel; Q: how open the view is behind the bits
    n = enu.shape[0]; sel = np.empty(n, np.int32); dep = np.empty(n, np.float32); m = 0
    for i in range(n):
        pz = Rc[2, 0] * enu[i, 0] + Rc[2, 1] * enu[i, 1] + Rc[2, 2] * enu[i, 2] + tc[2]
        if pz < .2: continue
        px = Rc[0, 0] * enu[i, 0] + Rc[0, 1] * enu[i, 1] + Rc[0, 2] * enu[i, 2] + tc[0]; py = Rc[1, 0] * enu[i, 0] + Rc[1, 1] * enu[i, 1] + Rc[1, 2] * enu[i, 2] + tc[1]; u = fl * px / pz + cx; v = fl * py / pz + cy
        if u < -40 or u > W + 40 or v < -40 or v > H + 40: continue
        sel[m] = i; dep[m] = pz; m += 1
    order = np.argsort(dep[:m]); T = np.ones((H, W, 2), np.float32); I[:] = 0; J[:] = 0; N[:] = -1
    for k in range(m):
        i = sel[order[k]]; x, y, z = enu[i, 0], enu[i, 1], enu[i, 2]; pz = Rc[2, 0] * x + Rc[2, 1] * y + Rc[2, 2] * z + tc[2]; px = Rc[0, 0] * x + Rc[0, 1] * y + Rc[0, 2] * z + tc[0]; py = Rc[1, 0] * x + Rc[1, 1] * y + Rc[1, 2] * z + tc[1]; u = fl * px / pz + cx; v = fl * py / pz + cy
        j00 = fl / pz; j02 = -fl * px / (pz * pz); j12 = -fl * py / (pz * pz); m0 = j00 * Rc[0, 0] + j02 * Rc[2, 0]; m1 = j00 * Rc[0, 1] + j02 * Rc[2, 1]; m2 = j00 * Rc[0, 2] + j02 * Rc[2, 2]; n0 = j00 * Rc[1, 0] + j12 * Rc[2, 0]; n1 = j00 * Rc[1, 1] + j12 * Rc[2, 1]; n2 = j00 * Rc[1, 2] + j12 * Rc[2, 2]
        a, b, c, d, e, f = cov6[i, 0], cov6[i, 1], cov6[i, 2], cov6[i, 3], cov6[i, 4], cov6[i, 5]; t0 = a * m0 + b * m1 + c * m2; t1 = b * m0 + d * m1 + e * m2; t2 = c * m0 + e * m1 + f * m2; sxx = m0 * t0 + m1 * t1 + m2 * t2 + .3; sxy = n0 * t0 + n1 * t1 + n2 * t2
        t0 = a * n0 + b * n1 + c * n2; t1 = b * n0 + d * n1 + e * n2; t2 = c * n0 + e * n1 + f * n2; syy = n0 * t0 + n1 * t1 + n2 * t2 + .3; det = sxx * syy - sxy * sxy
        if det <= 1e-9: continue
        r = min(int(np.ceil(3 * np.sqrt(max(sxx, syy)))), 120); iu, iv = int(u), int(v); ca, cb, cc = syy / det, -sxy / det, sxx / det; op = opacity[i]; r0, r1, r2 = rgb[i, 0], rgb[i, 1], rgb[i, 2]; stays = bit[i] < 0
        for yy in range(max(0, iv - r), min(H, iv + r + 1)):
            dy = yy + .5 - v
            for xx in range(max(0, iu - r), min(W, iu + r + 1)):
                t, q = T[yy, xx, 0], T[yy, xx, 1]
                if t < .004 and q < .004: continue
                dx = xx + .5 - u; p = -.5 * (ca * dx * dx + cc * dy * dy) - cb * dx * dy
                if p < -4.5: continue
                al = min(op * np.exp(p), .99); w = al * t; I[yy, xx, 0] += w * r0; I[yy, xx, 1] += w * r1; I[yy, xx, 2] += w * r2; T[yy, xx, 0] = t * (1 - al)
                if stays: w = al * q; J[yy, xx, 0] += w * r0; J[yy, xx, 1] += w * r1; J[yy, xx, 2] += w * r2; T[yy, xx, 1] = q * (1 - al)
                elif w > .1 and N[yy, xx] < 0: N[yy, xx] = bit[i]
    for yy in range(H):
        for xx in range(W):
            for c_ in range(3): I[yy, xx, c_] += T[yy, xx, 0] * back[c_]; J[yy, xx, c_] += T[yy, xx, 1] * back[c_]
            Q[yy, xx] = T[yy, xx, 1]


@numba.njit(parallel=True, cache=True)
def draw(enu, cov6, opacity, rgb, bit, Rcs, tcs, fl, cx, cy, W, H, back, I, J, N, Q):
    for q in numba.prange(Rcs.shape[0]): both(enu, cov6, opacity, rgb, bit, Rcs[q], tcs[q], fl, cx, cy, W, H, back, I[q], J[q], N[q], Q[q])


@numba.njit(cache=True)
def weigh(X, Y, O, N, Q, n):          # for each bit, in the pixels where it is the foremost: how many differ, the square of that difference, and how much farther from the photo the picture with it is than the one without. Where nothing solid is behind it (the app shows the painted ground or the sky there, which aren't drawn here): only whether it looks like the photo, which speaks for it
    out = np.zeros((n, 3))
    for y in range(X.shape[0]):
        for x in range(X.shape[1]):
            k = N[y, x]
            if k < 0: continue
            a = 0.; b = 0.; c = 0.
            for t in range(3): d = X[y, x, t] - Y[y, x, t]; a += d * d; d = X[y, x, t] - O[y, x, t]; b += d * d; d = Y[y, x, t] - O[y, x, t]; c += d * d
            if Q[y, x] > .3:
                if b < 1200: out[k, 0] += 1; out[k, 1] += 1200 - b; out[k, 2] -= 1200 - b
            elif a > 48: out[k, 0] += 1; out[k, 1] += a; out[k, 2] += b - c
    return out


@numba.njit(cache=True)
def cells(P, S, Q, gap, lo, n, code):          # the cells each splat covers, along its axes out to 1.4 sigma: the cell's number, and the splat's in the last 23 bits
    c = 0
    for i in range(len(P)):
        k = [max(1, int(np.ceil(1.4 * S[i, t] / (gap * .6)))) if S[i, t] * 1.4 > gap * .4 else 0 for t in range(3)]
        for x in range(-k[0], k[0] + 1):
            for y in range(-k[1], k[1] + 1):
                for z in range(-k[2], k[2] + 1):
                    u, v, w = x / max(k[0], 1), y / max(k[1], 1), z / max(k[2], 1)
                    if u * u + v * v + w * w > 1.01: continue
                    u, v, w = u * 1.4 * S[i, 0], v * 1.4 * S[i, 1], w * 1.4 * S[i, 2]; p0 = P[i, 0] + Q[i, 0, 0] * u + Q[i, 0, 1] * v + Q[i, 0, 2] * w; p1 = P[i, 1] + Q[i, 1, 0] * u + Q[i, 1, 1] * v + Q[i, 1, 2] * w; p2 = P[i, 2] + Q[i, 2, 0] * u + Q[i, 2, 1] * v + Q[i, 2, 2] * w
                    if c < len(code): code[c] = (((int((p0 - lo[0]) / gap) * n[1] + int((p1 - lo[1]) / gap)) * n[2] + int((p2 - lo[2]) / gap)) << 23) | i
                    c += 1
    return c


@numba.njit(cache=True)
def together(code, count, steps):          # which splats touch: a number for each piece (code: sorted)
    up = np.arange(count, dtype=np.int32); m = 1
    for k in range(1, len(code)): m += (code[k] >> 23) != (code[k - 1] >> 23)
    cell, rep = np.empty(m, np.int64), np.empty(m, np.int32); m = 0

    def find(i):
        while up[i] != i: up[i] = up[up[i]]; i = up[i]
        return i
    for k in range(len(code)):
        c, i = code[k] >> 23, np.int32(code[k] & 8388607)
        if m == 0 or cell[m - 1] != c: cell[m] = c; rep[m] = i; m += 1
        else: up[find(i)] = find(rep[m - 1])
    for s in steps:
        j = 0
        for k in range(m):
            while j < m and cell[j] < cell[k] + s: j += 1
            if j == m: break
            if cell[j] == cell[k] + s: up[find(rep[j])] = find(rep[k])
    for i in range(count): up[i] = find(i)
    return up


def choose(D, views, least=1.):          # the views that between them show every piece --views times, from its nearest (D: pieces x views, how far off, inf = not in it): their numbers
    can = np.isfinite(D) & (D <= np.nan_to_num(np.sort(D, 1)[:, min(views * 2, D.shape[1]) - 1:][:, :1], posinf=1e9)); need = np.full(len(D), float(views)); want = np.zeros(D.shape[1], bool)
    while True:
        gain = (can * np.minimum(need, 1)[:, None]).sum(0); gain[want] = 0; t = int(gain.argmax())
        if gain[t] < least: return np.flatnonzero(want)
        want[t] = True; need = np.maximum(need - can[:, t], 0)

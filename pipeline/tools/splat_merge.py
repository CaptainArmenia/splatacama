"""splat_merge.py   splats taken out of a scene are taken over by the nearest that stay (used by near_keep.py for what lies farther off)
Rock 80 m away is one layer of splats, each a pixel or two wide for a visitor. Take half of them away and the sea shines through. So each one that goes is added to its nearest neighbour that stays, of much the same colour and lying the same way: that one gets the middle, the spread and
the mean colour of the two (their first two moments, by how much each covers), so it's a little larger and nothing opens. Only for what is a pixel or so wide: near by it would blur."""
import numpy as np
from scipy.spatial import cKDTree


def quaternions(R):          # of rotations (n, 3, 3), the largest part first worked out: steady everywhere
    m = R; t = np.stack([1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2], 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]], 1); w = t.argmax(1); s = 2 * np.sqrt(np.maximum(np.take_along_axis(t, w[:, None], 1)[:, 0], 1e-12)); a, b, c = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]; d, e, f = m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1]; L = s / 4
    A = np.stack([np.stack([L, a / s, b / s, c / s], 1), np.stack([a / s, L, d / s, e / s], 1), np.stack([b / s, d / s, L, f / s], 1), np.stack([c / s, e / s, f / s, L], 1)], 1); q = A[np.arange(len(R)), w]; return q / np.linalg.norm(q, axis=1, keepdims=True)


def rows(mu, C, rgb, op, Rv, k):          # middles and spreads in metres (east, north, up) -> a .splat file's rows
    e, v = np.linalg.eigh(C); V = np.einsum("ij,njk->nik", Rv, v); V[:, :, 0] *= np.sign(np.linalg.det(V))[:, None]; o = np.zeros((len(mu), 32), np.uint8); o[:, :12] = np.ascontiguousarray((mu * k @ Rv.T).astype(np.float32)).view(np.uint8).reshape(-1, 12); o[:, 12:24] = np.ascontiguousarray((np.sqrt(np.maximum(e, 1e-10)) * k).astype(np.float32)).view(np.uint8).reshape(-1, 12); o[:, 24:27] = rgb.round().clip(0, 255); o[:, 27] = (op * 255).round().clip(0, 255); o[:, 28:32] = np.clip(np.round(quaternions(V) * 128 + 128), 0, 255); return o


def absorb(g, gone, stay, Rv, k, most=2.2, none=None, grow=1.):          # g: visitor.load's, changed in place; gone, stay: indices. Returns how many went into one that stays, and how many found none (their indices are added to the list `none`). most: no farther than so many of their widths together; grow: what took others over is so much wider than their spread (one splat for six on a solid surface leaves gaps between them otherwise)
    full = lambda c: c[:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(-1, 3, 3); P, col, op = g["enu"], g["rgb"].astype(np.float64), g["opacity"].astype(np.float64); sg = np.sort(g["sig"], 1); m = op * sg[:, 1] * sg[:, 2]
    if none is not None: none.append(np.asarray(gone))
    if not len(gone) or not len(stay): return 0, len(gone)
    nm = lambda i: np.linalg.eigh(full(g["cov6"][i]))[1][:, :, 0]; Ng, Ns = nm(gone), nm(stay); d, j = cKDTree(P[stay]).query(P[gone], k=min(6, len(stay)), workers=4); d, j = d.reshape(len(gone), -1), j.reshape(len(gone), -1); wide = sg[gone, 2][:, None] + sg[stay, 2][j]; turn = np.abs((Ng[:, None] * Ns[j]).sum(-1)); cost = (d / wide) ** 2 + ((col[gone][:, None] - col[stay][j]) ** 2).sum(-1) / (2 * 35 ** 2) + 2 * (1 - turn); cost[(d > most * wide) | (turn < .4)] = 1e9; b = cost.argmin(1); ok = cost[np.arange(len(b)), b] < 1e8; to = j[np.arange(len(b)), b][ok]; i = gone[ok]
    if none is not None: none[-1] = np.asarray(gone)[~ok]
    if not len(i): return 0, len(gone)
    n = len(stay); M = m[stay] + np.bincount(to, m[i], n); hit = np.bincount(to, minlength=n) > 0; add = lambda f, a, b_: np.stack([a[:, c] * m[stay] + np.bincount(to, b_[:, c] * m[i], n) for c in range(f)], 1) / M[:, None]; mu = add(3, P[stay], P[i]); rgb = add(3, col[stay], col[i]); sq = lambda p: np.stack([p[:, 0] * p[:, 0], p[:, 0] * p[:, 1], p[:, 0] * p[:, 2], p[:, 1] * p[:, 1], p[:, 1] * p[:, 2], p[:, 2] * p[:, 2]], 1); mid = P[stay]; C6 = add(6, g["cov6"][stay], g["cov6"][i] + sq(P[i] - mid[to])) - sq(mu - mid); h = np.flatnonzero(hit)
    C6[h] *= grow ** 2; C = full(C6[h]); e = np.linalg.eigvalsh(C); a = np.clip(M[h] / np.sqrt(np.maximum(e[:, 1] * e[:, 2], 1e-14)), op[stay][h], 1); s = stay[h]; g["b"][s] = rows(mu[h], C, rgb[h], a, Rv, k); g["enu"][s], g["cov6"][s], g["opacity"][s], g["rgb"][s], g["sig"][s] = mu[h], C6[h], a, rgb[h], np.sqrt(np.maximum(e, 1e-10)); return len(i), len(gone) - len(i)

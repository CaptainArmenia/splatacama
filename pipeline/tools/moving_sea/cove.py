"""cove.py <place>          in place of field.py, along.py and travel.py, where the waves run into a cove and end on a steep beach (beach.py)

There the way to the nearest shore says nothing: that is a wall of rock beside the wave. What counts is how far it still has to the beach, through the water. So:
- off: metres to the beach's line, the short way through the water (below 0: up the beach);
- along: where on the beach that way ends. Farther out all ways run close together, so there it is how far across the cove a place lies ("axis": the way the cove runs in, in degrees from north);
- arrival: how much later than elsewhere a wave ends its run there, in seconds. It breaks all along the beach at about the same time, wherever that is on the slope, so where it has less far to run up it is done sooner;
- runE, runN: the way it runs; rock: metres to the nearest rock that stands in the water. The land's mesh only knows the shore's; those that stand by themselves are found among the scene's splats.
Writes field.npz (the same names as field.py's, for the steps that follow) and cove.jpg to look at: the land's picture with a front every 4 seconds (red), the places along the beach (yellow), where waves break (white).
"""
import os, sys
import cv2, numba as nb, numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import binary_closing, distance_transform_edt as edt, gaussian_filter as gf
from beach import Beach
from place import Place, smooth
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import visitor

p = Place(sys.argv[1]); b = Beach(p); m = p.mesh(); w = p.beach["waves"]; C, last = m["C"], m["R"] - 1; west, east, south, north = p.beach["cove"]; P = .5; X = max(-west, east, -south, north); at = np.arange(-X, X, P) + P / 2; E, N = np.meshgrid(at, at); box = (E > west) & (E < east) & (N > south) & (N < north)


def to_go(x): x = np.maximum(x, 0); k, d, (a, g) = w["slow"], w["from"], w["pace"]; return np.where(x < d, np.sqrt(x / k), np.sqrt(d / k) + 2 / g * (np.sqrt(a + g * x) - np.sqrt(a + g * d)))          # seconds a front still runs


d = np.hypot(E, N); c = np.round((np.arctan2(E, N) % (2 * np.pi)) / (2 * np.pi) * C).astype(int) % C; ld = np.log(np.maximum(d, .05)); wet = np.zeros(E.shape, bool)          # what the land's mesh says is water
for q in range(C): s = c == q; lo = np.log(m["d"][:, q]); r = np.searchsorted(lo, ld[s]).clip(1, last); r = np.where(ld[s] - lo[r - 1] < lo[r] - ld[s], r - 1, r); wet[s] = m["water"][r, q]
s, x = b.at(E, N); s0, s1 = p.beach["ends"]; zone = (s > s0) & (s < s1) & (np.abs(x) < 25); shore = zone & (x > -9) & (x < 4); water = (wet | (zone & (x > 0) & (x < 12))) & box; water = binary_closing(water, iterations=2) | water; lab = cv2.connectedComponents((water | shore).astype(np.uint8))[1]; i0 = lab[np.unravel_index(np.argmin(np.where(shore, np.abs(x) + np.abs(s - (s0 + s1) / 2), 1e9)), x.shape)]; water &= lab == i0

T = np.full(E.shape, 1e9); A = np.zeros(E.shape); given = zone & (x > -9) & (x < 3); T[given] = x[given]; A[given] = s[given]


@nb.njit(cache=False)
def sweep(T, A, sea, given, h, rounds):          # the short way to the beach through the water, and where it ends
    H, W = T.shape
    for r in range(rounds):
        most = 0.
        for d in range(4):
            for y in (range(H) if d < 2 else range(H - 1, -1, -1)):
                for i in range(W):
                    x = i if d % 2 == 0 else W - 1 - i
                    if not sea[y, x] or given[y, x]: continue
                    ax, va = (T[y, x - 1], A[y, x - 1]) if x and (x == W - 1 or T[y, x - 1] < T[y, x + 1]) else (T[y, x + 1], A[y, x + 1]) if x < W - 1 else (1e9, 0.)
                    by, vb = (T[y - 1, x], A[y - 1, x]) if y and (y == H - 1 or T[y - 1, x] < T[y + 1, x]) else (T[y + 1, x], A[y + 1, x]) if y < H - 1 else (1e9, 0.)
                    if abs(ax - by) >= h: t, v = (ax + h, va) if ax < by else (by + h, vb)
                    else: t = .5 * (ax + by + np.sqrt(2 * h * h - (ax - by) ** 2)); ga, gb = t - ax, t - by; v = (va * ga + vb * gb) / max(ga + gb, 1e-9)
                    if t < T[y, x] - 1e-6: most = max(most, T[y, x] - t); T[y, x] = t; A[y, x] = v
        if most < 1e-3: return r + 1
    return rounds


rounds = sweep(T, A, water, given, P, 80); ok = (T < 1e8) & (water | given); far = edt(~ok, return_distances=False, return_indices=True); off, along = T[far[0], far[1]], A[far[0], far[1]]
def evened(v, levels):          # the more the farther out: a front in the middle of the cove doesn't follow every bend of the beach
    k = ok.astype(float); out, had = v.copy(), 0
    for sigma, from_, to in levels: q = gf(np.where(ok, v, 0), sigma / P) / np.maximum(gf(k, sigma / P), 1e-4); t = smooth(off, from_, to); out = np.where(gf(k, sigma / P) > .02, out * (1 - t) + q * t, out)
    return out
def standing():          # what of the scene stands in the water, or well over the beach where the waves run
    d = visitor.load(os.path.basename(p.scene), p.land + ".splat"); q = d["enu"]; k = (d["opacity"] > .5) & (d["sig"].max(1) < .6) & (np.abs(q[:, :2]) < X).all(1); i = tuple(((q[k][:, a] + X) / P).astype(int) for a in (1, 0)); top, many = np.full(E.shape, -99.), np.zeros(E.shape); np.maximum.at(top, i, q[k, 2]); np.add.at(many, i, 1); level, lean = p.sea(); level = level + E * lean[0] + N * lean[1]
    close = m["d"] < 140; on = zone & (x > -4.6) & (x < 3) & (many > 2); ground = level.copy(); ground[on] = np.maximum(LinearNDInterpolator(np.stack([m["E"][close], m["N"][close]], 1), m["U"][close])(np.stack([E[on], N[on]], 1)), level[on]); its = (many > 2) & ((on & (top > ground + .4)) | (water & ~(zone & (x < 1)) & (top > level - .15)))
    n, lab, st, mid = cv2.connectedComponentsWithStats(its.astype(np.uint8)); big = [i for i in range(1, n) if st[i, 4] >= 2]; print(len(big), "rocks by themselves:", ", ".join(f"({at[int(mid[i, 0])]:.0f}, {at[int(mid[i, 1])]:.0f}) {st[i, 4] * P * P:.0f} m2" for i in sorted(big, key=lambda i: np.hypot(mid[i, 0] - X / P, mid[i, 1] - X / P))[:12])); return np.isin(lab, big)


near = zone & (np.abs(x) < 16); off2, along2 = evened(off, [(5, 12, 24), (12, 26, 60)]), evened(along, [(3, 10, 22), (9, 28, 60)]); t = np.where(near, 1 - smooth(x, 9, 16), 0); off, along = off2 * (1 - t) + np.where(near, x, 0) * t, along2 * (1 - t) + np.where(near, s, 0) * t
turn = np.radians(p.beach["axis"] + 90); e0, n0 = p.beach["start"]; across = (E - e0) * np.sin(turn) + (N - n0) * np.cos(turn); k = smooth(off, 14, 60); along = along * (1 - k) + across * k; fine = np.arange(s0 - 30, s1 + 30, .25); low, mean, _ = b.lines(fine); early = np.interp(along, fine, gf(to_go(low - mean) - to_go(np.array(w["mean_run"])), 6 / .25, mode="nearest")); arrival = early * (1 - smooth(off, 9, 45)); gy, gx = np.gradient(gf(off, 2 / P), P); l = np.hypot(gx, gy) + 1e-6; rock = edt((water | (zone & (x < 4))) & ~standing()) * P
np.savez(p.at("field.npz"), off=off.astype(np.float32), along=along.astype(np.float32), arrival=arrival.astype(np.float32), runE=(-gx / l).astype(np.float32), runN=(-gy / l).astype(np.float32), rock=rock.astype(np.float32), wet=water | (zone & (x > -7) & (x < 4)), P=P, X=X); print(f"{rounds} rounds; the cove reaches {off[water].max():.0f} m from the beach; early or late by {arrival[water & (off < 12)].min():.1f} to {arrival[water & (off < 12)].max():.1f} s")
E2, N2 = np.meshgrid(np.arange(west, east, .25), np.arange(north, south, -.25)); im = p.from_above(E2, N2).astype(np.uint8); look = lambda a: cv2.remap(a.astype(np.float32), ((E2 + X) / P - .5).astype(np.float32), ((N2 + X) / P - .5).astype(np.float32), cv2.INTER_LINEAR); o, a_, r_, k = look(off), look(along), look(arrival), look(np.float32(water | given)) > .5
lo2, mean, _ = b.lines(a_); t = to_go(o - mean) - r_; im[(np.abs((t / 4 + .5) % 1 - .5) < .035) & k & (o > .3)] = (0, 0, 255); im[(np.abs((a_ / 10 + .5) % 1 - .5) < .02) & k] = (0, 220, 255); im[(np.abs(o - lo2) < .15) & k] = (255, 255, 255); cv2.imwrite(p.at("cove.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88])

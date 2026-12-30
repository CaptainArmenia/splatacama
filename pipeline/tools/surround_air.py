"""Surroundings from the photos: splats that hang in air the photos looked through ("floaters"), for surround_export.py.

A photo whose measured depth (surround_stereo.py --min-range 0) lies well behind a splat says there is nothing at the splat; one whose
depth is at the splat says there is. The trained model hides such splats from its own photos (each stands in line with something of its
colour), so it doesn't show there, but a visitor who walks aside sees them hang: feathers against the sky, pale puffs, shreds over a slope.
The verdict is a body's, not a splat's: single ones taken out of a solid surface leave holes in it.

usage as a module: air(folder, enu) -> through, there, seen: in how many photos a splat is in clear air, on something, in view
"""
import os
import cv2
import numba
import numpy as np


@numba.njit(parallel=True, cache=True)
def votes(x, R, C, F, W, H, near, far, w, h):
    n = x.shape[0]; through = np.zeros(n, np.int16); there = np.zeros(n, np.int16); seen = np.zeros(n, np.int16)
    for i in numba.prange(n):
        for j in range(R.shape[0]):
            a, b, c = x[i, 0] - C[j, 0], x[i, 1] - C[j, 1], x[i, 2] - C[j, 2]; z = R[j, 2, 0] * a + R[j, 2, 1] * b + R[j, 2, 2] * c
            if z < 1.0: continue
            u = (F * (R[j, 0, 0] * a + R[j, 0, 1] * b + R[j, 0, 2] * c) / z + W / 2) / W; v = (F * (R[j, 1, 0] * a + R[j, 1, 1] * b + R[j, 1, 2] * c) / z + H / 2) / H
            if u < .004 or v < .004 or u > .996 or v > .996: continue
            n_, f_ = near[j, int(v * h), int(u * w)], far[j, int(v * h), int(u * w)]
            if n_ <= 0: continue
            slack = .15 + .02 * z
            if z < n_ - slack: through[i] += 1; seen[i] += 1
            elif z <= f_ + slack: there[i] += 1; seen[i] += 1
    return through, there, seen


def depths(folder, name="near1", worst=55):
    """Every photo's measured depths: the nearest and the farthest within some 5 pixels, 0 where the measurement is weak. Sky: far away."""
    c = np.load(os.path.join(folder, "cameras.npz"), allow_pickle=True); O = np.load(os.path.join(folder, "open.npz"))["open"]; near, far = [], []; ids = []
    for i, n in enumerate(c["names"]):
        f = os.path.join(folder, name, f"{n}.npz")
        if not os.path.exists(f): continue
        q = np.load(f); d = q["depth"].astype(np.float32); d[(q["cost"] > worst)] = 0; h, w = d.shape; k = np.ones((9, 9), np.uint8); sky = cv2.erode((cv2.resize(O[i], (w, h), interpolation=cv2.INTER_NEAREST) == 1).astype(np.uint8), k) > 0
        lo = -cv2.dilate(np.where(d > 0, -d, -1e6).astype(np.float32), k); hi = cv2.dilate(d, k); lo[(lo > 1e5) | (d <= 0)] = 0; lo[sky] = hi[sky] = 1e5; near.append(lo); far.append(hi); ids.append(i)
    return c, np.stack(near), np.stack(far), np.array(ids)


def air(folder, enu, name="near1"):
    c, near, far, ids = depths(folder, name); h, w = near.shape[1:]
    return votes(np.ascontiguousarray(enu.astype(np.float64)), c["R"][ids].astype(np.float64), c["C"][ids].astype(np.float64), float(c["F"]), int(c["W"]), int(c["H"]), near, far, w, h)


def floaters(folder, enu, sig, opacity, near_=3.0, cell=.3, share=.55, chain=12.0, name="near1", cov6=None, big=.07, tell=print):
    """Which splats are floaters: those in blocks of `cell` metres where, all the splats round about taken together (weighted by the
    face they show), the photos look through more than they find something. Blocks no photo judges go the way of what they
    are joined to, up to `chain` metres on; joined to nothing, they go. Within `near_` metres of the centre nothing goes: there the photos stood among the splats."""
    from scipy.ndimage import gaussian_filter
    th, ok, seen = air(folder, enu, name); d = np.hypot(enu[:, 0], enu[:, 1]); s = np.sort(sig, 1); face = np.minimum(s[:, 1] * s[:, 2], .02) * opacity
    lo = np.array([-60., -60., np.quantile(enu[:, 2], .0002) - 1]); hi = np.array([60., 60., np.quantile(enu[:, 2], .9998) + 1]); shape = np.ceil((hi - lo) / cell).astype(int) + 1
    v = np.floor((enu - lo) / cell).astype(int); in_ = ((v >= 0) & (v < shape)).all(1); at = np.where(in_, np.ravel_multi_index(np.where(in_[:, None], v, 0).T, shape), 0); n = int(np.prod(shape))
    judged = in_ & (seen >= 2); add = lambda w: gaussian_filter(np.bincount(at[judged], w[judged], n).reshape(shape).astype(np.float32), 1.0, truncate=2)
    part = th / np.maximum(th + ok, 1); weight = add(face); through = add(face * part) / np.maximum(weight, 1e-12); sure = weight > 1e-6
    held = gaussian_filter(np.bincount(at[in_], (opacity[in_] > .1) * 1., n).reshape(shape).astype(np.float32), .6, truncate=2) > .3          # (blocks with something in them, and hardly a gap between)
    verdict = np.where(sure, through, np.nan); known = sure.copy()
    for _ in range(int(chain / cell)):          # what no photo judges goes the way of what it is joined to, block by block
        w = gaussian_filter(known.astype(np.float32), .8, truncate=1.3); new = held & ~known & (w > 1e-3)
        if not new.any(): break
        verdict[new] = (gaussian_filter(np.where(known, verdict, 0).astype(np.float32), .8, truncate=1.3) / np.maximum(w, 1e-6))[new]; known |= new
    verdict = np.where(known, verdict, np.where(held, 1, 0)); tell(f"{(held & ~sure).sum()} blocks of {held.sum()} judged by what they are joined to, {(held & ~known).sum()} joined to nothing")
    out = in_ & (d > near_) & (verdict.ravel()[at] > share); alone = in_ & (d > near_) & (seen >= 3) & (ok == 0) & (verdict.ravel()[at] > .3); out |= alone          # (and at a body's edge, what no photo at all finds)
    if cov6 is not None:          # large ones with their middle on the ground and an end in the air: pale veils that stand up from the model's rim
        q = np.flatnonzero(in_ & (d > near_) & ~out & (s[:, 2] > big)); c = cov6[q]; w, ax = np.linalg.eigh(np.stack([c[:, [0, 1, 2]], c[:, [1, 3, 4]], c[:, [2, 4, 5]]], 1)); bad = np.zeros(len(q), bool)
        for k in (2, 1):
            for e in (-1.6, 1.6): t, o_, _ = air(folder, enu[q] + e * np.sqrt(np.maximum(w[:, k:k + 1], 0)) * ax[:, :, k], name); bad |= (t >= 2) & (t > 1.5 * o_)
        out[q[bad]] = True; tell(f"{bad.sum()} of {len(q)} large splats have an end in the air")
    blind = in_ & (d > 2 * near_) & (seen == 0) & ~out & ((s[:, 2] > .14) | (opacity < .45)); out |= blind; tell(f"{blind.sum()} large or faint splats where no photo measured anything")          # (made up by the trainer: the land is the better guess there)
    tell(f"{out.sum()} splats go in all ({alone.sum()} single ones)"); return out


if __name__ == "__main__":          # surround_air.py <scene id> <exported .splat> <out .splat>
    import sys
    import visitor
    m = visitor.load(sys.argv[1], sys.argv[2]); out = floaters(os.path.join(visitor.WORK, "env2", sys.argv[1]), m["enu"], m["sig"], m["opacity"], cov6=m["cov6"]); m["b"][~out].tofile(sys.argv[3])

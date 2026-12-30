"""giveback.py <scene> <teacher.splat> <before.splat> <learned.splat> <out.splat> --cap 2000000 [--reach 90] [--pic f.jpg] [--dry]
After the learning (tools/near_student.py): where the ground came out worse than it went in, the splats from before the learning come back. The learning puts splats that hardly show to use elsewhere, and its limit on what a place may lose counted squares of 4 to 8 m: a spot of two or
three metres inside one of them could lose nearly all it had. (It counts spots of 2 m since the same afternoon; this finds what is left, in Pirca 2's phone file 235 spots instead of 303.) Pirca 2 of Caleta Ardiles, 30 Dec 2026: 81 splats became 7, 57 m from the middle, and the painted ground showed in a hole two metres wide, on the computer's file and on the phones' one; the log had named the place ("LOOK, worse than before").
Whole scene, before and after are drawn from straight above, five centimetres a pixel, and compared in squares of 25 cm. A spot counts where it is off by more than --off grey levels now and by --worse more than before, from --least m2 on; with --ring metres round it, it gets its old splats and gives up the new ones.
For the limit (--cap) as many of the least others go, by their size as a visitor sees them (--close); nothing beyond --reach is touched. Nothing new comes in: before and after are both the same scene. Half a minute, 5 GB."""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools")); import cv2, numpy as np, visitor, near_refit as nr
from scipy import ndimage as ni
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "teacher", "before", "learned", "out")]
ap.add_argument("--cap", type=int, default=0); ap.add_argument("--reach", type=float, default=90); ap.add_argument("--px", type=float, default=.05); ap.add_argument("--off", type=float, default=18); ap.add_argument("--close", type=float, default=2.5, help="metres from which a visitor sees what lies within reach: how much a near splat's size counts when some have to go. With 6 it was fine detail beside the pirca that went"); ap.add_argument("--worse", type=float, default=10); ap.add_argument("--least", type=float, default=.5, help="m2"); ap.add_argument("--ring", type=float, default=.6, help="metres"); ap.add_argument("--plain", action="store_true"); ap.add_argument("--pic"); ap.add_argument("--dry", action="store_true")
a = ap.parse_args(); t0 = time.time(); B = 5; q = a.px * B; m = int(2 * (a.reach + 3) / q); n = m * B; F = 3000 / a.px; AIR = np.array([115, 150, 172], np.float32); cam = (np.array([[1., 0, 0], [0, -1, 0], [0, 0, -1]]), np.array([0, 0, 3000.]), F, n / 2, n / 2, 1.9 * nr.METRE * F); nr.numba.set_num_threads(8)


def above(f, fine):          # a file from straight above, in squares of 25 cm: its colours, and how much lets the ground below through
    g = visitor.load(a.scene, f); k = np.hypot(g["enu"][:, 0], g["enu"][:, 1]) < a.reach + 6; o = nr.aims(nr.FIELD(g, k), [cam], n, n, not a.plain, 1, fine=fine)[0].reshape(m, B, m, B, 4).astype(np.float32).mean((1, 3)); return o[..., :3] + o[..., 3:] / 255 * AIR, o[..., 3], g


at = lambda e: ((m / 2 - e[:, 1] / q).astype(int).clip(0, m - 1), (e[:, 0] / q + m / 2).astype(int).clip(0, m - 1)); r_ = lambda e: np.hypot(e[:, 0], e[:, 1])
W, open_, _ = above(a.teacher, 2); X, _, g0 = above(a.before, 1); Y, _, g1 = above(a.learned, 1); y, x = np.mgrid[:m, :m]; near = np.hypot(x + .5 - m / 2, y + .5 - m / 2) * q < a.reach; on = (open_ < 60) & near; d0, d1 = (np.abs(v - W).mean(-1) for v in (X, Y)); off = lambda d: f"{(d[on] > 12).mean():.2%} of the ground over 12 levels, {(d[on] > 25).mean():.2%} over 25"
bad = cv2.morphologyEx((on & (d1 > a.off) & (d1 > d0 + a.worse)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); lab, k = ni.label(bad, np.ones((3, 3))); size = np.bincount(lab.ravel(), minlength=k + 1) * q * q; size[0] = 0; take = size >= a.least; bad = take[lab]; w = int(2 * a.ring / q) | 1; spot = cv2.dilate(bad.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, w))) > 0
print(f"{visitor.site(a.scene)}, from above out to {a.reach:.0f} m: before the learning {off(d0)}; after it {off(d1)}. {take.sum()} spots came out worse, {size[take].sum():.0f} m2; {time.time() - t0:.0f} s"); mids = ni.center_of_mass(lab > 0, lab, np.arange(1, k + 1)) if k else []
for i in np.argsort(-size)[:8]:
    if take[i]: y_, x_ = mids[i - 1]; print(f"   {size[i]:5.1f} m2 at {(x_ + .5 - m / 2) * q:.0f},{(m / 2 - y_ - .5) * q:.0f}")
if a.pic:
    T = np.where(spot[..., None], np.array([200, 0, 255], np.float32) * .55 + W[..., ::-1] * .45, W[..., ::-1]); R = []          # (the largest spots, 12 m wide: whole, before, after; pink: gets its old splats)
    for i in np.argsort(-size)[:8]:
        if take[i]: y_, x_ = (int(np.clip(v, 24, m - 25)) for v in mids[i - 1]); R.append(np.hstack([cv2.resize(v[y_ - 24:y_ + 24, x_ - 24:x_ + 24], (300, 300), interpolation=cv2.INTER_CUBIC) for v in (W[..., ::-1], X[..., ::-1], Y[..., ::-1], T)]))
    if R: cv2.imwrite(a.pic, np.vstack(R).clip(0, 255).astype(np.uint8), [1, 90]); print(f"   -> {a.pic}: whole, before, after, the spot")
if a.dry: sys.exit()
i0, i1 = (spot[at(g["enu"])] & (r_(g["enu"]) < a.reach) for g in (g0, g1)); b, e, new = np.concatenate([g1["b"][~i1], g0["b"][i0]]), np.concatenate([g1["enu"][~i1], g0["enu"][i0]]), np.r_[np.zeros((~i1).sum(), bool), np.ones(i0.sum(), bool)]; over = len(b) - a.cap if a.cap else 0
if over > 0: z = np.sort(b[:, 12:24].copy().view("<f4"), 1); v = z[:, 1] * z[:, 2] * b[:, 27] / np.maximum(r_(e) - visitor.limits(a.scene)["around"], a.close) ** 2; v[new | (r_(e) >= a.reach)] = np.inf; keep = np.ones(len(b), bool); keep[np.argpartition(v, over)[:over]] = False; b = b[keep]
b.tofile(a.out + ".new"); os.replace(a.out + ".new", a.out); print(f"-> {a.out}: {i0.sum():,} splats from before instead of {i1.sum():,}" + (f", {over:,} of the least others out for the limit" if over > 0 else "") + f"; {len(b):,} splats; {time.time() - t0:.0f} s")
if take.any(): print("   now " + off(np.abs(above(a.out, 1)[0] - W).mean(-1)))

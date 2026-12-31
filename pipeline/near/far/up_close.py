"""up_close.py <scene> <file.splat> <painted land's version> [how many=4]   places from which the app's camera looks at things 2 to 4.5 m off (near_keep.stands: its own rule), nothing nearer than 1.2 m, at least 4 m from each other. Printed as "e,n,u>e,n,u", for lookp.sh; NEAR=1 both.sh takes its pictures.
Why: the numbers are averages over the views visitors have most, from 8 to 40 m off. At Pirca del Rubio Mugre a computer's file learned down from 3.0 to 2.0 million splats looked the same in all of those, and its gravel and bushes had turned to bristles from 3 m away (30 Dec 2026)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools")); import argparse, numpy as np, visitor, near_keep, near_middle
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "src", "land")]; ap.add_argument("n", type=int, nargs="?", default=4); ap.add_argument("--of", type=int, default=400); a = ap.parse_args()
g = visitor.load(a.scene, a.src); L = visitor.limits(a.scene); land = near_middle.painted(f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.land}"); E = g["enu"][g["opacity"] > .3]; got = []; W, H, C = 1200, 700, 20
for e, t in near_keep.stands(g, a.of, L, seed=77, land=land):
    R, T, f, cx, cy = visitor.camera(e, t, W, H)[:5]; e = np.asarray(e, float); p = E[np.hypot(*(E[:, :2] - e[:2]).T) < 14] @ np.asarray(R).T + np.asarray(T); z = p[:, 2]; k = z > .15; z = z[k]; u, v = np.floor((f * p[k, 0] / z + cx) / C).astype(int), np.floor((f * p[k, 1] / z + cy) / C).astype(int); ok = (u >= 0) & (u < W // C) & (v >= 0) & (v < H // C); D = np.full((H // C, W // C), 99.); np.minimum.at(D, (v[ok], u[ok]), z[ok]); m = np.median(D)
    if 2 < m < 4.5 and np.quantile(D, .02) > 1.2: got.append((abs(m - 3), e, np.asarray(t, float)))
got.sort(key=lambda q: q[0]); pick = []
for q in got:
    if len(pick) < a.n and all(np.linalg.norm(q[1] - p[1]) > 4 for p in pick): pick.append(q)
print(f"{len(got)} of {a.of} places look at something 2 to 4.5 m off", file=sys.stderr)
for _, e, t in pick: print(",".join(f"{x:.1f}" for x in e) + ">" + ",".join(f"{x:.1f}" for x in t))

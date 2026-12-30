"""over.py <scene> <file.splat> <land version> [heights=8,20] [how many headings=8]   views from above that a visitor can really take, those that look farthest out: from the edge of their circle, across the middle, at the farthest point the camera may look at.
Behind the edge of a headland or a terrace the painted ground can be a false ramp of combed streaks that only shows from there (ledger, "A ramp where a cove or a gully should be"). reach.py picks views that show most shore, round.py looks level, which nobody can do from high up. both.sh: OVER=1"""
import sys; sys.path.insert(0, "tools"); import numpy as np, visitor, near_middle
s, f, land = sys.argv[1:4]; ups = [float(v) for v in (sys.argv[4] if len(sys.argv) > 4 else "8,20").split(",")]; n = int(sys.argv[5]) if len(sys.argv) > 5 else 8; g = visitor.load(s, f); p = g["enu"][g["opacity"] > .5]; q = visitor.limits(s); G = near_middle.painted(f"{visitor.WORK}/env2/app", f"{visitor.site(s)}_land_{land}")


def top(x):          # what stands there, splats or painted ground
    near = p[np.hypot(p[:, 0] - x[0], p[:, 1] - x[1]) < .8, 2]; return max(float(np.percentile(near, 97)) if len(near) > 20 else -1e9, float(G(x[:1], x[1:])[0]))


for k, up in enumerate(ups):
    for h in (np.arange(n) + .5 * (k % 2)) * 2 * np.pi / n:
        d = np.array([np.sin(h), np.cos(h)]); t = d * q["target"] * .96; tz = float(G(t[:1], t[1:])[0]) + q["target_up"] * .8; r = q["around"] * .96
        while r > 2 and np.linalg.norm([r + q["target"] * .96, top(-d * r) + up - tz]) > q["away"] * .98: r -= .5
        e = -d * r; print(f"{e[0]:.1f},{e[1]:.1f},{top(e) + up:.1f}>{t[0]:.1f},{t[1]:.1f},{tz:.1f}")

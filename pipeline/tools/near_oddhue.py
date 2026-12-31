"""near_oddhue.py <scene> <file.splat> ... [--radius 32] [--large .025] [--more .18] [--dry] [--show 12]
Large dark splats inside gaps between stones that got a colour nothing round them has: olive with no blue at all, rust, deep yellow. The photos look down on such a gap and see a few of their pixels between the stones, so any colour that gave
those few the right brightness was good enough for the training; a visitor who stands lower looks straight at them (first Ña María pirca, 29 Dec 2026: an olive patch of 15 cm at the top of the wall, 2.5 m from the eye).
A splat counts when it is larger than --large metres (its longest side), darker than 120, strongly coloured (more than half of its brightest channel, by 30 levels or more), and more so by --more than nine in ten of the small splats within
40 cm of it, which lie on surfaces the photos see. It keeps its brightness and takes those splats' own mean hue. Red leaves, painted walls and rust stay: there the small ones are coloured too. In place (a file of env2/app that is live is
refused); --dry only counts. Seconds."""
import argparse, os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, visitor
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("files", nargs="+"); ap.add_argument("--radius", type=float, default=32); ap.add_argument("--large", type=float, default=.025); ap.add_argument("--more", type=float, default=.18); ap.add_argument("--dry", action="store_true"); ap.add_argument("--show", type=int, default=12); a = ap.parse_args()
for f in a.files:
    if not a.dry and "_land_" in os.path.basename(f):
        from scene_check import deployed, light as phones, versions
        if os.path.basename(f).split("_land_")[1].split(".")[0].split("_")[0] in (*versions(deployed(), visitor.site(a.scene))[:2], phones(deployed(), visitor.site(a.scene))): sys.exit(f"{f} is live: copy it to a new version first")
    g = visitor.load(a.scene, f); e, c, s, o = g["enu"], g["b"][:, 24:27].astype(np.float32), g["sig"].max(1), g["opacity"]; near = np.hypot(e[:, 0], e[:, 1]) < a.radius; top, low = c.max(1), c.min(1); sat = (top - low) / np.maximum(top, 1); y = c @ np.array([.3, .59, .11], np.float32)
    odd = np.flatnonzero(near & (s > a.large) & (o > .3) & (y < 120) & (top - low > 30) & (sat > .5)); small = np.flatnonzero(near & (s <= a.large) & (o > .5)); T = cKDTree(e[small]); new = c.copy(); hit = []
    for i in odd:
        q = small[T.query(e[i], k=400, distance_upper_bound=.4)[1].clip(max=len(small) - 1)]; d = np.linalg.norm(e[q] - e[i], axis=1); q = q[d < .4]
        if len(q) < 30: continue
        if sat[i] < np.quantile(sat[q], .9) + a.more: continue
        m = c[q].mean(0); new[i] = np.clip(m * y[i] / max(m @ np.array([.3, .59, .11]), 1), 0, 255); hit.append(i)
    hit = np.array(hit, int); area = (np.sort(g["sig"][hit], 1)[:, 1:].prod(1) * 6.3) if len(hit) else np.zeros(0); print(f"{os.path.basename(f)}: {len(odd)} large, dark and strongly coloured within {a.radius:.0f} m; {len(hit)} of them unlike everything round them" + (": only counted" if a.dry else ": took their neighbours' hue"))
    for k in np.argsort(-area)[:a.show]: i = hit[k]; print(f"    {e[i].round(1)} {(g['sig'][i] * 100).round(1)} cm: {c[i].astype(int)} -> {new[i].astype(int)}")
    if not a.dry and len(hit):
        b = np.fromfile(f, np.uint8).reshape(-1, 32).copy(); assert len(b) == len(c) and (b[:, 24:27] == c.astype(np.uint8)).all(); b[hit, 24:27] = np.round(new[hit]).astype(np.uint8); t = f + ".tmp"; b.tofile(t); os.replace(t, f)

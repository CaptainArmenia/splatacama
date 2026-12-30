"""near_people_far.py <scene> <tiles dir> --radius 28 [--land v2] [--more 3]
Takes out of <tiles dir>/people.txt whoever stands outside the ground that is made anew (--radius of the middle, and --more metres): the training leaves out every view named in it, and at Pirca del chango Amaro those were 120 of
them, for the cars of a village and two people on the beach far behind. Where someone stands: the line of sight through the foot of the box, followed to the painted ground. people_found.txt keeps the whole list."""
import argparse, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, visitor, near_middle
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "tiles")]; ap.add_argument("--radius", type=float, required=True); ap.add_argument("--mid", default="0,0"); ap.add_argument("--land"); ap.add_argument("--more", type=float, default=3); a = ap.parse_args()
f = f"{a.tiles}/people.txt"; L = [l for l in open(f).read().split("\n") if l.strip()]; z = np.load(f"{a.tiles}/views.npz"); V = {str(n): i for i, n in enumerate(z["names"])}; w, h = z["size"]; G = near_middle.painted(f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.land}"); m = np.array([float(v) for v in a.mid.split(",")]); t = np.geomspace(2, 600, 4000); out, gone, close = [], 0, []
for l in L:
    n = l.split()[0]; i = V[n]; stay = []
    for kind, sc, b in re.findall(r"(\w+) ([\d.]+) \[([^\]]+)\]", l):
        x0, y0, x1, y1 = (float(v) for v in b.split(",")); d = np.array([((x0 + x1) / 2 - w / 2) / z["f"][i], (y1 - h / 2) / z["f"][i], 1]) @ z["R"][i]; p = z["C"][i] + d * t[:, None]; k = np.flatnonzero(p[:, 2] < G(p[:, 0], p[:, 1])); r = np.hypot(*(p[k[0], :2] - m)) if len(k) else 1e9
        if r < a.radius + a.more: stay.append(f"{kind} {sc} [{b}]"); close.append(f"{n[4:-4]} {kind} at {p[k[0], 0]:.0f},{p[k[0], 1]:.0f}")
        else: gone += 1
    if stay: out.append(n + " " + ", ".join(stay))
if not os.path.exists(f"{a.tiles}/people_found.txt"): os.rename(f, f"{a.tiles}/people_found.txt")
open(f, "w").write("\n".join(out) + ("\n" if out else "")); print(f"{len(L)} views with someone or something in them; {gone} of those stand farther than {a.radius + a.more:.0f} m from the middle: {len(out)} views left" + (": " + "; ".join(close[:60]) if close else ""))

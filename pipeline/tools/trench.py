"""trench.py [<folder in env2> ...]   painted ground that no photo sees and that lies too low: how much of a scene's land, 20 to 450 m out, ends more than 1.5 m and more than 3 m under the ground drawn from what is seen around it (all scenes without a name; 10 s)
surround_surface.py keeps such ground below every line of sight that passes over it. One wrong line of sight, "to the sky" or "to the sea" through a pale hill, a grey-blue house or a shaded rock, pushes all the land in front of it down: trenches between the strips the photos measured, and
sea painted in them. Over 3% at more than 3 m: LOOK at the masks (sky_land.py, sea_land.py --open, both with --dry --pic), then near/far/ground_again.sh. On 28 Dec 2026: Pozo de Agua Dulce 30% before its hills were put right and 0.1% after; Las Pircas 38%, Pirca del chango Amaro 19%, all the others 0 to 6%."""
import glob, os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np
from concurrent.futures import ProcessPoolExecutor
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../env2")


def one(s):
    try: v, f = np.load(f"{ROOT}/{s}/votes.npz"), np.load(f"{ROOT}/{s}/surface.npz")
    except OSError: return f"{s:24s} no heights kept"
    r = v["r"]; k = (r > 20) & (r < 450); i = np.searchsorted(f["r"], r[k]).clip(0, len(f["r"]) - 1); sea = float(v["sea"]); end = f["z"][i].astype(float); g = v["ground"][k].astype(float); area = np.repeat((r[k] ** 2)[:, None], g.shape[1], 1); land = ~(f["sea_mask"][i] > 0) & (g > sea + .5); hid = land & (v["seen"][k] < 2); low = g - end; of = lambda m: area[m].sum() / area[land].sum()
    return f"{s:24s} hidden {of(hid):4.0%} of the land; too low by 1.5 m and more {of(hid & (low > 1.5)):5.1%}, by 3 m and more {of(hid & (low > 3)):5.1%}, at the sea's level {of(hid & (low > 1.5) & (end < sea + .3)):5.1%}" + ("   LOOK" if of(hid & (low > 3)) > .03 else "")


if __name__ == "__main__":
    S = sys.argv[1:] or [s for s in sorted(os.listdir(ROOT)) if os.path.exists(f"{ROOT}/{s}/votes.npz")]
    with ProcessPoolExecutor(4) as ex: print(*ex.map(one, S), sep="\n")

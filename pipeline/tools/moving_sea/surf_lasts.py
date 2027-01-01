"""surf_lasts.py <place> [--box w,e,s,n] [--px .4] [--photos 0945,0946,...] [--times 400]          how long a spot stays white where surf breaks, measured without a video: for rocks.course in place.json

From photos taken a few seconds apart (place.json's rocks.water without --photos), each laid flat on the sea, its colours evened out to those of the land's picture by the clear water both show. A spot is white where it has come halfway from its own calm red to a foam's.
Printed for spots that are about as often white: of those that are white in one photo, how many still are so many seconds later; after the stroke, the same of those that weren't. Where the two meet, nothing is left of that wave.
Then the same from the model of course.py, for a few values of holds and falls (and of front and lasts), the ones that fit best first. --times: how many seconds of it are played.
It takes a dozen photos or more that see the same surf, most of them less than ten seconds apart (photo_list.py). How fast it falls comes out well, how long it holds hardly: at Pircas de Amaro (28 photos in 149 s) 0.1 to 0.2 fit with anything from 2 to 6 seconds, and 4 and 0.2 went in. On Pirca del Rubio Mugre's own video 2.6 and 0.5 had been measured.
"""
import argparse, os, sys
import numpy as np, warnings
from PIL import Image
from place import LIGHT, Grid, Place, linear
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import course

a = argparse.ArgumentParser(); a.add_argument("place"); a.add_argument("--box"); a.add_argument("--px", type=float, default=.4); a.add_argument("--photos"); a.add_argument("--times", type=float, default=400.); o = a.parse_args(); warnings.filterwarnings("ignore")
p = Place(o.place); k = p.rocks; box = [float(v) for v in o.box.split(",")] if o.box else k["box"]; g = Grid(p, box, o.px); land = g.land; files = {str(n)[4:8]: str(n) for n in p.cameras()["names"]}; photos = o.photos.split(",") if o.photos else k["water"]; pale = lambda c: c.min(-1) / np.maximum(c.max(-1), 1e-6); clear = lambda c: (c @ LIGHT < .16) & (c @ LIGHT > .015) & (pale(c) < .42); wet = p.on_mesh(g.E, g.N, p.mesh()["water"].astype(float)) > .5
def taken(n): h, m, s = Image.open(f"{p.photos}/{files[n]}").getexif().get_ifd(0x8769).get(36867).split(" ")[1].split(":"); return int(h) * 3600 + int(m) * 60 + int(s)


red, when = [], []
for n in sorted(photos, key=taken):
    c, ok, steep = g.lay(n); ok &= wet & (steep > .05)
    if ok.sum() < .02 * wet.sum(): continue
    ok &= ~g.behind(n); both = ok & clear(land) & clear(c); by = (np.median(c[both], 0) / np.median(land[both], 0)).clip(.5, 2) if both.sum() > 1500 else np.ones(3); red.append(np.where(ok, c[..., 0] / by[0], np.nan).astype(np.float32)); when.append(taken(n))
red, when = np.stack(red), np.array(when); ok = np.isfinite(red); many = ok.sum(0); calm = np.clip(np.nanpercentile(red, 12, axis=0), .02, .26); white = (red - calm - .10) / .6 > .5; zone = wet & (many >= 10); share = np.where(zone, (white & ok).sum(0) / np.maximum(many, 1), 0); gaps = [(3, 5), (5, 7), (7, 10), (10, 13), (13, 17), (17, 22), (22, 30)]; groups = [(.1, .25), (.25, .4), (.4, .55), (.55, .7), (.7, .9)]
print(f"{len(when)} photos in {when.max() - when.min()} s; {zone.sum() * o.px ** 2:.0f} m2 that ten or more of them see, white {100 * share[zone].mean():.0f} % of the time\n\nhow often   m2      " + "".join(f"{a}-{b} s".rjust(12) for a, b in gaps)); real = []
for lo, hi in groups:
    z = zone & (share > lo) & (share < hi); row = []
    for a, b in gaps:
        n = np.zeros(4)
        for i in range(len(when)):
            for j in np.flatnonzero((when - when[i] >= a) & (when - when[i] < b)): both = z & ok[i] & ok[j]; x, y = white[i][both], white[j][both]; n += [(x & y).sum(), x.sum(), (~x & y).sum(), (~x).sum()]
        row.append((n[0] / n[1] if n[1] > 300 else np.nan, n[2] / n[3] if n[3] > 300 else np.nan))
    real.append((share[z].mean() if z.any() else np.nan, z.sum(), row)); print(f"{100 * lo:2.0f}-{100 * hi:2.0f} %  {z.sum() * o.px ** 2:6.0f}      " + "".join(f"{100 * x:3.0f} / {100 * y:2.0f}".rjust(12) for x, y in row))


def played(readiness, holds, falls, front, lasts, spots=900, step=.5):          # the same numbers from the model, for spots of one readiness: waves of chance sizes, some seconds early or late
    rng = np.random.default_rng(1); T = k["waves"]["period"]; t = np.arange(0, o.times, step); size = lambda i: np.clip(.88 + .22 * np.sin(i * .8976) + .36 * (rng.random() - .5), .5, 1.2); out = np.zeros((spots, len(t)), bool)
    for i in range(int(o.times / T) + 4):
        q = t[None] - ((i - 2) * T + 3 * (rng.random() - .5) + course.LATE + course.RAGGED * rng.normal(size=(spots, 1))); out |= (q > 0) & (readiness + front * np.exp(-np.maximum(q, 0) / lasts) - falls * np.maximum(q - holds, 0) + course.STRONGER * (size(i) - 1) + rng.normal(size=(spots, 1)) > 0)
    out = out[:, int(40 / step):]; lags = [int((a + b) / 2 / step) for a, b in gaps]; return out.mean(), [((out[:, :-L] & out[:, L:]).sum() / max(out[:, :-L].sum(), 1), (~out[:, :-L] & out[:, L:]).sum() / max((~out[:, :-L]).sum(), 1)) for L in lags]


own, usual = (tuple(k.get("course", {}).get(q, d) for q, d in (("holds", course.HOLDS), ("falls", course.FALLS), ("front", course.FRONT), ("lasts", course.LASTS))), (course.HOLDS, course.FALLS, course.FRONT, course.LASTS)); fits = []
for holds, falls, front, lasts in sorted({(a, b, *c) for a in (2, 2.6, 4, 6) for b in (.1, .2, .3, .5) for c in ((1, .6), (2, 1.5))} | {own, usual}):
    runs = [played(z, holds, falls, front, lasts) for z in np.arange(-2.5, 3.1, .5)]; whites = np.array([r[0] for r in runs]); order = np.argsort(whites); off = []
    for had, many_, row in real:
        if not np.isfinite(had) or many_ * o.px ** 2 < 60: continue
        model = [[np.interp(had, whites[order], np.array([r[1][q][s] for r in runs])[order]) for s in (0, 1)] for q in range(len(gaps))]; off.append(np.nanmean((np.array(model) - np.array(row)) ** 2))
    if off: fits.append((np.sqrt(np.mean(off)), holds, falls, front, lasts))
print("\nthe model with    holds  falls  front  lasts   off by, on average")
for i, (off, *q) in enumerate(sorted(fits)):
    name = "place.json's own" if tuple(q) == own else "course.py's" if tuple(q) == usual else ""
    if i < 6 or name: print(f"{name:18s}" + "{:4g}  {:5g}  {:5g}  {:5g}".format(*q) + f"   {100 * off:.0f} of 100")

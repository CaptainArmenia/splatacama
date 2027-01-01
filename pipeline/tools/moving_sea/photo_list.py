"""photo_list.py <place> [--box w,e,s,n] [--px 1]          before anything else on a new shore: what each photo shows of its water, in order of time

A line for each: its number, when it was taken and how many seconds after the one before, where from (metres east, north and up), which way it looks and how many degrees down. Then of the water in that box (place.json's rocks.box without --box): how much of it the photo shows, with what hides it left out; how steeply it looks down on it, 0 to 1; how much of that is white; and how light it is in the middle.
What it's for: photos a few seconds apart show how far a front came, how long foam lasts (surf_lasts.py) and which way the small waves run (small_waves.py). 'water' and 'foams' in place.json are chosen from it, none that looks into the sun.
Photos that show less than --least of the box's water (0.02) are left out. Half a minute to a minute for 50 photos.
"""
import argparse, os, sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from place import LIGHT, Grid, Place
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

a = argparse.ArgumentParser(); a.add_argument("place"); a.add_argument("--box"); a.add_argument("--px", type=float, default=1.); a.add_argument("--least", type=float, default=.02); o = a.parse_args()
p = Place(o.place); box = [float(v) for v in o.box.split(",")] if o.box else p.rocks["box"]; cam = p.cameras(); names = [str(n) for n in cam["names"]]; g = Grid(p, box, o.px); wet = p.on_mesh(g.E, g.N, p.mesh()["water"].astype(float)) > .5


def taken(n):
    t = Image.open(f"{p.photos}/{n}").getexif().get_ifd(0x8769).get(36867); h, m, s = t.split(" ")[1].split(":"); return int(h) * 3600 + int(m) * 60 + int(s)


def one(i):
    n = names[i][4:8]; c, ok, steep = g.lay(n); ok &= wet
    if ok.sum() < o.least * wet.sum(): return None
    ok &= ~g.behind(n)
    if ok.sum() < o.least * wet.sum(): return None
    light = c @ LIGHT; f = cam["R"][i][2]; C = cam["C"][i]; return taken(names[i]), n, C, np.degrees(np.arctan2(f[0], f[1])) % 360, -np.degrees(np.arcsin(f[2])), ok.sum() / wet.sum(), float(np.median(steep[ok])), float((light[ok] > .5).mean()), float(np.median(light[ok]))


g.behind(names[0][4:8])          # (the relief it needs is worked out once, before several ask for it)
with ThreadPoolExecutor(3) as ex: seen = sorted((q for q in ex.map(one, range(len(names))) if q), key=lambda q: q[:2])
print(f"{wet.sum() * o.px ** 2:.0f} m2 of water in {[round(v) for v in box]}; {len(seen)} of {len(names)} photos show it"); last = None
for t, n, C, way, down, share, steep, white, light in seen:
    print(f"{n}  {t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d} {'' if last is None else f'+{t - last}':>5s}   at {C[0]:5.0f} {C[1]:5.0f} {C[2]:5.1f}   looks {way:3.0f}, {down:2.0f} down   shows {100 * share:3.0f} %, steep {steep:.2f}, white {100 * white:4.1f} %, light {light:.2f}"); last = t

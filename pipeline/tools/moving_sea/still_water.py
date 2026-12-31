"""still_water.py <place> <file.splat> <out.splat> [--pic out.jpg "<view>" ...] [--dry]          of a shore of boulders, after rocks.py: the photos' own sea among a scene's splats

Beside the rocks the model learned what the photos show there: foam and water, as it stood when each was taken. While the sea stands still too it isn't noticed. Under moving waves it is: white and blue-green flecks that hang in the air at the foot of a rock, and a skirt of water round it. They are told from the rocks by their colour. Rocks and stones are grey or brown, foam and water bluer than any of them of the same light (LEAST: the bluest 3 in 100 of this shore's own rocks and stones, measured where no water gets to). Taken out are those over places where water gets to, up to 1.2 metres above it:
- off the gravel, and what hangs over it or lies under the moving surface, by the rocks' limits; what lies on it by the stones', which are bluer. Half a metre up and higher by stricter ones: hardly any foam gets there. Beyond the highest water nothing goes;
- and round them what is nearly as blue, where most of what there is within 20 cm goes;
- and over water scraps of any colour with hardly anything beside them;
- and on gravel what comes through the moving surface by less than a hand, where no stone stands: that surface shows the same gravel, and sharper.
Never the small rocks that shore_lone.py put into the sea: they have nothing else in them (shore/<scene>/lone*.splat; known by their places).
Then rocks.py and what follows it again, with the new file as "splats" in place.json: where rocks stand and how high the surface lies is measured on them.
--pic: each view as it is, with what goes in red, and without it (north, east, up in metres as in page.py)
"""
import argparse, glob, os, sys
import cv2, numpy as np
from scipy.ndimage import distance_transform_edt as edt
from scipy.spatial import cKDTree
from place import LIGHT, Place, linear, smooth
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import visitor

LIGHTS = [.01, .03, .06, .1, .15, .25, .35, .5, .7]          # at these lights (0 to 1), how many times as much blue as red
LEAST = dict(rock=[3., 2.4, 1.95, 1.75, 1.45, 1.25, 1.12, 1.06, 1.03], stone=[3.4, 2.7, 2.2, 1.95, 1.72, 1.6, 1.5, 1.45, 1.4])

ap = argparse.ArgumentParser(); [ap.add_argument(q) for q in ("place", "file", "out")]; ap.add_argument("--pic"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--up", type=float, default=1.2); ap.add_argument("--beside", type=float, default=1.); ap.add_argument("views", nargs="*"); a = ap.parse_args()
p = Place(a.place); f = np.load(p.at("field.npz")); P, X, (west, _, _, north), px = float(f["P"]), float(f["X"]), p.rocks["box"], p.rocks["px"]; level, lean = p.sea(); scene = os.path.basename(p.scene); s = visitor.load(scene, a.file); q = s["enu"]; up = q[:, 2] - level - q[:, :2] @ lean
def at(v, w, n, step, fill): r, c = ((n - q[:, 1]) / step).astype(int), ((q[:, 0] - w) / step).astype(int); ok = (r >= 0) & (c >= 0) & (r < v.shape[0]) & (c < v.shape[1]); out = np.full(len(q), fill, float); out[ok] = v[r[ok], c[ok]]; return out
wet = f["wet"][::-1] > .5; near = (at(edt(~wet) * P, -X, -X + len(wet) * P, P, 99.) < a.beside) & (up > -1) & (up < a.up) & (np.sort(s["sig"], 1)[:, 1] > .012); i = np.flatnonzero(near); surface = at(f["top"], west, north, px, .03)[i]; rise, _, inland = p.gravel(q[i, 0], q[i, 1]); gravel = rise > -.05          # (lower down there is always water on it)
for pocket in p.rocks.get("gravel", {}).get("pockets", []): one = p.gravel_of(pocket, q[i, 0], q[i, 1]); h = pocket.get("hides", 1.); surface[one] += .20 * smooth(inland[one], h, h + .9)          # (from there on it lies under the stones: rocks.py)
tree = cKDTree(q[i]); flat = cKDTree(q[i, :2]); on = np.flatnonzero(gravel); near_ = flat.query(q[i[on], :2], k=60, distance_upper_bound=.35)[1]; ground = np.full(len(i), -9.); ground[on] = np.nanpercentile(np.r_[up[i], np.nan][near_], 25, axis=1); hangs = (up[i] - surface > .08) & (up[i] - ground > .05)          # (over the surface, and over the stones round it)
rgb = linear(s["rgb"][i] / 255.); light = rgb @ LIGHT; blue = rgb[:, 2] / np.maximum(rgb[:, 0], 1e-3); rock, stone = (np.interp(light, LIGHTS, LEAST[k]) for k in ("rock", "stone")); least = np.where(gravel & ~hangs & (up[i] > surface - .03), stone, rock); least = 1 + (least - 1) * (1 + .6 * smooth(up[i], .45, .8))
own = np.zeros(len(i), bool)
for name in glob.glob(f"{visitor.WORK}/shore/{scene}/lone*.splat"): own |= cKDTree(visitor.load(scene, name)["enu"]).query(q[i], distance_upper_bound=.004)[0] < .004
by = edt(~wet, return_distances=False, return_indices=True); r, c = ((X - 1e-6 - q[i, 1]) / P).astype(int).clip(0, len(wet) - 1), ((q[i, 0] + X) / P).astype(int).clip(0, len(wet) - 1); (r, c), over = by[:, r, c], wet[r, c]
stays = own | (rise > 1.3) | (~over & (p.gravel(-X + (c + .5) * P, X - (r + .5) * P)[0] > .8))          # (no water gets beyond its highest line on the gravel)
goes = (blue > least) & ~stays; size = np.sort(s["sig"][i], 1); size = size[:, 1] * size[:, 2] * s["opacity"][i]; more = np.flatnonzero((blue > 1 + .75 * (least - 1)) & ~goes & ~stays)
for k, those in zip(more, tree.query_ball_point(q[i[more]], .2)): those = np.array([t for t in those if t != k], int); goes[k] = len(those) > 3 and size[those][goes[those] > 0].sum() > .6 * size[those].sum()
about = np.flatnonzero((np.abs(q[:, :2] - q[i, :2].mean(0)) < np.abs(q[i, :2] - q[i, :2].mean(0)).max(0) + 1).all(1) & (up > -1.5) & (up < 3)); mine = np.full(len(q), -1); mine[i] = np.arange(len(i)); all_ = cKDTree(q[about]); scraps = 0
for _ in range(3):          # (and scraps of any colour with nothing beside them)
    left = np.flatnonzero(over & ~gravel & ~goes & ~own); wide = np.maximum(.35, 3 * np.sort(s["sig"][i[left]], 1)[:, 1]); k = mine[about]; counts = np.where(k < 0, True, ~goes[k] & ~own[k]); few = np.array([counts[those].sum() - 1 < 3 for those in all_.query_ball_point(q[i[left]], wide)], bool); goes[left[few]] = True; scraps += few.sum()
flat_ = np.flatnonzero(gravel & (inland < 1.2) & (inland > -9) & ~own & (up[i] - surface > -.06) & (up[i] - surface < .1)); high = np.nanmax(np.r_[up[i], np.nan][flat.query(q[i[flat_], :2], k=80, distance_upper_bound=.3)[1]], axis=1); flat_ = flat_[high - surface[flat_] < .15]; through = (~goes[flat_]).sum(); goes[flat_] = True
out = np.zeros(len(q), bool); out[i[goes]] = True; print(f"{os.path.basename(a.file)}: of {len(q):,} splats {len(i):,} are where water gets to, {own.sum():,} of them small rocks' own; {out.sum():,} are the photos' sea ({(goes & gravel).sum():,} of them on gravel), {scraps:,} of them scraps, {through:,} gravel that comes through")
if a.pic:
    W, H = 1200, 750; R = []
    for v in a.views:
        ab, fov = v.split("@"); e, t = (np.array([float(z) for z in w.split(",")]) for w in ab.split(">")); cam = visitor.camera(e, t, W, H, float(fov)); red = s["rgb"].copy(); red[out] = (255, 0, 0)
        for colours, keep in ((s["rgb"], ~out | out), (red, ~out | out), (s["rgb"], ~out)): d = visitor.draw(q, s["cov6"], s["opacity"], colours, keep, *cam, W, H, .3, .01); R.append(np.clip(d[0] + d[1][..., None] * np.array([0, 90, 110.]), 0, 255).astype(np.uint8)[..., ::-1])
    cv2.imwrite(a.pic, np.vstack([np.hstack(R[k:k + 3]) for k in range(0, len(R), 3)]), [1, 90])
if not a.dry: s["b"][~out].tofile(a.out + ".new"); os.replace(a.out + ".new", a.out)

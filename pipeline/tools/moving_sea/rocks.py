"""rocks.py <place>          of a shore of boulders, in place of field.py, along.py and travel.py: when a wave gets to each place

No wave is seen coming here: the water is deep up to the rocks, and it's they that turn white. When, was measured on a video (rocks_video.py): the white runs along the shore at 6 to 10 metres a second, and in among the boulders at 4. That is a swell that comes round the headland and slows down as it gets shallower. So:
- arrival: seconds a front needs to each place, the shortest way through the water, at 'near' metres a second by the shore and 'far' in the open, within some 'within' metres of it; out there it runs 'towards' so many degrees from north. Fitted to the video: 0.2 s off. It's counted from the mean of the surf;
- shore: metres to the land; rock: metres to the nearest rock that stands in the water by itself, found among the scene's splats;
- runE, runN: which way a wave runs, the way its arrival grows fastest;
- wet: what the mesh says is water, with the rocks in it, put right by the photos: some show foam among boulders beyond that, and what never shows any water is land. stands: those rocks.
And on the finer grid of rocks_pictures.py:
- top: how high the moving surface lies, in metres above the sea. The land's mesh dips by up to 3 metres under the edge of the splats, which hides it as long as it stands still; foam on it would climb out of a pit. So the app lifts it (rocks_values.py). On gravel that waves cover it lies a little over that of the splats, which is a blur of all the waves in the photos, as far as "hides" metres from the highest water's edge; from there on under it;
- tall: where splats stand out of that, rocks and land. There no foam is drawn: seen from above, a rock of splats has gaps;
- lone: rocks that stand in the water by themselves at low tide. The scene's sea is as high as while a wave passes, so most of such a rock lies under it. There the surface lets it show, and for half a metre in front of it, seen from the site: it is looked at over that water.
Writes field.npz, and rocks.jpg to look at: the land's picture with a front every second (every fifth white), the rocks it found in the water in orange, and yellow round all that stands out of it.
place.json's "rocks": box [west, east, south, north] in metres, waves: {period, near, far, within, towards, reach}, and what rocks_pictures.py needs, which comes next.
  hills        true: what a hill or a rock hides from a photo isn't taken from that one (rocks_pictures.py has the same key)
  as_before    only for Pirca del Chango Amaro, whose file was made before that held here: as it was made then
  coves        [{box, shore}, ...]: where the water is so dark that neither the mesh nor its colours tell it from wet rock: its edge, drawn by hand round it from the photos, [[east, north], ...]. Inside the box that alone counts (rocks_pictures.py has more keys for these)
  a pocket's over   [share, most]: where a beach is short and steep, or the splats have foam on it: the surface lies over so many of the splats' gravel (1.3: as many spreads over the middle), looked at in spots of 0.3 m instead of 1.2, up to so many metres over the sea
  water_from   only where the land's mesh calls wide patches of the surf land: how light (light, not sRGB) water is there at the least. What most photos show bluer and lighter than that, or white, is water then (Pircas de Amaro: 0.055; its wet rocks are under 0.05)
"""
import os, sys
import cv2, numba as nb, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import binary_closing, binary_opening, distance_transform_edt as edt, gaussian_filter as gf, label
from place import LIGHT, Grid, Place, smooth
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import visitor

before = Place(sys.argv[1]).rocks.get("as_before", False)
disk = lambda r: np.hypot(*np.mgrid[-int(r + 1):int(r + 1) + 1, -int(r + 1):int(r + 1) + 1]) <= r
p = Place(sys.argv[1]); k = p.rocks; w = k["waves"]; m = p.mesh(); lighter, paler = p.lighter(); C, last = m["C"], m["R"] - 1; west, east, south, north = k["box"]; P = .5; X = float(np.ceil(max(w["reach"][1] + 60, np.abs(k["box"]).max() + 30))); at = np.arange(-X, X, P) + P / 2; E, N = np.meshgrid(at, at); level, lean = p.sea()
d = np.hypot(E, N); c = np.round((np.arctan2(E, N) % (2 * np.pi)) / (2 * np.pi) * C).astype(int) % C; ld = np.log(np.maximum(d, .05)); wet = np.zeros(E.shape, bool)          # what the land's mesh says is water
for q in range(C): s = c == q; lo = np.log(m["d"][:, q]); r = np.searchsorted(lo, ld[s]).clip(1, last); r = np.where(ld[s] - lo[r - 1] < lo[r] - ld[s], r - 1, r); wet[s] = m["water"][r, q]
wet |= binary_closing(wet, iterations=2); s = visitor.load(os.path.basename(p.scene), p.splats); q = s["enu"]; up = q[:, 2] - level - q[:, :2] @ lean

# the splats by the shore, each in its spot of px metres; and in larger ones of 4 x 4, how high the lowest so many of them lie
px = k["px"]; g = (s["opacity"] > .3) & (up > -.6) & (up < 15) & (q[:, 0] > west) & (q[:, 0] < east) & (q[:, 1] > south) & (q[:, 1] < north); r, c = ((north - q[g][:, 1]) / px).astype(int), ((q[g][:, 0] - west) / px).astype(int); H, W = round((north - south) / px), round((east - west) / px); cell = r.clip(0, H - 1) * W + c.clip(0, W - 1); high = up[g]; e, n = np.meshgrid(west + (np.arange(W) + .5) * px, north - (np.arange(H) + .5) * px)
q4 = (r.clip(0, 4 * (H // 4) - 1) // 4) * (W // 4) + c.clip(0, W - 1).clip(0, 4 * (W // 4) - 1) // 4; order = np.lexsort((high, q4)); of, h = q4[order], high[order]; first = np.flatnonzero(np.r_[True, np.diff(of) > 0]); count = np.diff(np.r_[first, len(of)]); rank = lambda share: h[first + (share * (count - 1)).astype(int)]; spots = np.unravel_index(of[first], (H // 4, W // 4)); small = lambda a: a[:4 * (H // 4), :4 * (W // 4)].reshape(H // 4, 4, W // 4, 4).mean((1, 3)); large = lambda a: cv2.resize(a.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
def between(G, K):          # what lies between the spots that count (K), as near by as there are enough of them
    out, had = np.zeros(G.shape), np.zeros(G.shape)
    for metres in (.5, 1.2, 3, 8): s_ = metres / (4 * px); share = np.clip(gf(K, s_) / .25, 0, 1) * (1 - had); out += share * gf(K * G, s_) / np.maximum(gf(K, s_), 1e-6); had += share
    return large(out / np.maximum(had, 1e-6))


def bluish(c, least): light = c @ LIGHT; return ((light > .24) & (c[..., 2] > .95 * c[..., 0])) | ((light > least) & (c[..., 2] > 1.7 * c[..., 0]))          # water or foam, not rock. (In the shade that's blue too, up to half more than red)


def by_colour(least):
    """What the mesh calls land out in the surf, flat as it is, and most photos show as water: bluer and lighter than rock, or as foam. (Laid on the sea's level; and not where splats stand out of it.) Or what the land's own picture shows so: where the scene has less of a rock than there is, the photos show the rock, and visitors the water"""
    grid = Grid(p, k["box"], .4); grid.P[..., 2] = level + grid.E * lean[0] + grid.N * lean[1]
    def one(name): c, ok, _ = grid.lay(name); return ok, ok & bluish(c, least)
    with ThreadPoolExecutor(2) as ex: seen, blue = (sum(q.astype(np.float32) for q in z) for z in zip(*ex.map(one, k["water"])))
    a = (((gf(blue / np.maximum(seen, 1), .7) > .62) & (seen >= 5)) | (gf(bluish(grid.land, least).astype(np.float32), .7) > .62)) & (grid.above < .5) & (p.tops(np.array([west, south]), .4, grid.E.shape)[::-1] - level < .25); a = binary_opening(binary_closing(np.pad(a, 4, mode="edge")))[4:-4, 4:-4]
    return cv2.remap(a.astype(np.float32), ((E - west) / .4 - .5).astype(np.float32), ((north - N) / .4 - .5).astype(np.float32), cv2.INTER_LINEAR, borderValue=0) > .5


if "water_from" in k: more = by_colour(k["water_from"]) & ~wet; wet |= more; wet |= binary_closing(wet, iterations=2); print(f"by their colour in the photos {more.sum() * P * P:.0f} m2 that the land's mesh calls land are water")


def by_photos():
    """What the photos say of the edge of the mesh's water, 6 metres beyond it and 9 before: where waves run in among the boulders on what it calls land; where it calls water what never is any; and how often each spot is white with foam"""
    grid = Grid(p, k["box"], px); at_sea = cv2.remap(wet.astype(np.float32), ((e + X) / P - .5).astype(np.float32), ((n + X) / P - .5).astype(np.float32), 0) > .5; near = (edt(~at_sea) * px < 6) & (edt(at_sea) * px < 9); lighter, paler, deep = (v[near] if np.ndim(v) else v for v in (*p.lighter(e, n), p.deep(e, n)))
    def one(name): c, ok, _ = grid.lay(name); ok &= ~grid.behind(name) if k.get("hills") and not before else True; c, ok = c[near], ok[near]; light, pale = c @ LIGHT, c.min(1) / np.maximum(c.max(1), 1e-6); return np.where(ok, light, np.nan).astype(np.float32), ok & (light > .27 + lighter) & (c[:, 2] > 1.18 * c[:, 0]), ok & (light > .015 + deep) & (light < .2 + lighter) & (pale < .5 + paler)
    with ThreadPoolExecutor(2) as ex: light, foam, clear = (np.stack(q) for q in zip(*ex.map(one, k["water"])))
    light = np.sort(light, 0); seen = np.isfinite(light).sum(0); at = lambda share: np.nan_to_num(np.take_along_axis(light, np.clip(np.round(share * (seen - 1)), 0, None).astype(int)[None], 0)[0])
    def even(v): a = np.zeros((H, W), np.float32); a[near] = v; return gf(a, .14 / px)
    dark, white, foam, clear = even(at(.15)), even(at(.85)), even(foam.sum(0) / np.maximum(seen, 1)), even(clear.sum(0) / np.maximum(seen, 1)); gravel = p.gravel(e, n)[0]
    # (it runs in where it is low, white in some photos and dark in others: dry gravel is always light, and a rock that stands high always dark)
    G, K = np.zeros((H // 4, W // 4)), np.zeros((H // 4, W // 4)); G[spots], K[spots] = np.minimum(rank(.7), 2), 1; low = large(gf(G * K, .6) / np.maximum(gf(K, .6), 1e-3)) < .7
    a = near & ~at_sea & (gravel < -.1) & low & (white > .24) & (dark < .13) & (white - dark > .17) & (foam > .08); a = binary_closing(np.pad(a | at_sea, 9), disk(.5 / px))[9:-9, 9:-9]; a = binary_opening(np.pad(a, 9, mode="edge"), disk(.45 / px))[9:-9, 9:-9]; lab, _ = label(a); here = np.unique(lab[at_sea & a]); a = np.isin(lab, here[here > 0]) & ~at_sea & near; lab, many = label(a); runs = np.isin(lab, 1 + np.flatnonzero(np.bincount(lab.ravel(), minlength=many + 1)[1:] * px * px > 4))
    # (and what shows neither foam nor clear water, all the way from the land, is land. A rock with water round it isn't)
    never = near & at_sea & (gravel < -1.19) & (foam < .06) & (clear < .2)
    if k.get("hills") and not before: looks = np.zeros((H, W)); looks[near] = seen; never &= looks > 2          # (a rock hides the water round its foot from all of them: that says nothing)
    if "water_from" in k: never &= gf(bluish(grid.land, k["water_from"]).astype(np.float32), .3 / px) < .5          # (nor where the land's own picture shows some)
    lab, _ = label(binary_opening(np.pad(never | ~at_sea, 9, mode="edge"), disk(.4 / px))[9:-9, 9:-9]); dry = np.isin(lab, 1 + np.flatnonzero(np.bincount(lab.ravel())[1:] * px * px > 60)) & never
    # (a patch in the middle of the water that the mesh calls land, where a buoy lies for one, and that is clear water in most photos)
    _, lab, st, _ = cv2.connectedComponentsWithStats((~at_sea).astype(np.uint8), connectivity=4); share = np.bincount(lab.ravel(), ((clear > .5) & near).ravel(), len(st)) / np.maximum(st[:, 4], 1); inner = (st[:, 0] > 0) & (st[:, 1] > 0) & (st[:, 0] + st[:, 2] < W) & (st[:, 1] + st[:, 3] < H); inner[0] = False; patch = np.isin(lab, np.flatnonzero(inner & (share > .6)))
    return runs, dry, foam, patch


runs, dry, foams, patch = by_photos(); i = ((n + X) / P).astype(int), ((e + X) / P).astype(int)
hits = np.zeros(E.shape); np.add.at(hits, i, 1.); hits = np.maximum(hits, 1) if not before else (P / px) ** 2
def spots_of(a): share = np.zeros(E.shape); np.add.at(share, i, a * 1.); return share / hits > .5
print(f"by the photos waves run in on {runs.sum() * px * px:.0f} m2 beyond the mesh's water, and {dry.sum() * px * px:.0f} m2 of that never are any; {patch.sum() * px * px:.0f} m2 in the middle of it are no land"); wet = (wet | spots_of(runs | patch)) & ~spots_of(dry)
cove, its = p.in_coves(E, N); wet = np.where(cove, its, wet); cove, _ = p.in_coves(e, n); runs, dry = runs & ~cove, dry & ~cove          # (a cove close to the visitors, where the water's edge is drawn by hand: dark water over dark cobbles looks like wet rock)
_, lab, st, _ = cv2.connectedComponentsWithStats((~wet).astype(np.uint8)); land = np.isin(lab, [i for i in range(1, len(st)) if st[i, 4] * P * P > 60]); shore = edt(~land) * P

on_sea = lambda e, n: wet[((n + X) / P).astype(int).clip(0, len(at) - 1), ((e + X) / P).astype(int).clip(0, len(at) - 1)]          # (rocks and all)
# the ground the splats have there: low in the larger spots, and not where a rock stands. Between them, and out to the water, what lies between
rise, _, inland = p.gravel(e, n); top = np.full((H, W), .03)
if (rise > -1.19).any():
    fine = (count > 3) & (rank(.9) - rank(.1) < .4) & (rank(.4) < .45); G, K = np.zeros((H // 4, W // 4)), np.zeros((H // 4, W // 4)); G[spots[0][fine], spots[1][fine]] = rank(.4)[fine]; K[spots[0][fine], spots[1][fine]] = 1; K[small(rise) < -.1] = 1; G[small(rise) < -.1] = .03; ground = between(G, K); hides = np.zeros((H, W))
    for pocket in k["gravel"]["pockets"]: one = p.gravel_of(pocket, e, n); hides = np.where(one, pocket.get("hides", 1.), hides); ground = np.where(one, np.minimum(ground, pocket.get("most", .15)), ground)
    top = np.where(rise > -1.19, np.maximum(ground, .0) * smooth(rise, -.1, .3) + .03 + .04 * smooth(rise, .5, 1) - .20 * smooth(inland, hides, hides + .9), top)
    for pocket in k["gravel"]["pockets"]:
        if "over" not in pocket: continue
        spreads, most = pocket["over"]; low = high < most + .15; n_, h_, h2 = (gf(np.bincount(cell[low], v, H * W).reshape(H, W), .3 / px) for v in (np.ones(low.sum()), high[low], high[low] ** 2)); mean = h_ / np.maximum(n_, 1e-9); its = mean + spreads * np.sqrt(np.maximum(h2 / np.maximum(n_, 1e-9) - mean ** 2, 0)) + .03
        top += np.clip(np.minimum(its, most) - top, 0, None) * p.gravel_of(pocket, e, n) * smooth(n_, .01, .05) * (1 - smooth(inland, pocket.get("hides", 1.), pocket.get("hides", 1.) + .9))
if runs.any():          # (where waves run in among the boulders it lies over most of the splats: those are the water as it stood there between waves)
    fine = (count > 3) & (rank(.75) - rank(.1) < .4) & (rank(.75) < .6) & (small(runs)[spots] > .5); far = small(edt(~runs) * px) > 1; G, K = np.where(far, .03, 0), far.astype(float); G[spots[0][fine], spots[1][fine]] = rank(.75)[fine] + .05; K[spots[0][fine], spots[1][fine]] = 1; top += np.clip(between(G, K).clip(.03, .55) * smooth(-edt(~runs) * px, -1, 0) - top, 0, None) * smooth(-rise, .1, .4)
light = s["rgb"][g] @ LIGHT
# the lone rocks: pieces of splats with nothing but water round them, where these are grey. (Those that always lie under it are blue, like the water on them)
size = np.sort(s["sig"][g], 1); size = np.pi * size[:, 1] * size[:, 2] * s["opacity"][g]; rgb = s["rgb"][g]; grey = (light < 95) & (rgb.max(1) < 1.55 * np.maximum(rgb.min(1), 8)); at_sea = on_sea(q[g][:, 0], q[g][:, 1]); cover, dark = (gf(np.bincount(cell[z], size[z], H * W).reshape(H, W) / px ** 2, .12 / px) for z in (grey >= 0, grey)); _, lab, st, _ = cv2.connectedComponentsWithStats((cover > .5).astype(np.uint8), connectivity=4); here = lab.ravel()[cell]; lone = np.zeros((H, W), bool)
for i in np.flatnonzero((st[:, 4] * px * px > .5) & (st[:, 4] * px * px < 12)):
    o = here == i
    if i and at_sea[o].mean() > .9 and (size[o & grey].sum() > .7 * size[o].sum() or np.percentile(high[o], 95) > .15): y, x = np.nonzero(lab == i); one = binary_opening((lab == i) & (dark > .6 * cover), disk(.2 / px)); e_, n_ = west + x.mean() * px, north - y.mean() * px; lone |= np.any([np.roll(one, (round(n_ / np.hypot(e_, n_) * t / px), round(-e_ / np.hypot(e_, n_) * t / px)), (0, 1)) for t in np.arange(0, .7, px)], 0); print(f"  a lone rock at ({west + x.mean() * px:.1f}, {north - y.mean() * px:.1f}), {st[i, 4] * px * px:.1f} m2, up to {np.percentile(high[o], 95):.2f} m")
lone = 1 - smooth(edt(~lone) * px, .05, .35)
# (and, down to the land's edge, over the white the splats have at the feet of the rocks: foam of all the photos, that would stand still. It lies up to 0.4 m high)
ashore = edt(cv2.remap((~land).astype(np.float32), ((e + X) / P - .5).astype(np.float32), ((n + X) / P - .5).astype(np.float32), 0) > .5) * px; frozen = (light > 120) & (s["rgb"][g].min(1) > .7 * s["rgb"][g].max(1)) & (high < .4) & (high > -.2) & (inland[r.clip(0, H - 1), c.clip(0, W - 1)] < .5) & (foams[r.clip(0, H - 1), c.clip(0, W - 1)] > .1) & on_sea(q[g][:, 0], q[g][:, 1]); i = cell[frozen]; n_, h_, h2 = (gf(np.bincount(i, v, H * W).reshape(H, W), .3 / px) for v in (np.ones(len(i)), high[frozen], high[frozen] ** 2)); mean = h_ / np.maximum(n_, 1e-9); over = mean + 1.5 * np.sqrt(np.maximum(h2 / np.maximum(n_, 1e-9) - mean ** 2, 0)) + .03; top += np.clip(over - top, 0, .35) * smooth(n_, .01, .05) * smooth(-rise, .15, .45) * (1 - lone) * smooth(ashore, .2, 1.3)
near_ = np.bincount(cell[high > top[r.clip(0, H - 1), c.clip(0, W - 1)] + np.where(rise[r.clip(0, H - 1), c.clip(0, W - 1)] > 0, .2, .1)], minlength=H * W).reshape(H, W) > 0; tall = near_ | dry | ((p.height(e, n) - level - e * lean[0] - n * lean[1] > .3) & (rise < 0) & ~runs); tall = binary_closing(np.pad(tall, 8), disk(.55 / px)); tall = binary_opening(tall, disk(.2 / px))[8:-8, 8:-8]

# rocks that stand in the water by themselves
lies = np.full(E.shape, .03); i = ((n + X) / P).astype(int), ((e + X) / P).astype(int); np.maximum.at(lies, i, top); g = (s["opacity"] > .4) & (np.abs(q[:, :2]) < X).all(1) & (up < 12); i = tuple(((q[g][:, a] + X) / P).astype(int) for a in (1, 0)); over_ = up[g] > lies[i] + .07; i = tuple(a[over_] for a in i); many = np.zeros(E.shape); np.add.at(many, i, 1); size = s["sig"].max(1)[g][over_]; many = np.maximum(many, 3 * (np.bincount(i[0] * E.shape[1] + i[1], size > .2, E.size).reshape(E.shape) > 0)); stands = (many > 2) & wet; rock = np.minimum(edt(~(stands | (~wet & ~land))) * P, shore)


@nb.njit(cache=False)
def sweep(T, sea, slow, h, rounds):          # the soonest a front can be there
    H, W = T.shape
    for r in range(rounds):
        most = 0.
        for d in range(4):
            for y in (range(H) if d < 2 else range(H - 1, -1, -1)):
                for i in range(W):
                    x = i if d % 2 == 0 else W - 1 - i
                    if not sea[y, x]: continue
                    a, b = min(T[y, x - 1] if x else 1e9, T[y, x + 1] if x < W - 1 else 1e9), min(T[y - 1, x] if y else 1e9, T[y + 1, x] if y < H - 1 else 1e9); f = slow[y, x] * h; t = min(a, b) + f if abs(a - b) >= f else .5 * (a + b + np.sqrt(2 * f * f - (a - b) ** 2))
                    if t < T[y, x] - 1e-6: most = max(most, T[y, x] - t); T[y, x] = t
        if most < 1e-3: return r + 1
    return rounds


pace = w["near"] + (w["far"] - w["near"]) * (1 - np.exp(-shore / w["within"])); e, n = np.sin(np.radians(w["towards"])), np.cos(np.radians(w["towards"])); T = np.full(E.shape, 1e9); edge = np.zeros(E.shape, bool); edge[:, 0 if e > 0 else -1] = True; edge[0 if n > 0 else -1] = True; edge &= ~land; T[edge] = ((E * e + N * n) / w["far"])[edge]; rounds = sweep(T, ~land, 1 / pace, P, 14)
ok = T < 1e8; far = edt(~ok, return_indices=True); T = T[tuple(far[1])] + far[0] * P / w["near"]; surf = ok & (shore < 8) & (E > west) & (E < east) & (N > south) & (N < north); T -= T[surf].mean(); near = 1 - smooth(shore, 4, 14); T = T * near + gf(T, 2.5 / P) * (1 - near)          # (on land it goes on inwards)
gy, gx = np.gradient(gf(T, 3 / P), P); l = np.hypot(gx, gy) + 1e-6; runE, runN = gx / l, gy / l
np.savez(p.at("field.npz"), off=shore.astype(np.float32), shore=shore.astype(np.float32), rock=rock.astype(np.float32), arrival=T.astype(np.float32), runE=runE.astype(np.float32), runN=runN.astype(np.float32), wet=wet, stands=stands, tall=tall, lone=lone.astype(np.float32), top=top.astype(np.float32), dry=dry, P=P, X=X); print(f"{rounds} rounds; in the surf a wave gets there from {T[surf].min():.1f} to {T[surf].max():.1f} s; {stands.sum() * P * P:.0f} m2 of rock stand in the water by themselves")
e2, n2 = np.meshgrid(np.arange(west - 30, east + 30, .2), np.arange(north + 50, south - 10, -.2)); im = p.from_above(e2, n2).astype(np.uint8); look = lambda a: cv2.remap(a.astype(np.float32), ((e2 + X) / P - .5).astype(np.float32), ((n2 + X) / P - .5).astype(np.float32), 1); t, o = look(T), look(shore); im[(np.abs((t + .5) % 1 - .5) < .05) & (o > 0)] = (0, 0, 255); im[(np.abs((t / 5 + .5) % 1 - .5) < .016) & (o > 0)] = (255, 255, 255)
im[look(stands) > .5] = (0, 140, 255); a = cv2.remap(tall.astype(np.float32), ((e2 - west) / px - .5).astype(np.float32), ((north - n2) / px - .5).astype(np.float32), 1); im[(np.abs(a - .5) < .3)] = (0, 220, 255); cv2.imwrite(p.at("rocks.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88])

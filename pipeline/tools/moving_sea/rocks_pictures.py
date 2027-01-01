"""rocks_pictures.py <place> <out.webp>          of a shore of boulders: the water among them without foam, and how readily each spot turns white, both from the site's photos, seen from above

No photo shows all of it calm: each has white water somewhere, for the wave that ran just then. So every photo is laid flat on the sea (north up; on the land, where that is higher), its colours evened out to those of the land's own picture by the open water both show. Four pictures come of that, in one:
  calm    each spot's mean of the photos that show clear water there, without foam and as little milky as it gets. What small waves they show evens out, and the bottom stays: the app draws moving ones on it
  near    the same, finer, of the water close to the site, with a pocket of gravel that the waves cover and uncover as it lies there at the lowest water. The gravel is that of the photo which shows it best; the next ones only fill what that one doesn't see
  ready   in how many photos the spot is white. From that, by the course every wave takes there (course.py, measured on a video), how strong a wave must be to turn it white: in spreads of the foam's own height, -3 to 3 as 0 to 255
  rocks   where rocks and land stand out of the water (rocks.py). No foam there
place.json's "rocks": box [west, east, south, north] in metres, clear [how light, how pale clear water gets there] (Place.lighter: where a grey sky lies on it, it's lighter than most foam elsewhere), px (metres a pixel; 'ready' and 'rocks' have half as many each way), gap (pixels between the pictures), near: {box, px}, or a list of them where visitors get close to the water in more than one place (with lace: how much of its foam is the fine net of the tile, and not one of the shapes of 'foams'), surf: [from, to] (as many metres from the shore, and from rocks in the water, white water counts as foam, and from there on less and less: 11, 17. Farther out what looks white is mostly the sun), water: the photos to take, none that looks into the sun; gravel: {photos: who shows it bare, the best first; pockets: [{low, high, hides, behind}, ...]}: where the water ends at its lowest and at its highest, [[east, north], ...], each along the shore with the sea on its left; and as far as how many metres behind the highest this picture hides that of the splats, and goes on under them (rocks.py).
  course  {holds, falls, front, lasts}: only where the foam lasts longer than course.py says, or its front is thicker
  coves   [{box, shore, clear, water, stones, under}, ...]: only for places close to the visitors where the water is another than in the surf. shore: rocks.py; clear: as above, there, and as a third number how dark it gets; water: the photo that shows it with hardly any foam; stones: photos that show rocks no splats have: what is darker than 'under' (light, not sRGB) in a third of these is in the water's picture, and with no foam on it where it's in most. ["land"]: those the land's own picture has, where a third of the photos are dark too: in all of its box but the others'
  white_from  how light water is white there. Without it a spot is as white as its red is on the way from calm to a foam's that isn't dazzling: too little where a high sun stands on thick surf
  even    [from, to, metres]: where few photos look, all from one side: from so many metres from the site on, and altogether from the second number on, how readily it turns white is evened out over so many metres. (Streaks along the lines of sight otherwise)
  calmer  [away from it, at the shore, from, to]: how much less readily it turns white than the photos say, in those spreads, so many metres from the shore or a rock and from there on. Measured on the page (check_white.py): what the app adds at the shore, and what the shapes of the foam have of it already, would count twice
  foams   {photos: [[...], ...], box, px}: only for a wide surf, and with a list of 'near': the shapes its foam had at a few moments, each from one photo and those that fill what it doesn't show. (A tile of foam looks like lace there, and noise like popcorn)
Only for a shore one sees from a hill, with boats on it (Pirca del Chango Amaro; all may be left out):
  hills   true: what a hill, an island or a boat hides from a photo isn't taken from it, and a spot needs 3 photos to have a say in how readily it turns white
  gravel.grey, light, colours   how grey gravel is at the least (a boat isn't); how light at the most, in the first photo and in the others (lighter is foam); and what it is evened out to: {wet: [red, green, blue], dry: [...]}, light and not sRGB, measured where nothing hides it. Where no photo sees any it is made up, in those colours
  a pocket's ready, as_far   how readily it turns white, in those spreads, where boats hide its foam from the photos; and from how many metres off it on the photos count again: [from, to]
After rocks.py, whose field.npz says where the shore is. Writes rocks.npz too, for rocks_values.py and pack_sea.py, and rocks_pictures.jpg to look at: the land's picture, the calm water, how readily it turns white.
"""
import json, os, sys
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as gf
from scipy.special import ndtri
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import course
from place import LIGHT, Grid, Place, linear, smooth, srgb

p = Place(sys.argv[1]); k = p.rocks; course.use(**k["course"], period=k["waves"]["period"]) if "course" in k else None; gap = k.get("gap", 8); hides = k.get("hills", False); cv2.setNumThreads(2); f = np.load(p.at("field.npz"))
pale_of = lambda c: c.min(-1) / np.maximum(c.max(-1), 1e-6); is_water = lambda c: (c @ LIGHT < .16 + lighter) & (c @ LIGHT > .015 + deep) & (pale_of(c) < .42 + paler)


def byte(v): return np.clip(np.round(v), 0, 255).astype(np.uint8)
def even(a, w, sigma): w = w.astype(np.float32); return (np.stack([gf(a[..., q] * w, sigma) for q in range(3)], -1) if a.ndim == 3 else gf(a * w, sigma)) / np.maximum(gf(w, sigma), 1e-4)[(...,) + (None,) * (a.ndim - 2)]


def filled(a, w, sigmas):          # the mean round each spot of what counts, as near by as there is enough of it
    out, had = np.zeros_like(a), np.zeros(a.shape[:2], np.float32)
    for s in sigmas: share = np.clip(gf(w.astype(np.float32), s) / .2, 0, 1) * (1 - had); out += share[..., None] * even(a, w, s); had += share
    return out / np.maximum(had, 1e-4)[..., None], had


g = Grid(p, k["box"], k["px"]); px = g.px; E, N, land = g.E, g.N, g.land; lighter, paler = p.lighter(E, N); deep = p.deep(E, N); in_cove = np.max([p.within(q["box"], E, N, 3.) for q in k.get("coves", []) if "clear" in q] or [np.zeros(E.shape)], 0) > .5; blue = is_water(land); wet = (g.field("wet", 0) > .5) & (g.field("stands", 0) < .5)


# the gravel the water uncovers (Place.gravel)
rise, inland, _ = p.gravel(E, N); shallow = rise > -1.15

# each photo's water. What it shows clear, and that evened out over a metre. (What is even is kept in spots of 4 x 4 pixels, and the rest in half precision: twenty photos take 200 MB)
less = lambda a: cv2.resize(a.astype(np.float32), (E.shape[1] // 4, E.shape[0] // 4), interpolation=cv2.INTER_AREA); more = lambda a: cv2.resize(a, E.shape[::-1], interpolation=cv2.INTER_LINEAR)
def take(name):
    c, ok, steep = g.lay(name); ok &= ~g.behind(name) if hides else True; both = ok & blue & is_water(c)
    if both.sum() <= 2000: both = ok & (g.above > 1) & (c @ LIGHT > .03) & (c @ LIGHT < .6); assert both.sum() > 500, f"{name} shares neither open water nor land with the land's picture"          # (one that looks down into a cove: by the land both show)
    by = (np.median(c[both], 0) / np.median(land[both], 0)).clip(.5, 2); c /= by; light, pale = c @ LIGHT, pale_of(c); clear = ok & (((light < .16 + lighter) & (light > .012 + deep) & (pale < .42 + paler)) | (shallow & (light < .11) & (pale < .8))); clear &= ~cv2.dilate((ok & (light > .2 + lighter)).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool); low, _ = filled(c, clear, (.9 / px, 3 / px)); return name, by.astype(np.float32), c.astype(np.float16), ok, less(steep), clear, less(low), less(np.clip(gf(clear.astype(np.float32), .9 / px) / .35, 0, 1))
with ThreadPoolExecutor(2) as ex: laid = list(ex.map(take, k["water"]))
# (of these as little milky as it gets: foam lasts for seconds, the air it leaves in the water much longer, and both show most in the red)
trust = np.stack([q[7] for q in laid]); red = np.stack([q[6][..., 0] for q in laid]); least = np.where(trust > .4, red, 9).min(0); least = np.where(least < 8, least, np.where(trust > .02, red, 9).min(0)); w = trust * np.exp(-.5 * ((red - least) / (.18 * least + .003)) ** 2) * np.stack([.3 + .7 * smooth(q[4], .25, .6) for q in laid]); w = np.stack([gf(q, .1 / px) for q in w]); total = w.sum(0); known = more(smooth(total, .02, .15).astype(np.float32)); w /= np.maximum(total, 1e-6)
common = more(sum(q[6] * a[..., None] for q, a in zip(laid, w)))


def mean_of(grid):          # the clear water on that grid: each photo's, evened out to the common colour
    out, had = np.zeros(grid.E.shape + (3,), np.float32), np.zeros(grid.E.shape, np.float32)
    for (name, by, c, ok, _, clear, low, _), a in zip(laid, w):
        a, low = more(a.astype(np.float32)), more(low)
        if grid is not g:
            a, clear = grid.of(a, g), grid.of(clear, g)
            if a.max() < .02: continue
            c, ok, _ = grid.lay(name); ok &= ~grid.behind(name) if hides else True; c = c / by; low = np.stack([grid.of(low[..., q], g) for q in range(3)], -1); foam = c[..., 0] / np.maximum(low[..., 0], .01); clear = clear * ok * (1 - smooth(gf(foam, 1.), 1.7, 2.4))
        clear = gf(clear.astype(np.float32), .08 / grid.px) * (clear > 0)
        out += (a * clear)[..., None] * c / np.maximum(low, 2e-3); had += a * clear
    base = common if grid is g else np.stack([grid.of(common[..., q], g) for q in range(3)], -1); return base * ((out + .12) / (had + .12)[..., None]).clip(.35, 2)


calm = mean_of(g); print(f"clear water: {100 * known[wet].mean():.0f} % of the water is clear in some photo; of {len(laid)} photos {np.median(more((1 / np.maximum((w ** 2).sum(0), 1e-6)).astype(np.float32))[wet & (known > .5)]):.1f} count at the median spot")
ok = wet & (known > .5) & is_water(calm); lost, had = filled(calm, ok & (calm[..., 0] < 1.3 * np.maximum(filled(calm, ok, (3 / px,))[0][..., 0], .01)), (1 / px, 4 / px, 15 / px)); patch = (1 - known) * (had > .01); calm = calm * (1 - patch[..., None]) + lost * patch[..., None]          # (where every photo has foam: the colour of the water round it)

# how much of the time it is white: how far on the way from calm to the foam's own colour it is, by its red, which clear water has least of. (A little of that is only light on it, or gravel under it)
total, count = np.zeros(E.shape), np.zeros(E.shape)
for _, _, c, seen, *_ in laid: c = c.astype(np.float32); rock = np.where(in_cove, c @ LIGHT < .012 + deep, (pale_of(c) > .5) & (c @ LIGHT < .12)); see = seen & ~cv2.dilate(rock.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool); total += np.where(see, ((c[..., 0] - np.maximum(calm[..., 0], .02) - .06 - .25 * lighter) / .7).clip(0, 1) if "white_from" not in k else np.where(in_cove, ((c[..., 0] - np.maximum(calm[..., 0], .02) - .06 - .25 * lighter) / .7).clip(0, 1), (c @ LIGHT > k["white_from"]) & (c[..., 2] < 2.2 * c[..., 0])), 0); count += see
near_, wide = (gf(total, s / px) / np.maximum(gf(count, s / px), 1e-3) for s in (.25, 1.2)); sure = np.clip(gf(count, .25 / px) / 10, 0, 1) * .8; white = near_ * sure + wide * (1 - sure); few = hides & (count < 3)
if "even" in k: a = smooth(np.hypot(E, N), *k["even"][:2]); s = k["even"][2] / px; many = gf(count, s); white = white * (1 - a) + gf(total, s) / np.maximum(many, 1e-3) * a; few = np.where(a > .5, many < .5, few)
# (only by the shore and by rocks in the water: farther out what looks white is the sun on the waves, or somebody swimming. And on dry land it goes on as at the water's edge)
white = white * (1 - smooth(np.minimum(g.field("shore"), g.field("rock") * 3.2), *k.get("surf", (11, 17)))); white[~wet | few] = np.nan; dry = edt(np.isnan(white), return_distances=True, return_indices=True); inner = np.where(np.isnan(white), dry[0] * px, 0); white = white[tuple(dry[1])]; white = np.where(inner > 0, gf(white, .4 / px), white); needs = course.level_of(white)
if "calmer" in k: off, at_it, from_, to_ = k["calmer"]; needs = needs - off - (at_it - off) * (1 - smooth(np.minimum(g.field("shore"), g.field("rock")), from_, to_))          # (the page adds some of its own)
for pocket in k.get("gravel", {}).get("pockets", []):          # (where boats stand on it the photos say nothing of its foam: 'ready' does)
    if "ready" in pocket: a = 1 - smooth(edt(~p.gravel_of(pocket, E, N)) * px, *pocket.get("as_far", (0, 4))); needs = needs * (1 - a) + pocket["ready"] * a

# the shapes of the foam at a few real moments (place.json's rocks.foams), each from one photo and, where that doesn't reach, the next ones: how much whiter a spot is than what lies round it, in spreads of that. The app opens up one of them for each wave
def shapes_of(names):
    out, left, power = np.zeros(E.shape, np.float32), np.ones(E.shape, np.float32), np.zeros(E.shape, np.float32)
    for name in names:
        c, seen = next((q[2].astype(np.float32), q[3]) for q in laid if q[0] == name); low = np.maximum(calm[..., 0], .02); v = ((c[..., 0] - low) / (1 - low)).clip(.03, .97); v = np.log(v / (1 - v)); rock = (pale_of(c) > .5) & (c @ LIGHT < .12); see = seen & wet & ~cv2.dilate(rock.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        mean = even(v, see, 7 / px); spread = np.sqrt(np.maximum(even((v - mean) ** 2, see, 10 / px), .36)); a = left * smooth(edt(np.pad(seen, 1))[1:-1, 1:-1] * px, 0, 6); out += a * np.where(see, (v - mean) / spread, 0); power += a * a; left -= a
    return out / np.sqrt(np.maximum(power, .05)), 1 - left
foams = []
if "foams" in k:
    which = Grid(p, k["foams"]["box"], k["foams"]["px"])
    for names in k["foams"]["photos"]:
        shape, had = shapes_of(names); shape = which.of(gf(shape, .3 * which.px / px), g); here = which.of(wet.astype(np.float32), g) > .5; order = np.sort(shape[here]); shape = ndtri(np.interp(shape, order, np.linspace(.001, .999, len(order)))).clip(-3, 3); foams.append(shape.astype(np.float32)); print(f"foam as in {', '.join(names)}: {100 * which.of(had, g)[here].mean():.0f} % of the water")
    kept = [np.mean([cv2.resize(q, None, fx=which.px / s, fy=which.px / s, interpolation=cv2.INTER_AREA).var() / q.var() for q in foams]) for s in (.5, 1, 2, 4, 8)]; print("of its spread stays, evened out over 0.5, 1, 2, 4 and 8 metres:", np.round(kept, 2))

# the calm water's colours, evened out to the land's where that isn't foamy itself: farther out, where the one passes into the other
good = blue & wet & (known > .5) & (edt(needs < -2.6) * px > .5); tone, had = np.zeros_like(calm), np.zeros(E.shape)
for metres in (4, 10, 25, 60): share = np.clip(gf(good.astype(np.float32), metres / px) / .2, 0, 1) * (1 - had); tone += share[..., None] * even(land, good, metres / px) / np.maximum(even(calm, good, metres / px), 1e-4); had += share
tone = np.where((had > .01)[..., None], tone / np.maximum(had, 1e-4)[..., None], 1).clip(.6, 1.6); calm *= tone; common *= tone


def smoothed(grid, calm):          # what the mean has left of the small waves goes, stones and weed on the bottom stay. (Not where the water is shallow: there it's sharp down to the stones)
    keep = smooth(p.gravel(grid.E, grid.N)[0], -.9, -.3)[..., None]; return calm * keep + np.stack([gf(calm[..., q], .2 / grid.px) for q in range(3)], -1) * (1 - keep)


grey, lights = k.get("gravel", {}).get("grey", 0.), k.get("gravel", {}).get("light", (.17, .32))
def grain(shape): n = gf(np.random.default_rng(3).normal(size=shape), .8) + .6 * gf(np.random.default_rng(4).normal(size=shape), 2.5) * 3; return (n / n.std()).astype(np.float32)          # (where no photo sees the gravel, as rough as it is elsewhere)
def with_gravel(grid, calm):          # (the first photo's colours are evened out to the land's by the dry gravel both show. Wet stones mirror the sky, more or less of it from each side: so the next ones' to the first's, by the wet gravel both show close by)
    if "gravel" not in k: return calm
    up, metres, _ = p.gravel(grid.E, grid.N); left, bare = np.ones(up.shape, np.float32), np.zeros_like(calm); s = 1 / grid.px; dry = (g.above > 1) & (land @ LIGHT > .12) & (land @ LIGHT < .5) & (pale_of(land) > .7); had = []; first = None
    for name in k["gravel"]["photos"]:
        c, ok, _ = g.lay(name); both = dry & ok & (c @ LIGHT > .12); by = np.median(land[both], 0) / np.median(c[both], 0) if both.sum() > 500 else np.ones(3); c, ok, _ = (c, ok, 0) if grid is g else grid.lay(name); c = c * (1.1 * by).astype(np.float32); light = gf(c @ LIGHT, .06 * s); foam = light > (lights[0] if first is None else lights[1])
        if hides: ok = ok & ~grid.behind(name) & (gf(pale_of(c).astype(np.float32), .1 * s) > grey)
        if first is not None:
            both = first[1] & ok & ~foam & (up > -.3); share = gf(both.astype(np.float32), .6 * s); ratio = (even(first[0], both, .6 * s) / np.maximum(even(c, both, .6 * s), 1e-3)).clip(.4, 1.6); c = c * (1 + smooth(share, .02, .1)[..., None] * (ratio - 1)); light = gf(c @ LIGHT, .06 * s); foam |= (light > .15) | (gf(c[..., 2], .1 * s) > 1.9 * gf(c[..., 0], .1 * s))
        shows = ok & ~foam; first = first or (c, shows); a = left * smooth(gf(cv2.erode(shows.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), .12 * s), .35, .85); bare += a[..., None] * c; left -= a; had.append(f"{name} {100 * a[(up > 0) & (up < 1)].mean():.0f} % (x {', '.join(f'{v:.2f}' for v in by)})")
    rest, _ = filled(bare / np.maximum(1 - left, 1e-3)[..., None], (1 - left) > .7, (.5 * s, 2 * s, 6 * s, 20 * s))
    colours = k["gravel"].get("colours")
    if colours:          # (boats hide most of it, and what light keeps foam out keeps the light stones out too. So what the photos show is evened out, over two metres, to the colours measured where nothing hides it: wet as far up as waves get, and dry from there on)
        known = bare / np.maximum(1 - left, 1e-3)[..., None]; seen = (1 - left) > .7; dried = smooth(up, .9, 1.5)[..., None]; to = np.array(colours["wet"], np.float32) * (1 - dried) + np.array(colours["dry"], np.float32) * dried; many = gf(seen.astype(np.float32), 2 * s); rest = to * 2 ** (.3 * grain(up.shape))[..., None]; bare = np.where(many[..., None] > .1, known * (to / np.maximum(even(known, seen, 2 * s), 1e-3)).clip(.3, 4), rest) * (1 - left[..., None])
    bare = bare + left[..., None] * rest; print("the gravel is from", ", ".join(had)); a = (smooth(metres, -.2, 1.1) * (up > -1.19))[..., None]; return calm * (1 - a) + bare * a


def dark_in(under):          # in what share of the photos that see it each spot is darker than that
    if under not in darks: seen, dark = (sum(a) for a in zip(*((ok.astype(np.float32), (ok & (c.astype(np.float32) @ LIGHT < under)).astype(np.float32)) for _, _, c, ok, *_ in laid))); darks[under] = np.where(seen > 0, dark / np.maximum(seen, 1), 1.)          # (what none sees is as the land's own picture has it)
    return darks[under]


darks = {}
def with_stones(grid, calm):          # (coves: where one photo shows hardly any foam the water is that photo's, without its threads; and stones that no splats have are those of the photos in most of which they're dark)
    rock = np.zeros(grid.E.shape, np.float32)
    for cove in k.get("coves", []):
        inside = p.within(cove["box"], grid.E, grid.N, 2.)
        if cove.get("stones") == ["land"]:          # (not where another one says more)
            for q in k["coves"]: inside = inside * (1 - p.within(q["box"], grid.E, grid.N, 2.)) if q is not cove else inside
        if inside.max() <= 0: continue
        def one(name):
            if name == "land": return np.where((grid.of(dark_in(1.3 * cove["under"]), g) > .3)[..., None], grid.land, 1.), np.ones(grid.E.shape, bool)
            q = next((q for q in laid if q[0] == name), None); assert q, f"{name} isn't among 'water'"; c, ok, _ = grid.lay(name); return c / q[1], ok
        if "water" in cove:
            c, ok = one(cove["water"]); rough = np.stack([cv2.medianBlur(byte(srgb(cv2.resize(c[..., q], None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA))), 2 * round(.5 / (4 * grid.px)) + 1) for q in range(3)], -1); rough = cv2.resize(linear(rough / 255.).astype(np.float32), c.shape[1::-1], interpolation=cv2.INTER_LINEAR); light = c @ LIGHT; most = 1.15 * np.maximum(rough @ LIGHT, .015); a = inside * smooth(edt(np.pad(ok, 1))[1:-1, 1:-1] * grid.px, .1, 1.2); less = np.minimum(1, most / np.maximum(light, 1e-4))[..., None]; its = rough * (most / np.maximum(rough @ LIGHT, .015))[..., None]; calm = calm * (1 - a[..., None]) + (c * less ** 3 + its * (1 - less ** 3)) * a[..., None]
        if "stones" in cove:
            dark, seen, colour = np.zeros(grid.E.shape, np.float32), np.zeros(grid.E.shape, np.float32), np.zeros_like(calm)
            for name in cove["stones"]: c, ok = one(name); d = ok & (gf(c @ LIGHT, .04 / grid.px) < cove["under"]); dark += d; seen += ok; colour += c * d[..., None]
            on_water = 1 - smooth(p.gravel(grid.E, grid.N)[0], -.6, -.2) if cove["stones"] == ["land"] else 1          # (the gravel has its own, by photos)
            often = gf(dark / np.maximum(seen, 1), .05 / grid.px) * (seen > 0) * on_water
            if cove["stones"] == ["land"] and "dry" in f: often = np.maximum(often, grid.of(f["dry"], g) * on_water)          # (what never shows any water is rock, even where the land's picture has foam on it)
            a = inside * smooth(often, .2, .35); rock = np.maximum(rock, inside * smooth(often, .45, .6))
            if "water" not in cove:          # (their dark has run into the mean of the water round them)
                s = 1 / grid.px; beside = gf((edt(~(often > .12)) * grid.px < .5).astype(np.float32), .12 * s) * inside * (1 - smooth(p.gravel(grid.E, grid.N)[0], -.9, -.3)); bare, had = filled(calm, (edt(~(often > .12)) * grid.px > .9) & (calm @ LIGHT > .1), (.6 * s, 1.5 * s, 4 * s)); beside *= had > .3; calm = calm * (1 - beside[..., None]) + bare * beside[..., None]
            its = colour / np.maximum(dark, 1)[..., None]; round_it, had = filled(its, dark > 0, (.05 / grid.px, .2 / grid.px, .7 / grid.px, 2 / grid.px)); a *= np.where(dark > 0, 1, smooth(had, .3, .9))          # (a stone's edge reaches a little beyond what was dark: in its colour, and not in black)
            calm = calm * (1 - a[..., None]) + np.where(dark[..., None] > 0, its, round_it) * a[..., None]
    return calm.astype(np.float32), rock


calm = smoothed(g, calm); calm_, stones = with_stones(g, with_gravel(g, calm)); several = isinstance(k["near"], list); fines = []
for one in k["near"] if several else [k["near"]]: near = Grid(p, one["box"], one["px"]); known_ = near.of(patch, g)[..., None]; fine = mean_of(near) * (1 - known_) + np.stack([near.of(calm[..., q], g) for q in range(3)], -1) * known_; fines.append(with_stones(near, with_gravel(near, smoothed(near, fine)))[0])
H, W = E.shape; half = lambda a: np.repeat(byte(cv2.resize(a.astype(np.float32), ((W - gap) // 2, H // 2), interpolation=cv2.INTER_AREA))[..., None], 3, -1); grey_ = [("ready", half((needs + 3) / 6 * 255), k["box"]), ("rocks", half(np.maximum(f["tall"], stones) * 255.), k["box"])]; fine_ = [("near", byte(srgb(a)), one["box"]) for a, one in zip(fines, k["near"] if several else [k["near"]])]; laid_out = [("calm", byte(srgb(calm_)), 0, 0, k["box"])]; lists = ("near", "foams") if several else ()
wide = max([W] + [2 * a.shape[1] + gap for a in foams] + [a.shape[1] for _, a, _ in fine_ if several])          # (as wide as the large picture, or more where the fine ones and the shapes of the foam need it)
if several:          # ('ready' and 'rocks' side by side under it, and the fine ones under those, row by row)
    row = H + gap; laid_out += [(name, a, i * ((W - gap) // 2 + gap), row, box) for i, (name, a, box) in enumerate(grey_)]; row += H // 2 + gap; column = tall_ = 0
    for name, a, box in sorted(fine_, key=lambda q: -q[1].shape[0]):
        if column + a.shape[1] > wide: row, column, tall_ = row + tall_ + gap, 0, 0
        laid_out.append((name, a, column, row, box)); column += a.shape[1] + gap; tall_ = max(tall_, a.shape[0])
    high = row + tall_
    for i, a in enumerate(foams):          # (and the shapes of the foam, two in a row)
        a = np.repeat(byte((a + 3) / 6 * 255)[..., None], 3, -1)
        row = high + gap if i % 2 == 0 else row; laid_out.append(("foams", a, (i % 2) * (a.shape[1] + gap), row, k["foams"]["box"])); high = row + a.shape[0]
else:
    (_, a, box), = fine_; h, w_ = a.shape[:2]; high = H + gap + max(h, 2 * (H // 2) + gap); assert w_ + gap + (W - gap) // 2 <= W, "'near' has too many pixels across to stand beside the other two"
    laid_out += [("near", a, 0, H + gap, box)] + [(name, q, w_ + gap, H + gap + i * (H // 2 + gap), box) for i, (name, q, box) in enumerate(grey_)]
out = np.zeros((high, wide, 3), np.uint8); parts = {}
for name, a, column, row, box in laid_out:          # (each goes on into the gap round it as at its edge)
    m = gap // 2; a_ = np.pad(a, ((m, m), (m, m), (0, 0)), mode="edge"); r0, c0 = max(row - m, 0), max(column - m, 0); r1, c1 = min(row + a.shape[0] + m, high), min(column + a.shape[1] + m, wide); out[r0:r1, c0:c1] = a_[r0 - row + m:r1 - row + m, c0 - column + m:c1 - column + m]; part = dict(box=box, at=[column, row, a.shape[1], a.shape[0]]); part.update({q: one[q] for one in (k["near"] if several else []) if name == "near" and one["box"] == box for q in ("lace",) if q in one}); parts[name] = parts.get(name, []) + [part] if name in lists else part
Image.fromarray(out).save(sys.argv[2], quality=k.get("quality", 86), method=6); np.savez_compressed(p.at("rocks.npz"), calm=calm_.astype(np.float16), water=calm.astype(np.float16), needs=needs.astype(np.float16), white=white.astype(np.float16), rise=rise.astype(np.float16), seen=count.astype(np.uint8), parts=json.dumps(dict(size=[wide, high], **parts)))
view = lambda a: cv2.cvtColor(byte(a), cv2.COLOR_RGB2BGR); cv2.imwrite(p.at("rocks_pictures.jpg"), np.concatenate([view(srgb(land)), view(srgb(calm_)), cv2.applyColorMap(byte((needs + 3) / 6 * 255), cv2.COLORMAP_INFERNO)]), [cv2.IMWRITE_JPEG_QUALITY, 90]); [cv2.imwrite(p.at(f"rocks_near{i or ''}.jpg"), view(srgb(a)), [cv2.IMWRITE_JPEG_QUALITY, 92]) for i, a in enumerate(fines)]
print(f"{out.shape[1]} x {out.shape[0]} pixels, {os.path.getsize(sys.argv[2])} bytes; {len(laid)} photos, half of the spots in {np.median(count[count > 0]):.0f} or more")

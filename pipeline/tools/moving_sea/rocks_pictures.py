"""rocks_pictures.py <place> <out.webp>          of a shore of boulders: the water among them without foam, and how readily each spot turns white, both from the site's photos, seen from above

No photo shows all of it calm: each has white water somewhere, for the wave that ran just then. So every photo is laid flat on the sea (north up; on the land, where that is higher), its colours evened out to those of the land's own picture by the open water both show. Four pictures come of that, in one:
  calm    each spot's mean of the photos that show clear water there, without foam and as little milky as it gets. What small waves they show evens out, and the bottom stays: the app draws moving ones on it
  near    the same, finer, of the water close to the site, with a pocket of gravel that the waves cover and uncover as it lies there at the lowest water. The gravel is that of the photo which shows it best; the next ones only fill what that one doesn't see
  ready   in how many photos the spot is white. From that, by the course every wave takes there (course.py, measured on a video), how strong a wave must be to turn it white: in spreads of the foam's own height, -3 to 3 as 0 to 255
  rocks   where rocks and land stand out of the water (rocks.py). No foam there
place.json's "rocks": box [west, east, south, north] in metres, px (metres a pixel; 'ready' and 'rocks' have half as many each way), gap (pixels between the pictures), near: {box, px}, water: the photos to take, none that looks into the sun; gravel: {photos: who shows it bare, the best first; pockets: [{low, high, hides, behind}, ...]}: where the water ends at its lowest and at its highest, [[east, north], ...] each from west to east; and as far as how many metres behind the highest this picture hides that of the splats, and goes on under them (rocks.py).
After rocks.py, whose field.npz says where the shore is. Writes rocks.npz too, for rocks_values.py and pack_sea.py, and rocks_pictures.jpg to look at: the land's picture, the calm water, how readily it turns white.
"""
import json, os, sys
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as gf
from course import level_of
from place import LIGHT, Grid, Place, linear, smooth, srgb

p = Place(sys.argv[1]); k = p.rocks; gap = k.get("gap", 8); cv2.setNumThreads(2); f = np.load(p.at("field.npz"))
pale_of = lambda c: c.min(-1) / np.maximum(c.max(-1), 1e-6); is_water = lambda c: (c @ LIGHT < .16) & (c @ LIGHT > .015) & (pale_of(c) < .42)


def even(a, w, sigma): w = w.astype(np.float32); return (np.stack([gf(a[..., q] * w, sigma) for q in range(3)], -1) if a.ndim == 3 else gf(a * w, sigma)) / np.maximum(gf(w, sigma), 1e-4)[(...,) + (None,) * (a.ndim - 2)]


def filled(a, w, sigmas):          # the mean round each spot of what counts, as near by as there is enough of it
    out, had = np.zeros_like(a), np.zeros(a.shape[:2], np.float32)
    for s in sigmas: share = np.clip(gf(w.astype(np.float32), s) / .2, 0, 1) * (1 - had); out += share[..., None] * even(a, w, s); had += share
    return out / np.maximum(had, 1e-4)[..., None], had


g = Grid(p, k["box"], k["px"]); px = g.px; E, N, land = g.E, g.N, g.land; blue = is_water(land); wet = (g.field("wet", 0) > .5) & (g.field("stands", 0) < .5)


# the gravel the water uncovers (Place.gravel)
rise, inland, _ = p.gravel(E, N); shallow = rise > -1.15

# each photo's water. What it shows clear, and that evened out over a metre. (What is even is kept in spots of 4 x 4 pixels, and the rest in half precision: twenty photos take 200 MB)
less = lambda a: cv2.resize(a.astype(np.float32), (E.shape[1] // 4, E.shape[0] // 4), interpolation=cv2.INTER_AREA); more = lambda a: cv2.resize(a, E.shape[::-1], interpolation=cv2.INTER_LINEAR)
def take(name):
    c, ok, steep = g.lay(name); both = ok & blue & is_water(c); assert both.sum() > 2000, f"{name} shares no open water with the land's picture"
    by = (np.median(c[both], 0) / np.median(land[both], 0)).clip(.5, 2); c /= by; light, pale = c @ LIGHT, pale_of(c); clear = ok & (((light < .16) & (light > .012) & (pale < .42)) | (shallow & (light < .11) & (pale < .8))); clear &= ~cv2.dilate((ok & (light > .2)).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool); low, _ = filled(c, clear, (.9 / px, 3 / px)); return name, by.astype(np.float32), c.astype(np.float16), ok, less(steep), clear, less(low), less(np.clip(gf(clear.astype(np.float32), .9 / px) / .35, 0, 1))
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
            c, ok, _ = grid.lay(name); c = c / by; low = np.stack([grid.of(low[..., q], g) for q in range(3)], -1); foam = c[..., 0] / np.maximum(low[..., 0], .01); clear = clear * ok * (1 - smooth(gf(foam, 1.), 1.7, 2.4))
        clear = gf(clear.astype(np.float32), .08 / grid.px) * (clear > 0)
        out += (a * clear)[..., None] * c / np.maximum(low, 2e-3); had += a * clear
    base = common if grid is g else np.stack([grid.of(common[..., q], g) for q in range(3)], -1); return base * ((out + .12) / (had + .12)[..., None]).clip(.35, 2)


calm = mean_of(g); print(f"clear water: {100 * known[wet].mean():.0f} % of the water is clear in some photo; of {len(laid)} photos {np.median(more((1 / np.maximum((w ** 2).sum(0), 1e-6)).astype(np.float32))[wet & (known > .5)]):.1f} count at the median spot")
ok = wet & (known > .5) & is_water(calm); lost, had = filled(calm, ok & (calm[..., 0] < 1.3 * np.maximum(filled(calm, ok, (3 / px,))[0][..., 0], .01)), (1 / px, 4 / px, 15 / px)); patch = (1 - known) * (had > .01); calm = calm * (1 - patch[..., None]) + lost * patch[..., None]          # (where every photo has foam: the colour of the water round it)

# how much of the time it is white: how far on the way from calm to the foam's own colour it is, by its red, which clear water has least of. (A little of that is only light on it, or gravel under it)
total, count = np.zeros(E.shape), np.zeros(E.shape)
for _, _, c, seen, *_ in laid: c = c.astype(np.float32); rock = (pale_of(c) > .5) & (c @ LIGHT < .12); see = seen & ~cv2.dilate(rock.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool); total += np.where(see, ((c[..., 0] - np.maximum(calm[..., 0], .02) - .06) / .7).clip(0, 1), 0); count += see
near_, wide = (gf(total, s / px) / np.maximum(gf(count, s / px), 1e-3) for s in (.25, 1.2)); sure = np.clip(gf(count, .25 / px) / 10, 0, 1) * .8; white = near_ * sure + wide * (1 - sure)
# (only by the shore and by rocks in the water: farther out what looks white is the sun on the waves, or somebody swimming. And on dry land it goes on as at the water's edge)
white = white * (1 - smooth(np.minimum(g.field("shore"), g.field("rock") * 3.2), 11, 17)); white[~wet] = np.nan; dry = edt(np.isnan(white), return_distances=True, return_indices=True); inner = np.where(np.isnan(white), dry[0] * px, 0); white = white[tuple(dry[1])]; white = np.where(inner > 0, gf(white, .4 / px), white); needs = level_of(white)

# the calm water's colours, evened out to the land's where that isn't foamy itself: farther out, where the one passes into the other
good = blue & wet & (known > .5) & (edt(needs < -2.6) * px > .5); tone, had = np.zeros_like(calm), np.zeros(E.shape)
for metres in (4, 10, 25, 60): share = np.clip(gf(good.astype(np.float32), metres / px) / .2, 0, 1) * (1 - had); tone += share[..., None] * even(land, good, metres / px) / np.maximum(even(calm, good, metres / px), 1e-4); had += share
tone = np.where((had > .01)[..., None], tone / np.maximum(had, 1e-4)[..., None], 1).clip(.6, 1.6); calm *= tone; common *= tone


def smoothed(grid, calm):          # what the mean has left of the small waves goes, stones and weed on the bottom stay. (Not where the water is shallow: there it's sharp down to the stones)
    keep = smooth(p.gravel(grid.E, grid.N)[0], -.9, -.3)[..., None]; return calm * keep + np.stack([gf(calm[..., q], .2 / grid.px) for q in range(3)], -1) * (1 - keep)


def with_gravel(grid, calm):          # (the first photo's colours are evened out to the land's by the dry gravel both show. Wet stones mirror the sky, more or less of it from each side: so the next ones' to the first's, by the wet gravel both show close by)
    if "gravel" not in k: return calm
    up, metres, _ = p.gravel(grid.E, grid.N); left, bare = np.ones(up.shape, np.float32), np.zeros_like(calm); s = 1 / grid.px; dry = (g.above > 1) & (land @ LIGHT > .12) & (land @ LIGHT < .5) & (pale_of(land) > .7); had = []; first = None
    for name in k["gravel"]["photos"]:
        c, ok, _ = g.lay(name); both = dry & ok & (c @ LIGHT > .12); by = np.median(land[both], 0) / np.median(c[both], 0) if both.sum() > 500 else np.ones(3); c, ok, _ = (c, ok, 0) if grid is g else grid.lay(name); c = c * (1.1 * by).astype(np.float32); light = gf(c @ LIGHT, .06 * s); foam = light > .17 if first is None else light > .32
        if first is not None:
            both = first[1] & ok & ~foam & (up > -.3); share = gf(both.astype(np.float32), .6 * s); ratio = (even(first[0], both, .6 * s) / np.maximum(even(c, both, .6 * s), 1e-3)).clip(.4, 1.6); c = c * (1 + smooth(share, .02, .1)[..., None] * (ratio - 1)); light = gf(c @ LIGHT, .06 * s); foam |= (light > .15) | (gf(c[..., 2], .1 * s) > 1.9 * gf(c[..., 0], .1 * s))
        shows = ok & ~foam; first = first or (c, shows); a = left * smooth(gf(cv2.erode(shows.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), .12 * s), .35, .85); bare += a[..., None] * c; left -= a; had.append(f"{name} {100 * a[(up > 0) & (up < 1)].mean():.0f} % (x {', '.join(f'{v:.2f}' for v in by)})")
    rest, _ = filled(bare / np.maximum(1 - left, 1e-3)[..., None], (1 - left) > .7, (.5 * s, 2 * s, 6 * s)); bare = bare + left[..., None] * rest; print("the gravel is from", ", ".join(had)); a = (smooth(metres, -.2, 1.1) * (up > -1.19))[..., None]; return calm * (1 - a) + bare * a


calm = smoothed(g, calm); calm_ = with_gravel(g, calm); near = Grid(p, k["near"]["box"], k["near"]["px"]); known_ = near.of(patch, g)[..., None]; fine = mean_of(near) * (1 - known_) + np.stack([near.of(calm[..., q], g) for q in range(3)], -1) * known_; fine = with_gravel(near, smoothed(near, fine))
byte = lambda v: np.clip(np.round(v), 0, 255).astype(np.uint8); H, W = E.shape; half = lambda a: np.repeat(byte(cv2.resize(a.astype(np.float32), ((W - gap) // 2, H // 2), interpolation=cv2.INTER_AREA))[..., None], 3, -1); h, w_ = near.E.shape; high = H + gap + max(h, 2 * (H // 2) + gap); out = np.zeros((high, W, 3), np.uint8); parts = {}
assert w_ + gap + (W - gap) // 2 <= W, "'near' has too many pixels across to stand beside the other two"
for name, a, column, row, box in (("calm", byte(srgb(calm_)), 0, 0, k["box"]), ("near", byte(srgb(fine)), 0, H + gap, k["near"]["box"]), ("ready", half((needs + 3) / 6 * 255), w_ + gap, H + gap, k["box"]), ("rocks", half(f["tall"] * 255.), w_ + gap, H + gap + H // 2 + gap, k["box"])):          # (each goes on into the gap round it as at its edge)
    m = gap // 2; a_ = np.pad(a, ((m, m), (m, m), (0, 0)), mode="edge"); r0, c0 = max(row - m, 0), max(column - m, 0); r1, c1 = min(row + a.shape[0] + m, high), min(column + a.shape[1] + m, W); out[r0:r1, c0:c1] = a_[r0 - row + m:r1 - row + m, c0 - column + m:c1 - column + m]; parts[name] = dict(box=box, at=[column, row, a.shape[1], a.shape[0]])
Image.fromarray(out).save(sys.argv[2], quality=k.get("quality", 86), method=6); np.savez_compressed(p.at("rocks.npz"), calm=calm_.astype(np.float16), water=calm.astype(np.float16), needs=needs.astype(np.float16), white=white.astype(np.float16), rise=rise.astype(np.float16), seen=count.astype(np.uint8), parts=json.dumps(dict(size=[W, high], **parts)))
view = lambda a: cv2.cvtColor(byte(a), cv2.COLOR_RGB2BGR); cv2.imwrite(p.at("rocks_pictures.jpg"), np.concatenate([view(srgb(land)), view(srgb(calm_)), cv2.applyColorMap(byte((needs + 3) / 6 * 255), cv2.COLORMAP_INFERNO)]), [cv2.IMWRITE_JPEG_QUALITY, 90]); cv2.imwrite(p.at("rocks_near.jpg"), view(srgb(fine)), [cv2.IMWRITE_JPEG_QUALITY, 92])
print(f"{out.shape[1]} x {out.shape[0]} pixels, {os.path.getsize(sys.argv[2])} bytes; {len(laid)} photos, half of the spots in {np.median(count[count > 0]):.0f} or more")

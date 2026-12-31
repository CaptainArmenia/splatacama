"""rocks_foam.py <place> <out.webp>          a tile of the foam between boulders, as a height field (what foam_tile.py is for a flat beach): cut at any height, what stands out is that foam at some share of cover

A flat beach's foam is a sheet that opens round holes. Between rocks it is a net of threads, 2 to 5 cm wide and half a metre apart. So this one is put together from the site's own photos, laid flat (rocks_pictures.py): squares of 2.8 m from many of them, side by side where their seam shows least, each at times mirrored. All lie as the waves run, that way up in the tile, and the app lays it so.
Take photos that look down on it from close by: seen at a slant, from where a metre of water is as high in the photo as 40 cm across, the threads are smeared (the first tile, made of such, looked brushed).
In each square metre of such foam, how light a spot is follows from its rank there by one curve, at any share of cover: FLOOR + (TOP - FLOOR) / (1 + exp(-STEEP * (height + level))), with heights spread like chance (a normal distribution). So a spot's height is that curve backwards, less the mean of the metre round it. Inside a hole of the net the light says nothing: there it's the lower the farther from the threads, so that these get thicker when the level rises, as foam does.
place.json's "foam": {px: metres a pixel, size: pixels a side, from: {photo: [[west, east, south, north], ...]}}: where to take it from. No people in those, no sun mirrored in the water, no dry gravel: look at rocks_foam.jpg, which shows what was taken of each.
Writes the tile as tiles.py does (green: the height, over 6 and up by half; red: its square, over 9; so that averaged over a pixel the two say how much varies inside it), rocks_foam.npy (the heights) and rocks_foam.jpg.
"""
import io, sys
import cv2, numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as gf
from scipy.special import erfinv
from place import LIGHT, Flat, Place, srgb

p = Place(sys.argv[1]); out = sys.argv[2]
SEED, OVER, QUALITY, STONE = 12, 44, 92, .015          # OVER: how far squares go over each other, in pixels; STONE: square metres from which on one counts as such
FLOOR, TOP, STEEP = .035, .83, 1.42; OF, POWER = np.float32([.95, 1.005, 1.13]), np.float32([1.165, .978, .89])          # foam's colour at a light is OF * light ^ POWER
s = p.foam; fpx, size = s["px"], s["size"]; step = 128; side = step + OVER; rng = np.random.default_rng(SEED); assert size % step == 0, (size, step)
way = np.radians(p.rocks["waves"]["towards"]); east, north = np.sin(way), np.cos(way)
order = lambda z: np.sqrt(2) * erfinv(np.clip(2 * (z.ravel().argsort().argsort().reshape(z.shape) + .5) / z.size - 1, -.9995, .9995))


disc = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def filled(a, there):          # what is missing goes on smoothly from what is round it, and is gone in its middle: a hole of the net
    for r in (3, 6, 12, 25, 50):
        w = gf(there.astype(np.float32), r); near = ~there & (w > .08); a = np.where(near, .6 * gf(a * there, r) / np.maximum(w, 1e-3), np.where(there, a, 0)); there = there | near
    return a


def heights(name, box):          # each spot's height; which spots count; and what the photo shows
    w, e, s_, n_ = box; mid = np.array([(w + e) / 2, (s_ + n_) / 2]); half = abs(np.array([[north, east], [east, north]])) @ [(e - w) / 2, (n_ - s_) / 2]; x, y = np.meshgrid(np.arange(-half[0], half[0], fpx), np.arange(half[1], -half[1], -fpx))
    g = Flat(p, mid[0] + x * north + y * east, mid[1] - x * east + y * north, fpx); c, ok, _ = g.lay(name); ok &= (g.E > w) & (g.E < e) & (g.N > s_) & (g.N < n_)
    # (a stone is no foam: of the three channels the one that says least foam counts. A black rock is larger than 20 cm, a small dark spot is water)
    light = ((np.maximum(c, 0) / OF) ** (1 / POWER)).min(-1); rock = ((c @ LIGHT < .11) & (c[..., 0] > .62 * c[..., 2])).astype(np.uint8); rock = cv2.morphologyEx(rock, cv2.MORPH_OPEN, disc(5)); count, label, stats, _ = cv2.connectedComponentsWithStats(rock); rock = np.isin(label, 1 + np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] * fpx ** 2 > .04)); rock = cv2.dilate(rock.astype(np.uint8), disc(9)) > 0
    stone = cv2.morphologyEx(((c[..., 0] > .8 * c[..., 2]) & (light < .3)).astype(np.uint8), cv2.MORPH_OPEN, disc(5)); count, label, stats, _ = cv2.connectedComponentsWithStats(stone); rock |= cv2.dilate(np.isin(label, 1 + np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] * fpx ** 2 > STONE)).astype(np.uint8), disc(9)) > 0; stone = (cv2.dilate(stone, disc(5)) > 0) | rock
    a = filled(np.clip((light - FLOOR) / (TOP - FLOOR), 0, 1).astype(np.float32), ok & ~stone); a = .62 * a + .24 * gf(a, .05 / fpx) + .14 * gf(a, .15 / fpx); a = np.clip(a, .004, .985); h = np.log(a / (1 - a)) / STEEP
    v = ok.astype(np.float32); r = .8 / fpx; had = np.maximum(gf(v, r), 1e-3); mean = gf(h * v, r) / had; spread = np.sqrt(np.maximum(gf(h * h * v, r) / had - mean ** 2, 1e-3)); much = gf(light * v, r) / had
    return np.where(ok, h - mean, 0).astype(np.float32), ok & ~rock, c, spread, much, ok & (much > .09) & (much < .75) & (spread > .5), ok


def seam(cost):          # the cheapest path down the rows
    c = cost.astype(np.float64).copy(); H = len(c); path = np.zeros(H, int)
    for q in range(1, H): up = c[q - 1]; best = up.copy(); best[1:] = np.minimum(best[1:], up[:-1]); best[:-1] = np.minimum(best[:-1], up[1:]); c[q] += best
    path[-1] = c[-1].argmin()
    for q in range(H - 2, -1, -1): lo = max(0, path[q + 1] - 1); path[q] = lo + c[q, lo:path[q + 1] + 2].argmin()
    return path


def joined(new, old, sides):          # how much of a new square counts, spot by spot, over what is there on those sides (left, right, above, below); and how much its worst seam shows
    d = cv2.GaussianBlur((new - old) ** 2, (5, 5), 1.2) + .02; edge = 9. * (np.minimum(np.arange(OVER), np.arange(OVER)[::-1]) < 3); take = np.ones((side, side), np.float32); at = np.arange(side); shows = 0.
    for which, (has, strip) in enumerate(zip(sides, (d[:, :OVER], d[:, -OVER:], d[:OVER].T, d[-OVER:].T))):
        if not has: continue
        way = seam(strip + edge); shows = max(shows, cv2.blur(strip[at, way][:, None].astype(np.float32), (1, 25)).max()); where_ = way + (side - OVER if which % 2 else 0); part = np.clip((at[None] - where_[:, None]) * (-1 if which % 2 else 1) / 5. + .5, 0, 1); take = np.minimum(take, part if which < 2 else part.T)
    return take, shows


laid = {}; spots = []; worst = []; every = round(.32 / fpx)
for name, boxes in s["from"].items():
    for i, box in enumerate(boxes):
        z, good, c, spread, much, foam, ok = laid[f"{name}.{i}"] = heights(name, box)
        if min(z.shape) <= side: continue
        over = lambda a: cv2.boxFilter(a.astype(np.float32), -1, (side, side), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT)[:z.shape[0] - side:every, :z.shape[1] - side:every]
        ys, xs = np.nonzero((over(good) > .94) & (over(foam) > .8) & (over(ok) > .9999)); fine = gf(z, .016 / fpx); threads, grain = (over(q ** 2)[ys, xs] for q in (fine - gf(z, .07 / fpx), z - fine)); spots += [(f"{name}.{i}", y * every, x * every, q, r / q) for y, x, q, r in zip(ys, xs, threads, grain)]
        print(f"{name}: {good.sum() * fpx ** 2:.0f} m2 of foam, {len(ys)} squares, their threads {np.sqrt(np.median(threads)) if len(ys) else 0:.2f} of the spread, grain {np.median(grain / threads) if len(ys) else 0:.2f}, spread {np.median(spread[good]) if good.any() else 0:.2f}, light {much[good].mean() if good.any() else 0:.2f}")
# (of each photo's squares, and of all, those that show threads best: some are out of focus, or too even)
least = np.quantile([q[3] for q in spots], .35); most = np.quantile([q[4] for q in spots], .7); spots = [q[:3] for q in spots if q[3] > least and q[4] < most]
assert len(spots) > 40, "too few squares without rocks"
turned = lambda z, how: z[::(-1 if how & 1 else 1), ::(-1 if how & 2 else 1)]; patch = lambda i, how: turned(laid[spots[i][0]][0][spots[i][1]:spots[i][1] + side, spots[i][2]:spots[i][2] + side], how)
small = np.stack([cv2.resize(patch(i, how), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA) for i in range(len(spots)) for how in range(4)]); print(len(spots), "squares, each four ways")

# side by side, all round: each goes over what is there already along the line that shows least. Of the squares that fit best, the one whose seams show least is taken, but never the same water twice close by (mirrored, a square fits itself best)
tile, there, used, laid_at = np.zeros((size, size), np.float32), np.zeros((size, size), bool), np.zeros(len(spots)), {}; where = np.array([(list(laid).index(q[0]) * 1e5 + q[1], q[2]) for q in spots]); share = lambda i: np.clip(1 - abs(where - where[i]) / side, 0, 1).prod(1)          # how much of a square all others have in common with it
for row in range(size // step):
    for col in range(size // step):
        ys, xs = (np.arange(side) + row * step) % size, (np.arange(side) + col * step) % size; old, had = tile[np.ix_(ys, xs)], there[np.ix_(ys, xs)]
        o, h = (cv2.resize(q.astype(np.float32), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA) for q in (old, had)); h = h > .99; cost = ((small[:, h] - o[h]) ** 2).mean(1) if h.any() else np.zeros(len(small)); near = [q for (y, x), q in laid_at.items() if min((y - row) % (size // step), (row - y) % (size // step)) < 3 and min((x - col) % (size // step), (col - x) % (size // step)) < 3]; cost = cost * np.repeat(1 + 2 * used, 4) + 1e-3 * rng.random(len(small)) + (9 * np.repeat(np.max([share(q) for q in near], 0) > .12, 4) if near else 0); order_ = np.argsort(cost)[:24] if h.any() else [rng.integers(len(small))]; sides = had[side // 2, :OVER // 2].all(), had[side // 2, -OVER // 2:].all(), had[:OVER // 2, side // 2].all(), had[-OVER // 2:, side // 2].all(); best = None
        for pick in order_:
            new = patch(pick // 4, pick % 4); take, shows = joined(new, old, sides); shows = shows * (1 + used[pick // 4]) + (99 if cost[pick] > 8 else 0)
            if best is None or shows < best[0]: best = shows, pick, new, take
        shows, pick, new, take = best; worst.append(shows); used += share(pick // 4); laid_at[row, col] = pick // 4; take = np.where(had, take, 1); tile[np.ix_(ys, xs)] = old * (1 - take) + new * take; there[np.ix_(ys, xs)] = True
print("the seams that show most, in spreads:", np.round(np.sort(np.sqrt(worst))[::-1][:6], 2)); print("squares used", len(set(laid_at.values())), "of", size // step, "x", size // step, "| photos", {n: sum(spots[q][0][:4] == n for q in laid_at.values()) for n in s["from"]})

w = lambda a, r: gf(a, r / fpx, mode="wrap"); mean = w(tile, .9); z = (tile - mean) / np.sqrt(np.maximum(w(tile ** 2, .9) - mean ** 2, .05)); z = order(z).astype(np.float32); np.save(p.at("rocks_foam.npy"), z)
to_bytes = lambda a: (np.clip(a, 0, 1) * 255).round().astype(np.uint8); three = np.stack([to_bytes(z * z / 9), to_bytes(z / 6 + .5), np.full(z.shape, 128, np.uint8)], -1); buf = io.BytesIO(); Image.fromarray(three).save(buf, "WEBP", quality=QUALITY, method=6, use_sharp_yuv=True); open(out, "wb").write(buf.getvalue()); print(f"{out}: {size} x {size}, {size * fpx:.2f} m, {len(buf.getvalue()) / 1000:.0f} KB")
print("spread that is left where a pixel is 1, 2, 4, ... times as large:", " ".join(f"{cv2.resize(z, None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA).std():.2f}" for q in (1, 2, 4, 8, 16, 32, 64)))
S_ = 460; looks = []
for name, (_, good, c, *_) in laid.items(): q = srgb(c * (.35 + .65 * good[..., None]))[..., ::-1]; f_ = S_ / max(q.shape[:2]); q = cv2.resize(q.astype(np.float32), None, fx=f_, fy=f_, interpolation=cv2.INTER_AREA); full = np.zeros((S_, S_, 3), np.uint8); full[:q.shape[0], :q.shape[1]] = q.clip(0, 255).astype(np.uint8); cv2.putText(full, name, (6, 18), 0, .6, (0, 255, 0), 2); looks.append(full)
while len(looks) % 4: looks.append(np.zeros((S_, S_, 3), np.uint8))
cv2.imwrite(p.at("rocks_foam.jpg"), np.concatenate([np.concatenate(looks[i:i + 4], 1) for i in range(0, len(looks), 4)]), [1, 88])

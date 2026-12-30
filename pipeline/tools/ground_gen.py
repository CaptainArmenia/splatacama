"""Top-down ground texture for ground_views.py, laid from tiles of the real ground: real detail at every distance, the
broad colours the photos saw.

The texture ground_views.py paints from the ground-level photos is right in its broad colours but smeared: those
photos see the ground 1-5 degrees below the horizon, so from above it shows radial streaks, and about half of it is
never seen at all. This builds a replacement:

1. Layout: ground_views.py's texture, low-passed and blurred evenly (about 12 m), so only its broad colours remain,
   brightened and warmed toward the colour of the drone's top-down ground near the site, where raised views look at
   the ground steeply.
2. Tiles: real top-down ground (ground_tiles.py: drone photo crops and windows of the drone ortho) scattered over the
   whole area on a jittered grid, each with a random rotation and soft edges, later ones on top. The arrangement is
   fixed in world coordinates, then drawn at several resolutions (squares centred on the site, from 4 cm to 1.28 m per
   pixel, each twice the size of the last), so the levels agree where they are blended. Each level is scaled to the
   layout's broad colours, and the real ortho is pasted back near the site.
3. Texture: the levels resampled into ground_views.py's polar texture (finest level that covers each cell, blended
   across level edges), written as texture.npy into a new cache next to copies of the height maps.

FLUX.2 klein 4B (mflux) was tried for generating this ground (2026-11-04/05): it ignores scale instructions and,
even started from a real crop, swaps this ground for a generic desert (blue-grey pebbles, spiky tufts).

Usage: ground_gen.py <ground_views cache> <new cache> <tiles dir> <drone_ortho.png> [--r-out 630] [--seed 1]
"""
import argparse
import math
import os
import shutil
import time

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter

ap = argparse.ArgumentParser()
ap.add_argument("cache")
ap.add_argument("out_cache")
ap.add_argument("tiles", help="ground_tiles.py output")
ap.add_argument("ortho", help="drone_ortho.py output (RGBA, centred on the site)")
ap.add_argument("--tile-res", type=float, default=0.02, help="meters per pixel of the tiles")
ap.add_argument("--ortho-res", type=float, default=0.01, help="meters per pixel of the ortho")
ap.add_argument("--r-out", type=float, default=630.0, help="must match the ground_views.py --r-out of the cache")
ap.add_argument("--layout", help="ground_views cache to take the broad colours from (default: <cache>); use one painted from the photos only: --extra renders bring the old model's smears")
ap.add_argument("--px", type=int, default=1536)
ap.add_argument("--levels", type=float, nargs="+", default=[0.04, 0.08, 0.16, 0.32, 0.64, 1.28], help="m per pixel")
ap.add_argument("--spacing", type=float, default=1.5, help="tile grid spacing, meters")
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()
os.makedirs(args.out_cache, exist_ok=True)

R_IN, Q, N_AZ = 15.0, 1.0015, 4096  # as ground_views.py
N_R = int(math.ceil(math.log(args.r_out / R_IN) / math.log(Q)))
PX = args.px
rng = np.random.default_rng(args.seed)

# 1. Layout ----------------------------------------------------------------------------------------------------------
tex = np.load(os.path.join(args.layout or args.cache, "texture.npy"))
assert tex.shape[:2] == (N_R, N_AZ), f"texture is {tex.shape[:2]}, expected {(N_R, N_AZ)}: check --r-out"
low = gaussian_filter(tex, (25, 25, 0), mode=("nearest", "wrap", "nearest"))  # about 4% of the distance
ortho = np.asarray(Image.open(args.ortho), np.float32)
o_a = ortho[..., 3] / 255
on = ortho.shape[0] * args.ortho_res / 2
og = (np.arange(ortho.shape[0]) + 0.5) * args.ortho_res - on
ogx, ogy = np.meshgrid(og, -og)
rr = R_IN * Q ** (np.arange(N_R) + 0.5)
gain_near = (ortho[(o_a > 0.5) & (np.hypot(ogx, ogy) > 12)][:, :3].mean(0)
             / tex[(rr > 15) & (rr < 25)].reshape(-1, 3).mean(0))
print(f"top-down / photo colour near the site: {gain_near.round(2)}")


def polar_lookup(t, gx, gy):
    r = np.hypot(gx, gy)
    fa = (np.arctan2(gx, gy) % (2 * np.pi)) / (2 * np.pi) * N_AZ - 0.5
    fr = np.log(np.maximum(r, R_IN) / R_IN) / math.log(Q) - 0.5
    out = np.stack([map_coordinates(t[..., k], [fr.ravel().clip(0, N_R - 1), fa.ravel() % N_AZ], order=1,
                                    mode="grid-wrap") for k in range(3)], -1)
    return out.reshape(*gx.shape, 3)


# Broad colours only: the polar low-pass still carries radial streaks and the odd bright line, so median-filter and
# blur again evenly (12 m), on a 1 m grid over the whole area
LAY_EXT = args.r_out * 1.05
_g = np.arange(-LAY_EXT, LAY_EXT, 1.0) + 0.5
_gx, _gy = np.meshgrid(_g, -_g)
_w = np.clip((60 - np.hypot(_gx, _gy)) / 40, 0, 1)[..., None]  # 1 at 20 m, 0 from 60 m
LAY = polar_lookup(low, _gx, _gy) * (1 + _w * (gain_near - 1))
LAY = gaussian_filter(median_filter(LAY, size=(12, 12, 1)), (12, 12, 0))


def layout(half):
    g = (np.arange(PX) + 0.5) / PX * 2 * half - half
    gx, gy = np.meshgrid(g, g)  # rows north to south
    fx, fy = gx + LAY_EXT - 0.5, gy + LAY_EXT - 0.5
    return np.stack([map_coordinates(LAY[..., k], [fy.ravel(), fx.ravel()], order=1, mode="nearest")
                     for k in range(3)], -1).reshape(PX, PX, 3)


def ortho_at(half):
    """The real top-down ground resampled to a level, and its alpha (feathered over about 1 m)."""
    s = 2 * half / PX
    g = (np.arange(PX) + 0.5) * s - half
    gx, gy = np.meshgrid(g, g)  # rows north to south, like the ortho
    fx, fy = (gx + on) / args.ortho_res - 0.5, (gy + on) / args.ortho_res - 0.5
    src = np.concatenate([ortho[..., :3] * o_a[..., None], o_a[..., None]], -1)
    sig = max(s / args.ortho_res / 2 - 0.5, 0)  # anti-alias before sampling
    if sig > 0:
        src = gaussian_filter(src, (sig, sig, 0))
    vals = np.stack([map_coordinates(src[..., k], [fy.ravel(), fx.ravel()], order=1, cval=0) for k in range(4)], -1)
    vals = vals.reshape(PX, PX, 4)
    col = vals[..., :3] / np.maximum(vals[..., 3], 1e-6)[..., None]
    a = gaussian_filter((vals[..., 3] > 0.9).astype(np.float32), max(1.0 / s / 2, 1))
    return col, np.clip(a * 2 - 1, 0, 1)


# 2. Tiles -----------------------------------------------------------------------------------------------------------
tiles = []
for f in sorted(os.listdir(args.tiles)):
    t = np.asarray(Image.open(os.path.join(args.tiles, f)).convert("RGB"), np.float32)
    tiles.append(t)
bank_mean = np.mean([t.reshape(-1, 3).mean(0) for t in tiles], 0)
tiles = [t * (bank_mean / t.reshape(-1, 3).mean(0)) for t in tiles]  # same average colour, so no patchwork
# Placements in world meters (east, north): jittered grid over the whole area, random tile, rotation and mirror
ext = args.r_out * 1.05
g = np.arange(-ext, ext + args.spacing, args.spacing)
px_, py_ = np.meshgrid(g, g)
n_pl = px_.size
place_x = px_.ravel() + rng.uniform(-0.25, 0.25, n_pl) * args.spacing
place_y = py_.ravel() + rng.uniform(-0.25, 0.25, n_pl) * args.spacing
place_t = rng.integers(len(tiles), size=n_pl)
place_o = rng.integers(8, size=n_pl)
order = rng.permutation(n_pl)
print(f"{len(tiles)} tiles, {n_pl} placements")


def oriented(t, o):
    t = np.rot90(t, o % 4)
    return t[:, ::-1] if o >= 4 else t


N_BLOBS = 16
place_m = rng.integers(N_BLOBS, size=n_pl)
blob_shape = rng.normal(size=(N_BLOBS, 3, 2))  # radius wobble: 3 harmonics, cos and sin weights
blob_cache = {}


def blob(n, k):
    """Soft irregular outline filling most of an n x n tile, so no square edges show where tiles overlap."""
    if n < 16:  # a few pixels: the outline wouldn't show, and would leave gaps
        return np.ones((n, n), np.float32)
    if (n, k) not in blob_cache:
        u = (np.arange(n) + 0.5) / n * 2 - 1
        x, y = np.meshgrid(u, u)
        th = np.arctan2(y, x)
        wob = sum(blob_shape[k, h, 0] * np.cos((h + 2) * th) + blob_shape[k, h, 1] * np.sin((h + 2) * th) for h in range(3))
        r = np.hypot(x, y) / (0.92 + 0.05 * wob)  # 1 at the outline
        e = np.clip((1 - r) / 0.3, 0, 1)
        blob_cache[(n, k)] = e * e * (3 - 2 * e)
    return blob_cache[(n, k)]


def draw_level(s):
    half = PX * s / 2
    canvas = np.zeros((PX, PX, 3), np.float32)
    cov = np.zeros((PX, PX), np.float32)
    scaled = {}
    for i in order:
        side_m = tiles[place_t[i]].shape[0] * args.tile_res
        if abs(place_x[i]) - side_m / 2 > half or abs(place_y[i]) - side_m / 2 > half:
            continue
        key = (place_t[i], place_o[i])
        if key not in scaled:
            n = max(int(round(side_m / s)), 2)
            img = Image.fromarray(oriented(tiles[place_t[i]], place_o[i]).clip(0, 255).astype(np.uint8))
            scaled[key] = np.asarray(img.resize((n, n), Image.LANCZOS), np.float32)
        img = scaled[key]
        a = blob(img.shape[0], place_m[i])
        n = img.shape[0]
        c0 = int(round((place_x[i] + half) / s - n / 2))
        r0 = int(round((half - place_y[i]) / s - n / 2))
        ys, xs = slice(max(r0, 0), min(r0 + n, PX)), slice(max(c0, 0), min(c0 + n, PX))
        ts = (slice(ys.start - r0, ys.stop - r0), slice(xs.start - c0, xs.stop - c0))
        aa = a[ts][..., None]
        canvas[ys, xs] = canvas[ys, xs] * (1 - aa) + img[ts] * aa
        cov[ys, xs] = cov[ys, xs] * (1 - aa[..., 0]) + aa[..., 0]
    g = (np.arange(PX) + 0.5) * s - half
    inside = np.hypot(*np.meshgrid(g, g)) < args.r_out  # tiles only cover the texture's disc
    assert cov[inside].min() > 0.5, f"tiles leave gaps at {s} m per pixel: lower --spacing"
    lay = layout(half)
    canvas = np.where(cov[..., None] > 0.5, canvas / np.maximum(cov, 1e-6)[..., None], lay)  # soft edges only
    # Broad colours from the layout (multiplicative, so the tiles keep their contrast), over about 6 m
    sig = max(6.0 / s, 2.0)
    out = canvas * (gaussian_filter(lay, (sig, sig, 0)) / np.maximum(gaussian_filter(canvas, (sig, sig, 0)), 1))
    oc, oa = ortho_at(half)
    return out * (1 - oa[..., None]) + oc * oa[..., None]


levels = []
for s in args.levels:
    t0 = time.time()
    img = draw_level(s)
    Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(os.path.join(args.out_cache, f"level_{round(s * 100):03d}cm.png"))
    levels.append((s, img))
    print(f"{s * 100:.0f} cm per pixel: {time.time() - t0:.0f} s", flush=True)

# 3. Texture ---------------------------------------------------------------------------------------------------------
az = (np.arange(N_AZ) + 0.5) / N_AZ * 2 * np.pi
A, Rr = np.meshgrid(az, rr)
cx, cy = Rr * np.sin(A), Rr * np.cos(A)  # east, north
acc, wsum = np.zeros((N_R, N_AZ, 3), np.float32), np.zeros((N_R, N_AZ), np.float32)
for s, img in sorted(levels):  # finest first: each takes the weight the finer ones left
    half = PX * s / 2
    edge = np.maximum(np.abs(cx), np.abs(cy)) / half  # 1 at the square's edge
    w = np.clip((0.95 - edge) / 0.15, 0, 1) * (1 - wsum)
    fx, fy = (cx + half) / s - 0.5, (half - cy) / s - 0.5
    col = np.stack([map_coordinates(img[..., k], [fy.ravel(), fx.ravel()], order=1, mode="nearest")
                    for k in range(3)], -1).reshape(N_R, N_AZ, 3)
    acc += col * w[..., None]
    wsum += w
assert (wsum > 0.99).all(), "the coarsest level doesn't reach --r-out"
new = acc / wsum[..., None]
np.save(os.path.join(args.out_cache, "texture.npy"), new.astype(np.float32))
for f in ("height.npy", "height_ground.npy", "height_top.npy"):
    shutil.copyfile(os.path.join(args.cache, f), os.path.join(args.out_cache, f))
n = 2000
g = (np.arange(n) + 0.5) / n * 2 * args.r_out - args.r_out
gx, gy = np.meshgrid(g, -g)
prev = polar_lookup(new, gx, gy)
prev[(np.hypot(gx, gy) < R_IN) | (np.hypot(gx, gy) > args.r_out)] = 255
Image.fromarray(prev.clip(0, 255).astype(np.uint8)).save(os.path.join(args.out_cache, "texture_topdown.png"))
print(f"texture -> {args.out_cache}/texture.npy")

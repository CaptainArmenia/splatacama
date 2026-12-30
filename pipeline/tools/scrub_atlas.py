"""Cuts a site's plants and stones out of its photos into the atlas the app scatters around the site (the app's
src/effects/scrub.ts), with the settings in scrub/<scene id>.json.

Writes <build.out>/<id>_scrub.webp (4 x 2 side views of 512 x 256, then a row of 8 views from above of 256 x 256, for
the ground under them), <id>_scrub.json (what the app reads: each kind's size and share, how thick they grow, and the
colour of the bare ground at the splat's edge) and <id>_scrub_check.jpg. The app's landmarks.json entry points at the
JSON: environment.scrubUrl.

Why photos: plants drawn by a program read as cartoon mounds, however tuned. A plant seen whole in a photo is keyed
off the ground by colour inside a hand-drawn outline; where only close, cropped plants are to be had, their twigs are
keyed instead and given a drawn outline. tools/scrub_pick.py prints a photo with a pixel grid for drawing outlines.

scrub/<id>.json:
  photos   {name: {path, sand [x, y, w, h]}}: the photos to cut from (paths from the work folder, or absolute), each
           with a patch of its bare ground, which its plants are keyed against
  kinds    up to 8, each {name, photo} with
             outline [[x, y], ...] and key: "dark" | "grey" | "both" | "differs", the plant is what's darker than
               the ground, greyer than it, either, or any other colour than it ("dark": [lo, hi] and "grey":
               [lo, hi] move the thresholds, as fractions of the ground's brightness and warmth); or "outline",
               everything inside a carefully drawn outline (stones, whose pale faces no colour tells from sand); or
             twigs [x, y, w, h] and twigs_from (brightness, 0-255): a patch of a close plant's twigs;
           share, its part of the plants that stand apart, and scatter, its part of the small things strewn between
           them (tufts, stones), at half to one and a half times its size;
           and width, height in metres. Without them the size comes from the reconstruction: the kind's photo must
           be one of the scene's registered ones, and the plant is as far as the ground at its foot.
  plants   {cell, density, tufts, litter, size [min, max]}: the grid the plants are scattered on (metres), how many
           cells get one where they grow thickest, strewn things and ground-only litter per cell, and the plants'
           size range against their kind's (defaults below)
  atlas_of another scene id, instead of photos and kinds: this scene uses that one's atlas (a neighbour's)
           shares {kind name: [share, scatter]}, optional: this scene's own mix of that atlas's kinds
  shade    true, optional: the app darkens each plant to the land it stands on (land much darker than the
           splat's edge: the second batch's grey shingle and slopes, where bright cut-outs read as confetti)
  ground   [r, g, b], optional: the bare ground's colour as the app shows it at the splat's edge (sRGB, the
           brighter part of open ground in a screenshot), when the splat's edge splats don't give it: Brush
           made most of Pirka 5's pure black or white, and the rest came out far brighter than it renders

The colour of the bare ground comes from the scene's cropped splat (the brighter splats of its outer ring), so the
terrain meets the splat in its colour, and the plants are brought to the same exposure.

Usage (from ~/datasets/pircas-work, in the pipeline's Python environment):
  scrub_atlas.py <scene id> [--out-dir dir]
"""
import argparse
import json
import os
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage as ndi

WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CELL_W, CELL_H, TOP = 512, 256, 256
PLANTS = {"cell": 2, "density": 0.9, "tufts": 0.8, "litter": 3, "size": [0.45, 1.25]}
# Keying thresholds, as fractions of the bare ground's brightness and of its warmth ((red - blue) / brightness)
DARK = [0.57, 0.76]
GREY = [0.31, 0.63]

ap = argparse.ArgumentParser()
ap.add_argument("scene_id")
ap.add_argument("--out-dir", help="instead of scenes.json build.out")
args = ap.parse_args()
scene = json.load(open(os.path.join(WORK, "scenes.json")))[args.scene_id]
build = scene["build"]
out_dir = args.out_dir or os.path.join(WORK, build["out"])
prefix = os.path.join(out_dir, args.scene_id)
config = json.load(open(os.path.join(WORK, "scrub", args.scene_id + ".json")))
rng = np.random.default_rng(20250406)
LUMA = np.array([0.299, 0.587, 0.114], np.float32)
to_linear = lambda c: ((np.asarray(c, np.float64) / 255 + 0.055) / 1.055) ** 2.4
to_srgb = lambda c: (1.055 * np.clip(c, 0, 1) ** (1 / 2.4) - 0.055) * 255


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def bare_ground(colours):
    """The colour of open ground among stones, plants and their shadows: the middle of its brighter part"""
    colours = colours.reshape(-1, 3).astype(np.float32)
    bright = colours @ LUMA
    return np.median(colours[bright >= np.percentile(bright, 60)], axis=0)


def splat_ground():
    """The bare ground at the edge of the scene's cropped splat (sRGB)"""
    data = np.fromfile(prefix + "_center.splat", dtype=np.uint8).reshape(-1, 32)
    position = data[:, :12].copy().view(np.float32).reshape(-1, 3)
    metres = np.hypot(position[:, 0], position[:, 2]) * scene["diameter"] / 0.8
    ring = (metres > 0.75 * build["fade"]) & (metres < build["fade"] + 1) & (data[:, 27] > 200)
    colours = data[ring, 24:27]
    if np.percentile(colours.astype(np.float32) @ LUMA, 60) == 0:
        # Mostly pure black (Pirka 5 of the second batch: Brush saturated 61% of its edge splats to black, 23% to
        # white; they blend, they aren't ground colour): leave the saturated ones out. Earlier sites never get here,
        # so their atlases rebuild as they were.
        colours = colours[(colours.max(axis=1) > 0) & (colours.min(axis=1) < 255)]
    return bare_ground(colours)


def noise(shape, sigma):
    n = ndi.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma)
    return n / (np.abs(n).max() + 1e-6)


class Photo:
    def __init__(self, path, sand):
        self.path = os.path.expanduser(path if os.path.isabs(os.path.expanduser(path)) else os.path.join(WORK, path))
        self.rgb = np.asarray(ImageOps.exif_transpose(Image.open(self.path)).convert("RGB")).astype(np.float32)
        self.luma = self.rgb @ LUMA
        self.warmth = (self.rgb[..., 0] - self.rgb[..., 2]) / np.maximum(self.luma, 1)
        x, y, w, h = sand
        self.sand = bare_ground(self.rgb[y:y + h, x:x + w])
        # The photo's exposure, brought to the splat's (it averages many photos; one photo can be darker or lighter)
        self.exposure = np.clip(to_linear(ground) / to_linear(self.sand), 0.75, 1.35)
        print(f"{os.path.basename(self.path)}: bare ground {self.sand.round()}, exposure x{self.exposure.round(2)}")


def key_whole(photo, kind):
    """A plant seen whole: what differs from the ground inside its outline. Returns RGBA and the outline's box."""
    outline = kind["outline"]
    xs, ys = [p[0] for p in outline], [p[1] for p in outline]
    x0, x1, y0, y1 = max(min(xs) - 10, 0), max(xs) + 10, max(min(ys) - 10, 0), max(ys) + 10
    m = Image.new("L", (x1 - x0, y1 - y0), 0)
    ImageDraw.Draw(m).polygon([(x - x0, y - y0) for x, y in outline], fill=255)
    colour, y, w = photo.rgb[y0:y1, x0:x1], photo.luma[y0:y1, x0:x1], photo.warmth[y0:y1, x0:x1]
    mode = kind.get("key", "dark")
    if mode == "outline":
        return np.dstack([colour, ndi.gaussian_filter(np.asarray(m).astype(np.float32), 1.2)]), (x0, y0, x1, y1)
    sand = photo.sand
    # The outline's own edge is ragged, so it doesn't show where it cuts a neighbour off
    inside = (ndi.gaussian_filter(np.asarray(m).astype(np.float32) / 255, 7) + 0.3 * noise(m.size[::-1], 5)
              + 0.2 * noise(m.size[::-1], 2))
    sand_luma = float(sand @ LUMA)
    sand_warmth = max(float(sand[0] - sand[2]) / sand_luma, 0.02)
    lo, hi = kind.get("dark", DARK)
    dark = 1 - smooth(y, lo * sand_luma, hi * sand_luma)
    lo, hi = kind.get("grey", GREY)
    grey = 1 - smooth(w, lo * sand_warmth, hi * sand_warmth)
    if mode == "dark":
        alpha = dark
    elif mode == "grey":
        alpha = np.maximum(grey, dark * ndi.grey_dilation(grey, size=9))
    elif mode == "both":
        alpha = np.maximum(dark, grey)
    else:  # "differs": brightness or hue away from the ground's
        hue = np.linalg.norm(colour / np.maximum(y, 1)[..., None] - sand / sand_luma, axis=-1)
        alpha = np.maximum(smooth(np.abs(y - sand_luma) / sand_luma, 0.12, 0.24), smooth(hue, 0.07, 0.14))
    # Where the outline cuts through a plant's dark mass only its lighter twigs stay, as at a plant's own edge
    alpha = (np.maximum(alpha, ndi.grey_closing(alpha, size=5)) * smooth(inside, 0.42, 0.58)
             * np.maximum(smooth(inside, 0.6, 0.85), smooth(y, 0.35 * sand_luma, 0.5 * sand_luma)))
    # Stones and their shadows key too: only what hangs together with the plant stays
    labels, count = ndi.label(alpha > 0.5)
    if count:
        areas = ndi.sum(np.ones_like(alpha), labels, range(1, count + 1))
        keep = np.isin(labels, 1 + np.flatnonzero(areas >= 0.04 * areas.max()))
        alpha *= ndi.gaussian_filter(ndi.binary_dilation(keep, iterations=2).astype(np.float32), 1)
    return np.dstack([colour, alpha * 255]), (x0, y0, x1, y1)


def draw_from_twigs(photo, kind):
    """A close plant's twigs, given a drawn outline: solid at its heart, only twigs toward its edge"""
    x, y, w, h = kind["twigs"]
    patch = Image.fromarray(photo.rgb[y:y + h, x:x + w].astype(np.uint8)).resize((CELL_W, CELL_H), Image.LANCZOS)
    colour = np.asarray(patch).astype(np.float32)
    bright = colour @ LUMA
    py, px = np.mgrid[0:CELL_H, 0:CELL_W].astype(np.float32)
    u, v = (px - CELL_W / 2) / (CELL_W / 2 - 6), (CELL_H - py) / (CELL_H - 6)
    angle = np.arctan2(u, v)
    reach = 1.0
    for _ in range(4):
        reach = reach - (0.05 + 0.1 * rng.random()) * (0.5 + 0.5 * np.sin(angle * rng.integers(2, 7) + rng.random() * 6.28))
    depth = reach - np.hypot(u, v) + 0.1 * noise((CELL_H, CELL_W), 7) + 0.05 * noise((CELL_H, CELL_W), 2)
    twigs_from = kind["twigs_from"]
    alpha = smooth(depth, 0.0, 0.03) * np.maximum(smooth(bright, twigs_from, twigs_from + 25), smooth(depth, 0.1, 0.38))
    return np.dstack([colour, alpha * 255])


def size_from_reconstruction(photo, box, sprite):
    """A plant's width and height in metres: its size in the photo at the distance where the ray through its foot
    meets the ground (ground_views.py's height map, walls and rocks included)"""
    poses = np.load(os.path.join(WORK, scene["source"].replace(" ", "_"), "poses.npz"))
    name = os.path.basename(photo.path)
    found = np.flatnonzero(poses["names"] == name)
    if not len(found):
        raise SystemExit(f"{name} isn't one of the scene's registered photos: give the kind a width and height")
    R, t, K = poses["R"][found[0]], poses["t"][found[0]], poses["K"]
    scale = poses["wh"][0] / photo.rgb.shape[1]  # the reconstruction's photos are smaller copies
    ys, xs = np.nonzero(sprite[..., 3] > 80)
    foot = np.array([(box[0] + (xs.min() + xs.max()) / 2) * scale, (box[1] + ys.max() - 0.1 * (ys.max() - ys.min())) * scale, 1])
    ray = np.linalg.solve(K, foot)
    eye, direction = -R.T @ t, R.T @ ray  # one unit along the ray is one metre of depth
    heights = np.load(os.path.join(WORK, build["cache"], "height.npy"), mmap_mode="r")
    cell, n = 0.25, heights.shape[0]
    centre = np.array(scene["center"])
    for depth in np.arange(0.5, 150, 0.1):
        at = eye + direction * depth
        i = int(round((n * cell / 2 - cell / 2 + at[1] - centre[1]) / cell))
        j = int(round((n * cell / 2 - cell / 2 + at[0] - centre[0]) / cell))
        if not (0 <= i < n and 0 <= j < n):
            break
        if at[2] <= heights[i, j]:
            metres_per_pixel = depth * scale / K[0, 0]
            return (xs.max() - xs.min()) * metres_per_pixel, (ys.max() - ys.min()) * metres_per_pixel, depth
    raise SystemExit(f"{name}: the ray through {kind['name']} never meets the ground: give it a width and height")


def fit(sprite, width, height):
    """Stretches the plant to fill a cell, standing on its bottom edge"""
    ys, xs = np.nonzero(sprite[..., 3] > 80)
    crop = sprite[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    im = Image.fromarray(crop.astype(np.uint8), "RGBA").resize((width - 8, height - 4), Image.LANCZOS)
    cell = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    cell.paste(im, (4, 4))
    return np.asarray(cell).astype(np.float32)


def from_above(side, solid):
    """A plant seen from above: its side view laid out around its root, as its branches lie. A stone (`solid`) looks
    from above much as from the side."""
    canvas = Image.new("RGBA", (TOP, TOP), (0, 0, 0, 0))
    if solid:
        canvas.paste(Image.fromarray(side.astype(np.uint8), "RGBA").resize((236, 190), Image.LANCZOS), (10, 33))
        return np.asarray(canvas).astype(np.float32)
    petal = Image.fromarray(side.astype(np.uint8), "RGBA").resize((170, 118), Image.LANCZOS)
    count = 7
    for i in rng.permutation(count):
        layer = Image.new("RGBA", (TOP, TOP), (0, 0, 0, 0))
        layer.paste(petal, (TOP // 2 - 85 + int(rng.integers(-14, 15)), TOP // 2 - 118 + int(rng.integers(0, 16))))
        layer = layer.rotate(i * 360 / count + rng.uniform(-18, 18), resample=Image.BICUBIC, center=(TOP / 2, TOP / 2))
        canvas = Image.alpha_composite(canvas, layer)
    return np.asarray(canvas).astype(np.float32)


def bleed(cell):
    """Gives transparent pixels the colour of the nearest solid ones, so the texture's filtering doesn't darken edges"""
    solid = cell[..., 3] > 100
    if not solid.any():
        return cell
    _, (iy, ix) = ndi.distance_transform_edt(~solid, return_indices=True)
    out = cell.copy()
    out[..., :3] = np.where(solid[..., None], cell[..., :3], cell[iy, ix, :3])
    return out


if "ground" in config:
    # Set by hand, from a render of the site in the app, where the splat's edge splats don't give it
    ground = np.array(config["ground"], np.float32)
    print(f"bare ground (scrub/{args.scene_id}.json): {ground.round()}")
else:
    ground = splat_ground()
    print(f"bare ground at the splat's edge: {ground.round()}")
described = {"sand": [int(round(v)) for v in ground], **PLANTS, **config.get("plants", {})}
if config.get("shade"):
    described["shade"] = True
if "atlas_of" in config:
    other = json.load(open(os.path.join(WORK, "scrub", config["atlas_of"] + ".json")))
    other_out = os.path.join(WORK, json.load(open(os.path.join(WORK, "scenes.json")))[config["atlas_of"]]["build"]["out"])
    theirs = json.load(open(os.path.join(other_out, config["atlas_of"] + "_scrub.json")))
    kinds = [dict(kind) for kind in theirs["kinds"]]
    for kind in kinds:  # this site's own mix of the neighbour's kinds: {name: [share, scatter]}
        if kind["name"] in config.get("shares", {}):
            kind["share"], kind["scatter"] = config["shares"][kind["name"]]
    described = {"atlas": theirs["atlas"], **described, "kinds": kinds}
    if os.path.abspath(other_out) != os.path.abspath(out_dir):
        shutil.copy(os.path.join(other_out, theirs["atlas"]), out_dir)
    print(f"{args.scene_id} uses {config['atlas_of']}'s atlas ({theirs['atlas']})")
else:
    photos = {name: Photo(photo["path"], photo["sand"]) for name, photo in config["photos"].items()}
    kinds, sides = [], []
    for kind in config["kinds"]:
        photo = photos[kind["photo"]]
        if "twigs" in kind:
            sprite = draw_from_twigs(photo, kind)
            width, height = kind["width"], kind["height"]
        else:
            sprite, box = key_whole(photo, kind)
            if "width" in kind:
                width, height = kind["width"], kind["height"]
            else:
                width, height, away = size_from_reconstruction(photo, box, sprite)
                print(f"  {kind['name']}: {width:.2f} x {height:.2f} m, {away:.1f} m from the camera")
        side = fit(sprite, CELL_W, CELL_H)
        side[..., :3] = to_srgb(to_linear(side[..., :3]) * photo.exposure)
        sides.append(side)
        kinds.append({"name": kind["name"], "width": round(width, 2), "height": round(height, 2),
                      "share": kind.get("share", 0), "scatter": kind.get("scatter", 0)})
    assert len(sides) <= 8, "the atlas holds 8 kinds"
    atlas = np.zeros((2 * CELL_H + TOP, 4 * CELL_W, 4), np.float32)
    for k, side in enumerate(sides):
        x, y = (k % 4) * CELL_W, (k // 4) * CELL_H
        atlas[y:y + CELL_H, x:x + CELL_W] = bleed(side)
        atlas[2 * CELL_H:, k * TOP:(k + 1) * TOP] = bleed(from_above(side, config["kinds"][k].get("key") == "outline"))
    # exact: the colour under see-through pixels is kept
    Image.fromarray(atlas.astype(np.uint8), "RGBA").save(prefix + "_scrub.webp", quality=82, method=6, exact=True)
    described = {"atlas": args.scene_id + "_scrub.webp", **described, "kinds": kinds}
    a = atlas[..., 3:] / 255
    check = np.concatenate([atlas[..., :3] * a + ground * (1 - a),
                            atlas[..., :3] * (a > 0.4) + np.array([255, 0, 255], np.float32) * (a <= 0.4)])
    Image.fromarray(check.astype(np.uint8)).resize((1400, 1050), Image.LANCZOS).save(prefix + "_scrub_check.jpg", quality=88)
    print(f"{prefix}_scrub.webp: {os.path.getsize(prefix + '_scrub.webp') / 1e6:.2f} MB; look at {prefix}_scrub_check.jpg")

json.dump(described, open(prefix + "_scrub.json", "w"), indent=1)
print(f'landmarks.json: "environment": {{ "scrubUrl": "{args.scene_id}_scrub.json" }}')

"""Crop a ply_to_splat.py output to the site, for drawing with env_build.py's terrain around it.

Splats beyond --fade metres from the site (horizontally) fade out by --cut and are dropped from there on. The radii are
just past where the viewer's camera may go: farther out the photos saw the ground only edge-on, and the splats there
are needles and smears; the terrain mesh takes over (env_build.py --under is the cut). Within the crop:

- Floaters go: splats more than --above metres over ground_views.py's height map (which includes walls and rocks).
  Nothing at these sites stands higher, so they are stray splats, like the dark needles over Pirca 1's outcrop.
- Needles go: beyond --needles metres from the site, splats drawn longer than --needle-length metres and over
  --needle-ratio times longer than wide (a splat is drawn about 4 of its stored scales long, 2 standard deviations each
  way). Ground seen only edge-on trains into them, and from above they read as spikes and hairs. Flat ground splats
  (two long axes) stay. Also dark splats over 0.4 m long and 3 times longer than wide on open ground, or on
  ground_views.py's rock cells when they lie within 0.5 m of the ground or below it (Pirca 3's dark star-shaped
  spikes at the site's edge): nothing on the ground there is that shape.
- In the fade zone (beyond --fade), where the splat meets the terrain and anything thin shows as a spike against it,
  the stricter --edge-ratio rule: splats drawn over --edge-length metres and over that many times longer than wide go.

The splat's own sky dome is dropped by default (env_build.py draws a sky gradient behind everything). With
--dome-from, splats farther than that from the site (3D) and above the horizon (seen from 2 m above the site) are
kept, above --dome-min-el degrees and fading in over the next 3 (the gradient shows below). Below --band degrees only
sky-coloured ones are kept: the dome's horizon band holds the far ground seen edge-on, dark or brown needles. --dome
takes the dome from another .splat of the same scene (same ply_to_splat.py frame). Pirca 3 keeps its cloud dome.

Per-scene defaults (--fade, --cut, the dome) come from scenes.json's "build" entry for --scene-id.

Usage: crop_center.py <in.splat> <out.splat> --scene-id <id> --cache <ground_views cache> [--fade 28 --cut 38]
       [--dome-from 850 --dome-min-el 4] [--above 10] [--needles 5] [--edge-ratio 2.5]
"""
import argparse
import json
import math
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--scene-id", required=True, help="scenes.json entry (centre, heading, diameter, build settings)")
ap.add_argument("--cache", required=True, help="ground_views.py cache with height.npy")
ap.add_argument("--fade", type=float, help="metres (default: scenes.json build.fade)")
ap.add_argument("--cut", type=float, help="metres (default: scenes.json build.cut)")
ap.add_argument("--reach", help="a splat_reach.py profile (default: build.reach): fade and cut by direction, for a "
                                "capture whose own surroundings hold up farther on some sides than on others")
ap.add_argument("--dome-from", type=float, help="metres; 0 drops the dome (default: scenes.json build.dome_from, or 0)")
ap.add_argument("--dome", help="take the dome from this .splat instead")
ap.add_argument("--band", type=float, default=5.0, help="degrees above the horizon where only sky colours are kept")
ap.add_argument("--dome-min-el", type=float, help="degrees: no dome below, fading in over 3 degrees above")
ap.add_argument("--above", type=float, default=10.0, help="metres above the height map")
ap.add_argument("--needles", type=float, default=5.0, help="metres from the site beyond which needles are dropped")
ap.add_argument("--needle-length", type=float, default=0.5, help="metres, as drawn")
ap.add_argument("--needle-ratio", type=float, default=4.0)
ap.add_argument("--edge-ratio", type=float, default=2.5, help="needle ratio in the fade zone")
ap.add_argument("--edge-length", type=float, default=0.25, help="metres, as drawn")
args = ap.parse_args()

cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scenes.json")))[args.scene_id]
build = cfg.get("build", {})
for name in ("fade", "cut", "dome_from", "dome_min_el"):
    if getattr(args, name) is None:
        setattr(args, name, build.get(name, 0.0 if name == "dome_from" else None))
if (args.fade is None or args.cut is None) and not (args.reach or build.get("reach")):
    raise SystemExit(f"no --fade/--cut, and scenes.json has no build.fade/cut for {args.scene_id}")
k = 0.8 / cfg["diameter"]


def load(path):
    b = np.fromfile(path, dtype=np.uint8).reshape(-1, 32).copy()
    return b, b[:, :12].copy().view(np.float32).reshape(-1, 3) / k  # metres, viewer frame (y down)


def horizontal(pos):
    return np.hypot(pos[:, 0], pos[:, 2])


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


b, pos = load(args.src)
d = horizontal(pos)


def cells(pos):
    """Height-map cells under splats (row: north, column: east), and east-north-up offsets from the centre."""
    h = math.radians(cfg["heading"])
    Rv = np.array([[math.cos(h), 0, math.sin(h)], [0, 1, 0], [-math.sin(h), 0, math.cos(h)]]) @ \
        np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    enu = pos @ Rv
    cell, n = 0.25, 5120
    i = np.clip(((n * cell / 2 - cell / 2) + enu[:, 1]) / cell, 0, n - 1).round().astype(int)
    j = np.clip(((n * cell / 2 - cell / 2) + enu[:, 0]) / cell, 0, n - 1).round().astype(int)
    return i, j, enu


# Floaters, needles, thin splats in the fade zone, and dark needles on the ground
i, j, enu = cells(pos)
reach = args.reach or build.get("reach")
if reach:   # fade and cut toward each splat's compass bearing, linear between the profile's wedges
    prof = json.load(open(reach if os.path.isabs(reach) else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", reach)))
    wedge = (np.degrees(np.arctan2(enu[:, 0], enu[:, 1])) % 360) / prof["azimuth_step"] - 0.5
    w0 = np.floor(wedge).astype(int)
    at = lambda v: np.array(v)[w0 % len(v)] * (1 - (wedge - w0)) + np.array(v)[(w0 + 1) % len(v)] * (wedge - w0)
    fade, cut = at(prof["fade"]), at(prof["cut"])
    print(f"fade and cut by direction: fade {prof['min']:g}-{prof['max']:g} m ({reach})")
else:
    fade, cut = np.full(len(b), args.fade), np.full(len(b), args.cut)
inside = d < cut
H = np.load(os.path.join(args.cache, "height.npy"), mmap_mode="r")
up = enu[:, 2] + cfg["center"][2] - np.asarray(H[i, j])
floating = inside & (up > args.above)
print(f"{floating.sum()} splats more than {args.above:g} m above the ground dropped")
inside &= ~floating
sc = 4 * np.sort(b[:, 12:24].copy().view(np.float32).reshape(-1, 3) / k, axis=1)  # drawn size, metres, ascending
needle = inside & (d > args.needles) & (sc[:, 2] > args.needle_length) & \
    (sc[:, 2] > args.needle_ratio * np.maximum(sc[:, 1], 1e-6))
print(f"{needle.sum()} needle-shaped splats beyond {args.needles:g} m dropped")
inside &= ~needle
edge = inside & (d > fade) & (sc[:, 2] > args.edge_length) & \
    (sc[:, 2] > args.edge_ratio * np.maximum(sc[:, 1], 1e-6))
print(f"{edge.sum()} thin splats in the fade zone dropped")
inside &= ~edge
rpath = os.path.join(args.cache, "rock.npy")  # written when ground_views.py paints; without it, treat all as rock
rock = np.asarray(np.load(rpath, mmap_mode="r")[i, j]) > 0.5 if os.path.exists(rpath) else np.ones(len(b), bool)
ground = np.asarray(np.load(os.path.join(args.cache, "height_ground.npy"), mmap_mode="r")[i, j])
low = enu[:, 2] + cfg["center"][2] - ground < 0.5
dark = inside & (d > args.needles) & (~rock | low) & (b[:, 24:27].mean(1) < 90) & (sc[:, 2] > 0.4) & \
    (sc[:, 2] > 3 * np.maximum(sc[:, 1], 1e-6))
print(f"{dark.sum()} dark needles on the ground dropped")
inside &= ~dark
center = b[inside].copy()
center[:, 27] = (center[:, 27] * (1 - smooth((d[inside] - fade[inside]) / (cut[inside] - fade[inside])))).round().astype(np.uint8)
parts = [center]
if args.dome_from > 0:
    db, dpos = load(args.dome) if args.dome else (b, pos)
    el = np.degrees(np.arctan2(-dpos[:, 1] - 2.0, horizontal(dpos)))
    rgb = db[:, 24:27].astype(np.float32)
    sky_coloured = (rgb[:, 2] - rgb[:, 0] > -10) & (rgb.mean(1) > 140)
    keep = (np.linalg.norm(dpos, axis=1) > args.dome_from) & (el > 0) & ((el > args.band) | sky_coloured)
    dsc = np.sort(db[:, 12:24].copy().view(np.float32).reshape(-1, 3), axis=1)
    keep &= dsc[:, 2] <= args.needle_ratio * np.maximum(dsc[:, 1], 1e-9)  # light rays
    if args.dome_min_el is not None:
        keep &= el > args.dome_min_el
        dome = db[keep].copy()
        dome[:, 27] = (dome[:, 27] * smooth((el[keep] - args.dome_min_el) / 3)).round().astype(np.uint8)
        parts.append(dome)
    else:
        parts.append(db[keep])
np.concatenate(parts).tofile(args.dst)
print(f"{len(center)} splats within {cut.max():.0f} m (fading from {fade.min():.0f}-{fade.max():.0f} m)"
      + (f", {len(parts[1])} in the dome beyond {args.dome_from:.0f} m" if len(parts) > 1 else "") + f" -> {args.dst}")

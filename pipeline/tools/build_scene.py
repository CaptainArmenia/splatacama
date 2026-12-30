"""Build a site's scene for the app from its trained splat: the splat cropped to the site (crop_center.py), the
terrain and sky around it (env_build.py), with the settings in scenes.json's "build" entry, and the plants and stones
scattered around it (scrub_atlas.py, with the settings in scrub/<id>.json, when there is one).

Writes <build.out>/<id>_center.splat, <id>_terrain.glb, <id>_sky.jpg and <id>_scrub.webp and .json, and prints the
landmarks.json values that go with them (see README.md, "In the app"), the sun's from scenes.json's "sun".

Usage (from ~/datasets/pircas-work, in the pipeline's Python environment, see README.md):
  build_scene.py <scene id> [--out-dir dir] [--skip-crop] [--skip-terrain] [--skip-scrub]
"""
import argparse
import json
import os
import re
import subprocess
import sys

WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TOOLS = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("scene_id")
ap.add_argument("--out-dir", help="instead of scenes.json build.out")
ap.add_argument("--skip-crop", action="store_true")
ap.add_argument("--skip-terrain", action="store_true")
ap.add_argument("--skip-scrub", action="store_true")
args = ap.parse_args()

cfg = json.load(open(os.path.join(WORK, "scenes.json")))[args.scene_id]
build = cfg["build"]
out_dir = args.out_dir or os.path.join(WORK, build["out"])
os.makedirs(out_dir, exist_ok=True)
prefix = os.path.join(out_dir, args.scene_id)


def run(script, *script_args):
    print(f"== {script} {' '.join(script_args)}", flush=True)
    result = subprocess.run([sys.executable, os.path.join(TOOLS, script), *script_args], stdout=subprocess.PIPE,
                            text=True)
    print(result.stdout, end="", flush=True)
    if result.returncode:
        raise SystemExit(f"{script} failed ({result.returncode})")
    return result.stdout


if not args.skip_crop:
    run("crop_center.py", os.path.join(WORK, build["splat"]), prefix + "_center.splat", "--scene-id", args.scene_id,
        "--cache", os.path.join(WORK, build["cache"]))
background = None
if not args.skip_terrain:
    log = run("env_build.py", args.scene_id, prefix)
    background = re.search(r"background colour (#[0-9a-f]{6})", log).group(1)

scrub = os.path.exists(os.path.join(WORK, "scrub", args.scene_id + ".json"))
if scrub and not args.skip_scrub:
    run("scrub_atlas.py", args.scene_id, "--out-dir", out_dir)
elif not scrub:
    print(f"no scrub/{args.scene_id}.json: no plants around the site (see tools/scrub_atlas.py)")

meters_per_unit = cfg["diameter"] / 8
print(f"\nlandmarks.json for {args.scene_id}:")
environment = {"terrainUrl": f"{args.scene_id}_terrain.glb", "skyUrl": f"{args.scene_id}_sky.jpg"}
if scrub:
    environment["scrubUrl"] = f"{args.scene_id}_scrub.json"
values = {
    "gsplatUrl": f"{args.scene_id}_center.splat",
    "heading": cfg["heading"],
    "metersPerUnit": meters_per_unit,
    "sun": cfg.get("sun", "MISSING: run tools/sun_position.py and put it in scenes.json"),
    "view": {"radius": round(build["fade"] / meters_per_unit, 1)},
    "environment": {**environment, "background": background, "far": 20000},
}
print(json.dumps(values, indent=2))
atlas = json.load(open(prefix + "_scrub.json"))["atlas"] if os.path.exists(prefix + "_scrub.json") else None
for path in [prefix + suffix for suffix in ("_center.splat", "_terrain.glb", "_sky.jpg", "_scrub.json")] + \
        ([os.path.join(out_dir, atlas)] if atlas else []):
    if os.path.exists(path):
        print(f"{path}: {os.path.getsize(path) / 1e6:.1f} MB")
print(f"\nUpload them with: uv run tools/upload_r2.py --site {args.scene_id} (--dry-run first)")

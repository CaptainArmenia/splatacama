"""The offline version of the app: gathers a copy of every file the app loads from the bucket (each name in the app's
src/data/landmarks.json, places.json and sounds.json, the map's in src/map/region.ts, and what all moving seas share in src/effects/seaParts.ts) from this machine's disks into <app dir>/public/local-assets/, with no downloads. Build the
app with NEXT_PUBLIC_LOCAL_ASSETS=1 and it loads them from there (README, "Offline version").

A name can exist on disk in several versions: the copy whose size equals the bucket's is taken
(checks/local_assets_sizes.json, the bucket's sizes when last checked; --check-bucket asks again, headers only),
else the only copy, else the newest, which is reported. Copies are APFS clones (no extra disk space).

Usage: app_local_assets.py <app dir> [--check-bucket]
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app = os.path.expanduser(sys.argv[1])
SIZES = os.path.join(HERE, "checks", "local_assets_sizes.json")
ROOTS = [HERE, os.path.expanduser("~/repos/splatacama/public"), os.path.join(app, "public", "local-splats"),
         os.path.expanduser("~/repos/splatacama-pano360/public")]
SKIP = {"node_modules", ".git", "rust", "OpenSplat", "opensplat-deps", "images", "cesium", "local-assets"}

names = set()
def walk(v):
    if isinstance(v, dict):
        # a bubble's sea names its five maps by their common beginning (SceneSea.maps)
        if isinstance(v.get("maps"), str): names.update(v["maps"] + e for e in ("_shore.png", "_coast.png", "_sea_colour.png", "_sea_photo.png", "_fade.png"))
        for x in v.values(): walk(x)
    elif isinstance(v, list):
        for x in v: walk(x)
    elif isinstance(v, str) and re.fullmatch(r"[\w./-]+\.(splat|ply|spz|jpg|jpeg|png|webp|glb|json|ktx2|mp3|ogg|bin)", v):
        names.add(v)
walk(json.load(open(os.path.join(app, "src", "data", "landmarks.json"))))
# The sounds (tools/sound_files.py), in versions of the app that have them
sounds = os.path.join(app, "src", "data", "sounds.json")
if os.path.exists(sounds): walk(json.load(open(sounds)))
# The places' photos, at their two sizes (photoUrl in the app's src/utils/assetUrl.ts), and the map's own files
for place in json.load(open(os.path.join(app, "src", "data", "places.json"))):
    for photo in place["photos"]: names.update(f"{photo['file']}{size}_v1.webp" for size in ("", "_thumb"))
region = open(os.path.join(app, "src", "map", "region.ts")).read()
names.update(re.findall(r"'(region_\w+\.\w+)'", region))
detail = re.search(r"'(region_detail_v\d+)'", region)   # (the close-by tiles, named by their common beginning)
if detail: names.update(f"{detail.group(1)}_{t}.webp" for t in json.load(open(os.path.join(HERE, "region", detail.group(1) + ".json")))["tiles"])

# What every moving sea shares, in versions of the app that have one (tools/moving_sea)
for part in ("seaParts.ts", "movingSea.ts"):   # (in the first one since 31 Dec 2026)
    sea = os.path.join(app, "src", "effects", part)
    if os.path.exists(sea): names.update(re.findall(r"'(sea_\w+_v\d+\.\w+)'", open(sea).read()))

sizes = json.load(open(SIZES)) if os.path.exists(SIZES) else {}
if "--check-bucket" in sys.argv:
    env = open(os.path.join(app, ".env.local")).read()
    domain = re.search(r'^NEXT_PUBLIC_R2_PUBLIC_DOMAIN="?([^"\n]+)', env, re.M).group(1)
    for n in sorted(names):
        head = subprocess.run(["curl", "-s", "-I", "--max-time", "15", f"https://{domain}/{n}"], capture_output=True, text=True).stdout
        m = re.search(r"content-length: (\d+)", head, re.I)
        if " 200" in head.split("\n")[0] and m: sizes[n] = int(m.group(1))
    json.dump(dict(sorted(sizes.items())), open(SIZES, "w"), indent=0)

def search(wanted):
    got = {n: [] for n in wanted}
    for root in ROOTS:
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if x not in SKIP and not x.startswith(".venv")]
            for f in files:
                if f in got:
                    p = os.path.join(d, f)
                    if not os.path.islink(p): got[f].append((os.path.getsize(p), os.path.getmtime(p), p))
    return got

found = search(names)
# A plants description (<id>_scrub.json) names its picture atlas, which the app loads from beside it
atlases = set()
for n in names:
    if n.endswith(".json") and "scrub" in n:
        for _, _, p in found[n]:
            atlas = json.load(open(p)).get("atlas")
            if atlas: atlases.add(atlas)
atlases -= names
names |= atlases
found.update(search(atlases))

out = os.path.join(app, "public", "local-assets")
os.makedirs(out, exist_ok=True)
total = 0
for n in sorted(names):
    copies = found[n]
    if not copies:
        print(f"MISSING on this machine: {n}"); continue
    match = [c for c in copies if c[0] == sizes.get(n)]
    if match: pick = match[0]
    else:
        pick = max(copies, key=lambda c: c[1])
        why = "not in the bucket" if n not in sizes else f"no copy of the bucket's size ({sizes[n]})"
        print(f"{n}: {why}; took the newest of {len(copies)} ({pick[0]} bytes, {pick[2]})")
    dest = os.path.join(out, n)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if not (os.path.exists(dest) and os.path.getsize(dest) == pick[0]):
        if os.path.lexists(dest): os.remove(dest)
        if subprocess.run(["cp", "-c", pick[2], dest]).returncode: subprocess.run(["cp", pick[2], dest], check=True)
    total += pick[0]
print(f"{len(names)} files named, {sum(1 for n in names if found[n])} in {out} ({total / 1e6:.0f} MB)")

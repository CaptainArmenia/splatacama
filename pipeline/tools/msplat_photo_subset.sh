#!/bin/bash
# Trains msplat (default settings) on a subset of a site's photos and builds the app's cut from it, to test whether
# leaving photos out gives a cleaner scene (Pirka 5, 2026-11-20: weakly connected close-ups cost more than they give).
# uv runs offline (from its cache): in the field there is often no internet, and a lookup then fails the run.
# Usage: [ITERS=30000] msplat_photo_subset.sh <scene id> <scene dir> <name> <keep list: a text file, one photo name per line>
# Output: sites_msplat/<scene id>_<name>/  (dataset/ with the kept photos and the seed points they still see,
#         <scene id>.ply, <scene id>_msplat_base.splat, <scene id>_center_msplat.splat, <scene id>_cameras.json)
W="$HOME/datasets/pircas-work"; cd "$W"
ID=$1; SRC=$2; NAME=$3; KEEP=$4; O=sites_msplat/${ID}_$NAME
uvp() { uv run -q --no-project --python 3.12 --with pycolmap==4.2.0 --with numpy --with scipy --with rasterio --with pillow --with numba --with plyfile python "$@"; }
mkdir -p $O/dataset/txt $O/dataset/txt2 $O/dataset/sparse/0 $O/dataset/images
colmap model_converter --input_path $SRC/dataset/sparse/0 --output_path $O/dataset/txt --output_type TXT > /dev/null 2>&1 || { echo "$NAME: no model in $SRC/dataset"; exit 1; }
python3 - "$O/dataset" "$SRC" "$KEEP" <<'PY' || exit 1
import os, sys
d, src, keep_file = sys.argv[1:4]
keep = {l.strip() for l in open(keep_file) if l.strip()}
lines = [l for l in open(f"{d}/txt/images.txt") if not l.startswith("#")]
out, dropped, kept = [], set(), []
for i in range(0, len(lines), 2):
    h = lines[i].split()
    if h[9] not in keep: dropped.add(h[0]); continue
    out += [lines[i], lines[i + 1]]; kept.append(h[9])
missing = keep - set(kept)
if missing: sys.exit(f"not in the model: {sorted(missing)}")
open(f"{d}/txt2/images.txt", "w").writelines(out)
open(f"{d}/txt2/cameras.txt", "w").write(open(f"{d}/txt/cameras.txt").read())
n = 0
with open(f"{d}/txt2/points3D.txt", "w") as o:
    for l in open(f"{d}/txt/points3D.txt"):
        if l.startswith("#"): continue
        t = l.split(); tr = t[8:]; left = [x for a, b in zip(tr[::2], tr[1::2]) if a not in dropped for x in (a, b)]
        if len(left) >= 4: o.write(" ".join(t[:8] + left) + "\n"); n += 1
for f in os.listdir(f"{d}/images"): os.remove(f"{d}/images/{f}")
for name in kept: os.symlink(os.path.realpath(f"{src}/dataset/images/{name}"), f"{d}/images/{name}")
print(f"{len(kept)} photos, {len(dropped)} left out, {n} seed points")
PY
colmap model_converter --input_path $O/dataset/txt2 --output_path $O/dataset/sparse/0 --output_type BIN > /dev/null 2>&1
rm -rf $O/dataset/txt $O/dataset/txt2   # text copies of the model: 100 MB a site, and the disk is nearly full
/usr/bin/time -l uv run -q --offline --python 3.12 --no-project --with "msplat[cli]" msplat-train --input $O/dataset --output $O/$ID.ply --num-iters ${ITERS:-30000} --num-downscales 0 --keep-crs > $O/train.log 2> $O/time.log
[ -f $O/$ID.ply ] || { echo "$NAME: training FAILED"; tail -c 300 $O/time.log; exit 1; }
echo "$NAME: trained in $(awk '/ real / {printf "%.0f", $1 / 60}' $O/time.log) min, peak memory $(awk '/maximum resident set size/ {printf "%.1f", $1 / 1e9}' $O/time.log) GB"
# A site that scenes.json doesn't describe yet is only trained (the model stays in its own frame, for scoring)
python3 -c "import json, sys; sys.exit(0 if '$ID' in json.load(open('scenes.json')) else 1)" || { echo "$NAME: $ID is not in scenes.json, no app scene cut"; exit 0; }
set -- $(python3 -c "import json; c = json.load(open('scenes.json'))['$ID']; print(*c['center'], c['diameter'], c['heading'], c['build']['cache'])")
uvp tools/ply_to_splat.py $O/$ID.ply $O/${ID}_msplat_base.splat --center $1 $2 $3 --diameter $4 --crop-radius 1100 --crop-height 1100 --heading $5 --max-splats 20000000 > $O/build.log 2>&1
uvp tools/crop_center.py $O/${ID}_msplat_base.splat $O/${ID}_center_msplat.splat --scene-id $ID --cache $6 >> $O/build.log 2>&1
rm -f $O/${ID}_msplat_base.splat   # the uncut conversion: remade from the .ply in a minute when a new cut is wanted
tail -5 $O/build.log

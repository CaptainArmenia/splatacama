#!/bin/bash
# A first look at a new capture of a site that already has a scene: trains msplat (default settings) on the new
# model's photos with every 8th held out, puts the result in the app's local switch drawn alone (no terrain: the
# model is not registered to the live scene, only centred on it through GPS, tools/new_capture_frame.py), and scores
# it on the held-out photos through the app's renderer (whole photo and site only).
# Usage: [FRAME=<frame.json>] [HELD=<list of held-out photo names>] new_capture_trial.sh <scene id> <new scene dir>
#        <photo dir> <name> "<switch label>"
#   FRAME: use this frame instead of making one (a model already in another new model's frame, e.g. sfm_pick.py --old)
#   HELD: hold out these photos (those the model placed) instead of every 8th, to score two models on the same ones
#   KEEP: train only on the photos in this list (tools/pose_check.py's keep_checked.txt); the held-out ones come from it
#   NEWSITE=1: the site has no scene yet: the frame comes from tools/new_site_frame.py, and the first model of the
#     site also becomes its own scene in the app's public/local-assets/ (<scene id>_center.splat, _cameras.json)
# Output: sites_msplat/<scene id>-new_<name>/ (model, frame.json, held.txt, keep.txt, scores.txt) and, in the app's
#   public/local-splats/, <scene id>_new_capture_<name>.splat and _cameras.json plus the versions.json entry. A
#   production server only serves files that existed when it started: make empty ones first, or restart it.
W="$HOME/datasets/pircas-work"; cd "$W"
ID=$1; SRC=$2; PH=$3; NAME=$4; LABEL=$5
APP="${APP:-$HOME/repos/splatacama-aliked}"; O=sites_msplat/${ID}-new_$NAME; FILE=${ID}_new_capture_$NAME
mkdir -p $O
log() { echo "[$(date +%H:%M:%S)] $ID $NAME: $*"; }
uvp() { uv run -q --offline --no-project --python 3.12 --with pycolmap==4.2.0 --with numpy --with scipy --with rasterio --with pillow --with numba --with plyfile python "$@"; }
uvr() { uv run -q --offline --no-project --python 3.12 --with pycolmap==4.2.0 --with numpy --with pillow --with playwright==1.63.0 python "$@"; }
uvs() { uv run -q --offline --no-project --python 3.12 --with numpy --with pillow --with torch --with lpips --with scikit-image python -W ignore "$@"; }
if [ -n "${FRAME:-}" ]; then cp "$FRAME" $O/frame.json
elif [ -n "${NEWSITE:-}" ]; then
  uvp tools/new_site_frame.py $SRC "${KEEP:--}" $O/frame.json || { log "no frame"; exit 1; }
else
  if [ ! -s $SRC/analysis.json ]; then   # analyze_scene.py prints its result
    uvp tools/analyze_scene.py $SRC "$PH" > $SRC/analysis.json 2> $SRC/analysis.err || { log "site analysis FAILED"; tail -3 $SRC/analysis.err; rm -f $SRC/analysis.json; exit 1; }
  fi
  uvp tools/new_capture_frame.py $ID $SRC $O/frame.json || { log "no frame"; exit 1; }
fi
uvp - $SRC/dataset/sparse/0 $O "${HELD:-}" "${KEEP:-}" <<'PY' || exit 1
import sys, pycolmap
model, o, held_file, keep_file = sys.argv[1:5]
names = sorted(im.name for im in pycolmap.Reconstruction(model).images.values() if im.has_pose)
if keep_file:
    keep = {l.strip() for l in open(keep_file)}
    print(f"{len(names) - len(keep & set(names))} placed photos left out by the pose check")
    names = [n for n in names if n in keep]
held = [n for n in (l.strip() for l in open(held_file)) if n in names] if held_file else names[4::8]
open(f"{o}/held.txt", "w").write("\n".join(held) + "\n")
open(f"{o}/keep.txt", "w").write("\n".join(n for n in names if n not in set(held)) + "\n")
print(f"{len(names)} photos placed, {len(held)} held out")
PY
log "training on $(grep -c . $O/keep.txt) photos"
tools/msplat_photo_subset.sh ${ID}-new $SRC $NAME $O/keep.txt
[ -f $O/${ID}-new.ply ] || { log "no model"; exit 1; }
set -- $(python3 -c "import json; f = json.load(open('$O/frame.json')); print(*f['center'], f['diameter'], f['heading'], f.get('radius', 20))")
uvp tools/ply_to_splat.py $O/${ID}-new.ply $O/${ID}-new_alone.splat --center $1 $2 $3 --diameter $4 --crop-radius 60 --crop-height 40 --heading $5 --max-splats 20000000 > $O/build.log 2>&1 || { log "conversion FAILED"; tail -3 $O/build.log; exit 1; }
uvp tools/site_cameras.py ${ID}-new $O/dataset/sparse/0 $O/${ID}-new_cameras.json $O/frame.json >> $O/build.log 2>&1
L=$APP/public/local-splats
cp -c $O/${ID}-new_alone.splat $L/$FILE.splat.tmp && mv $L/$FILE.splat.tmp $L/$FILE.splat && cp $O/${ID}-new_cameras.json $L/${FILE}_cameras.json
A=$APP/public/local-assets
if [ -n "${NEWSITE:-}" ] && [ ! -s $A/${ID}_center.splat ]; then
  cp -c $O/${ID}-new_alone.splat $A/${ID}_center.splat.tmp && mv $A/${ID}_center.splat.tmp $A/${ID}_center.splat && cp $O/${ID}-new_cameras.json $A/${ID}_cameras.json
  log "the site's own scene in the app: local-assets/${ID}_center.splat"; OWN=1
fi
[ -n "${OWN:-}" ] || python3 - "$L/versions.json" "$ID" "$FILE" "$LABEL" <<'PY'
import json, sys
p, sid, f, label = sys.argv[1:5]
v = json.load(open(p))
v[sid] = [e for e in v.get(sid, []) if e["file"] != f + ".splat"] + [{"label": label, "file": f + ".splat", "alone": True, "poses": f + "_cameras.json"}]
json.dump(v, open(p, "w"), indent=1, ensure_ascii=False)
PY
log "in the viewer: /scene/$ID, $([ -n "${OWN:-}" ] && echo "the site's own scene" || echo "\"$LABEL\"") ($(($(stat -f %z $L/$FILE.splat) / 32)) splats)"
# scores on the held-out photos
T=$O/score; D=$SRC/dataset; HP=$(tr '\n' ' ' < $O/held.txt)
lsof -nP -iTCP:8765 -sTCP:LISTEN > /dev/null || (cd viewer-test && nohup python3 -m http.server 8765 > /dev/null 2>&1 &)
mkdir -p viewer-test/diag $T; ln -sfn "$W/$O/${ID}-new.ply" viewer-test/diag/${ID}-new_$NAME.ply
uvr tools/site_masks.py $D $T/masks --center $1 $2 $3 --radius $6 --photos $HP > /dev/null \
  && uvr tools/eval_views.py $D diag/${ID}-new_$NAME.ply $T/renders --photos $HP --blur plain --settle 4 --render-only > /dev/null \
  && uvs tools/eval_views.py $D - $T/renders --photos $HP --renders $T/renders --masks $T/masks > $O/scores.txt 2>&1 \
  || { log "scoring FAILED"; tail -3 $O/scores.txt 2>/dev/null; exit 0; }
log "scores on $(grep -c . $O/held.txt) held-out photos (site only: within $6 m): $(tail -2 $O/scores.txt | tr '\n' ' ' | cut -c1-400)"

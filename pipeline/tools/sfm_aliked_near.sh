#!/bin/bash
# Structure from motion with ALIKED features and LightGlue matching for a dense capture (150+ photos), where matching
# every pair would take most of a day (3.2 s a pair on 4 threads, measured on the second batch: 106 photos, 5,565
# pairs, 304 min). Each photo is matched with its $NEIGHBORS nearest by GPS position (default 30, height counted) and
# with the $OVERLAP photos taken after it (default 10), then mapped three ways as sfm_aliked.sh does. Finish the
# folder with tools/sfm_pick.py as for sfm_aliked.sh.
# Usage: [PHOTOS=<dir>] [NEIGHBORS=30] [OVERLAP=10] [THREADS=6] sfm_aliked_near.sh "<scene folder name>"
#        photos in $PHOTOS/<scene> (default ~/datasets/pircas-work/photos3); output in ~/datasets/pircas-work/<scene>_ak
set -uo pipefail
SCENE="$1"
IMG="${PHOTOS:-$HOME/datasets/pircas-work/photos3}/$SCENE"
OUT="$HOME/datasets/pircas-work/${SCENE// /_}_ak"
mkdir -p "$OUT" && cd "$OUT"
log() { echo "[$(date +%H:%M:%S)] $SCENE: $*"; }
pairs() { sqlite3 db.db "select count(*) from two_view_geometries where rows > 0" 2>/dev/null; }
if [ ! -f features.done ]; then
  log "features ($(ls "$IMG" | wc -l | tr -d ' ') photos)"
  colmap feature_extractor --database_path db.db --image_path "$IMG" --ImageReader.single_camera 1 \
    --ImageReader.camera_model OPENCV --FeatureExtraction.type ALIKED_N16ROT --FeatureExtraction.use_gpu 0 \
    --FeatureExtraction.max_image_size 2400 --AlikedExtraction.max_num_features 8192 > features.log 2>&1 \
    && touch features.done || { log "features FAILED"; tail -5 features.log; exit 1; }
fi
if [ ! -f matches.done ]; then
  log "matching with GPS neighbours"
  colmap spatial_matcher --database_path db.db --FeatureMatching.type ALIKED_LIGHTGLUE --FeatureMatching.use_gpu 0 \
    --FeatureMatching.num_threads "${THREADS:-6}" --SpatialMatching.max_num_neighbors "${NEIGHBORS:-30}" \
    --SpatialMatching.ignore_z 0 --SpatialMatching.max_distance 150 > matches_spatial.log 2>&1 \
    || { log "spatial matching FAILED"; tail -5 matches_spatial.log; exit 1; }
  log "matching with the next photos in the flight ($(pairs) pairs so far)"
  colmap sequential_matcher --database_path db.db --FeatureMatching.type ALIKED_LIGHTGLUE --FeatureMatching.use_gpu 0 \
    --FeatureMatching.num_threads "${THREADS:-6}" --SequentialMatching.overlap "${OVERLAP:-10}" \
    --SequentialMatching.loop_detection 0 > matches_seq.log 2>&1 \
    && touch matches.done || { log "sequential matching FAILED"; tail -5 matches_seq.log; exit 1; }
  log "matched: $(pairs) pairs with matches"
fi
mkdir -p sparse_global sparse_prior sparse_inc
[ -d sparse_global/0 ] || colmap global_mapper --database_path db.db --image_path "$IMG" --output_path sparse_global > global.log 2>&1
[ -d sparse_prior/0 ] || colmap pose_prior_mapper --database_path db.db --image_path "$IMG" --output_path sparse_prior > prior.log 2>&1
[ -d sparse_inc/0 ] || colmap mapper --database_path db.db --image_path "$IMG" --output_path sparse_inc > inc.log 2>&1
for m in sparse_global sparse_prior sparse_inc; do for d in "$m"/*/; do
  log "$d $(colmap model_analyzer --path "$d" 2>&1 | grep -E 'Registered images|Points:|reprojection' | sed 's/.*\] //' | tr '\n' ' ')"
done; done
log "done"

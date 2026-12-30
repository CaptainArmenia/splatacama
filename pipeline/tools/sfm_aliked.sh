#!/bin/bash
# Structure from motion with learned features, for captures where SIFT registers too few photos or too few points
# (the second batch's Pirka 1-3): ALIKED features + LightGlue matching (COLMAP 4.2 downloads the ONNX models on first
# use), then three mappers to compare: global, GPS-prior (pose_prior_mapper) and incremental.
# Usage: sfm_aliked.sh "<scene folder name>"; photos in $PHOTOS/<scene> (default ~/datasets/pircas2); output in
# ~/datasets/pircas-work/<scene with _>_ak. Then pick the mapper whose model registers the most photos and aligns to
# the GPS within a metre (colmap model_aligner ... --alignment_type enu, as sfm.sh), move the scene's SIFT folder
# aside, rename the _ak folder to the scene's, its chosen model to sparse/ and its aligned model to sparse_enu/, and
# undistort as sfm.sh does. Matching runs on 4 threads: with all of them LightGlue took 15 GB.
set -uo pipefail
SCENE="$1"
IMG="${PHOTOS:-$HOME/datasets/pircas2}/$SCENE"
OUT="$HOME/datasets/pircas-work/${SCENE// /_}_ak"
mkdir -p "$OUT" && cd "$OUT"
log() { echo "[$(date +%H:%M:%S)] $SCENE: $*"; }
if [ ! -f features.done ]; then
  log features
  colmap feature_extractor --database_path db.db --image_path "$IMG" --ImageReader.single_camera 1 \
    --ImageReader.camera_model OPENCV --FeatureExtraction.type ALIKED_N16ROT --FeatureExtraction.use_gpu 0 \
    --FeatureExtraction.max_image_size 2400 --AlikedExtraction.max_num_features 8192 > features.log 2>&1 \
    && touch features.done || { log "features FAILED"; tail -5 features.log; exit 1; }
fi
if [ ! -f matches.done ]; then
  log matching
  colmap exhaustive_matcher --database_path db.db --FeatureMatching.type ALIKED_LIGHTGLUE --FeatureMatching.use_gpu 0 \
    --FeatureMatching.num_threads 4 > matches.log 2>&1 && touch matches.done || { log "matching FAILED"; tail -5 matches.log; exit 1; }
fi
mkdir -p sparse_global sparse_prior sparse_inc
[ -d sparse_global/0 ] || colmap global_mapper --database_path db.db --image_path "$IMG" --output_path sparse_global > global.log 2>&1
[ -d sparse_prior/0 ] || colmap pose_prior_mapper --database_path db.db --image_path "$IMG" --output_path sparse_prior > prior.log 2>&1
[ -d sparse_inc/0 ] || colmap mapper --database_path db.db --image_path "$IMG" --output_path sparse_inc > inc.log 2>&1
for m in sparse_global sparse_prior sparse_inc; do for d in "$m"/*/; do
  log "$d $(colmap model_analyzer --path "$d" 2>&1 | grep -E 'Registered images|Points:' | sed 's/.*\] //' | tr '\n' ' ')"
done; done

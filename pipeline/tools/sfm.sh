#!/bin/bash
# Structure from motion for one pirca capture: SIFT features, exhaustive matching, global mapping,
# GPS alignment to a metric East-North-Up frame, then undistortion into a Brush-ready dataset.
# Usage: sfm.sh "<scene folder name>"; the photos are in $PHOTOS/<scene> (default ~/datasets/pircas1, the first
# batch; the second batch is in ~/datasets/pircas2). The output goes to ~/datasets/pircas-work/<scene with _>.
# A step that ended leaves <step>.done there and isn't done again. THREADS=8: the features' (0.9 GB each).
set -euo pipefail

SCENE="$1"
IMG="${PHOTOS:-$HOME/datasets/pircas1}/$SCENE"
OUT="$HOME/datasets/pircas-work/${SCENE// /_}"
mkdir -p "$OUT/sparse" "$OUT/sparse_enu"
cd "$OUT"
log() { echo "[$(date +%H:%M:%S)] $SCENE: $*"; }

if [ ! -f features.done ]; then
  log "feature extraction"
  colmap feature_extractor --database_path db.db --image_path "$IMG" \
    --ImageReader.single_camera 1 --ImageReader.camera_model OPENCV \
    --FeatureExtraction.use_gpu 0 --FeatureExtraction.max_image_size 2400 --FeatureExtraction.num_threads "${THREADS:-8}" \
    --SiftExtraction.max_num_features 8192 > features.log 2>&1
  touch features.done
fi

if [ ! -f matches.done ]; then
  log "exhaustive matching"
  colmap exhaustive_matcher --database_path db.db --FeatureMatching.use_gpu 0 > matches.log 2>&1
  touch matches.done
fi

if [ ! -f mapper.done ]; then
  log "global mapping"
  colmap global_mapper --database_path db.db --image_path "$IMG" --output_path sparse > mapper.log 2>&1
  touch mapper.done
fi

if [ ! -f align.done ]; then
  log "GPS alignment"
  colmap model_aligner --input_path sparse/0 --output_path sparse_enu --database_path db.db \
    --ref_is_gps 1 --alignment_type enu --alignment_max_error 5 > align.log 2>&1
  touch align.done
fi

if [ ! -f undistort.done ]; then
  log "undistorting to 1920 px"
  rm -rf dataset
  colmap image_undistorter --image_path "$IMG" --input_path sparse_enu --output_path dataset \
    --output_type COLMAP --max_image_size 1920 > undistort.log 2>&1
  # Brush expects sparse/0/.
  mkdir -p dataset/sparse/0 && mv dataset/sparse/*.bin dataset/sparse/0/ 2>/dev/null || true
  touch undistort.done
fi

colmap model_analyzer --path dataset/sparse/0 2>&1 | grep -E "Cameras|Images|Registered|Points|Observations|reprojection" || true
log "done"

#!/bin/bash
# make_sea.sh <place's work folder> <out.bin> [--app <the app's folder>]   all steps that make a site's moving sea, in order, about a minute. From the pipeline folder:
#   tools/moving_sea/make_sea.sh moving_sea/pozo-agua-dulce moving_sea/pozo-agua-dulce/pozo-agua-dulce_sea_v1.bin
# FROM=<step> starts later (flat_photos field along travel breaks values coarse). field starts field.npz anew: along and travel must follow it
set -e
here="$(cd "$(dirname "$0")" && pwd)"; place="$1"; out="$2"; shift 2; on=""
for step in flat_photos field along travel breaks values coarse; do
  [ "$step" = "${FROM:-flat_photos}" ] && on=1
  [ -n "$on" ] || continue
  echo "== $step"; if [ "$step" = coarse ]; then "$here/../uvp.sh" "$here/$step.py" "$place" "$@"; else "$here/../uvp.sh" "$here/$step.py" "$place"; fi
done
echo "== pack_sea"; "$here/../uvp.sh" "$here/pack_sea.py" "$place" "$out"

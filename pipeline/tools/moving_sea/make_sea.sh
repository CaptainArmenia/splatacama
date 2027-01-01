#!/bin/bash
# make_sea.sh <place's work folder> <site>_sea_v<n>.bin [--app <the app's folder>]   all steps that make a site's moving sea, in order, about a minute. From the pipeline folder:
#   tools/moving_sea/make_sea.sh moving_sea/pozo-agua-dulce moving_sea/pozo-agua-dulce/pozo-agua-dulce_sea_v1.bin
# A place whose place.json has a "beach" is a cove that ends on a steep beach: it has steps of its own, and a second file, <site>_beach_v<n>.webp beside the first (7 GB).
# One with "rocks" is a shore of boulders: steps of its own too, and <site>_rocks_v<n>.webp beside the first.
# One with "from_afar" in that lies on a hill, far from the water: two steps, and no second file (it has another site's: far_sea.py).
# FROM=<step> starts later. Flat beach: flat_photos field along travel breaks values coarse. Steep one: beach_pictures cove cove_values coarse. Boulders: rocks rocks_pictures rocks_values coarse. field, cove and rocks start field.npz anew: what comes after them must follow
set -e
here="$(cd "$(dirname "$0")" && pwd)"; place="$1"; out="$2"; shift 2; on=""; steps="flat_photos field along travel breaks values coarse"
grep -q '"beach"' "$place/place.json" && steps="beach_pictures cove cove_values coarse"
grep -q '"rocks"' "$place/place.json" && steps="rocks rocks_pictures rocks_values coarse"
grep -q '"from_afar"' "$place/place.json" && steps="far_sea coarse"
case " $steps " in *" ${FROM:-${steps%% *}} "*) ;; *) echo "FROM is one of: $steps"; exit 1;; esac
for step in $steps; do
  [ "$step" = "${FROM:-${steps%% *}}" ] && on=1
  [ -n "$on" ] || continue
  echo "== $step"
  case $step in
    coarse) "$here/../uvp.sh" "$here/$step.py" "$place" "$@";;
    beach_pictures|rocks_pictures) pictures="${out/_sea_/_${step%_pictures}_}"; pictures="${pictures%.bin}.webp"; [ "$pictures" != "${out%.bin}.webp" ] || { echo "name the file <site>_sea_v<n>.bin"; exit 1; }; "$here/../uvp.sh" "$here/$step.py" "$place" "$pictures";;
    *) "$here/../uvp.sh" "$here/$step.py" "$place";;
  esac
done
echo "== pack_sea"; "$here/../uvp.sh" "$here/pack_sea.py" "$place" "$out"

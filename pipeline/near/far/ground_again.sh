#!/bin/bash
# ground_again.sh <scene> <site> <land version, e.g. g1> <work folder>   the painted ground and the sky once more from the measured depths on (surround_all.sh's steps heights to horizon, then --land alone), in a copy of env2/<scene>, so that
# the one in use stays for comparison: after tools/sky_land.py and then tools/sea_land.py --open have put the masks right (tools/trench.py says how much there was to win). Run it as one job: FIRST=1 bash near/far/wait.sh 22 bash near/far/ground_again.sh ...   Writes env2/app/<site>_land_<version>_*; the app's landmarks.json stays as it is. TO=colours stops before the two steps that want much memory (up to there about 5 GB: near/far/light.sh), FROM=finish goes on there
set -e -o pipefail; cd ~/datasets/pircas-work; S=$1; SITE=$2; N=${SITE}_land_$3; D=$4; T=tools/dap/.venv/bin/python; U="uv run -q --offline --no-project --python 3.12 --with numpy --with scipy --with pillow --with numba"; J=${APP:-$HOME/repos/splatacama-cliff}/src/data/landmarks.json; C=checks/env2/$D; mkdir -p "$C"; t() { echo "$(date +%H:%M:%S) $*"; }
[ -d "$D" ] || { cp -cR "env2/$S" "$D"; rm -rf "$D/before_horizon"; }
place() { python3 -c "
import json; d=json.load(open('$J')); d=d if isinstance(d,list) else d['landmarks']; s=next(x for x in d if x['id']=='$SITE'); c=json.load(open('scenes.json'))['$S']; sun=s.get('sun') or c.get('sun') or {}
print({'bare':max(22,round((s.get('view') or {}).get('radius',14)*s['metersPerUnit']+2,1)),'sun':f\"{sun.get('bearing',0)},{sun.get('elevation',50)}\",'sky':' '.join(['--also',','.join(c['sky_from'])]) if c.get('sky_from') else ''}['$1'])"; }
SKY=$(place sky); if [ "${FROM:-heights}" = heights ]; then
t heights; $T tools/surround_heights.py "$S" "$D" | tail -4; $U python tools/surround_tone.py "$S" "$D" | tail -1
t surface; $U python tools/surround_model.py "$S" "$D"; $T tools/surround_surface.py "$D"; $U --with opencv-python-headless python tools/surround_stacks.py "$D" | tail -1; $U python tools/surround_flat.py "$S" "$D"; $U python tools/surround_ridge.py "$S" "$D"; $T tools/surround_layout.py "$D"
t colours; $T tools/surround_paint.py "$D" | tail -1; $U --with rasterio --with opencv-python-headless python tools/surround_sat.py "$S" "$D" --check "$C" | tail -1
[ "$TO" = colours ] && exit; fi; if [ "${FROM:-heights}" = heights ] || [ "$FROM" = finish ]; then
t finish; $T tools/surround_finish.py "$D" | grep -v "1/" || true; $T tools/surround_sky.py "$D" --check "$C" $SKY | tail -1
t "from above"; $U python tools/surround_top.py "$S" "$D"; $T tools/surround_ortho.py "$D" | tail -1; $T tools/surround_above.py "$D" | tail -1; fi
[ -f "$D/grain.json" ] && { t grain; $T tools/surround_grain.py "$S" "$D" | tail -1; }
t "the horizon"; mkdir -p "$D/before_horizon"; for f in paint above sky; do [ -f "$D/before_horizon/$f.npz" ] || cp -c -p "$D/$f.npz" "$D/before_horizon/"; done; $T tools/surround_mesh.py "$D" | tail -1; $T tools/surround_sky.py "$D" --check "$C" $SKY | tail -1; $T tools/surround_horizon.py "$D" --sun "$(place sun)" --check "$C/far.jpg" 2>/dev/null | tail -2
t "the app's files"; $U python tools/surround_export.py "$S" "$D" "$N" env2/app --land --bare "$(place bare)" | tail -3 | cut -c1-300; ls -la env2/app/${N}_* | awk '{print $5,$9}'; t done

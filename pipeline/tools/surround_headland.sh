#!/bin/zsh
# surround_headland.sh <scene> <site> <version now> <new version>   a site with a "headland" (scenes.json) from the surface on: the headland, colours, horizon, land and sky files.
# The splats: surround_air.py (floaters) and surround_headland.py --into, afterwards. MARK=1: the headland alone, with a picture from above.
setopt pipefail; set -e; cd ${0:A:h}/..; SC=$1; SI=$2; WAS=$3; NEW=$4; D=env2/$SC; T=tools/dap/.venv/bin/python; C=checks/env2/$SI; APP=${APP:-$HOME/repos/splatacama-surroundings}
U=(uv run -q --no-project --python 3.12 --with numpy --with scipy --with pillow --with numba --with opencv-python-headless); typeset -A also; also=(pirca2-07-b env2/pirca2-08-b); say() { print -r -- "$(date +%H:%M:%S) $*" }
[[ -f $D/surface_before_headland.npz ]] || cp $D/surface.npz $D/surface_before_headland.npz
say headland; cp $D/surface_before_headland.npz $D/surface.npz; $U python tools/surround_headland.py $SC $D --look $C/headland.png 2>&1 | grep -v WARN; [[ -z $MARK ]] || exit 0
say colours; $T tools/surround_layout.py $D | tail -1; $T tools/surround_paint.py $D | tail -1; $U --with rasterio python tools/surround_sat.py $SC $D --check $C | tail -1
say finish; $T tools/surround_finish.py $D | grep -v "1/" | tail -2; [[ ! -f $D/made/made.npz ]] || $U python tools/surround_made.py land $SC $D; $T tools/surround_sky.py $D --check $C ${also[$SC]:+--also} ${also[$SC]:+${also[$SC]}} | tail -1
say "from above"; $U python tools/surround_top.py $SC $D; $T tools/surround_ortho.py $D | tail -1; $T tools/surround_above.py $D | tail -1; [[ ! -f $D/grain.json ]] || $T tools/surround_grain.py $SC $D | tail -1
say horizon; $T tools/surround_mesh.py $D | tail -1 | cut -c1-200; $T tools/surround_sky.py $D --check $C ${also[$SC]:+--also} ${also[$SC]:+${also[$SC]}} | grep -E "horizon,|far off" | tail -2
SUN=$(python3 -c "import json,sys; d=json.load(open('$APP/src/data/landmarks.json')); d=d if isinstance(d,list) else d['landmarks']; s=[x for x in d if x['id']=='$SI'][0]['sun']; print(s['bearing'],s['elevation'],sep=',')"); $T tools/surround_horizon.py $D --sun $SUN --check $C/far.jpg 2>/dev/null | tail -2
[[ ! -f $D/made/made.npz ]] || $U python tools/surround_made.py land $SC $D again; say export; $U python tools/surround_export.py $SC $D $NEW env2/app --bare 22 --land | grep -v '^{' | cut -c1-200; say done

#!/bin/bash
# look_round.sh <site> <out.jpg> <height> <distance> <bearing> ...   the scene seen across the site towards each bearing (tools/look.py, its VER, SPLAT, LIGHT)
cd "$(dirname "$0")/.."; S=$1; O=$2; U=$3; R=$4; shift 4; V=(); for b in "$@"; do V+=("$(python3 -c "
import math; b=math.radians($b); r=$R; print(f'{-r*math.sin(b):.2f},{-r*math.cos(b):.2f},$U>{40*math.sin(b):.2f},{40*math.cos(b):.2f},{$U*.35:.2f}')")"); done
${CAP:-tools/capped.sh 16} uv run -q --no-project --python 3.12 --with playwright==1.63.0 --with pillow python tools/look.py $S $O "${V[@]}" 2>&1 | tail -4

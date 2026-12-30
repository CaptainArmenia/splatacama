#!/bin/bash
# visit.sh <base> <computer|phone|headset> <out dir> <steps> <site> ...   visit_round.py for several sites, with the Playwright version that fits the installed browser
cd "$(dirname "$0")/.."; b=$1; w=$2; o=$3; n=$4; shift 4
for s in "$@"; do echo "== $s ($w)"; uv run -q --offline --no-project --python 3.12 --with playwright==1.63.0 --with pillow --with numpy python tools/visit_round.py $b $w $o $s $n 2>&1 | tail -4 | cut -c1-420; done

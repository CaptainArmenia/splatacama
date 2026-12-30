#!/bin/bash
# rock_12.sh <new version>     the rock group south-west of Ña María's pircas in the second pirca's scene, 105-130 m from its middle: what rock_11.sh does in the first one's, with the same two photos and the same outlines, carried over with near/two/p11_in_p12.npz (29 Dec 2026, s2).
# The far-ground driver runs it by itself between `better` and `thin` (scenes.json, shore.then): on the unthinned files it has just made and on the painted ground of the new version. D=<folder>: other files. The depth model's pieces are the first pirca's (same photos).
# REAL: the photos' picture. Distances: a depth model's, tied to what was measured. The side no photo shows stays empty.
[ -n "$1" ] || { sed -n 2,4p "$0"; exit 1; }
set -eo pipefail; cd ~/datasets/pircas-work; s=pirca12-two; NEW=$1; D=${D:-shore/$s}; P=$D/rock; mkdir -p $P; T="tools/uvp.sh"
ALL="-74.0,-98.1;-77.0,-97.5;-83.0,-96.5;-90.0,-95.9;-107.1,-99.8;-110.0,-88.7;-92.9,-80.8;-80.8,-70.9;-72.7,-69.0;-65.7,-71.0;-62.3,-82.1;-54.8,-87.2;-56.9,-97.2;-60.0,-100.7;-64.0,-101.7;-68.0,-100.1"
HOLLOW="-74.8,-71.0;-76.9,-83.0;-87.0,-91.9;-101.1,-99.8;-121.2,-102.7;-123.1,-90.6;-104.9,-76.7;-88.8,-65.8;-76.7,-63.9"
ROCK="-64.0,-101.7;-68.0,-100.1;-73.0,-98.4;-77.0,-97.5;-83.0,-96.5;-90.0,-95.9;-107.1,-99.8;-119.2,-99.7;-119.1,-90.7;-100.9,-78.8;-86.8,-68.8;-72.7,-66.9;-65.7,-71.0;-62.3,-83.1;-60.9,-93.1"
LEFT="-74.0,-97.4;-70.0,-97.9;-66.0,-98.4;-61.9,-98.8;-60.0,-100.7;-56.9,-97.2;-54.8,-87.2;-60.8,-84.1;-66.8,-84.1;-71.9,-89.0"
HUMP="-67.3,-78.0;-73.8,-77.0;-76.9,-82.0;-74.9,-88.0;-69.4,-89.6;-67.4,-85.1"
for p in 0459 0479; do [ -e env2/$s/one_full/DJI_$p.JPG.npz ] || $T tools/one_depth.py $s --photo $p --mono env2/pirca11-two/mono/DJI_${p}_rock.npz --over $D/_s.splat --high stereo_full --out one_full --pic $P/one_$p.jpg; done
$T tools/land_drop.py $s $NEW "--in=$ALL" "--to=-66.9,-87.1,-5.1" --high 0459:one_full,0479:one_full --pic $P/drop.jpg
$T tools/land_drop.py $s $NEW "--in=$HOLLOW" "--to=-91.9,-81.9,-5.6" "--slope=.03,0" --soft 5 --high 0459:one_full --pic $P/hollow.jpg
for l in "" _light; do $T near/far/out_of.py $s $D/_s$l.splat $P/a$l.splat "--in=$HUMP"; done
$T tools/one_splats.py $s --photo 0459 "--in=$ROCK" --clear .015 --step .7 --over $P/a.splat --out $P/b.splat --also $P/a_light.splat $P/b_light.splat --pic $P/0459.jpg
$T tools/one_splats.py $s --photo 0479 "--in=$LEFT" --but .845,0,.8895,.1095 --clear .015 --step .7 --over $P/b.splat --out $P/c.splat --also $P/b_light.splat $P/c_light.splat --pic $P/0479.jpg
for l in "" _light; do mv -f $P/c$l.splat $D/_s$l.splat; rm -f $P/a$l.splat $P/b$l.splat; done
# 100 m north of the middle `level` had filled a false dip up to its rim, and the ground beside it stayed 1-3 m under what the photos measured: from 20 m up a grey block with a 3 m step. Now through the measured splats, and an even slope where there are none (INVENTED there: about 470 m2).
RIM="-32,84;-32,97;-31,104;-28.5,113;-22,115;-12,114;-9,104;-10,93;-13,84;-22,82"
$T tools/land_drop.py $s $NEW "--in=$RIM" --even --through $D/_s.splat --pic $P/rim.jpg
echo "LOOK at $P/0459.jpg and 0479.jpg: red became splats"

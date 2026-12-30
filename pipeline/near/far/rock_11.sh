#!/bin/bash
# rock_11.sh <new version> [<version to start from>]     the rock group 83 m south-west of the first Ña María pirca, whose lower half only photo 0459 shows (its left end 0479 too): 29 Dec 2026, s2.
# The far-ground driver runs it by itself between `better` and `thin` (scenes.json, shore.then): on the unthinned files it has just made and on the painted ground of the new version. D=<folder>: other files.
# REAL: the photos' picture. Distances: a depth model's, tied to what was measured (0.45 % off, median; the two photos agree to 1 cm, median). The side no photo shows stays empty. Needs env2/pirca11-two/one_full/DJI_0459.npz and DJI_0479.npz; how they were made:
#   FIRST=1 bash tools/mono_piece.sh pirca11-two 0459 0,0,.32,.34 rock; FIRST=1 bash tools/mono_piece.sh pirca11-two 0479 .78,0,1,.28 rock
#   for p in 0459 0479; do tools/uvp.sh tools/one_depth.py pirca11-two --photo $p --mono env2/pirca11-two/mono/DJI_${p}_rock.npz --over shore/pirca11-two/_s.splat --high stereo_full --out one_full --pic one_$p.jpg; done
[ -n "$1" ] || { sed -n 2,7p "$0"; exit 1; }
set -eo pipefail; cd ~/datasets/pircas-work; s=pirca11-two; NEW=$1; D=${D:-shore/$s}; P=$D/rock; mkdir -p $P; T="tools/uvp.sh"
ALL="-57,-71;-60,-70.5;-66,-69.5;-73,-69;-90,-73;-93,-62;-76,-54;-64,-44;-56,-42;-49,-44;-45.5,-55;-38,-60;-40,-70;-43,-73.5;-47,-74.5;-51,-73"          # (the crest is its south-western border: behind it the depths smear)
HOLLOW="-58,-44;-60,-56;-70,-65;-84,-73;-104,-76;-106,-64;-88,-50;-72,-39;-60,-37"
ROCK="-47,-74.5;-51,-73;-56,-71.3;-60,-70.5;-66,-69.5;-73,-69;-90,-73;-102,-73;-102,-64;-84,-52;-70,-42;-56,-40;-49,-44;-45.5,-56;-44,-66"
LEFT="-57,-70.3;-53,-70.8;-49,-71.3;-45,-71.6;-43,-73.5;-40,-70;-38,-60;-44,-57;-50,-57;-55,-62"
HUMP="-50.5,-51;-57,-50;-60,-55;-58,-61;-52.5,-62.5;-50.5,-58"          # ground laid just where the grey bush stands
$T tools/land_drop.py $s $NEW "--in=$ALL" "--to=-50,-60,-8.5" --high 0459:one_full,0479:one_full --pic $P/drop.jpg
$T tools/land_drop.py $s $NEW "--in=$HOLLOW" "--to=-75,-55,-9" "--slope=.03,0" --soft 5 --high 0459:one_full --pic $P/hollow.jpg
for l in "" _light; do $T near/far/out_of.py $s $D/_s$l.splat $P/a$l.splat "--in=$HUMP"; done
$T tools/one_splats.py $s --photo 0459 "--in=$ROCK" --clear .015 --step .7 --over $P/a.splat --out $P/b.splat --also $P/a_light.splat $P/b_light.splat --pic $P/0459.jpg
$T tools/one_splats.py $s --photo 0479 "--in=$LEFT" --clear .015 --step .7 --over $P/b.splat --out $P/c.splat --also $P/b_light.splat $P/c_light.splat --pic $P/0479.jpg
for l in "" _light; do mv -f $P/c$l.splat $D/_s$l.splat; rm -f $P/a$l.splat $P/b$l.splat; done
echo "LOOK at $P/0459.jpg and 0479.jpg: red became splats"

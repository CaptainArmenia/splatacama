#!/bin/bash
# village_02.sh <new version>     two houses of the village round Las Pircas that the far training lost, and what was left of them in the air: 29 Dec 2026, n1.
#   1. A long grey shed 120 m to the north-west. Its colour is the sea's behind it, and the mask called it water in most photos: no splats, so the palm behind it hung over the sea. Photo 0640 shows all of it (0639, 0704 too).
#   2. A white house 160 m to the west, white against a pale sky: land in photos 0697 and 0700, sky in 0698 and 0699, so the training faded it. Three white puffs were left.
# The far-ground driver runs it by itself between `better` and `thin` (scenes.json, shore.then), on the unthinned files it has just made. D=<folder>: other files. TRY=1: the results stay in <folder>/village, nothing is replaced.
# (--but: the power pole behind the shed is too thin: three specks of it hung in the air.)
# REAL: the photos' picture. Distances: a depth model's, tied to what was measured (within 1 % at the shed, 3 % at the white house). The sides no photo shows stay empty.
# Needs env2/pirca2-02-c3/one_full/DJI_0640.npz and DJI_0697.npz, and 0640's mask put right at the shed, the palm and the power pole (the old one: shore/pirca2-02-c3/masks_before). How they were made:
#   FIRST=1 bash tools/mono_piece.sh pirca2-02-c3 0640 0.05,0.07,0.31,0.27 shed; FIRST=1 bash tools/mono_piece.sh pirca2-02-c3 0697 0.58,0.09,0.86,0.29 white
#   tools/uvp.sh tools/one_depth.py pirca2-02-c3 --photo 0640 --mono env2/pirca2-02-c3/mono/DJI_0640_shed.npz --over shore/pirca2-02-c3/_s.splat --high stereo_full --out one_full --pic a.jpg          # 0697 likewise, with ..._white.npz
set -eo pipefail; cd ~/datasets/pircas-work; s=pirca2-02-c3; D=${D:-shore/$s}; P=$D/village; mkdir -p $P; T="tools/uvp.sh"
PUFFS="-146,60.5;-139.5,60.5;-139.5,69.5;-146,69.5"
SHED="-26,86;-24,104;-34,132;-46,160;-64,160;-60,140;-50,122;-48,98;-36,86"
WHITE="-152,55;-131,55;-129,74;-152,74"
for l in "" _light; do $T near/far/out_of.py $s $D/_s$l.splat $P/a$l.splat "--in=$PUFFS" --above 7.9; done
$T tools/one_splats.py $s --photo 0640 "--in=$SHED" --land --but .168,0,.186,.1222 --step .7 --over $P/a.splat --out $P/b.splat --also $P/a_light.splat $P/b_light.splat --pic $P/0640.jpg
$T tools/one_splats.py $s --photo 0697 "--in=$WHITE" --land --clear .015 --step .7 --over $P/b.splat --out $P/c.splat --also $P/b_light.splat $P/c_light.splat --pic $P/0697.jpg
rm -f $P/a.splat $P/a_light.splat $P/b.splat $P/b_light.splat
[ -n "$TRY" ] || for l in "" _light; do mv -f $P/c$l.splat $D/_s$l.splat; done
echo "LOOK at $P/0640.jpg and 0697.jpg: red became splats"

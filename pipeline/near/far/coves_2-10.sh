#!/bin/bash
# coves_2-10.sh <new version> <version to start from> [first step] [last step]     the two coves of the second Pirca Las Locitas, on top of what shore_rocks.py made (its steps up to `better`): 28 Dec 2026, s5 from s3.
# The shore driver runs it by itself between `better` and `thin` (scenes.json, shore.then), with the same version twice: then it works on the files the driver has just made. By hand: <new version> <version to start from>, and the driver from `thin` afterwards.
# What is REAL here: the beach under the path and the gully with its boulders, as photos 0072 and 0071 show them; the distances partly matched between photos, the rest by a depth model. INVENTED: the strips behind the edges that no photo shows
# (turned copies of the ground beside them), the steep faces (the site's rock), the slope beside the far ridge (stamped ground), the water behind the headland (a copy of the water beside it).
[ -n "$2" ] || { sed -n 2,7p "$0"; exit 1; }
set -eo pipefail; cd ~/datasets/pircas-work; s=pirca2-10-b; NEW=$1; WAS=$2; F=${3:-1}; Z=${4:-9}; D=shore/$s; S=$D/coves; mkdir -p $S; A=env2/app/pirca2-10_land; W=$S/clean.splat; G="sed /Warn/d"; OUT=${OUT:-$D}; T="tools/uvp.sh tools"; at() { [ $F -le $1 ] && [ $Z -ge $1 ]; }
COVE="-66.5,-23;-65.3,-26.8;-62,-31;-57,-30.5;-50,-28.5;-45,-29;-41,-24;-34,-23;-29,-23;-22,-21;-18,-18;-18,-13;-22,-9;-27,-7;-33,-6;-36,-6;-41,-8;-50,-11;-57,-13;-60.5,-15.5;-62,-18.5;-64.5,-21"
COVESEEN="-70,-15;-61,-11.5;-55,-12;-48,-11.6;-42,-12.5;-38.5,-15.5;-39,-19.5;-41,-21.8;-47,-22.5;-54,-24.5;-60,-27.5;-66,-29.5;-70,-29.5;-72,-24"
COVEHID="-40,-9;-41,-12;-38,-15;-38.5,-20;-41,-22.5;-40,-23.5;-34,-22.6;-29,-22.6;-22,-20.6;-18.5,-18;-18.5,-13.5;-22,-9.5;-27,-7.5;-33,-6.5;-37,-6.5"
FLANK="-51,10;-47.5,10;-44,9;-40,4;-37,0;-35.5,-5.5;-41,-7.6;-50,-10.6;-52,-10.6"
WEST="-46,27;-41,25.5;-39,26.3;-35,26.5;-33,24.8;-31,23.5;-29.5,21.5;-26.5,21.3;-25.3,23.5;-25,26.5;-23.5,29.3;-19,30;-16.5,30.5;-16.5,37;-28,38;-36,36;-46,35"
GULLY="-16,30;-21,33;-22,40;-22,52;-21,62;-22,65;-25,70;-22,76;-12,77.5;-3,77;4,76.5;5,66;4.5,60;8,55;12,49;12.5,41;9,35.5;5,30;1,28;-2,27.5;-6,27.5;-12,28.5"
GULLYSEEN="-24,58;-25,70;-22,76;-12,77.5;-3,77;4,76.5;5,66;4.5,60;8,55;12,49;12.5,41;9,35.5;5,30;2,29.5;0,34;-1.5,42;-4,49;-8,52;-14,52;-17,56"
GULLYHID="-15,30.5;-21.5,34;-22,40;-22,51;-17,55;-9,54;-3,52;-.5,43;1,30;-12,28.5"
HOLLOW="-2.5,53;7,54;5,66;4.5,77;-5,77.5;-6,62"
WALLS="-17.5,30;-17.5,52;-9,54;-4,52;-6,60;-3,62;5,62;8,55;12,49;12.5,41;9,35.5;5,30;1,28;-2,27.5;-6,27.5;-12,28.5"
SURF="-24,49.5;-20,49;-15.5,51;-14.6,56;-16.5,62.5;-21,64;-24,58"
STEP="11,43;13.5,42;17,41.5;21,42.5;24,46;24,52;20,54.5;16,54.5;12,52.5;9.5,50;9.5,46"
SLOPE="-30,14,7.5;-34,18,6;-28,9,4"
BACK="24.5,-10;29,-10.5;32,-14;33.5,-18.5;36,-22;37.5,-27;37,-34;34,-40;28,-45;20,-48;13.5,-47.5;13,-43;18,-37;21,-33;22.5,-28;22.5,-20;23,-14"
SLAB="26.6,-2.1;27.9,-2.5;29.4,-3.6;30.8,-5.1;31.7,-6.6;31.9,-8;30.9,-8.3;29.6,-7.6;28.4,-5.9;27.2,-4"
if at 1 && [ "$NEW" = "$WAS" ]; then for x in "" _light; do cp -c $D/_s$x.splat $D/_s${x}_before_coves.splat; done; fi
if at 1; then          # the land's files anew (links to the old ones: every tool writes a new file), the slope beside the far ridge, and the splats that lay on the old ramp behind the headland go
  for f in $(ls env2/app | grep "^pirca2-10_land_$WAS" | grep -vE "splat$|_teeth$"); do o=env2/app/${f/_land_$WAS/_land_$NEW}; [ $o -ef env2/app/$f ] || { ln env2/app/$f $o.lnk && mv $o.lnk $o; }; done
  $T/land_patch.py $s $NEW "--at=$SLOPE" --top $D/_s_before_coves.splat --pic $S/slope.jpg | $G; $T/bare_ground.py $s $NEW "--at=$SLOPE" --points $D/f.npz --out $S/f.npz --into $D/_s_before_coves.splat $S/discs.splat --also $D/_s_light_before_coves.splat $S/discs_light.splat | $G
  $T/shore_stamp.py $s $S/f.npz $S/discs.splat $S/stamped.splat --also $S/discs_light.splat $S/stamped_light.splat --land $NEW --pic $S/stamp | $G | tail -2; for x in "" _light; do tools/uvp.sh near/far/out_of.py $s $S/stamped$x.splat $S/clean$x.splat "--in=$WEST" --below=-17 | $G; done
fi
if at 2; then          # how far away: the photos from high up matched with each other, then what one photo alone shows (one_depth.py; needs env2/$s/mono/DJI_0071_cove.npz of 0.19,0.07,0.67,0.52 and DJI_0072_cove.npz of 0.000,0.241,0.383,0.661, LONG=1190: tools/mono_depth.py)
  [ -d env2/$s/high_full ] || bash near/far/high_depth.sh $s 48,49,50,51,52,53
  $T/one_depth.py $s --photo 0071 --mono env2/$s/mono/DJI_0071_cove.npz --over $W --sea=-28.1 --at "775,387,101.6;800,372,102.3;817,382,101.7;825,352,100;831,325,99.5;855,337,98.5;862,358,97.5;890,337,86;930,297,80;980,257,78" --pic $S/tie71.jpg | $G
  $T/one_depth.py $s --photo 0072 --mono env2/$s/mono/DJI_0072_cove.npz --over $W --sea=-28.1 --plane=-57.5,-23,-26.3,.10,.07 "--at=241,458;256,498;296,503;291,458;336,493;371,501;306,548;356,548;336,563;411,521;351,573;331,585;276,525;321,525" --pic $S/tie72.jpg | $G
fi
if at 3; then          # the cove under the path
  $T/land_drop.py $s $NEW "--in=$COVE" --to=-57.5,-23,-26.3 --slope=.10,.07 --level --high 0072:one_full "--high-in=$COVESEEN" --over $W --pic $S/c1.jpg | $G; $T/land_drop.py $s $NEW "--in=$FLANK" --sea --over $W --pic $S/c2.jpg | $G
  $T/land_photo.py $s $NEW --photo 0072 "--in=$COVESEEN" --see one_full --mask $S/seen72.npz --tone $W --soft .4 --pic $S/c3.jpg | $G
  $T/land_patch.py $s $NEW "--in=$COVE" --keep=$S/seen72.npz --from=-50,-17.5,3.5 --top $W --pic $S/c4.jpg | $G; $T/land_patch.py $s $NEW "--in=$FLANK" "--from=-55,-2,3;-55,4,3" --top $W --pic $S/c5.jpg | $G
  $T/land_twin.py $s $NEW "--in=$COVEHID" --from=-52,-18 --to=-30,-15 --turn=168 --tilt=.10,.07 --soft 1.5 --keep $S/seen72.npz --pic $S/c6.jpg | $G; for q in "$COVE" "$FLANK"; do $T/land_walls.py $s $NEW "--in=$q" --like=-37,-23,3 --over $W --steep .85 --pic $S/c7.jpg | $G; done
fi
if at 4; then          # the gully in the north, and the water behind the headland
  $T/land_drop.py $s $NEW "--in=$WEST" --sea --over $W --pic $S/g1.jpg | $G; $T/land_drop.py $s $NEW "--in=$GULLY" --to=-9,50,-27.4 --slope=.09,.03 --level --high 0071:one_full "--high-in=$GULLYSEEN" --over $W --pic $S/g2.jpg | $G
  $T/land_photo.py $s $NEW --photo 0071 "--in=$GULLYSEEN" --see one_full --mask $S/seen71.npz --tone $W --soft .5 --pic $S/g3.jpg | $G; $T/land_twin.py $s $NEW "--in=$WEST" --from=-40,43 --to=-31,31 --turn 35 --soft 2.5 --pic $S/g4.jpg | $G
  $T/land_patch.py $s $NEW "--in=$HOLLOW" --keep=$S/seen71.npz --from=0,66,3 --top $W --pic $S/g5.jpg | $G; $T/land_patch.py $s $NEW "--in=$GULLY" --keep=$S/seen71.npz --from=-10.5,57,3.2 --top $W --pic $S/g6.jpg | $G
  $T/land_twin.py $s $NEW "--in=$GULLYHID" --from=-13,66 --to=-8,45 --turn=-16 --soft 2 --keep $S/seen71.npz --pic $S/g7.jpg | $G; $T/land_walls.py $s $NEW "--in=$WALLS" --like=-37,-23,3 --over $W --steep .85 --pic $S/g8.jpg | $G
  $T/land_photo.py $s $NEW --photo 0072 "--in=$SURF" --tone $W --soft .8 --pic $S/g9.jpg | $G; $T/land_drop.py $s $NEW "--in=$STEP" --even --over $W --soft 1 --pic $S/g10.jpg | $G; $T/land_patch.py $s $NEW "--at=14,48,5;11.5,45.5,4;18,50.5,4;18,46,4.5" --top $W --pic $S/g11.jpg | $G
fi
if at 4; then          # the south-east back of the ridge, which no photo shows from its own side: bushes and rock lay flat and stretched on it; now the plain's grain (invented). And a smooth grey slab at the ridge's northern end: gravel from beside it
  $T/land_patch.py $s $NEW "--in=$BACK" "--from=46,-24,4.5;44,-36,4.5" --half 26 --pic $S/b1.jpg | $G; $T/land_patch.py $s $NEW "--in=$SLAB" "--from=33.4,-7.5,1.5;27.3,-10.2,1.2" --half 11 --pic $S/b2.jpg | $G
fi
if at 5; then          # splats of what the two photos show there
  $T/one_splats.py $s --photo 0071 "--in=-32,60;-32,72;-26,76;-18,77;-10,78;-3,77.5;4,76;5,66;4.5,60;8,55;12,49;12.5,41;9,35.5;5,30;2,29.5;0,34;-1.5,42;-4,49;-8,52;-14,52;-22,56;-30,58" --over $W --out $S/with71.splat --also $S/clean_light.splat $S/with71_light.splat --step 1.3 --sea=-28.1 --pic $S/new71.jpg | $G
  $T/one_splats.py $s --photo 0072 "--in=-72,-15;-61,-11.5;-48,-11.6;-38,-12;-37.5,-8.3;-30,-8;-24,-10;-24,-12;-36,-13.5;-38.5,-15.5;-39,-19.5;-41,-21.8;-47,-22.5;-54,-24.5;-60,-27.5;-66,-29.5;-72,-29.5" --over $S/with71.splat --out $OUT/_s.splat --also $S/with71_light.splat $OUT/_s_light.splat --step 1.4 --sea=-28.1 --pic $S/new72.jpg | $G
fi
if at 6; then          # the thin rods by the pirca's wall, the live model's own (thin_things.py, chosen by eye on 28 Dec 2026: near/pirca2-10/thin.npz, thin2, thin3). LOOK after the thinning, " 1.0,4.5,3.2>3.8,0.2,2.4": if they are gone, the same command on the finished files
  for n in thin thin2 thin3; do $T/thin_things.py $s ${A}_v2.splat $D/_s_before_coves.splat near/pirca2-10/t near/pirca2-10/$n.npz --again --add $OUT/_s.splat,$OUT/_s.splat,9000000 --add $OUT/_s_light.splat,$OUT/_s_light.splat,9000000 | $G; done
  echo "next: tools/uvp.sh tools/shore_rocks.py $s --new $NEW --from thin --to check"
fi
if at 7; then          # last look at the painted ground against these splats: a comb of the old ramp was left at the gully's edge, two white spikes in front of the dark rock face, 95 m off, seen from 20 m up in the south
  $T/land_teeth.py $s $NEW $OUT/_s.splat --reach 85 --do --smooth=-0.2,71.8,2.6 --smooth=2.0,66.4,2.6 | $G
fi

#!/bin/bash
# hut_02.sh <in> <in of the phone> <out> <out of the phone> [<cap full,phone>]     the hut, the road and the car beside it, the boat under its tarpaulin, the two gates and the yard behind, at Las Pircas: 29 Dec 2026, n1.
#   What was wrong: the photos are burnt white on the hut's tin roof and the road, so nothing was measured there, and the near-ground step laid copied gravel on both, on the roof as a lid across the valley between its two ridges; a gate, the boat and a person stand before the wall, so the training hung
#   scraps between them; the open gates were filled with cloths of the road's colour; and behind the hut and the orange house, where no photo looks, a slope of false ground led from the roofs' edges down to the plain.
#   1. From the live version (v2), where the photos fit it better: the front roof, gate, tarpaulin, the boat inside the pirca, the strut of the shed (shore/pirca2-02-c3/back_sel2.npz: near_better.py --take all of v2 against _s.splat, the places 1, 2, 6 and 8, at 1 without the ground, whose new splats are
#      far better, and the whole tarpaulin); the standing gate by take.py, for shore_spare.py brings back only what is solid; the parked car (the new one had lost its bonnet and everything under the bumper).
#   2. Scraps before the hut's walls out: all that isn't the live version's or green (bushes at the wall's foot). The gravel lid and the false slope behind out.
#   3. The three walls that photos see laid out of the photos' own pictures (facade.py), with their windows, up to the roof; the west slope of the rear roof and the valley between as --sheet free: (what was measured there is wrong). Behind the boat, where hardly a photo sees the wall, boards from beside
#      it, and right under the eaves boards carried on upwards: made up. The shaded side of the tarpaulin, open at the bottom in both versions, is as good as flat (measured: one line from 19.5,-5 to 22.2,-6.9 at every height) and is laid like a wall. The strip of ground at the foot of the south wall
#      with --floor. The road round the car with --sheet: it is level to 2 cm; the shade under the car is made up.
#   4. The yard between hut, houses and road from photos 0604 and 0602 (one_splats.py; distances env2/pirca2-02-c3/one_yard: measured, between them a depth model's): fence posts, rocks, bushes, planks.
#   5. The pale cloths between the posts of the gates out; the sunlit edges of the rails stay.
#   6. What else hangs between rails and posts: veil.py.
# Works on the unthinned files and on the thinned ones alike.
# one_yard was made so: FIRST=1 bash tools/mono_piece.sh pirca2-02-c3 0604 0.55,0.24,1.0,0.50 yard (0602: 0.68,0.24,1.0,0.50); tools/uvp.sh tools/one_depth.py pirca2-02-c3 --photo 0604 --mono env2/pirca2-02-c3/mono/DJI_0604_yard.npz --over shore/pirca2-02-c3/_s_before_hut.splat --high stereo_full --out one_yard --pic a.jpg
set -eo pipefail; cd ~/datasets/pircas-work; s=pirca2-02-c3; I=$1; J=$2; O=$3; Q=$4; CAP=${5:-}; V=env2/app/pirca2-02_land_v2; T="tools/uvp.sh"; P=$(dirname "$O")/hut_$(basename "$O" .splat); mkdir -p "$P"; FAC=${FAC:-near/far/facade.py}
FRONT="18.1,-6.2;22.3,-6.2;22.55,-2.9;23.95,-2.9;23.28,-9.6;22.5,-10.2;18.1,-10.2"
SIDE="22.4,-9.55;23.4,-9.62;30.5,-10.45;30.5,-11;28,-11.1;26.4,-11.4;22.4,-10.7"
FRAME="18.4,-6.1;19.55,-6.1;19.35,-9.4;18.3,-9.4"
GATE="7.4,-9.05;10.8,-8.65;13,-8.35;13.15,-6.1;13.75,-6.1;14.2,-8.6;14,-9;13.2,-9;10.9,-9.35;8.2,-9.65;7.4,-9.65"
LID="25.25,-10.84;33.1,-11.77;34.06,-3.32;26.22,-2.39"
TIN="22.2,-10.5;25.5,-10.9;26.5,-2.3;23.1,-2.0"          # the front roof
NORTH="24.2,-3.25;33.2,-4.32;33.25,-3.95;24.25,-2.85"
BEHIND="32.2,-3.9;38,-3.4;38.6,-7.6;31.4,-10.2"
YARD="31.3,-10.2;38.5,-7.9;41.2,-8.4;46,-8.9;54.6,-9.9;57.5,-8.5;66,-8.5;68,-12;66,-15.5;55,-16.2;45,-16.2;33.6,-15.6;33.4,-13.9;28.4,-12.6;28.2,-11.4"
CAR="22.7,-11.5;25.9,-11.3;27.7,-12.2;28.2,-12.9;28.1,-14.1;26.5,-14.5;22.7,-14.5"; ROUND="22.7,-11.5;25.9,-11.3;27.7,-12.2;28.4,-12.9;28.4,-15.1;22.7,-15.1"
AIR="24,-10.15;34,-11.25;34,-13.5;24,-14.5"          # over the car: bits of the yard that came to stand at the distance of the wall's edge
$T tools/shore_spare.py $s $V.splat "$I" shore/$s/back_sel2.npz $P/a.splat --grow 0 --also ${V}_light.splat,"$J",$P/a_light.splat ${CAP:+--cap $CAP}
for l in "" _light; do
  $T near/far/out_of.py $s $P/a$l.splat $P/b$l.splat --in="$FRONT" --above=-.05 --not-in $V.splat ${V}_light.splat
  $T near/far/take.py $s $V$l.splat $P/b$l.splat $P/b$l.splat --in="$FRAME" --above=-.15 --below 2.4
  $T near/far/out_of.py $s $P/b$l.splat $P/c$l.splat --in="$SIDE" --above=.05 --not-in $V.splat ${V}_light.splat --keep "G>R+4"
  $T near/far/out_of.py $s $P/c$l.splat $P/c$l.splat --in="$LID" --above=.6 --not-in $V.splat ${V}_light.splat
  $T near/far/out_of.py $s $P/c$l.splat $P/c$l.splat --in="$TIN" --above=2.12 --not-in $V.splat ${V}_light.splat
  $T near/far/out_of.py $s $P/c$l.splat $P/c$l.splat --in="$NORTH" --above=.35 --keep "L>170"
  $T near/far/out_of.py $s $P/c$l.splat $P/c$l.splat --in="$BEHIND" --above=.7
  $T near/far/out_of.py $s $P/c$l.splat $P/c$l.splat --in="$YARD"
  $T near/far/out_of.py $s $P/c$l.splat $P/c$l.splat --in="$ROUND" --above=-.6
done
quiet() { grep -v -E "RuntimeWarning|np.nan"; }
ROOF=("keep:free:23.04,-9.52;25.07,-9.76;25.81,-3.30;23.78,-3.06@2.322;0.4472;-0.0485" "plain=238,236,236:25.02,-9.80;26.46,-9.97;27.20,-3.47;25.76,-3.29@3.186;-0.555;0.076" "free:26.36,-9.96;29.09,-10.29;29.84,-3.73;27.11,-3.40@2.292;0.0026;0.0226" "free:29.03,-10.38;30.76,-10.59;31.53,-3.88;29.80,-3.67@2.283;0.4884;-0.0626" "keep:plain=76,73,84:25.07,-9.80;26.46,-9.97;26.52,-9.50;25.12,-9.34@3.108;-.555;.076")          # the last: the front roof's far slope from below, where it stands out over the south wall (in its shade)
$T $FAC $s $P/c.splat $P/d.splat --also $P/c_light.splat $P/d_light.splat@.12 --step .05 --gain ${WHITE:-1.04,1.04,1.04} --pic $P/roof.jpg --sheet "${ROOF[@]}" 2>&1 | quiet
$T $FAC $s $P/d.splat $P/d.splat --also $P/d_light.splat $P/d_light.splat@.11 --step .045 --gain ${ROAD:-1.07,1.07,1.07} --pic $P/road.jpg --sheet "19.8,-12.2;23,-11.9;27.5,-12.0;33.6,-14.0;33.6,-16.2;29.5,-17.6;25.2,-18.2;22,-17.3;20,-15.4" 2>&1 | quiet
for l in "" _light; do $T near/far/take.py $s $V$l.splat $P/d$l.splat $P/d$l.splat --in="$CAR" --above=-.31 --below 2; done
$T $FAC $s $P/d.splat $P/d.splat --also $P/d_light.splat $P/d_light.splat@.06 --behind "${ROOF[@]:0:4}" --like --fill 5 --pic $P/walls.jpg --wall "24.2,-3.3;23.5,-9.42@-0.65,2.36" "32.45,-4.28;24.36,-3.32@-0.05,3.3|0,0;8.15,0;8.15,2.63;6.7,3.27;5.27,2.47;2.29,2.47;0.96,3.13;0,2.67*1.12,1.12,1.13" --close --floor "21.6,-9.5;23.45,-9.5;24.15,-3.6;21.9,-3.6@-0.57;0;0.1" 2>&1 | quiet
$T $FAC $s $P/d.splat $P/d.splat --also $P/d_light.splat $P/d_light.splat@.06 --gain 1.25,1.35,1.39 --fill 1 --behind "${ROOF[@]:0:4}" --pic $P/south.jpg --wall "23.5,-9.42;32.14,-10.445@-0.45,3.3|0,0;8.7,0;8.7,2.88;7.31,3.55;5.64,2.73;3.17,2.73;1.55,3.63;0,2.94" --close --floor "22.6,-9.35;23.5,-9.55;32.2,-10.55;32.4,-11.2;23.6,-10.6;22.4,-10.4@-0.234;0;0.04" "22.4,-10.35;23.6,-10.55;32.4,-11.15;33.6,-11.0;33.6,-14.1;31.0,-12.9;28.3,-12.3;25.9,-12.3;22.3,-12.3@-0.35;0;0.04*1.08,1.10,1.12" 2>&1 | quiet
$T $FAC $s $P/d.splat $P/d.splat --also $P/d_light.splat $P/d_light.splat@.045 --gain 1.25,1.35,1.39 --near .3 --pic $P/tarpaulin.jpg --wall "19.55,-5.05;22.2,-6.85@-0.38,0.55|0,0;2.7,0;2.8,0.40;2.62,0.66;1.9,0.80;1.1,0.70;0.35,0.40;0,0.18" 2>&1 | quiet
$T tools/one_splats.py $s --photo 0604 "--in=$YARD" --depth one_yard --land --step .7 --over $P/d.splat --out $P/y.splat --also $P/d_light.splat $P/y_light.splat --pic $P/0604.jpg
$T tools/one_splats.py $s --photo 0602 "--in=$YARD" --depth one_yard --land --step .7 --over $P/y.splat --out $P/d.splat --also $P/y_light.splat $P/d_light.splat --pic $P/0602.jpg
for l in "" _light; do $T near/far/out_of.py $s $P/d$l.splat $P/d$l.splat --in="$AIR" --above=1.3; $T near/far/out_of.py $s $P/d$l.splat $P/e$l.splat --in="$GATE" --above=${LOW:-.3} --only "L>150" --edges 5; done
if [ -n "$NOVEIL" ]; then cp -c $P/e.splat "$O"; cp -c $P/e_light.splat "$Q"; else $T near/far/veil.py $s $P/e.splat n1 $P/veil.jpg --take "$O" --also $P/e_light.splat "$Q"; fi
rm -f $P/a.splat $P/a_light.splat $P/b.splat $P/b_light.splat $P/c.splat $P/c_light.splat $P/y.splat $P/y_light.splat
echo "LOOK at $P/walls.jpg, south.jpg, roof.jpg, road.jpg, 0604.jpg and veil.jpg; $O, $Q"

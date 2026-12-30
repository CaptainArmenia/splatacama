# ground.sh <new version> <splats .splat>: the painted ground of the repaired cliff, from v4: false mound to sea, two false bays to land, dark rock behind the crag, the far hillside with real texture, the far coast from the 360 photo
T=tools/cliff_photos; W=near/pirca2-05/cliff/work; O=near/pirca2-05/cliff/look; mkdir -p ~/datasets/pircas-work/$O; cd ~/datasets/pircas-work; V=$1; N=pirca2-05_land_$V; P="tools/uvp.sh tools/land_patch.py pirca2-05-c3 $V --pic $O/x.jpg --px .25"
for f in json land.bin; do rm -f env2/app/${N}_$f; done; rm -f env2/app/$N.json; for f in land.webp land_4k.webp above.webp above_4k.webp middle.webp grain.webp sky.webp sky_2k.webp; do rm -f env2/app/${N}_$f; done
tools/uvp.sh -c "import sys; sys.path[:0]=['tools']; from shore_lib import Land; Land('env2/app','pirca2-05_land_v4').save('$N')"
for f in land.webp land_4k.webp above.webp above_4k.webp; do cp env2/app/pirca2-05_land_v4_$f env2/app/${N}_$f.new && mv env2/app/${N}_$f.new env2/app/${N}_$f; done
D="tools/uvp.sh tools/land_drop.py pirca2-05-c3 $V --pic $O/drop.jpg"
$D --in="-2,124;5.8,273.8;84,270;47.5,177;38,162;30,142;26,122;8.2,118" --sea --soft 2 --over $2 | tail -1
$D --in="18,74;24,104;41,101;62,97;77,86;73,67;60,66;44,63;30,64" --level --to 30,85,-2.1 --slope 0.05,0 --soft 2 | tail -1
$D --in="50,126;54,152;74,149;90,139;87,126;70,124" --level --to 60,140,-1.6 --slope 0.06,0 --soft 2 | tail -1
tools/uvp.sh $T/carve.py $W near/pirca2-05/cliff/mono $V
for b in "4.5,12.5,117,232,left" "6.5,12.5,196,264,left" "12.5,17.5,172,264,left" "14.2,23.5,258,4500,left"; do $P --beside "$b" | tail -1; done
$P --in="21,69;22,79;28.5,83;29.5,97;32,119;40,132;52,134;55,153;75,150;91,139;86,124;75,112;78,97;78,86;73,69;60,67;54,68;44,63;30,63" --from "15.5,65.5,5;17,73,3.5" | tail -1
$P --in="60,171;64,200;78,232;110,240;142,225;154,190;146,150;133,128;119,117;106,114.5;94,121;85,140;80,158;67,165" --from "118,104,12;138,98,11" | tail -1
$P --in="21.2,40;22.5,38.8;25.5,39.5;26.2,43;26.2,46;22.5,47.5;21,45.5" --from "15.5,65.5,5;17,73,3.5" | tail -1   # the inner face of the gully, which no photo shows ("21,39.5)
tools/uvp.sh $T/dark.py $V "21.2,40;22.5,38.8;25.5,39.5;26.2,43;26.2,46;22.5,47.5;21,45.5" .3 .4
tools/uvp.sh $T/coast.py $V $O/coast3.jpg | tail -1
$P --mid=85,170 --half 105 --pic $O/gr2.jpg

# joins.sh <trial name | ->   the whole joining, computer and phone; the result goes into the trial app under that name (it replaces a trial of the same name), with - only the files j7 and j8_light in the work folder
N=${1:?name of the trial, such as s17, or - for the files only}
T=tools/cliff_photos; W=near/pirca2-05/cliff/work; O=near/pirca2-05/cliff/look; mkdir -p ~/datasets/pircas-work/$O
cd ~/datasets/pircas-work
tools/capped.sh 8 tools/uvp.sh tools/cliff_photos/join.py near/pirca2-05/cliff/work near/pirca2-05/cliff/mono near/pirca2-05/cliff/i.npz env2/app/pirca2-05_land_v4.splat near/pirca2-05/cliff/x4.splat near/pirca2-05/cliff/work/j4.splat 1 tools/cliff_photos/moves.json > near/pirca2-05/cliff/look/j4.log 2>&1; echo "exit $?" >> near/pirca2-05/cliff/look/j4.log
tools/capped.sh 8 tools/uvp.sh tools/cliff_photos/join.py near/pirca2-05/cliff/work near/pirca2-05/cliff/mono near/pirca2-05/cliff/p.npz env2/app/pirca2-05_land_v4_light.splat near/pirca2-05/cliff/x5.splat near/pirca2-05/cliff/work/j4_light.splat 1 tools/cliff_photos/moves.json > near/pirca2-05/cliff/look/j4l.log 2>&1; echo "exit $?" >> near/pirca2-05/cliff/look/j4l.log
tools/uvp.sh tools/cliff_photos/trim_tops.py near/pirca2-05/cliff/work/j4.splat near/pirca2-05/cliff/work/j4_tag.npy near/pirca2-05/cliff/work/j5.splat 3.5 .35 > near/pirca2-05/cliff/look/trim.log 2>&1
tools/uvp.sh tools/cliff_photos/trim_tops.py near/pirca2-05/cliff/work/j4_light.splat near/pirca2-05/cliff/work/j4_light_tag.npy near/pirca2-05/cliff/work/j5_light.splat 3.5 .35 near/pirca2-05/cliff/work/j5.splat near/pirca2-05/cliff/work/j5_tag.npy >> near/pirca2-05/cliff/look/trim.log 2>&1
tools/capped.sh 6 tools/uvp.sh $T/last_bits.py $W/j5.splat $W/j5_tag.npy $W/j7.splat >> $O/trim.log 2>&1
tools/capped.sh 6 tools/uvp.sh $T/last_bits.py $W/j5_light.splat $W/j5_light_tag.npy $W/j7_light.splat $W/j5.splat $W/j5_tag.npy >> $O/trim.log 2>&1
tools/uvp.sh $T/cut_to.py $W/j7_light.splat $W/j7_light_tag.npy $W/j8_light.splat 999700 >> $O/trim.log 2>&1
if [ "$N" != - ]; then
  for p in "j7.splat .splat" "j7_tag.npy _tag.npy" "j8_light.splat _light.splat" "j8_light_tag.npy _light_tag.npy"; do f=env2/app/pirca2-05_land_$N${p#* }; cp $W/${p% *} $f.new && mv $f.new $f; done
  TREE=1 tools/capped.sh 6 bash near/pack3.sh pirca2-05_land_$N 2>&1 | tail -4
fi
grep "loose\|copies go" near/pirca2-05/cliff/look/trim.log; grep "^exit\|soft splats" near/pirca2-05/cliff/look/j4.log near/pirca2-05/cliff/look/j4l.log

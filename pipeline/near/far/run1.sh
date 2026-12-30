#!/bin/bash
# run1.sh <scene> <photos' folder>   tone, views and both trainings of a scene's shore rocks, one after the other
cd ~/datasets/pircas-work; s=$1; F=$2; U=tools/uvp.sh; V=tools/ext/msplat/.venv2/bin/python; D=shore/$s; mkdir -p $D; G=; [ -f $F/gains.json ] && G="--gains $F/gains.json"; K=; [ -f $F/keep_checked.txt ] && K="--keep $F/keep_checked.txt"; set -e
tools/capped.sh 12 $U tools/near_tone.py $s shore/${s}_f.npz $D/tone.npz $G --ground --reach 270 --cell 1.6 --depths stereo_full > $D/tone.log 2>&1
tools/capped.sh 10 $V tools/near_tiles.py $s shore/${s}_f.npz $D/t --radius 400 --far 260 --whole 0 --share .05 $G $K --tone $D/tone.npz > $D/tiles.log 2>&1; tail -2 $D/tiles.log
tools/capped.sh 14 caffeinate -i -s $V tools/near_fit.py $s $D/t shore/${s}_f.npz - $D/x.splat --shore --radius 400 --steps ${STEPS:-4000} --budget ${FULL:-650000} --big .7 --edge-on 0 > $D/x.log 2>&1; grep "near ->\|picture\|step ${STEPS:-4000}" $D/x.log | cut -c1-300
tools/capped.sh 6 $U tools/near_thin.py shore/${s}_f.npz $D/l.npz ${THIN:-1.7} 2>&1 | tail -2
tools/capped.sh 14 caffeinate -i -s $V tools/near_fit.py $s $D/t $D/l.npz - $D/xl.splat --shore --radius 400 --steps 3000 --budget ${LIGHT:-230000} --big .9 --edge-on 0 > $D/xl.log 2>&1; grep "near ->" $D/xl.log

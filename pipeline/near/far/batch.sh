#!/bin/bash
# batch.sh <out folder> <trial version> <scene> ...   the shore step for several scenes, one after the other (FROM=views: only from there on), then six pictures of each from where the app lets a visitor be, live left and new right: w_<scene>.jpg, and the phone's version, w_<scene>_light.jpg (trial app on 3060). Goes on when one fails.
cd ~/datasets/pircas-work; O=$1; N=$2; shift 2; mkdir -p $O
for s in "$@"; do
  mkdir -p shore/$s; tools/uvp.sh tools/shore_rocks.py $s --new $N --from ${FROM:-mask} --to thin > shore/$s/run_$N.log 2>&1; c=$?; echo "$(date +%H:%M) $s: ended with $c; $(grep -c . shore/$s/run_$N.log) lines"; grep -E "Traceback|Error|error|no such|refus|killed" shore/$s/run_$N.log | head -3
  [ $c = 0 ] || continue
  bash near/far/both.sh $s $N $O
done
echo "batch done $(date +%H:%M)"

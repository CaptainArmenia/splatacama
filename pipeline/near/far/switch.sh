#!/bin/bash
# switch.sh <scene> <near trial, or -> <shore trial> <out folder>   a shore run started before a tool changed: when its driver comes to the step `ground`, stop it, repair the crests (part of `fit` since 2026-12-27) and go on from there with the tools as they are then
cd ~/datasets/pircas-work; s=$1; n=$2; N=$3; O=$4; L=shore/$s/run_$N.log; D=shore/$s
pids() { pgrep -f "[Pp]ython tools/shore_rocks.py $s --new $N"; }
until grep -q "painted ground and sea" $L; do [ -n "$(pids)" ] || { echo "$s: its driver is gone"; tail -3 $L | cut -c1-300; exit 1; }; sleep 2; done
kill $(pids); sleep 3; [ -z "$(pids)" ] || { echo "$s: the driver didn't stop"; exit 1; }
cp $L shore/$s/run_${N}_first.log; for x in x xl; do nice -n 5 tools/uvp.sh tools/shore_crest.py $s $D/$x.splat $D/$x.splat || exit 1; done
echo "$(date +%H:%M) $s: goes on from ground with the new tools"; exec bash near/far/shore1.sh $s $n $N $O ground thin

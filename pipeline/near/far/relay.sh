#!/bin/bash
# relay.sh <scene> <near trial, or -> <shore trial> <out folder>   a shore run whose driver started before shore_rocks.py changed: when it comes to the step `ground`, stop it and go on from there with the tools as they are then (switch.sh does the same and repairs the crests first, which `fit` does by itself since 2026-12-27)
cd ~/datasets/pircas-work; s=$1; n=$2; N=$3; O=$4; L=shore/$s/run_$N.log
pids() { pgrep -f "[Pp]ython tools/shore_rocks.py $s --new $N"; }
until [ -f $L ] && [ -n "$(pids)" ]; do sleep 20; done
until grep -q "painted ground and sea" $L; do [ -n "$(pids)" ] || { echo "$s: its driver is gone"; tail -3 $L | cut -c1-300; exit 1; }; sleep 2; done
kill $(pids); sleep 3; [ -z "$(pids)" ] || { echo "$s: the driver didn't stop"; exit 1; }
cp $L shore/$s/run_${N}_first.log; echo "$(date +%H:%M) $s: goes on from ground with the new tools"; exec bash near/far/shore1.sh $s $n $N $O ground thin

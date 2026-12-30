#!/bin/bash
# previews.sh <trial version> <scene> ...   the shore step up to its preview for several scenes, one after the other: people.jpg and preview.jpg to look at before any training. Goes on when one fails. FROM=points: starts there
cd ~/datasets/pircas-work; N=$1; shift
for s in "$@"; do
  mkdir -p shore/$s; tools/uvp.sh tools/shore_rocks.py $s --new $N ${FROM:+--from $FROM} --to preview > shore/$s/run_$N.log 2>&1; echo "$(date +%H:%M) $s: ended with $?"; grep -E "Traceback|Error|no such|killed" shore/$s/run_$N.log | head -3; grep -E "places covered|gaps \(|discs from" shore/$s/run_$N.log | cut -c1-230
done
echo "previews done $(date +%H:%M)"

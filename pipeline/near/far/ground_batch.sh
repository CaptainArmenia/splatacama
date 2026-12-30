#!/bin/bash
# ground_batch.sh <version> <scene> ...   the near ground of several scenes, one after the other, each up to where near_ground.py wants its people.jpg looked at (then: tools/uvp.sh tools/near_ground.py <scene> --new <version> --from fit --looked). Goes on when one fails.
cd ~/datasets/pircas-work; N=$1; shift
for s in "$@"; do t=${s%-c3}; t=${t%-b}; mkdir -p near/$t; tools/uvp.sh tools/near_ground.py $s --new $N > near/$t/run_$N.log 2>&1; echo "$(date +%H:%M) $s: ended with $?; $(grep -v waiting near/$t/run_$N.log | tail -1 | cut -c1-160)"; done

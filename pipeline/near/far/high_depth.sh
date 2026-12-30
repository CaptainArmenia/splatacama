#!/bin/bash
# The depth of the photos taken from high up, matched with each other: high_depth.sh <scene> <photo numbers, comma> [folder name, default "high"]
# (surround_all.sh matches every photo with those that show the same NEAR ground; the high ones get low neighbours, and the floor of a cove that only
# they see stays unmeasured: a ramp. surround_stereo.py --among.) Writes env2/<scene>/<name>_full, at full size. One heavy run at a time.
cd ~/datasets/pircas-work; D=env2/$1; P=$2; N=${3:-high}; T=tools/dap/.venv/bin/python; c="bash near/far/wait.sh 11 $T tools/surround_stereo.py $D --photos $P --among ${AMONG:-$P}"
$c --out ${N}_a && $c --geo --init ${N}_a --out ${N}_b --iters 2 && $c --geo --init ${N}_b --out ${N}_full --scale 1 --iters 3 && rm -rf $D/${N}_a $D/${N}_b

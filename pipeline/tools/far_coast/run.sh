#!/bin/bash
# run.sh [north|hills|pack] ...   the far coast of Pirca del Rubio Mugre made anew, every step in its order (README.md beside this says what each does); nothing named: all three. One step after the other, up to 9 GB, 4 minutes
# FAR_COAST=<folder>: where the work files lie (near/pirca2-11/far_coast); it starts with fr/ (the film's frames) and isle2.npz
cd ~/datasets/pircas-work; export FAR_COAST=${FAR_COAST:-near/pirca2-11/far_coast}; W=$FAR_COAST; mkdir -p $W/w $W/wM $W/wF1 $W/wF2; WHAT=${*:-north hills pack}
step() { local gb=$1 s=$2; shift 2; local log=$W/log_$s.txt t=$SECONDS; echo "== $s $*" >> $log; OK=${OK:-45} bash near/far/light.sh $gb tools/uvp.sh tools/far_coast/$s.py "$@" > $log.now 2>&1; local r=$?; cat $log.now >> $log; if [ $r != 0 ] || grep -q "not started\|another light one" $log.now; then echo "$s stopped:"; tail -4 $log.now; exit 1; fi; rm $log.now; echo "$s $* $((SECONDS - t)) s"; }
for w in $WHAT; do case $w in
  north) [ -e $W/fr/f_001.jpg ] || { mkdir -p $W/fr; ffmpeg -v error -ss 9 -t 18 -i ~/datasets/pircas3/DJI_0391.MP4 -vf fps=5 -q:v 2 $W/fr/f_%03d.jpg; }
    for s in true warp layers over; do step 6 $s; done; for a in "M f051 41 61 1" "M f070 61 82 1" "M f084 78 88 1" "F2 f049 41 59 1" "F1 f064 51 78 1"; do step 6 vmean $a; done
    for s in vig tone compose sunny left cut cut2 back lower; do step 7 $s; done;;
  hills) for s in hdark hsrc hrocks hground; do step 7 $s; done; step 9 hlay;;
  pack) step 7 export 88; ls -l $W/coast.webp $W/coast_small.webp $W/coast.bin $W/land_v4.bin | awk '{print $5,$9}';;
  *) echo "north, hills or pack"; exit 1;; esac; done

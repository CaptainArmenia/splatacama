#!/bin/bash
# rejoin.sh <hill dir>   after shape.py changed: ground, joined file, holes, joined file again; both files
S=$1; cd ~/datasets/pircas-work; D=shore/pirca2-09-b; export PYTHONPATH=$S:tools; r() { tools/uvp.sh "$@" 2>&1 | grep -v "Warning\|^  " | tail -5 | cut -c1-420; }
[ -n "$NOPAINT" ] || r $S/paint.py $S s2 h1
HOLES= r $S/join.py $S $D/_s_nohill.splat $D/hill_x.splat $D/_j0.splat
r $S/holes.py $S $D/_j0.splat h1 $S/holes.npz 72
HOLES=$S/holes.npz r $S/join.py $S $D/_s_nohill.splat $D/hill_x.splat $D/_s.splat
rm -f $D/_j0.splat $D/_j0_new.npy; cp $D/_s.splat env2/app/pirca2-09_land_h1.splat; ls -la $D/_s.splat | awk '{print $5/32}'

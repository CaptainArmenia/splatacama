#!/bin/bash
# all.sh <hill dir>   shape (coarse for the phone, fine for the computer), then ground.sh and rejoin.sh
S=$1; cd ~/datasets/pircas-work; export PYTHONPATH=$S:tools
tools/uvp.sh $S/shape.py $S 2>&1 | grep "more for\|points\|Error\|line " | cut -c1-200; tools/uvp.sh -c "
import numpy as np; z=np.load('$S/pts.npz'); m=z['kind']==3; np.savez('$S/coarse.npz',**{k:z[k][m] for k in z.files}); print('coarse hidden rock:',m.sum())"
tools/uvp.sh $S/shape.py $S fine 2>&1 | grep "more for\|Error\|line " | cut -c1-200; cp $S/pts_keep.npz $S/pts.npz
bash $S/ground.sh $S; NOPAINT=1 bash $S/rejoin.sh $S

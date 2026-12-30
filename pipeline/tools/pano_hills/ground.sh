#!/bin/bash
# ground.sh <hill dir>   the ground behind the bank: terrace, painted ground, shrubs and roof
S=$1; cd ~/datasets/pircas-work; export PYTHONPATH=$S:tools; r() { tools/uvp.sh "$@" 2>&1 | grep -v "Warning\|^  " | tail -${N:-4} | cut -c1-420; }
r $S/terrace.py $S; N=1 r $S/paint.py $S s2 h1; r $S/place.py $S h1

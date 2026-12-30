#!/bin/bash
# views.sh <scene> <version> <out.jpg>   the standard visitor's views towards the shore (tools/lookp.sh; needs the trial app on 3060). LIGHT=1 for the phone's file; SPLAT= another version's splats
cd ~/datasets/pircas-work; case $1 in
pirca2-05-c3) site=pirca2-05; v=("8,-4,4>-70,10,-2" "15,0,14>-60,-45,-3" "0,-15,8>20,-150,0" "0,10,6>15,90,-2" "20,-10,30>-40,10,-3" "-8,4,9>-60,30,-3");;
meteorito) site=meteorito; v=("5,3,3>-90,-50,-20" "5,-3,10>-70,65,-20" "10,-10,20>-60,130,-15" "12,8,25>-120,-80,-20" "-8,-8,8>-80,-35,-18" "-10,8,12>-65,70,-20");;
*) site=$(tools/uvp.sh -c "import sys; sys.path.insert(0,'tools'); import visitor; print(visitor.site('$1'))" 2>/dev/null); v=(); while IFS= read -r q; do v+=("$q"); done < <(tools/uvp.sh tools/shore_places.py $1 2>/dev/null);;
esac
VER=$2 COLS=2 tools/lookp.sh $site $3 "${v[@]}"

#!/bin/bash
# people.sh <out folder> <scene>=<version> ...   the last check for people and vehicles before publishing (ledger, section 10): each scene photographed in the trial app (3060) at 3200x1800 from 8 places visitors can reach, all round at eye level and all round from 24 m up, then tools/detect_dir.py over all of them (one run on the graphics chip, waits its turn).
# About 3 minutes a scene and 2 for the search. LOOK at <out folder>/found.jpg: rocks and birds get found too
cd ~/datasets/pircas-work; O=$1; shift; mkdir -p "$O/all"
for q in "$@"; do s=${q%=*}; N=${q#*=}; site=$(tools/uvp.sh -c "import sys; sys.path.insert(0,'tools'); import visitor; print(visitor.site('$s'))" 2>/dev/null); f=env2/app/${site}_land_$N.splat
  { tools/uvp.sh near/far/reach.py $s $f $N 8; tools/uvp.sh near/far/round.py $s $f $N 1.8; tools/uvp.sh near/far/round.py $s $f $N 24; } 2>/dev/null | grep '>' > "$O/$site.txt"; V=(); while IFS= read -r v; do V+=(" $v"); done < "$O/$site.txt"
  F=$(tools/uvp.sh -c "import sys; sys.path.insert(0,'tools'); import visitor; print('blur=aa' if visitor.fades('$site', '$f') else '')" 2>/dev/null); n=${#V[@]}
  for ((i=0; i<n; i+=8)); do COLS=1 SIZE=1600x900 SCALE=2 WAIT=5 QUERY=$F VER=$N SPLAT=$N tools/lookp.sh $site "$O/_$site.png" "${V[@]:i:8}" 2>&1 | tail -1 | cut -c1-100
    uv run -q --offline --no-project --python 3.12 --with pillow python -c "
import sys; from PIL import Image; Image.MAX_IMAGE_PIXELS=None; im=Image.open('$O/_$site.png').convert('RGB'); k=$(( n-i<8 ? n-i : 8 )); h=im.height//k
for j in range(k): im.crop((0,j*h,im.width,(j+1)*h)).save(f'$O/all/${site}_{$i+j:02d}.jpg',quality=92)"; done; rm -f "$O/_$site.png"; echo "$site: $n pictures"
done
bash near/far/wait.sh 10 uv run -q --offline --no-project --python 3.12 --with torch --with torchvision --with numpy --with numba --with opencv-python-headless --with pillow python tools/detect_dir.py "$O/all" "$O/found.jpg"

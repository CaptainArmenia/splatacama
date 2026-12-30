#!/bin/bash
# thin_light.sh <scene> <site> <version>   the phone's and headset's file of a finished shore scene thinned again from shore/<scene>/_s_light.splat, as shore_rocks.py's step `thin` does it, without touching the computer's file. Waits its turn; 15 to 20 minutes
cd ~/datasets/pircas-work; s=$1; N=env2/app/$2_land_$3; D=shore/$s; T=$D/_light_new.splat; read reach total keep < <(python3 - "$s" <<'P'
import json,sys; q=json.load(open('scenes.json'))[sys.argv[1]].get('shore',{}); print(q.get('reach',450), q.get('light_total',1000000), q.get('keep','') or '-')
P
); [ "$keep" = "-" ] && keep=; lone=; room=0; [ -s $D/lone_light.splat ] && { lone=1; room=$(($(stat -f %z $D/lone_light.splat) / 32)); }
bash near/far/wait.sh 10 tools/uvp.sh tools/near_keep.py $s $D/_s_light.splat $T --total $((total - room)) --land $3 --far $((reach + 10)) --pic $D/thin_light.jpg $keep || { echo "thinning failed: $?"; exit 1; }
[ -n "$lone" ] && { tools/uvp.sh near/far/lone_swap.py $T $D/lone.splat,$D/lone_light.splat $D/lone_light.splat $T --most $total --whole $D/_s_light.splat | tail -1; tools/uvp.sh near/far/lonefoam.py $s --within .5 $T | cut -c1-200; }
tools/uvp.sh tools/sky_crumbs.py $s $T $T --land $3 --pic $D/crumbs_light.jpg | tail -2; [ -f near/$2/t/views.npz ] && tools/uvp.sh tools/near_crumbs.py $s $T $T --tiles near/$2/t --pic $D/near_crumbs_light.jpg | tail -2
tools/uvp.sh tools/light_crumbs.py $s $N.splat $T $T --land $3 --pic $D/light_crumbs.jpg | tail -2; [ -f ${N}_light.splat ] && cp -c ${N}_light.splat $D/_light_before.splat; mv $T ${N}_light.splat; echo "${N}_light.splat: $(($(stat -f %z ${N}_light.splat) / 32)) splats"

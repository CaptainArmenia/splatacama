#!/bin/bash
# thin_rest.sh <scene> <site> <version>   what follows the thinning of the phone's file, as shore_rocks.py does it, by hand and beside the queue: small rocks whole again, surf off them, crumbs in the sky, near the middle, and those only the phone's file has. Two or three minutes, 3 GB
cd ~/datasets/pircas-work; s=$1; N=env2/app/$2_land_$3; D=shore/$s; T=$D/_light_new.splat; cp -c ${N}_light.splat $T; cp -c ${N}_light.splat $D/_light_before.splat
if [ -s $D/lone_light.splat ]; then tools/uvp.sh near/far/lone_swap.py $T $D/lone.splat,$D/lone_light.splat $D/lone_light.splat $T --most 1000000 --whole $D/_s_light.splat | tail -1; tools/uvp.sh near/far/lonefoam.py $s --within .5 $T | cut -c1-200; fi
tools/uvp.sh tools/sky_crumbs.py $s $T $T --land $3 --pic $D/crumbs_light.jpg | tail -2; [ -f near/$2/t/views.npz ] && tools/uvp.sh tools/near_crumbs.py $s $T $T --tiles near/$2/t --pic $D/near_crumbs_light.jpg | tail -2
tools/uvp.sh tools/light_crumbs.py $s $N.splat $T $T --land $3 --pic $D/light_crumbs.jpg | tail -2; mv $T ${N}_light.splat; echo "${N}_light.splat: $(($(stat -f %z ${N}_light.splat) / 32)) splats"

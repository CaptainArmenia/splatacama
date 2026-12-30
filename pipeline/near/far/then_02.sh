#!/bin/bash
# then_02.sh <new version>     what Las Pircas alone needs, between `better` and the search for scraps (scenes.json, shore.then): two houses of the village that the far training lost (village_02.sh), then the hut, the boat and the gates beside the pirca (hut_02.sh)
set -eo pipefail; cd ~/datasets/pircas-work; D=${D:-shore/pirca2-02-c3}; bash near/far/village_02.sh "$@"; NOVEIL=1 bash near/far/hut_02.sh $D/_s.splat $D/_s_light.splat $D/_s.splat $D/_s_light.splat

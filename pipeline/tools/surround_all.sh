#!/bin/zsh
# Surroundings from the photos, all steps for one scene, or from a step on.
#
# usage: tools/surround_all.sh <scene id> <site id> <name> [from] [export options]
#   e.g. tools/surround_all.sh pirca2-06-c3 pirca2-06 pirca2-06_land_v1 surface
# from: stereo | points | heights | surface | layout | paint | finish | above | grain | horizon | export | air | pack | check  (default: stereo)
# After it: the near ground (tools/near_ground.py). SCENE_PLAYBOOK.md has the whole way from photos to the live app, and what each step is there for.
#
# Writes env2/<scene id> (the measurements, about 35 MB a photo), env2/app (what the app loads) and the site's
# `surroundings` entry in the app's landmarks.json (APP, default ~/repos/splatacama-surroundings).
# The last steps look at the page itself (PAGE, default http://localhost:3060, the app run with NEXT_PUBLIC_LOCAL_ASSETS=1):
# which splats stay is decided by comparing it with the photos.
# NEAR="--min-range 14" measures depths from nearer on, where the trained model ends sooner than 20 m from the centre;
# COAST="--level -11" passes options on to surround_coast.py; SKY="--zenith 150,160,175" to surround_sky.py.
# TO=grain stops after that step (default: check). SLIM=1 packs the measurements after `horizon` (or `above`, if that is the last) and drops the photos' depths
# (surround_slim.py): 0.3 GB a scene instead of 1.5 GB or more, but a run from a step before `grain` then has to start at stereo.
# From scenes.json: "sky_from" (folders of other sites photographed the same day, whose sky fills what these photos don't show). The land is bare ground as far out as
# visitors get, and 2 m more (22 m at least), unless the export options say --bare.
# Heavy steps run through tools/capped.sh, one at a time, and wait until enough memory is free. OUT= writes the app's files somewhere else than env2/app; D= works in another folder than env2/<scene id> (tests).
# Two things are marked by eye once per scene, both optional: tracks.json (paths and houses on the satellite picture, see
# surround_sat.py) before `heights`..`finish`, and grain.json (surround_grain.py --find) before `grain`.
setopt pipefail; set -e
cd ${0:A:h}/..
SCENE=$1; SITE=$2; NAME=$3; FROM=${4:-stereo}; D=${D:-env2/$SCENE}; OUT=${OUT:-env2/app}; T=tools/dap/.venv/bin/python; APP=${APP:-$HOME/repos/splatacama-surroundings}
U=(uv run -q --no-project --python 3.12 --with numpy --with scipy --with pillow --with numba)
P=(uv run -q --no-project --with playwright==1.63.0 --with pillow --with numpy --with scipy --with opencv-python-headless python); PAGE=${PAGE:-http://localhost:3060}; EXPORT=(${@:5}); TO=${TO:-check}; CHECK=checks/env2/$SITE; mkdir -p $CHECK
mkdir -p $D checks/env2
STEPS=(stereo points heights surface layout paint finish above grain horizon export air pack check); (( ${STEPS[(Ie)$FROM]} && ${STEPS[(Ie)$TO]} )) || { print "no such step: $FROM, $TO"; exit 1 }
step() { (( ${STEPS[(Ie)$1]} >= ${STEPS[(Ie)$FROM]} && ${STEPS[(Ie)$1]} <= ${STEPS[(Ie)$TO]} )) }
say() { print -r -- "$(date +%H:%M:%S) $*" }
cap() { local r=75; while (( r == 75 )); do r=0; near/far/wait.sh "$@" | sed '/^most memory used/d' || r=$?; done; return $r }          # (in the same queue as the drivers, in order of arrival)
# one pass of the depth measuring: name of its folder, options. Its memory grows with the photos, at full size it reaches the ceiling after some sixty: the memory guard stops it (137) and it goes on with those that are left, as long as each go brings new ones
deep() { local o=$1 r n m=-1; shift; : > $D/$o.log; while :; do r=0; cap 11 $T tools/surround_stereo.py $D "$@" --out $o >> $D/$o.log 2>&1 || r=$?; (( r == 137 )) || return $r; n=$({ ls $D/$o 2>/dev/null || true } | wc -l); (( n > m )) || return 137; m=$n; print "($o: stopped by the memory guard after $((n)) photos, goes on with the rest)"; done }
place() { python3 -c "
import json,sys; d=json.load(open('$APP/src/data/landmarks.json')); d=d if isinstance(d,list) else d['landmarks']; s=next(x for x in d if x['id']=='$SITE'); c=json.load(open('scenes.json'))['$SCENE']; u=s['metersPerUnit']; sun=s.get('sun') or c.get('sun') or {}
print({'unit':10*u,'bare':max(22,round((s.get('view') or {}).get('radius',14)*u+2,1)),'sun':f\"{sun.get('bearing',0)},{sun.get('elevation',50)}\",'sky':' '.join(['--also',','.join(c['sky_from'])]) if c.get('sky_from') else ''}['$1'])" }
[[ -n $SKY ]] || SKY=$(place sky)
light() { $U python tools/splat_light.py $OUT/$NAME.splat $OUT/${NAME}_light.splat $(place unit) | tail -1; python3 tools/surround_app.py $APP $SITE $NAME $OUT }
if step stereo; then
  say depths; [[ -f $D/model_depth.npz ]] || $U --with pycolmap==4.2.0 python tools/surround_prep.py $SCENE $D | tail -2
  # (scenes.json's "level" turns the whole scene level; without it the elevation data and the sea are leant to follow the scene)
  $U python tools/surround_tilt.py $SCENE $D; $U --with rasterio --with opencv-python-headless python tools/surround_dem.py $SCENE $D --first
  deep stereo ${=NEAR}
  deep stereo_geo ${=NEAR} --geo --init stereo --iters 2; rm -rf $D/stereo
  deep stereo_full ${=NEAR} --geo --init stereo_geo --scale 1 --iters 2; rm -rf $D/stereo_geo
fi
if step points; then
  # (the elevation data twice where the photos show the sea's horizon and the scene isn't turned level: it tells how far it leans)
  say points; $U python tools/surround_tilt.py $SCENE $D; $T tools/surround_points.py $D --stereo stereo_full --step 2 | tail -2
  rm -f $D/level.npz; $U --with rasterio --with opencv-python-headless python tools/surround_dem.py $SCENE $D | tail -2
  if $T tools/surround_level.py $D; then [[ ! -f $D/level.npz ]] || $U --with rasterio --with opencv-python-headless python tools/surround_dem.py $SCENE $D | tail -2; else say "no sea horizon to level it by"; fi
  $U --with rasterio --with opencv-python-headless python tools/surround_shore.py $SCENE $D --check $CHECK | tail -2
  # (only a site within some 150 m of the sea has surf near enough to measure)
  $T tools/surround_coast.py $SCENE $D --check $CHECK ${=COAST} || say "no surf near: the satellite's shoreline as it is"
  rm -f $D/open_before.npz; $T tools/surround_open.py $D $CHECK | tail -2
  # (pale sand on a skyline passes for sky there: the depths of several photos know better. Everything after this leaves "sky" out: measuring, painting, training)
  [[ $D != env2/$SCENE ]] || tools/uvp.sh tools/sky_land.py $SCENE --pic $CHECK/sky_land.jpg
  # (and grey-blue houses, a gravel beach with boats, rock in the shade for the sea: a line of sight "to the sea" through them would push all the land in front below it)
  [[ $D != env2/$SCENE ]] || tools/uvp.sh tools/sea_land.py $SCENE --open --pic $CHECK/sea_land.jpg
fi
if step heights; then say heights; $T tools/surround_heights.py $SCENE $D | tail -4; $U python tools/surround_tone.py $SCENE $D | tail -1; fi
if step surface; then
  say surface; $U python tools/surround_model.py $SCENE $D; $T tools/surround_surface.py $D
  # (rocks standing in the sea, from their outlines; by the sea only)
  $U --with opencv-python-headless python tools/surround_stacks.py $D | tail -1
  $U python tools/surround_flat.py $SCENE $D          # (water, and gaps between rocks, marked by eye: scenes.json, "flat" and "close")
  $U python tools/surround_ridge.py $SCENE $D         # (a headland too few photos show to be measured, from one's skyline: "ridge")
fi
if step layout || [[ $FROM == surface ]]; then $T tools/surround_layout.py $D; fi
if step paint; then say colours; $T tools/surround_paint.py $D | tail -1; $U --with rasterio --with opencv-python-headless python tools/surround_sat.py $SCENE $D --check $CHECK | tail -1; fi
if step finish; then say finish; cap 14 $T tools/surround_finish.py $D | grep -v "1/"; $T tools/surround_sky.py $D --check $CHECK ${=SKY} | tail -1; fi
if step above; then say "from above"; $U python tools/surround_top.py $SCENE $D; $T tools/surround_ortho.py $D | tail -1; cap 22 $T tools/surround_above.py $D | tail -1; [[ -z $SLIM || $TO != above ]] || $T tools/surround_slim.py $D --drop; fi
if step grain && [[ -f $D/grain.json ]]; then say grain; $T tools/surround_grain.py $SCENE $D | tail -1; fi
if step horizon; then          # (hills cut off or toothed, sea on hills, burnt water out to the horizon: no photo saw most of it, so the checks against the photos miss it)
  say "the horizon"; mkdir -p $D/before_horizon; if step above || [[ ! -f $D/before_horizon/above.npz ]]; then for f in paint above sky; do cp -c -p -f $D/$f.npz $D/before_horizon/; done; fi
  $T tools/surround_mesh.py $D | tail -1; $T tools/surround_sky.py $D --check $CHECK ${=SKY} | tail -1; $T tools/surround_horizon.py $D --sun $(place sun) --check $CHECK/far.jpg 2>/dev/null | tail -2
  [[ -z $SLIM ]] || $T tools/surround_slim.py $D --drop
fi
if step export; then
  [[ " $EXPORT " == *" --bare "* ]] || EXPORT+=(--bare $(place bare))
  out() { $U python tools/surround_export.py $SCENE $D $NAME $OUT $@ | grep -E "photos want|k in all" | sed 's/.*things; //' | cut -c1-200; python3 tools/surround_app.py $APP $SITE $NAME $OUT }
  if curl -sf -o /dev/null $PAGE/scene/$SITE; then
    say "every splat that could stay, for the photos to choose from"; out --all $EXPORT
    $P tools/surround_judge.py $PAGE $SITE $D --check $CHECK
  else say "no page at $PAGE: the splats are chosen by rule, not by the photos"; rm -f $D/judge.npz; fi
  say export; out $EXPORT
  [[ " $EXPORT " == *" --land "* ]] || light          # (the lighter file, for phones and headsets)
fi
if step air; then          # (floaters: what hangs where the photos looked through. The trained model hides it from its own photos; a visitor who walks aside sees it)
  say floaters; n=$($U python -c "import numpy as np; print(len(np.load('$D/cameras.npz', allow_pickle=True)['names']))"); have=($D/near1/*.npz(N))
  if (( $#have < n )); then deep near0 --min-range 0; deep near1 --min-range 0 --geo --init near0 --iters 2; rm -rf $D/near0; fi
  cp -c -f $OUT/$NAME.splat $D/with_floaters.splat; tools/uvp.sh tools/surround_air.py $SCENE $D/with_floaters.splat $OUT/$NAME.splat | tail -3; light
fi
if step pack; then          # (what the app loads fast; over 2 million splats a computer needs the tree in the file, too)
  say "the app's files"; export REPO=${REPO:-$HOME/repos/splatacama-cliff}; big=; (( $(stat -f %z $OUT/$NAME.splat) / 32 > 2000000 )) && big=--tree
  node tools/prepare_splat.mjs $OUT/$NAME.splat $OUT/$NAME.psplat $big | tail -1; node tools/prepare_splat.mjs $OUT/${NAME}_light.splat $OUT/${NAME}_light.psplat | tail -1; node tools/prepare_splat.mjs $OUT/${NAME}_light.splat $OUT/${NAME}_light_tree.psplat --tree | tail -1
fi
if step check && curl -sf -o /dev/null $PAGE/scene/$SITE; then
  say "against the photos"; $P tools/surround_check.py $PAGE $SITE $D $CHECK/check.jpg
  say "from the lowest places a visitor can reach"; $P tools/surround_low.py $PAGE $SITE $APP $OUT $CHECK/low.jpg
fi
say "done. Look all round at the horizon (_all_sites/hz.py), from eye height at the edge of the visitor's circle and from the farthest zoom; then the near ground: tools/near_ground.py $SCENE --new <version>"

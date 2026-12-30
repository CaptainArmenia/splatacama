#!/bin/bash
# near_stereo.sh <scene>:<metres> ...   depths of the photos taken within that many metres of the scene's centre, the site itself included (--min-range 0), at half the photos' size,
# into env2/<scene>/near_a. Photos already measured are left. For near_seeds.py. Waits its turn if another heavy run is going; stopped for memory (tools/capped.sh), it goes on a minute later
# with the photos that are left, as often as each try brings some more. 40 photos at a time, so that what someone waits for (FIRST=1) gets in between; it queues like near/far/wait.sh. Ends with an error if any photo has no depth: Ña María's trial (26 Dec 2026) was made from 24 of 102 photos, unnoticed.
cd "$(dirname "$0")/.."; T=tools/dap/.venv/bin/python; bad=0; turns=${TMPDIR:-/tmp}/pircas_capped.turns; mkdir -p "$turns"; me=$turns/$$; touch "$me"; [ -n "$RANK" ] && touch -t "$(date -r $((86400 * (2 + RANK))) +%Y%m%d%H%M.%S)" "$me"; [ -n "$FIRST" ] && touch -t 197001020000 "$me"; trap 'rm -f "$me"' EXIT
turn() { while :; do local f p first=1; for f in "$turns"/*; do p=${f##*/}; [ "$p" = $$ ] && continue; if kill -0 "$p" 2>/dev/null; then [ "$f" -ot "$me" ] && first=0; else rm -f "$f"; fi; done; [ $first = 1 ] && return; sleep 8; done; }
for q in "$@"; do s=${q%%:*}; m=${q##*:}; D=env2/$s; mkdir -p $D/near_a; rm -f $D/near_a/*.part; t=$(date +%s); stuck=0; r=0
  left() { $T -c "
import numpy as np,os; z=np.load('$D/cameras.npz',allow_pickle=True); c=z['C']; print(','.join(str(i) for i in np.flatnonzero(np.hypot(c[:,0],c[:,1])<$m) if ('$ONLY' and str(z['names'][i])[4:8] in '$ONLY') or (not '$ONLY' and not os.path.exists('$D/near_a/'+str(z['names'][i])+'.npz'))))"; }
  P=$(left); [ -z "$P" ] && { echo "$s: all measured"; continue; }
  while [ -n "$P" ] && [ $stuck -lt 4 ]; do
    turn; B=$P; [ -z "$ONLY" ] && B=$(echo $P | cut -d, -f1-40)
    had=$(ls $D/near_a | wc -l); tools/capped.sh 11 $T tools/surround_stereo.py $D --photos $B --min-range 0 --max-range ${NEAR:-26} --scale 1 --iters 4 --out near_a > $D/near_a.log 2>&1; r=$?
    [ $r = 75 ] && { sleep 5; continue; }
    [ $r = 0 ] && [ -n "$ONLY" ] && { P=; break; }
    P=$(left); [ -z "$P" ] && break; [ $r = 0 ] && [ -z "$ONLY" ] && [ $(ls $D/near_a | wc -l) -gt $had ] && { stuck=0; continue; }
    [ $r = 0 ] && [ $(grep -c "skipped: nothing to match" $D/near_a.log) = $(echo $P | tr ',' '\n' | wc -l) ] && { echo "$s: without a partner, so without a depth: $(grep "skipped: nothing to match" $D/near_a.log | cut -d' ' -f1 | tr '\n' ' ')"; grep "skipped: nothing to match" $D/near_a.log | cut -d' ' -f1 > $D/near_alone.txt; P=; break; }          # (a single photo from high up, straight down: no other one shows the same from beside it)
    [ $(ls $D/near_a | wc -l) -gt $had ] && stuck=0 || stuck=$((stuck + 1)); echo "$s: stopped (exit $r, $(tail -1 $D/near_a.log | cut -c1-90)); $(echo $P | tr ',' '\n' | wc -l | tr -d ' ') photos left, on in a minute"; sleep 60
  done
  echo "$s: $(ls $D/near_a | wc -l | tr -d ' ') photos measured, $(( $(date +%s) - t )) s (exit $r), $(tail -1 $D/near_a.log)"
  [ -z "$P" ] || { echo "$s: PHOTOS WITHOUT A DEPTH: $(echo $P | tr ',' '\n' | wc -l | tr -d ' ')"; bad=1; }
done
exit $bad

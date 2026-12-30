#!/bin/bash
# wait.sh <GB> <command> ...   tools/capped.sh, asking again every 10 s while another heavy run is going or memory is short (up to 90 minutes). Who has waited longest goes first: the same tickets as Run in tools/near_ground.py; FIRST=1: before everyone else; RANK=1, RANK=2, ...: in that order, before those without a rank
cd ~/datasets/pircas-work; d=${TMPDIR:-/tmp}/pircas_capped.turns; mkdir -p "$d"; me=$d/$$; touch "$me"; [ -n "$RANK" ] && touch -t "$(date -r $((86400 * (2 + RANK))) +%Y%m%d%H%M.%S)" "$me"; [ -n "$FIRST" ] && touch -t 197001020000 "$me"; trap 'rm -f "$me"' EXIT
for i in $(seq 1 540); do
  first=1; for f in "$d"/*; do p=${f##*/}; [ "$p" = $$ ] && continue; if kill -0 "$p" 2>/dev/null; then [ "$f" -ot "$me" ] && first=0; else rm -f "$f"; fi; done
  if [ $first = 1 ]; then tools/capped.sh "$@"; c=$?; [ $c = 75 ] || exit $c; fi; sleep 10
done; exit 75

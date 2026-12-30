#!/bin/bash
# capped.sh <GB> <command> ...   runs one heavy command with a ceiling on its memory. 2026-12-26: two depth runs at once took 57 GB of this 48 GB Mac and it crashed.
# Refuses to start if another capped run is going, or if less than <GB> + 8 GB is free. Every second: stops the command if it (with its children) passes <GB>, if the
# system has under 15% free, or if swap has grown by 3 GB. PyTorch on the graphics chip gets the same ceiling, so that it gives an error by itself.
GB=$1; shift; LOCK=${TMPDIR:-/tmp}/pircas_capped.pid; swap() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9]+).*/\1/'; }; free() { memory_pressure -Q | tail -1 | grep -o '[0-9]*'; }; total=$(($(sysctl -n hw.memsize) / 1073741824))
# The system holds the lock until this script ends, however it ends. (Until 2026-12-27 the file below was looked for here and written further down: two runs that began in the same instant both went on)
exec 9>>"$LOCK.held"; perl -e 'use Fcntl ":flock"; open(my $f, ">>&=", 9) or exit 1; exit(flock($f, LOCK_EX | LOCK_NB) ? 0 : 1)' || { echo "another heavy run is going (process $(cat "$LOCK" 2>/dev/null)): not started"; exit 75; }
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2>/dev/null; then echo "another heavy run is going (process $(cat "$LOCK")): not started"; exit 75; fi
have=$(($(free) * total / 100)); if [ $have -lt $((GB + 8)) ]; then echo "only $have GB free, this wants $GB + 8 to spare: not started"; exit 75; fi
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=$(echo "scale=3; $GB / ($total * 0.75)" | bc) PYTORCH_MPS_LOW_WATERMARK_RATIO=0
echo $$ > "$LOCK"; trap 'rm -f "$LOCK"' EXIT; s0=$(swap); nice "$@" 9>&- & P=$!; top_=0
tree() { local q; echo "$1"; for q in $(pgrep -P "$1"); do tree "$q"; done; }
while kill -0 $P 2>/dev/null; do
  ids=$(tree $P); a=(); for i in $ids; do a+=(-pid "$i"); done; mb=$(top -l 1 -stats mem "${a[@]}" 2>/dev/null | tail -n +13 | awk '{m=$1; v=m+0; if (m ~ /G/) v*=1024; if (m ~ /K/) v/=1024; t+=v} END {print int(t)}'); [ "${mb:-0}" -gt $top_ ] && top_=$mb
  why=; [ "${mb:-0}" -gt $((GB * 1024)) ] && why="it uses $mb MB"; [ "$(free)" -lt 15 ] && why="the system is nearly out of memory"; [ $(($(swap) - s0)) -gt 3000 ] && why="the system has begun to swap"
  if [ -n "$why" ]; then echo "STOPPED: $why"; kill -9 $ids 2>/dev/null; wait $P 2>/dev/null; exit 137; fi; sleep 1
done
wait $P; r=$?; echo "most memory used: $top_ MB"; exit $r

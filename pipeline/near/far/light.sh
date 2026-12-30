#!/bin/bash
# light.sh <GB> <command> ...   lighter processor work beside the queue (not on the graphics chip): starts only with 55 % of the memory free, and stops the command when it passes <GB>, when less than 30 % is free or when swap grew by 2 GB. One at a time. OK=50 before it: a job of up to 7 GB may start with 50 % free (it's still stopped at 30)
cd ~/datasets/pircas-work; GB=$1; shift; L=${TMPDIR:-/tmp}/pircas_light.pid; free() { memory_pressure -Q | tail -1 | grep -o '[0-9]*%' | tr -d %; }; swap() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9]+).*/\1/'; }
[ -f "$L" ] && kill -0 "$(cat "$L")" 2>/dev/null && { echo "another light one is going"; exit 75; }; [ "$(free)" -ge "$([ "$GB" -le 7 ] && echo ${OK:-55} || echo 55)" ] || { echo "only $(free) % free: not started"; exit 75; }
echo $$ > "$L"; trap 'rm -f "$L"' EXIT; s0=$(swap); nice -n 8 "$@" & P=$!; top_=0; low=100; tree() { local q; echo "$1"; for q in $(pgrep -P "$1"); do tree "$q"; done; }
while kill -0 $P 2>/dev/null; do
  ids=$(tree $P); mb=$(ps -o rss= -p "$(echo $ids | tr ' ' ',')" 2>/dev/null | awk '{t+=$1} END {print int(t/1024)}'); [ "${mb:-0}" -gt $top_ ] && top_=$mb; f=$(free); [ "$f" -lt $low ] && low=$f; why=
  [ "${mb:-0}" -gt $((GB * 1024)) ] && why="it uses $mb MB"; [ "$f" -lt 30 ] && why="only $f % free"; [ $(($(swap) - s0)) -gt 2000 ] && why="swap grows"
  if [ -n "$why" ]; then echo "STOPPED: $why"; kill -9 $ids 2>/dev/null; wait $P 2>/dev/null; exit 137; fi; sleep 1
done
wait $P; r=$?; echo "(light: $top_ MB, least free $low %)"; exit $r

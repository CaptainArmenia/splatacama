#!/bin/bash
# hold.sh "<pgrep pattern>"   keeps everyone without FIRST=1 waiting for the graphics chip as long as a command like that runs, also between its heavy steps (else the depths of another scene take the slot there, 40 photos at a time)
d=${TMPDIR:-/tmp}/pircas_capped.turns; mkdir -p "$d"; me=$d/$$; touch -t 197001030000 "$me"; trap 'rm -f "$me"' EXIT
while pgrep -f "$1" | grep -vx "$$" | grep -vx "$PPID" | grep -q .; do sleep 3; done; echo "$(date +%H:%M:%S) let go"

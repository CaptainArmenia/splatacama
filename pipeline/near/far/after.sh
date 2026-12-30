#!/bin/bash
# after.sh <pattern of a running command> <command> ...   waits until no process matches the pattern (its driver has ended), then runs the command
p=$1; shift; while pgrep -f "$p" | grep -qv "^$$\$"; do n=0; for q in $(pgrep -f "$p"); do [ $q = $$ ] || ps -o command= -p $q | grep -q "after.sh" || n=1; done; [ $n = 0 ] && break; sleep 5; done; exec "$@"

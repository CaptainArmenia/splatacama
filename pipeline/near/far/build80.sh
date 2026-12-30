#!/bin/bash
# build80.sh   the local app (~/repos/splatacama-cliff, served on port 3080) built beside the queue: about 20 s and 6 GB; starts only with half of the memory free and stops when less than 30 % is left. Restart the server afterwards. DIR=<another folder>; ONLINE=1: with the files from the bucket, as Vercel builds it
free() { memory_pressure -Q | tail -1 | grep -o '[0-9]*%' | tr -d %; }
[ "$(free)" -ge 50 ] || { echo "only $(free) % free: not started"; exit 75; }
cd "${DIR:-$HOME/repos/splatacama-cliff}" || exit 1; export PATH="$PWD/node_modules/.bin:$PATH" CIRCLE_NODE_TOTAL=3; [ -n "$ONLINE" ] || export NEXT_PUBLIC_LOCAL_ASSETS=1
L=${TMPDIR:-/tmp}/build80.log; nice -n 8 next build > $L 2>&1 & b=$!; low=100
while kill -0 $b 2>/dev/null; do f=$(free); [ "$f" -lt $low ] && low=$f; [ "$f" -lt 30 ] && { echo "under 30 % free: stopped"; kill $b; break; }; sleep 1; done
wait $b; c=$?; tail -14 $L; echo "least memory free: $low %, exit $c"; exit $c

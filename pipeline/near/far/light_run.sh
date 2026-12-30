#!/bin/bash
# light_run.sh <file with the output of a driver's --dry> [first line's pattern]   runs those commands one after another beside the queue, each under near/far/light.sh instead of tools/capped.sh: for steps that only want the processor and up to about 7 GB (shore_rocks.py: mask to preview). Stops at the first that fails. Not for depths, training, image models, thinning
cd ~/datasets/pircas-work; on=${2:+no}; while IFS= read -r l; do
  case "$l" in "  "*) ;; *) echo "$l"; continue;; esac; l=${l#  }; [ "$on" = no ] && { [[ "$l" == *"$2"* ]] && on= || continue; }
  c=$(echo "$l" | sed -E 's#tools/capped.sh ([0-9]+) caffeinate -i -s#bash near/far/light.sh \1#'); case "$c" in "bash near/far/light.sh"*) ;; *) c="bash near/far/light.sh 8 $c";; esac
  echo "$(date +%H:%M:%S) $c" | cut -c1-200; for t in 1 2 3 4 5 6 7 8 9 10 11 12; do bash -c "$c"; r=$?; [ $r = 75 ] || break; sleep 15; done; [ $r = 0 ] || { echo "FAILED ($r): $c"; exit $r; }
done < "$1"; echo "$(date +%H:%M:%S) all done"

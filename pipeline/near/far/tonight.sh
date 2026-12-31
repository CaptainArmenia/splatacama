#!/bin/bash
# tonight.sh <command> ...   runs it in the coming night, when nobody uses the computer: from FROM=0 o'clock on, as soon as no key or mouse was touched for AWAY=20 minutes, at LATEST=3 o'clock in any case, and only on mains (on battery it waits on, until 8). Start it as a background task: caffeinate -i -s bash near/far/tonight.sh ...
idle() { ioreg -c IOHIDSystem | awk '/HIDIdleTime/ {print int($NF/1000000000); exit}'; }
echo "[$(date +%H:%M)] waits for the night"
while :; do h=$((10#$(date +%H))); if [ $h -ge "${FROM:-0}" ] && [ $h -lt 8 ] && pmset -g batt | grep -q "AC Power"; then [ $h -ge "${LATEST:-3}" ] && break; [ "$(idle)" -ge $((60 * ${AWAY:-20})) ] && break; fi; sleep 60; done
echo "[$(date +%H:%M)] starts, $(($(idle) / 60)) min after the last key or mouse"; "$@"

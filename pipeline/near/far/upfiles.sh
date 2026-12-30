#!/bin/bash
# upfiles.sh <version name, e.g. meteorito_land_v11> ...   uploads (DRY=1: only says what it would do; J=another landmarks.json) every file of that name that landmarks.json in the app's folder names, and nothing else
cd ~/datasets/pircas-work; J=${J:-~/repos/splatacama-cliff/src/data/landmarks.json}; F=(); for n in "$@"; do while read -r f; do [ -f "env2/app/$f" ] && F+=("env2/app/$f") || echo "MISSING $f"; done < <(grep -o "\"${n}_[^\"]*\"\|\"$n\.[^\"]*\"" $J | tr -d '"' | sort -u); done
echo "${#F[@]} files, $(cat "${F[@]}" | wc -c | awk '{printf "%.1f MB",$1/1e6}')"; uv run tools/upload_r2.py "${F[@]}" ${DRY:+--dry-run} 2>&1 | cut -c1-160

#!/bin/bash
# surround_far_depth.sh <jobs.json>   depths for surround_far.py, one photo's upper part after another, under a ceiling of 10 GB (tools/capped.sh). LONG=2016 for finer ones (whole photos at 2016 take 28 GB: never)
cd "$(dirname "$0")/.."
MANY=$1 LONG=${LONG:-1512} DA3=$PWD/tools/ext/depth-anything-3 tools/capped.sh 10 uv run -q --no-project --python 3.12 --with torch==2.7.1 --with torchvision==0.22.1 --with einops --with safetensors --with omegaconf --with addict --with "numpy<2" --with pillow --with opencv-python-headless --with huggingface_hub --with scipy python tools/mono_depth.py 2>&1 | grep -v "keys\|WARN" | cut -c1-140

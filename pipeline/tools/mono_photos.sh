#!/bin/bash
# mono_photos.sh <scene> <photo numbers, comma>   the depth model (mono_depth.py: Depth Anything 3, DA3MONO-LARGE) on whole photos, 1190 pixels wide, into env2/<scene>/mono/<photo>.npz, for near_mono.py. Photos done
# already are left. 7.3 GB on the graphics chip, 1.5 s a photo: through tools/capped.sh 10
set -e; cd "$(dirname "$0")/.."; D=env2/$1; mkdir -p "$D/mono"; J=$D/mono/jobs.json
tools/uvp.sh - "$D" "$2" "$J" <<'P'
import json, os, sys, numpy as np
D, L, J = sys.argv[1:]; c = np.load(f"{D}/cameras.npz", allow_pickle=True); by = {str(n)[4:8]: str(n) for n in c["names"]}; jobs = [[f"{D}/mono/{by[q][:-4]}.npz", os.path.join(str(c["photos"]), by[q]), "0,0,1,1"] for q in L.split(",") if q]; jobs = [q for q in jobs if not os.path.exists(q[0])]; json.dump(jobs, open(J, "w")); print(len(jobs), "photos to do")
P
[ "$(cat "$J")" = "[]" ] && exit 0
export DA3=$PWD/tools/ext/depth-anything-3 MANY=$J LONG=1190
exec uv run -q --offline --no-project --python 3.12 --with torch==2.7.1 --with torchvision==0.22.1 --with einops --with safetensors --with omegaconf --with addict --with "numpy<2" --with pillow --with opencv-python-headless --with huggingface_hub --with scipy python tools/mono_depth.py

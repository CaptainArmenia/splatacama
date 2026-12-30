#!/bin/bash
# mono_piece.sh <scene> <photo number> <left,top,right,bottom as shares of the photo> <a name for the piece>   the depth model (mono_depth.py) on one piece of one photo, as large as the graphics chip's memory allows
# (850,000 pixels at once), into env2/<scene>/mono/<photo>_<name>.npz, for one_depth.py --mono. For a thing that only this photo shows: a far rock's foot, a gully. Take the thing with a wide rim of measured ground round it, or nothing ties its depth to metres.
# 5 to 7 GB, some 10 s once it is its turn; FIRST=1 before it: next in line
set -e; cd "$(dirname "$0")/.."; D=env2/$1; mkdir -p "$D/mono"; J=$D/mono/piece_$2_$4.json
LONG=$(tools/uvp.sh - "$D" "$2" "$3" "$4" "$J" <<'P'
import json, math, os, sys, cv2, numpy as np
D, q, box, name, J = sys.argv[1:]; c = np.load(f"{D}/cameras.npz", allow_pickle=True); n = next(str(n) for n in c["names"] if str(n)[4:8] == q); f = os.path.join(str(c["photos"]), n); h, w = cv2.imread(f, cv2.IMREAD_REDUCED_GRAYSCALE_8).shape[:2]; x0, y0, x1, y1 = map(float, box.split(",")); r = max((x1 - x0) * w, (y1 - y0) * h) / min((x1 - x0) * w, (y1 - y0) * h)
json.dump([[f"{D}/mono/{n[:-4]}_{name}.npz", f, box]], open(J, "w")); print(int(min(1190, math.sqrt(850000 * r)) // 14 * 14))
P
)
export DA3=$PWD/tools/ext/depth-anything-3 MANY=$J LONG; echo "photo $2, piece $3, $LONG pixels long"
bash near/far/wait.sh 9 uv run -q --offline --no-project --python 3.12 --with torch==2.7.1 --with torchvision==0.22.1 --with einops --with safetensors --with omegaconf --with addict --with "numpy<2" --with pillow --with opencv-python-headless --with huggingface_hub --with scipy python tools/mono_depth.py 2>&1 | grep -v "keys\|WARN\|not started" | cut -c1-200
rm -f "$J"; ls -la "$D/mono/" | grep "$2_$4" | awk '{print $5,$8,$9}'

#!/bin/bash
# lookp.sh <site> <out.jpg> <view> ...   look.py with the Playwright version that fits the installed browser (VER, SPLAT, LIGHT, COLS as there)
cd "$(dirname "$0")/.." && exec uv run -q --offline --no-project --python 3.12 --with playwright==1.63.0 --with pillow --with numpy python tools/look.py "$@"

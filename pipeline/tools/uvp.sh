#!/bin/bash
# uvp.sh <script.py> ...   python with what the pipeline's tools need (light runs; heavy ones: tools/capped.sh <GB> tools/uvp.sh ...)
exec uv run -q --offline --no-project --python 3.12 --with numpy --with scipy --with pillow --with numba --with opencv-python-headless python "$@"

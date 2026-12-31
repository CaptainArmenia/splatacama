#!/bin/bash
# browser.sh <check_*.py> ...   python with a browser to steer, for the checks in this folder (tools/uvp.sh is for the scripts that only work with numbers)
exec uv run -q --offline --no-project --python 3.12 --with playwright==1.63.0 --with numpy --with pillow --with opencv-python-headless --with scipy --with numba python "$@"

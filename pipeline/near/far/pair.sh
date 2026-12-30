#!/bin/bash
cd ~/datasets/pircas-work && exec uv run -q --offline --no-project --python 3.12 --with playwright==1.63.0 --with pillow --with numpy --with scipy --with opencv-python-headless python near/far/pair.py "$@"

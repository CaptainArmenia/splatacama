"""The old name of far_ground.py (until 29 Dec 2026 it was held to be for scenes by the sea only). Scripts that call it still work."""
import os, runpy, sys
if __name__ == "__main__": p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "far_ground.py"); sys.argv[0] = p; runpy.run_path(p, run_name="__main__")

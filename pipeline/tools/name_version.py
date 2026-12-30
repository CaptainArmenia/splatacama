"""name_version.py <site> <trial, e.g. s5> <final, e.g. v11> [--dry]
Gives a trial version its final name: every file env2/app/<site>_land_<trial>* is cloned (no space taken, and a later trial run that writes the old file leaves the clone alone) to a name with <final> in it. Refuses if any such file is there already: a live file never changes,
because visitors' browsers keep it for a year. Copies called ..._before... stay behind. The app's own files (.psplat) are left out: pack them afterwards (shore_rocks.py or near_ground.py, --from pack)."""
import glob, os, re, subprocess, sys
site, trial, final = sys.argv[1:4]; A = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../env2/app"); files = sorted(f for f in glob.glob(f"{A}/{site}_land_{trial}[._]*") if not f.endswith(".psplat") and "_before" not in os.path.basename(f)); there = glob.glob(f"{A}/{site}_land_{final}[._]*")
if not re.fullmatch(r"v\d+", final): sys.exit(f"{final}: a final name is v and a number")
if not files: sys.exit(f"nothing named {site}_land_{trial}")
if there: sys.exit(f"{final} is taken: {', '.join(os.path.basename(f) for f in there[:4])} ...")
for f in files:
    to = os.path.join(A, os.path.basename(f).replace(f"_land_{trial}", f"_land_{final}", 1)); print(f"{os.path.basename(f)} -> {os.path.basename(to)}")
    if "--dry" not in sys.argv: subprocess.run(["cp", "-c", f, to], check=True)

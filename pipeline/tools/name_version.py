"""name_version.py <site> <trial, e.g. s5> <final, e.g. v11> [--dry]
Gives a trial version its final name: every file env2/app/<site>_land_<trial>* is cloned (no space taken, and a later trial run that writes the old file leaves the clone alone) to a name with <final> in it. Refuses if any such file is there already: a live file never changes,
because visitors' browsers keep it for a year. Copies called ..._before... stay behind. The version's .json names its own pictures afterwards, not those of the trial or the older version they were
made from (near_middle.py and near_rim.py read them there; until 30 Dec 2026 deleting a scene's trial files would have broken its next repair). The app's own files (.psplat) are left out: pack them afterwards (shore_rocks.py or near_ground.py, --from pack)."""
import glob, json, os, re, subprocess, sys
site, trial, final = sys.argv[1:4]; A = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../env2/app"); files = sorted(f for f in glob.glob(f"{A}/{site}_land_{trial}[._]*") if not f.endswith(".psplat") and "_before" not in os.path.basename(f)); there = glob.glob(f"{A}/{site}_land_{final}[._]*")
if not re.fullmatch(r"v\d+", final): sys.exit(f"{final}: a final name is v and a number")
if not files: sys.exit(f"nothing named {site}_land_{trial}")
if there: sys.exit(f"{final} is taken: {', '.join(os.path.basename(f) for f in there[:4])} ...")
for f in files:
    to = os.path.join(A, os.path.basename(f).replace(f"_land_{trial}", f"_land_{final}", 1)); print(f"{os.path.basename(f)} -> {os.path.basename(to)}")
    if "--dry" not in sys.argv: subprocess.run(["cp", "-c", f, to], check=True)
j = os.path.join(A, f"{site}_land_{final}.json")
if os.path.exists(j) and "--dry" not in sys.argv:
    own = lambda m: f'"{site}_land_{final}_{m.group(1)}"' if os.path.exists(os.path.join(A, f"{site}_land_{final}_{m.group(1)}")) else m.group(0)
    with open(j + ".new", "w") as f: f.write(re.sub(r'"[\w-]+_land_[a-z0-9]+_((?:land|land_4k|middle|grain|above|above_4k|sky|sky_2k)\.(?:webp|bin))"', own, open(j).read()))
    json.load(open(j + ".new")); os.replace(j + ".new", j)

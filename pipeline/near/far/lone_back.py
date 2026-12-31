"""lone_back.py <scene> <before.splat> <file.splat> <out.splat> [--cap 1000000] [--lone shore/<scene>/lone_light.splat]   the small rocks in the sea (shore_lone.py) as they were before the learning
They are shells of small cubes, 40 to 80 m off, a few pixels each in few views: the learning thins them and leaves small holes, through which one sees the water behind (Pirca del Rubio Mugre: 6 of 35 rocks with holes before, 20 after). Nothing about them has to be learned.
So whatever lies within 12 cm of one of their splats goes, and what lay there before comes back; rocks that weren't in the file before don't come. For the limit every other place gives up the same share of its smallest (least.py). near/far/lonefull.py measures them. A few seconds, 2 GB."""
import argparse, os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools")); import numpy as np, visitor
from least import least
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "before", "file", "out")]; ap.add_argument("--cap", type=int, default=0); ap.add_argument("--lone"); ap.add_argument("--room", type=float, default=.12); a = ap.parse_args(); L = a.lone or f"{visitor.WORK}/shore/{a.scene}/lone_light.splat"
if not os.path.exists(L) or not os.path.getsize(L): print("no small rocks in the sea here"); sys.exit()
T = cKDTree(visitor.load(a.scene, L)["enu"]); g0, g1 = visitor.load(a.scene, a.before), visitor.load(a.scene, a.file); i0, i1 = (T.query(g["enu"], distance_upper_bound=a.room)[0] < a.room for g in (g0, g1)); b, e = np.concatenate([g1["b"][~i1], g0["b"][i0]]), np.concatenate([g1["enu"][~i1], g0["enu"][i0]]); new = np.arange(len(b)) >= (~i1).sum(); over = max(len(b) - a.cap, 0) if a.cap else 0
if over: z = np.sort(b[:, 12:24].copy().view("<f4"), 1); b = b[~least(e, z[:, 1] * z[:, 2] * b[:, 27], over, new)]
b.tofile(a.out + ".new"); os.replace(a.out + ".new", a.out); print(f"small rocks in the sea: {i0.sum():,} splats from before instead of {i1.sum():,}" + (f", {over:,} others out for the limit" if over else "") + f" -> {len(b):,}: {a.out}")

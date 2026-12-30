"""cutbox.py <in.splat> <out.splat> "<e0,e1,n0,n1,u0,u1>" ["<another box>" ...] --scene <scene> [--dry]   takes every splat whose middle lies in one of the boxes (site metres: east, north, up) out of a finished file. For scraps that hide behind something small and far (a road sign's edge laid down behind the hut it stands in front of): no photo sees them there, so the training never corrects them. LOOK at the place in the page before and after, and do the phone's file too. In and out may be the same file: the old one is kept beside it as .before_cutbox"""
import argparse, os, shutil, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools")); import numpy as np, visitor
ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("boxes", nargs="+"); ap.add_argument("--scene", required=True); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
X = visitor.load(a.scene, a.inp); e = X["enu"]; B = X["b"]; gone = np.zeros(len(e), bool); assert len(B) == os.path.getsize(a.inp) // 32, "the loader left splats out: the file would lose them"
for s in a.boxes: q = [float(v) for v in s.split(",")]; assert len(q) == 6, s; k = (e[:, 0] >= q[0]) & (e[:, 0] <= q[1]) & (e[:, 1] >= q[2]) & (e[:, 1] <= q[3]) & (e[:, 2] >= q[4]) & (e[:, 2] <= q[5]); gone |= k; print(f"{s}: {k.sum()} splats, colours about {np.median(B[k, 24:27], 0).astype(int) if k.any() else '-'}")
print(f"{a.inp}: {gone.sum()} of {len(e):,} out" + (" (dry)" if a.dry else f" -> {a.out}"))
if not a.dry:
    if os.path.exists(a.out) and not os.path.exists(a.out + ".before_cutbox"): shutil.copy2(a.out, a.out + ".before_cutbox")
    B[~gone].tofile(a.out + ".tmp"); os.replace(a.out + ".tmp", a.out)

"""round_view.py <scene> <out.jpg> <e,n,u> <a.splat> [<b.splat> ...] [--n 8] [--far 7] [--up 30] [--size 460x300] [--angle 50] [--from 0]
Something people made (a wall, a deck, a tent, a boat) from every side, each file in a row of its own: n places round it, `far` metres off and `up` degrees above it, without the page and its painted ground (gaps are magenta).
near_better.py judges by the photos and is blind on the sides few of them saw: at Pirca Caleta Ardiles the deck and a pirca's outer wall, crisp in the live scene, had dissolved on just those sides (27 Dec 2026). 10 s for two files."""
import argparse, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import cv2, numba, numpy as np, visitor
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "out", "at")]; ap.add_argument("files", nargs="+"); ap.add_argument("--n", type=int, default=8); ap.add_argument("--far", type=float, default=7); ap.add_argument("--up", type=float, default=30); ap.add_argument("--size", default="460x300"); ap.add_argument("--angle", type=float, default=50); ap.add_argument("--first", type=float, default=0); ap.add_argument("--cols", type=int, default=8); ap.add_argument("--drawn", default="auto", choices=("auto", "faded", "plain"), help="auto: each as the app draws it (visitor.fades)"); a = ap.parse_args()
src = open(f"{HERE}/near_keep.py").read(); i = src.index("\n@numba.njit(cache=True)\ndef picture("); j = src.index("\n@numba.njit", i + 30); k = src.index("\n@numba.njit(parallel=True, cache=True)\ndef pictures("); m = src.index("\ndef ", k + 80); d_ = tempfile.mkdtemp(); open(f"{d_}/round_view_draw.py", "w").write("import numba, numpy as np\n" + src[i:j] + src[k:m]); sys.path.insert(0, d_); from round_view_draw import pictures
numba.set_num_threads(6); W, H = (int(v) for v in a.size.split("x")); P = np.array([float(v) for v in a.at.split(",")]); f = H / 2 / np.tan(np.radians(a.angle / 2)); Rs, ts, names = [], [], []
for q in range(a.n):
    az = np.radians(a.first + 360 / a.n * q); el = np.radians(a.up); C = P + a.far * np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)]); z = (P - C) / np.linalg.norm(P - C); x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); R = np.stack([x, np.cross(z, x), z]); Rs.append(R); ts.append(-R @ C); names.append(f"from {'N NE E SE S SW W NW'.split()[int(round(np.degrees(az) / 45)) % 8]} {np.degrees(az):.0f}")
Rs, ts = (np.ascontiguousarray(np.array(v)) for v in (Rs, ts)); L = []
for p in a.files:
    g = visitor.load(a.scene, p); k_ = np.linalg.norm(g["enu"] - P, axis=1) < 90; I, D = np.zeros((a.n, H, W, 3), np.float32), np.zeros((a.n, H, W), np.float32); pictures(g["enu"][k_], g["cov6"][k_], g["opacity"][k_], g["rgb"][k_].astype(np.float32), Rs, ts, f, W / 2, H / 2, W, H, np.array([255, 0, 255], np.float32), I, D, visitor.fades(a.scene, p) if a.drawn == "auto" else a.drawn == "faded"); L.append([cv2.cvtColor(np.clip(v, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR) for v in I])
rows = []
for b in range(0, a.n, a.cols):
    for t, v in enumerate(L):
        r = [im.copy() for im in v[b:b + a.cols]]; [cv2.putText(im, f"{names[b + n_]} {os.path.basename(a.files[t])[-18:-6]}", (6, 16), 0, .45, (0, 255, 255), 1, cv2.LINE_AA) for n_, im in enumerate(r)]; r += [np.zeros_like(r[0])] * (a.cols - len(r)); rows.append(np.hstack(r))
cv2.imwrite(a.out, np.vstack(rows), [1, 91]); print(np.vstack(rows).shape)

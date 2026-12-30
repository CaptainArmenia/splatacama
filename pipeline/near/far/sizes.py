"""sizes.py <site> <land version> <out.jpg> <reference>[+],<other>[+][l],... "<e,n,u>e,n,u" ...   how much a smaller file loses: the same visitor's views with each splat version (trial app on 3060; + draws the whole file, l takes the phone's), against the first:
how far the pictures are from it (PSNR; and the share of pixels that are more than 24 of 255 off), and how sharp they are (variance of the Laplacian, the first = 100%)"""
import os, subprocess, sys; import cv2, numpy as np
site, land, out, vs, *views = sys.argv[1:]; W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."); T = {}; tmp = os.path.splitext(os.path.abspath(out))[0]
for v in vs.split(","):
    name = v.rstrip("+l"); f = f"{tmp}_{v.replace('+', 'w')}.png"; e = {**os.environ, "VER": land, "SPLAT": name, "SCALE": "1", "COLS": "1", "SIZE": os.environ.get("SIZE", "1600x900"), "WAIT": "9"}
    if v.endswith("l"): e["LIGHT"] = "1"
    if "+" in v: e["QUERY"] = "lod=6000000"
    subprocess.run(["tools/lookp.sh", site, f, *views], cwd=W, env=e, check=True, capture_output=True); I = cv2.imread(f).astype(np.float32); T[v] = np.split(I[:I.shape[0] // len(views) * len(views)], len(views))
sharp = lambda i: cv2.Laplacian(cv2.cvtColor(i.astype(np.uint8), cv2.COLOR_BGR2GRAY), cv2.CV_32F).var(); ref = T[vs.split(",")[0]]
for v, t in T.items(): print(f"{v:>6}: " + "; ".join(f"{10 * np.log10(255 ** 2 / max(((a - b) ** 2).mean(), 1e-9)):.1f} dB, {(np.abs(a - b).max(-1) > 24).mean():.1%} off, sharp {sharp(a) / sharp(b):.0%}" for a, b in zip(t, ref)))
cv2.imwrite(out, np.vstack([np.hstack([cv2.resize(t[k], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) for t in T.values()]) for k in range(len(views))]).astype(np.uint8), [1, 88])

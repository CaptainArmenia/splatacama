"""pv.py <scene> <site> <out.jpg> <half width in metres> <land>:<splats>[,<land>:<splats>] "<photo's digits> e,n,u" ...   a place as a photo shows it and as the page draws it from the photo's own spot (photo | first version | second …), a row each. The surest look at what a scene lost or made up"""
import os, subprocess, sys; sys.path.insert(0, 'tools'); import cv2, numpy as np
from shore_lib import Shore
sc, site, out, m, vers, *Q = sys.argv[1:]; m = float(m); E = Shore(sc); V = []; J = []
for q in Q: n, p = q.split(' '); i = next(k for k, s in enumerate(E.names) if n in s); X = np.array([float(v) for v in p.split(',')]); J.append((i, X)); V.append(' ' + ','.join(f'{v:.2f}' for v in E.C[i]) + '>' + ','.join(f'{v:.2f}' for v in X))
P = []
for k, v in enumerate(vers.split(',')): l, s = v.split(':'); f = f'{out[:-4]}_{k}.png'; subprocess.run(['bash', 'tools/lookp.sh', site, f, *V], env=dict(os.environ, VER=l, SPLAT=s, COLS='1', SIZE='1600x900', SCALE='2', WAIT='4', QUERY='lod=6000000'), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); P.append(cv2.imread(f))
T = []; h = 1800; f = h / 2 / np.tan(np.radians(25))
for r, (i, X) in enumerate(J):
    x = E.R[i] @ (X - E.C[i]); d = np.linalg.norm(X - E.C[i]); u, v = x[0] / x[2] * E.F + E.W / 2, x[1] / x[2] * E.F + E.H / 2; w = int(m / x[2] * E.F); a = cv2.getRectSubPix(E.photo(i).astype(np.uint8), (2 * w, 2 * w), (float(u), float(v))); row = [cv2.resize(a, (560, 560), interpolation=cv2.INTER_CUBIC)]; w2 = int(min(m / d * f, 890))
    for p in P: c = p[r * h:(r + 1) * h]; c = c[h // 2 - w2:h // 2 + w2, 1600 - w2:1600 + w2]; row.append(cv2.resize(c, (560, 560), interpolation=cv2.INTER_AREA if w2 > 280 else cv2.INTER_CUBIC))
    cv2.putText(row[0], f"{E.names[i][4:8]}, {d:.0f} m", (6, 20), 0, .6, (0, 0, 255), 2); T.append(np.hstack(row))
cv2.imwrite(out, np.vstack(T), [1, 90]); print(out, np.vstack(T).shape)

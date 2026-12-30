"""cropcmp.py <scene> <out.jpg> " e,n,u" <metres> <photo digits>,... <a.splat> ...     one thing, cut out of each photo and of each splat file drawn from that photo's own place (one row a photo): is it where and as the photo shows it?
<metres>: half the width of the cut-out, at the thing. Which photos see it: seen.py. Magenta: the file has nothing there. W=560: pixels wide. AT="x,y;x,y": shares of the cut-out; prints the place (east, north, up) of what each file draws there, and how much of it is covered (with that the hut's walls at
Las Pircas turned out 45 cm too low, 30 Dec 2026). A splat drawing without painted ground and sky: nothing about colours or softness as the page has them (lookp.sh)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../tools')); import numpy as np, cv2, visitor
from shore_lib import Shore
s, out, X, m, ids, *F = sys.argv[1:]; E = Shore(s); G = [visitor.load(s, f) for f in F]; X = np.array([float(v) for v in X.split(',')]); m = float(m); w = int(os.environ.get('W', '560')); R = []
for q in ids.split(','):
    i = [n[4:8] for n in E.names].index(q); x = E.R[i] @ (X - E.C[i]); z = x[2]; f = w / (2 * m / z); cx, cy = w / 2 - f * x[0] / z, w / 2 - f * x[1] / z; k = f / E.F
    M = np.array([[k, 0, cx - k * E.W / 2], [0, k, cy - k * E.H / 2]], np.float32); im = E.photo(i).astype(np.uint8); im = cv2.warpAffine(im, M, (w, w), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC, borderValue=(60, 60, 60)); cv2.putText(im, f"{q} from {z:.0f} m", (6, 20), 0, .6, (0, 0, 255), 2); row = [im]
    for g in G:
        img, T, Dz, *_ = visitor.draw(g['enu'], g['cov6'], g['opacity'], g['rgb'], np.ones(len(g['enu']), bool), E.R[i].astype(float), (-E.R[i] @ E.C[i]).astype(float), f, cx, cy, w, w, .3, .01); a = np.asarray(img, np.float32); a = a * 255 if a.max() <= 1.5 else a; a = a + T[..., None] * np.array([255, 0, 255], np.float32); [print(f"  {q} {at}: {np.round((np.array([(float(at.split(',')[0]) * w - cx) / f, (float(at.split(',')[1]) * w - cy) / f, 1.]) * (Dz[iy, ix] / max(1 - T[iy, ix], 1e-3))) @ E.R[i] + E.C[i], 2)} covered {1 - T[iy, ix]:.2f}") for at in os.environ.get('AT', '').split(';') if at for ix, iy in [(int(float(at.split(',')[0]) * w), int(float(at.split(',')[1]) * w))]]; row.append(a.clip(0, 255).astype(np.uint8)[..., ::-1])
    R.append(np.hstack(row))
cv2.imwrite(out, np.vstack(R), [1, 92]); print(out, R[0].shape)

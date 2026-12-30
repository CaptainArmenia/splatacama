"""seen.py <scene> <e,n,u> [out.jpg] [metres round it = 6]   which photos show a place: where in them, how far, what depth was measured there (and what the mask says); with crops of the best ones"""
import sys, os; sys.path.insert(0, 'tools'); import cv2, numpy as np
from shore_lib import Shore
s, q = sys.argv[1:3]; out = sys.argv[3] if len(sys.argv) > 3 else None; m = float(sys.argv[4]) if len(sys.argv) > 4 else 6; E = Shore(s); X = np.array([float(v) for v in q.split(",")]); T = []; rows = []
for i in range(len(E.names)):
    x = E.R[i] @ (X - E.C[i])
    if x[2] < 1: continue
    u, v = x[0] / x[2] * E.F + E.W / 2, x[1] / x[2] * E.F + E.H / 2
    if not (0 <= u < E.W and 0 <= v < E.H): continue
    d = 0; k = -1
    if i in E.have: d = float(np.load(f"{E.D}/stereo_full/{E.names[i]}.npz")["depth"][int(v), int(u)]); k = int(E.mask(i)[int(v), int(u)])
    rows.append((x[2], i, u, v, d, k))
rows.sort(); print(f"{len(rows)} photos")
for z, i, u, v, d, k in rows: print(f"  {i:3d} {E.names[i][4:8]} from {z:5.1f} m, camera r {np.hypot(*E.C[i][:2]):.0f} up {E.C[i][2]:.0f}; at {u / E.W:.2f},{v / E.H:.2f}; depth measured {d:.1f}, mask {('land', 'sky', 'water', 'left out')[min(k, 3)] if k >= 0 else '-'}")
if out:
    for z, i, u, v, d, k in rows[:12]:
        im = E.photo(i, ); w = int(m / z * E.F); a = cv2.getRectSubPix(im.astype(np.uint8), (2 * w, 2 * w), (float(u), float(v))); a = cv2.resize(a, (440, 440), interpolation=cv2.INTER_AREA if w > 220 else cv2.INTER_CUBIC); cv2.drawMarker(a, (220, 220), (0, 0, 255), cv2.MARKER_CROSS, 16, 1); cv2.putText(a, f"{i} from {z:.0f} m", (6, 18), 0, .55, (0, 0, 255), 2); T.append(a)
    while len(T) % 4: T.append(np.zeros_like(T[0]))
    cv2.imwrite(out, np.vstack([np.hstack(T[k:k + 4]) for k in range(0, len(T), 4)]), [1, 88])

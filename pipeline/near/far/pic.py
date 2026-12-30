"""pic.py <scene> <land version> <out.jpg> <bearing from> <bearing to> <r from> <r to>   the painted ground's two pictures there (from the ground above, from above below), with lines every 10 m and every 10 degrees; water that is not marked as such in red"""
import sys; sys.path.insert(0, 'tools'); import cv2, numpy as np, visitor
from shore_lib import Land
s, ver, out = sys.argv[1:4]; b0, b1, r0, r1 = map(float, sys.argv[4:8]); A = f"{visitor.WORK}/env2/app"; N = f"{visitor.site(s)}_land_{ver}"; L = Land(A, N); T = []
for k in ("land", "above"):
    im = cv2.imread(f"{A}/{N}_{k}.webp"); h, w = im.shape[:2]; x0, x1 = int(b0 / 360 * w), int(b1 / 360 * w); cs = (np.arange(x0, x1) + .5) / w * L.cols; ys = lambda c, r: np.interp(r, L.R[:, int(c) % L.cols], L.row[:, int(c) % L.cols]) * h
    lo = int(max(min(min(ys(c, r0), ys(c, r1)) for c in cs[::16]), 0)); hi = int(min(max(max(ys(c, r0), ys(c, r1)) for c in cs[::16]), h)); q = im[lo:hi, x0:x1].copy()
    for r in np.arange(np.ceil(r0 / 10) * 10, r1, 10): p = np.array([[i * 16, ys(c, r) - lo] for i, c in enumerate(cs[::16])]).astype(np.int32); cv2.polylines(q, [p], False, (0, 220, 255), 1); cv2.putText(q, f"{r:.0f}", (2, int(p[0][1]) - 2), 0, .5, (0, 220, 255), 1)
    for b in np.arange(np.ceil(b0 / 10) * 10, b1, 10): x = int(b / 360 * w) - x0; cv2.line(q, (x, 0), (x, 12), (0, 0, 255), 2); cv2.putText(q, f"{b:.0f}", (x + 3, 12), 0, .5, (0, 0, 255), 1)
    print(k, im.shape, "rows", lo, hi); T.append(q)
m = max(t.shape[1] for t in T); cv2.imwrite(out, np.vstack([cv2.copyMakeBorder(t, 0, 8, 0, m - t.shape[1], cv2.BORDER_CONSTANT) for t in T]), [1, 90])

"""spare_zone.py <out.npz> "e,n;e,n;e,n…[@low,high]" ...   outlines on the plan (east, north; metres), with the heights between them, as cubes for shore_spare.py: what lies in them comes back from the live scene. For made things (a deck, boards, a
tarpaulin) that near_better.py doesn't name because few photos look at them from the side a visitor may come from (Pirca Caleta Ardiles, 27 Dec 2026: the deck, crisp in the live scene, was smears from the beach)"""
import sys, numpy as np, cv2
out, *Q = sys.argv[1:]; half, C3, z0, nz = 46., .5, -14., 80; n = int(2 * half / C3); zone = np.zeros((n, n, nz), bool); c = (np.arange(n) + .5) * C3 - half
for q in Q:
    p, _, h = q.partition("@"); P = np.array([[float(v) for v in x.split(",")] for x in p.split(";")], np.float32); lo, hi = (float(v) for v in h.split(",")) if h else (-1e3, 1e3); X, Y = np.meshgrid(c, c, indexing="ij"); k = np.array([cv2.pointPolygonTest(P.reshape(-1, 1, 2), (float(x), float(y)), True) for x, y in zip(X.ravel(), Y.ravel())]).reshape(X.shape) > -.2; z = (np.arange(nz) + .5) * C3 + z0; zone |= k[..., None] & ((z > lo) & (z < hi))
np.savez_compressed(out, zone=zone, dark=np.zeros_like(zone), low=np.array([-half, -half, z0]), side=C3); print(f"{zone.any(2).sum() * C3 ** 2:.0f} m2, {zone.sum():,} cubes -> {out}")

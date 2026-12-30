"""feet.py <scene> [land version]   where the water really stood at the rocks' feet when the photos were taken, against the scene's sea level (metres; minus = lower): measured rock right over water in the masks, by distance and bearing"""
import sys; sys.path.insert(0, 'tools'); import numpy as np, cv2, visitor
from concurrent.futures import ThreadPoolExecutor
from shore_lib import Shore, Land, agree
s = sys.argv[1]; E = Shore(s); ids = E.have; Z = E.depths(ids); st = np.stack([Z[i] for i in ids]); R = []
for k, i in enumerate(ids):
    m = E.mask(i); d = Z[i]
    if (m == 2).sum() < 2000: continue
    foot = (m == 0) & (np.roll(m, -3, 0) == 2) & (np.roll(m, -7, 0) == 2) & (np.roll(m, 3, 0) == 0) & (d > 25) & (d < 260); foot[-10:] = False; foot[:5] = False
    if foot.sum() < 10: continue
    js = [j for j in range(len(ids)) if j != k]; A, T = agree(np.where(foot, d, 0).astype(np.float32), E.R[i], E.C[i], st[js], E.R[[ids[j] for j in js]], E.C[[ids[j] for j in js]], E.F, .01); ok = (A >= 4) & (A >= 3 * T); y, x = np.nonzero(ok)
    if len(y): t = d[y, x].astype(float); P = np.stack([E.X[y, x] * t, E.Y[y, x] * t, t], 1) @ E.R[i] + E.C[i]; R.append(np.concatenate([P, E.over(P)[:, None], t[:, None], np.full((len(y), 1), i)], 1))
if not R: sys.exit(f'{s}: no feet found')
R = np.concatenate(R); r = np.hypot(R[:, 0], R[:, 1]); b = np.degrees(np.arctan2(R[:, 0], R[:, 1])) % 360; low = R[:, 3] < 1.5; pc = lambda m: np.percentile(R[m, 3], [10, 25, 50, 75]).round(2).tolist(); print(f'{s}: {len(R):,} feet in {len(np.unique(R[:, 5]))} photos; over the sea level (10, 25, 50, 75 %): {pc(low)}')
print('   by distance:', '; '.join(f'{lo}-{hi} m {pc(m)} ({m.sum()})' for lo, hi in ((25, 45), (45, 70), (70, 110), (110, 170), (170, 260)) if (m := low & (r >= lo) & (r < hi)).sum() > 60)); print('   by bearing:', '; '.join(f'{q}° {np.percentile(R[m, 3], [25, 50]).round(2).tolist()} ({m.sum()})' for q in range(0, 360, 30) if (m := low & (b >= q) & (b < q + 30)).sum() > 60))

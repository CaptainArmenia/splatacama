"""lost.py <scene> <file.splat> [out.jpg] [--least 60] [--from 18] [--reach 200] [--most 24]   rocks in the sea that the photos show and the scene hasn't: islands of land in the shore masks (water all round them) that the splats don't cover, drawn from the photo's own place.
Where each stands: its foot at the water line, on the sea's plane. Such a rock was seen by two photos from different sides, or by one: no depth, so neither shore_points.py nor shore_lone.py (three photos) made it, and shore_water.py doesn't paint it either (a dark rim, foam in its middle)."""
import argparse, os, sys; os.environ.setdefault("NUMBA_NUM_THREADS", "8"); sys.path.insert(0, "tools"); import cv2, numpy as np, visitor
from shore_lib import Shore
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("splat"); ap.add_argument("out", nargs="?"); ap.add_argument("--least", type=int, default=60); ap.add_argument("--from", dest="near", type=float, default=18); ap.add_argument("--reach", type=float, default=200); ap.add_argument("--most", type=int, default=24); ap.add_argument("--save"); a = ap.parse_args()
E = Shore(a.scene); Z = visitor.load(a.scene, a.splat); P = np.ascontiguousarray(Z["enu"].astype(np.float64)); C = np.ascontiguousarray(Z["cov6"].astype(np.float64)); O = np.ascontiguousarray(Z["opacity"].astype(np.float64)); K = np.ascontiguousarray(Z["rgb"].astype(np.float64)); L = []
for i in E.have:
    f = f"{E.D}/shore_mask/{E.names[i]}.png"
    if not os.path.exists(f): continue
    m = cv2.imread(f, 0); n, lab, st, ce = cv2.connectedComponentsWithStats(((m == 0) | (m == 3)).astype(np.uint8)); got = []
    for l in range(1, n):
        x, y, w, h, s = st[l]
        if s < a.least or x < 3 or y < 3 or x + w > E.W - 4 or y + h > E.H - 4 or s > 90000: continue
        q = lab[y - 3:y + h + 3, x - 3:x + w + 3] == l; ring = cv2.dilate(q.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; ring &= ~q
        if (m[y - 3:y + h + 3, x - 3:x + w + 3][ring] == 2).mean() < .85: continue
        c = np.arange(w); v = np.array([np.flatnonzero(lab[y:y + h, x + k] == l).max(initial=-1) for k in c]); k = (c > .2 * w) & (c < .8 * w) & (v >= 0); u_, v_ = x + c[k] + .5, y + v[k] + 1.; v_ = np.full(len(u_), np.percentile(v_, 75)) if len(v_) else v_
        if not len(u_): continue
        d = np.stack([(u_ - E.W / 2) / E.F, (v_ - E.H / 2) / E.F, np.ones(len(u_))], 1) @ E.R[i]; t = (E.sea + E.C[i][:2] @ E.lean - E.C[i][2]) / (d[:, 2] - d[:, :2] @ E.lean); ok = (t > 3) & (t < 600)
        if not ok.any(): continue
        X = np.median(E.C[i] + d[ok] * t[ok][:, None], 0); r = np.hypot(*X[:2]); z = float(E.R[i][2] @ (X - E.C[i]))
        if a.near < r < a.reach: got.append((l, X, w * z / E.F, h * z / E.F, z, s, (x, y, w, h)))
    if not got: continue
    im, th, *_ = visitor.draw(P, C, O, K, np.ones(len(P), bool), E.R[i].astype(float), np.ascontiguousarray(-E.R[i].astype(float) @ E.C[i]), E.F / 2, E.W / 4, E.H / 4, E.W // 2, E.H // 2, .3, 0.); th = np.asarray(th); im = np.asarray(im, float); im = im if im.max() > 2 else im * 255
    for l, X, w, h, z, s, box in got:
        q = cv2.resize((lab == l).astype(np.uint8), (E.W // 2, E.H // 2), interpolation=cv2.INTER_AREA) > 0; L.append(dict(i=i, X=X, w=w, h=h, z=z, s=int(s), box=box, cover=float(1 - th[q].mean()), im=im[max(box[1] // 2 - box[3] // 2 - 8, 0):(box[1] + box[3]) // 2 + box[3] // 2 + 8, max(box[0] // 2 - box[2] // 2 - 8, 0):(box[0] + box[2]) // 2 + box[2] // 2 + 8].copy(), th=th[max(box[1] // 2 - box[3] // 2 - 8, 0):(box[1] + box[3]) // 2 + box[3] // 2 + 8, max(box[0] // 2 - box[2] // 2 - 8, 0):(box[0] + box[2]) // 2 + box[2] // 2 + 8].copy()))
G = []          # the same rock in several photos
for v in sorted(L, key=lambda v: -v["s"]):
    for g in G:
        if np.linalg.norm(g[0]["X"][:2] - v["X"][:2]) < max(2., .6 * g[0]["w"], .03 * v["z"]) and v["i"] not in [o["i"] for o in g]: g.append(v); break
    else: G.append([v])
bad = [g for g in G if np.median([v["cover"] for v in g]) < .55]; bad.sort(key=lambda g: -max(v["w"] * v["h"] for v in g) / np.hypot(*g[0]["X"][:2])); print(f"{a.scene}: {len(L)} islands of rock in {len({v['i'] for v in L})} photos = {len(G)} rocks; {len(bad)} of them the splats don't cover:")
for g in bad[:a.most]: X = np.median([v["X"] for v in g], 0); print(f"   {X[0]:.1f},{X[1]:.1f}  {np.hypot(*X[:2]):.0f} m off, {np.median([v['w'] for v in g]):.1f} m wide, {np.median([v['h'] for v in g]):.1f} high, covered {np.median([v['cover'] for v in g]):.0%}, photos " + ",".join(f"{v['i']}" for v in g[:6]))
if a.save: np.save(a.save, np.array([[*np.median([v["X"] for v in g], 0), np.median([v["w"] for v in g]), np.median([v["h"] for v in g]), len(g)] for g in bad]))
if a.out and bad:
    T = []
    for g in bad[:a.most]:
        v = g[0]; x, y, w, h = v["box"]; y0, y1, x0, x1 = max(y - h - 16, 0), y + 2 * h + 16, max(x - w - 16, 0), x + 2 * w + 16; p = E.photo(v["i"]).astype(np.uint8)[y0:y1, x0:x1]; q = np.clip(v["im"][..., ::-1] + v["th"][..., None] * np.array([200, 120, 60.]), 0, 255).astype(np.uint8); s = 250 / max(p.shape[:2]); row = []
        for t in (p, q): t = cv2.resize(t, (max(int(p.shape[1] * s), 1), max(int(p.shape[0] * s), 1)), interpolation=cv2.INTER_CUBIC); b = np.zeros((250, 250, 3), np.uint8); b[:t.shape[0], :t.shape[1]] = t; row.append(b)
        c = np.hstack(row); cv2.putText(c, f"{v['X'][0]:.0f},{v['X'][1]:.0f} {v['w']:.1f} m, {len(g)} ph", (4, 244), 0, .5, (0, 0, 0), 3); cv2.putText(c, f"{v['X'][0]:.0f},{v['X'][1]:.0f} {v['w']:.1f} m, {len(g)} ph", (4, 244), 0, .5, (0, 255, 255), 1); T.append(c)
    while len(T) % 3: T.append(np.zeros_like(T[0]))
    cv2.imwrite(a.out, np.vstack([np.hstack(T[k:k + 3]) for k in range(0, len(T), 3)]), [1, 88]); print("->", a.out)

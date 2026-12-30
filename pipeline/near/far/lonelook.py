"""lonelook.py <site> <scene> <live painted land> <live splats> <new land> <new splats> <out.jpg> [--at=e,n[;e,n…]] [--first 0] [--n 8] [--query 'blur=aa&lod=6000000']
Every small rock that shore_lone.py put into the sea, from the nearest place a visitor's camera can take, a crop of 6 m round it: live beside new. Ragged edges, tails, blue: shows only from there, not from farther off."""
import os, subprocess, sys; sys.path.insert(0, "tools"); import cv2, numpy as np, visitor
A = sys.argv[1:]; opt = {}
for k in list(A):
    if k.startswith("--"):
        n, _, v = k.partition("="); i = A.index(k); A.pop(i)
        if not _: v = A.pop(i)
        opt[n] = v
site, sc, l0, s0, l1, s1, out = A; L = visitor.limits(sc); n0, n = int(opt.get("--first", 0)), int(opt.get("--n", 8)); W, H = 2400, 1350
if "--at" in opt: C = np.array([[*map(float, q.split(","))] for q in opt["--at"].split(";")])
else:
    X = visitor.load(sc, f"shore/{sc}/lone.splat"); e = X["enu"][:, :2]; g = np.floor(e / .6).astype(int); u, inv = np.unique(g, axis=0, return_inverse=True); inv = inv.ravel(); m = {tuple(q): i for i, q in enumerate(u)}; lab = -np.ones(len(u), int); k = 0
    for i in range(len(u)):
        if lab[i] >= 0: continue
        st = [i]; lab[i] = k
        while st:
            a = st.pop()
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    b = m.get((u[a][0] + dx, u[a][1] + dy))
                    if b is not None and lab[b] < 0: lab[b] = k; st.append(b)
        k += 1
    C = np.array([e[lab[inv] == q].mean(0) for q in range(k)]); c = np.bincount(lab[inv]); C = C[c > 150]
C = C[np.argsort(np.hypot(*C.T))]; print(len(C), "rocks:", "; ".join(f"{a:.0f},{b:.0f}" for a, b in C)); C = C[n0:n0 + n]
import near_middle; land = near_middle.painted("env2/app", f"{site}_land_{l1}"); zs = visitor.load(sc, f"env2/app/{site}_land_{s1}.splat"); E = zs["enu"]; V = []
for a, b in C:
    r = np.hypot(a, b); p = np.array([a, b]) / r * min(L["around"] * .95, max(r - 6, 1)); q = np.hypot(E[:, 0] - p[0], E[:, 1] - p[1]) < 1.2; top = np.percentile(E[q, 2], 98) if q.sum() > 50 else 0.; t = np.hypot(E[:, 0] - a, E[:, 1] - b) < 1.5; low = np.percentile(E[t, 2], 60) if t.sum() > 10 else -10; V.append((p[0], p[1], top + 2.2, a, b, low))
del zs, E; import gc; gc.collect(); pic = {}
for w, (l, s) in {"live": (l0, s0), "new": (l1, s1)}.items():
    env = dict(os.environ, VER=l, SPLAT=s, COLS="1", SIZE=f"{W}x{H}", SCALE="1", WAIT="4"); env.update({"QUERY": opt["--query"]} if w == "new" and "--query" in opt else {}); f = f"{out[:-4]}_{w}.png"; subprocess.run(["bash", "tools/lookp.sh", site, f] + [" " + ",".join(f"{q:.2f}" for q in v[:3]) + ">" + ",".join(f"{q:.2f}" for q in v[3:]) for v in V], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); pic[w] = cv2.imread(f)
rows = []
for i, v in enumerate(V):
    d = np.linalg.norm(np.subtract(v[:3], v[3:])); k = int(3. * H / 2 / np.tan(np.radians(25)) / d); k = min(k, H // 2 - 5); r = []
    for w in pic: c = pic[w][i * H + H // 2 - k:i * H + H // 2 + k, W // 2 - int(k * 1.3):W // 2 + int(k * 1.3)]; c = cv2.resize(c, (416, 320), interpolation=cv2.INTER_AREA if k > 160 else cv2.INTER_CUBIC); cv2.putText(c, f"{v[3]:.0f},{v[4]:.0f} from {d:.0f} m {w}", (5, 16), 0, .5, (0, 255, 255), 1, cv2.LINE_AA); r.append(c)
    rows.append(np.hstack([*r, np.full((320, 8, 3), 255, np.uint8)]))
if len(rows) % 2: rows.append(np.full_like(rows[0], 255))
cv2.imwrite(out, np.vstack([np.hstack(rows[i:i + 2]) for i in range(0, len(rows), 2)]), [1, 90]); print("->", out)

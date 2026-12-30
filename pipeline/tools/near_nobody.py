"""near_nobody.py <scene> <tiles dir> [<tiles dir> ...]   where people, animals and vehicles are in each whole photo, from what near_people.py found in the views cut from it (people.txt, once it was looked at) -> env2/<scene>/near_people.json.
near_sky.py then hides those places in the photos' depths, so that nobody is measured. Someone who stood still in five photos agrees with himself like a rock: at Pircas de Amaro two people became 9,000 measured points and two pale figures, and the
training, which keeps what was measured solid, kept them. The rock behind them is measured by the photos in which they stood elsewhere. Missed in a photo but there in the one before or after: the same place is hidden in it, too.
The file is only written if the list is another than before: near_ground.py makes the points again when they are older than it."""
import json, os, re, sys
import numpy as np
s, *T = sys.argv[1:]; W0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); D = f"{W0}/env2/{s}"; c = np.load(f"{D}/cameras.npz", allow_pickle=True); names = [str(n) for n in c["names"]]; R, C = c["R"].astype(float), c["C"].astype(float); F, W, H = float(c["F"]), int(c["W"]), int(c["H"]); L = {}; own = {}
for t in T:
    if not os.path.exists(f"{t}/people.txt"): continue
    z = np.load(f"{t}/views.npz"); V = {str(n): i for i, n in enumerate(z["names"])}; w, h = (int(v) for v in z["size"])
    for l in filter(str.strip, open(f"{t}/people.txt")):
        n = l.split()[0]; i = V.get(n); photo = re.sub(r"_[^_.]+(\.JPG)$", r"\1", n)
        if i is None or photo not in names: continue
        j = names.index(photo); f = float(z["f"][i])
        for kind, sc, b in re.findall(r"(\w+) ([\d.]+) \[([^\]]+)\]", l):
            x0, y0, x1, y1 = (float(v) for v in b.split(","))
            if x1 - x0 > .45 * w or y1 - y0 > .6 * h: continue          # (as large as that it's a rock or a wall)
            q = np.array([[x, y] for x in (x0, x1) for y in (y0, y1)]); d = np.concatenate([(q - [w / 2, h / 2]) / f, np.ones((4, 1))], 1) @ z["R"][i] @ R[j].T; u = d[:, :2] / np.maximum(d[:, 2:], 1e-3) * F + [W / 2, H / 2]; own.setdefault(photo, []).append([kind, float(sc), *u.min(0), *u.max(0)])
f = f"{D}/people.json"; seen_ = {n: B for n, B in json.load(open(f)).items() if n in names} if os.path.exists(f) else {}          # (shore_people.py looked through the whole photos: with near_tiles.py --most only a part of each is among the views, and the pilot on his stone at Ña María sat in photos nobody had looked at)
for n, B in seen_.items(): own.setdefault(n, []).extend([b[0], float(b[1]), *(float(v) for v in b[2:6])] for b in B)
for n, B in own.items():          # the same one found in two views of a photo: one box
    B = sorted(B, key=lambda b: -(b[4] - b[2]) * (b[5] - b[3])); K = []
    for b in B:
        for k in K:
            ix, iy = min(b[4], k[4]) - max(b[2], k[2]), min(b[5], k[5]) - max(b[3], k[3])
            if ix > 0 and iy > 0 and ix * iy > .35 * (b[4] - b[2]) * (b[5] - b[3]): k[2:] = [min(b[2], k[2]), min(b[3], k[3]), max(b[4], k[4]), max(b[5], k[5])]; break
        else: K.append(list(b))
    L[n] = K
extra = {}; order = sorted(range(len(names)), key=lambda i: names[i])
for a_, i in enumerate(order):          # beside in the row of photos
    for k in L.get(names[i], []):
        f = f"{D}/near_a/{names[i]}.npz"
        if k[0] != "person" or not os.path.exists(f): continue
        d = np.load(f)["depth"]; q = d.shape[1] / W; x0, y0, x1, y1 = (int(max(v * q, 0)) for v in k[2:]); m = d[y0 + (y1 - y0) // 4:y1, x0 + (x1 - x0) // 4:x1 - (x1 - x0) // 4 + 1]; m = m[m > 0]
        if len(m) < 6: continue
        t = float(np.percentile(m, 30)); q4 = np.array([[(x - W / 2) / F * t, (y - H / 2) / F * t, t] for x in (k[2], k[4]) for y in (k[3], k[5])]) @ R[i] + C[i]
        for b_ in (a_ - 1, a_ + 1):
            if not 0 <= b_ < len(order): continue
            j = order[b_]; e = (q4 - C[j]) @ R[j].T
            if e[:, 2].min() < 1 or np.linalg.norm(C[i] - C[j]) > 12: continue
            u = e[:, :2] / e[:, 2:] * F + [W / 2, H / 2]; lo, hi = u.min(0), u.max(0)
            if hi[0] < 0 or hi[1] < 0 or lo[0] > W or lo[1] > H: continue
            if any(k2[0] == "person" and min(hi[0], k2[4]) > max(lo[0], k2[2]) and min(hi[1], k2[5]) > max(lo[1], k2[3]) for k2 in L.get(names[j], [])): continue
            extra.setdefault(names[j], []).append(["person", 0., *lo, *hi])
n1, n2 = sum(map(len, L.values())), sum(map(len, extra.values()))
for n, B in extra.items(): L[n] = L.get(n, []) + B
L = {n: [[b[0], round(b[1], 2)] + [round(float(v), 1) for v in b[2:]] for b in B] for n, B in sorted(L.items())}; f = f"{D}/near_people.json"; old = json.load(open(f)) if os.path.exists(f) else {}; old == L or json.dump(L, open(f, "w")); print(f"{n1} people, animals and vehicles in {len(own)} photos, {n2} places hidden in the photos beside them: " + ("changed" if old != L else "as before"))

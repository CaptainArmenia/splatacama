"""sea_people.py <scene> [--pic out.jpg] [--dry]   swimmers, divers and their floats in the photos' water, so that shore_water.py doesn't paint them into the sea (two swam off Pirca del Rubio Mugre, live until 28 Dec 2026)
shore_people.py knows only who stands on measured ground. On open water skin and orange cloth are the only things redder than green and blue: small spots of that, 0.2 to 3 m long at the sea's level, with water all round them.
What lies at the same place in most of the photos that show it is no swimmer but a buoy, or a rock with weed: it stays. Writes env2/<scene>/sea_people.json, {photo: [["swimmer", score, x0, y0, x1, y1, metres away, number], ...]} in pixels of the
depth maps, with half a metre round each (more, and no photo is left to paint the place: a smooth pale patch), and the same place in the photo before and after if nobody was found near it there. LOOK at the picture. 10-30 s, light."""
import argparse, json, os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from shore_lib import Shore
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--pic"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--reach", type=float, default=300); a = ap.parse_args(); E = Shore(a.scene); t0 = time.time(); out = f"{E.D}/sea_people.json"


def look(i, weak=False):
    try: water = (E.mask(i) == 2).astype(np.uint8)
    except Exception: return i, [], None
    if water is None or water.sum() < 3000: return i, [], None
    im = E.photo(i); k = im.shape[1] / E.W; h, w = im.shape[:2]; m = cv2.resize(water, (w, h), interpolation=cv2.INTER_NEAREST); f = im.astype(np.float32); red = f[..., 2] - np.maximum(f[..., 0], f[..., 1]); s = 14 * k; n = cv2.GaussianBlur(m.astype(np.float32), (0, 0), s); bg = cv2.GaussianBlur(red * m, (0, 0), s) / np.maximum(n, 1e-3)
    hit = ((red > (-14 if weak else 10)) & (red - bg > (24 if weak else 40)) & (f[..., 2] > (72 if weak else 85)) & (cv2.erode(m, np.ones((3, 3), np.uint8)) > 0)).astype(np.uint8); q, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(hit, np.ones((5, 5), np.uint8)), connectivity=8); L = []
    for c in range(1, q):
        x, y, bw, bh, _ = st[c]; r = int(12 * k); y0, y1, x0, x1 = max(y - r, 0), min(y + bh + r, h), max(x - r, 0), min(x + bw + r, w); on = (lab[y:y + bh, x:x + bw] == c) & (hit[y:y + bh, x:x + bw] > 0)
        if on.sum() < 4: continue
        d = np.array([((x + bw / 2) / k - E.W / 2) / E.F, ((y + bh / 2) / k - E.H / 2) / E.F, 1.]) @ E.R[i]
        if d[2] > -1e-3: continue
        t = (E.sea - E.C[i][2]) / d[2]; P = E.C[i] + t * d; far = float(np.linalg.norm(P - E.C[i])); long = np.hypot(bw - 4, bh - 4) / k * t / E.F
        if not (t > 0 and np.hypot(*P[:2]) < a.reach and .2 < long < 3.2) or m[y0:y1, x0:x1].mean() < .9: continue
        L.append(dict(i=i, x0=x / k, y0=y / k, x1=(x + bw) / k, y1=(y + bh) / k, P=P[:2], far=far, long=long, m=t / E.F))
    return i, L, m


with ThreadPoolExecutor(6) as X: R = list(X.map(look, range(len(E.names))))
glitter = {i for i, l, _ in R if len(l) > 8}; L = [q for i, l, _ in R if i not in glitter for q in l]          # (hundreds of pink sparks where the sun shines on the water)
if L:          # with one there, the pale and the wet ones, too: weaker spots within 12 m of a sure one, in the photos up to four before and after
    more = sorted({j for q in L for j in range(q["i"] - 4, q["i"] + 5) if 0 <= j < len(E.names)})
    with ThreadPoolExecutor(6) as X: W_ = [q for _, l, _ in X.map(lambda i: look(i, True), more) for q in l]
    L += [q for q in W_ if q["i"] not in glitter and any(abs(q["i"] - p["i"]) <= 4 and np.hypot(*(q["P"] - p["P"])) < 12 for p in L) and not any(p["i"] == q["i"] and np.hypot(*(q["P"] - p["P"])) < .8 for p in L)]
n = np.bincount([q["i"] for q in L] + [0]); glitter |= set(np.nonzero(n > 12)[0].tolist()); L = [q for q in L if q["i"] not in glitter]
wet = {i: m for i, _, m in R if m is not None}; O = {}; T = []; keep = 0


def shown(P):          # the photos whose water shows this place
    n = 0
    for i, m in wet.items():
        x = E.R[i] @ (np.array([*P, E.sea]) - E.C[i])
        if x[2] > 1:
            u, v = (x[0] / x[2] * E.F + E.W / 2) * m.shape[1] / E.W, (x[1] / x[2] * E.F + E.H / 2) * m.shape[1] / E.W; n += 0 <= u < m.shape[1] and 0 <= v < m.shape[0] and m[int(v), int(u)] > 0
    return n


for q in L:
    same = len({p["i"] for p in L if np.hypot(*(p["P"] - q["P"])) < .8 + .004 * q["far"]}); q["still"] = same >= 4 and same > .5 * shown(q["P"])
    if q["still"]: keep += 1; continue
    g = 1. / q["m"]; b = [max(q["x0"] - .5 * g, 0), max(q["y0"] - .3 * g, 0), min(q["x1"] + .5 * g, E.W), min(q["y1"] + .3 * g, E.H)]; O.setdefault(E.names[q["i"]], []).append(["swimmer", 1., *map(float, b), q["far"], len(T)])
    if len(T) < 48: im = E.photo(q["i"]); k = im.shape[1] / E.W; r = 4 * g; cx, cy = (q["x0"] + q["x1"]) / 2, (q["y0"] + q["y1"]) / 2; M = np.float32([[120 / (r * k), 0, 120 - cx * 120 / r], [0, 120 / (r * k), 120 - cy * 120 / r]]); z = cv2.warpAffine(im, M, (240, 240)); s_ = 120 / r; cv2.rectangle(z, (int(120 + (b[0] - cx) * s_), int(120 + (b[1] - cy) * s_)), (int(120 + (b[2] - cx) * s_), int(120 + (b[3] - cy) * s_)), (0, 255, 255), 1); cv2.putText(z, f"{len(T)}: {E.names[q['i']][-8:-4]} {q['P'][0]:.0f},{q['P'][1]:.0f}", (4, 14), 0, .42, (255, 255, 255), 1); T.append(z)
    else: T.append(None)
for q in [q for q in L if not q["still"]]:          # and the same place in the photo before and after, found there or not: they swim a metre or two from one to the next
    for j in (q["i"] - 1, q["i"] + 1):
        if j not in wet or any(p["i"] == j and np.hypot(*(p["P"] - q["P"])) < 3.5 for p in L): continue
        x = E.R[j] @ (np.array([*q["P"], E.sea]) - E.C[j]); r = 1.3 * E.F / x[2] if x[2] > 1 else 0; u, v = (x[0] / x[2] * E.F + E.W / 2, x[1] / x[2] * E.F + E.H / 2) if r else (-1, -1)
        if 0 <= u < E.W and 0 <= v < E.H: O.setdefault(E.names[j], []).append(["swimmer", .5, *map(float, (max(u - r, 0), max(v - .6 * r, 0), min(u + r, E.W), min(v + .6 * r, E.H))), float(x[2]), -1])
T = [z for z in T if z is not None]
if a.pic and T: T += [np.zeros_like(T[0])] * (-len(T) % 8); cv2.imwrite(a.pic, np.vstack([np.hstack(T[j:j + 8]) for j in range(0, len(T), 8)]), [1, 88])
if not a.dry: json.dump(O, open(out + ".new", "w")); os.replace(out + ".new", out)
print(f"{a.scene}: {sum(map(len, O.values()))} times a swimmer or a float in {len(O)} of {len(wet)} photos of the sea" + (f"; {keep} spots that lie still stay" if keep else "") + (f"; {len(glitter)} photos of sun glitter left out" if glitter else "") + (f" -> {out}; LOOK at {a.pic}" if a.pic and T else "") + f"; {time.time() - t0:.0f} s")

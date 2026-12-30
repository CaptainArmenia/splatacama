"""shore_people.py <scene> [--reach 130] [--not n,n]          people, animals and vehicles in a scene's photos (a COCO detector, full size, in overlapping parts)
shore_people.py <scene> --views <tiles dir>                   the same, as boxes in the views of near_tiles.py: its people.txt, which near_fit.py reads (no detector)
Someone who stands still in three photos is measured like a rock: on El Meteorito's plain a figure of points stood in the new ground. So nothing is measured in such a box (shore_lib.py leaves its depths out) and it teaches nothing. Only what has
the true size of a person, an animal or a car counts, by the depth measured there; and the photos taken up to three before and after get the same place covered, found or not.
Writes env2/<scene>/people.json, {photo: [[what, score, x0, y0, x1, y1, metres away, number], ...]} in pixels of the depth maps, and people.jpg. LOOK at it: a rock or a hut taken for one? --not its number(s). Cars that stand still stay by themselves (parked, below); people never do."""
import argparse, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from shore_lib import Shore
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--reach", type=float, default=130); ap.add_argument("--not", dest="without", default=""); ap.add_argument("--views"); ap.add_argument("--again", action="store_true", help="no detector: the file that is there, looked through once more"); a = ap.parse_args(); E = Shore(a.scene); E.people = {}; out = f"{E.D}/people.json"; t0 = time.time()
CARS = (3, 4, 6, 8); N = {1: "person", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck", 16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep", 21: "cow"}; LEAST = {1: .5, 3: .6, 4: .7, 6: .7, 8: .7}; TALL = {1: (.7, 2.5), 3: (1., 3.5), 4: (.7, 2.2), 6: (1.5, 4.5), 8: (1.2, 4.5)}          # scores; true heights, metres
if a.views:
    P = json.load(open(out)); V = np.load(f"{a.views}/views.npz"); w, h = (int(v) for v in V["size"]); at = {n: i for i, n in enumerate(E.names)}; L = []; n = 0
    for k, nm in enumerate(V["names"]):
        photo = re.sub(r"_[^_.]+(\.JPG)$", r"\1", str(nm)); i = at.get(photo); B = []
        for what, s, x0, y0, x1, y1, *_ in P.get(photo, []):
            q = np.array([[(x - E.W / 2) / E.F, (y - E.H / 2) / E.F, 1.] for x in (x0, x1) for y in (y0, y1)]) @ E.R[i] @ V["R"][k].T
            if (q[:, 2] < .2).any(): continue
            u, v = q[:, 0] / q[:, 2] * V["f"][k] + w / 2, q[:, 1] / q[:, 2] * V["f"][k] + h / 2; b = [max(int(u.min()), 0), max(int(v.min()), 0), min(int(u.max()), w), min(int(v.max()), h)]
            if b[2] - b[0] > 3 and b[3] - b[1] > 3: B.append(f"{'person' if what not in ('car', 'truck', 'bus') else what} {s:.2f} {b}"); n += 1
        if B: L.append(f"{nm} " + ", ".join(B))
    open(f"{a.views}/people.txt", "w").write("\n".join(L) + "\n"); print(f"{n} places of people, animals and vehicles in {len(L)} of {len(V['names'])} views"); sys.exit()
no = {int(v) for v in a.without.split(",") if v}; O = json.load(open(out)) if (no or a.again) and os.path.exists(out) else None
if O is None:
    import torch, torchvision
    M = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1, box_score_thresh=.45).eval().to("mps"); q = max(int(round(float(np.median([E.c["orig"][i][0] for i in E.have])) / E.F)), 1); z = 1000

    def load(i):          # the photo at full size, straightened as the depth maps are; and which parts of it show land near enough
        d = E.depths([i])[i]; m = E.mask(i); P = np.stack([E.X * d, E.Y * d, d], -1) @ E.R[i] + E.C[i]; on = (d > 0) & (m == 0) & (np.hypot(P[..., 0], P[..., 1]) < a.reach); W, H = E.W * q, E.H * q
        xs = sorted({0, *range(0, max(W - z, 0) + 1, 850), max(W - z, 0)}); ys = sorted({0, *range(0, max(H - z, 0) + 1, 850), max(H - z, 0)}); T = [(x, y) for x in xs for y in ys if on[y // q:(y + z) // q, x // q:(x + z) // q].mean() > .03]
        if not T: return i, d, None, T
        X, Y = np.meshgrid((np.arange(W, dtype=np.float32) + .5 - W / 2) / (E.F * q), (np.arange(H, dtype=np.float32) + .5 - H / 2) / (E.F * q)); fx, fy, ox, oy, k1, k2, p1, p2 = (float(v) for v in E.c["orig"][i]); r2 = X * X + Y * Y; rad = 1 + k1 * r2 + k2 * r2 * r2; u = fx * (X * rad + 2 * p1 * X * Y + p2 * (r2 + 2 * X * X)) + ox - .5; v = fy * (Y * rad + p1 * (r2 + 2 * Y * Y) + 2 * p2 * X * Y) + oy - .5
        return i, d, cv2.remap(cv2.imread(os.path.join(str(E.c["photos"]), E.names[i])), u, v, cv2.INTER_LINEAR)[..., ::-1], T

    O = {}; parts = 0; n = 0; S_ = []
    with ThreadPoolExecutor(3) as ex:
        for k in range(0, len(E.have), 6):
            for i, d, im, T in ex.map(load, E.have[k:k + 6]):
                got = []
                for x, y in T:
                    t = torch.from_numpy(im[y:y + z, x:x + z].copy()).permute(2, 0, 1).float().to("mps") / 255; parts += 1
                    with torch.no_grad(): o = M([t])[0]
                    for b, l, s in zip(o["boxes"].cpu().numpy(), o["labels"].cpu().numpy(), o["scores"].cpu().numpy()):
                        if int(l) not in N or s < LEAST.get(int(l), .8): continue
                        b = (b + [x, y, x, y]) / q; c = d[int(b[1] + .25 * (b[3] - b[1])):int(b[1] + .95 * (b[3] - b[1])) + 1, int(b[0] + .25 * (b[2] - b[0])):int(b[2] - .25 * (b[2] - b[0])) + 1]; c = c[c > 0]
                        if not len(c): c = d[max(int(b[3]) - 1, 0):int(b[3]) + 4, int(b[0]):int(b[2]) + 1]; c = c[c > 0]
                        if not len(c): continue
                        far = float(np.percentile(c, 30))
                        if far > 1.3 * a.reach: continue
                        tall = max(b[3] - b[1], (b[2] - b[0]) * .5) * far / E.F; lo, hi = TALL.get(int(l), (.12, 2.2))
                        if not lo < tall < hi: continue
                        j = next((g for g in got if (int(l) in CARS) == (g[0] in ('car', 'truck', 'bus', 'motorcycle')) and max(0, min(g[4], b[2]) - max(g[2], b[0])) * max(0, min(g[5], b[3]) - max(g[3], b[1])) > .4 * min((b[2] - b[0]) * (b[3] - b[1]), (g[4] - g[2]) * (g[5] - g[3]))), None)
                        if j is None: got.append([N[int(l)], float(s), *(float(v) for v in b), far, -1])
                        else: j[:7] = [N[int(l)] if s > j[1] else j[0], max(float(s), j[1]), *(float(v) for v in (min(b[0], j[2]), min(b[1], j[3]), max(b[2], j[4]), max(b[3], j[5]))), min(far, j[6])]          # (two who stand together: both; never a person and a car: the car may be parked and stays, the drone's pilot who leans on it goes)
                for g in got:
                    g[7] = n; n += 1; cx, cy, r = (g[2] + g[4]) / 2 * q, (g[3] + g[5]) / 2 * q, max(g[4] - g[2], g[5] - g[3]) * q * .7 + 20; x0, y0, x1, y1 = (int(v) for v in (cx - r, cy - r, cx + r, cy + r)); c = cv2.copyMakeBorder(im, *[max(int(2 * r), 1)] * 4, cv2.BORDER_CONSTANT)[y0 + int(2 * r):y1 + int(2 * r), x0 + int(2 * r):x1 + int(2 * r)] if min(x0, y0) < 0 or x1 > im.shape[1] or y1 > im.shape[0] else im[y0:y1, x0:x1]
                    c = cv2.resize(c[..., ::-1], (220, 220), interpolation=cv2.INTER_AREA); [cv2.putText(c, f"{g[7]}: {g[0]} {g[1]:.2f}", (4, 16), 0, .5, col, th) for col, th in (((0, 0, 0), 4), ((0, 255, 255), 1))]; cv2.putText(c, f"{E.names[i][4:8]} {g[6]:.0f} m", (4, 212), 0, .45, (0, 255, 255), 1); S_.append(c)
                if got: O[E.names[i]] = got
    print(f"{parts} parts of {len(E.have)} photos: {n} people, animals and vehicles in {len(O)} of them; {time.time() - t0:.0f} s")
    if S_: S_ += [np.zeros_like(S_[0])] * (-len(S_) % 8); cv2.imwrite(f"{E.D}/people.jpg", np.vstack([np.hstack(S_[k:k + 8]) for k in range(0, len(S_), 8)]), [1, 88])
O = {k: [g for g in v if g[7] not in no and g[0] != "near"] for k, v in O.items()}; O = {k: v for k, v in O.items() if v}
# parked: a car that stands at one place in most of the photos that look there is a thing like a rock, and is measured like one. Farther than 80 m off five photos are enough: the detector misses many there, and a mask leaves a smear
def parked():
    at = {n: i for i, n in enumerate(E.names)}; L = [(at[k], g, np.array([((g[2] + g[4]) / 2 - E.W / 2) / E.F * g[6], (g[3] * .3 + g[5] * .7 - E.H / 2) / E.F * g[6], g[6]]) @ E.R[at[k]] + E.C[at[k]]) for k, v in O.items() for g in v if g[0] in ("car", "truck", "bus", "motorcycle")]; out_ = set()
    if not L: return out_
    A = np.array([l[2] for l in L]); near = np.hypot(*(A[:, None, :2] - A[None, :, :2]).transpose(2, 0, 1)) < np.maximum(2.5, .03 * np.hypot(A[:, 0], A[:, 1]))[:, None]; left = np.ones(len(L), bool); have = np.array(E.have)
    while left.any():
        i = np.where(left, (near & left).sum(1), -1).argmax(); g = np.flatnonzero(near[i] & left); left[g] = False; m = np.median(A[g], 0); f = {L[k][0] for k in g}; far = np.hypot(m[0], m[1])
        if len(f) < 5: continue
        x = np.einsum("nij,nj->ni", E.R[have], m - E.C[have]); w = np.maximum(x[:, 2], 1e-3); u, v = x[:, 0] / w * E.F + E.W / 2, x[:, 1] / w * E.F + E.H / 2; j = np.flatnonzero((x[:, 2] > 3) & (u > 20) & (v > 20) & (u < E.W - 20) & (v < E.H - 20)); Z = {int(have[k]): np.load(f"{E.D}/stereo_full/{E.names[have[k]]}.npz")["depth"] for k in j}
        see = {int(have[k]) for k in j if not 0 < np.median(Z[int(have[k])][int(v[k]) - 2:int(v[k]) + 3, int(u[k]) - 2:int(u[k]) + 3]) < .85 * x[k, 2]} | f; still = len(f) >= .5 * len(see) or far > 80
        print(f"  a car at {m[0]:.0f},{m[1]:.0f}, {far:.0f} m off, in {len(f)} of the {len(see)} photos that see the place: " + ("parked, stays" if still else "it moved, masked"))
        if still: out_ |= {L[k][1][7] for k in g}
    return out_
still = parked()          # their boxes go into parked.json, for shore_beside.py: who leans on a car all day is found there, close up, and comes in here from people_also.json (numbers from 9000)
if still: json.dump({k: w for k, v in O.items() if (w := [g for g in v if g[7] in still])}, open(f"{E.D}/parked.json", "w"))
O = {k: [g for g in v if g[7] not in still and g[7] < 9000] for k, v in O.items()}; also = f"{E.D}/people_also.json"
def close(b, m=2):          # these boxes fit to the pixel: shrunk by as much as every box is widened where it's used (.3 of its width and 3 pixels, .15 of its height and 3), but for m pixels. Who leans on a car hides its door in all photos, and the wide margin made that gap twice as wide (Pirca del Chango Amaro)
    s, x0, y0, x1, y1, far = b; w, h = max((x1 - x0 + 2 * m - 6) / 1.6, 1), max((y1 - y0 + 2 * m - 6) / 1.3, 1); x, y = (x0 + x1) / 2, (y0 + y1) / 2; return [s, x - w / 2, y - h / 2, x + w / 2, y + h / 2, far]
if os.path.exists(also): [O.setdefault(k, []).extend(["person", *close(b), 9000 + n] for n, b in enumerate(v)) for k, v in json.load(open(also)).items() if v]
O = {k: v for k, v in O.items() if v}
# the photos just before and after: the same place, found there or not
num = {i: int(re.search(r"(\d{4})", E.names[i]).group(1)) for i in E.have}; at = {n: i for i, n in enumerate(E.names)}; more = 0; F_ = [(at[k], g) for k, v in O.items() for g in v]
for i, g in F_:
    m = (g[2] + g[4]) / 2, (g[3] + g[5]) / 2; P = np.array([(m[0] - E.W / 2) / E.F * g[6], (m[1] - E.H / 2) / E.F * g[6], g[6]]) @ E.R[i] + E.C[i]; half = max(g[4] - g[2], g[5] - g[3]) * g[6] / E.F / 2
    for j in E.have:
        if j == i or abs(num[j] - num[i]) > 3 or E.names[j][:4] != E.names[i][:4]: continue
        x = (P - E.C[j]) @ E.R[j].T
        if x[2] < 2: continue
        u, v, r = x[0] / x[2] * E.F + E.W / 2, x[1] / x[2] * E.F + E.H / 2, half * 1.15 / x[2] * E.F
        if u + r < 0 or v + r < 0 or u - r > E.W or v - r > E.H or any(b[2] < u < b[4] and b[3] < v < b[5] for b in O.get(E.names[j], [])): continue
        O.setdefault(E.names[j], []).append(["near", g[1], u - r, v - r, u + r, v + r, float(x[2]), g[7]]); more += 1
json.dump(O, open(out, "w")); print(f"kept {len(F_)}; {more} more places covered in the photos just before and after -> {out}; LOOK at {E.D}/people.jpg")

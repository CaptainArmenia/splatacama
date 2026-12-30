"""shore_beside.py <scene>   people beside the parked cars of env2/<scene>/parked.json (shore_people.py writes it). The detector puts one box round a car and whoever leans on it, and a parked car is measured like a rock: so they are looked for again, in cut-outs of the photos four times as close. Processor only, a second a photo.

Writes env2/<scene>/people_also.json, {photo: [[score, x0, y0, x1, y1, metres away], ...]}, and people_also.jpg: LOOK at it. Then: shore_people.py <scene> --again (shore_rocks.py does both).
(In one scene someone leaned on a parked car in every photo of it.)"""
import json, os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, torch, torchvision; from shore_lib import Shore
torch.set_num_threads(6); E = Shore(sys.argv[1]); O = json.load(open(f"{E.D}/parked.json")); at = {k: i for i, k in enumerate(E.names)}; q = max(int(round(float(np.median([E.c["orig"][i][0] for i in E.have])) / E.F)), 1); t0 = time.time(); R, pics = {}, []
W, H = E.W * q, E.H * q; X, Y = np.meshgrid((np.arange(W, dtype=np.float32) + .5 - W / 2) / (E.F * q), (np.arange(H, dtype=np.float32) + .5 - H / 2) / (E.F * q)); r2 = X * X + Y * Y
M = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1, box_score_thresh=.3).eval()
for k, v in O.items():
    i = at[k]; v = [g for g in v if g[6] < 90]          # (farther off a person is a few dots)
    if not v: continue
    fx, fy, ox, oy, k1, k2, p1, p2 = (float(z) for z in E.c["orig"][i]); rad = 1 + k1 * r2 + k2 * r2 * r2; u = fx * (X * rad + 2 * p1 * X * Y + p2 * (r2 + 2 * X * X)) + ox - .5; w = fy * (Y * rad + p1 * (r2 + 2 * Y * Y) + 2 * p2 * X * Y) + oy - .5; photo = cv2.imread(os.path.join(str(E.c["photos"]), k))
    for g in v:
        far = g[6]; cx, cy, r = (g[2] + g[4]) / 2 * q, (g[3] + g[5]) / 2 * q, max(g[4] - g[2], g[5] - g[3]) * q * 1.1; x0, y0, x1, y1 = (int(np.clip(z, 0, m)) for z, m in ((cx - r, W), (cy - r, H), (cx + r, W), (cy + r, H)))
        if min(x1 - x0, y1 - y0) < 20: continue
        im = cv2.remap(photo, u[y0:y1, x0:x1], w[y0:y1, x0:x1], cv2.INTER_LINEAR); z = max(800 / max(im.shape[:2]), 1); big = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
        with torch.no_grad(): o = M([torch.from_numpy(big[..., ::-1].copy()).permute(2, 0, 1).float() / 255])[0]
        b = [(float(s), (x.numpy() / z + [x0, y0, x0, y0]) / q) for x, l, s in zip(o["boxes"], o["labels"], o["scores"]) if int(l) == 1 and s > .4]; b = [(s, x) for s, x in b if .9 < (x[3] - x[1]) * far / E.F < 2.6]          # (as tall as a person)
        for s, x in b: R.setdefault(k, []).append([s, *map(float, x), far]); c = ((x * q - [x0, y0, x0, y0]) * z).astype(int); cv2.rectangle(big, tuple(map(int, c[:2])), tuple(map(int, c[2:])), (0, 255, 255), 2)
        c = cv2.resize(big, (300, max(int(300 * big.shape[0] / big.shape[1]), 1)))[:300]; c = cv2.copyMakeBorder(c, 0, 300 - c.shape[0], 0, 0, cv2.BORDER_CONSTANT); cv2.putText(c, f"{k[4:8]}: {len(b)}", (4, 18), 0, .6, (0, 255, 255), 2); pics.append(c)
json.dump(R, open(f"{E.D}/people_also.json", "w")); print(f"  {sum(map(len, R.values()))} people beside parked cars, in {len(R)} of {len(pics)} cut-outs ({time.time() - t0:.0f} s); LOOK at {E.D}/people_also.jpg")
if pics: pics += [np.zeros_like(pics[0])] * (-len(pics) % 7); cv2.imwrite(f"{E.D}/people_also.jpg", np.vstack([np.hstack(pics[c:c + 7]) for c in range(0, len(pics), 7)]), [1, 88])

"""detect_dir.py <directory of pictures> <sheet.jpg>   people and vehicles in finished pictures (whole and in overlapping parts), with a sheet of what was found. Run with the environment of near_people.py, through tools/capped.sh"""
import sys, glob, os, torch, torchvision, numpy as np
from PIL import Image, ImageDraw
D, sheet = sys.argv[1:3]; w = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1; m = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=w, box_score_thresh=.35).eval().to("mps"); N = {1: "person", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}; out = []
for f in sorted(glob.glob(f"{D}/*.jpg")):
    im = Image.open(f).convert("RGB"); W, H = im.size; keep = []; z = 900; xs = sorted({0, *range(0, max(W - z, 0) + 1, 600), max(W - z, 0)}); ys = sorted({0, *range(0, max(H - z, 0) + 1, 600), max(H - z, 0)})
    for x, y, s_ in [(0, 0, max(W, H))] + [(x, y, z) for x in xs for y in ys]:
        c = im.crop((x, y, min(x + s_, W), min(y + s_, H))); t = torch.from_numpy(np.asarray(c).copy()).permute(2, 0, 1).float().to("mps") / 255
        with torch.no_grad(): o = m([t])[0]
        for b, l, s in zip(o["boxes"].cpu().numpy(), o["labels"].cpu().numpy(), o["scores"].cpu().numpy()):
            if l in N and s > (.45 if l == 1 else .7) and not any(q[4] == l and abs(q[0] - b[0] - x) < 40 and abs(q[1] - b[1] - y) < 40 for q in keep): keep.append((b[0] + x, b[1] + y, b[2] + x, b[3] + y, l, s))
    for q in keep: out.append((os.path.basename(f)[:-4], q, im))
P = [o for o in out if o[1][4] == 1] + [o for o in out if o[1][4] != 1][:24]; print(f"{sum(o[1][4] == 1 for o in out)} people, {sum(o[1][4] != 1 for o in out)} vehicles in {len(glob.glob(D + '/*.jpg'))} pictures"); [print(o[0], N[o[1][4]], round(float(o[1][5]), 2), [int(v) for v in o[1][:4]]) for o in P]
S = Image.new("RGB", (1920, 240 * max(1, -(-len(P) // 8)))); d = ImageDraw.Draw(S)
for i, (f, q, im) in enumerate(P): cx, cy, r = (q[0] + q[2]) / 2, (q[1] + q[3]) / 2, max(q[2] - q[0], q[3] - q[1]) * .75 + 15; S.paste(im.crop((int(cx - r), int(cy - r), int(cx + r), int(cy + r))).resize((236, 236), 3), (i % 8 * 240, i // 8 * 240)); d.text((i % 8 * 240 + 4, i // 8 * 240 + 4), f"{f[:26]} {N[q[4]]} {q[5]:.2f}", fill="yellow")
S.save(sheet, quality=90)

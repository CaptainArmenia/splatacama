"""near_people.py <tiles dir> [--score .5]   the views of near_tiles.py with a person, an animal or a vehicle in them (COCO detector), written to <tiles dir>/people.txt with a sheet of what was found (people.jpg); near_fit.py leaves those views out.
Run through tools/capped.sh with the environment of _publish/detect.py (torch, torchvision)."""
import os, sys, torch, torchvision, numpy as np
from PIL import Image, ImageDraw
D = sys.argv[1]; S = float(sys.argv[sys.argv.index("--score") + 1]) if "--score" in sys.argv else .5; w = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1; m = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=w, box_score_thresh=S).eval().to("mps"); N = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck", 16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep", 21: "cow"}; out = []; T = []
for f in sorted(os.listdir(f"{D}/images")):
    im = Image.open(f"{D}/images/{f}").convert("RGB"); t = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float().to("mps") / 255
    with torch.no_grad(): o = m([t])[0]
    H = [(N[int(l)], float(s), [float(v) for v in b]) for b, l, s in zip(o["boxes"].cpu(), o["labels"].cpu(), o["scores"].cpu()) if int(l) in N and (int(l) in (1, 3, 8, 6) or s > .8)]
    if H:
        out.append(f + " " + ", ".join(f"{k} {s:.2f} {[int(v) for v in b]}" for k, s, b in H))
        for k, s, b in H[:3]: cx, cy, r = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]) * .7 + 15; c = im.crop((int(cx - r), int(cy - r), int(cx + r), int(cy + r))).resize((220, 220)); ImageDraw.Draw(c).text((4, 4), f"{f[4:10]} {k} {s:.2f}", fill="yellow", stroke_width=2, stroke_fill="black"); T.append(c)
open(f"{D}/people.txt", "w").write("\n".join(out) + "\n"); print(f"{len(out)} views with someone or something in them"); print("\n".join(out[:40]))
if T:
    S_ = Image.new("RGB", (220 * 8, 220 * -(-len(T) // 8)))
    for i, c in enumerate(T): S_.paste(c, (i % 8 * 220, i // 8 * 220))
    S_.save(f"{D}/people.jpg", quality=88)

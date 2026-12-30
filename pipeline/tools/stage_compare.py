"""stage_compare.py <scene> <out.jpg> <photo>[:u,v,zoom[:closer[:up[:side]]]] ... -- name=file.splat ...   a photo beside each model drawn from the photo's own place (or moved from it:
closer = share of the way to what it looks at, up and side in metres). u,v (0..1): middle of the part shown, zoom: how many times magnified. Drawn over magenta: whatever is see-through shows pink."""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); a = sys.argv[1:]; k = a.index("--"); scene, out = a[0], os.path.abspath(a[1]); views, items = a[2:k], [(q.split("=")[0], os.path.abspath(q.split("=")[1])) for q in a[k + 1:]]
import numpy as np, cv2, visitor
from PIL import Image, ImageDraw
D = f"{visitor.WORK}/env2/{scene}"; c = np.load(f"{D}/cameras.npz", allow_pickle=True); names = [str(n) for n in c["names"]]; F, W, H = float(c["F"]), int(c["W"]), int(c["H"]); w, h = 760, 570
jobs = []
for v in views:
    p = v.split(":"); n = p[0] if p[0].endswith("JPG") else f"DJI_{p[0]}.JPG"; i = names.index(n); u0, v0, zoom = map(float, p[1].split(",")) if len(p) > 1 else (.5, .5, 1); closer = float(p[2]) if len(p) > 2 else 0; up = float(p[3]) if len(p) > 3 else 0; side = float(p[4]) if len(p) > 4 else 0
    R, C = c["R"][i].astype(float), c["C"][i].astype(float); fl = F / W * w * zoom; cx, cy = w / 2 + (0.5 - u0) * w * zoom, h / 2 + (0.5 - v0) * h * zoom
    ray = R.T @ np.array([(u0 - .5) * W / F, (v0 - .5) * H / F, 1.0]); t = max((C[2] - 0) / max(-ray[2], .05), 0); t = min(t, np.hypot(C[0], C[1]) * 1.6 + 3); aim = C + ray * t
    if closer or up or side:
        r = np.cross(ray, [0, 0, 1.]); r /= np.linalg.norm(r); C = C + ray * t * closer + np.array([0, 0, up]) + r * side; Rc, tc, fl, cx, cy = visitor.camera(C, aim, w, h, 2 * math.degrees(math.atan(w / 2 / fl)) if zoom > 1 else 50)
    else: Rc, tc = R, -R @ C
    im = cv2.imread(os.path.join(str(c["photos"]), n)); ih, iw = im.shape[:2]; cw, ch = iw / zoom, ih / zoom; x0, y0 = u0 * iw - cw / 2, v0 * ih - ch / 2; M = np.float32([[w / cw, 0, -x0 * w / cw], [0, h / ch, -y0 * h / ch]]); ph = cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_AREA)[..., ::-1]
    jobs.append((n, Rc, tc, fl, cx, cy, ph, aim, C))
sh = Image.new("RGB", (w * (1 + len(items)), h * len(jobs)))
for r_, q in enumerate(jobs): sh.paste(Image.fromarray(q[6]), (0, r_ * h)); ImageDraw.Draw(sh).text((8, r_ * h + 8), f"{q[0]} photo; aim {q[7].round(1)} from {q[8].round(1)}", fill=(255, 255, 0))
for j, (nm, f) in enumerate(items):
    g = visitor.load(scene, f); keep = np.ones(len(g["enu"]), bool)
    for r_, (n, Rc, tc, fl, cx, cy, *_) in enumerate(jobs):
        img, T, *_ = visitor.draw(g["enu"], g["cov6"], g["opacity"], g["rgb"], keep, Rc, tc, fl, cx, cy, w, h, .3, .01); im = Image.fromarray(np.clip(img + T[..., None] * np.array([255, 0, 255]), 0, 255).astype(np.uint8)); ImageDraw.Draw(im).text((8, 8), f"{nm} {len(keep) / 1e6:.2f}M", fill=(255, 255, 0)); sh.paste(im, ((j + 1) * w, r_ * h))
sh.save(out, quality=88)

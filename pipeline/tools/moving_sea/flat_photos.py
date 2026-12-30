"""flat_photos.py <place>          step 1. Every photo that shows the site's sea, laid flat on it: north up, 25 cm a pixel, all in one frame

Writes plan/<number>.jpg and plan/info.json: when each was taken, how much of the frame's middle it shows, where the camera was. Photos that show less than a twentieth of the middle are left out.
Two of them taken a few seconds apart show how far a front came in between: that is the waves' pace (here 4 to 4.5 metres a second far out, 3.5 halfway, 3 near the beach).
"""
import json, os, sys
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from place import Place

p = Place(sys.argv[1]); os.makedirs(p.at("plan"), exist_ok=True); c = p.cameras(); names = [str(n) for n in c["names"]]; R, C = c["R"].astype(float), c["C"].astype(float); level, lean = p.sea(); west, east, south, north = p.plan; px = .25
E, N = np.meshgrid(np.arange(west, east, px) + px / 2, np.arange(north, south, -px) - px / 2); P = np.stack([E, N, level + lean[0] * E + lean[1] * N], -1); middle = (E > west + 120) & (E < east - 120) & (N > south + 110) & (N < north - 110)


def lay(i):
    A = (P - C[i]) @ R[i].T; z = A[..., 2]; ok = z > 1; X, Y = (np.where(ok, A[..., k] / np.maximum(z, 1e-3), 9) for k in (0, 1)); fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][i]; r2 = X * X + Y * Y; ok &= r2 < 1.2; far = 1 + k1 * r2 + k2 * r2 * r2
    u = fx * (X * far + 2 * p1 * X * Y + p2 * (r2 + 2 * X * X)) + ox; v = fy * (Y * far + p1 * (r2 + 2 * Y * Y) + 2 * p2 * X * Y) + oy; im = Image.open(f"{p.photos}/{names[i]}"); ok &= (u > 0) & (v > 0) & (u < im.width) & (v < im.height); share = ok[middle].mean(); taken = im.getexif().get_ifd(0x8769).get(36867)
    if share >= .05:
        flat = cv2.remap(np.asarray(im.convert("RGB")), (u - .5).astype(np.float32), (v - .5).astype(np.float32), cv2.INTER_LINEAR, borderValue=0); flat[~ok] = 0; cv2.imwrite(p.at(f"plan/{names[i][4:8]}.jpg"), flat[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    return names[i], taken, float(share), *C[i]


with ThreadPoolExecutor(4) as ex: info = list(ex.map(lay, range(len(names))))
json.dump(info, open(p.at("plan/info.json"), "w")); print(sum(q[2] >= .05 for q in info), "of", len(info), "photos show the sea")

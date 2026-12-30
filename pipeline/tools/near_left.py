"""near_left.py <scene> <tiles dir> <model.splat> <out.jpg>   each training view with a person or car in it (people.txt) above the model drawn from the same camera, cropped round them: a pale figure in the lower picture is a ghost
(near.ghosts takes it out). Light blue: no splats there, the painted ground shows."""
import sys, os, re; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
scene, tiles, model, out = sys.argv[1:5]; V = np.load(f'{tiles}/views.npz'); nm = [str(n) for n in V['names']]; w, h = (int(v) for v in V['size']); g = visitor.load(scene, os.path.abspath(model)); T = []; seen = set()
for l in open(f'{tiles}/people.txt'):
    n = l.split(' ')[0]
    if n not in nm: continue
    i = nm.index(n); R, C, f = V['R'][i].astype(float), V['C'][i].astype(float), float(V['f'][i])
    for k, s, b in re.findall(r'(\w+) ([\d.]+) \[([\d, -]+)\]', l):
        x0, y0, x1, y1 = (int(q) for q in b.split(',')); m = max(x1 - x0, y1 - y0) * .9 + 60; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; a0, b0 = int(np.clip(cx - m, 0, w - 2 * m)), int(np.clip(cy - m, 0, h - 2 * m)); sz = int(2 * m); S = 300; q = S / sz
        ph = cv2.resize(cv2.imread(f'{tiles}/images/{n}')[b0:b0 + sz, a0:a0 + sz], (S, S), interpolation=cv2.INTER_AREA); im, t, *_ = visitor.draw(g['enu'], g['cov6'], g['opacity'], g['rgb'], np.ones(len(g['enu']), bool), np.ascontiguousarray(R), np.ascontiguousarray(-R @ C), f * q, (w / 2 - a0) * q, (h / 2 - b0) * q, S, S, .3, .01)
        dr = (im + t[..., None] * np.array([170, 205, 235.])).clip(0, 255).astype(np.uint8)[..., ::-1].copy(); cv2.putText(ph, n[4:-4], (4, 16), 0, .5, (0, 0, 255), 1); T.append(np.vstack([ph, dr]))
if not T: print('nobody in the photos'); sys.exit()
c = 9; T += [np.zeros_like(T[0])] * (-len(T) % c); cv2.imwrite(out, np.vstack([np.hstack(T[k:k + c]) for k in range(0, len(T), c)]), [1, 88]); print(len(T), out)

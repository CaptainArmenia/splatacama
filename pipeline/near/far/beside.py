"""beside.py <scene> <out.jpg> <file.splat>[,<file.splat> ...] <photo number or "e,n,u>e,n,u"> ...   a photo and the scene's splats drawn from its place by the processor, side by side (a row for each photo); a view without a photo: only the splats.
Splats alone, without the painted ground: light blue = nothing there. W=640 for the size, T=4 threads."""
import sys, os; os.environ.setdefault('NUMBA_NUM_THREADS', os.environ.get('T', '4')); sys.path.insert(0, 'tools'); import numpy as np, cv2, visitor; from shore_lib import Shore
s, out, files, *Q = sys.argv[1:]; E = Shore(s); W = int(os.environ.get('W', '640')); H = round(W * E.H / E.W); G = [visitor.load(s, f) for f in files.split(',')]; rows = []
def draw(g, Rc, tc, f, cx, cy, W, H):
    im, T, *_ = visitor.draw(g['enu'], g['cov6'], g['opacity'], g['rgb'], np.ones(len(g['enu']), bool), Rc, tc, f, cx, cy, W, H, .3, .01); im = im + T[..., None] * np.array([170, 205, 235.]); return np.clip(im, 0, 255)[..., ::-1].astype(np.uint8)
def tag(c, t):
    c = c.copy()
    for k, w in ((4, (0, 0, 0)), (1, (255, 255, 255))): cv2.putText(c, t, (8, 24), 0, .65, w, k)
    return c
for q in Q:
    if '>' in q:
        e, t = [[float(v) for v in x.split(',')] for x in q.split('>')]; Rc, tc, f, cx, cy = visitor.camera(e, t, W, H); row = [tag(draw(g, Rc, tc, f, cx, cy, W, H), q) for g in G]
    else:
        i = next(k for k, n in enumerate(E.names) if n[4:8] == q); k = W / E.W; R = np.asarray(E.R[i]).T if False else np.asarray(E.R[i]); tc = -R @ E.C[i]; im = cv2.imread(os.path.join(str(E.c['photos']), E.names[i]), cv2.IMREAD_REDUCED_COLOR_4)
        fx, fy, ox, oy, k1, k2, p1, p2 = E.c['orig'][i]; X, Y = np.meshgrid((np.arange(W) + .5 - W / 2) / (E.F * k), (np.arange(H) + .5 - H / 2) / (E.F * k)); r2 = X * X + Y * Y; d = 1 + k1 * r2 + k2 * r2 * r2
        mx, my = X * d + 2 * p1 * X * Y + p2 * (r2 + 2 * X * X), Y * d + p1 * (r2 + 2 * Y * Y) + 2 * p2 * X * Y; ph = cv2.remap(im, ((fx * mx + ox) / 4 - .5).astype(np.float32), ((fy * my + oy) / 4 - .5).astype(np.float32), cv2.INTER_AREA)
        row = [tag(ph, 'photo ' + q)] + [tag(draw(g, R, tc, E.F * k, W / 2, H / 2, W, H), 'splats from there') for g in G]
    rows.append(row)
n = max(map(len, rows)); one = [r for r in rows if len(r) == len(G) and len(G) < n]; two = [r for r in rows if r not in one] if not one else [r for r in rows if len(r) == n]
flat = [c for r in one for c in r]; flat += [np.zeros_like(rows[0][0])] * (-len(flat) % n); two += [flat[i:i + n] for i in range(0, len(flat), n)]; cv2.imwrite(out, np.vstack([np.hstack(r) for r in two]), [1, 90]); print(len(rows), 'views')

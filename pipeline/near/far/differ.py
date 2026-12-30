"""differ.py <out.jpg> <a.png> <b.png> <views stacked in them> [--n 32] [--w 150] [--zoom 3] [--skip 0]   two versions of the same views (lookp.sh with COLS=1): the places where they differ most, enlarged side by side, a left and b right. For "nothing may have got worse": small scraps far away are lost in a whole picture. Each place is taken once (what's within --w pixels of it is left out); --skip: go on after the first so many. Prints view and place (shares of width and height, as near/far/whosplat.py wants them for 16:9)"""
import argparse, numpy as np, cv2
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("out", "a", "b")]; ap.add_argument("views", type=int); ap.add_argument("--n", type=int, default=32); ap.add_argument("--w", type=int, default=150); ap.add_argument("--zoom", type=float, default=3); ap.add_argument("--skip", type=int, default=0); ap.add_argument("--cols", type=int, default=4); o = ap.parse_args()
A, B = (cv2.imread(p) for p in (o.a, o.b)); assert A is not None and B is not None and A.shape == B.shape, "not the same views"; H = A.shape[0] // o.views; W = A.shape[1]; h = o.w * 2 // 3; found = []
for v in range(o.views):
    a, b = (cv2.GaussianBlur(m[v * H:(v + 1) * H].astype(np.float32), (0, 0), 1.2) for m in (A, B)); d = np.abs(a - b).mean(2)
    shift = np.min([np.abs(np.roll(a, (y, x), (0, 1)) - b).mean(2) for y in (-1, 0, 1) for x in (-1, 0, 1)], 0)          # (what only moved by a pixel is no difference)
    s = cv2.boxFilter(np.minimum(d, shift), -1, (13, 13)); s[-60:, W * 3 // 5:] = 0          # (the credits line)
    for _ in range(o.n + o.skip):
        y, x = np.unravel_index(s.argmax(), s.shape); found.append((float(s[y, x]), v, int(x), int(y))); s[max(0, y - h // 2):y + h // 2, max(0, x - o.w // 2):x + o.w // 2] = 0
found.sort(reverse=True); found = found[o.skip:o.skip + o.n]; R = []
for i, (s, v, x, y) in enumerate(found):
    x0, y0 = np.clip(x - o.w // 2, 0, W - o.w), np.clip(y - h // 2, 0, H - h); c = [cv2.resize(m[v * H + y0:v * H + y0 + h, x0:x0 + o.w], None, fx=o.zoom, fy=o.zoom, interpolation=cv2.INTER_CUBIC) for m in (A, B)]; t = np.hstack([c[0], np.full((c[0].shape[0], 3, 3), 255, np.uint8), c[1], np.full((c[0].shape[0], 9, 3), 255, np.uint8)]); cv2.putText(t, f"{i + o.skip} view {v}", (6, 18), 0, .5, (0, 255, 255), 1, cv2.LINE_AA); R.append(np.vstack([t, np.full((6, t.shape[1], 3), 255, np.uint8)]))
    print(f"{i + o.skip}: {s:.0f} grey levels, view {v}, {(x - W / 2) / H * 9 / 16 + .5:.4f},{y / H:.4f}")
while len(R) % o.cols: R.append(np.full_like(R[0], 255))
cv2.imwrite(o.out, np.vstack([np.hstack(R[i:i + o.cols]) for i in range(0, len(R), o.cols)]), [1, 88])

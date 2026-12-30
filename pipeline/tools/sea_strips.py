"""sea_strips.py <scene> [--dry] [--pic out.jpg]   the sea in photos that show little of it: strips right under the sky, between the rocks of a crest -> env2/<scene>/strips.npz (photos x half the depth maps' size), which shore_lib.py's mask() takes for photos without a mask of their own
Only photos with more than 0.3% of sea get their own mask (shore_mask.py), all others showed no sea at all; and surround_open.py calls nothing sea that has less than 150 pixels. shore_points.py then measured such a strip where the crest in front of it is, in the sea's colour: at the first Ña María
pirca two pale blue patches stood on the crest 120 m to the west (29 Dec 2026). By "blue enough" alone it can't be told: in the blue light of Las Pircas and Cactus dark rock along the whole crest and houses are as blue. So a pixel, of surround_open.py's sea or of a thin blue strip that the line of sight
puts on the sea by the elevation data, is sea where it looks more like the sky (or the sea) right above it than like the land right under it, and is joined to that sky. LOOK at the picture: blue is sea now, red the sky, green what surround_open.py calls sea and stays land here."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import map_coordinates
from shore_lib import Shore
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--pic"); ap.add_argument("--like", type=float, default=.45, help="so far from the land's colour towards the sky's"); ap.add_argument("--high", type=int, default=9, help="pixels: how high a strip of its own may be"); ap.add_argument("--all", action="store_true", help="photos with a mask of their own, too (for the picture)"); a = ap.parse_args(); t0 = time.time()
E = Shore(a.scene); O = np.load(f"{E.D}/open.npz")["open"]; h, w = O.shape[1:]; q = np.load(f"{E.D}/dem_patch.npz"); half, step = float(q["half"]), float(q["step"]); own = lambda i: os.path.exists(f"{E.D}/shore_mask/{E.names[i]}.png"); ids = [i for i in range(len(E.names)) if (O[i] == 1).any() and (a.all or not own(i))]
X, Y = np.meshgrid((np.arange(w) * 2 + 1 - E.W / 2) / E.F, (np.arange(h) * 2 + 1 - E.H / 2) / E.F); el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)


def beside(f, g, at):          # the mean colour, 5 x 5, at the nearest pixel of g to each of at
    w_ = cv2.blur(g.astype(np.float32), (5, 5)); mean = cv2.blur(np.where(g[..., None], f, 0).astype(np.float32), (5, 5)) / np.maximum(w_, 1e-3)[..., None]; d, lab = cv2.distanceTransformWithLabels((~g).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); to = np.zeros(lab.max() + 1, np.int64); on = np.flatnonzero(g); to[lab.ravel()[on]] = on; return mean.reshape(-1, 3)[to[lab[at]]], d[at]


def one(i):
    im = cv2.resize(E.photo(i), (w, h), interpolation=cv2.INTER_AREA); b, g, r = (im[..., k].astype(np.float32) for k in range(3)); lum = .3 * r + .59 * g + .11 * b; ray = np.stack([X, Y, np.ones_like(X)], -1); ray /= np.linalg.norm(ray, axis=-1, keepdims=True); ray = ray @ E.R[i]; up = ray[..., 2]; sky = O[i] == 1; out = np.zeros((h, w), bool)
    c = (b > r + 14) & (g > r) & (lum > 60) & (up < .004) & (O[i] == 0); n, lb, st, _ = cv2.connectedComponentsWithStats(c.astype(np.uint8), connectivity=8); C = E.C[i]; t = (E.sea + C[:2] @ E.lean - C[2]) / np.minimum(up - ray[..., :2] @ E.lean, -1e-4); e, nn = C[0] + t * ray[..., 0], C[1] + t * ray[..., 1]
    wet = (up < .0005) & ((map_coordinates(q["z"], [(half - nn) / step, (e + half) / step], order=1, mode="constant", cval=E.sea) < E.sea + 1.5) | (np.hypot(e, nn) > half)); ok = (st[:, 4] < 150) & (st[:, 3] <= a.high) & (np.bincount(lb.ravel(), wet.ravel(), n) > .35 * np.bincount(lb.ravel(), minlength=n)); ok[0] = False; may = ok[lb] | (O[i] == 2)
    if not may.any(): return i, out, im
    land = cv2.erode((~may & ~sky).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; land[:3] = False; land &= im.max(-1) > 8; air = cv2.erode((sky & (im.max(-1) > 8)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if land.sum() < 50 or air.sum() < 50: return i, out, im
    f = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32) * np.array([.6, 1.5, 1.5], np.float32); at = np.nonzero(may); under, _ = beside(f, land, at); over, _ = beside(f, air, at); d = over - under; far = (d ** 2).sum(1); like = ((f[at] - under) * d).sum(1) / np.maximum(far, 1); m = np.zeros((h, w), bool); m[at] = (like > a.like) & (far > 20 ** 2)
    m = cv2.morphologyEx((m | sky).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0; n, lb = cv2.connectedComponents((m | sky).astype(np.uint8), connectivity=8); hit = np.zeros(n, bool); hit[np.unique(lb[sky])] = True; hit[0] = False; out = hit[lb] & m & ~sky & may; return i, out, im


with ThreadPoolExecutor(6) as ex: got = [g for g in ex.map(one, ids) if g[1].any()]
print(f"{a.scene}: {len(got)} of {len(ids)} photos {'with' if a.all else 'that have no mask of their own but'} sky show strips of sea: {sum(int(g[1].sum()) for g in got)} pixels, {max((int(g[1].sum()) for g in got), default=0)} at most in one; {time.time() - t0:.0f} s")
if a.pic:
    T = []; by = {i: (new, im) for i, new, im in got}; order = sorted(ids, key=lambda i: -(int(by[i][0].sum()) if i in by else 0) - .5 * int((O[i] == 2).sum()))[:18]
    for i in order:
        new, im = by[i] if i in by else one(i)[1:]; o = O[i]; y, x = np.nonzero(new | (o == 2))
        if not len(y): continue
        y0, x0 = int(np.clip(np.median(y) - 45, 0, h - 90)), int(np.clip(np.median(x) - 120, 0, w - 240)); s = (slice(y0, y0 + 90), slice(x0, x0 + 240)); p, v = im[s], im[s].copy()
        for m, k in ((o == 1, (0, 0, 255)), ((o == 2) & ~new, (0, 200, 0)), (new, (255, 60, 0))): v[m[s]] = (v[m[s]] * .4 + np.array(k) * .6).astype(np.uint8)
        t = cv2.resize(np.vstack([p, v]), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST); cv2.putText(t, f"{E.names[i]}: {int(new.sum())}", (6, 20), 0, .6, (0, 0, 255), 2); T.append(t)
    if T: T += [np.zeros_like(T[0])] * (-len(T) % 3); cv2.imwrite(a.pic, np.vstack([np.hstack(T[k:k + 3]) for k in range(0, len(T), 3)]), [1, 88])
if not a.dry:
    S = np.zeros(O.shape, bool)
    for i, new, _ in got: S[i] = new
    np.savez_compressed(f"{E.D}/strips.new.npz", strips=S); os.replace(f"{E.D}/strips.new.npz", f"{E.D}/strips.npz")

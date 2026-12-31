"""beach.py: a steep beach, straightened, and the site's photos laid on it. For the scripts beside it that make the sea of a cove (beach_strips.py, cove.py, beach_pictures.py)

On a steep beach the water's edge itself moves, so everything is measured from a line along it that stays. place.json's "beach" holds it:
  line      points on it, in metres east and north, with the sea to the right of the way they go. An even curve: it bends less than the water does, or what is straightened along it folds up
  start     the point of it that lies 0 metres along
  mean      [metres along, metres seaward of the line]: where most waves end. What the app gets is measured from there
  low       the same for where they break
  high      and for how far up the largest of them run
Only the line and its start are needed to straighten the photos, and in those one reads the other three.
"""
import os, sys
import cv2, numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter as gf, gaussian_filter1d as even, map_coordinates as mc
from scipy.spatial import cKDTree
from place import linear


class Beach:
    def __init__(self, place, step=.05, smooth=1.5):
        b = place.beach; q = np.array(b["line"], float); d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; line = CubicSpline(d, q)(np.arange(0, d[-1], step / 4)); line = np.stack([even(line[:, k], smooth / (step / 4)) for k in (0, 1)], 1); s = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]; at = np.arange(0, s[-1], step)
        self.p = np.stack([np.interp(at, s, line[:, k]) for k in (0, 1)], 1); way = np.gradient(self.p, axis=0); way /= np.hypot(*way.T)[:, None]; self.n = np.stack([way[:, 1], -way[:, 0]], 1); self.way = way; self.s = at - at[np.argmin(np.hypot(*(self.p - np.array(b["start"], float)).T))]; self.tree = cKDTree(self.p); self.step = step; self._lines = {k: PchipInterpolator(*np.array(b.get(k, [[-1e3, 0], [1e3, 0]]), float).T) for k in ("low", "mean", "high")}

    def lines(self, along):          # where waves break, where most end, and how far up the largest run, at these places along the beach: metres seaward of the line
        return tuple(self._lines[k](np.clip(along, *self._lines[k].x[[0, -1]])) for k in ("low", "mean", "high"))

    def at(self, E, N):          # metres along the beach and seaward from it, for places in metres east and north
        P = np.stack([np.ravel(E), np.ravel(N)], 1); _, i = self.tree.query(P, workers=4); v = P - self.p[i]; return self.s[i].reshape(np.shape(E)), (v * self.n[i]).sum(1).reshape(np.shape(E))

    def place(self, along, out):          # the other way round
        i = np.clip(np.round((np.asarray(along) - self.s[0]) / self.step).astype(int), 0, len(self.s) - 1); return self.p[i, 0] + self.n[i, 0] * out, self.p[i, 1] + self.n[i, 1] * out


class Laid:
    """The site's photos, each laid on the beach's real ground (the scene's splats, else the clean surface, else the sea's level) and straightened along it. s: metres along the beach of each column"""
    def __init__(self, place, beach, s):
        self.p, self.b, self.s = place, beach, s; self.c = place.cameras(); self.names = [str(n)[4:8] for n in self.c["names"]]; self.gain = np.load(place.scene + "/tone.npz")["gain"]; self.level = place.sea()[0]; self.height = self.ground()

    def ground(self, step=.1, reach=30):          # the ground's height on a grid round the beach
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import visitor
        p, b, level = self.p, self.b, self.level; west, south = b.p.min(0) - reach; east, north = b.p.max(0) + reach; E, N = np.meshgrid(np.arange(west, east, step) + step / 2, np.arange(north, south, -step) - step / 2); z = np.load(p.scene + "/surface.npz"); r, g = z["r"], z["ground"]; d = np.hypot(E, N); a = np.arctan2(E, N) % (2 * np.pi) / (2 * np.pi) * g.shape[1]
        base = mc(np.pad(g, ((0, 0), (0, 1)), mode="wrap"), [np.interp(d, r, np.arange(len(r))), a], order=1); v = visitor.load(os.path.basename(p.scene), p.land + ".splat"); q = v["enu"]; k = (v["opacity"] > .5) & (q[:, 0] > west) & (q[:, 0] < east) & (q[:, 1] > south) & (q[:, 1] < north); q = q[k]
        i = ((north - q[:, 1]) / step).astype(int).clip(0, E.shape[0] - 1) * E.shape[1] + ((q[:, 0] - west) / step).astype(int).clip(0, E.shape[1] - 1); o = np.lexsort((q[:, 2], i)); i, z = i[o], q[o, 2]; first = np.r_[0, np.nonzero(np.diff(i))[0] + 1]; count = np.diff(np.r_[first, len(i)]); top = np.zeros(E.size); has = np.zeros(E.size); top[i[first]] = z[first + (count * .6).astype(int)]; has[i[first]] = 1
        w = gf(has.reshape(E.shape), .2 / step); h = np.where(w > .12, gf(top.reshape(E.shape), .2 / step) / np.maximum(w, 1e-3), np.where(d < 18, 0, base)); h = np.maximum(h, level); return lambda e, n: mc(h, [(north - n) / step - .5, (e - west) / step - .5], order=1, mode="nearest")

    def take(self, name, out, base=0):          # a photo, laid on the beach: its light, and where it shows it. out: metres seaward of each row, from the beach's line or from base (one for each column)
        c, height = self.c, self.height; i = self.names.index(name); S_, X_ = np.meshgrid(self.s, out); E, N = self.b.place(S_, X_ + base); Q = np.stack([E, N, height(E, N)], -1); R, C = c["R"][i].astype(float), c["C"][i].astype(float); A = (Q - C) @ R.T; z = A[..., 2]; ok = z > 1; x, y = (np.where(ok, A[..., k] / np.maximum(z, 1e-3), 9) for k in (0, 1)); fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][i]; r2 = x * x + y * y; ok &= r2 < 1.2; far = 1 + k1 * r2 + k2 * r2 * r2
        u = fx * (x * far + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + ox; v = fy * (y * far + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + oy; im = Image.open(f"{self.p.photos}/DJI_{name}.JPG"); ok &= (u > 1) & (v > 1) & (u < im.width - 1) & (v < im.height - 1)
        q = 6; e, n, h = Q[::q, ::q].transpose(2, 0, 1); D = C[:, None, None] - np.stack([e, n, h]); L = np.hypot(D[0], D[1]); hid = np.zeros(e.shape, bool)          # what stands between it and the camera
        for t in np.r_[np.arange(.6, 12, .3), np.arange(12, 40, .8)]: f = np.minimum(t / np.maximum(L, 1e-3), 1); hid |= (height(e + D[0] * f, n + D[1] * f) > h + D[2] * f + .12) & (t < L)
        ok &= cv2.dilate(cv2.resize(hid.astype(np.uint8), (E.shape[1], E.shape[0]), interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8)) == 0; flat = cv2.remap(np.asarray(im.convert("RGB")), (u - .5).astype(np.float32), (v - .5).astype(np.float32), cv2.INTER_LINEAR)
        return linear(flat / 255.).astype(np.float32) * self.gain[i], ok

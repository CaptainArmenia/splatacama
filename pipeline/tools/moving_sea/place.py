"""place.py: what the scripts beside it know of a place. Each is given its work folder, moving_sea/<place>, which holds place.json and all they make.

place.json, paths from the pipeline folder:
  site      its id in the app
  scene     its folder of measurements: cameras.npz, surface.npz (the sea's height and tilt) and tone.npz (how bright each photo is) are read
  photos    the folder with its drone photos
  land      the app's files of its land as far as the version: _land.bin, _land.webp and .json follow
  plan      the sea its photos show well, in metres east and north of the site's centre: west, east, south, north
  waters    the same for the water's colour. It comes from the land's picture and reaches farther out
  heading   which way the swell runs out at sea, in degrees from north
  bars      from and to, in metres from the shore: where the foam never clears for long. The water's colour there is taken from both sides of it
  beach     only for a cove that ends on a steep beach: its line, where waves break and end, its pictures and its waves' numbers. The keys are explained at the top of beach.py, beach_pictures.py and cove.py. With it, plan, waters, heading and bars aren't used
"""
import json, os
import cv2, numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
LIGHT = np.array([.2126, .7152, .0722])          # how much red, green and blue count in the light


def linear(v): return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)          # from a picture's 0 to 1
def srgb(v): return np.where(v <= .0031308, v * 12.92, 1.055 * np.clip(v, 1e-6, None) ** (1 / 2.4) - .055).clip(0, 1) * 255
def to_go(m): m = np.maximum(m, 0); return np.where(m < 11.8, np.sqrt(m * 6.667), 8.87 + 32.92 * (np.sqrt(6.37 + .06076 * m) - 2.662))          # seconds a front still runs with this many metres to go (seaToGo in movingSea.ts)
def smooth(x, lo, hi): t = np.clip((x - lo) / (hi - lo), 0, 1); return t * t * (3 - 2 * t)



def evened(o, levels, smoothed):
    """One field out of several, each smoothed more than the one before: which one counts goes by the distance from the shore, o. levels: how much each is smoothed, and at what distance it counts alone"""
    out = np.zeros_like(smoothed[0])
    for i, (_, at) in enumerate(levels):
        lo = levels[i - 1][1] if i else -1e9; hi = levels[i + 1][1] if i + 1 < len(levels) else 1e9; out += np.where(o < at, np.clip((o - lo) / (at - lo), 0, 1) if i else 1., np.clip((hi - o) / (hi - at), 0, 1) if i + 1 < len(levels) else 1.) * smoothed[i]
    return out


class Place:
    def __init__(self, folder):
        self.folder = os.path.abspath(folder); self.__dict__.update(json.load(open(self.at("place.json")))); self.scene, self.photos, self.land = (os.path.join(ROOT, p) for p in (self.scene, self.photos, self.land)); self.entry = json.load(open(self.land + ".json")); self._mesh = self._picture = None

    def at(self, name): return os.path.join(self.folder, name)

    def cameras(self): return np.load(self.scene + "/cameras.npz", allow_pickle=True)          # names; R, C: how each looked and where it was; orig: fx, fy, cx, cy, k1, k2, p1, p2 of the photo as taken

    def sea(self): s = np.load(self.scene + "/surface.npz"); return float(s["sea"]), s["lean"].astype(float)          # its height at the site's centre, and how much it rises a metre east and north

    def mesh(self):
        """The land's mesh as the viewer reads it (SceneLand.mesh): a row for each ring round the centre, a column for each bearing. east, north, up and out in metres; row: where on the picture; joins: how its triangles lie"""
        if self._mesh is None:
            e = self.entry; C, inner, near, far = (e[k] for k in ("columns", "inner", "near", "far")); R = inner + e["rows"] + 1; n = C * R; b = open(self.land + "_land.bin", "rb").read(); after = 7 * n + 6 * e["photos"]
            p = np.frombuffer(b, np.uint16, n * 2).reshape(R, C, 2).astype(np.float64); stand, _, rough = (np.frombuffer(b, np.uint8, n, (4 + k) * n).reshape(R, C) for k in range(3))
            d = near * np.exp(p[..., 0] * np.log(far / near) / 65535); up = (p[..., 1] / 65535 - .5) * np.where(np.arange(R)[:, None] < inner, 40, e["rise"] * d); a = np.arange(C) / C * 2 * np.pi
            self._mesh = dict(C=C, R=R, inner=inner, E=d * np.sin(a), N=d * np.cos(a), U=up, d=d, water=rough == 255, stand=stand, row=np.frombuffer(b, np.uint16, n, after).reshape(R, C), joins=np.frombuffer(b, np.uint8, C * e["rows"] // 4, after + 2 * n))
        return self._mesh

    def picture(self):
        if self._picture is None: self._picture = cv2.imread(self.land + "_land.webp")
        return self._picture

    def from_above(self, E, N):
        """The land's picture at these places, as if seen from above (blue, green, red)"""
        m, pic = self.mesh(), self.picture(); C, i = m["C"], m["inner"]; H, W = pic.shape[:2]; row = m["row"] / 65535.; d = np.hypot(E, N); a = np.arctan2(E, N) % (2 * np.pi) / (2 * np.pi) * C; c0 = np.floor(a).astype(int) % C; f = a - np.floor(a); v = np.zeros(E.shape)
        for c, share in ((c0, 1 - f), ((c0 + 1) % C, f)):
            its = np.zeros(E.shape)
            for q in np.unique(c): s = c == q; its[s] = np.interp(d[s], m["d"][i:, q], row[i:, q])
            v += share * its
        return cv2.remap(pic, ((a / C) * W - .5).astype(np.float32), (v * H - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

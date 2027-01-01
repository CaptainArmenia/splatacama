"""place.py: what the scripts beside it know of a place. Each is given its work folder, moving_sea/<place>, which holds place.json and all they make.

place.json, paths from the pipeline folder:
  site      its id in the app
  scene     its folder of measurements: cameras.npz, surface.npz (the sea's height and tilt) and tone.npz (how bright each photo is) are read
  photos    the folder with its drone photos
  land      the app's files of its land as far as the version: _land.bin, _land.webp and .json follow
  splats    the scene's splats, where they are of another version than the land (still_water.py)
  plan      the sea its photos show well, in metres east and north of the site's centre: west, east, south, north
  waters    the same for the water's colour. It comes from the land's picture and reaches farther out
  heading   which way the swell runs out at sea, in degrees from north
  bars      from and to, in metres from the shore: where the foam never clears for long. The water's colour there is taken from both sides of it
  beach     only for a cove that ends on a steep beach: its line, where waves break and end, its pictures and its waves' numbers. The keys are explained at the top of beach.py, beach_pictures.py and cove.py. With it, plan, waters, heading and bars aren't used
  rocks     only for a shore of boulders: where, which photos, the gravel the water uncovers there and its waves' numbers. The keys are explained at the top of rocks.py and rocks_pictures.py. With it, those four aren't used either
"""
import json, os
import cv2, numpy as np
from PIL import Image
from scipy.spatial import cKDTree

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
        self.folder = os.path.abspath(folder); self.__dict__.update(json.load(open(self.at("place.json")))); self.scene, self.photos, self.land = (os.path.join(ROOT, p) for p in (self.scene, self.photos, self.land)); self.splats = os.path.join(ROOT, self.__dict__.get("splats", self.land + ".splat")); self.entry = json.load(open(self.land + ".json")); self._mesh = self._picture = None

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

    def on_mesh(self, E, N, values, first=0):
        """What one of the mesh's values is at these places; from its row 'first' on"""
        m = self.mesh(); C = m["C"]; d = np.hypot(E, N); a = np.arctan2(E, N) % (2 * np.pi) / (2 * np.pi) * C; c0 = np.floor(a).astype(int) % C; f = a - np.floor(a); v = np.zeros(E.shape)
        for c, share in ((c0, 1 - f), ((c0 + 1) % C, f)):
            order = np.argsort(c, axis=None, kind="stable"); its = np.zeros(E.size); of = c.reshape(-1)[order]; far = d.reshape(-1)[order]; cuts = np.flatnonzero(np.diff(of)) + 1
            for s, e in zip(np.r_[0, cuts], np.r_[cuts, len(of)]): its[s:e] = np.interp(far[s:e], m["d"][first:, of[s]], values[first:, of[s]])
            back = np.empty(E.size); back[order] = its; v += share * back.reshape(E.shape)
        return v

    def height(self, E, N): return self.on_mesh(E, N, self.mesh()["U"])          # the land's, in metres as the site's own heights

    def gravel(self, E, N):
        """Where waves cover and uncover gravel (place.json's rocks.gravel): how high it lies, from the lowest water (0) to the highest (1), below 0 under water and above 1 where none gets; -1.2 where there is none. And how many metres it is from the lowest water's edge, and from the highest, landwards"""
        rise, low_, high_ = np.full(E.shape, -1.2), np.full(E.shape, -9.), np.full(E.shape, -9.)
        def onwards(q): q = np.array(q, float); a, b = q[0] - q[1], q[-1] - q[-2]; return np.concatenate([[q[0] + 2 * a / np.hypot(*a)], q, [q[-1] + 2 * b / np.hypot(*b)]])          # (the lines go on for 2 metres at both ends, under the rocks there)
        for pocket in self.rocks.get("gravel", {}).get("pockets", []):
            low, high = onwards(pocket["low"]), onwards(pocket["high"]); both = np.concatenate([low, high]); near = (E > both[:, 0].min() - 6) & (E < both[:, 0].max() + 6) & (N > both[:, 1].min() - 6) & (N < both[:, 1].max() + 7); q = np.stack([E[near], N[near]], 1)
            def to(line): s = np.concatenate([a + (b - a) * np.linspace(0, 1, int(np.hypot(*(b - a)) / .05) + 2)[:, None] for a, b in zip(line[:-1], line[1:])]); d, i = cKDTree(s).query(q); t = np.gradient(s, axis=0)[i]; return d, np.sign(t[:, 0] * (q[:, 1] - s[i, 1]) - t[:, 1] * (q[:, 0] - s[i, 0])), np.where((i == 0) | (i == len(s) - 1), np.abs(((q - s[i]) * t).sum(1)) / np.hypot(*t.T), 0)          # how far; on which side, 1 towards the sea; how far past its ends
            (a, sa, xa), (b, sb, xb) = to(low), to(high); r = np.where(sa > 0, -a / 4.5, np.where(sb > 0, a / np.maximum(a + b, 1e-3), 1 + b / 3)); r = np.where((sa > 0), r - xa / 1.5, r); r = np.where((sa <= 0) & (np.where(sb > 0, np.minimum(xa, xb), xb) > .05), -1.2, r); r = np.where((r > 1) & (b > pocket.get("behind", 3.)), -1.2, r).clip(-1.2, 9); r[r > 8] = -1.2
            more = r > rise[near]; i = np.flatnonzero(near.reshape(-1))[more]; rise.reshape(-1)[i] = r[more]; low_.reshape(-1)[i] = (-a * sa)[more]; high_.reshape(-1)[i] = (-b * sb)[more]
        return rise, low_, high_

    def lighter(self, E=None, N=None):
        """How much lighter, and how much paler, the open water is here than in the cove these scripts' limits were set for (0.16 and 0.42, light and not sRGB). From place.json's rocks.clear: [how light, how pale clear water gets here]. At these places, if rocks.coves has others for some of them"""
        light, pale = self.rocks.get("clear", (.16, .42)); coves = [q for q in self.rocks.get("coves", []) if "clear" in q]          # (what is darker than 0.4 of that first number is wet rock there, not deep water)
        if E is not None and coves:
            light, pale = np.full(E.shape, light, np.float32), np.full(E.shape, pale, np.float32)
            for q in coves: a = self.within(q["box"], E, N, 3.); light, pale = light * (1 - a) + q["clear"][0] * a, pale * (1 - a) + q["clear"][1] * a
        return light - .16, pale - .42

    def deep(self, E=None, N=None):
        """By how much lighter than 0.015 the darkest clear water is: 0.4 of how much lighter all of it is. A cove's 'clear' can have a third number, how dark it gets there: over dark cobbles it's as dark as wet rock"""
        out = .4 * self.lighter(E, N)[0]
        if E is not None:
            for q in self.rocks.get("coves", []):
                if len(q.get("clear", [])) > 2: a = self.within(q["box"], E, N, 3.); out = out * (1 - a) + (q["clear"][2] - .015) * a
        return out

    def in_coves(self, E, N):
        """Where rocks.coves draws the water's edge by hand ('shore'), and whether there is water"""
        here, water = np.zeros(E.shape, bool), np.zeros(E.shape, bool)
        for q in self.rocks.get("coves", []):
            if "shore" not in q: continue
            w, e, s, n = q["box"]; a = (E > w) & (E < e) & (N > s) & (N < n); ring = np.array(q["shore"], float); x, y = E[a], N[a]; odd = np.zeros(x.shape, bool)
            for (x0, y0), (x1, y1) in zip(ring, np.roll(ring, -1, 0)): odd ^= ((y0 > y) != (y1 > y)) & (x < x0 + (y - y0) / (y1 - y0 if y1 != y0 else 1e-9) * (x1 - x0))
            here |= a; water[a] = odd
        return here, water

    def within(self, box, E, N, soft):          # 1 in that box, and from its edge inwards on the way there in so many metres
        return smooth(np.minimum(np.minimum(E - box[0], box[1] - E), np.minimum(N - box[2], box[3] - N)), 0, soft).astype(np.float32)

    def tops(self, lo, step, shape):
        """How high the scene's splats reach in each spot of 'step' metres, from the corner 'lo' (east, north) on; far down where there are none. (Not the highest one: a few float)"""
        import visitor          # (tools/ is beside this folder: those who ask for it have it on their path)
        s = visitor.load(os.path.basename(self.scene), self.splats); q = s["enu"][s["opacity"] > .4]; i = np.floor((q[:, :2] - lo) / step).astype(int); ok = (i >= 0).all(1) & (i[:, 0] < shape[1]) & (i[:, 1] < shape[0]); cell, high = i[ok, 1] * shape[1] + i[ok, 0], q[ok, 2]; order = np.lexsort((high, cell)); cell, high = cell[order], high[order]; first = np.flatnonzero(np.r_[True, np.diff(cell) > 0]); many = np.diff(np.r_[first, len(cell)]); out = np.full(shape[0] * shape[1], -1e3); few = many > 3; out[cell[first[few]]] = high[first[few] + (.93 * (many[few] - 1)).astype(int)]; return out.reshape(shape)

    def behind_gravel(self, E, N, reach=14.):
        """Whether a place lies landwards of the gravel that waves get to, as far as 'reach' metres from it: no water there, whatever the land's mesh says (boats hide it from the photos)"""
        out = np.zeros(E.shape, bool)
        for pocket in self.rocks.get("gravel", {}).get("pockets", []):
            q = np.array(pocket["high"], float); s = np.concatenate([a + (b - a) * np.linspace(0, 1, int(np.hypot(*(b - a)) / .1) + 2)[:, None] for a, b in zip(q[:-1], q[1:])]); d, i = cKDTree(s).query(np.stack([E.ravel(), N.ravel()], 1), distance_upper_bound=reach); ok = np.isfinite(d); i = np.minimum(i, len(s) - 1); t = np.gradient(s, axis=0)[i]; land = t[:, 0] * (N.ravel() - s[i, 1]) - t[:, 1] * (E.ravel() - s[i, 0]) < 0; out |= (ok & land & (d > pocket.get("behind", 3.) - .5)).reshape(E.shape)
        return out

    def gravel_of(self, pocket, E, N):          # whether a place is on that one of its pockets
        had = self.rocks["gravel"]["pockets"]; self.rocks["gravel"]["pockets"] = [pocket]
        try: return self.gravel(E, N)[0] > -1.19
        finally: self.rocks["gravel"]["pockets"] = had

    def from_above(self, E, N):
        """The land's picture at these places, as if seen from above (blue, green, red)"""
        m, pic = self.mesh(), self.picture(); H, W = pic.shape[:2]; v = self.on_mesh(E, N, m["row"] / 65535., m["inner"])
        return cv2.remap(pic, (np.arctan2(E, N) % (2 * np.pi) / (2 * np.pi) * W - .5).astype(np.float32), (v * H - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class Flat:
    """The sea and the land round it from above, spot by spot (E, N: metres, px of them apart): where each lies, on the sea or on the land where that is higher, and what the photos show there"""
    def __init__(self, place, E, N, px):
        self.place, self.E, self.N, self.px = place, E, N, px; self.level, lean = place.sea(); up = place.height(E, N); sea = self.level + E * lean[0] + N * lean[1]; self.above = up - sea; self.P = np.stack([E, N, np.maximum(up, sea)], -1).astype(np.float32); cam = place.cameras(); self.cam = {q: cam[q] for q in ("names", "R", "C", "orig")}

    def behind(self, name, coarse=1.5, step=.75):
        """Where something stands between the photo of that number and the spot, by the land's mesh and the scene's splats: a hill by the sea hides a bay behind it, a boat the gravel, and laid flat they would lie on that"""
        cam = self.cam; C = cam["C"][next(q for q, n in enumerate(cam["names"]) if str(n)[4:8] == name)]; k = max(1, round(coarse / self.px)); E, N, Z = self.E[::k, ::k], self.N[::k, ::k], self.P[::k, ::k, 2]; lo, hi = np.minimum([E.min(), N.min()], C[:2]) - 5, np.maximum([E.max(), N.max()], C[:2]) + 5
        if getattr(self, "_relief", None) is None or (lo < self._relief[1]).any() or (hi > self._relief[2]).any(): lo, hi = lo - 60, hi + 60; e, n = np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step)); self._relief = np.maximum(self.place.height(e, n), self.place.tops(lo, step, e.shape)).astype(np.float32), lo, hi
        H, lo, _ = self._relief; far = np.hypot(E - C[0], N - C[1]); hidden = np.zeros(E.shape, bool)
        for metres in np.concatenate([np.arange(1, 20, .7), np.arange(20, 60, 1.5), np.geomspace(60, max(far.max(), 61), 90)]):          # (from the spot towards the camera)
            s = np.minimum(metres / np.maximum(far, 1e-3), 1.); z = Z + s * (C[2] - Z); hidden |= (s < .97) & (cv2.remap(H, ((E + s * (C[0] - E) - lo[0]) / step).astype(np.float32), ((N + s * (C[1] - N) - lo[1]) / step).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) > z + .3)
        return cv2.resize(cv2.dilate(hidden.astype(np.uint8), np.ones((3, 3), np.uint8)), self.E.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0

    def lay(self, name):
        """What the photo of that number shows there, as light (not sRGB); where it shows anything; and how steeply it looks down, 0 to 1"""
        cam = self.cam; i = next(q for q, n in enumerate(cam["names"]) if str(n)[4:8] == name); R, C, (fx, fy, ox, oy, k1, k2, p1, p2) = cam["R"][i].astype(np.float32), cam["C"][i].astype(np.float32), cam["orig"][i]; A = (self.P - C) @ R.T; z = A[..., 2]; ok = z > 1; X, Y = (np.where(ok, A[..., q] / np.maximum(z, 1e-3), 9) for q in (0, 1)); r2 = X * X + Y * Y; ok &= r2 < 1.4; g = 1 + k1 * r2 + k2 * r2 * r2; im = np.asarray(Image.open(f"{self.place.photos}/{cam['names'][i]}").convert("RGB")); H, W = im.shape[:2]
        u = fx * (X * g + 2 * p1 * X * Y + p2 * (r2 + 2 * X * X)) + ox; v = fy * (Y * g + p1 * (r2 + 2 * Y * Y) + 2 * p2 * X * Y) + oy; ok &= (u > 3) & (v > 3) & (u < W - 3) & (v < H - 3); step = float(np.median(np.abs(np.diff(u, axis=1))[ok[:, 1:]])) if ok.any() else 1; im = cv2.GaussianBlur(im, (0, 0), .35 * step) if step > 1.6 else im
        return linear(cv2.remap(im, (u - .5).astype(np.float32), (v - .5).astype(np.float32), cv2.INTER_LINEAR) / 255.).astype(np.float32), ok, ((C[2] - self.level) / np.linalg.norm(self.P - C, axis=-1)).astype(np.float32)


class Grid(Flat):
    """All of a box of that, west to east and south to north in metres: a picture, north up"""
    def __init__(self, place, box, px):
        self.west, self.east, self.south, self.north = box; w, h = round((self.east - self.west) / px), round((self.north - self.south) / px); super().__init__(place, *np.meshgrid(self.west + (np.arange(w) + .5) * px, self.north - (np.arange(h) + .5) * px), px); self._land = self._field = None

    @property
    def land(self):          # what the land's own picture shows
        if self._land is None: self._land = linear(self.place.from_above(self.E, self.N)[..., ::-1] / 255.).astype(np.float32)
        return self._land

    def of(self, a, g): return cv2.remap(a.astype(np.float32), ((self.E - g.west) / g.px - .5).astype(np.float32), ((g.north - self.N) / g.px - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)          # another grid's field, on this one

    def field(self, q, order=1):          # one of those rocks.py measured
        if self._field is None: self._field = np.load(self.place.at("field.npz"))
        f = self._field; return cv2.remap(f[q].astype(np.float32), ((self.E + f["X"]) / f["P"] - .5).astype(np.float32), ((self.N + f["X"]) / f["P"] - .5).astype(np.float32), order)

"""Surroundings from the photos: the page and the photos seen through the same lens, for surround_check.py and surround_judge.py.

Pictures are W x H pixels with the page's field of view, held level, from where a photo was taken."""
import io, os
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

FOV = 50.0


class Views:
    def __init__(self, folder, W=1200, H=900):
        self.c = c = np.load(os.path.join(folder, "cameras.npz"), allow_pickle=True); self.C, self.R, self.names = c["C"].astype(float), c["R"].astype(float), c["names"]
        self.W, self.H, self.F = W, H, H / 2 / np.tan(np.radians(FOV / 2)); self.X, self.Y = np.meshgrid(np.arange(W) + .5 - W / 2, np.arange(H) + .5 - H / 2)
        s = np.load(os.path.join(folder, "surface.npz")); self.r = s["r"].astype(float); self.z = np.concatenate([s["z"], s["z"][:, :2]], 1); self.nb = s["z"].shape[1]; self.step = float(s["step"]); self.sea = np.concatenate([s["sea_mask"], s["sea_mask"][:, :2]], 1).astype(np.float32)

    def upright(self, i):
        """The page's axes when it looks the way photo i does: rows right, down, forward."""
        look = self.R[i][2]; f = look / np.linalg.norm(look); right = np.cross(f, [0, 0, 1.0]); right /= np.linalg.norm(right); return np.stack([right, np.cross(f, right), f])

    def photo(self, i, M):
        """Photo i as the page's lens would have taken it, and which pixels it shows."""
        c, F, X, Y = self.c, self.F, self.X, self.Y; im = cv2.imread(os.path.join(str(c["photos"]), str(self.names[i]))); fx, fy, ox, oy, k1, k2, p1, p2 = c["orig"][i]; w = np.stack([X / F, Y / F, np.ones_like(X)], -1) @ M @ self.R[i].T; x, y = w[..., 0] / w[..., 2], w[..., 1] / w[..., 2]; q = x * x + y * y; rad = 1 + k1 * q + k2 * q * q
        u = fx * (x * rad + 2 * p1 * x * y + p2 * (q + 2 * x * x)) + ox; v = fy * (y * rad + p1 * (q + 2 * y * y) + 2 * p2 * x * y) + oy; k = max(1, round(fx / F)); im = cv2.resize(im, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
        w0, h0 = c["size"][i]; ok = (w[..., 2] > 0) & (u > 4) & (v > 4) & (u < w0 - 4) & (v < h0 - 4); return cv2.remap(im, (u / k - .5).astype(np.float32), (v / k - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[..., ::-1], ok

    def ground(self, i, M, q=6):
        """The ground every q-th pixel shows: metres east and north of the scene's centre (inf: sky)."""
        X, Y, F = self.X[q // 2::q, q // 2::q], self.Y[q // 2::q, q // 2::q], self.F; d = np.stack([X / F, Y / F, np.ones_like(X)], -1) @ M; d /= np.linalg.norm(d, axis=-1, keepdims=True); out = np.full((*d.shape[:2], 2), np.inf); t = np.full(d.shape[:2], 1.0); on = np.ones(d.shape[:2], bool)
        for _ in range(420):
            p = self.C[i] + d * t[..., None]; far = np.hypot(p[..., 0], p[..., 1]); g = map_coordinates(self.z, [np.log(np.maximum(far, self.r[0]) / self.r[0]) / self.step, (np.arctan2(p[..., 0], p[..., 1]) % (2 * np.pi)) / (2 * np.pi) * self.nb], order=1, mode="nearest"); hit = on & (p[..., 2] < g); out[hit] = p[hit][:, :2]; on &= ~hit; t = np.where(on, t * 1.012 + .06, t); on &= t < 60000
            if not on.any(): break
        return out

    def rings(self, i, M, q=6, water=False):
        """How far from the scene's centre the ground is that each pixel shows (inf: sky); with `water`, also where it is water."""
        g = self.ground(i, M, q); d = np.hypot(g[..., 0], g[..., 1]); full = lambda m: cv2.resize(m.astype(np.float32), (self.W, self.H), interpolation=cv2.INTER_NEAREST)
        if not water: return full(d)
        d_ = np.where(np.isfinite(d), d, 1); sea = map_coordinates(self.sea, [np.log(np.maximum(d_, self.r[0]) / self.r[0]) / self.step, (np.arctan2(*np.where(np.isfinite(g), g, 1).transpose(2, 0, 1)) % (2 * np.pi)) / (2 * np.pi) * self.nb], order=1, mode="nearest") > .5
        return full(d), full(sea & np.isfinite(d)) > .5

    def shoot(self, pg, i, wait=1100):
        """The page from photo i's place."""
        f = self.C[i]; pg.evaluate("([a, b]) => window.__trialView(a, b)", [f.tolist(), (f + 20 * self.R[i][2]).tolist()]); pg.wait_for_timeout(wait); return np.array(Image.open(io.BytesIO(pg.screenshot())).convert("RGB"))


def page(p, base, site, W, H, query=""):
    """The site's page in a new browser (Playwright's `p`), loaded, with nothing over the scene. Returns the browser and it."""
    b = p.chromium.launch(args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"]); pg = b.new_page(viewport=dict(width=W, height=H)); pg.goto(f"{base}/scene/{site}{query}"); pg.wait_for_function("window.__trialView && document.querySelector('canvas')", timeout=90000); pg.wait_for_timeout(1500)
    for _ in range(200):
        if not pg.locator("text=/Cargando|Procesando|Preparando|Descargando/").count(): break
        pg.wait_for_timeout(250)
    pg.wait_for_timeout(1500); pg.add_style_tag(content="[data-gsplat-container] ~ *, .glass, header, nav, aside, nextjs-portal { opacity: 0 !important }"); return b, pg

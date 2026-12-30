"""How low a visitor's camera can go in the app, over a site's splat: the same reckoning as the app's siteAnalysis.ts and
GSplatViewer.tsx (the second-highest solid splat a cell; the ground is what an opening some 2 m wide leaves).

usage, from another tool: floor = lowest_view.floor(<.splat>, site) -> a function (east, north) -> metres over the centre
`site`: the site's entry in landmarks.json (metersPerUnit, heading, view.radius)
"""
import numpy as np
from scipy.ndimage import grey_dilation, grey_erosion, map_coordinates, uniform_filter

SCENE_SCALE, EYE_HEIGHT, CLEARANCE = 10.0, 1.5, .5


def floor(path, site):
    k = SCENE_SCALE * site["metersPerUnit"]; raw = np.fromfile(path, np.uint8).reshape(-1, 32); f = raw[:, :24].copy().view(np.float32).reshape(-1, 6); half = (site["view"]["radius"] + 2) * site["metersPerUnit"]; cell = .08 if half <= 16 else .1; n = int(round(2 * half / cell))
    x, up, z = f[:, 0] * k, -f[:, 1] * k, f[:, 2] * k; ok = (raw[:, 27] / 255 >= .3) & (f[:, 3:].max(1) * k <= .3) & (np.abs(x) < half) & (np.abs(z) < half); x, up, z = x[ok], up[ok], z[ok]
    at = np.floor((z + half) / cell).astype(int).clip(0, n - 1) * n + np.floor((x + half) / cell).astype(int).clip(0, n - 1); order = np.lexsort((-up, at)); at, up = at[order], up[order]; first = np.r_[True, at[1:] != at[:-1]]; second = np.r_[False, first[:-1]] & ~first
    top = np.full(n * n, np.nan); top[at[second]] = up[second]; top = top.reshape(n, n); has = np.isfinite(top); q = np.pad(top, 1, constant_values=np.nan)
    around = np.sort(np.stack([q[i:i + n, j:j + n] for i in range(3) for j in range(3)]), 0); top = np.where(has, np.take_along_axis(around, np.isfinite(around).sum(0)[None] // 2 * has, 0)[0], np.nan)          # (empty cells don't count; sorted last)
    while np.isnan(top).any():
        p = np.pad(top, 1, constant_values=np.nan); s = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]]); c = np.isfinite(s).sum(0); fill = np.nansum(s, 0) / np.maximum(c, 1); new = np.isnan(top) & (c > 0)
        if not new.any(): break
        top = np.where(new, fill, top)
    r, b = 2 * round(.9 / cell) + 1, 2 * int(.25 / cell + .5) + 1; ground = grey_dilation(grey_erosion(top, size=(r, r)), size=(r, r)); ground = uniform_filter(uniform_filter(ground, b), b); low = np.maximum(ground + EYE_HEIGHT, top + CLEARANCE); turn = np.radians(site["heading"])

    def height(east, north):
        vx, vz = east * np.cos(turn) + north * np.sin(turn), north * np.cos(turn) - east * np.sin(turn); return map_coordinates(low, [np.atleast_1d((vz + half) / cell - .5), np.atleast_1d((vx + half) / cell - .5)], order=1, mode="nearest")

    return height

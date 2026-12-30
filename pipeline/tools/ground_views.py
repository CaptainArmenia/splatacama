"""Views of the ground beyond the site as seen from above, painted from the real ground-level photos onto the known
terrain, for training.

Why: the drone photos point 45-90 degrees down at the walls and see nothing beyond about 20 m; the ground-level photos
see the ground 20-250 m out only 1-5 degrees below the horizon. At that angle the photos can't constrain the shape of
the splats there, so training leaves long thin splats that look fine from photo height and like a fence of spikes
from a few meters up. The shape of that ground is known (Copernicus DEM, corrected by the DISK + LightGlue points),
so the photos can be projected onto it and rendered from above; training on those views flattens the ground there.

Steps:
1. Height map: the DEM fitted to the reconstruction (as far_seeds.py), corrected by the local median height of the
   DISK + LightGlue points, raised to the reconstructed walls, shrubs and outcrop near the site, and lowered wherever
   it would show above the skyline of a ground-level photo.
2. Ground texture (polar grid around the site, 15-260 m by default, --r-out): each cell colored from the ground-level
   photos that see it (occlusion from a depth map of the height map per photo), nearest photos weighted most, one vote
   per camera position. --extra adds more views to paint from at a lower weight (low renders of a model that looks
   right from low down) for the ground the photos don't see. Cells no view sees take the colour of the seen ground
   around them and detail borrowed from seen ground at the same distance.
3. For each views folder (images + views.json with OpenCV camera-to-world, as render_views.py and difix_views.py
   write): pixels whose ray first hits the ground 20-250 m out (--band) take the texture; the rest (the site, the
   sky, the far landscape) keep the original image. The spikes low views show along the horizon are long splats lying
   on the ground far out (300-800 m for Pirca 3), so the ring should reach about 600 m (--r-out 630 --band 20 600).

Usage: ground_views.py <scene dir> <scene id> <dem.tif> <cache dir> <views dir>:<out dir> ...
       [--r-out 260] [--band 20 250] [--extra <views dir>] [--exclude NAME ...]
Steps 1-2 are cached in <cache dir> (delete it to rebuild).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pycolmap
import rasterio
import rasterio.windows
from numba import njit, prange
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import binary_closing, gaussian_filter, gaussian_filter1d, map_coordinates, maximum_filter1d, maximum_filter, median_filter, minimum_filter, uniform_filter1d, zoom
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("scene_dir")
ap.add_argument("scene_id")
ap.add_argument("dem")
ap.add_argument("cache")
ap.add_argument("views", nargs="*", help="<views dir>:<out dir>")
ap.add_argument("--exclude", nargs="*", default=[])
ap.add_argument("--band", type=float, nargs=2, default=[20.0, 250.0], help="replaced ring, meters from the site")
ap.add_argument("--r-out", type=float, default=260.0, help="outer radius of the ground texture, meters")
ap.add_argument("--bake-all", action="store_true", help="colour the texture from the drone photos too, each sample "
                "weighted by how steeply it sees the ground (for scenes whose drone photos reach the horizon: the "
                "ground-level ones see it edge-on and smear it into radial streaks)")
ap.add_argument("--extra", help="more views to paint from (images + views.json), e.g. low renders of a model that looks "
                "right from low down, for ground the photos don't see")
ap.add_argument("--extra-weight", type=float, default=0.2, help="weight of an extra view relative to a photo")
ap.add_argument("--extra-max", type=float, default=250.0, help="extra views paint cells up to this far from the site, m")
ap.add_argument("--occluder", help="a .splat of this scene whose solid splats raise the height map on rocks (the "
                "height map follows the reconstructed points, which put a tall rock's upper part metres too low, so "
                "rays over it would be painted as the ground behind)")
ap.add_argument("--offmap", action="store_true", help="also paint the terrain past the height map (rays leaving it below "
                "the horizon) with the outermost ring's colour in that direction, and don't fade the ring out before "
                "--band's end: otherwise the splats out there, seen only edge-on, stay a fence of spikes")
ap.add_argument("--sky", action="store_true", help="also paint the sky just above the horizon (up to --sky-top degrees, "
                "fading out over 1.5 more) from a panorama of the ground-level photos: every direction a photo sees past "
                "the height map, so distant hills are kept. Otherwise the views keep the splat's junk along the horizon "
                "(thin spikes and pale blocks standing above the far ground)")
ap.add_argument("--sky-top", type=float, default=2.0, help="degrees; painting more of the sky (10) showed the panorama's "
                "seams (unseen directions are filled in) as pale rectangles")
ap.add_argument("--alpha", action="store_true", help="also write a mask of all ground beyond the --band start to "
                "<out dir>/alpha: the ring, and terrain past the height map (rays leaving it below the horizon); and "
                "of all terrain to <out dir>/hit")
args = ap.parse_args()
os.makedirs(args.cache, exist_ok=True)

cfg = json.load(open(os.path.join(args.scene_dir, "..", "scenes.json")))[args.scene_id]
center = np.array(cfg["center"], dtype=np.float64)
R_IN, R_OUT, N_AZ, Q = 15.0, args.r_out, 4096, 1.0015  # texture: log-spaced rings, cell size about 0.15% of the distance
EXTENT, CELL = R_OUT + 10, 0.25  # height map: square around the site, 0.25 m cells
N_R = int(math.ceil(math.log(R_OUT / R_IN) / math.log(Q)))
x0, y0 = center[0] - EXTENT, center[1] - EXTENT


@njit(inline="always")
def height_at(H, x, y):
    fx = (x - x0) / CELL - 0.5
    fy = (y - y0) / CELL - 0.5
    ix, iy = int(math.floor(fx)), int(math.floor(fy))
    if ix < 0 or iy < 0 or ix >= H.shape[1] - 1 or iy >= H.shape[0] - 1:
        return np.nan
    ax, ay = fx - ix, fy - iy
    return ((H[iy, ix] * (1 - ax) + H[iy, ix + 1] * ax) * (1 - ay)
            + (H[iy + 1, ix] * (1 - ax) + H[iy + 1, ix + 1] * ax) * ay)


T_FAR, R_NEAR = 100.0, 70.0  # cameras stand within 25 m of the site: past T_FAR a ray stays beyond R_NEAR


@njit(parallel=True)
def first_hit(H, h_max, origin, dirs, t_start):
    """Distance along each ray to the first point below the height map (inf when it leaves the map or the sky).
    h_max: (highest point anywhere, highest point beyond R_NEAR from the site), for leaving rising rays early."""
    out = np.full(dirs.shape[0], np.inf)
    for i in prange(dirs.shape[0]):
        dx, dy, dz = dirs[i, 0], dirs[i, 1], dirs[i, 2]
        t_prev, t = t_start, t_start
        while t < 3 * EXTENT:
            z = origin[2] + dz * t
            if dz >= 0 and z > (h_max[0] if t < T_FAR else h_max[1]):
                break
            h = height_at(H, origin[0] + dx * t, origin[1] + dy * t)
            if h != h:  # left the map
                break
            if z <= h:
                lo, hi = t_prev, t
                for _ in range(8):
                    mid = 0.5 * (lo + hi)
                    hm = height_at(H, origin[0] + dx * mid, origin[1] + dy * mid)
                    if origin[2] + dz * mid <= hm:
                        hi = mid
                    else:
                        lo = mid
                out[i] = hi
                break
            t_prev = t
            t += max(0.05, 0.004 * t)
    return out


def ray_dirs(R_c2w, fx, fy, cx, cy, w, h, step=1):
    u, v = np.meshgrid(np.arange(0, w, step) + 0.5 * step, np.arange(0, h, step) + 0.5 * step)
    d = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], -1).reshape(-1, 3) @ R_c2w.T
    return d / np.linalg.norm(d, axis=1, keepdims=True), u.shape


def skyline_rows(img, spread=0):
    """Per column, the run of sky-like pixels (white, grey or bluish, not the beige or brown ground) from the top edge.
    In renders, dark clouds and needles in the sky end the run early; spread > 0 takes the deepest skyline within that
    many columns instead (fine where rejecting too much costs only coverage)."""
    skylike = (img[..., 2] - img[..., 0] > -8) & (img.mean(-1) > 110)
    rows = np.cumprod(skylike, axis=0).sum(0)
    return maximum_filter1d(rows, 2 * spread + 1, mode="nearest") if spread else rows


# 1. Height map ------------------------------------------------------------------------------------------------------
hpath = os.path.join(args.cache, "height.npy")
if os.path.exists(hpath):
    H = np.load(hpath)
else:
    lat0, lng0 = cfg["lat"], cfg["lng"]
    a, e2 = 6378137.0, 6.69437999014e-3
    phi = np.radians(lat0)
    M = a * (1 - e2) / (1 - e2 * np.sin(phi) ** 2) ** 1.5
    N = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    m_lat, m_lng, earth_r = np.radians(1) * M, np.radians(1) * N * np.cos(phi), np.sqrt(M * N)
    with rasterio.open(args.dem) as ds:
        span = EXTENT + 200
        win = rasterio.windows.from_bounds(lng0 - span / m_lng, lat0 - span / m_lat, lng0 + span / m_lng,
                                           lat0 + span / m_lat, ds.transform).round_offsets().round_lengths()
        z = ds.read(1, window=win).astype(np.float64)
        T = ds.window_transform(win)
    lngs = T.c + T.a * (np.arange(z.shape[1]) + 0.5)
    lats = T.f + T.e * (np.arange(z.shape[0]) + 0.5)
    dem = RegularGridInterpolator((lats[::-1], lngs), np.maximum(z[::-1], 0.0), bounds_error=False, fill_value=None)

    def ground_z(x, y):
        return (dem(np.stack([lat0 + (y - center[1]) / m_lat, lng0 + (x - center[0]) / m_lng], -1))
                - np.hypot(x - center[0], y - center[1]) ** 2 / (2 * earth_r))

    P = np.array([p.xyz for p in pycolmap.Reconstruction(os.path.join(args.scene_dir, "dataset", "sparse", "0")).points3D.values()])
    d = np.hypot(P[:, 0] - center[0], P[:, 1] - center[1])
    ring = (d > 8) & (d < 30)
    offset = float(np.median(P[ring, 2] - ground_z(P[ring, 0], P[ring, 1])))
    n = int(2 * EXTENT / CELL)
    xs, ys = x0 + (np.arange(n) + 0.5) * CELL, y0 + (np.arange(n) + 0.5) * CELL
    gx, gy = np.meshgrid(xs, ys)
    H = (ground_z(gx.ravel(), gy.ravel()) + offset).reshape(n, n)
    # Ground: the DEM shifted to the lower part of the reconstructed and DISK + LightGlue points (40th percentile per
    # 2 m cell, so shrubs and stones don't lift it), smoothed over about 4 m
    fp = np.load(os.path.join(args.scene_dir, "far_points.npz"))
    X = fp["xyz"]
    X = X[np.hypot(X[:, 0] - center[0], X[:, 1] - center[1]) > 20]
    G = np.concatenate([P, X])
    G = G[(np.abs(G[:, 0] - center[0]) < EXTENT) & (np.abs(G[:, 1] - center[1]) < EXTENT)]
    res = G[:, 2] - (ground_z(G[:, 0], G[:, 1]) + offset)
    C2 = 2.0
    nc = int(2 * EXTENT / C2)
    cell_id = ((G[:, 1] - y0) // C2).astype(int) * nc + ((G[:, 0] - x0) // C2).astype(int)
    low, has = np.zeros(nc * nc), np.zeros(nc * nc)
    order = np.argsort(cell_id)
    ids, starts = np.unique(cell_id[order], return_index=True)
    for cid, grp in zip(ids, np.split(res[order], starts[1:])):
        low[cid], has[cid] = np.percentile(grp, 40), 1.0
    low, has = low.reshape(nc, nc), has.reshape(nc, nc)
    num, den = gaussian_filter(low * has, 2), gaussian_filter(has, 2)
    corr = np.clip(np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0) * np.clip(den / 0.3, 0, 1), -3, 3)
    corr_f = RegularGridInterpolator((y0 + (np.arange(nc) + 0.5) * C2, x0 + (np.arange(nc) + 0.5) * C2), corr,
                                     bounds_error=False, fill_value=0.0)
    H += corr_f(np.stack([gy.ravel(), gx.ravel()], -1)).reshape(n, n)
    # Walls, shrubs and outcrop near the site: highest reconstructed point per cell (cells with three or more points)
    near = d < 40
    ix = ((P[near, 0] - x0) / CELL).astype(int)
    iy = ((P[near, 1] - y0) / CELL).astype(int)
    top = np.full((n, n), -np.inf)
    cnt = np.zeros((n, n))
    np.maximum.at(top, (iy, ix), P[near, 2])
    np.add.at(cnt, (iy, ix), 1)
    top[cnt < 3] = -np.inf
    # stray points floating above the ground: drop cells more than 2 m above the median of their 5 x 5 neighbourhood
    rel = np.where(np.isfinite(top), top - H, 0.0)
    top[rel > median_filter(rel, size=5) + 2.0] = -np.inf
    top = maximum_filter(top, size=3)
    np.save(os.path.join(args.cache, 'height_ground.npy'), H.astype(np.float32))
    np.save(os.path.join(args.cache, 'height_top.npy'), top.astype(np.float32))
    H = np.maximum(H, top)
    # Sky: where a ground-level photo sees sky, no ground rises in that direction, so terrain that would show above a
    # photo's skyline is lowered until it meets it (the 30 m DEM is a few meters too high on some hills). Worked out
    # on a 1 m grid, beyond 25 m from the site.
    Pz = np.load(os.path.join(args.scene_dir, "poses.npz"))
    K, (W, Hh) = Pz["K"], Pz["wh"]
    fx, fy, ccx, ccy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    n1 = n // 4
    g1x, g1y = np.meshgrid(x0 + (np.arange(n1) + 0.5) * 4 * CELL, y0 + (np.arange(n1) + 0.5) * 4 * CELL)
    far1 = np.hypot(g1x - center[0], g1y - center[1]) > 25
    q1 = np.stack([g1x[far1], g1y[far1], H.reshape(n1, 4, n1, 4).max((1, 3))[far1]], -1)
    dz = np.zeros(len(q1))
    for name, R, t in zip(Pz["names"], Pz["R"], Pz["t"]):
        if (-R.T @ t)[2] - center[2] > 3 or str(name) in args.exclude:
            continue
        sky = skyline_rows(np.asarray(Image.open(os.path.join(args.scene_dir, "dataset", "images", str(name))).convert("RGB"),
                                      dtype=np.float32))
        Xc = q1 @ R.T + t
        ok = Xc[:, 2] > 1
        u = np.where(ok, fx * Xc[:, 0] / np.maximum(Xc[:, 2], 1e-6) + ccx, -1)
        v = np.where(ok, fy * Xc[:, 1] / np.maximum(Xc[:, 2], 1e-6) + ccy, -1)
        ins = ok & (u >= 0) & (u < W) & (v >= 0)
        ins[ins] = v[ins] < sky[u[ins].astype(int)] - 3
        # lower the point until it projects onto the first ground row: Xc moves by R[:, 2] per meter of height
        vt = sky[u[ins].astype(int)] + 1 - ccy
        a, cz = Xc[ins, 1], Xc[ins, 2]
        dz[ins] = np.minimum(dz[ins], np.minimum((fy * a - vt * cz) / (vt * R[2, 2] - fy * R[1, 2]), 0))
    D1 = np.zeros((n1, n1))
    D1[far1] = np.maximum(dz, -40)
    lowered = D1 < -0.1
    D1 = gaussian_filter(minimum_filter(D1, size=3), 1.5)
    H += zoom(D1, 4, order=1)[:n, :n]
    if lowered.any():
        print(f"sky carving: {lowered.mean():.0%} of the 1 m cells lowered, median {np.median(-D1[lowered]):.1f} m, "
              f"95th percentile {np.percentile(-D1[lowered], 95):.1f} m")
    else:  # no photo sees sky over the far ground (Pirka 7 of the second batch)
        print("sky carving: no cells lowered")
    # Free space: nothing stands where a photo was taken (the low drone shots are 0.5-1.5 m above the ground)
    for R, t in zip(Pz["R"], Pz["t"]):
        Cc = -R.T @ t
        if Cc[2] - center[2] < 3:
            m = np.hypot(gx - Cc[0], gy - Cc[1]) < 1.2
            H[m] = np.minimum(H[m], Cc[2] - 0.3)
    H = H.astype(np.float32)
    np.save(hpath, H)
    print(f"height map: DEM offset {offset:.2f} m, point correction median {np.median(corr[has > 0]):.2f} m "
          f"(range {corr.min():.2f}..{corr.max():.2f}), {int(np.isfinite(top).sum())} cells raised to reconstructed points")
def heights_max(H):
    g = (np.arange(H.shape[0]) + 0.5) * CELL - EXTENT
    far = np.hypot(*np.meshgrid(g, g)) > R_NEAR
    return np.array([H.max(), H[far].max()], np.float64)


h_max = heights_max(H)

# 2. Ground texture --------------------------------------------------------------------------------------------------
def push_pull(c, w):
    """Fill the cells with weight 0 from their neighbours over an image pyramid (c: colours times weights)."""
    levels = [(c, w)]
    while min(levels[-1][1].shape) > 2:
        c, w = levels[-1]
        hh, ww = (c.shape[0] + 1) // 2 * 2, (c.shape[1] + 1) // 2 * 2
        c = np.pad(c, ((0, hh - c.shape[0]), (0, ww - c.shape[1]), (0, 0)))
        w = np.pad(w, ((0, hh - w.shape[0]), (0, ww - w.shape[1])))
        levels.append((c.reshape(hh // 2, 2, ww // 2, 2, 3).sum((1, 3)), w.reshape(hh // 2, 2, ww // 2, 2).sum((1, 3))))
    mean = levels[-1][0] / np.maximum(levels[-1][1], 1e-6)[..., None]
    for c, w in reversed(levels[:-1]):
        up = zoom(mean, (2, 2, 1), order=1)[:c.shape[0], :c.shape[1]]
        mean = np.where((w > 0)[..., None], c / np.maximum(w, 1e-6)[..., None], up)
    return mean.astype(np.float32)


tpath = os.path.join(args.cache, "texture.npy")
if os.path.exists(tpath):
    tex = np.load(tpath)
else:
    t0 = time.time()
    Pz = np.load(os.path.join(args.scene_dir, "poses.npz"))
    K, (W, Hh) = Pz["K"], Pz["wh"]
    names = [str(s) for s in Pz["names"]]
    C = np.array([-R.T @ t for R, t in zip(Pz["R"], Pz["t"])])
    photos = [i for i in range(len(names)) if (args.bake_all or C[i, 2] - center[2] < 3) and names[i] not in args.exclude]
    # Sources: (image, world-to-camera R and t, fx, fy, cx, cy, width, height, camera position, weight, farthest
    # painted cell from the site, skyline spread). One vote per camera position: views within 1.5 m of each other share
    # their weight.
    tree = cKDTree(C[photos])
    sources = [(os.path.join(args.scene_dir, "dataset", "images", names[i]), Pz["R"][i], Pz["t"][i], K[0, 0], K[1, 1],
                K[0, 2], K[1, 2], int(W), int(Hh), C[i], 1.0 / len(tree.query_ball_point(C[i], 1.5)), np.inf, 0) for i in photos]
    if args.extra:
        vj = json.load(open(os.path.join(args.extra, "views.json")))
        M = np.array([v["c2w"] for v in vj["views"]])
        tree_e = cKDTree(M[:, :3, 3])
        for v, Mi in zip(vj["views"], M):
            R = Mi[:3, :3].T
            sources.append((os.path.join(args.extra, v["name"]), R, -R @ Mi[:3, 3], vj["fx"], vj["fy"], vj["cx"], vj["cy"],
                            vj["w"], vj["h"], Mi[:3, 3].copy(), args.extra_weight / len(tree_e.query_ball_point(Mi[:3, 3], 1.5)),
                            args.extra_max, 80))
    az = (np.arange(N_AZ) + 0.5) / N_AZ * 2 * np.pi
    rr = R_IN * Q ** (np.arange(N_R) + 0.5)
    A, Rr = np.meshgrid(az, rr)  # (N_R, N_AZ)
    cx_, cy_ = center[0] + Rr * np.sin(A), center[1] + Rr * np.cos(A)
    cell_r = Rr.ravel()
    hi = RegularGridInterpolator((y0 + (np.arange(H.shape[0]) + 0.5) * CELL, x0 + (np.arange(H.shape[1]) + 0.5) * CELL), H)
    cells = np.stack([cx_.ravel(), cy_.ravel(), hi(np.stack([cy_.ravel(), cx_.ravel()], -1)) + 0.02], -1)
    acc, wsum = np.zeros((len(cells), 3)), np.zeros(len(cells))
    best_w, best_i = np.zeros(len(cells)), np.full(len(cells), -1)  # strongest source per cell, for checking transients
    # Reconstructed points standing 0.3 m or more above the ground (walls, shrubs, rocks): they block the view even
    # where the height map has a gap, so a wall in a photo isn't painted onto the ground behind it
    Pr = np.array([p.xyz for p in pycolmap.Reconstruction(os.path.join(args.scene_dir, "dataset", "sparse", "0")).points3D.values()])
    Gr = np.load(os.path.join(args.cache, "height_ground.npy"))
    gi = ((Pr[:, 1] - y0) / CELL).astype(int).clip(0, Gr.shape[0] - 1), ((Pr[:, 0] - x0) / CELL).astype(int).clip(0, Gr.shape[1] - 1)
    objects = Pr[Pr[:, 2] - Gr[gi] > 0.3]
    for si, (path, R, t, fx, fy, ccx, ccy, w_img, h_img, Cs, share_i, max_r, spread) in enumerate(sources):
        dirs, shp = ray_dirs(R.T, fx, fy, ccx, ccy, w_img, h_img, step=2)
        depth = first_hit(H, h_max, Cs, dirs, 1.0).reshape(shp)
        dmax = maximum_filter(depth, size=2)
        Xc = cells @ R.T + t
        z = Xc[:, 2]
        ok = (z > 0.5) & (cell_r <= max_r)
        u = np.full(len(cells), -1.0)
        v = np.full(len(cells), -1.0)
        u[ok], v[ok] = fx * Xc[ok, 0] / z[ok] + ccx, fy * Xc[ok, 1] / z[ok] + ccy
        m = ok & (u > 10) & (u < w_img - 10) & (v > 10) & (v < h_img - 10)
        idx = np.nonzero(m)[0]
        dist = np.linalg.norm(cells[idx] - Cs, axis=1)
        vis = dist <= dmax[(v[idx] / 2).astype(int).clip(0, shp[0] - 1), (u[idx] / 2).astype(int).clip(0, shp[1] - 1)] * 1.03 + 0.3
        idx, dist = idx[vis], dist[vis]
        Oc = objects @ R.T + t
        oz = Oc[:, 2]
        on = oz > 0.3
        ou, ov = fx * Oc[on, 0] / oz[on] + ccx, fy * Oc[on, 1] / oz[on] + ccy
        inb = (ou >= 0) & (ou < w_img) & (ov >= 0) & (ov < h_img)
        zo = np.full((h_img // 4 + 1, w_img // 4 + 1), np.inf)
        np.minimum.at(zo, ((ov[inb] // 4).astype(int), (ou[inb] // 4).astype(int)), oz[on][inb])
        zo = minimum_filter(zo, size=3)
        zc = (cells[idx] @ R.T + t)[:, 2]
        clear = zc <= zo[(v[idx] // 4).astype(int), (u[idx] // 4).astype(int)] * 1.03 + 0.5
        idx, dist = idx[clear], dist[clear]
        if len(idx) == 0:
            continue
        img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
        # If the height map is a little too high far out, a cell would otherwise take sky colors
        below = v[idx] > skyline_rows(img, spread)[u[idx].astype(int)] + 2
        idx, dist = idx[below], dist[below]
        uu, vv = u[idx] - 0.5, v[idx] - 0.5
        iu, iv = np.floor(uu).astype(int), np.floor(vv).astype(int)
        au, av = (uu - iu)[:, None], (vv - iv)[:, None]
        col = ((img[iv, iu] * (1 - au) + img[iv, iu + 1] * au) * (1 - av)
               + (img[iv + 1, iu] * (1 - au) + img[iv + 1, iu + 1] * au) * av)
        dxy = np.hypot(cells[idx, 0] - Cs[0], cells[idx, 1] - Cs[1])
        w = share_i / np.maximum(dxy, 5.0) ** 3
        if args.bake_all:  # steeper views win: sine of the angle below the horizon, squared
            w = w * np.maximum((Cs[2] - cells[idx, 2]) / np.maximum(dist, 1e-3), 0.01) ** 2
        wsum[idx] += w  # idx has no repeats
        stronger = w > best_w[idx]
        best_w[idx[stronger]], best_i[idx[stronger]] = w[stronger], si
        acc[idx] += col * w[:, None]
    seen = wsum > 0
    np.save(os.path.join(args.cache, "best_photo.npy"), best_i.reshape(N_R, N_AZ))
    tex = np.zeros((len(cells), 3), np.float32)
    tex[seen] = acc[seen] / wsum[seen, None]
    tex, seen = tex.reshape(N_R, N_AZ, 3), seen.reshape(N_R, N_AZ)
    # Ground no view sees (mostly behind the outcrop): the colour follows the seen ground around it (a smooth fill),
    # the detail is borrowed from seen ground at the same distance in nearby directions, in overlapping feathered
    # patches (64 x 64 cells, about 6 degrees by 10% of the distance), so neither seams nor bands of a different colour
    # show
    sf = seen.astype(np.float32)
    num = gaussian_filter(tex * sf[..., None], (12, 12, 0), mode=("nearest", "wrap", "nearest"))
    den = gaussian_filter(sf, 12, mode=("nearest", "wrap"))
    known = (den > 0.05).astype(np.float32)
    smooth = push_pull(num / np.maximum(den, 1e-6)[..., None] * known[..., None], known)
    detail = (tex - smooth) * sf[..., None]
    B, step = 64, 32
    win = np.outer(np.hanning(B + 2)[1:-1], np.hanning(B + 2)[1:-1]).astype(np.float32)
    dacc, dw = np.zeros_like(tex), np.zeros(seen.shape, np.float32)
    rng = np.random.default_rng(0)
    for r0 in sorted(set(range(0, N_R - B + 1, step)) | {N_R - B}):
        rs = seen[r0:r0 + B]
        cov = np.concatenate([np.zeros((B, 1)), np.concatenate([rs, rs[:, :B]], 1).cumsum(1)], 1)
        frac = (cov[:, B:B + N_AZ] - cov[:, :N_AZ]).sum(0) / (B * B)  # seen share of the window starting at each azimuth
        cand = np.flatnonzero(frac >= 0.9)
        if len(cand) == 0:
            continue
        for a0 in range(0, N_AZ, step):
            tgt = (a0 + np.arange(B)) % N_AZ
            need = ~rs[:, tgt]
            if not need.any():
                continue
            gap = np.abs((cand - a0 + N_AZ // 2) % N_AZ - N_AZ // 2)
            p = np.exp(-(gap / (N_AZ / 6)) ** 2)  # mostly within 60 degrees
            src = (rng.choice(cand, p=p / p.sum()) + np.arange(B)) % N_AZ
            wp = win * rs[:, src] * need
            dacc[r0:r0 + B, tgt] += detail[r0:r0 + B][:, src] * wp[..., None]
            dw[r0:r0 + B, tgt] += wp
    got = dw > 1e-3
    tex = np.where(seen[..., None], tex, smooth + np.where(got[..., None], dacc / np.maximum(dw, 1e-6)[..., None], 0))
    tex = tex.astype(np.float32)
    np.save(tpath, tex)
    print(f"texture: {len(photos)} ground-level photos + {len(sources) - len(photos)} extra views, {seen.mean():.0%} of "
          f"cells seen, {(got & ~seen).mean():.0%} given borrowed detail, {time.time() - t0:.0f} s")
    # top-down preview, 1 px = 0.26 m
    n = 2000
    g = (np.arange(n) + 0.5) / n * 2 * R_OUT - R_OUT
    gx, gy = np.meshgrid(g, -g)
    r = np.hypot(gx, gy)
    ia = ((np.arctan2(gx, gy) % (2 * np.pi)) / (2 * np.pi) * N_AZ).astype(int) % N_AZ
    ir = (np.log(np.maximum(r, R_IN) / R_IN) / math.log(Q)).astype(int).clip(0, N_R - 1)
    prev = tex[ir, ia].clip(0, 255).astype(np.uint8)
    prev[(r < R_IN) | (r > R_OUT)] = 255
    Image.fromarray(prev).save(os.path.join(args.cache, "texture_topdown.png"))
    seen_px = seen[ir, ia] | (r < R_IN) | (r > R_OUT)
    prev[~seen_px] = (prev[~seen_px] * 0.6 + np.array([255, 0, 255]) * 0.4).astype(np.uint8)
    Image.fromarray(prev).save(os.path.join(args.cache, "texture_topdown_seen.png"))


@njit(parallel=True)
def sample_texture_lod(levels, hx, hy, cx, cy, lod):
    """Like sample_texture, from radially pre-blurred copies of the texture (levels[k]: a 2^k cell box filter along
    the distance), blending the two levels around each sample's lod. Ground seen a few degrees below the horizon
    covers many cells along the view direction per pixel; one sample there aliases the texture into ripples."""
    out = np.zeros((hx.shape[0], 3), np.float32)
    lq = math.log(Q)
    nl = levels.shape[0]
    for i in prange(hx.shape[0]):
        dx, dy = hx[i] - cx, hy[i] - cy
        fa = (math.atan2(dx, dy) % (2 * math.pi)) / (2 * math.pi) * N_AZ - 0.5
        fr = math.log(max(math.hypot(dx, dy), R_IN) / R_IN) / lq - 0.5
        ia, ir = int(math.floor(fa)), int(math.floor(fr))
        aa, ar = fa - ia, fr - ir
        ir0, ir1 = min(max(ir, 0), N_R - 1), min(max(ir + 1, 0), N_R - 1)
        ia0, ia1 = ia % N_AZ, (ia + 1) % N_AZ
        l = min(max(lod[i], 0.0), nl - 1.0)
        l0 = int(math.floor(l))
        l1 = min(l0 + 1, nl - 1)
        al = l - l0
        for k in range(3):
            v0 = ((levels[l0, ir0, ia0, k] * (1 - aa) + levels[l0, ir0, ia1, k] * aa) * (1 - ar)
                  + (levels[l0, ir1, ia0, k] * (1 - aa) + levels[l0, ir1, ia1, k] * aa) * ar)
            v1 = ((levels[l1, ir0, ia0, k] * (1 - aa) + levels[l1, ir0, ia1, k] * aa) * (1 - ar)
                  + (levels[l1, ir1, ia0, k] * (1 - aa) + levels[l1, ir1, ia1, k] * aa) * ar)
            out[i, k] = v0 * (1 - al) + v1 * al
    return out


@njit(parallel=True)
def sample_texture(tex, hx, hy, cx, cy):
    out = np.zeros((hx.shape[0], 3), np.float32)
    lq = math.log(Q)
    for i in prange(hx.shape[0]):
        dx, dy = hx[i] - cx, hy[i] - cy
        fa = (math.atan2(dx, dy) % (2 * math.pi)) / (2 * math.pi) * N_AZ - 0.5
        fr = math.log(max(math.hypot(dx, dy), R_IN) / R_IN) / lq - 0.5
        ia, ir = int(math.floor(fa)), int(math.floor(fr))
        aa, ar = fa - ia, fr - ir
        ir0, ir1 = min(max(ir, 0), N_R - 1), min(max(ir + 1, 0), N_R - 1)
        ia0, ia1 = ia % N_AZ, (ia + 1) % N_AZ
        for k in range(3):
            out[i, k] = ((tex[ir0, ia0, k] * (1 - aa) + tex[ir0, ia1, k] * aa) * (1 - ar)
                         + (tex[ir1, ia0, k] * (1 - aa) + tex[ir1, ia1, k] * aa) * ar)
    return out


# 3. Composite -------------------------------------------------------------------------------------------------------
def ramp(x, a, b):
    s = np.clip((x - a) / (b - a), 0, 1)
    return s * s * (3 - 2 * s)


lo, hi_r = args.band
# Level k: a 2^k cell box filter along the distance, and from k = 3 a Gaussian around the circle too (sigma 2^(k-2)
# cells, 2.8 degrees at k = 7). Filtered only along the distance, each direction keeps its own average colour, and the
# far ground shows as fine vertical stripes, which ArtiFixer turns into a fence along the horizon
_lv = [tex]
for _k in range(1, 8):
    _l = uniform_filter1d(tex, 2 ** _k, axis=0, mode="nearest")
    _lv.append(gaussian_filter1d(_l, 2 ** (_k - 2), axis=1, mode="wrap") if _k >= 3 else _l)
LEVELS = np.stack(_lv).astype(np.float32)
# Rocks: the ground height follows the reconstructed points, so an outcrop counts as terrain and would be painted over
# with ground. Keep the views as they are wherever reconstructed points stand more than 1 m above the smoothed ground
# (about 10 m), spread by 2 m.
rpath = os.path.join(args.cache, "rock.npy")
if os.path.exists(rpath):
    ROCK = np.load(rpath)
else:
    Gr = np.load(os.path.join(args.cache, "height_ground.npy"))
    Pr = np.array([p.xyz for p in pycolmap.Reconstruction(os.path.join(args.scene_dir, "dataset", "sparse", "0")).points3D.values()])
    ix, iy = ((Pr[:, 0] - x0) / CELL).astype(int), ((Pr[:, 1] - y0) / CELL).astype(int)
    ok = (ix >= 0) & (iy >= 0) & (ix < Gr.shape[1]) & (iy < Gr.shape[0])
    up = Pr[ok, 2] - gaussian_filter(Gr, 40)[iy[ok], ix[ok]] > 1.0
    cnt = np.zeros(Gr.shape, np.float32)
    np.add.at(cnt, (iy[ok][up], ix[ok][up]), 1)
    ROCK = gaussian_filter((maximum_filter(gaussian_filter(cnt, 4) > 0.05, size=17)).astype(np.float32), 2)
    np.save(rpath, ROCK)
if args.occluder:
    # Rock surface from the splat, on 1 m cells (enough splats per cell for a robust height): the 95th percentile
    # height of the opaque splats over each rock cell with at least 8, a cell more than 2.5 m above its neighbours'
    # median cut down as a floater, then laid over the height map where it is higher
    k_v = 0.8 / cfg["diameter"]
    hd = math.radians(cfg["heading"])
    turn = np.array([[math.cos(hd), 0, math.sin(hd)], [0, 1, 0], [-math.sin(hd), 0, math.cos(hd)]])
    Rv = turn @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    sb = np.fromfile(args.occluder, dtype=np.uint8).reshape(-1, 32)
    sp = center + (sb[:, :12].copy().view(np.float32).reshape(-1, 3).astype(np.float64) / k_v) @ Rv
    F = 4  # fine cells per coarse cell
    nc = H.shape[0] // F
    ix, iy = ((sp[:, 0] - x0) / CELL).astype(int), ((sp[:, 1] - y0) / CELL).astype(int)
    # rock-like splats only: floaters over the rock are sky-coloured blobs or long needles
    rgb = sb[:, 24:27].astype(np.float32)
    skylike = (rgb[:, 2] - rgb[:, 0] > -8) & (rgb.mean(1) > 150)
    sc = np.sort(sb[:, 12:24].copy().view(np.float32).reshape(-1, 3) / k_v, 1)
    rocklike = ~skylike & (sc[:, 2] < 4 * np.maximum(sc[:, 1], 1e-4)) & (sc[:, 2] < 1.5)
    ok = (sb[:, 27] > 127) & rocklike & (ix >= 0) & (iy >= 0) & (ix < nc * F) & (iy < nc * F)
    ok &= ROCK[iy.clip(0, H.shape[0] - 1), ix.clip(0, H.shape[1] - 1)] > 0.5
    flat = (iy[ok] // F) * nc + ix[ok] // F
    z = sp[ok, 2]
    order = np.lexsort((z, flat))
    flat, z = flat[order], z[order]
    cells, start, count = np.unique(flat, return_index=True, return_counts=True)
    keep = count >= 8
    top = np.full(nc * nc, -np.inf)
    top[cells[keep]] = z[start[keep] + (0.85 * (count[keep] - 1)).astype(int)]
    top = top.reshape(nc, nc)
    Hc = H[: nc * F, : nc * F].reshape(nc, F, nc, F).max((1, 3))
    raise_ = np.where(np.isfinite(top), np.maximum(top - Hc, 0), 0)
    raise_ = np.minimum(raise_, median_filter(raise_, size=3) + 2.5)  # rock pinnacles stay, floaters go
    print(f"occluder: {int((raise_ > 0.5).sum())} rock cells of 1 m raised, up to {raise_.max():.1f} m")
    # bilinear, not 1 m boxes: box tops seen from a few metres up draw a staircase along the rock's outline
    up = zoom(np.where(raise_ > 0, Hc + raise_, Hc - 30.0), F, order=1)
    H[: nc * F, : nc * F] = np.maximum(H[: nc * F, : nc * F], up)
    h_max = heights_max(H)
if args.occluder:
    Gs = gaussian_filter(np.load(os.path.join(args.cache, "height_ground.npy")), 40)
    ROCK = gaussian_filter(maximum_filter(H - Gs > 0.8, size=3).astype(np.float32), 1) * (ROCK > 0.5)
# Rays passing within 0.7 m over a rock (its rough top, which the occluder smooths) keep the render: painting them
# as sky or ground cuts the rock's top flat
DISK = np.hypot(*np.mgrid[-2:3, -2:3]) <= 2.2
rock_zone = maximum_filter(ROCK > 0.5, footprint=DISK)
H_HALO = np.where(rock_zone, maximum_filter(H + 0.7 * (ROCK > 0.5), footprint=DISK), H).astype(H.dtype)
h_max_halo = heights_max(H_HALO)
SKY_DAZ, SKY_DEL, SKY_EL0, SKY_EL1 = 0.2, 0.1, -1.0, 25.0  # panorama cells and elevation range, degrees
if args.sky:
    t0 = time.time()
    Pz = np.load(os.path.join(args.scene_dir, "poses.npz"))
    K, (W, Hh) = Pz["K"], (int(v) for v in Pz["wh"])
    names = [str(n) for n in Pz["names"]]
    C = np.array([-R.T @ t for R, t in zip(Pz["R"], Pz["t"])])
    n_az, n_el = int(round(360 / SKY_DAZ)), int(round((SKY_EL1 - SKY_EL0) / SKY_DEL))
    acc, wsum = np.zeros((n_el * n_az, 3)), np.zeros(n_el * n_az)
    acc_b, wsum_b = np.zeros((n_el * n_az, 3)), np.zeros(n_el * n_az)
    step = 3
    used = 0
    for i in range(len(names)):
        if C[i, 2] - center[2] > 3 or names[i] in args.exclude:
            continue
        dirs, shp = ray_dirs(Pz["R"][i].T, K[0, 0], K[1, 1], K[0, 2], K[1, 2], W, Hh, step=step)
        el = np.degrees(np.arcsin(np.clip(dirs[:, 2], -1, 1)))
        cand = np.flatnonzero((el > SKY_EL0) & (el < SKY_EL1))
        far = cand[~np.isfinite(first_hit(H, h_max, C[i], dirs[cand], 0.3))]
        if len(far) == 0:
            continue
        img = Image.open(os.path.join(args.scene_dir, "dataset", "images", names[i])).convert("RGB")
        img = np.asarray(img.resize((shp[1], shp[0]), Image.BOX), np.float64)
        # Only the photo's sky (the run of sky-like pixels from the top of each column), and just under it the horizon
        # band (distant hills): rocks the height map misses would otherwise end up in the sky
        run = skyline_rows(img)
        row = np.repeat(np.arange(shp[0]), shp[1])
        col = np.tile(np.arange(shp[1]), shp[0])
        img = img.reshape(-1, 3)
        band = int(round(1.5 / np.degrees(step / K[1, 1])))
        in_sky = row[far] < run[col[far]]
        in_band = ~in_sky & (row[far] < run[col[far]] + band) & (el[far] < 1.5)
        bnd = far[in_band]
        far = far[in_sky]
        if len(far) + len(bnd) == 0:
            continue
        uu, vv = np.meshgrid((np.arange(shp[1]) + 0.5) / shp[1] * 2 - 1, (np.arange(shp[0]) + 0.5) / shp[0] * 2 - 1)
        wc = np.clip(1 - (uu ** 2 + vv ** 2).ravel() / 2, 0, 1) ** 2  # favour each photo's centre, so seams blend
        for sel, a_, w_ in ((far, acc, wsum), (bnd, acc_b, wsum_b)):
            az = np.degrees(np.arctan2(dirs[sel, 0], dirs[sel, 1])) % 360
            cell = (((el[sel] - SKY_EL0) / SKY_DEL).astype(int) * n_az + (az / SKY_DAZ).astype(int) % n_az)
            for k in range(3):
                a_[:, k] += np.bincount(cell, img[sel, k] * wc[sel], minlength=n_el * n_az)
            w_ += np.bincount(cell, wc[sel], minlength=n_el * n_az)
        used += 1
    acc, wsum = acc.reshape(n_el, n_az, 3), wsum.reshape(n_el, n_az)
    acc_b, wsum_b = acc_b.reshape(n_el, n_az, 3), wsum_b.reshape(n_el, n_az)
    SKY = push_pull(acc, wsum)
    seen_b = wsum_b > 0
    SKY[seen_b] = (acc[seen_b] + acc_b[seen_b]) / (wsum[seen_b] + wsum_b[seen_b])[:, None]
    wsum = wsum + wsum_b
    SKY = gaussian_filter(SKY, (1, 1, 0), mode=("nearest", "wrap", "nearest"))
    print(f"sky: {used} ground-level photos, {(wsum > 0).mean():.0%} of the panorama seen up to {SKY_EL1:.0f} degrees, "
          f"{time.time() - t0:.0f} s")
    np.savez(os.path.join(args.cache, "sky_panorama.npz"), sky=SKY.astype(np.float32), seen=wsum.astype(np.float32),
             daz=SKY_DAZ, del_=SKY_DEL, el0=SKY_EL0)  # for env_build.py
    prev = np.flipud(SKY[: int(15 / SKY_DEL)]).clip(0, 255).astype(np.uint8)
    seen = np.flipud(wsum[: int(15 / SKY_DEL)] > 0)
    Image.fromarray(prev).save(os.path.join(args.cache, "sky_panorama.png"))
    prev[~seen] = (prev[~seen] * 0.6 + np.array([255, 0, 255]) * 0.4).astype(np.uint8)
    Image.fromarray(prev).save(os.path.join(args.cache, "sky_panorama_seen.png"))
for pair in args.views:
    src, dst, *near_dir = pair.split(":")  # optional third field: near_objects.py silhouettes rendered for these views
    os.makedirs(dst, exist_ok=True)
    vj = json.load(open(os.path.join(src, "views.json")))
    t0, frac = time.time(), []
    for v in vj["views"]:
        M = np.array(v["c2w"])
        dirs, shp = ray_dirs(M[:3, :3], vj["fx"], vj["fy"], vj["cx"], vj["cy"], vj["w"], vj["h"])
        t = first_hit(H, h_max, M[:3, 3], dirs, 0.3)
        hit = np.isfinite(t)
        t_halo = first_hit(H_HALO, h_max_halo, M[:3, 3], dirs, 0.3)
        halo = np.isfinite(t_halo) & ~(t_halo > t - 0.3)  # stopped earlier than the real surface: passed over a rock
        if near_dir:
            # The rocks, boulders and walls themselves, as the splat draws them (red on the viewer's light grey):
            # exact outlines, so this replaces the halo
            nm = np.asarray(Image.open(os.path.join(near_dir[0], v["name"])).convert("RGB"), np.float32)
            # closed (the splats leave gaps along a rock's top, which would let the sky in between) and grown 2 px
            ob = binary_closing(1 - nm[..., 1] / 245 > 0.35, structure=np.hypot(*np.mgrid[-5:6, -5:6]) <= 5.2)
            halo = maximum_filter(ob, size=5).ravel()
        hp = M[:3, 3] + dirs * np.where(hit, t, 0)[:, None]
        r = np.hypot(hp[:, 0] - center[0], hp[:, 1] - center[1])
        gi = (((hp[:, 1] - y0) / CELL).astype(int).clip(0, H.shape[0] - 1), ((hp[:, 0] - x0) / CELL).astype(int).clip(0, H.shape[1] - 1))
        ground = np.where(hit, 1 - ROCK[gi], 0)
        fade = 1.0 if args.offmap else 1 - ramp(r, hi_r - 50, hi_r)
        offmap = ~hit & (dirs[:, 2] < 0)
        alpha = np.where(hit, ramp(r, lo, lo + 6) * fade * ground, offmap if args.offmap else 0).astype(np.float32)
        alpha[halo] = 0
        img = np.asarray(Image.open(os.path.join(src, v["name"])).convert("RGB"), dtype=np.float32).reshape(-1, 3)
        m = alpha > 0
        out = img.copy()
        if m.any():
            # Pixel footprint along the view direction on the ground, in texture cells (cells are (Q - 1) * r long)
            foot = t[m] / vj["fx"] / np.maximum(-dirs[m, 2], 0.002)
            lod = np.log2(np.maximum(foot / ((Q - 1) * np.maximum(r[m], R_IN)), 1.0)).astype(np.float64)
            if args.offmap:  # off the map: the outermost ring in the ray's direction, fully filtered
                far_xy = M[:3, 3][:2] + dirs[:, :2] / np.maximum(np.hypot(dirs[:, 0], dirs[:, 1]), 1e-6)[:, None] * (R_OUT - 1)
                om = offmap[m]
                hp[m & offmap, :2] = far_xy[m & offmap]
                lod[om] = len(LEVELS) - 1
            col = sample_texture_lod(LEVELS, hp[m, 0], hp[m, 1], center[0], center[1], lod)
            out[m] = img[m] * (1 - alpha[m, None]) + col * alpha[m, None]
        if args.sky:
            sm = ~hit & (dirs[:, 2] >= 0) & ~halo
            el = np.degrees(np.arcsin(np.clip(dirs[sm, 2], -1, 1)))
            az = np.degrees(np.arctan2(dirs[sm, 0], dirs[sm, 1])) % 360
            fr, fa = (el - SKY_EL0) / SKY_DEL - 0.5, az / SKY_DAZ - 0.5
            col = np.stack([map_coordinates(SKY[..., k], [fr, fa], order=1, mode="grid-wrap") for k in range(3)], -1)
            w = (1 - ramp(el, args.sky_top, args.sky_top + 1.5))[:, None]
            out[sm] = out[sm] * (1 - w) + col * w
        Image.fromarray(out.reshape(shp[0], shp[1], 3).clip(0, 255).astype(np.uint8)).save(os.path.join(dst, v["name"]))
        if args.alpha:
            # out to 150-300 m only: beyond, ArtiFixer turns the smooth far paint into a fence-like band
            far = np.where(hit, ramp(r, lo, lo + 6) * (1 - ramp(r, 150, 300)) * ground, 0).astype(np.float32) * ~halo
            os.makedirs(os.path.join(dst, "alpha"), exist_ok=True)
            Image.fromarray((far.reshape(shp) * 255).round().astype(np.uint8)).save(os.path.join(dst, "alpha", v["name"]))
            # and where the view sees terrain at all (the rest is sky), for finding the skyline
            os.makedirs(os.path.join(dst, "hit"), exist_ok=True)
            terrain = hit | (dirs[:, 2] < 0)
            Image.fromarray((terrain.reshape(shp) * 255).astype(np.uint8)).save(os.path.join(dst, "hit", v["name"]))
        frac.append(m.mean())
    json.dump(vj, open(os.path.join(dst, "views.json"), "w"), indent=1)
    print(f"{len(vj['views'])} views from {src}: {np.mean(frac):.0%} of pixels replaced on average, "
          f"{time.time() - t0:.0f} s -> {dst}")

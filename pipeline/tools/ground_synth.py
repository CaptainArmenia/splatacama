"""Trial: a synthesised ground texture for the land around a site, from the site's own drone photos.

Beyond what the photo mosaic covers (env_build.py photo_mosaic: the ground the photos saw at 20 degrees or steeper,
some tens of metres out), the terrain's texture is a Sentinel-2 image at 10 m a pixel. Here the land out to a few
hundred metres gets the ground's own look instead -- its bushes, stones, bare patches -- grown from pieces of the
drone's photos:

1. Exemplars: each drone photo laid flat on the terrain on its own (not blended with the others, so nothing ghosts),
   where it looks down at the ground at --graze degrees or steeper, away from the walls, the sea and steep ground.
2. Synthesis: the land is divided into cells a few metres across with wandering borders, each a piece of an
   exemplar turned any way round, lighter or darker as the satellite says the land is there and in drifts of its own;
   neighbours blend along their borders.
3. Only the pieces' fine structure is kept: the result over its own broad colour (blurred to --broad metres), times
   the terrain texture's broad colour. So the land keeps the satellite's colours and light and dark areas.
4. The layer for env_build.py --ground-synth: that fine structure in the terrain texture's log-polar layout, as a
   multiplier (1: no change) where it shows (land that isn't steep or by the shore, fading out toward --reach), and
   its coverage. env_build.py puts both in the terrain's glb beside the texture, which stays as it was: the app
   multiplies the land's colour by the layer after its own colouring and light (its sand tint goes by brightness,
   and turned a texture with the structure baked in into pale and grey blotches).

Usage: ground_synth.py <scene id> <env_build.py --synth-dump .npz> <out layer .npz> [--preview jpg] ...
"""
import argparse
import json
import math
import os

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, binary_erosion, uniform_filter

WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("scene_id")
ap.add_argument("dump")
ap.add_argument("out")
ap.add_argument("--res", type=float, default=0.2, help="metres per pixel of the synthesis")
ap.add_argument("--reach", type=float, default=480.0, help="metres: the synthesis fades out toward this")
ap.add_argument("--graze", type=float, default=40.0, help="degrees: exemplars only where a photo looks down this steeply")
ap.add_argument("--cell", type=float, default=6.0, help="metres: the cells' size")
ap.add_argument("--bend", type=float, default=1.2, help="metres: how far the cells' borders wander")
ap.add_argument("--soft", type=float, default=0.5, help="metres: neighbours blend over this either side of a border")
ap.add_argument("--ortho-from", type=float, default=14.0, help="metres: the top-down image counts from this far out")
ap.add_argument("--broad", type=float, default=4.0, help="metres: colours broader than this stay the satellite's")
ap.add_argument("--preview", help="top-down pictures: <preview>_exemplars.jpg, _near.jpg, _far.jpg")
ap.add_argument("--lighter", type=float, default=0.5, help="typical land takes pieces this much lighter than the exemplars' typical (in their spread): the ground by the walls is stonier than the land around")
ap.add_argument("--near-to", type=float, default=50.0, help="metres: the structure is at full strength out to here")
ap.add_argument("--far-from", type=float, default=190.0, help="metres: ... and down to --far-strength from here on")
ap.add_argument("--far-strength", type=float, default=0.25)
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--streaks", type=float, default=0.4, help="pieces whose edges run one way more than this (0-1) are left out")
ap.add_argument("--drift", type=float, default=0.3, help="how much the land's cover varies in drifts (in the exemplars' own spread)")
ap.add_argument("--exemplars-only", action="store_true")
args = ap.parse_args()

cfg = json.load(open(os.path.join(WORK, "scenes.json")))[args.scene_id]
c = np.array(cfg["center"], np.float64)
D = np.load(args.dump)
tr, W, r0, qt, under = D["tr"], int(D["tex_width"]), float(D["r0"]), float(D["qt"]), float(D["under"])
nrow = len(tr)
rng = np.random.default_rng(args.seed)


def ramp(x, a, b):
    s = np.clip((x - a) / (b - a), 0, 1)
    return s * s * (3 - 2 * s)


def polar_at(a, x, y):
    """A log-polar texture layer at points (metres east, north)."""
    rr = np.hypot(x, y)
    ri = (np.log(np.maximum(rr, r0) / r0) / math.log(qt) - 0.5).ravel().clip(0, nrow - 1)
    ai = ((np.arctan2(x, y) % (2 * np.pi)) / (2 * np.pi) * W - 0.5).ravel()
    if a.ndim == 2:
        return map_coordinates(a, [ri, ai], order=1, mode="grid-wrap").reshape(x.shape)
    return np.stack([map_coordinates(a[..., ch], [ri, ai], order=1, mode="grid-wrap") for ch in range(a.shape[-1])],
                    -1).reshape(x.shape + (a.shape[-1],))


def grid(half, res):
    n = int(round(2 * half / res))
    g = (np.arange(n) + 0.5) * res - half
    return np.meshgrid(g, -g)  # rows north to south


# 1. Exemplars -------------------------------------------------------------------------------------------------------
def exemplars(half=110.0, fine=0.1):
    scene_dir = os.path.join(WORK, cfg["source"].replace(" ", "_"))
    Pz = np.load(os.path.join(scene_dir, "poses.npz"))
    K, names = Pz["K"], [str(n) for n in Pz["names"]]
    Wi, Hi = (int(v) for v in Pz["wh"])
    gx, gy = grid(half, fine)
    n = gx.shape[0]
    z = polar_at(D["height"], gx, gy)
    ok_ground = (polar_at(D["gentle"], gx, gy) > 0.8) & (np.hypot(gx, gy) > under - 3)
    P = np.stack([c[0] + gx, c[1] + gy, z], -1).reshape(-1, 3).astype(np.float32)
    S = 4
    Ws, Hs = Wi // S + 1, Hi // S + 1
    f = int(round(args.res / fine))
    bank = []
    for i, name in enumerate(names):
        R, t = Pz["R"][i].astype(np.float32), Pz["t"][i].astype(np.float32)
        C = -R.T @ t
        Xc = P @ R.T + t
        zc = Xc[:, 2]
        zs = np.maximum(zc, 1e-3)
        u, v = K[0, 0] * Xc[:, 0] / zs + K[0, 2], K[1, 1] * Xc[:, 1] / zs + K[1, 2]
        inside = (zc > 1.0) & (u > 2) & (u < Wi - 3) & (v > 2) & (v < Hi - 3)
        idx = np.flatnonzero(inside)
        if len(idx) < 2000:
            continue
        d = P[idx] - C
        dist = np.linalg.norm(d, axis=1)
        graze = -d[:, 2] / dist
        flat = (v[idx] / S).astype(np.int64) * Ws + (u[idx] / S).astype(np.int64)
        zb = np.full(Ws * Hs, np.inf, np.float32)
        np.minimum.at(zb, flat, zc[idx])
        # (not the frame's corners, where the lens is softest and darkest)
        off = np.hypot((u[idx] - Wi / 2) / (Wi / 2), (v[idx] - Hi / 2) / (Wi / 2))
        keep = (graze > math.sin(math.radians(args.graze))) & (zc[idx] <= zb[flat] * 1.03 + 0.5) & (off < 1.05) \
            & ok_ground.ravel()[idx]
        uu, vv = u[idx] - 0.5, v[idx] - 0.5
        mask_path = os.path.join(scene_dir, "dataset", "masks", os.path.splitext(name)[0] + ".png")
        if os.path.exists(mask_path):
            m = np.asarray(Image.open(mask_path).convert("L").resize((Wi, Hi)))
            keep &= m[vv.round().astype(int).clip(0, Hi - 1), uu.round().astype(int).clip(0, Wi - 1)] > 128
        if keep.sum() * fine * fine < 150:  # square metres
            continue
        img = np.asarray(Image.open(os.path.join(scene_dir, "dataset", "images", name)).convert("RGB"), np.float32)
        # (a pixel of the flat picture covers several of the photo's close by and less than one far off: the photo
        # blurred to about the flat picture's pixel where it is finer)
        idx, uu, vv, dist = idx[keep], uu[keep], vv[keep], dist[keep]
        px_m = dist / K[0, 0]  # metres a photo pixel spans, about
        blur = np.clip(0.5 * fine / px_m, 0, 4)
        levels = [img] + [gaussian_filter(img, (s_, s_, 0)) for s_ in (1.0, 2.0, 4.0)]
        lv = np.interp(blur, [0.5, 1.0, 2.0, 4.0], [0, 1, 2, 3])
        iu, iv = np.floor(uu).astype(int), np.floor(vv).astype(int)
        au, av = (uu - iu)[:, None], (vv - iv)[:, None]
        col = np.zeros((len(idx), 3), np.float32)
        for k in range(4):
            wk = np.clip(1 - np.abs(lv - k), 0, 1)[:, None]
            if wk.max() <= 0:
                continue
            L = levels[k]
            col += wk * ((L[iv, iu] * (1 - au) + L[iv, iu + 1] * au) * (1 - av)
                         + (L[iv + 1, iu] * (1 - au) + L[iv + 1, iu + 1] * au) * av)
        rgb = np.zeros((n * n, 3), np.float32)
        ok = np.zeros(n * n, bool)
        rgb[idx], ok[idx] = col, True
        rgb, ok = rgb.reshape(n, n, 3), ok.reshape(n, n)
        # water by its colour, and the white water beside it
        ok &= ~gaussian_filter(((rgb[..., 2] > rgb[..., 0] + 12) & (rgb.mean(-1) > 50) & ok).astype(np.float32), 8) .__gt__(0.05)
        ys, xs = np.nonzero(ok)
        if len(ys) * fine * fine < 150:
            continue
        y0, y1, x0, x1 = ys.min() // f * f, (ys.max() // f + 1) * f, xs.min() // f * f, (xs.max() // f + 1) * f
        crop, okc = rgb[y0:y1, x0:x1], ok[y0:y1, x0:x1]
        h_, w_ = crop.shape[0] // f, crop.shape[1] // f
        small = crop.reshape(h_, f, w_, f, 3).mean((1, 3))
        oks = okc.reshape(h_, f, w_, f).all((1, 3))
        bank.append((name, small, oks, float(np.degrees(np.arcsin(np.median(graze[keep]))))))
        print(f"  {name}: {oks.sum() * args.res ** 2:.0f} m2 at {bank[-1][3]:.0f} degrees (median), camera {C[2] - np.median(z):.0f} m up")
    return bank


bank = exemplars()
# ... and the drone's own top-down image of the site (drone_ortho.py: 1 cm, the walls and outcrops transparent), away
# from the enclosure
ortho_path = os.path.join(WORK, cfg.get("build", {}).get("colour_ortho", ""))
if os.path.isfile(ortho_path):
    o = np.asarray(Image.open(ortho_path).convert("RGBA"), np.float32)
    f = int(round(args.res / 0.01))
    n_ = o.shape[0] // f
    o = o[:n_ * f, :n_ * f].reshape(n_, f, n_, f, 4)
    # (its transparent cells are whatever stands above the ground: the walls, but also the outcrops and bushes, which
    # belong to the ground's look; the walls are left out by distance instead. Unseen cells are black.)
    small, valid = o[..., :3].mean((1, 3)), (o[..., :3].sum(-1) > 0).all((1, 3))
    g_ = (np.arange(n_) + 0.5) * args.res - n_ * args.res / 2
    valid &= np.hypot(*np.meshgrid(g_, g_)) > args.ortho_from
    bank.append(("drone_ortho", small, valid, 90.0))
    print(f"  drone_ortho: {valid.sum() * args.res ** 2:.0f} m2")
print(f"exemplars: {len(bank)} photos, {sum(b[2].sum() for b in bank) * args.res ** 2:.0f} m2 in all")
if args.preview:
    cols = 4
    tiles = []
    for name, small, oks, g in bank:
        im = small.copy()
        im[~oks] = [255, 0, 255]
        tiles.append(Image.fromarray(im.clip(0, 255).astype(np.uint8)))
    cw, ch = max(t.size[0] for t in tiles), max(t.size[1] for t in tiles)
    sheet = Image.new("RGB", (cols * cw, ((len(tiles) + cols - 1) // cols) * ch), (40, 40, 40))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * cw, (k // cols) * ch))
    sheet.save(args.preview + "_exemplars.jpg", quality=92)
if args.exemplars_only:
    raise SystemExit


# 2. Synthesis -------------------------------------------------------------------------------------------------------
# The land is divided into cells some metres across around scattered points, with borders bent by noise, and each cell
# is a piece of an exemplar, turned any way round, about as light or dark as the land should be there. Neighbours
# blend over half a metre along their border. (Image quilting was tried first: square pieces chosen to agree where
# they overlap. With this little exemplar, a few thousand square metres in odd shapes, it either laid one piece
# everywhere, which showed as a weave, or forced unlike pieces side by side, which showed as a checkerboard.)
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

half = args.reach + 20
gx, gy = grid(half, args.res)
N = gx.shape[0]
rr = np.hypot(gx, gy)
G = polar_at(D["base"], gx, gy)  # the terrain texture's land colours, steered to the mosaic's near it
shows = ramp(polar_at(D["gentle"], gx, gy), 0.5, 0.95) * ramp(rr, under - 12, under - 2) * (1 - ramp(rr, 0.75 * args.reach, args.reach))
g_lum = G.mean(-1)
print(f"synthesis: {N} x {N} pixels at {args.res} m, land that takes it: {shows.mean():.0%}")


def drifts(n, scales, seed):
    """Smooth noise (mean 0, spread 1) with features of the given sizes (pixels)."""
    r_ = np.random.default_rng(seed)
    total = np.zeros((n, n), np.float32)
    for sc in scales:
        m = max(int(n / sc * 2) + 2, 4)
        coarse = gaussian_filter(r_.normal(size=(m, m)).astype(np.float32), 1.0, mode="wrap")
        coarse /= coarse.std()
        yy = (np.arange(n) + 0.5) / n * (m - 1)
        total += map_coordinates(coarse, np.meshgrid(yy, yy, indexing="ij"), order=1)
    return total / total.std()


# Where a cell's piece may be centred in each exemplar: ground for `clear` metres around, and what the ground there
# looks like over the cell (its mean brightness, and how much its edges run one way: laid-flat photos of ground whose
# height is off, or of something standing, are streaks)
clear = 0.45 * args.cell
spots = []  # (exemplar, row, col, brightness)
for b, (name, small, oks, g) in enumerate(bank):
    room = distance_transform_edt(np.pad(oks, 1))[1:-1, 1:-1] * args.res
    lum = small.mean(-1)
    sgm = 0.35 * args.cell / args.res
    area = np.maximum(gaussian_filter(oks.astype(np.float32), sgm), 1e-3)
    mean = gaussian_filter(lum * oks, sgm) / area
    gy_, gx_ = np.gradient(gaussian_filter(lum, 1.0))
    jxx, jyy, jxy = (gaussian_filter(v * oks, sgm) / area for v in (gx_ * gx_, gy_ * gy_, gx_ * gy_))
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(jxx + jyy, 1e-6)
    ok = (room > clear) & (coherence < args.streaks)
    ys, xs = np.nonzero(ok)
    spots.append(np.stack([np.full(len(ys), b), ys, xs, mean[ys, xs]], -1))
    print(f"  {name}: room for a cell's centre on {ok.sum() * args.res ** 2:.0f} m2 "
          f"({(room > clear).sum() * args.res ** 2:.0f} m2 before leaving out streaks)")
spots = np.concatenate(spots)
if len(spots) < 200:
    raise SystemExit("too little exemplar ground for cells this size")
s_lum = spots[:, 3]
print(f"cells' pieces: brightness {np.percentile(s_lum, [5, 25, 50, 75, 95]).round(0)}")

# The cells: points scattered a cell apart (a jittered grid), over the land that takes the synthesis
n_side = int(2 * half / args.cell)
sy, sx = np.meshgrid(np.arange(n_side), np.arange(n_side), indexing="ij")
sites = (np.stack([sy, sx], -1).reshape(-1, 2) + 0.5 + rng.uniform(-0.45, 0.45, (n_side * n_side, 2))) * args.cell / args.res
# The land isn't evenly covered: more and less overgrown and stony in drifts some tens of metres across, which the
# satellite's 10 m pixels blur away. Cells take lighter or darker pieces by this and by the satellite's own light and
# dark, around what is typical of the exemplars (the two aren't on one scale: the land's texture is set a step
# brighter than the drone's exposure).
want = g_lum - np.median(g_lum[shows > 0.5]) + np.median(s_lum) + args.lighter * np.std(s_lum) \
    + args.drift * np.std(s_lum) * drifts(N, [70 / args.res, 28 / args.res], args.seed + 1)
si = sites.round().astype(int).clip(0, N - 1)
site_want = want[si[:, 0], si[:, 1]]
order = np.argsort(s_lum)
piece = np.zeros(len(sites), int)
for k in range(len(sites)):
    # of a dozen pieces picked at random among those about as bright as wanted, any one
    j = np.searchsorted(s_lum[order], site_want[k] + rng.normal(0, 3))
    lo, hi = max(j - 40, 0), min(j + 40, len(order))
    piece[k] = order[rng.integers(lo, hi)]
turn = rng.uniform(0, 2 * np.pi, len(sites))
flip = rng.choice([-1.0, 1.0], len(sites))

# Each pixel's two nearest cells, by where it is after bending (so the borders wander)
py, px = np.nonzero(shows > 0.004)
bend = args.bend / args.res
by = py + bend * drifts(N, [5 / args.res, 2 / args.res], args.seed + 2)[py, px]
bx = px + bend * drifts(N, [5 / args.res, 2 / args.res], args.seed + 3)[py, px]
dist, idx = cKDTree(sites).query(np.stack([by, bx], -1), k=2, workers=4)
soft = args.soft / args.res
w_near = ramp(dist[:, 1] - dist[:, 0], -soft, soft)  # 0.5 on a border
acc = np.zeros((len(py), 3), np.float32)
wsum = np.zeros(len(py), np.float32)
w2sum = np.zeros(len(py), np.float32)
for kk, w in ((0, w_near), (1, 1 - w_near)):
    live = np.flatnonzero(w > 0.002)
    by_site = live[np.argsort(idx[live, kk], kind="stable")]
    owner = idx[by_site, kk]
    starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1], True])
    for a_, b_ in zip(starts[:-1], starts[1:]):
        s_ = owner[a_]
        sel = by_site[a_:b_]
        e_, cy_, cx_, _ = spots[piece[s_]]
        small, oks = bank[int(e_)][1], bank[int(e_)][2]
        oy, ox = py[sel] - sites[s_, 0], px[sel] - sites[s_, 1]
        c_, s__ = math.cos(turn[s_]), math.sin(turn[s_])
        u = (c_ * ox - s__ * oy) * flip[s_] + cx_
        v = s__ * ox + c_ * oy + cy_
        inside = (u >= 0) & (u <= small.shape[1] - 1) & (v >= 0) & (v <= small.shape[0] - 1)
        good = inside & (map_coordinates(oks.astype(np.float32), [v, u], order=1, mode="nearest") > 0.99)
        col = np.stack([map_coordinates(small[..., ch], [v, u], order=1, mode="nearest") for ch in range(3)], -1)
        ww = w[sel] * good
        acc[sel] += col * ww[:, None]
        wsum[sel] += ww
        w2sum[sel] += ww * ww
S = np.zeros((N, N, 3), np.float32)
known = np.zeros((N, N), bool)
got = wsum > 1e-3
S[py[got], px[got]] = acc[got] / wsum[got, None]
known[py[got], px[got]] = True
# (pixels whose cells' pieces ran off the exemplar's ground: the nearest pixel that has ground)
if (~got).any():
    box = (slice(py.min(), py.max() + 1), slice(px.min(), px.max() + 1))
    _, (iy, ix) = distance_transform_edt(~known[box], return_indices=True)
    S[box] = S[box][iy, ix]
    known[box] = True
# (where two pieces average on a border their contrast drops by this; put back below)
keep_contrast = np.ones((N, N), np.float32)
keep_contrast[py[got], px[got]] = np.sqrt(w2sum[got]) / wsum[got]
print(f"{len(np.unique(idx[:, 0]))} cells of about {args.cell:.0f} m; no exemplar ground for {1 - got.mean():.1%} of the pixels")

# 3. The fine structure over the satellite's colours ----------------------------------------------------------------
sg = args.broad / args.res
kf = known.astype(np.float32)
low = np.stack([gaussian_filter(S[..., ch] * kf, sg) for ch in range(3)], -1) / np.maximum(gaussian_filter(kf, sg), 1e-3)[..., None]
fine = S / np.maximum(low, 1.0)
fine = np.clip(1 + (fine - 1) / np.maximum(keep_contrast, 0.6)[..., None], 0.35, 2.2)
fine[~known] = 1
# A flat picture of the ground is right from above and wrong from the side: seen from the site, land a few hundred
# metres off is seen almost edge-on, where its bushes and stones (which stand up, and so still show) are flattened to
# slivers and what is left is streaks of the patches' light and dark. So the structure is at full strength only near
# the site and eases off with distance (--far-strength of it left by --far-from metres).
strength = 1 - (1 - args.far_strength) * ramp(rr, args.near_to, args.far_from)
fine = 1 + (fine - 1) * strength[..., None]
out = (G * fine).clip(0, 255)
if args.preview:
    def crop(a, h_m):
        k = int(h_m / args.res)
        return a[N // 2 - k:N // 2 + k, N // 2 - k:N // 2 + k]
    for nm, h_m, size in (("near", 120, 1200), ("far", 480, 1600)):
        a = crop(out * shows[..., None] + G * (1 - shows[..., None]), h_m)
        b = crop(G, h_m)
        both = np.concatenate([b, a], 1).clip(0, 255).astype(np.uint8)
        Image.fromarray(both).resize((2 * size, size), Image.LANCZOS).save(f"{args.preview}_{nm}.jpg", quality=90)
    k = int(60 / args.res)
    Image.fromarray(out[N // 2 - k:N // 2 + k, N // 2 + k // 2:N // 2 + 5 * k // 2].clip(0, 255).astype(np.uint8)).save(f"{args.preview}_raw.png")

# 4. The layer, in the terrain texture's layout ----------------------------------------------------------------------
ta = (np.arange(W) + 0.5) / W * 2 * np.pi
TA, TR = np.meshgrid(ta, tr)
tx, ty = TR * np.sin(TA), TR * np.cos(TA)
texel = TR * 2 * np.pi / W
# (each texel from the synthesis shrunk to about the texel's size)
pyr = [np.concatenate([fine * 100, shows[..., None] * 255], -1)]
while pyr[-1].shape[0] > 64:
    a = pyr[-1]
    n2 = a.shape[0] // 2
    pyr.append(a[:n2 * 2, :n2 * 2].reshape(n2, 2, n2, 2, -1).mean((1, 3)))
lv = np.clip(np.log2(np.maximum(texel / args.res, 1.0)), 0, len(pyr) - 1.001)
layer = np.zeros(TR.shape + (4,), np.float32)
for k in range(len(pyr)):
    wk = np.clip(1 - np.abs(lv - k), 0, 1)
    m = wk > 0
    if not m.any():
        continue
    res_k = args.res * 2 ** k
    a = pyr[k]
    rc = [((half - ty[m]) / res_k - 0.5).clip(0, a.shape[0] - 1), ((tx[m] + half) / res_k - 0.5).clip(0, a.shape[1] - 1)]
    layer[m] += wk[m, None] * np.stack([map_coordinates(a[..., ch], rc, order=1, mode="nearest") for ch in range(4)], -1)
ratio, cover = layer[..., :3] / 100, (layer[..., 3] / 255).clip(0, 1)
cover[TR > args.reach] = 0
alpha = cover * (1 - D["alpha"])  # the mosaic stays where the photos saw the ground
# What the app multiplies the land's colour by (1 where the layer doesn't show)
ratio = 1 + (ratio - 1) * alpha[..., None]
np.savez(args.out, fine=ratio.astype(np.float32), mask=alpha.astype(np.float32))
print(f"layer -> {args.out}: {float((cover > 0.5).mean()):.0%} of the texels out to {tr[-1]:.0f} m")

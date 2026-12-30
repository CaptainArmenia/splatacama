"""Surroundings for a site's cropped splat (crop_center.py): a textured terrain mesh out to the horizon and a sky,
drawn by the app's viewer around the splat.

Splats break down for ground seen only edge-on (far from the site nothing saw it from above), so the splat is cropped
to the site and the surroundings are drawn as plain geometry. Everything is in app units: the viewer frame of
ply_to_splat.py (y down, site at the origin, metres * 0.8 / diameter) times the 10x scale the app draws scenes at.

- Terrain (<out>_terrain.glb): a polar grid from 6 m to --r-max (25 km) around the site, plus a small disk inside it.
  Heights: under the splat, ground_views.py's height map of the ground without walls or rocks; out to --dem-from
  (150 m), the height map itself (the reconstruction, blurred to the vertex spacing so ridgelines don't zig-zag), but
  beyond the splat no more than a metre below the DEM (the height map's sky carving cut trenches into the plain);
  beyond that the Copernicus DEM, offset to the reconstruction and blurred to the vertex spacing, curving down with
  the earth. Vertices at sea are at sea level, so islands end at their coasts. The part under the splat (out to
  --under, the crop's cut) is separate: the nodes "terrain_under" and "terrain_under_center", which the viewer draws
  after the rest and without writing depth, so the splat always covers them and they show only through its holes.
- Its texture: one log-polar image (texels grow with distance, as the views need), unlit, embedded as JPEG. Under the
  splat, the ground_gen.py levels (drone ground tiles, coloured like the photos). From the splat's edge, a Sentinel-2
  true-colour image (10 m; credit "Contains modified Copernicus Sentinel data"), brought to the photos' mean colour
  over 60-400 m, at the image's own contrast, eased near the site and blurred to 10 m within 100 m. The sea reflects
  the sky as rough water does (12 degree wave facets, seen from --eye above the site), darker than the sky at the
  horizon; land that the image shows as sea near the coast takes the nearby land's colour. Aerial perspective is
  baked in: colours fade toward the photos' lowest sky colour with distance (--haze-km, e-folding).
- Detail texture (in the glb as texture 2, described in the terrain materials' extras): a tiling texture of the
  site's real ground at 2 cm from ground_tiles.py banks (--detail), which the viewer multiplies over the terrain from
  the splat's edge to about 2 km, leaving out the sea and steep slopes (see make_detail).
- Sky (<out>_sky.jpg): an equirectangular image for a THREE.SphereGeometry seen from inside and rotated by pi about X
  (the scene's up is -Y): the ground-level photos' sky by elevation, the same all around, a little darker overhead,
  and the haze colour below the horizon.

Per-scene defaults (ground cache, --under, --detail) come from scenes.json's "build" entry; tools/build_scene.py runs
this after crop_center.py. Prints the background colour (the haze's) for landmarks.json's environment.background.

With --turbines (the app's src/data/windTurbines.json), the scene's wind turbines are set on the terrain: each
entry's distance (app units) and base elevation (degrees from level at the centre's ground) become where the terrain
mesh is under it, a metre lower so no base shows a gap.

Usage: env_build.py <scene id> <out prefix> [--cache dir] [--under metres] [--detail tiles_dir ...] [--turbines json]
"""
import argparse
import json
import math
import os
import re
import struct
from io import BytesIO

import numpy as np
import rasterio
import rasterio.windows
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, uniform_filter

WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("scene_id")
ap.add_argument("out")
ap.add_argument("--cache", help="ground_views.py cache with ground_gen.py levels (default: scenes.json build.cache)")
ap.add_argument("--under", type=float, help="metres: the splat covers the ground this far out (default: build.cut)")
ap.add_argument("--reach", help="a splat_reach.py profile (default: build.reach): the splat's edge by direction, "
                                "in place of the one radius of --under")
ap.add_argument("--detail", nargs="+", help="ground_tiles.py banks for the detail texture (default: build.detail_tiles)")
ap.add_argument("--dem", default=os.path.join(WORK, "dem/cop30_S29-S30_W072_sites.tif"), help="Copernicus DEM GeoTIFF")
ap.add_argument("--s2", default=os.path.join(WORK, "s2/S2B_20260321_TCI_sites.tif"), help="Sentinel-2 true colour")
ap.add_argument("--r-max", type=float, default=25000.0, help="metres: the terrain's outer edge")
ap.add_argument("--dem-from", type=float, default=150.0, help="metres: DEM heights beyond this")
ap.add_argument("--haze-km", type=float, default=8.0, help="aerial perspective: e-folding distance")
ap.add_argument("--eye", type=float, default=5.0, help="metres above the site ground, for the water's grazing angle")
ap.add_argument("--tex-width", type=int, default=3072)
ap.add_argument("--sky-width", type=int, default=4096)
ap.add_argument("--detail-px", type=int, default=1024)
ap.add_argument("--detail-res", type=float, default=0.02, help="metres per pixel of the detail texture (the tiles')")
ap.add_argument("--turbines", help="the app's windTurbines.json: set this scene's turbines on the terrain")
ap.add_argument("--mosaic-preview", help="write a top-down picture of the photo mosaic here (build.photo_mosaic)")
ap.add_argument("--match-sea", action="store_true", help="match colours over the sea too (as the first sites were built)")
ap.add_argument("--synth-dump", help="trial (ground_synth.py): save what the ground synthesis needs here (.npz) and stop")
ap.add_argument("--ground-synth", help="trial: a ground_synth.py layer (.npz) to lay over the land beyond the mosaic")
ap.add_argument("--synth-reach", type=float, default=520.0, help="metres: how far out --synth-dump and --ground-synth go")
args = ap.parse_args()

cfg = json.load(open(os.path.join(WORK, "scenes.json")))[args.scene_id]
build = cfg.get("build", {})
args.cache = args.cache or os.path.join(WORK, build["cache"])
# The colour to match the land to, from the drone's top-down image of the site (drone_ortho.py), when the build names
# one: its mean over the ground it shows, leaving out walls (transparent) and water
ortho_colour = None
ORTHO_EXPOSURE = 12.0  # sRGB levels: the drone's top-down images over Sentinel-2's (median of Pirka 4, 5, 7, 9, 11)
if "colour_ortho" in build:
    _o = np.asarray(Image.open(os.path.join(WORK, build["colour_ortho"])).convert("RGBA"), np.float32)[::4, ::4]
    _px = _o[..., :3][(_o[..., 3] > 128) & ~((_o[..., 2] > _o[..., 0] + 10) & (_o[..., :3].mean(-1) < 90))]
    ortho_colour = _px.mean(0)
    print(f"land colour from {build['colour_ortho']}: {ortho_colour.round(0)} over {len(_px)} pixels")
# The sky gradient from another scene's photos, when this one's never look up (build.sky_from: a ground_views.py
# cache; the second batch's Pirka 6 and 11 were shot only from high up, looking down)
sky_cache = os.path.join(WORK, build["sky_from"]) if "sky_from" in build else args.cache
args.under = args.under if args.under is not None else build["cut"]
# The splat's edge: one radius (--under), or with a reach profile the cut radius by compass bearing (crop_center.py
# --reach cuts the splat the same way). The under-the-splat mesh then goes out to the farthest edge: where the splat
# ends sooner the viewer shows that mesh, textured and shaped as the land beyond the splat is.
_reach = args.reach or build.get("reach")
if _reach:
    _profile = json.load(open(_reach if os.path.isabs(_reach) else os.path.join(WORK, _reach)))
    _cut, _step = np.array(_profile["cut"], dtype=np.float64), _profile["azimuth_step"]

    def under_at(bearing):
        """The cut radius toward each compass bearing (radians), linear between the profile's wedges."""
        b = (np.degrees(bearing) % 360) / _step - 0.5
        i0 = np.floor(b).astype(int)
        return _cut[i0 % len(_cut)] * (1 - (b - i0)) + _cut[(i0 + 1) % len(_cut)] * (b - i0)
    UNDER_MAX, UNDER_MIN = float(_cut.max()), float(_cut.min())
    print(f"splat edge by direction: {UNDER_MIN:.0f}-{UNDER_MAX:.0f} m ({_reach})")
else:
    def under_at(bearing):
        return args.under
    UNDER_MAX = UNDER_MIN = args.under
args.detail = args.detail or [os.path.join(WORK, d) for d in build["detail_tiles"]]
c = np.array(cfg["center"], dtype=np.float64)
APP = 0.8 / cfg["diameter"] * 10  # app units per metre
h = math.radians(cfg["heading"])
turn = np.array([[math.cos(h), 0, math.sin(h)], [0, 1, 0], [-math.sin(h), 0, math.cos(h)]])
Rv = turn @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])  # ENU -> viewer frame (as ply_to_splat.py)


def ramp(x, a, b):
    s = np.clip((x - a) / (b - a), 0, 1)
    return s * s * (3 - 2 * s)


# Heights ---------------------------------------------------------------------------------------------------------
H = np.load(os.path.join(args.cache, "height.npy"))
Hg = np.load(os.path.join(args.cache, "height_ground.npy"))
CELL = 0.25
EXT = H.shape[0] * CELL / 2
gy = np.arange(H.shape[0]) * CELL - EXT + CELL / 2
H_at = RegularGridInterpolator((gy, gy), H, bounds_error=False, fill_value=None)
Hg_at = RegularGridInterpolator((gy, gy), Hg, bounds_error=False, fill_value=None)

lat0, lng0 = cfg["lat"], cfg["lng"]
a_e, e2 = 6378137.0, 6.69437999014e-3
phi = np.radians(lat0)
Mr = a_e * (1 - e2) / (1 - e2 * np.sin(phi) ** 2) ** 1.5
Nr = a_e / np.sqrt(1 - e2 * np.sin(phi) ** 2)
m_lat, m_lng, earth_r = np.radians(1) * Mr, np.radians(1) * Nr * np.cos(phi), np.sqrt(Mr * Nr)
with rasterio.open(args.dem) as ds:
    span = args.r_max + 300
    win = rasterio.windows.from_bounds(lng0 - span / m_lng, lat0 - span / m_lat, lng0 + span / m_lng,
                                       lat0 + span / m_lat, ds.transform).round_offsets().round_lengths()
    z = ds.read(1, window=win).astype(np.float64)
    T = ds.window_transform(win)
lngs = T.c + T.a * (np.arange(z.shape[1]) + 0.5)
lats = T.f + T.e * (np.arange(z.shape[0]) + 0.5)
z = np.maximum(z[::-1], 0.0)
dem = RegularGridInterpolator((lats[::-1], lngs), z, bounds_error=False, fill_value=None)
# Blurred copies (sigma in DEM pixels, about 30 m), sampled by vertex spacing far out. Vertices at sea are put back at
# sea level (dem_z): the blur spread islands past their coasts as low skirts, which took the water's colours (an
# island floating on a band of bright sea). (Blurring the land alone instead lifted beaches up to the cliff tops.)
DEM_SIGMAS = [1, 2, 4, 8, 16]
DEM_LEVELS = [RegularGridInterpolator((lats[::-1], lngs), gaussian_filter(z, sg, mode="nearest"), bounds_error=False,
                                      fill_value=None) for sg in DEM_SIGMAS]
DEM_PX = abs(T.e) * m_lat


def dem_z(x, y, spacing=None, curved=True):  # x, y: metres east, north of the site
    ll = np.stack([lat0 + y / m_lat, lng0 + x / m_lng], -1)
    if spacing is None:
        zz = dem(ll)
    else:  # bilinear in log(sigma) between the unblurred DEM and its blurred copies, at sea level off the coast
        sig = np.maximum(0.5 * spacing / DEM_PX, 0.5)
        lv = [dem] + DEM_LEVELS
        f = np.interp(np.log2(sig), np.log2([0.5] + DEM_SIGMAS), np.arange(len(lv)))
        i0 = np.floor(f).astype(int).clip(0, len(lv) - 2)
        a = f - i0
        zz = np.zeros(len(ll))
        for i in range(len(lv) - 1):
            m = i0 == i
            if m.any():
                zz[m] = lv[i](ll[m]) * (1 - a[m]) + lv[i + 1](ll[m]) * a[m]
        zz *= ramp(dem(ll), 0.2, 1.5)
    return zz - np.hypot(x, y) ** 2 / (2 * earth_r) if curved else zz


# DEM -> reconstruction heights: the median difference over 40 m to --dem-from, where the height map is the
# reconstruction itself, before any sky carving
ry = np.random.default_rng(0)
sa = ry.uniform(0, 2 * np.pi, 20000)
sr = ry.uniform(40, args.dem_from, 20000)
sx, sy = sr * np.sin(sa), sr * np.cos(sa)
dem_offset = float(np.median(Hg_at(np.stack([sy, sx], -1)) - dem_z(sx, sy)))


# The height map is 0.25 m; mesh vertices far out are metres apart, so sample it blurred to about the vertex spacing
# (point samples of fine relief at sparse vertices zig-zag the skyline)
H_SIGMAS = [0.5, 1, 2, 4, 8, 16]  # metres
H_LEVELS = [RegularGridInterpolator((gy, gy), gaussian_filter(H, sg / CELL, mode="nearest"), bounds_error=False,
                                    fill_value=None) for sg in H_SIGMAS]


def H_smooth(pts, sigma):
    """Bilinear in log(sigma) between the blurred height maps."""
    f = np.interp(np.log2(np.maximum(sigma, H_SIGMAS[0])), np.log2(H_SIGMAS), np.arange(len(H_SIGMAS)))
    i0 = np.floor(f).astype(int).clip(0, len(H_SIGMAS) - 2)
    a = f - i0
    out = np.zeros(len(pts))
    for i in range(len(H_SIGMAS) - 1):
        m = i0 == i
        if m.any():
            out[m] = H_LEVELS[i](pts[m]) * (1 - a[m]) + H_LEVELS[i + 1](pts[m]) * a[m]
    return out


def terrain_z(x, y, spacing):
    r = np.hypot(x, y)
    pts = np.stack([y.clip(-EXT + 1, EXT - 1), x.clip(-EXT + 1, EXT - 1)], -1)
    inner = Hg_at(pts)  # under the splat: the ground without walls or rocks (the splat draws over it, see below)
    mid = H_smooth(pts, 0.5 * spacing)
    under = under_at(np.arctan2(x, y))
    z = inner + (mid - inner) * ramp(r, under - 15, under)
    far = dem_z(x, y, spacing) + dem_offset
    # Beyond the splat, no more than a metre below the DEM: the sky carving cut trenches into the plain there (15 m
    # deep 50-150 m west-northwest of Pirca 1, a wall where the DEM took over); rocks above it stay
    z = z + (np.maximum(z, far - 1.0) - z) * ramp(r, under, under + 10)
    return z + (far - z) * ramp(r, args.dem_from - 40, args.dem_from)


# Wind turbines on the terrain (see the docstring) -------------------------------------------------------------------
if args.turbines:
    all_turbines = json.load(open(args.turbines))
    entry = all_turbines[args.scene_id]
    if [round(v, 6) for v in entry["origin"]] != [round(lat0, 6), round(lng0, 6)]:
        raise SystemExit(f"windTurbines.json origin {entry['origin']} is not the scene's lat, lng {lat0}, {lng0}")
    for t in entry["turbines"]:
        tx_, ty_ = (t[1] - lng0) * m_lng, (t[0] - lat0) * m_lat
        tr_ = math.hypot(tx_, ty_)
        tz_ = float(terrain_z(np.array([tx_]), np.array([ty_]), np.array([0.02 * tr_]))[0]) - c[2] - 1.0
        t[4:] = [round(tr_ * APP, 1), round(math.degrees(math.atan2(tz_, tr_)), 3)]
    text = json.dumps(all_turbines, indent=2)
    text = re.sub(r"\[\s+((?:-?[\d.]+,\s+)+-?[\d.]+)\s+\]", lambda m: "[" + re.sub(r",\s+", ", ", m.group(1)) + "]", text)
    text = re.sub(r'\[\s+("#[0-9a-f]+"(?:,\s+"#[0-9a-f]+")*)\s+\]', lambda m: "[" + re.sub(r",\s+", ", ", m.group(1)) + "]", text)
    open(args.turbines, "w").write(text + "\n")
    print(f"{len(entry['turbines'])} wind turbines set on the terrain, {min(t[4] for t in entry['turbines']):.0f}-"
          f"{max(t[4] for t in entry['turbines']):.0f} app units out -> {args.turbines}")


# Terrain mesh ----------------------------------------------------------------------------------------------------
R0, NA = 6.0, 1024
radii = [R0]  # rings 2% apart, 4% beyond 1 km
while radii[-1] < args.r_max:
    radii.append(radii[-1] * (1.02 if radii[-1] < 1000 else 1.04))
radii = np.array(radii)
radii[-1] = args.r_max
az = np.arange(NA + 1) / NA * 2 * np.pi
A, Rr = np.meshgrid(az, radii)  # (rings, NA + 1)
X, Y = Rr * np.sin(A), Rr * np.cos(A)
Z = terrain_z(X.ravel(), Y.ravel(), 0.02 * Rr.ravel()).reshape(X.shape)
# The vertices' height above the sea (near the site it is all land), for the texture's water
Zsea = dem_z(X.ravel(), Y.ravel(), 0.02 * Rr.ravel(), curved=False).reshape(X.shape)
Zsea[Rr < args.dem_from] = 100.0
sea_at = RegularGridInterpolator((radii, az), Zsea, bounds_error=False, fill_value=None)
enu = np.stack([X, Y, Z - c[2]], -1).reshape(-1, 3)
pos = (enu @ Rv.T * APP).astype(np.float32)
TEX_R0 = R0  # texels grow with distance from the mesh's inner edge
Qt = 1 + 2 * np.pi / args.tex_width  # square texels: radial step = azimuth step
tex_rows = int(math.ceil(math.log(args.r_max / TEX_R0) / math.log(Qt)))
u = (A / (2 * np.pi)).ravel()
v = (np.log(np.maximum(Rr, TEX_R0) / TEX_R0) / math.log(Qt) / tex_rows).ravel()
uv = np.stack([u, v], -1).astype(np.float32)
nr = len(radii)
split = int(np.searchsorted(radii, UNDER_MAX))  # ring index where the splat ends
radii_split = radii[split]


def ring_indices(r0, r1):
    k = np.arange(r0, r1)[:, None] * (NA + 1) + np.arange(NA)[None, :]
    return np.stack([k, k + 1, k + NA + 2, k, k + NA + 2, k + NA + 1], -1).reshape(-1).astype(np.uint32)


idx_under, idx_out = ring_indices(0, split), ring_indices(split, nr - 1)

# The disk inside the polar mesh (r < 6 m): a 0.25 m grid, triangles out to 6.3 m (overlapping the first ring), with
# its own texture from the finest ground_gen level
CS, CN = 6.4, 52  # half width (m), cells per side
cg = np.linspace(-CS, CS, CN + 1)
CX, CY = np.meshgrid(cg, cg[::-1])  # rows north to south
cpts = np.stack([CY.ravel(), CX.ravel()], -1)
CZ = Hg_at(cpts)
cpos = (np.stack([CX.ravel(), CY.ravel(), CZ - c[2]], -1) @ Rv.T * APP).astype(np.float32)
cuv = np.stack([(CX.ravel() + CS) / (2 * CS), (CS - CY.ravel()) / (2 * CS)], -1).astype(np.float32)
ck = np.arange(CN)[:, None] * (CN + 1) + np.arange(CN)[None, :]
cquads = np.stack([ck, ck + 1, ck + CN + 2, ck, ck + CN + 2, ck + CN + 1], -1).reshape(-1, 3)
cmid = np.stack([CX.ravel(), CY.ravel()], -1)[cquads].mean(1)
cidx = cquads[np.hypot(cmid[:, 0], cmid[:, 1]) < 6.3].reshape(-1).astype(np.uint32)
print(f"terrain: {len(pos)} vertices, {(len(idx_under) + len(idx_out)) // 3} triangles, {radii[0]:.0f}-{radii[-1]:.0f} m "
      f"(under the splat to {radii_split:.0f} m), DEM offset {dem_offset:.2f} m")

# The photos' sky by elevation (ground_views.py's panorama of the ground-level photos, from 1.5 degrees up to where
# they stop; above the far land), for the sky; its lowest colour is the haze's and what the sea reflects
P = np.load(os.path.join(sky_cache, "sky_panorama.npz"))
raw_sky, seen = P["sky"], P["seen"] > 0
el_axis = float(P["el0"]) + (np.arange(seen.shape[0]) + 0.5) * float(P["del_"])
rows_ok = (seen.sum(1) > 50) & (el_axis > 1.5)
sky_el = el_axis[rows_ok]
sky_prof = gaussian_filter1d(np.stack([raw_sky[i][seen[i]].mean(0) for i in np.flatnonzero(rows_ok)]), 5, axis=0,
                             mode="nearest").clip(0, 248)
air = sky_prof[0]  # the sky just above the land: the colour of the haze, and what the sea reflects


def s2_ground(lv):
    """Texel colours from the splat's edge from Sentinel-2, in the mean colour of the levels (lv) over 60-400 m, and
    water lightened toward the horizon colour as it is seen at a grazing angle (Schlick's Fresnel, from --eye above
    the site, on wave facets). The viewer's detail texture draws the small scale."""
    from rasterio.warp import transform as warp
    with rasterio.open(args.s2) as ds2:
        # metres east and north of the site -> the image's map coordinates: an affine fitted on a 5 x 5 grid, well
        # under a pixel off within 30 km
        g = np.linspace(-args.r_max, args.r_max, 5)
        gx, gy2 = [a.ravel() for a in np.meshgrid(g, g)]
        E, N = warp("EPSG:4326", ds2.crs, (lng0 + gx / m_lng).tolist(), (lat0 + gy2 / m_lat).tolist())
        A = np.linalg.lstsq(np.stack([gx, gy2, np.ones_like(gx)], -1), np.stack([E, N], -1), rcond=None)[0]
        span2 = args.r_max * 1.05 + 200
        win = rasterio.windows.from_bounds(A[2, 0] - span2, A[2, 1] - span2, A[2, 0] + span2, A[2, 1] + span2,
                                           ds2.transform).round_offsets().round_lengths()
        img2 = ds2.read(window=win, boundless=True, fill_value=0).astype(np.float32).transpose(1, 2, 0)
        T2 = ds2.window_transform(win)

    def sample(img, x, y):
        e, n = A[0, 0] * x + A[1, 0] * y + A[2, 0], A[0, 1] * x + A[1, 1] * y + A[2, 1]
        rc = [((n - T2.f) / T2.e - 0.5).ravel(), ((e - T2.c) / T2.a - 0.5).ravel()]
        return np.stack([map_coordinates(img[..., ch], rc, order=1, mode="nearest") for ch in range(3)], -1)

    # Each row at the blur its texel size needs (sigma in image pixels: 0, 1, 2, 4, 8)
    texel = TR[:, 0] * 2 * np.pi / args.tex_width
    sig = 0.5 * texel / abs(T2.a)
    k_row = np.where(sig < 0.7, 0, np.clip(np.round(np.log2(np.maximum(sig, 1e-6))) + 1, 1, 4)).astype(int)
    raw = np.zeros(TR.shape + (3,), np.float32)
    for k, sg in enumerate([0, 1, 2, 4, 8]):
        rows = k_row == k
        if rows.any():
            blurred = gaussian_filter(img2, (sg, sg, 0)) if sg else img2
            raw[rows] = sample(blurred, tx[rows], ty[rows]).reshape(-1, args.tex_width, 3)
    # From the splat's edge: blurred to 10 m out to 100 m, sharpening by 300 m (seen from tens of metres, its 10 m
    # pixels read as marbling; the viewer's detail texture draws the small scale there)
    rows = TR[:, 0] < 300
    t = (1 - ramp(TR[rows], 100, 300))[..., None]
    raw[rows] = raw[rows] * (1 - t) + sample(gaussian_filter(img2, (1, 1, 0)), tx[rows], ty[rows]).reshape(
        -1, args.tex_width, 3) * t
    # Water: the sea, where the mesh is at sea level, so the colours and the shape agree along the coast
    zt = sea_at(np.stack([TR.ravel(), TA.ravel()], -1)).reshape(TR.shape)
    wm = (1 - ramp(zt, 0.2, 1.5))[..., None]
    # Colour match over 60-400 m, both blurred to about 30 m, area-weighted, over land only: at a site by the shore
    # the ring is partly sea, which turned the whole land's colour blue-grey (--match-sea keeps the sea in, as the
    # first sites were built)
    ring = (TR > 60) & (TR < 400)
    wts = TR[ring] ** 2
    if not args.match_sea:
        r_raw = raw[ring]
        wts = wts * (zt[ring] > 3.0) * ~((r_raw[:, 2] > r_raw[:, 0] + 5) & (r_raw.mean(-1) < 140))
        print(f"colour match over land: {np.mean(wts > 0):.0%} of the 60-400 m ring")
    wts = wts / wts.sum()
    s2_b = sample(gaussian_filter(img2, (3, 3, 0)), tx[ring], ty[ring])
    s, img = levels[-1]
    size = max(int(30 / s), 1)
    low = np.stack([uniform_filter(uniform_filter(img[..., ch], size), size) for ch in range(3)], -1)
    half = img.shape[0] * s / 2
    lv_b = np.stack([map_coordinates(low[..., ch], [(half - ty[ring]) / s - 0.5, (tx[ring] + half) / s - 0.5],
                                     order=1, mode="nearest") for ch in range(3)], -1)
    # Brightness moved to the photos' mean; hue the photos' average plus a third of the image's own variation.
    # (Matching each channel on its own turned bright sand cyan: the image's warm cast is strongest in the mean.) The
    # image's own contrast, easing near the site, where the detail texture adds its own: the photos' broad colours
    # over 60-400 m are smeared into dark rays, so matching their spread too turned bright beaches white and the ground
    # blotchy. (Their mean colour is right: the detail tiles' was too light at Pirca 3, whose plain is darker than the
    # sand around the walls.)
    def lum_chroma(a):
        lum = a.mean(-1)
        return lum, a - lum[..., None]
    (l_s2, c_s2), (l_lv, c_lv) = lum_chroma(s2_b), lum_chroma(lv_b)
    ml_s2, ml_lv = (l_s2 * wts).sum(), (l_lv * wts).sum()
    mc_s2, mc_lv = (c_s2 * wts[:, None]).sum(0), (c_lv * wts[:, None]).sum(0)
    if ortho_colour is not None:
        # The tint of the ground as the drone saw it from straight above in sunlight (build.colour_ortho), and the
        # satellite's own brightness of the land around, a fixed step brighter (the drone's exposure, from the second
        # batch's sites where its image covers the most ground) -- instead of the levels' colours over the ring,
        # which the photos only saw edge-on: smeared, shadowed and partly sea (they turned the second batch's land a
        # cold dark grey; the drone's own images show a light warm grey-beige). Matching the brightness to the
        # drone's too lit Pirka 7's dark rocky surroundings white: the ground at a site isn't the land around it.
        ml_lv, mc_lv = ml_s2 + ORTHO_EXPOSURE, lum_chroma(ortho_colour[None])[1][0]
    l_raw, c_raw = lum_chroma(raw)
    contrast = 0.7 + 0.3 * ramp(TR, 60, 300)
    land = ((l_raw - ml_s2) * contrast + ml_lv)[..., None] + mc_lv + 0.33 * (c_raw - mc_s2)
    print(f"Sentinel-2 -> photo colours: brightness {ml_s2:.0f} -> {ml_lv:.0f}, tint {mc_s2.round(0)} -> {mc_lv.round(0)}")
    # Land that the image shows as sea, dark or turquoise (the mesh's coast runs between vertices, up to a ring apart),
    # near the coast (inland, bluish dark is hill shade): the nearby land's colour, a little darker, as for a cliff
    coast = gaussian_filter(wm[..., 0], 8, mode=("nearest", "wrap")) > 0.02
    s2_sea = (coast & (l_raw < 140) & (raw[..., 2] > raw[..., 0] + 5)).astype(np.float32)
    ok = (1 - wm[..., 0]) * (1 - s2_sea)
    near_land = gaussian_filter(land * ok[..., None], (6, 6, 0), mode=("nearest", "wrap", "nearest")) / np.maximum(
        gaussian_filter(ok, 6, mode=("nearest", "wrap")), 1e-3)[..., None]
    land = land * (1 - s2_sea[..., None]) + near_land * 0.9 * s2_sea[..., None]
    g0 = float(np.median(Hg_at(np.stack([ry.uniform(-4, 4, 500), ry.uniform(-4, 4, 500)], -1))))
    drop = g0 + args.eye - dem_offset  # the eye above the sea
    # Rough water: the wave facets seen are those tilted toward the eye (about 12 degrees), so even near the horizon the
    # sea reflects far less of the sky than a mirror would, and stays darker than the sky above it (a mirror-flat sea
    # matched the sky there, and the islands looked like they floated)
    cos_i = np.cos(np.maximum(np.arctan2(TR, drop) - np.radians(12), 0))[..., None]
    fresnel = 0.02 + 0.98 * (1 - cos_i) ** 5
    out = land * (1 - wm) + (raw * (1 - fresnel) + air * fresnel) * wm
    w = ramp(TR, under_at(TA) - 12, under_at(TA) - 2)[..., None]  # from the splat's edge
    return lv * (1 - w) + out * w


def make_detail(dirs, px, res, similar=None):
    """The detail texture: the real ground tiles in jittered cells about 3 m across on a torus (so it tiles), each
    turned and mirrored at random, with 10 cm soft borders. Each tile's mean colour is eased halfway to the bank's, so
    cells differ like patches of ground, not like light and dark squares. Stored as linear colour over the texture's
    mean, halved: 128 leaves the terrain's colour as it is, and mipmaps average to that far off.

    With `similar` (build.detail_similar, a share of the bank; the second batch): the ground's grain only, of one
    kind of ground, with soft irregular joins. The bank's tiles are of whatever lay around the site (shingle, sand,
    mats of plants, a path, the walls' rubble), and side by side they read, on the hills, as a collage of photographs.
    So only the most even tiles are used (that share of the bank), of those the ones about as rough as each other,
    and of each only its grain: the tile over itself blurred to 40 cm, in the bank's mean colour, desaturated by half
    (pebbles and gravel; plants are the scrub's to draw, and anything bigger the terrain shader's). Neighbours blend
    over about 0.6 m along borders bent by noise, keeping their contrast."""
    from scipy.spatial import cKDTree
    tiles = []
    for d in dirs:
        for f in sorted(os.listdir(d)):
            if f.endswith(".png"):
                t = np.asarray(Image.open(os.path.join(d, f)).convert("RGB"), np.float32) / 255
                tiles.append(np.where(t <= 0.04045, t / 12.92, ((t + 0.055) / 1.055) ** 2.4))
    rng = np.random.default_rng(7)
    period = px * res
    n = int(round(period / 3.0))
    if similar:
        # Each tile's grain (the tile over itself blurred to 40 cm) and how even it is without it
        grains, uneven, rough = [], [], []
        for t in tiles:
            low = np.maximum(gaussian_filter(t, (20, 20, 0), mode="mirror"), 1e-3)
            grain = t / low
            grains.append(grain)
            uneven.append(low.mean(-1).std() / low.mean())
            rough.append(grain.mean(-1).std())
        uneven, rough = np.array(uneven), np.array(rough)
        even = np.argsort(uneven)[:max(int(round(similar * len(tiles))), 6)]
        keep = even[np.argsort(np.abs(rough[even] - np.median(rough[even])))[:max(int(round(0.6 * len(even))), 4)]]
        bank_mean = np.mean([tiles[i].mean((0, 1)) for i in keep], 0)
        used = []
        for i in keep:
            lum = grains[i].mean(-1, keepdims=True)
            used.append(bank_mean * (lum + 0.5 * (grains[i] - lum)))
        tiles = used
        print(f"detail: the grain of {len(tiles)} even tiles of {len(uneven)}")
    else:
        bank_mean = np.mean([t.mean((0, 1)) for t in tiles], 0)
        tiles = [t * np.sqrt(bank_mean / np.maximum(t.mean((0, 1)), 1e-4)) for t in tiles]
    sites = (np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).reshape(-1, 2) + 0.5
             + rng.uniform(-0.35, 0.35, (n * n, 2))) * period / n % period
    cell = [(rng.integers(len(tiles)), rng.uniform(0, 2 * np.pi), rng.choice([-1, 1])) for _ in sites]
    pts = (np.stack(np.meshgrid(np.arange(px), np.arange(px)), -1).reshape(-1, 2) + 0.5) * res
    where = pts
    soft = 0.1
    if similar:
        # Borders bent by smooth noise that wraps with the tile (about 0.5 m either way, 2 m long)
        f = np.fft.fftfreq(px, 1 / px)
        fx, fy = np.meshgrid(f, f)
        bend = []
        for _ in range(2):
            spec = np.exp(-(np.hypot(fx, fy) / (period / 2.0)) ** 2) * (rng.normal(size=(px, px)) + 1j * rng.normal(size=(px, px)))
            spec[0, 0] = 0
            nz = np.real(np.fft.ifft2(spec))
            bend.append((nz / nz.std() * 0.5).ravel())
        where = (pts + np.stack(bend, -1)) % period
        soft = 0.3
    dist, idx = cKDTree(sites, boxsize=period).query(where, k=2)
    w_near = ramp(dist[:, 1] - dist[:, 0], -soft, soft)  # 0.5 on a border
    out = np.zeros((len(pts), 3), np.float32)
    for k, w in ((0, w_near), (1, 1 - w_near)):
        for s, (ti, ang, flip) in enumerate(cell):
            m = idx[:, k] == s
            off = pts[m] - sites[s]
            off -= period * np.round(off / period)
            u = (math.cos(ang) * off[:, 0] - math.sin(ang) * off[:, 1]) * flip
            v = math.sin(ang) * off[:, 0] + math.cos(ang) * off[:, 1]
            t = tiles[ti]
            rc = [v / res + t.shape[0] / 2 - 0.5, u / res + t.shape[1] / 2 - 0.5]
            out[m] += np.stack([map_coordinates(t[..., ch], rc, order=1, mode="mirror") for ch in range(3)], -1) \
                * w[m, None]
    if similar:  # the blend keeps the grain's contrast where two tiles average
        out = bank_mean + (out - bank_mean) / np.sqrt(w_near ** 2 + (1 - w_near) ** 2)[:, None]
    img = (out / out.mean(0) / 2 * 255).clip(0, 255).round().astype(np.uint8).reshape(px, px, 3)
    buf = BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=90)
    print(f"detail texture: {len(tiles)} tiles, {px} px for {period:.2f} m, {len(buf.getvalue()) / 1e6:.2f} MB")
    return buf.getvalue(), period


# What the viewer needs, in app units: the period, where it fades in (under the splat's edge, as the baked colours
# turn smooth) and out, and for leaving the sea plain, the sea's height (metres; the mesh's sea is at the DEM's zero,
# which curves down with distance) and the scale
detail_jpeg, period = make_detail(args.detail, args.detail_px, args.detail_res, build.get("detail_similar"))
detail = {"texture": 2, "period": period * APP,
          "fade": [(UNDER_MIN - 12) * APP, (UNDER_MIN - 2) * APP, 1000 * APP, 2000 * APP],
          "seaZ": dem_offset - float(c[2]), "unitsPerMetre": APP, "earthRadius": float(earth_r)}


# Terrain texture (log-polar, from the ground_gen.py levels: finest level covering each texel, blended at edges)
levels = []
for f in sorted(os.listdir(args.cache)):
    if f.startswith("level_") and f.endswith("cm.png"):
        img = np.asarray(Image.open(os.path.join(args.cache, f)).convert("RGB"), np.float32)
        levels.append((int(f[6:9]) / 100, img))
levels.sort(key=lambda t: t[0])
ta = (np.arange(args.tex_width) + 0.5) / args.tex_width * 2 * np.pi
tr = TEX_R0 * Qt ** (np.arange(tex_rows) + 0.5)
TA, TR = np.meshgrid(ta, tr)
tx, ty = TR * np.sin(TA), TR * np.cos(TA)
acc = np.zeros(TA.shape + (3,), np.float32)
wsum = np.zeros(TA.shape, np.float32)
for s, img in levels:
    px = img.shape[0]
    half = px * s / 2
    edge = np.maximum(np.abs(tx), np.abs(ty)) / half
    w = np.clip((0.95 - edge) / 0.15, 0, 1) * (1 - wsum)
    if s == levels[-1][0]:
        w = 1 - wsum  # the coarsest level also covers the rest, clamped at its edge
    fx = ((tx + half) / s - 0.5).clip(0, px - 1)
    fy = ((half - ty) / s - 0.5).clip(0, px - 1)
    col = np.stack([map_coordinates(img[..., ch], [fy.ravel(), fx.ravel()], order=1) for ch in range(3)], -1)
    acc += col.reshape(TA.shape + (3,)) * w[..., None]
    wsum += w
tex = s2_ground(acc / np.maximum(wsum, 1e-6)[..., None])


def photo_mosaic(tex, reach_max=450.0, min_graze=20.0, sharp=4):
    """The land around the site as the drone's own photos saw it (build.photo_mosaic; the second batch), over the
    Sentinel-2 colours, whose 10 m pixels are all the terrain had beyond the splat's edge. Each texel out to where the
    photos reach takes its colour from the photos that see its point on the terrain (the surface the mesh draws, so
    the texture lies right from where the photos were taken), weighted steeply toward the one that sees it best
    (closest and least edge-on, to the power `sharp`, so two photos only mix where they are about as good: mixing
    more ghosts wherever the terrain's height is off). A photo doesn't count where it looks at the ground at less
    than `min_graze` degrees, where other ground hides the point (a coarse depth buffer of the texels themselves), or
    under its mask (people_masks.py). Not the sea (its glitter and surf are the app's to draw), nor steep ground or
    the shore just above it.

    Only ground seen at `min_graze` degrees or steeper counts: shallower, a metre's error in the terrain's height
    moves the picture by many metres, and the mosaic came out as radial smears and stripes (so a site photographed
    from 30 m up gets about 80 m of it, one from 80 m about 200 m, and only in the directions the photos looked).

    Around the mosaic the Sentinel-2 texture's broad colours are steered to the mosaic's (it is much darker by the
    shore, for one), easing back to its own a little way out, so no seam shows and the approved colours of the land
    beyond don't change. Returns the texture and the mosaic's coverage (0-1 per texel), for the viewer."""
    scene_dir = os.path.join(WORK, cfg["source"].replace(" ", "_"))
    Pz = np.load(os.path.join(scene_dir, "poses.npz"))
    Kc, names = Pz["K"], [str(n) for n in Pz["names"]]
    Wi, Hi = (int(v) for v in Pz["wh"])
    nrow = int(np.searchsorted(tr, reach_max))
    px, py, pr = tx[:nrow].ravel(), ty[:nrow].ravel(), TR[:nrow].ravel()
    pz = terrain_z(px, py, 0.02 * pr)
    P = np.stack([c[0] + px, c[1] + py, pz], -1).astype(np.float32)
    col = np.zeros((len(P), 3), np.float32)
    wsum = np.zeros(len(P), np.float32)
    gbest = np.zeros(len(P), np.float32)  # the steepest any photo saw each texel (sine of the angle), for ground_synth.py
    S = 4  # the depth buffer's pixels, in image pixels
    Ws, Hs = Wi // S + 1, Hi // S + 1
    used = 0
    for i, name in enumerate(names):
        R, t = Pz["R"][i].astype(np.float32), Pz["t"][i].astype(np.float32)
        C = -R.T @ t
        Xc = P @ R.T + t
        z = Xc[:, 2]
        zs = np.maximum(z, 1e-3)
        u, v = Kc[0, 0] * Xc[:, 0] / zs + Kc[0, 2], Kc[1, 1] * Xc[:, 1] / zs + Kc[1, 2]
        idx = np.flatnonzero((z > 1.0) & (u > 2) & (u < Wi - 3) & (v > 2) & (v < Hi - 3))
        if len(idx) < 500:
            continue
        d = P[idx] - C
        dist = np.linalg.norm(d, axis=1)
        graze = -d[:, 2] / dist
        flat = (v[idx] / S).astype(np.int64) * Ws + (u[idx] / S).astype(np.int64)
        zb = np.full(Ws * Hs, np.inf, np.float32)
        np.minimum.at(zb, flat, z[idx])
        keep = (graze > math.sin(math.radians(min_graze))) & (z[idx] <= zb[flat] * 1.03 + 0.5)
        mask_path = os.path.join(scene_dir, "dataset", "masks", os.path.splitext(name)[0] + ".png")
        uu, vv = u[idx] - 0.5, v[idx] - 0.5
        if os.path.exists(mask_path):
            m = np.asarray(Image.open(mask_path).convert("L").resize((Wi, Hi)))
            keep &= m[vv.round().astype(int).clip(0, Hi - 1), uu.round().astype(int).clip(0, Wi - 1)] > 128
        if keep.sum() < 500:
            continue
        idx, uu, vv, dist, graze = idx[keep], uu[keep], vv[keep], dist[keep], graze[keep]
        img = np.asarray(Image.open(os.path.join(scene_dir, "dataset", "images", name)).convert("RGB"), np.float32)
        iu, iv = np.floor(uu).astype(int), np.floor(vv).astype(int)
        au, av = (uu - iu)[:, None], (vv - iv)[:, None]
        sample = ((img[iv, iu] * (1 - au) + img[iv, iu + 1] * au) * (1 - av)
                  + (img[iv + 1, iu] * (1 - au) + img[iv + 1, iu + 1] * au) * av)
        off = np.hypot((uu - Wi / 2) / (Wi / 2), (vv - Hi / 2) / (Wi / 2))
        w = ((graze / dist * 100) ** sharp * np.clip(1.25 - off, 0.05, 1)).astype(np.float32)
        col[idx] += sample * w[:, None]
        wsum[idx] += w
        gbest[idx] = np.maximum(gbest[idx], graze)
        used += 1
    shape = (nrow, args.tex_width)
    seen = (wsum > 0).reshape(shape)
    mos = (col / np.maximum(wsum, 1e-20)[:, None]).reshape(shape + (3,))
    base = tex[:nrow].astype(np.float32)
    mos = np.where(seen[..., None], mos, base)
    R_ = TR[:nrow]
    wrap = ("nearest", "wrap")
    zt = sea_at(np.stack([R_.ravel(), TA[:nrow].ravel()], -1)).reshape(shape)
    # Where the mosaic shows: well inside what was seen (small holes closed, the edge soft), from the splat's edge, on
    # land
    cover = ramp(gaussian_filter(seen.astype(np.float32), 40, mode=wrap), 0.5, 0.95)  # a feather of 40 texels (8% of the distance)
    # ... and not on steep ground or just above the sea: on the sea cliffs the terrain's shape is too coarse for the
    # photos to land on (they smeared down them in streaks), and the shore rocks came with the surf baked on
    Zp = pz.reshape(shape)
    steep = np.hypot(np.gradient(Zp, axis=0) / (R_ * math.log(Qt)), np.gradient(Zp, axis=1) / (R_ * 2 * np.pi / args.tex_width))
    # (the height above the sea from the terrain itself: sea_at counts everything within --dem-from as land)
    above = np.minimum(Zp - dem_offset + R_ ** 2 / (2 * earth_r), zt)
    # (and by colour: where the reconstruction put the sea's surface metres too high, the photos' blue water, and
    # the white water beside it, still counted as land)
    watery = gaussian_filter((seen & (mos[..., 2] > mos[..., 0] + 12) & (mos.mean(-1) > 50)).astype(np.float32), 30, mode=wrap)
    gentle = gaussian_filter((1 - ramp(steep, 0.35, 0.65)) * ramp(above, 2.0, 5.0), 25, mode=wrap) * (1 - ramp(watery, 0.04, 0.2))
    alpha = cover * ramp(gentle, 0.5, 0.95) * ramp(R_, under_at(TA[:nrow]) - 12, under_at(TA[:nrow]) - 2) \
        * (1 - ramp(R_, 0.85 * reach_max, reach_max))
    solid = (alpha > 0.5).astype(np.float32)
    reach = float(np.max(R_[alpha > 0.5], initial=0.0))

    def sm(a_, sg):
        return gaussian_filter(a_, (sg, sg, 0), mode=("nearest", "wrap", "nearest")) if a_.ndim == 3 \
            else gaussian_filter(a_, sg, mode=wrap)
    # The base texture's broad colours steered to the mosaic's near it (blurs of 60 texels: an eighth of the distance
    # from the site)
    ratio = sm(mos * solid[..., None], 60) / np.maximum(sm(base * solid[..., None], 60), 1e-3)
    near = (ramp(sm(solid, 60), 0.02, 0.3) * ramp(above, 0.8, 1.5))[..., None]  # (not the sea: the app reads its surf off it)
    base = base * (1 + (np.clip(ratio, 0.5, 2.5) - 1) * near)
    out = tex.copy()
    out[:nrow] = base * (1 - alpha[..., None]) + mos * alpha[..., None]
    if args.mosaic_preview:  # top-down, north up: the mosaic alone (unseen texels magenta) beside the blended texture
        n, half = 1100, min(reach_max, max(1.4 * reach, 60.0))
        g = (np.arange(n) + 0.5) / n * 2 * half - half
        gx, gy_ = np.meshgrid(g, -g)
        rr = np.hypot(gx, gy_)
        ri = np.clip(np.log(np.maximum(rr, TEX_R0) / TEX_R0) / math.log(Qt), 0, nrow - 1).astype(int)
        ai = (np.arctan2(gx, gy_) % (2 * np.pi) / (2 * np.pi) * args.tex_width).astype(int) % args.tex_width
        raw = np.where(seen[..., None], col.reshape(shape + (3,)) / np.maximum(wsum, 1e-20).reshape(shape + (1,)),
                       np.array([255, 0, 255], np.float32))
        Image.fromarray(np.concatenate([raw[ri, ai], out[:nrow][ri, ai]], 1).clip(0, 255).astype(np.uint8)).save(
            args.mosaic_preview, quality=90)
    full = np.zeros(TR.shape, np.float32)
    full[:nrow] = alpha
    MOSAIC.update(mos=mos, base=base, seen=seen, alpha=alpha, graze=gbest.reshape(shape), gentle=gentle, above=above, steep=steep,
                  height=Zp, nrow=nrow)
    print(f"photo mosaic: {used} of {len(names)} photos, out to {reach:.0f} m, "
          f"{(solid * R_ ** 2).sum() / (R_ ** 2 * (R_ < max(reach, 1.0))).sum():.0%} of the land's area within that")
    return out, full


# The mosaic's coverage goes into the glb as texture 3, laid out as the terrain's own (a third its size): there the
# viewer leaves the land's own plants, rocks and shading alone
photo_mask_png = None
synth_jpeg = None
MOSAIC = {}  # what photo_mosaic worked out, for the ground synthesis trial
if build.get("photo_mosaic"):
    synth_cover = None
    synth_jpeg = None
    tex, photo_cover = photo_mosaic(tex, reach_max=max(450.0, args.synth_reach) if args.synth_dump else 450.0)
    if args.synth_dump:
        n_ = MOSAIC["nrow"]
        np.savez(args.synth_dump, tex=tex[:n_].astype(np.float32), tr=tr[:n_], tex_width=args.tex_width, r0=TEX_R0, qt=Qt,
                 under=args.under, sun=[cfg["sun"]["bearing"], cfg["sun"]["elevation"]],
                 **{k: v for k, v in MOSAIC.items() if k != "nrow"})
        raise SystemExit(f"ground synthesis inputs -> {args.synth_dump}")
    if args.ground_synth:
        # (trial: the land's fine structure as its own image, the texture's first rows, which the app multiplies in;
        # stored halved, so 128 is no change)
        L = np.load(args.ground_synth)
        n_ = L["fine"].shape[0]
        synth_cover = np.zeros_like(photo_cover)
        synth_cover[:n_] = L["mask"]
        buf = BytesIO()
        Image.fromarray((L["fine"] * 127.5).clip(0, 255).round().astype(np.uint8)).save(buf, "JPEG", quality=90)
        synth_jpeg = buf.getvalue()
        detail["synth"] = {"texture": 4, "rows": n_ / tex_rows}
        print(f"ground synthesis: {args.ground_synth}, {float((L['mask'] > 0.5).mean()):.0%} of the texels out to "
              f"{tr[n_ - 1]:.0f} m, {len(synth_jpeg) / 1e6:.1f} MB")
    if photo_cover.max() > 0.5:
        buf = BytesIO()
        cover_img = Image.fromarray((photo_cover * 255).round().astype(np.uint8)).resize(
            (args.tex_width // 3, tex_rows // 3), Image.BILINEAR)
        if args.ground_synth:
            # (trial: the synthesis's coverage in the green channel; the app reads the mosaic's from the red as before)
            g_img = Image.fromarray((synth_cover * 255).round().astype(np.uint8)).resize(cover_img.size, Image.BILINEAR)
            cover_img = Image.merge("RGB", [cover_img, g_img, Image.new("L", cover_img.size, 0)])
        cover_img.save(buf, "PNG", optimize=True)
        photo_mask_png = buf.getvalue()
        detail["photoMask"] = 3
t_air = np.exp(-TR / (args.haze_km * 1000))[..., None]  # aerial perspective
tex = tex * t_air + air * (1 - t_air)
tex = tex.clip(0, 255).astype(np.uint8)
buf = BytesIO()
Image.fromarray(tex).save(buf, "JPEG", quality=88)
jpeg = buf.getvalue()
s0, img0 = levels[0]
half0 = img0.shape[0] * s0 / 2
c0, c1 = int(round((half0 - CS) / s0)), int(round((half0 + CS) / s0))
buf = BytesIO()
Image.fromarray(img0[c0:c1, c0:c1].clip(0, 255).astype(np.uint8)).resize((512, 512), Image.LANCZOS).save(buf, "JPEG", quality=88)
jpeg_center = buf.getvalue()
print(f"terrain texture: {args.tex_width} x {tex_rows}, {len(jpeg) / 1e6:.1f} MB")


def write_glb(path, pos, uv, idx_under, idx_out, jpeg, cpos, cuv, cidx, jpeg_center):
    """Textured, unlit, double-sided meshes (KHR_materials_unlit) with embedded images: "terrain_under" and
    "terrain_under_center" (the viewer draws them without writing depth) and "terrain". The terrain materials' extras
    say how to draw the detail texture (texture 2, not used by any material)."""
    blobs = [pos.tobytes(), uv.tobytes(), idx_under.tobytes(), idx_out.tobytes(), jpeg,
             cpos.tobytes(), cuv.tobytes(), cidx.tobytes(), jpeg_center, detail_jpeg]
    if photo_mask_png:
        blobs.append(photo_mask_png)
    if synth_jpeg:
        blobs.append(synth_jpeg)
    views, offset = [], 0
    for b in blobs:
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(b)})
        offset += (len(b) + 3) // 4 * 4
    for i, target in enumerate([34962, 34962, 34963, 34963, None, 34962, 34962, 34963]):
        if target:
            views[i]["target"] = target

    def material(name, texture, extras=None):
        m = {"name": name, "doubleSided": True, "extensions": {"KHR_materials_unlit": {}},
             "pbrMetallicRoughness": {"baseColorTexture": {"index": texture}, "metallicFactor": 0, "roughnessFactor": 1}}
        if extras:
            m["extras"] = extras
        return m
    extras = {"detail": detail}
    gltf = {
        "asset": {"version": "2.0", "generator": "env_build.py"},
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0, "scenes": [{"nodes": [0, 1, 2]}],
        "nodes": [{"mesh": 0, "name": "terrain_under"}, {"mesh": 1, "name": "terrain"},
                  {"mesh": 2, "name": "terrain_under_center"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]},
                   {"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 3, "material": 1}]},
                   {"primitives": [{"attributes": {"POSITION": 4, "TEXCOORD_0": 5}, "indices": 6, "material": 2}]}],
        "materials": [material("terrain_under", 0, extras), material("terrain", 0, extras),
                      material("terrain_under_center", 1)],
        "textures": [{"source": 0, "sampler": 0}, {"source": 1, "sampler": 1}, {"source": 2, "sampler": 2}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 33071},
                     {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071},
                     {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "images": [{"bufferView": 4, "mimeType": "image/jpeg"}, {"bufferView": 8, "mimeType": "image/jpeg"},
                   {"bufferView": 9, "mimeType": "image/jpeg"}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
             "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(uv), "type": "VEC2"},
            {"bufferView": 2, "componentType": 5125, "count": len(idx_under), "type": "SCALAR"},
            {"bufferView": 3, "componentType": 5125, "count": len(idx_out), "type": "SCALAR"},
            {"bufferView": 5, "componentType": 5126, "count": len(cpos), "type": "VEC3",
             "min": cpos.min(0).tolist(), "max": cpos.max(0).tolist()},
            {"bufferView": 6, "componentType": 5126, "count": len(cuv), "type": "VEC2"},
            {"bufferView": 7, "componentType": 5125, "count": len(cidx), "type": "SCALAR"},
        ],
        "bufferViews": views, "buffers": [{"byteLength": offset}],
    }
    if photo_mask_png:
        gltf["images"].append({"bufferView": 10, "mimeType": "image/png"})
        gltf["textures"].append({"source": 3, "sampler": 0})
    if synth_jpeg:
        gltf["images"].append({"bufferView": 11, "mimeType": "image/jpeg"})
        gltf["textures"].append({"source": 4, "sampler": 0})
    js = json.dumps(gltf).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    body = b"".join(b + b"\0" * ((4 - len(b) % 4) % 4) for b in blobs)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(body)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(body), 0x004E4942) + body)


write_glb(args.out + "_terrain.glb", pos, uv, idx_under, idx_out, jpeg, cpos, cuv, cidx, jpeg_center)

# Sky ---------------------------------------------------------------------------------------------------------------
W = args.sky_width
Hs = W // 2
uu = (np.arange(W) + 0.5) / W
vv = (np.arange(Hs) + 0.5) / Hs
U, V = np.meshgrid(uu, vv)
ph, th = U * 2 * np.pi, V * np.pi
d_view = np.stack([-np.cos(ph) * np.sin(th), -np.cos(th), -np.sin(ph) * np.sin(th)], -1)  # sphere rotated pi about X
d_enu = d_view.reshape(-1, 3) @ Rv
s_el = np.degrees(np.arcsin(np.clip(d_enu[:, 2], -1, 1)))
# The photos' sky by elevation, the same all around (its lowest colour down to the horizon), a little darker overhead,
# above where the photos reach; below the horizon (behind the terrain's far edge), haze
col = np.stack([np.interp(s_el, sky_el, sky_prof[:, ch]) for ch in range(3)], -1)
col = col * (1 - 0.06 * ramp(s_el, sky_el.max(), 90)[:, None])
down_w = ramp(-s_el, 0.5, 4)[:, None]
col = col * (1 - down_w) + air * down_w
Image.fromarray(col.reshape(Hs, W, 3).clip(0, 255).astype(np.uint8)).save(args.out + "_sky.jpg", quality=90)
print(f"sky: {W} x {Hs} -> {args.out}_sky.jpg")
background = "#%02x%02x%02x" % tuple(int(x) for x in air.clip(0, 255))
print(f"background colour {background}; camera far plane at least {args.r_max * APP * 1.1:.0f} app units")

"""A scene's splats drawn from where a visitor stands (not from the photos' cameras, as photo_support.py does): the
loader and the rasteriser shared by visitor_probe.py and splat_clean.py.

Everything is in metres east, north, up from the scene's centre. A view is a pinhole camera at `eye` looking at
`to`, level (no roll), with a vertical field of view like the app's (50 degrees).
"""
import json
import math
import os

import numba
import numpy as np
from scene_level import level_of, level_ground, site

WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def source(sid):
    """The model the cleanup starts from: without sky and, where shoreline.py found a sea, without sea."""
    src = os.path.join(WORK, "splat_nosky", f"{sid}_shore.splat")
    if not (os.path.exists(src) and os.path.exists(os.path.join(WORK, "sea", f"{sid}_shore.npz"))):
        src = os.path.join(WORK, "splat_nosky", f"{sid}_nosky.splat")
    return src


def load(sid, src=None, level=False):
    """level: turned level where scenes.json has the scene's lean (the surroundings' steps; everything else keeps the frame of the photos' poses)."""
    cfg = json.load(open(os.path.join(WORK, "scenes.json")))[sid]
    src = src or source(sid)
    k = 0.8 / cfg["diameter"]
    b = np.fromfile(src, dtype=np.uint8).reshape(-1, 32)
    h = math.radians(cfg["heading"])
    Rv = np.array([[math.cos(h), 0, math.sin(h)], [0, 1, 0], [-math.sin(h), 0, math.cos(h)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    Q = level_of(cfg) if level else None
    if Q is not None:                                                         # the file's own bytes turned too, for whoever writes them out again
        V = Rv @ Q @ Rv.T; b = b.copy(); b[:, :12] = (b[:, :12].copy().view(np.float32).reshape(-1, 3).astype(np.float64) @ V.T).astype(np.float32).view(np.uint8).reshape(-1, 12)
        w_ = math.sqrt(max(1 + V[0, 0] + V[1, 1] + V[2, 2], 1e-12)) / 2; x_, y_, z_ = (V[2, 1] - V[1, 2]) / (4 * w_), (V[0, 2] - V[2, 0]) / (4 * w_), (V[1, 0] - V[0, 1]) / (4 * w_)
        q = (b[:, 28:32].astype(np.float64) - 128) / 128; q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12; w, x, y, z = q.T
        q = np.stack([w_ * w - x_ * x - y_ * y - z_ * z, w_ * x + x_ * w + y_ * z - z_ * y, w_ * y - x_ * z + y_ * w + z_ * x, w_ * z + x_ * y - y_ * x + z_ * w], 1); b[:, 28:32] = np.clip(np.round(q * 128 + 128), 0, 255).astype(np.uint8)
    enu = (b[:, :12].copy().view(np.float32).reshape(-1, 3) / k @ Rv).astype(np.float64)
    sig = (b[:, 12:24].copy().view(np.float32).reshape(-1, 3) / k).astype(np.float64)
    q = (b[:, 28:32].astype(np.float64) - 128) / 128; q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    w, x, y, z = q.T
    R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
                  np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
                  np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)
    axes = np.einsum("ij,njk->nik", Rv.T, R)
    cov = np.einsum("nik,nk,njk->nij", axes, sig ** 2, axes)
    cov6 = np.ascontiguousarray(np.stack([cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2]], 1))
    return dict(b=b, enu=np.ascontiguousarray(enu), sig=sig, cov6=cov6, opacity=b[:, 27].astype(np.float64) / 255,
                rgb=b[:, 24:27].astype(np.float64), src=src, cfg=cfg)


def on_trial(id_):
    """The entry of a place that isn't live yet, from the trial app (TRIAL, else ~/repos/splatacama-surroundings), its surroundings in the places where the live app has them. {} if there is none."""
    f = os.path.join(os.path.expanduser(os.environ.get("TRIAL", "~/repos/splatacama-surroundings")), "src/data/landmarks.json"); s = next((q for q in (json.load(open(f)) if os.path.exists(f) else []) if q["id"] == id_), {}); return {**s, **s.get("surroundings", {})}


def limits(sid):
    """Where the app lets a visitor's camera be, in metres (GSplatViewer.tsx, keepCameraInLimits). landmarks.json's `view` is in VIEWER UNITS
    of diameter / 8 metres (metersPerUnit), not in metres: the point the camera circles stays within half of view.radius of the centre and
    up to 1.5 units over it (`target`, `target_up`), the camera itself within view.radius of the centre, measured on the ground (`around`),
    and within view.maxDistance of that point (`away`); never lower than 1.5 m over the ground and .5 m over what stands on it.
    From landmarks.json of APP (an app folder) or of the deployed version (origin/main); a site not in it is looked up in the trial app, and gets the app's defaults if it isn't there either."""
    import subprocess
    cfg = json.load(open(os.path.join(WORK, "scenes.json")))[sid]; app = os.environ.get("APP"); id_ = site(sid)
    try: text = open(os.path.join(os.path.expanduser(app), "src/data/landmarks.json")).read() if app else subprocess.run(["git", "-C", os.path.expanduser("~/repos/splatacama"), "show", "origin/main:src/data/landmarks.json"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError): text = "[]"
    s = next((q for q in json.loads(text) if q["id"] == id_), None); s = on_trial(id_) if s is None else s; v = s.get("view") or {}; u = s.get("metersPerUnit", cfg["diameter"] / 8)
    return dict(target=v.get("radius", 14) * u / 2, target_up=1.5 * u, around=v.get("radius", 14) * u, away=v.get("maxDistance", 14) * u, near=v.get("minDistance", 1) * u, unit=u)


def keeps_plain(sid):          # a scene (or site) whose new versions are drawn plain like its live one: only a part of an older model was made anew ("near": {"plain": true} in scenes.json)
    return any((c.get("near") or {}).get("plain") for k, c in json.load(open(os.path.join(WORK, "scenes.json"))).items() if isinstance(c, dict) and (k == sid or site(k) == site(sid)))


def fades(sid, path):
    """Does the app draw this file of a scene faded, as near_fit.py's splats need it (near_refit.py says why), or plain (landmarks.json: `plainBlur`; what msplat and Brush trained)? The published version: as landmarks.json says
    (`lightPlainBlur`: the phone's file). One that was published before it (v1, v2 ...) was plain; anything else, a trial or a version still to come, will be faded, unless the scene keeps `plainBlur` (`"near": {"plain": true}` in scenes.json: only a part of it was made anew)."""
    import re, subprocess
    m = re.search(r"_land_v(\d+)(_light)?(_tree)?\.p?splat$", os.path.basename(path)); app = os.environ.get("APP"); id_ = site(sid); keeps = keeps_plain(sid)
    if not m: return not keeps
    try: text = open(os.path.join(os.path.expanduser(app), "src/data/landmarks.json")).read() if app else subprocess.run(["git", "-C", os.path.expanduser("~/repos/splatacama"), "show", "origin/main:src/data/landmarks.json"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError): return True
    s = next((q for q in json.loads(text) if q["id"] == id_), {}); n = lambda k: int((re.search(r"_land_v(\d+)[._]", s.get(k, "")) or [0, 0])[1]); full, live, plain = n("gsplatUrl"), n("gsplatLightUrl" if m[2] else "gsplatUrl"), bool(s.get("plainBlur"))
    if m[2] and int(m[1]) == full != live: return not plain          # (the phones' file that came with the computer's, before a newer one took its place alone: near/far/phones.sh)
    if not live or int(m[1]) != live: return bool(live) and int(m[1]) > live and not keeps
    return not (s.get("lightPlainBlur", plain) if m[2] else plain)


def camera(eye, to, width, height, fov=50.0):
    eye = np.asarray(eye, float); f = np.asarray(to, float) - eye; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
    d = -np.cross(r, f)
    Rc = np.ascontiguousarray(np.stack([r, d, f]))
    fl = (height / 2) / math.tan(math.radians(fov) / 2)
    return Rc, np.ascontiguousarray(-Rc @ eye), fl, width / 2, height / 2


@numba.njit(cache=True)
def draw(enu, cov6, opacity, rgb, keep, Rc, tc, fl, cx, cy, W, H, lead, lead_rel):
    """One view, front to back. Returns the picture (premultiplied; add the background times T), the transmittance T,
    the depth (opacity-weighted sum; divide by 1 - T), and per splat: `seen`, how clear the line of sight to its centre
    is a little in front of it (-1 out of frame), and the pixel of its centre (u, v; -1 out of frame)."""
    n = enu.shape[0]
    depth = np.empty(n, np.float32); us = np.empty(n, np.float32); vs = np.empty(n, np.float32)
    ca = np.empty(n, np.float32); cb = np.empty(n, np.float32); cc = np.empty(n, np.float32); rad = np.empty(n, np.int32)
    sel = np.empty(n, np.int64); m = 0
    for i in range(n):
        if not keep[i]: continue
        px = Rc[0, 0] * enu[i, 0] + Rc[0, 1] * enu[i, 1] + Rc[0, 2] * enu[i, 2] + tc[0]
        py = Rc[1, 0] * enu[i, 0] + Rc[1, 1] * enu[i, 1] + Rc[1, 2] * enu[i, 2] + tc[1]
        pz = Rc[2, 0] * enu[i, 0] + Rc[2, 1] * enu[i, 1] + Rc[2, 2] * enu[i, 2] + tc[2]
        if pz < 0.2: continue
        u = fl * px / pz + cx; v = fl * py / pz + cy
        if u < -80 or u > W + 80 or v < -80 or v > H + 80: continue
        j00 = fl / pz; j02 = -fl * px / (pz * pz); j11 = fl / pz; j12 = -fl * py / (pz * pz)
        m0 = j00 * Rc[0, 0] + j02 * Rc[2, 0]; m1 = j00 * Rc[0, 1] + j02 * Rc[2, 1]; m2 = j00 * Rc[0, 2] + j02 * Rc[2, 2]
        n0 = j11 * Rc[1, 0] + j12 * Rc[2, 0]; n1 = j11 * Rc[1, 1] + j12 * Rc[2, 1]; n2 = j11 * Rc[1, 2] + j12 * Rc[2, 2]
        c00, c01, c02, c11, c12, c22 = cov6[i, 0], cov6[i, 1], cov6[i, 2], cov6[i, 3], cov6[i, 4], cov6[i, 5]
        t0 = c00 * m0 + c01 * m1 + c02 * m2; t1 = c01 * m0 + c11 * m1 + c12 * m2; t2 = c02 * m0 + c12 * m1 + c22 * m2
        sxx = m0 * t0 + m1 * t1 + m2 * t2 + 0.3
        sxy = n0 * t0 + n1 * t1 + n2 * t2
        t0 = c00 * n0 + c01 * n1 + c02 * n2; t1 = c01 * n0 + c11 * n1 + c12 * n2; t2 = c02 * n0 + c12 * n1 + c22 * n2
        syy = n0 * t0 + n1 * t1 + n2 * t2 + 0.3
        det = sxx * syy - sxy * sxy
        if det <= 1e-9: continue
        r = int(math.ceil(3.0 * math.sqrt(max(sxx, syy))))
        if r > 160: r = 160
        if u + r < 0 or u - r >= W or v + r < 0 or v - r >= H: continue
        sel[m] = i; depth[m] = pz; us[m] = u; vs[m] = v; ca[m] = syy / det; cb[m] = -sxy / det; cc[m] = sxx / det; rad[m] = r
        m += 1
    order = np.argsort(depth[:m])
    T = np.ones((H, W), np.float32)
    img = np.zeros((H, W, 3), np.float32); dep = np.zeros((H, W), np.float32)
    seen = np.full(n, -1.0, np.float32); pu = np.full(n, -1.0, np.float32); pv = np.full(n, -1.0, np.float32)
    j = 0
    for kk in range(m + 1):
        limit = 1e30
        if kk < m:
            o = order[kk]; limit = depth[o] - (lead + lead_rel * depth[o])
        while j < m and depth[order[j]] < limit:
            p_ = order[j]; i = sel[p_]; u = us[p_]; v = vs[p_]; r = rad[p_]
            iu = int(u); iv = int(v); op = opacity[i]
            for yy in range(max(0, iv - r), min(H, iv + r + 1)):
                ddy = yy + 0.5 - v
                for xx in range(max(0, iu - r), min(W, iu + r + 1)):
                    ddx = xx + 0.5 - u
                    p = -0.5 * (ca[p_] * ddx * ddx + cc[p_] * ddy * ddy) - cb[p_] * ddx * ddy
                    if p < -4.5: continue
                    al = op * math.exp(p)
                    if al < 0.004: continue
                    if al > 0.99: al = 0.99
                    t = T[yy, xx]
                    if t < 0.003: continue
                    wgt = al * t
                    img[yy, xx, 0] += wgt * rgb[i, 0]; img[yy, xx, 1] += wgt * rgb[i, 1]; img[yy, xx, 2] += wgt * rgb[i, 2]
                    dep[yy, xx] += wgt * depth[p_]
                    T[yy, xx] = t * (1.0 - al)
            j += 1
        if kk < m:
            i = sel[o]; u = us[o]; v = vs[o]
            if 0 <= u < W and 0 <= v < H:
                seen[i] = T[int(v), int(u)]; pu[i] = u; pv[i] = v
    return img, T, dep, seen, pu, pv


@numba.njit(parallel=True, cache=True)
def draw_views(enu, cov6, opacity, rgb, keep, Rcs, tcs, fl, cx, cy, W, H, Ts, Ds, seen, pu, pv):
    for j in numba.prange(Rcs.shape[0]):
        _, T, dep, s, u, v = draw(enu, cov6, opacity, rgb, keep, Rcs[j], tcs[j], fl, cx, cy, W, H, 0.3, 0.01)
        Ts[j] = T; Ds[j] = dep; seen[j] = s; pu[j] = u; pv[j] = v


def stand_views(piece, ground, half, eye=1.7, spots=30):
    """Where a visitor looks from: standing at up to `spots` places spread over the footprint (and at its centre),
    eyes `eye` m over the ground, looking level in six directions; and from outside and above, eight ways round at 12
    and 35 degrees over the footprint's middle. Returns [(eye, to)], metres east, north, up."""
    from scipy.ndimage import binary_erosion, distance_transform_edt
    n = piece.shape[0]
    inner = binary_erosion(piece, iterations=3)
    step = max(8.0, math.sqrt(piece.sum() / spots))
    places = []
    for y in np.arange(step / 2, n, step):
        for x in np.arange(step / 2, n, step):
            if inner[int(y), int(x)]: places.append((int(y), int(x)))
    _, (ni, nj) = distance_transform_edt(~inner, return_indices=True)
    places.append((int(ni[half, half]), int(nj[half, half])))
    views = []
    for i, j in places:
        z = float(ground[max(i - 3, 0):i + 4, max(j - 3, 0):j + 4].max()) + eye
        e0 = np.array([j + 0.5 - half, i + 0.5 - half, z])
        for az in range(0, 360, 60):
            views.append((e0, e0 + 50 * np.array([math.sin(math.radians(az)), math.cos(math.radians(az)), 0])))
    ys, xs = np.nonzero(piece)
    mid = np.array([xs.mean() + 0.5 - half, ys.mean() + 0.5 - half, float(np.median(ground[piece]))])
    reach = float(np.hypot(xs + 0.5 - half - mid[0], ys + 0.5 - half - mid[1]).max())
    for el in (12, 35):
        for az in range(0, 360, 45):
            d = np.array([math.cos(math.radians(el)) * math.sin(math.radians(az)), math.cos(math.radians(el)) * math.cos(math.radians(az)), math.sin(math.radians(el))])
            views.append((mid + 1.3 * reach * d, mid))
    return views


W_, H_ = 1100, 700


def flecks(m, keep, views, water=None, z0=0.0, half=300, base=None, ground=None, chunk=18, show=None, skyline=None):
    """What a visitor sees of the splats in `keep` that is not part of anything solid: per splat, in how many of the
    views its centre lies, with a clear line of sight, on a fleck or a wisp against the sky.

    In each view the picture's solid pixels (under 0.3 of the light gets through) are grouped into touching bodies. A
    body is a thing when it covers 1 m2 or more as seen (pixels at their own depth) or 1500 pixels, and stands on the
    ground: some of it (20 pixels, 3% at least) lies within a metre of the ground's height there (`ground`, the 1 m
    grid of the model's ground; a pale sheet of 10 m2 hung 3 m over Pozo Agua Dulce's cliff). Everything else
    that shows against the sky is a fleck (a small body standing apart) or a wisp (half-transparent stuff): unless it
    lies within 0.25 m, 3 pixels at least, of a thing, which is the soft edge any splat surface has, or over the sea
    (`water`, the 1 m grid of the sea as drawn, at height `z0`), which the viewer draws behind it.

    The second count is of thin things: what shows solid (T < 0.5) in a part of the picture narrower than 0.6 m at
    its own depth (4 to 32 pixels), by a morphological opening of the solid pixels. Those are the feathers and spikes
    on a skyline, joined to the ground and so no flecks; but posts, fences and frames are thin too, so the caller
    must have another reason to take one (splat_actual.py: the photos don't back it).

    `skyline`, if given (an int32 array, one per splat), is added to: in how many views the splat shows on a skyline,
    solid with open sky straight above it within a metre at its depth (3 to 60 pixels).

    With `base`, also returns per view the share of what `base` shows solid (T < 0.15) that `keep` leaves open
    (T > 0.5): the holes a cleanup made, as a visitor sees them. With `ground` too, only of what `base` shows within a
    metre of the ground's height: surfaces, not the junk in the air that a cleanup is there to take."""
    from scipy.ndimage import distance_transform_edt, label
    n = len(m["enu"]); W, H = W_, H_
    cams = [camera(e, t, W, H) for e, t in views]
    fl, cx, cy = cams[0][2:]
    ang = 1.0 / fl
    count = np.zeros(n, np.int32); thin_count = np.zeros(n, np.int32); visible = np.zeros(n, np.int32); opened = []
    radii = np.array([2, 3, 6, 11, 16])
    yy, xx = np.mgrid[0:H, 0:W]
    ray_c = np.stack([(xx + 0.5 - cx) / fl, (yy + 0.5 - cy) / fl, np.ones((H, W))], -1)
    for first in range(0, len(cams), chunk):
        part = cams[first:first + chunk]; c = len(part)
        Rcs = np.ascontiguousarray(np.array([p[0] for p in part])); tcs = np.ascontiguousarray(np.array([p[1] for p in part]))
        Ts = np.zeros((c, H, W), np.float32); Ds = np.zeros((c, H, W), np.float32)
        seen = np.zeros((c, n), np.float32); pu = np.zeros((c, n), np.float32); pv = np.zeros((c, n), np.float32)
        draw_views(m["enu"], m["cov6"], m["opacity"], m["rgb"], keep, Rcs, tcs, fl, cx, cy, W, H, Ts, Ds, seen, pu, pv)
        if base is not None:
            Tb = np.zeros((c, H, W), np.float32); junk = np.zeros((c, H, W), np.float32)
            s2 = np.zeros((c, n), np.float32); u2 = np.zeros((c, n), np.float32); v2 = np.zeros((c, n), np.float32)
            draw_views(m["enu"], m["cov6"], m["opacity"], m["rgb"], base, Rcs, tcs, fl, cx, cy, W, H, Tb, junk, s2, u2, v2)
            for j in range(c):
                had = Tb[j] < 0.15
                if ground is not None:
                    db = junk[j] / np.maximum(1 - Tb[j], 1e-4)
                    pos = np.asarray(views[first + j][0])[None, None, :] + db[..., None] * (ray_c @ Rcs[j])
                    gi = np.clip((pos[..., 1] + half).astype(int), 0, 2 * half - 1); gj = np.clip((pos[..., 0] + half).astype(int), 0, 2 * half - 1)
                    had &= pos[..., 2] - ground[gi, gj] < 1.0 + db / 100
                opened.append(float(((Ts[j] > 0.5) & had).sum() / max(had.sum(), 1)) if had.sum() > 500 else 0.0)
            del Tb, junk, s2, u2, v2
        for j in range(c):
            T = Ts[j]; depth = Ds[j] / np.maximum(1 - T, 1e-4)
            solid = T < 0.3
            lab, cnt = label(solid, np.ones((3, 3), bool))
            px = np.bincount(lab.ravel(), minlength=cnt + 1)
            m2 = np.bincount(lab.ravel(), weights=((depth * ang) ** 2).ravel(), minlength=cnt + 1)
            thing = (m2 >= 1.0) | (px >= 1500); thing[0] = False
            if ground is not None:
                pos = np.asarray(views[first + j][0])[None, None, :] + depth[..., None] * (ray_c @ Rcs[j])
                gi = np.clip((pos[..., 1] + half).astype(int), 0, 2 * half - 1); gj = np.clip((pos[..., 0] + half).astype(int), 0, 2 * half - 1)
                low_px = solid & (pos[..., 2] - ground[gi, gj] < 1.0 + depth / 100)
                on_ground = np.bincount(lab.ravel(), weights=low_px.ravel().astype(np.float64), minlength=cnt + 1)
                thing &= on_ground >= np.maximum(20, 0.03 * px)
            mass = thing[lab]
            sea = np.zeros((H, W), bool)
            if water is not None:
                eye = views[first + j][0]; d = ray_c @ Rcs[j]   # (rows of Rc are the camera's axes: the ray in the world)
                down = d[..., 2] < -1e-3
                t = np.where(down, (z0 - eye[2]) / np.minimum(d[..., 2], -1e-3), 0)
                pe = eye[0] + t * d[..., 0]; pn = eye[1] + t * d[..., 1]
                sea = down & (t > 0) & water[np.clip((pn + half).astype(int), 0, 2 * half - 1), np.clip((pe + half).astype(int), 0, 2 * half - 1)]
            away = distance_transform_edt(~mass) if mass.any() else np.full((H, W), 1e6)
            edge = away <= np.maximum(3.0, 0.25 / np.maximum(depth * ang, 1e-4))
            bad = (T < 0.9) & ~mass & ~edge & ~sea
            if show is not None and first + j in show: show[first + j] = (T.copy(), bad.copy())
            # thin: solid, but gone after an opening by a disc of 0.3 m at the pixel's depth (through distance transforms)
            solid2 = T < 0.5
            inside_ = distance_transform_edt(solid2)
            want = np.clip(0.3 / np.maximum(depth * ang, 1e-4), radii[0], radii[-1])
            cls = np.abs(want[..., None] - radii[None, None, :]).argmin(-1)
            thin = np.zeros((H, W), bool)
            for c_, r_ in enumerate(radii):
                here = solid2 & (cls == c_)
                if not here.any(): continue
                core = inside_ >= r_
                opened_r = (distance_transform_edt(~core) < r_) if core.any() else np.zeros((H, W), bool)
                thin |= here & ~opened_r
            vis = (seen[j] > 0.25) & keep
            iu = pu[j][vis].astype(int); iv = pv[j][vis].astype(int)
            idx = np.flatnonzero(vis)
            visible[idx] += 1
            count[idx[bad[iv, iu]]] += 1
            thin_count[idx[thin[iv, iu]]] += 1
            if skyline is not None:
                rows = np.arange(H)[:, None]
                up = rows - np.maximum.accumulate(np.where(T > 0.9, rows, -10 ** 6), axis=0)
                on_sky = solid2 & (up <= np.clip(1.0 / np.maximum(depth * ang, 1e-4), 3, 60))
                skyline[idx[on_sky[iv, iu]]] += 1
    return (count, thin_count, visible, opened) if base is not None else (count, thin_count, visible)

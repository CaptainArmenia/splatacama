"""Surroundings from the photos, a check for a new version of a site: the page with the version before and with the one now, from 52 places a
visitor can reach. Lists what differs, where that is, and which of the two is closer to the photos there. The page asks for the
files of <new name>; the first time it is given those of <old name> instead, so both must be in the app's local-assets.

usage: uv run --no-project --with playwright==1.63.0 --with pillow --with numpy --with scipy --with opencv-python-headless \\
         python tools/surround_oldnew.py <site> <dir> <old name> <new name> <out.jpg: the largest changes, before | now>
"""
import io, os, sys, time
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from playwright.sync_api import sync_playwright
from surround_views import Views
site, D, old, new, out = sys.argv[1:6]; W, H = 1200, 760; V = Views(D, W, H); F = V.F; t0 = time.time()
ground = lambda e, n: float(map_coordinates(V.z, [[np.log(max(np.hypot(e, n), V.r[0]) / V.r[0]) / V.step], [(np.arctan2(e, n) % (2 * np.pi)) / (2 * np.pi) * V.nb]], order=1, mode="nearest")[0])
views = []
for name, count, rad, up, over_ground, pitch, turn in (("low, looking out", 16, 20, 2.2, True, -3, 0), ("middle, looking out", 16, 10, 13, False, -11, 0), ("high", 8, 1, 38, False, -30, 0), ("low, across the site", 12, 22, 3, True, -4, 180)):
    for k in range(count):
        a = 2 * np.pi * (k + .37) / count; e, n = rad * np.sin(a), rad * np.cos(a); h = max(ground(e, n), -99) + up if over_ground else max(ground(e, n), 0) + up; b = a + np.radians(turn); p = np.radians(pitch); look = np.array([np.cos(p) * np.sin(b), np.cos(p) * np.cos(b), np.sin(p)]); views.append((name, k, np.array([e, n, h]), look))


def shots(p, swap):
    b = p.chromium.launch(args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"]); cx = b.new_context(viewport=dict(width=W, height=H)); pg = cx.new_page(); served = []
    if swap:
        def give(route): served.append(route.request.url); route.continue_(url=route.request.url.replace(new, old))
        cx.route(f"**/*{new}*", give)
    pg.goto(f"http://localhost:3060/scene/{site}"); pg.wait_for_function("window.__trialView && document.querySelector('canvas')", timeout=90000); pg.wait_for_timeout(1500)
    for _ in range(240):
        if not pg.locator("text=/Cargando|Procesando|Preparando|Descargando/").count(): break
        pg.wait_for_timeout(250)
    pg.wait_for_timeout(1500); pg.add_style_tag(content="[data-gsplat-container] ~ *, .glass, header, nav, aside, nextjs-portal { opacity: 0 !important }"); ims = []
    for _, _, c, f in views: pg.evaluate("([a, b]) => window.__trialView(a, b)", [c.tolist(), (c + 20 * f).tolist()]); pg.wait_for_timeout(900); ims.append(np.array(Image.open(io.BytesIO(pg.screenshot())).convert("RGB")))
    b.close(); print("old files served:" if swap else "new files", sorted({u.rsplit("/", 1)[-1][:60] for u in served}), flush=True); return ims


with sync_playwright() as p: A = shots(p, True); B = shots(p, False)
print(f"{len(views)} views twice, {time.time() - t0:.0f} s", flush=True)
photos = {}
def photo(i):
    if i not in photos: photos[i] = cv2.GaussianBlur(cv2.imread(os.path.join(str(V.c["photos"]), str(V.names[i]))), (0, 0), 3)[..., ::-1]
    return photos[i]
def ask(P, cam):          # the photos' colour of places, from the photo whose line of sight is closest to the page's
    mid = np.median(P, 0); best = (9, -1); v0 = (mid - cam) / np.linalg.norm(mid - cam)
    for i in range(len(V.names)):
        w = (P - V.C[i]) @ V.R[i].T; fx, fy, ox, oy, k1, k2, p1, p2 = V.c["orig"][i]; x, y = w[:, 0] / w[:, 2], w[:, 1] / w[:, 2]; q = x * x + y * y; rad = 1 + k1 * q + k2 * q * q; u, v = fx * (x * rad + 2 * p1 * x * y + p2 * (q + 2 * x * x)) + ox, fy * (y * rad + p1 * (q + 2 * y * y) + 2 * p2 * x * y) + oy
        if (w[:, 2] < 1).any() or q.max() > 1.5 or u.min() < 8 or v.min() < 8 or u.max() > 2 * ox - 8 or v.max() > 2 * oy - 8: continue
        v1 = (mid - V.C[i]) / np.linalg.norm(mid - V.C[i]); ang = np.degrees(np.arccos(np.clip(v0 @ v1, -1, 1)))
        if ang < best[0]: best = (ang, i, u, v)
    if best[1] < 0: return None
    _, i, u, v = best; im = photo(i); return best[0], i, im[v.astype(int).clip(0, im.shape[0] - 1), u.astype(int).clip(0, im.shape[1] - 1)].astype(float)


rows, crops, share = [], [], []; bl = lambda m: cv2.blur(m.astype(np.float32), (5, 5))
for (name, k, c, f), a, b in zip(views, A, B):
    a_, b_ = bl(a), bl(b); d = np.abs(b_ - a_).max(-1); m = (d > 14).astype(np.uint8); share.append(m.mean()); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); n, L, st, ce = cv2.connectedComponentsWithStats(m)
    right = np.cross(f, [0, 0, 1.0]); right /= np.linalg.norm(right); M = np.stack([right, np.cross(f, right), f])
    for i in np.argsort(-st[1:, 4])[:12] + 1:
        if st[i, 4] < 220: continue
        yy, xx = np.nonzero(L == i); pick = np.linspace(0, len(yy) - 1, min(len(yy), 160)).astype(int); yy, xx = yy[pick], xx[pick]; ray = np.stack([(xx + .5 - W / 2) / F, (yy + .5 - H / 2) / F, np.ones(len(xx))], -1) @ M; ray /= np.linalg.norm(ray, axis=1, keepdims=True); t = np.full(len(xx), 1.5); on = np.ones(len(xx), bool); P = np.full((len(xx), 3), np.nan)
        for _ in range(900):
            q = c + ray * t[:, None]; far = np.hypot(q[:, 0], q[:, 1]); g = map_coordinates(V.z, [np.log(np.maximum(far, V.r[0]) / V.r[0]) / V.step, (np.arctan2(q[:, 0], q[:, 1]) % (2 * np.pi)) / (2 * np.pi) * V.nb], order=1, mode="nearest"); hit = on & (q[:, 2] < g); P[hit] = q[hit]; on &= ~hit; t = np.where(on, t * 1.006 + .03, t); on &= t < 60000
            if not on.any(): break
        ok = np.isfinite(P[:, 0]); r_ = dict(view=name, k=k, px=int(st[i, 4]), box=st[i, :4].tolist(), a=a_[yy, xx].mean(0), b=b_[yy, xx].mean(0), d=d[yy, xx].mean())
        if ok.mean() < .5: el = np.degrees(np.arcsin(ray[:, 2].mean())); r_.update(where="sky", az=np.degrees(np.arctan2(ray[:, 0].mean(), ray[:, 1].mean())) % 360, el=el, dist=np.inf)
        else:
            Q = P[ok]; e, n = np.median(Q[:, 0]), np.median(Q[:, 1]); dist = np.hypot(e, n); wet = map_coordinates(V.sea, [[np.log(max(dist, V.r[0]) / V.r[0]) / V.step], [(np.arctan2(e, n) % (2 * np.pi)) / (2 * np.pi) * V.nb]], order=1, mode="nearest")[0] > .5; r_.update(where="water" if wet else "land", e=e, n=n, az=np.degrees(np.arctan2(e, n)) % 360, dist=dist)
            got = ask(Q, c)
            if got and got[0] < 25: r_.update(ph=got[2].mean(0), ang=got[0], i=got[1], da=np.abs(a_[yy, xx][ok] - got[2]).mean(), db=np.abs(b_[yy, xx][ok] - got[2]).mean())
        rows.append(r_); y0, x0 = max(0, int(ce[i][1]) - 90), max(0, int(ce[i][0]) - 150); crops.append((st[i, 4] * r_["d"], a[y0:y0 + 180, x0:x0 + 300], b[y0:y0 + 180, x0:x0 + 300]))
print(f"changed by more than 14 of 255: {np.mean(share):.2%} of the picture on average, {np.max(share):.2%} at most (view {views[int(np.argmax(share))][:2]})")
say = lambda v: "(" + ",".join(f"{q:.0f}" for q in v) + ")"
for r_ in sorted(rows, key=lambda r_: -r_["px"] * r_["d"])[:46]:
    print(f"{r_['px']:6d} px  {r_['view'][:22]:22s} {r_['k']:2d}  {r_['where']:5s} {r_['az']:4.0f} deg {r_['dist']:6.0f} m", f"at {r_['e']:.0f},{r_['n']:.0f}" if "e" in r_ else f"{r_['el']:.1f} up", f"{say(r_['a'])} -> {say(r_['b'])}", f"photo {r_['i']} ({r_['ang']:.0f} deg beside): {say(r_['ph'])}; off by {r_['da']:.0f} -> {r_['db']:.0f}" if "ph" in r_ else "no photo near that line")
g = [r_ for r_ in rows if "ph" in r_]; w = np.array([r_["px"] for r_ in g], float); print(f"all {len(rows)} regions; with a photo {len(g)}: off by {np.average([r_['da'] for r_ in g], weights=w):.1f} before, {np.average([r_['db'] for r_ in g], weights=w):.1f} now; better in {np.average([r_['db'] < r_['da'] for r_ in g], weights=w):.0%} of the area")
crops = [np.concatenate([x, y], 1) for _, x, y in sorted(crops, key=lambda q: -q[0]) if x.shape[:2] == (180, 300) and y.shape[:2] == (180, 300)][:24]
if crops: crops += [np.zeros_like(crops[0])] * (-len(crops) % 3); Image.fromarray(np.concatenate([np.concatenate(crops[i:i + 3], 1) for i in range(0, len(crops), 3)])).save(out, quality=88)
print(f"{time.time() - t0:.0f} s")

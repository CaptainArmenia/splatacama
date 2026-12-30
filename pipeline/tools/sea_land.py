"""sea_land.py <scene> [--open] [--masks] [--dry] [--pic out.jpg]   land that passes for the sea, told by where the lines of sight go
--open: "sea" in env2/<scene>/open.npz (surround_open.py: whatever is bluer than land and looks down on the sea by the elevation data). --masks: "water" in env2/<scene>/shore_mask (shore_mask.py, shore_wet.py: what looks like water). Both go by looks, and grey-blue cabins, metal roofs, a village's
houses and rock in the shade look like water. That did two kinds of harm at Pirca del chango Amaro (28 Dec 2026): a line of sight "to the sea" passes through all the land in front of it, and surround_surface.py keeps ground that no photo sees below every line of sight, so behind each such house or rock the
painted ground lay at the sea's level (19% of all land within 450 m more than 3 m too low; tools/trench.py measures it); and shore_water.py then painted sea there, from pictures of roofs.
A line of sight can reach the sea only where nothing stands in its way. So "water" is land where
 A  the photo's own depth, which two others share, stands more than 1 m (and 1% of the distance) over the sea, 0.8 m from 30 m away;
 B  the line of sight would meet the sea's level on land: more metres from any water than that shoreline (--near, --inland), a metre of tide and a small error of the angle can explain (a beach 20 m away: 8 m; 300 m away: 35 m; past 60 m of doubt not at all). A whole gravel beach with its boats was "sea" in the same scene;
 C  measured land shows above it in the same column of the photo that is nearer than the sea would have to be (nobody looks at the sea through a village). Only land over 40 m away, and over a fifth of the way: a bush's crown may well hang over a glimpse of the sea.
By A and C only thick pieces that touch measured land which looks like land: waves agree here and there on a wrong depth, and at Pirca del Rubio Mugre each such patch drew a stripe of "land" down through the sea.
--masks goes by B and C alone: a depth reaches some pixels over its outline, and the masks' outlines follow the photo (with A every rock got a rim of sea; and shore_known.py does that part with care). Rims go by colour. True water beyond a village, up to the horizon, stays. Run it after sky_land.py and before surround_heights.py (--open); after shore_wet.py (--masks), each time that ran. LOOK at the picture: green was called sea."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import distance_transform_edt, map_coordinates
from shore_lib import Shore
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--open", action="store_true"); ap.add_argument("--masks", action="store_true"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--pic"); ap.add_argument("--inland", type=float, default=14, help="metres the satellite's shoreline may be off"); ap.add_argument("--near", type=float, default=6, help="and the site's own, within 140 m"); ap.add_argument("--only", default="", help="photos, for a try"); a = ap.parse_args(); t0 = time.time()
E = Shore(a.scene); O = np.load(f"{E.D}/open.npz")["open"] if a.open else None; h2, w2 = (E.H // 2, E.W // 2) if O is None else O.shape[1:]; k3 = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2); file = lambda i: f"{E.D}/shore_mask/{E.names[i]}.png"
big = lambda m, least: (lambda n, lab, st, _: np.isin(lab, np.flatnonzero(st[:, 4] > least)[(1 if st[0, 4] > least else 0):]) & (lab > 0))(*cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8))
sat = np.load(f"{E.D}/shore.npz") if os.path.exists(f"{E.D}/shore.npz") else None
if sat is not None: MAPS = [(distance_transform_edt(sat[k] < .5) * float(sat[s]), float(sat[h]), float(sat[s])) for k, h, s in (("water", "half", "step"), ("near", "near_half", "near_step")) if k in sat.files]
only = set(map(int, a.only.split(","))) if a.only else None; ids = [i for i in range(len(E.names)) if (only is None or i in only) and ((a.open and (O[i] == 2).mean() > .0005) or (a.masks and os.path.exists(file(i))))]; Z = {i: np.load(f"{E.D}/stereo_full/{E.names[i]}.npz")["depth"].astype(np.float32) for i in E.have}
BANDS = 40 * 1.3 ** np.arange(14)


def inland(P):          # metres from the nearest water on the satellite's map (within 140 m on the site's own shoreline, the finer one), less what that map may be wrong by; 0 off the map
    out = np.zeros(P.shape[:-1])
    for k, (D, half, step) in enumerate(MAPS): at = map_coordinates(D, [(half - P[..., 1]) / step - .5, (P[..., 0] + half) / step - .5], order=1, mode="constant", cval=-1); m = (np.abs(P[..., 0]) < half - 60) & (np.abs(P[..., 1]) < half - 60) & (at >= 0); out[m] = (at - (a.inland if k == 0 else a.near))[m]
    return out


def cannot(i, AT, looks):          # where the line of sight can't end on the sea: by the coastline (B); by this photo's own depth (A); by land above that is nearer (C). And measured land that looks like land, too (looks: 0 land, 1 sky, 2 sea)
    C = E.C[i]; w = np.stack([E.X, E.Y, np.ones_like(E.X)], -1) @ E.R[i]; down = -(w[..., 2] - w[..., :2] @ E.lean); high = C[2] - E.sea - C[:2] @ E.lean; t = np.where(down > 1e-4, high / np.maximum(down, 1e-4), 1e9); no = np.zeros((E.H, E.W), bool); coast = no
    if sat is not None:
        doubt = t / max(high, 1) + t * t / max(high, 1) * .0012; m = doubt < 60; hit = C[:2] + np.minimum(t, 1e4)[..., None] * w[..., :2]; coast = m & (inland(hit) > doubt)          # (a metre of tide, and .07 degrees)
    if AT is None: return coast, no, no, no
    d, (A, T) = Z[i], AT; up = E.over(C + w * d[..., None]); known = (d > 0) & (d < 1200) & (A >= 2) & (A >= T); land = cv2.morphologyEx((known & (up > np.minimum(1 + .01 * d, .4 + .014 * d))).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0; firm = known & (up > .4) & (looks == 0); above = no.copy()
    for lo in BANDS:          # measured land of this distance, somewhere above. It has to look like land: waves, too, agree here and there on a wrong depth, and each such patch made a stripe of land all the way down
        m = land & firm & (d >= lo) & (d < 1.3 * lo)
        if m.sum() > 300: m = big(m, 300); a_ = no.copy(); a_[4:] = np.maximum.accumulate(m, 0)[:-4]; above |= a_ & (t * .85 > 1.3 * lo) & (t * .2 < lo)
    return coast, land, above, firm


def joined(water, coast, land, above, firm, r):          # thick pieces only (a depth reaches some pixels over its outline), and by A and C only what touches measured land that looks like it: no patches out in the waves
    q = cv2.morphologyEx(((coast | land | above) & water).astype(np.uint8), cv2.MORPH_OPEN, k3(r)); n, lb, st, _ = cv2.connectedComponentsWithStats(q, connectivity=8); rim = (q > 0) & (cv2.erode(q, np.ones((3, 3), np.uint8)) == 0); by = cv2.dilate(firm.astype(np.uint8), k3(4)) > 0
    edge, met, sure = (np.bincount(lb[m], minlength=n) for m in (rim, rim & by, (q > 0) & coast)); ok = (met >= np.maximum(8, .06 * edge)) | (sure > .5 * st[:, 4]); ok[0] = False; return ok[lb]


def rims(water, bad, im):          # im: as large as the masks. Beside what turned into land: is it nearer in colour to that, or to the water that stays?
    bad = big(cv2.morphologyEx((bad & water).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), 40)
    if not bad.any(): return bad
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32); near = cv2.dilate(bad.astype(np.uint8), k3(7)) > 0; sure = water & ~near
    def mean(m): g = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 30); return cv2.GaussianBlur(np.where(m[..., None], lab, 0).astype(np.float32), (0, 0), 30) / np.maximum(g, 1e-4)[..., None], g
    ml, gl = mean(bad); mw, gw = mean(sure); far = lambda m: np.sqrt((((lab - m) * np.array([.5, 1.5, 1.5], np.float32)) ** 2).sum(-1)); out = bad | (water & near & ((far(ml) < far(mw)) | (gw < 1e-3)))
    n, lb, st, _ = cv2.connectedComponentsWithStats((water & ~out).astype(np.uint8), connectivity=8); touch = np.zeros(n, bool); touch[np.unique(lb[cv2.dilate(out.astype(np.uint8), k3(3)) > 0])] = True; small = touch & (st[:, 4] < 260); small[0] = False; return out | small[lb]


def one(q):
    i, AT = q; im = E.photo(i); R = {}; full = lambda m: cv2.resize(m, (E.W, E.H), interpolation=cv2.INTER_NEAREST)
    if a.masks and os.path.exists(file(i)): v = cv2.imread(file(i), 0); m = v == 2; coast, land, above, firm = cannot(i, AT, v); R["masks"] = (m, rims(m, joined(m, coast, coast & False, above, firm, 3), im))
    if a.open and (O[i] == 2).any(): m = O[i] == 2; coast, land, above, firm = (x[::2, ::2][:h2, :w2] for x in cannot(i, AT, full(O[i]))); R["open"] = (m, rims(m, joined(m, coast, land, above, firm, 3), cv2.resize(im, (w2, h2), interpolation=cv2.INTER_AREA)))
    return i, R, cv2.resize(im, (w2, h2), interpolation=cv2.INTER_AREA)


got, n = [], {"open": [0, 0], "masks": [0, 0]}
for k in range(0, len(ids), 8):
    B = [(i, E.count(i, Z, E.have) if i in Z else None) for i in ids[k:k + 8]]
    with ThreadPoolExecutor(6) as ex:
        for i, R, im in ex.map(one, B):
            for key, (m, new) in R.items():
                n[key][0] += int(m.sum()); n[key][1] += int(new.sum())
                if not new.any(): continue
                if key == "open": O[i][new] = 0
                elif not a.dry: v = cv2.imread(file(i), 0); v[new] = 0; cv2.imwrite(file(i) + ".new.png", v); os.replace(file(i) + ".new.png", file(i))
                s = (w2, h2); got.append((new.mean(), i, key, cv2.resize(m.astype(np.uint8), s, interpolation=cv2.INTER_NEAREST) > 0, cv2.resize(new.astype(np.uint8), s, interpolation=cv2.INTER_NEAREST) > 0, im))
print(f"{a.scene}: {len(ids)} photos with sea;", "; ".join(f"{k}: {v[1] / max(v[0], 1):.1%} of it is land ({sum(g[2] == k for g in got)} photos)" for k, v in n.items() if v[0]), f"; {time.time() - t0:.0f} s"); got.sort(key=lambda q: -q[0])
if a.pic and got:
    T = []
    for _, i, key, m, new, im in got[:12]: b = im.copy(); s = m & ~new; b[s] = (b[s] * .5 + np.array([255, 120, 0]) * .5).astype(np.uint8); b[new] = (b[new] * .5 + np.array([0, 230, 0]) * .5).astype(np.uint8); y = np.flatnonzero(m.any(1)); y0 = int(np.clip((y[0] + y[-1]) // 2 - 130, 0, h2 - 260)); t = np.vstack([im[y0:y0 + 260], b[y0:y0 + 260]]); cv2.putText(t, f"{i} {key}: green was called sea", (8, 22), 0, .7, (0, 0, 255), 2); T.append(t)
    T += [np.zeros_like(T[0])] * (len(T) % 2); cv2.imwrite(a.pic, np.vstack([np.hstack(T[k:k + 2]) for k in range(0, len(T), 2)]), [1, 82])
if a.open and not a.dry: np.savez_compressed(f"{E.D}/open.new.npz", open=O); os.replace(f"{E.D}/open.new.npz", f"{E.D}/open.npz")

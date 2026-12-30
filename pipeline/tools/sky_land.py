"""sky_land.py <scene> [--dry] [--pic out.jpg]   land that surround_open.py called sky -> put right in env2/<scene>/open.npz (the first one is kept as open_before.npz)
Its rule is "blue, or bright and grey, and joined to the top of the frame". A pale sandy hill on the skyline is bright and grey: at Pozo de Agua Dulce nine of the twelve photos that show the hill behind the road had "sky" from its crest down to the road, all but the
bushes. So nobody measured the sand, no photo taught it and the painted ground was smeared there; the splats of the bushes were left as torn shards against the sky, with the green plain showing through: from a distance the hills looked broken (28 Dec 2026).
The depths know better: sky gives each photo another one, a hill the same to all. What two other photos measured at the same place, over the sea, is land; the rim between it and the sky goes by colour (nearer to the land beside it or to the sky beside it?); what is warmer than grey is land, too; and sky is
only what is still joined to the top of the frame. Needs stereo_full; run it before shore_mask.py (shore_rocks.py does)."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from shore_lib import Shore
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--pic"); ap.add_argument("--far", type=float, default=1200); a = ap.parse_args(); t0 = time.time()
E = Shore(a.scene); f = f"{E.D}/open.npz"; first = f"{E.D}/open_before.npz"; O = np.load(first if os.path.exists(first) else f)["open"].copy(); h, w = O.shape[1:]; ids = [i for i in E.have if (O[i] == 1).mean() > .002]; Z = E.depths(E.have)          # (with the near ones, near_a: the far depths don't know a rock 15 m away, and grey-blue rocks beside the wall of the second Ña María pirca stayed "sky", 29 Dec 2026)
k3 = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2); half = lambda m: m[::2, ::2][:h, :w]
big = lambda m, least: (lambda n, lab, st, _: np.isin(lab, np.flatnonzero(st[:, 4] > least)[(1 if st[0, 4] > least else 0):]) & (lab > 0))(*cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8))


def one(q):
    i, (A, T) = q; d, A, T = half(Z[i]), half(A), half(T); s = O[i] == 1; P = np.stack([half(E.X) * d, half(E.Y) * d, d], -1).astype(np.float64) @ E.R[i] + E.C[i]; up = E.over(P); sure = s & (d > 0) & (d < a.far) & (A >= 2) & (A >= T) & (up > 1 + .01 * d); sure = big(cv2.morphologyEx(sure.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), 40)
    im = cv2.resize(E.photo(i), (w, h), interpolation=cv2.INTER_AREA); lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32); near = cv2.dilate(sure.astype(np.uint8), k3(14)) > 0; land = cv2.erode(sure.astype(np.uint8), k3(2)) > 0; air = s & ~near          # (the depths reach a few pixels over an outline)
    def mean(m, sg=30): g = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sg); return cv2.GaussianBlur(np.where(m[..., None], lab, 0).astype(np.float32), (0, 0), sg) / np.maximum(g, 1e-4)[..., None], g
    ml, gl = mean(land); ma, ga = mean(air, 45); far = lambda m: np.sqrt((((lab - m) * np.array([.25, 1.5, 1.5], np.float32)) ** 2).sum(-1)); like = (far(ml) < far(ma)) | (ga < 1e-3); like &= gl > 1e-4          # (brightness counts little beside hue: next to the quarry's dark wall sunlit sand was "not like the land")
    def held(m):          # nothing with sky under it: a smear in the clouds that a few photos in a row all put at one distance isn't land. A patch counts as a whole: under how much of its lower edge is there sky?
        n, lb, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8); s_ = s & ~m; under = np.zeros((h, w), bool); under[:-9] = cv2.blur(s_.astype(np.float32), (3, 7))[9:] > .6; edge = m.copy(); edge[:-1] &= ~m[1:]; e = np.bincount(lb[edge], minlength=n); o = np.bincount(lb[edge & under], minlength=n); low = np.zeros(n, bool); low[1:] = o[1:] < .5 * np.maximum(e[1:], 1); return low[lb] & m
    land = held(land); ml, gl = mean(land | ((O[i] == 0) & (cv2.dilate(s.astype(np.uint8), k3(12)) > 0))); like = (far(ml) < far(ma)) | (ga < 1e-3); like &= gl > 1e-4
    new = land & (like | (far(ma) > 14)) | (s & near & like); new = held(new); new = cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_CLOSE, k3(4)).astype(bool) & s & (land | like | (cv2.blur(new.astype(np.float32), (9, 9)) > .7)); new = big(held(new), 40)
    whole = lambda m, g, k: np.where((g > 1e-3)[..., None], m, np.median(lab[k], 0) if k.any() else m); more = s & ~new & air.any() & (far(whole(ml, gl, new)) < .7 * far(whole(ma, ga, air))) & (cv2.dilate(new.astype(np.uint8), k3(45)) > 0); more = cv2.morphologyEx((more | new | (O[i] == 0)).astype(np.uint8), cv2.MORPH_OPEN, k3(2)).astype(bool) & s & ~new; n, lb = cv2.connectedComponents((more | new).astype(np.uint8), connectivity=8); hit = np.zeros(n, bool); hit[np.unique(lb[new])] = True; hit[0] = False; new = held(new | (more & hit[lb]))          # (what no other photo measured, joined to what they did: by colour alone, more strictly)
    thin = s & ~new & (far(whole(ml, gl, new)) < .5 * far(whole(ma, ga, air))) & (cv2.dilate((new | (O[i] == 0)).astype(np.uint8), k3(12)) > 0) & (cv2.blur((new | (O[i] == 0)).astype(np.float32), (25, 25)) > .3); new |= thin          # (slivers between the bushes of a crest)
    br = cv2.blur(im[..., 0].astype(np.float32) - im[..., 2], (7, 7)); new |= big(s & ~new & (br < -4) & (cv2.blur(im.mean(-1).astype(np.float32), (7, 7)) < 238), 150)          # (warm sand near the drone, where nothing far was measured: a photo of a pirca without any sky had "sky" on the track behind it. In 90 photos of four scenes no sky and no cloud was warmer than grey)
    rest = (s & ~new).astype(np.uint8); n, lb = cv2.connectedComponents(rest, connectivity=4); top = np.unique(lb[:3][rest[:3] > 0]); sky = np.isin(lb, top[top > 0]) & (rest > 0); return i, s & ~sky, im


out = O.copy(); got = []
for k in range(0, len(ids), 8):
    B = [(i, E.count(i, Z, E.have)) for i in ids[k:k + 8]]
    with ThreadPoolExecutor(6) as ex:
        for i, m, im in ex.map(one, B):
            if m is not None and m.sum() > 60: out[i][m] = 0; got.append((int(m.sum()), i, m, im))
got.sort(key=lambda q: -q[0]); print(f"{a.scene}: {len(ids)} photos show sky; in {len(got)} of them land was called sky, {sum(g[0] for g in got) / 1e3:.0f}k of {(O == 1).sum() / 1e3:.0f}k pixels ({sum(g[0] for g in got) / max((O == 1).sum(), 1):.1%}); worst:", ", ".join(f"{i} ({n / 1e3:.0f}k)" for n, i, _, _ in got[:8]), f"; {time.time() - t0:.0f} s")
if a.pic and got:
    T = []
    for n, i, m, im in got[:12]: b = im.copy(); s = out[i] == 1; b[s] = (b[s] * .4 + np.array([255, 0, 255]) * .6).astype(np.uint8); b[m] = (b[m] * .55 + np.array([0, 220, 0]) * .45).astype(np.uint8); y = np.flatnonzero(m.any(1)); y0 = int(np.clip((y[0] + y[-1]) // 2 - 180, 0, h - 360)); t = np.hstack([im, b])[y0:y0 + 360]; cv2.putText(t, f"{i}: green was called sky", (8, 22), 0, .7, (0, 0, 255), 2); T.append(t)
    T += [np.zeros_like(T[0])] * (len(T) % 2); cv2.imwrite(a.pic, np.vstack([np.hstack(T[k:k + 2]) for k in range(0, len(T), 2)]), [1, 82])
if not a.dry:
    if not os.path.exists(first): os.replace(f, first)
    np.savez_compressed(f, open=out)

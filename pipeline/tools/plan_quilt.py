"""plan_quilt.py <scene>   the ground of a site from straight above, sewn from patches of a real photo of it taken straight down (scenes.json: plan.photo). For surround_plan.py lay.
plan/sketch.png says which kind of ground goes where (colours and plants of the eye-level picture); patches of about 4 m of the photo are laid side by side so that each goes on from its neighbours (image quilting:
Efros and Freeman 2001) and looks like its place in the sketch. What must not be repeated (the pirca, people, bones, heaps) is left out of the patches: plan.not, boxes in the photo (shares of its width and height).
Patches are turned a little and mirrored across the sun's direction, so that shadows still fall one way. In the middle the photo itself, where it was taken. Where each patch lands is invented; what it shows is not."""
import json, os, sys, time
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
W0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); os.chdir(W0); scene = sys.argv[1]; O = f"env2/{scene}/plan"; how = json.load(open("scenes.json"))[scene]["plan"]; f32 = np.float32; t0 = time.time(); rng = np.random.default_rng(3)
HALF = float(how.get("half", 80)); N = 4096; PX = 2 * HALF / N; c = np.load(f"env2/{scene}/cameras.npz", allow_pickle=True); i = [str(n) for n in c["names"]].index(how["photo"]); R, C = c["R"][i].astype(float), c["C"][i].astype(float); fx, fy, cx, cy, k1, k2, p1, p2 = c["orig"][i]; im = cv2.imread(os.path.join(str(c["photos"]), how["photo"])); h0, w0 = im.shape[:2]; ground = float(how.get("ground_z", 0))
ok0 = np.ones((h0, w0), np.uint8) * 255
for x0, y0, x1, y1 in how.get("not", []): ok0[int(y0 * h0):int(y1 * h0), int(x0 * w0):int(x1 * w0)] = 0
who = np.zeros((h0, w0), np.uint8)
for x0, y0, x1, y1 in how.get("people", []): who[int(y0 * h0):int(y1 * h0), int(x0 * w0):int(x1 * w0)] = 255
ok0[who > 0] = 0; im = cv2.GaussianBlur(im, (0, 0), .45 * PX * fx / (C[2] - ground))
def seen(E, NO):          # the photo on the flat ground at those places
    d = np.stack([E - C[0], NO - C[1], np.full_like(E, ground - C[2])], -1) @ R.T; x, y = d[..., 0] / d[..., 2], d[..., 1] / d[..., 2]; r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2; u, v = f32(fx * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + cx - .5), f32(fy * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + cy - .5)
    return f32(cv2.remap(im, u, v, cv2.INTER_LINEAR)), cv2.remap(ok0, u, v, cv2.INTER_NEAREST, borderValue=0) > 0, (u > 8) & (v > 8) & (u < w0 - 8) & (v < h0 - 8) & (cv2.remap(who, u, v, cv2.INTER_NEAREST) == 0)
yy, xx = np.mgrid[0:N, 0:N].astype(f32); E = (xx + .5) * PX - HALF; NO = HALF - (yy + .5) * PX; RR = np.hypot(E, NO); sk = f32(cv2.imread(f"{O}/sketch.png")); true, _, there = seen(E, NO); there &= RR < 17
# the photo's colours pulled to the model's (the splats lie beside it)
m = (cv2.imread(f"{O}/known.png", 0) > 128) & there; gain = np.array([np.median(sk[m][:, j]) / np.median(true[m][:, j]) for j in range(3)], f32); print("colours: photo to model", gain.round(2)); true = (true * gain).clip(0, 255)
feat = lambda b: np.stack([b[..., 2] - b[..., 1], b @ np.array([.11, .59, .3], f32), b[..., 1] - .5 * (b[..., 0] + b[..., 2])], -1); low = lambda a_, sg: cv2.GaussianBlur(a_, (0, 0), sg / PX)
Z = 8; sun = np.radians(float(how.get("sun", 0))); V = []
for turn in (-24, 0, 24):
    for mir in (False, True):          # (g: a place in the turned picture -> metres in the photo's own ground)
        s = 900; q = (np.arange(s) + .5 - s / 2) * PX; X, Y = np.meshgrid(q, -q); a_ = np.radians(turn); x, y = X * np.cos(a_) - Y * np.sin(a_), X * np.sin(a_) + Y * np.cos(a_)
        if mir: ax = np.array([np.sin(sun), np.cos(sun)]); k = x * ax[0] + y * ax[1]; x, y = 2 * k * ax[0] - x, 2 * k * ax[1] - y
        b, ok, _ = seen(f32(x + C[0]), f32(y + C[1])); b = (b * gain).clip(0, 255); fl = np.where(ok[..., None], feat(b), 0); w = low(f32(ok), .35)[..., None]; fine = low(fl, .35) / np.maximum(w, .02); V.append(dict(b=b, bad=f32(~ok), fine=cv2.resize(fine, None, fx=1 / Z, fy=1 / Z, interpolation=cv2.INTER_AREA), use=np.zeros((s, s), f32)))
A = np.concatenate([v["fine"][cv2.resize(v["bad"], None, fx=1 / Z, fy=1 / Z, interpolation=cv2.INTER_AREA) < .05] for v in V[2:3]]); T = low(feat(sk), .35); ring = (RR > 12) & (RR < 60); mt, st = T[ring].mean(0), T[ring].std(0); ma, sa = A.mean(0), A.std(0); print("feature means: sketch", mt.round(1), st.round(1), "photo", ma.round(1), sa.round(1))
how_ = float(how.get("spread", 0)); G = T.copy()          # (the sketch's colours as they are: straw-coloured open ground stays open; "spread" pulls their range towards the photo's)
for j in (1, 2): G[..., j] = np.where(RR < 19, T[..., j], T[..., j] * (1 - how_) + ((T[..., j] - mt[j]) / st[j] * sa[j] + ma[j]) * how_)
G[..., 0] = G[..., 0] * float(how.get("red", 1.0)); wt = np.sqrt(np.array([1.6, .5, .9], f32)); G = cv2.resize(G, None, fx=1 / Z, fy=1 / Z, interpolation=cv2.INTER_AREA) * wt
P = int(how.get("patch", 2.8) / PX) // Z * Z; L = int(.7 / PX); step = (P - L) // Z * Z; L = P - step; out = np.zeros((N + 2 * P, N + 2 * P, 3), f32); full = np.zeros(out.shape[:2], bool); G = cv2.copyMakeBorder(G, P // Z, P // Z, P // Z, P // Z, cv2.BORDER_REFLECT); n_ = int(np.ceil((N + P) / step)); print(f"patches of {P * PX:.1f} m, {n_ * n_} of them; ready in {time.time() - t0:.0f} s", flush=True)
for v in V: v["free"] = cv2.boxFilter(v["bad"], -1, (P, P), normalize=False, anchor=(0, 0))[:v["b"].shape[0] - P + 1, :v["b"].shape[1] - P + 1] < 1; v["fw"] = v["fine"] * wt; v["half"] = cv2.resize(v["b"], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)          # (the search at half size: four times and more quicker)
used = []; lamb = float(how.get("follow", .65)); lum = lambda a_: a_
def cut(e):          # the path down a strip along which old and new differ least -> for each row its column
    D = e.copy(); h, w = D.shape
    for r in range(1, h): p = D[r - 1]; D[r] += np.minimum(p, np.minimum(np.concatenate([[1e9], p[:-1]]), np.concatenate([p[1:], [1e9]])))
    path = np.zeros(h, int); path[-1] = D[-1].argmin()
    for r in range(h - 2, -1, -1): j = path[r + 1]; lo = max(j - 1, 0); path[r] = lo + D[r, lo:j + 2].argmin()
    return path
with ThreadPoolExecutor(6) as ex:
    for r in range(n_):
        if r % 10 == 0: print(f"  row {r} of {n_}, {time.time() - t0:.0f} s", flush=True)
        for q in range(n_):
            y, x = r * step, q * step; old = out[y:y + P, x:x + P]; have = f32(full[y:y + P, x:x + P]); g = G[y // Z:y // Z + P // Z, x // Z:x // Z + P // Z]; ov = have.sum(); old2 = cv2.resize(old, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); have2 = np.repeat(cv2.resize(have, None, fx=.5, fy=.5, interpolation=cv2.INTER_NEAREST)[..., None], 3, 2)
            def look(k):
                v = V[k]; free = v["free"]; co = cv2.matchTemplate(v["fw"], g, cv2.TM_SQDIFF) / (P // Z) ** 2; co = cv2.resize(co, (free.shape[1], free.shape[0]), interpolation=cv2.INTER_LINEAR); s_ = lamb * co * 3
                if ov: q_ = cv2.matchTemplate(v["half"], old2, cv2.TM_SQDIFF, mask=have2) * 4 / ov; s_ = s_ + (1 - lamb) * cv2.resize(q_, (free.shape[1], free.shape[0]), interpolation=cv2.INTER_LINEAR)
                s_ = s_ + v["use"][:free.shape[0], :free.shape[1]] * float(how.get("again", 250))
                for (y_, x_, k_, a1, b1) in used[-5 * n_:]:
                    if k_ // 2 == k // 2 and k_ % 2 == k % 2 and abs(y_ - y) < 9 / PX and abs(x_ - x) < 9 / PX: s_[max(a1 - 30, 0):a1 + 30, max(b1 - 30, 0):b1 + 30] += 2500
                s_ = np.where(free, s_, 1e12); j = int(s_.argmin()); return s_.flat[j], k, j // s_.shape[1], j % s_.shape[1]
            _, k, a1, b1 = min(ex.map(look, range(len(V)))); new = V[k]["b"][a1:a1 + P, b1:b1 + P]; e = ((new - old) ** 2).sum(-1); mk = np.ones((P, P), f32)
            if x: p_ = cut(e[:, :L]); mk *= np.arange(P)[None] >= p_[:, None]
            if y: p_ = cut(e[:L].T); mk *= np.arange(P)[:, None] >= p_[None]
            mk = cv2.GaussianBlur(mk, (0, 0), 1.1) if ov else mk; mk = np.where(have > 0, mk, 1)[..., None]; out[y:y + P, x:x + P] = old * (1 - mk) + new * mk; full[y:y + P, x:x + P] = True; used.append((y, x, k, a1, b1)); V[k]["use"][max(a1 - 25, 0):a1 + 25, max(b1 - 25, 0):b1 + 25] += .25
pl = out[P // 2:P // 2 + N, P // 2:P // 2 + N] if False else out[P:P + N, P:P + N]; print(f"sewn in {time.time() - t0:.0f} s")
b_ = (low(sk, 5) - low(pl, 5)) * float(how.get("tint", .6)); pl = pl + b_; e_ = cv2.GaussianBlur(cv2.erode(f32(there), np.ones((21, 21))), (0, 0), .35 / PX)[..., None]; pl = pl * (1 - e_) + true * e_; cv2.imwrite(f"{O}/plan.png", pl.clip(0, 255)); k = int(62 / PX); m = N // 2; cv2.imwrite("checks/fix4/08_plan_sewn.jpg", cv2.resize(pl[m - k:m + k, m - k:m + k].clip(0, 255), (1900, 1900), interpolation=cv2.INTER_AREA), [1, 90])

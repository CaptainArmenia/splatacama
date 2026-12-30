"""near_stamp.py <scene> <points.npz> <trained.splat> <out.splat> [--also <lighter.splat> <its out.splat>] [--pic out.jpg]   finished splats stamped onto the ground and rock behind people who stood on one spot
Where people hid it from nearly every photo (near_behind.py), no photo teaches the splats any detail: they stay as large as they were given, and a smooth patch a metre and a half wide lay in sharp rock (Pircas de Amaro). So after the training the
finished splats right beside it are copied onto it, a piece of a hand or two at a time (quilt() in shore_tops.py): moved, not turned, onto the patch's own surface, in the light round it. Rock on rock, as seen from where the photos were taken; ground on
ground, as seen from above (from the side, gaps stayed between the pieces); no plants. The patch is what people hid in --hid of the photos or more, and what is as smooth and hangs together with it. The old discs stay a little beneath, so that nothing
is open between the copies, in the copies' colours (they had a tint of the people's clothes). The lighter version gets the same pieces from the same places. Made up, like the patch itself. The trained files stay as they are."""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numba as nb, numpy as np, visitor
from scipy import ndimage as ni
from shore_tops import quilt
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "points", "trained", "out")]; ap.add_argument("--also", nargs=2, action="append", default=[]); ap.add_argument("--pic"); ap.add_argument("--px", type=float, default=.012, help="metres")
ap.add_argument("--hid", type=float, default=.6, help="hidden by people in that share of the photos that look there, or more"); ap.add_argument("--soft", type=float, default=.5, help="with that much less detail than what is beside it, or even less, the picture is smooth there"); ap.add_argument("--under", type=float, default=.08, help="metres: how far beneath the old discs stay"); a = ap.parse_args()
D = f"{os.path.dirname(os.path.abspath(__file__))}/../env2/{a.scene}"; c = np.load(f"{D}/cameras.npz", allow_pickle=True); Rs, C = c["R"].astype(float), c["C"].astype(float); F, W, H = float(c["F"]), int(c["W"]), int(c["H"]); names = [str(n) for n in c["names"]]; f = f"{D}/near_people.json"; L = json.load(open(f)) if os.path.exists(f) else {}
z = np.load(a.points); stood = z["stood"].reshape(-1, 3) if "stood" in z.files else np.zeros((0, 3)); P, S, Nr = (z[k].astype(float) for k in "psn"); made = (z["v"] == 0) & ~z["firm"] if {"v", "firm"} <= set(z.files) else np.zeros(len(P), bool); G, n0 = [], []
for src in [a.trained] + [x for x, _ in a.also]: X = visitor.load(a.scene, src); g = {k: X[k] for k in ("b", "enu", "cov6", "opacity", "rgb")}; g["big"] = X["sig"].max(1); g["gone"] = np.zeros(len(g["b"]), bool); G.append(g); n0.append(len(g["b"]))
k_ = .8 / X["cfg"]["diameter"]; h = math.radians(X["cfg"]["heading"]); Rv = np.array([[math.cos(h), 0, math.sin(h)], [0, 1, 0], [-math.sin(h), 0, math.cos(h)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]); place = lambda p: (p * k_ @ Rv.T).astype(np.float32).view(np.uint8).reshape(-1, 12)          # (visitor.load's own frame, the other way)
groups = []; left = np.ones(len(stood), bool)
while left.any(): j = np.flatnonzero(left)[0]; m = left & (np.hypot(*(stood[:, :2] - stood[j, :2]).T) < 2); groups.append(np.flatnonzero(m)); left &= ~m
WI, HI, far = 640, 480, 7.; FI = far / a.px; blur = lambda v, s: cv2.GaussianBlur(v.astype(np.float32), (0, 0), s / a.px); tidy = lambda m, k: ni.binary_closing(np.pad(m, k + 3), iterations=k)[k + 3:-k - 3, k + 3:-k - 3]; fin = np.zeros(len(P), bool); pics = []; put = [0] * len(G)


@nb.njit(cache=True)
def front(q, s, F, W, H):          # the nearest point at each pixel
    d = np.full((H, W), 1e9, np.float32); o = np.full((H, W), -1, np.int64)
    for i in range(len(q)):
        if q[i, 2] < .4: continue
        u = q[i, 0] / q[i, 2] * F + W / 2; v = q[i, 1] / q[i, 2] * F + H / 2; r = min(max(.75 * s[i] / q[i, 2] * F, .6), 60)
        for y in range(max(int(v - r), 0), min(int(v + r) + 1, H)):
            for x in range(max(int(u - r), 0), min(int(u + r) + 1, W)):
                if q[i, 2] < d[y, x]: d[y, x] = q[i, 2]; o[y, x] = i
    return d, o


def hidden(q, nr):          # in what share of the photos that look at each point someone stands before it
    n, h_ = np.zeros(len(q)), np.zeros(len(q))
    for i, name in enumerate(names):
        x = (q - C[i]) @ Rs[i].T; w = np.maximum(x[:, 2], 1e-3); u, v = x[:, 0] / w * F + W / 2, x[:, 1] / w * F + H / 2; ray = C[i] - q; d = np.linalg.norm(ray, axis=1); m = (x[:, 2] > .5) & (d < 45) & (u > 0) & (v > 0) & (u < W) & (v < H) & ((ray * nr).sum(1) > .15 * d); n += m; o = np.zeros(len(q), bool)
        for B in L.get(name, []):
            if B[0] == "person": x0, y0, x1, y1 = B[2:6]; g_ = .06 * (y1 - y0); o |= (u > x0 - g_) & (u < x1 + g_) & (v > y0 - g_) & (v < y1 + g_)
        h_ += m & o
    return np.where(n >= 3, h_ / np.maximum(n, 1), 0)


def seen(g, eye, M, mid, base):          # the splats of one version in the view: which, where, and how far behind the surface
    i = np.flatnonzero((np.linalg.norm(g["enu"] - mid, axis=1) < 6.5) & ~g["gone"]); q = (g["enu"][i] - eye) @ M.T; u, v = q[:, 0] / q[:, 2] * FI + WI / 2, q[:, 1] / q[:, 2] * FI + HI / 2; ok = (q[:, 2] > 2) & (u >= 0) & (v >= 0) & (u < WI) & (v < HI); i, q, u, v = i[ok], q[ok], u[ok], v[ok]; return i, u, v, q[:, 2] - base[v.astype(int), u.astype(int)]


for g in groups:
    mid = np.median(stood[g], 0); e = C - mid; d = np.linalg.norm(e, axis=1); x = np.einsum("nij,nj->ni", Rs, mid - C); w = np.maximum(x[:, 2], 1e-3); see = (x[:, 2] > 2) & (d < 60) & (np.abs(x[:, 0] / w) * F < W / 2) & (np.abs(x[:, 1] / w) * F < H / 2)
    if not see.any(): continue
    m_ = (e[see] / d[see, None]).mean(0); az = math.atan2(m_[0], m_[1]); low = min(max(math.asin(min(max(m_[2] / np.linalg.norm(m_), -1), 1)) * .5, math.radians(8)), math.radians(35)); near = np.flatnonzero(np.linalg.norm(P - mid, axis=1) < 6.5); todo = (hidden(P[near], Nr[near]) >= a.hid) | made[near] & (np.min(np.hypot(P[near, None, 0] - stood[g][None, :, 0], P[near, None, 1] - stood[g][None, :, 1]), 1) < 1.2); todo &= ~fin[near]
    print(f"{len(g)} times someone near {mid[0]:.1f} E, {mid[1]:.1f} N: {todo.sum():,} points behind them in {a.hid:.0%} of the photos or more")
    for turn, ground in ((0, False), (0, True), (50, False), (-50, False)):          # the wall from the photos' side, the ground from above
        t = az + math.radians(turn); what = "the ground from above" if ground else f"the wall seen from {math.degrees(t) % 360:.0f} degrees"; el = math.radians(62) if ground else low; at_ = mid + [0, 0, .7]; eye = at_ + far * np.array([math.sin(t) * math.cos(el), math.cos(t) * math.cos(el), math.sin(el)]); w = (at_ - eye) / far; r = np.cross(w, [0, 0, 1.]); r /= np.linalg.norm(r); M = np.stack([r, np.cross(w, r), w])
        dep, who = front((P[near] - eye) @ M.T, S[near], FI, WI, HI); i_ = tuple(ni.distance_transform_edt(dep > 1e8, return_distances=False, return_indices=True)); has = tidy(dep < far + 3.5, 4); dep, mine = dep[i_], who[i_]
        if not has.any() or (mine < 0).any(): continue
        man = np.zeros((HI, WI), np.uint8); wide_ = .75 / a.px
        for f in stood[g]: q = (np.array([f + [0, 0, v] for v in (-.35, 1.9)]) - eye) @ M.T; u, v = q[:, 0] / q[:, 2] * FI + WI / 2, q[:, 1] / q[:, 2] * FI + HI / 2; cv2.rectangle(man, (int(u.min() - wide_), int(v.min())), (int(u.max() + wide_), int(v.max())), 1, -1)
        man = man > 0; base = blur(np.where(has, dep, 0), .06) / np.maximum(blur(has, .06), 1e-3); im, T_, *_ = visitor.draw(G[0]["enu"], G[0]["cov6"], G[0]["opacity"], G[0]["rgb"], ~G[0]["gone"] & (np.linalg.norm(G[0]["enu"] - mid, axis=1) < 6.5), M, -M @ eye, FI, WI / 2, HI / 2, WI, HI, .3, .01); im = np.asarray(im, np.float32); solid = np.asarray(T_) < .1
        g3 = np.stack([(np.arange(WI) + .5 - WI / 2)[None] / FI * base, (np.arange(HI) + .5 - HI / 2)[:, None] / FI * base, base], -1) @ M; nn = np.cross(np.gradient(g3, axis=1), np.gradient(g3, axis=0)); flat = blur(np.abs(nn[..., 2]) / (np.linalg.norm(nn, axis=-1) + 1e-9), .25) > .6; part = has & (flat if ground else ~flat)          # (a ledge in the wall is wall)
        ring = has & solid & ~man & ni.binary_dilation(man, iterations=int(1. / a.px)) & part; ring = ring if ring.sum() > 300 else has & solid & ~man; gr = im @ np.float32([.3, .59, .11]); fine = np.sqrt(blur((gr - cv2.GaussianBlur(gr, (0, 0), 1.3)) ** 2, .05)) / (blur(gr, .05) + 12); soft = ni.binary_opening(tidy(part & (fine < a.soft * np.median(fine[ring])), 3), iterations=3)
        U = ni.binary_opening(tidy(todo[mine] & has, 4) & part, iterations=2); lab, n = ni.label((soft | U) & part & man); U = np.isin(lab, np.setdiff1d(np.unique(lab[U]), 0)); U = ni.binary_dilation(tidy(U, 4), iterations=2) & part; lab, n = ni.label(U); area = ni.sum(U, lab, np.arange(n + 1)) * a.px ** 2; area[0] = 0; U = (area > (.02 if turn == 0 else .05))[lab]
        if not U.any(): print(f"    {what}: nothing left to do"); continue
        green = im[..., 1] - im[..., [0, 2]].mean(-1); leaf = blur(green - np.median(green[ring]) > 9, .02) > .25; rel = dep - blur(np.where(has, dep, 0), .15) / np.maximum(blur(has, .15), 1e-3); good = part & solid & ~ni.binary_dilation(U, iterations=3) & ~(todo | fin[near])[mine] & ~soft & ~ni.binary_dilation(leaf, iterations=2) & (np.abs(rel) < .2)
        tr = {"at": np.full((HI, WI, 2), -1, np.int32), "add": np.zeros((HI, WI, 4), np.float32)}; T, ok, used = quilt(np.concatenate([im, (rel.clip(-.3, .3) * 200)[..., None]], -1).astype(np.float32), has & solid & ~U, U, good, trace=tr); ok &= U
        if not ok.any(): print(f"    {what}: nothing beside it to take"); continue
        full = im.copy(); full[ok] = T[ok][:, :3]; low_ = cv2.GaussianBlur(full, (0, 0), 2); ty, tx = np.nonzero(ok); o = tr["at"][ty, tx] - np.stack([ty, tx], 1); kinds, inv = np.unique(o, axis=0, return_inverse=True); which = np.full((HI, WI), -1); which[ty, tx] = inv.ravel(); note = []
        for s_, s in enumerate(G):          # the same pieces for each version
            live, u, v, off = seen(s, eye, M, mid, base); iu, iv = u.astype(int), v.astype(int); take = np.flatnonzero((np.abs(off) < .12) & (s["big"][live] < .2) & (s["opacity"][live] > .04)); new = {k: [] for k in s}; got = 0
            for k, (oy, ox) in enumerate(kinds):
                y, x = iv[take] - oy, iu[take] - ox; m = (y >= 0) & (x >= 0) & (y < HI) & (x < WI); m[m] = which[y[m], x[m]] == k; i, y, x = take[m], y[m], x[m]
                if not len(i): continue
                d_ = base[y, x] + off[i]; p = np.stack([(u[i] - ox - WI / 2) / FI * d_, (v[i] - oy - HI / 2) / FI * d_, d_], 1) @ M + eye; row = s["b"][live[i]].copy(); row[:, :12] = place(p); row[:, 24:27] = (row[:, 24:27] + tr["add"][y, x, :3]).clip(0, 255).round().astype(np.uint8); got += len(i)
                for k2, v2 in dict(b=row, enu=p, cov6=s["cov6"][live[i]], opacity=s["opacity"][live[i]], rgb=row[:, 24:27].astype(np.float64), big=s["big"][live[i]], gone=np.zeros(len(i), bool)).items(): new[k2].append(v2)
            out = ok[iv, iu] & (off > -.3) & (off < .12); b_ = out & (off > -.1); back = live[b_]; und = {k: s[k][back].copy() for k in s}; ray = und["enu"] - eye; und["enu"] = und["enu"] + a.under * ray / np.linalg.norm(ray, axis=1, keepdims=True); tone = low_[iv[b_], iu[b_]].clip(0, 255); und["b"][:, :12] = place(und["enu"]); und["b"][:, 24:27] = tone.round().astype(np.uint8); und["rgb"] = tone.astype(np.float64)
            s["gone"][live[out]] = True; G[s_] = {k: np.concatenate([s[k]] + new[k] + [und[k]]) for k in s}; put[s_] += got + len(back); note.append(f"{out.sum():,} splats out, {got:,} in, {len(back):,} pushed under them")
        print(f"    {what}: a patch of {U.sum() * a.px ** 2:.2f} m2, stamped with {used} pieces from beside it: " + "; the lighter one: ".join(note)); j = np.unique(mine[ok]); fin[near[j]] = True; todo[j] = False
        if a.pic: mark = im.copy(); mark[U & ~ni.binary_erosion(U, iterations=2)] = (255, 60, 60); pics.append(np.hstack([im, mark, full])[..., ::-1].clip(0, 255).astype(np.uint8))
for s, n, p, to in zip(G, n0, put, [a.out] + [y for _, y in a.also]): res = s["b"][~s["gone"]]; res.tofile(to); print(f"{n:,} splats, {s['gone'][:n].sum():,} out, {p:,} put in -> {len(res):,}: {to}")
if a.pic and pics: cv2.imwrite(a.pic, np.vstack(pics), [1, 90])

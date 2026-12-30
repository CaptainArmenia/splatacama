"""thin_things.py <scene> <live.splat> <new.splat> <near/<site>/t> <out.npz> [--at e,n,r] [--like r,g,b] [--pole "e,n,u>e,n,u,r"] [--pic out.jpg] [--add <in.splat>,<out.splat>[,<at most>] ...]
Rods, wires, ropes, poles that the new near ground lost. The depth maps can't see what is a centimetre or two thick, so near_ground.py has no points on it, and the training paints it flat on whatever lies behind: from the photos' own places
that looks nearly right, so near_better.py is blind to it, too. At the second Pirca Las Locitas a bundle of rusty iron rods that leans on the pirca's wall lay flat on wall and floor (28 Dec 2026).
The live model often has such things, each rod as a few long needles, among thousands of stray ones. Taken are the needles that stand clear of every surface of the new model (--clear metres), whose colour the photos nearer than --deep show at
five places along their length (at least three photos a place that aren't blocked by the new model; right in --share of them, and nowhere below half of that), whose colour differs from what lies round them (--apart grey levels; straw over sand
is a stray one or doesn't matter), and that alone or in line with others are --long metres long; and what else lies on the same line. What is broader than a rod is near_better.py's business.
Without --at it looks everywhere within --radius: good for finding out WHERE something was lost (the longest and those of many needles), too loose for taking. For taking: --at the place, --like the colour (its hue, and within 45 grey levels
of its brightness), and softer limits (--share .38 --long .28 --apart 10 --clear .05). The old splats get the new model's exposure.
--pole: no search, all of the live model's splats within r metres of that line, from its top to its foot, with --like only those of about that colour (a tent's poles that came out thin and full of gaps: Pirca 1 of Caleta Ardiles). near/far/whosplat.py tells the places.
(A search for such broken poles of its own accord was tried on the same two and missed both: four rules, 28 Dec 2026. Look at every built thing at full size instead: tools/round_view.py.)
--add puts them into other files (computer's, phone's); with a number, as many of that file's least visible splats go out as it takes to stay under it. LOOK at the picture. About a minute, 5 GB, no graphics chip."""
import argparse, os, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import cv2, numba, numpy as np, visitor
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "live", "new", "tiles", "out")]; ap.add_argument("--radius", type=float, default=22); ap.add_argument("--deep", type=float, default=22); ap.add_argument("--clear", type=float, default=.07); ap.add_argument("--share", type=float, default=.55); ap.add_argument("--long", type=float); ap.add_argument("--apart", type=float, default=22)
ap.add_argument("--at"); ap.add_argument("--like"); ap.add_argument("--pole", action="append", default=[]); ap.add_argument("--wide", type=int, default=1200); ap.add_argument("--threads", type=int, default=6); ap.add_argument("--pic"); ap.add_argument("--add", action="append", default=[]); ap.add_argument("--again", action="store_true", help="only --add and --pic, from an <out.npz> that is there"); a = ap.parse_args(); a.long = a.long or .5; t0 = time.time(); numba.set_num_threads(a.threads)
src = open(f"{HERE}/near_keep.py").read(); i = src.index("\n@numba.njit(cache=True)\ndef picture("); j = src.index("\n@numba.njit", i + 30); k = src.index("\n@numba.njit(parallel=True, cache=True)\ndef pictures("); m = src.index("\ndef ", k + 80); d_ = tempfile.mkdtemp(); open(f"{d_}/thin_things_draw.py", "w").write("import numba, numpy as np\n" + src[i:j] + src[k:m]); sys.path.insert(0, d_); from thin_things_draw import pictures
raw = lambda f: np.fromfile(f, np.uint8).reshape(-1, 32)

def moved(g, take, near, colour):          # the old splats with the new model's exposure
    d, i_ = near.query(g["enu"], distance_upper_bound=.03, workers=6); b = np.isfinite(d); tone = np.median(colour[i_[b]] - g["rgb"][b].astype(np.float32), 0) if b.sum() > 500 else np.zeros(3); new = raw(a.live)[take]; new[:, 24:27] = (new[:, 24:27] + tone).clip(0, 255).round().astype(np.uint8); print("the old splats' colours moved by " + ", ".join(f"{v:+.0f}" for v in tone)); return new


if a.pole and not a.again:
    g, h = visitor.load(a.scene, a.live), visitor.load(a.scene, a.new); take = np.zeros(len(g["enu"]), bool); mids = []; sizes = []
    alike = True
    if a.like: want = np.array([float(v) for v in a.like.split(",")]); x = g["rgb"].astype(np.float64); alike = (np.abs(x / np.maximum(x.sum(1, keepdims=True), 1) - want / want.sum()).max(1) < .06) & (np.abs(x.mean(1) - want.mean()) < 50)
    for q in a.pole:
        A_, B_ = q.split(">"); A_ = np.array([float(v) for v in A_.split(",")]); *B_, r = [float(v) for v in B_.split(",")]; B_ = np.array(B_); t = ((g["enu"] - A_) @ (B_ - A_) / ((B_ - A_) @ (B_ - A_))).clip(0, 1); k = (np.linalg.norm(g["enu"] - A_ - t[:, None] * (B_ - A_), axis=1) < r) & (g["opacity"] > .1) & alike; m = (np.linalg.norm(h["enu"] - A_ - ((h["enu"] - A_) @ (B_ - A_) / ((B_ - A_) @ (B_ - A_))).clip(0, 1)[:, None] * (B_ - A_), axis=1) < r).sum(); take |= k; mids.append((A_ + B_) / 2); sizes.append(np.linalg.norm(B_ - A_)); print(f"{q}: {int(k.sum())} splats of the live one, {int(m)} of the new one there")
    q = np.linalg.norm(h["enu"] - np.mean(mids, 0), axis=1) < 25; j = np.flatnonzero(take); new = moved(g, j, cKDTree(h["enu"][q & (h["opacity"] > .3)]), h["rgb"][q & (h["opacity"] > .3)].astype(np.float32)); np.savez_compressed(a.out, take=j, new=new, at=g["enu"][j].astype(np.float32), live=a.live, sizes=np.array(sizes), mids=np.array(mids))
elif not a.again:
    g, h = visitor.load(a.scene, a.live), visitor.load(a.scene, a.new); r = np.hypot(*g["enu"][:, :2].T); near = (r < a.radius) & (g["opacity"] > .2); at_ = [float(v) for v in a.at.split(",")] if a.at else None; near &= np.hypot(*(g["enu"][:, :2] - at_[:2]).T) < at_[2] if a.at else True
    q = np.hypot(*h["enu"][:, :2].T) < a.radius + 1; solid = h["enu"][q & (h["opacity"] > .3)]; colour = h["rgb"][q & (h["opacity"] > .3)].astype(np.float32); T = cKDTree(solid); d = np.full(len(r), 0.); d[near] = T.query(g["enu"][near], distance_upper_bound=1.5, workers=6)[0]
    c = np.flatnonzero(near & (d > a.clear) & np.isfinite(d)); on = np.flatnonzero(near)[T.query(g["enu"][near], distance_upper_bound=.03, workers=6)[0] < .03]; on = on[np.random.default_rng(0).permutation(len(on))[:30000]]          # (d is without end where nothing is within 1.5 m: a tent, birds; those are other tools' business)
    w, v = np.linalg.eigh(g["cov6"][c][:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].astype(np.float64).reshape(-1, 3, 3)); w = np.sqrt(np.maximum(w, 1e-12)); k = (w[:, 2] > 3 * w[:, 1]) & (w[:, 2] > .015) & (w[:, 1] < .03); print(f"{len(c):,} splats of the live one stand clear of the new one by {a.clear * 100:.0f} cm and more within {a.radius:g} m; {int(k.sum()):,} of them are long and thin", flush=True)
    every = g["enu"][c]; P, A, L, mine = every[k].astype(np.float64), v[k][:, :, 2], w[k, 2], c[k]; rgb = g["rgb"][mine].astype(np.float32); steps_ = np.array([-1.6, -.8, 0, .8, 1.6]); X = (P[:, None] + steps_[None, :, None] * L[:, None, None] * A[:, None]).reshape(-1, 3); Xrgb = np.repeat(rgb, 5, 0)
    V = np.load(f"{a.tiles}/views.npz", allow_pickle=True); W0, H0 = (int(v) for v in V["size"]); s_ = a.wide / W0; W, H = a.wide, int(round(H0 * s_)); names = V["names"]; people = {l.split()[0] for l in open(f"{a.tiles}/people.txt")} if os.path.exists(f"{a.tiles}/people.txt") else set()
    O, orgb = g["enu"][on], g["rgb"][on].astype(np.float32); seen, yes = np.zeros(len(X), np.int32), np.zeros(len(X), np.int32); fd = visitor.fades(a.scene, a.new); k = np.hypot(*h["enu"][:, :2].T) < a.radius + 40; G = [h["enu"][k], h["cov6"][k], h["opacity"][k], h["rgb"][k].astype(np.float32)]
    def at(Q, i): z = (Q - V["C"][i]) @ V["R"][i].T; w = np.maximum(z[:, 2], 1e-3); return z[:, 2], z[:, 0] / w * V["f"][i] + W0 / 2, z[:, 1] / w * V["f"][i] + H0 / 2
    inside = lambda z, u, v: (z > .5) & (z < a.deep) & (u > 2) & (v > 2) & (u < W0 - 3) & (v < H0 - 3); use = [i for i, n in enumerate(names) if n not in people and os.path.exists(f"{a.tiles}/images/{n}") and inside(*at(P, i)).sum() > 100]; print(f"{len(use)} views of the photos come near enough", flush=True)
    for f in np.unique(V["f"][use]) if use else ():
        U = [i for i in use if V["f"][i] == f]
        for b in range(0, len(U), a.threads):
            u_ = U[b:b + a.threads]; Rs = np.ascontiguousarray(V["R"][u_]); ts = np.ascontiguousarray([-V["R"][i] @ V["C"][i] for i in u_]); I, D = np.zeros((len(u_), H, W, 3), np.float32), np.zeros((len(u_), H, W), np.float32); pictures(*G, Rs, ts, f * s_, W / 2, H / 2, W, H, np.array([128, 128, 128], np.float32), I, D, fd)
            def judge(t):
                i = u_[t]; im = cv2.cvtColor(cv2.imread(f"{a.tiles}/images/{names[i]}"), cv2.COLOR_BGR2RGB).astype(np.float32)
                def shown(Q): z, u, v = at(Q, i); ok = np.flatnonzero(inside(z, u, v)); d_ = D[t][np.minimum((v[ok] * s_).astype(int), H - 1), np.minimum((u[ok] * s_).astype(int), W - 1)]; ok = ok[(d_ <= 0) | (d_ > z[ok] - .08)]; return ok, u[ok], v[ok]
                k, u, v = shown(O)
                if len(k) < 200: return None
                off = np.median(im[v.astype(int), u.astype(int)] - orgb[k], 0); k, u, v = shown(X)          # (the live model's colours are of another exposure)
                want = (Xrgb[k] + off).clip(0, 255); return k, np.min([np.abs(im[(v + y).astype(int), (u + x).astype(int)] - want).mean(1) for x in (-1, 0, 1) for y in (-1, 0, 1)], 0) < 26
            with ThreadPoolExecutor(a.threads) as ex:
                for o in ex.map(judge, range(len(u_))):
                    if o is not None: seen[o[0]] += 1; yes[o[0][o[1]]] += 1
    seen, yes = seen.reshape(-1, 5), yes.reshape(-1, 5); share = yes / np.maximum(seen, 1); known = seen >= 3; good = (known.sum(1) >= 4) & (yes.sum(1) >= a.share * seen.sum(1)) & ((share >= a.share / 2) | ~known).all(1); print(f"{int((known.sum(1) >= 4).sum()):,} of them open to three photos and more along their length; their colour is there in {int(good.sum()):,}; {time.time() - t0:.0f} s", flush=True)
    j = np.flatnonzero(good); some = np.random.default_rng(1).permutation(len(solid))[: len(solid) // 6]; few = cKDTree(solid[some]); apart = np.full(len(j), 99.)          # (every sixth, and in portions: whole lists of neighbours for 120,000 needles took 12 GB)
    for b in range(0, len(j), 4000):
        for i, n in enumerate(few.query_ball_point(P[j[b:b + 4000]], .6, workers=6)):
            if len(n): apart[b + i] = np.abs(np.median(colour[some[n[:: max(1, len(n) // 200)]]], 0) - rgb[j[b + i]]).mean()
    j = j[apart > a.apart]; print(f"{len(j):,} of another colour than what lies round them")
    take = np.zeros(len(every), bool); places = []; Q, B, l = P[j], A[j], L[j]
    if len(j):
        assert len(j) < 60000, f'{len(j):,} needles are too many to put in line: a smaller --radius, or a larger --apart'; e = cKDTree(Q).query_pairs(1.2, output_type="ndarray"); d = Q[e[:, 1]] - Q[e[:, 0]]; n = np.linalg.norm(d, axis=1); off = lambda b: np.linalg.norm(d - (d * b).sum(1)[:, None] * b, axis=1); line = (np.abs((B[e[:, 0]] * B[e[:, 1]]).sum(1)) > .95) & (np.maximum(off(B[e[:, 0]]), off(B[e[:, 1]])) < np.maximum(.015, .1 * n)) & (n < 2 * (l[e[:, 0]] + l[e[:, 1]]) + .1); e = e[line]
        lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(j),) * 2), directed=False)[1]; rods = np.zeros(len(j), bool)
        for b in range(lab.max() + 1):
            q = np.flatnonzero(lab == b); ends = np.concatenate([Q[q] - 2 * l[q, None] * B[q], Q[q] + 2 * l[q, None] * B[q]]); m = ends - ends.mean(0); size = np.ptp(m @ np.linalg.svd(m, full_matrices=False)[2][0])
            if size >= a.long: rods[q] = True; places.append((len(q), Q[q].mean(0), size))
        if a.like: want = np.array([float(v) for v in a.like.split(",")]); hue = lambda x: x / np.maximum(x.sum(-1, keepdims=True), 1); x = rgb[j].astype(np.float64); same = (np.abs(hue(x) - hue(want)).max(1) < .022) & (np.abs(x.mean(1) - want.mean()) < 45); print(f"{int(rods.sum()):,} needles, {int((rods & same).sum()):,} of that colour"); rods &= same
        if rods.any():
            I_ = np.flatnonzero(rods); take[np.searchsorted(c, mine[j[I_]])] = True; S5 = (Q[I_][:, None] + np.linspace(-2, 2, 17)[None, :, None] * l[I_][:, None, None] * B[I_][:, None]).reshape(-1, 3); d, i_ = cKDTree(S5).query(every, distance_upper_bound=.08, workers=6); b = np.flatnonzero(np.isfinite(d)); t = B[I_][i_[b] // 17]; w_ = every[b] - S5[i_[b]]; take[b[(np.linalg.norm(w_ - (w_ * t).sum(1)[:, None] * t, axis=1) < .012) & (np.abs(g["rgb"][c[b]].astype(float) - g["rgb"][mine[j[I_]]][i_[b] // 17]).mean(1) < 30)]] = True          # (and the rest of the same rod, whatever its shape)
    print(f"taken: {int(take.sum()):,} splats, {len(places)} rods"); [print(f"  {s:.1f} m long at {p[0]:.1f},{p[1]:.1f},{p[2]:.1f}, {n} needles") for n, p, s in sorted(places, key=lambda v: -v[2])[:16]]
    new = moved(g, c[take], T, colour)
    np.savez_compressed(a.out, take=c[take], new=new, at=every[take].astype(np.float32), live=a.live, sizes=np.array([p[2] for p in places]), mids=np.array([p[1] for p in places]).reshape(-1, 3))
Z = np.load(a.out); new = Z["new"]
for q in a.add:
    f, o, *most = q.split(","); b = raw(f); out = 0
    if most and len(b) + len(new) > int(most[0]):          # its least visible ones make room: small, thin and far
        s = visitor.load(a.scene, f); w = np.sort(s["sig"], 1); far = np.maximum(np.linalg.norm(s["enu"], axis=1), 12); size = w[:, 1] * w[:, 2] * s["opacity"] / far ** 2; assert len(size) == len(b); out = len(b) + len(new) - int(most[0]); k = np.ones(len(b), bool); k[np.argpartition(size, out)[:out]] = False; b = b[k]
    np.concatenate([b, new]).tofile(o + ".new"); os.replace(o + ".new", o); print(f"{o}: {len(new):,} added" + (f", {out:,} of its smallest out" if out else "") + f" -> {len(b) + len(new):,}")
if a.pic and len(Z["mids"]):          # the biggest places from four sides: live, new, new with them, them alone
    h, g = visitor.load(a.scene, a.new), visitor.load(a.scene, str(Z["live"])); t = Z["take"]; both = {k: np.concatenate([h[k], g[k][t]]) for k in ("enu", "cov6", "opacity", "rgb")}; alone = {k: g[k][t] for k in both}; rows = []; mids, sizes, left = Z["mids"], Z["sizes"], np.ones(len(Z["mids"]), bool); fl, fn = visitor.fades(a.scene, str(Z["live"])), visitor.fades(a.scene, a.new)
    for _ in range(3):
        if not left.any(): break
        near = np.array([sizes[left & (np.linalg.norm(mids - p, axis=1) < 2)].sum() for p in mids]); l = int(np.argmax(np.where(left, near, -1))); q = left & (np.linalg.norm(mids - mids[l], axis=1) < 2); c = np.average(mids[q], 0, sizes[q]); left &= np.linalg.norm(mids - c, axis=1) > 4; Rs, ts = [], []; print(f"  row {len(rows) // 4 + 1}: round {c[0]:.1f},{c[1]:.1f},{c[2]:.1f}, {int(q.sum())} rods")
        for w in (45, 135, 225, 315): b, e = np.radians(w), np.radians(28); C = c + 4.5 * np.array([np.sin(b) * np.cos(e), np.cos(b) * np.cos(e), np.sin(e)]); z = (c - C) / 4.5; x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); R = np.stack([x, np.cross(z, x), z]); Rs.append(R); ts.append(-R @ C)
        Rs, ts = np.ascontiguousarray(Rs), np.ascontiguousarray(ts)
        for s, fd in ((g, fl), (h, fn), (both, fn), (alone, fn)): k = np.linalg.norm(s["enu"] - c, axis=1) < 60; I, D = np.zeros((4, 360, 560, 3), np.float32), np.zeros((4, 360, 560), np.float32); pictures(s["enu"][k], s["cov6"][k], s["opacity"][k], s["rgb"][k].astype(np.float32), Rs, ts, 180 / np.tan(np.radians(25)), 280., 180., 560, 360, np.array([200, 205, 215], np.float32), I, D, fd); rows.append(np.hstack([v for v in I]))
    cv2.imwrite(a.pic, np.vstack(rows).clip(0, 255).astype(np.uint8)[..., ::-1], [1, 90]); print(f"LOOK at {a.pic}: live, new, new with them, they alone, from four sides, where most of them are")
print(f"{time.time() - t0:.0f} s")

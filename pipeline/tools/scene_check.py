"""scene_check.py <scene> [<new version>] [--live v6] [--land v9] [--out checks/scene/<site>.jpg]          one scene, the new version beside the live one
scene_check.py --all [--write SCENE_STATE.md] [--only pirca2-02,pirca2-08]                               the live version of every scene, as a table (--only: just these rows anew, after a publish)

What the repairs of December 2026 taught to look for, in one run of about a minute, on the processor alone. Every line that wants a look begins with LOOK; without one the numbers are fine, which is no
reason not to look at the picture. The picture: the splats alone, live above new, from eye height at the edge of the visitor's circle (four sides), from the farthest zoom, from close by and from straight
above. Light blue is where there is no splat and the painted ground shows through.

- how many splats: a computer's file at most 2,000,000 (more needs a tree that doubles the download), a phone's at most 1,000,000
- solid: the share of the ground within 14 m (and out to the visitor's circle) that the app reads as ground at all (its second-highest solid splat per 10 cm). The well had 38% when the owner found it sparse
- open: the share of the ground in a visitor's pictures where no splat covers the painted ground, by how far that ground is from the centre; and the same from straight above
- needles: how much of the near ground's face is made of splats over 5 times as long as wide
- under: firm splats that lie under the painted ground, which then hides them (the feet of walls)
- hidden places: spots of 3 m2 and more, within 63 m, where most splats lie under it (the floor of the ravine beside El Meteorito, 10 m deep): near.sink --also lowers it there
- air: clumps of solid splats within 20 m that touch neither the ground nor anything standing on it: floaters, plates in front of the cameras
- hills: of the hills, slopes and rocks from 24 to 450 m out that a visitor sees at eye height, how many are splats and how many only painted on the sheet of land (tools/painted_hills.py lists the places). Every
  scene the far ground was made for (tools/far_ground.py) has 94 to 100 % of them as splats; Ña María had 11 % when the owner found its hills smooth and synthetic (29 Dec 2026)
- phone: places from 20 to 450 m out, of 4 m and more, that are solid in the computer's file and nearly bare in the phone's. (Every rock beyond 270 m was missing from the phone's El Meteorito, with the old painted
  cones in their place, and nobody noticed, for the pictures looked at were the computer's.)
Where a visitor's camera can be comes from the app's own rule: visitor.limits()."""
import argparse, json, multiprocessing as mp, os, re, subprocess, sys, time
from concurrent import futures
os.environ.setdefault("NUMBA_NUM_THREADS", "4")          # (several scenes are measured side by side)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor, near_keep, near_middle, near_under
APPF = f"{visitor.WORK}/env2/app"; RINGS = ((0, 8), (8, 14), (14, 22), (22, 31), (31, 40), (40, 55))


def deployed():
    app = os.environ.get("APP")
    return json.loads(open(os.path.join(os.path.expanduser(app), "src/data/landmarks.json")).read() if app else subprocess.run(["git", "-C", os.path.expanduser("~/repos/splatacama"), "show", "origin/main:src/data/landmarks.json"], capture_output=True, text=True, check=True).stdout)


def scene_of(site):
    """The scene of env2/ and scenes.json that a site of the app is made from."""
    for q in ("-c3", "-b", ""):
        if os.path.exists(f"{visitor.WORK}/env2/{site}{q}/cameras.npz"): return site + q


def entry(sites, site):
    """A site's entry in the app. A place that isn't live yet: as the trial app has it (tools/surround_app.py puts its first land version there), so that every tool finds what it starts from (29 Dec 2026)."""
    s = next((q for q in sites if q["id"] == site), None)
    return s if s is not None else visitor.on_trial(site)


def versions(sites, site):
    s = entry(sites, site); v = re.findall(r"_land_(\w+?)\.p?splat", s.get("gsplatUrl", "")); m = re.findall(r"_land_(\w+?)_land\.bin", json.dumps(s.get("environment", {}))); return (v or [None])[0], (m or [None])[0]


def light(sites, site):
    """The version of the file phones and headsets get. It can be newer than the computer's: at Pirca del Rubio Mugre since 30 Dec 2026 (near/far/phones.sh)."""
    v = re.findall(r"_land_(\w+?)_light\.p?splat", entry(sites, site).get("gsplatLightUrl", "")); return v[0] if v else versions(sites, site)[0]


def solid(g, half, cell=.1):
    """Share of the ground within `half` metres where the app finds a surface (siteAnalysis.ts: the second-highest splat of a cell that is solid and not large)."""
    e = g["enu"]; k = (g["opacity"] >= .3) & (g["sig"].max(1) <= .3) & (np.hypot(e[:, 0], e[:, 1]) < half); n = int(np.ceil(2 * half / cell - 1e-6)); q = np.clip(((e[k, :2] + half) / cell).astype(int), 0, n - 1); c = np.bincount(q[:, 0] * n + q[:, 1], minlength=n * n).reshape(n, n); x = (np.arange(n) + .5) * cell - half; m = np.hypot(*np.meshgrid(x, x, indexing="ij")) < half; return (c[m] >= 2).mean()


def seen(g, V, ground, W=640, H=360):
    """What a visitor's pictures show of the ground: per ring, how much of it is open; and per view, the share of the ground that is."""
    keep = np.ones(len(g["enu"]), bool); a, b = np.zeros(len(RINGS)), np.zeros(len(RINGS)); each = []; C = [visitor.camera(e, t, W, H) for e, t in V]
    T = [visitor.draw(g["enu"], g["cov6"], g["opacity"], g["rgb"], keep, *c, W, H, .3, .01)[1] for c in C]; u, v = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
    for (eye, _), (Rc, tc, fl, cx, cy), t in zip(V, C, T):
        d = np.stack([(u - cx) / fl, (v - cy) / fl, np.ones_like(u)], -1) @ Rc; q = np.where(d[..., 2] < -.02, (ground - eye[2]) / np.minimum(d[..., 2], -.02), np.nan); r = np.hypot(eye[0] + q * d[..., 0], eye[1] + q * d[..., 1]); o = t > .5; w = 0; z = 0
        for k, (p, s) in enumerate(RINGS): m = (r >= p) & (r < s); a[k] += (o & m).sum(); b[k] += m.sum(); w += (o & m).sum(); z += m.sum()
        each.append(w / max(z, 1))
    return a / np.maximum(b, 1), b, np.array(each)


def above(g, metres=110, size=2200):
    im, s = near_middle.above(g, (0, 0), metres, size); x = (np.arange(size) + .5) / size * metres - metres / 2; r = np.hypot(*np.meshgrid(x, x)); return im, s, [(s[(r >= p) & (r < q)] < .5).mean() for p, q in RINGS]


def air(g, half=20., cell=.3, least=8):
    """Clumps of solid splats that touch nothing: neither the ground nor anything that stands on it. How many, and where the biggest are (what lies under the ground doesn't count: it can't be seen)."""
    from scipy import ndimage as ni
    e = g["enu"]; k = (g["opacity"] > .5) & (g["sig"].max(1) < .3) & (np.hypot(e[:, 0], e[:, 1]) < half); e = e[k]; low = np.percentile(e[:, 2], .1) - 2; k = (e[:, 2] > low) & (e[:, 2] < low + 60); e = e[k]; q = np.floor((e - [-half, -half, low]) / cell).astype(int); n = q.max(0) + 1
    c = np.zeros(n, np.int32); np.add.at(c, tuple(q.T), 1); lab, m = ni.label(c >= 2, np.ones((3, 3, 3), bool)); w = lab[tuple(q.T)]; size = np.bincount(w, minlength=m + 1); size[0] = 0; main = int(size.argmax()); b = e[w == main]; key = lambda p: np.floor((p[:, 0] + half) / 1.).astype(int) * 1000 + np.floor((p[:, 1] + half) / 1.).astype(int)
    kb = key(b); o = np.lexsort((b[:, 2], kb)); u, s, t = np.unique(kb[o], return_index=True, return_counts=True); med = dict(zip(u.tolist(), b[o, 2][s + (t * .5).astype(int)].tolist())); F = []
    for i in np.flatnonzero(size >= least):
        if i == main: continue
        p = e[w == i].mean(0); h = med.get(int(key(p[None])[0]))
        if h is None or p[2] > h + .5: F.append((int(size[i]), tuple(round(float(v), 1) for v in p)))
    F.sort(reverse=True); return len(F), [f[1] for f in F[:4]], sum(f[0] for f in F)


def needles(g, half=14.):
    e = g["enu"]; m = np.hypot(e[:, 0], e[:, 1]) < half; s = np.sort(g["sig"][m], 1); f = s[:, 2] * s[:, 1] * g["opacity"][m]; return f[s[:, 2] > 5 * s[:, 1]].sum() / f.sum()


def under(g, land, half=32.):
    e = g["enu"]; m = (g["opacity"] > .5) & (np.hypot(e[:, 0], e[:, 1]) < half); e = e[m][::7]; return (near_middle.painted(APPF, land)(e[:, 0], e[:, 1]) - e[:, 2] > .05).mean()


def places(L, G):
    """The pictures' viewpoints: eye height at the edge of the visitor's circle, four sides; the farthest zoom, two sides; close by, two sides. (from, towards)"""
    V = []; p = lambda b, r: np.array([r * np.sin(np.radians(b)), r * np.cos(np.radians(b))])
    for b in (0, 90, 180, 270): q = p(b, L["around"]); V.append((np.r_[q, G(q) + 1.6], np.r_[-p(b, L["target"]) * .3, G(-p(b, L["target"]) * .3) + .3]))
    for b in (45, 225): h = p(b, L["around"]); V.append((np.r_[h, np.sqrt(max(L["away"] ** 2 - L["around"] ** 2, 9)) * .85], np.r_[p(b, L["target"]), 0.]))
    for b in (135, 315): q = p(b, L["target"] + 2.5); V.append((np.r_[q, G(q) + 1.7], np.r_[p(b, L["target"] * .4), G(p(b, L["target"] * .4)) + .2]))
    return V


def lacks(scene, full, light, a=20., b=450.):          # [(m2 of the computer's surface there, how much of it the phone's file has, east, north, up)], the largest first
    T = []
    for f in (full, light):
        g = visitor.load(scene, f); e, s = g["enu"], np.sort(g["sig"], 1); r = np.hypot(e[:, 0], e[:, 1]); m = (r > a) & (r < b) & (g["opacity"] > .3); T.append((e[m], (g["opacity"] * s[:, 1] * s[:, 2] * 2 * np.pi)[m]))
    side = lambda e: 2 ** np.round(np.log2(np.maximum(4, .05 * np.hypot(e[:, 0], e[:, 1])))); q = [np.c_[np.log2(side(e)).astype(int), np.floor(e / side(e)[:, None]).astype(int)] for e, _ in T]; u, i = np.unique(np.concatenate(q), axis=0, return_inverse=True); i = i.ravel(); n = len(q[0]); F, P = np.bincount(i[:n], T[0][1], len(u)), np.bincount(i[n:], T[1][1], len(u)); v = 2. ** u[:, 0]; bad = (F > .5 * v ** 2) & (P < .3 * F); out = []
    c = (u[bad, 1:] + .5) * v[bad, None]; F, P, v = F[bad], P[bad], v[bad]          # neighbours are one place
    from scipy.spatial import cKDTree; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    if not len(c): return []
    p = cKDTree(c).query_pairs(1.8 * v.max(), output_type="ndarray"); p = p[np.linalg.norm(c[p[:, 0]] - c[p[:, 1]], axis=1) < 1.8 * np.maximum(v[p[:, 0]], v[p[:, 1]])]; k, lab = connected_components(coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(len(c),) * 2), directed=False)
    for j in range(k): m = lab == j; out.append((F[m].sum(), P[m].sum() / F[m].sum(), *(c[m] * F[m, None]).sum(0) / F[m].sum()))
    return sorted(out, reverse=True)


def picture(g, V, A, W=640, H=360):
    keep = np.ones(len(g["enu"]), bool); T = []
    for e, t in V: im, q = visitor.draw(g["enu"], g["cov6"], g["opacity"], g["rgb"], keep, *visitor.camera(e, t, W, H), W, H, .3, .01)[:2]; T.append(im + q[..., None] * np.array([170, 205, 235.]))
    im, s, _ = A; k = im.shape[0]; c = slice(int(k * .5 - k * 31 / 110), int(k * .5 + k * 31 / 110)); a = (im + (1 - s)[..., None] * np.array([170, 205, 235.]))[c, c]; a = cv2.resize(a.astype(np.float32), (2 * H, 2 * H), interpolation=cv2.INTER_AREA); return np.hstack([np.vstack([np.hstack(T[:4]), np.hstack(T[4:8])]), a]).clip(0, 255).astype(np.uint8)[..., ::-1]


def measure(scene, f, land, L, n=32, seed=3, draw=None):
    g = visitor.load(scene, f); e = g["enu"]; firm = g["opacity"] > .5; ground = float(np.median(e[firm & (np.hypot(e[:, 0], e[:, 1]) < L["around"]), 2])); pl = near_middle.painted(APPF, land) if land else None; V = near_keep.stands(g, n, L, seed=seed, land=pl); o, b, each = seen(g, V, ground); A = above(g)
    r = dict(splats=len(e), solid=solid(g, 14), solid_circle=solid(g, L["around"]), open=o, share=b / b.sum(), worst=float(np.quantile(each, .95)), worst_at=V[int(np.argmax(each))], top=A[2], needles=needles(g), air=air(g), under=under(g, land) if land else np.nan, covered=near_under.covered(g, land, 63.)[-1] if land else [])
    if draw is not None: r["picture"] = picture(g, draw, A)
    return r


def grid(g, pl, L):
    e = g["enu"][g["opacity"] > .5]
    def G(q): m = np.hypot(e[:, 0] - q[0], e[:, 1] - q[1]) < .7; return float(np.percentile(e[m, 2], 60)) if m.sum() > 20 else float(pl(np.array([q[0]]), np.array([q[1]]))[0]) if pl else 0.
    return places(L, G)


HEAD = ("Place", "Site", "Splats version", "Painted land version", "People get this far from the centre", "Splats, millions: computer / phone", "Solid ground within 14 m", "Ground open in a visitor's pictures", "the same in the worst of its views", "Needles in the near ground", "Clumps that touch nothing", "Splats hidden by the painted ground, within 63 m", "Hills and slopes from 24 m on that are splats (the rest is only painted)")


def hills(scene, v, l):
    """How much of what stands round the place, seen at eye height, is splats (painted_hills.py)."""
    import painted_hills
    if not l: return "-"
    r = painted_hills.measure(scene, v, l); return f"{r['splats'] / max(r['splats'] + r['paint'], 1e-9):.0%}" + (f", {len(painted_hills.bad(r))} painted places that photos show" if r["splats"] < .9 * (r["splats"] + r["paint"]) else "")


def row(s):
    """One line of the table, for a site of landmarks.json."""
    sc = scene_of(s["id"]); v, l = versions([s], s["id"]); f = f"{APPF}/{s['id']}_land_{v}.splat"
    if not v or not os.path.exists(f): return (s["name"], s["id"], v or "the original scene", *["-"] * (len(HEAD) - 3))
    L = visitor.limits(sc); r = measure(sc, f, f"{s['id']}_land_{l}" if l else None, L, n=24); lo = f"{APPF}/{s['id']}_land_{light([s], s['id'])}_light.splat"
    return (s["name"], s["id"], v, l or "-", f"{L['around']:.0f} m", f"{r['splats'] / 1e6:.2f} / " + (f"{os.path.getsize(lo) / 32e6:.2f}" if os.path.exists(lo) else "none"), f"{r['solid']:.0%}", f"{(r['open'] * r['share']).sum():.1%}", f"{r['worst']:.0%}", f"{r['needles']:.0%}", f"{r['air'][0]} ({r['air'][2]:,} splats)", f"{sum(q[3] for q in r['covered']):.0f} m²", hills(sc, v, l))


def one(t):
    """One version of a scene, with its pictures from the same places as the others'."""
    scene, f, land, L, V = t; return measure(scene, f, land, L, draw=V)


pc = lambda v: " ".join(f"{p}-{q} m {x:.1%}" for (p, q), x in zip(RINGS, v))
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("scene", nargs="?"); ap.add_argument("new", nargs="?"); ap.add_argument("--live"); ap.add_argument("--land"); ap.add_argument("--out"); ap.add_argument("--all", action="store_true"); ap.add_argument("--write"); ap.add_argument("--jobs", type=int, default=5, help="scenes at once (each takes 1.5 GB)"); ap.add_argument("--only", help="with --all --write: measure these sites only (commas between), the other rows stay as the file has them: after a publish"); a = ap.parse_args(); t0 = time.time(); sites = deployed()
    if a.all:
        only = a.only.split(",") if a.only else []; todo = [s for s in sites if not only or s["id"] in only]
        if only and (len(todo) != len(only) or not a.write or not os.path.exists(a.write)): sys.exit("--only: sites of the app, and --write with a table that is there already")
        with futures.ProcessPoolExecutor(min(a.jobs, len(todo)), mp_context=mp.get_context("spawn")) as pool: rows = list(pool.map(row, todo))
        if only:
            new = {r[1]: "| " + " | ".join(r) + " |" for r in rows}; old = open(a.write).read().split("\n"); print("\n".join(new.values()), f"\n({time.time() - t0:.0f} s)"); at = [k for k, q in enumerate(old) if q.count("|") > 3 and q.split("|")[2].strip() in new]
            if len(at) != len(new): sys.exit(f"{a.write} doesn't have a row for each of them: measure all")
            for k in at: old[k] = new[old[k].split("|")[2].strip()]
            k = next(i for i, q in enumerate(old) if q.startswith("Made by ")); old[k] += f" Measured anew since: {', '.join(r[0] for r in rows)} ({time.strftime('%d %b %Y')})."; open(a.write, "w").write("\n".join(old)); sys.exit()
        T = ["| " + " | ".join(HEAD) + " |", "| --- " * len(HEAD) + "|"] + ["| " + " | ".join(r) + " |" for r in rows]; print("\n".join(T), f"\n({time.time() - t0:.0f} s)")
        if a.write: open(a.write, "w").write(f"# How the live scenes stand\n\nMade by `tools/uvp.sh tools/scene_check.py --all --write {a.write}` ({time.strftime('%d %b %Y')}); what each column means is at the top of that script. Measured, not looked at.\n\n" + "\n".join(T) + "\n")
        sys.exit()
    site = visitor.site(a.scene); v, l = versions(sites, site); live, land = a.live or v, a.land or (a.new if os.path.exists(f"{APPF}/{site}_land_{a.new}_land.bin") else l); L = visitor.limits(a.scene); say = lambda bad, t: print(("LOOK " if bad else "     ") + t)
    f = [(q, f"{APPF}/{site}_land_{q}.splat", d) for q, d in dict.fromkeys(((live, l), (a.new or live, land))) if os.path.exists(f"{APPF}/{site}_land_{q}.splat")]; print(f"{site}: people get {L['around']:.0f} m from the centre and {L['away']:.0f} m from what they look at; live {live}, now {a.new or live}, on the painted ground {land}")
    V = grid(visitor.load(a.scene, f[-1][1]), near_middle.painted(APPF, f"{site}_land_{f[-1][2]}") if f[-1][2] else None, L)          # (the same places for both)
    with futures.ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as pool: R = list(pool.map(one, [(a.scene, q, f"{site}_land_{d}" if d else None, L, V) for _, q, d in f]))
    o, n = R[0], R[-1]; full, li = n["splats"], f"{APPF}/{site}_land_{a.new or light(sites, site)}_light.splat"; lights = os.path.getsize(li) // 32 if os.path.exists(li) else 0
    say(full > 2e6 or lights > 1e6 or not lights, f"splats: {full:,} for computers, {lights:,} for phones" + ("" if lights else " (NO FILE FOR PHONES)"))
    say(n["solid"] < .85 or n["solid"] < o["solid"] - .02, f"solid ground within 14 m: {o['solid']:.0%} -> {n['solid']:.0%}; within the visitor's circle {o['solid_circle']:.0%} -> {n['solid_circle']:.0%}")
    w = [k for k in range(len(RINGS)) if n["share"][k] > .01 and n["open"][k] > max(o["open"][k] + .01, .03)]; say(bool(w), f"open in a visitor's pictures, live: {pc(o['open'])}"); say(bool(w), f"                            now: {pc(n['open'])}; worst views {o['worst']:.1%} -> {n['worst']:.1%}")
    w = [k for k in range(5) if n["top"][k] > max(o["top"][k] * 1.15, o["top"][k] + .01)]; say(bool(w), f"open from above, live: {pc(o['top'])}"); say(bool(w), f"                  now: {pc(n['top'])}")
    say(n["needles"] > .3, f"needles in the near ground: {o['needles']:.0%} -> {n['needles']:.0%}"); say(n["under"] > max(.03, o["under"] + .01), f"firm splats under the painted ground within 32 m: {o['under']:.1%} -> {n['under']:.1%}"); say(bool(n["covered"]), f"places within 63 m where the painted ground hides the splats: {sum(q[3] for q in o['covered']):.0f} m2 -> {sum(q[3] for q in n['covered']):.0f} m2" + (f": {near_under.tell(n['covered'])} (east, north, reach for near.sink --also)" if n["covered"] else "")); say(n["air"][0] > 3 or n["air"][2] > 200, f"clumps that touch nothing: {o['air'][0]} ({o['air'][2]:,} splats) -> {n['air'][0]} ({n['air'][2]:,} splats)" + (f", the biggest at (east, north, up) {n['air'][1]}" if n["air"][0] else ""))
    if lights: w = lacks(a.scene, f[-1][1], li); big = sum(q[0] for q in w); say(big > 60, f"solid for computers and bare on phones, 20 to 450 m out: {big:.0f} m2 in {len(w)} places" + ("".join(f"; {q[2]:.0f},{q[3]:.0f},{q[4]:.0f} ({np.hypot(q[2], q[3]):.0f} m off, {q[0]:.0f} m2, {q[1]:.0%} of it there)" for q in w[:5])))
    import painted_hills
    H_ = [painted_hills.measure(a.scene, q, d) for q, _, d in f if d]; z = H_[-1] if H_ else None
    if z: t_ = lambda r: f"{r['splats'] / max(r['splats'] + r['paint'], 1e-9):.0%}"; b_ = painted_hills.bad(z); say(z["splats"] < .9 * (z["splats"] + z["paint"]), f"hills, slopes and rocks from 24 m on, seen at eye height, that are splats: {t_(H_[0])} -> {t_(z)}" + (f"; only painted though photos show them: " + "; ".join(f"{o[1]:.0f},{o[2]:.0f} ({o[4]:.0f} m off, {o[5]} photos)" for o in b_[:5]) + ": tools/far_ground.py makes splats of them" if b_ and z["splats"] < .9 * (z["splats"] + z["paint"]) else ""))
    out = a.out or f"{visitor.WORK}/checks/scene/{site}.jpg"; os.makedirs(os.path.dirname(out), exist_ok=True); cv2.imwrite(out, np.vstack([r["picture"] for r in R] if a.new and a.new != live else [n["picture"]]), [1, 90]); print(f"-> {out} (live above, new below) in {time.time() - t0:.0f} s")

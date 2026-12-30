"""near_ground.py <scene> --new v3 [--from depths] [--to check] [--looked] [--dry] [--live v2] [--land v2] [--app ~/repos/splatacama-cliff]
The near-ground repair of December 2026 (well, pit, Pirca 3 of Caleta Ardiles) for any scene, as one run: ground, plants, walls and rocks within some 31 m measured in the photos and trained again without needles, put into
the scene as it is live. SCENE_PLAYBOOK.md says why each step is there. Run it with tools/uvp.sh, from the pipeline's folder. Every heavy step goes alone, through tools/capped.sh, and waits for its turn.

  depths  each photo's depth, near ground included (tools/near_stereo.sh; 10 to 15 s a photo)
  points  the surfaces measured in at least 4 photos (s3), and in 2 (s1); how far out they cover the ground decides --radius
  fill    the holes between them closed (f5), more points on plants (pl); hollows found are named: put real ones (pit, well, ravine) into the scene's settings
  tone    the photos evened out against each other, at the level of the live scene
  views   the training set at full size, without people and cars; STOPS here for you to look at people.jpg (go on with --looked)
  fit     the full version, then the lighter one from fewer, larger discs; the same for each patch
  join    strips no photo sees closed (near_unseen.py), put into the live scene, straws combed out beyond it, people's ghosts out, brought down to what a phone or computer can draw by what visitors see, small gaps closed
  ground  the painted ground lowered under it and repainted from it, hollows' gaps lined dark
  around  THE SURROUNDINGS, for every scene: its hills, cliffs, slopes and far rocks as splats, by tools/far_ground.py. It measures them, draws a preview and STOPS for you to look; the command it prints does the rest: training, joining,
          thinning, the app's files, all checks. Until then the near ground stands unthinned under the name <new>w. Leave it out only with a reason: --near-only "their far hills are splats already"
  pack    the app's fast-loading files        app  into a local app (--app), to look at        check  numbers and pictures, live above new (tools/scene_check.py); what is left where people stood

Work goes to near/<site>/. A scene's own settings are in scenes.json, "near": only what differs from what this file does by itself (DEFAULTS below). `--dry` prints the commands and runs none. What the finished scenes used is
recorded there too: start a similar one from those."""
import argparse, json, math, os, re, shlex, shutil, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, visitor
W = visitor.WORK if not visitor.WORK.endswith("..") else os.path.realpath(visitor.WORK); os.chdir(W); STEPS = ["depths", "points", "fill", "tone", "views", "fit", "join", "ground", "around", "pack", "app", "check"]
DEFAULTS = dict(
    model=None,            # the trained model the live scene came from (else the scene's build.ply, else sites_msplat/<site>/<site>.ply)
    gains=None,            # photo_gains.py's file (else <the photos' folder>/gains.json, if there is one)
    photos=None,           # a list of the photos to use (else <folder>/own_photos.txt or keep_checked.txt, if there is one: photos whose place was checked)
    without=[],            # photos to leave out: people in the way, another light, the drone's landing
    away=45, depth=45,     # photos taken this far from the middle count, and what they show this far from them
    beyond=95,             # and those taken up to this far from it that look at it: often the only ones that show the backs of things. At Pirca 1 of Caleta Ardiles they were 44 of 127 photos, and without them the boat's hull, the deck's front and a pirca's outer wall dissolved on the sides facing the beach (27 Dec 2026). 0: without
    radius=None,           # how far out the ground is made anew (else as far as the photos cover it, 14 to 32)
    fine=.024, fine_to=5, slope=.0016, loose="", mix="",       # the points' spacing: .024 m within 5 m of the middle, and .0016 more each metre; `mix`: near_mix.py's options, for plants on a wide plain
    also="",               # another file of measured points (the shore's, shore/<scene>/f.npz): where the photos' near depths have none, its points go in, made finer (near_join_points.py). With it `radius` can be larger than what the near depths cover. For a pirca on a crest whose slopes were measured to 18 m only (the second Pirca Las Locitas: the ring from 16 to 24 m was coarser than in the live scene)
    plants="",             # near_plants.py's options: more points on bushes and other rough places, which the smooth-surface measuring leaves thin (None: without)
    most=0,                # the most views a training may have (near_pick.py takes the most useful ones): it holds them all in memory, 20 MB each; 420 of 835 lost nothing. 0: all of them. A patch has its own, in its "views": --most 420
    eyes=48,               # views from where visitors stand (near_eyes.py): they have no picture and teach one thing, that nothing shines through a measured surface
    whole=18, share=.35, far=40, steps=None, budget=1_900_000, thin=1.5, light_steps=None, light_budget=945_000,
    # (steps, light_steps: by themselves 9 and 7 a view, never under 3000 and 2400)
    hollows=[],            # pits, wells and ravines, "e,n,r,z": the photos' depth isn't to be trusted there below the height z, so the old model's splats may stay
    few="",                # near_mono.py's options: gaps in the measured ground that a few photos show from too far apart for the matching, measured with the depth model's help before the training (None: they stay gaps)
    unseen="",             # near_unseen.py's options: strips that no photo sees are closed with invented ground (None: they stay open)
    keep="",               # the same for near_graft.py ("e,n,r,z;..."): new splats stay there although nothing was measured
    graft="", comb="", sink="", rim="", mend="",       # more options for near_graft.py, near_comb.py, near_sink.py, near_rim.py, near_mend.py
    ghosts=None,           # near_ghost.py's options once its list was looked at ("" = all go, "--skip 1" = not that one); None: only listed
    dark=[],               # near_dark.py's options, [full, light], one pair for each hollow
    patches=[],            # places farther out, trained by themselves (a ravine, its walls): see "meteorito". mid, radius, points (near_seeds.py), fill (near_fill.py; without it only what was measured), above (points lower than this height are water), hollow, views (near_tiles.py),
                           # fit (not needed where nobody comes within 30 m), light_fit, thin, rim (near_rim.py), graft. The photos round it must have their depth: raise `away` (the pit's ravine stayed half made because those that see its walls stand 45 to 66 m from the middle)
    old="",                # near_better.py's options: where the live model is nearer to the photos than the new one it stays (cloth, black hollows: what can't be measured). By itself what differs clearly; "--take 1,2": those of its list; None: nothing
    plain=False,           # True: the scene stays drawn plain (`plainBlur`), because only a patch of an older model was made anew (El aguilucho's hill). Without it new versions are drawn faded, as near_fit.py's splats need it
    tree=False,            # True: a scene whose live version has far more than two million splats (a wide, detailed one) isn't brought down to two; its file for computers gets a level-of-detail tree
    total=None, light_total=None)          # splats before gaps are closed and hollows lined (else what leaves room for those)
V = "tools/ext/msplat/.venv2/bin/python"; U = "tools/uvp.sh"; A = "env2/app"
PEOPLE = "uv run -q --offline --no-project --python 3.12 --with torch --with torchvision --with numpy --with pillow python tools/near_people.py"


def cover(points, most=32, cell=.1, least=.7):
    """How far out the ground was measured (near_seeds.py's strict points): to the last ring of 2 m, from the middle on, of which at least 70% lies within a metre of a measured point; near_fill.py can close such gaps. Never less than
    14 m. And the shares. (Counting measured ground alone, a fifth a ring was enough at Pirca 3 of Caleta Ardiles, where the gaps are small and everywhere; on Ña María's ridge the same rule went out to 24 m over ground nobody
    had measured, and made a smeared ring of it.)"""
    from scipy.ndimage import distance_transform_edt
    p = np.load(points)["p"]; B = most + 2; n = int(2 * B / cell); q = np.floor((p[:, :2] + B) / cell).astype(int); q = q[((q >= 0) & (q < n)).all(1)]; m = np.zeros((n, n), bool); m[q[:, 0], q[:, 1]] = True; near = distance_transform_edt(~m) * cell < 1
    x = (np.arange(n) + .5) * cell - B; d = np.hypot(*np.meshgrid(x, x, indexing="ij")); out = {q: near[(d >= q - 2) & (d < q)].mean() for q in range(6, most + 1, 2)}; far = 6
    for q, c in out.items():
        if c < least: break
        far = q
    return max(far, 14), out


def hollows(points, reach, deep=1.5, cell=.5):
    """Places far under the ground round them: where to look for pits, wells and ravines. (e, n, how far across / 2, the height of the rim less 1.2)"""
    from scipy import ndimage as ni
    p = np.load(points)["p"]; n = int(2 * reach / cell); q = np.floor((p[:, :2] + reach) / cell).astype(int); ok = ((q >= 0) & (q < n)).all(1); q, z = q[ok], p[ok, 2]; g = np.full((n, n), np.nan); o = np.argsort(-z); g[q[o, 0], q[o, 1]] = z[o]          # (the lowest point of each cell)
    g = g[tuple(ni.distance_transform_edt(np.isnan(g), return_distances=False, return_indices=True))]; g = ni.median_filter(g, 3); rim = ni.grey_closing(g, footprint=np.hypot(*np.mgrid[-12:13, -12:13]) <= 12); lab, m = ni.label(rim - g > deep); L = []
    for i in range(1, m + 1):
        k = np.argwhere(lab == i)
        if len(k) * cell ** 2 < 4: continue
        c = (k.mean(0) + .5) * cell - reach; L.append((round(float(c[0]), 1), round(float(c[1]), 1), round(float(np.sqrt(len(k) / np.pi) * cell + 2), 1), round(float(np.median(rim[lab == i])) - 1.2, 1), round(float((rim - g)[lab == i].max()), 1)))
    return L


def beyond(scene, splats, away, most, radius=20, least=.3):
    """The photos taken between `away` and `most` metres from the middle that look at the ground round it: at least that share of it lies within their frame."""
    c = np.load(f"env2/{scene}/cameras.npz", allow_pickle=True); h = np.hypot(c["C"][:, 0], c["C"][:, 1]); far = np.flatnonzero((h >= away) & (h < most)); g = visitor.load(scene, splats)["enu"]; g = g[np.hypot(g[:, 0], g[:, 1]) < radius]; g = g[np.random.default_rng(0).permutation(len(g))[:4000]]; L = []
    for i in far: q = (g - c["C"][i]) @ np.asarray(c["R"][i], float).T; z = np.maximum(q[:, 2], 1e-3); ok = (q[:, 2] > 1) & (np.abs(q[:, 0] / z * float(c["F"])) < int(c["W"]) / 2) & (np.abs(q[:, 1] / z * float(c["F"])) < int(c["H"]) / 2); ok.mean() >= least and L.append(str(c["names"][i])[:-4])
    return L


def showing(scene, splats, places, least=.06):
    """The photos that show one of the places (a patch's mid and radius): at least that share of what the live scene has there lies within their frame. A patch alone needs no other photo's depth (El Aguilucho's ridge, 28 Dec 2026: 54 of 157 don't show it)."""
    c = np.load(f"env2/{scene}/cameras.npz", allow_pickle=True); e = visitor.load(scene, splats)["enu"]; L = set()
    for p in places:
        m = np.array([float(v) for v in p["mid"].split(",")]); g = e[np.hypot(e[:, 0] - m[0], e[:, 1] - m[1]) < p["radius"]]; g = g[np.random.default_rng(0).permutation(len(g))[:4000]]
        for i in range(len(c["C"])): q = (g - c["C"][i]) @ np.asarray(c["R"][i], float).T; z = np.maximum(q[:, 2], 1e-3); ok = (q[:, 2] > 1) & (np.abs(q[:, 0] / z * float(c["F"])) < int(c["W"]) / 2) & (np.abs(q[:, 1] / z * float(c["F"])) < int(c["H"]) / 2); ok.mean() >= least and L.add(str(c["names"][i]))
    return L


def ceiling(tiles):          # GB for a training: the splats and 12 MB a view, more while they are read in (102 photos make 576 views at Ña María: 11 GB were not enough)
    try: return min(max(11, math.ceil(8 + .02 * len(np.load(f"{tiles}/views.npz")["f"]))), 24)
    except OSError: return 11


RANK = os.environ.get("RANK")


class Run:
    def __init__(s, dry): s.dry = dry; s.t0 = time.time()
    def say(s, t): print(f"[{time.strftime('%H:%M')}] {t}", flush=True)
    turns = os.path.join(os.environ.get("TMPDIR", "/tmp"), "pircas_capped.turns")          # a file for each process that waits for tools/capped.sh (near/far/wait.sh does the same): who has waited longest goes first. (Before, a driver with many steps started its next one at once and another waited for an hour.) With FIRST=1 before the command its steps go before everyone else's: the scene someone is waiting for. RANK=1, RANK=2, ... : several scenes one after the other, the first one's steps before the second one's; such a driver keeps its place between its steps, so no long training of a later one slips in (29 Dec 2026: five drivers taking turns all crept forward together, and none got finished)
    def leave(s):
        try: os.remove(os.path.join(s.turns, str(os.getpid())))
        except OSError: pass

    def turn(s):
        os.makedirs(s.turns, exist_ok=True); me = os.path.join(s.turns, str(os.getpid())); os.path.exists(me) or open(me, "w").close(); os.environ.get("FIRST") and os.utime(me, (1, 1)); RANK and not os.environ.get("FIRST") and os.utime(me, (86400 * (2 + int(RANK)),) * 2); mine = os.stat(me).st_mtime_ns
        for f in os.listdir(s.turns):
            if f == str(os.getpid()) or not f.isdigit(): continue
            try: os.kill(int(f), 0); older = os.stat(os.path.join(s.turns, f)).st_mtime_ns < mine
            except ProcessLookupError: os.path.exists(os.path.join(s.turns, f)) and os.remove(os.path.join(s.turns, f)); continue
            except OSError: continue
            if older: return False
        return True

    quiet = set("sky_land sea_land shore_mask shore_points shore_known shore_close shore_press near_thin near_level shore_lone sea_people open_face/find shore_carve shore_water shore_foam land_patch ground_glare plain_grain near_wash shore_stamp near_better near_plug shore_spare shore_preview shore_crest near_tone".split())          # only the processor and up to 9 GB, measured on 27 and 28 Dec 2026: with LIGHT=1 before the command these steps don't wait for the queue but run beside it, one at a time (near/far/light.sh). Training, thinning, depths and detectors never do

    def __call__(s, cmd, show=3, log=None, gb=0, must=True):
        """Runs a command; with gb, alone and with that ceiling on its memory (tools/capped.sh), waiting while another one goes on or too little is free."""
        light = bool(gb and os.environ.get("LIGHT") and any(f"tools/{n}.py" in cmd for n in s.quiet)); whole = lambda: f"bash near/far/light.sh {gb} {cmd}" if light else f"tools/capped.sh {gb} caffeinate -i -s {cmd}" if gb else cmd
        full = whole()
        if s.dry: print("  " + full + (f" > {log}" if log else "")); return ""
        t = time.time(); tries = told = 0
        while True:
            if gb and time.time() - t > 14 * 3600 and not tries: s.leave(); sys.exit("waited fourteen hours for a turn or for memory")
            if gb and not light and not s.turn():
                if not told: s.say("waiting: another one is first"); told = 1
                time.sleep(5); continue
            r = subprocess.run(["bash", "-o", "pipefail", "-c", full], capture_output=True, text=True, env={**{k: v for k, v in os.environ.items() if k != "NUMBA_NUM_THREADS"}, "NODE_NO_WARNINGS": "1"}); out = r.stdout + r.stderr
            if gb and r.returncode == 75:
                if told < 2: s.say("waiting: " + out.strip().splitlines()[-1]); told = 2
                if "GB free" in out: s.leave()          # (short of memory: a smaller one may go first)
                time.sleep(10); continue
            if gb and r.returncode == 137 and "it uses" in out and gb < 24: gb = min(int(gb * 1.3) + 1, 24); full = whole(); s.say(f"it wants more memory than it was given: again with {gb} GB"); continue          # (waiting changes nothing about that)
            if gb and r.returncode == 137 and tries < 2: tries += 1; s.say("stopped for memory, once more in a minute: " + next((l for l in out.splitlines() if "STOPPED" in l), "")); time.sleep(60); continue
            break
        if not RANK: s.leave()
        if log: open(log, "w").write(out)
        lines = [l for l in out.splitlines() if l.strip() and "Warning" not in l and not l.startswith("WARNING")]; print("\n".join("    " + l[:400] for l in lines[-show:]), flush=True)
        if r.returncode and must: print("\n".join(lines[-15:])); sys.exit(f"FAILED ({r.returncode}): {full}")
        if gb: print(f"    ({time.time() - t:.0f} s)", flush=True)
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--new", required=True); ap.add_argument("--live"); ap.add_argument("--land"); ap.add_argument("--from", dest="first", default=STEPS[0], choices=STEPS); ap.add_argument("--to", default=STEPS[-1], choices=STEPS)
    ap.add_argument("--looked", action="store_true", help="people.jpg was looked at"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--patches-only", action="store_true", help="points, fill, views and fit for the patches alone: the main area's are there already"); ap.add_argument("--patch", type=int, action="append", default=[], help="with --patches-only: this one alone (1, 2, ...)"); ap.add_argument("--whole", action="store_true", help="the near ground alone, unthinned, under the name given: far_ground.py is started by hand afterwards (--live and --land this version)"); ap.add_argument("--near-only", metavar="WHY", help="leave the surroundings as they are in the live scene, and say why (its far hills are splats already). Without it every scene gets them, in the step `around`"); ap.add_argument("--app", help="an app folder to put the new version into, for looking at it"); a = ap.parse_args()
    import scene_check
    final, far = a.new, not a.whole and not a.near_only          # (the owner's rule since 29 Dec 2026, after Ña María's painted hills: every new or reprocessed scene gets its surroundings, too, and they are looked at)
    if far: a.new += "w"; a.whole = True          # (unthinned; far_ground.py builds on it and thins the scene once, at its end)
    if far and STEPS.index(a.first) > STEPS.index("around"): sys.exit("pack, app and check come with the surroundings: tools/far_ground.py --from pack; or say why this scene doesn't need them: --near-only \"...\"")
    s = a.scene; cfg = json.load(open("scenes.json"))[s]; site = visitor.site(s); own = cfg.get("near", {}); odd = set(own) - set(DEFAULTS) - {"note"}; q = {**DEFAULTS, **own}; run = Run(a.dry); now = scene_check.versions(scene_check.deployed(), site)
    if odd: sys.exit(f"scenes.json, {s}, near: no such setting: {', '.join(odd)}")
    live, land = a.live or now[0], a.land or now[1]; N = f"near/{site}"; os.makedirs(N, exist_ok=True); do = lambda k: STEPS.index(a.first) <= STEPS.index(k) <= STEPS.index(a.to); LIVE = f"{A}/{site}_land_{live}.splat"; NEW = f"{A}/{site}_land_{a.new}"
    if not live or not os.path.exists(LIVE): sys.exit(f"no live version of {site} to start from ({LIVE}): make its surroundings first (tools/surround_all.sh)")
    if a.near_only: run.say(f"the surroundings stay as they are: {a.near_only}")
    if a.new in (live, land) or final in (live, now[0], now[1]): sys.exit(f"{a.new} is live: new files need a new name (visitors' browsers keep the old ones for a year)")
    folder = next((f for f in (cfg.get("lens"), cfg.get("source")) if f and os.path.isdir(f) and "/" not in f), None); first = lambda *f: next((x for x in f if x and os.path.exists(x)), None)
    model = q["model"] or (cfg.get("build") or {}).get("ply") or f"sites_msplat/{site}/{site}.ply"; gains = first(q["gains"], f"{folder}/gains.json"); photos = first(q["photos"], f"{folder}/own_photos.txt", f"{folder}/keep_checked.txt"); G = f" --gains {gains}" if gains else ""; K = f" --keep {photos}" if photos else ""
    names = [n if n.endswith(".JPG") else f"DJI_{n}.JPG" for n in q["without"]]; NOT = f" --not {','.join(names)}" if names else ""; DROP = f" --drop {','.join(names)}" if names else ""; space = f"--fine {q['fine']} --fine-to {q['fine_to']} --slope {q['slope']}"; P = [dict({"light_fit": "--steps 2200 --budget 200000", "graft": f"--mid={p['mid']} --radius {p['radius'] - 1} --near .12 --room 1.2", **p}, k=f"{N}/p{i}", pts=f"{N}/p{i}_{'f5' if 'fill' in p else 's3'}.npz") for i, p in enumerate(q["patches"], 1)]
    around = visitor.limits(s)["around"]
    for p in P: p["far"] = float(np.hypot(*map(float, p["mid"].split(","))) - p["radius"] - around) > 30          # (nobody comes nearer than 30 m: the lighter training serves every visitor, and near_keep.py leaves it whole. El Meteorito's headland was cut to a quarter of its small discs and looked like the painted ground behind them)
    Q = [p for i, p in enumerate(P, 1) if (not a.patch or i in a.patch) and not p["points"].startswith("carried")]          # (those worked on until `fit`; joining needs them all. "points": "carried from ...": near/two/carry.sh puts that patch's splats and points there, from the scene next door)
    if not os.path.exists(model): sys.exit(f"no trained model at {model}")
    run.say(f"{site}: live {live} on the painted ground {land} -> {a.new}; model {model}; exposure {gains or 'not measured: near_tone.py alone'}; photos {photos or 'all of them'}")
    R = q["radius"]
    if do("fit") and not do("fill") and not a.dry:          # (people are found in the views, which come after the points: so once they are known the points are made again without them. Two who stood still at Pircas de Amaro were measured like rock)
        T = [t for t in [f"{N}/t"] + [f"{p['k']}_t" for p in P] if os.path.exists(f"{t}/people.txt")]; who = f"env2/{s}/near_people.json"
        if T: run(f"{U} tools/near_nobody.py {s} {' '.join(T)}", 1)
        old = [f for f in ([f"{N}/s3.npz"] if not a.patches_only else []) + [f"{p['k']}_s3.npz" for p in Q] if os.path.exists(f) and os.path.exists(who) and os.path.getmtime(f) < os.path.getmtime(who)]
        if old: run.say("the points were made before it was known where people stood: once more, without them"); steps = do; do = lambda k: k in ("points", "fill") or steps(k)
    more = beyond(s, LIVE, q["away"], q["beyond"]) if q["beyond"] > q["away"] and (do("depths") or do("points")) else []
    shown = showing(s, LIVE, Q) if a.patches_only and Q and (do("depths") or do("points")) else None          # (a patch alone: only the photos that show it)
    if do("depths") and shown is not None:
        few = sorted(n for n in shown if not os.path.exists(f"env2/{s}/near_a/{n}.npz")); run.say(f"depths: {len(shown)} photos show the patch, {len(few)} of them without one yet"); more = []
        if few: run(f"NEAR={q['depth']} ONLY={','.join(n[4:8] for n in few)} tools/near_stereo.sh {s}:{q['away']}", 4)
    elif do("depths"):
        run.say("depths"); run(f"NEAR={q['depth']} tools/near_stereo.sh {s}:{q['away']}", 4); lack = [n for n in more if not os.path.exists(f"env2/{s}/near_a/{n}.npz")]
        if more: run.say(f"{len(more)} photos from {q['away']} to {q['beyond']} m away look at it, too" + (f"; {len(lack)} of them without a depth yet" if lack else ""))
        if lack: run(f"NEAR={q['beyond'] + 30} ONLY={','.join(n[4:8] for n in lack)} tools/near_stereo.sh {s}:{q['beyond']}", 4)
    if do("points") and not a.dry:          # (a run stopped for memory once left 78 of 102 photos without a depth, and all that followed was made from the rest)
        z = np.load(f"env2/{s}/cameras.npz", allow_pickle=True); want = {str(n) for n, c in zip(z["names"], z["C"]) if np.hypot(c[0], c[1]) < q["away"]} | {f"{n}.JPG" for n in more}; alone = set(open(f"env2/{s}/near_alone.txt").read().split()) if os.path.exists(f"env2/{s}/near_alone.txt") else set(); lack = want - {f[:-4] for f in os.listdir(f"env2/{s}/near_a")} - alone; run.say(f"photos with a depth of the near ground: {len(want) - len(lack) - len(want & alone)} of {len(want)}" + (f"; {', '.join(sorted(want & alone))}: no other photo shows the same from beside it" if want & alone else ""))
        if shown is not None: lack &= shown
        if lack: sys.exit(f"{len(lack)} photos have none: run again --from depths")
    if do("points"):
        run.say("points"); o = f"--reach {(R or 32) + 6} "
        if not a.patches_only: run(f"{U} tools/near_seeds.py {s} {N}/s3.npz {o}{space}{G}{NOT}", 2, f"{N}/s3.log", 12); run(f"{U} tools/near_seeds.py {s} {N}/s1.npz {o}{q['loose'] or space} --agree 1{G}{NOT}", 2, f"{N}/s1.log", 12)
        for p in Q:
            for f, more in (("s3", ""), ("s1", " --agree 1")) if "fill" in p else (("s3", ""),): run(f"{U} tools/near_seeds.py {s} {p['k']}_{f}.npz --mid={p['mid']} {p['points']}{more}{G}{NOT}", 2, None, 12)
    if not R:
        if os.path.exists(f"{N}/s3.npz"): R, c = cover(f"{N}/s3.npz"); run.say(f"ground within a metre of a measured point, by distance: " + " ".join(f"{k} m {v:.0%}" for k, v in c.items()) + f" -> made anew out to {R} m")
        else: R = 32
    if not a.dry: f = f"{N}/made.json"; m = json.load(open(f)) if os.path.exists(f) else {}; m[a.new] = R; json.dump(m, open(f, "w"))          # (far_ground.py goes by it: its rocks begin where this ends)
    mid = q["mix"]; bare = pts = f"{N}/{'m' if mid else 'f5'}.npz"
    if q["plants"] is not None and (os.path.exists(f"{N}/pl.npz") or (do("fill") and not a.patches_only)): pts = f"{N}/pl.npz"          # (with the plants' own points; trainings from before 26 Dec 2026, 20:30, have none)
    held, pts = pts, f"{N}/b.npz" if os.path.exists(f"{N}/b.npz") or (do("fill") and not a.patches_only) else pts          # (and with what was behind people; none before 27 Dec 2026)
    if do("fill"):
        run.say("fill"); f = f"env2/{s}/surface.npz"; z = np.load(f) if os.path.exists(f) else None
        if z is not None and not os.path.isdir(f"env2/{s}/shore_mask") and z["sea_mask"][z["r"] < R + 10].mean(1).max(initial=0) > .003: run.say("water within the near ground's reach: first which pixels show it"); run(f"{U} tools/shore_mask.py {s}", 2, None, 12)          # (near_fill.py draws no beach up over the wash of the waves then)
        if not a.patches_only: run(f"{U} tools/near_fill.py {s} {N}/s3.npz {N}/s1.npz {N}/f2.npz --reach {R} {space}{G}", 4, None, 12); run(f"{U} tools/near_close.py {N}/f2.npz {N}/f5.npz --reach {R - .5} --pic {N}/close.png", 1)
        if mid and not a.patches_only: run(f"{U} tools/near_mix.py {N}/f5.npz {N}/f5.npz {bare} {mid}", 1)
        if held != bare and not a.patches_only: run(f"{U} tools/near_plants.py {s} {bare} {held} --reach {R} {space}{G}{NOT} {q['plants']}", 2, None, 12)
        if not a.patches_only: run(f"{U} tools/near_behind.py {s} {held} {pts} --reach {R + 2} --pic {N}/behind.jpg", 1)
        if not a.patches_only and q["also"]: run(f"{U} tools/near_join_points.py {pts} {q['also']} {pts} --radius {R + 1} --fine {q['fine'] + q['slope'] * max(R - q['fine_to'], 0):.3f}", 1)
        if not a.patches_only and q["few"] is not None:          # (ground that only few photos show, from places too far apart for the matching: their shapes from the depth model, tied to what is measured and matched photo by photo)
            no = f" --not='{';'.join(q['hollows'])}'" if q["hollows"] else ""; run(f"{U} tools/near_unseen.py {s} {pts} --look --radius {R} --list {N}/few.txt{no}", 2, None, 5); L_ = open(f"{N}/few.txt").read().strip() if os.path.exists(f"{N}/few.txt") and not a.dry else ""
            if not L_ and os.path.exists(f"{N}/b_before_few.npz") and not a.dry: os.remove(f"{N}/b_before_few.npz")
            if L_: run.say(f"photos show some of that, but too few and too far apart for the matching: {L_}"); run(f"tools/mono_photos.sh {s} {L_}", 1, None, 10); run(f"{U} tools/near_mono.py {s} {pts} {N}/few.npz --photos {L_} --radius {R} --pic {N}/few {q['few']}", 3, None, 5); shutil.copy2(pts, f"{N}/b_before_few.npz"); run(f"{U} tools/near_join_points.py {N}/b_before_few.npz {N}/few.npz {pts} --radius {R + 1} --fine .04", 1); run.say(f"LOOK at {N}/few/*.jpg: photo and what was matched (blue; green: measured before), distance and shape, moves and likeness. Bands or steps in the shape are wrong")
        for p in Q:
            if "fill" not in p: continue
            k = p["k"]; m = re.search(r"--fine \S+(?: --fine-to \S+)?(?: --slope \S+)?", p["points"]).group(0); run(f"{U} tools/near_fill.py {s} {k}_s3.npz {k}_s1.npz {k}_f2.npz --mid={p['mid']} --reach {p['radius']} {m} {p['fill']}{G}", 4, None, 12); run(f"{U} tools/near_close.py {k}_f2.npz {k}_f5.npz --mid={p['mid']} --reach {p['radius'] - .5} --pic {k}_close.png" + (f" --above={p['above']}" if "above" in p else ""), 2)
        if not a.dry and not a.patches_only:
            h = hollows(f"{N}/f5.npz", R)
            if h: run.say("LOOK hollows (east, north, half width, height below which it's the hollow; how deep): " + "; ".join(",".join(map(str, x[:4])) + f" ({x[4]} m)" for x in h) + (" -> pits, wells and ravines belong in the scene's near.hollows" if not q["hollows"] else ""))
    if do("tone"):
        run.say("the photos evened out")
        if not a.patches_only: run(f"{U} tools/near_tone.py {s} {N}/s3.npz {N}/tone.npz{G} --like {LIVE}{DROP}", 4)
        for p in Q: run(f"{U} tools/near_tone.py {s} {p['k']}_s3.npz {p['k']}_tone.npz{G} --like {LIVE}{DROP} --reach {np.hypot(*map(float, p['mid'].split(','))) + p['radius'] + 2:.0f}", 4)
    if do("views"):
        run.say("views"); o = f"{K}{G}{DROP}"
        T = [(pts if q["also"] or os.path.exists(f"{N}/b_before_few.npz") else f"{N}/s3.npz", f"{N}/t", f"--radius {R} --far {max(q['far'], q['beyond'])} --whole {q['whole']} --share {q['share']} --tone {N}/tone.npz" + (f" --most {q['most']}" if q["most"] else ""))] + [(p["pts"], f"{p['k']}_t", f"--mid={p['mid']} {p['views']} --tone {p['k']}_tone.npz") for p in Q]
        for x, t, w in T[a.patches_only:]: run(f"{V} tools/near_tiles.py {s} {x} {t} {w}{o}", 3, None, 10); run(f"{PEOPLE} {t}", 12, f"{N}/people_{os.path.basename(t)}.txt", 10); i_ = [k for _, k, _ in T].index(t); run(f"{U} tools/near_people_far.py {s} {t} --land {land} --radius {R if i_ == 0 else P[P.index(Q[i_ - 1])]['radius']}" + (f" --mid={Q[i_ - 1]['mid']}" if i_ else ""), 2)
        if not a.looked and not a.dry: sys.exit(f"LOOK at {', '.join(t + '/people.jpg' for _, t, _ in T[a.patches_only:])}: views with a person, an animal or a car are left out. A rock, a hut or a wall taken for one? Take its lines out of people.txt. Then: --from fit --looked")
    if do("fit"):
        views_ = len(np.load(f"{N}/t/views.npz")["f"]) if os.path.exists(f"{N}/t/views.npz") else 0; n_steps = q["steps"] or min(max(3000, 9 * views_), 5000); n_light = q["light_steps"] or min(max(2400, 7 * views_), 4000)
        run.say("fit"); H = "".join(f" --hollow={h}" for h in q["hollows"])
        hung = f" --cloth {N}/cloth.npz" if os.path.exists(f"{N}/cloth.npz") else ""          # (a tent's cloth, found by `join` the first time)
        if not a.patches_only: run(f"{V} tools/near_old.py {s} {model} {N}/t {pts} {N}/o.npz --radius {R}{H}", 2); run(f"{V} tools/near_eyes.py {s} {pts} {N}/t --splats {LIVE} --land {land} --radius {R} --n {q['eyes']}", 1); run(f"{V} tools/near_fit.py {s} {N}/t {pts} {model} {N}/x.splat --radius {R} --inner {N}/o.npz --steps {n_steps} --budget {q['budget']}{hung}", 2, f"{N}/x.log", ceiling(f"{N}/t"))
        if not a.patches_only: run(f"{U} tools/near_thin.py {pts} {N}/l.npz {q['thin']}", 1); run(f"{V} tools/near_fit.py {s} {N}/t {N}/l.npz {model} {N}/xl.splat --radius {R} --inner {N}/o.npz --steps {n_light} --budget {q['light_budget']}{hung}", 2, f"{N}/xl.log", ceiling(f"{N}/t"))
        for p in Q:
            k, w = p["k"], f"--mid={p['mid']} --radius {p['radius']}"; run(f"{V} tools/near_old.py {s} {model} {k}_t {p['pts']} {k}_o.npz {w}" + (f" --hollow={p['hollow']}" if p.get("hollow") else ""), 2); run(f"{V} tools/near_eyes.py {s} {p['pts']} {k}_t --splats {LIVE} --land {land} {w} --n {q['eyes']}", 1)
            if not p["far"]: run(f"{V} tools/near_fit.py {s} {k}_t {p['pts']} {model} {k}_x.splat {w} --inner {k}_o.npz {p['fit']}", 2, f"{k}_x.log", ceiling(f"{k}_t"))
            run(f"{U} tools/near_thin.py {p['pts']} {k}_l.npz {p.get('thin', 1.6)}", 1); run(f"{V} tools/near_fit.py {s} {k}_t {k}_l.npz {model} {k}_xl.splat {w} --inner {k}_o.npz {p['light_fit']}", 2, f"{k}_xl.log", ceiling(f"{k}_t"))
    room = 50_000 if q["dark"] else 0; total = q["total"] or (3_600_000 if q["tree"] else 1_940_000 - room); light_total = q["light_total"] or 955_000 - room // 2; total, light_total = (10 ** 8, 10 ** 8) if a.whole else (total, light_total); edge = R - 1; cut = f"--from {R - 1.5} --to {max(70, R + 38)}"
    reach = max([R + 0.] + [np.hypot(*map(float, p["mid"].split(","))) + p["radius"] for p in P])
    mid_ = lambda p: np.hypot(*map(float, p["mid"].split(","))); seen = max([48.] + [mid_(p) + p["radius"] + 1 for p in P if not p["far"]]); whole = (f" --to {seen:.0f} --px {.015 * seen / 48:.4f}" if seen > 48 else "") + (" --always='" + ";".join(f"{p['mid']},{p['radius'] - 1}" for p in P if p["far"]) + "'" if any(p["far"] for p in P) else "")
    if do("join"):
        run.say("join"); x, y = f"{N}/_a.splat", f"{N}/_b.splat"
        if q["ghosts"] is None: run(f"{U} tools/near_ghost.py {s} {N}/t {pts}", 12); run.say("the places above are where people stood in the photos: none is taken away now; `check` draws a picture of what is left there")
        full, thin = f"{N}/x.splat", f"{N}/xl.splat"; stays = q["old"] is not None and (a.dry or os.path.exists(f"{N}/t/views.npz")); pits = "".join(f"{';' if i_ else ''}{p['mid']},{p['radius']}" for i_, p in enumerate(p for p in P if not p["far"])); pits = f" --pits-at='{pits}'" if pits else ""; other_ = " --without='" + ";".join(f"{p['mid']},{p['radius']}" for p in P) + "'" if P else ""
        if pts.endswith("/b.npz"): run(f"{U} tools/near_stamp.py {s} {pts} {full} {N}/_xs.splat --also {thin} {N}/_xls.splat --pic {N}/stamp.jpg", 14); full, thin = f"{N}/_xs.splat", f"{N}/_xls.splat"          # (where people stood in every photo: finished splats from beside it)
        given, few_ = pts, f"{N}/l.npz"
        if q["unseen"] is not None and pts.endswith("/b.npz"):          # (strips no photo sees, the foot of a rock edge on the side the drone never flew: closed from rim to rim, then finished ground and rock from beside them on it)
            no = f" --not='{';'.join(q['hollows'])}'" if q["hollows"] else ""; out = run(f"{U} tools/near_unseen.py {s} {pts} {N}/u.npz --into {full} {N}/_xu.splat --also {thin} {N}/_xlu.splat --also-points {few_} {N}/ul.npz --radius {R} --land {land} --pic {N}/unseen.jpg{no} {q['unseen']}", 3)
            if a.dry or "no strip" not in out:
                run(f"{U} tools/shore_stamp.py {s} {N}/u.npz {N}/_xu.splat {N}/_xv.splat --also {N}/_xlu.splat {N}/_xlv.splat --near 0 --reach {R} --land {land}", 3, f"{N}/unseen.log", 9); full, thin, given, few_ = f"{N}/_xv.splat", f"{N}/_xlv.splat", f"{N}/u.npz", f"{N}/ul.npz"; run.say(f"LOOK at {N}/unseen.jpg: pink = closed with invented ground, because no photo shows it. A pit or a well among it? -> near.hollows. A place the photos do show? -> near.unseen, \"--not e,n,r\"")
        for f, pt, e, near, tot, px in ((full, given, "", .08, total, "_x.splat"), (thin, few_, "_light", .1, light_total, "_xl.splat")):
            f = thin if e else full; rim = lambda f: run(f"{U} tools/near_rim.py {s} {land} {f} {N}/_r.splat --radius {edge} {q['rim']}", 1); rim(f); run(f"{U} tools/near_comb.py {s} {land} {LIVE} {x} --even 99 --up 99 {cut} {q['comb']}", 1)
            graft = f"{U} tools/near_graft.py {s} {x} {N}/_r.splat {pt} {y} --radius {edge} --room 1.2 --near {near}" + (f" --keep={q['keep']}" if q["keep"] else "") + f" {q['graft']}"; at = y
            if stays and e == "":
                run(graft, 3); run(f"{U} tools/near_better.py {s} {LIVE} {y} {N}/t {N}/old.npz --radius {edge} --pic {N}/better.jpg{other_} {q['old']}{' --missing' if 'take' not in q['old'] else ''}", 4, f"{N}/better.log", 8); two = not a.dry and bool(np.load(f"{N}/old.npz")["again"])
                if two:
                    os.replace(f"{N}/old.npz", f"{N}/old1.npz"); knew = os.path.exists(f"{N}/cloth.npz") and os.path.getmtime(f"{N}/cloth.npz") < os.path.getmtime(f"{N}/x.splat"); run.say("something is missing in the new one (a cloth?): that first, whole, and its colour off the ground behind it; then compared once more")
                    run(f"{U} tools/near_bled.py {s} {given} {full} {N}/_xc.splat --cloth {N}/old1.npz --live {LIVE} --whole {N}/{'cloth_again' if knew else 'cloth'}.npz --also {thin},{N}/_xlc.splat --pic {N}/bled.jpg", 4); full, thin = f"{N}/_xc.splat", f"{N}/_xlc.splat"; rim(full); whole_ = f"{N}/{'cloth_again' if knew else 'cloth'}.npz"
                    run(graft + f" --spare-map {whole_}", 3); run(f"{U} tools/near_better.py {s} {LIVE} {y} {N}/t {N}/old.npz --radius {edge} --pic {N}/better.jpg{other_} {q['old']} --also {whole_}", 4, f"{N}/better.log", 8)
                    if not knew and len(np.load(whole_)["at"]): run.say(f"LOOK at {N}/bled.jpg: a cloth hangs there, and the training painted it onto what lies behind (before, after). Trained once more, `--from fit`, it knows ({N}/cloth.npz), and the ground behind is as crisp as the rest")
                run.say(f"LOOK at {N}/better.jpg: photo, live, new, where the live one is nearer to the photo. Taken by themselves: those that differ by 15 grey levels and more (near.old: other ones)")
            run(graft + (f" --spare-map {N}/old.npz" if stays else ""), 3)
            if q["ghosts"] is not None: run(f"{U} tools/near_ghost.py {s} {N}/t {pts} {q['ghosts']} --clear {at} {x}", 2); at, y = x, at
            for p in P:
                other = f"{N}/_c.splat" if at != f"{N}/_c.splat" else x; src = p["k"] + ("_xl.splat" if p["far"] else px)
                if "rim" in p: run(f"{U} tools/near_rim.py {s} {land} {src} {N}/_r.splat --mid={p['mid']} --radius {p['radius'] - 1} {p['rim']}", 1); src = f"{N}/_r.splat"
                run(f"{U} tools/near_graft.py {s} {at} {src} {p['k'] + '_l.npz' if e or p['far'] else p['pts']} {other} {p['graft']}", 2); at = other
            run(f"{U} tools/near_keep.py {s} {at} {N}/_d.splat --total {tot} --land {land} --far {max(70, reach + 2):.0f}{whole}{pits} --pic {N}/thin{e}.jpg", 14, None, 10); run(f"{U} tools/near_mend.py {s} {N}/_d.splat {N}/z{e}.splat --radius {edge} {q['mend']}", 1); x, y = f"{N}/_a.splat", f"{N}/_b.splat"
        for f in ("a", "b", "c", "d", "r", "xs", "xls", "xu", "xlu", "xv", "xlv", "xc", "xlc"):
            if os.path.exists(f"{N}/_{f}.splat") and not a.dry: os.remove(f"{N}/_{f}.splat")
    if do("ground"):
        run.say("painted ground"); run(f"{U} tools/near_sink.py {s} {N}/z.splat {land} {a.new} --to {edge} --lift {q['sink']}", 2); run(f"{U} tools/near_middle.py {s} {N}/z.splat {land} {a.new} --pic {N}/middle.jpg", 1)
        for k, e in enumerate(("", "_light")):
            run(f"{U} tools/near_under.py {s} {N}/z{e}.splat {a.new} {N}/under{e}.jpg --to {reach:.0f}", 2); at = f"{N}/z{e}.splat"
            for i, d in enumerate(q["dark"]): to = f"{N}/_k{i}.splat"; run(f"{U} tools/near_dark.py {s} {at} {a.new} {to} {d[k]}", 1); at = to
            if a.dry: print(f"  cp {at} {NEW}{e}.splat"); continue
            shutil.copyfile(at, f"{NEW}{e}.splat"); n = os.path.getsize(f"{NEW}{e}.splat") // 32; run.say(f"{os.path.basename(NEW)}{e}: {n:,} splats")
            for i in range(len(q["dark"])): os.remove(f"{N}/_k{i}.splat")
            if not a.whole and n > (1_000_000 if e else 4_000_000 if q["tree"] else 2_000_000): sys.exit("TOO MANY: set near." + ("light_total" if e else "total") + " lower and run again --from join")
        run(f"{U} tools/near_bright.py {s} {LIVE} {NEW}.splat --to {NEW}.splat,{NEW}_light.splat --middle {NEW}_middle.webp --least .3 --pic {N}/bright.jpg", 6)
        for e in ("", "_light"): run(f"{U} tools/near_crumbs.py {s} {NEW}{e}.splat {NEW}{e}.splat --tiles {N}/t --pic {N}/near_crumbs{e}.jpg", 1, None, 8)          # what hangs free in the air, and isn't in the photos
        run(f"{U} tools/light_crumbs.py {s} {NEW}.splat {NEW}_light.splat {NEW}_light.splat --land {a.new} --pic {N}/light_crumbs.jpg", 1, None, 6)          # what only the phone's file has, and hangs in the air
        for e in ("", "_light"):          # pale specks in dark rock faces: small holes, the live model as witness (needs the finished painted ground's version, for where visitors stand)
            most = "" if a.whole else ",1000000" if e else ",4000000" if q["tree"] else ",2000000"; run(f"{U} tools/near_plug.py {s} {LIVE} {NEW}{e}.splat {a.new} {N}/plug{e}.npz --pic {N}/plug{e}.jpg --add {NEW}{e}.splat,{NEW}{e}.splat{most}", 2, None, 11)
    if far and do("around"):
        cmd = f"{U} tools/far_ground.py {s} --new {final} --live {a.new} " + (f"--ground {a.new} --painted {land}" if a.land and a.land != now[1] else f"--land {a.new}") + (f" --app {a.app}" if a.app else ""); run.say("the surroundings: hills, cliffs, slopes and rocks from 25 to 450 m out as splats")
        if a.dry: print(f"  {cmd} --to preview\n  (LOOK at the pictures it names, then:)\n  {cmd} --from views")
        elif subprocess.run(["bash", "-c", cmd + " --to preview"]).returncode: sys.exit(f"FAILED in the surroundings: {cmd} --to preview")
        else: sys.exit(f"LOOK at shore/{s}/preview.jpg first, then sky_land.jpg, sea_land.jpg, wet.jpg, known.jpg there, and env2/{s}/people.jpg. Then the rest, to the finished scene and its checks:\n  {cmd} --from views")
    if do("pack") and not a.whole: run.say("the app's files"); run(f"TREE={int(bool(q['tree']))} bash near/pack3.sh {os.path.basename(NEW)}", 9)
    if do("app") and a.app and not far: run.say(f"into {a.app}"); run(f"python3 tools/near_app.py {a.app} {site} {os.path.basename(NEW)}", 6)
    if do("check") and not far:
        run.say("check"); run(f"{U} tools/scene_check.py {s} {a.new} --live {live} --land {a.new}", 14); left = f"checks/scene/{site}_people.jpg"; out = run(f"{U} tools/near_left.py {s} {N}/t {NEW}.splat {left}", 1)
        run(f"{U} tools/open_face/find.py {s}={a.new} --top 5", 6, None, 8, False); run.say(f"LOOK at checks/open_face/{s}_{a.new}.jpg: what visitors look through, the worst first. A hill's or rock's shaded side without splats: tools/open_face")          # (scene_check.py counts open ground, and a hill's side isn't ground: a visitor found El aguilucho's)
        votes = next((d for d in (f"env2/{s}_{os.path.basename(str(a.land or ''))}", f"env2/{s}_g1", f"env2/{s}") if os.path.exists(f"{d}/votes.npz")), None)
        if votes: run(f"{U} tools/land_hollows.py {s} {a.new} --votes {votes} --over {NEW}.splat --level --sure --to 130 --off .5 --least 4{f' --points shore/{s}/w.npz' if os.path.exists(f'shore/{s}/w.npz') else ''} --pic {N}/hollows.jpg --dry", 12, None, 5, False); run.say(f"LOOK at {N}/hollows.jpg: false dips of the painted ground (red; yellow: may be real); the same command without --dry and with --walls {N}/w fills them, then land_patch.py --fill for each strip that was a wall. far_ground.py does it by itself, first of all (level)")          # (first Ña María pirca, 29 Dec 2026: 135 m2 of them, up to 6 m deep)
        if os.path.exists(f"{N}/t/views.npz"): run(f"{U} tools/near_better.py {s} {LIVE} {NEW}.splat {N}/t {N}/worse.npz --radius {edge} --take none --pic {N}/worse.jpg", 4, None, 8); run.say(f"LOOK at {N}/worse.jpg: what is left where the live one is nearer to the photos")
        if "nobody" not in out: run.say(f"LOOK at {left}: people in the photos above, the model there below. A pale figure is a ghost: its number in near_ghost.py's list -> near.ghosts")
    run.say(f"done in {(time.time() - run.t0) / 60:.0f} min")

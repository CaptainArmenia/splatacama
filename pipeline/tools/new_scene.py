"""new_scene.py <site> <Name> [--label "Pirca X"] [--photos <folder>] [--clock -3] [--from photos] [--to app] [--dry] [--model <file.ply>] [--iters 30000] [--no-sea]
A place that has no scene yet, from its folder of photos to where the surroundings can start (tools/surround_all.sh). Run it from the pipeline's folder with plain python3. It stops where someone has to look, says what at, and prints the command to go on with.
<site>: the name in the app, in the files and in scenes.json (small letters and dashes: my-place). <Name>: the capture's folder, photos3/<Name> and <Name> (letters, digits and underscores: My_Place).

  photos    the photos under the names the tools expect: DJI_0001.JPG and on, links in photos3/<Name> (--photos: the folder they are in now, e.g. the card's copy; without it photos3/<Name> is there already). All of one size, with time and GPS.
            Where they were taken and which way they look (layout.jpg), and their light in the order taken (light.json). STOPS: one place? one light? nobody in the way?
  cameras   where each photo was taken (tools/sfm.sh), the site in it (tools/analyze_scene.py) and which places are wrong (tools/pose_check.py -> <Name>/keep_checked.txt). STOPS: the photos left out, the plan with its 1 m grid
  frame     centre, size and north (tools/new_site_frame.py -> <Name>/frame.json)
  train     the first model, on every photo that passed (msplat; --iters for a quick try). Heavy: waits for its turn
  entry     the scene in scenes.json, with the sun's place from the photos' time (--clock: the camera's hours from UTC; DJI's Mini 2 was on Chile's time, the Mavic 3 on US Pacific)
  cut       what the surroundings start from: the model as a .splat (output/<site>_base.splat), without sky and sea (splat_nosky/), the shoreline (sea/; --no-sea: the place shows no open water), and its good part (actual/). About five minutes
  app       a first entry in the trial app (TRIAL, else ~/repos/splatacama-surroundings) with the model alone. STOPS: build it, look at the model from all sides
Then it prints the commands for the surroundings and the near ground. A step that is done is done again when it is named with --from (cameras: goes on where it was stopped, unless the photos have changed); nothing of another scene is touched.
LIGHT=1 in front: the steps for the processor (cameras, cut) go beside the queue (near/far/light.sh), not through it."""
import argparse, csv, glob, io, json, os, re, shutil, subprocess, sys, time
W = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); os.chdir(W); STEPS = ["photos", "cameras", "frame", "train", "entry", "cut", "app"]
UVP = ["uv", "run", "-q", "--offline", "--no-project", "--python", "3.12", *sum((["--with", q] for q in ("pycolmap==4.2.0", "numpy", "scipy", "rasterio", "pillow", "numba", "plyfile")), []), "python"]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("site"); ap.add_argument("name"); ap.add_argument("--label"); ap.add_argument("--photos"); ap.add_argument("--clock", type=float); ap.add_argument("--from", dest="first", default="photos", choices=STEPS); ap.add_argument("--to", default="app", choices=STEPS)
ap.add_argument("--model"); ap.add_argument("--iters", type=int, default=30000); ap.add_argument("--no-sea", action="store_true"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", a.site): sys.exit("the site's name: small letters, digits and dashes")
if not re.fullmatch(r"[A-Za-z0-9_]+", a.name): sys.exit("the capture's name: letters, digits and underscores")
P, S, C = f"photos3/{a.name}", a.name, f"checks/new/{a.site}"; os.makedirs(C, exist_ok=True); TRIAL = os.path.expanduser(os.environ.get("TRIAL", "~/repos/splatacama-surroundings")); PLY = a.model or f"sites_msplat/{a.site}-new_first/{a.site}-new.ply"; again = " ".join([f"python3 tools/new_scene.py {a.site} {a.name}"] + [f'--label "{a.label}"'] * bool(a.label) + [f"--clock {a.clock:g}"] * (a.clock is not None) + [f"--model {a.model}"] * bool(a.model) + ["--no-sea"] * a.no_sea)
scenes = json.load(open("scenes.json"))
if a.site in scenes and scenes[a.site].get("source") != a.name: sys.exit(f"{a.site} is a scene already, made from {scenes[a.site].get('source')}")


def say(t): print(time.strftime("[%H:%M] ") + t, flush=True)


def run(cmd, log=None, show=4, heavy=0, env=None):          # shows the last lines of what a tool says; heavy: GB, waits for its turn
    cmd = [str(c) for c in cmd]; cmd = ["bash", "near/far/light.sh" if os.environ.get("LIGHT") and heavy <= 12 else "near/far/wait.sh", str(heavy), "caffeinate", "-i", *cmd] if heavy else cmd; print("  " + " ".join(q if re.fullmatch(r"[\w./=:,@%+-]+", q) else f"'{q}'" for q in cmd if q not in UVP or q == "python").replace("python tools/", "uvp tools/")[:300], flush=True)
    if a.dry: return ""
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, **(env or {})}); t = r.stdout + r.stderr
    if log: open(log, "w").write(t)
    lines = [q for q in t.splitlines() if q.strip() and "Warning" not in q]; print("\n".join("    " + q[:240] for q in (lines if show is None else lines[-show:] if show else [])), flush=True)
    if r.returncode: sys.exit(f"FAILED ({r.returncode}): {cmd[0]} ...; all it said: {log or 'above'}")
    return r.stdout


def stop(k, look):
    if a.dry: return
    nxt = STEPS[STEPS.index(k) + 1]
    print("\nLOOK, then go on:"); [print("  " + q) for q in look]
    if STEPS.index(a.to) > STEPS.index(k): print(f"  go on with:  {again} --from {nxt}"); sys.exit(0)


todo = STEPS[STEPS.index(a.first):STEPS.index(a.to) + 1]
if "photos" in todo:
    say("photos")
    if a.photos:
        src = os.path.expanduser(a.photos); F = sorted((q for q in glob.glob(f"{src}/*") if q.lower().endswith((".jpg", ".jpeg"))), key=lambda q: os.path.basename(q)); assert F, f"no JPG in {src}"
        if os.path.isdir(P) and os.listdir(P): sys.exit(f"{P} isn't empty: leave --photos out, or give the capture another name")
        short = [re.fullmatch(r"DJI_(\d{4})\.JPG", os.path.basename(q)) for q in F]; own = all(short) and len({q[1] for q in short}) == len(F); names = [os.path.basename(q) if own else f"DJI_{k + 1:04d}.JPG" for k, q in enumerate(F)]; print(f"  {len(F)} photos -> {P}, " + ("under their own names" if own else "numbered in the order of their names (names.json says which is which): the tools read the four digits as the photo's number"))
        if not a.dry:
            os.makedirs(P, exist_ok=True); [os.symlink(os.path.realpath(q), f"{P}/{n}") for q, n in zip(F, names)]; json.dump(dict(zip(names, map(os.path.realpath, F))), open(f"{C}/names.json", "w"), indent=1)
    have = sorted(os.listdir(P)) if os.path.isdir(P) else []; odd = [q for q in have if not re.fullmatch(r"DJI_\d{4}\.JPG", q)]
    if not a.dry:
        if len(have) < 20: sys.exit(f"{len(have)} photos in {P}: too few (50 are few, 100 to 180 usual)")
        if odd: sys.exit(f"names the tools can't read (they want DJI_0001.JPG): {odd[:5]}. Move the folder away and give it with --photos")
        rows = list(csv.DictReader(io.StringIO(subprocess.run(["exiftool", "-q", "-csv", "-n", "-ImageWidth", "-ImageHeight", "-GPSLatitude", "-GPSLongitude", "-DateTimeOriginal", "-Model", P], capture_output=True, text=True).stdout))); when = sorted(q.get("DateTimeOriginal", "") for q in rows)
        size, blind = {(q["ImageWidth"], q["ImageHeight"]) for q in rows}, [os.path.basename(q["SourceFile"]) for q in rows if abs(float(q.get("GPSLatitude") or 0)) < 1e-6]
        print(f"  {len(rows)} photos, {' and '.join('x'.join(q) for q in sorted(size))}, camera {', '.join(sorted({q.get('Model', '?') for q in rows}))}, {when[0]} to {when[-1]}; without GPS: {len(blind)} {' '.join(blind[:8])}")
        if len(size) > 1: sys.exit("photos of more than one size: keep one (surround_prep.py reads them as one lens)")
        if len(blind) > len(rows) / 2: sys.exit("most have no GPS: the scene would have neither scale nor north")
    run([*UVP, "tools/capture_layout.py", P, f"{C}/layout.jpg"], f"{C}/layout.log", 12); run([*UVP, "tools/capture_light.py", P, f"{C}/light.json"], f"{C}/light.log", 8)
    stop("photos", [f"{C}/layout.jpg: one place, looked at from all round? A second cluster is another place: take its photos out of {P}", "the runs of settings and jumps of brightness above: photos in another light print their outline on the ground", f"the photos themselves, small ({P}): people, cars, number plates, the drone's landing. Take out the ones with someone standing in front"])
if "cameras" in todo:
    say("camera places (half an hour for 150 photos; the processor only)")
    if not a.dry:          # from the start when it had come to its end, or when the photos are others now
        os.makedirs(S, exist_ok=True); now, was = "\n".join(sorted(os.listdir(P))), open(f"{S}/photos.txt").read() if os.path.exists(f"{S}/photos.txt") else None
        if os.path.exists(f"{S}/undistort.done") or (was is not None and was != now): [os.remove(q) for q in glob.glob(f"{S}/*.done") + glob.glob(f"{S}/db.db*")]
        open(f"{S}/photos.txt", "w").write(now)
    run(["tools/sfm.sh", a.name], f"{C}/sfm.log", 7, heavy=10, env=dict(PHOTOS=f"{W}/photos3")); t = run([*UVP, "tools/analyze_scene.py", S, P], f"{C}/analyze.log", 0)
    if not a.dry: open(f"{S}/analysis.json", "w").write(t[t.index("{"):]); q = json.load(open(f"{S}/analysis.json")); print(f"    the site: {q['lat']}, {q['lng']}, ground {q['ground_z']} m, GPS fits to {q['gps_fit_max_error_m']} m; {q['registered_images']} photos placed, {q['points']:,} points")
    run([*UVP, "tools/pose_check.py", S, P], f"{C}/pose_check.log", None)
    stop("cameras", [f"the list above. Few photos placed (under four in five)? tools/sfm_aliked.sh, then tools/sfm_pick.py: chapter 2. A photo without GPS escapes the check: look at it", f"{S}/topdown_1m_grid.png: the place from above on a grid of metres", f"{S}/keep_checked.txt: the photos that go on. Take more out by hand if they need it"])
if "frame" in todo:
    say("the scene's own frame"); run([*UVP, "tools/new_site_frame.py", S, f"{S}/keep_checked.txt", f"{S}/frame.json"], f"{C}/frame.log", 6)
if "train" in todo and not a.model:
    n = sum(1 for q in open(f"{S}/keep_checked.txt") if q.strip()) if os.path.exists(f"{S}/keep_checked.txt") else 100; gb = 14 if a.iters <= 5000 else 20 if n <= 60 else 30          # (19 runs read back: 10 to 19 GB with fewer than 70 photos, 17 to 30 with 84 to 180)
    say(f"first model, {n} photos (15 to 40 min on the graphics chip, up to {gb} GB: it starts only with {gb + 8} GB free)"); shutil.rmtree(f"sites_msplat/{a.site}-new_first", ignore_errors=True) if not a.dry else None
    run(["tools/msplat_photo_subset.sh", f"{a.site}-new", S, "first", f"{S}/keep_checked.txt"], f"{C}/train.log", 4, heavy=gb, env=dict(ITERS=str(a.iters)))
    if not a.dry and not os.path.exists(PLY): sys.exit(f"no {PLY}: {C}/train.log")
if "entry" in todo:
    say("scenes.json")
    if not a.dry:
        f = json.load(open(f"{S}/frame.json")); e = dict(source=a.name, photos=P, center=f["center"], diameter=f["diameter"], heading=f["heading"], lat=f["lat"], lng=f["lng"])
        if a.clock is None: sys.exit("--clock is missing: how many hours the camera's clock is from UTC (Chile -3 in summer, -4 in winter; look at a photo's time and its shadows)")
        t = subprocess.run([*UVP, "tools/sun_position.py", P, f"--utc-offset={a.clock:g}"], capture_output=True, text=True).stdout; m = re.search(r'"bearing": (-?\d+), "elevation": (-?\d+)', t); assert m, t; print("    " + t.strip().replace("\n", "\n    ")); e["sun"] = dict(bearing=int(m[1]), elevation=int(m[2])); e["sun_from"] = f"tools/sun_position.py --utc-offset {a.clock:g}"
        if e["sun"]["elevation"] < 5: sys.exit("the sun would have been down: the clock's hours are wrong")
        e["build"] = dict(splat=f"output/{a.site}_base.splat", ply=PLY); raw = open("scenes.json").read(); old = json.loads(raw); os.makedirs("backups", exist_ok=True); open(f"backups/scenes_before_{a.site}.json", "w").write(raw)
        if a.site in old: e = {**old[a.site], **e}; dec = json.JSONDecoder(); i = raw.index(f'"{a.site}": {{') + len(f'"{a.site}": '); _, end = dec.raw_decode(raw, i); new = raw[:i] + json.dumps(e, ensure_ascii=False, indent=2).replace("\n", "\n  ") + raw[end:]
        else: end = raw.rstrip().rfind("}"); new = raw[:end].rstrip() + f',\n  "{a.site}": ' + json.dumps(e, ensure_ascii=False, indent=2).replace("\n", "\n  ") + "\n" + raw[end:]
        assert json.loads(new) == {**old, a.site: e}, "something else would change"; open("scenes.json.new", "w").write(new); os.replace("scenes.json.new", "scenes.json"); print(f"    {a.site}: centre {e['center']}, {e['diameter']} m across, sun {e['sun']} (the file before: backups/scenes_before_{a.site}.json)")
f = json.load(open(f"{S}/frame.json")) if os.path.exists(f"{S}/frame.json") else dict(center=[0, 0, 0], diameter=8, heading=0); FR = ["--center", *f["center"], "--diameter", f["diameter"], "--heading", f["heading"], "--max-splats", 20000000]
if "cut" in todo:
    say("the model without sky and sea, its shoreline, its good part"); os.makedirs("output", exist_ok=True); run([*UVP, "tools/ply_to_splat.py", PLY, f"output/{a.site}_base.splat", *FR, "--crop-radius", 1100, "--crop-height", 1100], f"{C}/base.log", 2)
    run(["./splat_nosky_batch.sh", a.site], f"{C}/nosky.log", 3, heavy=12)
    if not a.no_sea: run(["./sea_batch.sh", a.site], f"{C}/sea.log", 4, heavy=12)
    run(["./actual_batch.sh", a.site], f"{C}/actual.log", 8, heavy=12)
    if not a.dry and not all(os.path.exists(q) for q in (f"splat_nosky/{a.site}_nosky.splat", f"actual/{a.site}_actual.npz", f"actual/{a.site}_actual.splat")): sys.exit(f"splat_nosky/ or actual/ lacks this scene's files: {C}/nosky.log, {C}/actual.log")
if "app" in todo:
    say(f"a first entry in the trial app, {TRIAL}"); A = f"{TRIAL}/public/local-assets"
    run([*UVP, "tools/ply_to_splat.py", PLY, f"{C}/center.splat", *FR, "--crop-radius", 60, "--crop-height", 40], f"{C}/center.log", 1); run([*UVP, "tools/site_cameras.py", f"{a.site}-new", f"{S}/dataset/sparse/0", f"{C}/cameras.json", f"{S}/frame.json"], f"{C}/site_cameras.log", 1)
    run(["python3", "tools/app_new_site.py", TRIAL, a.site, a.label or a.name.replace("_", " "), f"{S}/frame.json", f"{S}/preview.jpg"], None, 1)
    if not a.dry:
        shutil.copyfile(f"{C}/center.splat", f"{A}/{a.site}_center.splat"); shutil.copyfile(f"{C}/cameras.json", f"{A}/{a.site}_cameras.json"); p = f"{TRIAL}/src/data/landmarks.json"; L = json.load(open(p)); s = next(q for q in L if q["id"] == a.site); g = json.load(open(f"sea/{a.site}_sky.json"))["gradient"] if os.path.exists(f"sea/{a.site}_sky.json") else None
        s["environment"] = {**({"skyGradient": g} if g else {}), "background": "#e8f2f6", "far": 60000}; json.dump(L, open(p, "w"), indent=2, ensure_ascii=False); open(p, "a").write("\n"); q = json.load(open("scenes.json"))[a.site]; s["sun"] = {k: q["sun"][k] for k in ("bearing", "elevation")}; json.dump(L, open(p, "w"), indent=2, ensure_ascii=False); open(p, "a").write("\n")
    print(f"""
LOOK: build the trial app and open http://localhost:3060/scene/{a.site}
  DIR={TRIAL} bash near/far/build80.sh          (then stop the server on port 3060 by its number and start it again: cd {TRIAL} && NEXT_PUBLIC_LOCAL_ASSETS=1 node_modules/.bin/next start -p 3060)
  From all sides: the place whole, without a haze over it, no double walls? What is wrong here stays wrong in everything after it.
Then, with the trial app running:
  tools/surround_all.sh {a.site} {a.site} {a.site}_land_v1 stereo          (add TO=points in front to look at the sky and sea masks in checks/env2/{a.site}/ first, then go on with `heights` in place of `stereo`)
  tools/uvp.sh tools/near_ground.py {a.site} --new n1 --live v1 --land v1""")

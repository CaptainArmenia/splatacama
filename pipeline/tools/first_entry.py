"""first_entry.py <site> [--app ~/repos/splatacama-cliff] [--name "..."] [--description "..."] [--dry]
A new place's entry in an app that shows finished scenes (the local one, or the copy it will be published from), made from its entry in the trial app (TRIAL, else ~/repos/splatacama-surroundings), once tools/surround_all.sh has been through.
The surroundings' files and sky take the place of the first model's; what only the trial needs goes. From then on tools/near_app.py, near_ground.py, far_ground.py and near/far/upfiles.sh treat the place like any other. The files are cloned into the app's public/local-assets/;
the preview, the pin's picture and the photos' places get names with a version and lie in env2/app as well, for upload_r2.py: upfiles.sh doesn't take them. Nothing is uploaded.
Left to do by hand: a name and a description in Spanish, and the place in src/data/places.json (a test wants every scene in exactly one place)."""
import argparse, json, os, re, subprocess, sys
W = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); ap = argparse.ArgumentParser(); ap.add_argument("site"); ap.add_argument("--app", default="~/repos/splatacama-cliff"); ap.add_argument("--name"); ap.add_argument("--description"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
T, app = (os.path.expanduser(q) for q in (os.environ.get("TRIAL", "~/repos/splatacama-surroundings"), a.app)); path = f"{app}/src/data/landmarks.json"; raw = open(path).read(); have = json.loads(raw); t = next((q for q in json.load(open(f"{T}/src/data/landmarks.json")) if q["id"] == a.site), None)
if not t or "surroundings" not in t: sys.exit(f"the trial app has no surroundings of {a.site}: tools/surround_all.sh first")
if not a.dry and any(q["id"] == a.site for q in have): sys.exit(f"{path} has {a.site} already: tools/near_app.py puts another version of its files in")
s = t["surroundings"]; name = re.sub(r"\.p?splat$", "", s["gsplatUrl"]); own = s.get("photoPosesUrl"); env = {k: v for k, v in s["environment"].items() if k not in ("sea", "rim", "terrainUrl", "skyUrl", "scrubUrl")}
if "bin" not in env.get("land", {}).get("mesh", ""): sys.exit(f"{name}: no painted land in it")
e = dict(id=a.site, name=a.name or t["name"], lat=t["lat"], lng=t["lng"], heading=t["heading"], metersPerUnit=t["metersPerUnit"], description=a.description or t["description"], gsplatUrl=f"{name}.psplat", gsplatLightUrl=f"{name}_light.psplat", gsplatHeadsetUrl=f"{name}_light_tree.psplat",
         previewUrl=f"{a.site}_preview_v1.jpg", thumbnailUrl=f"{a.site}_thumb_v1.jpg", photoPosesUrl=own or f"{a.site}_cameras_v1.json", plainBlur=True, sun=t["sun"], environment=env, view={k: v for k, v in t["view"].items() if k != "vr"})          # (plainBlur: the first model's splats; near_app.py takes it out when the near ground's come)
if a.dry: print(json.dumps(e, ensure_ascii=False, indent=1)); sys.exit()
A, L, dest = f"{W}/env2/app", f"{T}/public/local-assets", f"{app}/public/local-assets"; os.makedirs(dest, exist_ok=True); new = [(f"{L}/{t[k]}", e[k]) for k in ("previewUrl", "thumbnailUrl")] + [(f"{L}/{own or t['photoPosesUrl']}", e["photoPosesUrl"])]
def strings(o): return [o] if isinstance(o, str) else [q for v in (o.values() if isinstance(o, dict) else o if isinstance(o, list) else []) for q in strings(v)]
for f, n in new:
    if not os.path.exists(f"{A}/{n}"): subprocess.run(["cp", "-c", "-L", f, f"{A}/{n}"], check=True)
for f in [q for q in strings(e) if re.search(r"\.(psplat|bin|webp|jpg|json)$", q)]: subprocess.run(["cp", "-c", "-f", "-L", f"{A}/{f}", f"{dest}/{f}"], check=True); print(f"{f}  {os.path.getsize(f'{dest}/{f}') / 1e6:.1f} MB")
end = raw.rstrip().rfind("]"); body = raw[:end].rstrip(); out = body + ",\n  " + json.dumps(e, ensure_ascii=False, indent=2).replace("\n", "\n  ") + "\n]\n"; assert json.loads(out) == have + [e]; open(path, "w").write(out)
print(f"{a.site} is in {path}\nBy hand: its name and a description in Spanish there; its place in {app}/src/data/places.json. When it is published: tools/upload_r2.py {' '.join('env2/app/' + n for _, n in new)}")

"""near_app.py <app folder> <site> <name, e.g. meteorito_land_v10> [--pictures] [--all] [--plain]
Puts a near-ground version (tools/near_ground.py: splats, painted ground's heights, picture of the middle) into a local app, to look at on its own port: the files are cloned into public/local-assets/ and their names
changed in the site's entry of landmarks.json. The land's other pictures (texture, from above, sky) stay the version they are; with --pictures (tools/shore_rocks.py, which paints the sea anew) the texture and the one from above are this version's too. With --all (near/far/ground_again.sh made the painted ground anew) grain and sky are this version's as well. The land's own numbers (how many photos, rows, how high it rises) come from the version's .json every time: read with another number of photos, a land file is nonsense. The site's `plainBlur` is taken out: near_fit.py's splats, refitted after thinning, are drawn faded (near_refit.py says why); --plain leaves it, for a version that was only thinned or comes from an older model. Nothing is uploaded. A running `next start` doesn't see files added later: restart it."""
import json, os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
app, site, name = os.path.expanduser(sys.argv[1]), sys.argv[2], sys.argv[3]; files = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../env2/app"); path = os.path.join(app, "src/data/landmarks.json"); raw = open(path).read(); sites = json.loads(raw); s = next(q for q in sites if q["id"] == site); dest = os.path.join(app, "public/local-assets")
new = {"gsplatUrl": f"{name}.psplat", "gsplatLightUrl": f"{name}_light.psplat", "gsplatHeadsetUrl": f"{name}_light_tree.psplat"}; land = {s["environment"]["land"]["mesh"]: f"{name}_land.bin", s["environment"]["land"]["middle"]["url"]: f"{name}_middle.webp"}
if "--pictures" in sys.argv: land.update({s["environment"]["land"][k]: f"{name}_{v}.webp" for k, v in (("texture", "land"), ("smallTexture", "land_4k"), ("above", "above"), ("smallAbove", "above_4k")) if k in s["environment"]["land"]})
if "--all" in sys.argv:
    land.update({s["environment"]["land"][k]: f"{name}_{v}.webp" for k, v in (("texture", "land"), ("smallTexture", "land_4k"), ("above", "above"), ("smallAbove", "above_4k")) if k in s["environment"]["land"]}); sky = s["environment"].get("skyPhoto") or {}; land.update({sky[k]: f"{name}_{v}.webp" for k, v in (("url", "sky"), ("smallUrl", "sky_2k")) if k in sky})
    if "grain" in s["environment"]["land"]: land[s["environment"]["land"]["grain"]["url"]] = f"{name}_grain.webp"
start = re.search(r'\{\s*"id":\s*"' + re.escape(site) + '"', raw).start(); later = re.search(r'\{\s*"id":\s*"', raw[start + 5:]); end = start + 5 + later.start() if later else len(raw); part = raw[start:end]
for k, v in new.items():
    if k not in s: sys.exit(f"{site} has no {k} in landmarks.json: add it first")
    part = part.replace(f'"{k}": "{s[k]}"', f'"{k}": "{v}"')
for was, v in land.items(): part = part.replace(f'"{was}"', f'"{v}"')
J = json.load(open(os.path.join(files, f"{name}.json"))) if os.path.exists(os.path.join(files, f"{name}.json")) else {}; at = part.index('"land": {'); depth = 0
for end_ in range(at + 8, len(part)):
    depth += {"{": 1, "}": -1}.get(part[end_], 0)
    if part[end_] == "}" and not depth: break
own = part[at:end_ + 1]
for k in ("rise", "columns", "rows", "inner", "near", "far", "photos", "evenRows"):
    if k in J and k in s["environment"]["land"] and J[k] != s["environment"]["land"][k]: own, n_ = re.subn(rf'("{k}": )[0-9.]+', lambda m: m.group(1) + json.dumps(J[k]), own, count=1); assert n_ == 1; print(f"  the land's {k}: {s['environment']['land'][k]} -> {J[k]}")
if J.get("middle") and J["middle"]["metres"] != s["environment"]["land"]["middle"]["metres"]: own = re.sub(r'("middle": \{[^}]*"metres": )[0-9.]+', lambda m: m.group(1) + json.dumps(J["middle"]["metres"]), own, count=1); print(f"  the middle picture's width: {J['middle']['metres']} m")
if ("--pictures" in sys.argv or "--all" in sys.argv) and J.get("aboveFar") != s["environment"]["land"].get("aboveFar"):          # (land_satellite.py: from so many metres on the picture from above is a satellite's. It goes with that picture)
    own = re.sub(r'\s*"aboveFar": [^,]+,', "", own, count=1); own = re.sub(r'"above":', f'"aboveFar": {J["aboveFar"]},\n            "above":', own, count=1) if J.get("aboveFar") else own; print(f"  the picture from above {'is a satellite' + chr(39) + 's far out (aboveFar)' if J.get('aboveFar') else 'is the photos' + chr(39) + ' again far out'}")
part = part[:at] + own + part[end_ + 1:]
PLAIN = "--plain" in sys.argv or any((c.get("near") or {}).get("plain") for k, c in json.load(open(os.path.join(files, "../../scenes.json"))).items() if isinstance(c, dict) and re.sub(r"-(?:c3|b|c)$", "", k) == site)          # (scenes.json, "near": {"plain": true}: only a part of an older model was made anew)
if not PLAIN: part = re.sub(r',\s*"(?:lightP|p)lainBlur": (?:true|false)(?=\s*[,}])', "", part)
for v in [*new.values(), *land.values()]:
    f = os.path.join(files, v)
    if not os.path.exists(f): sys.exit(f"missing: {f}")
    subprocess.run(["cp", "-c", "-f", "-L", f, os.path.join(dest, v)], check=True); print(f"{v}  {os.path.getsize(f) / 1e6:.1f} MB")
raw = raw[:start] + part + raw[end:]; now = next(q for q in json.loads(raw) if q["id"] == site); assert PLAIN or not (now.get("plainBlur") or now.get("lightPlainBlur")); assert len(json.loads(raw)) == len(sites) and now["gsplatUrl"] == new["gsplatUrl"] and now["environment"]["land"]["mesh"] == f"{name}_land.bin" and now["environment"]["land"]["photos"] == J.get("photos", now["environment"]["land"]["photos"]) and now["environment"]["land"]["middle"]["url"] == f"{name}_middle.webp"; open(path, "w").write(raw)

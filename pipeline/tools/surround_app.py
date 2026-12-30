"""Puts a scene's surroundings (surround_export.py's files) into an app checkout for a local test: clones the files into
public/local-assets/ and writes the site's `surroundings` entry in landmarks.json. Nothing is uploaded. Where the scene was
turned level (surround_export.py's "turn"), the photos' places and the 360 photo are turned with it, for this version only.

usage: python3 tools/surround_app.py <app dir> <site id> <name> <files dir>
"""
import json, os, subprocess, sys
app, site, name, files = sys.argv[1:5]
path = os.path.join(app, "src/data/landmarks.json"); sites = json.load(open(path)); s = next(x for x in sites if x["id"] == site)
dest = os.path.join(app, "public/local-assets"); os.makedirs(dest, exist_ok=True)
for f in sorted(os.listdir(files)):
    if f.startswith(name) and not f.endswith(".json"): subprocess.run(["cp", "-c", "-f", os.path.join(files, f), os.path.join(dest, f)], check=True)
env = {k: v for k, v in s["environment"].items() if k not in ("sea", "rim")}
env["land"] = json.load(open(os.path.join(files, f"{name}.json"))); turn = env["land"].pop("turn", None)
if os.path.exists(os.path.join(files, f"{name}_above.webp")): env["land"].update(above=f"{name}_above.webp", smallAbove=f"{name}_above_4k.webp")
if os.path.exists(os.path.join(files, f"{name}_sky.webp")): env["skyPhoto"] = dict(url=f"{name}_sky.webp", smallUrl=f"{name}_sky_2k.webp", top=90, bottom=-2)
extra = os.path.join(files, f"{name}_env.json")
if os.path.exists(extra): env.update(json.load(open(extra)))
s["surroundings"] = dict(gsplatUrl=f"{name}.splat", environment=env)
if os.path.exists(os.path.join(files, f"{name}_light.splat")): s["surroundings"]["gsplatLightUrl"] = f"{name}_light.splat"          # (for phones and headsets: splat_light.py)
if turn:
    x, y, z, w = turn; M = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    def place(p, n): return [round(sum(M[i][j] * p[j] for j in range(3)), n) for i in range(3)]
    def facing(q, n): a, b, c, d = q; return [round(v, n) for v in (w * a + x * d + y * c - z * b, w * b - x * c + y * d + z * a, w * c + x * b - y * a + z * d, w * d - x * a - y * b - z * c)]
    if s.get("photoPosesUrl"):
        poses = json.load(open(os.path.join(dest, s["photoPosesUrl"]))); poses["poses"] = [place(p[:3], 3) + facing(p[3:7], 5) + p[7:] for p in poses["poses"]]; json.dump(poses, open(os.path.join(dest, f"{name}_cameras.json"), "w"), separators=(",", ":")); s["surroundings"]["photoPosesUrl"] = f"{name}_cameras.json"
    if s.get("pano"): s["surroundings"]["pano"] = dict(s["pano"], position=place(s["pano"]["position"], 4), quaternion=facing(s["pano"]["quaternion"], 6))
json.dump(sites, open(path, "w"), indent=2, ensure_ascii=False); open(path, "a").write("\n"); print("set", site, name)

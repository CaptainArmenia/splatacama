"""Adds (or updates) a site in the app's landmarks.json for a first look at a capture that has no scene yet, as a
local test entry: `localOnly` (never on the deployed site), no terrain, the scene drawn from
public/local-assets/<id>_center.splat in the offline build (NEXT_PUBLIC_LOCAL_ASSETS=1). Copies the capture's preview
there too. Don't commit these entries: a real site gets its entry from build_scene.py once it has a cut and terrain.

Usage: python3 tools/app_new_site.py <app dir> <site id> "<name>" <frame.json from new_site_frame.py> <preview.jpg>
"""
import json
import os
import subprocess
import sys

app, sid, name, frame_file, preview = sys.argv[1:6]
f = json.load(open(frame_file))
assets = os.path.join(app, "public", "local-assets"); os.makedirs(assets, exist_ok=True)
subprocess.run(["sips", "-Z", "1024", preview, "--out", f"{assets}/{sid}_preview.jpg"], check=True, capture_output=True)
subprocess.run(["sips", "-Z", "256", preview, "--out", f"{assets}/{sid}_thumb.jpg"], check=True, capture_output=True)
for stub, text in ((f"{sid}_center.splat", b""), (f"{sid}_cameras.json", b"{}")):
    if not os.path.exists(f"{assets}/{stub}"): open(f"{assets}/{stub}", "wb").write(text)   # a production server only serves files it saw at start
p = os.path.join(app, "src", "data", "landmarks.json")
sites = json.load(open(p))
entry = {"id": sid, "localOnly": True, "name": name, "lat": f["lat"], "lng": f["lng"], "height": 30,
         "heading": f["heading"], "metersPerUnit": f["diameter"] / 8,
         "description": "Captura nueva, en prueba: reconstrucción sin terreno alrededor.",
         "gsplatUrl": f"{sid}_center.splat", "previewUrl": f"{sid}_preview.jpg", "thumbnailUrl": f"{sid}_thumb.jpg",
         "view": {"maxDistance": max(14, round(1.5 * f["diameter"])), "radius": max(7, round(0.6 * f["diameter"])), "vr": False},
         "photoPosesUrl": f"{sid}_cameras.json", "plainBlur": True}
sites = [s for s in sites if s["id"] != sid] + [entry]
json.dump(sites, open(p, "w"), indent=2, ensure_ascii=False); open(p, "a").write("\n")
print(f"{sid}: {name}, {f['lat']}, {f['lng']}, diameter {f['diameter']} m")

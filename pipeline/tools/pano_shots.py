"""Screenshots of a site's 360 photo against the reconstruction in the app, to check the registration by eye.

Usage: pano_shots.py <base url> <id> <out dir> ["dx:dy,..."]
Goes to the photo's viewpoint ("Foto 360°") and, at the first view and after each drag (pixels; default: a full
turn in quarter steps, then down), saves the photo, the scene and a 50:50 blend of the two (<n>_photo.jpg,
<n>_scene.jpg, <n>_blend.jpg), then a side-by-side sheet (sheet.jpg). In the blends a good registration shows one
sharp picture; a wrong one, a double image.
Against a local server the bucket's files get a CORS header (the bucket only allows production and localhost:3000).
LOCAL_FILES="<bucket file name>=<local path>,..." answers requests for files not uploaded yet.
MODES="photo,relief,scene": the views to shoot, by their button (relief is "Foto 3D", the photo with depth).
KEYS="KeyD:1200,KeyW:900": after the drags, hold each key that long (the relief and the scene move the camera with
W A S D Q E) and shoot again, a row per key: near things should shift against far ones, alike in both.
COLOURS=1: the relief in its colours by distance.
Run with playwright and pillow:
  uv run -q --no-project --python 3.12 --with playwright==1.63.0 --with pillow python tools/pano_shots.py ...
"""
import io
import os
import sys

from PIL import Image
from playwright.sync_api import sync_playwright

LABELS = {"photo": "Foto 360°", "scene": "Escena 3D", "relief": "Foto 3D"}
base, sid, out = sys.argv[1:4]
drags = [tuple(int(v) for v in d.split(":")) for d in (sys.argv[4] if len(sys.argv) > 4 else
         "320:0,320:0,320:0,0:-250").split(",")]
modes = os.environ.get("MODES", "photo,scene").split(",")
os.makedirs(out, exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
    pg = b.new_context(viewport={"width": 1280, "height": 720}).new_page()
    errors = []
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    if "localhost" in base:
        def cors(route):
            resp = route.fetch()
            route.fulfill(response=resp, headers={**resp.headers, "access-control-allow-origin": "*"})
        pg.route("**/*.r2.dev/**", cors)
    def local(path):
        return lambda route: route.fulfill(
            path=path, headers={"access-control-allow-origin": "*", "content-type": "application/octet-stream"})
    for item in filter(None, os.environ.get("LOCAL_FILES", "").split(",")):
        name, path = item.split("=", 1)
        pg.route(f"**/{name}", local(path))
    pg.goto(f"{base}/scene/{sid}", timeout=120000)
    pg.wait_for_selector("canvas", timeout=120000)
    pg.get_by_role("button", name="Foto 360°").click(timeout=240000)
    pg.wait_for_timeout(4000)
    for _ in range(120):
        if not pg.locator("text=Cargando foto").count():
            break
        pg.wait_for_timeout(500)
    pg.wait_for_timeout(2500)

    # At a site with versions of its scene to compare, each has its own button in place of "Escena 3D"; a mode that
    # isn't photo, relief or scene is taken as a button's label (MODES="photo,Con terreno,Solo splat")
    for mode in modes:
        LABELS.setdefault(mode, mode)
    if not pg.get_by_role("button", name=LABELS["scene"], exact=True).count():
        LABELS["scene"] = "Con terreno"

    def shoot(n):
        shots = {}
        for mode in modes:
            pg.get_by_role("button", name=LABELS[mode], exact=True).click()
            pg.wait_for_timeout(2500)
            if mode == "relief":
                for _ in range(120):
                    if not pg.locator("text=Cargando foto").count():
                        break
                    pg.wait_for_timeout(500)
                pg.wait_for_timeout(6500 if n == 0 else 500)  # its opening loop
                colours = pg.get_by_role("button", name="Mapa de profundidad")
                if os.environ.get("COLOURS") and colours.get_attribute("aria-pressed") != "true":
                    colours.click()
                    pg.wait_for_timeout(800)
            shots[mode] = Image.open(io.BytesIO(pg.screenshot(type="png"))).convert("RGB")
            shots[mode].save(f"{out}/{n}_{mode}.jpg", quality=88)
        if "photo" in shots and "scene" in shots:
            Image.blend(shots["photo"], shots["scene"], 0.5).save(f"{out}/{n}_blend.jpg", quality=88)
        return shots

    rows = [shoot(0)]
    cx, cy = 640, 330
    for i, (dx, dy) in enumerate(drags, 1):
        pg.mouse.move(cx, cy)
        pg.mouse.down()
        for k in range(1, 21):
            pg.mouse.move(cx + dx * k / 20, cy + dy * k / 20)
            pg.wait_for_timeout(15)
        pg.mouse.up()
        pg.wait_for_timeout(500)
        rows.append(shoot(i))
    movable = [m for m in modes if m != "photo"]
    for j, item in enumerate(filter(None, os.environ.get("KEYS", "").split(",")), len(drags) + 1):
        key, ms = item.split(":")
        row = {}
        for k, mode in enumerate(movable):   # one move, seen in each view (the photo itself can't move)
            pg.get_by_role("button", name=LABELS[mode], exact=True).click()
            pg.wait_for_timeout(600)
            if k == 0:
                pg.keyboard.down(key)
                pg.wait_for_timeout(int(ms))
                pg.keyboard.up(key)
            pg.wait_for_timeout(1500)
            row[mode] = Image.open(io.BytesIO(pg.screenshot(type="png"))).convert("RGB")
            row[mode].save(f"{out}/{j}_{key}_{mode}.jpg", quality=88)
        rows.append({m: row.get(m, rows[-1][m]) for m in modes})
    w, h = 640, 360
    sheet = Image.new("RGB", (w * len(modes), h * len(rows)))
    for r, shots in enumerate(rows):
        for c, mode in enumerate(modes):
            sheet.paste(shots[mode].resize((w, h)), (c * w, r * h))
    sheet.save(f"{out}/sheet.jpg", quality=85)
    print("console errors:", errors[:5])
    b.close()

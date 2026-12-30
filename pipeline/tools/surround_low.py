"""Surroundings from the photos, check: from the lowest places a visitor's camera can reach, does the land hide any splats?
Near the site it must only fill the gaps between them. Shoots the page twice from each place: as it is, and with the land
behind every splat (the trial app's window.__trialShow(true, true, false)). Where the two differ, the land lies in front of
splats: a ridge of its own across a gully, the inside of its copy of a tent or a shed, a long splat cut off at a line.

usage: uv run --no-project --with playwright==1.63.0 --with pillow --with numpy --with scipy python tools/surround_low.py <base url> <site> <app dir> <files dir> [out.jpg] [--radii 3,8,13,18] [--more 0]
  <app dir>: the app's checkout, for the site's entry in landmarks.json; <files dir>: where its .splat is (env2/app)
Prints how much of the lower two thirds of the pictures differs by more than 12 levels (0.1-0.2% in the middle, under 4% at
worst is fine); the picture shows the seven worst: the page, the land behind, the difference x 4.
"""
import argparse, io, json, os
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
import lowest_view
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("site"); ap.add_argument("app"); ap.add_argument("files"); ap.add_argument("out", nargs="?"); ap.add_argument("--radii", default="3,8,13,18", help="metres from the centre"); ap.add_argument("--more", type=float, default=0.0, help="metres above the lowest place")
a = ap.parse_args(); W, H = 1200, 720; sites = json.load(open(os.path.join(a.app, "src/data/landmarks.json"))); site = next(x for x in sites if x["id"] == a.site)
height = lowest_view.floor(os.path.join(a.files, os.path.basename(site["surroundings"]["gsplatUrl"])), site); views = []
for q, R in enumerate(float(v) for v in a.radii.split(",")):
    for k in range(6):
        b = 2 * np.pi * (k + .5 * (q % 2)) / 6; e, n = R * np.sin(b), R * np.cos(b); up = float(height(e, n)[0]) + a.more
        for turn in (0, 2.1, 4.2): views.append(([e, n, up], [e + 6 * np.sin(b + turn), n + 6 * np.cos(b + turn), up - 1.6]))
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"]); pg = b.new_page(viewport=dict(width=W, height=H)); pg.goto(f"{a.base}/scene/{a.site}"); pg.wait_for_function("window.__trialView && document.querySelector('canvas')", timeout=90000); pg.wait_for_timeout(2500)
    for _ in range(240):
        if not pg.locator("text=/Cargando|Procesando|Preparando|Descargando/").count(): break
        pg.wait_for_timeout(250)
    pg.wait_for_timeout(1500); pg.add_style_tag(content="[data-gsplat-container] ~ *, .glass, header, nav, aside, nextjs-portal { opacity: 0 !important }"); shot = lambda: np.asarray(Image.open(io.BytesIO(pg.screenshot())).convert("RGB"), np.float32); rows = []
    for f, t in views:
        pg.evaluate("([a, b]) => { window.__trialShow(true, true, true); window.__trialView(a, b); }", [f, t]); pg.wait_for_timeout(900); one = shot(); pg.evaluate("window.__trialShow(true, true, false)"); pg.wait_for_timeout(350); two = shot(); x = np.abs(one - two).max(-1); rows.append(((x[H // 3:] > 12).mean(), one, two, x, f))
    b.close()
share = np.array([q[0] for q in rows]); worst = np.argsort(-share)[:7]
print(f"the land in front of splats, from {len(rows)} views at the lowest places: middle {np.median(share):.1%}, 9 in 10 under {np.percentile(share, 90):.1%}, most {share.max():.1%}, at", [round(float(v), 1) for v in rows[worst[0]][4]])
if a.out: sheet = np.vstack([np.hstack([rows[k][1], rows[k][2], np.repeat(np.minimum(rows[k][3] * 4, 255)[..., None], 3, -1)]) for k in worst]).astype(np.uint8); Image.fromarray(sheet).resize((W * 3 // 2, H * 7 // 2), Image.LANCZOS).save(a.out, quality=90)

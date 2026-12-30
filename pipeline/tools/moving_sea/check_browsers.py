"""check_browsers.py <place> <out folder> [--base http://localhost:3090] [--site pozo-agua-dulce] [--views 0768,shore] [--query ""]
The same second of the sea in Chromium's engine and in Safari's (Playwright's WebKit), as a visitor sees it, splats and all: both pictures side by side in <out folder>, how far they are apart on average, and what the consoles say.
The two never match to the pixel (they smooth and round differently), so compare with ?stillsea: the sea must not add to the difference. This is the check that found the noise wrong in Safari: it was a picture with transparency then.
"""
import argparse, io, os
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from page import browser, context, open_scene, views


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("place"); ap.add_argument("out"); ap.add_argument("--base", default="http://localhost:3090"); ap.add_argument("--site", default="pozo-agua-dulce"); ap.add_argument("--views", default="0768,shore"); ap.add_argument("--query", default=""); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); named = views(a.place); got = {}
    with sync_playwright() as p:
        for engine in ("chromium", "webkit"):
            b = browser(p, engine); pg = open_scene(context(b, viewport=dict(width=1280, height=800), device_scale_factor=1), a.base, a.site, a.query); pg.evaluate("window.__trialScene.effects.setBirds(false)")
            for v in a.views.split(","):
                if named[v]: pg.evaluate("view => window.__trialView(...view)", named[v])
                pg.evaluate("window.__seaTime = 200"); pg.wait_for_timeout(1800); got[engine, v] = np.asarray(Image.open(io.BytesIO(pg.screenshot())).convert("RGB")).astype(int)
            print(engine, b.version, "the sea moves:", pg.evaluate("window.__trialScene.effects.isSeaMoving(window.__trialScene.camera)"), "| the console:", [x[:160] for x in pg.problems[:4]] or "clean", flush=True); b.close()
    for v in a.views.split(","):
        x, y = got["chromium", v], got["webkit", v]; d = np.abs(x - y).max(-1); Image.fromarray(np.concatenate([x, y], 1).astype(np.uint8)).save(f"{a.out}/browsers_{v}{'_' + a.query if a.query else ''}.jpg", quality=92)
        print(f"{v:8s} {a.query or 'moving':9s} apart by {np.abs(x - y).mean():.2f} of 255 on average; over 25: {100 * (d > 25).mean():.2f} % of pixels")


if __name__ == "__main__": main()

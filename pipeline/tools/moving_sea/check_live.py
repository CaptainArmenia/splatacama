"""check_live.py <site> <out.jpg> <view> ... [--base https://splatacama.vercel.app]          after a publish: the live page once, as a computer gets it and as a phone does. Which files it asked for, what its console says, and whether the sea moves

Not before three or four minutes after the push: until then the old page is still there, and looks fine. Once, never in a loop: the site shuts out machines that ask too often.
Good: the new file names in the list, nothing in the console, and more than 0 % of the picture moves. (Seen from a hill it is 0.1 to 3 %: a pixel counts when it changes by more than 6 of 255 in a second and a half.)
"""
import argparse, io, os
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from page import browser, context, open_scene, view, views


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("site"); ap.add_argument("out"); ap.add_argument("views", nargs="+"); ap.add_argument("--base", default="https://splatacama.vercel.app"); a = ap.parse_args(); named = views(f"moving_sea/{a.site}"); sheet = []
    with sync_playwright() as p:
        b = browser(p)
        for screen in ("computer", "phone"):
            pg = open_scene(context(b, screen, device_scale_factor=1.5), a.base, a.site); files = sorted({u.split("/")[-1].split("?")[0] for u in pg.asked}); print(screen, [f for f in files if any(q in f for q in ("_sea_", "_rocks_", "_beach_", "_land", "_coast", "splat"))], "console:", pg.problems[:3] or "clean")
            for v in a.views:
                pg.evaluate("([a, z, f]) => window.__trialView(a, z, f)", view(v, named)); two = []
                for t, wait in ((57.0, 2200), (58.5, 700)): pg.evaluate("t => { window.__seaTime = t }", t); pg.wait_for_timeout(wait); two.append(np.asarray(Image.open(io.BytesIO(pg.screenshot())).convert("RGB")).astype(int))
                print(f"   {v}: {100 * (np.abs(two[1] - two[0]).max(-1) > 6).mean():.1f} % of the picture moves"); sheet.append(Image.fromarray(two[1].astype(np.uint8)))
        b.close()
    h = 900; sheet = [q.resize((round(q.width * h / q.height), h), Image.LANCZOS) for q in sheet]; all_ = Image.new("RGB", (sum(q.width for q in sheet), h)); x = 0
    for q in sheet: all_.paste(q, (x, 0)); x += q.width
    all_.save(a.out, quality=90); print(a.out, all_.size)


if __name__ == "__main__": main()

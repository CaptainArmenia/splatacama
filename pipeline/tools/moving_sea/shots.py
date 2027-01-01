"""shots.py <base url> <site> <out.jpg> <view> ...          pictures of a scene from any place, at any second of its sea's clock, on one sheet

view: "e,n,u>e,n,u@fov" as page.py says; a name of the place's views.json; or photo:<number>, from where that one of the site's photos was taken, with the photo before it. (The page's camera stands level and its lens bends no lines: the two don't lie on each other to the pixel.) Before a view that begins with a minus put a space: " -5,2,3>0,0,0@40".
--times 100,103,106   seconds, each view at each of them (one moment says little about a sea); without it the clock runs       --cols 2       --screen computer, phone or headset       --width 1200   points, in the first photo's shape where there are photos among the views       --scale 1.5   pixels a point       --query stillsea       --land   without the splats       --place <work folder>, moving_sea/<site> if not given
SHADER=<file>: page.py.  BUCKET=1: for a build on this machine that loads from the bucket
"""
import argparse, io, json, os
import numpy as np
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright
from page import HERE, SCREENS, browser, context, open_scene, view, views


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("base"); ap.add_argument("site"); ap.add_argument("out"); ap.add_argument("views", nargs="+"); ap.add_argument("--times", default=""); ap.add_argument("--cols", type=int, default=2); ap.add_argument("--screen", default="computer", choices=list(SCREENS)); ap.add_argument("--width", type=int); ap.add_argument("--scale", type=float); ap.add_argument("--query", default=""); ap.add_argument("--land", action="store_true"); ap.add_argument("--place"); a = ap.parse_args()
    place = a.place or f"moving_sea/{a.site}"; named = views(place); todo = []; w, h = SCREENS[a.screen][:2]; w, h = (a.width or w), round((a.width or w) * h / w)
    if any(v.startswith("photo:") for v in a.views):
        k = json.load(open(f"{place}/place.json")); root = os.path.join(HERE, "..", ".."); cam = np.load(f"{root}/{k['scene']}/cameras.npz", allow_pickle=True); names = [str(n) for n in cam["names"]]; numbers = [n[4:8] for n in names]; w, shape = a.width or 1200, None
    for v in a.views:
        if not v.startswith("photo:"): todo.append((v, view(v, named), None)); continue
        i = numbers.index(v[6:]); im = Image.open(f"{root}/{k['photos']}/{names[i]}").convert("RGB"); C, ahead = cam["C"][i].astype(float), cam["R"][i][2].astype(float); shape = shape or im.size; h = round(w * shape[1] / shape[0]); todo.append((v, [list(C), list(C + 20 * ahead), 2 * float(np.degrees(np.arctan(im.height / 2 / cam["orig"][i][1])))], im))
    with sync_playwright() as p:
        b = browser(p); c = context(b, a.screen, viewport=dict(width=w, height=h), **({"device_scale_factor": a.scale} if a.scale else {})); pg = open_scene(c, a.base, a.site, a.query); sheet = []
        if a.land: pg.evaluate("window.__trialScene.scene.traverse(o => { if (o.sortedCenter) o.visible = false })")
        def put(im, text): ImageDraw.Draw(im).text((8, 6), text, fill=(255, 255, 0)); sheet.append(im)
        for name, (at, to, fov), photo in todo:
            pg.evaluate("([a, z, f]) => window.__trialView(a, z, f)", [at, to, fov])
            for j, t in enumerate(a.times.split(",")):
                if t: pg.evaluate("t => { window.__seaTime = t }", float(t))
                pg.wait_for_timeout(500 if j else 2400); im = Image.open(io.BytesIO(pg.screenshot())).convert("RGB")
                if photo and not j: put(photo.resize((im.width, round(im.width * photo.height / photo.width)), Image.LANCZOS), name)
                put(im, f"{t} s" if t else name)
        swapped = pg.evaluate("window.__seaSwapped"); problems = pg.problems[:3]; b.close()
    W, H = max(q.width for q in sheet), max(q.height for q in sheet); all_ = Image.new("RGB", (W * a.cols, H * -(-len(sheet) // a.cols)))
    for j, q in enumerate(sheet): all_.paste(q, (j % a.cols * W, j // a.cols * H))
    all_.save(a.out, quality=90); print(a.out, all_.size, "console:", problems or "clean", *([f"shaders swapped: {swapped}"] if os.environ.get("SHADER") else []))


if __name__ == "__main__": main()

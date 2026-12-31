"""check_photos.py <place> [--photos 0797,0753,...] [--out <folder>] [--base http://localhost:3090] [--times 100,133,171,212,260,305] [--bands=4,15,30,...]
Is it the sea of the photos? It puts the page's camera where the drone was, with the same field of view, takes a picture at several seconds of the sea's clock and one of the still sea (?stillsea), and compares each with the drone's own photo, by distance from the shore. Tune the shader until the columns 'photo' and 'moving' agree. By eye alone everything passes.

light    of all the sea there (1 is white): its mean, the darkest and the brightest tenth, and how much of it is white
pieces   the white pieces: how long along the shore, how thick, how thin at their ends, how many in a picture. This is the one that finds a sea that looks drawn. The light was right long before the breakers were: they were too long, too thin, and too few near the beach
colour   of the darker 40 % (the water between the foam) and of the lightest fifth (the foam), red green blue

No two moments of a sea are alike, so expect differences of a tenth or two, and more for the pieces close to the shore, where few photos look. --out keeps the pictures: the photo, the still sea and the first moving one, side by side.
On a steep beach ("beach" in place.json) the bands are narrow, and the metres count from the line along the beach: below 0 is up the gravel. Every photo there is one moment of one wave, so take a dozen or more, from different seconds of it, and as many times of the page's.
"""
import argparse, io, os
import cv2, numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from page import browser, context, open_scene
from beach import Beach, Laid
from place import LIGHT, Place, linear, srgb

B = [4, 15, 30, 50, 80, 120, 170, 230, 300, 380]; STEEP = [-6, -3, 0, 2, 4, 6, 8, 11, 15, 25, 50, 100, 160, 250]; LUT = linear(np.arange(256) / 255); W = 1080


def measure(im, off, scale, into):
    c = LUT[im]; l = c @ LIGHT; w = l > .70; joined = cv2.morphologyEx((l > .74).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    for b, (lo, hi) in enumerate(zip(B, B[1:])):
        m = (off >= lo) & (off < hi)
        if m.sum() < 400: continue
        v = l[m]; q = c[m]; dark, light = np.percentile(v, [40, 80]); into["sea"][b].append([m.sum(), v.mean(), *np.percentile(v, [10, 90]), w[m].mean(), *q[v <= dark].mean(0), *q[v >= light].mean(0)])
    for i in range(1, n):
        x, y, wide, high, area = st[i]
        if area < 25: continue
        m = lab[y:y + high, x:x + wide] == i; at = np.median(off[y:y + high, x:x + wide][m]); thick = m.sum(0)
        if B[0] <= at < B[-1]: into["pieces"][np.searchsorted(B, at, "right") - 1].append([area, wide * scale[y + high // 2], np.percentile(thick, 90), np.percentile(thick, 25)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("place"); ap.add_argument("--photos", default="0797,0753,0798,0754,0800,0795,0768,0751"); ap.add_argument("--out"); ap.add_argument("--base", default="http://localhost:3090"); ap.add_argument("--times", default="100,133,171,212,260,305"); ap.add_argument("--bands"); a = ap.parse_args(); p = Place(a.place); B[:] = [float(v) for v in a.bands.split(",")] if a.bands else STEEP if hasattr(p, "beach") else B
    c = p.cameras(); names = [str(n) for n in c["names"]]; f = np.load(p.at("field.npz")); P, X = float(f["P"]), float(f["X"]); level = p.sea()[0]; got = {k: dict(sea=[[] for _ in B], pieces=[[] for _ in B]) for k in ("photo", "still", "moving")}; times = [float(t) for t in a.times.split(",")]; todo = []; first = Image.open(f"{p.photos}/{next(n for n in names if n[4:8] == a.photos.split(',')[0])}"); H = round(W * first.height / first.width); u, v = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5); cell = lambda g: tuple(((g[..., q] + X) / P).clip(0, f["off"].shape[0] - 1).astype(int) for q in (1, 0)); beach = Laid(p, Beach(p), np.zeros(1)).height if hasattr(p, "beach") else None
    for name in a.photos.split(","):          # where each pixel's line of sight meets the sea, and how far from the shore that is
        i = next(k for k, n in enumerate(names) if n[4:8] == name); R, C, lens = c["R"][i].astype(float), c["C"][i].astype(float), c["orig"][i].astype(float); im = Image.open(f"{p.photos}/{names[i]}").convert("RGB"); s = im.width / W; photo = cv2.resize(np.asarray(im), (W, H), interpolation=cv2.INTER_AREA)
        ray = np.stack([(u * s - im.width / 2) / lens[0], (v * s - im.height / 2) / lens[1], np.ones_like(u)], -1) @ R; assert abs(im.height / s - H) < 1, "photos of one shape only"; t = (level - C[2]) / ray[..., 2]; g = C + ray * t[..., None]
        for _ in range(8 if beach else 0): t = .5 * t + .5 * (np.where(f["off"][cell(g)] < 12, beach(g[..., 0], g[..., 1]), level) - C[2]) / ray[..., 2]; g = C + ray * t[..., None]          # (a steep beach lies higher than the sea)
        ok = (t > 0) & (np.abs(g[..., :2]) < X - 5).all(-1); j, k = cell(g)
        off = np.where(ok & f["wet"][j, k] & (np.hypot(g[..., 0] - C[0], g[..., 1] - C[1]) < 900), f["off"][j, k], -99); scale = np.hypot(*(g[:, W // 2 + 1, :2] - g[:, W // 2, :2]).T); to = C + R[2] * 100; todo.append((name, [list(C), list(to), 2 * float(np.degrees(np.arctan(im.height / 2 / lens[1])))], off, scale, photo)); measure(photo, off, scale, got["photo"])
    with sync_playwright() as pw:
        b = browser(pw); look = lambda pg: np.asarray(Image.open(io.BytesIO(pg.screenshot())).convert("RGB")); sheets = {}
        for kind, query in (("still", "stillsea"), ("moving", "")):
            pg = open_scene(context(b, viewport=dict(width=W, height=H), device_scale_factor=1), a.base, p.site, query); pg.evaluate("window.__trialScene.effects.setBirds(false)")
            for name, view, off, scale, photo in todo:
                pg.evaluate("view => window.__trialView(...view)", view); pg.wait_for_timeout(1100)
                for t in (times if kind == "moving" else times[:1]): pg.evaluate("async t => { window.__seaTime = t; for (let i = 0; i < 4; i++) await new Promise(requestAnimationFrame) }", t); pg.wait_for_timeout(60); im = look(pg); measure(im, off, scale, got[kind]); sheets.setdefault((name, kind), im)
            print(kind, "sea: the console", pg.problems[:3] or "clean", flush=True); pg.close()
        b.close()
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        for name, _, _, _, photo in todo: Image.fromarray(np.concatenate([photo, sheets[name, "still"], sheets[name, "moving"]], 1)).save(f"{a.out}/photo_{name}.jpg", quality=90)
    mean = lambda rows: np.average(np.array(rows)[:, 1:], 0, np.array(rows)[:, 0]); kinds = ("photo", "still", "moving"); print("each time: photo, still, moving\nmetres out   light                darkest tenth        brightest tenth      white")
    for b, (lo, hi) in enumerate(zip(B, B[1:])):
        if all(got[k]["sea"][b] for k in kinds): r = [mean(got[k]["sea"][b]) for k in kinds]; print(f"{lo:3.0f} to {hi:3.0f}   " + "   ".join(" ".join(f"{q[j]:5.2f} " for q in r) for j in range(4)))
    print("metres out   colour of the water                       colour of the foam")
    for b, (lo, hi) in enumerate(zip(B, B[1:])):
        if all(got[k]["sea"][b] for k in kinds): r = [srgb(mean(got[k]["sea"][b])[4:]).round().astype(int) for k in kinds]; print(f"{lo:3.0f} to {hi:3.0f}   " + "   ".join("%3d %3d %3d" % tuple(q[:3]) for q in r) + "      " + "   ".join("%3d %3d %3d" % tuple(q[3:]) for q in r))
    print("metres out   white pieces: length, m     thickness, pixels     at their ends      in a picture       (photo, moving)")
    for b, (lo, hi) in enumerate(zip(B, B[1:])):
        x, y = got["photo"]["pieces"][b], got["moving"]["pieces"][b]
        if len(x) > 2 and len(y) > 2: r, s = mean(x), mean(y); print(f"{lo:3.0f} to {hi:3.0f}   " + "   ".join(f"{r[j]:10.1f} {s[j]:8.1f}" for j in range(3)) + f"   {len(x) / len(todo):8.1f} {len(y) / len(todo) / len(times):6.1f}")


if __name__ == "__main__": main()

"""check_far_water.py <place> <photo> ...          of a sea seen from a hill (far_sea.py): is the open water as alive as in the photos?

From up there the small waves are finer than a pixel and even out, however strong they are: the first sea of Pirca 3 of Caleta Ardiles looked right in every picture, and in a film it hardly moved. So each photo is compared with the page from the same camera, both 1400 pixels wide, where both show clean blue water, by metres from the camera:
contrast   the spread of what is finer than 24 pixels, in % of the water's light. (Of a clear sky, which is the camera's own grain, it is 0.3 in these photos)
moves      the spread over 12 seconds of the same pixels on the page, in % too, and how many levels of 255 they change by from one second to the next. No photo says how much that should be, the contrast does: on real water it all moves
Far too little: longer waves (rocks.sea's ripples, metres 150 to 210) and whitecaps (whitecaps.py), not stronger small ones. Measured there, 700 to 1100 m off: photos 1.5 to 1.6 %; the page 1.5 before and 1.6 after, of which .9 and 1.04 moved, and 1.5 levels a second became 2.5.
Take photos that show much of the sea and no sun on it. --metres 400,700,1100,2000,5000   the bands       --sheet <out.jpg>   photo and page, and below each what is finer than 24 pixels, strengthened: the same kind of grain, or not       --base http://localhost:3070
"""
import argparse, io, os, sys
import cv2, numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from page import browser, context, open_scene
from place import Place

W, FINER = 1400, 24 / 2.5
grey = lambda c: cv2.cvtColor(c, cv2.COLOR_RGB2GRAY).astype(np.float32)
blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("place"); ap.add_argument("photos", nargs="+"); ap.add_argument("--metres", default="400,700,1100,2000,5000"); ap.add_argument("--sheet"); ap.add_argument("--base", default="http://localhost:3070"); a = ap.parse_args()
    p = Place(a.place); cam = p.cameras(); names = [str(n) for n in cam["names"]]; level = p.sea()[0]; bands = [float(v) for v in a.metres.split(",")]; sheet = []
    with sync_playwright() as pw:
        b = browser(pw); pg = None
        for number in a.photos:
            i = next(q for q, n in enumerate(names) if n[4:8] == number); R, C, K = cam["R"][i].astype(float), cam["C"][i].astype(float), cam["orig"][i].astype(float); im = np.asarray(Image.open(f"{p.photos}/{names[i]}").convert("RGB")); H = round(W * im.shape[0] / im.shape[1]); tall = float(np.degrees(2 * np.arctan(im.shape[0] / 2 / K[1]))); s = np.tan(np.radians(tall) / 2) / (H / 2)
            if pg is None: pg = open_scene(context(b, viewport=dict(width=W, height=H), device_scale_factor=1), a.base, p.site); pg.evaluate("window.__trialScene.effects.setBirds(false)")
            pg.evaluate("([a, z, f]) => window.__trialView(a, z, f)", [list(C), list(C + 20 * R[2]), tall]); page = []
            for k in range(12): pg.evaluate("t => { window.__seaTime = t }", 100. + k); pg.wait_for_timeout(400 if k else 2600); page.append(np.asarray(Image.open(io.BytesIO(pg.screenshot())).convert("RGB")))
            # the photo as the page's camera would have taken it: level, with a lens that bends no lines
            ahead = R[2]; right = np.cross(ahead, [0, 0, 1.]); right /= np.linalg.norm(right); down = np.cross(ahead, right); v, u = np.mgrid[0:H, 0:W]; x, y = (u + .5 - W / 2) * s, (v + .5 - H / 2) * s; ray = ahead + x[..., None] * right + y[..., None] * down; q = ray @ R.T; X, Y = q[..., 0] / q[..., 2], q[..., 1] / q[..., 2]; r2 = X * X + Y * Y; g = 1 + K[4] * r2 + K[5] * r2 * r2
            cols, rows = K[0] * (X * g + 2 * K[6] * X * Y + K[7] * (r2 + 2 * X * X)) + K[2], K[1] * (Y * g + K[6] * (r2 + 2 * Y * Y) + 2 * K[7] * X * Y) + K[3]; photo = cv2.remap(blur(im, .45 * im.shape[1] / W), (cols - .5).astype(np.float32), (rows - .5).astype(np.float32), cv2.INTER_LINEAR, borderValue=(0, 0, 0)); far = np.where(ray[..., 2] < -1e-4, (level - C[2]) / np.minimum(ray[..., 2], -1e-4), 1e9) * np.hypot(ray[..., 0], ray[..., 1])
            shots = np.stack([grey(z) for z in page]); its = grey(photo); moves = cv2.morphologyEx((shots.std(0) > .3).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9))); blue = ((photo[..., 2].astype(float) - photo[..., 0] > 22) & (its > 95)).astype(np.uint8); blue = cv2.erode(cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((3, 9))), np.ones((11, 21))); ok = (cv2.erode(moves, np.ones((5, 9))) > 0) & (blue > 0); m = ok.astype(np.float32); fine = lambda z: z - blur(z * m, FINER) / np.maximum(blur(m, FINER), 1e-3)          # (the photo's skyline can lie a little higher than the page's: hence the blue, well inside)
            f, fs, over, steps = fine(its), [fine(z) for z in shots[::4]], shots.std(0), np.abs(np.diff(shots, axis=0)).mean(0); print(f"{number}: clean water in {100 * ok.mean():.1f} % of the picture\n      metres off     contrast: photo   page      moves      levels a second")
            for lo, hi in zip(bands, bands[1:]):
                at = ok & (far > lo) & (far < hi)
                if at.sum() > 300: light = shots[0][at].mean(); print(f"   {lo:5.0f} to {hi:5.0f}            {100 * f[at].std() / its[at].mean():5.2f}  {100 * np.mean([z[at].std() for z in fs]) / light:5.2f}      {100 * over[at].mean() / light:5.2f}      {steps[at].mean():5.2f}")
            rows = np.flatnonzero(ok.any(1))
            if len(rows): cut = slice(max(rows[0] - 50, 0), rows[-1] + 50); sheet.append(np.vstack([np.hstack([photo[cut], page[0][cut]]), np.hstack([np.repeat(np.clip(128 + 12 * z * ok, 0, 255).astype(np.uint8)[cut][..., None], 3, -1) for z in (f, fs[0])])]))
        b.close()
    if a.sheet and sheet: cv2.imwrite(a.sheet, np.vstack(sheet)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88]); print(a.sheet)


if __name__ == "__main__": main()

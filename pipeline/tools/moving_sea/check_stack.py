"""check_stack.py <place> <out.jpg> [--north 0] [--from 100] [--seconds 21.5] [--base http://localhost:3090] [--site pozo-agua-dulce]
Do its waves move like real ones? The same picture as video_waves.py makes of the drone's video, of the sea in the app, at the same scale: one line across the waves, 170 m of it with the shore to the right, three times a second, one below the other. Lay the two side by side.
In both a front must be a slanted edge that bends down as it climbs the beach, and the foam behind it must hang down, leaning back a little. Foam that slants along with the front slides over the water with it: that is what makes a drawn sea look drawn, and no single picture shows it.
Seen from straight above, without the splats. --north: which line, in metres north of the site.
"""
import argparse, base64
import cv2, numpy as np
from playwright.sync_api import sync_playwright
from page import browser, context, open_scene
from place import Place

DRAW = """([view, times, rows]) => { const { renderer, scene, camera, spark, effects } = window.__trialScene, gl = renderer.getContext(); renderer.setAnimationLoop(null); window.__trialView(...view); camera.updateMatrixWorld(); effects.setBirds(false); spark.visible = false; const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, line = new Uint8Array(3 * rows * 4); let s = '';
  for (const t of times) { window.__seaTime = t; effects.update(t, 0, camera); renderer.setRenderTarget(null); renderer.render(scene, camera); gl.readPixels((w >> 1) - 1, (h - rows) >> 1, 3, rows, gl.RGBA, gl.UNSIGNED_BYTE, line); s += String.fromCharCode(...line); } return btoa(s); }"""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("place"); ap.add_argument("out"); ap.add_argument("--north", type=float, default=0.); ap.add_argument("--from", dest="first", type=float, default=100.); ap.add_argument("--seconds", type=float, default=21.5); ap.add_argument("--base", default="http://localhost:3090"); ap.add_argument("--site", default="pozo-agua-dulce"); a = ap.parse_args()
    p = Place(a.place); f = np.load(p.at("field.npz")); P, X = float(f["P"]), float(f["X"]); off = f["off"][int((a.north + X) / P)]; east = np.arange(len(off)) * P - X + P / 2; edge = east[(off > 0) & (east < p.plan[1])].max(); middle = edge - 72; times = [a.first + k / 3 for k in range(int(a.seconds * 3))]; metres, rows = 170, 680; high = 760; up = metres / 2 * high / rows / np.tan(np.radians(25))
    with sync_playwright() as pw:
        b = browser(pw); pg = open_scene(context(b, viewport=dict(width=400, height=high), device_scale_factor=1), a.base, a.site); level = p.sea()[0]; raw = pg.evaluate(DRAW, [[[middle, a.north, level + up], [middle - .05, a.north, level], 50], times, rows]); print("the console:", pg.problems[:3] or "clean"); b.close()
    A = np.frombuffer(base64.b64decode(raw), np.uint8).reshape(len(times), rows, 3, 4)[:, ::-1, :, :3].mean(2).astype(np.uint8); big = cv2.resize(A[..., ::-1], (metres * 8, len(times) * 7), interpolation=cv2.INTER_NEAREST)
    for i, t in enumerate(times):
        if abs(t - round(t)) < .02 and round(t) % 2 == 0: cv2.putText(big, f"{t:.0f} s", (2, i * 7 + 10), 0, .4, (0, 255, 255), 1)
    for q in range(0, metres, 20): cv2.putText(big, f"{q} m", (q * 8, len(times) * 7 - 4), 0, .4, (0, 255, 255), 1)
    cv2.imwrite(a.out, big, [cv2.IMWRITE_JPEG_QUALITY, 90]); print(f"{len(times)} lines; the water's edge is {edge - middle + metres / 2:.0f} m from the left")


if __name__ == "__main__": main()

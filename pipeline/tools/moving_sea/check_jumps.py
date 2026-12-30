"""check_jumps.py <place> [--view shore] [--from 100] [--seconds 16] [--base http://localhost:3090] [--site pozo-agua-dulce]
Does anything in the sea jump, or flicker? It draws land and sea without the splats ten times a second of the sea's clock, over a whole wave and a bit, and looks at two things:

jumps   blocks of 16 x 16 pixels whose light changes far more from one picture to the next than just before and just after. A wave that came, turned white or was dropped from one moment to the next shows here; one that rolls through a block changes it for several pictures on end.
        A few of 10 to 20 (of 255) are crests that pass a block quickly. This check found a wave that vanished whenever a third one overtook it.
dots    pixels of the sea lighter or darker than both neighbours along their row, while the next is the other way round: rows of dots on far crests, where something is thinner than a pixel. What is that thin has to count by how much of the pixel it covers. Under 1 on average is fine.
"""
import argparse, base64, zlib
import numpy as np
from playwright.sync_api import sync_playwright
from page import browser, context, open_scene, views

DRAW = """async ([view, times]) => { const { renderer, scene, camera, spark, effects } = window.__trialScene, gl = renderer.getContext(); renderer.setAnimationLoop(null); if (view) window.__trialView(...view); camera.updateMatrixWorld(); effects.setBirds(false); spark.visible = false; const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, a = new Uint8Array(w * h * 4), out = [];
  for (const t of times) { window.__seaTime = t; effects.update(t, 0, camera); renderer.setRenderTarget(null); renderer.render(scene, camera); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, a); const grey = new Uint8Array(w * h); for (let i = 0; i < grey.length; i++) grey[i] = 0.299 * a[4 * i] + 0.587 * a[4 * i + 1] + 0.114 * a[4 * i + 2] + 0.5;
    const packed = new Uint8Array(await new Response(new Blob([grey]).stream().pipeThrough(new CompressionStream('deflate'))).arrayBuffer()); let s = ''; for (let i = 0; i < packed.length; i += 32768) s += String.fromCharCode(...packed.subarray(i, i + 32768)); out.push(btoa(s)); } return { w, h, out }; }"""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("place"); ap.add_argument("--view", default="0768"); ap.add_argument("--from", dest="first", type=float, default=100.); ap.add_argument("--seconds", type=float, default=16.); ap.add_argument("--base", default="http://localhost:3090"); ap.add_argument("--site", default="pozo-agua-dulce"); a = ap.parse_args(); times = [a.first + k / 10 for k in range(int(a.seconds * 10))]
    with sync_playwright() as p:
        b = browser(p); pg = open_scene(context(b, viewport=dict(width=1280, height=720), device_scale_factor=1), a.base, a.site); frames = []
        for i in range(0, len(times), 20): r = pg.evaluate(DRAW, [views(a.place)[a.view] if not i else None, times[i:i + 20]]); frames += [np.frombuffer(zlib.decompress(base64.b64decode(o)), np.uint8).reshape(r["h"], r["w"])[::-1] for o in r["out"]]
        print("the console:", pg.problems[:3] or "clean"); b.close()
    F = np.stack(frames).astype(np.float32); d = np.abs(np.diff(F, axis=0)); h, w = (q // 16 * 16 for q in d.shape[1:]); blocks = d[:, :h, :w].reshape(len(d), h // 16, 16, w // 16, 16).mean((2, 4)); over = blocks[1:-1] - 1.6 * np.maximum(blocks[:-2], blocks[2:]); print(f"{len(F)} pictures; from one to the next the light changes by {d.mean():.2f} of 255 on average; the largest jumps:")
    for i in np.argsort(-over.ravel())[:6]: t, y, x = np.unravel_index(i, over.shape); print(f"  {times[t + 1]:.1f} s, at {x * 16}, {y * 16}: {blocks[t, y, x]:.1f}, then {blocks[t + 1, y, x]:.1f}, then {blocks[t + 2, y, x]:.1f}")
    some = F[::20]; moves = some.std(0) > .7; e = some[:, :, 1:-1] - .5 * (some[:, :, :-2] + some[:, :, 2:]); dots = np.sqrt(np.maximum(0, -e[:, :, 1:] * e[:, :, :-1])); at = (moves[:, :-3] & moves[:, 1:-2] & moves[:, 2:-1] & moves[:, 3:]); v = dots[:, at]; print(f"dots along the rows: {v.mean():.2f} on average, over 10 in {100 * (v > 10).mean():.2f} % of the moving sea's pixels")


if __name__ == "__main__": main()

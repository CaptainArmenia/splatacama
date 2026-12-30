"""check_same.py save|compare <name> <place> [--base http://localhost:3090] [--site pozo-agua-dulce] [--views 0768,eye] [--engine webkit]
Does the sea still look the same after a change of its shader, its mesh or its files? `save` keeps the land, sea and sky (without the splats) at every view of the place's views.json and three seconds of the sea's clock in
<place>/same/; `compare` draws them again and says how far they are from the kept ones, in steps of 255. Under 1 on average and nothing over 25 but single pixels is the same to the eye.
Browsers of another kind round differently: compare them with their own pictures, or look at the average only.
"""
import argparse, base64, os, zlib
import numpy as np
from playwright.sync_api import sync_playwright
from page import browser, context, open_scene, views

TIMES = [133, 200, 305.4]
DRAW = """async ([view, times]) => {
  const { renderer, scene, camera, spark, effects } = window.__trialScene, gl = renderer.getContext(); if (view) window.__trialView(...view); camera.updateMatrixWorld(); effects.setBirds?.(false);
  const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, out = [];
  for (const t of times) {
    window.__seaTime = t; effects.update(t, 0, camera); spark.visible = false; renderer.setRenderTarget(null); renderer.render(scene, camera);
    const a = new Uint8Array(w * h * 4); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, a); spark.visible = true;
    const packed = new Uint8Array(await new Response(new Blob([a]).stream().pipeThrough(new CompressionStream('deflate'))).arrayBuffer()); let s = ''; for (let i = 0; i < packed.length; i += 32768) s += String.fromCharCode(...packed.subarray(i, i + 32768)); out.push(btoa(s));
  }
  return { w, h, out }; }"""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["save", "compare"]); ap.add_argument("name"); ap.add_argument("place"); ap.add_argument("--base", default="http://localhost:3090"); ap.add_argument("--site", default="pozo-agua-dulce")
    ap.add_argument("--views", default=""); ap.add_argument("--engine", default="chromium"); ap.add_argument("--query", default=""); a = ap.parse_args(); keep = f"{a.place}/same"; os.makedirs(keep, exist_ok=True); named = views(a.place)
    with sync_playwright() as p:
        b = browser(p, a.engine); pg = open_scene(context(b, viewport=dict(width=1280, height=800), device_scale_factor=1), a.base, a.site, a.query); pg.evaluate("window.__trialScene.renderer.setAnimationLoop(null)")
        for v in (a.views.split(",") if a.views else named):
            r = pg.evaluate(DRAW, [named[v], TIMES]); now = np.stack([np.frombuffer(zlib.decompress(base64.b64decode(o)), np.uint8).reshape(r["h"], r["w"], 4)[::-1, :, :3] for o in r["out"]]); f = f"{keep}/{a.name}_{v}.npy"
            if a.what == "save": np.save(f, now); print(v, now.shape)
            else:
                was = np.load(f); d = np.abs(now.astype(int) - was); m = d.max(-1); print(f"{v:8s} on average {d.mean():.3f} off, over 2: {100 * (m > 2).mean():.2f} % of pixels, over 8: {100 * (m > 8).mean():.2f} %, over 25: {100 * (m > 25).mean():.3f} %, most {d.max()}; lighter by {now.mean() - was.mean():+.3f}", flush=True)
                np.save(f"{keep}/now_{v}.npy", now)
        print("the console:", pg.problems[:4] or "clean"); b.close()


if __name__ == "__main__": main()

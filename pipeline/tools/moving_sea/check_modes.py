"""check_modes.py <part> [--base http://localhost:3090] [--site pozo-agua-dulce]   (run the parts side by side: each opens a browser of its own)
The moving sea in all the ways a visitor can have it. While only the sea moves, the viewer keeps the last picture of the splats and draws the sea under it again (meshAntialias.setApart); every such picture must be the same as one
drawn afresh, in whatever order things happened before.

moods   day, night, day again, fog, day again: the kept picture against a fresh one, and against the way every other scene is drawn (splats straight to the screen; by night and in fog the page must have gone back to that)
size    the same after the window changed its size, after a hurried picture (a slow device drags the view) and with the high quality's samples
still   ?stillsea, a visitor who asked their device for less motion, and sea files that don't load: the land is there and its sea a still picture, and in the first two cases none of the sea's files are asked for
slow    a device marked as slow: how many pictures of each kind it draws at rest, while dragged and after it. After the drag the kept picture must again be the one a fresh one would be: the splats are sorted and placed for good only once the
        camera has rested for a quarter of a second, and a device that draws nothing but the sea from then on kept them a little wrong until the next move (up to 33 of 255 off, in one drag of two)
"""
import argparse, io, json
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from page import browser, context, open_scene

HELP = """window.H = (() => {
  const S = window.__trialScene, { renderer, scene, camera, spark, meshAntialias } = S, gl = renderer.getContext();
  const grab = () => { const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, a = new Uint8Array(w * h * 4); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, a); return a; };
  const draw = kept => { meshAntialias.render(scene, camera, spark, kept); return grab(); };
  const compare = (a, b) => { if (a.length !== b.length) return 'sizes differ'; let most = 0, sum = 0, over = 0; for (let i = 0; i < a.length; i++) { if (i % 4 === 3) continue; const d = Math.abs(a[i] - b[i]); most = Math.max(most, d); sum += d; if (d > 3) over++; } const n = a.length * .75; return { most, mean: +(sum / n).toFixed(3), 'over 3, %': +(100 * over / n).toFixed(3) }; };
  return { S, draw, compare, stop: () => renderer.setAnimationLoop(null) }; })(); 0"""
WINDOW = dict(viewport=dict(width=1200, height=750), device_scale_factor=1)


def moods(b, base, site):
    pg = open_scene(context(b, **WINDOW), base, site); pg.evaluate("window.__seaTime = 200"); pg.evaluate(HELP)
    for name, mood in (("day", "0"), ("night", "H.S.effects.setNight(true, 22.5)"), ("day again", "H.S.effects.setNight(false, 12)"), ("fog", "H.S.effects.setFog(true)"), ("and day again", "H.S.effects.setFog(false)")):
        pg.evaluate(mood + "; 0"); pg.wait_for_timeout(2200)
        print(f"{name:14s}", json.dumps(pg.evaluate("""() => { const { S } = H, M = S.meshAntialias, now = H.draw(true), again = H.draw(false); M.setApart(false); H.draw(false); const direct = H.draw(false); M.setApart(S.effects.onlySeaMoves());
          return { 'kept against fresh': H.compare(now, again), 'as the page draws it against straight to the screen': H.compare(now, direct), 'only the sea moves': S.effects.onlySeaMoves() }; }""")))
    return pg.problems


def size(b, base, site):
    pg = open_scene(context(b, **WINDOW), base, site); pg.evaluate("window.__seaTime = 200"); pg.evaluate(HELP); pg.set_viewport_size(dict(width=900, height=620)); pg.wait_for_timeout(1500)
    print(json.dumps(pg.evaluate("""() => { H.stop(); const M = H.S.meshAntialias, kept = H.draw(true), fresh = H.draw(false), out = { 'after a resize, kept against fresh': H.compare(kept, fresh) }; M.setHurried(0.5); H.draw(false); M.setHurried(null); out['after a hurried picture'] = H.compare(H.draw(true), fresh);
      M.setSamples(4); H.draw(true); const four = H.draw(false); out['with 4 samples, kept against fresh'] = H.compare(H.draw(true), four); out['4 samples against none'] = H.compare(four, fresh); M.setSamples(0); out['and back to none'] = H.compare(H.draw(true), fresh); return out; }"""), indent=1)); return pg.problems


def still(b, base, site):
    problems = []; asked = lambda pg: [u.split("/")[-1] for u in pg.asked if any(k in u for k in ("sea_foam_", "sea_noise_v", "sea_ripples_v", "_sea_v", "_beach_v", "_rocks_v"))]
    for name, more, query in (("moving", {}, ""), ("?stillsea", {}, "stillsea"), ("less motion", dict(reduced_motion="reduce"), "")):
        pg = open_scene(context(b, **WINDOW, **more), base, site, query); print(f"{name}: does the sea move? {pg.evaluate('__trialScene.effects.isSeaMoving(__trialScene.camera)')}; the sea's files asked for: {asked(pg)}"); problems += pg.problems; pg.close()
    for lost in ("_sea_v", "sea_noise_v", "_beach_v", "_rocks_v"):          # (the last two only a steep beach and a shore of boulders have: elsewhere the sea goes on moving without them)
        c = context(b, **WINDOW); c.add_init_script("{ const real = window.fetch; window.fetch = (what, ...more) => String(what.url ?? what).includes('" + lost + "') ? Promise.reject(new TypeError('lost on the way')) : real(what, ...more); }"); pg = open_scene(c, base, site); print(f"without *{lost}*: is the land there? {pg.evaluate('!!__trialScene.land')}; does its sea move? {pg.evaluate('__trialScene.effects.isSeaMoving(__trialScene.camera)')}; the console: {[x[:110] for x in pg.problems]}"); pg.close()
    return problems


def slow(b, base, site):
    c = context(b, **WINDOW); c.add_init_script("sessionStorage.setItem('splatacama-motion-level', '3')"); pg = open_scene(c, base, site); grab = lambda: np.asarray(Image.open(io.BytesIO(pg.screenshot())).convert("L")).astype(float)
    pg.evaluate("""() => { const M = window.__trialScene.meshAntialias, r = M.render, h = M.setHurried; const none = () => ({ hurried: 0, everything: 0, 'only the sea': 0 }); window.log = none(); window.took = () => { const l = window.log; window.log = none(); return l; }; let hurried = false; M.setHurried = to => { hurried = to !== null; h.call(M, to); };
      M.render = (a, b, c, kept) => { window.log[hurried ? 'hurried' : kept ? 'only the sea' : 'everything']++; r.call(M, a, b, c, kept); }; }""")
    pg.evaluate(HELP); said = lambda what: print(f"{what:22s}", pg.evaluate("took()"), "level", pg.evaluate("sessionStorage.getItem('splatacama-motion-level')")); pg.evaluate("took()"); pg.wait_for_timeout(1000); said("at rest, 1 s")
    pg.mouse.move(600, 500); pg.mouse.down()
    for i in range(40): pg.mouse.move(600 + 3 * i, 500); pg.wait_for_timeout(16)
    pg.mouse.up(); said("while dragged"); pg.wait_for_timeout(2500); said("the 2.5 s after"); pg.wait_for_timeout(1000); said("at rest again, 1 s"); a = grab(); pg.wait_for_timeout(700); d = np.abs(grab() - a); print(f"the picture changes in 0.7 s: {100 * (d > 6).mean():.1f} % of it")
    for turn in range(3):
        if turn: pg.mouse.down(); [pg.mouse.move(720 - 60 * turn + (3 - 5 * turn) * i, 500 + turn * i) or pg.wait_for_timeout(16) for i in range(30)]; pg.mouse.up(); pg.wait_for_timeout(2600)
        print("after a drag, the kept picture against a fresh one:", json.dumps(pg.evaluate("() => { const kept = H.draw(true); return H.compare(kept, H.draw(false)); }")), pg.evaluate("took()"))
    return pg.problems


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("part", choices=["moods", "size", "still", "slow"]); ap.add_argument("--base", default="http://localhost:3090"); ap.add_argument("--site", default="pozo-agua-dulce"); a = ap.parse_args()
    with sync_playwright() as p: b = browser(p); print("the console:", globals()[a.part](b, a.base, a.site) or "clean"); b.close()


if __name__ == "__main__": main()

"""check_cost.py <computer|phone|headset> <place> [--views start,0768] [--base http://localhost:3090] [--site pozo-agua-dulce] [--turns 12]
What the moving sea costs to draw on this machine's graphics chip: the scene with ?stillsea and the scene as it is, in two tabs, by turns, so that whatever else the machine does hits both alike. Milliseconds a picture, the median and in brackets the
fastest quarter. Use a production build (next build, next start), and nothing heavy beside it.

all    a whole picture
move   one of a device that can't keep up, while the camera moves: fewer pixels, the splats painted from the front (not for the headset)
rest   one where only the sea moves and the splats' picture is kept (not for the headset: every picture is a whole one there)

headset stands for one eye, 1260 x 1320 with the splats drawn straight into the picture as in VR, not for a headset's speed: a phone's or a headset's chip is some ten to twenty times slower than this one and slow at other things. This only compares versions.
"""
import argparse
from playwright.sync_api import sync_playwright
from page import browser, context, open_scene, views

READY = """async view => { const T = window.__trialScene; if (view) window.__trialView(...view); T.effects.setBirds(false); window.__seaTime = 200; T.camera.updateMatrixWorld(); T.effects.update(0, 0, T.camera); await new Promise(r => setTimeout(r, 1300)); T.renderer.setAnimationLoop(null);
  const gl = T.renderer.getContext(); return [gl.drawingBufferWidth, gl.drawingBufferHeight, T.spark.activeSplats]; }"""
TIME = """([kind, times, isHeadset]) => { const { renderer, scene, camera, spark, meshAntialias: M, effects } = window.__trialScene, gl = renderer.getContext(), pixel = new Uint8Array(4), finish = () => gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel); const apart = effects.onlySeaMoves() && !isHeadset;
  M.setApart(kind !== 'move' && apart); if (kind === 'move') M.setHurried(0.7); if (kind === 'rest' && !apart) return 0; const draw = () => M.render(scene, camera, spark, kind === 'rest'); draw(); finish(); const a = performance.now(); for (let i = 0; i < times; i++) draw(); finish(); const t = (performance.now() - a) / times; M.setHurried(null); return t; }"""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["computer", "phone", "headset"]); ap.add_argument("place"); ap.add_argument("--views", default="start"); ap.add_argument("--base", default="http://localhost:3090"); ap.add_argument("--site", default="pozo-agua-dulce"); ap.add_argument("--turns", type=int, default=12)
    a = ap.parse_args(); named = views(a.place); kinds = [("all", 2)] if a.what == "headset" else [("all", 2), ("move", 3), ("rest", 4)]
    with sync_playwright() as p:
        b = browser(p); c = context(b, a.what); pages = {"still": open_scene(c, a.base, a.site, "stillsea"), "moving": open_scene(c, a.base, a.site)}
        for v in a.views.split(","):
            size = {}; took = {}
            for k, pg in pages.items(): pg.bring_to_front(); size[k] = pg.evaluate(READY, named[v])
            for i in range(a.turns):
                for k in (list(pages) if i % 2 else list(pages)[::-1]):
                    for kind, n in kinds: took.setdefault((k, kind), []).append(pages[k].evaluate(TIME, [kind, n, a.what == "headset"]))
            q = lambda k, kind: "%.2f (%.2f)" % tuple(sorted(took[k, kind])[len(took[k, kind]) // n] for n in (2, 4)); w, h, n = size["moving"]
            print(f"{a.what} {v}, {w} x {h}, {n} splats: " + "   ".join(f"{kind} {q('still', kind)} -> {q('moving', kind)}" if kind != "rest" else f"only the sea {q('moving', kind)}" for kind, _ in kinds), flush=True)
        print("the consoles:", [x for pg in pages.values() for x in pg.problems[:2]] or "clean"); b.close()


if __name__ == "__main__": main()

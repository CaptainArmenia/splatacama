"""page.py: opens a scene in a browser for the check_*.py scripts beside it, with hooks.js, and waits until all of it has loaded

Views are written e,n,u>e,n,u@fov: from where to where, in metres east, north and up from the site's centre, and the vertical field of view in degrees. views.json, in the place's work folder, has names for some.
SHADER=<file>, for all of them: the page with this text in place of the pixel shader of its shore of boulders, to try a change without building the app. sea_shader.mjs writes it from the app's source. window.__seaSwapped counts the shaders it was put into: none, and the picture shows the old one.
SEA=<folder>, for all of them too: a file in there (<site>_sea_v1.bin, <site>_rocks_v1.webp ...) in place of the app's of the same name, to look at a new one before it is anywhere. pg.given lists those that were asked for: none, and the picture shows the old ones.
"""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"]          # (without these Chromium draws on the processor: slow, and not what a visitor's graphics chip does)
PHONE = "Mozilla/5.0 (Linux; Android 14; SM-G991B) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/138.0.0.0 Mobile Safari/537.36"
HEADSET = "Mozilla/5.0 (X11; Linux x86_64; Quest 3) AppleWebKit/537.36 (KHTML, like Gecko) OculusBrowser/40.0.0 Chrome/138.0.0.0 VR Safari/537.36"
SCREENS = dict(computer=(1440, 900, 2, None), phone=(360, 780, 3, PHONE), headset=(1260, 1320, 1, HEADSET))          # width, height, pixels per point, what the browser calls itself (phones and headsets get the light files)

SWAP = """(text => { const make = WebGL2RenderingContext.prototype.shaderSource, end = 'fades) : sea;\\n  }'; WebGL2RenderingContext.prototype.shaderSource = function (shader, source) {
  const from = source.indexOf('\\n  varying vec3 vTide;'), to = source.lastIndexOf(end);
  if (from > 0 && to > from && /gl_FragColor|pc_fragColor/.test(source)) { source = source.slice(0, from) + text + source.slice(to + end.length); window.__seaSwapped = (window.__seaSwapped || 0) + 1; }
  return make.call(this, shader, source); }; })"""


def browser(p, engine="chromium"): return p.chromium.launch(args=CHROME + (["--disable-web-security"] if os.environ.get("BUCKET") else [])) if engine == "chromium" else getattr(p, engine).launch()          # BUCKET=1: for a build on this machine that loads from the bucket, which lets in the live address only


def context(b, screen="computer", **more):
    w, h, dpr, name = SCREENS[screen]; return b.new_context(**{**dict(viewport=dict(width=w, height=h), device_scale_factor=dpr), **(dict(user_agent=name) if name else {}), **more})


def give(pg, path):
    def answer(route): pg.given.append(os.path.basename(path)); route.fulfill(path=path, headers={"Access-Control-Allow-Origin": "*"})
    return answer


def open_scene(c, base, site, query="", bare=True):
    """A page with the scene in it. page.problems: what its console complained about"""
    pg = c.new_page(); pg.problems = []; pg.asked = []; pg.given = []; pg.add_init_script(path=HERE + "/hooks.js")
    for f in sorted(os.listdir(os.environ["SEA"])) if os.environ.get("SEA") else []:
        if f.endswith((".bin", ".webp")): pg.route(re.compile("/" + re.escape(f) + r"(\?|$)"), give(pg, os.path.join(os.environ["SEA"], f)))
    if os.environ.get("SHADER"): pg.add_init_script(f"{SWAP}({json.dumps(open(os.environ['SHADER']).read())})")
    pg.on("pageerror", lambda e: pg.problems.append("!! " + str(e)[:400])); pg.on("request", lambda r: pg.asked.append(r.url))
    pg.on("console", lambda m: pg.problems.append(m.text[:600]) if m.type in ("error", "warning") and "GPU stall" not in m.text and "GL Driver" not in m.text else None)
    pg.goto(f"{base}/scene/{site}" + (f"?{query}" if query else ""), timeout=120000); pg.wait_for_function("window.__trialView && document.querySelector('canvas')", timeout=120000); pg.wait_for_timeout(1200)
    for _ in range(300):
        if not pg.locator("text=/Cargando|Procesando|Preparando|Descargando/").count(): break
        pg.wait_for_timeout(200)
    pg.wait_for_timeout(1000)
    if bare: pg.add_style_tag(content="[data-gsplat-container] ~ *, .glass, header, nav, aside, nextjs-portal { opacity: 0 !important }")
    return pg


def views(place):          # the named ones of a place, and 'start', the scene's own
    f = f"{place}/views.json"; return {"start": None, **(json.load(open(f)) if os.path.exists(f) else {})}


def view(text, named):
    if text in named: return named[text]
    at, _, fov = text.partition("@"); a, b = ([float(v) for v in part.split(",")] for part in at.split(">")); return [a, b, float(fov) if fov else None]

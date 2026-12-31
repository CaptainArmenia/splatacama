"""page.py: opens a scene in a browser for the check_*.py scripts beside it, with hooks.js, and waits until all of it has loaded

Views are written e,n,u>e,n,u@fov: from where to where, in metres east, north and up from the site's centre, and the vertical field of view in degrees. views.json, in the place's work folder, has names for some.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"]          # (without these Chromium draws on the processor: slow, and not what a visitor's graphics chip does)
PHONE = "Mozilla/5.0 (Linux; Android 14; SM-G991B) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/138.0.0.0 Mobile Safari/537.36"
HEADSET = "Mozilla/5.0 (X11; Linux x86_64; Quest 3) AppleWebKit/537.36 (KHTML, like Gecko) OculusBrowser/40.0.0 Chrome/138.0.0.0 VR Safari/537.36"
SCREENS = dict(computer=(1440, 900, 2, None), phone=(360, 780, 3, PHONE), headset=(1260, 1320, 1, HEADSET))          # width, height, pixels per point, what the browser calls itself (phones and headsets get the light files)


def browser(p, engine="chromium"): return p.chromium.launch(args=CHROME + (["--disable-web-security"] if os.environ.get("BUCKET") else [])) if engine == "chromium" else getattr(p, engine).launch()          # BUCKET=1: for a build on this machine that loads from the bucket, which lets in the live address only


def context(b, screen="computer", **more):
    w, h, dpr, name = SCREENS[screen]; return b.new_context(**{**dict(viewport=dict(width=w, height=h), device_scale_factor=dpr), **(dict(user_agent=name) if name else {}), **more})


def open_scene(c, base, site, query="", bare=True):
    """A page with the scene in it. page.problems: what its console complained about"""
    pg = c.new_page(); pg.problems = []; pg.asked = []; pg.add_init_script(path=HERE + "/hooks.js"); pg.on("pageerror", lambda e: pg.problems.append("!! " + str(e)[:400])); pg.on("request", lambda r: pg.asked.append(r.url))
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

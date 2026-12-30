"""Screenshots of a scene with its surroundings in the local app, from given places (metres east, north, up from the
scene's centre), with nothing of the page over them.

usage: uv run --no-project --with playwright==1.63.0 --with pillow python tools/surround_shots.py <base url> <site> <out.jpg> [--bubble] [--cols 2] [--size 1280x760] [--scale 1] [--query "a=b"] "e,n,u>e,n,u" ...
(a view starting with S shows the splats alone, with L the land alone)
"""
import argparse, io, time, json, re, os
from PIL import Image
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("site"); ap.add_argument("out"); ap.add_argument("views", nargs="+"); ap.add_argument("--bubble", action="store_true"); ap.add_argument("--cols", type=int, default=2)
ap.add_argument("--size", default="1280x760"); ap.add_argument("--scale", type=float, default=1.0); ap.add_argument("--wait", type=float, default=1.2); ap.add_argument("--query", default=""); ap.add_argument("--swap", action="append", default=[], help="<file name in the page>=<local file served instead>; may be given more than once"); ap.add_argument("--dpr", type=float, default=1); ap.add_argument("--land", help="the .json of the land version whose files are swapped in: its numbers go into the page's own entry (a version made from another number of photos was read as nonsense: a white wedge and a jagged skyline, Ña María, 28 Dec 2026)")
a = ap.parse_args(); W, H = map(int, a.size.split("x")); t0 = time.time()
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"]); pg = b.new_page(viewport=dict(width=W, height=H), device_scale_factor=a.dpr); errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)[:300])); pg.on("console", lambda m: errors.append(m.text[:300]) if m.type == "error" else None)
    if a.swap:                                                                # (from a small server of its own: handed over by Playwright, a file of 150 MB closes the browser)
        import functools, http.server, threading
        class Q(http.server.SimpleHTTPRequestHandler):
            def translate_path(self, path): return FILES.get(path.strip("/"), "/nonexistent")
            def log_message(self, *_): pass
        FILES = {str(k): q.split("=")[1] for k, q in enumerate(a.swap)}; srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Q); threading.Thread(target=srv.serve_forever, daemon=True).start()
        for k, q in enumerate(a.swap): pg.route(f"**/{q.split('=')[0]}", lambda r, q_=None, k=k: r.continue_(url=f"http://127.0.0.1:{srv.server_port}/{k}"))
    if a.land and a.swap and os.path.exists(a.land):          # (from the small server as well: a page handed over by Playwright itself may not load anything from this machine)
        import tempfile, urllib.request
        J = json.load(open(a.land)); t = urllib.request.urlopen(f"{a.base}/scene/{a.site}").read().decode(); i = t.find("_land.bin"); part = t[i:i + 1200] if i >= 0 else ""
        for k in ("columns", "rows", "inner", "photos", "evenRows"):
            if k in J: part = re.sub(r'(\\?"' + k + r'\\?":)[0-9.]+', lambda m: m.group(1) + str(J[k]), part, count=1)
        if J.get("middle"): part = re.sub(r'(\\?"middle\\?":\{[^}]*?\\?"metres\\?":)[0-9.]+', lambda m: m.group(1) + str(J["middle"]["metres"]), part, count=1)
        part = re.sub(r'\\?"aboveFar\\?":[^,]+,', "", part, count=1)          # (land_satellite.py: from how many metres on the picture from above is a satellite's)
        if J.get("aboveFar"): part = re.sub(r'(\\?")above(\\?":)', lambda m: f'{m[1]}aboveFar{m[2]}{int(J["aboveFar"])},{m[1]}above{m[2]}', part, count=1)
        if i >= 0 and part != t[i:i + 1200]:
            page_ = tempfile.NamedTemporaryFile("w", suffix=".html", delete=False); page_.write(t[:i] + part + t[i + 1200:]); page_.close(); FILES["page"] = page_.name; pg.route(f"**/scene/{a.site}?*", lambda r: r.continue_(url=f"http://127.0.0.1:{srv.server_port}/page"))
    pg.goto(f"{a.base}/scene/{a.site}?{'entorno=burbuja' if a.bubble else ''}&{a.query}"); pg.wait_for_function("window.__trialView && document.querySelector('canvas')", timeout=90000)
    pg.wait_for_timeout(1500)
    for _ in range(200):
        if not pg.locator("text=/Cargando|Procesando|Preparando|Descargando/").count(): break
        pg.wait_for_timeout(250)
    pg.wait_for_timeout(1500); pg.add_style_tag(content="[data-gsplat-container] ~ *, .glass, header, nav, aside, nextjs-portal { opacity: 0 !important }")
    shots = []
    for v in a.views:
        show = v[0] if v[0] in "SL" else ""; v = v[len(show):]                # "S..." the splats alone, "L..." the land alone
        pg.evaluate("([s, l]) => window.__trialShow?.(s, l)", [show != "L", show != "S"])
        f, t = ([float(q) for q in part.split(",")] for part in v.split(">")); pg.evaluate("([a, b]) => window.__trialView(a, b)", [f, t]); pg.wait_for_timeout(int(a.wait * 1000))
        shots.append(Image.open(io.BytesIO(pg.screenshot())).convert("RGB"))
    b.close()
    'page' in (FILES if a.swap else {}) and os.remove(FILES['page'])
w, h = int(W * a.scale), int(H * a.scale); rows = -(-len(shots) // a.cols); sheet = Image.new("RGB", (w * a.cols, h * rows))
for i, s in enumerate(shots): sheet.paste(s.resize((w, h), Image.LANCZOS), ((i % a.cols) * w, (i // a.cols) * h))
sheet.save(a.out, quality=90); print(f"{len(shots)} views, {time.time() - t0:.0f} s", "errors:" if errors else "", errors[:5])

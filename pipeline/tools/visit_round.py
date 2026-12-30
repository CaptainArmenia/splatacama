"""visit_round.py <base> <computer|phone|headset> <out dir> <site> [steps]   opens a scene as a visitor does, on any address (the live app too), and drags the view all the way round:
<site>_<which>_<k>.jpg at each step, then two from higher up. Prints files loaded, errors, load time. Needs no __trialView. headset: a Quest's browser before entering VR (its own file is loaded; the VR view itself is not tried)."""
import sys, time, os
from playwright.sync_api import sync_playwright
B, which, O, s = sys.argv[1:5]; n = int(sys.argv[5]) if len(sys.argv) > 5 else 8; os.makedirs(O, exist_ok=True); phone = which == "phone"
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"] + (["--disable-web-security"] if os.environ.get("BUCKET") else []))          # BUCKET=1: a local production build that loads from the bucket, which lets in the live address only
    cx = b.new_context(**(p.devices["iPhone 14"] if phone else dict(viewport=dict(width=1500, height=900), device_scale_factor=1.4, **(dict(user_agent="Mozilla/5.0 (X11; Linux x86_64; Quest 3) AppleWebKit/537.36 (KHTML, like Gecko) OculusBrowser/38.0.0 Chrome/132.0.0.0 VR Safari/537.36") if which == "headset" else {})))); pg = cx.new_page(); err = []; got = []
    pg.on("pageerror", lambda e: err.append(str(e)[:200])); pg.on("console", lambda m: err.append(m.text[:200]) if m.type in ("error", "warning") and "GPU stall" not in m.text else None)
    pg.on("response", lambda r: got.append((r.status, r.url.rsplit("/", 1)[-1].split("%2F")[-1])) if ("_land_" in r.url or r.status >= 400) else None); t = time.time()
    pg.goto(f"{B}/scene/{s}"); pg.wait_for_selector("canvas", timeout=60000); pg.wait_for_timeout(1500)
    for _ in range(400):
        if not pg.locator("text=/Cargando|Procesando|Preparando|Descargando/").count(): break
        pg.wait_for_timeout(250)
    a = time.time() - t; pg.wait_for_timeout(2500); v = pg.viewport_size; W, H = v["width"], v["height"]
    shot = lambda k: pg.screenshot(path=f"{O}/{s}_{which}_{k}.jpg", type="jpeg", quality=92)
    def drag(dx, dy):  # 2 pi of turn per screen height dragged (OrbitControls)
        x, y = W / 2 - dx / 2, H * .45 - dy / 2; pg.mouse.move(x, y); pg.mouse.down(); pg.mouse.move(x + dx / 2, y + dy / 2, steps=6); pg.mouse.move(x + dx, y + dy, steps=6); pg.mouse.up(); pg.wait_for_timeout(1300)
    shot(0)
    for k in range(1, n):
        if phone:  # the mouse stands in for a finger; the phone's narrow screen takes the turn in two halves
            drag(H / n / 2, 0); drag(H / n / 2, 0)
        else: drag(H / n, 0)
        shot(k)
    drag(0, H * .08); shot("up1"); drag(H / 2 if not phone else W * .8, 0); shot("up2")
    print(which, s, f"{a:.0f} s", sorted(set(got)), "errors:", err[:4]); b.close()

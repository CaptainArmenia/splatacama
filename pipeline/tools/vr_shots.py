"""Screenshots of a site's VR mode, in an emulated Meta Quest 3 (Meta's IWER runtime injected into Chromium).

Usage: vr_shots.py <base url> <id> <out prefix> ["step,step,..."]
  steps: yaw:<degrees> turns the head (left positive), pitch:<degrees> tilts it (up positive),
         walk:<x>:<y>:<seconds> pushes the left stick (y negative is forward), wait:<seconds>,
         js:<expression> or jsfile:<path> runs in the page, shot:<name> saves <out prefix>_<name>.jpg (both eyes, side by side).
  Default: a look round the horizon.
Environment: UA=<user agent> (default a Quest 3's); EYE="1260x1320" the size of one eye's image (0.75 of the Quest 3's default 1680x1760);
  LOCAL_FILES as in app_shots.py.
The emulator's file: viewer-test/iwer.min.js (iwer 2.7.0 from jsdelivr). Run with playwright:
  uv run -q --no-project --python 3.12 --with playwright==1.63.0 python tools/vr_shots.py ...
This shows what VR draws, not how fast the headset draws it.
"""
import os
import sys

from playwright.sync_api import sync_playwright

base, sid, out = sys.argv[1:4]
steps = (sys.argv[4] if len(sys.argv) > 4 else
         "shot:0,yaw:90,shot:90,yaw:180,shot:180,yaw:270,shot:270").split(",")
ew, eh = (int(v) for v in os.environ.get("EYE", "1260x1320").split("x"))
here = os.path.dirname(os.path.abspath(__file__))
iwer = open(os.path.join(here, "..", "viewer-test", "iwer.min.js")).read()
UA = ("Mozilla/5.0 (X11; Linux x86_64; Quest 3) AppleWebKit/537.36 (KHTML, like Gecko) OculusBrowser/40.0.0 "
      "Chrome/138.0.0.0 VR Safari/537.36")
UA = os.environ.get("UA", UA)  # e.g. a computer's, for Spark's full splat budget (a Quest's is 500k)
SETUP = """
const device = new IWER.XRDevice(IWER.metaQuest3, { stereoEnabled: true });
device.installRuntime({ forceInstall: true });
device.position.set(0, 1.6, 0);
window.__xrDevice = device;
"""
with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
    ctx = b.new_context(viewport={"width": 2 * ew, "height": eh}, user_agent=UA)
    pg = ctx.new_page()
    errors = []
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.add_init_script(iwer + SETUP)
    if "localhost" in base:
        def cors(route):
            resp = route.fetch()
            route.fulfill(response=resp, headers={**resp.headers, "access-control-allow-origin": "*"})
        pg.route("**/*.r2.dev/**", cors)
    for item in filter(None, os.environ.get("LOCAL_FILES", "").split(",")):
        name, path = item.split("=", 1)
        pg.route(f"**/{name}", lambda route, path=path: route.fulfill(
            path=path, headers={"access-control-allow-origin": "*", "content-type": "application/octet-stream"}))
    pg.goto(f"{base}/scene/{sid}", timeout=120000)
    pg.wait_for_selector("text=Ver en VR", timeout=180000)
    pg.click("text=Ver en VR")
    pg.wait_for_timeout(8000)  # the session starts, Spark sorts and picks its level of detail
    yaw = pitch = 0.0
    def look():
        pg.evaluate("""([yaw, pitch]) => {
            const d = window.__xrDevice, cy = Math.cos(yaw / 2), sy = Math.sin(yaw / 2), cp = Math.cos(pitch / 2),
              sp = Math.sin(pitch / 2);
            d.quaternion.set(cy * sp, sy * cp, -sy * sp, cy * cp);
        }""", [yaw * 3.14159265 / 180, pitch * 3.14159265 / 180])
    for step in steps:
        kind, _, rest = step.partition(":")
        if kind == "yaw":
            yaw = float(rest); look(); pg.wait_for_timeout(2500)
        elif kind == "pitch":
            pitch = float(rest); look(); pg.wait_for_timeout(2500)
        elif kind == "walk":
            x, y, seconds = (float(v) for v in rest.split(":"))
            pg.evaluate("([x, y]) => window.__xrDevice.controllers.left.updateAxes('thumbstick', x, y)", [x, y])
            pg.wait_for_timeout(int(seconds * 1000))
            pg.evaluate("() => window.__xrDevice.controllers.left.updateAxes('thumbstick', 0, 0)")
            pg.wait_for_timeout(2000)
        elif kind == "wait":
            pg.wait_for_timeout(int(float(rest) * 1000))
        elif kind == "js":
            print("js:", pg.evaluate(rest))
        elif kind == "jsfile":
            print("js:", pg.evaluate(open(rest).read()))
        elif kind == "shot":
            pg.screenshot(path=f"{out}_{rest}.jpg", quality=92)
    print("console errors:", errors[:5])
    b.close()

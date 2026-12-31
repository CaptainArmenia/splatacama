"""clip.py: a film of a scene's sea as the page draws it, one picture for every step of its clock, so it plays at the true speed however slow the recording is

Usage: tools/moving_sea/browser.sh tools/moving_sea/clip.py <base url> <site> <out.mp4> <view> <from second> <to second> [pictures a second, 30]
  view: e,n,u>e,n,u@fov, or a name of the place's views.json (PLACE=<its work folder>, moving_sea/<site> if not given). SIZE=1280x720, DPR=1.5 (pixels per point), QUERY=<the address's own settings>
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import page as P
from playwright.sync_api import sync_playwright

base, site, out, view, t0, t1, *rest = sys.argv[1:]; t0, t1, fps = float(t0), float(t1), float(rest[0]) if rest else 30.0
w, h = (int(v) for v in os.environ.get("SIZE", "1280x720").split("x"))
with sync_playwright() as p:
    b = P.browser(p); pg = P.open_scene(P.context(b, viewport=dict(width=w, height=h), device_scale_factor=float(os.environ.get("DPR", 1.5))), base, site, os.environ.get("QUERY", ""))
    pg.evaluate("([a, z, f]) => window.__trialView(a, z, f)", P.view(view, P.views(os.environ.get("PLACE", f"moving_sea/{site}")))); pg.wait_for_timeout(2500)
    film = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(fps), "-c:v", "mjpeg", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    n = round((t1 - t0) * fps)
    for i in range(n):
        pg.evaluate("t => { window.__seaTime = t; return new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))) }", t0 + i / fps)
        film.stdin.write(pg.screenshot(type="jpeg", quality=95))
    film.stdin.close(); film.wait(); print(out, n, "pictures", os.path.getsize(out) // 1000, "KB", pg.problems[:3]); b.close()

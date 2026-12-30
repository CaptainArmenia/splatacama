"""Score a trained .ply against photos through the app's renderer (Spark, viewer-test/spark.html), each photo drawn
from its exact pose and pinhole intrinsics at the dataset's resolution: PSNR, SSIM and LPIPS per photo and their
means, and the PSNR left after the best affine colour change of the render (exposure and white balance taken out).
For photos held out of the training, this is the number that says how the model will look in the app; a
trainer's own evaluation says how it looks in the trainer.

Usage: eval_views.py <dataset dir with sparse/0 and images/> <file.ply relative to viewer-test/, in the model's frame>
       <out dir> --photos DJI_0019.JPG ... [--blur plain|aa] [--renders <dir of ready renders named <photo stem>.png>]
With --masks <dir> (tools/site_masks.py) each photo is also scored on its masked part alone: the ground the app draws
from the splat, leaving out the far ground that the terrain mesh replaces.
With --renders nothing is drawn: the given pictures (e.g. Brush's eval_30000/) are scored instead. Draw and score
in two runs (--render-only, then --renders <out dir>): pycolmap and torch each bring an OpenMP runtime and crash
together in one process.
"""
import argparse
import os

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("ply")
ap.add_argument("out_dir")
ap.add_argument("--photos", nargs="+", required=True)
ap.add_argument("--blur", default="plain")
ap.add_argument("--renders")
ap.add_argument("--render-only", action="store_true", help="draw the pictures and stop; score them in a second run with --renders")
ap.add_argument("--masks", help="dir of site masks from site_masks.py: also score the masked part of each photo")
ap.add_argument("--splat-frame", help="scene id: the file is an exported .splat in the app's frame (tools/ply_to_splat.py), not the model's")
ap.add_argument("--extra", default="", help="more page parameters, e.g. ext=1 (see viewer-test/spark.html)")
ap.add_argument("--settle", type=float, default=3.0, help="seconds to let the sort catch up after each move")
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

if not args.renders:
    import pycolmap
    from playwright.sync_api import sync_playwright
    rec = pycolmap.Reconstruction(os.path.join(args.dataset, "sparse", "0"))
    by_name = {im.name: im for im in rec.images.values()}
    cam = rec.cameras[by_name[args.photos[0]].camera_id]
    W, H = cam.width, cam.height
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
        Rv, centre, k, frame = np.eye(3), np.zeros(3), 1.0, "&up=0,0,1&scale=1"
        if args.splat_frame:  # the app's frame: x east, y down, z north, turned by the heading, 0.8 units across, drawn at 10x
            import json
            import math
            cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scenes.json")))[args.splat_frame]
            h = math.radians(cfg["heading"])
            Rv = np.array([[math.cos(h), 0, math.sin(h)], [0, 1, 0], [-math.sin(h), 0, math.cos(h)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
            centre, k, frame = np.array(cfg["center"]), 0.8 / cfg["diameter"] * 10, ""
        page.goto(f"http://localhost:8765/spark.html?file={args.ply}{frame}&blur={args.blur}&bg=%23000000" + ("&" + args.extra if args.extra else ""))
        page.wait_for_function("window.__ready || window.__error", timeout=600_000)
        if page.evaluate("window.__error"):
            raise SystemExit(page.evaluate("window.__error"))
        for name in args.photos:
            im = by_name[name]
            c = rec.cameras[im.camera_id]
            fx, fy, cx, cy = (c.params[0], c.params[0], c.params[1], c.params[2]) if c.model.name == "SIMPLE_PINHOLE" else c.params[:4]
            T = im.cam_from_world()
            R = T.rotation.matrix()
            c2w = np.eye(4)
            c2w[:3, :3], c2w[:3, 3] = Rv @ R.T, (Rv @ (-R.T @ np.array(T.translation) - centre)) * k
            page.evaluate("([m, fx, fy, cx, cy, w, h]) => window.__setCamera(m, fx, fy, cx, cy, w, h)",
                          [c2w.ravel().tolist(), fx, fy, cx, cy, W, H])
            page.wait_for_timeout(int(args.settle * 1000))
            page.screenshot(path=os.path.join(args.out_dir, os.path.splitext(name)[0] + ".png"))
        browser.close()

if args.render_only:
    raise SystemExit(0)
import lpips
import torch
from skimage.metrics import structural_similarity
net = lpips.LPIPS(net="alex", verbose=False)
net_map = lpips.LPIPS(net="alex", verbose=False, spatial=True) if args.masks else None
rows, site = [], []


def matched_psnr(a, b):
    """PSNR after the best affine colour change of the render (3x3 matrix and offset, least squares): what is left
    when exposure and white balance differences between the photos are taken out (as gsplat's colour-corrected PSNR)."""
    a, b = a.reshape(-1, 3), b.reshape(-1, 3)
    X = np.column_stack([b, np.ones(len(b), np.float32)])
    M = np.linalg.lstsq(X[::7], a[::7], rcond=None)[0]
    return float(10 * np.log10(1 / np.mean((a - np.clip(X @ M, 0, 1)) ** 2)))



for name in args.photos:
    stem = os.path.splitext(name)[0]
    photo = Image.open(os.path.join(args.dataset, "images", name)).convert("RGB")
    render = Image.open(os.path.join(args.renders or args.out_dir, stem + ".png")).convert("RGB")
    if render.size != photo.size:
        render = render.resize(photo.size, Image.LANCZOS)
    a, b = np.asarray(photo, np.float32) / 255, np.asarray(render, np.float32) / 255
    psnr = float(10 * np.log10(1 / np.mean((a - b) ** 2)))
    ssim, ssim_map = structural_similarity(a, b, channel_axis=2, data_range=1.0, full=True)
    t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None] * 2 - 1
    with torch.no_grad():
        lp = float(net(t(a), t(b)))
    rows.append((psnr, float(ssim), lp, matched_psnr(a, b)))
    line = f"{name}: PSNR {psnr:.2f} dB ({rows[-1][3]:.2f} colour-matched), SSIM {ssim:.3f}, LPIPS {lp:.3f}"
    if args.masks:
        m = np.asarray(Image.open(os.path.join(args.masks, stem + ".png")).convert("L").resize(photo.size, Image.NEAREST)) > 127
        with torch.no_grad():
            lp_map = net_map(t(a), t(b))[0, 0].numpy()
        if m.sum() < 100:  # the site is out of this photo's frame: nothing to score
            line += "; site not in the frame"
        else:
            site.append((float(10 * np.log10(1 / np.mean((a - b)[m] ** 2))), float(ssim_map[m].mean()), float(lp_map[m].mean()),
                         matched_psnr(a[m], b[m])))
            line += f"; site only ({m.mean() * 100:.0f}% of the frame): {site[-1][0]:.2f} dB ({site[-1][3]:.2f}), {site[-1][1]:.3f}, {site[-1][2]:.3f}"
    print(line, flush=True)
m = np.mean(rows, axis=0)
print(f"mean of {len(rows)}: PSNR {m[0]:.2f} dB ({m[3]:.2f} colour-matched), SSIM {m[1]:.3f}, LPIPS {m[2]:.3f}")
if site:
    m = np.mean(site, axis=0)
    print(f"mean of {len(site)}, site only: PSNR {m[0]:.2f} dB ({m[3]:.2f} colour-matched), SSIM {m[1]:.3f}, LPIPS {m[2]:.3f}")

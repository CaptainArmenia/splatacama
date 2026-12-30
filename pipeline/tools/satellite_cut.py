"""satellite_cut.py <scene> [--half 2400] [--picture region/src/cbers_20241206.tif]     -> env2/<scene>/sat2.npz: the free 2 m satellite picture (CBERS-4A, INPE, CC BY 4.0: the scene's page must name it) round a scene
rgb (values of the map's Sentinel-2 picture, uint16), nir, cloud (0 to 100); north up, 1 m a pixel, `half` metres each way of the scene's middle. land_satellite.py makes it by itself and lines it up. region_cbers.py made the picture for the app's map; it holds the clear days already.
Run with: uv run -q --offline --no-project --python 3.12 --with numpy --with rasterio --with opencv-python-headless python tools/satellite_cut.py ..."""
import argparse, json, os
import cv2, numpy as np, rasterio
from rasterio.warp import transform
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--half", type=float, default=2400.); ap.add_argument("--picture", default="region/src/cbers_20241206.tif"); a = ap.parse_args(); W = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); cfg = json.load(open(f"{W}/scenes.json"))[a.scene]
n = int(2 * a.half); yy, xx = np.mgrid[0:n, 0:n]; e, no = xx + .5 - a.half, a.half - yy - .5; la, lo = cfg["lat"] + no / 110850., cfg["lng"] + e / (111320. * np.cos(np.radians(cfg["lat"])))          # (metres to degrees as in surround_sat.py, so that its shift holds)
with rasterio.open(f"{W}/{a.picture}") as f:
    k = slice(None, None, 100); X, Y = transform("EPSG:4326", f.crs, lo[k, k].ravel(), la[k, k].ravel()); cx, cy = ~f.transform * (np.array(X), np.array(Y)); A = np.stack([e[k, k].ravel(), no[k, k].ravel(), np.ones(cx.size)], 1); px, py = (np.linalg.lstsq(A, c, rcond=None)[0] for c in (cx, cy)); assert np.abs(A @ px - cx).max() < 1 and np.abs(A @ py - cy).max() < 1
    u, v = (q[0] * e + q[1] * no + q[2] for q in (px, py)); x0, y0 = int(max(u.min() - 4, 0)), int(max(v.min() - 4, 0)); raw = f.read(window=rasterio.windows.Window(x0, y0, int(u.max() - x0 + 8), int(v.max() - y0 + 8))).astype(np.float32)
q = np.stack([cv2.remap(b, (u - x0 - .5).astype(np.float32), (v - y0 - .5).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for b in raw], -1).clip(0, 65535)
out = f"{W}/env2/{a.scene}/sat2.npz"; np.savez(out, rgb=q[..., :3].astype(np.uint16), nir=q[..., 3].astype(np.uint16), cloud=q[..., 4].clip(0, 100).astype(np.uint8), half=a.half, step=1.); print(f"{out}: {n} x {n} px, 1 m each; cloud or shadow on {(q[..., 4] > 20).mean():.2%}")

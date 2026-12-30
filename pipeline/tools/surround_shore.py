"""Surroundings from the photos: the shoreline from the satellite picture.

The elevation data's coast is off by 20-30 m and has none of its rocks. The satellite (Sentinel-2 brought to 2.5 m,
region/src/s2_sr_*.tif: red, green, blue, near infrared) tells water, which is dark in the near infrared, from land;
surf, white in all four, is water too; dark rock is land.

usage: uvp (with rasterio, opencv-python-headless) tools/surround_shore.py <scene id> <dir> [--picture ...]
Writes <dir>/shore.npz: water (0-1), foam (0-1), rock (0-1, bare dark rock by the water), n x n, north up, `half` metres each way
"""
import argparse, json, os
import cv2
import numpy as np
import rasterio
from rasterio.warp import transform
from scipy.ndimage import distance_transform_edt, map_coordinates
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("dir"); ap.add_argument("--picture", default="region/src/s2_sr_19JBH_20260321_rgbn.tif"); ap.add_argument("--half", type=float, default=4500.0); ap.add_argument("--check", default="checks/env2")
a = ap.parse_args(); W = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); cfg = json.load(open(os.path.join(W, "scenes.json")))[a.scene]; lat, lng = cfg["lat"], cfg["lng"]
step = 2.5; n = int(2 * a.half / step); yy, xx = np.mgrid[0:n, 0:n]; e = (xx + .5) * step - a.half; no = a.half - (yy + .5) * step; f32 = lambda m: m.astype(np.float32)
with rasterio.open(os.path.join(W, a.picture)) as f:
    k = slice(None, None, 60); X, Y = transform("EPSG:4326", f.crs, (lng + e[k, k] / (111320.0 * np.cos(np.radians(lat)))).ravel(), (lat + no[k, k] / 110850.0).ravel()); inv = ~f.transform; cx, cy = inv * (np.array(X), np.array(Y)); A = np.stack([e[k, k].ravel(), no[k, k].ravel(), np.ones(cx.size)], 1); px, py = np.linalg.lstsq(A, cx, rcond=None)[0], np.linalg.lstsq(A, cy, rcond=None)[0]
    u, v = px[0] * e + px[1] * no + px[2], py[0] * e + py[1] * no + py[2]; x0, y0 = int(max(u.min() - 4, 0)), int(max(v.min() - 4, 0)); raw = f.read(window=rasterio.windows.Window(x0, y0, int(u.max() - x0 + 8), int(v.max() - y0 + 8))).astype(np.float32)
s = cv2.remap(raw.transpose(1, 2, 0), f32(u - x0 - .5), f32(v - y0 - .5), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); R, G, B, I = (s[..., k] for k in range(4)); vis = (R + G + B) / 3
D = np.load(os.path.join(a.dir, "dem_patch.npz")); sea, h, st = float(D["sea"]), float(D["half"]), float(D["step"]); Z = map_coordinates(D["z"], [(h - no) / st, (e + h) / st], order=1, mode="nearest") - sea + (e ** 2 + no ** 2) / (2 * 6371000 * 1.15)
g = lambda m, sg: cv2.GaussianBlur(f32(m), (0, 0), sg)
nd = (G - I) / (G + I + 60); wet = g(nd, .8)
# water: greener than near infrared. Surf: bright, and as blue as it is red (land is redder than blue by a third)
white = np.clip((vis - 900) / 900, 0, 1) * np.clip((B / np.maximum(R, 1) - .82) / .12, 0, 1); water = (wet > .07) | ((g(white, .8) > .3) & (wet > -.12)); water &= Z < 12
c, lab, stat, _ = cv2.connectedComponentsWithStats(water.astype(np.uint8), connectivity=4); water = (stat[lab, cv2.CC_STAT_AREA] > 4000) & (lab > 0)               # joined to the open sea
disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)); water = cv2.morphologyEx(cv2.morphologyEx(water.astype(np.uint8), cv2.MORPH_OPEN, disc), cv2.MORPH_CLOSE, disc) > 0        # inlets and spits a few metres wide are more than the mesh can follow
soft = g(water, .9); water = soft > .5
# islands: rocks close to the coast, or real ones. The rest are wave crests
c, lab, stat, _ = cv2.connectedComponentsWithStats((~water).astype(np.uint8), connectivity=4); size = stat[:, cv2.CC_STAT_AREA] * step ** 2; size[0] = 0; big = np.flatnonzero(size > 2e5); shore_ = distance_transform_edt(~np.isin(lab, big)) * step; near_ = np.full(c, 1e9); np.minimum.at(near_, lab.ravel(), shore_.ravel())
drop = (size < 60) | ((size < 6000) & (near_ > 60 + 2.2 * np.sqrt(size))); drop[0] = False; soft = np.where(cv2.dilate(drop[lab].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, np.maximum(soft, .9), soft); water = soft > .5; print(f"{int(drop.sum())} specks in the sea dropped, {int((~drop & (size > 0)).sum())} pieces of land kept")
off = distance_transform_edt(water) * step; inl = distance_transform_edt(~water) * step
foam = g(white * water * (off < 120), .7); landlum = cv2.blur(f32(np.where(water, 0, vis)), (41, 41)) / np.maximum(cv2.blur(f32(~water), (41, 41)), 1e-3); rock = np.clip((.86 * landlum - vis) / np.maximum(.25 * landlum, 1), 0, 1) * ~water * np.clip((70 - inl) / 40, 0, 1)
old = Z < .8; moved = (off - inl)[(np.hypot(e, no) < 600) & (old ^ cv2.erode(old.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))]; print(f"water {water.mean():.1%} of the square (elevation data: {old.mean():.1%});", f"within 600 m the coast moves by {np.percentile(moved, [16, 50, 84]).round()} m (minus: inland)" if len(moved) else "no coast within 600 m")
np.savez(os.path.join(a.dir, "shore.npz"), water=f32(soft), foam=f32(foam), rock=f32(rock), half=a.half, step=step)
m = (np.abs(e) < 600) & (np.abs(no) < 600); w = int(np.sqrt(m.sum())); pic = np.clip((s[..., :3] - 200) / 2400, 0, 1) ** .6 * 255; mk = np.stack([rock * 255, foam * 255, water * 160], -1); t = np.concatenate([pic[m].reshape(w, w, 3), mk[m].reshape(w, w, 3)], 1).clip(0, 255).astype(np.uint8); cv2.imwrite(os.path.join(a.check, "shore.jpg"), cv2.resize(t[..., ::-1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), [cv2.IMWRITE_JPEG_QUALITY, 92])

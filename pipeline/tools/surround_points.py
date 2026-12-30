"""Surroundings from the photos, step 3: the points the photos agree on.

A pixel's depth (surround_stereo.py) counts when other photos' depths lead to the same place: into the other photo and
back it must land within `--px` pixels, in at least `--views` photos. Writes <dir>/points.npz: xyz (float32, metres
east, north, up from the centre), rgb, views (how many agree), photo, dist (to the photo), size, a pixel's width
there, and angle, how far apart (degrees) the photos that agree see it from: under one its distance is a guess.

usage: tools/dap/.venv/bin/python tools/surround_points.py <dir> [--stereo stereo_full] [--step 2]
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

import surround_skyline

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--stereo", default="stereo_full"); ap.add_argument("--px", type=float, default=1.5)
ap.add_argument("--views", type=int, default=2); ap.add_argument("--cost", type=float, default=0.55); ap.add_argument("--step", type=int, default=2)
a = ap.parse_args()
dev = torch.device("mps")
c = np.load(os.path.join(a.dir, "cameras.npz"), allow_pickle=True); names, R, C = c["names"], c["R"], c["C"]
z0 = np.load(next(p for n in names if os.path.exists(p := os.path.join(a.dir, a.stereo, f"{n}.npz"))))["depth"]; H, W = z0.shape; scale = H / float(c["H"]); F = float(c["F"]) * scale
LOWEST = -.006 if "level" in c.files else -.03          # how far down sky can be: no farther than the sea's horizon, once the scene is level


OPEN = np.load(os.path.join(a.dir, "open.npz"))["open"] if os.path.exists(os.path.join(a.dir, "open_before.npz")) else None
assert len(names) < 255, "photos are counted in one byte here and in all that follows: tools/surround_fewer.py first"


def read(i):
    p = os.path.join(a.dir, a.stereo, f"{names[i]}.npz")
    if not os.path.exists(p): return np.zeros((H, W), np.float32), np.zeros((H, W, 3), np.uint8)
    z = np.load(p); d = np.where(z["cost"] < a.cost * 100, z["depth"], 0).astype(np.float32)
    im = cv2.imread(os.path.join(str(c["photos"]), str(names[i])))
    # (clouds have structure too, and with small photo sets two photos readily agree on where they'd stand: not land)
    # (that rule also takes pale sand under a hazy sky for sky: where sky_land.py has put the masks right, open.npz is asked instead. Ña María's slopes had no points until 28 Dec 2026)
    if OPEN is not None: s = OPEN[i] == 1
    else: s, w = surround_skyline.undistorted(c, i, W // 2, H // 2, F / 2); s = surround_skyline.sky(s, w[..., 2], LOWEST)
    s = cv2.dilate(s.astype(np.uint8), np.ones((5, 5), np.uint8)); d[cv2.resize(s, (W, H), interpolation=cv2.INTER_NEAREST) > 0] = 0
    return d, cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)[..., ::-1]     # the lens's bend is under a pixel or two: fine for a colour


with ThreadPoolExecutor(8) as ex: got = list(ex.map(read, range(len(names))))
D = torch.zeros((len(got), H, W), device=dev)
for i_, g in enumerate(got): D[i_] = torch.from_numpy(g[0]); got[i_] = (None, g[1])          # (one by one, and not kept twice: 250 photos took more than 15 GB)
Rt = torch.tensor(R.astype(np.float32), device=dev); Ct = torch.tensor(C.astype(np.float32), device=dev)
n = len(names); xs = []
yy, xx = torch.meshgrid(torch.arange(a.step // 2, H, a.step, device=dev), torch.arange(a.step // 2, W, a.step, device=dev), indexing="ij")
yy, xx = yy.reshape(-1), xx.reshape(-1)
for i in range(n):
    torch.mps.empty_cache()
    d = D[i][yy, xx]; ok = d > 0
    if ok.sum() < 100: continue
    v, u, d = yy[ok], xx[ok], d[ok]
    x = torch.stack([(u + .5 - W / 2) / F, (v + .5 - H / 2) / F, torch.ones_like(d)], -1)
    P = (x * d[:, None]) @ Rt[i] + Ct[i]; count = torch.zeros_like(d); acc = P.clone(); apart = torch.zeros_like(d); to = torch.nn.functional.normalize(P - Ct[i], dim=1)
    for j in range(n):
        if j == i or np.linalg.norm(C[j] - C[i]) < 0.8: continue
        q = (P - Ct[j]) @ Rt[j].T; z = q[:, 2]; zz = z.clamp(min=0.1)
        uj, vj = q[:, 0] / zz * F + W / 2, q[:, 1] / zz * F + H / 2
        inside = (z > 1) & (uj >= 0) & (vj >= 0) & (uj < W) & (vj < H)
        dj = torch.where(inside, D[j][vj.long().clamp(0, H - 1), uj.long().clamp(0, W - 1)], torch.zeros_like(z))
        Pj = (torch.stack([q[:, 0] / zz, q[:, 1] / zz, torch.ones_like(z)], -1) * dj[:, None]) @ Rt[j] + Ct[j]
        b = (Pj - Ct[i]) @ Rt[i].T; bz = b[:, 2].clamp(min=0.1)
        e = torch.hypot(b[:, 0] / bz - x[:, 0], b[:, 1] / bz - x[:, 1]) * F
        good = (dj > 0) & (e < a.px * scale * 2) & ((bz - d).abs() < 0.08 * d)
        apart = torch.where(good, torch.maximum(apart, torch.linalg.cross(to, torch.nn.functional.normalize(P - Ct[j], dim=1)).norm(dim=1)), apart)
        count += good; acc += torch.where(good[:, None], Pj, torch.zeros_like(Pj))
    k = count >= a.views
    xyz = (acc / (count + 1)[:, None])[k]
    col = got[i][1][v[k].cpu().numpy(), u[k].cpu().numpy()]
    xs.append((xyz.cpu().numpy(), col, count[k].cpu().numpy().astype(np.uint8), np.full(int(k.sum()), i, np.uint8), d[k].cpu().numpy(), (d[k] / F).cpu().numpy(), torch.rad2deg(torch.asin(apart[k].clamp(max=1))).cpu().numpy().astype(np.float16)))
xyz, rgb, views, photo, dist, size, angle = (np.concatenate(q) for q in zip(*xs))
np.savez(os.path.join(a.dir, "points.npz"), xyz=xyz, rgb=rgb, views=views, photo=photo, dist=dist, size=size, angle=angle)
r = np.hypot(xyz[:, 0], xyz[:, 1])
print(f"{len(xyz) / 1e6:.1f}M points; by distance from the centre:", {f"{a_}-{b_} m": f"{((r >= a_) & (r < b_)).sum() / 1e3:.0f}k" for a_, b_ in ((20, 40), (40, 60), (60, 100), (100, 200), (200, 400), (400, 1000), (1000, 5000))})

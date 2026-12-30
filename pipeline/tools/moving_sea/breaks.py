"""breaks.py <place>          step 5, after flat_photos.py and travel.py. Where the waves break: how often each place was white in the site's photos

The photos were taken over some minutes, while dozens of waves came in (here 35 photos in 8 minutes), so together they show how much of the time there is foam at a place: its sandbars stay white, its channels green. Foam is what is lighter than the water at that distance from the shore; the water is the darkest tenth of all places and moments there.
Writes breaks.npz (share: of the time under foam; W0 at bx: the water's colour by distance; how many photos saw a place) and breaks.jpg: share, that water, all photos' mean. It prints the share by distance. Here a fourth of the time within 60 m, a third to a half farther out.
"""
import glob, os, sys
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import gaussian_filter as gf, map_coordinates as mc
from place import LIGHT, Place, linear, srgb

p = Place(sys.argv[1]); names = [str(n)[4:8] for n in p.cameras()["names"]]; gain = np.load(p.scene + "/tone.npz")["gain"]; Y = LIGHT.astype(np.float32); k = 8          # 8 pixels of 25 cm: places of 2 m


def one(file):
    im = cv2.imread(file)[..., ::-1]; ok = im.sum(2) > 12; lin = linear(im.astype(np.float32) / 255) * gain[names.index(os.path.basename(file)[:4])]; h, w = ok.shape; n = ok.reshape(h // k, k, w // k, k).sum((1, 3)); a = (lin * ok[..., None]).reshape(h // k, k, w // k, k, 3).sum((1, 3)) / np.maximum(n, 1)[..., None]; a[n < 48] = np.nan; return a.astype(np.float32)


with ThreadPoolExecutor(6) as ex: A = np.stack(list(ex.map(one, sorted(glob.glob(p.at("plan/[0-9]*.jpg"))))))
lum = A @ Y; seen = np.isfinite(lum); f = np.load(p.at("field.npz")); west, east, south, north = p.plan; E, N = np.meshgrid(np.arange(west, east, 2.) + 1, np.arange(north, south, -2.) - 1); ix, iy = (E + f["X"]) / f["P"] - .5, (N + f["X"]) / f["P"] - .5; x = mc(f["off"], [iy, ix], order=1); sea = mc(f["wet"].astype(float), [iy, ix], order=0) > .5
bx = np.arange(0, 420, 6.); W0 = []
for b in bx:
    v = A[:, sea & (x >= b - 3) & (x < b + 7)].reshape(-1, 3); v = v[np.isfinite(v[:, 0])]
    if len(v) < 200: W0.append([np.nan] * 3); continue
    l = v @ Y; lo, hi = np.percentile(l, [4, 16]); W0.append(v[(l >= lo) & (l <= hi)].mean(0))
W0 = np.array(W0); ok = np.isfinite(W0[:, 0]); W0 = gf(np.stack([np.interp(bx, bx[ok], W0[ok, i]) for i in range(3)], 1), (1.6, 0), mode="nearest")
water = np.stack([np.interp(x, bx, W0[:, i]) for i in range(3)], -1); lw = water @ Y; foam = np.nanpercentile(lum[:, sea & (x < 350)], 97); cover = np.clip((lum - lw * 1.12) / (foam * .92 - lw * 1.12), 0, 1); cover[~seen] = np.nan
cnt = seen.sum(0); s = 3.; share = gf(np.where(seen, cover, 0).sum(0) * sea, s) / np.maximum(gf(cnt * sea.astype(float), s), .05); share[~sea] = 0; print(f"{len(A)} photos; a place is on {np.median(cnt):.0f} of them")
for b in range(0, 360, 30):
    q = sea & (x >= b) & (x < b + 30) & (cnt > 5)
    if q.any(): print(f"  {b:3d} to {b + 30:3d} m out: under foam {', '.join('%2.0f' % (100 * v) for v in np.percentile(share[q], [10, 50, 90]))} % of the time (10, 50, 90 % of the places)")
np.savez(p.at("breaks.npz"), share=share.astype(np.float32), cnt=cnt, x=x, sea=sea, W0=W0, bx=bx, E=E, N=N); mean = np.where(seen.any(0)[..., None], np.nan_to_num(A).sum(0) / np.maximum(cnt, 1)[..., None], 0)
cv2.imwrite(p.at("breaks.jpg"), cv2.resize(np.concatenate([np.repeat((share * 255)[..., None], 3, -1), srgb(water)[..., ::-1] * sea[..., None], srgb(mean)[..., ::-1]], 1).astype(np.uint8), None, fx=2, fy=2))

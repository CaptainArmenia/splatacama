"""land_twin.py <scene> <version> --in "e,n;..." --from e,n --to e,n [--turn 20] [--keep mask.npz] [--soft 1.5] --pic out.jpg [--dry]
A stretch of ground that no photo shows, right beside one that is known: its heights and its picture become a turned copy of the known one (boulders and all), where land_patch.py's quilt of small pieces would leave a bare slab. The place --from comes to lie on --to,
turned by --turn degrees (against the clock). --in: the stretch; --keep: what land_photo.py --mask says a photo shows, left alone. INVENTED ground: the boulders are real ones, but they lie elsewhere (the strip behind the edge at the second Pirca Las Locitas, 28 Dec 2026). The version must not be live."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
from shore_lib import Land
from near_middle import painted
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("version"); ap.add_argument("--in", dest="within", required=True); ap.add_argument("--from", dest="source", required=True); ap.add_argument("--to", required=True); ap.add_argument("--turn", type=float, default=20); ap.add_argument("--tilt", default="0,0", help="how much the ground climbs a metre to the east and to the north: the copy goes up with it"); ap.add_argument("--keep"); ap.add_argument("--soft", type=float, default=1.5); ap.add_argument("--pic", required=True); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
A, name = f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.version}"
from scene_check import deployed, versions
if a.version in versions(deployed(), visitor.site(a.scene))[:2]: sys.exit(f"{a.version} is live: copy it to a new version first")
L = Land(A, name); P = np.array([[float(v) for v in q.split(",")] for q in a.within.strip().split(";")]); S0, T0 = (np.array([float(v) for v in q.split(",")]) for q in (a.source, a.to)); w = np.radians(a.turn); Rt = np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]]); px = .05; lo, hi = P.min(0) - 3, P.max(0) + 3; M, N = ((hi - lo) / px).astype(int); back = lambda x, y: np.moveaxis(np.stack([x - T0[0], y - T0[1]], -1) @ Rt + S0, -1, 0)          # (x @ Rt turns back)
m = cv2.fillPoly(np.zeros((N, M), np.uint8), [np.stack([(P[:, 0] - lo[0]) / px, (hi[1] - P[:, 1]) / px], 1).round().astype(np.int32)], 1); gx, gy = np.meshgrid(lo[0] + (np.arange(M) + .5) * px, hi[1] - (np.arange(N) + .5) * px)
if a.keep: z = np.load(a.keep); s = cv2.remap(z["seen"].astype(np.uint8), ((gx - z["lo"][0]) / z["px"] - .5).astype(np.float32), ((z["top"] - gy) / z["px"] - .5).astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0); s = cv2.morphologyEx(cv2.morphologyEx(s, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)); m &= 1 - s
deep = cv2.distanceTransform(m, cv2.DIST_L2, 5) * px; share = lambda x, y: (lambda t: t * t * (3 - 2 * t))(np.clip(cv2.remap(deep.astype(np.float32), ((x - lo[0]) / px - .5).astype(np.float32), ((hi[1] - y) / px - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) / a.soft, 0, 1))


def look(t, x, y):          # a picture's colours at places on the ground (the sheet as it was)
    H, W = t.shape[:2]; th, r = np.arctan2(x, y) % (2 * np.pi), np.hypot(x, y); g = th / 2 / np.pi * L.cols; j = np.floor(g).astype(int) % L.cols; f = g - np.floor(g); v = np.zeros(r.shape)
    for c in np.unique(j): q = j == c; k = (c + 1) % L.cols; v[q] = np.interp(r[q], R_[:, c], V_[:, c]) * (1 - f[q]) + np.interp(r[q], R_[:, k], V_[:, k]) * f[q]
    return cv2.remap(t, (th / 2 / np.pi * W - .5).astype(np.float32), (v * H - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


R_, V_ = L.R[L.inner:].copy(), L.row[L.inner:].copy(); T = {f: t for f in ("land", "above") if (t := cv2.imread(f"{A}/{name}_{f}.webp")) is not None}; shot = {f: look(t, *back(gx, gy)) for f, t in T.items()}; was = look(T.get("above", T["land"]), gx, gy)
th = np.arange(L.cols) / L.cols * 2 * np.pi; X, Y = L.R * np.sin(th), L.R * np.cos(th); t = share(X, Y) * ~L.ins; k = t > 0; xs, ys = back(X[k], Y[k]); old = L.Z.copy(); ground = painted(A, name); de, dn = map(float, a.tilt.split(",")); L.Z[k] = old[k] * (1 - t[k]) + (ground(xs, ys) + de * (X[k] - xs) + dn * (Y[k] - ys)) * t[k]
jj = np.round((np.arctan2(xs, ys) % (2 * np.pi)) / 2 / np.pi * L.cols).astype(int) % L.cols; rr = np.hypot(xs, ys); ii = np.array([np.abs(L.R[L.inner:, c] - q).argmin() + L.inner for c, q in zip(jj, rr)], int).reshape(-1); far = t[k] > .5; at = np.argwhere(k)[far]
for f in ("wet", "rough", "stand", "photo"): v = getattr(L, f); v[at[:, 0], at[:, 1]] = v[ii[far], jj[far]]
print(f"{name}: {k.sum()} points of the mesh, {(old - L.Z)[k].min():.1f} to {(old - L.Z)[k].max():.1f} m down; {m.sum() * px * px:.0f} m2; {L.wet[k].mean():.0%} of it water")
if not a.dry: L.save(name)
for f, pic in T.items():
    H, W = pic.shape[:2]; az = np.unwrap(np.arctan2(P[:, 0], P[:, 1])); cols = np.arange(int(az.min() / 2 / np.pi * W) - 3, int(az.max() / 2 / np.pi * W) + 4); Q = L.texels(H, W, cols, 2); s = share(Q[..., 0], Q[..., 1]); rows = np.flatnonzero((s.reshape(H, 2, -1).max(1) > 0).any(1)); y0, y1 = rows[0], rows[-1] + 1; Q, s = Q[y0 * 2:y1 * 2], s[y0 * 2:y1 * 2, :, None]
    new = cv2.remap(shot[f], ((Q[..., 0] - lo[0]) / px - .5).astype(np.float32), ((hi[1] - Q[..., 1]) / px - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); half = lambda q: q.reshape(y1 - y0, 2, len(cols), -1).mean(1); keep = pic[y0:y1].copy(); keep[:, cols % W] = (keep[:, cols % W].astype(np.float32) * (1 - half(s)) + half(new * s)).round().clip(0, 255).astype(np.uint8); pic[y0:y1] = keep
    if a.dry: continue
    for g_, small in ((f, 0), (f"{f}_4k", 1)):
        p = f"{A}/{name}_{g_}.webp"
        if os.path.exists(p): o = pic if not small else cv2.resize(pic, cv2.imread(p).shape[1::-1], interpolation=cv2.INTER_AREA); cv2.imwrite(p[:-5] + ".new.webp", o, [cv2.IMWRITE_WEBP_QUALITY, (90 if not small else 88) if f == "land" else 84]); os.replace(p[:-5] + ".new.webp", p)
s = share(gx, gy)[..., None]; out = was * (1 - s) + shot.get("above", shot["land"]) * s; cv2.imwrite(a.pic, np.hstack([was, out]).clip(0, 255).astype(np.uint8), [1, 90]); print(f"{a.pic}: before, after; {lo.round(1).tolist()} to {hi.round(1).tolist()}, north up")

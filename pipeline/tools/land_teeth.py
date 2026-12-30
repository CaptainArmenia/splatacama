"""land_teeth.py <scene> <land version> <finished splats> [--do] [--smooth e,n,r] [--from 6] [--reach 75] [--high .3] [--list 12]
Last look at the painted ground against the finished splats: teeth of the old sheet that stand over the rocks beside them (a dark comb on a ridge, seen from above). shore_carve.py lowers the sheet under the rocks it has points for; between the near
ground and the shore's reach few of its points lie, there the front of a ridge went down and its back stayed, with a ragged border between them (second Pirca Las Locitas, 27 m from the pirca, 28 Dec 2026).
A tooth: narrower than 2.5 m, --high metres over the ground round it, with solid splats within a metre, and higher than the highest of them: it comes down to that. (Don't sharpen this: measured at 35 cm instead of a metre, or with a narrower
window, it cut real edges on the plain.) What is left of the comb goes with --smooth: within r metres of the place the sheet comes down to an even slope through its low points (never up).
Without --do it only lists; with it the version's _land.bin is rewritten (the first one stays as <version>_land.bin.before_teeth). LOOK at the place before and after. Seconds, 2 GB."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
from scipy import ndimage as ni
from shore_lib import Land
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "version", "splats")]; ap.add_argument("--do", action="store_true"); ap.add_argument("--smooth", action="append", default=[]); ap.add_argument("--from", dest="near", type=float, default=6); ap.add_argument("--reach", type=float, default=75); ap.add_argument("--high", type=float, default=.3); ap.add_argument("--list", type=int, default=12); a = ap.parse_args()
A = f"{visitor.WORK}/env2/app"; site = visitor.site(a.scene); name = f"{site}_land_{a.version}"; L = Land(A, name); g = visitor.load(a.scene, a.splats); cell, half = .125, a.reach + 5; n = int(2 * half / cell); disc = lambda m: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(m / cell)) + 1,) * 2)
th = np.arange(L.cols) / L.cols * 2 * np.pi; E_, N_ = L.R * np.sin(th), L.R * np.cos(th); ax = (np.arange(n) + .5) * cell - half; e, m = np.meshgrid(ax, ax); r = np.hypot(e, m); t = (np.arctan2(e, m) % (2 * np.pi)) / (2 * np.pi) * L.cols; c0 = t.astype(int) % L.cols; w = (t - t.astype(int)).astype(np.float32)          # (every column has rings of its own)
fine = np.geomspace(max(.2, L.R[1].min()), half * 1.45, 1600); Zf = np.stack([np.interp(fine, L.R[:, c], L.Z[:, c]) for c in range(L.cols)] , 1).astype(np.float32); Zf = np.concatenate([Zf, Zf[:, :1]], 1); row = np.interp(np.log(np.maximum(r, fine[0])), np.log(fine), np.arange(len(fine))).astype(np.float32); G = cv2.remap(Zf, (c0 + w).astype(np.float32), row, cv2.INTER_LINEAR)
bare = cv2.dilate(cv2.erode(G, disc(1.25)), disc(1.25)); k = (g["opacity"] > .5) & (np.abs(g["enu"][:, :2]) < half - .2).all(1); p = g["enu"][k]; q = ((p[:, :2] + half) / cell).astype(int); top = np.full((n, n), -1e6, np.float32); np.maximum.at(top, (q[:, 1], q[:, 0]), p[:, 2].astype(np.float32)); top = cv2.dilate(top, disc(1.))
u, v = ((E_ + half) / cell - .5).astype(np.float32), ((N_ + half) / cell - .5).astype(np.float32); at = lambda F, how=cv2.INTER_LINEAR: cv2.remap(F, u, v, how, borderValue=float(-1e6)); b, h = at(bare), at(top, cv2.INTER_NEAREST); inside = (L.R > a.near) & (L.R < a.reach) & ~L.wet; bad = inside & (L.Z - b > a.high) & (h > -1e5) & (L.Z > h + .08); aim = np.maximum(b, h); grown = ni.binary_dilation(np.concatenate([bad] * 3, 1), np.ones((3, 3)))[:, L.cols:2 * L.cols] & inside & (L.Z - b > .1) & (h > -1e5) & (L.Z > h)
lab, c = ni.label(grown); rows = []
for i, s in enumerate(ni.find_objects(lab), 1):
    f = lab[s] == i; d = (L.Z[s] - aim[s])[f]
    if bad[s][f].any(): j = np.unravel_index(np.argmax(np.where(f, L.Z[s] - aim[s], -9)), f.shape); rows.append((float(d.max()), int(f.sum()), E_[s][j], N_[s][j], L.Z[s][j], i))
rows.sort(reverse=True); ok = np.isin(lab, [r_[5] for r_ in rows]); print(f"{name}: {len(rows)} teeth over the splats beside them ({int(ok.sum()):,} points of the sheet)"); [print(f"  {d:.1f} m too high at {x:.1f},{y:.1f},{z:.1f} ({m_} points, {np.hypot(x, y):.0f} m out)") for d, m_, x, y, z, _ in rows[:a.list]]
if a.do and (rows or a.smooth):
    f = f"{A}/{name}_land.bin"; keep = f + ".before_teeth"; os.path.exists(keep) or os.link(f, keep); L.Z = np.where(ok, np.minimum(L.Z, aim), L.Z)
    for q in a.smooth:
        x, y, m = (float(v) for v in q.split(",")); low = ni.minimum_filter(L.Z, (3, 5), mode=("nearest", "wrap")); even = ni.gaussian_filter(low, (1.2, 2.2), mode=("nearest", "wrap")); w_ = np.clip(1.6 * (1 - np.hypot(E_ - x, N_ - y) / m), 0, 1) * ~L.wet; new = L.Z + w_ * (np.minimum(L.Z, even) - L.Z); print(f"  round {x:g},{y:g}: {int((L.Z - new > .05).sum())} points down, by {float((L.Z - new).max()):.1f} m at most"); L.Z = new
    L.save(name); print("-> written; the first one:", os.path.basename(keep))

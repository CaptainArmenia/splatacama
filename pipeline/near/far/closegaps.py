"""closegaps.py <scene> <in.splat> <out.splat> [--also <in> <out>[@most splats]] [--in "e,n;e,n;..." ...] [--reach 20] [--pic out.jpg] [--dry]     small gaps in the ground of a finished scene, closed with ground from right beside them
What no photo looks into (behind a dead shrub, under a rock's edge) stays without splats. Farther out the painted ground shows there and nobody notices; within some 18 m that ground lies deep under a slope, painted nearly black (near_middle.py: right in a pit and between a wall's
stones), so the page shows a black hole in open ground (Majada Tia Elsa, 30 Dec 2026). tools/open_face/find.py names such places. Seen from straight above: open spots of --least m2 or more whose rim is even ground, within --reach metres of the middle; the finished splats beside them are copied
in, a hand's breadth at a time (quilt() in shore_tops.py), moved, not turned, onto a surface stretched from rim to rim. An uneven rim (a pit, a crack, what lies between two walls) is left open and named, and so are the scene's real hollows (near.hollows in scenes.json, --not "e,n,r;...": a well's mouth), what is larger than --most, and water on the painted ground (--land <version>). --in closes a place all the same, and closes nothing else.
Every file gets the same pieces from the same places, each from its own splats; with "@1000000" as many of its least visible splats go out as it takes. INVENTED ground: say so. LOOK at the picture: before | after, from straight above (magenta: open), the closed spots outlined."""
import argparse, os, sys, time; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools")); import cv2, numpy as np, visitor
from scipy import ndimage as ni
from near_middle import above
from shore_tops import quilt
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "src", "out")]; ap.add_argument("--also", nargs="*", default=[]); ap.add_argument("--in", dest="inn", nargs="*", default=[]); ap.add_argument("--reach", type=float, default=20.); ap.add_argument("--least", type=float, default=.03); ap.add_argument("--px", type=float, default=.02); ap.add_argument("--rough", type=float, default=.12, help="metres by which the rim's ground may leave its plane"); ap.add_argument("--even", type=float, default=.5, help="share of the rim that has to be that even"); ap.add_argument("--far", type=float, default=3.5, help="metres from the gap from which ground is taken")
ap.add_argument("--most", type=float, default=6., help="square metres"); ap.add_argument("--not", dest="no", default=""); ap.add_argument("--land"); ap.add_argument("--pic"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args(); t0 = time.time(); px = a.px; M = 2 * a.reach + 2; N = int(M / px); files = [(a.src, a.out, 0)] + [(a.also[j], a.also[j + 1].split("@")[0], int((a.also[j + 1].split("@") + ["0"])[1])) for j in range(0, len(a.also) - 1, 2)]; G = [visitor.load(a.scene, f) for f, _, _ in files]
put = lambda e, n: (((n * -1 + M / 2) / px).astype(int), ((e + M / 2) / px).astype(int)); near = [np.flatnonzero((np.abs(g["enu"][:, :2]) < M / 2 - .1).all(1)) for g in G]; views = [above(g, (0, 0), M, N, heights=True) for g in G]; im, solid, top = views[0]; col = im / np.maximum(solid, .05)[..., None]; y, x = np.mgrid[:N, :N]; E, NO = (x + .5) * px - M / 2, M / 2 - (y + .5) * px; r = np.hypot(E, NO)
hand = np.zeros((N, N), np.uint8)
for t in a.inn: P = np.array([[float(v) for v in p.split(",")] for p in t.split(";")]); cv2.fillPoly(hand, [np.round(np.stack([(P[:, 0] + M / 2) / px, (M / 2 - P[:, 1]) / px], 1)).astype(np.int32)], 1)
hole = (np.min([v[1] for v in views], 0) < .5) & (r < a.reach) & ((hand > 0) if a.inn else True); real = [[float(v) for v in q.split(",")[:3]] for q in [*(G[0]["cfg"].get("near") or {}).get("hollows", []), *a.no.split(";")] if q]
if not a.inn:
    for e_, n_, r_ in real: hole &= np.hypot(E - e_, NO - n_) > r_
    if a.land: from shore_lib import Land; L = Land(f"{visitor.WORK}/env2/app", f"{visitor.site(a.scene)}_land_{a.land}"); b = (np.arctan2(E, NO) / 2 / np.pi % 1 * L.cols).astype(int) % L.cols; row = np.zeros(E.shape, int); o_ = np.argsort(b.ravel(), kind="stable"); [row.reshape(-1).__setitem__(q, np.searchsorted(L.R[:, b.flat[q[0]]], r.flat[q]).clip(0, L.rows - 1)) for q in np.split(o_, np.flatnonzero(np.diff(b.ravel()[o_])) + 1)]; hole &= ~ni.binary_dilation(L.wet[row, b], iterations=int(.5 / px))
lab, m = ni.label(ni.binary_closing(np.pad(hole, 6), iterations=4)[6:-6, 6:-6], np.ones((3, 3))); made = [[] for _ in G]; shut = np.zeros((N, N), bool); left = []; area = 0.
for k, s in enumerate(ni.find_objects(lab), 1):
    o = lab[s] == k; size = (o & hole[s]).sum() * px * px
    if size < a.least: continue
    if size > a.most and not a.inn: left.append((size, f"{E[s][o].mean():.1f},{NO[s][o].mean():.1f}", f"larger than {a.most:g} m2")); continue
    w = int(a.far / px); s = tuple(slice(max(q.start - w, 0), min(q.stop + w, N)) for q in s); c = 4; s = tuple(slice(q.start, q.start + (q.stop - q.start) // c * c) for q in s); o = ni.binary_dilation(lab[s] == k, iterations=2) & (solid[s] < .85); ok = (solid[s] > .8) & (np.min([v[1][s] for v in views], 0) > .5); z = np.where(ok, top[s], np.nan); h, l = z.shape; at = f"{E[s][o].mean():.1f},{NO[s][o].mean():.1f}"
    with np.errstate(all="ignore"): import warnings; warnings.simplefilter("ignore"); z4 = np.nanmedian(z.reshape(h // c, c, l // c, c).transpose(0, 2, 1, 3).reshape(h // c, l // c, -1), 2)
    v4 = np.isfinite(z4)
    if v4.sum() < 50: left.append((size, at, "nothing solid round it")); continue
    i = ni.distance_transform_edt(~v4, return_distances=False, return_indices=True); low = ni.gaussian_filter(ni.percentile_filter(z4[i[0], i[1]], 25, 7), 1.); o4 = o.reshape(h // c, c, l // c, c).any((1, 3)); d4 = ni.distance_transform_edt(~o4) * px * c; ring = v4 & (d4 > .03) & (d4 < .4); Y, X = np.mgrid[:h // c, :l // c] * (px * c)
    if ring.sum() < 12: left.append((size, at, "no rim")); continue
    A = np.c_[X[ring], Y[ring], np.ones(ring.sum())]; q = low[ring]; u = np.ones(len(q), bool)
    for _ in range(12): f = np.linalg.lstsq(A[u], q[u], rcond=None)[0]; e = q - A @ f; u = np.abs(e - np.median(e[u])) < max(a.rough, 1.2 * np.percentile(np.abs(e), 40))
    even = (np.abs(e) < a.rough).mean(); slope = float(np.hypot(*f[:2]))
    if not a.inn and (even < a.even or slope > .7): left.append((size, at, f"its rim is uneven ({even:.0%} within {a.rough} m, slope {slope:.0%})")); continue
    P4 = X * f[0] + Y * f[1] + f[2]; res = np.where(ring, np.clip(low - P4, -2 * a.rough, 2 * a.rough), 0); wt = ring * 1.; num, den = (sum(ni.gaussian_filter(v, b) * b for b in (2, 5, 12)) for v in (res * wt, wt)); base = np.where(o4 | (d4 < .1), P4 + num / np.maximum(den, 1e-6), low); up = lambda v: cv2.resize(v.astype(np.float32), (l, h), interpolation=cv2.INTER_LINEAR); lowf, basef = up(low), up(base)
    C = col[s].astype(np.float32); rel = np.where(ok, top[s] - lowf, 0); src = ok & (np.abs(rel) < .1) & (solid[s] > .9) & ~ni.binary_dilation(o, iterations=3); src = ni.binary_opening(src, iterations=2); tr = {"at": np.full((h, l, 2), -1, np.int32), "add": np.zeros((h, l, 4), np.float32)}
    T, done, used = quilt(np.concatenate([C, (rel.clip(-.3, .3) * 200)[..., None]], -1).astype(np.float32), ok & ~o, o, src, q=2, s=12, step=6, trace=tr); done &= o
    if not done.any(): left.append((size, at, "no even ground beside it to copy")); continue
    area += done.sum() * px * px; shut[s] |= done; ti, tj = np.nonzero(done); si, sj = tr["at"][ti, tj].T; key = si * l + sj; n_ = []
    for g, I, vw, out in zip(G, near, views, made):
        i_, j_ = put(g["enu"][I, 0], g["enu"][I, 1]); i_, j_ = i_ - s[0].start, j_ - s[1].start; b = (i_ >= 0) & (j_ >= 0) & (i_ < h) & (j_ < l); I, i_, j_ = I[b], i_[b], j_[b]; t = g["enu"][I, 2] - lowf[i_, j_]; b = (t > -.3) & (t < .3); I, q = I[b], (i_ * l + j_)[b]; p = np.argsort(q, kind="stable"); I, q = I[p], q[p]; a0, a1 = np.searchsorted(q, key), np.searchsorted(q, key, side="right"); n = (a1 - a0) * (vw[1][s][ti, tj] < .8); w_ = np.repeat(np.arange(len(key)), n); J = I[np.repeat(a0, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)]
        mu = g["enu"][J] + np.stack([(tj - sj)[w_] * px, -(ti - si)[w_] * px, basef[ti, tj][w_] - lowf[si, sj][w_]], 1); out.append((J, mu, tr["add"][ti, tj][w_][:, :3])); n_.append(len(J))
    print(f"  closed {size:.2f} m2 at {at} ({even:.0%} of its rim even, slope {slope:.0%}): {' and '.join(f'{v:,}' for v in n_)} splats", flush=True)
for v in sorted(left, reverse=True)[:12]: print(f"  left open: {v[0]:.2f} m2 at {v[1]}: {v[2]}")
if len(left) > 12: print(f"  ... and {len(left) - 12} smaller ones")
after = []
for (f, out, cap), g, q in zip(files, G, made):
    J, mu, add = (np.concatenate([v[j] for v in q]) if q else np.zeros((0, 3) if j else 0, float if j else int) for j in range(3)); k = .8 / g["cfg"]["diameter"]; import math; hd = math.radians(g["cfg"]["heading"]); Rv = np.array([[math.cos(hd), 0, math.sin(hd)], [0, 1, 0], [-math.sin(hd), 0, math.cos(hd)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]); new = g["b"][J].copy(); new[:, :12] = np.ascontiguousarray((mu * k @ Rv.T).astype(np.float32)).view(np.uint8).reshape(-1, 12); new[:, 24:27] = (new[:, 24:27] + add).round().clip(0, 255); b = np.concatenate([g["b"], new]); gone = 0
    if cap and len(b) > cap: s_ = np.sort(g["sig"], 1); far = np.maximum(np.hypot(*g["enu"][:, :2].T) - 25, 6); w = np.r_[s_[:, 1] * s_[:, 2] * g["opacity"] / far ** 2, np.full(len(new), np.inf)]; gone = len(b) - cap; b = b[np.sort(np.argpartition(w, gone)[gone:])]
    if not a.dry: b.tofile(out + ".new"); os.replace(out + ".new", out)
    print(f"{os.path.basename(f)}: {len(new):,} copied in{f', {gone:,} of the least ones out for the limit' if gone else ''} -> {len(b):,}{'' if a.dry else ': ' + out} ; {time.time() - t0:.0f} s", flush=True); after.append(b)
print(f"{area:.2f} m2 closed with invented ground")
if a.pic and shut.any() and not a.dry:
    rows = []; L2, m2 = ni.label(ni.binary_dilation(shut, iterations=25)); edge = cv2.findContours(shut.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    for (f, out, _), v in zip(files, views):
        w = above(visitor.load(a.scene, out), (0, 0), M, N, heights=True); p = [(q[0] + (1 - q[1])[..., None] * np.array([255, 0, 255.])).clip(0, 255).astype(np.uint8)[..., ::-1].copy() for q in (v, w)]; [cv2.drawContours(q, edge, -1, (0, 255, 255), 1) for q in p[:1]]; rows.append(p)
    B = ni.find_objects(L2); B = sorted(B, key=lambda s: -shut[s].sum())[:8]; tiles = []
    for s in B:
        cy, cx = (s[0].start + s[0].stop) // 2, (s[1].start + s[1].stop) // 2; R = int(np.clip(max(s[0].stop - s[0].start, s[1].stop - s[1].start) * .6 + 20, 60, 160)); y0, x0 = np.clip(cy - R, 0, N - 2 * R), np.clip(cx - R, 0, N - 2 * R); t = np.hstack([cv2.resize(q[y0:y0 + 2 * R, x0:x0 + 2 * R], (360, 360), interpolation=cv2.INTER_CUBIC) for p in rows for q in p]); cv2.putText(t, f"{E[cy, cx]:.1f},{NO[cy, cx]:.1f}", (6, 20), 0, .6, (0, 0, 255), 2); tiles.append(t)
    cv2.imwrite(a.pic, np.vstack(tiles), [1, 92]); print(a.pic)

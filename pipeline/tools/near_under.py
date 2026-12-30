"""near_under.py <scene> <model.splat> <land version> [out.jpg] [--to 32]   how much of the model lies under the painted ground (the app's mesh), which then hides it: firm splats more than 3 and 20 cm under it, by
distance, and where the largest covered places are (metres east, north, how wide, how deep): those want near_sink.py --also=e,n,r. El Meteorito's ravine looked filled in because the painted ground stood up to 10 m
above its real floor. The picture: plan, north up: red = splats hidden, green = free, then the painted ground's height and the splats' lowest, blue low to red high."""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cv2, numpy as np, visitor
from scipy import ndimage as ni


def painted(name, to):          # the painted ground's height at (east, north), out to `to` metres
    app = f"{visitor.WORK}/env2/app/{name}"; j = json.load(open(app + ".json")); rows, cols, inner = j["rows"] + 1 + j["inner"], j["columns"], j["inner"]; v = np.frombuffer(open(app + "_land.bin", "rb").read(rows * cols * 4), "<u2").reshape(rows, cols, 2).astype(float) / 65535; R = j["near"] * np.exp(v[..., 0] * math.log(j["far"] / j["near"])); up = v[..., 1] - .5; Z = np.where(np.arange(rows)[:, None] < inner, up * 40, up * j["rise"] * R)
    RR = np.arange(0, to + 4, .05); G = np.stack([np.interp(RR, R[:, c], Z[:, c]) for c in range(cols)], 1); G = np.concatenate([G, G[:, :1]], 1); return lambda x, y: ni.map_coordinates(G, [np.hypot(x, y) / .05, (np.arctan2(x, y) % (2 * np.pi)) / (2 * np.pi) * cols], order=1, mode="nearest")


def covered(g, name, to, st=.25, least=3.):
    """(the firm splats' places, their distances, how far each is under the painted ground, plan of all, plan of the hidden, [(east, north, reach, m2, most depth) of the places of at least so many m2 where most are hidden])"""
    e = g["enu"]; r = np.hypot(e[:, 0], e[:, 1]); m = (g["opacity"] > .5) & (r < to); e, r = e[m], r[m]; d = painted(name, to)(e[:, 0], e[:, 1]) - e[:, 2]; n = int(2 * to / st); i, k = ((e[:, 0] + to) / st).astype(int).clip(0, n - 1), ((e[:, 1] + to) / st).astype(int).clip(0, n - 1)
    all_, hid, deep = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n)); np.add.at(all_, (k, i), 1); np.add.at(hid, (k, i), d > .2); np.maximum.at(deep, (k, i), d); lab, c = ni.label(ni.binary_opening((hid > .6 * all_) & (all_ > 1), np.ones((3, 3)))); L = []
    for q in range(1, c + 1):
        y = np.nonzero(lab == q); a = len(y[0]) * st * st
        if a >= least: L.append((y[1].mean() * st - to, y[0].mean() * st - to, max(np.ptp(y[0]), np.ptp(y[1])) * st / 2 + 1, a, deep[y].max()))
    return e, r, d, all_, hid, sorted(L, key=lambda q: -q[3])


tell = lambda L, most=5: "; ".join("{:.0f},{:.0f},{:.0f} ({:.0f} m2, {:.1f} m)".format(*q) for q in L[:most])
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("scene", "src", "land")]; ap.add_argument("out", nargs="?"); ap.add_argument("--to", type=float, default=32); a = ap.parse_args(); name = f"{visitor.site(a.scene)}_land_{a.land}"; e, r, d, all_, hid, L = covered(visitor.load(a.scene, os.path.abspath(a.src)), name, a.to); edges = [q for q in (0, 5, 10, 17, 24, 32, 45, 60, 80, 110) if q < a.to] + [a.to]
    print(a.scene, a.land, "firm splats under the painted ground (by more than 3 cm / 20 cm):", ", ".join(f"{p:g}-{q:g} m {(d[k] > .03).mean():.1%}/{(d[k] > .2).mean():.1%}" for p, q in zip(edges, edges[1:]) for k in [(r >= p) & (r < q)] if k.any()))
    if L: print("LOOK covered places (east, north, reach; m2, most depth): " + tell(L))
    if a.out:
        st = .25; n = len(all_); X, Y = np.meshgrid((np.arange(n) + .5) * st - a.to, (np.arange(n) + .5) * st - a.to); s = hid / np.maximum(all_, 1); im = np.full((n, n, 3), 70, np.uint8); im[all_ > 0] = np.stack([np.full_like(s, 40), 200 * (1 - s) + 30, 220 * s + 30], -1)[all_ > 0].astype(np.uint8); low = np.full((n, n), np.nan); o = np.argsort(-e[:, 2]); low[((e[o, 1] + a.to) / st).astype(int).clip(0, n - 1), ((e[o, 0] + a.to) / st).astype(int).clip(0, n - 1)] = e[o, 2]; lo, hi = np.percentile(e[:, 2], [.5, 99.5])
        hc = lambda z: cv2.applyColorMap((np.nan_to_num((z - lo) / (hi - lo)) * 255).clip(0, 255).astype(np.uint8), cv2.COLORMAP_TURBO); H = hc(low); H[np.isnan(low)] = 70; f = max(1, round(1000 / n)); T = [cv2.resize(t[::-1], None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST) for t in (im, hc(painted(name, a.to)(X.ravel(), Y.ravel()).reshape(X.shape)), H)]
        for t in T:
            for q in range(-int(a.to // 10) * 10, int(a.to) + 1, 10): w = int((q + a.to) / st * f); cv2.putText(t, str(q), (w - 12, 14), 0, .4, (255, 255, 255), 1); cv2.putText(t, str(q), (2, int((a.to - q) / st * f) + 4), 0, .4, (255, 255, 255), 1)
        cv2.imwrite(a.out, np.hstack(T), [1, 90])

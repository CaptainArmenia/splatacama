"""two_flights_splats.py <scene A> <scene B> <fit.npz: B in A> <B's file.splat or points.npz> <out>  [--gain r,g,b] [--odds r,g,b]   what was made in scene B's frame, carried into scene A's (tools/two_flights.py: neighbouring places)

Ña María's pircas stand 31 m apart: each is trained in its own scene, with its own model around it, and stands in the other's scene as well, the same splats. Files (.splat): places, sizes and turns are carried over by the one turn, shift
and scale between the two scenes' files; that is found from what visitor.load() makes of both, so nothing about the files' axes is written down here twice. Points (.npz of near_seeds.py, near_fill.py ...: p, n and whatever else is in it).
--gain: B's colours times this, in linear light. --odds: moved by this in log-odds of the light instead, the scale near_tone.py levels photos in: the difference of the two scenes' levels (tools/two_flights_level.py measures it on ground both show); at Ña María it was the same
from the darkest to the palest ground and at every distance, 0.98, 0.94, 0.88, where a plain factor would burn the pale sand out."""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import visitor
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("a", "b", "fit", "src", "out")]; ap.add_argument("--gain", default="1,1,1"); ap.add_argument("--odds", default="0,0,0"); q = ap.parse_args(); f = np.load(q.fit); k, R, t = float(f["k"]), f["R"].astype(float), f["t"].astype(float); gain, odds = (np.array([float(v) for v in o.split(",")]) for o in (q.gain, q.odds)); change = bool((gain != 1).any() or (odds != 0).any())
dec = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4); enc = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - .055)


def other(c):          # sRGB 0..1 in B's level -> A's
    l = dec(c) * gain; return enc(l if not odds.any() else 1 / (1 + (1 / np.clip(l, 2 ** -12, 1 - 2 ** -9) - 1) * 2. ** -odds)).clip(0, 1)


if q.src.endswith(".npz"):
    z = dict(np.load(q.src)); z["p"] = (z["p"].astype(float) @ (k * R).T + t).astype(z["p"].dtype)
    if "n" in z: z["n"] = (z["n"].astype(float) @ R.T).astype(z["n"].dtype)
    if change and "k" in z: hi = 255. if z["k"].dtype == np.uint8 or z["k"].max() > 1.5 else 1.; c = other(z["k"].astype(float) / hi) * hi; z["k"] = (c.round() if z["k"].dtype == np.uint8 else c).astype(z["k"].dtype)
    np.savez(q.out, **z); print(f"{q.out}: {len(z['p']):,} points; other fields as they were: {', '.join(sorted(set(z) - {'p', 'n', 'k'}))}"); sys.exit()


def frame(scene, raw):          # the file's own places -> east, north, up: s, Q, d with enu = s*Q@x + d
    x = raw["f"][:, :3].astype(float); e = enu_of(scene, raw["b"]).astype(float); i = np.random.default_rng(0).permutation(len(x))[:20000]; x, e = x[i], e[i]; mx, me = x.mean(0), e.mean(0)
    U, S, Vt = np.linalg.svd((e - me).T @ (x - mx) / len(x)); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); Q = U @ D @ Vt; s = (S * np.diag(D)).sum() / ((x - mx) ** 2).sum(1).mean(); d = me - s * Q @ mx; err = np.abs(s * x @ Q.T + d - e).max(); assert err < 2e-3, f"{scene}: its file isn't a turn, a shift and a scale of the site's frame ({err:.4f} m)"; return s, Q, d


def enu_of(scene, b):
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".splat", dir=os.path.dirname(os.path.abspath(q.out))) as h: h.write(b.tobytes()); h.flush(); return visitor.load(scene, h.name)["enu"]


b = np.fromfile(q.src, np.uint8).reshape(-1, 32); fl = b[:, :24].copy().view("<f4").reshape(-1, 6); probe = b[np.linspace(0, len(b) - 1, min(len(b), 50000)).astype(int)]; raw = dict(b=probe, f=probe[:, :24].copy().view("<f4").reshape(-1, 6))
sb, Qb, db = frame(q.b, raw); sa, Qa, da = frame(q.a, raw)          # (the same bytes read as if they were each scene's: only how a scene's files lie in its frame is wanted)
s = k * sb / sa; Q = Qa.T @ R @ Qb; d = Qa.T @ (k * R @ db + t - da) / sa          # A: enu = sa*Qa@y + da = k*R@(sb*Qb@x + db) + t
x = fl[:, :3].astype(float) @ (s * Q).T + d; w = np.sqrt(max(1 + np.trace(Q), 1e-12)) / 2; assert w > .1; v = np.array([Q[2, 1] - Q[1, 2], Q[0, 2] - Q[2, 0], Q[1, 0] - Q[0, 1]]) / (4 * w); g = (b[:, 28:32].astype(float) - 128) / 128; g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12; w2, v2 = g[:, :1], g[:, 1:]
h = np.concatenate([w * w2 - v2 @ v[:, None], w * v2 + w2 * v + np.cross(np.broadcast_to(v, v2.shape), v2)], 1); o = b.copy(); o[:, :12] = x.astype("<f4").view(np.uint8).reshape(-1, 12); o[:, 12:24] = (fl[:, 3:] * s).astype("<f4").view(np.uint8).reshape(-1, 12); o[:, 28:32] = (h * 128 + 128).round().clip(0, 255).astype(np.uint8)
if change: o[:, 24:27] = (other(b[:, 24:27] / 255.) * 255).round().astype(np.uint8)
o.tofile(q.out); A, B = visitor.load(q.a, q.out), visitor.load(q.b, q.src); e = np.abs(B["enu"].astype(float) @ (k * R).T + t - A["enu"]).max(1); J = np.einsum("ij,njk,lk->nil", k * R, *[(lambda c: np.stack([np.stack([c[:, 0], c[:, 1], c[:, 2]], 1), np.stack([c[:, 1], c[:, 3], c[:, 4]], 1), np.stack([c[:, 2], c[:, 4], c[:, 5]], 1)], 1))(B["cov6"].astype(float))], k * R); c6 = np.stack([J[:, 0, 0], J[:, 0, 1], J[:, 0, 2], J[:, 1, 1], J[:, 1, 2], J[:, 2, 2]], 1); big = np.maximum(np.abs(c6).max(1), 1e-9)
print(f"{q.out}: {len(o):,} splats; places off by {e.max() * 1000:.1f} mm at most, shapes by {np.percentile(np.abs(c6 - A['cov6']).max(1) / big, 99):.1%} (99 of 100)")

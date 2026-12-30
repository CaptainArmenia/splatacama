"""headset.py <scene> <whole> <thinned>[,…] <land> [n]: how far a thinned file is off the whole one from where a headset stands: eye level, anywhere in the visitors' circle, looking all round and level. The worst places, whole and thinned: shore/<scene>/headset_<name>.jpg"""
import os, sys, time; sys.path.insert(0, 'tools'); import numpy as np, visitor, near_keep, near_middle
from scipy.stats import qmc
s, w, T, land = sys.argv[1:5]; n = int(sys.argv[5]) if len(sys.argv) > 5 else 64; W, H = 1200, 700; near_keep.numba.set_num_threads(6); t0 = time.time(); L = visitor.limits(s); G = near_middle.painted(f'{visitor.WORK}/env2/app', f'{visitor.site(s)}_land_{land}'); f = lambda p: {k: visitor.load(s, p)[k] for k in ('enu', 'cov6', 'opacity', 'rgb')}; A = f(w)
V = []
for a, b, c, d in qmc.Sobol(4, seed=77).random(n):
    r = L['around'] * np.sqrt(a) * .95; x, y = r * np.cos(6.2832 * b), r * np.sin(6.2832 * b); q = np.hypot(A['enu'][:, 0] - x, A['enu'][:, 1] - y) < .5; z = A['enu'][q & (A['opacity'] > .5), 2]; g = float(G(np.array([x]), np.array([y]))[0]); z = max(np.percentile(z, 60) if len(z) > 20 else g, g) + 1.65; az, el = 6.2832 * c, np.radians(-14 + 22 * d); e = np.array([x, y, z]); t = e + 2 * np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)]); V.append((*visitor.camera(e, t, W, H), 2.))
for p in T.split(','): near_keep.compare(f(p), A, V, np.array([115, 150, 172], np.float32), 6, f'shore/{s}/headset_{os.path.basename(p)[:-6]}.jpg'); print(p, f'{time.time() - t0:.0f} s', flush=True)

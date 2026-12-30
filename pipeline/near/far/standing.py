"""standing.py <scene> ...   which finds of env2/<scene>/people.json stand at one place in all photos that look there: parked cars (and false finds), by place; and whether the scene's "nobody" list was applied"""
import json, os, sys, numpy as np
sys.path.insert(0, 'tools'); from shore_lib import Shore
Q = json.load(open('scenes.json'))
for s in sys.argv[1:]:
    E = Shore(s); P = json.load(open(f'env2/{s}/people.json')); at = {n: i for i, n in enumerate(E.names)}; L = []; no = set(Q[s].get('shore', {}).get('nobody', []))
    for n, v in P.items():
        i = at[n]
        for w, sc, x0, y0, x1, y1, far, k in v:
            if w != 'near': L.append((w, k, i, *(np.array([((x0 + x1) / 2 - E.W / 2) / E.F * far, (y0 * .3 + y1 * .7 - E.H / 2) / E.F * far, far]) @ E.R[i] + E.C[i]), (x1 - x0) * far / E.F))
    print(f"{s}: {len(L)} finds in {len(P)} photos; of the {len(no)} on the list, {len(no & {l[1] for l in L})} are still in the file")
    if not L: continue
    A = np.array([l[3:6] for l in L]); left = set(range(len(L)))
    while left:
        i = max(left, key=lambda j: sum(np.hypot(*(A[j] - A[k])[:2]) < 5 for k in left)); g = [k for k in left if np.hypot(*(A[i] - A[k])[:2]) < 5]; left -= set(g); m = np.median(A[g], 0)
        x = np.einsum('nij,nj->ni', E.R, m - E.C); u, v = x[:, 0] / np.maximum(x[:, 2], 1e-3) * E.F + E.W / 2, x[:, 1] / np.maximum(x[:, 2], 1e-3) * E.F + E.H / 2; see = (x[:, 2] > 3) & (u > 20) & (v > 20) & (u < E.W - 20) & (v < E.H - 20); f = {L[k][2] for k in g}
        if len(g) > 1 or L[g[0]][0] in ('car', 'truck', 'bus'): print(f"   {len(g):3d} finds in {len(f):3d} of {see.sum():3d} photos that look there, photos {min(f)}-{max(f)} of {len(E.names)}; at {m[0]:.1f},{m[1]:.1f},{m[2]:.1f}, {np.hypot(m[0], m[1]):.0f} m off, spread {np.median(np.hypot(*(A[g] - m)[:, :2].T)):.1f} m:", {w: sum(L[k][0] == w for k in g) for w in {L[k][0] for k in g}}, 'numbers', ','.join(str(L[k][1]) for k in g))

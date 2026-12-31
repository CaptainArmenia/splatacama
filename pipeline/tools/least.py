"""least.py   which splats go when a file has to come down to a limit after something was put into it: every place gives up the same small share, its own smallest first. For giveback.py and whoever else needs room.
Until 31 Dec 2026 the smallest of the whole scene went, by their size as a visitor sees them. The small rocks in the bay at Pirca 1 of Caleta Ardiles are made of cubes a few centimetres wide, 50 to 70 m off, so they were the smallest of all: when a phones' file needed room for 19,000 splats, eight rocks
vanished, and no number said so (they are a hundredth of a percent of a picture). A ranking for the whole scene always empties the same places first.
As a script: least.py --test"""
import numpy as np


def least(enu, size, n, spare=None, cell=2.):          # enu: metres; size: how much each one covers; n: so many go; spare: not these. True where one goes
    go = np.zeros(len(enu), bool); i = np.arange(len(enu)) if spare is None else np.flatnonzero(~spare)
    if n <= 0: return go
    assert n < len(i), f"{n:,} should go, only {len(i):,} may"
    c = np.floor(np.asarray(enu)[i] / cell).astype(np.int64); c -= c.min(0); w = c.max(0) + 1; c = (c[:, 0] * w[1] + c[:, 1]) * w[2] + c[:, 2]; o = np.lexsort((np.asarray(size)[i], c)); s = c[o]; first = np.r_[True, s[1:] != s[:-1]]; start = np.flatnonzero(first); many = np.diff(np.r_[start, len(s)]); k = np.cumsum(first) - 1
    part = (np.arange(len(s)) - start[k] + .5) / many[k]; go[i[o[np.argpartition(part, n - 1)[:n]]]] = True; return go          # (the .5: a place with a few splats keeps them all)


if __name__ == "__main__":
    r = np.random.default_rng(1); near = r.uniform(-20, 20, (200000, 3)) * [1, 1, .02]; rock = r.normal(0, .5, (2000, 3)) + [60, 0, 0]; e = np.r_[near, rock]; w = np.r_[r.lognormal(-7, 1, 200000), np.full(2000, 1e-5)]; g = least(e, w, 5000); print(g.sum(), "go;", g[-2000:].sum(), "of the rock's 2,000 (before: 2,000)"); assert g.sum() == 5000 and 20 < g[-2000:].sum() < 80
    s = np.zeros(len(e), bool); s[:100000] = True; g = least(e, w, 5000, s); assert g.sum() == 5000 and not g[s].any(); print("spared ones stay")

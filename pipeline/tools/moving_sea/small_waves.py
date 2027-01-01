"""small_waves.py <place> <photo> ... --at "e,n e,n ..." [--px .2] [--size 256] [--depth 10] [--within 7]          the small waves of open water, from photos laid flat: for ripples, contrast and skew in place.json's rocks.sea

--at: the middles of some pieces of open water without foam, each size x px metres wide (51).
1. For each photo, over those pieces: how much lighter and darker the waves make the water (the spread of its light in stops: 1 is twice as light), how skewed that is (over 0: few bright crests and much dark between them), and how much of it waves of 1.5 to 3, 3 to 6, 6 to 12 and 12 to 24 metres have.
2. Which way they run, from every two photos at most --within seconds apart. In deep water waves of one length have one pace, so between two photos each part of the pattern turns by a known angle, one way or the other. Summed up over all parts that run within 20 degrees of each other, only the right way and the right time add up. 100: all of the pattern is explained; the opposite way comes out near nothing. The time between the two is looked for as well, within 1.3 s of the clock's, which counts whole seconds: the one that suits the waves of 3 to 12 metres best.
A single photo only says which line they run along, not which way; and laid flat from a slant, waves that come towards the camera show more than the others. So go by the second part, and there by the pairs taken closest together. A column that is high by chance in one pair isn't in the next. Waves longer than a quarter of a piece need larger pieces (--size 512).
Found with it at Pirca del Chango Amaro: 3 to 6 m long, towards 290 to 350 degrees, 45 to 82 of 100 in the best pair.
"""
import argparse
import cv2, numpy as np
from PIL import Image
from place import LIGHT, Grid, Place

a = argparse.ArgumentParser(); a.add_argument("place"); a.add_argument("photos", nargs="+"); a.add_argument("--at", required=True); a.add_argument("--px", type=float, default=.2); a.add_argument("--size", type=int, default=256); a.add_argument("--depth", type=float, default=10.); a.add_argument("--within", type=float, default=7.); o = a.parse_args()
p = Place(o.place); px, size = o.px, o.size; half = size * px / 2; grids = [Grid(p, [e - half, e + half, n - half, n + half], px) for e, n in (map(float, q.split(",")) for q in o.at.split())]; names = {str(n)[4:8]: str(n) for n in p.cameras()["names"]}
f = np.fft.fftfreq(size, px); fx, fy = np.meshgrid(f, -f); cycles = np.hypot(fx, fy); k = 2 * np.pi * cycles; turns = np.sqrt(9.81 * k * np.tanh(k * o.depth)); sector = (np.degrees(np.arctan2(fx, fy)) % 360 // 20).astype(int); win = np.outer(np.hanning(size), np.hanning(size)); BANDS = ((1.5, 3), (3, 6), (6, 12), (12, 24)); inside = [(cycles > 1 / hi) & (cycles <= 1 / lo) for lo, hi in BANDS]


def taken(n): h, m, s = Image.open(f"{p.photos}/{names[n]}").getexif().get_ifd(0x8769).get(36867).split(" ")[1].split(":"); return int(h) * 3600 + int(m) * 60 + int(s)


def waves(n):          # each piece's waves, as the photo has them; None where it doesn't show it, or foam lies on it
    out = []
    for g in grids:
        c, ok, _ = g.lay(n); light = np.maximum(c @ LIGHT, .003)
        if ok.mean() < .97 or (light > .45).mean() > .03: out.append(None); continue
        light[~ok] = np.median(light[ok]); s = np.log2(light); s -= cv2.GaussianBlur(s, (0, 0), 7 / px); fine = cv2.GaussianBlur(s, (0, 0), .25 / px)[cv2.erode(ok.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0]; fine = fine[np.abs(fine - np.median(fine)) < 5 * fine.std()]; out.append((np.fft.fft2(np.clip(s, -1.4, 1.4) * win), fine.std(), ((fine - fine.mean()) ** 3).mean() / fine.std() ** 3))
    return out


def turned(pieces, band):          # how much of the pattern in that band of lengths each time and each way explains
    S, norm = np.zeros((18, len(taus))), np.zeros(18)
    for A, B in pieces:
        X = (np.conj(A) * B)[band]; norm += np.bincount(sector[band], np.abs(X), 18)
        for j, t in enumerate(taus): S[:, j] += np.bincount(sector[band], (X * np.exp(1j * turns[band] * t)).real, 18)
    return S / np.maximum(norm, 1e-9)[:, None]


W = {n: waves(n) for n in o.photos}; when = {n: taken(n) for n in o.photos}; print("photo  pieces  spread (stops)  skew   share of waves of", ", ".join(f"{lo:g}-{hi:g} m" for lo, hi in BANDS))
for n in o.photos:
    q = [w for w in W[n] if w]
    if q: P = np.array([[(np.abs(w[0][i]) ** 2).sum() for i in inside] for w in q]); P = (P / P.sum(1, keepdims=True)).mean(0); print(f"{n}   {len(q)}       {np.mean([w[1] for w in q]):.2f}            {np.mean([w[2] for w in q]):4.1f}   ", "  ".join(f"{100 * v:3.0f} %" for v in P))
order = sorted(o.photos, key=lambda n: (when[n], n)); taus = np.arange(0, o.within + 2, .05); pairs = []
for i, n in enumerate(order):
    for m in order[i + 1:]:
        lag = when[m] - when[n]; both = [(x[0], y[0]) for x, y in zip(W[n], W[m]) if x and y]
        if lag < 1 or lag > o.within or not both: continue
        S = [turned(both, band) for band in inside]; score = sum(np.maximum(s, 0).max(0) + .5 * np.sort(np.maximum(s, 0), 0)[-3:].sum(0) for s in S[1:3]); score[np.abs(taus - lag) >= 1.3] = -1; j = int(score.argmax()); pairs.append((n, m, lag, taus[j], len(both), [s[:, j] for s in S]))
for q, (lo, hi) in enumerate(BANDS):
    print(f"\nwaves of {lo:g} to {hi:g} m, towards             " + " ".join(f"{20 * v + 10:3d}" for v in range(18)))
    for n, m, lag, found, many, S in pairs: print(f"  {n} {m}: {lag} s ({found:.2f}), {many} pieces   " + " ".join(f"{100 * v:3.0f}" for v in S[q]))
    if pairs: print(f"  on average of {len(pairs)} pairs".ljust(38) + " ".join(f"{100 * v:3.0f}" for v in np.mean([P[5][q] for P in pairs], 0)))

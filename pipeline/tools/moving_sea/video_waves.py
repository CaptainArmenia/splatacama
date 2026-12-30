"""video_waves.py <video folder>          what real waves do, measured on the drone's video laid flat: how fast a front comes in, and how its foam goes

stack.jpg: the same line across the waves (video.json's lines: where each starts; 170 m the way the waves run) from frame after frame, one below the other. A front is a slanted edge, its slope the pace: here 3.6 to 4 metres a second, then slower and slower up the beach to a stop. The foam behind it hangs almost straight down: it stays where it is, and drifts back by about a metre a second. Drawn waves get exactly this wrong: they slide the foam along with the front.
Then a table: how much of the water is under foam, by the seconds since the front passed there (its place: from 'strip', 85 m along the front and 130 across). Here from all of it to six tenths in 4 seconds, half after 11, a tenth after 16. seaCover in the app's movingSea.ts was fitted to it.
"""
import sys
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from video_lib import Video, ways

v = Video(sys.argv[1]); u, w = ways(v.set["waves"]); first, last = v.set["parts"][0][1], v.set["parts"][0][1] + v.set["parts"][0][2]


def lines(start, ks, length=170, px=.25): s = np.arange(0, length, px)[None]; return [v.flat(k, start[0] + u[0] * s, start[1] + u[1] * s)[0] for k in ks]


ks = np.where((v.T >= first) & (v.T <= last - .5))[0]; pictures = []
with ThreadPoolExecutor(3) as ex: stacks = list(ex.map(lambda o: np.stack(lines(o, ks)), v.set["lines"]))
for m in stacks:
    big = cv2.resize(m, (m.shape[1] * 2, len(ks) * 7), interpolation=cv2.INTER_NEAREST)
    for i, k in enumerate(ks):
        if abs(v.T[k] - round(v.T[k])) < .02 and round(v.T[k]) % 2 == 0: cv2.putText(big, f"{v.T[k]:.0f} s", (2, i * 7 + 10), 0, .4, (0, 255, 255), 1)
    for q in range(0, 170, 20): cv2.putText(big, f"{q} m", (q * 8, len(ks) * 7 - 4), 0, .4, (0, 255, 255), 1)
    pictures += [big, np.full((6, big.shape[1], 3), 60, np.uint8)]
cv2.imwrite(v.at("stack.jpg"), np.concatenate(pictures), [cv2.IMWRITE_JPEG_QUALITY, 90])

ks = np.where((v.T >= first + 2) & (v.T <= last - .5))[0]; along, on = np.meshgrid(np.arange(-30, 55, .25), np.arange(-45, 85, .25)); o = v.set["strip"]; X, Y = o[0] + w[0] * along + u[0] * on, o[1] + w[1] * along + u[1] * on


def strip(k): x, y = v.seen(k, X, Y); return v.flat(k, X, Y, borderValue=0).astype(np.float32).mean(-1), (x > 2) & (x < 1597) & (y > 2) & (y < 897)


with ThreadPoolExecutor(8) as ex: light, seen = (np.stack(q) for q in zip(*ex.map(strip, ks)))
t = v.T[ks]; even = np.stack([cv2.blur(l, (5, 5)) for l in light]); came = np.full(light.shape[1:], np.nan)          # when the front got there: the first time it turns white, and stays so
for q in range(1, len(t) - 1): came[np.isnan(came) & seen[q - 1] & seen[q] & (even[q] > 178) & (even[q - 1] < 178) & (even[q + 1] > 172)] = t[q]
age = t[:, None, None] - came[None]; print("seconds since the front   under foam   light of the darkest and the brightest twentieth, of 255")
for a in np.arange(-3, 17, .5):
    m = seen & np.isfinite(age) & (age >= a) & (age < a + .5)
    if m.sum() >= 2000: l = light[m]; print(f"{a + .25:14.2f} {100 * (l > 175).mean():15.0f} % {np.percentile(l, 5):16.0f} {np.percentile(l, 95):5.0f}")

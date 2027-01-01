"""course.py: the course white water takes among boulders, for rocks_pictures.py. The app's rockyShore.ts has the same numbers (COURSE there)

Measured on the drone's video of Pirca del Rubio Mugre's shore (rocks_video.py), 5 pictures a second for 17 seconds, each laid flat on the sea: 7000 spots of 0.4 m, grouped by how readily they turn white. A wave's front is a ragged line of solid white: where it has passed a spot is white at once, and it passes spots side by side up to two seconds apart. In spreads of the foam's own height all groups follow one line from then on: it holds for 2.6 seconds, and falls by half a spread a second. A spot is white by as much as that line and its own readiness come to together.

Where thick surf breaks on a reef the foam lasts longer: place.json's rocks.course {holds, falls} then has that place's own two numbers (Pircas de Amaro: 4 and 0.2). They were found without a video, from a series of photos 3 to 7 seconds apart: of the spots that are white in one of them, how many still are so many seconds later
"""
import numpy as np
from scipy.special import ndtr

LATE, RAGGED = 1., .85          # seconds the front is later than rocks.py's arrival, and by how much more or less from spot to spot
FRONT, LASTS = 1., .6          # right behind it the foam is that much denser, for about so many seconds
HOLDS, FALLS = 2.6, .50
STRONGER = 2.2          # spreads more for a wave of twice the size


def course(t): return FRONT * np.exp(-np.maximum(t, 0) / LASTS) - FALLS * np.maximum(t - HOLDS, 0)          # t: seconds since the front passed


def share_at(readiness, t, size=1.): late = LATE + RAGGED * np.linspace(-2, 2, 17); w = np.exp(-.5 * np.linspace(-2, 2, 17) ** 2); q = np.asarray(t, float)[..., None] - late; return (ndtr(readiness + course(q) + STRONGER * (size - 1)) * (q > 0) * w).sum(-1) / w.sum()          # on average over many spots, t seconds after rocks.py's arrival
def share_of(readiness, sizes=(.55, .7, .85, 1., 1.1, 1.2), period=13., waves=2): n = round(period * 10); t = np.arange(waves * n) * .1; return np.array([np.mean([(1 - np.prod([1 - share_at(z, t[i * n:(i + 1) * n], s) for i in range(waves)], 0)).mean() for s in sizes]) for z in np.atleast_1d(readiness)])          # how much of the time a spot is white


_z = np.linspace(-3, 3, 61); _share = share_of(_z)
def use(holds=HOLDS, falls=FALLS, front=FRONT, lasts=LASTS, period=13.):          # a place's own numbers, from here on
    global HOLDS, FALLS, FRONT, LASTS, _share
    HOLDS, FALLS, FRONT, LASTS = holds, falls, front, lasts; _share = share_of(_z, period=period, waves=3)
def level_of(share): return np.interp(share, _share, _z)          # and back

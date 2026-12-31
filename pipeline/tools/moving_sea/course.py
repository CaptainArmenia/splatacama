"""course.py: the course white water takes among boulders, for rocks_pictures.py. The app's rockyShore.ts has the same numbers (COURSE there)

Measured on the drone's video of Pirca del Rubio Mugre's shore (rocks_video.py), 5 pictures a second for 17 seconds, each laid flat on the sea: 7000 spots of 0.4 m, grouped by how readily they turn white. A wave's front is a ragged line of solid white: where it has passed a spot is white at once, and it passes spots side by side up to two seconds apart. In spreads of the foam's own height all groups follow one line from then on: it holds for 2.6 seconds, and falls by half a spread a second. A spot is white by as much as that line and its own readiness come to together.
"""
import numpy as np
from scipy.special import ndtr

LATE, RAGGED = 1., .85          # seconds the front is later than rocks.py's arrival, and by how much more or less from spot to spot
FRONT, LASTS = 1., .6          # right behind it the foam is that much denser, for about so many seconds
HOLDS, FALLS = 2.6, .50
STRONGER = 2.2          # spreads more for a wave of twice the size


def course(t): return FRONT * np.exp(-np.maximum(t, 0) / LASTS) - FALLS * np.maximum(t - HOLDS, 0)          # t: seconds since the front passed


def share_at(readiness, t, size=1.): late = LATE + RAGGED * np.linspace(-2, 2, 17); w = np.exp(-.5 * np.linspace(-2, 2, 17) ** 2); q = np.asarray(t, float)[..., None] - late; return (ndtr(readiness + course(q) + STRONGER * (size - 1)) * (q > 0) * w).sum(-1) / w.sum()          # on average over many spots, t seconds after rocks.py's arrival
def share_of(readiness, sizes=(.55, .7, .85, 1., 1.1, 1.2), period=13.): t = np.arange(0, 2 * period, .1); return np.array([np.mean([(1 - (1 - share_at(z, t[:130], s)) * (1 - share_at(z, t[130:260], s))).mean() for s in sizes]) for z in np.atleast_1d(readiness)])          # how much of the time a spot is white


_z = np.linspace(-3, 3, 61); _share = share_of(_z)
def level_of(share): return np.interp(share, _share, _z)          # and back

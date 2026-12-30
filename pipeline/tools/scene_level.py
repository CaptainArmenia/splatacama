"""How far a scene's frame leans, and what turns it level: scenes.json's "level". Apart from visitor.py, which needs numba, for
the steps that run without it."""
import json, math, os, re
import numpy as np
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def level_of(cfg):
    """The turn that makes a scene level: scenes.json's "level" says how far its vertical leans (degrees up toward the east, toward
    the north, as surround_skyline.py measures it). None if it says nothing."""
    if "level" not in cfg: return None
    e, n = (math.radians(v) for v in cfg["level"]); t = math.hypot(e, n)
    if t < 1e-9: return np.eye(3)
    u, z = np.array([e / t, n / t, 0.0]), np.array([0.0, 0.0, 1.0]); return np.eye(3) + (math.cos(t) - 1) * (np.outer(u, u) + np.outer(z, z)) + math.sin(t) * (np.outer(u, z) - np.outer(z, u))


def site(sid):
    """The site's id in the app and in its files' names (<site>_land_v2.splat) for a scene of scenes.json: the same, or without
    the "-c3" of a third-dataset capture or the "-b" of a second-batch one. scenes.json's "site" wins over that."""
    cfg = json.load(open(os.path.join(WORK, "scenes.json"))).get(sid, {})
    return cfg.get("site") or re.sub(r"-(c3|b)$", "", sid)


def with_scene(sid, e, q=None):
    """What comes straight from a trained model (.ply: places e in metres from the scene's centre, turns q as w, x, y, z), turned as
    surround_tilt.py turned the scene's cameras (env2/<scene>/cameras.npz: R0 is there if it did). Without it a model that leans two
    degrees lies a metre off the measured ground at 30 m. The scenes that aren't turned come back as they are."""
    c = np.load(os.path.join(WORK, "env2", sid, "cameras.npz"), allow_pickle=True)
    if "R0" not in c.files: return (e, q) if q is not None else e
    Q = level_of({"level": [float(v) for v in c["level"]]}); e = e @ Q.T
    if q is None: return e
    w = math.sqrt(max(1 + Q[0, 0] + Q[1, 1] + Q[2, 2], 1e-12)) / 2; x, y, z = (Q[2, 1] - Q[1, 2]) / (4 * w), (Q[0, 2] - Q[2, 0]) / (4 * w), (Q[1, 0] - Q[0, 1]) / (4 * w); a, b, c_, d = np.asarray(q, float).T
    return e, np.stack([w * a - x * b - y * c_ - z * d, w * b + x * a + y * d - z * c_, w * c_ - x * d + y * a + z * b, w * d + x * c_ - y * b + z * a], 1)


def level_ground(sid, ground):
    """Heights on splat_actual.py's grid (metre cells about the centre, south first), as they are once the scene is level."""
    cfg = json.load(open(os.path.join(WORK, "scenes.json")))[sid]
    if "level" not in cfg: return ground
    n = ground.shape[0]; c = np.arange(n) - n // 2 + .5; return ground - math.radians(cfg["level"][0]) * c[None, :] - math.radians(cfg["level"][1]) * c[:, None]


def sea_of(sid):
    """The sea's level as measured at the water's edge for the app (shoreline.py: sea/<id>_shore.json), carried along as the scene
    was turned level: that of the shoreline within 110 m. None where there is none, or where the scene isn't turned."""
    from scipy.ndimage import distance_transform_edt
    cfg = json.load(open(os.path.join(WORK, "scenes.json")))[sid]; p = os.path.join(WORK, f"sea/{sid}_shore.json")
    if "level" not in cfg or not os.path.exists(p): return None
    g = np.load(os.path.join(WORK, f"actual/{sid}_actual.npz")); w = g["water"] > .5; h = int(g["half"]); k = np.arange(w.shape[0]) - h + .5; e, n = np.meshgrid(k, k); edge = w & (distance_transform_edt(w) < 1.6) & (np.hypot(e, n) < 110)
    if edge.sum() < 10: return None
    return float(np.median((np.stack([e[edge], n[edge], np.full(edge.sum(), json.load(open(p))["seaLevel"])], -1) @ level_of(cfg).T)[:, 2]))

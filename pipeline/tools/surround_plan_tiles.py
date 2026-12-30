"""surround_plan_tiles.py <scene> tile <seed> <k> | put <seed> <k>   what plan_paint.sh gives the image model, and what it does with its pictures (see surround_plan.py)."""
import json, os, sys
import cv2, numpy as np
W0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); os.chdir(W0); scene, what, *rest = sys.argv[1:]; O = f"env2/{scene}/plan"; how = json.load(open("scenes.json"))[scene].get("plan", {}); HALF = float(how.get("half", 80)); N = 4096; PX = 2 * HALF / N; S = 1024; f32 = np.float32
GROUND = how.get("ground", "dry coastal heath in northern Chile: tan and grey-brown gravelly earth, with patches of deep red ground-cover plants only where the picture is red, pale dry grass, dense low rounded heath shrubs in dull olive, grey-green and grey, and grey lichen-covered stones")
# (only the sketch goes to the image model: given a second picture of the real ground it copied that one, pirca and all, five times too big)
ASK = "Make this picture a sharp vertical aerial photograph, taken by a drone looking straight down at noon, of " + GROUND + ". The part that is already sharp stays exactly as it is, same place and same size, and the same kind of ground goes on all round it. Every dark or green spot becomes a low rounded shrub or a stone seen from directly above, at the same place and of the same size, with a small soft shadow; the smooth ground between them becomes gravelly earth with fine plants. Same framing, same scale, same colours. Even natural texture everywhere, no blur, no streaks, no horizon, no sky, no people, no cars, no buildings, no roads, no text."
aim = lambda im, sg: cv2.GaussianBlur(im, (0, 0), sg)
def whole(a): return f"{O}/whole_{a}.png"
def fitted(p, s0):
    """The painted picture moved back onto its start (it comes out some pixels off) and its broad colours pulled to it."""
    g = lambda m: aim(cv2.cvtColor(m, cv2.COLOR_BGR2GRAY).astype(f32), 2); A = np.eye(2, 3, dtype=f32)
    try: cc, A = cv2.findTransformECC(g(s0), g(p), A, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5), None, 5)
    except cv2.error: cc = 0
    off = np.abs(A @ np.array([[0, S, 0, S], [0, 0, S, S], [1, 1, 1, 1.]]) - np.array([[0, S, 0, S], [0, 0, S, S]])).max()
    if off > 40 or cc < .2: A = np.eye(2, 3, dtype=f32)
    print(f"  fit {cc:.2f}, moved {off:.0f} px{'' if off <= 40 and cc >= .2 else ' (left as it is)'}"); p = cv2.warpAffine(p, A, (S, S), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT); return (f32(p) + (aim(f32(s0), 70) - aim(f32(p), 70)) * .8).clip(0, 255)
TILE = 44.0; STEP = 36.0; k = int(rest[-1]); order = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]; ex, ny = order[k]; n = int(round(TILE / PX)); cx, cy = N / 2 + ex * STEP / PX, N / 2 - ny * STEP / PX; x0, y0 = int(cx - n / 2), int(cy - n / 2)
plan_ = f"{O}/plan.png"
if what == "tile":
    if k == 0:                                                             # the sketch, with the model's own ground on it marked as done
        import shutil; shutil.copy(f"{O}/sketch.png", plan_); g = aim(f32(cv2.imread(f"{O}/known.png", 0)) / 255, .3 / PX); cv2.imwrite(f"{O}/done.png", (g * 255).astype(np.uint8))
    p = cv2.imread(plan_)[y0:y0 + n, x0:x0 + n]; cv2.imwrite(f"{O}/start_{k}.png", cv2.resize(p, (S, S), interpolation=cv2.INTER_CUBIC)); q = rest[0]
    json.dump([dict(seed=int(q), prompt=ASK, images=[f"{O}/start_{k}.png"], w=S, h=S, out=f"{O}/out_{k}.png")], open(f"{O}/jobs.json", "w"))
if what == "put":
    p = fitted(cv2.imread(f"{O}/out_{k}.png"), cv2.imread(f"{O}/start_{k}.png")); p = cv2.resize(p, (n, n), interpolation=cv2.INTER_AREA if n < S else cv2.INTER_CUBIC); pl, done = f32(cv2.imread(plan_)), f32(cv2.imread(f"{O}/done.png", 0)) / 255; e = np.minimum(np.arange(n) + 1, n - np.arange(n)) * PX; edge = np.clip(np.minimum(e[None], e[:, None]) / 4, 0, 1); edge = edge * edge * (3 - 2 * edge); s_ = (slice(y0, y0 + n), slice(x0, x0 + n)); w = (edge * (1 - done[s_])).astype(f32)
    pl[s_] = pl[s_] * (1 - w[..., None]) + p * w[..., None]; done[s_] = np.maximum(done[s_], edge); cv2.imwrite(plan_, pl.clip(0, 255)); cv2.imwrite(f"{O}/done.png", (done * 255).astype(np.uint8)); c = int(62 / PX); m = N // 2; cv2.imwrite(f"checks/fix4/08_plan_painted.jpg", cv2.resize(pl[m - c:m + c, m - c:m + c], (1800, 1800), interpolation=cv2.INTER_AREA), [1, 90])

"""A panorama's monocular depth (tools/pano_depth.py) fitted to the site's reconstruction, and written for the app.

The model's distances are in its own idea of metres. The panorama's registration (tools/pano_register.py) left
thousands of reconstructed points with their true distance from the panorama and the pixel each is seen at, so the
depth map is checked against them and scaled to them: one factor, the median of true over predicted, or, with
--curve, a correction by distance too (the model is right to a few percent out to 10-20 m and then falls short more
and more toward its 100 m limit: a headland 270 m away comes out at 40 m). That puts the depth in the scene's metres, so the photo with depth
stands where the scene does.

usage: uvp tools/pano_depth_fit.py <scene id> <depth.npz> <reg dir> <pano.jpg> <out dir> [--curve] [--size 1024]

Writes <out dir>/<id>_pano360_depth.png (16 bits a pixel in the red and green bytes, high then low: the distance is
near * (far / near) ** (value / 65535) metres; 65535 is the sky), depth_check.jpg (the panorama, the depth map and
the fit) and depth.json (the `depth` entry for landmarks.json and the fit's numbers).
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates, median_filter

Image.MAX_IMAGE_PIXELS = None
NEAR, FAR = 0.25, 20000.0   # metres: the range the 16 bits cover


def turbo(t):
    """Google's Turbo colour map, by its polynomial fit; t in 0..1."""
    t = np.clip(t, 0, 1)[..., None]
    v4 = np.concatenate([np.ones_like(t), t, t * t, t ** 3], -1)
    v2 = np.concatenate([t ** 4, t ** 5], -1)
    r = v4 @ [0.13572138, 4.61539260, -42.66032258, 132.13108234] + v2 @ [-152.94239396, 59.28637943]
    g = v4 @ [0.09140261, 2.19418839, 4.84296658, -14.18503333] + v2 @ [4.27729857, 2.82956604]
    b = v4 @ [0.10667330, 12.64194608, -60.58204836, 110.36276771] + v2 @ [-89.90310912, 27.34824973]
    return (np.clip(np.stack([r, g, b], -1), 0, 1) * 255).astype(np.uint8)


def curve_knots(pred, true, bands=12, min_points=25):
    """The model's distance against the true one as a rising curve: the medians of both in bands of predicted
    distance, even in ratio (in logs), each with enough points; made to rise."""
    lp, lt = np.log(pred), np.log(true)
    edges = np.linspace(*np.percentile(lp, [0.5, 99.5]), bands + 1)
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (lp >= lo) & (lp <= hi)
        if sel.sum() >= min_points:
            xs.append(np.median(lp[sel]))
            ys.append(np.median(lt[sel]))
    if len(xs) < 2:
        return np.array([0.0]), np.array([float(np.median(lt - lp))])
    return np.array(xs), np.maximum.accumulate(np.array(ys))


def correct_depth(d, xs, ys):
    """Predicted distances through the curve. Nearer than its first band, the first band's factor; past its last
    band it goes on as steeply as its last third (the model flattens toward its 100 m limit, so at least 1:1 and at
    most 2.5:1 in logs)."""
    ld = np.log(np.maximum(d, 1e-3))
    if len(xs) == 1:
        return np.exp(ld + ys[0] - xs[0] * 0) if xs[0] == 0 else np.exp(ld + ys[0] - xs[0])
    out = np.interp(ld, xs, ys)
    k = max(1, len(xs) // 3)
    slope = float(np.clip((ys[-1] - ys[-1 - k]) / (xs[-1] - xs[-1 - k]), 1.0, 2.5))
    out = np.where(ld > xs[-1], ys[-1] + slope * (ld - xs[-1]), out)
    out = np.where(ld < xs[0], ys[0] + (ld - xs[0]), out)
    return np.exp(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("depth")
    ap.add_argument("reg")
    ap.add_argument("pano")
    ap.add_argument("out")
    ap.add_argument("--curve", action="store_true", help="also correct by distance: a rising curve through the points")
    ap.add_argument("--size", type=int, default=1024, help="width of the depth image for the app")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    raw = np.load(args.depth)
    depth, sky = raw["depth"].astype(np.float64), raw["sky"] > 0.5
    h, w = depth.shape
    m = np.load(os.path.join(args.reg, "matches.npz"))
    good = m["angle_deg"] < 0.5
    b, true = m["bearings"][good], m["distance"][good]
    lon = np.arctan2(b[:, 0], -b[:, 2])
    lat = np.arcsin(np.clip(b[:, 1], -1, 1))
    u = (lon / (2 * np.pi) + 0.5) * w - 0.5
    v = (0.5 - lat / np.pi) * h - 0.5
    pred = map_coordinates(depth, [v, u], order=1, mode="grid-wrap")
    on_land = ~sky[np.clip(np.round(v).astype(int), 0, h - 1), np.round(u).astype(int) % w]
    pred, true, u, v = pred[on_land], true[on_land], u[on_land], v[on_land]

    scale = float(np.median(true / pred))
    knots_x, knots_y = np.array([0.0]), np.array([np.log(scale)])
    if args.curve:
        knots_x, knots_y = curve_knots(pred, true)
    correct = lambda d: correct_depth(d, knots_x, knots_y)
    fitted = correct(pred)
    rel = np.abs(fitted - true) / true
    stats = {
        "points": int(len(true)),
        "scale_true_over_predicted": round(scale, 4),
        "curve": [[round(float(np.exp(x)), 2), round(float(np.exp(y)), 2)] for x, y in zip(knots_x, knots_y)],
        "abs_rel": round(float(rel.mean()), 4),
        "median_rel": round(float(np.median(rel)), 4),
        "within_1.25": round(float((np.maximum(fitted / true, true / fitted) < 1.25).mean()), 4),
        "abs_rel_scale_only": round(float((np.abs(scale * pred - true) / true).mean()), 4),
        "true_distance_m": [round(float(q), 1) for q in np.percentile(true, [5, 50, 95])],
        "by_distance": [],
    }
    for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 50), (50, 150), (150, 1e9)):
        sel = (true >= lo) & (true < hi)
        if sel.sum() >= 20:
            stats["by_distance"].append({"m": [lo, hi if hi < 1e9 else None], "points": int(sel.sum()),
                                         "abs_rel": round(float(rel[sel].mean()), 3),
                                         "median_ratio": round(float(np.median(fitted[sel] / true[sel])), 3)})

    metric = correct(depth)
    # The fitted depth at the model's own size, for seeding a splat's surroundings (tools/pano_train_set.py)
    np.savez_compressed(os.path.join(args.out, "depth_metric.npz"), depth=metric.astype(np.float32), sky=sky)
    # For the app: the size asked for, edges kept (a median, not a blur, when shrinking), the sky at the far end
    size = (args.size, args.size // 2)
    step = max(1, w // args.size)
    small = median_filter(metric, size=step, mode="wrap")[::step, ::step] if step > 1 else metric
    small_sky = sky[::step, ::step] if step > 1 else sky
    if small.shape != size[::-1]:
        small = np.asarray(Image.fromarray(small.astype(np.float32)).resize(size, Image.BILINEAR), dtype=np.float64)
        small_sky = np.asarray(Image.fromarray(small_sky).resize(size, Image.NEAREST))
    t = np.log(np.clip(small, NEAR, FAR) / NEAR) / np.log(FAR / NEAR)
    code = np.clip(np.round(t * 65534), 0, 65534).astype(np.uint16)
    code[small_sky] = 65535
    png = np.zeros(code.shape + (3,), np.uint8)
    png[..., 0] = code >> 8
    png[..., 1] = code & 255
    name = f"{args.scene}_pano360_depth.png"
    Image.fromarray(png).save(os.path.join(args.out, name), optimize=True)

    # How far the camera may move from the viewpoint in the app: a part of the distance to the nearest things below
    # the horizon (the ground under the drone, a wall beside it)
    lower = small[size[1] // 2:][~small_sky[size[1] // 2:]]
    nearest = float(np.percentile(lower, 2))
    reach = float(np.clip(0.5 * nearest, 0.75, 4.0))
    entry = {"url": name, "near": NEAR, "far": FAR, "reach": round(reach, 2)}
    stats["nearest_m"] = round(nearest, 2)
    json.dump({"id": args.scene, "depth": entry, "fit": stats}, open(os.path.join(args.out, "depth.json"), "w"), indent=1)

    # The check sheet: the panorama, the depth (log scale, 1 m to 1 km), and predicted against true distance
    pw, ph = 1600, 800
    pano = Image.open(args.pano).convert("RGB").resize((pw, ph), Image.LANCZOS)
    shown = np.asarray(Image.fromarray(metric.astype(np.float32)).resize((pw, ph), Image.BILINEAR), dtype=np.float64)
    colour = turbo(1 - np.log(np.clip(shown, 1, 1000)) / np.log(1000))
    colour[np.asarray(Image.fromarray(sky).resize((pw, ph), Image.NEAREST))] = (255, 255, 255)
    plot = Image.new("RGB", (ph, ph), "white")
    draw = ImageDraw.Draw(plot)
    lo, hi = np.log(1.0), np.log(1000.0)
    to_px = lambda d: (np.log(np.clip(d, 1, 1000)) - lo) / (hi - lo) * (ph - 80) + 40
    for d in (1, 10, 100, 1000):
        p = float(to_px(d))
        draw.line([(p, 40), (p, ph - 40)], fill=(220, 220, 220))
        draw.line([(40, ph - p), (ph - 40, ph - p)], fill=(220, 220, 220))
        draw.text((p - 8, ph - 30), f"{d} m", fill="black")
        draw.text((4, ph - p - 6), f"{d}", fill="black")
    draw.line([(40, ph - 40), (ph - 40, 40)], fill=(200, 60, 60))
    for x, y in zip(to_px(true), to_px(fitted)):
        draw.point((float(x), ph - float(y)), fill=(30, 60, 160))
    draw.text((50, 12), f"{args.scene}: fitted depth (up) against the reconstruction's distance (across); "
              f"abs rel {stats['abs_rel']}, scale {stats['scale_true_over_predicted']}", fill="black")
    sheet = Image.new("RGB", (pw + ph, 2 * ph), "white")
    sheet.paste(pano, (0, 0))
    sheet.paste(Image.fromarray(colour), (0, ph))
    sheet.paste(plot, (pw, ph // 2))
    sheet.save(os.path.join(args.out, "depth_check.jpg"), quality=85)
    print(json.dumps({"id": args.scene, "depth": entry, "fit": stats}))


if __name__ == "__main__":
    main()

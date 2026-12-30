"""Surroundings from the photos, step 9: what the app loads.

- <name>_land.bin: the surface as a grid of vertices, bearings x rows of the layout (surround_layout.py), two uint16 each:
  the distance from the centre, r0 * (r1 / r0) ^ (v / 65535) metres, and the height over it, (v / 65535 - 0.5) * rise * r
  metres (rise: 1, or 2, 4, 8 where something is steeper than 1 in 2, 1 in 1, 2 in 1 as seen from the centre).
  Column c looks to c * 360 / columns degrees from north, clockwise; row k is at texture row k / rows. Then a byte a
  vertex, how high something stands there (2 cm steps); another, which photo painted it (255: none); another, how much
  the ground's brightness varies over a hand's width (510: as much as it is; 255: water); and the photos' places, three int16 each, in cm
  east, north and up. Then, where surround_mesh.py laid the rows ("evenRows" in the .json), a uint16 a vertex: the texture
  row it is at, v / 65535 of the way down.
- <name>_land.webp and _land_4k.webp: its colours.
- <name>_above.webp and _above_4k.webp: its colours as seen from above (surround_above.py), on the same rows and columns.
- <name>_middle.webp: the middle, where the splats lie on it, from straight above, north up: seen only through a gap
  between splats.
- <name>_grain.webp: the ground's fine grain for close by (surround_grain.py), a tile.
- <name>_sky.webp and _sky_2k.webp: the sky (surround_sky.py), rows from 90 degrees up down to -2, columns as the land's.
- <name>.splat: the site's own model: the cleaned cut (splat_actual.py) with, beyond it, every splat of the uncut one that
  lies on the measured surface and isn't a smear. Where the page looks more like the photos without them they go
  (surround_judge.py); without its verdict, by rule: on open ground they stay only where the model is fine and dense.
  Toward the outside fewer and fewer stay, big ones going first: no edge, and no fading to haze. What stands for nothing real
  (on clear sky in the photos; the plates and scraps "Burbuja" leaves out too) goes everywhere: surround_clean.py.

As far out as visitors go (--bare) the land is bare ground, a little under the model's own: what stands there is the splats'
alone. Otherwise a visitor who goes under an awning, as the page allows, is inside the land's own copy of it.

usage: uvp tools/surround_export.py <scene id> <dir> <name> <out dir> [--reach 200] [--band 50] [--margin 0.03] [--bare 22] [--all]
"""
import argparse, json, os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, label, map_coordinates, maximum, maximum_filter, median_filter, minimum_filter
import surround_clean, surround_walk, visitor

ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("dir"); ap.add_argument("name"); ap.add_argument("out")
ap.add_argument("--land", action="store_true", help="the land and the sky alone: the splats stay as they were exported"); ap.add_argument("--reach", type=float, default=200.0); ap.add_argument("--band", type=float, default=50.0); ap.add_argument("--columns", type=int, default=1024); ap.add_argument("--rows", type=int, default=192)
ap.add_argument("--quality", type=int, default=88); ap.add_argument("--fine", type=float, default=.09, help="cover of the ground by splats under 5 cm from which it stays the model's"); ap.add_argument("--share", type=float, default=.3, help="... and their share of all the cover there"); ap.add_argument("--close", type=float, default=36.0, help="metres: beyond, only the splats of solid things stay"); ap.add_argument("--low", type=float, default=.12, help="metres: what stands lower is ground"); ap.add_argument("--grain", type=float, default=4.4, help="metres: how wide surround_grain.py's tile is"); ap.add_argument("--margin", type=float, default=0.03, help="how much closer to the photos the splats must bring a place to stay there (surround_judge.py)"); ap.add_argument("--all", action="store_true", help="every splat that could stay, for surround_judge.py to try"); ap.add_argument("--middle", type=float, default=20.0, help="metres each way the middle's picture shows"); ap.add_argument("--bare", type=float, default=22.0, help="metres: up to here (and 4 m on, less and less) the land is bare ground: some more than the visitors' range"); ap.add_argument("--no-splat", action="store_true"); ap.add_argument("--no-texture", action="store_true")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
s = np.load(os.path.join(a.dir, "surface.npz")); r, z = s["r"].astype(float), s["z"].astype(float); nr, nb = z.shape; step = float(s["step"]); r0 = r[0]
ring = np.load(os.path.join(a.dir, "layout.npz"))["ring"]; pack = np.load(os.path.join(a.dir, "paint.npz")); paint = pack["rgb"]; TH, TW = paint.shape[:2]
wr = lambda m: np.concatenate([m, m[:, :2]], 1)
j = np.arange(a.columns) * nb / a.columns; own_rows = os.path.join(a.dir, "mesh.npz"); joins = np.load(own_rows)["left"] if os.path.exists(own_rows) else None; own_rows = np.load(own_rows)["k"].astype(float) if os.path.exists(own_rows) else None          # (surround_mesh.py: each bearing its own rows, far out)
k = np.repeat(np.linspace(0, 1024, a.rows + 1)[:, None], a.columns, 1) if own_rows is None else own_rows; even_rows = a.rows; a.rows = len(k) - 1; cols_ = np.arange(a.columns)[None]
gi = map_coordinates(wr(ring), [k, np.broadcast_to(j, k.shape)], order=1, mode="nearest"); R1 = 60000.0
R = np.exp(np.interp(gi, np.arange(nr), np.log(r))); Z = map_coordinates(wr(z), [gi, np.broadcast_to(j, gi.shape)], order=1, mode="nearest")
# where visitors go: under all that stands there, and under the model's own ground
if os.path.exists(os.path.join(a.dir, "model_top.npz")):
    q_ = np.load(os.path.join(a.dir, "model_top.npz")); th = float(q_["half"]); hi = 2; cut_ = q_["top"].shape[0] // hi; cell_ = 2 * th / cut_; assert cut_ * hi == q_["top"].shape[0] and abs(cell_ - .2) < 1e-6; c_ = (np.arange(cut_) + .5) * cell_ - th; e_, n_ = np.meshgrid(c_, -c_)
    own = np.where(q_["clear"] < 51, q_["top"], np.inf).reshape(cut_, hi, cut_, hi).min((1, 3)); land_ = map_coordinates(wr(z), [np.log(np.maximum(np.hypot(e_, n_), r0) / r0) / step, (np.arctan2(e_, n_) % (2 * np.pi)) / (2 * np.pi) * nb], order=1, mode="nearest")
    lowest = np.minimum(own, np.where(np.hypot(e_, n_) > r0, land_, np.inf)); lowest = np.where(np.isfinite(lowest), lowest, minimum_filter(lowest.clip(None, 1e3), 51))
    low = np.minimum(gaussian_filter(maximum_filter(minimum_filter(lowest, 27), 27), 2), minimum_filter(lowest, 3)) - .15;          # (what is narrower than 5 m goes)
    t_ = np.clip((a.bare + 4 - R) / 4, 0, 1); az_ = j / nb * 2 * np.pi
    sunk = np.maximum(Z - map_coordinates(low, [(th - R * np.cos(az_)) / cell_ - .5, (R * np.sin(az_) + th) / cell_ - .5], order=1, mode="nearest"), 0) * t_ * t_ * (3 - 2 * t_); Z -= sunk; print(f"bare ground to {a.bare:.0f} m: the land lowered there by {np.round(np.percentile(sunk[R < max(a.bare, R.min() + .01)], [50, 84, 98]), 1)} m")
# the middle, under the splats: rings in to the centre, below all of the model's own ground, so that no sky shows through a gap in it
g_ = np.load(os.path.join(visitor.WORK, f"actual/{a.scene}_actual.npz")); gh = int(g_["half"]); floor = visitor.level_ground(a.scene, g_["ground"].astype(float))[gh - 30:gh + 30, gh - 30:gh + 30]; floor = np.where(np.isfinite(floor), floor, np.nanmedian(floor)); floor = gaussian_filter(minimum_filter(floor, 5), 1.0) - .25
inner = np.array([0.05, 3.0, 6.0, 8.5, 10.5, 12.5, 14.0, 15.5, 17.0]); Ri = np.repeat(inner[:, None], a.columns, 1); az_ = j / nb * 2 * np.pi; Zi = map_coordinates(floor, [Ri * np.cos(az_) + 29.5, Ri * np.sin(az_) + 29.5], order=1, mode="nearest"); walked = surround_walk.ground(a.dir); Zi = Zi if walked is None else (walked(Ri * np.sin(az_), Ri * np.cos(az_)) - .15) * (1 - (t_ := np.clip((Ri - 8) / (r0 - 8), 0, 1))) + Z[:1] * t_; Zi[-1] = np.minimum(Zi[-1], Z[0]); R, Z = np.concatenate([Ri, R]), np.concatenate([Zi, Z]); near = 0.05; up = Z / R; up[:len(inner)] = Zi / 40; rise = next(q for q in (1, 2, 4, 8) if np.abs(up[len(inner):]).max() < .5 * q); up[len(inner):] /= rise                          # (the inner rings' heights: a fraction of 40 m)
v = np.stack([np.log(R / near) / np.log(R1 / near) * 65535, (up + .5) * 65535], -1).round().clip(0, 65535).astype("<u2")
stand_ = Z[len(inner):] - map_coordinates(wr(s["ground"].astype(float)), [gi, np.broadcast_to(j, gi.shape)], order=1, mode="nearest"); stand_ = np.concatenate([np.zeros((len(inner), a.columns)), stand_])          # what stands on the ground, in steps of 2 cm
cam = np.load(os.path.join(a.dir, "cameras.npz"), allow_pickle=True)["C"].astype(float); raw = np.where(pack["filled"], 255, np.load(os.path.join(a.dir, "paint_raw.npz"))["label"]); own_eye = os.path.join(a.dir, "eye_place.npz")
if os.path.exists(own_eye): eye_ = np.load(own_eye)["place"]; j_ = int(np.argmin(np.linalg.norm(cam - eye_, axis=1))); add_ = np.linalg.norm(cam[j_] - eye_) > 2.5; cam = np.concatenate([cam, eye_[None]]) if add_ else cam; raw = np.where(raw == 255, len(cam) - 1 if add_ else j_, raw); print("ground no photo saw: as seen from", cam[-1 if add_ else j_])          # (surround_plan.py: painted for an eye there; from elsewhere, and from higher up, the app goes over to the plan)
if True: photo = raw[np.clip((k / 1024 * TH).round().astype(int), 0, TH - 1), cols_ * TW // a.columns]; photo = np.concatenate([np.repeat(photo[:1], len(inner), 0), photo]).astype(np.uint8); assert photo[photo < 255].max() < len(cam) < 255 and np.abs(cam).max() < 327
rough = np.load(os.path.join(a.dir, "above.npz"))["rough"]; rough = rough[np.clip((k / 1024 * rough.shape[0]).round().astype(int), 0, rough.shape[0] - 1), cols_ * rough.shape[1] // a.columns]; rough = np.concatenate([np.repeat(rough[:1], len(inner), 0), rough])
wet = pack["sea"][np.clip((k / 1024 * TH).round().astype(int), 0, TH - 1), cols_ * TW // a.columns]; wet = np.concatenate([np.zeros((len(inner), a.columns), bool), wet])          # water: the roughness byte 255
open(os.path.join(a.out, f"{a.name}_land.bin"), "wb").write(v.tobytes() + (stand_ / .02).round().clip(0, 255).astype(np.uint8).tobytes() + photo.tobytes() + np.where(wet, 255, (rough * 510).round().clip(0, 254)).astype(np.uint8).tobytes() + (cam * 100).round().astype("<i2").tobytes() + (b"" if own_rows is None else np.concatenate([np.zeros((len(inner), a.columns)), k / 1024 * 65535]).round().astype("<u2").tobytes() + np.packbits(joins, axis=1, bitorder="little").tobytes())); assert np.abs(up).max() < .5
def unblue(m, where):
    """Sky that a photo or a sky-coloured splat laid on near ground (scenes.json, "clean": "blue"): the colours round it instead."""
    v = m.astype(np.int16); b = where & (v[..., 2] - v[..., 0] > 16) & (v[..., 2] - v[..., 1] > 3); b = maximum_filter(b, 5) & where
    if not b.any(): return m
    out_ = m.astype(np.float32); left = b.copy(); ok_ = (~b).astype(np.float32)
    for sg in (2, 5, 12, 30, 80):
        n_ = gaussian_filter(ok_, sg, truncate=3); f_ = np.stack([gaussian_filter(m[..., q].astype(np.float32) * ok_, sg, truncate=3) for q in range(3)], -1) / np.maximum(n_, 1e-4)[..., None]; w_ = left & (n_ > .15); out_[w_] = f_[w_]; left &= ~w_
    n = np.random.default_rng(3).standard_normal(b.shape); n = gaussian_filter(n, 1.2); out_[b] += (n / n.std() * 9)[b][:, None]; print(f"  sky on near ground: {b.sum() / max(where.sum(), 1):.1%} of it repainted"); return out_.clip(0, 255).astype(np.uint8)


blue_ = bool(json.load(open(os.path.join(visitor.WORK, "scenes.json")))[a.scene].get("clean", {}).get("blue"))
def on_land(m):
    if not blue_: return m
    h_ = m.shape[0]; edge_ = int(np.searchsorted(np.median(np.exp(np.interp(ring[:, ::16], np.arange(nr), np.log(r))), 1), 150) / 1024 * h_); sea_ = np.asarray(Image.fromarray(pack["sea"].astype(np.uint8) * 255).resize((m.shape[1], h_))) > 0; m = m.copy(); m[:edge_] = unblue(m[:edge_], ~maximum_filter(sea_[:edge_], 9)); return m


above = os.path.join(a.dir, "above.npz")
if not a.no_texture:
    im = Image.fromarray(on_land(np.load(above)["eye"]) if os.path.exists(above) else paint); im.save(os.path.join(a.out, f"{a.name}_land.webp"), quality=a.quality, method=4)
    im.resize((TW // 2, TH // 2), Image.BOX).save(os.path.join(a.out, f"{a.name}_land_4k.webp"), quality=a.quality, method=4)
if os.path.exists(above) and not a.no_texture:
    im = Image.fromarray(on_land(np.load(above)["rgb"])); im.save(os.path.join(a.out, f"{a.name}_above.webp"), quality=84, method=4); im.resize((TW // 2, TH // 2), Image.BOX).save(os.path.join(a.out, f"{a.name}_above_4k.webp"), quality=84, method=4)
sky = os.path.join(a.dir, "sky.npz")
if os.path.exists(sky) and not a.no_texture:
    im = Image.fromarray(np.load(sky)["rgb"]); im.save(os.path.join(a.out, f"{a.name}_sky.webp"), quality=90, method=4); im.resize((im.width // 2, im.height // 2), Image.BOX).save(os.path.join(a.out, f"{a.name}_sky_2k.webp"), quality=90, method=4)
grain = os.path.join(a.dir, "grain.png")
if os.path.exists(grain): Image.open(grain).convert("RGB").save(os.path.join(a.out, f"{a.name}_grain.webp"), quality=80, method=4)
# the middle from above: the photos' picture (surround_ortho.py), then the model's (surround_top.py), then the colours round it
def square(m, half): c = int(round(m.shape[0] * (1 - a.middle / half) / 2)); return np.asarray(Image.fromarray(m[c:m.shape[0] - c, c:m.shape[0] - c]).resize((512, 512), Image.BOX), np.float32)


top, ortho = np.load(os.path.join(a.dir, "top.npz")), np.load(os.path.join(a.dir, "ortho.npz")); mid, have = 0, 0
for m, w_ in ((square(ortho["rgb_64"], 64.0), square((ortho["label_64"] < 255).astype(np.uint8) * 255, 64.0) / 255), (square(top["rgb"], float(top["half"])), 1 - square(top["clear"], float(top["half"])) / 255)):
    w_ = np.clip((w_ - .5) / .4, 0, 1) * (1 - have); mid, have = mid + m * w_[..., None], have + w_
fill = None
for sg in (40, 14, 5, 2): share_ = gaussian_filter(have, sg)[..., None]; soft_ = np.stack([gaussian_filter(mid[..., q], sg) for q in range(3)], -1) / np.maximum(share_, 1e-4); fill = soft_ if fill is None else fill + (soft_ - fill) * np.clip(share_ / .25, 0, 1)
middle = (mid + fill * (1 - have[..., None])).clip(0, 255).astype(np.uint8); own = os.path.join(a.dir, "middle.npz")
if os.path.exists(own): own = np.load(own); assert float(own["half"]) == a.middle; middle = np.asarray(Image.fromarray(own["rgb"]).resize((1024, 1024), Image.LANCZOS))          # a scene photographed on foot: surround_walkpaint.py
middle = unblue(middle, np.ones(middle.shape[:2], bool)) if blue_ else middle
Image.fromarray(middle).save(os.path.join(a.out, f"{a.name}_middle.webp"), quality=86, method=4)
entry = dict(rise=rise, mesh=f"{a.name}_land.bin", texture=f"{a.name}_land.webp", smallTexture=f"{a.name}_land_4k.webp", columns=a.columns, rows=a.rows, inner=len(inner), near=near, far=R1, photos=len(cam))
if os.path.exists(grain):
    entry["grain"] = dict(url=f"{a.name}_grain.webp", metres=a.grain); rock = [q["metres"] for q in json.load(open(os.path.join(a.dir, "grain.json"))) if "box" in q]
    if rock: entry["grain"]["rock"] = rock[0]
if own_rows is not None: entry["evenRows"] = even_rows
entry["middle"] = dict(url=f"{a.name}_middle.webp", metres=2 * a.middle)
cfg_ = json.load(open(os.path.join(visitor.WORK, "scenes.json")))[a.scene]; Q_ = visitor.level_of(cfg_)
if Q_ is not None:                                                         # how the scene was turned to be level, in the viewer's frame (x, y, z, w): surround_app.py turns the photos' places and the 360 photo along
    h_a = np.radians(cfg_["heading"]); Rv_ = np.array([[np.cos(h_a), 0, np.sin(h_a)], [0, 1, 0], [-np.sin(h_a), 0, np.cos(h_a)]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]); V_ = Rv_ @ Q_ @ Rv_.T; w_q = np.sqrt(1 + np.trace(V_)) / 2; entry["turn"] = [float((V_[2, 1] - V_[1, 2]) / (4 * w_q)), float((V_[0, 2] - V_[2, 0]) / (4 * w_q)), float((V_[1, 0] - V_[0, 1]) / (4 * w_q)), float(w_q)]
json.dump(entry, open(os.path.join(a.out, f"{a.name}.json"), "w")); print(json.dumps(entry), {f: f"{os.path.getsize(os.path.join(a.out, f)) / 1e6:.1f} MB" for f in sorted(os.listdir(a.out)) if f.startswith(a.name)})
if a.no_splat or a.land: raise SystemExit


def surface(e, n):
    d = np.hypot(e, n); i = np.log(np.maximum(d, r0) / r0) / step; c = (np.arctan2(e, n) % (2 * np.pi)) / (2 * np.pi) * nb
    return map_coordinates(wr(z), [i, c], order=1, mode="nearest"), i, c


# the surface's colours by ring and bearing, a little blurred, to compare splats with
row = np.stack([np.interp(np.arange(nr), ring[:, c], np.arange(1025)) for c in range(0, nb, 2)], 1) / 1024 * TH - .5
soft = np.stack([gaussian_filter(paint[..., q].astype(np.float32), (3, 5), mode=("nearest", "wrap")) for q in range(3)], -1)
var = gaussian_filter((paint.astype(np.float32).mean(-1) - soft.mean(-1)) ** 2, (4, 6), mode=("nearest", "wrap")) ** .5
cols = np.broadcast_to((np.arange(0, nb, 2) + .5) / nb * TW, row.shape)
tone = np.stack([map_coordinates(soft[..., q], [row, cols], order=1, mode="nearest") for q in range(3)], -1); rough = map_coordinates(var, [row, cols], order=1, mode="nearest")

judge = os.path.join(a.dir, "judge.npz"); judge = np.load(judge) if os.path.exists(judge) and not a.all else None; wide = a.all or judge is not None
W = visitor.WORK; cut = visitor.load(a.scene, f"{W}/actual/{a.scene}_actual.splat", level=True); full = visitor.load(a.scene, f"{W}/splat_nosky/{a.scene}_nosky.splat", level=True)
g = np.load(f"{W}/actual/{a.scene}_actual.npz"); piece = g["piece"]; half = int(g["half"])
x = full["enu"]; d = np.hypot(x[:, 0], x[:, 1]); inside = np.zeros(len(x), bool)
ok = (np.abs(x[:, 0]) < half - 1) & (np.abs(x[:, 1]) < half - 1); inside[ok] = piece[(x[ok, 1] + half).astype(int), (x[ok, 0] + half).astype(int)]
sf, i, c = surface(x[:, 0], x[:, 1]); dz = x[:, 2] - sf; big = full["sig"].max(1)
t = np.stack([map_coordinates(tone[..., q], [i, (c / 2) % (nb // 2)], order=1, mode="nearest") for q in range(3)], -1); rg = map_coordinates(rough, [i, (c / 2) % (nb // 2)], order=1, mode="nearest")
off = np.abs(full["rgb"] - t).max(1)
stand = np.maximum(sf - map_coordinates(wr(s["ground"].astype(float)), [i, c], order=1, mode="nearest"), 0); nw = np.clip((62 - d) / 20, 0, 1)          # (how high something stands there; and near, where visitors come close and the photos did, more is let through)
rules = dict(outside=~inside & (d > r0) & (d < a.reach), on=(dz > -np.maximum(.6, stand + .35)) & (dz < .3 + .004 * d + nw * (.3 + .3 * stand)), small=big < .12 + .0045 * d + .45 * nw, colour=(off < (90 if wide else 38 + 2.2 * rg + 25 * nw)) | ((nw > 0) & (stand > .25)), solid=full["opacity"] > .04)
keep = np.ones(len(x), bool)
for k_, m in rules.items(): keep &= m; print(f"  {k_}: {keep.sum() / 1e3:.0f}k left", end="")
q = np.frombuffer(np.ascontiguousarray(full["b"][:, :12]).tobytes(), dtype=np.uint32).reshape(-1, 3); h = ((q[:, 0] * 73856093) ^ (q[:, 1] * 19349663) ^ (q[:, 2] * 83492791)) % 65536 / 65536
out = np.clip((d - (a.reach - a.band)) / a.band, 0, 1); size = np.clip(big / (.12 + .0045 * d), 0, 1)
keep &= h > np.clip(out * (1.0 + .8 * size), 0, 1)
print(f"; {keep.sum() / 1e3:.0f}k after thinning out from {a.reach - a.band:.0f} to {a.reach:.0f} m; with the cut's {len(cut['b']) / 1e3:.0f}k")
b = np.concatenate([cut["b"], full["b"][keep]]); x_, sig, op = (np.concatenate([cut[k_], full[k_][keep]]) for k_ in ("enu", "sig", "opacity"))
# open ground is the land's where the model there is made of coarse splats
sig = np.sort(sig, 1); d_ = np.hypot(x_[:, 0], x_[:, 1]); sf_, i_, c_ = surface(x_[:, 0], x_[:, 1]); gr_ = map_coordinates(wr(s["ground"].astype(float)), [i_, c_], order=1, mode="nearest"); dz_ = x_[:, 2] - sf_; lies = (d_ > r0 + .3) & (sf_ - gr_ < a.low) & (dz_ < .25)
G_ = a.reach + 10; N_ = int(2 * G_ / .25); cell = lambda e, n: ((n + G_) / .25).astype(int).clip(0, N_ - 1) * N_ + ((e + G_) / .25).astype(int).clip(0, N_ - 1); at_ = cell(x_[:, 0], x_[:, 1]); area = 2 * np.pi * sig[:, 2] * sig[:, 1] * op; grid = lambda m, sg: gaussian_filter(np.bincount(at_[m], area[m], N_ * N_).reshape(N_, N_) / .0625, sg)
fine = grid((sig[:, 2] < .05) & (np.abs(dz_) < .3), 3.0).ravel()[at_]; q_ = np.frombuffer(np.ascontiguousarray(b[:, :12]).tobytes(), dtype=np.uint32).reshape(-1, 3); h_ = ((q_[:, 0] * 19349663) ^ (q_[:, 1] * 83492791) ^ (q_[:, 2] * 73856093)) % 65536 / 65536; every = grid(np.abs(dz_) < .3, 3.0).ravel()[at_]; good_ = np.clip((fine - a.fine * .5) / a.fine, 0, 1) * np.clip((fine / np.maximum(every, 1e-3) - a.share * .6) / (a.share * .8), 0, 1); coarse = lies & (h_ >= good_)
# where the splats don't close over the ground, the long thin ones are spikes in the air
cover = grid(np.ones(len(d_), bool), 2.4).ravel()[at_]; spike = (d_ > r0 + 1) & (cover < .22) & (sig[:, 2] > 4 * sig[:, 1]) & (sig[:, 2] > .05 + .001 * d_) & (np.abs(dz_) < .6)
# farther out the land is the better picture of most things. Of the splats only those stay that make something solid together:
# a house, a car, a rock or a bush the photos came close to. No needles and loose bits round it
away = d_ > a.close; small_ = sig[:, 2] < .8; B_ = 2 * int(a.reach + 20); v_ = np.floor(x_ + [B_ // 2, B_ // 2, 60]).astype(np.int64); in_ = ((v_ >= 0) & (v_ < [B_, B_, 120])).all(1) & (d_ > r0 - 2) & small_ & ~coarse & ~spike; box = np.where(in_, v_[:, 0] * B_ * 120 + v_[:, 1] * 120 + v_[:, 2], 0)
solid = gaussian_filter(np.bincount(box[in_], np.minimum(area, .5)[in_], B_ * B_ * 120).reshape(B_, B_, 120).astype(np.float32), .8); lab, n_ = label(solid > .2); top_ = maximum(solid, lab, np.arange(n_ + 1)); count = np.bincount(lab.ravel()[box[in_]], minlength=n_ + 1); real = (top_ > .5) & (count > 300); real[0] = False
floor_ = np.full(n_ + 1, 1e9); w3 = lab.ravel()[box[in_]]; np.minimum.at(floor_, w3, np.where(op[in_] > .3, (dz_ - 1.5 * sig[:, 2].clip(0, .3))[in_], 1e9)); aloft = real & (floor_ > .35) & (count < 40000)          # a "thing" that reaches down to the land nowhere is debris in the air
for w4 in np.flatnonzero(aloft): m_ = w3 == w4; print(f"  aloft: {count[w4]} splats at {np.median(x_[in_][m_], 0).round(1)}, lowest {floor_[w4]:.2f} m over the land")
real &= ~aloft
part = in_ & real[lab.ravel()[box]]; lone = (away & ~(part & ((sig[:, 2] < .3) | (sig[:, 2] < 4 * sig[:, 1])))) | ((d_ > r0 + 1) & (dz_ > .2) & ~part)          # (nearer, only what hangs over the land without being part of anything)
# nearer: none well under the land, no large discs of another colour (what the model made up where no photo looked), no long needles
rgb_ = np.concatenate([cut["rgb"], full["rgb"][keep]]); t_ = np.stack([map_coordinates(tone[..., q], [i_, (c_ / 2) % (nb // 2)], order=1, mode="nearest") for q in range(3)], -1); near_ = (d_ > r0 + 1) & ~away
under = near_ & (dz_ < -(.6 + .5 * np.maximum(sf_ - gr_, 0))); disc = near_ & (sig[:, 1] > .2) & (np.abs(rgb_ - t_).max(1) > 60); needle = near_ & (sig[:, 2] > 4 * sig[:, 1]) & (sig[:, 2] > .25); gone = coarse | spike | lone | under | disc | needle
if wide:                                                                   # where the photos were asked (surround_judge.py), theirs is the last word; elsewhere the rules above
    hang = (d_ > r0 + 1) & (dz_ > .2 + .004 * np.maximum(d_ - 45, 0)) & ~part; deep = (d_ > r0 + 1) & (dz_ < -(.6 + .5 * np.maximum(sf_ - gr_, 0))); known, land = np.ones(len(d_), bool), np.zeros(len(d_), bool)
    if judge is not None:
        jh = int(judge["half"]); f_ = [jh - x_[:, 1] - .5, x_[:, 0] + jh - .5]; known = map_coordinates((judge["seen"] > 0).astype(np.float32), f_, order=0, mode="constant") > 0; more = map_coordinates(judge["better"], f_, order=1, mode="nearest"); land = known & (d_ > r0 + .3) & (h_ > np.clip((more - a.margin + .04) / .08, 0, 1))
    gone = np.where(known, land | hang | deep | disc, gone); print(f"the photos want {land.sum() / 1e3:.0f}k splats gone and settle {known.mean():.0%} of them; {(hang & ~land).sum() / 1e3:.0f}k hang in the air, {(deep & ~land).sum() / 1e3:.0f}k lie under the land")
junk = surround_clean.junk(a.scene, a.dir, x_, sig, rgb_, op, tell=lambda t: print("  junk:", t)); print(f"{(junk & ~gone).sum() / 1e3:.1f}k splats more go as standing for nothing real"); gone |= junk
if walked is not None: blue = rgb_[:, 2] > rgb_[:, 0] + 18; print(f"  sky among the splats (a scene photographed on foot): {(blue & ~gone).sum() / 1e3:.1f}k of {(~gone).sum() / 1e3:.0f}k"); gone = gone | blue
tall = surround_walk.config(a.dir).get("tall")          # (scenes.json "tall": [metres, from how far, metres for dark or long ones]: nothing out there stands higher over the land; what does is debris on the skyline that no photo judged)
if tall:
    f2 = visitor.level_ground(a.scene, g["ground"].astype(float)); f2 = np.where(np.isfinite(f2), f2, np.nanmedian(f2)); f2 = gaussian_filter(median_filter(f2, 13), 1.5); by_ = x_[:, 2] - (walked(x_[:, 0], x_[:, 1]) if walked is not None else map_coordinates(f2, [x_[:, 1] + half - .5, x_[:, 0] + half - .5], order=1, mode="nearest")); by_ = np.where(d_ > r0 + 1, dz_, by_); high = (d_ > tall[1]) & (by_ + sig[:, 2] * .5 > tall[0]); high |= (d_ > tall[1]) & (by_ + sig[:, 2] * .5 > tall[2]) & ((rgb_.max(1) < 75) | (sig[:, 2] > .12) | (sig[:, 2] > 5 * sig[:, 1])) | (d_ > r0 + 1) & (rgb_.max(1) < 75) & (sig[:, 2] > .15) if len(tall) > 2 else False; print(f"  too tall to be anything out there: {(high & ~gone).sum() / 1e3:.1f}k splats"); gone = gone | high
print(f"left to the land: {coarse.sum() / 1e3:.0f}k splats of coarse open ground, {(spike & ~coarse).sum() / 1e3:.0f}k spikes, {(under & ~coarse).sum() / 1e3:.0f}k under it, {(disc & ~coarse & ~under).sum() / 1e3:.1f}k discs, {(needle & ~coarse & ~under & ~disc).sum() / 1e3:.1f}k needles, {(lone & ~away).sum() / 1e3:.1f}k hanging in the air; beyond {a.close:.0f} m {(away & ~gone).sum() / 1e3:.0f}k of {(away & ~coarse).sum() / 1e3:.0f}k stay, in {real.sum()} things; {(~gone).sum() / 1e3:.0f}k in all"); b = b[~gone]; b.tofile(os.path.join(a.out, f"{a.name}.splat"))
# how well splats and surface agree where both are: heights and colours, by bearing
m = ~inside & (d > 30) & (d < 85) & (full["opacity"] > .5) & (np.abs(dz) < 1) & (big < .3)
print(f"splats against the surface, 30-85 m: height median {np.median(dz[m]) * 100:.1f} cm, middle half {np.percentile(dz[m], [25, 75]).round(3) * 100} cm; colour difference (splat - surface)", np.median((full['rgb'] - t)[m], 0).round(1))
for lo in range(0, 360, 45):
    f = m & (c / nb * 360 >= lo) & (c / nb * 360 < lo + 45); print(f"  {lo}: {np.median(dz[f]) * 100:.0f} cm {np.median((full['rgb'] - t)[f], 0).round(0)}", end="")
print()

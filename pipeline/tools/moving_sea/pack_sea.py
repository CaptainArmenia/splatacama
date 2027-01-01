"""pack_sea.py <place> <out.bin>          step 8, after coarse.py. The file the app loads: <site>_sea_v<n>.bin

Its layout is described at readSeaFile in the app's src/effects/seaParts.ts: the sea's own points (their row and column in the land's mesh, so that the app takes their place on earth and on the picture from the land), the values of values.py, the triangles, and which of the land's triangles give way to these.
What the water of a shore of boulders does otherwise than that of the first such shore stands in place.json's rocks.sea, and goes into the file as it is: the keys of Water in the app's src/effects/rockyShore.ts.
Always under a new number: the live site may be loading the old one. Then: the name in the site's environment.land.movingSea (src/data/landmarks.json), and tools/upload_r2.py.
"""
import json, os, sys, zlib
import numpy as np
from place import Place

p = Place(sys.argv[1]); C = p.mesh()["C"]; got, c = np.load(p.at("values.npz")), np.load(p.at("coarse.npz")); T, grow = c["T"], c["grow"]; tide, sea = got["tide"].reshape(-1, 3).astype(np.float32), got["sea"].reshape(-1, 4)


def past_the_last(t):          # the columns count on where a triangle spans the seam: its place on the picture goes on too
    column = t % C; spans = np.ptp(column, axis=1) > C // 2; return t // C * 4096 + np.where(spans[:, None] & (column < C // 2), column + C, column)


assert "shore" in c, "coarse.npz is an older one: coarse.py again (FROM=coarse)"
open_sea, shore = c["K"], c["shore"]; keys, at = np.unique(np.concatenate([past_the_last(open_sea), past_the_last(shore)]).reshape(-1), return_inverse=True); row, column = keys // 4096, keys % 4096; v = row * C + column % C; assert len(keys) < 65536, "too many points for its triangles: a larger --error in coarse.py"
rest = got["clear"].reshape(-1, 4)[v] if "clear" in got else np.concatenate([np.clip(np.round(grow[v] * 63.5), -127, 127), np.zeros((len(v), 2))], 1).astype(np.int8); b = np.uint32([len(keys), len(open_sea), len(shore)]).tobytes() + np.stack([row, column], 1).astype(np.uint16).tobytes() + tide[v].tobytes() + np.round(c["water"][v]).astype(np.uint8).tobytes() + sea[v].tobytes() + rest.tobytes() + at.astype(np.uint16).tobytes()
b += b"\0" * (-len(b) % 4) + np.packbits(c["open_sea"] | c["touches"], bitorder="little").tobytes(); 
said = None          # of a steep beach and of a shore of boulders: its waves' numbers and where its pictures lie, as JSON (the app's src/effects/steepBeach.ts and rockyShore.ts)
if getattr(p, "beach", None): k = p.beach["pictures"]; said = dict(waves=p.beach["waves"], picture=dict(along=k["along"], bare=k["bare_reach"], water=k["water_reach"], rows=[k["size"][1], k["gap"], k["size"][2]]))
CLOCK = 18000          # (the app's clock starts again after so many seconds: all that goes on evenly has to have gone on by whole tiles then)
if getattr(p, "rocks", None) and "sea" in p.rocks:
    its = p.rocks["sea"]; rounds = [(f"{q}.{n}", CLOCK / its[q][n]) for q, n in (("drift", "lasts"), ("caps", "every")) if q in its] + [(f"ripples' pace {r['pace']}", CLOCK * r["pace"]) for r in its.get("ripples", [])]
    for what, times in rounds: assert abs(times - round(times)) < 1e-6, f"{what}: the water would jump every {CLOCK // 3600} hours"
if getattr(p, "rocks", None): water = {**p.rocks.get("sea", {}), **({"course": p.rocks["course"]} if "course" in p.rocks else {})}; parts = str(np.load(p.at("rocks.npz"))["parts"]); said = dict(waves=p.rocks["waves"], **({"picture": json.loads(parts)} if parts else {}), **({"water": water} if water else {}))          # ("sea": what its water does otherwise than the first such shore's, as rockyShore.ts says at Water)
if said:          # first a 0, then how long that is
    said = json.dumps(said, separators=(",", ":")).encode(); said += b" " * (-len(said) % 4); b = np.uint32([0, len(said)]).tobytes() + said + b
open(sys.argv[2], "wb").write(b)
print(f"{os.path.basename(sys.argv[2])}: {len(keys)} points, {len(open_sea)} triangles of open sea, {len(shore)} at the shore, in place of {(c['open_sea'] | c['touches']).sum()} of the land's; {len(b)} bytes, {len(zlib.compress(b, 9))} packed")

# A far coast of its own, in layers: `tools/far_coast/`

The folder's own notes: the order of its steps, and what went wrong on the way.

Pirca del Rubio Mugre (`pirca2-11`), 1 Jan 2027, live the same night. The far shore of its bay and the hills behind the site were part of the painted land mesh: one surface seen from one place, so every crest had a smeared back, the middle distance was a grey band, and the hills behind were one blurred tone. These scripts cut the coast into **layers with outlines of their own, each at its true distance**, one behind the other, and lower the painted land behind them. The app draws them with `src/effects/farCoast.ts` (`environment.land.coast`).

They name this scene, its photos and its bearings: copy them and change the numbers for another one. Work files: `near/pirca2-11/far_coast/` (`FAR_COAST=<folder>` for another); `found/` there holds the scripts that found the constants (which way the film's camera turned, where the 360° photo's hidden seams lie). Everything runs from the pipeline folder:

```
bash tools/far_coast/run.sh [north|hills|pack]      # all of it in 4 minutes, up to 9 GB, the same files byte for byte
```

| Step | Script | What it does |
|---|---|---|
| 1 | `src.py`, `true.py`, `warp.py`, `geo.py` | Photos, film frames and the 360° photo as strips of bearing and height. `geo.py`: the scene's frame leans by 0.6°, elevation data is level |
| 2 | `layers.py` | How far each layer is, from elevation data (Copernicus, 30 m) |
| 3 | `over.py`, `vmean.py` | The pictures laid over each layer's own distance. The film's frames averaged: as crisp as a photo, and they look over near edges |
| 4 | `vig.py`, `tone.py`, `compose.py` | Brightness evened out: photos darken to their corners by 0.56 stops, the film by clouds |
| 5 | `sunny.py`, `left.py` | The cloudy 360° photo put in sunlight, where nothing else looks |
| 6 | `cut.py`, `cut2.py`, `back.py` | The layers cut out: skyline, edges between them, waterline. The two farthest as haze over the scene's own sky |
| 7 | `lower.py` | The painted far land goes down behind them: a new `_land.bin`. In `env2/app` it also needs a `<site>_land_v<n>.json`, the old land's with the new mesh's name in it: `scene_check.py` and others read the land by it |
| 8 | `hdark.py`, `hsrc.py`, `hrocks.py`, `hground.py`, `hlay.py` | The hills behind: measured relief, covered with the near slope's own ground and 131 of its rocks, where the satellite picture is dark |
| 9 | `export.py` | One picture (colours above, how opaque below) and one small file of distances |
| check | `show_old.py <out.jpg>` | Where the lowered land still shows, from 57 places |
| once | `drop.py <in> <out> <metres>` | Takes the old far bank's splats out of a finished file |

## What to know

- **A layer's outline is what makes a hill look real.** Crest, foot and the edge where one hill covers the next have to be found to the pixel (`track` in `cut.py`); the colours inside matter less.
- **Carry a layer's colours on past its edge,** and only where there is no true colour. Otherwise the smaller pictures the graphics chip makes get a dark or blue seam.
- **Solid all the way through.** Half-opaque stretches (haze, thin photos) let the old land show. Only the edge is soft, one pixel.
- **The strip goes on behind a crest** to where the next layer starts, or a gap opens when the visitor goes up. Where a ridge hides farther ground, that ground needs a sheet of its own.
- **Old splats of the far bank stand blurred in front of it:** take them out (`drop.py`).
- **Look for old land in every view** (`show_old.py`), and let the splats settle first: a second after a camera move it measures only those. Left over: a pale line of a pixel or two at the water's edge, which reads as surf.
- **Draw it once.** three.js draws see-through double-sided surfaces twice, and one large mesh is never out of view: a mesh per layer with its own bounding sphere and `forceSinglePass`.
- Pictures with transparency lose their colour there in Safari: so colour and opacity stand one above the other.
- The 360° photo is stitched: pieces shifted by up to 1.4°, and strips of height missing at its hidden seams. Each piece gets its own place.
- Blurred rocks at the front of a made-up hill give it away. Leave them out, and keep the large ones low (3.1 m).

## Real and made up

Real: the coast to the north, from bearing -78° to 94°, with its outlines, from the photos and the film; the relief of the hills behind and where they are rocky or bare. **Made up:** what the hills behind look like from near (the near slope's own stones, laid out anew), the shade in the left part, where only a cloudy photo looks.

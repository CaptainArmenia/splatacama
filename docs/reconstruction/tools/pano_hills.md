# Hills behind a place, from its 360° photo: `tools/pano_hills/`

The folder's own notes: the order of its steps, and what went wrong on the way.

For hills that no drone photo shows well: a smooth dome of smeared colour, a streaked rim, a grey bank. The site's 360° photo
(`~/datasets/pircas360/`, 40 pixels a degree) shows them sharp, from one place. Made on 27 Dec 2026 for Pirca Las Locitas (`pirca2-09-b`), written as
steps by hand. **Another site needs the numbers under "Tied to this place" changed first.**

What is real: colours and outline. What is estimated: the distance of each part (a depth model held by measured points, the measured crest of a
neighbouring scene and the elevation data). Shrubs on the terrace stand where the photo shows them, as wide and of the colour it shows, but each is a
copy of one the drone measured. **Invented:** ground, shrubs and the roof's edge where the bank hides the terrace, ground and scrub beyond every
crest, rock that nearer rock hides, the backs of bushes. Say so when reporting.

360° photos exist for Pirka 5 (Pircas de Amaro), 6 (Pirca 2 of Caleta Ardiles), 9 and 10 (both Pirca Las Locitas), 11 (Rubio Mugre), and two at Pirka
1.

## Order

Everything runs from `~/datasets/pircas-work`; `H` is a work folder outside the repository (about 1 GB). `P="PYTHONPATH=tools/pano_hills:tools
tools/uvp.sh tools/pano_hills"`. All steps are light (under 4 GB, 5 to 70 s) except the depth model and the training, which go through
`near/far/wait.sh`.

| Step | Command | Gives |
|---|---|---|
| 1 | `$P/align.py $H` | The photo's place and turn from small patches matched with what is measured. **The stitched pieces are off by up to 0.7° each
on its own**, so a single turn isn't enough |
| 2 | `$P/bend.py $H`, `$P/true.py $H` | The distortion everywhere (`bend.npz`), the photo put right (`true.png`, 24 pixels a degree) |
| 3 | `$P/tiles.py $H`, then `tools/mono_depth.py` on `$H/mono/*.png` (its head has the command; 10 GB) | Depth without unit, wide pieces and narrow
ones |
| 4 | `$P/lift.py $H`, `$P/tie.py $H`, `$P/hill.py $H` | Metres for every pixel (`hill.npz`). `tie.py` brings in the neighbouring scene's measured
crest. **The depth model alone puts a never-measured crest 20 to 30 % too near** |
| 5 | `$P/seen.py $H <whole splat> $H/seen_s.npz`, `$P/tone.py $H`, `$P/ground.py $H` | What the scene draws from there now, the photo in the scene's
colours, what is land, rock, plant or car (`classes.npz`, `clean.png`) |
| 6 | `$P/shape.py $H`, and once more with `fine` | The hill as ground, upright plants and rock; the points to train from (`pts.npz`), hidden rock
coarse and fine. `all.sh` does both and everything after the training |
| 7 | `$P/top.py $H <near-trained scene>`, `$P/bushes.py $H <the same>`, `$P/pickview.py $H`, choose by eye, put their numbers in `GOOD` in
`shrubs.py` | The scene as seen from right above (`top.npz`: the trained splats, not the drone's own picture, which looked at an angle and is smeared)
and its shrubs cut out one by one, front and back (`bushes.npz`, `pick0.jpg`) |
| 8 | `$P/sheet.py $H`, `$P/shrubs.py $H` | `sand.npy`: 64 m of real sand between the shrubs, its ends meeting, without visible repeat. `scrub.npy`:
the same with 755 of the shrubs, for far off. `try.jpg`: a test field of shrubs from four sides |
| 9 | `ground.sh $H` = `terrace.py`, `paint.py $H <from> <new>`, `place.py $H <new>` | The ground behind the bank as one slope (`lip.npz`: where the
bank's lip is), the painted ground (mesh and pictures) under a new version name, and what stands on it (`placed.npz`, `placed_l.npz`): the photo's
shrubs in their places, made-up ones where it sees no ground, the overhang's roof |
| 10 | `tools/ext/msplat/.venv2/bin/python tools/pano_hills/views.py $H shore/<scene>/hill_t`, `near_eyes.py`, then `near_fit.py … --bits …/bits.npz
--steps 4000 --budget 480000 --big .7 --edge-on 0` (phone: points through `near_thin.py … 1.7`, 3000 steps, 230,000, `--big .9`) | The trained hill,
168 s and 119 s |
| 11 | `NOPAINT=1 rejoin.sh $H` = `join.py`, `holes.py`, `join.py` again; then `HOLES=$H/holes.npz join.py … light` for the phone | The hill in the
scene's whole file. Then thin as `shore_rocks.py --from thin` does |
| 12 | after any later `paint.py`: `$P/recolour.py $H <old land version> <new> <file.splat> …` | The roof's discs and the sandy filler between the
rocks in the new colours, in files already joined or thinned; no new thinning needed. (It reads `placed.npz` as it was when joined from `$H/bak3/`:
copy it there first.) |

**Checking.** `plan.py <scene> <site> <version> <out.jpg> x0 x1 y0 y1 px` draws the painted ground (both pictures) and the splats from straight above,
side by side: every wrong tint and smear shows there at once. `asphoto.py` puts the photo over the scene's picture from the photo's own place (they
should be the same picture), `tune.py` measures both (share of plants, their width, how dark and green, the sand's colour): with it the shrubs came
out right at .76 of their label's width. `section.py` draws cuts through ground, splats and roof. `whatis.py` names the splats at a pixel and the part
they come from, `parts.py` draws each part alone.

`who_n.py <splat> "<view>" x,y …` tells which part of the joined file draws a spot: old, trained, or a filler disc.

## Tied to this place

Bearings from the photo's place: new hill 334 → 199; rock country 118 → 200; the overhanging bank 10 → 110; the terrace over it 342 → 112. Sea at −3.6
m. The pieces of picture used as grain: cliff (bearing 131–150, 1.5–9° up), blocky ridge (153–160, 6.2–10.2° up), sand (`ortho.npz`, rows 2110–2320,
columns 2400–2640). The eye for the hidden rock's grain. The neighbouring scene (`pirca2-10-b`).

## What went wrong, so that it doesn't again

- **Tints.** Sand the photo sees only edge-on takes the tint of every plant and of the sky. Its broad colour, laid over tens of metres of terrace, was
  a green band, a pink one and a blue-white patch from above. Now one hue for all of it (the photo's own average there), light and dark kept at 40 %,
  and no pixel of the photo that is greener than that (`hold()` in `paint.py`). Measured from the photo's place afterwards: the hue within 2 %.
- **A filler of fine colour noise is one flat tone from 80 m.** It needs structure at every size: the real sand sheet, in the colour of the sand
  beside it.
- Thinning merges discs: a file already thinned can't be recoloured by position alone (`recolour.py` takes the merged ones by where they lie).
- **Folds like an accordion on the open slope.** Behind each shrub and beyond the crest a bearing of the photo has no ground: there the old, lower
  ground stood in the gap, column by column (up to 2.2 m between neighbours). One surface across the columns from 43 m on (median over 25 columns,
  then a soft one), never above the photo's own skyline, with the share of new ground at 1 throughout. The shrubs move with it (`recolour.py`). Look
  at the raggedness, not only at pictures: second differences of the heights from column to column should be well under 2 cm on open sand.
- **A far crown of rock ends in a straight upright cut** where a nearer rock hid the rest of it from the photo: invisible from the ground, a notch in
  the skyline from 25 m up. `crown.py` sets its last metres down again, shifted along the ridge and sloping down, only where the photo's own place
  can't see them (**invented**); it also takes away sky-coloured shreds over the crown and the splats under the new ground. It works on thinned files.
  Don't swap files while `scene_check.py` reads them: it then compares two versions.
- **The check says "the painted ground hides measured splats"? See first whether any photo could see them.** List the photos with the place in frame
  and their height. Behind a crest, with every camera below it, splats that lie lower than the crest are ghosts (the depth model carried them over the
  edge), and even two photos may agree on them. Hide them.
- Where the bank peters out the old ground kept a step of 0.9 m and a dark smear. One slope between what is measured round about (`pw` in `paint.py`).

- **Look back from 45 m out on every side too.** Visitors can hover over the terrace and look back at the site. From there the bank was a brown sheet
  standing on its own, with a trench behind it.
- **A photo's pixels lie on ground only where it looked down on it at 7° and more.** Flatter, one pixel covers a metre and turns into a streak from
  above. There: the photo's broad colour (softened over sand pixels only) times real sand seen from above.
- **Plants cut out of the photo never look right from the side**, however they are bent. Copies of measured shrubs do, from everywhere: levelled off
  their slope, turned at most 40° (the light comes from one side), scaled, tinted, merged to fewer splats with distance. Merged pieces take odd tints
  (pink, white): hold each to the shrub's own hue.
- Shrubs that stop at a distance make a line across the land. Let them thin out from 90 to 178 m.
- The bank's lip: the highest jump seen from above, over the bank's whole length. A bearing without one, interpolated, hung a veil of discs before the
  bank.
- The drone's own leftovers: what hangs before the bank's face, over the terrace or in front of the sky, all of which the photo shows clean. Bushes
  before the bank stay (the photo's distance there is their own), and so does the face under the overhang.
- Large soft trained splats under a plant are sand only together with neighbours. When those go they are dark smudges.
- **Look from high up too, not only from the ground.** Visitors may stand 25 to 40 m up. Everything in this list but the first three was invisible
  from the ground.
- Plants cut out of the photo and stood along the line of sight became radial rows of dots. A plant is a dome at its foot, and bits right over one
  another are one plant.
- Trained splats of sand beside a plant turned dark (halos). On the open slope only plants and rock stay; the painted ground has the sand.
- Classes (rock, sand) must not run across a depth edge: the sand over a rock's edge is sand.
- Ground hidden between two rocks: "flat, then up a wall at the far end" shows from above as a pale curtain. Up to 10 m a slope that sags a little;
  over a longer gap low ground and scree in the last 8 m. A slope all the way made a column under a lone peak.
- Hidden rock coloured by the photo's own row there: contour lines, for one row covers a metre or two. Take the photo's colour softened over 1.2°, and
  the grain from a piece of the same rock, **laid out as a visitor sees it from above** (flat on the ground it draws out into lines), each 3.5 m with
  a piece of its own. The piece must hold no sky.
- Which of rock or sand a hidden cell is changes from one column to the next: a fence. Decide by the majority round about, counting only what lies
  before the crest.
- Filler landed on the cove's water and as a line across the pebble beach: only over 1.2 m above the sea, and only behind the rocks' foot.
- Hidden-rock filler on the terrace behind the bank came out black: none there.
- Behind a rocky crest the painted ground must never be higher than the crest, and lies 1.5 m lower under rock.
- Beyond every crest the old ground was a photo seen edge-on (combs, walls). Now it is the elevation data with painted scrub.
- Trained splats on the skyline keep some of the sky's blue: greyed (`join.py`).
- `near_thin.py` drops `kind`: use the full point file for joining. `shape.py` rewrites `pts.npz`: the trained splats' labels are in the first one
  (`pts_keep.npz`).

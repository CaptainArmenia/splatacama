# 5. The near ground

Within some 30 m of the middle the first model fails exactly where visitors stand: ground made of a few smears, bushes made of needles, walls and rocks one can look through. This step measures every surface there in the photos, turns the measurements into small flat discs, and trains only those. It is the step that made the largest difference.

```sh
tools/uvp.sh tools/near_ground.py <scene> --new n1                       # to the training views; STOPS: look at near/<site>/t/people.jpg
tools/uvp.sh tools/near_ground.py <scene> --new n1 --from fit --looked   # trains, joins, sets the painted ground under it, and goes on to chapter 6
tools/uvp.sh tools/near_ground.py <scene> --new n1 --dry                 # prints every command and runs none
```

The driver leaves the near ground unthinned under the name `n1w` and starts the surroundings (chapter 6), which end in `n1`. Everything is thinned once, at the very end.

- **`--live` and `--land`** say which splats and which painted land the new version is built on. Left out, they are what the deployed app shows. For a new place give `--live v1 --land v1` (chapter 4's result); where only the land was made anew, `--land g1`.
- **Above some 200 photos set `near.most` before the first run** (460; two flights together 500). It is off by default, every view a training holds costs 20 MB, and a flight of 250 photos makes over a thousand.
- `--from <step>` goes on anywhere; `--from join` after a change of a setting that concerns the joining saves the training. `FIRST=1` in front takes the head of the queue.

## Why the ordinary training fails, and what is done instead

| Cause | Remedy here |
|---|---|
| Too few starting points, and new splats only where there is contrast | A million measured points to start from, one every 2.4 cm near the middle |
| Splats may stretch as they like | Each is a disc on the surface it was measured on: at most three times longer than wide, never narrower than half a pixel of the nearest photo. It may move millimetres |
| Photos of one spot differ in brightness by up to a stop | Every photo evened out against all others before the training |
| The photos teach only what shows from their own side | Extra views from where visitors stand, without a picture, that teach one thing: nothing may shine through a measured surface |

## The steps

| Step | Tool | What it does |
|---|---|---|
| `depths` | `near_stereo.sh` | The depth of every photo within 45 m, this time including the ground right below, 5 to 15 s a photo. Its partners are the photos that see the ground within 26 m of the middle; what lies farther out only chapter 4's depths know. Photos from up to 95 m that look at the place are measured as well (`beyond`) |
| `points` | `near_seeds.py` | A pixel counts where the depth has no step and at least three other photos agree to 0.5 %. Then one averaged point, colour and direction for each small cube: 2.4 cm within 5 m of the middle, 1.6 mm more for each metre farther out. How far out the ground is made anew follows from this: as far as 70 % of it lies within a metre of a measured point, 14 to 32 m |
| `fill` | `near_fill.py`, `near_plants.py`, `near_mono.py` | Holes closed: first with looser measurements, then with ground drawn on smoothly from round the hole, but only if no two photos look through it. More points on plants, where the strict rule leaves a sixth of what a bush needs. Gaps that only a few photos show are measured with an estimated depth (below) |
| `tone` | `near_tone.py` | Each photo gets a level, a contrast, a saturation and a gentle slope so that all show the same at the measured points; the common level is the live scene's. Brightness is counted in log-odds of the light, log2(l / (1 − l)), so pale sand can't be pushed past white |
| `views` | `near_tiles.py`, `near_pick.py`, `near_eyes.py`, `near_people.py` | The photos cut into turned pinhole views at full size, those that look at the measured ground kept. If there are more than memory holds (20 MB each), the most useful ones: 460 of 1,023 lost 2 % of the points a sharp view. 48 visitors' views added. People and cars found. **Stops here** |
| `fit` | `near_fit.py` | The training (below). Then a second, lighter one from fewer, larger discs, for phones |
| `join` | `near_rim.py`, `near_better.py`, `near_graft.py`, `near_unseen.py`, `near_comb.py`, `near_ghost.py`, … | The new middle put into the live scene, what the live one had better kept, strips nobody saw closed |
| `ground` | `near_sink.py`, `near_middle.py`, `near_mend.py`, `near_plug.py`, `near_bright.py`, `near_crumbs.py` | The painted land lowered under the new splats and repainted from them, gaps closed, brightness compared with the old scene, loose bits out |
| `around` | `far_ground.py` | Chapter 6, up to its preview. **Stops there** |
| `pack`, `app`, `check` | | Files for the app, a local app to look at, numbers and pictures |

### The training

msplat's own trainer, opened up from Python (`near_fit.py`), about 3,000 to 5,000 steps, 3 to 8 minutes, 9 to 13 GB:

- The measured points become discs lying on their surface. The first model stands for everything beyond the radius and isn't changed.
- First colours come from the photos that see a point best. Ground a photo sees edge-on isn't taught by it: that smears it. (What faces away from the photo doesn't count as edge-on: dry stone walls are two hands thick, and points of their far side once kept the near side from being learned.)
- Every 100 steps each splat is brought back within its limits, and splats that have faded are put to use where the photos still show more detail than the model has.
- A new background colour in every step, so that anything standing in front of nothing turns transparent. With one fixed colour, pale ground turned green and see-through. Open sky counts as nothing.
- Every fifth step is a visitor's view without a picture. There only one thing is taught: what lies behind a measured surface may not shine through. Colours are held still in those steps.
- The trainer widens every splat by 0.3 pixel²; the same is written into the file, so that splats don't come apart for a visitor who stands closer than the photos did.

### What the join has to get right

- **What can't be measured is missing in the new ground:** plain cloth, black hollows, things a centimetre thick. `near_better.py` draws old and new from the photos' own places and compares both with the photos; where the old one is nearer by 15 grey levels or more over a square metre, it stays. Look at `near/<site>/better.jpg` (photo, old, new): torn cloth, cut-off banks and see-through hollows are right finds, needles that only look right from the photo's place are not.
- **A cloth stains what lies behind it.** The training doesn't know a tent hangs there and paints its colour onto the deck and the stones behind. The driver finds the missing cloth, takes it whole from the live scene, and writes down where it hangs (`cloth.npz`). **Then run `--from fit` once more:** with that file there the cloth's outline is left out of the lesson, and planks and stones come out clean.
- **Rods, wires, ropes and poles** lie flat on whatever is behind them. `thin_things.py` takes them back from the live scene. No tool finds them all: look at every built thing from all sides (`round_view.py`).
- **Painted land under the new ground** hides it wherever it stands higher. `near_sink.py` lowers it; `near_under.py` and `scene_check.py` name places where it still does.
- **The new ground must be as bright as the old**, because the land round it, the sky and the far rocks keep their brightness. One came out half a stop too bright: a round pool of light, in none of the numbers. `near_bright.py` measures it from straight above and corrects over 0.3 stops.

## The stop: people

Look at `near/<site>/t/people.jpg` and take false finds out of `people.txt`. The finder took a hut for a truck and would have thrown out nearly every photo from above. Only people inside the circle that is made anew matter; the driver drops the others from the list by itself. Animals that lie in the same place in every photo stay in the scene; what moves goes.

Someone who stood still in several photos is measured like a rock and leaves a pale ghost. The driver hides people's places while measuring. Behind someone who never moved, no photo shows anything: that patch is closed with rock and gravel from right beside it (invented; `behind.jpg`, `stamp.jpg`).

## Gaps

In this order:

1. **Do photos show it?** `near_unseen.py <scene> <points> --look` lists the photos with a free view of each gap. Matching needs three photos that agree, and a sparse ring at eye height has one every 7 m, 40 degrees apart; their depths there were noise although each showed the ground sharply.
2. **If a few do:** `mono_photos.sh` gives each photo's shape from Depth Anything 3 (it has no scale); `near_mono.py` ties it to the measured points round the gap and shifts it piece by piece until the neighbouring photo shows the same. Held against measured patches: 1 to 3 cm off on rock and sand, 10 cm on a big cactus. A shape with bands or steps is wrong.
3. **If none does:** `near_unseen.py` closes it from rim to rim along the photos' lowest lines of sight, and `shore_stamp.py` copies finished ground from beside it onto it. **Invented.** Look at `unseen.jpg` (pink): a pit, a well or a ravine there belongs in `near.hollows` instead.

## Settings (`near` in `scenes.json`)

Only what differs from the defaults. The common ones:

| Key | Default | When |
|---|---|---|
| `radius` | by coverage, 14 to 32 m | smaller on a ridge; going farther than the photos measured draws ground nobody saw |
| `fine`, `fine_to`, `slope` | .024 m, 5 m, .0016 | coarser for a wide place (.036 at a pit seen from farther off) |
| `away`, `beyond` | 45, 95 m | raise `away` when a ravine or cliff farther out is trained as a patch |
| `most` | all views | 420 to 500 when photos are many: a training holds all its views in memory |
| `hollows` | none | pits, wells, ravines: `"e,n,r,z"`. The photos' depth isn't trusted there below z |
| `patches` | none | places farther out, trained by themselves: a ravine's walls, a cliff. See Meteorito in [12-scenes.md](12-scenes.md) |
| `also` | none | another file of measured points, where chapter 6's measurement knows the ground better |
| `ghosts` | nothing is taken away | pale figures where people stood. The driver lists the places and draws `people_left.jpg`. `""`: all of them go; `"--skip 1"`: all but number 1 of the list |
| `old` | what clearly differs | the places where the old model stays. `"--take 1,2"`: those numbers of `better.jpg`'s list; `"--take=-2"`: all but number 2; `"--take all"`; `null`: nothing stays |
| `unseen` | strips no photo sees are closed | `"--not=e,n,r;e,n,r"`: not there (`hollows` are left out by themselves); `null`: they stay open |
| `few` | gaps few photos show go to the depth model | options of `near_mono.py`; `null`: they stay gaps |
| `dark` | none | shade behind the gaps of a dark hollow (invented). One pair for each hollow, for the full and for the light file: `["--at=0,0,12 --z=-14,-1 --step .15 --hollow 1.2", "--at=0,0,12 --z=-14,-1 --step .2 --hollow 1.2"]` |
| `graft`, `sink`, `comb`, `keep` | none | more options for the tools of the same names in `join` and `ground`; [12-scenes.md](12-scenes.md) shows how the finished scenes used them |
| `plain` | false | only when just a part of an old model was made anew |
| `tree` | false | a scene that needs far more than two million splats |

## Hollows, pits, ravines

Three things went wrong at the pit with the ravine, and each will again elsewhere:

- The painted land stood up to 10 m above the ravine's floor and hid the finished splats. `near.sink --also=e,n,r`.
- Photos that look at a ravine's walls stand farther off than 45 m: without `away: 70` they had no depths and the walls stayed half made.
- The thinning's scan for pits ended at the visitors' circle; people look into a ravine from its edge. `shore.pits` or `--pits-at e,n,r`.

A **patch** is a second near ground round a middle of its own, for walls and floors farther out: `{"mid": "e,n", "radius": r, …}` in `near.patches`. It goes through the same steps, with its own views, its own training and a light version of it (`light_fit`; 2,200 steps and 200,000 splats without a word), and is joined with its own options (`graft`). Meteorito's two, with every setting, are in [12-scenes.md](12-scenes.md).

## Two flights

Two places 31 m apart each had their own flight, and each flight's photos turned their backs on the ground between them. The photos of one saw 46 % of the ground 30 to 36 m out from steeply enough; both together 77 %.

1. `tools/cliff_photos/feat.py` for both, then `two_flights_fit.py`: the turn, shift and scale between the two frames, from places both photographed (2,996 pairs here, half within 2.5 cm). GPS alone is metres off.
2. `two_flights.py <A> <B> <fit> <new scene>`: one folder with all photos and all depths in A's frame, nothing measured twice. `near/far/add_scene.py` gives it an entry. The same the other way round for B.
3. `surround_fewer.py`: at most 254 photos may paint the land.
4. `near.most`, and the people finder on **all** whole photos (`shore_people.py <scene> --reach 45`), not only on the chosen views: points are measured in all of them.
5. Each scene is trained round its own middle. The finished splats of each are then carried into the other (`near/two/carry.sh`, `two_flights_splats.py`), their colours moved to the other scene's level (`two_flights_level.py`).
6. If the far depths of one are measured again later, `near/two/depths_over.py <that scene> <the other> <fit>` gives them to the other one, times the scale between the frames. Half an hour saved, and both then stand on the same measurements.

## Mistakes already made here

- **Only near photos taught the ground** (until 27 December 2026): the sides facing away from them fell apart, and the comparison with the photos said "better everywhere", because it used the same near photos. Now every photo up to 95 m teaches.
- **A clean edge shows what lies behind it.** Old scenes ended in rags that hid false hollows in the painted land. The first step of [chapter 6](06-hills-cliffs-shore.md) fills them; still look from 8 and 20 m up all round.
- **Moving water is measured too**, and wrongly: a ragged fringe hung over the sea along a beach. `near_fill.py` and `near_wash.py` ask the photos' water masks, which must exist first (the driver makes them).
- **White puffs behind rocks:** in a blown-out sky the depth carries a rock's outline on, and all photos agree, white against white. The sky mask of chapter 4 prevents it, so do the land and the sky first.
- **Opaque discs behind surfaces** to stop see-through: a fringe round every beam. The visitors' views do it properly.
- **Compare with the full version**, not with a half-joined file; and compare what the live scene shows from the farthest zoom, too. One new ground scored higher on every held-out photo while the ground 34 m out had fallen apart.

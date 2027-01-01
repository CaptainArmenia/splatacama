# 4. The land out to the horizon, and the sky

`tools/surround_all.sh <scene> <site> <site>_land_v1` measures and paints everything round the site from the site's own photos: one sheet of land from 18 m to the mountains, the sky of that day, and which splats of the first model stay. No terrain model and no satellite picture is put next to the splats, so nothing has to be made to fit them. It was the third attempt at surroundings and the first without a visible join.

```sh
TO=points tools/surround_all.sh my-place my-place my-place_land_v1            # scene, site, name of the files: depths and masks, then stop
open checks/env2/my-place/sky_land.jpg checks/env2/my-place/sea_land.jpg      # LOOK (below: "What has to be right")
tools/surround_all.sh my-place my-place my-place_land_v1 heights              # everything from there on
tools/surround_all.sh my-place my-place my-place_land_v2 paint                # any later time: from one step on, under a new name
```

15 minutes for 127 photos, 6 of them for the depths. All its pictures go to `checks/env2/<site>/`.

What has to be there before it starts:

- the scene's entry in `scenes.json` and its cut model: `splat_nosky/<scene>_nosky.splat`, `actual/<scene>_actual.npz` and `.splat` (`new_scene.py`'s step `cut`);
- the site's entry in the trial app, and that app running on port 3060. Two steps look at the finished page and compare it with the photos; without the page they fall back on a rule, which is worse.

The result stands in the trial app under `surroundings`, which only that app reads. For a new place, give it its normal entry now, and every later tool treats it like the live ones:

```sh
python3 tools/first_entry.py my-place --app ~/repos/splatacama-cliff --name "Pirca X" --description "…"
```

The land alone is right for the ground and for looking down. **It isn't enough for hills, cliffs and rocks.** Seen from eye level, a hill on this sheet is a smooth cone with its colours pulled down it. Chapter 6 puts real splats there, in every scene. They end 450 m out. A coast beyond that stays on this sheet, and where it comes out as a row of smooth dunes, chapter 6 has layers for it ("A far coast in layers").

## The steps

Work goes to `env2/<scene>/`. Each tool says at its top what it does; [tools/](tools/README.md) has all of it.

| Step | What happens |
|---|---|
| `stereo` | **Every photo's depth, pixel by pixel.** PatchMatch stereo on the graphics chip (`surround_stereo.py`): each pixel holds a small slanted plane, tries its neighbours' planes and small changes to its own, and keeps the one that makes 11 × 11 pixels agree best with the three neighbouring photos that agree best (of eight). **Which eight decides everything**, see below. It starts from the first model's depth and from elevation data. Three rounds: half size, half size with the neighbours' own depths having to agree, full size. Photos from high up are matched with each other as well (`--high 3`) |
| `points` | **What the photos agree on.** A pixel's depth counts if the point it gives, sent into another photo and back by that photo's depth, lands within a pixel. Then elevation data is laid under those points (shifted and raised to fit: it sits 15 to 25 m off the photos' frame), the lean is measured from the sea's horizon, the shoreline is taken from a satellite picture and, within 150 m, from the photos. Then where each photo shows open sky and open sea: nothing can stand in front of that |
| `heights` | **One height for every spot**, on a polar grid: 2,048 bearings by rings that grow 0.35 % apart. At every place the photos vote, height by height: a point in front of what a photo shows there is free, one just behind is solid. The surface goes where the votes above it say free and those below say solid. What nobody sees must stay under the lowest free line of sight |
| `surface` | The votes made into one clean surface: islands of few votes go; what stands on the ground is told from the ground; the ground under and behind it is drawn on from what is seen round it; between 350 and 800 m the elevation data takes over. Near the site it may lie nowhere above the first model's own surface, because photo pairs bridge a narrow gully like a roof |
| `layout` | How the surface is laid out on its picture and its mesh. Columns are bearings; rows follow the ground outwards, dense where the ground can look large. So nothing is ever smeared across a rock face by the layout itself |
| `paint` | **Colours for eyes near the ground.** Every patch takes its colours from one photo that sees it freely, sharply and from much the direction a visitor would. Neighbouring patches share a photo where they can (belief propagation), exposures are evened, joins vanish in the gradients (Poisson). Waves differ in every photo, so on water changing the photo costs four times as much |
| `finish` | What no photo shows is filled with patches of like ground from the same distance: land from land, water from water, rock from rock. Sea colours that fell on land go, and the other way round |
| `sky` | The sky for the whole dome, and in it everything beyond 3 km, as photographed. Where no photo looks: another stretch of the same sky. Overhead: the seen clouds moved over the flat layer they lie on. `sky_from` in `scenes.json` takes the sky of another site flown that day |
| `above` | **A second picture, for eyes high up.** On the first one a bush is drawn out behind itself along the photo's line of sight: right for low eyes, brush strokes from above. This one is laid from ground that photos saw steeply and from the first model seen from straight above. The app blends from one to the other as the eye leaves the photo's own angle |
| `grain` | A tile of the site's own gravel, small plants and rock face, for a visitor standing close. Marked once by eye in `env2/<scene>/grain.json` (`surround_grain.py --find` proposes places); without that file the step is skipped, and the land is plainer close up |
| `horizon` | Rows of the mesh are put where hills need them, so that no skyline comes out cut or toothed; from 600 m on, colours follow a fitted haze: each spot's own colour going over to the sky's with distance |
| `export` | **The app's files**, and the choice of splats: the page is photographed from the photos' own places with and without splats, and a splat of the first model stays where it brings the page closer to the photo |
| `air` | Floaters out: a photo whose measured depth lies well behind a splat says there is clear air where it hangs. The verdict is a clump's, not a single splat's; single ones taken out of a solid surface leave holes |
| `pack`, `check` | The packed files; then the page against the photos, patch by patch |

### Partners that see the same ground

A photo's depth is only as good as the photos it is compared with. The choice went by angle, distance and whether the ground lies inside the other photo's frame. That isn't the same as seeing it: round a pirca on a hilltop, a photo from 20 m up that shows the plain behind the hill got partners 10 m away and lower down, which have the hill in the way. Neither the far nor the near depths measured that plain in more than a few photos; it stayed a smooth painted sheet with false dips in it, and it looked as if nobody had photographed it. Since 29 December 2026 a partner counts for a piece of ground only if its own first depth has nothing nearer than half the distance in that direction (`--free .5` in `surround_stereo.py`). Of eight photos tried, five had partners that saw 0 to 8 % of the ground in question; with the new choice they see 48 to 90 % of it, and the other three stayed as good as they were.

Scenes measured before that date are worth measuring again when something behind a hill, a wall or a crest looks smooth: `AGAIN=1 near/far/far_depths.sh <scene>` (the old depths stay beside the new ones as `stereo_full_before`).

**A second round that starts from the finished scene adds nothing.** Every far depth of one scene was measured once more, each photo beginning with what the finished scene shows from its place: 35 minutes for 270 photos. The share of ground with a right depth stayed the same to within two hundredths in every direction. After a first rough pass on 16 photos it had looked like a clear gain, because the finished runs weren't compared yet.

## What has to be right, and how it goes wrong

**Look at `sky_land.jpg` and `sea_land.jpg` first.** Two masks decide what the land can be, and both began as simple rules about colour:

- *Pale land taken for sky.* Everything blue, or bright and grey, that joins the top of the picture was sky. Pale sand under a hazy sky fits that. At one site 9 of the 12 photos of the hill behind the road had it as sky, so it was never measured, its ridge broke off, and its bushes stood there as shards. `sky_land.py` takes back what at least two other photos measured as land, then what has the land's colour beside it. In its picture green was called sky: a cloud in green is wrong, a hill left purple is wrong too.
- *Land taken for the sea.* Everything bluer than land that looks down on the sea by the elevation data was sea: a gravel beach with its boats, grey-blue cabins, a shaded rock 15 m away. A line of sight "to the sea" passes through all the land in front of it, and hidden ground must stay below every line of sight, so a fifth of that scene's land came out more than 3 m too low, in trenches. `sea_land.py` asks where the line can really go. `tools/trench.py <scene>` measures the damage: over 3 % by 3 m and more, something is wrong with a mask.

Other things to look at:

- **The horizon, all the way round.** No photo saw most of it, so comparing with the photos misses it. The owner found hills cut off, saw teeth and sea on hills at 13 sites that had passed every check.
- **The ground behind every edge, from 8 and 20 m up.** A cove or gully that only photos from high up look into became a ramp of streaks while those photos were matched only with low ones. Chapter 8 has the repair for old scenes.
- **The level of the sea** against the water's edge in the photos.

## Marks made by eye

Optional keys in `scenes.json` for what no rule finds. All of them name places in metres:

| Key | For |
|---|---|
| `tracks.json` in `env2/<scene>/` (not in `scenes.json`) | Dirt roads and paths, marked roughly on the plan: `surround_tracks.py` finds their exact line in the pictures and the view from above lays them with the ground of tracks. Without it they break off where photos end |
| `flat` | Water, whatever the depths say: a breaking wave stood up as a pale lump |
| `close` | Rocks on a hilltop that photos only look up at came out as pillars: the gaps between them closed |
| `ridge`, `headland` | A headland that one photo shows: built from its foot and its skyline, or from that photo's estimated depth |
| `far` | Hills that only photos taken from beside a wall show |
| `plan` | Ground nobody saw from above, sewn from a photo taken straight down (invented arrangement) |
| `clean` | What to cut out of the first model |
| `tall` | How high a loose bush may stand and still be a bush |
| `walk` | A scene photographed on foot: how high the camera was held |

## Facts worth keeping

- The elevation data sits 15 to 25 m off the photos' frame and its coast another 20 to 30 m. One island in this region is twice as high in it as in reality.
- On the page, the land lies bare and 15 cm below the model's ground as far out as visitors get, plus 2 m (the near ground lays it anew under its own splats, chapter 5): otherwise a visitor who steps under an awning is inside the land's copy of it.
- Splats are never faded at the edge: a half-transparent splat shows as a dark shard. They are left out one by one.
- Each splat has one depth for the graphics chip, its middle's, so the land cut long splats off along straight lines. The app's `splatLand.ts` gives each the depth of the plane it lies in.
- The land's file counts the photos in one byte: at most 254 may paint it. `tools/surround_fewer.py` picks those that show most of the land. The number is written into the app's entry (`photos`), and **the file can only be read with its own number**: with another one the page shows a white wedge from the place to the horizon.
- The land and sky pictures of a new version are links to those of the version before. Never write into them in place: copy first.

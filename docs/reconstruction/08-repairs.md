# 8. Repairs: flaw, cause, remedy

Look here first when something looks wrong. Most flaws come from one of a few causes, and the obvious remedy was usually the wrong one.

**Before repairing:**
1. Look at the same spot **in the photos**: `near/far/seen.py <scene> " e,n,u" out.jpg` cuts it out of every photo that shows it. `near/far/hit.py <scene> <version> " <view>" x,y` tells where a pixel of a picture is. A lump that looked like debris was real rock; the fault was the gap beside it.
2. Put the photo, the live scene and the new one side by side **from the photo's own spot**: `near/far/pv.py`.
3. Find out which splats draw it (`near/far/whosplat.py`) and which points they came from (`near/far/who.py`).
4. Look for the same flaw in the other scenes, and say where it is.

## Near the visitor

| What you see | Cause | Remedy |
|---|---|---|
| Smeared ground, needles, see-through bushes, brown land showing through every gap | The scene has only its first model there | Chapter 5, all of it |
| Bushes still see-through after chapter 5 | Too few points on leaves, or photos without depths | Check that every photo round the bush has its depth; `near_plants.py` |
| A tent, awning or cloth in rags | Plain cloth can't be measured | `near_better.py` keeps the live one; then `--from fit` once more, with `cloth.npz` there |
| A house's wall one can look through, slabs and scraps hanging before it, a gable gone | Plain boards seen at a flat angle can't be measured | `near/far/facade.py <scene> <in>.splat <out>.splat --wall "e,n;e,n@low,high" --also <light in> <light out>@.045 --like --pic walls.jpg` lays the photos' own pictures on the flat wall (chapter 6). The ends as someone standing before it sees them, left first. Take the scraps out first: `near/far/out_of.py … --in "<outline>" --above <z> --not-in <published>.splat`. A roof or a road lies on a plane too: `--sheet`, laid before the walls. An example of a whole house, with its gate and tarpaulin, in the right order: `near/far/hut_02.sh` |
| A black hole in open ground near the middle, or many small ones in a ring where the near ground meets the surroundings | No photo looks in there, and the painted land under it is dark | `near/far/closegaps.py <scene> <in>.splat <out>.splat --also <light in> <light out>@1000000 --land <version> --pic gaps.jpg` (chapter 7; by itself at the end of `thin`). A place it leaves open because its rim is uneven: `--in "<outline>"` (invented) |
| Gravel, tufts or crumbs on a roof, a car or a road that is burnt white in the photos | Nothing could be measured there, so it was closed and dressed like a hollow. It is pink in `near/<site>/unseen.jpg`: look for roofs in it | From the published version: `near_better.py … --take all` lists the places by number, `shore_spare.py` brings them back. It only brings back what is solid; a gate or a sign comes with `near/far/take.py --in "<outline>"` |
| Cloths of the road's colour in the narrow gaps of a gate or fence | The gap was measured at the gate's distance by nearly every photo, so `veil.py` can't tell | `near/far/out_of.py <scene> <in>.splat <out>.splat --in "<outline>" --above <z> --only "L>150" --edges 5`: only bright splats go, and none within 5 cm of a dark one, or the sunlit top of each rail goes too. Look from inside and from outside, each side has its own cloth |
| Rods, ropes, poles gone, or brown stripes on what is behind them | A centimetre thick: no depth map has them | `thin_things.py` takes the live scene's own needles back, checked against the photos |
| Pale specks in a dark face or hollow | Gaps of 5 to 25 cm in the shade; sunlit ground far behind shines through | `near_plug.py`: discs of the shade's colour, only where the live scene was closed and dark (invented shade) |
| A pale figure | Someone stood still in several photos and was measured | `near_ghost.py` lists the places and takes none away by itself. `near.ghosts`: `""` for all of them, `"--skip 1"` for all but number 1; then `--from join` |
| A hole as wide as a person in a wall, with dark rags in it | Nobody's photo shows what they stood in front of | `near_behind.py`, `near_stamp.py` (invented, from right beside it) |
| A ragged grey fringe over the water's edge | Waves were measured as ground | `near_wash.py`; masks must exist before `fill` |
| The new ground is a round pool of light | Brighter than the land round it | `near_bright.py`. First ask the photos which of the two is right |
| Chalk-white lines in pale sand | Photos evened out with plain factors pushed sand past white | `near_tone.py` in log-odds (the default now) |
| White crinkled streaks right behind the splats' edge, from 8 to 20 m up | A false dip in the painted land: one line of sight past a rock was slightly wrong, and all unseen ground was pushed below it | Chapter 6's first step does it. By hand: `land_hollows.py --level --sure --walls <prefix>`, then `land_patch.py --fill` for each strip that was a wall |
| From 20 m up a smooth grey block with a step, beside a dip that `level` had filled | The dip was filled only up to its rim; the painted land beside it was still 1 to 3 m under what the photos had measured | `near/far/ledges.py <scene> <file>.splat <version>` lists where splats and painted land are far apart (rocks and bushes show too, so look first). `land_drop.py <scene> <version> "--in=e,n;…" --even --through <file>.splat` runs the land just under the measured splats and evens out the rest, which is invented |
| A bowl in the plain, 20 m across, seen from 15 m up | The same, farther out, behind a crest | The same; `shore/<scene>/level.jpg` shows them all out to 130 m |
| A smooth pale lump beside a rock | Its unseen back was made as a ramp | `land_hollows.py --level --humps --in=e,n,r`; then chapter 6 hangs rock from its edge |
| Dark pits, 2 to 5 cm, all over a trail | Thinning | the scan for pits (`near_keep.py --pits`); measure with `near/far/pits.py` |
| The scene turns pale and grainy when zoomed out | Drawn plain, or thinned without the refit | drop `plainBlur`; `near_refit.py` |
| Walls sharp in the whole file and blotchy in the finished one, mostly in the shade | Too few splats for all that shows, and in the shade the choice used to count plain grey levels | `near_keep.py` as it is since 30 December 2026, then `near_student.py` (chapter 7) |
| A field 20 to 90 m off dissolved into blobs, nearer things sharper than ever | `near_student.py` before it had a limit for each place: it put splats to use elsewhere that few of its views had asked about | Run it again as it is now, and look at `learn_ground.jpg`; `near/far/pits.py … --reach 28` finds such fields |
| A hole one to three metres wide in a trail or a field, 40 to 90 m off, only in the finished files | The learning emptied a small spot; until 30 December 2026 its limit counted places of 4 to 8 m | `near/far/giveback.py <scene> <whole>.splat <before the learning>.splat <finished>.splat <out>.splat --cap 1999000`; by itself in the step `thin` |

## Hills, cliffs, rocks

| What you see | Cause | Remedy |
|---|---|---|
| Hills like smooth cones with streaks; rocks in the sea like tents | Only painted | Chapter 6 |
| A hill with a hole, or a dark smear on its shaded side | A training adds splats only where there is contrast, and shade has none | `tools/open_face/`: `find.py` names such faces in any scene in 50 s. Then only that face is measured, trained and joined. One hill went from 43 % open to 0.5 % |
| One side of a rock soft or see-through though it was photographed | Those photos stood 13 m off and were used at half size | Depths of just those photos with `--min-range 0`, their points added, views at full size turned to face the rock |
| A cliff smeared, see-through, with soft balls on its skyline; the photos cut it off at their upper edge | Nothing taught what lies past the edge | **Look for other pictures first**: an earlier flight, the 360° photo. Placed in the scene's frame, distances from an estimated depth tied to measured points, trained, joined: `tools/cliff_photos/` |
| Hills behind the place a smooth dome with a streaked rim | The drone photos show them small and from the side | From the 360° photo, the same way: `tools/pano_hills/` |
| A cliff only one photo shows: a grey dome | It can't be matched | That photo's estimated depth, put to metres by what is measured in the same photo: `mono_depth.py`, `surround_headland.sh` |
| The ground beside that cliff, in no photo | | Continued by an image model as a picture, then given a shape: `surround_made.py` (invented) |
| A hill that breaks off, its bushes as shards | Pale land taken for sky | `sky_land.py`; then the chain below |
| Trenches between strips of ground, sea on land behind houses | Land taken for the sea | `sea_land.py`, `trench.py`; then the chain below |
| From 10 m up, behind an edge: combed streaks or a blurred mound where the photos show a cove or a gully | Only photos from high up look into it, and those were matched with low ones | `near/far/high_depth.sh <scene> <photos>` matches them with each other (→ `env2/<scene>/high_full`, which `one_depth.py` reads). If one photo shows it: `one_depth.py`, `land_drop.py`, `land_photo.py`, `one_splats.py` |
| A far rock with a real crest and a smooth foot, or a pale hump in front of it | One photo alone sees the foot; in the others something near stands before it. The ground in front was laid on painted land that is too high | Chapter 6, "A far rock whose foot only one photo shows" |
| A comb of dark or pale teeth on a ridge at the splats' edge | The painted land was lowered in front of the ridge and left standing behind | `land_teeth.py` |
| Soft balls on a ridge against the sky | Wide splats standing over the measured rock | `near/far/unpuff.py` |
| Over a nearer crest or before the sea: a grey wedge, a pale slab, puffs, or just sea where the photos show a ridge or a headland; a smooth pillar beside a rock | Only a few photos from higher up see that far, and they were matched with lower ones that don't | `near/far/skyline.py <scene> <version>` names such places in one to three minutes, with a picture. `--fill <out>.splat --sheet --slits` repairs them. Chapter 6, "What stands against the sea and the sky" |
| A light dashed line, one pixel high, where far hills of splats stand behind the edge of the painted land | Not the scene: the app smooths the edges of the painted land, which mixes some sky into its last pixel, and splats behind the edge did not cover that pixel | Put right in `src/utils/meshAntialias.ts`: such a pixel counts as the farther one. To see whether a line comes from the scene or from the app, photograph the splats alone (`tools/look.py`, a view that begins with `S`): if they go on below the line, it is the app |
| A far crest full of small holes, or soft, in the finished file, and sharp in the whole one | Thinning goes by what a page shows, and there a crest 185 m off is ten pixels high | `near/far/skyline.py <scene> <finished>.splat --land <version> --whole <whole>.splat --fill <out>.splat --cap 1999000`; by itself in the step `thin` (chapter 7) |
| A smooth, bare band of ground across a slope 70 to 120 m off, at eye height, where the photos and the painted land show bushes | Ground laid beyond the last splats, over good painted land (`shore_hidden.py` before 30 December 2026) | Take it out by place, never by colour: the points of `shore/<scene>/fh.npz` that come after those of `f.npz`, beyond the measured ones. From the whole files and the finished ones |
| A dark boulder with a pale side in the road's colour | One photo caught it at its edge; the other side was filled with the nearest colour | `near/far/lumps.py`, `ownhue.py` |
| Long vertical streaks on a steep painted face | The mesh has a row every metre or two | A patch of splats over it. Where no photo shows it: rock texture from the side (invented) |
| Bands of holes in flat ground, in `preview.jpg` | A false floor far below: photos from low down put what lies at their feet somewhere behind it | Needs the near depths (`near_a`) of those photos: run chapter 5 first, then `--from points`. Chapter 6, "A false floor" |
| Headlands or hills across the water, or behind the place beyond 450 m, are smooth dunes | The painted land's mesh has a point every third of a degree, too few for an outline | The coast in layers of its own, cut out of the photos: `tools/far_coast/`. Chapter 6, "A far coast in layers" |
| A coloured scrap hanging in the air at another thing's distance | A few look-alike photos matched the far thing at the near one's distance | `shore.wrong`, then `--from points`; in a finished file `near/far/cutbox.py` |

### When the painted land itself is wrong

Broken-off hills, trenches and sea on land come from a mask, and everything after the mask was made from it. So the land is made again before anything stands on it:

```sh
tools/uvp.sh tools/trench.py <scene>                                              # over 3 % by 3 m and more: something is wrong
tools/uvp.sh tools/sky_land.py <scene> --dry --pic sky.jpg                        # LOOK: green was called sky
tools/uvp.sh tools/sea_land.py <scene> --open --dry --pic sea.jpg                 # LOOK: green was called sea
#   … both again without --dry when the pictures are right
bash near/far/wait.sh 22 bash near/far/ground_again.sh <scene> <site> g1 env2/<scene>_g1     # heights to horizon, in a copy; about 10 minutes
tools/uvp.sh tools/trench.py <scene>_g1
tools/uvp.sh tools/near_ground.py <scene> --new n1 --land g1                      # and on as in chapters 5 and 6
```

The live files stay as they are. `far_ground.py` then needs `--ground n1w --painted g1`; `near_ground.py` prints it so.

## Water

| What you see | Cause | Remedy |
|---|---|---|
| Surf like cut-out paper, flat white | Burnt out in the photos it is painted from | `shore_foam.py`: creases of real foam from photos taken from above (arrangement invented) |
| A cove that is a flat white hole | Painted from a photo against the sun, brightened too much | `shore_water.py` limits it now; compare with the photo's own water |
| A line across the sea, or a white slab toward the sun | The new sea ends abruptly; glitter | Tones go over from 110 to 360 m. `shore.beside` takes the water beside it |
| A rock in the surf is missing or only a rim | The swell runs over it and nothing measured it | `near/far/lost.py` finds them, `shore_lone.py` carves them, `lone_swap.py` puts them in |
| Small rocks full of holes with water showing | Thinning | `lone_mix.py`, `lonefull.py` measures it |
| A grey horn or string on the water beside a rock | Filler laid along one line of sight | `shore_strings.py` lists them; taken out by box and colour |
| Swimmers painted into the sea | They stand on no measured ground, so the people finder misses them | `sea_people.py` |
| A far coast of layers with pale dunes showing behind it | The land's mesh isn't the one that lies low for it | The land version named in `COAST_MADE_FOR` ([landmarks.test.ts](../../src/data/landmarks.test.ts)); for a new land run `tools/far_coast/run.sh` again. `show_old.py` there finds such places |
| Where the sea moves: torn waves, or holes in the ground by the shore | The sea's file was made for another version of the land | `tools/moving_sea/make_sea.sh` again, or `movingSea` out of the entry ([chapter 15](15-moving-sea.md)) |

## The painted land seen from above

| What you see | Cause | Remedy |
|---|---|---|
| Violet, brown or pale streaks behind a crest from 15 m up, though the picture from above is clean there | The app still draws the picture for low eyes at that angle | `shore.above`: the strip gets the picture from above in both. Real, nothing invented |
| Smudges where a car or people were painted out | | `shore.smudges`: covered with ground from right beside |
| A plain that ends in a line where the splats end: tufts and stones on this side, smooth paint on the other | The picture for looking down was made from photos that look along the ground | `land_dress.py`: the grain of the measured plain, laid on in pieces (invented there); by itself in chapter 6 |
| From 10 m up on, a band of grey streaks on the horizon, like a cliff | Photos from a few metres up see each far bush as a streak a hundred metres long | `land_satellite.py <scene> <version> --pic satellite.jpg`, then `land_dress.py`; by itself in chapter 6. Real ground, from a satellite |
| Coloured ground beyond the splats has turned grey | The dressing takes the tint out of small patches, which at other places is only a photo's light | `shore.dress`: `"--even 0"`, then `land_dress.py` again |
| The far plain is an even strip without bushes, seen from the highest place a visitor reaches | The satellite's ground was laid where nobody gets high enough to need it | `land_satellite.py <scene> <version> --undo`, then `land_dress.py`; since then the tool sees to it by itself |
| After those two steps the ridges have lost their rocks, a red field its colour, or pale specks lie over the tracks | The photos had painted that ground well by themselves; the satellite's 2 m pixels and the stamped grain are coarser than that | Draw the painted land alone, before and after, from six places a visitor can get to (`near/far/highviews.py` names them, `near/far/landview.py` draws). If before is better: `land_satellite.py <scene> <version> --undo`, and `shore.satellite` and `shore.dress` null, so that no later run puts them back |
| A tint where the splats end, or pale patches in hollows without splats | The painted land's colours come from other photos than the splats' | `land_tone.py <scene> <version> --over <file>.splat --pic tone.jpg`, then `land_dress.py`; by itself in chapter 6 |
| A plain far out made of soft lens shapes and long blades | The photos saw it almost edge-on | `shore.plain`: real sand and scrub measured elsewhere, under the place's own broad colours (invented grain) |
| A pale road turns white where the splats end | Burnt light in the painting | `ground_glare.py` |
| Stripes of stones and glitter behind a crest | Hidden ground at the sea's level was painted as sea | It stays ground now unless a photo shows water there |
| A white wedge from the place to the horizon | The land's file is read with the wrong number of photos | `photos` in the app's entry must be the file's own |

## Loose things

| What you see | Remedy |
|---|---|
| Feathers, puffs, shreds in the air from the side | `surround_air.py`: the photos looked through them. Judge clumps, never single splats |
| Crumbs on the skyline | `sky_crumbs.py` |
| Tufts at breast height near a path | `near_crumbs.py`: a passer-by four photos had measured |
| Things only on the phone | `light_crumbs.py` |
| An olive, rust-red or deep yellow patch in a gap between stones, seen from low down | A large dark splat that no photo saw whole, so any colour of the right brightness was good enough for the training. `near_oddhue.py <scene> <file.splat> … --dry` counts them; without `--dry` they take the hue of the small splats round them. Both files, and the unthinned ones |
| Stones look softer than in the live version from two or three metres | Measure before repairing: `near_better.py <scene> <live>.splat <new>.splat near/<site>/t out.npz --radius 24 --take all --sharp .1 --wide 1200` prints, for each two metres from the middle, whose fine detail follows the photos better (minus: the new one's). Closer than any photo was taken, crispness is grain, not detail |
| A smooth brown or grey smear in sharp ground, 30 to 110 m off behind a hump, seen from 5 m up and more | Ground that no photo shows, left without splats. `shore_hidden.py --alone` lays it in a scene that has been stamped already, `shore_stamp.py` dresses it, then thin again (`--from thin`). Invented |
| A palm's crown, a roof or white puffs hang in the air, where the photos show a shed or a house under them | The mask took the thing for sea (grey metal before the water) or for sky (a white wall before a pale sky), so nothing taught it. `near/far/hanging.py` finds it (`REAL`). Correct that photo's mask by an outline, take the leftovers out by place (`near/far/out_of.py`), then `mono_piece.sh`, `one_depth.py --over` and `one_splats.py --photo --in "<outline>" --land` for what one photo shows. `--land` keeps to what the mask calls land; without it the sky beside the wall comes along. Written down as a script it can be the scene's `shore.then`, which runs again by itself: `near/far/village_02.sh` is one. The picture is real, the distances are partly a depth model's, and the side that photo doesn't show is missing |
| A small pure white patch in a gap between rocks, seen from above; at eye height it melts into the sky | A scrap of sky: `sky_scraps.py <scene> <file.splat>` lists them, with an out file it takes them away |
| Small brown or grey lumps with soft edges, standing in the sky on the crest of a rock | The flat top of a rock was laid like the plain, and tufts were stood up on it. `sky_scraps.py` takes such splats out as well, whatever their colour, when at least four photos look past them to open sky (`--any`); what is the only ground there comes down to the skyline instead. Name the near ground with `--made`: it stays as it is |
| A pale sheet standing in the air beside a rock that `one_splats.py` put in | Ground far behind it, which the depth model put right behind the rock. Leave that part of the photo out (`--but`); an outline on the ground often can't separate the two |
| A pale blue patch on the skyline, or behind a rock near the sea | A strip of sea taken for land: `sea_strips.py`, then `--from points`. In a finished file by place and colour |

## Rules for any repair

- Work on copies under a trial name. Keep the version before.
- Repair the **whole** files too, not only the thinned ones, or the next thinning brings the flaw back.
- After it, look at the place from three heights and at what lies behind it.
- If something is made up, use what lies right beside it, at its true size, and say so.
- Two things that never helped: opaque discs behind a surface, and guessing a height by how well the photos agree.

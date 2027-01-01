# 6. Hills, cliffs, far rocks, the shore and the sea

**For every scene, inland or by the sea, new or reprocessed.** Beyond the near ground, everything on the painted land is one sheet with a picture on it. From above that's fine. From eye level a hill is a smooth cone with its colours pulled down it, a cliff is stripes, a rock in the sea is a tent with surf smeared up its sides. The photos show all of these sharply from 40 to 200 m, and chapter 4 has already measured their depths. This step makes splats of them, from the edge of the near ground (24 m or less) out to 450 m.

It was once listed as a step for scenes by the sea. An inland scene was then shown with painted hills, after passing every other check, and the owner saw it at first glance.

```sh
tools/uvp.sh tools/painted_hills.py <scene> <version>       # 5 s: how much of the hills a visitor sees is still paint. Before and after
tools/uvp.sh tools/far_ground.py <scene> --new n1 --live n1w --land n1w --to preview       # near_ground.py starts this by itself
tools/uvp.sh tools/far_ground.py <scene> --new n1 --live n1w --land n1w --from views       # after looking at preview.jpg
```

An hour for a scene with 100 to 150 photos when the machine is free: 10 minutes to the preview, 5 for the training, 10 for ground and joining, 30 to 45 for thinning both files and letting them learn, the rest for packing and checks. `--from` and `--to` run a part of it, `--from points --measured` keeps the measured points and only makes again what follows them, `--dry` prints the commands. Its work and all the pictures named below lie in `shore/<scene>/`.

It measures from the photos' far depths, `env2/<scene>/stereo_full`. If they are gone, or were made before 29 December 2026, measure them again first ([chapter 4](04-land-and-sky.md), "Partners that see the same ground"): with badly chosen partners the plain behind a hill stays paint. Where the far depths matched badly and the photo's near depths (chapter 5, `env2/<scene>/near_a`) matched well, the near ones are taken, pixel by pixel, by the matching's own cost.

**Two names for the painted land.** `--land` (or `--ground` when it isn't live yet) is the land everything new is held against and lowered from. `--painted` is the same land *as it was painted*, before `near_sink.py` lowered it under the near ground. Give both when the land was made anew: `--ground n1 --painted g1`. Where `n1`'s false dips were levelled and `g1`'s weren't, `--painted n1` is right.

`painted_hills.py` looks from nine places at eye height and 6 m up, along 720 bearings: of everything steeper than 1 in 4 that a visitor sees between 24 and 450 m, how much is splats, how much paint, and for each painted place which photos really see it, with nothing in front, the nearest first. Scenes that had this step have 94 to 100 % as splats, the others had 11 to 29 %. **What photos show has to be splats in the end.** What no photo shows is made up either way, and said to be.

## The steps

| Step | Tools | What it does | Look at |
|---|---|---|---|
| `level` | `land_hollows --level --sure`, `land_patch --fill` | Fills false dips of the painted land, before anything is compared with it (below). Only in a version that isn't live | `level.jpg`: red was filled, yellow left alone, reasons in `level.log` |
| `mask` | `sky_land`, `sea_land`, `shore_mask`, `shore_wet`, `sea_strips` | Parts every photo into land, water and sky. Colour alone fails: bare grey rock passes for foam. What tells them apart is depth: several photos agree on rock, and each gives moving water another depth. Then every piece of "water" is compared with certain sea and certain land in the same photo. Photos that show almost no sea get no mask of their own; there `sea_strips` marks the strips between the rocks of a crest, or they are measured as pale blue rock | `sky_land.jpg`, `sea_land.jpg`, `wet.jpg`: red became land, blue stayed water. White surf must stay blue. `strips.jpg`: blue is sea |
| `people` | `shore_people`, `shore_beside` | People, animals and vehicles in every photo, at full size. Nothing is measured or learned there. A **parked** car (at one place in at least half of the photos that see it) stays and is measured like a rock: masked, it became a wreck on soap-bubble ground. A car that drove off is masked | `env2/<scene>/people.jpg`: is a rock or a hut among them? Its number goes into `shore.nobody` |
| `points` | `shore_points`, `shore_known`, `shore_whole`, `shore_stand`, `shore_pick`, `shore_press`, `shore_close`, `shore_tops`, `shore_slopes` | Measured surfaces: at least two photos agree to 1.2 % and no more look through. A second look asks *all* photos about what was dropped, because a hilltop is seen from its two sides. The points are pressed onto one surface (at 80 m the photos scatter by half a metre). Out to 75 m all measured ground goes along, to 180 m every slope that faces visitors, beyond that rock and steep ground. Level ground that only single photos show gets its tufts and stones from them (below). Then the gaps a visitor would see are closed | `known.jpg`, `stand.jpg` (from above: measured alone, then with what was added), `pick.jpg` (red becomes splats), `close.jpg`; `level.jpg` again if the dips were levelled a second time |
| `preview` | `shore_preview` | What the scene will be put together from, as plain discs, in seconds, before anything is trained. **It stops here** | `preview.jpg`: pits, steps, bare borders, edges in the air, people |
| `views` | `near_tone`, `near_tiles`, `near_eyes` | The photos at the painted land's exposure, cut into views at full size right up to every edge, and 48 visitors' views without a picture | |
| `fit` | `near_fit --shore` | The training of chapter 5, on these points. The laid plain is held as it is (below). What isn't rock is drawn in a new random colour each step or left out of the lesson, or every rock gets a halo of sea and sky | the log's last lines: how much shines through |
| `ground` | `shore_lone`, `shore_carve`, `shore_water`, `shore_foam`, `ground_glare`, `sea_people` | The painted land set right round the new splats, and the sea painted anew (below). Without a sea, `shore_water` only gives steep painted ground behind the new splats plain broad colours, so that no streaks shine through a gap | `carve.jpg`, `lone.jpg`, `foam.jpg` |
| `join` | `shore_join`, `near_wash` | Into the scene. The old model's splats of the same rocks go | the views, the phone's file too |
| `stamp` | `shore_hidden`, `shore_stamp` | Hollows that no photo shows but visitors do are laid with plain ground (below). Then those, everything else that no photo shows, and the laid plain are dressed with finished splats from beside them, piece by piece, turned to face the same way (invented; on the plain the pieces follow the photo, below) | `hidden.jpg`: pink was laid; `stamp/*.jpg`: before, where, after |
| `better` | `near_better`, `shore_spare`, `sky_scraps`, `near/far/skyline`, `near/far/hanging`, `near/far/veil`, `near_oddhue`, `land_tone`, `land_satellite`, `land_dress` | Where the older splats are nearer to the photos and were solid, they come back. Scraps of sky go: small white sheets in a gap between rocks, where photos look through to the sky, and anything else that four photos or more look past to open sky. Then what stands against the sea and the sky is held against every photo taken from where visitors stand, and put right (below). Then what hangs in the air with nothing under it, and sheets between the rails of a gate or the twigs of a bush (both below). Then a look back at the version that is published: nothing is changed, but the picture shows where that one is still nearer to the photos. Large dark splats in gaps between stones that got a colour nothing round them has take their neighbours' hue. The painted land beside the splats takes their tone, the far ground gets what a satellite saw of it, and the painted plain beyond the splats the grain of the measured one (all three below) | `spare.jpg`, `skyline.jpg` (what is still wrong after the repair), `hanging.jpg`, `veil.jpg` (rails and posts must still be there), `back.jpg`, `tone.jpg`, `satellite.jpg`, `dress.jpg` |
| `thin` | `sky_crumbs`, `near_crumbs`, `near/far/closegaps`, `near_keep`, `near_refit`, `lone_mix`, `near_student`, `near/far/giveback`, `near/far/skyline`, `light_crumbs` | Small repairs in the whole file, then both files down to their budget, then both taught to look like the whole one; spots that got worse get their old splats, and the computer's file the whole one's own far crests (chapter 7) | `crumbs.jpg`, `gaps.jpg`, `thin.jpg`, `learn.jpg`, `learn_ground.jpg`, `given.jpg` and the same four with `_light`, `worse.jpg` |
| `pack`, `app`, `check` | | Files, a local app, and every check of chapter 9 that a machine can do, with close-ups of both files | everything the log names |

## How the harder parts work

**False dips of the painted land (`land_hollows.py --level --sure`).** Where no photo measured the ground, chapter 4 keeps the land under every line of sight. (Mostly the photos did see it and only had the wrong partners. With the better choice of partners there are fewer dips to begin with.) One line that is slightly wrong, and behind a rock or a crest there is a bowl, up to 6 m deep, with streaked walls. One inland scene had eleven of them, 1,142 m² in all. Every later step measures itself against this land, so they go first: `shore_close.py` had hung rock faces three metres down into one. What is filled ends level with the measured ground round it, with rocks left out of that level: every measured spot keeps its height, and the ground between them is stretched evenly. (A ramp from the rock down to the ground, the first attempt, stayed a smooth pale lump beside the outcrop.) Three rules came from a hilltop where 567 m² of a real slope had been filled up to a plane between two hills, as much as two metres too high, with a wall round it:
- **Only what has walls is a dip.** Ground that lies gently under the level is a slope nobody measured, and it stays.
- **A dip is filled only by what it is deeper than its own surroundings,** and the fill fades out four to seven metres from its walls.
- **The measured points decide (`--points`).** On a scene's first run there are none yet. The driver therefore levels a second time as soon as `points` has measured them, starting from the land as it was. Where they lie nearer to the old land than to the level, the place is left alone.

Tested on four scenes with half of the measured points hidden: at the filled places the land was off by 0.6 to 1.3 m before (median) and by 0.1 to 0.3 m after. 83 to 97 % of the hidden points came closer, 1 to 11 % moved away. Without the three rules the hilltop got worse at 53 % of them.

A dip is also left alone, and listed with the reason, when
- two photos look through it, counting only well-matched depths (a dozen poor matches had "looked through" solid ground);
- it opens to the sea;
- ground right beside it was measured as low;
- it is deeper than 9 m, or runs out at the last ring, 130 m.

On two scenes with real ravines and coves it touched none of them. Where it guessed wrong, `shore.level` takes `--also=e,n,r;e,n,r` or `--not=e,n,r`, and then once more `--from level`.

The step never touches a land that is live. To mend dips in one, give its files another name first (`env2/app/<site>_land_<live>_*` → `…_land_t1_*`, copies, not links) and run with `--ground t1 --painted <live>`.

**Closing gaps (`shore_close.py`).** A cliff photographed from above has its upper edge and patches of its face; seen from below, the edge hung in the air as a crust with holes. From the places visitors take, each gap in the measured surface is found and closed: hilltops first, with one surface from rim to rim; small gaps from their neighbours; under an edge with nothing below it an upright face is put down to whatever stands before it, in the colours of measured rock near by. Rules that keep this honest:
- Whatever a photo looks through stays open. A single photo's depth is good to half a percent, so its word counts from 1.3 % of the distance and 15 cm on.
- A gap is never closed wider than 1.4 times the points' own spacing: a single stray point became a soft ball on the skyline.
- Nothing is made up under the painted land more than 40 m inland.
- What hangs 0.2 to 2.5 m over a measured surface goes; so does what sticks out of the outline from two visitors' places, and points alone in the air.

**A plain that only single photos show (`shore_stand.py`, `near_fit.py`, `shore_stamp.py`).** Photos that look out over level ground at 10 degrees, all from the same side, can't be compared with each other: nothing in them shifts enough to be measured. Round a pirca on a hill, 6,400 m² of such a plain stayed smooth paint beside stony ground that had been measured, with a torn border between the two. Its *height* is known, though. It is the painted land, whose dips are levelled, and beside measured ground it was off by 4 cm. Splats are made of it in three steps, and each of them is needed. A fourth carries the plain on where the splats end:

1. **Laid (`shore_stand.py`, step `points`).** Each pixel of a photo is put where its line of sight meets the plain. What is darker than the pale ground round it (tufts, stones, bushes) doesn't lie flat there, it stands: each dark patch is cut into single tufts, each with one foot on the ground, as wide and as tall as the photo shows it. (The same photo laid flat, `land_sharp.py`, had tufts three to six times too long, combed away from the camera.) It only works on gentle ground, out to 75 m, where nothing was measured (a half-metre square counts as measured when its points cover 35 % of it; a single stray point used to be enough, and left a gap), and from the photo that shows each spot largest. It must know what each photo really has in sight, so `surround_second.py` first draws the scene's own depth from every photo's place. Two traps. Straightened photos have a black frame a few pixels wide, which became black tufts (`Shore.inside()` keeps it out). And photos differ in brightness, from one to the next and from their middle to their corners, which left stripes and wedges. So they are evened out where two of them meet on pale ground: each photo as a whole first (`even()`), then what is left along the seams, fading out over ten metres into each photo (`seams()`). Only with each other, never with a part of the measured ground.
2. **Held (`near_fit.py`, step `fit`).** The points carry a mark, `still`: 1 for what stands, 2 for the ground between. The training may not move, resize or recolour them. It only makes them as bright as the measured ground within some ten metres (taken from the nearest measured points, the shift jumped along a line across the plain). When it could, it fitted them to the one low side that photographs them, and from above they turned into pale, coloured and black blotches.
3. **Dressed (`shore_stamp.py`, step `stamp`).** Seen from above, laid ground is still soft and full of the spots that hide behind the tufts. So it is replaced with pieces of *measured* ground of the same plain, tufts included. Each piece is chosen so that its dark things lie where the photo has them, and it takes the photo's broad colours. Bushes over 80 cm stay as they were laid.
4. **Carried on beyond the splats (`land_dress.py`, step `better`).** The splats end 75 m out. From 15 m up, the plain ended there in a line: tufts and stones on this side, smooth paint on the other. The painted land has a second picture for looking down on it, and photos that look along the ground leave that one smooth. It now gets the fine grain of the measured plain, seen from straight above and laid out in pieces of five metres, each from another place, over the picture's own broad colours. This costs no splats and carries the plain on out to 600 m. It also takes most of the tint out of patches a few metres wide (`--even .7`), because at one place green and pink patches were nothing but single photos' light. Where the photos show coloured ground, a field of reddish succulents for example, that is wrong: compare `dress.jpg` with the photos and set `shore.dress` to `"--even 0"`.

Real in the end: where the tufts stand, how large they are, the colours over a metre and more. Made up: each tuft's own form and the fine grain of the ground, which come from other places of the same plain.

**Hollows behind the humps (`shore_hidden.py`, step `stamp`).** A visitor's camera rises higher than the drone did on its low rounds, so visitors look into what lies behind every hump. No photo shows that ground, so there is no splat, and the painted land has a smooth brown smear there, in the middle of sharp ground. At one site where 48 of 51 photos were taken from under 6 m this was plain to see from 6 m up, 60 to 90 m off. The tool draws the scene from 240 places where visitors can be and finds the level ground without splats that at least two of them see large enough. It lays plain discs there on the painted land, raised to meet the ground at the rim, and the stamping then dresses them. Water, slopes over 45 degrees and whatever a photo saw from high enough (with pixels shorter than 30 cm on the ground) stay as they are. All of it is invented, so say how many square metres it was: the log prints it. **Hollows only:** ground beyond the last splats isn't one. There the painted land begins, a photo's own picture. Before the tool knew that, it had covered 5,000 m² of one scene's slopes with bare ground, a smooth brown band across painted bushes (`--outside` still does it, on purpose).

**What stands against the sea and the sky (`near/far/skyline.py`, step `better`, and once more in `check`).** A ridge or a headland that shows only as a thin strip over a nearer crest gets lost on the way. `shore_points.py` compares each photo with the ten that look the same way, and most of those stood too low to see over that crest. The few points left become a pale slab or nothing at all, and the page has sea where there is land. A scene had passed every other check like that, with a headland missing 590 m off. So this tool holds the scene against each photo taken from where visitors stand, at full size, and names six faults:

- `TOO MUCH`: splats where photos show open sea or sky, such as a grey wedge on top of a rock.
- `SHEET`: the painted land standing out beside a rock into the open, as a smooth pillar.
- `BLURRED`: far splats with less than half of the photo's detail.
- `UNTAUGHT`: far splats that stand in the outermost 16 pixels of every photo, or outside all of them, and are more than half as large again as those round them. No photo taught them anything, so they show as soft balls on a crest.
- `MISSING`: land in the photo, and sea or sky in the scene.
- `SLITS`: thin lines of sea or sky between two pieces of rock. They open only from places where no photo was taken, so they are looked for from places visitors reach.

With `--fill` it puts them right. What is too much goes, and the painted sheet comes down until no two photos contradict it (`--sheet`). Splats that no photo taught are made as small as their neighbours (taken out, a rock ended in a straight cut). What is blurred and touches the open goes, and is made anew like what is missing: splats from the one photo that shows the place best (`one_splats.py`). How far off the place is, is measured for its own pixels alone. The depth maps compare whole squares of a photo, and to a strip over an edge they give the edge's distance. A new splat that two other photos look past goes again. A new piece takes the tone of the splats beside it. Where there are none, it takes the tone of the painted land right below it. What has the colour of the scene's own painted sea along the same line of sight is water, even where the photo's mask calls it land.

The picture is real and so are the measured distances. Made up are the slope that goes on down behind a nearer edge (`--foot`) and the few pixels that close a slit (`--slits`). On finished files, give the painted land a new version first, because `--sheet` changes it in place.

**Things that hang in the air (`near/far/hanging.py`, step `better`).** From nine places where a visitor can stand, and all round, the tool looks for pieces of splats with nothing under them but what lies much farther off. Then it asks the photos about each:

- `SCRAP`: the photos look through it at what lies behind, and the scene is nearer to them without it. A leftover; it is taken out.
- `THIN`: the photos look through it, but they show it: a rail, a twig. It stays.
- `REAL`: the photos measured it, so what holds it up is missing. **Look at these.** The cause is a wrong mask, not a wrong splat. At one place a palm's crown hung over the bay, because the grey metal shed under it had been taken for the sea. At the same place three white puffs were all that was left of a white house before a pale sky, which two photos called land and two others sky. Correct that one photo's mask, then put in what a single photo shows ([chapter 8](08-repairs.md), `one_splats.py`).

**Sheets between rails, posts and twigs (`near/far/veil.py`, step `better`).** Comparing photos gives the gaps of anything thin the distance of the thing itself: the road seen through a gate is measured at the gate, and the training hangs a cloth there in the road's colours. No photo is any worse for it. A visitor stands lower, and there is a road-coloured curtain between the posts. The tool cuts the space into boxes of ten centimetres. A box goes when three photos and more look through it, half as many again as measured something there, **and** the photos are met no worse without it, drawn from the photos' own places with it and without. A rail is looked through as well, but without it the photos are missed by a lot, so it stays. At one place this took out 191 sheets, and where they had been the scene came ten grey levels nearer to the photos.

What it can't find is a gap narrower than about half a metre. At one gate 47 photos had "measured" the gap and 3 looked through it. Wider rules took rails along. Such cloths are taken out by hand, by an outline and by their colour ([chapter 8](08-repairs.md)).

**A look back at the published version (`near_better.py`, step `better`, only a picture).** The version this driver compares with is mostly the near ground made a day earlier. Whatever the published scene had cleaner goes unnoticed that way: at one place a tin roof, a gate and a tarpaulin, 13 to 14 grey levels nearer to the photos than the new ones. `near_ground.py` takes things back by itself only from 15 on. So the last look is always at what visitors have today.

**A flat wall, laid out of the photos (`near/far/facade.py`, by hand).** A house's wall of plain boards seen at a flat angle can hardly be measured. It came out as a torn sheet with holes, slabs before it and no gable. But a wall is flat, so its place is enough: seen from straight above, the splats of a slice from .3 to 2 m over the ground draw it as a line. The tool takes every photo that has the wall in sight, leaves out what stands before it in that photo (a gate, a boat, people), and lays one layer of splats, two centimetres apart, in the photos' own colours. Boards and windows are sharp, in 15 seconds. It also does the straight side of a tarpaulin and, lying down, the bare ground at a wall's foot. `--like` makes it as bright as the file is on that wall, because the near ground is lifted to the published scene's level (in shade 1.25 to 1.4 times the photos). `--fill` copies what fewer than so many photos show from the same height beside it: that part is made up, say so.

A whole house goes in this order, because each step clears a little round itself: roof (`--sheet`, one plane for each slope), the road round it, a parked car or gate from the published version (`take.py`), walls and floors, what hangs before them, the yard. The other way round the walls had no tops and the car stood in a hole.

- Heights in an outline count from the wall's foot, not from zero. Mixed up, a wall ended 45 cm too low.
- The walls end where their planes meet the roof's. `--behind "<roof>"` keeps photos that look over the roof from painting it onto the wall.
- For the strip of ground at a wall's foot, take the plane through the lowest tenth of the measured heights, or it stands above the yard.
- `topview.py` draws the splats from straight above, with a line every two metres, or only a slice of heights: outlines are read off it. `cropcmp.py` puts the same cut-out from each photo and each file side by side.
- Discs half as wide as .62 of their spacing let 7 % of the light behind the wall through on the page, as a woven pattern. At .8 the wall is closed.

**The painted land takes the splats' tone (`land_tone.py`, step `better`, before the dressing).** The painted land got its colours from other photos than the splats that lie on it. At one place it was 8 % brighter than they and a little greener, evenly all round: seen from above, the plain ended in a tint, and hollows without splats lay there as pale patches. The tool compares level ground only, without its boulders and bushes: the splats seen from straight above against the picture under them, averaged over three metres. The difference goes onto both pictures of the land, and fades out over 90 m past the splats' edge, where the picture keeps the photos' own tone.

**The far ground as a satellite saw it (`land_satellite.py`, step `better`, between the tone and the dressing).** Photos taken a few metres up see a bush 500 m away as a streak a hundred metres long on the ground. From eye height nobody can tell. From 10 m up on those streaks stood on the horizon like a grey cliff. The picture for looking down is therefore replaced out there by the real ground: a free satellite picture with 2 m pixels (CBERS-4A, from December 2024), cut out round the scene by `satellite_cut.py`.

- Only the satellite's *detail* is used, what is brighter or darker than the 45 m round it, over the photos' own broad colours. So the land doesn't change its tone where the satellite begins.
- The tool lines the two up by itself, by what both show near the middle, and prints how alike they are. Under .2 it takes the shift of the coarser satellite picture instead. Then look whether a track in the photos runs on without a kink.
- It begins where the streaks begin, and the tool measures that in every direction: ground that varies across the line of sight and not along it. That was 170 to 220 m at one scene and 360 to 480 m at the others. The first version began at 100 m all round and wiped out trails and single bushes that the photos show better than 2 m pixels can.
- It leaves out slopes that face the photos, things that stand up, the sea with 20 m of shore, and places named with `--keep` (houses would lose their walls).
- The app has to know: the version's `.json` gets `"aboveFar"`, the distance in metres where the satellite begins at the nearest. `near_app.py --pictures` copies it into the site list. Beyond that distance the app uses this picture at flatter angles than usual, and it shows the satellite's credit, which its licence (CC BY 4.0) requires.
- **It lays nothing where nobody gets high enough**, and says so. The app goes over from the picture for low eyes to the one for looking down between twenty and ten times the eye's height over the ground. From the highest place a visitor reaches with the horizon in view, half of it shows at 120 to 140 m in a small scene and at 300 m in a large one, while the streaks begin 170 to 400 m out: no visitor sees much of them, and the satellite's 2 m pixels only took good ground away (one far plain lost its single bushes and became an even olive strip). `--always` lays it all the same, `--undo` takes it off a version again; `land_dress.py` has to follow.

Judge it from where visitors get: the camera always looks at a point near the middle, so the horizon is only in the picture up to a height of 8 m in the small scenes and 18 m in the largest one. Tracks, roads, quarries and houses out there are real. The fine grain on top of them, from the dressing, is not.

**A far coast in layers (`tools/far_coast/`, by hand).** Past the splats there is only the painted land, and its mesh has a point every third of a degree. A headland two kilometres off came out as a smooth dune, its crest smeared, and the hills behind it as one pale band. In the scene where the owner pointed it out, every check had passed.

![Three views, before on the left and after on the right: smooth dunes across the bay become rocky headlands](images/far-coast.jpg)

Three views of Pirca del Rubio Mugre, before on the left, after on the right. What makes such hills look real is their outline, and that one stands in front of the other. So the coast is cut out of the photos in layers: each headland, island and ridge is a thin sheet with a picture on it, its own outline, and its true distance from elevation data. The app draws them from the back to the front, over the sky and before the splats ([farCoast.ts](../../src/effects/farCoast.ts)). The painted land behind them is lowered out of sight.

- **The outline is found to the pixel,** and everything inside it is solid. Half-clear stretches let the old dunes show.
- **The colours go on past the outline,** or the smaller copies a graphics chip makes get a dark seam.
- **A strip goes on behind each crest** to where the next layer starts. Otherwise a gap opens when a visitor goes up.
- **Old splats of that coast stand blurred in front of it.** They are taken out.
- **The pictures come from whatever looks there.** Here these are the photos, frames of a video averaged (as crisp as a photo), and for one side a cloudy 360° photo, put into sunlight.

Real: the coast across the bay with its outlines, the relief of the hills behind the site, and where those are rocky. **Invented:** what the hills behind look like from near. No photo shows them, so they are covered with the near slope's own ground and 131 of its rocks; the scene's credits say so.

The scripts carry this one scene's photos and bearings. For another scene copy the folder and change them; [its notes](tools/far_coast.md) go step by step. They run in 4 minutes, and the scene loads 0.7 MB more (phones 0.4).

**A far rock whose foot only one photo shows.** From a hilltop pirca, a rock 83 m away had its crest as splats and its lower half as smooth paint. Twenty photos had it in the frame, but in all but one the pirca's own wall stands before the foot, so nothing could be compared. `painted_hills.py` names the photo. Then, on copies of the finished files:

```sh
# 1. the depth model on the piece of the photo with the rock and a wide rim of measured ground round it
#    (left, top, right, bottom as shares of the photo): env2/<scene>/mono/DJI_0459_rock.npz
FIRST=1 bash tools/mono_piece.sh <scene> 0459 0,0,.32,.34 rock
# 2. in metres: tied to everything measured in the same piece. Under 1 % off (median) is good. LOOK at the relief
tools/uvp.sh tools/one_depth.py <scene> --photo 0459 --mono env2/<scene>/mono/DJI_0459_rock.npz \
  --over shore/<scene>/_s.splat --high stereo_full --out one_full --pic depth.jpg
# 3. the painted land comes down under it, or it hides the rock's foot
tools/uvp.sh tools/land_drop.py <scene> <version> "--in=e,n;e,n;…" "--to=-50,-60,-8.5" --high 0459:one_full --pic drop.jpg
# 4. splats from the photo's own pixels, for the computer's and the phone's file. --clear: ground that had been laid
#    too high in front of the rock goes first
tools/uvp.sh tools/one_splats.py <scene> --photo 0459 "--in=e,n;e,n;…" --clear .015 --step .7 \
  --over <file>.splat --out <new>.splat --also <light>.splat <new light>.splat --pic new.jpg
```

- **The outline ends at the crest.** Behind it the model's depth smears from the rock onto the ground beyond, and splats made there stand in the air. Draw the heights over the painted ground first: what suddenly lies metres above it is smear.
- Where the painted land is wrong beside the rock too (a hollow between two rocks), that gets its own outline with `--soft 5`, or it ends in a striped step.
- Laid ground that stands exactly where a bush should be isn't "in front" of it. It goes by place (`near/far/out_of.py`).
- Two photos of the same rock agreed to a centimetre (median). That is the best check there is: make the second one too when there is one.
- The same in the unthinned files (`shore/<scene>/_s*.splat`), or the next thinning loses it.

The picture is real and so are the outlines; the distances are partly the depth model's, and the side no photo shows stays empty.

**A false floor under a plain (`shore_lib.py`, `shore_points.py`, `shore_pick.py`).** The far depths compare each photo with others that suit the distance. What lies at a photo's own feet they put somewhere behind. A row of photos from 1 m up, looking out over sand, had measured 60,000 points 5 to 20 m under the ground, with two photos agreeing each time, and the painted land was cut down to them: bands of holes in the preview. No photo contradicts such points, because in all the others the true ground stands before them. Three things keep them out now:
1. **The photo's own near depths** (chapter 5) know what is close by. Within 40 m of the camera, where the two contradict each other by more than a tenth, neither counts. That took 85 % of them.
2. **The line of sight.** A point that only one or two photos measured goes if each of those photos would have had to look through the ground for a quarter of the way to it: ground that three photos and more measured, or the near ground. That took nearly all the rest. A real cove behind an edge, which only photos from high up look into, passes.
3. **Votes are counted in photos, not in points.** A false floor is scattered over ten metres of depth and has more points than the one surface that ten photos agree on.

How to notice it in another scene: `shore_carve.py` logs how far the painted land was lowered. Centimetres up to two or three metres are normal, "19 m" on a plain is not.

**Visitors' views in the training.** A photo teaches only what shows from its own side, and the drone was seldom where the visitor stands. So every fifth step is one of the 48 visitors' views, and it teaches only that nothing behind a measured surface may shine through it. See-through went from 4.6 to 1.8 %.

**The painted land under and between rocks (`shore_carve.py`).** It may not stand before the new splats. Three limits, each only downwards: the photos' lines of sight; the lowest measured rock within a metre, less a hand's breadth; and beyond the rocks, only what comes down to the sea. On a hillside it goes down evenly with its own shape: lowered to the lowest point near by, it got walls between the patches of splats. Where the splats end on gentle ground it comes up to them. A beach that was measured goes on down to the water at its own slope.

**The sea (`shore_water.py`).** Painted from as few photos as possible, because no two show the same wave: an average of a hundred is fog, and patches from dozens leave seams. Its colour is a second trap: where a far sea has no photo of its own, it is the mean of many, and with two flights at different hours that came out cyan. Hold it against the photos and the live scene; `sea_hue.py <new> <the version whose colour is right>` moves the far sea's broad tones over and leaves the waves. The few are blended by scales, broad tones over many metres, single waves over a few. Water nobody saw behind rocks gets whole pieces of sea from beside it at true size, never a piece with rock in it. From 110 m out its tones go over to the older sea's, all of them by 360 m; blended over the last 50 m alone there was a line across the horizon.

**Small rocks in the surf (`shore_lone.py`).** The swell runs over them, the water at them stands lower than the scene's mean sea level, and so no step measured them. But a rock has the same depth in every photo and water has not. Where three photos agree on something darker than the water round it, it's a rock. It is carved from its outlines: a block of small cubes, of which those stay that lie inside the outline in at least half of the photos. The side nobody saw is the seen side mirrored (invented). Rocks that only one photo shows are made as deep as they are wide.

**A crest above every photo's edge (`shore_crest.py`)** gets the trained rock from right below it, turned about that edge (invented).

## Settings (`shore` in `scenes.json`)

| Key | Default | When |
|---|---|---|
| `level` | none | Options for `land_hollows.py`: `--also=e,n,r`, `--not=e,n,r`; `null` skips the step |
| `stand` | none | Options for `shore_stand.py`: `--to 75` (metres), `--dark .12` (how many stops under the pale ground round it a thing has to be to stand); `null` skips it |
| `slope`, `least` | .0018, .08 m | The points' spacing: so much a metre of distance, never under `least`. .0016 where the shore matters most |
| `within`, `made` | 24 m, the near ground's radius less 1 | Where this step begins. A gap between the two is a ring of old needles |
| `nobody` | none | Numbers in `people.jpg` that are no one |
| `wrong` | none | Boxes whose measured points are slips |
| `budget`, `steps`, `thin`, `light_budget`, `light_steps` | 650,000, 4,000, 1.7, 230,000, 3,000 | More splats for many rocks: 1,250,000 with `thin` 2.0 and `light_budget` 330,000 |
| `most` | 420 | The most views a training holds in memory, 20 MB each; the most useful ones are taken. Only matters above some 200 photos |
| `without` | none | Photos to leave out, by their four digits |
| `total`, `light_total` | 1,990,000, 1,000,000 | Splats in the finished files |
| `learn` | on | Options for `near_student.py`, which lets both files learn from the whole one (chapter 7). `null`: they don't, and the computer's file may grow up to `total_most` (3,400,000) if `total` measures as too few |
| `giveback` | on | Options for `near/far/giveback.py`: spots that came out of the learning worse than they went in get their old splats. `null`: they don't |
| `pits`, `keep` | | Places the thinning has to scan, or leave whole |
| `smudges`, `above`, `beside`, `plain` | | Repairs of the painted land (chapter 8) |
| `then` | | A script with what this scene alone needs, run between `better` and `thin` |

## Before it is thinned

Look at the whole joined file from the middle outwards, live above new. The painted land hides gaps in the preview; magenta behind the splats shows them. Judge from places a visitor can reach (`near/far/reach.py` picks them): hours once went into flaws that only impossible viewpoints show. Then all round at eye height with the horizon in the picture (`ROUND=1 near/far/both.sh …`), and from 25 to 40 m up towards every hill.

If the live scene has had a repair of its own that the owner approved (a cliff made from one photo, say), it must be written down in `env2/<scene>/headland.npz` so that this step leaves it alone. Look in [12-scenes.md](12-scenes.md) before starting.

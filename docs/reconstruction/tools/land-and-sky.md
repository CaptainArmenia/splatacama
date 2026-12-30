# The land out to the horizon, and the sky

Chapter 4. `surround_all.sh` runs them in order. Each tool in its own words, taken from the tool itself by `tools/tool_docs.py`. Paths are relative to the pipeline folder.

## tools/surround_all.sh

```text
Surroundings from the photos, all steps for one scene, or from a step on.

usage: tools/surround_all.sh <scene id> <site id> <name> [from] [export options]
  e.g. tools/surround_all.sh pirca2-06-c3 pirca2-06 pirca2-06_land_v1 surface
from: stereo | points | heights | surface | layout | paint | finish | above | grain | horizon | export | air | pack | check  (default: stereo)
After it: the near ground (tools/near_ground.py). SCENE_PLAYBOOK.md has the whole way from photos to the live app, and what each step is there for.

Writes env2/<scene id> (the measurements, about 35 MB a photo), env2/app (what the app loads) and the site's
`surroundings` entry in the app's landmarks.json (APP, default ~/repos/splatacama-surroundings).
The last steps look at the page itself (PAGE, default http://localhost:3060, the app run with NEXT_PUBLIC_LOCAL_ASSETS=1):
which splats stay is decided by comparing it with the photos.
NEAR="--min-range 14" measures depths from nearer on, where the trained model ends sooner than 20 m from the centre;
COAST="--level -11" passes options on to surround_coast.py; SKY="--zenith 150,160,175" to surround_sky.py.
TO=grain stops after that step (default: check). SLIM=1 packs the measurements after `horizon` (or `above`, if that is the last) and drops the photos'
depths
(surround_slim.py): 0.3 GB a scene instead of 1.5 GB or more, but a run from a step before `grain` then has to start at stereo.
From scenes.json: "sky_from" (folders of other sites photographed the same day, whose sky fills what these photos don't show). The land is bare ground
as far out as visitors get, and 2 m more (22 m at least), unless the export options say --bare.
Heavy steps run through tools/capped.sh, one at a time, and wait until enough memory is free. OUT= writes the app's files somewhere else than
env2/app; D= works in another folder than env2/<scene id> (tests). Two things are marked by eye once per scene, both optional: tracks.json (paths and
houses on the satellite picture, see
surround_sat.py) before `heights`..`finish`, and grain.json (surround_grain.py --find) before `grain`.
```

## tools/surround_prep.py

```text
Surroundings from the photos, step 1: a scene's photo cameras and a first depth for every photo.

Exports the cameras of a scene's photos in metres east, north, up from the scene's centre, and what the trained model
(without its sky) shows from each: a depth, and how much of the pixel it covers (little: sky). surround_stereo.py
measures the real depths from there.

Pictures are used as pinhole ones with square pixels: at `scale` 1 a photo is 1936 wide (1936 x 1440 with a focal length
of some 1450 for the Mini 2's 4000 x 3000, 1936 x 1088 with some 1360 for the Mavic 3's 5280 x 2970). The lens's own
numbers are kept in `orig`: fx fy cx cy k1 k2 p1 p2 on the photo's own pixels.

The lens comes from <source>/sparse_enu, or, for the scenes trained again in sites_msplat/, from the folder named by
`lens` in scenes.json (the model their dataset was undistorted from: the same poses).

usage: uvp tools/surround_prep.py <scene id> <out dir>
```

## tools/surround_tilt.py

```text
Surroundings from the photos, step 2b: the scene turned level.

A scene's vertical comes from the drone's GPS. With many photos over a wide place it is a tenth of a degree off; with fifty photos
round one hut, two degrees: the sea's horizon would slope. scenes.json's "level" ([east, north]: degrees the scene leans up
toward each, measured by surround_skyline.py from the sea's horizon and the hills) turns the photos' places here, and the model
wherever the surroundings' steps load it (visitor.load(..., level=True)). Without that entry nothing changes, and
surround_level.py measures the lean for the elevation data and the sea to follow.

usage: uvp tools/surround_tilt.py <scene id> <dir>      -> <dir>/cameras.npz: R, C, points (as they were: R0, C0, points0), level
```

## tools/surround_level.py

```text
Surroundings from the photos, step 3a: how far the scene's vertical leans, from the sea's horizon in the photos.

A scene's vertical comes from the drone's GPS, and is a tenth to more than half a degree off. Half a degree is a metre in
a hundred: the elevation data and the sea laid level beside such a scene come to lie metres too high on one side and too
low on the other, and the horizon stands apart from the photographed one. Where the photos show the sea's horizon, it is
compared with where a level sea has it; surround_dem.py, run again, then lays the elevation data and the sea leaning as
much as the scene does. Sites without a sea horizon need no file. A scene that surround_tilt.py turned level is only
checked: what it says there should be next to nothing.

usage: tools/dap/.venv/bin/python tools/surround_level.py <dir>      (after surround_dem.py)
  -> <dir>/level.npz: lean (degrees up toward the east, toward the north)
```

## tools/surround_skyline.py

```text
Surroundings from the photos: the sky's edge, for the steps that come before surround_open.py.

- sky(im, up): where a photo (BGR, 8 bit) shows sky: joined to the top of the frame by pixels coloured like sky (blue, or
  bright and grey); up: each pixel's direction, how far up it looks (its sine).
- hills(c, dem): how far a scene leans, from the hills: the photos' skyline against the elevation data's. Whatever stands near
  (walls, bushes, rocks) can only raise the photos' skyline; so the right lean is the one that brings the most of it onto the
  elevation data's while hardly any of it falls below.
```

## tools/scene_level.py

```text
How far a scene's frame leans, and what turns it level: scenes.json's "level". Apart from visitor.py, which needs numba, for
the steps that run without it.
```

## tools/surround_stereo.py

```text
Surroundings from the photos, step 2: the depth of every photo, by matching it against its neighbours.

PatchMatch stereo with slanted planes (as COLMAP's and ACMH), on the Mac's GPU: every pixel holds a plane, tries its
neighbours' planes and small changes to its own, and keeps the one that makes the photo agree best with the three
neighbours that agree best (normalised correlation of an 11 pixel patch, weighted by likeness to its middle pixel);
or, dearer, the two or the one: of a small site's photos few look far. It starts from the trained model's depth
(surround_prep.py) and from the elevation data's ground (surround_dem.py --first): a model trained on few photos has the
far ground painted on splats much too near. A last round (--geo) also asks that the neighbours' own depths agree.

usage: tools/dap/.venv/bin/python tools/surround_stereo.py <dir of surround_prep.py> [--out stereo] [--photos 3,17]
       ... --geo --init stereo --out stereo_geo [--scale 1]

Writes <dir>/<out>/<photo>.npz: depth (float32, 0 where the photo shows sky), normal
(int8, the camera's axes), cost (uint8, 100 = no correlation).
```

## tools/surround_second.py

```text
surround_second.py <scene> <out folder> --splats <file.splat> --land <version>
What every photo has in sight of the FINISHED scene (its splats and its painted land), as a depth per photo. shore_stand.py and land_sharp.py need it:
they put a single photo's pixels onto ground whose height is known, and must not take the hill in front for that ground. It was written as the start
of a second measuring of all far depths (near/far/far_depths.sh with SECOND="<splats> <land>"). THAT GAINED NOTHING: at Ña María the share of ground
with a right depth stayed the same to within two hundredths in every direction, after 35 minutes; what had helped was the better choice of partners
(surround_stereo.py --free .5). Why it was tried: The first time those came from the first trained model (surround_prep.py), which has the ground
beyond the site at almost any depth, or none. Behind Ña María's hill the photos were then compared with ones that show something else, or searched at
the wrong distance, and a plain that four photos and more show was measured by none (29 Dec 2026). Writes <out folder>/model_depth.npz, with links to
the scene's cameras.npz and dem_patch.npz beside it. near/far/far_depths.sh with SECOND="<splats> <land>" does this and the three passes after it.
```

## tools/surround_points.py

```text
Surroundings from the photos, step 3: the points the photos agree on.

A pixel's depth (surround_stereo.py) counts when other photos' depths lead to the same place: into the other photo and
back it must land within `--px` pixels, in at least `--views` photos. Writes <dir>/points.npz: xyz (float32, metres
east, north, up from the centre), rgb, views (how many agree), photo, dist (to the photo), size, a pixel's width
there, and angle, how far apart (degrees) the photos that agree see it from: under one its distance is a guess.

usage: tools/dap/.venv/bin/python tools/surround_points.py <dir> [--stereo stereo_full] [--step 2]
```

## tools/surround_dem.py

```text
Surroundings from the photos: the elevation data (Copernicus GLO-30) laid under a scene's own points.

The data's cells sit half a cell, some 20 m, off the photos' frame, and the drone's GPS a few metres more; this finds the
shift and the height that fit the points the photos agree on (surround_points.py) and the trained model's own ground, and
resamples it in the scene's frame, the Earth's curve taken off. Where the points are few the shift stays near half a cell
(two scenes with points all round came out within 1.5 m of it).

--first: before there are points, from the model's own ground alone: good to a metre, for surround_stereo.py to start from.

A scene that isn't turned level (surround_tilt.py) is run twice where the photos show the sea's horizon: surround_level.py,
in between, measures how far its vertical leans, and the second run fits the elevation data leaning as much. The patches
themselves stay level: `lean` (metres up per metre east, per metre north) is to be added, to them and to the sea, by
whoever works in the scene's frame.

usage: uvp (with rasterio) tools/surround_dem.py <scene id> <dir> [--first]
  -> <dir>/dem_patch.npz: z (10 m grid, +-5 km), far_z (60 m, +-60 km), sea, lean
```

## tools/surround_shore.py

```text
Surroundings from the photos: the shoreline from the satellite picture.

The elevation data's coast is off by 20-30 m and has none of its rocks. The satellite (Sentinel-2 brought to 2.5 m,
region/src/s2_sr_*.tif: red, green, blue, near infrared) tells water, which is dark in the near infrared, from land;
surf, white in all four, is water too; dark rock is land.

usage: uvp (with rasterio, opencv-python-headless) tools/surround_shore.py <scene id> <dir> [--picture ...]
Writes <dir>/shore.npz: water (0-1), foam (0-1), rock (0-1, bare dark rock by the water), n x n, north up, `half` metres each way
```

## tools/surround_coast.py

```text
Surroundings from the photos, step 3b, for a site within some 150 m of the sea: the water's edge and the sea's level from
the photos' own points.

The satellite's shoreline (surround_shore.py) is right to 5-10 m and the elevation data's sea level to 2 m: enough from 150 m
on, far too little at 50 m. Nearer than that the points the photos agree on (surround_points.py) say what is land: all that
lies clearly over the level of the surf. Where there are none (the photos can't agree on moving water, nor see behind a
rock) it is water if the satellite says so, or the shoreline drawn earlier from the photos' colours (splat_actual.py).

usage: tools/dap/.venv/bin/python tools/surround_coast.py <scene id> <dir> [--level metres] [--check checks/env2]
Changes <dir>/dem_patch.npz (sea; the elevation data's own stays as sea_dem) and <dir>/shore.npz: near (water, 0-1, north
up, `near_step` metres a cell, `near_half` metres each way), and `water` within that.
```

## tools/surround_open.py

```text
Surroundings from the photos: where each photo shows open sky or open sea, so that nothing can stand in front of it.

Sky: what is joined to the top of the frame by pixels coloured like sky (blue, or bright and grey) above a skyline.
Sea: bluer than land, where the line of sight comes down on the sea by the elevation data, with its foam.

usage: tools/dap/.venv/bin/python tools/surround_open.py <dir> [folder for the check picture]      -> <dir>/open.npz: open (photos x half the
picture's height and width: 0 land, 1 sky, 2 sea)
```

## tools/sky_land.py

```text
sky_land.py <scene> [--dry] [--pic out.jpg]   land that surround_open.py called sky -> put right in env2/<scene>/open.npz (the first one is kept as
open_before.npz) Its rule is "blue, or bright and grey, and joined to the top of the frame". A pale sandy hill on the skyline is bright and grey: at
Pozo de Agua Dulce nine of the twelve photos that show the hill behind the road had "sky" from its crest down to the road, all but the bushes. So
nobody measured the sand, no photo taught it and the painted ground was smeared there; the splats of the bushes were left as torn shards against the
sky, with the green plain showing through: from a distance the hills looked broken (28 Dec 2026). The depths know better: sky gives each photo another
one, a hill the same to all. What two other photos measured at the same place, over the sea, is land; the rim between it and the sky goes by colour
(nearer to the land beside it or to the sky beside it?); what is warmer than grey is land, too; and sky is only what is still joined to the top of the
frame. Needs stereo_full; run it before shore_mask.py (shore_rocks.py does).
```

## tools/sea_land.py

```text
sea_land.py <scene> [--open] [--masks] [--dry] [--pic out.jpg]   land that passes for the sea, told by where the lines of sight go
--open: "sea" in env2/<scene>/open.npz (surround_open.py: whatever is bluer than land and looks down on the sea by the elevation data). --masks:
"water" in env2/<scene>/shore_mask (shore_mask.py, shore_wet.py: what looks like water). Both go by looks, and grey-blue cabins, metal roofs, a
village's houses and rock in the shade look like water. That did two kinds of harm at Pirca del chango Amaro (28 Dec 2026): a line of sight "to the
sea" passes through all the land in front of it, and surround_surface.py keeps ground that no photo sees below every line of sight, so behind each
such house or rock the painted ground lay at the sea's level (19% of all land within 450 m more than 3 m too low; tools/trench.py measures it); and
shore_water.py then painted sea there, from pictures of roofs. A line of sight can reach the sea only where nothing stands in its way. So "water" is
land where
 A  the photo's own depth, which two others share, stands more than 1 m (and 1% of the distance) over the sea, 0.8 m from 30 m away;
 B  the line of sight would meet the sea's level on land: more metres from any water than that shoreline (--near, --inland), a metre of tide and a
    small error of the angle can explain (a beach 20 m away: 8 m; 300 m away: 35 m; past 60 m of doubt not at all). A whole gravel beach with its
    boats was "sea" in the same scene;
 C  measured land shows above it in the same column of the photo that is nearer than the sea would have to be (nobody looks at the sea through a
    village). Only land over 40 m away, and over a fifth of the way: a bush's crown may well hang over a glimpse of the sea. By A and C only thick
    pieces that touch measured land which looks like land: waves agree here and there on a wrong depth, and at Pirca del Rubio Mugre each such patch
    drew a stripe of "land" down through the sea.
--masks goes by B and C alone: a depth reaches some pixels over its outline, and the masks' outlines follow the photo (with A every rock got a rim of
sea; and shore_known.py does that part with care). Rims go by colour. True water beyond a village, up to the horizon, stays. Run it after sky_land.py
and before surround_heights.py (--open); after shore_wet.py (--masks), each time that ran. LOOK at the picture: green was called sea.
```

## tools/sea_strips.py

```text
sea_strips.py <scene> [--dry] [--pic out.jpg]   the sea in photos that show little of it: strips right under the sky, between the rocks of a crest ->
env2/<scene>/strips.npz (photos x half the depth maps' size), which shore_lib.py's mask() takes for photos without a mask of their own Only photos
with more than 0.3% of sea get their own mask (shore_mask.py), all others showed no sea at all; and surround_open.py calls nothing sea that has less
than 150 pixels. shore_points.py then measured such a strip where the crest in front of it is, in the sea's colour: at the first Ña María pirca two
pale blue patches stood on the crest 120 m to the west (29 Dec 2026). By "blue enough" alone it can't be told: in the blue light of Las Pircas and
Cactus dark rock along the whole crest and houses are as blue. So a pixel, of surround_open.py's sea or of a thin blue strip that the line of sight
puts on the sea by the elevation data, is sea where it looks more like the sky (or the sea) right above it than like the land right under it, and is
joined to that sky. LOOK at the picture: blue is sea now, red the sky, green what surround_open.py calls sea and stays land here.
```

## tools/trench.py

```text
trench.py [<folder in env2> ...]   painted ground that no photo sees and that lies too low: how much of a scene's land, 20 to 450 m out, ends more
than 1.5 m and more than 3 m under the ground drawn from what is seen around it (all scenes without a name; 10 s)
surround_surface.py keeps such ground below every line of sight that passes over it. One wrong line of sight, "to the sky" or "to the sea" through a
pale hill, a grey-blue house or a shaded rock, pushes all the land in front of it down: trenches between the strips the photos measured, and sea
painted in them. Over 3% at more than 3 m: LOOK at the masks (sky_land.py, sea_land.py --open, both with --dry --pic), then near/far/ground_again.sh.
On 28 Dec 2026: Pozo de Agua Dulce 30% before its hills were put right and 0.1% after; Las Pircas 38%, Pirca del chango Amaro 19%, all the others 0 to
6%.
```

## tools/surround_heights.py

```text
Surroundings from the photos, step 4: one height surface around the scene, from its photos and the elevation data.

A polar grid about the scene's centre: 2048 bearings (column c looks to c * 360 / 2048 degrees from north, clockwise)
by rings whose spacing grows with distance (0.35%). At every place the photos vote, height by height: a point in front
of what a photo shows there is free, one just behind is solid; the surface goes where the votes above are free and
those below solid. Places no photo sees, or where few agree, get the ground around them: the elevation data (Copernicus, 30 m),
first shifted to fit the photos' own points and then bent to meet them.

usage: tools/dap/.venv/bin/python tools/surround_heights.py <scene id> <dir>    (after surround_dem.py and surround_open.py)

Writes <dir>/votes.npz: r (rings, metres), z (rings x bearings, metres over the centre), seen (photos that show the surface
there), roof (the lowest height with only open space above: what isn't seen must stay under it), ground, sea (its level at the centre).
```

## tools/surround_tone.py

```text
Surroundings from the photos: each photo's exposure against the trained model's own look, so that a surface coloured
from the photos has the splats' tone. Draws the model from every photo's camera (quarter size) and takes, per colour,
the middle ratio between the two in linear light over what both show.

usage: uvp tools/surround_tone.py <scene id> <dir>      -> <dir>/tone.npz: gain (photos x 3), left (the ratios' spread, stops)
```

## tools/surround_model.py

```text
Surroundings from the photos, step 4b: the trained model's own surface near the site, seen from straight above.

Up to some 45 m from the centre the model knows the ground better than pairs of photos do: narrow gullies between rocks
above all, which the photos' heights bridge like a roof. surround_surface.py lets the land lie nowhere over it.
Small splats come first; where they leave a hole (the dark floor of a gully), the larger, softer ones in it count.

usage: uvp tools/surround_model.py <scene id> <dir> [--half 60] [--pixels 1200]
  -> <dir>/model_top.npz: top (metres over the centre), clear (how much shows through, 0-255), north up, `half` metres each way
```

## tools/surround_surface.py

```text
Surroundings from the photos, step 5: the voted heights (surround_heights.py) made into one clean surface, from
18 m out to the mountains.

- Cells few photos agree on, small islands of them, and noise over the sea go.
- What stands on the ground (rocks, bushes, houses) is told from the ground by an opening a few metres wide; the ground
  under and behind it is drawn from the seen ground around, falling back on the elevation data.
- Where nobody saw: that ground, and next to the back of something seen, its height dropping away within a metre or two.
  In front of something that looks over an edge (a pinnacle over the crest before it) the hidden ground climbs to where the
  thing is first seen: else it stood on nothing, a tower out of the elevation data's lower ground (Majada Tia Elsa).
- The photos' heights hand over to the elevation data between 350 and 800 m. The sea is flat, its shore the
  satellite's (surround_shore.py): the elevation data's coast lies 20-30 m off.
- Within 48 m it lies nowhere over the trained model's own surface (surround_model.py, if it was run).
- All this in level heights; at the end everything leans as much as the scene's vertical does (surround_level.py).

usage: tools/dap/.venv/bin/python tools/surround_surface.py <dir>   -> <dir>/surface.npz: r, z, ground, seen (0-1), sea_mask, sea (its level at the
centre), lean
```

## tools/surround_stacks.py

```text
Surroundings from the photos, step 5b: rocks standing in the sea, from their outlines.

Black wet rock seen at a low angle gives the depth step next to nothing to match, so a rock as big as a house is missing
from the surface, or only a sliver of it is there. But the photos show its outline against the water. Where no photo sees
water, something stands; and no higher than the lowest line of sight that passes over it. From where the photos were taken
(the site) such a rock has the right outline to the pixel; how deep it is no photo tells: half as deep as it's wide.
Its front leans back over two rows of the page's mesh and more (some 8 m apart at 250 m), which from the site looks the same.
(Upright, it rose between one row and the next, a column sooner or later than its neighbour, and the surf before it was drawn
up the rock in pale teeth: the cove's rocks until 23 Dec 2026.)

Only between 60 and 700 m, in the sea of the surface, and where at least three photos agree and see its foot in the water. What the land in
front hides isn't asked about, and dark water with known land behind it proves nothing. Foam lies flat: its outline allows it no
height. So only what comes out 1.8 m high or more is a rock.

Rock is told from water by its colour, in the photos themselves: it's less green than the water about it in the same photo
and no brighter, while foam is bright. (The sea masks of surround_open.py come in blocks, and pass over small rocks.)

usage: uv run --no-project --python 3.12 --with numpy --with scipy --with numba --with opencv-python-headless python tools/surround_stacks.py <dir>
(after surround_surface.py, before surround_layout.py)       changes <dir>/surface.npz; the one before is kept as surface_flat.npz
```

## tools/surround_flat.py

```text
Surroundings from the photos, step 5c: places that are water whatever the photos' depths say (a wave caught breaking stands up as
a pale lump);
and rocks on a hilltop, measured from below only, that came out as separate pillars: the gaps between them are closed, up to a height
(the photos' skyline there). Marked by eye, in scenes.json: "flat": [[east from, to, north from, to], ...], "close": [[east from, to, north from, to,
widest gap, highest], ...], metres from the centre.

usage: python tools/surround_flat.py <scene id> <dir>      (after surround_stacks.py, before surround_layout.py) changes <dir>/surface.npz
```

## tools/surround_ridge.py

```text
Surroundings from the photos, step 5d: a headland too few photos show to be measured, from one photo's skyline.

Where hardly any photo looks, the depth step finds only the nearest faces of a dark rocky shore, and the satellite's coast (off by some
30 m) puts sea right behind them: a thin spiky ridge in the water. One photo that shows the whole headland is enough for its outline.
It rises from its foot (marked by eye) as a rough slope until the photo's line of sight to its skyline stops it, and goes on level from there
into the land behind. From near that photo's place it has the right outline; how deep it is, is a guess. Past the photo's edge its height goes on and
fades.

scenes.json: "ridge": {"photo": "DJI_0259.JPG", "foot": [[bearing from the centre, metres], ...], "fade": degrees past either end, ["fade_right": past
the end clockwise,] "steep": .7, "level": metres it goes on,
   "wipe": [bearings from, to, metres from, to, brightness]: brighter paint than this there is surf, and goes (surround_finish.py)}

usage: python tools/surround_ridge.py <scene id> <dir>      (after surround_flat.py, before surround_layout.py) changes <dir>/surface.npz
```

## tools/surround_layout.py

```text
Surroundings from the photos, step 6: how the surface is laid out on its texture and its mesh.

The texture's columns are bearings; down a column its rows follow the ground outwards, dense where the ground can look
large from where the camera can go (rock faces, near ground seen from above), sparse where it can't (backs of rocks,
far flats). The mesh's vertices are a regular grid of the same layout, so nothing is ever smeared over a rock face.

usage: tools/dap/.venv/bin/python tools/surround_layout.py <dir> [--start 17] [--splats 30]

Writes <dir>/layout.npz: ring (rows 0..1024 x bearings: the place along surface.npz's rings, a fraction)
```

## tools/surround_photos.py

```text
Surroundings from the photos: the photos on the GPU, for the tools that take colours from them (surround_paint.py,
surround_ortho.py): undistorted at half size, with their exposures (surround_tone.py), their own measured depth
(surround_stereo.py), the trained model's depth, open sky and sea (surround_open.py), and the measured surface.

COMMON (Metal) has `sees`: whether a photo sees a place, and where on it. Its parameters: 0 focal length, 1 width,
2 height, 3 photos, 4 rings, 5 bearings, 6 first ring, 7 step, 12 strict (metres), 13 sea level, 14 whether what lies beside an edge in a photo counts
too, 15-16 how the sea leans (metres up per metre east, north); the rest are the tool's.
```

## tools/surround_paint.py

```text
Surroundings from the photos, step 7: the surface's colours.

Every patch of the surface (surround_layout.py) takes its colours from one photo: one that sees it (nothing of the
surface, of the photo's own measured depth or of the site stands in between), sharply, from much the direction a
visitor would, and in colours like the other photos'. Neighbouring patches share a photo where they can (belief
propagation), exposures are evened (surround_tone.py), and the joins vanish in the gradients (a Poisson solve).
Waves move, so no two photos of the water agree: there a photo that differs isn't wrong, and changing photo costs more.

usage: tools/dap/.venv/bin/python tools/surround_paint.py <dir> [--width 8192]

Writes <dir>/paint.npz: rgb (rows x bearings, uint8), label (which photo; 255 none), and <dir>/paint.jpg
```

## tools/surround_sat.py

```text
Surroundings from the photos: the satellite picture of the land around a scene, in the photos' own colours.

For the broad colours of what no photo shows (backs of ridges, the shore below a cliff). The picture (Sentinel-2, 10 m
bands brought to 2.5 m by a super-resolution model, region/src/s2_sr_*.tif) is lined up with the painted surface where
the photos see it from steep enough, by the shift that matches best, and its colours are carried over to theirs by the
nearest-in-colour places seen in both.

usage: uvp (with rasterio, opencv-python-headless) tools/surround_sat.py <scene id> <dir> [--picture region/src/...tif] [--paint paint_raw.npz]
Writes <dir>/sat.npz: rgb (n x n, north up, `half` metres each way), shift, half
```

## tools/surround_twigs.py

```text
Near twigs that a photo painted onto far land: what a photo's measured depths miss is thin things in front of the view. Where
other photos look that way they are outvoted, but where a single one does, they stay, and the fill copies them about.

They show as small pieces of one photo, much darker than what is painted at that distance.

usage: from surround_twigs import twigs; mask = twigs(rgb, label, layout ring, surface r, sea mask)
       python tools/surround_twigs.py <dir> ...   says how much it would take there
```

## tools/surround_finish.py

```text
Surroundings from the photos, step 8: the painted surface finished.

- Sea colours that fell on land by the shore (past the edge of a rock) go, with a margin. So do land colours that fell
  on the water, except the rocks that stand in it: photos from beside the one that painted such a spot are asked, and where
  they show water it was the edge of something near, or a bird. (Where none can be asked: rocks have foam round them.)
  Far out (from 1.2 km) haze makes land bluish too: there, what is darker or greyer than the water beside it goes.
- Small rocks in the sea without a measured height lie flat, and photos from two sides would draw them across each other:
  one photo that looks at the rock from the site's side paints it and the water round it (from the site it is a silhouette).
- What no photo shows is filled from like ground nearby: patches from the same distance and up to 45 degrees round,
  land from land and water from water, rocks from rocks (what stands how high over the ground guides it). Coarse to
  fine PatchMatch completion (Wexler, Barnes), on the GPU.
- Water no photo saw within 900 m, mostly behind rocks, goes on as the water round it: its tone is carried in from the
  photographed edge, its foam comes from water of that tone. Within
  160 m so do water seen in slivers between rocks and foam burnt out to white (farther off both are as fine as the picture).
- Far off (from 1.2 km) the gaps are the backs of hazy hills: they take the smooth colour of what's seen at that distance.
- The water's broad tone, which changes from photo to photo, is evened round the compass; its waves and foam stay.
- Joins between photos, and around the fills, vanish: the picture is rebuilt from its gradients (screened Poisson),
  keeping its broad colours. Land and water each by themselves.

usage: tools/dap/.venv/bin/python tools/surround_finish.py <dir>       -> <dir>/paint.npz (rgb, filled, land), <dir>/paint.jpg
```

## tools/patchfill.py

```text
Fills the unknown parts of a picture with patches of its known ones (PatchMatch completion: Wexler 2007, Barnes 2009),
coarse to fine, on the Mac's GPU. Shared by the surround_*.py steps.

fill(rgb, known, guide=None, classes=None, reach=(1/8, .07), levels=..., wrap=True, source=None, guide_weight=5000) -> float32 picture

- guide: numbers a patch must match too (e.g. how tall the ground is), any number of channels, weighted by guide_weight.
- classes: a patch's place must be of the same class (land, water). What finds no patch keeps its first guess.
- reach: how far a patch may come from, as shares of the width and the height.
- source: where patches may come from (default: all that's known).
- lead: rounds at the coarsest level that look only at the guide and copy patches whole. Started from a blur instead,
  the matching settles on the smoothest patches there are.
- crisp: how narrow the mean over overlapping patches is, coarse levels and fine ones (smaller: closer to plain copying).
- even: what a place in the source costs for each time it's used beyond its share (as a multiple of the usual distance).
  Without it the same few patches repeat side by side, like knitting. With it, too, each finer level starts from the
  patches themselves rather than from the enlarged picture, which only smooth patches resemble.
```

## tools/surround_sky.py

```text
Surroundings from the photos: the sky of that day, for the whole dome, and with it whatever lies far off.

- What's beyond 3 km (a far shore, hills in the haze, the sea's horizon) is in the dome as photographed, each photo moved by what
  its own place makes (half a degree at most). The far land and sea of the surface then take their colours from the dome (paint.npz), so
  ridge and sky are one photo's, and no edge shows that the haze had hidden.
- As far up as the photos see it (about 21 degrees where they look level, 13 where they look down): one photo to a
  patch, joined where their clouds agree (belief propagation), the joins evened out in the gradients (Poisson).
- Where no photo looks: another stretch of the same sky, moved along the horizon, joined where the two agree.
- The photos are brought to one tone first (each was exposed for what it looked at): the gains that make them agree where they overlap.
- Behind the land and a little below the horizon: the clear sky's own fading toward the horizon, as measured all round, the
  clouds left out; what's seen goes over into it, so nothing ends in an edge along a hill. (The lowest sky seen, carried down
  column by column, made streaks wherever hills stand over the horizon.)
- --also: other sites' domes of the same day (one or more, by commas), for what this one's photos don't show (Aguada Panucillo lies in a valley; the
  photos of Majada Tia Elsa, 900 m off and half an hour earlier, show the whole sky).
- Overhead: large pieces of the seen clouds, shifted over the flat layer the clouds lie on (so their size and lean stay
  right in perspective) and joined where they agree, with the blue between them deeper toward the zenith.

usage: tools/dap/.venv/bin/python tools/surround_sky.py <dir> [--zenith 96,138,200] [--also <another site's dir>]
Writes <dir>/sky.npz (rgb: 1024 rows from 90 degrees down to -2, 4096 bearings clockwise from north) and <dir>/sky.jpg; in
<dir>/paint.npz the far part of rgb (as it was: rgb0; how much of it is the dome's: dome); <dir>/sky_low.npz: the lower 21 degrees and what of them is
seen (for --also)
```

## tools/surround_top.py

```text
Surroundings from the photos: the trained model seen from straight above, for the picture of the land from above
(surround_above.py): the rocks and shrubs where they really stand.

Only splats that lie on the measured surface or stand a little over it, and aren't smears.

usage: uvp tools/surround_top.py <scene id> <dir> [--half 30] [--pixels 2048]      -> <dir>/top.npz: rgb, clear (how much shows through), high (metres
over the ground)
```

## tools/surround_ortho.py

```text
Surroundings from the photos: the ground as an aerial photo would show it, wherever some photo really saw it.

surround_paint.py takes each place from the photo that looks along the visitor's line of sight, which is the one that
grazed the ground. Here each place comes from the photo that saw it most steeply and sharply, whichever way it looked;
joins fall where both photos are about as good, and the photos' broad colours are evened.

Heights are the measured surface's; inside its first ring, the trained model's (top.npz, surround_top.py).

usage: tools/dap/.venv/bin/python tools/surround_ortho.py <dir> [--half 64 140]
  -> <dir>/ortho.npz: for each half size h: rgb_h, sine_h (how steeply it was seen, x 255), label_h (photo; 255 none), and <dir>/ortho_h.jpg
```

## tools/surround_tracks.py

```text
Surroundings from the photos: the tracks, for the picture from above (surround_above.py).

Told from colour alone, a streak behind a bright stone looks like a path. So the tracks of a scene are marked once by eye,
roughly, on its plan (<dir>/tracks.json: [{"name", "w": metres wide, "p": [[east, north], ...]}, ...]); here they are
brought onto the bright ground of the picture, carried over the stretches the land hides, and drawn.

- trace(im, seen, half, paths): lists of points (metres east, north), half a metre apart, down the middle of each track
- draw(im, seen, half, lines, widths): (picture, how much each pixel is track 0-1): the photo's own ground where it
  shows the track, its colour carried along the line where it doesn't (plain: only that colour, everywhere, evened out over a longer stretch)
```

## tools/surround_above.py

```text
Surroundings from the photos: the land's second picture, as it looks from above.

The drone flew low (19 m at most). On the picture surround_paint.py makes, what stands up -- a bush, a rock -- is drawn
out behind itself along the photo's line of sight, which is right for an eye as low as the drone's and turns to brush
strokes for one looking down. The app fades to this picture as the eye rises over the photos' own angle.

What the ground looks like from straight above is known where a photo looked down on it steeply (surround_ortho.py) and,
in the middle, from the trained model (surround_top.py). Everywhere else its broad colours and heights are known, not its
detail: that is laid with small patches of the known ground (patchfill.py), picked for those colours and heights, and each used about as
often as the others. In three squares, each laid from the one before: 64 m each way at 3 cm, 140 m at 7 cm, 560 m at
27 cm. Beyond, and on steep faces, it is the first picture.

- Of an object (darker or greener than the ground around) only the near end counts for the broad colours, about as long
  as it is wide; the rest is its streak.
- The tracks (surround_tracks.py, marked in <dir>/tracks.json) are laid with the ground of the tracks.
- Houses, marked there too ({"name", "keep": [[east, north], ...]}), keep the first picture: they'd be lost.
- So do rocks in the sea that were built from their outlines (surround_stacks.py).
- Green on a tall rock face, a plant's before it, gives way to the bare rock's colour.
- Where no photo saw, the broad colours are the satellite's (sat.npz: carried over to the photos'), set right by how the
  two differ where the photos end; and the shore is dark rock (shore.npz). (Until 23 Dec 2026 it was the nearest seen
  colour: round Majada Tia Elsa, where few photos look away from the hut, that spread its red ground over 60 m of steppe.)

usage: tools/dap/.venv/bin/python tools/surround_above.py <dir>      -> <dir>/above.npz (rgb, rows and columns as paint.npz; eye: the first
picture, mended where no photo saw the ground well; rough: how much the ground varies over 6 to 12 cm, as a share of its
brightness), <dir>/above.jpg
```

## tools/surround_grain.py

```text
Surroundings from the photos: the ground's fine grain, for a visitor standing close.

The land's pictures have 3 to 10 cm to a pixel near the site; two or three metres from the eye that's a blur. The drone's
lowest photos show the same ground at half a centimetre. Two flat pieces of it, one of bare gravel and one of low plants,
marked by eye in <dir>/grain.json ([{"photo", "at": [east, north]}, {...}]), are laid flat, evened out until only what's
finer than a hand's width is left, and closed into a tile. The app multiplies it over the land, close by, as strongly as
the ground varies there (surround_above.py).
A third piece, {"photo", "box": [left, top, right, bottom] in shares of the photo, "metres": its width}, square and full
of rock face seen straight on, does the same for steep faces, which the land's pictures are stretched over: what's finer
than half a metre is kept.

usage: tools/dap/.venv/bin/python tools/surround_grain.py <scene id> <dir> [--metres 4.4] [--find]      -> <dir>/grain.png: red the gravel, green the
plants, blue the rock face (128: no change)
--find lists the places the photos saw closely and steeply, and draws the best of them on <dir>/grain_find.jpg.
```

## tools/surround_mesh.py

```text
Surroundings from the photos, step 6b: where the mesh's rows lie, so that no skyline comes out cut.

surround_layout.py spreads the texture's rows by how large the ground looks. For the mesh that left some five rows between
3 km and the horizon: hills there were cut off up to 0.4 degrees below their tops, and where a ridge runs aslant over the
bearings its outline came out as saw teeth. Out to `--from` metres the mesh keeps the layout's rows (the splats were
judged against that). Beyond, each bearing spreads its rows itself:

one after the other goes where the flat pieces drawn so far put the ground (and the spot of the picture on it) farthest from
where it is seen, in degrees, from 2 to 40 m over the site. So crests get theirs first, slopes and the sea as many as keep
the picture from being pulled about (when crests alone counted, the surf had spikes), and what a ridge hides next to none.

Rows that lie differently on two neighbouring bearings can't be joined row to row: a crest that passes from one row to another
left a notch, with whatever lies behind showing through. So each pair of bearings is joined by the zigzag that follows the
measured ground between them best (dynamic programming over all monotone ones): a bit for every triangle, which side steps on.

usage: tools/dap/.venv/bin/python tools/surround_mesh.py <dir> [--rows 240] [--from 250]
Writes <dir>/mesh.npz: k (rows + 1 x 1024 bearings: the place down the layout, 0 to 1024), left (1024 x 2 rows: whether the
bearing itself steps on, or the next one). Without it surround_export.py spaces the rows evenly, as before.
```

## tools/surround_horizon.py

```text
Surroundings from the photos, step 8c: the far land and sea put right, after surround_sky.py.

What no photo saw out there had been filled by copying whatever was next to it: burnt white water out to the horizon, sea on
hills, grain that stood up as towers on a far slope (a row of the picture is tens of metres of ground there). From 600 m on:

- What is photographed stays, except spots that can't be right beside the rest at that distance: a town's roofs on an island,
  sea on land, white in the far sea.
- Colour out there is the ground's own, going over to the sky's with distance: colour = near * exp(-d/D) + sky * (1 - exp(-d/D)).
  near and D are fitted to the photographed far land, and to the sea by itself. What no photo saw is that, plus what the photographed
  land (or water) nearest to it differs from it; land also with the light and shade of its slopes under that day's sun.
- The far sea is even: photos differ in tone, and their edges showed as patches. Its waves stay, weaker.
- What is drawn above the water is land: the picture's water climbed the cliffs' feet. And joins between two photos in the sky go.
- The picture from above and the one at eye level (surround_above.py) take all this from 540 m on, without laying the near ground again.

usage: tools/dap/.venv/bin/python tools/surround_horizon.py <dir> [--sun bearing,elevation] [--check <jpg>]
changes <dir>/above.npz; <dir>/paint.npz gets the result as `far` (rgb stays surround_sky.py's, so both can run again)
```

## tools/surround_clean.py

```text
Surroundings from the photos: splats of the trained model that stand for nothing real, for surround_export.py.

- What stands on clear sky in the photos: in two of them or more and in half of those that look there (or in the only one),
  well inside the sky, not at a hill's or a bush's edge. A solid thing would have hidden that sky. Within some 10 m of the
  centre nothing is judged this way: there the photos stood among the splats.
- What the published "Burbuja" of the scene leaves out (splat_bubble.py's --drop, --plates, --scraps, --no-blue): plates the
  trainer hung in front of the cameras, bits of a badly seen cliff. scenes.json, per scene:
    "clean": {"drop": [[east0, east1, north0, north1, up], ...], "plates": 1.5, "scraps": 0.5, "blue": true, "mist": 10,
              "rim": [[east0, east1, north0, north1, height], ...],
              "cut": [[east0, east1, north0, north1, low, high], ...]}   ("rim" and "cut": in the level frame)
  with places and heights in the frame of the cut (before "level" turns it), as splat_bubble.py takes them. "mist" is new: from
  that many metres on, see-through veils standing over the ground, where few photos looked ("Burbuja" fades out there).
```

## tools/surround_export.py

```text
Surroundings from the photos, step 9: what the app loads.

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
```

## tools/surround_judge.py

```text
Surroundings from the photos: where the page looks more like the photos with the model's splats, and where with the land alone.

On open ground the model is often made of a few large splats, seen by visitors from closer than the photos were; on cliffs, rocks and
houses it's far better than a surface with a picture on it. Which holds where is not guessed: the page (with every splat that
could stay: surround_export.py --all) is shot from the photos' places, with the splats and without, and both are held
against the photo. A photo doesn't judge the land it painted itself: from its own place that always looks right.

usage: uv run --no-project --with playwright==1.63.0 --with pillow --with numpy --with scipy --with opencv-python-headless          python
tools/surround_judge.py <base url> <site> <dir> [--photos 48] [--check checks/env2] Writes <dir>/judge.npz: better (cells of a metre, north up, `half`
metres each way: how much closer to the photos the page is with the
splats; below 0 the land alone is), seen (pixels)
```

## tools/surround_air.py

```text
Surroundings from the photos: splats that hang in air the photos looked through ("floaters"), for surround_export.py.

A photo whose measured depth (surround_stereo.py --min-range 0) lies well behind a splat says there is nothing at the splat; one whose
depth is at the splat says there is. The trained model hides such splats from its own photos (each stands in line with something of its
colour), so it doesn't show there, but a visitor who walks aside sees them hang: feathers against the sky, pale puffs, shreds over a slope.
The verdict is a body's, not a splat's: single ones taken out of a solid surface leave holes in it.

usage as a module: air(folder, enu) -> through, there, seen: in how many photos a splat is in clear air, on something, in view
```

## tools/splat_light.py

```text
A lighter version of a scene's splat for phones, tablets and headsets (landmarks.json gsplatLightUrl): the splats that
count most for the picture, up to a budget.

A splat counts by what it covers for a visitor near the site: its opacity times its drawn cross-section, over the square
of its distance from the nearest place a visitor stands (inside --near metres of the centre all distances count as
that). The small faint ones that go leave their neighbours a little thin, so what stays is widened to cover for them:
in each 0.5 m cell by the square root of the coverage lost there, at most --widen.

Usage: uvp tools/splat_light.py <in.splat> <out.splat> <metres per file unit> [--keep 1000000]
```

## tools/surround_app.py

```text
Puts a scene's surroundings (surround_export.py's files) into an app checkout for a local test: clones the files into
public/local-assets/ and writes the site's `surroundings` entry in landmarks.json. Nothing is uploaded. Where the scene was
turned level (surround_export.py's "turn"), the photos' places and the 360 photo are turned with it, for this version only.

usage: python3 tools/surround_app.py <app dir> <site id> <name> <files dir>
```

## tools/surround_views.py

```text
Surroundings from the photos: the page and the photos seen through the same lens, for surround_check.py and surround_judge.py.

Pictures are W x H pixels with the page's field of view, held level, from where a photo was taken.
```

## tools/surround_shots.py

```text
Screenshots of a scene with its surroundings in the local app, from given places (metres east, north, up from the
scene's centre), with nothing of the page over them.

usage: uv run --no-project --with playwright==1.63.0 --with pillow python tools/surround_shots.py <base url> <site> <out.jpg> [--bubble] [--cols 2]
[--size 1280x760] [--scale 1] [--query "a=b"] "e,n,u>e,n,u" ...
(a view starting with S shows the splats alone, with L the land alone)
```

## tools/surround_check.py

```text
Surroundings from the photos, the check: the page, seen from where the drone's photos were taken, against the photos.

For each photo the page's camera goes to its place and looks its way; the photo is resampled to the page's lens. Rings of
ground round the scene's centre are then compared: how far the picture is shifted (small patches, phase correlation) and
how much brighter or darker it is. A join would show as a step in either between the splats' rings and the land's. Water
is counted apart: its waves are elsewhere in every photo.

usage: uv run --no-project --with playwright==1.63.0 --with pillow --with numpy --with scipy --with opencv-python-headless          python
tools/surround_check.py <base url> <site> <dir> <out.jpg> [--photos 5,14,24] [--bubble]
```

## tools/surround_low.py

```text
Surroundings from the photos, check: from the lowest places a visitor's camera can reach, does the land hide any splats?
Near the site it must only fill the gaps between them. Shoots the page twice from each place: as it is, and with the land
behind every splat (the trial app's window.__trialShow(true, true, false)). Where the two differ, the land lies in front of
splats: a ridge of its own across a gully, the inside of its copy of a tent or a shed, a long splat cut off at a line.

usage: uv run --no-project --with playwright==1.63.0 --with pillow --with numpy --with scipy python tools/surround_low.py <base url> <site> <app dir>
<files dir> [out.jpg] [--radii 3,8,13,18] [--more 0]
  <app dir>: the app's checkout, for the site's entry in landmarks.json; <files dir>: where its .splat is (env2/app)
Prints how much of the lower two thirds of the pictures differs by more than 12 levels (0.1-0.2% in the middle, under 4% at
worst is fine); the picture shows the seven worst: the page, the land behind, the difference x 4.
```

## tools/surround_worst.py

```text
Surroundings from the photos, a check: where the page differs most from the photos at a coarse scale (each photo's own exposure taken out), by
place on the ground. By the sea most of what it lists is waves.

usage: uv run --no-project --with playwright==1.63.0 --with pillow --with numpy --with scipy --with opencv-python-headless \
         python tools/surround_worst.py <dir> <pairs.npz of surround_check.py --save>
```

## tools/surround_oldnew.py

```text
Surroundings from the photos, a check for a new version of a site: the page with the version before and with the one now, from 52 places a
visitor can reach. Lists what differs, where that is, and which of the two is closer to the photos there. The page asks for the
files of <new name>; the first time it is given those of <old name> instead, so both must be in the app's local-assets.

usage: uv run --no-project --with playwright==1.63.0 --with pillow --with numpy --with scipy --with opencv-python-headless \
         python tools/surround_oldnew.py <site> <dir> <old name> <new name> <out.jpg: the largest changes, before | now>
```

## tools/surround_fewer.py

```text
surround_fewer.py <folder> <new folder> [--most 250] [--from 18] [--to 150]   a scene's folder with fewer photos, those that show most of the land
around: the painted ground's files count photos in one byte (255: none), and the app's land file too, so two flights together (two_flights.py: 282 at
Ña María) are too many. Close-ups of walls go first: the land has nothing from them. The near ground's trainings use the full folder.

Which: near_pick.py's rule, over places on the measured ground --from to --to metres from the middle: every place keeps its sharpest photos and as
many sides as there are. Then tools/surround_points.py <new folder> and near/far/ground_again.sh with it as the work folder. Run it with tools/uvp.sh.
```

## tools/surround_slim.py

```text
Surroundings from the photos: a finished scene's measurements packed, to save disk. np.load reads them as before.

usage: python tools/surround_slim.py <dir> [--drop]
Re-saves every .npz in <dir> compressed (a tenth to a half of the size). --drop also deletes what only the steps before
`grain` read: the photos' measured depths (stereo_full), their points and the model's depths. After that, a run of
surround_all.sh for this scene has to start at stereo.
```

## tools/surround_walk.py

```text
The ground under a scene photographed on foot (scenes.json "walk": how high the camera was held, metres).

A phone model has no clean ground: bush tops in one place, stray splats 20 m down in another. But whoever took the photos walked
round the site, so the cameras less that height trace it. A plane through them, in the scene's frame, checked at Quebrada
Cachinales (24 Dec 2026): 0.07 m left over (median), and within some 0.3 m of the land measured from the photos 18 m out.
```

## tools/surround_walkpaint.py

```text
Surroundings from the photos, for a scene photographed on foot (scenes.json "walk"): the ground in the middle, painted from the photos.

The trained model has little ground of its own there (the phone looked across it, at the walls). Each spot of the walked ground
(surround_walk.py) within 20 m takes its colour from the photo that sees it steepest and nearest, nothing standing in between
(the trained model's depth); photos join over 0.4 m. What none sees gets the colours round about and the grain of a seen place.

usage: tools/dap/.venv/bin/python tools/surround_walkpaint.py <dir> [--check out.jpg]      -> <dir>/middle.npz: rgb (north up, 40 m wide), have
```

## near/far/ground_again.sh

```text
ground_again.sh <scene> <site> <land version, e.g. g1> <work folder>   the painted ground and the sky once more from the measured depths on
(surround_all.sh's steps heights to horizon, then --land alone), in a copy of env2/<scene>, so that the one in use stays for comparison: after
tools/sky_land.py and then tools/sea_land.py --open have put the masks right (tools/trench.py says how much there was to win). Run it as one job:
FIRST=1 bash near/far/wait.sh 22 bash near/far/ground_again.sh ...   Writes env2/app/<site>_land_<version>_*; the app's landmarks.json stays as it is.
TO=colours stops before the two steps that want much memory (up to there about 5 GB: near/far/light.sh), FROM=finish goes on there
```

## near/far/far_depths.sh

```text
far_depths.sh <scene>   the photos' far depths (stereo_full) measured again for a scene that no longer has them (surround_slim.py drops them): the
                        `stereo` step of surround_all.sh, in env2/_far_<scene>, from the scene's own cameras and heights, each pass waiting for its
                        turn; then only stereo_full goes over to env2/<scene>. About five minutes for a hundred photos. far_ground.py needs them.
                        AGAIN=1: although they are there, for instance with a better choice of partners (29 Dec 2026: --free, a partner has to see the
                        ground, not only have it inside its frame); the old ones stay as stereo_full_before. SECOND="<splats file> <land version>": a
                        second look (29 Dec 2026), the search starts from what each photo sees of the scene as it is now, near ground and painted
                        land, and the partners are chosen by that (tools/surround_second.py), not from the first trained model, which has the far
                        ground at almost any depth. The better way as soon as there is a near ground SECOND="<splats> <land>": each photo starts from
                        what the finished scene shows from its place (surround_second.py). NO GAIN: tried on both flights of Ña María on 29 Dec 2026,
                        the same share of right depths to within two hundredths in every direction, 35 minutes. Left in for whoever has another idea.
```

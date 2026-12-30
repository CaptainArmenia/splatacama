# Hills, cliffs, far rocks, the shore and the sea

Chapter 6. `far_ground.py` runs them in order. Each tool in its own words, taken from the tool itself by `tools/tool_docs.py`. Paths are relative to the pipeline folder.

## tools/far_ground.py

```text
far_ground.py <scene> --new v11 [--from level] [--to check] [--live v10] [--land v10] [--ground g1] [--app ~/repos/splatacama-cliff] [--dry]
The surroundings, 25 to 450 m out, for EVERY scene, by the sea or not: hills, cliffs, slopes, boulders, the rocks on the shore and in the water.
Measured in the photos (stereo_full, made by surround_all.sh), trained as splats at the photos' full size, and the painted ground and sea set right
round them.
(Until 29 Dec 2026 it was called shore_rocks.py, and the playbook asked for it only by the sea. So Ña María's hills stayed painted, smooth and
streaked, and the owner had to find them. near_ground.py runs it by itself now. On land without water the steps for the sea do nothing.)
SCENE_PLAYBOOK.md says why each step is there. Run it with tools/uvp.sh, from the pipeline's folder; every heavy step goes alone, through
tools/capped.sh.

  level   false dips of a painted ground that isn't live yet: behind a rock or a crest, where no photo measured anything, the sheet was pushed under
          every line of sight, up to 6 m deep, with streaked walls. They are filled up to the level of the measured ground round them, and the strips
          that were their walls get ground from beside them (land_hollows.py --level --sure, land_patch.py --fill). First of all, because every later
          step holds what it makes against this ground: with the dips in it shore_close.py hung rock faces three metres down into them. Ravines and
          coves are left alone: LOOK at shore/<scene>/level.jpg, red was filled, yellow left
  mask    pale land that was taken for sky is land (sky_land.py: LOOK at shore/<scene>/sky_land.jpg, green was called sky), and so is land that was
          taken for the sea (sea_land.py: LOOK at sea_land.jpg, and at sea_land2.jpg for the masks this step makes); what each photo shows there:
          rock, water or sky (shore_mask.py); "water" that looks like the photo's land is land (shore_wet.py). LOOK at shore/<scene>/wet.jpg: red
          became land, blue stayed water, yellow became water; white surf must stay blue. Strips of sea in photos that show little of it
          (sea_strips.py: LOOK at strips.jpg, blue is sea)
  people  people, animals and vehicles in the photos: nothing is measured or learnt there (shore_people.py). LOOK at env2/<scene>/people.jpg: a rock
          or a hut among them goes into "nobody"
  points  measured surfaces (shore_points.py); where they show rock in a photo's "water" it's rock (shore_known.py, and shore_wet.py once more round
          it; LOOK at shore/<scene>/known.jpg and wet2.jpg), and measured again; the parts of a far rock that only photos from low down show
          (shore_whole.py: LOOK at whole.jpg); level ground that nothing could be compared on, from single photos, with what stands on it upright
          (shore_stand.py: LOOK at stand.jpg, from above: measured, then with it); those worth making splats of (shore_pick.py), pressed onto one
          surface (shore_press.py), and the gaps a visitor would see in them closed; steep ground that no photo measured made of measured rock
          (shore_close.py, shore_tops.py, shore_slopes.py)
  preview what the scene will be put together from, as plain discs, before anything is trained: shore/<scene>/preview.jpg, to look at
  (shore_preview.py)
  views   the photos evened out at the painted ground's exposure, and cut into views at full size; and views from where visitors stand, without a
          picture (near_eyes.py)
  fit     the full version, and a lighter one from fewer, larger discs
  ground  small rocks in the sea that the swell runs over and nobody measured (shore_lone.py: LOOK at lone.jpg); the painted ground taken away where
          photos look through it or a rock stands (shore_carve.py), and the sea painted anew from few photos (shore_water.py); surf that burnt out to
          flat white in them gets creases from photos taken from above (shore_foam.py: LOOK at foam.jpg); pale ground burnt white in the painted
          ground is brought down to the colour the splats have there (ground_glare.py: LOOK at glare.jpg when it did something)
  join    into the live scene (shore_join.py)
  stamp   first hollows behind the humps, which no photo shows and a visitor does from higher up, are laid with plain ground (shore_hidden.py: LOOK at
          hidden.jpg, pink; hollows only: beyond the last splats the painted plain stays, it is a photo's own picture). Then what no photo shows gets
          detail: finished splats from beside it, or from the scene's best measured rock and ground, copied onto it piece by piece (shore_stamp.py).
          LOOK at shore/<scene>/stamp/*.jpg: before, where, after
  better  round the near ground, where the old model was solid and nearer to the photos than what came: it comes back (near_better.py,
          shore_spare.py). LOOK at spare.jpg: photo, old, new; and spare_map.png, green: came back. Then scraps of sky go: white sheets in a gap
          between rocks, where photos look through to the sky (sky_scraps.py). Then all that stands against the sea and the sky is held against every
          photo taken where visitors stand (near/far/skyline.py): splats and painted ground before what the photos show as open sea go, far rocks that
          are a blur or missing altogether are made from the photo that shows them best, slits between such pieces are closed. LOOK at skyline.jpg:
          what is left. Then what hangs in the air with nothing under it, where the photos look through it at the next roof or the plain
          (near/far/hanging.py: LOOK at hanging.jpg; its REAL ones are there in the photos, but what holds them up is missing: a palm over the sea,
          because the mask had taken the shed before it for water). Then large dark splats in gaps between stones that got a colour nothing round them
          has, olive or rust, take their neighbours' (near_oddhue.py). Then the painted ground beside the splats takes their tone (land_tone.py: LOOK
          at tone.jpg). Then the ground farther out, for eyes above the drone's: photos from low down show it as streaks a hundred metres long, so
          from where they begin on it is the real picture of a satellite (land_satellite.py: LOOK at satellite.jpg; nothing where nobody gets high
          enough to see them, it says so). Then the plain beyond the splats: its picture for looking down gets the grain of the plain that was
          measured, or it ends in a line, textured here, smooth paint there (land_dress.py: LOOK at dress.jpg, before and after, and at the page from
          15 m up)
  thin    first the whole file gets its small repairs: crumbs before the sky go (sky_crumbs.py), and those near the middle that no photo shows
          (near_crumbs.py); small gaps in the ground within 18 m that no photo looks into, black on the page, are closed with ground from right beside
          them (near/far/closegaps.py: LOOK at gaps.jpg; invented). Then both files are brought down to what they may hold, by what visitors see
          (near_keep.py), and learn to look like the whole one (near_student.py: LOOK at learn.jpg and learn_light.jpg, the whole one, then the file
          before and after; and at learn_ground.jpg, from above: nothing may have dissolved). Spots of the ground that came out of the learning worse
          than they went in, a hole two metres wide in a trail for one, get their splats from before back (near/far/giveback.py: LOOK at given.jpg and
          given_light.jpg). Then the computer's file gets the whole one's own far crests back (near/far/skyline.py --whole): ten pixels high on a
          page, they lose half of their detail in any thinning. At the end the crumbs once more, and those that only the phone's file has
          (light_crumbs.py). With `learn` None as it was until 30 Dec 2026: thinned, the computer's one to as many as it needs up to `total_most`, and
          the small repairs on the thinned ones. LOOK at shore/<scene>/thin.jpg and thin_light.jpg, whole beside thinned; the whole ones stay in
          shore/<scene>/_s*.splat
  pack    the app's fast-loading files        app  into a local app, to look at        check  numbers and pictures, live above new

Work goes to shore/<scene>/. A scene's own settings are in scenes.json, "shore": only what differs from DEFAULTS below.
```

## tools/painted_hills.py

```text
painted_hills.py <scene> [<splats version>] [--land <version>] [--out checks/hills/<site>.jpg]     which hills, rocks and cliffs round a scene are
still only painted on the sheet of land
painted_hills.py --all [--jobs 2]                                                                      the live version of every scene, one line each

A hill that is only painted looks smooth and synthetic from beside the pirca: streaks down its sides, grey curtains where the photo's line of sight
ends. The owner found Ña María's (29 Dec 2026). Nobody had looked, because the step that makes splats of them (shore_rocks.py) was down in the
playbook for scenes by the sea. This finds them by itself, in seconds, with the processor alone.

From nine places where a visitor can stand (the middle, and eight on the circle the camera keeps to), at eye height and from 6 m up, it looks along
720 bearings out to 450 m: what is seen of slopes and rocks from 24 m on, how much of it is splats, and how much is the painted sheet. In degrees: how
high the painted slopes stand in a visitor's picture, on average all round (a hill 6 m high, 50 m off, is 7 degrees high and some 8 wide). Then the
places, the largest in the picture first, each with how many photos show it, and which, nearest first: from three photos on it can be measured, so it
should be splats (LOOK). What one or two show can't be matched, but the picture is there: a depth model tied to what is measured round it gives the
distances (one_depth.py, one_splats.py). What no photo shows is made up, painted or not.
```

## tools/shore_lib.py

```text
What the shore tools share: a scene's photos, their measured depths (stereo_full), what they show (shore_mask.py) and the sea's plane.
```

## tools/shore_mask.py

```text
shore_mask.py <scene> [--pic out.jpg --show 70,8]   what each photo shows along the shore: rock or water? -> env2/<scene>/shore_mask/<photo>.png (the
depth maps' size): 0 land, 1 sky, 2 water, 3 can't be told
surround_open.py's own sea mask goes by colour: bare grey rock counts as foam or shade, and at El Meteorito the whole headland was "sea" (its cliffs
were painted by guess, hence the grey domes and streaks). Here it's the measured depth that tells them apart: rock is where several photos agree on a
surface over the sea's level, moving water gives each photo another depth. The outlines then follow the colours (a graph cut that knows both sides).
```

## tools/shore_wet.py

```text
shore_wet.py <scene> --land v6 [--points w.npz] [--pic out.jpg]   (after shore_mask.py)   is the "water" water?
shore_mask.py takes for water what lies below the sea's horizon and whose depth agrees with no other photo. That's true of the sea, but also of dark
rock at its edge that few photos show, of rocks in the surf, of a hazy hill at 300 m, of sand right before the camera: at Pircas de Amaro the whole
rocky side of the cove and the beach across it were water in the photos from above. Such rock was never measured, and lines of sight "to the water"
cut dents into what was. Each piece of it is compared with certain sea and certain land in the same photo, by colour and roughness (its fifteen
nearest of both, as many of each). Certain sea: the painted ground is sea there, and for 10 m all round (3 m in a photo that shows little of such: the
dark churned water by the shore, compared with the blue open sea of other photos, looked like wet rock); those of it that look like land (rocks in the
surf) are left out and it's asked again. Certain land: where photos agree on a surface. A third of both comes from the other photos: where a photo's
open sea had no surf in it, the surf at the rocks looked like the birds' white on the land. White low by the water stays water. What looks like land
becomes land; the outlines follow the photo. And the other way round: "land" beside water that looks like the sea, where no two photos agree on a
surface, becomes water (surf at the inner end of an inlet).
--points: measured points, for a second time after shore_known.py: what a photo from low down sees within 8 m of measured rock, with the sea only far
behind, isn't certain sea (the painted ground has only sea where half of a rock was never measured), and only there anything changes: from above, the
dark shallow water of a cove, all of it near rocks, turned into land. LOOK at the picture: red became land, blue stayed water, yellow became water.
```

## tools/shore_people.py

```text
shore_people.py <scene> [--reach 130] [--not n,n]          people, animals and vehicles in a scene's photos (a COCO detector, full size, in
overlapping parts)
shore_people.py <scene> --views <tiles dir>                   the same, as boxes in the views of near_tiles.py: its people.txt, which near_fit.py
reads (no detector) Someone who stands still in three photos is measured like a rock: on El Meteorito's plain a figure of points stood in the new
ground. So nothing is measured in such a box (shore_lib.py leaves its depths out) and it teaches nothing. Only what has the true size of a person, an
animal or a car counts, by the depth measured there; and the photos taken up to three before and after get the same place covered, found or not.
Writes env2/<scene>/people.json, {photo: [[what, score, x0, y0, x1, y1, metres away, number], ...]} in pixels of the depth maps, and people.jpg. LOOK
at it: a rock or a hut taken for one? --not its number(s). Cars that stand still stay by themselves (parked, below); people never do.
```

## tools/shore_beside.py

```text
shore_beside.py <scene>   people beside the parked cars of env2/<scene>/parked.json (shore_people.py writes it). The detector puts one box round a car
                          and whoever leans on it, and a parked car is measured like a rock: so they are looked for again, in cut-outs of the photos
                          four times as close. Processor only, a second a photo.

Writes env2/<scene>/people_also.json, {photo: [[score, x0, y0, x1, y1, metres away], ...]}, and people_also.jpg: LOOK at it. Then: shore_people.py
<scene> --again (shore_rocks.py does both).
(In one scene someone leaned on a parked car in every photo of it.)
```

## tools/shore_points.py

```text
shore_points.py <scene> <out.npz> [--reach 450] [--slope .0011] [--least .06] [--over .12] [--from 20]
The rocks on the shore and in the sea as measured in the photos (stereo_full, every photo), as starting points for a training: only what shore_mask.py
calls land, where at least --agree photos agree on the surface to 1.2% and no more photos look through it, and that stands over the sea. One averaged
point per cube, whose side grows with the distance from where visitors stand (--slope a metre, never under --least). What that leaves open gets a
second look (--second): those photos were only compared with others that look the same way, and a hilltop is seen from its two sides. There a place
counts when any photo at all, from whatever side, measured it at the same spot
(to 2%, half a metre at most), and no more than half as many look through it, with 35 cm to spare all round: past the edge of a crest a photo from the
other side sees the beach behind. On Pircas de Amaro's hill four photos agreed to 10 cm and had all been dropped; the gap closer then made up a
surface a metre too low. At the end every photo is asked about every point: what two photos look through, and as many as measured it, was a slip of a
few look-alike photos (four photos that all look the same way had agreed on a dark clump hanging over the sea). Water behind a point only counts when
the point is more than 2 m over the sea, or white: the swell covers low rocks in one photo and not in the next.
Bare white sand has nothing to measure by: two photos in a row agreed on a slope a metre too high at Pozo de Agua Dulce, ten others put it 2 to 4 m
farther off, each by another amount, and none by the 5% that counts as looking through. So 2.5% farther is an objection too; what has four and three
times as many as measured it goes (specks hung before the quarry's dark wall). p: metres east, north, up of the scene's centre; k: colours; n: the
surface's direction; c: how many measurements; s: the cube's side; v: in how many photos it was measured.
```

## tools/shore_known.py

```text
shore_known.py <scene> <points.npz> [--least 1.2] [--pic out.jpg] [--dry]   (after shore_wet.py and a first shore_points.py)   rock that other photos
measured isn't water in this one
shore_wet.py asks each photo by itself whether its "water" looks like water. A dark rock 150 m off, blue with haze, does. At Pircas de Amaro two
photos from eye height took half of the big rock in the sea for water, though four from higher up had measured it to a few centimetres; the training
believed the two, and the rock got an arch the sea shone through. So the measured points (two photos at least agree on each) are drawn into every
photo, the nearest in front: where one that stands --least metres over the sea falls on "water", and the photo is about as dark or light there as the
point, it's rock. Low rocks are left alone: the swell covers them in one photo and not in the next. The outlines follow the photo. Afterwards
shore_wet.py --points once more: the rest of such a rock, which nobody measured, looks like the part that now counts as rock. Then shore_points.py
again.
LOOK at the picture: red became land, blue stayed water.
```

## tools/shore_whole.py

```text
shore_whole.py <scene> <points.npz> <out.npz> --live file.splat --land v2 [--pic out.jpg] [--dry]   (after shore_known.py and the second shore_wet.py
and shore_points.py)   the parts of a far rock that only photos from low down show A photo from eye height shows a rock in the sea whole, as visitors
see it. The photos from above cut its top off or see it from another side, and two photos from low down stand too near each other to measure anything
at 150 m. So such a rock was measured in parts: the big one off Pircas de Amaro had lost its second tower, a boulder and its foot, with a hole one saw
the sea through; and what wasn't measured was "water" in the masks, which taught the training the hole. Here each low photo is asked: what is as dark
(light, coloured) as the measured rock it touches, and unlike the sky, the sea and the hills behind, is that rock. Its mask is mended, and it gets the
distance of the measured rock beside it, carried on evenly; a piece whose foot in the water says otherwise goes where its foot is. From the places
visitors stand at, all near those photos, a few metres more or less at 150 m don't show. Only where the scene would show the sea, the sky or the
rock's own painted cone there: not on hills behind it (they're painted well) nor on what stands before it. What two other photos look through goes
again. Written as measured points (firm; v: the photos that show it), so that the training learns its looks from those photos.
LOOK at the picture: left the photo, right in red what was water or nothing and is rock now, in green what had been measured.
```

## tools/shore_stand.py

```text
shore_stand.py <scene> <points.npz> <out.npz> --land <version> [--look depths.npz] [--from 24] [--to 75] [--pic top.jpg]
A plain that only one photo shows, or two from the same side, can't be measured by comparing photos, however sharp it is in them; it stayed painted, a
smooth grey sheet with a torn border to the sharp stony ground (Ña María's plain south of the hill, 29 Dec 2026). But its height is known: it is the
painted ground, levelled up to the measured ground round it. So a photo's pixels get their place from that: pale ground where the line of sight meets
the plain, and what is darker than the ground round it (tufts, stones, bushes) stands upright at its foot, as wide and as tall as the photo shows it.
Laid flat on the ground instead (land_sharp.py) the same tufts were three to six times too long, combed away from the photo. Only on gentle ground
where nothing was measured, from the photo that shows each spot largest, by what the finished scene leaves in sight (surround_second.py). REAL
colours, places and sizes; made up: how deep a tuft is, its far side (the near one's mirror image), and the pale ground hidden behind it. Written as
further points of the measured ones (v 1, `stand`; `still`: 1 what stands, 2 the ground between), so that picking and closing treat them like the
rest. The training only holds them as they are (near_fit.py): all it has of them is one low side, and to match that it turned them into pale and
coloured blotches as soon as one looked from above. LOOK at --pic (from above: measured alone, then with these).
```

## tools/shore_pick.py

```text
shore_pick.py <scene> <shore_points.npz> <live.splat> <out.npz> [--low 12] [--steep .8] [--dense 40] [--pic map.jpg]
Which of the measured shore points become splats: beyond the ground the live scene already draws well (--dense firm splats a square metre), what is
low by the sea or steep. The painted land is good on gentle ground and bad on these: its rows lie one to two metres apart, so a rock's face is a few
pixels pulled long. A slope that faces visitors goes along whole (--hills). Flat ground up on the cliffs stays painted; a strip of it goes along with
each cliff's edge, and so does a patch of it that lies between rocks (--bay): the ground round it is lowered and its old splats go, so that it was
left with neither, and the gap closer made something up although it had been measured (the hilltop at Pircas de Amaro).
```

## tools/shore_press.py

```text
shore_press.py <points.npz> <out.npz> [--slope .0018] [--least .08] [--rounds 3] [--wide 5]
Presses measured points onto the surface they scatter about: at 80 m the photos' depths differ by half a metre, so that a rock's face came out several
layers thick, each layer costing splats and none of them sharp. Each point goes, along the surface's own direction, to the mean plane of those round
it that look the same way (--wide spacings); then one point per cube again, but for those that end up by themselves. What stands on a plain (`still`
1, shore_stand.py) isn't pressed: tufts would be flattened onto the ground round them. Nor is anything shore_stand.py made mixed with what was
measured (1, 2).
```

## tools/shore_close.py

```text
shore_close.py <scene> <points.npz> <out.npz> [--land v2] [--gap 1.6] [--pic out.jpg]
Closes the gaps a visitor would see in the measured rock (shore_press.py's points). A cliff photographed from above has its upper edge and patches of
its face, and nothing between: from below the edge hung in the air as flecks. The points are drawn as seen from all round the visitor's circle, at
three heights, one range of distances at a time; a gap narrower than --gap metres with rock on both sides is filled between them. Then the photos are
asked: a place that one of them looks through, to sky or water, or two of them to something behind it, stays open. First the tops of hills
(shore_tops.py). Then the upright faces: where the top of a cliff was measured and nothing under its edge, from below it was a thin crust in the air.
So the sea between two rocks stays, and what is filled is what no photo contradicts. Where a photo does show it, the training gives it its colour;
where none does it keeps that of the rock round it (made up, though not where the rock is).
```

## tools/shore_tops.py

```text
shore_tops.py   one surface over the patches on top of hills and ledges that no two photos measured (used by shore_close.py, before it closes what is
                left as seen from each visitor's place) A hilltop is seen from its two sides, each photo to the crest and no farther, so patches of it
                have no measured point. Closed separately for each viewpoint they became thin layers that didn't agree: shards on the skyline. Here
                such a patch
(up to --hill metres from measured rock on both sides) gets one height for each place: evenly across from rim to rim, with the relief and the colours
of measured ground near by, a piece of some three metres at a time, at its true size. Where the photos look past it, it's lowered until they don't, or
left open. Never over water, nor where it would be steeper than a slope (that is a cliff: faces() in shore_close.py). Made up, but for its rims.
```

## tools/shore_slopes.py

```text
shore_slopes.py   steep painted ground that no photo measured, as rock (used by shore_close.py, last)
The painted ground is a sheet seen from the middle: where it's steep a few rows of its picture cover many metres, so a cliff that no photo measured
was a smooth brown wall or a row of streaks. Here it gets splats: on the sheet itself, where visitors can see it, with the relief and the colours of
measured steep rock, a piece at a time, the one whose rim goes best with what is there (quilt() in shore_tops.py). Drawn as a front view: bearing
across, height up, one range of distances at a time. Where two photos look through it, nothing. Made up, but for where the sheet stands. Its broad
colours are those the painted ground has there, which came from the photos: only what is finer than a metre or two is the other rock's. With that
rock's own colours a brown slope got a bluish wall, with the white of the birds on it.
```

## tools/shore_preview.py

```text
shore_preview.py <scene> <points.npz> <land version> <live.splat or -> <out.jpg> [--picture land.webp] ["e,n,u>e,n,u[@x0,y0,x1,y1]" ...]
What a scene with new shore rocks will be put together from, before anything is trained: the new points, the painted ground as it is lowered under
them, and the live scene's splats where those stay, all as plain discs, from visitors' places. A few seconds instead of a quarter of an hour: pits,
steps, bare borders and hanging edges show here already (the sea isn't painted anew yet).
```

## tools/shore_places.py

```text
shore_places.py <scene> [n]   n views (6) of a scene's new shore rocks, from where visitors are (points: shore/<scene>/f.npz): the bearings that show
the most of them, at eye height and from above. Prints "e,n,u>e,n,u" lines, for near/far/views.sh and shore_preview.py
```

## tools/shore_views.py

```text
What each training view shows of the shore rocks (near_fit.py --shore), a bit a pixel: `open`, sea and sky (shore_mask.py), before which nothing may
stand; `other`, all that isn't one of the given points' surfaces: the ground before them, land behind them, rock no two photos agreed on, and a seam
of two pixels along the outlines, where rock and water mix. There the trainer sees its own drawing, so that nothing is learnt from it.
```

## tools/shore_crest.py

```text
shore_crest.py <scene> <in.splat> <out.splat> [--high 4] [--least 20] [--dry]   the crest of a far hill that lies above every photo's edge (used by
shore_rocks.py after the training) A headland is often cut off by the upper edge of the only photos that show it. The few measured places just beyond
that edge are in no photo's frame, so nothing teaches them: at Pirca Las Locitas they stayed a row of soft dark discs, two metres high along the
skyline, over rock that was sharp by then. Such discs are replaced by the trained splats right below them, turned about the photo's edge (as far above
it as they were below, and as far behind it as they were in front: the slope goes on, and each keeps its size, colour and lie). Only where something
was measured, so the outline stays the measured one. **Made up:** the rock drawn there is the rock below it.
```

## tools/shore_lone.py

```text
shore_lone.py <scene> <measured points .npz> <out.splat> --land v2 [--tone tone.npz] [--from 20] [--reach 160] [--pic out.jpg] [--dry]   (before the
sea is painted; shore_join.py --also puts them in)   small rocks in the sea that nobody measured A low rock that the swell runs over is dark and wet,
and stands alone: too small for shore_mask.py's rules (300 pixels that agree and lie 35 cm and more over the sea), and too low for shore_points.py (12
cm over it), so its photos call it water or half of it, no splats are made of it, and
shore_join.py took the old model's away with everything else that lay on the sea. The rock in the middle of the bay at Pirca Las Locitas, 3 m wide
with a gull on it, became a painted smear. The scene's sea level is the middle of the waves, and at that rock the water stood 60 cm lower in sixteen
photos. The depth maps know it, though: moving water gives each photo another depth, a rock the same one to all. So where the painted ground is sea
and no measured point is near, each photo is asked what there is unlike the water round it (its colour, against that of the water within a metre or
three), and at which of those pixels at least two other photos have the same surface. Where three photos and more, from places --apart metres from
each other, agree, there's a rock, if it's about as wide in most of them and has water all round (wet ground along a beach hasn't). Such a rock is
carved: of a block of small cubes, those stay that lie inside its outline in half of the photos and more, under a round back over its outline on the
water; the cubes' outside becomes discs in the colours of the photo that sees them best. What no photo shows, mostly the side away from them, takes
the other side's colours as in a mirror (made up). <out>_light.splat: the same of larger cubes, for phones. (Until the morning of 28 Dec 2026 each
photo's pixels were laid on what all had measured there, a metre of noise from far off: from another side than the photo's such a rock had spikes and
combs, and where one photo's outline had a wave's shadow or a cleft behind it, that became rock too: blue lace, 4 m wide, before Pirca 1 of Caleta
Ardiles. It looked right in this tool's picture, which showed the photos' own sides alone.) A rock that one photo shows, or two from quite different
sides, has no measured depth at all: the black boulder in the surf under the second Pirca Las Locitas, 4 m wide, was gone, its dark rim left on the
painted foam (28 Dec 2026). Where a photo's mask has an island of rock with water all round it and nothing is measured there, it stands where its foot
meets the sea, and is carved from that one outline (as deep as it's wide: made up); two photos place it better. Only dark rock, at least --one metres
wide (and 1/45 of its distance): wet sand and weed are darker than foam too. near/far/lost.py lists what a finished scene still lacks. In the masks
such a place becomes "can't be told", so that shore_water.py doesn't paint the rock onto the sea: it lays small rocks flat on it.
LOOK at the picture: photo, outline (yellow) and what was measured (green), and the rock as it's put in, before plain blue; two photos for each, and
then the rock from where visitors stand, 4, 14 and 30 m up. A dark patch under water isn't a rock: --leave=e,n,r. The last ones aren't rocks, and why.
```

## tools/shore_carve.py

```text
shore_carve.py <scene> <shore points .npz> <old land version> <new land version> [--pic out.jpg]
The painted ground by the sea, set right where shore_points.py's rocks take over: it may not stand before them, nor where the photos see water or sky.
Three limits for its height, each only downwards:
 - the photos' lines of sight: whatever lies between a camera and what the photo shows there (rock by its measured depth, water by where the line
   meets the sea, open sky) is air. A place counts once two photos say so.
 - under the measured rocks: the lowest of them within a metre, and a hand's breadth less, so that the ground is the dark inside that shows through a
   gap and never the front.
 - beyond a few metres from those rocks only what comes down to the sea.
 - first its own slips are mended: trenches in even ground, and thin fins, that no photo measured.
 - what comes down to the sea's level becomes water (roughness 255): shore_water.py paints it.
 - low ground beside the water that no photo measured rises from it gently, like a beach, instead of standing there as a wall.
 - the one step upwards: where a measured beach ends in the wash of the waves, which can't be measured, the ground goes on down at the beach's own
   slope to the sea, and lies under the beach itself where it was painted as sea (foreshore()). Everything beyond the shore's reach stays as it is.
   The new version's other files are links to the old one's.
```

## tools/shore_water.py

```text
shore_water.py <scene> <land version> [--tone tone.npz] [--gains f] [--reach 450] [--most 12] [--pic out.jpg]
Paints the sea near a site anew, on the version's own ground (shore_carve.py), from as few photos as will do: no two photos show the same wave, and
surf put together from dozens of them (surround_paint.py) came out as patches with grey seams. A photo may paint where shore_mask.py says it shows
water, or a rock so low that it lies flat in the picture. Of the photos that see a stretch, those that see it from a visitor's side and finely count;
a few are chosen so that each paints a wide stretch; their joins are blended by scales (broad tones over many metres, single waves over a few). What
no photo saw is filled with pieces of sea from beside it (made up, then, but at their true size). From above the sea looks the same as from the
ground: both pictures get it. The wet slope of a beach that shore_carve.py led down to the sea (its `ramp`) is painted along with it, from the same
photos: gravel or foam, whatever they show there. Nobody is painted: where someone stood or swam in a photo it paints nothing (shore_people.py's boxes
and sea_people.py's; two people at the water's edge lay in the sea off Pirca Las Locitas). Where there is no sea at all it only gives steep painted
ground behind the new splats its broad colours (--under, --rock): what shows through a gap in them is plain rock colour then, not a picture pulled
into streaks.
```

## tools/sea_hue.py

```text
sea_hue.py <land name> <land name to take it from> [--dry] [--pic before_after.jpg] [--most 1.4]
The far sea's colour in the painted ground (env2/app/<name>_land, _above and their small copies), brought to that of another version of the same
place, normally the live one: broad colours only, by bearing and distance; the waves and the glitter stay. Why: far water has no measurable points, so
its colour is a mean over photos whose exposures were levelled on the land. With a second flight at another hour in it, the sea round Ña Maria came
out a seventh too green and a tenth too blue: cyan under a sky that had stayed the same (29 Dec 2026). Writes the pictures as new files (they are
often links to another version's). Run it before the `ground` step copies them.
```

## tools/shore_foam.py

```text
shore_foam.py <scene> <land version> [--pic f.jpg] [--least 40] [--reach 200] [--level 234]
Surf that burnt out in the photos. shore_water.py paints the sea from few photos, taken low over the water: at Aguada Panucillo their surf is pure
white, 750 m2 of it, and lay on the sea like cut-out paper (28 Dec 2026). A photo taken from above, exposed for the ground, shows the same kind of
surf with its creases. Where the painted sea is flat white in patches wider than half a metre, that relief is laid in: the outline of the foam stays
what the photo showed, the creases inside are real foam from another photo of the same scene (of a neighbouring one where it has none:
env2/foam_sample.npz, --save), in an arrangement of their own (made up, say so). Pieces of it are blended on a grid of triangles, each from a random
spot of the foam (Heitz and Neyret's way: no seams, no repeats). Pale even water (--pale, --even) is treated like burnt-out water and keeps its own
tone. Nothing happens when less than --least m2 are flat white, or no photo shows foam from above that isn't burnt out. Changes
<site>_land_<version>_land.webp, _above.webp and their _4k in place; 10 s, 2 GB.
```

## tools/sea_people.py

```text
sea_people.py <scene> [--pic out.jpg] [--dry]   swimmers, divers and their floats in the photos' water, so that shore_water.py doesn't paint them into
the sea (two swam off Pirca del Rubio Mugre, live until 28 Dec 2026)
shore_people.py knows only who stands on measured ground. On open water skin and orange cloth are the only things redder than green and blue: small
spots of that, 0.2 to 3 m long at the sea's level, with water all round them. What lies at the same place in most of the photos that show it is no
swimmer but a buoy, or a rock with weed: it stays. Writes env2/<scene>/sea_people.json, {photo: [["swimmer", score, x0, y0, x1, y1, metres away,
number], ...]} in pixels of the depth maps, with half a metre round each (more, and no photo is left to paint the place: a smooth pale patch), and the
same place in the photo before and after if nobody was found near it there. LOOK at the picture. 10-30 s, light.
```

## tools/shore_join.py

```text
shore_join.py <scene> <live.splat> <shore.splat> <shore points .npz> <land version> <out.splat>
Puts the trained shore rocks (near_fit.py --shore) into a scene. Out goes what the live scene had there, beyond the ground it draws well
(shore_pick.py's zone): scattered pale splats of the old model, and those that lie on the sea, which is painted now (shore_water.py). In come the new
ones, but none that hangs away from the measured rock, nor small lone pieces in the air. Where both meet, a metre has both. How near two splats must
be to belong to one piece goes by how far apart they were given there: with 90 cm everywhere, the phone's version, whose splats are 1.3 m apart at 350
m, lost every rock beyond 270 m (each splat was a piece by itself).
```

## tools/stamp_lib.py

```text
stamp_lib.py   finished splats copied onto what no photo teaches (used by shore_stamp.py)
Such a patch is closed by made-up points, but no photo teaches its splats any detail: they stay as large as they were given, and the patch is a smooth
smear in sharp ground. So after the training finished splats are copied onto it, a piece at a time
(stitch() below), as seen from straight in front of it: from right beside it, or, where nothing good is beside it, from the scene's best measured rock
or ground, turned to face the same way. A piece is moved onto the patch's own surface with its relief; the patch keeps its own colours but for what is
finer than a metre (on the ground: than 12 cm, where the painted ground shows it), in its own light. No plants. The old discs stay a little beneath,
in the copies' colours, so that nothing is open between the copies. All versions of a scene (computer's, phone's) get the same pieces from the same
places. Made up, like the patch itself.
```

## tools/shore_hidden.py

```text
shore_hidden.py <scene> <points.npz> <out.npz> --land <version> --into in.splat out.splat [--also in_light.splat out_light.splat] [--from 12] [--to
110] [--outside] [--alone] [--pic f.jpg] Hollows that no photo shows and a visitor does. The camera of the site goes higher than the drone did on its
low rounds (at the Cactus: 48 of 51 photos from under 6 m, visitors up to 25 m), so a visitor looks into what lies behind every hump. There is no
splat there; the painted sheet shows, and as no photo painted it, it is a smooth brown smear in the middle of sharp ground (the Cactus, 29 Dec 2026:
60 and 80 m out, seen from 6 m up). This finds such places by looking from where visitors stand (near_keep.stands), lays small plain discs on the
painted sheet there, in its colours, joined to the height of the ground at the rim, and adds them to the points as made up ("v" 0). Then

    shore_stamp.py <scene> <out points> <out.splat> <stamped.splat> --also <out_light.splat> <its stamped> --land <version>

copies measured ground from beside them onto them, as with everything no photo shows. far_ground.py does both in `stamp` (shore.hidden: options of
this; null: not done). INVENTED ground: say so (it prints the square metres). Only level ground up to a slope of --steep; never water; not what a
photo saw from high enough (its pixels less than --coarse metres long on the ground: a drone 2 m over a plain paints it 80 m away with pixels of 1.3
m); not the cracks (--least m2, and --size: pixels of 1600 x 900 in some visitor's picture). --alone: for a scene that was stamped already: only the
new places are marked as made up.
HOLLOWS only, since 30 Dec 2026: ground with splats behind it, farther out on the same line. Where the splats end the painted plain begins, and that
is a photo's own picture: at El aguilucho 5,400 m2 of it, 75 to 110 m out, had been covered with bare gravel, a smooth brown band across a slope that
is full of bushes in every photo and in the paint under it. No check had said so (all of them ask whether there are splats, and how sharp); it showed
at eye height, live beside new. --outside lays it there too: LOOK at both, at eye height and from high up (lookp.sh; an L before the view shows the
painted ground alone).
```

## tools/shore_stamp.py

```text
shore_stamp.py <scene> <points.npz> <joined.splat> <out.splat> [--also <lighter.splat> <its out>] [--near 34] [--reach 130] [--only e,n,r] [--pic
folder] What no photo shows on the shore (behind a rock, on a hilltop, a slope that faces away) got made-up points from shore_close.py, and the
training leaves those as they were given: large soft discs, a smooth smear beside sharp measured ground; steep ones were smooth columns. Here finished
splats are copied onto them, a piece at a time (stamp_lib.py): the ground as seen from high above, tile by tile; what is steep as seen from in front
of it, for each of eight directions it may face. From right beside the patch, or from the scene's best measured ground and rock faces. The patch keeps
its own broad colours, which came from the photos where they show the place at all, and what the painted ground (its picture for high views, from the
photos too) shows there down to a hand's width: bushes, a road's edge. Only finer detail is new. Smooth ground (a dirt road) is only copied where the
patch is as bright. Out to --reach metres from the middle: farther out a disc is smaller than a visitor's pixel. Runs on the joined scene
(shore_join.py): there the near ground's sharp splats are beside the patch too, and a patch may grow into the near ground's own smeared edge (3 m at
most). --near: up to where the splats themselves tell where the near ground is; nothing is copied from there: its splats are ten times as dense, and
the patches took half a million more than they need. Both versions get the same pieces. Made up, like the points.
```

## tools/shore_spare.py

```text
shore_spare.py <scene> <live.splat> <joined.splat> <near_better.npz> <out.splat> [--also <live phone>,<joined phone>,<out phone>] [--dense 40] [--grow
1] [--pic map.jpg] Beside the near ground, the shore step takes the old model out and puts splats eight centimetres apart in. Where the old one was
solid and nearer to the photos (near_better.py <scene> <live> <joined> near/<site>/t <near_better.npz>
--take all), it comes back here, and the new ones there go. At the second Pirca Las Locitas the near ground could be made anew out to 18 m only, and
behind the pirca a band of sharp rocks had become smears, 86 m2 of it (27 Dec 2026). Where the old one is thin or empty the new one stays, however
smeared: near_better.py draws no painted ground, and an empty place is as grey as a rock.
```

## tools/shore_strings.py

```text
shore_strings.py <scene>=<version> ...   strings and flat sheets of evenly coloured splats over the water, longest lonely one first: filler that
closed a surf rock's hidden side along one line of sight. 10 s a scene, under 1 GB Ordinary dark rocks are listed too: look at each from 20 m up on
the page before believing it. "of it alone" = metres of it with nothing else within 60 cm. The horn at Pircas de Amaro (live v4) shows as 8.2 m alone,
.9 m wide. Pircas de Amaro, 28 Dec 2026.
```

## near/far/standing.py

```text
standing.py <scene> ...   which finds of env2/<scene>/people.json stand at one place in all photos that look there: parked cars (and false finds), by
place; and whether the scene's "nobody" list was applied
```

## near/far/lost.py

```text
lost.py <scene> <file.splat> [out.jpg] [--least 60] [--from 18] [--reach 200] [--most 24]   rocks in the sea that the photos show and the scene
hasn't: islands of land in the shore masks (water all round them) that the splats don't cover, drawn from the photo's own place. Where each stands:
its foot at the water line, on the sea's plane. Such a rock was seen by two photos from different sides, or by one: no depth, so neither
shore_points.py nor shore_lone.py (three photos) made it, and shore_water.py doesn't paint it either (a dark rim, foam in its middle).
```

## near/far/lone_mix.py

```text
lone_mix.py <scene> <out.splat> [--near 45] [--leave=e,n,r[;…]]   the small rocks of shore_lone.py for a computer's file: in full near the middle, the
phone's coarser cubes beyond --near metres (24 m past the visitors' circle, if not given: farther off a cube of 6 cm is one pixel). They go into a
finished file with lone_swap.py: thinning leaves them full of little holes (Pirca 1 of Caleta Ardiles: 13 of 18 rocks, 74 to 88 % closed;
near/far/lonefull.py measures it)
```

## near/far/lone_swap.py

```text
lone_swap.py <file.splat> <old lone.splat>[,<another>…] <new lone.splat | -> <out.splat> [--most 2440000] [--whole shore/<scene>/_s.splat]   the small
rocks of shore_lone.py in a finished file exchanged for others: the old ones are known by their places (refitting leaves those as they are). In a
thinned file many were merged into others, somewhere between: with --whole (the file it was thinned from) those go too that lie within 12 cm of an old
one and are in no other place of the whole
```

## near/far/lonefoam.py

```text
lonefoam.py <scene> [--over 22] [--within .12] [--dry] <file.splat> ...   surf that lies on the small rocks in the sea. Where the near ground's own
model had only surf, its white discs stay where they were when shore_lone.py puts a rock there, and cross it as white stripes. Out go those within
--within metres of a rock's surface (or inside it) that are lighter than the rock beside them by more than --over. The rocks are those of
shore/<scene>/lone.splat and lone_light.splat, known by their places. Pirca del Rubio Mugre, the rock 20 m off the beach (-14,25)
```

## near/far/lonefull.py

```text
lonefull.py <scene> <land version> <thinned.splat>[,<another>…] [--least .9]   do the small rocks in the sea (shore/<scene>/lone.splat) still cover
what's behind them after the thinning? Each rock drawn alone from where visitors stand (4, 14 and 30 m up, three bearings): how much of its whole
shape is closed, whole and thinned. Prints the ones with holes
```

## near/far/lonelook.py

```text
lonelook.py <site> <scene> <live painted land> <live splats> <new land> <new splats> <out.jpg> [--at=e,n[;e,n…]] [--first 0] [--n 8] [--query
'blur=aa&lod=6000000'] Every small rock that shore_lone.py put into the sea, from the nearest place a visitor's camera can take, a crop of 6 m round
it: live beside new. Ragged edges, tails, blue: shows only from there, not from farther off.
```

## near/far/lumps.py

```text
lumps.py <scene> <new version> [--firm .15] [--most 40] [--save f.npy]   lone lumps in the measured points (f.npz) that are mostly filled in:
shore_close.py builds a body round a scrap of rock at the edge of a photo, and it stands on open ground like a ball (Pirca del chango Amaro, on the
road, 23 of 1,280 points measured). Which: place, size, height over the ground, share measured
```

## near/far/ownhue.py

```text
ownhue.py <scene> <e,n,r[;e,n,r]> [--over .15] [--dry] <file.splat> ...   a rock that one photo caught at its edge: its made-up parts (f.npz, not
`firm`) took the colour of the pale road behind it (shore_close.py takes the nearest measured colour, whatever that lies on). Those splats get the
colour of the rock's own measured ones, the nearest eight mixed at random. Pirca del chango Amaro, a black boulder by the road 37 m to the west with a
white side
```

## near/far/pale.py

```text
pale.py <scene> <file.splat> <points.npz>[,more.npz] <out.splat> --at=e,n,r[;e,n,r] [--also light.splat out_light.splat]   a white blob at a place you
have found: its splats take the colour measured there Behind a plant, or on the far side of what photos saw only from above, nothing in the training
holds a splat's colour back, and some went pure white (Aguada Panucillo, 28 Dec 2026: half a metre of white on a green cushion plant 20 m away).
Within r metres of the place, whatever is lighter than nine tenths of the measured points there gets the colour of the measured point nearest to it.
Only by hand: looked for in visitors' views by itself (lighter than all that was measured within 60 cm), it found sunlit pale stones near the middle,
27 places, and tinted them pink and blue.
```

## near/far/unpuff.py

```text
unpuff.py <scene> <points.npz> --box=e0,e1,n0,n1,z0 <file.splat> <out.splat> [<light.splat> <out_light.splat>] [--wide .08] [--over -.02]   soft round
puffs on a ridge against the sky, set down onto it Splats wider than --wide at the edge of a plateau whose top only one or two photos show stood 10 to
25 cm over the measured rock: from below, brownish balls on the skyline (Aguada Panucillo, 28 Dec 2026: 60 splats). In the box they are lowered to 8
cm under the highest point given within 45 cm, and shrunk to .6. By hand, for a ridge where you have seen them
```

## near/far/unface.py

```text
unface.py <scene> <ground the shore was carved from> <new version> --at "e,n,r[;e,n,r…]" [--dry] [--pic out.jpg] <file.splat> ...
Takes away an invented rock face that shore_close.py hung under the edge of measured ground, down to an older painted ground with a trench in it
(behind the houses at Pirca 1 of Caleta Ardiles: the ground had been put right after the points were made; from high up, a dark jagged line). Filled
points (f.npz, not `firm`) under the ground's own height go, with the splats made from them (whole and thinned files, named at the end), and the new
version's painted ground comes up again there, to just under the splats that stay, in the colours it had before.
```

## near/far/cutbox.py

```text
cutbox.py <in.splat> <out.splat> "<e0,e1,n0,n1,u0,u1>" ["<another box>" ...] --scene <scene> [--dry]   takes every splat whose middle lies in one of
the boxes (site metres: east, north, up) out of a finished file. For scraps that hide behind something small and far (a road sign's edge laid down
behind the hut it stands in front of): no photo sees them there, so the training never corrects them. LOOK at the place in the page before and after,
and do the phone's file too. In and out may be the same file: the old one is kept beside it as .before_cutbox
```

## near/far/out_of.py

```text
out_of.py <scene> <in.splat> <out.splat> --in "e,n;e,n;..." [--below z] [--above z]    splats inside an outline (metres east, north) and under or over
a height go: what was laid on painted ground that has since been put elsewhere (land_drop.py)
--not-in <file>: what that file has as well stays (what was brought back from the live version); --keep "B>R+30": what looks like that stays too (R,
G, B, L the brightness, 0 to 255); --only "L>158": nothing but such splats go; --edges 5: a splat with a dark one (L<128) so many centimetres off
stays, the sunlit upper side of a rail (all of Las Pircas' hut and gates, 29 Dec 2026). Several outlines: joined with /. LOOK afterwards.
```

## near/far/hanging.py

```text
hanging.py <scene> <file.splat> <land version> [out.jpg] [--take <new.splat>] [--least .04] [--from 18]     things that hang in the air, as a visitor
sees them: a palm's crown over the sea, scraps of a white wall over a roof Seen from nine places where a visitor can stand (the middle, eight on the
circle the camera keeps to), at eye height and from higher up, all round: a piece of splats with nothing under it but what is much farther off (or the
sky) isn't held up by anything. Two causes at Las Pircas (29 Dec 2026): the mask had taken a grey shed for the sea, so only the palm behind it was
taught; a white house was land in two photos and sky in two others, and the training faded it but for three puffs. And leftovers of the near ground
over the roofs behind it, which sky_scraps.py can't know: what the photos show there isn't sky, but the next roof.
Listed: the size in square degrees (a thing 5 m wide and 2 m high, 150 m off, is 1.5), where it is, from how many of the places it hangs, and what the
photos say there:
  SCRAP  three photos or more look through it at what lies farther off, none or few measured anything there, and drawn from the places of those photos
         the scene is more like them without it: a leftover. --take <new.splat> writes the file without them
  THIN   the photos look through it, but they show it: a rail, a twig, too thin to be measured. It stays
  REAL   the photos measured it: what holds it up is missing. LOOK (near/far/seen.py <scene> " e,n,u"); one photo is enough to make it
         (near/far/village_02.sh). Many are no fault: a roof's edge, a branch
  ?      the photos say too little
Processor only: half a minute and 4 GB for eight million splats.
```

## near/far/veil.py

```text
veil.py <scene> <file.splat> <land version> [out.jpg] [--take <new.splat>] [--also <in.splat> <out.splat> ...] [--to 45] [--worse 1.5] [--photos 36]
sheets between the rails of a gate, the posts of a fence, the twigs of a bush Comparing photos gives the gaps of anything thin the distance of the
thing itself: the road seen through a gate is measured at the gate, and the training makes it solid there. From the photos' own places nobody sees
that, for the sheet has the colours of what lies behind it. A visitor stands lower, and there is road-coloured cloth hanging between the posts, or a
grey veil before a car (Las Pircas, three gates, 29 Dec 2026).
The photos know: looked at from the other side of the gap, most of them measured what lies behind. A splat counts as a veil when three photos and more
look through it, half as many again as measured something at its place, AND taking it out makes no photo's picture worse (drawn from the photos'
places with it and without). A rail is looked through as well, but without it the photos are missed by a lot, so it stays. So does what has nothing
behind it, for that would leave a hole.
Listed: every veil larger than a hand, where it is, how many splats, and by how many grey levels the photos are missed more (+) or less (-) without
it. LOOK at out.jpg: a photo, then what a visitor sees there before and after. Rails must still be there.
--take writes the file without them; --also does the same in other files of the scene (the phone's, the thinned ones), by the same places. Processor
only: about a minute and 5 GB for eight million splats.
```

## near/far/take.py

```text
take.py <scene> <from.splat> <into.splat> <out.splat> --in "e,n;e,n;..." [--above z] [--below z]     everything inside an outline (metres east, north)
and between two heights out of one file into another, whose own splats there go For thin things that are right in the live version and torn in the new
one: a gate of poles, a sign, a fence. (shore_spare.py brings back only what is solid: a gate isn't, and was left out. Las Pircas, 29 Dec 2026.)
Several outlines: joined with /.
```

## near/far/facade.py

```text
facade.py <scene> <in.splat> <out.splat> --wall "e,n;e,n@low,high" ... [--also <in> <out>[@step] ...] [--pic out.jpg] [--dry]     a flat wall of a
house, laid out of the photos' own pictures Measuring by comparing photos fails on a wall that stands behind a gate, a person or a boat, and the
training then leaves it open or hangs scraps before it (the hut at Las Pircas, 29 Dec 2026). But a wall is flat: once its line on the plan is known
(draw the splats from above), each photo that looks at it can be laid onto the plane, leaving out what stands in front of it in that photo (its
measured distance is smaller), people and sky. What the best photos agree on becomes one layer of splats, `--step` apart.
--wall: its two ends as someone who stands before it sees them, left end first; heights in metres (absolute); more corners after the heights make an
outline in the wall's own metres (counted from its left end and FROM ITS FOOT, not absolute), "@0,2.9|0,0;7,0;7,2.1;5.2,3;3.5,2.2;1.8,3;0,2.2". Splats
of the file within --thick of the wall go where the new ones come.
--floor: an outline on the plan, "e,n;e,n;..." : level or evenly sloping ground, laid the same way on the plane the measured points there make (or
"...@z", or "...@z;slope east;slope north"), and only where the file has nothing (behind a parked car, at the foot of a wall; what is there stays).
--sheet: the same for a roof or a road that is there but wrong (gravel copied onto what the photos show burnt white): unmeasured spots are taken too
where the photo is burnt white ("free:" before the outline: whatever was measured there), the file's own splats within --deep of the plane go, and
what no photo shows gets the nearest colour (made up). "keep:" before it: nothing goes, the sheet only closes what lies over it from below (a roof
that is right but lets light through: its plane a few centimetres lower). "plain=240,238,236:" (blue, green, red) before it: this colour, for a side
no photo looks at (made up). A brightness of its own for one of them: "...*1.12,1.12,1.13" at its end.
--fill also carries the boards on upwards where the eaves hide the wall (made up); --behind "<roof as for --sheet>" ...: from photos that look over
the roof the wall's top is not taken (they show the roof there). Lay the roof first: --sheet clears --deep around its plane, the walls' tops too.
--also: other files of the scene (the phone's with its own step). REAL: the picture and the wall's place. LOOK at the picture: the wall from the
photos | how many photos show each spot (black: none, stays empty) | what the file had there.
```

## near/far/topview.py

```text
topview.py <scene> <out.jpg> <e0,n0,e1,n1> <pixels a metre> <a.splat> ...     splat files straight from above, with a line every 2 m (the numbers are
metres east and north) Magenta: nothing there. Z=<lowest>,<highest>: only what lies between these heights (Z=-1.2,1 shows the ground's holes round a
house without its roof). For outlines on the plan (facade.py, out_of.py, take.py) and to see where a wall runs.
```

## near/far/cropcmp.py

```text
cropcmp.py <scene> <out.jpg> " e,n,u" <metres> <photo digits>,... <a.splat> ...     one thing, cut out of each photo and of each splat file drawn from
that photo's own place (one row a photo): is it where and as the photo shows it? <metres>: half the width of the cut-out, at the thing. Which photos
see it: seen.py. Magenta: the file has nothing there. W=560: pixels wide. AT="x,y;x,y": shares of the cut-out; prints the place (east, north, up) of
what each file draws there, and how much of it is covered (with that the hut's walls at Las Pircas turned out 45 cm too low, 30 Dec 2026). A splat
drawing without painted ground and sky: nothing about colours or softness as the page has them (lookp.sh).
```

## near/far/hut_02.sh

```text
hut_02.sh <in> <in of the phone> <out> <out of the phone> [<cap full,phone>]     the hut, the road and the car beside it, the boat under its
tarpaulin, the two gates and the yard behind, at Las Pircas: 29 Dec 2026, n1.
  What was wrong: the photos are burnt white on the hut's tin roof and the road, so nothing was measured there, and the near-ground step laid copied
  gravel on both, on the roof as a lid across the valley between its two ridges; a gate, the boat and a person stand before the wall, so the training
  hung
  scraps between them; the open gates were filled with cloths of the road's colour; and behind the hut and the orange house, where no photo looks, a
  slope of false ground led from the roofs' edges down to the plain.
  1. From the live version (v2), where the photos fit it better: the front roof, gate, tarpaulin, the boat inside the pirca, the strut of the shed
  (shore/pirca2-02-c3/back_sel2.npz: near_better.py --take all of v2 against _s.splat, the places 1, 2, 6 and 8, at 1 without the ground, whose new
  splats are
     far better, and the whole tarpaulin); the standing gate by take.py, for shore_spare.py brings back only what is solid; the parked car (the new
     one had lost its bonnet and everything under the bumper).
  2. Scraps before the hut's walls out: all that isn't the live version's or green (bushes at the wall's foot). The gravel lid and the false slope
  behind out.
  3. The three walls that photos see laid out of the photos' own pictures (facade.py), with their windows, up to the roof; the west slope of the rear
  roof and the valley between as --sheet free: (what was measured there is wrong). Behind the boat, where hardly a photo sees the wall, boards from
  beside
     it, and right under the eaves boards carried on upwards: made up. The shaded side of the tarpaulin, open at the bottom in both versions, is as
     good as flat (measured: one line from 19.5,-5 to 22.2,-6.9 at every height) and is laid like a wall. The strip of ground at the foot of the south
     wall
     with --floor. The road round the car with --sheet: it is level to 2 cm; the shade under the car is made up.
  4. The yard between hut, houses and road from photos 0604 and 0602 (one_splats.py; distances env2/pirca2-02-c3/one_yard: measured, between them a
  depth model's): fence posts, rocks, bushes, planks.
  5. The pale cloths between the posts of the gates out; the sunlit edges of the rails stay.
  6. What else hangs between rails and posts: veil.py.
Works on the unthinned files and on the thinned ones alike.
one_yard was made so: FIRST=1 bash tools/mono_piece.sh pirca2-02-c3 0604 0.55,0.24,1.0,0.50 yard (0602: 0.68,0.24,1.0,0.50); tools/uvp.sh
tools/one_depth.py pirca2-02-c3 --photo 0604 --mono env2/pirca2-02-c3/mono/DJI_0604_yard.npz --over shore/pirca2-02-c3/_s_before_hut.splat --high
stereo_full --out one_yard --pic a.jpg
```

## near/far/back.py

```text
back.py <scene> <live.splat> <file.splat>[,<out.splat>] [--leave] [--light] [--dry]
Puts back what a step took out of ground that has to stay as it is: the splats of env2/<scene>/headland.npz (made from single photos, approved by the
owner) which the live file has and <file> hasn't. Told apart by their bytes: nothing else is touched. --leave: only where shore_pick.py leaves the
ground as it is (after shore_join.py: elsewhere new splats have taken their place).
(28 Dec 2026, Aguada Panucillo: near_comb.py had taken 92,000 of them for needles. It leaves them alone since then.)
```

## near/far/shore1.sh

```text
[GROUND=g2] shore1.sh <scene> <near trial, or -> <shore trial> <out folder> [from=points] [to=thin]   (GROUND: a painted ground made anew by
ground_again.sh, with near_sink.py and near_middle.py done on it)   the shore step on top of a near ground that isn't live yet (near_ground.py's
trial), then the pictures of batch.sh, then the pits of the near ground
```

## near/far/rest.sh

```text
rest.sh <near trial> <shore trial> <out folder> <scene> ...   once people.jpg was looked at: the near ground's second half, unthinned (near_ground.py
--whole), then the shore on top of it with its pictures (shore1.sh), one scene after the other. Goes on with the next when one fails
```

## near/far/batch.sh

```text
batch.sh <out folder> <trial version> <scene> ...   the shore step for several scenes, one after the other (FROM=views: only from there on), then six
pictures of each from where the app lets a visitor be, live left and new right: w_<scene>.jpg, and the phone's version, w_<scene>_light.jpg (trial app
on 3060). Goes on when one fails.
```

## near/far/previews.sh

```text
previews.sh <trial version> <scene> ...   the shore step up to its preview for several scenes, one after the other: people.jpg and preview.jpg to look
at before any training. Goes on when one fails. FROM=points: starts there
```

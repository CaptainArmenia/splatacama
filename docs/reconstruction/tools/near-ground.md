# The near ground

Chapter 5. `near_ground.py` runs them in order. Each tool in its own words, taken from the tool itself by `tools/tool_docs.py`. Paths are relative to the pipeline folder.

## tools/near_ground.py

```text
near_ground.py <scene> --new v3 [--from depths] [--to check] [--looked] [--dry] [--live v2] [--land v2] [--app ~/repos/splatacama-cliff]
The near-ground repair of December 2026 (well, pit, Pirca 3 of Caleta Ardiles) for any scene, as one run: ground, plants, walls and rocks within some
31 m measured in the photos and trained again without needles, put into the scene as it is live. SCENE_PLAYBOOK.md says why each step is there. Run it
with tools/uvp.sh, from the pipeline's folder. Every heavy step goes alone, through tools/capped.sh, and waits for its turn.

  depths  each photo's depth, near ground included (tools/near_stereo.sh; 10 to 15 s a photo)
  points  the surfaces measured in at least 4 photos (s3), and in 2 (s1); how far out they cover the ground decides --radius
  fill    the holes between them closed (f5), more points on plants (pl); hollows found are named: put real ones (pit, well, ravine) into the scene's
          settings
  tone    the photos evened out against each other, at the level of the live scene
  views   the training set at full size, without people and cars; STOPS here for you to look at people.jpg (go on with --looked)
  fit     the full version, then the lighter one from fewer, larger discs; the same for each patch
  join    strips no photo sees closed (near_unseen.py), put into the live scene, straws combed out beyond it, people's ghosts out, brought down to
          what a phone or computer can draw by what visitors see, small gaps closed
  ground  the painted ground lowered under it and repainted from it, hollows' gaps lined dark
  around  THE SURROUNDINGS, for every scene: its hills, cliffs, slopes and far rocks as splats, by tools/far_ground.py. It measures them, draws a
          preview and STOPS for you to look; the command it prints does the rest: training, joining,
          thinning, the app's files, all checks. Until then the near ground stands unthinned under the name <new>w. Leave it out only with a reason:
          --near-only "their far hills are splats already"
  pack    the app's fast-loading files        app  into a local app (--app), to look at        check  numbers and pictures, live above new
          (tools/scene_check.py); what is left where people stood

Work goes to near/<site>/. A scene's own settings are in scenes.json, "near": only what differs from what this file does by itself (DEFAULTS below).
`--dry` prints the commands and runs none. What the finished scenes used is recorded there too: start a similar one from those.
```

## tools/near_stereo.sh

```text
near_stereo.sh <scene>:<metres> ...   depths of the photos taken within that many metres of the scene's centre, the site itself included (--min-range
0), at half the photos' size, into env2/<scene>/near_a. Photos already measured are left. For near_seeds.py. Waits its turn if another heavy run is
going; stopped for memory (tools/capped.sh), it goes on a minute later with the photos that are left, as often as each try brings some more. 40 photos
at a time, so that what someone waits for (FIRST=1) gets in between; it queues like near/far/wait.sh. Ends with an error if any photo has no depth: Ña
María's trial (26 Dec 2026) was made from 24 of 102 photos, unnoticed.
```

## tools/near_sky.py

```text
near_sky.py: the near ground's depth maps (env2/<scene>/near_a) without what they show in open sky. In a sky without clouds the measuring carries the
depth of an outline on, and every photo agrees, white against white: at Ña María (26 Dec 2026) that gave thousands of "measured" points in the air,
and white puffs stood behind the rocks. The sky comes from surround_open.py (env2/<scene>/open.npz); a scene without that file stays as it is.
```

## tools/near_seeds.py

```text
near_seeds.py <scene> <out.npz> [--reach 28] [--fine .016] [--fine-to 5] [--slope .0022] [--gains <scene dir>/gains.json] [--mid e,n]
The site's surfaces as measured in its photos (tools/near_stereo.sh), as starting points for a training: a pixel counts where the depth has no step
and at least three other photos' depths agree to 0.5%; then one averaged point (and colour, exposure evened out) per cube, whose side grows from
--fine near the middle by --slope a metre. p: metres east, north, up of the scene's centre; k: colours; n: the surface's direction; c: how many
measurements.
The cubes are averaged in parts (--parts): 69 million measurements at once took 19 GB (Pirca del Rubio Mugre, 27 Dec 2026); in parts it's 7 to 8, the
same points to the last bit.
```

## tools/near_fill.py

```text
near_fill.py <scene> <strict.npz> <loose.npz> <out.npz> [--reach 32] [--mid e,n] [--fine .024 --fine-to 5 --slope .0016] [--span 2.5] [--gains <scene
dir>/gains.json] Closes the holes between near_seeds.py's measured points, before a training. First with looser measurements (near_seeds.py --agree 1)
where there is no strict one near; then with ground drawn on smoothly from the measured ground round each hole (at most --span metres from it, farther
only where the photos' own depth confirms the height; not at steps and rims). A drawn point stays only if no two photos look through it to something
farther away; its colour is what the photos show there
(the training goes on from that). Points no photo sees are kept only right beside measured ones.
By the sea (env2/<scene>/shore_mask, shore_rocks.py's step `mask`): what a photo shows as water confirms no height, gives no colour, and a drawn point
may not stand before it. It goes down until fewer than three photos see water behind it, or no more than twice as many as measured the ground there;
at the sea's level it goes. Without that, waves that ran up the beach at Pirca Las Locitas became a ragged grey fringe over the water, a metre and a
half too high: a photo's own depth, however unsure, is there for moving water too, and two photos in a row agree.
```

## tools/near_plants.py

```text
near_plants.py <scene> <points.npz> <out.npz> [--reach 14] [--mid e,n] [--fine .024] [--fine-to 5] [--slope .0016] [--gains ...] [--not ...]
More starting points where the ground is rough: plants, above all. near_seeds.py trusts a pixel only where the depth is smooth and others agree to
half a percent, so a bush gets a sixth of the points it takes to be opaque, and the training, which adds splats where there are many, never makes up
for it: the bush is see-through and blurred (Ña María's trial, 26 Dec 2026; the old model's was better). Here a pixel counts where at least --agree
other photos have a surface at about that place (1.2% and 3 cm) and no more of them look through it, away from outlines against something far behind
(there the depth has a rim of the background's colour). One point per cube as in near_seeds.py, none where <points.npz> has one already, thinned to
about --cover layers of discs.
```

## tools/near_close.py

```text
near_close.py <seeds.npz> <out.npz> [--reach 31.5] [--area 2] [--wide .7] [--rough .25] [--pic f]
Closes the small holes near_fill.py left in even ground (where a photo's faulty depth said it could look through, or no photo was sure): holes up to
--area m2 and --wide metres from their rim, whose rim is even to within --rough metres. Points go in at the height of the rim, coloured like the
nearest. Real pits and cracks have an uneven rim or are larger: they stay open.
```

## tools/near_mix.py

```text
near_mix.py <middle.npz> <wide.npz> <out.npz> --from 12 [--mid 0,0] [--plain .05,.0025] [--busy .09] [--dark .5] [--over .15] [--reach 26]
Starting points for a wide area within a budget: inside --from metres the points of the first file; beyond it those of the second (finely spaced), as
they are where the ground is busy (plants, stones, debris: the colour changes from point to point, or it is dark), and averaged over larger cubes
where it is plain sand, whose side is --plain: so much at --from, and so much more a metre.
```

## tools/near_thin.py

```text
near_thin.py <points.npz> <out.npz> <factor> [--least metres]   fewer starting points, for a lighter model (phones, headsets): the points of
near_seeds.py / near_fill.py averaged in cubes <factor> times as wide as their own spacing (at least --least), so that the surface stays closed and
near_fit.py makes the discs as much larger
```

## tools/near_join_points.py

```text
near_join_points.py <patch points.npz> <other points.npz> <out.npz> --mid=e,n --radius 17 [--apart .14] [--fine .045] [--not-within 0,0,16]
A patch's own measured points (near_seeds.py, near_fill.py) and, where it has none, those another step measured there (the shore's f.npz, 8 cm apart),
made as fine as the patch's: each with neighbours in its own plane. For slopes the near photos' depths cover only in part (Pirca Las Locitas, 27 Dec
2026: beyond 20 m only half).
```

## tools/mono_photos.sh

```text
mono_photos.sh <scene> <photo numbers, comma>   the depth model (mono_depth.py: Depth Anything 3, DA3MONO-LARGE) on whole photos, 1190 pixels wide,
into env2/<scene>/mono/<photo>.npz, for near_mono.py. Photos done already are left. 7.3 GB on the graphics chip, 1.5 s a photo: through
tools/capped.sh 10
```

## tools/near_mono.py

```text
near_mono.py <scene> <points.npz> <out.npz> --photos 0549,0550,... [--mono mono] [--radius 28] [--pic folder]
Ground and rock that a few photos show well but from places too far apart for the matching: surround_stereo.py wants three photos that agree, and a
flight round a place at eye height, a photo every 7 m from 8 m away, has two at the most, 40 degrees apart. Their depths there are noise, so nothing
was measured and the training got a hole or smears (the western foot of Ña María's rocks, 28 Dec 2026; I had already called it "seen by no photo").
Here each photo's shape comes from the depth model (mono_depth.py: LONG=1190, into env2/<scene>/<mono>/<photo>.npz). It is tied to the measured points
the photo shows (one straight line, then what is still off, smoothed over picture and depth), and then moved nearer or farther piece by piece until
the photo beside it shows the same (a sweep of up to 12 % round it, patches laid on the shape's own slope, smooth from place to place, held fast where
something is measured). Out: points where <points.npz> has none, for "near": {"also": out} (near_join_points.py puts them in after `fill`). What two
photos agree on is measured; what one shows alone has the depth model's shape.
```

## tools/near_unseen.py

```text
near_unseen.py <scene> <points.npz> <out points.npz> --into in.splat out.splat [--also in_light.splat out_light.splat] --radius 28 [--not "e,n,r;..."]
[--pic f.jpg]
               <scene> <points.npz> --look [--radius 28] [--list photos.txt]          before the training: gaps in the measured ground, and which
               photos show them Strips inside the newly trained ground where nothing was measured: the foot of a rock edge, the far side of a wall.
               **First ask whether photos show them** (--look, which near_ground.py does by itself in `fill`): along the whole western foot of Ña
               María's rocks, two to three metres wide, nothing was measured, and I took it for unseen; six photos taken from 8 m away showed it, only
               too far apart for the matching. Such places go to near_mono.py. What is left no photo shows, or only from afar. near_fill.py leaves it
               open on purpose: ground nobody photographed, drawn in smooth colours, was a smear. Now finished ground can be stamped onto it, so: this
               lays a surface from rim to rim (at most --wide metres from it; the heights of what is solid round the gap, stretched like a skin; that
               is also where the photos' lowest lines of sight pass, so nothing stands in them), with small plain discs on it in the rim's colours,
               and adds them to the points as made up ("v" 0). Then

    shore_stamp.py <scene> <out points> <out.splat> <stamped.splat> --also <out_light.splat> <its stamped> --near 0 --reach <radius>

copies finished ground and rock from right beside it onto them. near_ground.py does both in `join`, unless "near": {"unseen": null}. INVENTED ground:
say so. Pits, wells and ravines are no such gaps: --not (near.hollows). Only what is really unseen is closed: places through which photos see farther
ground however low the surface goes (a pit), those that many photos look at without a depth (a cloth, a black hollow: near_better.py's business) and
water on the painted ground (--land) stay open.
```

## tools/near_wash.py

```text
near_wash.py <scene> <points.npz | model.splat> ... [--least 3] [--times 2] [--up 3.2] [--dry] [--pic out.jpg]
Takes measured points, or splats, out of the files where the photos show water. On a beach the waves run up the wet gravel; a few photos in a row see
the same wash and agree on it, up to a metre and a half too high, and what was trained from that hung over the sea as a ragged grey fringe (Pirca Las
Locitas, December 2026: the beach falls evenly to 2.3 m under the pirca, and from there on the points rose again by a metre). A point no more than
--up metres over the sea goes if in at least --least photos its place shows water, with nothing measured in front of it, and in --times as many as
measured the ground right there (1.2% of the distance, or 12 cm). Dry pebbles hide what is behind them, so no photo ever shows water at their place.
Which pixels are water says shore_mask.py (shore_rocks.py's step `mask`). Before the gaps are closed: near_fill.py then draws the real slope into the
hole. A .splat file is for scenes trained before this was known: what hangs in the wash goes, the painted ground and sea behind it stay. Two to ten
seconds a file, by the processor.
```

## tools/near_tone.py

```text
near_tone.py <scene> <seeds.npz> <out.npz> [--gains f] [--like colours.splat] [--reach 33] [--cell .4] [--drop a,b]
Evens out the photos against each other before a near-ground training. The drone sets exposure and contrast anew for each photo, and ground looks
different from one side than from another: photos of the same spot differ by a stop and more, one gain a photo (gains.json, made for the far land)
doesn't mend it, and a training with one colour per splat then fades the ground, or shows the outline of a single photo on it. Here each photo gets a
level, a contrast, a saturation and a gentle slope over the picture, so that all show the same at the points measured in them (near_seeds.py); light
from all of them together. The common level is that of --like (the scene as it is, so that the new ground fits what lies round it), else of the gains.
Checked on places left out of the reckoning. near_tiles.py --tone uses the result. A camera squeezes light tones towards white: half a stop more moves
dark ground by half a stop and pale sand hardly. Reckoned with plain factors, pale sand went past white (the bank at Pirca Las Locitas: grey 201 in
the photo, 236 evened out, a fifth of it burnt out). So brightness is counted here in log-odds of the light, log2(l / (1 - l)): stops where it is
dark, less and less towards white, and never past it. At places left out this is as good as plain factors on dark and middling ground and better on
pale (3.6 against 4.5 grey levels there, 5.5 against 5.8 at Pozo de Agua Dulce). Files made before (without "odds") are read as they were made.
```

## tools/near_oddhue.py

```text
near_oddhue.py <scene> <file.splat> ... [--radius 32] [--large .025] [--more .18] [--dry] [--show 12]
Large dark splats inside gaps between stones that got a colour nothing round them has: olive with no blue at all, rust, deep yellow. The photos look
down on such a gap and see a few of their pixels between the stones, so any colour that gave those few the right brightness was good enough for the
training; a visitor who stands lower looks straight at them (first Ña María pirca, 29 Dec 2026: an olive patch of 15 cm at the top of the wall, 2.5 m
from the eye). A splat counts when it is larger than --large metres (its longest side), darker than 120, strongly coloured (more than half of its
brightest channel, by 30 levels or more), and more so by --more than nine in ten of the small splats within 40 cm of it, which lie on surfaces the
photos see. It keeps its brightness and takes those splats' own mean hue. Red leaves, painted walls and rust stay: there the small ones are coloured
too. In place (a file of env2/app that is live is refused); --dry only counts. Seconds.
```

## tools/near_tiles.py

```text
near_tiles.py <scene> <seeds.npz> <out dir> --radius 15 [--mid e,n] [--far 35] [--whole 18] [--share .2] [--held a,b] [--drop a,b] [--keep list]
[--gains f] [--tone near_tone.py's, better than the gains] [--most 420] [--depths near_a] A training set at the photos' full size for near_fit.py:
every photo within --far metres of the place is cut into four views, a wide photo (5280 x 2970) into six (turned pinhole cameras at the photo's own
scale, overlapping, never past the photo's edge; in the shore step, whose trainer leaves out what lies past it, right up to every edge: rims()), of
which those that look at the measured ground (near_seeds.py's points within --radius, on at least --share of the view) are kept; photos within --whole
metres go in whole at half size as well.
```

## tools/near_pick.py

```text
near_pick.py: which of a training set's views to keep where there are more than memory holds (near_tiles.py --most N).

The trainer keeps all views in memory, some 20 MB each: 180 photos make 830 views and 20 GB (Pirca del Chango Amaro), the two flights over Ña María
together some 1,300. Many of them show the same ground from nearly the same place. One after the other the view is taken that adds most: a surface
point counts for it by how sharply it shows it, against the sharpest of all views that do (what stands before it hides it: the photo's own depth), and
less the more chosen views show the point already; from a side it hasn't been seen from yet (eight of them) it counts half as much again. So every
place keeps its sharpest views and as many sides as there are. Pirca del Chango Amaro, 420 of 835 views: every point keeps a view at least three
quarters as sharp as its sharpest, 86% two (of 88% that have two), and is in 35 views (of 85). With sharp=1.5, less=1.3 a quarter of the points lost
their sharpest view to wide ones that show much at half the size.
```

## tools/near_eyes.py

```text
near_eyes.py <scene> <seeds.npz> <tiles dir> [--splats live.splat] [--land v2] [--radius 32] [--mid e,n] [--n 48] [--size 1200x900]
Adds the views visitors have to a training set (near_tiles.py's), for near_fit.py: no photo looks at a cliff from the beach below it, or at the foot
of a wall from a path, so there nothing kept the splats together, and one saw through rock that was measured. These views have no picture. The
training uses them for one thing only: where the given points say there is a surface, nothing behind it may shine through. From the places the app
lets a visitor's camera be (near_keep.stands, its own rule) those that between them see most of the given points, each point a few times. Eight more
are kept out of the training, to measure what still shines through.
```

## tools/near_people.py

```text
near_people.py <tiles dir> [--score .5]   the views of near_tiles.py with a person, an animal or a vehicle in them (COCO detector), written to <tiles
dir>/people.txt with a sheet of what was found (people.jpg); near_fit.py leaves those views out. Run through tools/capped.sh with the environment of
_publish/detect.py (torch, torchvision).
```

## tools/near_people_far.py

```text
near_people_far.py <scene> <tiles dir> --radius 28 [--land v2] [--more 3]
Takes out of <tiles dir>/people.txt whoever stands outside the ground that is made anew (--radius of the middle, and --more metres): the training
leaves out every view named in it, and at Pirca del chango Amaro those were 120 of them, for the cars of a village and two people on the beach far
behind. Where someone stands: the line of sight through the foot of the box, followed to the painted ground. people_found.txt keeps the whole list.
```

## tools/near_nobody.py

```text
near_nobody.py <scene> <tiles dir> [<tiles dir> ...]   where people, animals and vehicles are in each whole photo, from what near_people.py found in
the views cut from it (people.txt, once it was looked at) -> env2/<scene>/near_people.json.
near_sky.py then hides those places in the photos' depths, so that nobody is measured. Someone who stood still in five photos agrees with himself like
a rock: at Pircas de Amaro two people became 9,000 measured points and two pale figures, and the training, which keeps what was measured solid, kept
them. The rock behind them is measured by the photos in which they stood elsewhere. Missed in a photo but there in the one before or after: the same
place is hidden in it, too. The file is only written if the list is another than before: near_ground.py makes the points again when they are older
than it.
```

## tools/near_behind.py

```text
near_behind.py <scene> <points.npz> <out.npz> [--pic out.jpg]   the ground and rock behind people who stood on one spot in every photo
near_nobody.py keeps people out of the measuring. Where they hardly moved, no photo shows what is behind them, so a hole stays, as wide as a person;
the old model's remains of them hung in it as a dark tangle (Pircas de Amaro, at the foot of the rock the two people leant on). It's closed as seen
from the side the photos were taken from: one surface from rim to rim, with the look and the relief of what is right beside it, a piece of a hand or
two at a time (quilt() in shore_tops.py). Made up, so it keeps that look in the training: "v", in how many photos a point shows, is 0 for these
(near_fit.py). Where a photo without the people looks through, it stays open. "stood": where they were; near_old.py lets nothing of the old model
stand in there.
```

## tools/near_stamp.py

```text
near_stamp.py <scene> <points.npz> <trained.splat> <out.splat> [--also <lighter.splat> <its out.splat>] [--pic out.jpg]   finished splats stamped onto
the ground and rock behind people who stood on one spot Where people hid it from nearly every photo (near_behind.py), no photo teaches the splats any
detail: they stay as large as they were given, and a smooth patch a metre and a half wide lay in sharp rock (Pircas de Amaro). So after the training
the finished splats right beside it are copied onto it, a piece of a hand or two at a time (quilt() in shore_tops.py): moved, not turned, onto the
patch's own surface, in the light round it. Rock on rock, as seen from where the photos were taken; ground on ground, as seen from above (from the
side, gaps stayed between the pieces); no plants. The patch is what people hid in --hid of the photos or more, and what is as smooth and hangs
together with it. The old discs stay a little beneath, so that nothing is open between the copies, in the copies' colours (they had a tint of the
people's clothes). The lighter version gets the same pieces from the same places. Made up, like the patch itself. The trained files stay as they are.
```

## tools/near_ghost.py

```text
near_ghost.py <scene> <tiles dir> <seeds.npz> [--wide .75]                       where the people in the photos stand (one line per place)
near_ghost.py <scene> <tiles dir> <seeds.npz> --clear in.splat out.splat [--clear ...] [--skip n,n] [--also e,n ...]       the same, and takes away
what stands there Someone who stays on one spot through several photos gets measured like a thing, and near_people.py misses views that cut them in
two, so a pale figure remains. Each found person's feet are put on the measured ground; places within a metre are one. What goes: splats within --wide
of the place, from a hand above its ground to 2.2 m. Look at each place first (near/crop_at.py): is there a plant or a stone too?
```

## tools/near_left.py

```text
near_left.py <scene> <tiles dir> <model.splat> <out.jpg>   each training view with a person or car in it (people.txt) above the model drawn from the
same camera, cropped round them: a pale figure in the lower picture is a ghost
(near.ghosts takes it out). Light blue: no splats there, the painted ground shows.
```

## tools/near_old.py

```text
near_old.py <scene> <context.ply> <tiles dir> <seeds.npz> <out.npz> [--radius 32] [--hollow e,n,r,z ...]
Which of the old model's splats may stand in, within --radius, where nothing was measured (near_fit.py --inner). Only those that at least one photo's
own depth has a surface at, and that not more photos look through: the old model hangs junk in the air over the ground and lays second grounds under
it, and a training that starts with those divides the picture between them and the right one, which then fades. In a dark
--hollow (below z) the photos' depth is not to be trusted: there all may stay. Runs with the trainer's own python (tools/ext/msplat/.venv2).
```

## tools/near_fit.py

```text
near_fit.py <scene> <tiles dir> <seeds.npz> <context.ply> <out.splat> --radius 15 [--mid e,n] [--steps 12000] [--budget 1500000] [--round 3] [--every
100] Trains the ground near a site without needles. near_seeds.py's measured points become flat round discs lying on the surface they were measured
on; the old model (context.ply) stands for everything beyond --radius. Training is msplat's (tools/ext/msplat, with the splats' arrays opened to
Python: near_param), but every --every steps each near splat is brought back within what the photos can tell: at most --round times longer than wide,
never narrower than half a pixel of the nearest photo, never larger than --big metres; and splats that have faded away are put to use where the photos
still show detail the model lacks (up to --budget near splats). The steps are millimetres (msplat's own are 8 mm at first, half the points' spacing:
that scattered them). The trainer widens every splat by .3 pixel^2: the same is written into the file, so that a visitor who stands nearer than the
photos does not see the splats come apart. Open sky is learned as
nothing at all (SKY below). Run it through tools/capped.sh.
```

## tools/near_rim.py

```text
near_rim.py <scene> <land version> <new.splat> <out.splat> --radius 31 [--mid e,n] [--deep 10] [--ring 5] [--most .6]
Before near_graft.py: eases the new ground's colour into that of the painted land (the app's *_land.bin and *_land.webp) towards the rim, so that the
photos' evened-out light (near_tone.py) doesn't end in a line there. In the outermost --ring metres both show the same ground: how much brighter,
redder, bluer the painted one is there, direction by direction, is laid on the new one, fully at the rim and fading to nothing --deep metres inside
it.
```

## tools/near_graft.py

```text
near_graft.py <scene> <live.splat> <new.splat> <seeds.npz> <out.splat> --radius 14 [--band 1.5] [--mid e,n[;e,n]] [--keep e,n,r[,below what
height];...] Puts a retrained model's middle into the live scene: inside --radius of --mid (one or more places; a band of --band metres where each
splat of either is kept by chance, so that there's no line) the new model's splats, outside the live one's, untouched. New splats that hang where
nothing was measured and the live scene has nothing either, that are far too big, or sky-coloured, are left out; not within --keep (dark hollows have
nothing measured).
```

## tools/near_better.py

```text
near_better.py <scene> <live.splat> <new.splat> <near/<site>/t> <out.npz> --radius 32 [--take all | 1,3 | -2] [--pic out.jpg]
Where the live model is nearer to the photos than the new one, and should stay. Both are drawn from the photos' own places (near_tiles.py's views,
with the exposure evened out) and compared with them block by block; what is wrong is booked where each of them has its surface, in cubes of half a
metre (not on a surface of the new one that lies behind the live one's: what is missing stands before it). A cube counts when three photos or more say
so, by eight grey levels and more on average. The cubes that hang together are the places: a list, the largest first, and a picture of each: photo,
live, new. (The new model is made of measured points. What can't be measured is missing in it: the plain cloth of a tent, torn to rags at Pirca Caleta
Ardiles, and the black hollow at a rock's foot.) <out.npz>, for near_graft.py --spare-map: the places that are taken (--take), by themselves those
that differ by --sure grey levels and more. At Pirca Caleta Ardiles these were the tent and five black hollows, at 16 to 23; what differed by 10 to 14
was sharper in the new one, and only darker. The zone round a place reaches half a metre and more past it; what lies in it and is as near to the
photos in the new one stays new: the deck and the shaded ground a metre under that tent had been given back too, with the live one's gaps (28 Dec
2026). In a black hollow the live one's dark splats go in behind the new ones; elsewhere it takes the new one's place.
```

## tools/near_bled.py

```text
near_bled.py <scene> <points.npz> <x.splat> <out.splat> --cloth <old1.npz> [--live <live.splat> --whole <old2.npz>] [--also <xl.splat>,<out>] [--reach
5] [--pic map.jpg] A cloth (a tent, an awning) has no texture, so near_points.py measures nothing of it; the training then doesn't know that it hangs
there and paints its colour onto what lies behind, in every photo that looks down on it. At Pirca 1 of Caleta Ardiles half the deck was sand-coloured
and the stones by the tent's edge were a beige crust with holes (28 Dec 2026). The points themselves have the right colours: they come only from the
photos in which they were measured. So the splats round the cloth (--cloth: what near_better.py --missing found to be missing) whose colour, a hand's
breadth round about, has drifted from the points' takes theirs, in the brightness and contrast the training gives the ground farther off. Then the old
model's needles needn't come back there. --whole: the cloth's half-metre cubes with those beside them that hold more of it, in the air; what was found
to be missing left out a third of the tent, and its hem frayed. The same file holds the cloth's own splats: near_fit.py --cloth covers them in every
view, so that a second training (near_ground.py --from fit) learns the ground behind it from the photos that look past it: crisp, where this tool can
only put the colours right. Nothing else is touched: 0.1 stops or a wet stone's gleam are no drift.
```

## tools/near_unused.py

```text
near_unused.py <scene> <seeds.npz> <near tiles dir> <out dir> [--radius 26] [--far 95] [--share .08]
The photos the near ground did not learn from (too far off, near_tiles.py --far), cut into views like the others: a second set for near_better.py.
They are often the only ones that look at the backs of things. At Pirca Caleta Ardiles 60 of 127 photos were left out, and the boat's hull, the deck's
front and a pirca's outer wall had dissolved on just the sides they show; compared with the photos it had learned from, the new model was the better
one everywhere (27 Dec 2026).
```

## tools/thin_things.py

```text
thin_things.py <scene> <live.splat> <new.splat> <near/<site>/t> <out.npz> [--at e,n,r] [--like r,g,b] [--pole "e,n,u>e,n,u,r"] [--pic out.jpg] [--add
<in.splat>,<out.splat>[,<at most>] ...] Rods, wires, ropes, poles that the new near ground lost. The depth maps can't see what is a centimetre or two
thick, so near_ground.py has no points on it, and the training paints it flat on whatever lies behind: from the photos' own places that looks nearly
right, so near_better.py is blind to it, too. At the second Pirca Las Locitas a bundle of rusty iron rods that leans on the pirca's wall lay flat on
wall and floor (28 Dec 2026). The live model often has such things, each rod as a few long needles, among thousands of stray ones. Taken are the
needles that stand clear of every surface of the new model (--clear metres), whose colour the photos nearer than --deep show at five places along
their length (at least three photos a place that aren't blocked by the new model; right in --share of them, and nowhere below half of that), whose
colour differs from what lies round them (--apart grey levels; straw over sand is a stray one or doesn't matter), and that alone or in line with
others are --long metres long; and what else lies on the same line. What is broader than a rod is near_better.py's business. Without --at it looks
everywhere within --radius: good for finding out WHERE something was lost (the longest and those of many needles), too loose for taking. For taking:
--at the place, --like the colour (its hue, and within 45 grey levels of its brightness), and softer limits (--share .38 --long .28 --apart 10 --clear
.05). The old splats get the new model's exposure.
--pole: no search, all of the live model's splats within r metres of that line, from its top to its foot, with --like only those of about that colour
(a tent's poles that came out thin and full of gaps: Pirca 1 of Caleta Ardiles). near/far/whosplat.py tells the places.
(A search for such broken poles of its own accord was tried on the same two and missed both: four rules, 28 Dec 2026. Look at every built thing at
full size instead: tools/round_view.py.)
--add puts them into other files (computer's, phone's); with a number, as many of that file's least visible splats go out as it takes to stay under
it. LOOK at the picture. About a minute, 5 GB, no graphics chip.
```

## tools/spare_zone.py

```text
spare_zone.py <out.npz> "e,n;e,n;e,n…[@low,high]" ...   outlines on the plan (east, north; metres), with the heights between them, as cubes for
shore_spare.py: what lies in them comes back from the live scene. For made things (a deck, boards, a tarpaulin) that near_better.py doesn't name
because few photos look at them from the side a visitor may come from (Pirca Caleta Ardiles, 27 Dec 2026: the deck, crisp in the live scene, was
smears from the beach)
```

## tools/near_comb.py

```text
near_comb.py <scene> <land version> <in.splat> <out.splat> [--from 30.5] [--to 70] [--long .1] [--slim 3] [--spare e,n,r ...]
Combs the stray strokes out of the ground beyond the replaced middle. The old model left few splats there, and among them long thin ones that lie
across the painted ground like straw; the painted ground alone, made from the photos' views from above, has the trails and plants and is clean. So the
long ones go (longer than --long metres, one sigma, and --slim times their width) where they lie on even ground: within
--up metres of the painted ground, which itself rises or falls by less than --even within 0.7 m. On rocks, cars and cacti (the painted ground is
stretched over those) they stay, and so do the compact splats everywhere. Loners go, too: big soft splats with next to nothing round them, which hang
in the air as a blob or a pale smear. Where the painted ground lies well below the splats (the well) nothing goes.
```

## tools/near_sink.py

```text
near_sink.py <scene> <model.splat> <land version, e.g. v6> <new version, e.g. v7> [--within 12.6] [--under .3] [--to 31] [--also e,n,r ...]
The painted ground under the splats (the app's mesh) has a ring only every 2-3 m near the middle, so in a pit it cuts straight across, in front of the
walls' feet and what lies there. This lowers each of its inner rings under everything firm the model shows between the rings on either side of it (so
the straight pieces between them pass under it too). The new version's other land files are links to the old one's.
```

## tools/near_under.py

```text
near_under.py <scene> <model.splat> <land version> [out.jpg] [--to 32]   how much of the model lies under the painted ground (the app's mesh), which
then hides it: firm splats more than 3 and 20 cm under it, by distance, and where the largest covered places are (metres east, north, how wide, how
deep): those want near_sink.py --also=e,n,r. El Meteorito's ravine looked filled in because the painted ground stood up to 10 m above its real floor.
The picture: plan, north up: red = splats hidden, green = free, then the painted ground's height and the splats' lowest, blue low to red high.
```

## tools/near_middle.py

```text
near_middle.py <scene> <model.splat> <land version> <new version> [--size 1024] [--pic f.jpg]
Repaints the middle picture of the app's painted ground (what shows through every small gap between the splats, as far as 18 m out) from the model
itself, seen from straight above; where the splats end before that, from the land's own picture beyond, carried on inwards. The old one comes from
before the near ground was redone: at Pirca 3 of Caleta Ardiles the wide road was a brown smudge in it, and each gap in the grey road a brown speck.
Where that ground lies deep under what is seen from above (in a pit, under an overhang) it gets the colour of what is round it down there instead: the
pale plateau showed through a gap in the pit's dark wall. Run it last, on the finished model, after near_sink.py; the new version's other files stay.
```

## tools/near_mend.py

```text
near_mend.py <scene> <model.splat> <out.splat> [--mid e,n] [--radius 31]
Closes the small gaps training leaves in even ground, where a disc faded and nothing took its place (on the road at Pirca 3 of Caleta Ardiles five a
square metre, 3 cm wide, a few of 12 cm). Looks at the model from straight above: where it's open, and the solid ground within a hand round the gap
lies in one plane, small discs go in on that plane, each in the colour of a solid one beside it. Nothing goes in where the ground isn't even: behind
thin beams and twigs such discs were a fringe (the well's roof). Run it before near_graft.py.
```

## tools/near_plug.py

```text
near_plug.py <scene> <live.splat> <new.splat> <painted land's version> <out.npz> [--pic out.jpg] [--add <in.splat>,<out.splat>[,<at most>] ...]
[--again] Small holes in dark faces of the new near ground. A shaded overhang or the inside of a wall is measured with gaps of 5 to 25 cm; behind them
the model is hollow, so sunlit ground 10 or 20 m farther off shines through as pale specks (the rock face behind Pirca 1 of Caleta Ardiles, 28 Dec
2026). The photos' own places don't show it well: near_better.py compares broader cells. Here both models are drawn from --views places a visitor can
really take (near_keep.stands). A hole is a speck that is lighter than --dark in the new model and lies far behind the dark even surface round it, or
shows nothing at all, where the live model is dark and closed: live is the witness that it isn't a real gap between two stones. Each is closed with
opaque discs --back metres behind the surface round it (a plane through that), in the colour of that surface's darkest third (its average came out as
pale hatching in a black corner). A disc that would stand before something light in any other view stays out. The discs are made up, as shade is.
--add puts them into a file (with a number, as many of its least visible splats go out as it takes to stay under it), --again takes them from
<out.npz>. LOOK at the picture: live, new, closed. About a minute, 6 GB, no graphics chip.
```

## tools/near_dark.py

```text
near_dark.py <scene> <in.splat> <land version, e.g. v6> <out.splat> --at e,n,r --z low,high [--dark 70] [--up .06]
The painted ground (the app's own mesh, <scene>_land_<version>_land.bin) shows through wherever the splats have a gap. In a dark hollow it is pale,
and the gap is the first thing seen. This lays opaque discs right on that ground, within --at and between the heights --z, in the colour (a little
darker) of the darkest quarter of the firm splats nearest to each, where those are darker than --dark: they lie behind everything the photos saw, and
nothing they saw is hidden. What the discs show is not measured: it is the shade round the gap.
--hollow 1: everywhere at least that far under the rim, too (and up to 3 m above --z's high), where the nearest ones are light (a pale streaked patch
in the ravine's dark end).
```

## tools/near_bright.py

```text
near_bright.py <scene> <like.splat> <new.splat> --to a.splat,b.splat [--middle c.webp] [--out 26,34] [--least .3] [--pic f.jpg] [--dry]
A new near ground at the brightness the scene had. Both files are drawn from straight above; how much brighter or darker the new one is, evened out
over some four metres so that only the broad level goes over and no stain of the old one, is taken off every splat of the files after --to
(the scene's own, and its lighter one) and off the picture of the ground that shows through gaps (--middle, near_middle.py). Whole within --out's
first distance, nothing past its second: farther out the shore and the painted ground have their own level. Pircas de Amaro had come out 0.6 stops
brighter than before and than its photos, like under a lamp: near_tone.py --like read the old splats' own colours, and what one sees is darker than
those, because half-clear splats let dark ones behind them through. It reads the drawn picture now, so a scene trained from here on shouldn't need
this; the last line says what is left. --least: nothing is done unless the middle is off by so many stops (the scenes made before were within 0.25,
some of it better than before: let those be). Files are replaced: never a live one.
```

## tools/near_crumbs.py

```text
near_crumbs.py <scene> <in.splat> <out.splat> --tiles near/<site>/t [--radius 30] [--gap .04] [--size .8] [--pic out.jpg] [--dry]   bits that hang
free in the air near the middle, and that the photos don't show
sky_crumbs.py leaves the innermost 20 m alone, because there a bit before the sky is mostly the twig of a bush. At Pirca del Rubio Mugre three
sand-coloured tufts hung over a path, 70 cm to 1.3 m up: a few points measured on somebody who walked by, and what the training grew on them. So here
the photos decide. The splats are put into cells of --gap metres; whatever hangs together with less than --size metres and touches nothing else is a
bit. Everything is drawn from the photos' own places with and without all the bits, and where the two differ, the photo is nearer to one of them. A
bit goes if three photos or more show the place, and what lies behind it is what they show (--sure: +1 = every photo looks through it, -1 = every
photo has it; a twig in the wind is about 0, and stays). Photos in which it stands out from what is behind count for more, by the square of the
difference: before sand nobody can tell a sand-coloured tuft from the sand. And only where splats close the view behind it: before the painted ground,
which isn't drawn here, the first trial took the old needles of Pirca Las Locitas for floaters because the photo is as grey as nothing. There a bit
that looks like the photo stays: the black back of a hollow at Pirca Caleta Ardiles hung free too, and without it the hollow had a hole. LOOK at the
picture: photo, with, without, the largest first; the last row are the nearest that stayed.
```

## tools/photo_bits.py

```text
photo_bits.py   loose pieces of a splat file, held against the photos (near_crumbs.py's)
cells() and together() find what hangs together; choose() the photos to look at; draw() makes a view with everything and without the pieces in one go;
weigh() asks which of the two is nearer to the photo.
```

## tools/near_app.py

```text
near_app.py <app folder> <site> <name, e.g. meteorito_land_v10> [--pictures] [--all] [--plain]
Puts a near-ground version (tools/near_ground.py: splats, painted ground's heights, picture of the middle) into a local app, to look at on its own
port: the files are cloned into public/local-assets/ and their names changed in the site's entry of landmarks.json. The land's other pictures
(texture, from above, sky) stay the version they are; with --pictures (tools/shore_rocks.py, which paints the sea anew) the texture and the one from
above are this version's too. With --all (near/far/ground_again.sh made the painted ground anew) grain and sky are this version's as well. The land's
own numbers (how many photos, rows, how high it rises) come from the version's .json every time: read with another number of photos, a land file is
nonsense. The site's `plainBlur` is taken out: near_fit.py's splats, refitted after thinning, are drawn faded (near_refit.py says why); --plain leaves
it, for a version that was only thinned or comes from an older model. Nothing is uploaded. A running `next start` doesn't see files added later:
restart it.
```

## tools/near_view.py

```text
near_view.py <scene> <out.jpg> <e,n,u> [--n 8] [--size .8] [--px 620] [--far 40]   the photos' own view of one place: crops (that many metres wide)
from the photos that see it largest, spread over directions
```

## tools/near_plan.py

```text
near_plan.py <scene> <file.splat> <out.jpg> [half-width m=30] [seeds.npz]   a model seen straight down with a grid every 5 m (north up), beside where
near_seeds.py's points are dense (points per 25 cm square) and where the photos were taken
```

## tools/near_seedplan.py

```text
near_seedplan.py <seeds.npz> <out.jpg> <e0,n0,e1,n1> [px a metre=40]   the starting points seen from above in their own colours (left) and by where
they come from (right: green measured, orange drawn on); a second npz after the first goes beside it
```

## tools/near_blind.py

```text
near_blind.py <scene> <seeds.npz> <tiles dir> [--least .02]
Parts of a photo nearer to the ground than its depth could be measured (it says "far away" there): what stands there is not in the starting points,
and the training would paint it on what lies behind. Finds them
(the starting points well in front of the photo's own depth) and writes them as boxes into <tiles>/blind.txt, in each view's own pixels; only to look
at: near_fit.py doesn't read that file.
```

## tools/near_held.py

```text
near_held.py <scene> <out.jpg> <photo>:<e,n,u>:<metres> ... -- name=file.splat ...   a photo the training never saw, cut to a place (so many metres
wide), beside each model drawn from the same camera at the photo's own scale
```

## tools/near_score.py

```text
near_score.py <scene> <seeds.npz> <photo,photo,...> [--reach 14] -- name=file.splat ...
How like the photos each model is, from places the training never saw (the held-out photos): only where near_seeds.py's points lie within --reach
metres of the centre. Colours are matched first (one gain and offset per colour), as the exposure differs. Per model: PSNR (higher is better), SSIM (1
= the same), sharpness (the model's fine detail over the photo's), see-through share.
```

## tools/stage_compare.py

```text
stage_compare.py <scene> <out.jpg> <photo>[:u,v,zoom[:closer[:up[:side]]]] ... -- name=file.splat ...   a photo beside each model drawn from the
photo's own place (or moved from it: closer = share of the way to what it looks at, up and side in metres). u,v (0..1): middle of the part shown,
zoom: how many times magnified. Drawn over magenta: whatever is see-through shows pink.
```

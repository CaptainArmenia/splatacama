# Land that needs more than the usual steps

A cliff one photo shows, hills only low photos show, ground nobody saw from above. Chapter 8. Each tool in its own words, taken from the tool itself by `tools/tool_docs.py`. Paths are relative to the pipeline folder.

## tools/mono_depth.py

```text
One photo's relative depth with Depth Anything 3 (DA3MONO-LARGE, Apache 2.0), for surround_headland.py: the whole photo and, finer, pieces of it.

Needs the model's code (git clone --depth 1 https://github.com/ByteDance-Seed/depth-anything-3) and its weights in the Hugging Face cache. torch
2.7.1: newer ones lack what it uses.

usage: DA3=<that clone> uv run --no-project --python 3.12 --with torch==2.7.1 --with torchvision==0.22.1 --with einops --with safetensors --with
omegaconf --with addict --with "numpy<2"          --with pillow --with opencv-python-headless --with huggingface_hub --with scipy python
tools/mono_depth.py <dir>/mono/<photo>.npz <photo> [x0,y0,x1,y1 as shares of the photo] ... Writes d<piece>_<long side> (depth, no unit), b<piece>
(its place in the photo); piece 0 is the whole photo.
```

## tools/surround_headland.py

```text
Surroundings from the photos, step 5e: a headland that hardly any photo shows, measured from single photos.

Matching photos needs two that see the same rock from different sides. Where one alone shows a headland, a depth model reads its shape
from that one picture (mono_depth.py, Depth Anything 3): the depths come without a unit, but in proportion, a few percent off. They are
put to scale by what is measured in the same photo: matched ground (surround_stereo.py), the trained model, and the sea, whose level is
known. The other photos that show a bit of it (its foot, from above) follow the first one where they overlap, and fill in what it doesn't show.

The headland then becomes two things: the land's surface (surface.npz: the measured heights, the water the photo sees, and between them and the
land behind the smoothest ground that stays under the photo's skyline), and splats of its own, one a pixel, lying in the rock's faces:
seen from the side the land's picture runs down a cliff in streaks, splats don't.

scenes.json: "headland": {"photo": the one that shows it, "piece": which piece of its mono depth to use, "right": columns of the photo (share) it
reaches to, "also": [others, for what the first doesn't show],
   "foot": [[bearing from the centre, metres], ...] where it begins, "left": [bearing, metres] where it ends inland, "behind": metres of ground made
   up behind what is measured, "rise": degrees a degree the skyline goes on rising past the photo's left edge,
   "dry": [[bearing from, to, metres from, to], ...] where there is no water, whatever the land says,
   "stand": [column from, to, row from, to] (shares of the photo) rocks alone in open water there, "dark": how dark they are (0-255),
   "made": {...} the ground past the photo's left edge, made up as a picture (surround_made.py): it joins in as one more photo, from the first one's
   place,
   "sea": [[east from, to, north from, to], ...] open water behind it, "reach": how far apart (metres) a crest and the land behind may be to be
   joined}

usage: python tools/surround_headland.py <scene id> <dir>            changes <dir>/surface.npz (after surround_flat.py, before surround_layout.py),
writes <dir>/headland.npz
       python tools/surround_headland.py <scene id> <dir> --into <in.splat> <out.splat> [--light]      puts its splats into an exported file (--light:
       fewer, coarser ones)
```

## tools/surround_headland.sh

```text
surround_headland.sh <scene> <site> <version now> <new version>   a site with a "headland" (scenes.json) from the surface on: the headland, colours,
horizon, land and sky files. The splats: surround_air.py (floaters) and surround_headland.py --into, afterwards. MARK=1: the headland alone, with a
picture from above.
```

## tools/surround_made.py

```text
Surroundings from the photos, step 5d: ground no photo shows, made up as a picture and then given a shape.

Where a photo of a headland ends, the land beside it can only be guessed, and a smooth guess next to measured rock shows as a split. So the photo is
carried on past its edge: a made-up camera at that photo's own place, turned to the side, sees the page as it is, with the photo's own pixels laid
over their part (one place: they fit to the pixel). An image model paints what is vague in that picture (surround_paintin.py, FLUX.2 klein 4B, Apache
2.0),
a depth model reads its shape (mono_depth.py), and the photo's measured rock, the measured ground in front and the land's rough lie put it to metres.
IT IS INVENTED: only its outline, its rough lie and its colours come from what is known (elevation data, satellite, the photo beside it).

scenes.json, in "headland": "made": {"photo": whose place, "look": [bearing, degrees up], "edge": [[bearing from the centre, metres], ...] from where
on the land is painted anew,
   "rock": [column, wide] (shares) from where on the start is dark as rock, "flat": [column (share) from where on what stands out is drawn in, by how
   much], "foot_sea": [bearing, metres] the water past that bearing and nearer than that is painted too (gaps at the rock's foot), "lie": bearing from
   the centre up to which the painted land keeps the old land's lie}

usage: python tools/surround_made.py start <scene> <dir> <page.png>     the page from there (1536x864, 50 degrees, at 1.6 times the size: --view
prints the view for surround_shots.py) -> <dir>/made/start.png, rock.png
       python tools/surround_made.py fit   <scene> <dir> <painted.png>  -> <dir>/made/picture.png: laid back onto the photo, place and colour (then
       mono_depth.py <dir>/made/depth.npz <that>)
       python tools/surround_made.py place <scene> <dir>                -> <dir>/made/made.npz, for surround_headland.py
       python tools/surround_made.py land  <scene> <dir> [again]        paints the land's own texture with it: paint.npz after surround_finish.py, and
       above.npz ("again") before surround_export.py
```

## tools/surround_paintin.py

```text
An image model paints what is vague in a picture, for surround_made.py: FLUX.2 klein 4B (Apache 2.0), on this Mac, about a minute a picture of
2448x864. Always through tools/capped.sh.

usage: uv run -q --no-project --python 3.12 --with mflux==0.25.0 python tools/surround_paintin.py <jobs.json>
jobs.json: [{"seed": 1, "prompt": "...", "images": [<dir>/made/start.png, <dir>/made/rock.png], "w": 2448, "h": 864, "out": "one.png"}, ...]
The first time: the model, 8.6 GB (local_files_only=False). Several seeds, then choose by eye against the satellite picture.
```

## tools/surround_far.py

```text
Surroundings from the photos: the far ground of a site whose photos were taken low, from beside its walls (Majada Tia Elsa).

surround_paint.py takes a far patch from a photo only if the photo's own depth proves it, and photos taken from the height of the walls, all about the
same place, prove nothing beyond some 50 m. So hills that thirteen photos show plainly had been smooth domes in satellite colours. Here those photos
count:

  shots   each photo's far view put to metres: its depth (mono_depth.py, <dir>/mono/) to the land's lie (elevation data) where nothing of the model
          stands before it
  lift    the far land's height, bearing by bearing, brought to the skyline the photos show (elevation data 30 m a point have no crests)
  start   a panorama from above the middle, in strips: the page as it is, over it the photos' pixels where they show that ground; what is left is to
          be painted
  fit     the painted strips (surround_paintin.py) laid back, only where no photo shows anything
  place   the strips' depth put to metres
  land    the land's own colours from the strips (paint.npz; "again": above.npz)
WHAT IS PAINTED IS INVENTED: ground hidden behind the walls from every photo, guided by the ground beside it.

scenes.json, "far": {"photos": [...], "up": metres of the panorama's place over the centre, "pitch": degrees, "looks": [bearing of each strip],
"cars": {photo: [[x0, y0, x1, y1] in shares]}, "from": metres from where on}

usage: python tools/surround_far.py <step> <scene> <dir> ...
```

## tools/surround_far.sh

```text
surround_far.sh colours|rest|above|last <scene> <site> <new version>   a site with a "far" block (scenes.json), after surround_far.py shots, lift,
real: its colours; then (start, surround_paintin.py, fit) the rest up to the land and sky files. One step at a time, each under a ceiling of 14 GB.
```

## tools/surround_far_depth.sh

```text
surround_far_depth.sh <jobs.json>   depths for surround_far.py, one photo's upper part after another, under a ceiling of 10 GB (tools/capped.sh).
                                    LONG=2016 for finer ones (whole photos at 2016 take 28 GB: never)
```

## tools/surround_pose.py

```text
Surroundings from the photos: the place of a photo that was left out of the reconstruction (something passing in it), so its far view can still be
used.

Two things fix it. The far hills it shares with a neighbour say where it looks, for any place it may stand (their distance comes from the land). Where
it stands: the trained model, drawn from there, has to look like the photo (correlation, coarse to fine; near by, the model is too soft for matching
features).

usage: python tools/surround_pose.py <scene id> <dir> <photo> <neighbour> <first guess: east,north,up> <the app's .splat>      adds it to
<dir>/extra.npz (names, R, C, orig, size)
```

## tools/surround_plan.py

```text
surround_plan.py <step> <scene> ...   the ground of a site seen from straight above, where its photos only show it from low down.
The eye-level picture of the land, laid flat, turns to streaks when a visitor rises. So a plan of its own:
  sketch   a square, north up: in the middle the trained model from above (where it covers the ground), round it the eye picture's broad colours, with
           each of its plants put back as a spot at its foot. -> plan/sketch.png, known.png
  (then an image model makes a photograph of it, tile by tile: plan_paint.sh)
  lay      the painted plan into above.npz (what the app shows from higher up) and middle.npz (under the splats)
```

## tools/surround_plan_tiles.py

```text
surround_plan_tiles.py <scene> tile <seed> <k> | put <seed> <k>   what plan_paint.sh gives the image model, and what it does with its pictures (see
surround_plan.py).
```

## tools/surround_plan_try.py

```text
surround_plan_try.py <scene>   a small trial for surround_plan_tiles.py: the sketch alone (no second picture: the image model copies it, size and
                               all), whole and as tiles of 44 m and 30 m. -> plan/try_*.png, plan/try.json
```

## tools/plan_quilt.py

```text
plan_quilt.py <scene>   the ground of a site from straight above, sewn from patches of a real photo of it taken straight down (scenes.json:
                        plan.photo). For surround_plan.py lay. plan/sketch.png says which kind of ground goes where (colours and plants of the
                        eye-level picture); patches of about 4 m of the photo are laid side by side so that each goes on from its neighbours (image
                        quilting: Efros and Freeman 2001) and looks like its place in the sketch. What must not be repeated (the pirca, people, bones,
                        heaps) is left out of the patches: plan.not, boxes in the photo (shares of its width and height). Patches are turned a little
                        and mirrored across the sun's direction, so that shadows still fall one way. In the middle the photo itself, where it was
                        taken. Where each patch lands is invented; what it shows is not.
```

## near/far/high_depth.sh

```text
The depth of the photos taken from high up, matched with each other: high_depth.sh <scene> <photo numbers, comma> [folder name, default "high"]
(surround_all.sh matches every photo with those that show the same NEAR ground; the high ones get low neighbours, and the floor of a cove that only
they see stays unmeasured: a ramp. surround_stereo.py --among.) Writes env2/<scene>/<name>_full, at full size. One heavy run at a time.
```

## near/far/two_photos.py

```text
two_photos.py <scene> <photo A> <photo B> e0,n0,e1,n1 out.jpg [z0,z1=-30,-10] [--least .5] [--window .85]   the height of ground that only two photos
show (or that the depth maps missed because these two were never compared) Both photos are laid flat at one height after the other; where they show
the same, that's where the ground is. Prints the places that agree well and the plane through them (for land_drop.py --to and --slope), and draws both
photos at that plane, the heights and how well they agree (yellow: well). Even sand agrees nowhere; pebbles and boulders do. A few seconds. Second
Pirca Las Locitas, 28 Dec 2026: the beach of a cove that was sea and a smeared ramp in the scene. No good where the two look from the same side
(nothing moves between the heights) or more than about 40 degrees apart.
```

## tools/mono_piece.sh

```text
mono_piece.sh <scene> <photo number> <left,top,right,bottom as shares of the photo> <a name for the piece>   the depth model (mono_depth.py) on one
piece of one photo, as large as the graphics chip's memory allows
(850,000 pixels at once), into env2/<scene>/mono/<photo>_<name>.npz, for one_depth.py --mono. For a thing that only this photo shows: a far rock's
foot, a gully. Take the thing with a wide rim of measured ground round it, or nothing ties its depth to metres. 5 to 7 GB, some 10 s once it is its
turn; FIRST=1 before it: next in line
```

## tools/one_depth.py

```text
one_depth.py <scene> --photo 0071 --mono <mono.npz of mono_depth.py> --over file.splat [--sea -28.1] [--high high_full] [--out one_full] --pic out.jpg
How far away everything is in a piece of ONE photo, for ground that no other photo shows (a gully behind an edge, seen by one photo from high up:
second Pirca Las Locitas, 28 Dec 2026). A depth model reads the shape from the picture (mono_depth.py: LONG=1190 for half a photo takes 5.8 GB; 1512
more than 10), and it is tied to all that is known in that piece: the splats there are now, the depths matched with other photos, and the water, whose
level is known (shore_mask). First one straight line for all of it, then what is still off, smoothed over the picture and over the depth, so that a
near edge doesn't pull at what lies behind it; what fits nothing around it is thrown out. Where nothing is measured the shape is the depth model's: a
few percent of the distance off, and MADE UP in that sense. Writes env2/<scene>/<out>/<photo>.npz as surround_stereo.py does (cost 10 measured, 30 the
model's), for land_drop.py --high, land_photo.py --see and one_splats.py.
```

## tools/one_splats.py

```text
one_splats.py <scene> --photo 0071 --in "e,n;e,n;..." --over file.splat --out new.splat [--depth one_full] [--step 1.0] [--sea -28.1] [--also
in_light.splat out_light.splat] [--clear .02] [--but x0,y0,x1,y1] [--land] --pic out.jpg Splats for ground that ONE photo shows and the scene doesn't
have yet: a gully behind an edge, with its boulders and slabs (second Pirca Las Locitas, 28 Dec 2026). One splat for every --step pixels of the
undistorted photo (1936 wide), at the distance one_depth.py found, lying in the surface there and as large as the pixel is on it. Colours: the
photo's, brought to those of the splats it shows. Not where the photo shows water, nor where splats stand already at that distance, nor half-way
between a near edge and what lies behind it. --also: the phones' file, with 1.6 times the step. REAL picture; its distance is measured only in part
(one_depth.py says where), and the side no photo shows stays empty: the painted ground must lie close under it (land_drop.py --high).
--clear .02: first, splats inside the outline go that stand in front of what the photo shows there, by more than this share of the distance: ground
that was laid too high, on painted ground nobody had measured (first Ña María pirca, 29 Dec 2026: a rock 83 m off whose lower half only one photo
shows).
--but .845,0,.8895,.11: a part of the photo (shares of its width and height; several with ;) that is left out: the far plain above a bush, which the
depth model had put right behind it, stood in the air as a pale horn (second Ña María pirca; no outline on the ground could tell the two apart).
--land: only what the photo's mask calls land. For something that stands against the sky: the sky beside it got splats too, at whatever distance had
been measured there (a white house at Las Pircas).
```

## near/far/ledges.py

```text
ledges.py <scene> <file.splat> <land version> [out.jpg] [--more .8] [--from 24] [--to 150]     where the splats lie well above or below the painted
ground, metre by metre: a map and the largest places The painted ground should run 0.2 to 0.5 m under the splats. Where their low side (the lowest
fifth in 2 x 2 m) is more than --more metres off, the splats' border is a ledge from 20 m up, or the ground beside it a block with a step (103 m from
the second Ña María pirca, 29 Dec 2026: `level` had filled a false dip only up to its rim). Rocks and bushes show here too: look at the place before
doing anything. Then: tools/land_drop.py <scene> <version> "--in=e,n;..." --even --through <file.splat>. Blue: the splats are higher, red: lower.
Changes nothing.
```

## tools/land_drop.py

```text
land_drop.py <scene> <version> --in "e,n;e,n;..." --to e,n,z [--slope de,dn] [--level] [--sea] [--over file.splat] --pic out.jpg [--dry]
A gully or cove behind an edge, hidden from the photos taken near the middle. surround_surface.py keeps ground that nobody measured just below the
lines of sight that pass over it, so there the painted ground is a ramp, from the edge down to where a photo sees the ground again. Visitors look
along that ramp as the photo did: whatever is painted on it is seen edge-on and looks like combed hair, from high up (second Pirca Las Locitas, 28 Dec
2026: a pebble beach under the path to the sea). Here the ground in an outline (--in: metres east, north; it may lie over the edge: where splats stand
the ground stays as it is) goes to where it really is: --to: a place of it and its height, --slope: how much it climbs a metre to the east and to the
north (both from two photos that show the same ground: near/far/two_photos.py finds the height at which they agree). Without --level it's only
lowered. --level: also raised, and what was sea there is land (a beach that was taken for surf). --sea: down to the sea and water. Then it's painted:
land_photo.py from the photo that shows it (REAL), and what no photo shows with land_patch.py --in ... --from ... (copied: INVENTED, say so). The
version must not be live.
```

## tools/land_photo.py

```text
land_photo.py <scene> <version> --photo 0072 --in "e,n;e,n;..." --tone file.splat --pic out.jpg [--soft 1] [--dry]
A stretch of the painted ground painted anew from ONE photo, at the height the sheet has now (after land_drop.py put it where it belongs). For ground
that only one or two photos show, which the depth maps therefore never measured: at the second Pirca Las Locitas (28 Dec 2026) a whole pebble beach
with its boulders was sea and a smeared ramp, though a photo from 26 m up shows it sharp. --in: its outline on the ground (metres east, north), as far
as the photo really sees it: nothing here knows what stands in front, so LOOK at the photo laid flat first (--dry draws it) and leave out whatever
stands up. --tone: the photo's colours are brought to those of the splats that it shows. Both pictures (the one for eye height, the one from above)
get it. REAL ground, but for flat boulders. The version must not be live.
```

## tools/land_twin.py

```text
land_twin.py <scene> <version> --in "e,n;..." --from e,n --to e,n [--turn 20] [--keep mask.npz] [--soft 1.5] --pic out.jpg [--dry]
A stretch of ground that no photo shows, right beside one that is known: its heights and its picture become a turned copy of the known one (boulders
and all), where land_patch.py's quilt of small pieces would leave a bare slab. The place --from comes to lie on --to, turned by --turn degrees
(against the clock). --in: the stretch; --keep: what land_photo.py --mask says a photo shows, left alone. INVENTED ground: the boulders are real ones,
but they lie elsewhere (the strip behind the edge at the second Pirca Las Locitas, 28 Dec 2026). The version must not be live.
```

## tools/land_walls.py

```text
land_walls.py <scene> <version> --in "e,n;e,n;..." --like e,n,r --over file.splat --pic out.jpg [--steep .62] [--dry]
Steep faces of the painted ground in an outline, painted as rock. The two pictures are seen from the middle and from above, so down a face a few of
their rows cover metres and run out into streaks; the app puts grain over them out to 45 m from the eye only. After land_drop.py there are such faces
all round the floor. Here they get the scene's own tile of rock (the blue of its grain picture), laid on by height and along the face in two sizes, in
the colour of the rock at --like (median of the splats round that place). What is flatter stays. INVENTED, say so. The version must not be live.
```

## tools/land_hollows.py

```text
land_hollows.py <scene> <version> --votes env2/<work folder> --over file.splat --pic out.jpg [--to 60] [--off .5] [--humps] [--out hollows.json]
[--dry] False hollows of the painted ground right behind the splats' edge (first Ña María pirca, 29 Dec 2026: two of 33 and 57 m2, up to 6 m deep,
seen as white streaks from 20 m up). surround_surface.py pushes ground that nobody measured well below every line of sight that passes over it; one
line that is a little wrong, past a rock near the middle, digs a hole beside the rock. As long as the splats end in rags nobody notices; when they end
clean, the hole lies behind their edge. The heights the photos measured, and what lies between them (`ground` in votes.npz), are still there: wherever
no splat covers it, within --to metres of the middle, ground that ends more than --off under them comes up to them, softly at the rims (--humps: also
down to them, where it stands too high: look first, a rock is no hump). Its picture was painted on the walls of the hole and is wrong there: this
prints each place's outline and the photos that really see it (share of it, angle), for land_photo.py --see stereo_full --mask m.npz
(REAL) and, for the rest, land_patch.py --in ... --keep m.npz (INVENTED). Not near the middle: inside 18 m nothing was measured this way. The version
must not be live. --dry only draws and lists.
--points w.npz: with --level: what shore_points.py measured decides the level wherever there is any of it; votes.npz alone had nothing on the slope
south of Majada Tía Elsa, so 567 m2 of right ground were raised to a plane between two hills, up to 2 m too high, with a wall in front (29 Dec 2026).
And only what has walls is a false dip (--wall, metres down per metre): ground that lies gently under the level is a slope nobody measured, and stays;
round the walls, the fill fades out from --round metres on.
--level: the ground there ends level with the measured ground round it, rocks left out of that level, instead of a ramp from the rock down to it
(which stayed a smooth pale lump beside an outcrop); far_ground.py then hangs real rock from the rock's edge. The strip files say where level ground
is, so that land_patch.py --fill puts no pieces of rock there.
--sure: only what is surely false. Left alone, drawn in yellow and listed with the reason: what two well-matched photos look through, what opens to
the sea, what has measured ground as low right beside it, what is deeper than 9 m or runs out at --to. --also=e,n,r and --not=e,n,r overrule it. This
is far_ground.py's first step (`level`), for every scene: with the dips in it, every later step holds what it makes against a hole.
```

## tools/land_sharp.py

```text
land_sharp.py <scene> <version> [--look depths.npz] [--reach 22,170] [--dry] [--pic out.jpg]
The painted ground's smooth places get their real detail back from the photos. Its picture from above is laid from photos that saw the ground steeply
AND measured it (surround_ortho.py); a plain that is only seen flat, over a hill's shoulder, by one photo or two, was measured by none, so it was
filled with the first model's blur: smooth grey blotches round Ña María's hill, beside sharp stones, though single photos show every tuft of it (29
Dec 2026). The app shows that picture to everyone who looks down from more than a few degrees. Here what a photo sees is asked of the finished scene
(surround_second.py's depths: its splats and its painted land), not of the photo's own measuring; each spot takes the photo that shows it largest,
best from a visitor's side; only the detail comes from it, the broad colours stay the painted ground's own, and only where the ground is smoother than
the photo. REAL detail, on a height that is levelled, not measured. The eye-height picture gets it too, in its smooth patches. The version must not be
live. LOOK at --pic (before, after, which photo) and at the page. ITS LIMIT, seen the same day: a tuft laid flat on the ground comes out three to six
times too long, combed away from the photo; from the hill no difference, from 15 m up strokes. Between 24 and 75 m use shore_stand.py (far_ground.py
does, by itself), this at most beyond 70 m. Holds one photo at a time: about 3 GB.
```

## tools/land_tone.py

```text
land_tone.py <scene> <version> --over <file.splat> [--reach 90] [--most .3] [--pic out.jpg] [--mid e,n] [--dry]   the painted ground beside the splats
takes their tone The painted sheet got its colours from other photos, and against another model, than the splats that lie on it now. Round Ña María it
was 8 % brighter than the plain of splats and a little greener: from 18 m up the plain ended in a tint, and where it shows between the splats and in
hollows without any it lay there as a pale patch
(29 Dec 2026). Only level ground is compared, without its boulders and bushes: the splats seen from straight above against the picture under them,
each averaged over 3 m, colour by colour. That difference goes onto the sheet, under the splats and beyond them, less and less until --reach metres
past their edge, where the picture keeps its own tone (it is the photos'). At most --most stops. Both pictures, the one for eye height and the one
from above. Not on the sea. Before land_satellite.py and land_dress.py: if they have worked on the picture from above already it starts from the one
before them, and they have to follow. A second run finds nothing left to do. The version must not be live.
```

## tools/satellite_cut.py

```text
satellite_cut.py <scene> [--half 2400] [--picture region/src/cbers_20241206.tif]     -> env2/<scene>/sat2.npz: the free 2 m satellite picture
(CBERS-4A, INPE, CC BY 4.0: the scene's page must name it) round a scene rgb (values of the map's Sentinel-2 picture, uint16), nir, cloud (0 to 100);
north up, 1 m a pixel, `half` metres each way of the scene's middle. land_satellite.py makes it by itself and lines it up. region_cbers.py made the
picture for the app's map; it holds the clear days already. Run with: uv run -q --offline --no-project --python 3.12 --with numpy --with rasterio
--with opencv-python-headless python tools/satellite_cut.py ...
```

## tools/land_satellite.py

```text
land_satellite.py <scene> <version> [--from metres] [--to 1100,1500] [--gain 1.1] [--colour .45] [--keep "e,n,r;..."] [--always] [--undo] [--pic
out.jpg] [--dry]     the ground beyond the splats, for looking down: what a satellite sees there The land's second picture (_above, for eyes higher
than the drone was) was laid from pieces of known ground out to 280 m, and beyond it was the first one: photos from a few metres up, on which every
bush is a streak a hundred metres long. From 18 m up those streaks stood in the distance like a cliff (second Ña María pirca, 29 Dec 2026). Here the
real thing goes there: the free 2 m picture of CBERS-4A (satellite_cut.py), lined up with what the scene's own picture shows near the middle. It
begins where that picture turns into streaks, measured by direction (streaks(); 400 m at Ña María, 180 m at Majada Tía Elsa): nearer, the photos show
paths and single bushes that 2 m pixels don't
(from a fixed 100 m on it had wiped out the trails of Pirca 2 of Caleta Ardiles). NOTHING IS LAID where nobody gets high enough to see those streaks:
the app goes over to this picture between 20 and 10 times the eye's height over the ground, nearer than where they begin at small scenes (9.6 m at the
second Ña María pirca: half of it at 137 m, streaks from 408 m on), and there the satellite only takes good ground away (Majada Tía Elsa's far plain
lost its bushes, Las Pircas' its colours; 29 Dec 2026). The highest eye with the horizon in the picture comes from the scene's camera limits. --always
lays it all the same, --undo takes it off again (land_dress.py has to follow). --from puts the beginning elsewhere, the same all round. Only its
detail (what is brighter and darker than the 45 m round it, less of its colours) is laid on the photos' own broad colours, so that nothing jumps as
the app goes from one picture to the other. REAL: tracks, rocks, bushes, quarries, as they were on 6 December 2024. Not where a photo saw the ground
well (a slope that faces it), nor on what stands up (rocks: their photo stays), the sea and 20 m of shore, and --keep (houses: seen flat from above
they'd be lost). The version's .json gets "aboveFar": metres, where it begins at the nearest: beyond it the app goes over to this picture at flatter
angles too (photoLand.ts), and names the satellite. land_dress.py afterwards lays the fine grain over it, always. A second run starts from the picture
as it was (shore/<scene>/unsat_*). Not for a live version. LOOK at the picture: before (red: where it begins), after, 1,000 m wide; then at the page
from 18 and 28 m up.
```

## tools/land_dress.py

```text
land_dress.py <scene> <version> --over <file.splat> [--from 20] [--to 600] [--gain 1] [--pic out.jpg] [--dry]   the plain beyond the splats gets the
grain of the plain that was measured Round Ña María the splats end 75 m out. Beyond, the ground is the painted sheet, and its picture for looking down
(_above) is smooth there: photos from low down show tufts and stones only as streaks along their line of sight. From 15 m up the plain ended in a
line, textured on this side, grey paint on the other (29 Dec 2026). The splats are drawn from straight above; what is level and has no boulder on it
is the pattern. Its fine part alone (brighter and darker than the 1.2 m round it, in stops) is laid over the picture beyond, and into the gaps between
the splats: pieces of some five metres, each from another place of the pattern, blended so that neither seams nor a softer strip between them show
(three pieces at each spot, their sum divided by the root of their squared weights). The picture keeps its own broad colours, its bushes and stones;
where it has as much contrast of its own nothing is added, nor on slopes, on the sea, or on tracks (paler than the ground on both sides of them).
Green and pink patches of single photos (their light, not the ground) are taken back by --even. A second run starts from the picture as it was before
the first (shore/<scene>/undressed_*). INVENTED: that such ground goes on there is what the photos show; which tuft stands where is made up. Only the
picture for looking down, so nothing changes near the line of the photo that painted a place. No splats, but the file grows. The version must not be
live. LOOK at the picture (before, after) and at the page from 15 m up.
```

## near/far/landview.py

```text
landview.py <scene> <version> <out.jpg> " <view>" ... [-- <above picture>[@s0,s1] ...]   the painted land alone, without splats or sky, as the app
shows it from high up: drawn with the processor in 3 s, 2 GB, so it can run beside a training One row a view, one column a picture from above: first
the version's own, then those given after -- (any other _above.webp of the same land; @.05,.1: the sines of the two angles between which the app goes
over to it; by itself .015,.035 with "aboveFar" in the version's .json, else .05,.1). For the ground beyond the splats, from 15 m up. A view is "
e,n,u>e,n,u" as elsewhere. Single columns can show small teeth behind a far crest that the app doesn't: it goes from column to column by distance, the
app by the sheet's rows.
```

## tools/sky_scraps.py

```text
sky_scraps.py <scene> <in.splat> [out.splat] [--also light.splat light_out.splat] [--like 45] [--photos 2] [--to 150]   scraps of sky among the splats
Between two rocks, or over a saddle, some photos show the sky and others the ground behind. Where the sky was taken for land for a few pixels, the
training put up a small sheet in the sky's colour: from the photos' side nobody can tell it from the sky, from above it is a white patch on the ground
(first pirca of Ña María, 29 Dec 2026: 40 cm of pure white, 16 m from the middle). By colour alone such scraps can't be told from pale stones and
lichen (near/far/pale.py). By the photos they can: a stone is never where a photo looks through to open sky. So a splat goes when, in at least
--photos photos, its middle lies well inside the open sky, in that sky's colour (within --like levels), and more photos say so than have measured
something right there. Without an out file it only lists them.
--any 4 (0: not): splats of ANY colour go as well, when at least so many photos look past them to open sky that is as bright as the sky is there (a
twig is not), and three times as many as have measured something there. shore_stand.py had taken the flat top of a rock 31 m off for plain and stood
two tufts on it: brown lumps in the sky at the second pirca (29 Dec 2026). Where such splats are the only ground there is (a gap between two rocks at
the first pirca, closed half a metre too high), they aren't taken away, which would leave a hole seen from above, but let down to the skyline those
photos show.
--made e,n,r (several): the near ground, made from close photos and checked by its own steps: there only the sky's own colour goes. That gap, let
down, showed the rock face behind it that nobody ever photographed.
```

## near/far/skyline.py

```text
skyline.py <scene> [<splats version or file.splat>] [--land <version>] [--fill out.splat [--also light.splat out_light.splat]] [--out
checks/skyline/<site>_<version>.jpg]     what stands against the sea and the sky, compared with every photo taken where visitors stand. Six faults
that no other check knows (Pirca 2 of Caleta Ardiles, 30 Dec 2026: a finished scene had them all):
 TOO MUCH  splats where photos show open sea or sky: a grey wedge on top of a rock 95 m off, brown balls on a crest 45 m off. (sky_scraps.py asks for
 the sky only, and for four photos; beside a rock by the sea it is the water that shows it.)
 BLURRED   far splats with less than half of the photo's detail: a grey slab, puffs. The training makes them where it got only a few points to begin
           with.
 UNTAUGHT  large far splats at the edge of every photo that has them: soft balls on top of rocks that the frame cuts off (El aguilucho, 205 m off).
 MISSING   land in the photo, and the scene has the sea or the sky there: no splats, and the painted sheet doesn't stand before either. A ridge 190 m
           off and a headland 650 m off, which only the higher photos show over the crest before them: shore_points.py compares
           each photo with ten that look the same way, most of them stood too low to see that far, and the few points left made the slab.
           painted_hills.py can't know it (nothing is painted there), nor lost.py (it wants water all round a rock).
 SHEET     the painted ground sticking out beside a rock into the open: a smooth pillar behind a rock of which only the front was measured.
 SLITS     thin lines of sea or sky between two pieces of rock, because the farther one ends where the nearer one hid it from its photo: from higher
           up a crack opens. No photo can show them; they are looked for from places visitors reach. Without --fill it only says so, and draws the
           worst (photo, the same with the fault in red, the scene; blue: sea or sky, brown: painted land). LOOK at the picture.
--fill makes them right. What is too much goes (what only reaches out is made smaller); the sheet comes down until no two photos contradict it
(--sheet); slits are closed with a few pixels more of what stands farther back (--slits, INVENTED). What is blurred or untaught goes and is made anew
like what is missing: splats from ONE photo for each place, the one that shows it best (one_splats.py). REAL picture. The distance is measured anew
for these pixels alone, against the other photos (the depth maps compare whole squares of a photo: beside a nearer edge they give the edge's distance
to what lies behind it); between the blocks measured it is carried on. A new splat that two other photos look past goes again. INVENTED is only the
foot (--foot): behind a nearer edge a slope goes on down to the painted ground, its own picture mirrored, or water would show under it from higher up.
The distances used stay in env2/<scene>/skyline/. Nothing within --from metres of the middle is touched.
--whole all.splat --fill out.splat --cap 1999000: for a finished computer's file. Thinning chooses by what a page shows, and there a crest 185 m off
is ten pixels high: it keeps a third of its splats and half of its detail (El aguilucho, 30 Dec 2026: 2.6 square degrees, none in the whole file). So
the farthest splats (--ring) are the whole file's own again, and those of nearer places that are blurred in the thinned file only; as many of the
smallest others go as the limit asks for. Refitting the few that were left closed their holes and made them softer still.
```

## tools/land_patch.py

```text
land_patch.py <scene> <version> [--at "e,n,r;e,n,r;..."] --pic out.jpg [--mid e,n] [--half 16] [--dry]
A smudge in the painted ground, where a car or people were painted out badly (El Meteorito: a parked car, 45 to 60 m off, left a black blob and bluish
puddles on the trail), covered with ground from right beside it. --at: discs in metres (east, north, radius) that cover it. The ground is laid out as
seen from above, the discs are filled a piece at a time with ground from within ten metres, each piece the one whose rim goes best (quilt() in
shore_tops.py), in the broad colours of the rim all round, and painted back into both pictures (the land's and the one for looking from above), large
and small. Heights stay. Invented, like every patch. --beside "b0,b1,r0,r1": a stretch of far sea instead (bearings and metres), covered with the
water at the same distance to the left and right of it (a fifth value, "left" or "right": from that side alone, where the other is land; only water is
changed): only photos from eye height look out there, and what they paint is streaks (Pircas de Amaro, north, 450 to 860 m), or the sun's glitter,
burnt to a white slab (Pirca del Rubio Mugre, west, 230 to 1000 m). --above "e0,n0,e1,n1,w;...": strips (from, to, half as wide as) where only the
picture for eye height is wrong, a rock in front smeared along the lines of sight over the ground behind it: they get the picture from above, the same
ground, nothing invented (a dune at Pirca del Rubio Mugre). --top <file.splat>, with --at: the pieces come from the splats seen from straight above,
and only what they leave open is filled: for a gully or a slope behind an edge, hidden from every photo, where the painted ground is smeared all round
(second Pirca Las Locitas, 28 Dec 2026). --in "e,n;e,n;...": an outline instead of discs. --keep "e,n;...": an outline inside it that stays as it is
(what land_photo.py painted); --from keep: the pieces come from there. --from "e,n,r;...": the pieces come from these discs of painted ground alone,
which stay as they are, with their broad colours (the floor of a gully after land_drop.py: the beach seen beyond it). Without --at it only draws the
place (--mid, --half): find the smudge there. The version must not be live: files are replaced.
```

## tools/land_teeth.py

```text
land_teeth.py <scene> <land version> <finished splats> [--do] [--smooth e,n,r] [--from 6] [--reach 75] [--high .3] [--list 12]
Last look at the painted ground against the finished splats: teeth of the old sheet that stand over the rocks beside them (a dark comb on a ridge,
seen from above). shore_carve.py lowers the sheet under the rocks it has points for; between the near ground and the shore's reach few of its points
lie, there the front of a ridge went down and its back stayed, with a ragged border between them (second Pirca Las Locitas, 27 m from the pirca, 28
Dec 2026). A tooth: narrower than 2.5 m, --high metres over the ground round it, with solid splats within a metre, and higher than the highest of
them: it comes down to that. (Don't sharpen this: measured at 35 cm instead of a metre, or with a narrower window, it cut real edges on the plain.)
What is left of the comb goes with --smooth: within r metres of the place the sheet comes down to an even slope through its low points (never up).
Without --do it only lists; with it the version's _land.bin is rewritten (the first one stays as <version>_land.bin.before_teeth). LOOK at the place
before and after. Seconds, 2 GB.
```

## tools/plain_grain.py

```text
plain_grain.py <app folder> <land name> <new land name> <sheets folder> [--near 40] [--far 1500] [--also "e,n,radius;..."] [--look out.jpg]
Even ground far off that the photos saw almost edge-on: from above it is soft lens shapes and long blades. There the painting (the one for high views,
_above) gets real sand and scrub, as measured from above somewhere near by (sand.npy, scrub.npy: tools/pano_hills/sheet.py, shrubs.py), under the
place's own broad colour; where that is darker there is more scrub, not darker sand. Kept as it is: whatever still has its detail along the line of
sight, rock, slopes, water. The grain is INVENTED (real ground, but not of this place): say so. The painting for low views (_land), which is the photo
itself, only gives way where it's nothing but blades (--low).
```

## tools/ground_glare.py

```text
ground_glare.py <scene> <land version> <file.splat> [--from 200] [--reach 450] [--dry] [--pic out.jpg]
Pale ground burnt white in the painted ground's pictures, beside splats that show it in its own colour: a photo against the sun is dark and was made
up to 2.6 times as bright to go with the others, and a cream-coloured dirt road became white where the splats end (Pirca del Chango Amaro, 28 Dec
2026). Splats lie on the painted ground in many places: there the two are compared, by the painting's brightness. Where its bright parts are more than
12 grey levels over the splats', they are brought down to the splats' own colour, broad tones only (the grain stays); what is under --from stays as it
is, and so does water. 15 s. Changes the version's pictures in place (_land, _above and their small ones).
```

## tools/bare_ground.py

```text
bare_ground.py <scene> <version> --at "e,n,r;..." --points shore/<scene>/f.npz --out points.npz --into in.splat out.splat [--also in_light.splat
out_light.splat] A slope that visitors look at from the side and that has no splats, only the painted ground, which there is a smear (second Pirca Las
Locitas, the slope beside the far ridge, 28 Dec 2026). Inside the discs, wherever no splat covers it, this lays small plain discs on the painted
ground (every 8 cm) and adds them to the shore's points as made-up ones; then `shore_stamp.py <scene> points.npz out.splat new.splat --also ... --land
<version>` puts real ground of the scene, with its stones and its relief, in their place. In that order: the stamping replaces discs, it doesn't fill
empty ground. INVENTED ground. First the painted ground's own picture there: land_patch.py --at (the discs take their colour from it).
```

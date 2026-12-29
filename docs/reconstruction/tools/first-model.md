# The first model

Chapter 3. Each tool in its own words, taken from the tool itself by `tools/tool_docs.py`. Paths are relative to the pipeline folder.

## tools/msplat_photo_subset.sh

```text
Trains msplat (default settings) on a subset of a site's photos and builds the app's cut from it, to test whether
leaving photos out gives a cleaner scene (Pirka 5, 2026-11-20: weakly connected close-ups cost more than they give).
uv runs offline (from its cache): in the field there is often no internet, and a lookup then fails the run.
Usage: [ITERS=30000] msplat_photo_subset.sh <scene id> <scene dir> <name> <keep list: a text file, one photo name per line>
Output: sites_msplat/<scene id>_<name>/  (dataset/ with the kept photos and the seed points they still see,
        <scene id>.ply, <scene id>_msplat_base.splat, <scene id>_center_msplat.splat, <scene id>_cameras.json)
```

## tools/new_capture_trial.sh

```text
A first look at a new capture of a site that already has a scene: trains msplat (default settings) on the new
model's photos with every 8th held out, puts the result in the app's local switch drawn alone (no terrain: the
model is not registered to the live scene, only centred on it through GPS, tools/new_capture_frame.py), and scores
it on the held-out photos through the app's renderer (whole photo and site only).
Usage: [FRAME=<frame.json>] [HELD=<list of held-out photo names>] new_capture_trial.sh <scene id> <new scene dir>
       <photo dir> <name> "<switch label>"
  FRAME: use this frame instead of making one (a model already in another new model's frame, e.g. sfm_pick.py --old)
  HELD: hold out these photos (those the model placed) instead of every 8th, to score two models on the same ones
  KEEP: train only on the photos in this list (tools/pose_check.py's keep_checked.txt); the held-out ones come from it
  NEWSITE=1: the site has no scene yet: the frame comes from tools/new_site_frame.py, and the first model of the
    site also becomes its own scene in the app's public/local-assets/ (<scene id>_center.splat, _cameras.json)
Output: sites_msplat/<scene id>-new_<name>/ (model, frame.json, held.txt, keep.txt, scores.txt) and, in the app's
  public/local-splats/, <scene id>_new_capture_<name>.splat and _cameras.json plus the versions.json entry. A
  production server only serves files that existed when it started: make empty ones first, or restart it.
```

## tools/ply_to_splat.py

```text
Convert a trained 3D Gaussian splat .ply (Brush / 3DGS layout) into the antimatter15 .splat format
used by Splatacama, moving it into the viewer's frame on the way.

The input .ply is assumed to be in a metric East-North-Up frame (COLMAP model_aligner --alignment_type enu).
The viewer frame (see GSplatViewer.tsx) is: y points down (cameraUp [0, -1, 0]), ground plane is x-z,
the subject sits at the origin, and the scene is multiplied by 10 at load time.

.splat record, 32 bytes per splat:
  float32 x, y, z | float32 scale_x, scale_y, scale_z (linear) | uint8 r, g, b, a | uint8 quat w, x, y, z
```

## tools/splat_no_sky_sea.py

```text
A scene's whole splat without its sky and its sea, and nothing else trimmed: the shoreline, its rocks and all the
land stay, however far and however rough (the owner, 23 Nov 2026, for the viewer's "Solo splat" version, after
rejecting splat_only.py's trim to the well-seen ground).

Sky and sea are what the reconstruction has no points on: both move or have no texture. A splat is unsupported when
fewer than three model points (seen in 3 photos or more) lie within 2 m of it (1.5% of its distance from the site,
farther out). Elevation is as seen from 2 m
above the site's centre. From the scene's base splat (scenes.json build.splat) and its model (scenes.json source):

- Sky. Unsupported splats that are blue, teal or purple, or neutral white (at any elevation: the sea's far band,
  foam and glare go with them), or above 3 degrees and over 15 m across (haze sheets). Also blue splats over 3 m
  across without three points within 1 m, and clearly sea-blue ones over 1.2 m without three within 0.5 m. And
  unsupported dark splats over 2 m across that aren't warm brown: the sheets deep water trains into. Within splat_reach.py's grid also unsupported
  splats more than
  2.5 m over the ground, whatever their colour: the pale haze that trains in at the drone's height.
- Sea. A 1 m cell is water when no model point lies within about 2 m and the splats over it (below 3 degrees) are
  sea-coloured together: blue or teal, the neutral white of foam, or dark and bluish. Cells join into bodies across
  2 m gaps; a body counts as sea from --min-sea m2 with at least 30% clearly blue or white cells (smaller or greyer
  ones are a pit's shade, a grey-blue cactus, a tarp). Everything below 3 degrees over a sea cell goes, and every
  unsupported splat within 8 m of one on cells without points near (dark water, glare), and within 30 m those over
  2 m across (the dark sheets the model lays over the water). Rocks give points, so the shoreline and its rocks stay.

Writes <out.splat> and <out>.jpg (top view of the middle 600 m: what stays in colour, sea found in blue, sea-coloured
ground too high to be sea in orange; north up).

Usage: uvp tools/splat_no_sky_sea.py <scene id> <out.splat> [--grid reach/<id>_grid.npz] [--min-sea 150]
```

## tools/shoreline.py

```text
Where the sea meets the land in a scene, from the site's own drone photos, for the viewer's drawn sea.

The sea is flat, so everything is worked out on its plane, in 0.5 m cells (--cell) out to --half metres from the site.

1. Sea level. The reconstruction's points (seen in 4 photos or more) stop at the water: the sea's height is where
   their heights' lower tail ends (the 0.3rd percentile, 0.3 m lower for the swash), in the scene's own metres.
2. What water looks like here, learned from the scene itself, per photo pixel (colour and local texture, as a table):
   land examples are the pixels at the photos' own observations of points well above the sea; water examples are
   pixels whose ray reaches the sea plane, unblocked by the land's heights, far from every point and where the
   elevation model is at sea level. No fixed colours: each scene's water, foam, rock and sand train their own table.
3. Every cell is looked up in every photo that sees it (at the land's height where points give one, else on the
   sea plane; not through land in the way; steeper views count more), and the photos vote. White water that comes
   and goes between photos counts as foam, and as sea.
4. Geometry decides where it exists: cells with points over half a metre above the sea are land whatever their
   colour, and so are cells where the trained model has a dense sheet of small opaque splats above the sea.
   The votes are smoothed, specks dropped, and the sea is what is left connected in bodies of 30 m2 or more.

Writes into <out dir>:
  <id>_shore.png   R: distance from the shoreline (128 + 4/m: sea above 128, land below), G: how often the photos
                   saw white water there, B: whether the photos saw the cell (soft-edged), A: unused (255)
  <id>_sea_colour.png  the water's own colour as the photos saw it looking down, blurred (land filled from the sea beside)
  <id>_sea_photo.png  the photos' own water laid on the plane, --photo-cell metres a pixel out to --photo-half;
                   alpha: how well they saw it
  <id>_shore.json  sea level (metres above the scene's centre, east-north-up), cell, half, the far coast's reach, and
                   the sea's colour offshore looking down (deep) and seen from low down (grazing), sRGB
  <id>_shore_check.jpg  the photos laid on the plane, the decided shoreline in red, the inferred sea's edge in orange; <id>_shore_photos.jpg: it drawn
  on six photos

Usage: uvp tools/shoreline.py <scene id> <out dir> [--half 256] [--cell 0.5]
```

## tools/photo_support.py

```text
How much of each splat the photos saw: the measure behind the cleanup of a scene ("Actual", splat_actual.py).

A trained model is only pinned down where photos looked. A splat the photos saw face-on is where and what the photos
say; one they saw only edge-on, or through a gap, or in one photo alone, was free to become anything: a needle
pointing at the cameras, a blade in the air, a spark over the surf. From the cameras it is nearly invisible; from the
side, where a visitor stands, it is a feather on the skyline.

For every splat and every photo: the splat's cross-section as that photo sees it (the area of its ellipsoid
perpendicular to the line of sight, m2) times how clear the line of sight is (the transmittance a little in front of the
splat at its centre, from drawing the whole model into that photo's camera, front to back). `support` is the third largest
of those over all photos, so one or two photos don't make a splat real. `expose` is the largest cross-section it can
show a visitor: over level and downward lines of sight (10 degrees up to 40 down), all the way round.
`support / expose` near 1: the photos saw what a visitor will see. Near 0: the visitor sees what no photo did.

And colour: a splat of the real scene has its colour in every photo that sees it clear. One made to explain what moved
between photos (surf, its foam thrown up as white sparks over the rocks) or what was never there (a patch of sky
hanging over the ground) has it in the photos it was made for and not in the others. `clear`: in how many photos the
line of sight is more than half clear; `agree`: in how many of those the photo's colour there is within --colour of the
splat's.

(Recorded, not used: on gravel a splat is one pebble and the photo's pixel is the average of many, so good ground
disagrees as often as junk does.)

And how many photos, from how far apart: a rock's far top seen clear by four photos taken side by side was painted
with a few needles that look right from those four and like feathers from anywhere else. `spread` is the
root-mean-square angle (radians) between the lines of sight of the photos that see the splat clear and their mean.

Writes actual/<id>_support.npz, arrays in the order of the splat file: support, best (the largest), expose, views (in how
many photos the splat's centre was in the frame), clear, agree, spread.
With --render N it also draws N photos' views of the model (and of the model without the splats named in --drop, an
npz with a boolean `drop`) beside the photos, as a check that the cameras are right and of what a cleanup changes
from the photos' side: actual/<id>_support_views.jpg and the mean absolute difference per view.

Usage: uvp tools/photo_support.py <scene id> [--splat file] [--width 500] [--render 6] [--drop file.npz]
```

## tools/splat_actual.py

```text
The scene as the viewer shows it by default ("Actual"): the model cut where it stops looking good, in one piece.

What it has to be (23 Nov 2026): the sensible crop of the scene, without floating splats or other junk, cut where it
stops looking good and not merely by distance, without holes in it and without islands beside its one surface.

From the model without its sky and sea (splat_nosky/<id>_shore.splat where shoreline.py found a sea, else
<id>_nosky.splat):

1. Where it holds a surface. A 1 m cell counts when the splats under 6 m hide it from above and it has detail for its
   distance from the site: splats no larger than 0.6 m + 1 m per --grow metres, --fine per m2 scaled down by that size
   squared. (The first rule, 6 opaque splats under 0.6 m per cell, was the ground the photos stood over and cut houses,
   roads and slopes that look right from the site; it is kept in tools/attic/splat_actual_tight_cut.py.)
2. One piece, no holes. Ground is where over --share of the cells around are such (7 m around at the site, 21 m far
   out); holes are filled, slots under 10 m closed, necks under 4 m cut, and the piece that holds the site is kept,
   its edge smoothed. The sea found by shoreline.py joins: rocks of 15 m2 or more within 60 m of the main land stay.
   Everything in the footprint stays, good or not: a poor patch inside is still ground.
3. Inside the footprint the model stays as "Solo splat" has it, but for what a visitor sees as junk (20 Dec:
   nothing may look worse than in "Solo splat"). Out go: what
   shows as flecks or wisps against the sky from where a visitor stands or flies (tools/visitor.py, which draws the
   kept model from some 150 viewpoints over the footprint; --no-visitor skips it); sky left hanging over the ground;
   the surf's pale needles and foam sheets within 25 m of the sea; the gross cases (very large, faint and wide in the
   air, hanging, underground, reaching past the edge); floaters (bodies of touching splats with no part at the
   ground's height); and whole standing bodies on a skyline of which the photos saw next to nothing well. (Until 20 Dec a splat also had to be backed
   by the photos, tools/photo_support.py: that rule
   took a fifth of what a visitor sees of Pirka 5, the hill's top and Pozo Agua Dulce's road with it, and what it
   left of those surfaces were the shards on the skylines. It is kept in tools/attic/splat_actual_photo_backing_rule.py;
   the photos' say now only draws the crop, 2b.)
4. Toward the land side of the cut the splats fade out over the last 2.5 m.

With a sea (sea/<id>_shore.npz) also writes the sea's maps for this cut, as <id>_actual_*: offshore rocks that
were cut become sea, and the shore map's alpha marks the footprint. For every scene it writes the terrain's map of
the cut, sea/<id>_actual_cut.png: the viewer draws the scene's terrain around the footprint and, lowered, under it.

Writes actual/<id>_actual.splat, actual/<id>_actual.jpg (top view: kept in colour, cut in dark red, outline white).
Usage: uvp tools/splat_actual.py <scene id> [--grow 25] [--fine 6] [--share 0.55] [--support 0.35] [--views 8] [--why out.npz]
```

## tools/splat_skirt.py

```text
The ground around and under a cut scene, made from the model itself: a fine mesh's heights and a picture from above.

Why: the app's terrain near a site is the 30 m elevation model with the drone photos' mosaic laid on it. Its picture
of the ground is displaced from the model's (rocks and paths drawn twice, side by side), and its mesh cannot follow
the model's ground, so wherever the model has a gap or fades at its edge a second, misaligned layer shows (23 Nov
2026: a double layer, visibly out of line). The skirt is the same ground as the model's, seen from above, on the model's own heights; whatever
the cut or the cleanup took out is still there as a picture lying on the ground, in place.

From the model without sky and sea (the input of splat_actual.py) and that tool's grids (actual/<id>_actual_grid.npz),
on the same 1 m grid:
- heights: the model's ground. Where the kept model covers a cell, the 25th percentile of its ground splats less
  0.15 m, so the skirt lies just under it; elsewhere the median. Under the sea as drawn, 1.5 m below sea level, so the
  shore's slope runs into the water. Over the outer 30 m of the model's reach the heights ease into the terrain's own.
- picture (--pixels square, default 4096): the model drawn straight down, top first: opaque splats under 6 m that are
  not sky-blue in the air nor more than --tall m over the ground. Gaps filled from beside them.
- alpha: 1 where the model has ground, fading to 0 over the outer 8 m of its reach (there the skirt lies on the
  terrain's own surface, a hand over it).
Writes sea/<id>_actual_skirt.jpg, _skirt_alpha.png, _skirt_height.bin (float32, rows south to north, metres over the
scene's centre) and _skirt.json; and rewrites the cut map's B (sea/<id>_actual_cut.png): the terrain goes 3 m under
the skirt wherever the skirt is solid, and stays where it is under its fading rim.

Usage: uvp tools/splat_skirt.py <scene id> [--pixels 4096] [--tall 3]
```

## tools/sky_gradient.py

```text
The sky's colours over a site, by height above the horizon, read from the site's own photos, for the viewer's
synthetic sky: a smooth gradient in the colours of the day the photos were taken, with the app's own clouds over it.

Every photo pixel whose ray points above the horizon and that looks like sky (not darker or warmer than sky can be)
goes into a 2-degree bin of elevation; each bin's colour is the mean of its bluer 60% (the clear sky between the
clouds; under an overcast, the overcast). Above the highest bin the sky deepens toward the zenith as clear skies do;
below the horizon it turns to the land's own colour in haze (from the cut model, actual/<id>_actual.splat).

Writes sea/<id>_sky.json: {"gradient": [[elevation degrees, r, g, b], ...]} (sRGB 0-255, -90 to 90).
Usage: uvp tools/sky_gradient.py <scene id>
```

## tools/app_new_site.py

```text
Adds (or updates) a site in the app's landmarks.json for a first look at a capture that has no scene yet, as a
local test entry: `localOnly` (never on the deployed site), no terrain, the scene drawn from
public/local-assets/<id>_center.splat in the offline build (NEXT_PUBLIC_LOCAL_ASSETS=1). Copies the capture's preview
there too. Don't commit these entries: a real site gets its entry from build_scene.py once it has a cut and terrain.

Usage: python3 tools/app_new_site.py <app dir> <site id> "<name>" <frame.json from new_site_frame.py> <preview.jpg>
```

## tools/site_masks.py

```text
Masks of the part of each photo that the app draws from the splat: the ground within --radius metres (horizontally)
of the site centre, where beyond it the app's terrain mesh takes over. The ground is a plane fitted to the model's
points inside that radius; each pixel's ray is cut with it. Writes <out dir>/<photo stem>.png (white = site) for
eval_views.py --masks, so a trainer is scored on what visitors see of its model and not on the far ground.

Usage: site_masks.py <dataset dir with sparse/0> <out dir> --center x y z --radius 28 --photos DJI_0019.JPG ...
```

## tools/eval_views.py

```text
Score a trained .ply against photos through the app's renderer (Spark, viewer-test/spark.html), each photo drawn
from its exact pose and pinhole intrinsics at the dataset's resolution: PSNR, SSIM and LPIPS per photo and their
means, and the PSNR left after the best affine colour change of the render (exposure and white balance taken out).
For photos held out of the training, this is the number that says how the model will look in the app; a
trainer's own evaluation says how it looks in the trainer.

Usage: eval_views.py <dataset dir with sparse/0 and images/> <file.ply relative to viewer-test/, in the model's frame>
       <out dir> --photos DJI_0019.JPG ... [--blur plain|aa] [--renders <dir of ready renders named <photo stem>.png>]
With --masks <dir> (tools/site_masks.py) each photo is also scored on its masked part alone: the ground the app draws
from the splat, leaving out the far ground that the terrain mesh replaces.
With --renders nothing is drawn: the given pictures (e.g. Brush's eval_30000/) are scored instead. Draw and score
in two runs (--render-only, then --renders <out dir>): pycolmap and torch each bring an OpenMP runtime and crash
together in one process.
```

## tools/eval_sheet.py

```text
Side-by-side sheet of held-out views: one column per render folder (eval_views.py output), and per photo one row of
whole frames and one row of 1:1 crops from the frame centre. The first column is the photo itself.

Usage: eval_sheet.py <out.jpg> <dataset dir> --photos DJI_0043.JPG ... --cols "label=dir" ... [--crop 480]
```

## tools/compare_sheet.py

```text
Two folders of renders of the same views side by side, one row per view: the first folder on the left, the second on
the right, each labelled with its folder and file name. For comparing two models of a scene rendered by render_views.py
with the same rings.

Usage: compare_sheet.py <out.jpg> <left folder> <right folder>
```

## tools/topdown_ply.py

```text
Top-down orthographic render of a trained .ply in ENU meters, north up, 1 m grid (red every 5 m), crosshair at center.
```

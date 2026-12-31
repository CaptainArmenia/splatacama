# Looking at a scene, and finding out what is wrong

Chapters 8 and 9. Each tool in its own words, taken from the tool itself by `tools/tool_docs.py`. Paths are relative to the pipeline folder.

## tools/scene_check.py

```text
scene_check.py <scene> [<new version>] [--live v6] [--land v9] [--out checks/scene/<site>.jpg]          one scene, the new version beside the live one
scene_check.py --all [--write SCENE_STATE.md] [--only pirca2-02,pirca2-08]                               the live version of every scene, as a table
(--only: just these rows anew, after a publish)

What the repairs of December 2026 taught to look for, in one run of about a minute, on the processor alone. Every line that wants a look begins with
LOOK; without one the numbers are fine, which is no reason not to look at the picture. The picture: the splats alone, live above new, from eye height
at the edge of the visitor's circle (four sides), from the farthest zoom, from close by and from straight above. Light blue is where there is no splat
and the painted ground shows through.

- how many splats: a computer's file at most 2,000,000 (more needs a tree that doubles the download), a phone's at most 1,000,000
- solid: the share of the ground within 14 m (and out to the visitor's circle) that the app reads as ground at all (its second-highest solid splat per
  10 cm). The well had 38% when the owner found it sparse
- open: the share of the ground in a visitor's pictures where no splat covers the painted ground, by how far that ground is from the centre; and the
  same from straight above
- needles: how much of the near ground's face is made of splats over 5 times as long as wide
- under: firm splats that lie under the painted ground, which then hides them (the feet of walls)
- hidden places: spots of 3 m2 and more, within 63 m, where most splats lie under it (the floor of the ravine beside El Meteorito, 10 m deep):
  near.sink --also lowers it there
- air: clumps of solid splats within 20 m that touch neither the ground nor anything standing on it: floaters, plates in front of the cameras
- hills: of the hills, slopes and rocks from 24 to 450 m out that a visitor sees at eye height, how many are splats and how many only painted on the
  sheet of land (tools/painted_hills.py lists the places). Every
  scene the far ground was made for (tools/far_ground.py) has 94 to 100 % of them as splats; Ña María had 11 % when the owner found its hills smooth
  and synthetic (29 Dec 2026)
- phone: places from 20 to 450 m out, of 4 m and more, that are solid in the computer's file and nearly bare in the phone's. (Every rock beyond 270 m
  was missing from the phone's El Meteorito, with the old painted
  cones in their place, and nobody noticed, for the pictures looked at were the computer's.)
Where a visitor's camera can be comes from the app's own rule: visitor.limits().
```

## tools/visitor.py

```text
A scene's splats drawn from where a visitor stands (not from the photos' cameras, as photo_support.py does): the
loader and the rasteriser shared by visitor_probe.py and splat_clean.py.

Everything is in metres east, north, up from the scene's centre. A view is a pinhole camera at `eye` looking at
`to`, level (no roll), with a vertical field of view like the app's (50 degrees).
```

## tools/look.py

```text
look.py <site> <out.jpg> <view> ...   pictures of a site with a given version of its files, in the trial app (port 3060: next start -p 3060 in
~/repos/splatacama-surroundings), its own files swapped. VER=v4 (land, sky), SPLAT=v3 (default: VER), LIGHT=1, QUERY=lod=6000000 (draw all of a large
file), SIZE=1920x1080 SCALE=1 for large ones. A view: "e,n,u>e,n,u" (from > towards); prefixed L the land alone, S the splats alone.
```

## tools/lookp.sh

```text
lookp.sh <site> <out.jpg> <view> ...   look.py with the Playwright version that fits the installed browser (VER, SPLAT, LIGHT, COLS as there)
```

## tools/look_round.sh

```text
look_round.sh <site> <out.jpg> <height> <distance> <bearing> ...   the scene seen across the site towards each bearing (tools/look.py, its VER, SPLAT,
LIGHT)
```

## tools/visit_round.py

```text
visit_round.py <base> <computer|phone|headset> <out dir> <site> [steps]   opens a scene as a visitor does, on any address (the live app too), and
drags the view all the way round: <site>_<which>_<k>.jpg at each step, then two from higher up. Prints files loaded, errors, load time. Needs no
__trialView. headset: a Quest's browser before entering VR (its own file is loaded; the VR view itself is not tried).
```

## tools/visit.sh

```text
visit.sh <base> <computer|phone|headset> <out dir> <steps> <site> ...   visit_round.py for several sites, with the Playwright version that fits the
installed browser
```

## tools/round_view.py

```text
round_view.py <scene> <out.jpg> <e,n,u> <a.splat> [<b.splat> ...] [--n 8] [--far 7] [--up 30] [--size 460x300] [--angle 50] [--from 0]
Something people made (a wall, a deck, a tent, a boat) from every side, each file in a row of its own: n places round it, `far` metres off and `up`
degrees above it, without the page and its painted ground (gaps are magenta).
near_better.py judges by the photos and is blind on the sides few of them saw: at Pirca Caleta Ardiles the deck and a pirca's outer wall, crisp in the
live scene, had dissolved on just those sides (27 Dec 2026). 10 s for two files.
```

## tools/detect_dir.py

```text
detect_dir.py <directory of pictures> <sheet.jpg>   people and vehicles in finished pictures (whole and in overlapping parts), with a sheet of what
was found. Run with the environment of near_people.py, through tools/capped.sh
```

## tools/vr_shots.py

```text
Screenshots of a site's VR mode, in an emulated Meta Quest 3 (Meta's IWER runtime injected into Chromium).

Usage: vr_shots.py <base url> <id> <out prefix> ["step,step,..."]
  steps: yaw:<degrees> turns the head (left positive), pitch:<degrees> tilts it (up positive),
         walk:<x>:<y>:<seconds> pushes the left stick (y negative is forward), wait:<seconds>,
         js:<expression> or jsfile:<path> runs in the page, shot:<name> saves <out prefix>_<name>.jpg (both eyes, side by side).
  Default: a look round the horizon.
Environment: UA=<user agent> (default a Quest 3's); EYE="1260x1320" the size of one eye's image (0.75 of the Quest 3's default 1680x1760);
  LOCAL_FILES as in app_shots.py.
The emulator's file: viewer-test/iwer.min.js (iwer 2.7.0 from jsdelivr). Run with playwright:
  uv run -q --no-project --python 3.12 --with playwright==1.63.0 python tools/vr_shots.py ...
This shows what VR draws, not how fast the headset draws it.
```

## near/far/both.sh

```text
both.sh <scene> <new version> <out folder> [how many=6]   live left, new right, from places a visitor can reach (reach.py), the computer's and the
phone's files: w_<scene>.jpg, w_<scene>_light.jpg (trial app on 3060); the views stay in w_<scene>.txt. ROUND=1: all round to the horizon instead,
eight headings from UP=1.8 m above the ground: r_<scene>.jpg. OVER=1: from HIGH=8,20 m up, eight headings each, as far out as a visitor can look from
there (over.py): o_<scene>.jpg. AT=<file>: from the places in that file, one <e,n,u>><e,n,u> to a line: p_<scene>.jpg. NEAR=1: from where things are 2
to 4.5 m off (up_close.py): n_<scene>.jpg, n_<scene>_light.jpg; numbers over the usual views don't show what is lost there. FULL=1: the computer's
file alone; PHONES=1: the phones' file alone; NEW=1: the new version alone, four views to a row
```

## near/far/up_close.py

```text
up_close.py <scene> <file.splat> <painted land's version> [how many=4]   places from which the app's camera looks at things 2 to 4.5 m off
(near_keep.stands: its own rule), nothing nearer than 1.2 m, at least 4 m from each other. Printed as "e,n,u>e,n,u", for lookp.sh; NEAR=1 both.sh
takes its pictures. Why: the numbers are averages over the views visitors have most, from 8 to 40 m off. At Pirca del Rubio Mugre a computer's file
learned down from 3.0 to 2.0 million splats looked the same in all of those, and its gravel and bushes had turned to bristles from 3 m away (30 Dec
2026).
```

## near/far/emptied.py

```text
emptied.py <scene> <before.splat> <after.splat> [--least .6] [--to 190]   places that lost most of what covered them: for every square metre from
above the splats' area times their opacity, before and after; joined into spots, the worst first For what no picture's average shows. Eight small
rocks were gone from the bay at Pirca 1 of Caleta Ardiles, and every number had got better: they fill a hundredth of a percent of a visitor's picture
(31 Dec 2026; the rule that threw them out is described in tools/least.py). LOOK at the first ones listed when they had more than some fifty splats.
Ten seconds, 1 GB.
```

## near/far/lonefull.py

```text
lonefull.py <scene> <land version> <thinned.splat>[,<another>…] [--least .9]   do the small rocks in the sea (shore/<scene>/lone.splat) still cover
what's behind them after the thinning? Each rock drawn alone from where visitors stand (4, 14 and 30 m up, three bearings): how much of its whole
shape is closed, whole and thinned. Prints the ones with holes
```

## near/far/reach.py

```text
reach.py <scene> <file.splat> <painted land's version> [how many=6] [--from 35] [--all]   views the app's camera can really take (near_keep.stands:
its own rule), those that between them show most of what lies beyond --from metres. Printed as "e,n,u>e,n,u". The camera always looks at a point near
the middle (visitor.limits: target, target_up), so far rocks are only in the picture from low down. A view from 25 m up towards the horizon looks fine
in a test and no visitor gets it.
```

## near/far/reachable.py

```text
reachable.py <scene> <file.splat> <painted land's version> "<e,n,u>" ... [--whole unthinned.splat] [--r .8] [--of 384] [--head 128] [--pic out.jpg]
Can a visitor see these places at all? near_better.py's worse.jpg compares two files from all sides, also from where the app never lets a camera go:
the outward side of an outcrop whose foot lies outside the visitors' circle looks bad there and nobody ever sees it (the first Ña María pirca, 29 Dec
2026: six places; near_keep.py had thinned them on purpose).
  --of     so many views the page's camera can take (near_keep.stands: visitor.limits, the app's own rule), --head so many of someone with a headset,
           on their feet anywhere in the circle.
  Printed for each place (all splats within --r metres of it): in how many views it shows, the largest share of a picture it fills, and that view as
  "e,n,u>e,n,u" for lookp.sh and cpu.py.
  --whole  the same scene before thinning: the views in which the place shows most are drawn from both, and the grey levels between them, in blocks of
           4 pixels where the place is, are printed. --pic: those pieces, whole left, thinned right.
Views given with a leading space (" -12,3,-1"): the minus.
```

## near/far/from_inside.py

```text
from_inside.py <scene> <out.jpg> <a.splat> <b.splat> ...     eight views outward from inside the visitors' circle, splats alone on magenta: is what a
check calls torn or thin really visible to anybody? A visitor's camera never leaves its circle (visitor.limits: `around`), and on the page it looks at
something near the middle. The comparison with the photos (near_better.py, worse.jpg) looks from where the drone was, from outside too, so it also
lists the back sides of walls that no visitor can see: the thinning takes most there, on purpose. At Las Pircas (29 Dec 2026) it showed a corral and a
wall in rags, 17 to 24 m from the middle, and a scan said 3.7% of the ring outside the circle was badly off; from these eight places the thinned file
could not be told from the whole one. Whole file first, thinned one second. Two pictures: <out>_0.jpg (north round to south), <out>_1.jpg (south round
to north). GROUND=<height of the ground near the middle> if it isn't about 0; Z=<pixels wide each>. Processor only, 30 seconds, about 4 GB for eight
million splats.
```

## near/far/highviews.py

```text
highviews.py <scene> <file.splat> <land version> [n=6] [least height above the middle=8]   views the app's camera can really take from as high up as
the horizon still shows, spread all round. For judging what only shows from high up (the far painted ground, the satellite's, the dressing): the lines
it prints go straight into landview.py, cpu.py, lookp.sh or a both.sh AT= file (they begin with a space, for the minus sign). From higher or looking
farther out no visitor ever sees the scene. 5 s, 3 GB.
```

## near/far/round.py

```text
round.py <scene> <file.splat> <land version> [eye height=1.8] [how many=8]   views that look all round: from the far side of the visitor's circle
across the middle and out to the horizon, one for each heading. reach.py picks the views that show most shore, all of them with a visitor's own
framing; what is wrong elsewhere on the horizon only shows here
```

## near/far/over.py

```text
over.py <scene> <file.splat> <land version> [heights=8,20] [how many headings=8]   views from above that a visitor can really take, those that look
farthest out: from the edge of their circle, across the middle, at the farthest point the camera may look at. Behind the edge of a headland or a
terrace the painted ground can be a false ramp of combed streaks that only shows from there (ledger, "A ramp where a cove or a gully should be").
reach.py picks views that show most shore, round.py looks level, which nobody can do from high up. both.sh: OVER=1
```

## near/far/outward.py

```text
outward.py <scene> <out.jpg> <e,n,u> <a.splat> [<b.splat>...] [--n 8] [--pitch -10] [--angle 60] [--size 640x400] [--cols 4] [--first 0]: looking out
all round from one place, each file in a row of its own (gaps are magenta)
```

## near/far/people.sh

```text
people.sh <out folder> <scene>=<version> ...   the last check for people and vehicles before publishing (ledger, section 10): each scene photographed
in the trial app (3060) at 3200x1800 from 8 places visitors can reach, all round at eye level and all round from 24 m up, then tools/detect_dir.py
over all of them (one run on the graphics chip, waits its turn). About 3 minutes a scene and 2 for the search. LOOK at <out folder>/found.jpg: rocks
and birds get found too
```

## near/far/differ.py

```text
differ.py <out.jpg> <a.png> <b.png> <views stacked in them> [--n 32] [--w 150] [--zoom 3] [--skip 0]   two versions of the same views (lookp.sh with
COLS=1): the places where they differ most, enlarged side by side, a left and b right. For "nothing may have got worse": small scraps far away are
lost in a whole picture. Each place is taken once (what's within --w pixels of it is left out); --skip: go on after the first so many. Prints view and
place (shares of width and height, as near/far/whosplat.py wants them for 16:9)
```

## near/far/cpu.py

```text
cpu.py <scene> <out.jpg> "<e,n,u>e,n,u>@x0,y0,x1,y1" ... -- <a.splat> <b.splat> ...   splat files alone, drawn by the processor on magenta (what
shines through), side by side; parts of a 16:9 view, 50 degrees high; Z=1600 pixels wide each
```

## near/far/hit.py

```text
hit.py <scene> <land version> "<e,n,u>e,n,u" x,y [x,y ...]   where the line of sight of a pixel of a 1600 x 900 page picture meets the painted ground
```

## near/far/seen.py

```text
seen.py <scene> <e,n,u> [out.jpg] [metres round it = 6]   which photos show a place: where in them, how far, what depth was measured there (and what
the mask says); with crops of the best ones
```

## near/far/spot.py

```text
OPEN=1 spot.py <scene> <e,n,u> <half size m> <out.jpg> [most] [names,to,leave]   one place in every photo that has it in its picture, full size,
nearest first: cross on the place, name, distance, and what the measured depth says there (in front of it, at it, or past it)
```

## near/far/pv.py

```text
pv.py <scene> <site> <out.jpg> <half width in metres> <land>:<splats>[,<land>:<splats>] "<photo's digits> e,n,u" ...   a place as a photo shows it and
as the page draws it from the photo's own spot (photo | first version | second …), a row each. The surest look at what a scene lost or made up
```

## near/far/who.py

```text
who.py <points.npz>[,<points.npz>...] "<e,n,u>e,n,u>" <x,y> ...   the points that a view's pixel (shares of width and height, 16:9, 50 degrees high)
meets, front to back, in each file: how far, where, facing how, measured or filled
```

## near/far/whosplat.py

```text
whosplat.py <scene> <file.splat> "<e,n,u>e,n,u" <x,y> ... [--from other.splat]   the splats a view's pixel (shares of width and height, 16:9, 50
degrees high) is made of, front to back: how much each gives, how far, where, how large, its colour; with --from: whether each is in that file too
(same bytes)
```

## near/far/kinds.py

```text
kinds.py <out.jpg> <zoom> "<e,n,u>e,n,u" <points.npz> [...]   a scene's points as discs from a visitor's place, enlarged: their colours; measured
(green), made up and seen by no photo (red), made up and seen (orange); which way they face (bright: up, dark: level)
```

## near/far/what.py

```text
what.py <scene> <land version> "<e,n,u>e,n,u>" <x,y> ...   what the painted ground is where a view's pixel (shares of width and height, 16:9, 50
degrees high) meets it: place, height over the sea, slope, water or not, and the splats before it (SPLAT=<file>)
```

## near/far/steps.py

```text
steps.py <scene> <old land version> <new land version> "<e0,e1,n0,n1>" <out.jpg> [metres a pixel=.05] ["e,n>e,n" ...]   the painted ground seen from
above, coloured by its height over the sea (0 to 6 m) and lit from the side so that steps show: old, new, new with the shore's points (white measured,
black splats, pink made up). For each line given: heights along it, old/new
```

## near/far/roll.py

```text
roll.py <scene> <out.jpg> <eye height over the sea> <from deg> <to deg> <land version> ...   the painted ground all round as seen from the middle,
flat (no relief): bearing across, angle under the horizon down; versions one under the other. DEP=.4,14: from how far to how far under the horizon, in
degrees
```

## near/far/tex.py

```text
tex.py <site> <land version> <out.jpg> <b0,b1 bearings> <r0,r1 metres>   the land's two pictures (as from the ground, as from above) and which photo
painted what, cut out by bearing and distance
```

## near/far/pic.py

```text
pic.py <scene> <land version> <out.jpg> <bearing from> <bearing to> <r from> <r to>   the painted ground's two pictures there (from the ground above,
from above below), with lines every 10 m and every 10 degrees; water that is not marked as such in red
```

## near/far/patch.py

```text
patch.py <scene> <out.jpg> <e,n> <half> <px> <land> ...   the painted ground round a place, from above, as the app colours it (own picture beyond 18
m, the middle one inside), and its height over the sea; one row for each land version
```

## near/far/plan.py

```text
plan.py <scene> <out.jpg> <e0,n0,e1,n1> <points.npz> ...   measured points from above, highest on top, one panel a file (filled ones orange), a line
every 5 m; last panel: how many photos measured each half metre at all (stereo_full, before any agreement), white none
```

## near/far/heights.py

```text
heights.py <scene> <e,n> ... [R=.5]   what height each photo's depth (stereo_full) gives for a place, within R metres of it on the plan: photo, how
far, how steeply it looks down, how many of its pixels, lowest tenth, middle, highest tenth
```

## near/far/votes.py

```text
votes.py <scene> <photo> <e0,n0,e1,n1>   a photo's measured places within a box on the plan: how the other photos vote (measured there too, looked
through, something before it), photo by photo
```

## near/far/deep.py

```text
deep.py <scene> <out.jpg> <photo> <photo> ... [BOX=e0,n0,e1,n1 FROM=near_a]   photos beside their measured depth (stereo_full) drawn as a lit surface;
red outline: the pixels that fall in the box on the plan
```

## near/far/exact.py

```text
exact.py <scene> <points.npz>   how far the depths of single photos are from the surface that many photos agreed on, by distance: what a photo may
differ before it can deny a point
```

## near/far/feet.py

```text
feet.py <scene> [land version]   where the water really stood at the rocks' feet when the photos were taken, against the scene's sea level (metres;
minus = lower): measured rock right over water in the masks, by distance and bearing
```

## near/far/follow.py

```text
follow.py <scene> " e,n[,r]" ...   how many of the shore step's points are left round a place after each of its stages (w measured, s picked, p
pressed, g gaps closed, f full, l light), and the trained splats (x, xl), the scene's files if named with --files
```

## near/far/crop.py

```text
crop.py <out.jpg> <zoom> <picture> x0 y0 x1 y1 [<picture> x0 y0 x1 y1 ...]   pieces of pictures enlarged, side by side
```

## near/far/duo.py

```text
duo.py <live.jpg> <new.jpg> <out.jpg> [1,2,4] [cols=2 rows=3]   pairs from two sheets of views.sh: live on the left, new on the right, one row per
view
```

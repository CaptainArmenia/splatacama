# Building a scene: from drone photos to the app

How the 3D scenes in this app are made, written for someone (a person or an agent) who starts with nothing but a folder of photos and wants the result the live scenes have. It holds what several months of building, breaking and repairing 18 scenes taught: what to run, in which order, why each step exists, how each method works, what to look at, and what was tried and turned out worse.

Read this page first, then the chapters in order. Before you repair a single flaw, look it up in [08-repairs.md](08-repairs.md).

| Chapter | What is in it |
|---|---|
| [01-setup.md](01-setup.md) | Machine, software, models and their licences, folders, settings, the memory guard |
| [02-photos-and-cameras.md](02-photos-and-cameras.md) | What to photograph, sorting the photos, camera positions, the scene's own coordinate frame |
| [03-first-model.md](03-first-model.md) | The first trained splat model of the whole site |
| [04-land-and-sky.md](04-land-and-sky.md) | The land out to the horizon and the sky, measured and painted from the same photos |
| [05-near-ground.md](05-near-ground.md) | Ground, walls, plants and rocks near the visitor, measured and trained again without needles |
| [06-hills-cliffs-shore.md](06-hills-cliffs-shore.md) | Hills, cliffs, far rocks, the shore and the sea as real splats, for every scene |
| [07-finished-files.md](07-finished-files.md) | Joining, thinning to a budget, letting what is left learn to look like the whole, the versions for phones and headsets |
| [08-repairs.md](08-repairs.md) | Flaw, cause, repair: the table to look in when something looks wrong |
| [09-checks.md](09-checks.md) | How to look at a scene before anyone else does, and which numbers to trust |
| [10-publishing.md](10-publishing.md) | File names, upload, the app's data, going live |
| [11-lessons.md](11-lessons.md) | What was tried and was worse, and how the checks fooled us |
| [12-scenes.md](12-scenes.md) | What each live scene has had done, its numbers and its settings |
| [13-files-and-formats.md](13-files-and-formats.md) | Every file a scene consists of, byte by byte where it matters |
| [14-what-it-looks-like.md](14-what-it-looks-like.md) | Pictures: each common flaw beside the finished work. Look at these before judging a scene |
| [15-moving-sea.md](15-moving-sea.md) | How the photographed sea moves at eight places, from a flat beach to open water below a hill: what was measured on real waves, how it is drawn, what it costs, what is invented |
| [tools/](tools/README.md) | Every tool of the pipeline in its own words, grouped by step |

The scripts are in this repository, in [pipeline/](../../pipeline/README.md). The photos and the measurements are **not**: hundreds of gigabytes, in one folder on the machine that builds the scenes, called *the pipeline folder* here (`~/datasets/pircas-work`). The scripts run from there, too; those in the repository are copies. Every path in these pages that isn't a link is relative to that folder.

## What a finished scene is

A visitor opens a place, sees it from a few metres away, walks round it, zooms out to some 45 m, looks at the horizon, or stands in it with a headset. What they see is put together from three things, all made from the photos of one drone flight:

1. **Splats** (small coloured, half-transparent discs; "Gaussian splatting") for everything that has shape: the place itself, the ground near it, bushes, rocks, hills, cliffs, rocks in the sea, out to about 450 m. 1.2 to 3.4 million on a computer, one million on phones and headsets.
2. **The painted land**: one sheet of ground from 18 m out to the mountains, with a picture on it for eyes near the ground and another for eyes high above. It shows between and behind the splats, and carries everything too far away for them. Where a far coast looked like a smooth dune in it, that coast is a few layers of its own in front of it ([chapter 6](06-hills-cliffs-shore.md)).
3. **The sky** of that day, as photographed, with whatever lies beyond 3 km in it.

Nothing is generated where a photo exists. What no photo shows is filled in, and is called *invented* whenever the scene is described.

## The standard

These rules come from the project's owner, most of them after a version that broke them. They are not negotiable, and most can't be measured, so look.

- **The surroundings have to look right, always.** Hills, cliffs, slopes and far rocks are real splats with real texture, not smooth painted cones. This holds for every new scene and every reprocessed one, by the sea or inland. A scene whose hills are only painted isn't finished and isn't shown.
- **No floaters, no needles, no holes, no see-through walls, rocks or bushes.** Not from where the photos were taken, but from where visitors stand.
- **Never cut good land to tidy an edge.** No islands, no veils, no tight crops. The whole trained scene is what every other version is compared with: if a tent or a wall looks better in it, the cleanup did damage.
- **Never take away part of a solid surface because "no photo backs it".** That rule once made holes in every tent.
- **The sea looks real before it does anything else.** It is the photos' own picture, and it is still. No drawn waves, no drawn foam. It may move only where the movement was measured on that shore's own waves and the owner has said yes to that scene: so far the eight places of [chapter 15](15-moving-sea.md).
- **The camera is never limited in angle**, only in distance and by the ground.
- **Quality never changes visibly while someone watches.** No cutting splats on the fly.
- **Say what is invented.**
- **Show first, publish when told.** A new version stands beside the live one on a local address until the owner says yes. Live files are never overwritten.

## The way through, on one page

Times are for one site with 100 to 180 photos on an Apple M5 Pro with 48 GB, on mains power.

| | Stage | Command | You get | Time | Stop and look at |
|---|---|---|---|---|---|
| 1 | Sort the photos | `tools/new_scene.py <site> <Name> --photos <folder>` | the photos under the names the tools expect, a plan of where they were taken, their light in the order taken | minutes | `layout.jpg`: one place, seen from all round; one light; nobody in the way |
| 2 | Camera positions | the same, `--from cameras` | where each photo was taken, in metres | 10 to 40 min | the photos left out, the plan with its grid |
| 3 | First model | the same, `--from frame` | centre, size and north; a trained model of everything; the scene's entry in `scenes.json`; the model without sky and sea | 30 to 60 min | the model from all sides, in the trial app |
| 4 | Land and sky | `tools/surround_all.sh <scene> <site> <site>_land_v1` | land to the horizon, sky, floaters out, app files | 15 to 30 min | sky and sea masks before it goes on, the horizon all round after it |
| 5 | Near ground | `tools/near_ground.py <scene> --new n1` | sharp, solid ground, walls and plants to 14 to 32 m | 40 to 90 min | `people.jpg` (it stops there) |
| 6 | Hills, cliffs, shore | `tools/far_ground.py <scene> --new n1 …` | real rock and hills from there to 450 m; both files thinned, then taught to look like the whole; app files; all checks | 70 to 110 min, half of them for the thinning and the learning | `preview.jpg` (it stops there), then every picture the log names |
| 7 | Check | `tools/scene_check.py`, `tools/painted_hills.py`, pictures all round | numbers and pictures, new beside live | 15 min | everything in [09-checks.md](09-checks.md) |
| 8 | Show | the app on a local port | the owner's answer | | |
| 9 | Publish | [10-publishing.md](10-publishing.md) | live | 15 min | the live page once, as computer and as phone |

Stages 5 and 6 belong together: `near_ground.py` starts 6 by itself. Leaving 6 out needs a reason, given on the command line (`--near-only "<why>"`).

### A new place

```sh
cd ~/datasets/pircas-work
python3 tools/new_scene.py my-place My_Place --label "Pirca X" --clock -3 --photos <folder>   # stops at layout.jpg
python3 tools/new_scene.py my-place My_Place --label "Pirca X" --clock -3 --from cameras      # stops at the photos left out
python3 tools/new_scene.py my-place My_Place --label "Pirca X" --clock -3 --from frame        # first model, settings; stops with the model in the trial app
TO=points tools/surround_all.sh my-place my-place my-place_land_v1                            # depths and masks: look at sky_land.jpg and sea_land.jpg
tools/surround_all.sh my-place my-place my-place_land_v1 heights                              # land, sky, floaters, app files
tools/uvp.sh tools/near_ground.py my-place --new n1 --live v1 --land v1                       # stops at people.jpg
tools/uvp.sh tools/near_ground.py my-place --new n1 --live v1 --land v1 --from fit --looked   # goes on to the surroundings, stops at preview.jpg
#   … then the command it prints: far_ground.py … --from views
tools/uvp.sh tools/scene_check.py my-place n1 --land n1
```

`new_scene.py` prints the next command at every stop. `--clock` is how many hours the camera's clock is from UTC (chapter 2). `--live` and `--land` name the versions the new one is built on; a live scene needs neither, because the tools read them from the deployed app.

### A scene that is live already

The more usual job: its ground, its walls or its hills look worse than the best scenes'. Its photos, camera positions and first model stay, and mostly its land too.

1. **Are the photos' far depths there, and good?** `ls env2/<scene>/stereo_full | wc -l` gives the number of photos. If they are gone, or were measured before 29 December 2026 (from then on a photo is only matched with photos that can see the same ground, chapter 4), measure them again: `AGAIN=1 near/far/far_depths.sh <scene>`, 5 to 10 minutes.
2. **Is the land underneath good?** `tools/trench.py <scene>`. Over 3 % by 3 m and more means that a mask is wrong: look with `tools/uvp.sh tools/sky_land.py <scene> --dry --pic sky.jpg` and `tools/uvp.sh tools/sea_land.py <scene> --open --dry --pic sea.jpg`, run both without `--dry` when the pictures are right, then make the land again in a copy, `near/far/wait.sh 22 bash near/far/ground_again.sh <scene> <site> g1 env2/<scene>_g1`, and give the next command `--land g1`.
3. `tools/uvp.sh tools/near_ground.py <scene> --new n1` and on from there as above, without `--live` and `--land` unless step 2 made a new land.
4. If only the surroundings are bad and the near ground is good, start at `tools/uvp.sh tools/far_ground.py <scene> --new n1 --to preview`.

## Ten things to know before touching anything

1. **Look from where visitors stand.** A photo's own viewpoint always looks right: the training saw to that. Nearly every flaw anyone complained about was invisible from the photos' places and absent from the numbers.
2. **Look all the way round, at three heights**: eye level with the horizon in the picture, 8 to 25 m up, and the farthest zoom. Each height showed flaws the other two hid.
3. **Measure first, train second.** Trained the usual way, a model invents shapes that satisfy the photos. Here every surface is measured in the photos first, and the training only adds fine detail and colour to discs that already lie where they belong.
4. **One heavy job at a time**, through the memory guard. Two depth runs at once used 57 GB and crashed the machine.
5. **A photo that disagrees isn't always wrong, and one that agrees isn't proof.** Photos taken a step apart make the same mistakes. Two photos from different sides are worth more than six in a row. And a photo can only be compared with photos that see the same ground: matched with ones that look at the hill from below, a photo of the plain behind it measured nothing, and that looked like "never photographed".
6. **Before you call a gap "never photographed", draw it into the photos.** Several such gaps had been photographed sharply from 8 m away.
7. **People, parked cars, waves and tents each need their own treatment**, or they turn into ghosts, wrecks, fringes and rags. Chapters 5 and 6 say how.
8. **Everything that is taken out leaves something behind.** Thinning changes colours, a clean edge shows what lay behind it, lowering the ground opens a trench. Look at the place again afterwards.
9. **A new version gets a new name.** Work on copies; keep the version before until the new one is accepted.
10. **Write down what you learn, the same day.** This folder is the place. A step missing here will be missed by whoever comes next: that has happened, and the owner found it at first glance.

## Words used here

| Word | Meaning |
|---|---|
| place, site | What a visitor opens: `pirca2-06`. The app's data and the files are named after it |
| scene | A site's work folder and settings: `pirca2-06-c3`. A suffix marks which photos it was made from (`-b` the first captures, `-c3` those of November 2026, `-two` two flights together) |
| pirca | A dry stone wall or shelter, what most of these places are |
| splat | One coloured, half-transparent ellipsoid. `.splat`: the plain file of them; `.psplat`: the packed one the app loads |
| disc | A splat that is flat and round and lies on a measured surface |
| needle | A splat many times longer than wide: what an ordinary training makes of grass, edges and unseen ground |
| floater | A splat, or a clump of them, hanging where there is only air |
| painted land | The sheet of ground with the photos' colours on it, below and beyond the splats |
| near ground | What is measured and trained again near the middle, out to 14 to 32 m |
| visitors' circle | Where the app lets the camera's target and position go: a radius round the middle, and a farthest distance (about 45 m) |
| computer's file, phone's file | The same scene at up to 2 (or 3) million splats, and at one million, for phones and headsets |
| invented | Made up, because no photo shows it |
| whole, thinned | A file with every splat that was trained, and the same brought down to its budget |
| plain, faded | The two ways the app can draw small splats seen from far off (chapter 7) |

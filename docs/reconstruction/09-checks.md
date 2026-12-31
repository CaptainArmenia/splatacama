# 9. Checks before showing a scene

Nearly every flaw the owner found had passed every measured check. So the order is: run the numbers to find where to look, then look.

## The three rules

1. **From where visitors stand, never from the photos' places.** The training made sure those look right.
2. **All the way round, at three heights:** eye level with the horizon in the picture; 8 to 25 m up; the farthest zoom, looking back at the place from every side.
3. **New beside live, both files**: the computer's and the phone's. "Better on average" has meant "ruined in one place" more than once.

Only viewpoints a visitor can take count. On the page the camera looks at a point within half the circle's radius round the middle, from at most 45 m away; a headset stands at eye level and looks all round. Hours went into flaws nobody could ever see.

`worse.jpg` and pictures you take yourself also look from places nobody can get to, for instance at the outward side of an outcrop whose foot lies outside the visitors' circle. Ask before repairing such a place:

```sh
tools/uvp.sh near/far/reachable.py <scene> <file>.splat <land version> " e,n,u" … --whole <unthinned>.splat --pic out.jpg      # in how many of 512 visitors' views it shows, how large at most, and from where
```

At the first Ña María pirca six blurred rock faces turned out to fill 0.3 % of a picture at most, and to look there as before the thinning.

When it is a whole ring of places rather than one, look outward from inside the circle, unthinned file beside thinned one, in 30 seconds:

```sh
tools/uvp.sh near/far/from_inside.py <scene> out.jpg shore/<scene>/_s.splat env2/app/<site>_land_<version>.splat      # eight views, on magenta
```

At Las Pircas `worse.jpg` showed a corral and a wall in rags, and a scan said 3.7 % of the ring outside the circle was badly off. The thinning had taken the outward sides, on purpose. From these eight views the two files could not be told apart.

## Numbers

```sh
tools/uvp.sh tools/scene_check.py <scene> <version> --land <version>      # a page of numbers and a picture; every line that begins with LOOK
tools/uvp.sh tools/painted_hills.py <scene> <version>                      # hills that are only paint: 90 % splats at least, and nothing red that photos show; it names the photos that see each place
bash near/far/light.sh 7 tools/uvp.sh tools/open_face/find.py <scene>=<version>      # rock faces and hillsides one looks through
bash near/far/light.sh 9 tools/uvp.sh near/far/skyline.py <scene> <version>          # against the sea and the sky, photo by photo: what is too much, blurred or missing. LOOK at its picture. On the finished file, too: thinning alone can make a far crest soft
tools/uvp.sh near/far/pits.py <scene> <whole>.splat <thinned>.splat --pic pits.jpg  # pits the thinning made, and fields the learning took too much from (--reach 28)
bash near/far/light.sh 6 tools/uvp.sh near/far/likewhole.py <scene> <whole>.splat <land version> <live>.splat <new>.splat --pic off.jpg      # how far each file is from the whole one: from the page's viewpoints, from a headset's, and what is 1 to 5 m off
bash near/far/light.sh 4 tools/uvp.sh near/far/emptied.py <scene> <before>.splat <after>.splat      # square metres that lost most of what covered them: a rock in the bay is too small for any average
tools/uvp.sh tools/land_hollows.py <scene> <version> --votes env2/<scene> --over <file>.splat --level --sure --to 130 --pic hollows.jpg --dry
tools/uvp.sh tools/trench.py <scene>                                        # land pushed below where it should be
```

What good looks like:

| Measure | Finished scenes | Before chapters 5 and 6 |
|---|---|---|
| Solid ground within 14 m of the middle | 94 to 100 % | 58 to 82 % |
| Needles in the near ground | 0 % | 12 to 24 % |
| Hills, slopes and rocks a visitor sees that are splats | 94 to 100 % | 11 to 29 % |
| Ground open in a visitor's pictures | 0.4 to 5 % | 5 to 15 % |
| Clumps that touch nothing | 0 to 5 | up to 25 |
| Finished files that learned, blocks over 12 grey levels off the whole scene, new views (`near_student.py`, last lines): computer / phone | up to 2 % / up to 5 % | |
| The same files, near ground within 12 m from all sides (`pits.py`), over 12 levels: computer / phone | up to 2.5 % / up to 8 % | |
| The same files, ground from above out to 90 m, over 25 levels (`giveback.py`, last line): computer / phone | up to 1.5 % / up to 2 % | |
| A phones' file that learned from the computer's (`likewhole.py`), over 12 levels: from the page / from a headset / things 1 to 5 m off | up to 6 % / 10 % / 17 % | 11 to 23 % / 14 to 17 % / 24 to 31 % (only chosen, not taught) |
| Files that didn't learn: blocks over 12 levels off, 256 new views / near ground, over 12 and over 25 levels | under 0.6 % / 0.6 % and 0.05 % | |
| Splats hidden under the painted land | 0 m² | |

`far_ground.py` compares with the version named in `--live`, which is often an unpublished one it started from. For the owner's comparison run `scene_check.py <scene> <version> --live <published version>` once more by hand.

"Ground open in a visitor's pictures" assumes level ground: on a hilltop, where the land falls away, it reads far too high.

## Pictures

`far_ground.py`'s last step makes most of these by itself (`checks/round/`, `checks/near/`, `checks/scene/`, `checks/hills/`, `checks/open_face/`). They need the trial copy of the app on port 3060.

| Picture | Command | Look for |
|---|---|---|
| All round at eye height, live and new | `ROUND=1 bash near/far/both.sh <scene> <version> <folder>` | every hill, one after the other: rock with texture, or smooth, streaked, with grey curtains at its ends? Crumbs on the skyline, lines across the sea |
| From 8 and 20 m up, sixteen views | `OVER=1 bash near/far/both.sh …` | combed streaks behind edges, teeth, pits, white crinkles at the splats' edge |
| From close by, 2 to 4.5 m from things, live and new, both files (`PHONES=1`: only the phone's) | `NEAR=1 bash near/far/both.sh …` | gravel and leaves turned to bristles, stones gone soft. The views of the numbers above look at things 8 to 40 m off |
| From where most of the shore shows | `bash near/far/both.sh …` | rocks in the surf, the beach where the splats end |
| Any view | `VER=<version> tools/lookp.sh <site> out.jpg "e,n,u>e,n,u" …` (`LIGHT=1` for the phone's file) | |
| From the middle at eye height, towards every slope 70 to 120 m off: live, new, and the painted land alone | the same, with an `L` before the view for the painted land alone | made ground that covers better painted ground: smooth, bare bands |
| Everything people made, from eight sides | `tools/uvp.sh tools/round_view.py <scene> out.jpg " e,n,u" <live>.splat <new>.splat --cols 4` | the side no near photo saw: walls, decks, tents, boats, huts; rods and ropes one by one |
| What changed most, enlarged | `near/far/differ.py` on two such pictures | things too small to see in a whole view: a green scrap on a roof 420 m away |
| As a visitor, on a computer, a phone, a headset | `tools/visit.sh http://localhost:<port> computer\|phone\|headset <folder> 4 <site>` | errors; and look at the phone's pictures too |
| From the 360° photo's place, under the photo | `tools/pano_hills/asphoto.py` | they should be the same picture: it showed shrubs a third too large at once |

An eye for a page picture has to stand above the ground: ground height plus 1.65 m.

Where nothing is live yet, `NEW=1` before `both.sh` draws the new version alone.

### The trial app's two hooks

All these pictures are taken by a script that opens the page of a scene and calls two functions the public app doesn't have. A copy of the app needs them to serve as trial app; they go into `src/components/scene/GSplatViewer.tsx`, right after the camera's controls are set up:

```ts
if (process.env.NEXT_PUBLIC_LOCAL_ASSETS === '1') {
  // puts the camera at a place, looking at another: metres east, north, up from the scene's centre
  (window as any).__trialView = (from: number[], to: number[]) => {
    const turn = THREE.MathUtils.degToRad(heading);
    const place = ([e, n, u]: number[]) =>
      new THREE.Vector3(e * Math.cos(turn) + n * Math.sin(turn), -u, n * Math.cos(turn) - e * Math.sin(turn)).divideScalar(metersPerUnit);
    controls.removeEventListener('change', keepCameraInLimits);
    controls.maxDistance = Infinity;
    controls.enableDamping = false;
    camera.position.copy(place(from));
    controls.target.copy(place(to));
    controls.update();
  };
  // the splats alone, or the land alone. hides = false: the land behind every splat, whatever its depth
  (window as any).__trialShow = (splats: boolean, land: boolean, hides = true) => {
    const splat = effectsRef.current?.splat;
    if (splat) { splat.opacity = splats ? 1 : 0; splat.updateVersion(); }
    const group = world.getObjectByName('photo-land');
    if (!group) return;
    group.visible = land;
    const sky = world.getObjectByName('photo-sky');
    if (sky) sky.renderOrder = hides ? 0.5 : -1;
    let wipe = world.getObjectByName('trial-wipe') as THREE.Mesh | undefined;
    if (!wipe) {          // drawn after the land and before the splats: clears the depth between them
      wipe = new THREE.Mesh(new THREE.BoxGeometry(), new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false }));
      wipe.name = 'trial-wipe'; wipe.renderOrder = 0.4; wipe.frustumCulled = false;
      wipe.onBeforeRender = () => renderer.clearDepth();
      world.add(wipe);
    }
    wipe.visible = !hides;
  };
}
```

`tools/surround_shots.py` drives it. It answers the page's requests for the scene's files with another version's from `env2/app/`, so one build of the trial app shows every version of every scene it has an entry for.

## People, faces, number plates

`bash near/far/people.sh <folder> <scene>=<version>`: 24 fresh pictures from places visitors reach, then the people finder over all of them. Look at `found.jpg`. For each find, `whosplat.py` says where it stands and `seen.py` shows it in the photos (one "person" was a hut's dark doorway). A parked car: look at its plate from the edge of the visitors' circle.

## Before saying it's done

- Did every photo get its depth? Is every step's log free of "STOPPED" and "not started"?
- What is invented, where, and how much? The logs say how many square metres. Write it down for the report.
- Do the 360° photo and the photos' camera places still sit right, if the frame changed?
- The download size, beside the live version's.
- Then put it on a local port, new beside live, and give the owner the address and a picture taken from *their* kind of viewpoint: standing next to the place, looking at it and past it.

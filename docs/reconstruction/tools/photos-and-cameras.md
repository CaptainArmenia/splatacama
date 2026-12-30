# Photos and camera positions

Chapter 2. `new_scene.py` runs the usual ones in order, and those of the first model. Each tool in its own words, taken from the tool itself by `tools/tool_docs.py`. Paths are relative to the pipeline folder.

## tools/new_scene.py

```text
new_scene.py <site> <Name> [--label "Pirca X"] [--photos <folder>] [--clock -3] [--from photos] [--to app] [--dry] [--model <file.ply>] [--iters
30000] [--no-sea] A place that has no scene yet, from its folder of photos to where the surroundings can start (tools/surround_all.sh). Run it from
the pipeline's folder with plain python3. It stops where someone has to look, says what at, and prints the command to go on with. <site>: the name in
the app, in the files and in scenes.json (small letters and dashes: my-place). <Name>: the capture's folder, photos3/<Name> and <Name> (letters,
digits and underscores: My_Place).

  photos    the photos under the names the tools expect: DJI_0001.JPG and on, links in photos3/<Name> (--photos: the folder they are in now, e.g. the
            card's copy; without it photos3/<Name> is there already). All of one size, with time and GPS.
            Where they were taken and which way they look (layout.jpg), and their light in the order taken (light.json). STOPS: one place? one light?
            nobody in the way?
  cameras   where each photo was taken (tools/sfm.sh), the site in it (tools/analyze_scene.py) and which places are wrong (tools/pose_check.py ->
            <Name>/keep_checked.txt). STOPS: the photos left out, the plan with its 1 m grid
  frame     centre, size and north (tools/new_site_frame.py -> <Name>/frame.json)
  train     the first model, on every photo that passed (msplat; --iters for a quick try). Heavy: waits for its turn
  entry     the scene in scenes.json, with the sun's place from the photos' time (--clock: the camera's hours from UTC; DJI's Mini 2 was on Chile's
            time, the Mavic 3 on US Pacific)
  cut       what the surroundings start from: the model as a .splat (output/<site>_base.splat), without sky and sea (splat_nosky/), the shoreline
            (sea/; --no-sea: the place shows no open water), and its good part (actual/). About five minutes
  app       a first entry in the trial app (TRIAL, else ~/repos/splatacama-surroundings) with the model alone. STOPS: build it, look at the model from
            all sides
Then it prints the commands for the surroundings and the near ground. A step that is done is done again when it is named with --from (cameras: goes on
where it was stopped, unless the photos have changed); nothing of another scene is touched. LIGHT=1 in front: the steps for the processor (cameras,
cut) go beside the queue (near/far/light.sh), not through it.
```

## tools/capture_layout.py

```text
How a drone capture is laid out, from the photos' own metadata (no reconstruction needed): each photo's position
(GPS), height above take-off and heading. Estimates the point the photos look at (closest point to all heading lines),
then prints, per height band, how many photos there are, how far they stand from that point, how evenly they go round
it and how close each is to its nearest neighbour; draws a plan view (dot = photo, tick = heading, colour = height).
DJI Mini photos carry no gimbal pitch, so how steeply a photo looks down is not known here.

Usage: capture_layout.py <photo folder> <out.jpg>
```

## tools/capture_light.py

```text
Exposure settings and brightness of every photo of a capture, in the order taken, to find changes of light or of
camera settings before training (Gaussian splatting assumes one light and one exposure). From the EXIF: shutter time,
ISO, aperture, white balance mode. From the pixels (the photo shrunk 8 times): mean linear luminance. Prints the runs
of equal settings and the jumps of brightness between neighbours, and writes <out.json> with a row per photo:
name, time, shutter (s), iso, f, lum (0-1, linear), ev (exposure relative to the first photo, in stops).

Usage: uvp tools/capture_light.py <photo folder> <out.json>
```

## tools/sun_position.py

```text
Where the sun stood when a site was photographed, for the app's landmarks.json ("sun": the shadows of the site's
people and of the plants around it): its compass bearing and its elevation, in degrees, from the photos' time and GPS.

The photos' EXIF holds local time without its zone, so give the zone: Chile's coast is at UTC-4 from early April to
early September and UTC-3 otherwise. How hard the shadows were ("shadows": 1 under a clear sky, toward 0 under cloud)
is for the person to judge from the photos; the app's default is 1.

Usage: sun_position.py <photo or folder> [...] --utc-offset -4
```

## tools/strip_photo_dates.py

```text
Remove the capture date from a folder of phone photos: from the file names (20250406_131440.jpg -> 131440.jpg, the
time of day stays) and from the metadata (EXIF DateTime, DateTimeOriginal, DateTimeDigitized, their OffsetTime and
SubSecTime tags, GPSDateStamp and GPSTimeStamp). Everything else stays: orientation, camera and lens tags, GPS
position, the embedded thumbnail. The picture itself is not re-compressed: only the EXIF block is rewritten, and each
result is checked (same pixels, no date left in the bytes, the other tags unchanged). The files get today's file dates.

Usage: strip_photo_dates.py <folder>      (uv run --with pillow --with piexif --with numpy)
```

## tools/sfm.sh

```text
Structure from motion for one pirca capture: SIFT features, exhaustive matching, global mapping,
GPS alignment to a metric East-North-Up frame, then undistortion into a Brush-ready dataset.
Usage: sfm.sh "<scene folder name>"; the photos are in $PHOTOS/<scene> (default ~/datasets/pircas1, the first
batch; the second batch is in ~/datasets/pircas2). The output goes to ~/datasets/pircas-work/<scene with _>.
A step that ended leaves <step>.done there and isn't done again. THREADS=8: the features' (0.9 GB each).
```

## tools/sfm_aliked.sh

```text
Structure from motion with learned features, for captures where SIFT registers too few photos or too few points
(the second batch's Pirka 1-3): ALIKED features + LightGlue matching (COLMAP 4.2 downloads the ONNX models on first
use), then three mappers to compare: global, GPS-prior (pose_prior_mapper) and incremental.
Usage: sfm_aliked.sh "<scene folder name>"; photos in $PHOTOS/<scene> (default ~/datasets/pircas2); output in
~/datasets/pircas-work/<scene with _>_ak. Then pick the mapper whose model registers the most photos and aligns to
the GPS within a metre (colmap model_aligner ... --alignment_type enu, as sfm.sh), move the scene's SIFT folder
aside, rename the _ak folder to the scene's, its chosen model to sparse/ and its aligned model to sparse_enu/, and
undistort as sfm.sh does. Matching runs on 4 threads: with all of them LightGlue took 15 GB.
```

## tools/sfm_aliked_near.sh

```text
Structure from motion with ALIKED features and LightGlue matching for a dense capture (150+ photos), where matching
every pair would take most of a day (3.2 s a pair on 4 threads, measured on the second batch: 106 photos, 5,565
pairs, 304 min). Each photo is matched with its $NEIGHBORS nearest by GPS position (default 30, height counted) and
with the $OVERLAP photos taken after it (default 10), then mapped three ways as sfm_aliked.sh does. Finish the
folder with tools/sfm_pick.py as for sfm_aliked.sh.
Usage: [PHOTOS=<dir>] [NEIGHBORS=30] [OVERLAP=10] [THREADS=6] sfm_aliked_near.sh "<scene folder name>"
       photos in $PHOTOS/<scene> (default ~/datasets/pircas-work/photos3); output in ~/datasets/pircas-work/<scene>_ak
```

## tools/sfm_pick.py

```text
Finish a scene folder from sfm_aliked.sh as sfm.sh does, picking one of its mappers' models: align each model to
the photos' GPS (East-North-Up metres, colmap model_aligner), count the photos placed more than --max-error metres from
their GPS position (DJI's 0, 0 "no fix" positions are left out), keep the model with the most photos left (then the
most points), drop its misplaced photos and undistort it into dataset/ for Brush. A model whose photos don't fit their
GPS within 2 m (median) is not used.

With --old, the chosen model is first moved into the previous model's frame (model_aligner's origin is whichever
photo comes first, and scenes.json's centre and heading were picked in the old frame; Pirka 6 came out 28 m away on
18 Nov 2026), then it prints how the two compare: photos, points, reprojection error, track length and how far the
photos both models have moved. Writes pick.json in the scene folder; exits with 2 when no model is usable.

Usage: sfm_pick.py <scene dir, e.g. Pirka_6_ak> <photo dir> [--old <previous scene dir>] [--max-error 5]
```

## tools/sfm_compare.py

```text
Compare a site's camera poses from different feature matchers: SIFT (<scene>_sift), ALIKED + LightGlue (<scene>)
and DISK + LightGlue (<scene>_dk), each folder's sparse_enu model. Per model: photos placed, points, mean
reprojection error and track length, and how far the photos sit from their GPS positions after a robust similarity
fit (median, 90th percentile, worst, and how many are more than 1 m and 3 m off; the drone's GPS itself wanders
about 0.3 m). Then, for each pair of models, how far the photos both placed are from each other after a similarity
fit, and which photos differ by more than 1 m.

Usage: sfm_compare.py <photo dir> <label=scene dir>...   e.g. sfm_compare.py ~/datasets/pircas2/"Pirka 8"
       SIFT=Pirka_8_sift ALIKED=Pirka_8 DISK=Pirka_8_dk
```

## tools/pose_check.py

```text
Looks for photos that would hurt a training, in a scene folder made by sfm.sh (GPS-aligned model, undistorted
dataset): the kinds found at earlier sites (README, "Troubleshooting" and the Pircas de Amaro notes).

  not placed   the mapper left the photo out (it is not in the training set anyway)
  no GPS       no fix in the EXIF (DJI writes 0, 0): the GPS check can't see it, so it is judged on the other tests
  misplaced    its position in the model is far from its GPS position, after fitting the model to the GPS
               (over --gps-max metres, default 4, and over 5 times the set's median)
  weak         few points (under a fifth of the set's median) or fewer than 5 photos sharing 50 points with it:
               the weakly connected close-ups that put haze over Pircas de Amaro
  error        mean reprojection error over twice the set's median and over 1.5 px
  blurred      sharpness (variance of the Laplacian over the mean, on the dataset image) under 0.3 of the median
  off-site     under 5% of its points lie within the site (--radius metres of the centre, default: analysis.json's
               centre and 1.5 times the median camera distance) and it is not aimed at the centre either (its axis
               passes over 3 m and over half the radius away): it looks at something else. A photo aimed at a thin
               subject (a cactus against the hills) has nearly all its points on the background and stays
Notes only (kept): close-up = its points are under 0.3 of the set's median distance away.

Photos flagged misplaced, weak, error, blurred or off-site are left out of <scene dir>/keep_checked.txt (one name a
line: the photos to train on). Writes <scene dir>/pose_check.json with every photo's numbers and flags.

Usage: uvp tools/pose_check.py <scene dir> <photo dir> [--gps-max 4] [--radius m] [--center x y z]
```

## tools/drop_cameras.py

```text
Remove misregistered photos from a scene's models (sparse_enu and the undistorted dataset/sparse/0).

COLMAP's global mapper now and then places a photo far from the rest (Pirka 4 of the second batch had one 70 km
away), which would wreck training. Find them with the camera distances from the median camera; remove them here.

Usage: drop_cameras.py <scene dir> <photo name>...
```

## tools/camera_layout.py

```text
How a site's photos are laid out for training: for every photo, where it stands (distance from the site's centre,
height above the site), how far it is from what it sees (median depth of its reconstructed points), how far off the
centre it looks, how many points it has and how many other photos share at least --shared of them. Draws a plan view
(circle = photo, line = where it looks, colour = height) and prints the groups.

Usage: camera_layout.py <scene dir with dataset/sparse/0> <scene id> <out.jpg> [--shared 50]
```

## tools/intrinsics_check.py

```text
Check whether a scene's photos share one set of camera intrinsics, as sfm.sh assumes (--ImageReader.single_camera 1).

Prints the shared camera COLMAP estimated (sparse/0), then tests each photo for its own focal length: with the
reconstructed points held fixed, it refits the photo's pose together with a focal-length scale in the undistorted
model (dataset/sparse/0) and reports how far the scale is from 1. Autofocus changes the focal length a little (a thin
lens focused at distance d is f / (d - f) longer than at infinity: 1.2% at 1 m, 0.12% at 10 m for this 12.29 mm lens),
so the scale is also listed by how far the photo is from what it sees. A scale is only trusted for photos that see
depth (near-vertical photos of flat ground can trade focal length for height); the standard error says how well.

Usage: intrinsics_check.py <scene dir>...
```

## tools/photo_gains.py

```text
How bright each photo of a scene is against the others, measured on what they share: every 3D point of the model
is seen by several photos, and the ratio of its brightness between two of them is the ratio of their exposure (and
light), whatever else is in the frame. Two photos are compared only on the points both see from nearly the same direction (rough ground
is much brighter down-sun than up-sun, which is not exposure). Solves one gain per photo and colour channel from the
pairs' median ratios (weighted least squares, reweighted against outliers), so a change of shutter, a cloud or a drift shows as a step or slope in the
gains, which a photo's mean brightness can't tell from a change of subject. Shadows that moved or vanished are not fixed.

Writes <scene dir>/gains.json: {"names": [...], "stops": [luminance gain of each photo in stops, median 0],
"rgb": [[r, g, b] linear factors that bring the photo to the set's median]}.
With --apply <new scene dir>: also writes a copy of the scene's dataset there with every photo multiplied by its
factors in linear light (sRGB decoded and re-encoded, JPEG quality 95), the model linked unchanged: a training set of
even exposure. Photos with too few shared points keep a factor of 1.

Usage: uvp tools/photo_gains.py <scene dir with dataset/> [--apply <new scene dir>]
```

## tools/analyze_scene.py

```text
Locate the pirca in a GPS-aligned (ENU, meters) COLMAP model and produce everything the later steps need.

- center: least-squares point closest to all camera viewing axes (the drone orbits the pirca),
  then dropped to local ground height.
- lat/lng of the center: from an affine fit of camera ENU positions to their EXIF GPS.
- a top-down render of sparse points with a 1 m grid, to read off the pirca diameter.
- a preview JPEG: the oblique photo whose viewing axis passes closest to the center, cropped square around it.

Usage: analyze_scene.py <scene dir, e.g. ~/datasets/pircas-work/Pirca_1> <original image dir>
```

## tools/new_site_frame.py

```text
A viewer frame for a capture of a site that has no scene yet: where the site is in the model, how big, and which
way the start camera looks. Centre: the point the kept photos look at (closest to their viewing axes, reweighted
toward the axes that agree, so a few photos of something else don't pull it), dropped to the ground there (20th
percentile of the model's points around it). Diameter: half the median horizontal distance of the cameras, 4 to 20 m
(the sites so far: cameras 24 m out for a 13 m site, 11 m for 6 m). Heading: analysis.json's heading_for_viewer.
Also prints the centre's latitude and longitude, for the site's entry in the app.

Usage: uvp tools/new_site_frame.py <scene dir with analysis.json, sparse_enu/> <keep list or -> <out frame.json>
```

## tools/new_capture_frame.py

```text
A viewer frame for a new capture of a site that already has a scene, before the new model is registered to it:
the live scene's centre (scenes.json lat, lng) carried into the new model's East-North-Up frame through the new
photos' GPS, the ground height from the new model's points around it, and the live scene's heading and diameter.
Both frames are East-North-Up, so the start view comes out like the live scene's, off by the two drones' GPS
difference (a few metres). For a first look with the scene drawn alone (no terrain); not a registration.

Usage: uvp tools/new_capture_frame.py <scene id> <new scene dir with analysis.json and sparse_enu/> <out frame.json>
```

## tools/level_from_cameras.py

```text
Give a reconstruction a level, roughly metric frame when its photos' GPS is too noisy for sfm_pick.py (hand-held phone
photos: Quebrada Cachinales' GPS fits 7 m median on a 15 m site, and model_aligner's frame came out tilted 47 degrees).

Up is the normal of the plane the cameras' horizontal image axis sweeps as the photographer walks around (hand-held
photos have little roll; whichever of the image x and y axes is the flatter set is taken, so photos stored rotated a
quarter turn work). The scale puts the median camera --eye-height metres above the ground points near it. North comes
from a 2D fit of the camera layout to the GPS positions (a rotation only: noisy, but it has every photo to average over).
The origin is the point the optical axes converge on. Writes <scene dir>/sparse/0 (the chosen mapper model),
sparse_enu (levelled) and dataset/ (undistorted to 1920 px), as sfm_pick.py does, and level.json.

Usage: level_from_cameras.py <scene dir> <photo dir> [--model sparse_prior/0] [--eye-height 1.5]
```

## tools/site_cameras.py

```text
The pose of every registered photo of a site, in the app's frame: for the viewer's "Cámaras de las fotos" toggle,
which draws each as a wireframe pyramid, as COLMAP's viewer does.

usage: uvp tools/site_cameras.py <scene id> <model dir> <out.json> [<frame.json>]

<frame.json> ({"center": [e, n, u], "heading": degrees, "diameter": metres}) stands in for the scenes.json entry, for
a model that is still in its own frame (a new capture not yet moved onto its site's scene).

<model dir> is the COLMAP model the site's live splat was trained from (its sparse_enu/, East-North-Up metres): for
a site redone since (the ALIKED rerun kept the earlier models in Pirka_N_sift/), that earlier one, because the splat
and its photos' poses must share a frame. Writes
  {"cameras": [{"aspect": width / height, "fovY": degrees}, ...],
   "poses": [[x, y, z, qx, qy, qz, qw, camera index], ...],   one per photo, sorted by name
   "names": ["DJI_0019.JPG", ...]}
in the viewer's frame and units (ply_to_splat.py's: x east, y down, z north, turned by the scene's heading, the site's
centre at the origin, metres / metersPerUnit). The quaternion turns a three.js camera (x right, y up, looking along
-z) to the photo's.
```

## near/far/sheet.py

```text
sheet.py <scene> <out.jpg>   every photo small, with its number, the camera's place (metres from the centre, height) and where it looks
```

## near/far/aims.py

```text
aims.py <scene> <first> <last>   what the middle of each photo looks at: camera, place, distance (from stereo_full)
```

## near/far/add_scene.py

```text
add_scene.py <new id> <like this scene> '<json: what differs>'   a further entry in scenes.json, a copy of another one with some settings changed or
added (null takes one away), put right behind it as text; checks that nothing else changed
```

## near/far/set.py

```text
set.py <scene> near|shore '<json>'   puts settings into a scene's "near" or "shore" in scenes.json (merged with what is there; null takes one away,
"null" in quotes writes a null: that step is not done), as text, and checks that nothing else changed
```

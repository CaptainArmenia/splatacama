# 2. Photos, camera positions, the scene's frame

## What to photograph

The photos decide what a scene can be. A drone flight of 15 to 20 minutes with 100 to 200 photos is enough for one place, if it has all of these:

- **A ring round the place at eye height** (1.5 to 3 m up), a photo every 3 m or so, on every side, the sea side too. A ring with one photo every 7 m leaves ground that three photos never see together, and then nothing can measure it.
- **Rings at 6 to 12 m up and at 15 to 25 m up**, looking at the place, neighbours 1 to 5 m apart.
- **Low passes at 5 to 8 m looking down** over trails and flat ground. From 19 m away at a flat angle a photo pixel covers 6 by 14 mm; the trail can't come out sharper than that.
- **Photos level with the horizon in every direction**, for hills and sky.
- **More than one photo of every cliff and every hill visitors will look at**, from places at least a tenth of its distance apart. A cliff one photo shows has no measured shape. A hill's skyline has to be inside the frame, with sky above it: what the frame cuts off at the top stays a blurred crest.
- **A few photos from high up that look down behind every edge**, into coves and gullies.
- **A 360° photo** from low over the site, if the drone can take one. It once supplied a whole range of hills that no other photo showed well.

One light: finish within 20 minutes, in sun or under even cloud, not both. Fixed exposure, fixed white balance, 1/1000 s or faster, lowest sensitivity. Nobody in the picture; if someone must stay, they should keep moving round the site, because a person who stands still in many photos leaves a hole behind them that no photo fills. Park the car out of sight.

Phone photos work badly: the one phone capture (59 photos, some with the phone turned) gave the only scene whose surroundings were rejected.

## Sorting

```sh
python3 tools/new_scene.py my-place My_Place --label "Pirca X" --clock -3 --photos <folder>
```

`my-place` is the site's name in the app and in every file (small letters and dashes), `My_Place` the folder of this capture. The tool links the photos into `photos3/My_Place` as `DJI_0001.JPG` and on, because later tools read the four digits as the photo's number; refuses photos of two sizes, because everything after reads them as one lens; draws where they were taken and how bright they are; and stops for you to look:

| Do | Because |
|---|---|
| `tools/capture_layout.py <folder> <out.jpg>`: a plan of where each photo was taken and where it looks, from its own data | Folders held photos of a second place, the same photo filed twice, and positions of 0,0. The place the photos aim at must be one cluster |
| `tools/capture_light.py <folder> <out.json>`: settings and brightness in the order taken | A cloud or a changed shutter shows as a step. One photo in another light prints its outline on the ground |
| Use every sharp photo of the place, the far ones too | On photos kept out of training, the model from all 137 photos beat the one from the nearest 111, near and far alike |
| Leave out: photos of something else, blurred ones, the landing, photos with someone large in front | |
| Look for people, cars and number plates now | They end up in the splats, in the 360° photo and in the sky |

To take a photo out, delete its link in `photos3/My_Place` and run the step again without `--photos`.

The clocks matter for the sun's direction: one drone wrote local time, another US Pacific time. `--clock` says how many hours the camera's clock is from UTC (Chile's coast: -4 from April to early September, -3 otherwise); `tools/sun_position.py` turns the photo times into the sun's bearing and height with it. Hold the result against a shadow in a photo.

## Camera positions

```sh
python3 tools/new_scene.py my-place My_Place --label "Pirca X" --clock -3 --from cameras
```

runs these three, each of which can be run alone (`uvp`: see [01-setup.md](01-setup.md)):

```sh
PHOTOS=~/datasets/pircas-work/photos3 near/far/wait.sh 10 tools/sfm.sh My_Place
uvp tools/analyze_scene.py My_Place photos3/My_Place > My_Place/analysis.json      # what the photos look at; topdown_1m_grid.png, preview.jpg
uvp tools/pose_check.py My_Place photos3/My_Place                                  # keep_checked.txt
```

`sfm.sh` runs COLMAP: SIFT features (8,192 a photo, at 2,400 px), every photo matched with every other, the global mapper, one shared lens (`OPENCV` model), then the model is laid on the photos' GPS positions in metres (east, north, up), and the photos are undistorted to 1,920 px for the first training. 6 minutes for 170 photos when the machine is free; 9 GB with the features on 8 threads (`THREADS=`). A step that ended isn't done again, so a stopped run goes on where it was. A dense, sharp flight places every photo, with 0.8 px of error and 0.1 to 0.6 m between model and GPS.

- **SIFT first.** ALIKED features with LightGlue (`PHOTOS=… tools/sfm_aliked.sh My_Place`, then `uvp tools/sfm_pick.py My_Place_ak photos3/My_Place --old My_Place` to compare; its folder then takes the first one's name) place more photos on sparse, difficult captures, at half an hour to three hours. On a dense capture where both worked, the model trained on SIFT's positions was better. DISK was tried on five sites and lost photos on the hard ones.
- **Always run `pose_check.py`.** It names photos that were not placed, are far from their GPS position, hang on by few points, are blurred, or look elsewhere, and writes `keep_checked.txt`, the list for training. Photos without a GPS fix escape the position test: look at those yourself.
- **Close-ups tied to the rest by few points put haze over everything.** `tools/camera_layout.py` shows them. At one site 33 of 76 photos from the ground shared under 50 points with any two others; without them the walls came out firm. This helps only where such photos exist; where the trouble is that one side was never photographed, leaving photos out changes nothing.
- When a site is photographed again, fit the new camera positions to the old ones before replacing the scene: 360° photos and stories are placed in the old frame.
- **Two places a few steps apart, each with its own flight:** use both flights for both places. See "Two flights" in [05-near-ground.md](05-near-ground.md).

## The scene's own frame

Everything after this works in **metres east, north and up from the scene's centre**. `scenes.json` holds the centre (in the camera model's coordinates), the diameter of the main structure, and the heading.

1. For a new place `new_scene.py --from frame` starts with `tools/new_site_frame.py` and writes `My_Place/frame.json`: the centre is the point most photos look at, dropped to the ground, and the diameter comes from how far out the cameras are. Change the file by hand where the plan says otherwise, and go on `--from train`. `tools/new_capture_frame.py` for a new capture of a place that has a scene: its old centre carried over by GPS. **Look at the result on the plan.** At one site the photos circled two pits 33 m apart and the first centre lay between them, where nobody looks.
2. **How far the scene leans.** The vertical comes from the drone's GPS and was off by 0.1 to 0.6 degrees with a wide flight, by 2 with fifty photos round one hut. Half a degree is a metre in a hundred: elevation data beside such a scene is too high on one side and too low on the other, and the sea's horizon doubles. This can only be measured once the photos have depths, so it happens inside chapter 4's step `points`: `surround_level.py` compares the sea's horizon in the photos with where a level sea has it, writes `lean` into `env2/<scene>/level.npz`, and the elevation data and the sea are laid leaning as much. Without a sea horizon, `surround_skyline.py` uses the hills. That is enough for a lean of a few tenths. **From half a degree on, turn the scene itself level:** put the two numbers into `level` in `scenes.json` and run chapter 4 again from `points`; from then on every tool that loads the scene turns it. Do it before the near ground is made, not after. (Meteorito leans 1.2 degrees and never was turned: land and sea lean with it, and few people notice.)
3. **Heading and opening view.** `heading` turns the scene so that the app's start camera looks from a chosen side, best with the sun behind it; the app's `view.startBearing`, `startDistance` and `startElevation` set the rest.

### The scene's entry in `scenes.json`

`new_scene.py`'s step `entry` writes it. A new scene needs no more than this; everything else has defaults or is measured.

```json
"my-place": {
  "source": "My_Place",
  "photos": "photos3/My_Place",
  "center": [-33.038, 29.652, -2.913], "diameter": 12, "heading": 9.5,
  "lat": -29.0, "lng": -71.5,
  "sun": { "bearing": 9, "elevation": 81 },
  "build": { "splat": "output/my-place_base.splat", "ply": "sites_msplat/my-place-new_first/my-place-new.ply" }
}
```

The site also needs an entry in the trial app's `landmarks.json`, because the tools read the visitors' circle (`view`, `metersPerUnit`) from it: `new_scene.py`'s last step makes that one ([10-publishing.md](10-publishing.md) has the one for visitors). A scene's id is the site's, or the site's with a suffix for its photos (`-c3`, `-b`, `-two`).

### Frames and units, exactly

- **Site frame:** x east, y north, z up, in metres, origin at the centre. Every option called `e,n,u`, `e,n,r` or `--at` uses it (r is a radius).
- **App frame:** y down, the main structure eight units across. One app unit is `metersPerUnit` = diameter / 8 metres. `view.radius` and `view.maxDistance` in `landmarks.json` are app units, not metres.
- **`.splat` files:** app frame divided by ten (the app draws scenes ten times larger).
- `tools/visitor.py` turns one into the other: `visitor.load(scene, file)` gives positions in metres in the site frame, sizes, covariance, opacity and colour; `visitor.limits(scene)` gives the visitors' circle in metres.
- A **view** is written `e,n,u>e,n,u`: the eye, then the point it looks at. The app's camera has a vertical angle of 50 degrees.

# 3. The first model

One ordinary Gaussian splat training of the whole site. It isn't what visitors see in the end: chapter 5 replaces the ground near them and chapter 6 everything from there to 450 m. It is still needed, because it

- gives the depth measuring a place to start from,
- shows what the land's surface is under and near the site,
- fills in what can't be measured (cloth, black hollows, wires, some plants),
- and stays wherever the later steps have nothing better.

```sh
python3 tools/new_scene.py my-place My_Place --label "Pirca X" --clock -3 --from frame      # (--from train: the frame is as it should be; --iters 2000: a two-minute try)
```

| Step | What it does |
|---|---|
| `frame` | Centre, size and north (chapter 2) |
| `train` | msplat with its own settings on every photo in `keep_checked.txt` (`tools/msplat_photo_subset.sh`) → `sites_msplat/my-place-new_first/my-place-new.ply`. 15 to 40 minutes. 10 to 19 GB with fewer than 70 photos, 17 to 30 with 84 to 180: nothing else can run beside it, and it doesn't start before that much and 8 GB more are free. 2 to 5 million splats |
| `entry` | The scene in `scenes.json`, with the sun's place |
| `cut` | What chapter 4 starts from: the model as a `.splat` in the app's frame (`output/`), the same without sky and sea (`splat_nosky/`), the shoreline (`sea/`), and its good part (`actual/`) |
| `app` | The model alone in the trial app. **Stops: look at it from all sides**, on port 3060 once that app is built again. The place whole, no haze over it, no walls that stand there twice, nothing in front of where the cameras were. What is wrong here stays wrong in everything after it |

## What works

- **The trainer's own settings.** Tried and no better, or worse: a cap on the number of splats, masking people out, dropping the colours' dependence on direction, longer training, more weight on structure.
- **Hold out every eighth photo only for a trial** (`tools/new_capture_trial.sh` does that and scores the result). The model everything is built on is trained on all of them.
- **All placed photos, the far ones too**, except those `pose_check.py` leaves out.
- **Photos evened out in brightness** (`tools/photo_gains.py --apply`) when a flight has two exposures or a cloud: better colours, no sharper. Not worth it by default.
- **msplat, not Brush.** Brush keeps colours in a range that washes out grey when the file is cut to 8 bits a channel, which the app's files are.

## What it can't do, and why the next chapters exist

An ordinary training starts from sparse points and adds splats only where the picture has contrast. That has four consequences, and all four were visible in every scene:

| What you see | Why |
|---|---|
| Plain ground is a few big smears | no contrast, so no splats are added |
| Grass, twigs and edges are needles | a long thin splat satisfies one viewing direction |
| Rocks and walls can be looked through from the side | each photo is satisfied by what it sees from its own place |
| Shaded sides of hills are missing altogether | no contrast in shade |

And beyond some 20 m from the middle the photos see the ground nearly edge-on, so any splat model of it falls apart from other angles.

Scores on held-out photos show none of this. A held-out photo was taken from much the same place as its neighbours; a visitor stands somewhere else.

## Into the app's frame

`tools/ply_to_splat.py` turns the trained `.ply` into a `.splat` in the app's frame, with the scene's centre, diameter and heading. `scenes.json` names both: `build.splat` is what the cut and chapter 4 read, `build.ply` what chapter 5 trains further. Change centre, diameter or heading, and `--from cut` has to run again.

An older recipe (Brush, a cropped splat, a terrain mesh from elevation data around it) made the first two batches of scenes. Nothing of it is used now except for Quebrada Cachinales, whose owner-approved scene still consists of it.

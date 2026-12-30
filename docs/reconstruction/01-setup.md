# 1. Setup

## Machine

Everything here was made on one Mac: Apple M5 Pro (18 cores), 48 GB of memory, macOS 26. The heavy steps use the graphics chip through Metal (depth maps, training, image models); there is no CUDA anywhere. On another machine the methods hold, but the trainer and the depth tool would have to be replaced by CUDA ones.

- **Mains power.** On battery the depth step ran some 25 times slower.
- **Disk:** about 5 GB free for each site while it is being worked on, and never under 15 GB in all. The depth maps are the bulk (0.5 to 1.5 GB a site); they can be measured again.
- **Memory:** the real limit. See "The memory guard" below before starting anything.

## Software

| What | Version used | For |
|---|---|---|
| COLMAP | 4.2.0 (Homebrew, without a graphics chip) | camera positions |
| uv | 0.13 | every Python environment, made on the fly |
| Python | 3.12 | all tools (the system's own 3.9 has none of the packages) |
| numpy, scipy, numba, OpenCV, Pillow | numpy 2.5, numba 0.68, OpenCV 5.1 | nearly every tool |
| pycolmap | 4.2 | reading camera models |
| PyTorch | 2.7.1, on Metal | depth maps, painting the land, people finder |
| msplat | 1.1.4 | the trainer (Metal). The released one for first models; for the near ground and the hills built from source with a few additions, see below |
| exiftool | 13 | the photos' own data: time, position, lens |
| Playwright | 1.63.0 | pictures of the app's own page |
| Node, pnpm | 26; a pnpm that reads lockfile version 9 | the app, and packing splat files |
| rasterio | current | elevation and satellite pictures |

### Python environments

Five, from lightest to heaviest. The first, the second and the last are made on the fly by uv from its cache; the other two are folders.

| How it is called | What is in it | For |
|---|---|---|
| `tools/uvp.sh <script.py> …` | numpy, scipy, Pillow, numba, OpenCV | nearly all tools |
| `uvp`, a function at the top of several shell scripts: `uv run -q --offline --no-project --python 3.12 --with pycolmap==4.2.0 --with numpy --with scipy --with rasterio --with pillow --with numba --with plyfile python …` | the same without OpenCV, and pycolmap, rasterio, plyfile | the first steps: camera models, elevation, `.ply` files. Where these pages say `uvp tools/…`, this is meant |
| `tools/ext/msplat/.venv2/bin/python …` | msplat, pycolmap, plyfile, numba, OpenCV | training the near ground and the hills |
| `tools/dap/.venv/bin/python …` | PyTorch 2.7.1, torchvision 0.22.1, OpenCV, scipy, einops, safetensors, omegaconf | depth maps, painting the land and the sky |
| `uv run -q --offline --no-project --python 3.12 --with playwright==1.63.0 --with pillow --with numpy python …` | a browser to drive | page pictures |

`uv run` asks the package server even when everything is cached and fails without a network, hence `--offline` everywhere. On a new machine the packages have to come from somewhere: run each line above once without `--offline`, and `playwright install chromium`.

The two folders are made like this:

```sh
# PyTorch, and the depth model for 360° photos that shares its folder
git clone https://github.com/Insta360-Research-Team/DAP.git tools/dap && cd tools/dap
uv venv -p 3.12 .venv && uv pip install --python .venv/bin/python torch==2.7.1 torchvision==0.22.1 numpy scipy pillow opencv-python-headless einops safetensors omegaconf torchmetrics huggingface-hub

# the trainer
git clone --branch v1.1.4 https://github.com/rayanht/msplat.git tools/ext/msplat && cd tools/ext/msplat
git apply ../msplat_additions.patch            # what is in it: next section
cp <the released wheel's>/default.metallib prebuilt.metallib
uv venv -p 3.12 .venv2 && uv pip install --python .venv2/bin/python . pycolmap plyfile numba scipy opencv-python-headless

# the depth model for ground that one photo shows
git clone https://github.com/ByteDance-Seed/depth-anything-3 tools/ext/depth-anything-3
```

### What was added to the trainer

The training of chapters 5 and 6 moves, splits and holds splats from Python between the trainer's steps. The released msplat offers no way to reach them, so four files of its source were changed, some 80 lines, all in how it reads photos and what it shows to Python. Its shaders are untouched: the released wheel's compiled ones are copied in, since this machine has no Metal compiler.

| Added | What it does |
|---|---|
| `near_param(name)` | The splats' arrays as numpy views on the memory the graphics chip uses: `means`, `scales`, `quats`, `dc`, `rest`, `opacity`; with `m_` or `v_` in front the optimizer's memory of each; `grad`, `seen`, `size`; `background` |
| `near_resize(n)` | More or fewer splats. The caller fills the new ones in; every array has to be fetched again |
| `near_step(camera)` | One training step on a photo of one's choice, without adding or removing splats |
| `near_image(camera)`, `near_fresh(camera)` | A photo's bytes, to be changed in place (a mask, another exposure), then loaded anew |
| `near_lr(group, value)`, `near_means_lr(first, last)`, `near_clear_stats()`, `camera_name(i)` | Learning rates, statistics, which photo is which |
| Photos kept as bytes | Turned into floats only for the graphics chip, and only the last 60 stay there (`NEAR_KEEP`). Without this 460 photos of 1,920 pixels don't fit |

## Models and data from elsewhere

| Model or data | Licence | Used for |
|---|---|---|
| Faster R-CNN ResNet50 FPN v2, COCO weights (torchvision) | BSD | people, animals and vehicles in photos and in finished pictures |
| Depth Anything 3, `DA3MONO-LARGE` | Apache 2.0 | the shape of ground that only one photo shows |
| Depth Any Panoramas | CC BY-NC 4.0: **non-commercial**, credited in the app | depth of the 360° photos |
| FLUX.2 klein 4B (through `mflux` 0.25) | Apache 2.0 | painting what no photo shows, twice in all scenes |
| Copernicus GLO-30 elevation | free, credit required | the far relief |
| Sentinel-2 | free, credit required | broad colours of land no photo shows |
| Esri World Imagery | **looking only**: the licence forbids baking it into anything published | finding out what is where |

Model weights are cached by their own libraries on first use. None is trained here.

**The elevation and satellite files cover this coast only.** For a place outside them, get others:

| File | Covers | Where it comes from |
|---|---|---|
| `dem/cop30_S29-S30_W072_sites.tif` | 28.55 to 29.75° S, 71.0 to 71.9° W | Two tiles of `https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_S30_00_W072_00_DEM/Copernicus_DSM_COG_10_S30_00_W072_00_DEM.tif` (the name is the tile's south-west corner), merged and cut with rasterio's `rio merge … --bounds`. `tools/surround_dem.py` has the name written into it: change it there, or merge more tiles into the same file |
| `region/src/s2_sr_19JBH_20260321_rgbn.tif` | 28.91 to 29.30° S, 71.36 to 71.60° W | Red, green, blue and near infrared (10 m) of one cloudless Sentinel-2 L2A picture, found through `https://earth-search.aws.element84.com/v1`, then brought to 2.5 m by `tools/region_sr.py`. `surround_shore.py` and `surround_sat.py` take another with `--picture` |

Inland, the satellite picture only gives colours for land no photo shows.

## The pipeline folder

`~/datasets/pircas-work`. It isn't in git itself: its scripts are copied into this repository's [pipeline/](../../pipeline/README.md) (`tools/export_scripts.py`), everything else exists only there. On a new machine start by copying `pipeline/tools` and `pipeline/near` into it. The parts that matter:

| Path | What |
|---|---|
| `SCENE_PLAYBOOK.md`, `SCENE_STATE.md`, `README.md` | The working ledger these pages were distilled from, the live scenes measured, the history |
| `photos3/<Name>/` | The photos of a site, sorted (links to the originals are fine) |
| `<Name>/` | Camera positions: `dataset/` (undistorted photos and model), `sparse_enu/` (the model in metres), `analysis.json`, `frame.json`, `keep_checked.txt` |
| `sites_msplat/<scene>-new_<run>/` | First models: `<scene>-new.ply`, `frame.json`, `keep.txt`, `held.txt` |
| `output/`, `splat_nosky/`, `sea/`, `actual/` | The first model as a `.splat`, without sky and sea, its shoreline, its good part: what chapter 4 starts from |
| `scenes.json` | Every scene's settings. Only differences from the tools' defaults |
| `env2/<scene>/` | What was measured for a scene: camera list, depth maps, masks, heights, painted pictures |
| `env2/app/` | **The app's files**, all versions: `<site>_land_<version>*` |
| `near/<site>/` | Work of the near-ground step |
| `shore/<scene>/` | Work of the hills, cliffs and shore step |
| `checks/` | Pictures made to be looked at |
| `tools/`, `near/far/` | The tools; `near/far/` holds small helpers. [tools/](tools/README.md) lists them. Change them here, not in the repository's copy |
| `backups/` | Copies of the tools and of `scenes.json`, by date: `scenes.json` isn't in the repository, so copy it before every change |

Make a tool's new version as a copy, compile and try it, then let it take the old one's place. Before giving a new tool a name, check that the name is free: a helper once overwrote the module the training loads. At the end of a day of changes bring the repository's copies up to date: `tools/uvp.sh tools/export_scripts.py <repository>/pipeline`, then commit.

## Settings: `scenes.json`

One entry a scene. What every scene needs:

| Key | Meaning |
|---|---|
| `photos`, `source` | The photo folder; the folder with the camera model |
| `center`, `diameter`, `heading` | The scene's frame (chapter 2): middle in the camera model's coordinates (metres), size of the main structure in metres, turn about the vertical in degrees |
| `level` | How far the frame leans, in degrees up toward the east and toward the north. Turns the whole scene; every tool takes it into account |
| `lat`, `lng` | Where the middle is on the map |
| `sun` | Bearing and elevation of the sun when the photos were taken (`tools/sun_position.py`) |
| `build.ply` | The first trained model |
| `near`, `shore` | Settings of chapters 5 and 6, only what differs from the defaults. `note` says why |
| `sky_from` | Other scenes flown the same day, whose sky fills what these photos don't show |

Start a new scene's `near` and `shore` empty. Look at a similar finished scene's settings before inventing new ones: [12-scenes.md](12-scenes.md) has them. The file isn't plainly formatted, so change it with the helpers, which put text in and check that nothing else changed; copy it first:

```sh
python3 near/far/set.py <scene> near|shore '{"most": 460, "ghosts": null}'     # these two blocks only; null takes a setting away
python3 near/far/add_scene.py <new id> <like this scene> '{"photos": "…", "near": null, "shore": null}'
```

`add_scene.py` copies the other scene's **whole** entry. Its `level`, `near`, `shore`, `flat` and other marks are that place's, not yours: take them away with null.

## The app's copies

The tools look at the finished page and write into local copies ("worktrees") of this repository, never into the one someone works in.

| Copy | Port | What for |
|---|---|---|
| **Trial app**, `~/repos/splatacama-surroundings` (another one: `APP=` for `surround_all.sh`, `TRIAL=` for the tools of a new place) | 3060 | `surround_all.sh` puts a scene's land and sky there under `surroundings` in `landmarks.json`, and compares its page with the photos. All page pictures are taken from it: `tools/lookp.sh` swaps a version's files in while the page loads, so nothing has to be built again for a new version. It needs two small hooks the public app doesn't have: [09-checks.md](09-checks.md) |
| **Local app**, `~/repos/splatacama-cliff` (`--app`) | 3080 | The app as visitors get it, with the new versions' names in `landmarks.json`: to look at and to show |
| **Publishing copy**: a fresh worktree of `main` | none | Where a version's entry is changed, tested and committed ([10-publishing.md](10-publishing.md)) |

Both apps are built with `NEXT_PUBLIC_LOCAL_ASSETS=1`: then they take their files from `public/local-assets/` instead of the bucket. `bash near/far/build80.sh` builds the local one beside a heavy run (`DIR=<folder>` another one), and `NEXT_PUBLIC_LOCAL_ASSETS=1 node_modules/.bin/next start -p <port>` serves it. A running server doesn't see files added later: start it again.

"Live" for a tool means what `git show origin/main:src/data/landmarks.json` says in this repository, so fetch first. `APP=<folder>` makes it read that copy instead. For a place that isn't live yet it reads the trial app.

## The memory guard

Two depth runs started at once took 57 GB of a 48 GB machine and crashed it. Since then every heavy step runs alone and under a ceiling:

```sh
tools/capped.sh <GB> <command>          # refuses (exit 75) if another heavy run is going or less than GB + 8 is free; stops the command (137) if it
                                        # passes GB, if under 15 % of the memory is free, or if swap has grown by 3 GB
near/far/wait.sh <GB> <command>         # the same, but waits for its turn, first come first served; FIRST=1 before it: next in line
near/far/light.sh <GB> <command>        # lighter processor work beside a heavy run; one at a time, only with 55 % of the memory free
```

The drivers (`new_scene.py`, `surround_all.sh`, `near_ground.py`, `far_ground.py`) do this for every step by themselves and share one queue, so several scenes can be started at once. Give each driver its rank then, `RANK=1`, `RANK=2`, … in front of the command: the first scene's steps go before the second one's, and scenes get finished one after the other. Without ranks they take turns step by step; five scenes started like that all crept forward together, and none was finished in nine hours. The depth measuring needs more memory with every photo, at full size it reaches the ceiling after some sixty of them. The guard stops it then, and the drivers let it go on with the photos that are left: "stopped by the memory guard, goes on" in a log is no fault. `FIRST=1` before a driver puts its steps at the front, `LIGHT=1` runs its steps for the processor beside the queue.

| Step | Ceiling, GB |
|---|---|
| depth maps | 11 |
| people finder | 10 |
| training, near ground or hills | 8 and .02 for every view, between 11 and 24 |
| first model | 20 with up to 60 photos, else 30, and 8 more must be free: nothing else beside it |
| the land's picture from above | 22 |
| the land finished | 14 |
| thinning | 6 to 9 for the choice, 8 to 14 where a file is refitted |
| both files learning from the whole one | 9 to 11, and the graphics chip to itself |
| image model | 14 |

Rules that came out of losing work:

- Use `caffeinate -i -s` for anything long.
- Never two runs on the graphics chip at once, however small. Each slows the other to less than half.
- Other programs live on the machine too (a virtual machine, dev servers, other sessions). Leave them alone; wait instead.
- Keep Finder out of folders with `.ply` splat files: macOS draws a preview of each and one took 45 GB.
- A stopped depth run leaves some photos without depths, and the scene made from the rest can still score better than the old one. The tools now refuse to go on while photos are missing.

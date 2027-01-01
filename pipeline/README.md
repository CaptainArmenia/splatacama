# The scripts that build the scenes

What turns a folder of drone photos into the files the app loads: about 490 Python and shell scripts. **How to use them, in which order and why, is in [docs/reconstruction/](../docs/reconstruction/README.md).** Each script also says at its top what it does and why it was needed; the longer ones are collected, by step, in [docs/reconstruction/tools/](../docs/reconstruction/tools/README.md).

The app doesn't use anything in this folder, and nothing here runs when the app is built.

## What is here

| Folder | What |
|---|---|
| `tools/` | The steps themselves. The six that run the others: `new_scene.py`, `surround_all.sh`, `near_ground.py`, `far_ground.py`, `scene_check.py`, `app_local_assets.py` |
| `tools/open_face/`, `tools/cliff_photos/`, `tools/pano_hills/` | Three repairs that took many steps, each with its own notes |
| `tools/moving_sea/` | The files that make a photographed sea move, and the checks for it, with notes of its own |
| `tools/far_coast/` | The hills and headlands across a bay as layers with outlines of their own, in front of the painted land, with notes of its own |
| `near/far/` | Small helpers: looking at one place, the memory queue, changing the settings |
| `tools/ext/msplat_additions.patch` | The changes made to the trainer's source code (msplat, Apache 2.0) |
| `FILES.txt` | The list of all files, written by `tools/export_scripts.py` |

## What is not

- **Photos, measurements, trained models:** hundreds of gigabytes, on the machine that builds the scenes.
- **`scenes.json`, every scene's settings.** Those that mattered are in [chapter 12](../docs/reconstruction/12-scenes.md); the format is in [chapter 1](../docs/reconstruction/01-setup.md).
- **Other people's programs and models:** where they come from and how to build them is in [chapter 1](../docs/reconstruction/01-setup.md).
- **The key to the bucket.** `tools/upload_r2.py` reads it from a file outside every repository.

## Running them

They expect to lie in a folder of their own, together with the photos and everything they measure: `~/datasets/pircas-work`, "the pipeline folder" in the documentation. On a new machine:

```sh
mkdir -p ~/datasets/pircas-work && cp -R pipeline/tools pipeline/near ~/datasets/pircas-work/
```

then [chapter 1](../docs/reconstruction/01-setup.md) from the top. They were written for one Mac with 48 GB of memory, and heavy steps must run one at a time through `tools/capped.sh`; two at once brought that machine down.

**These are copies.** The scripts that run are the ones in the pipeline folder. Change those, try them, then bring the copies up to date and commit:

```sh
cd ~/datasets/pircas-work && tools/uvp.sh tools/export_scripts.py <this repository>/pipeline
```

It copies byte for byte, and refuses if a script holds a home folder's name, an address, a key or a private name.

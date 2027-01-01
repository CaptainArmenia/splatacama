# 10. Into the app, and live

## Publish only when the owner says so

Show the new version on a local address, beside the live one, and wait for a yes to *that* scene. A yes to one scene isn't one to the next; "looks good" about the place itself isn't one about its surroundings. Say which places are in and which are out before a batch.

## Names

Every file of a scene is called `<site>_land_<version>…`. **A new version is always a new name.** Visitors' browsers keep a file for a year, and the site finds files by name, so an overwritten file breaks the page for everyone who has the old one. Trials get names like `n1` or `s2`; only what is published gets the next `v` number:

```sh
python3 tools/name_version.py <site> <trial> <v…> --dry           # then without --dry; refuses a name that is taken
bash near/pack3.sh <site>_land_<v…>                                # TREE=1 before it above two million splats
```

## Looking at it locally

The app reads its files from the bucket, which lets only the live address and `http://localhost:3000` have them. For anything else build the app with its files from disk:

```sh
python3 tools/near_app.py <app folder> <site> <site>_land_<version> --pictures   # clones the files into public/local-assets/ and changes the site's entry
cd <app folder> && NEXT_PUBLIC_LOCAL_ASSETS=1 pnpm build && NEXT_PUBLIC_LOCAL_ASSETS=1 pnpm start -p 3080
```

- Work in a git worktree of your own; other sessions use the repository too.
- A running `next start` doesn't see files that were added to `public/` after it started. Restart it by its process number, never by name.
- `near_app.py --pictures` is right after chapter 6: the splats, the land and its pictures are this version's, sky and grain stay the older one's. `--all` only where the land was made anew by `ground_again.sh`: then sky and grain have this version's name too. Without either, only the splats and the land's shape change.
- It takes `plainBlur` out for scenes made with chapters 5 and 6, and carries over the land file's own number of photos.
- Test a production build before publishing: the minifier has broken things that worked in development.

## The entry in `landmarks.json`

[src/data/landmarks.json](../../src/data/landmarks.json) has one entry a site; [src/types/site.ts](../../src/types/site.ts) says what each key means. For a scene with its real surroundings:

| Key | From |
|---|---|
| `id`, `name`, `lat`, `lng`, `description` | the place's real name, never "pirca 7" |
| `metersPerUnit` | diameter / 8 |
| `heading`, `sun` | `scenes.json` |
| `gsplatUrl`, `gsplatLightUrl`, `gsplatHeadsetUrl` | `<name>.psplat`, `<name>_light.psplat`, `<name>_light_tree.psplat`. The phones' and headsets' two belong together (`pnpm test` checks it) and may be of a later version than the computer's |
| `view` | `radius`, `maxDistance` in app units; `startBearing`, `startDistance`, `startElevation` for how it opens |
| `environment.land` | the land's files and the numbers from `<name>.json`: `rise`, `columns`, `rows`, `evenRows`, `photos`, … |
| `environment.land.movingSea` | only where the photos' sea moves ([chapter 15](15-moving-sea.md)). The file belongs to one version of the land: with a new one, make it anew or take the key out. `near_app.py` leaves it as it was, `pnpm test` finds the mismatch |
| `environment.land.beach` | with it, on a steep beach: the picture of the gravel its waves uncover and of the water without foam. It goes with the land's version, too |
| `environment.land.rocks` | with it, on a rocky shore: the water without foam, how readily each spot turns white, and where rocks stand. It goes with the versions of the land and of the splats. A site on a hill may name the file of the site below it |
| `environment.land.openSea` | with it, where only open water is in view: `true`, and no picture |
| `environment.land.coast` | only where the far coast stands in layers of its own (chapter 6): its picture, the smaller one for phones, its `mesh`, and `recreated` where part of it is invented, which the credits then say. It goes with one version of the land's mesh, and `pnpm test` checks it |
| `environment.skyPhoto` | the sky's files |
| `plainBlur`, `lightPlainBlur` | only for a model straight from msplat or Brush; the second one for the phones' and headsets' file alone (chapter 7) |
| `photoPosesUrl`, `pano` | the photos' camera places; the 360° photo |

`python3 near/far/entry.py <local landmarks.json> <the publishing copy's> <site>=<version> … --dry` carries entries over and refuses to change anything but the scene's own files.

### A place the app doesn't have yet

1. `python3 tools/first_entry.py my-place --app <app folder> --name "…" --description "…"` writes the whole entry from what `surround_all.sh` left in the trial app. Run it for the local app right after chapter 4, and with the same words for the publishing copy before `entry.py`. A complete example of an entry is in the app's [README](../../README.md).
2. [src/data/places.json](../../src/data/places.json) has to name the scene in exactly one place (`pnpm test` checks it): a new place with its story, or one more scene of a place that is there. The texts come from the community's own survey: never make one up.
3. Its preview, its pin's picture and its photos' camera places aren't in the list `upfiles.sh` makes. `first_entry.py` prints the command that uploads them.
4. Sounds and animals: `pnpm animals` says which bird plays where.

## Upload

`near/far/upfiles.sh` lists every file the entries name, then uploads them with `tools/upload_r2.py`, which never overwrites. It needs a write key for the bucket, kept outside every repository.

```sh
J=<publishing copy>/src/data/landmarks.json DRY=1 bash near/far/upfiles.sh <site>_land_<v…>     # read the list, then without DRY=1
curl -r 0-99 -H "Origin: https://splatacama.vercel.app" -D - -o /dev/null <file's address>       # the bucket's permission shows only on a real download
```

## Going live

1. Files first, then the commit that names them. Until it is deployed nobody sees anything.
2. `pnpm lint`, `pnpm test`, `pnpm build` in the publishing copy. A lint error fails the deploy. (Without pnpm on the machine: the same programs are in `node_modules/.bin/`.)
3. Commit under the identity the hosting service knows; a commit by another one is silently not deployed. Push to `main`, never forced.
4. Wait two minutes, then open the live page **once** as a computer and once as a phone (`tools/visit_round.py https://splatacama.vercel.app computer <folder> <site>`). Don't poll: tight loops trip the host's protection and lock the machine out.
5. Update [12-scenes.md](12-scenes.md), and the pipeline folder's ledger. If a script changed, renew the copies in [pipeline/](../../pipeline/README.md) with `tools/export_scripts.py` and commit them, too.

If something is wrong on the live page, go back by naming the old files again: they are all still in the bucket.

## Licences on the page

The app credits Copernicus, Sentinel-2, CBERS-4A and Depth Any Panoramas. Before using another model or picture source, read its licence: Depth Any Panoramas is non-commercial, and Esri's imagery may be looked at but not baked into anything.

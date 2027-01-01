# 13. Files and formats

## What the app loads for one scene

All in `env2/app/`, then in the bucket, named `<site>_land_<version>` plus:

| Ending | What | Size |
|---|---|---|
| `.psplat` | splats for computers | 9 bytes a splat, 16 with a tree |
| `_light.psplat` | for phones, at most 1,000,000 | 9 to 12 MB |
| `_light_tree.psplat` | the same with a tree, for headsets | 14 to 17 MB |
| `_land.bin` | the painted land's shape | 2 to 3 MB |
| `_land.webp`, `_land_4k.webp` | its colours for eyes near the ground: 8,192 × 2,048, and half that for phones | |
| `_above.webp`, `_above_4k.webp` | its colours for eyes high above, same rows and columns. With `aboveFar` in the `.json`, the far part is a satellite's (chapter 6) | |
| `_middle.webp` | the ground under the splats from straight above, north up, some 40 m wide: what shows through a gap | |
| `_grain.webp` | a tile of gravel, plants and rock face for close by | |
| `_sky.webp`, `_sky_2k.webp` | the sky, rows from 90° up down to −2°, columns as the land's | |
| `.json` | the numbers that go into the app's entry (`environment.land`) | |
| `.splat`, `_light.splat` | the plain files the packed ones are made from. Not uploaded | 32 bytes a splat |

A new version's pictures are often links to the previous version's files. Copy before writing.

Where the sea moves, a scene also loads `<site>_sea_v<n>.bin`, on a steep beach `<site>_beach_v<n>.webp` as well, on a rocky shore `<site>_rocks_v<n>.webp`, and the files that moving seas share (below). Where the far coast stands in layers of its own, it loads `<site>_coast_v<n>.bin` and `<site>_coast_v<n>.webp`, phones `_coast_v<n>_small.webp`.

## `.splat`

32 bytes a splat, no header: position 3 × float32, size 3 × float32 (standard deviations along the splat's own axes), colour and opacity 4 × uint8, rotation 4 × uint8 (w, x, y, z; each `value × 128 + 128`). Frame: the app's, divided by ten; y down. One unit is therefore ten app units, 10 × `metersPerUnit` metres.

Colours are 8 bits a channel and don't depend on the direction one looks from.

## `.psplat`

Written by `tools/prepare_splat.mjs` from the app's own code ([src/splats/prepareSplat.ts](../../src/splats/prepareSplat.ts), read by [src/splats/preparedSplat.ts](../../src/splats/preparedSplat.ts)): the splats as the renderer holds them, 16 bytes each, in an order that keeps neighbours together, stored byte plane by byte plane as differences, gzipped. With `--tree` it also holds the tree for drawing by level of detail. If the renderer or its format changes, every file has to be written again.

## `_land.bin`

A grid of `columns` × (`inner` + `rows` + 1) vertices round the middle (1,024 × 250 in most scenes: 9 + 240 + 1). Column c looks to c × 360 / columns degrees from north, clockwise. The first `inner` rows only close the middle under the splats. All vertices of one kind together, in this order:

| Per vertex | Type | Meaning |
|---|---|---|
| distance and height | 2 × uint16 | distance from the middle `near × (far / near) ^ (v / 65535)` metres; height over the middle `(v / 65535 − 0.5) × rise × distance` metres, in the inner rows `(v / 65535 − 0.5) × 40`. `near`, `far`, `rise` (1, 2, 4 or 8), `columns`, `rows` and `inner` are in the app's entry |
| what stands there | uint8 | how high something stands on the ground, in steps of 2 cm |
| photo | uint8 | which photo painted it; 255: none |
| roughness | uint8 | how much the ground's brightness varies over a hand's width; 255: water |

Then the photos' places, 3 × int16 each, in centimetres east, north, up. Their **number isn't in the file**: `photos` in the app's entry must be the file's own, or everything after it is misread. Then, where the rows are laid unevenly (`evenRows` in the entry), a uint16 a vertex: how far down the picture it sits (v / 65535); and a bit for every triangle beyond the inner rows, saying which of two neighbouring columns steps on.

Check a file by its size: `columns × (inner + rows + 1) × 9 + photos × 6 + columns × rows × 2 / 8` bytes with uneven rows. 1,024 × 250 × 9 + 68 × 6 + 61,440 = 2,365,848 for a scene painted from 68 photos.

The app draws it in [src/effects/photoLand.ts](../../src/effects/photoLand.ts): each piece of land goes over from the picture for low eyes to the one from above as the eye leaves the line along which the photo that painted it looked, by three to nine tenths of the thing's height, unless the ground is seen almost edge-on (under 3 to 6 degrees; beyond `aboveFar` metres, under a third of a degree to one). On a hill that happens at 10 degrees to the side, so **visitors who stand on a hill see mostly the picture from above of the plain round it**: judge both pictures, not only the one for low eyes. The app also puts the site's own rock grain on faces steeper than the pictures can hold.

## `_sea_v<n>.bin`

What a site's photos say about its sea, for the scenes where it moves ([chapter 15](15-moving-sea.md)). Written by `tools/moving_sea/pack_sea.py`, read by `readSeaFile` in [src/effects/seaParts.ts](../../src/effects/seaParts.ts). **It fits one version of the land's mesh only.** First the counts, then all values of one kind together:

| What | Type | Meaning |
|---|---|---|
| counts | 3 × uint32 | points, triangles of open sea, triangles between it and the shore |
| place | 2 × uint16 a point | its row and column in `_land.bin`. The columns go on past the last one where a triangle spans the seam |
| tide | 3 × float32 a point | metres from the water's edge; metres along the shore; how many seconds later than at the site a wave ends its run there |
| water | 4 × uint8 a point | the water's colour without foam, sRGB; how strong a wave has to be to break there |
| sea | 4 × uint8 a point | 255 for sea; how much of the still picture can stay; the way the waves run, east and north (`v / 127.5 − 1`) |
| along | 4 × int8 a point | how much the metres along the shore grow in a metre east and a metre north (127: 2); two to spare |
| triangles | 3 × uint16 each | first the open sea's, then the shore's |
| instead of | 1 bit for each triangle of the land, from the next multiple of 4 bytes on | whether these take its place |

That is a flat beach's. **A steep beach's file begins with a 0** (uint32), then a uint32 with the length of what follows: its waves' numbers and where its pictures lie, as JSON (`BeachFacts` in [src/effects/steepBeach.ts](../../src/effects/steepBeach.ts)). After that comes the table above, with other meanings for some of it:

| What | Meaning on a steep beach |
|---|---|
| tide | metres seaward from where most waves end, the way the water takes, below 0 up the beach; metres along the beach; how many seconds later a wave ends its run there |
| water | from where most waves end, metres out to where they break × 20; metres up to where the largest end × 40; metres to the nearest rock in the water × 10; how much beach there is (0: none, past its ends) |
| sea | 255 for sea; how much of the land's own picture shows; the way the waves run |
| along | the water's colour without foam, sRGB (3 × uint8); how much of the foam in the land's picture stays between waves |

**A rocky shore** has the same layout, with its own facts (`RockFacts` in [src/effects/rockyShore.ts](../../src/effects/rockyShore.ts)): its waves' numbers, where its pictures lie (`picture`; not there when only open sea is in view), and `water`, in which it differs from the first of these shores: small waves, drift, colours of water and foam, whitecaps. The comments there explain each. The values mean:

| What | Meaning on a rocky shore |
|---|---|
| tide | metres to the shore; how high the gravel lies there, from the lowest water's edge (0) to the highest (1), below 0 under water, −1.2 where there is none; how many seconds later than on average a wave gets there |
| water | how much higher the water lies than the land's mesh, in 80ths of a metre; how much it hides of the splats under it; metres to a rock × 10; nothing |
| sea | 255 for sea; how much of the land's own picture shows, not the calm one; the way the waves run |
| along | as on a steep beach |

## `_beach_v<n>.webp`

For a steep beach, straightened: metres along it from left to right, metres seaward downwards. Above, the wet gravel as the waves uncover it; a gap of a few rows; below, the water without foam. Where the rows and the edges lie is in the sea's file (`picture`). Written by `tools/moving_sea/beach_pictures.py`, 3,328 × 1,024 pixels at Pirca Las Locitas. Past its ends the app turns it over.

## `_rocks_v<n>.webp`

For a rocky shore, pictures from above in one file, north up. At Pirca del Rubio Mugre four: the water without foam; below it on the left the same close to the site, finer, with the gravel as it lies at the lowest water; to the right of that how readily each spot turns white (0 to 255 for −3 to 3 spreads of the foam's height), and below that where rocks stand. A shore that visitors reach in several places has several fine ones, and a wide surf has one more, whose four channels are the shapes its foam had at four moments. Their boxes in metres and their places in the file are in the sea's file (`picture`). Written by `tools/moving_sea/rocks_pictures.py`. A site on a hill can use the file of the site below it: Pirca 2 of Caleta Ardiles names `pirca2-04_rocks_v1.webp`, and its sea's file says where that lies in its own frame.

## `_coast_v<n>.bin` and `_coast_v<n>.webp`

A far coast as thin sheets standing one behind the other in front of the land, each at its true distance (chapter 6). Written by `tools/far_coast/export.py`, read by [src/effects/farCoast.ts](../../src/effects/farCoast.ts). The `.bin` begins with a uint32, the length of the JSON that follows (`CoastFacts`): the `place` it is seen from, `near` and `far` in metres, and for each layer, from the back to the front, `columns`, `rows`, its `bearings` and `heights` in degrees, and where it lies in the picture. Then, layer after layer and row by row, a uint16 for each of its (columns + 1) × (rows + 1) points: 0, nothing there; else the distance `near × (far / near) ^ ((v − 1) / 65534)`. The picture has the colours in its upper half and how solid each pixel is in its lower half, because Safari changes colours where a picture is transparent. Like a sea file it belongs to one version of the land, whose mesh lies lower behind it (`COAST_MADE_FOR` in `src/data/landmarks.test.ts`).

## What all moving seas share

Not tied to any place:

| File | What |
|---|---|
| `sea_foam_v1.webp` | 24 × 24 m of real foam. Green: its height, spread like chance (`v / 255 × 6 − 3`); red: the height's square, over 9; blue: light and shade |
| `sea_foam_rocks_v1.webp` | the same between boulders, 16.4 × 16.4 m, lying along the waves' way. Loaded in place of the one above, on rocky shores that have surf |
| `sea_ripples_v1.webp` | the slopes of small waves, across and along the wind, in red and green |
| `sea_noise_v1.bin` | 256 × 256 × 4 bytes: four smooth fields of noise. No picture, because Safari changes the colours of one that is transparent |

## Measurements: `env2/<scene>/`

Metres in the site frame unless said otherwise. All `.npz`.

| File | Holds |
|---|---|
| `cameras` | `names`; `R`, `C` (world to camera, and place) of each photo; `F`, `W`, `H` (focal length and size at scale 1, 1,936 px wide); `orig` (the lens on the photo's own pixels: fx fy cx cy k1 k2 p1 p2); `level`; `R0`, `C0` before levelling |
| `stereo_full/<photo>` | `depth` (float32, along the camera's axis; 0: sky), `cost` (100: no agreement), `neighbours` |
| `near_a/<photo>` | the same for the near ground, measured from 0 m on |
| `points` | `xyz`, `views` (how many photos agree), `photo`, `dist`, `size` (a pixel's width there), `angle` (how far apart the agreeing photos see it from) |
| `open` | per photo at half size: 0 land, 1 sky, 2 sea. `open_before` is the first rule's result, before the repairs |
| `shore_mask/<photo>.png` | 0 land, 1 sky, 2 water, 3 can't be told |
| `votes` | on a polar grid, rings × 2,048 bearings: `z` height, `seen` by how many photos, `roof` the lowest free line of sight, `ground`, `dem` |
| `surface` | the clean surface: `z`, `ground`, `seen`, `sea_mask`, `sea` (its level at the middle), `lean` |
| `layout`, `mesh` | where the picture's rows and the mesh's rows lie |
| `paint`, `above`, `sky` | the pictures before they are written as files |
| `people.json`, `parked.json` | boxes in the photos |
| `sat`, `sat2` | satellite pictures cut round the scene, north up, `half` metres to each side: Sentinel-2 at 10 m (`rgb`) and CBERS-4A at 2 m (`rgb`, `nir`, `cloud`). `shift` in `sat`: how far its features lie east and south of the scene's. The finer one's is measured anew by `land_satellite.py` |

## Points: `near/<site>/*.npz`, `shore/<scene>/*.npz`

`p` place, `k` colour, `n` direction of the surface, `c` how many measurements, `s` the cube's side; in the shore step also `v` (in how many photos) and `firm` (measured, not made up). Useful names: `s3` measured strictly, `f5` with holes filled, `b` what the training starts from; in `shore/`, `w` all that was measured, `f` what becomes splats, `l` the lighter version.

Trained files there: `x.splat` (full), `xl.splat` (light); then joined and stamped `_s.splat`, `_s_light.splat` (both whole). Keep these: a new thinning starts from them. `unsat_<version>.webp` and `undressed_<version>.webp` are the land's picture from above before the satellite's ground and before the grain: each of those two steps starts from them when it runs again.

## A training set: `near/<site>/t/`

`views.npz` lists turned pinhole views cut from the photos (`names`, rotation, place, focal length, size), the pictures lie beside it, `people.txt` holds the views left out, `eyes.npz` the visitors' views without a picture.

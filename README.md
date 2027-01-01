# Splatacama

The heritage of the Chango people on the coast of the Atacama Desert, Chile, in 3D. Visitors fly over a relief map of the coast around the Humboldt Archipelago, open a place to read its story, told by its community and recorded by the project's researchers, and walk into photorealistic 3D reconstructions (Gaussian splats) right in the browser.

The places are *pircas* (dry-stone structures), *majadas* (goat herders' camps) and an *aguada* (a water source). The interface is in Spanish.

## How it works

| Route | What it shows |
| --- | --- |
| `/` | A relief map of the coast from satellite imagery and elevation data, drawn with three.js, its edges dissolving into sea mist. Each place has a pin with its photo. The panel beside it lists the places, and opens each one's story: what it is, testimonies, photos, sources, and its reconstructions. `/?lugar=<place id>` opens one directly. |
| `/scene/[id]` | Full-screen Gaussian splat viewer (three.js with [Spark](https://sparkjs.dev/)) of one reconstruction, with its place's story in a panel (**Historia**), links to the place's other reconstructions, the sound of the place (its sea, wind and animals), and an **Efectos** panel: the real night sky over the site and the camanchaca (coastal fog), plus graphics settings (clouds, atmosphere, coastal mist, seabirds, and a high-quality mode for computers with volumetric clouds). On a VR headset it adds a **Ver en VR** button for walking through the site at real size. |

The places and their stories are in [src/data/places.json](src/data/places.json), and the reconstructions in [src/data/landmarks.json](src/data/landmarks.json). Large assets (the `.splat` files, the map, photos, skies and preview JPEGs) live in a Cloudflare R2 bucket, not in this repo. The app builds each asset URL from `NEXT_PUBLIC_R2_PUBLIC_DOMAIN` and the file name in the JSON, and the browser downloads them straight from the bucket. Every page is static; there's no server code.

## Tech stack

- Next.js 15 (App Router) with React 19 and TypeScript (strict)
- Tailwind CSS 4
- three.js 0.186 for the map and the scenes, with Spark (`@sparkjsdev/spark`) 2.4 for the splats and WebXR for VR headsets
- Cloudflare R2 for asset storage
- pnpm for packages; the project is set up to deploy on Vercel

## Getting started

Prerequisites: Node.js 20 or newer and pnpm 9 or newer. The lockfile is pnpm format v9; the build was last checked with Node 26 and pnpm 10.

```bash
pnpm install
```

Create `.env.local` in the repo root:

```bash
# Required for assets. Public host name of the R2 bucket, without https://
# Example: pub-xxxxxxxxxxxxxxxx.r2.dev
NEXT_PUBLIC_R2_PUBLIC_DOMAIN=your-bucket-public-domain
```

Its name starts with `NEXT_PUBLIC_`, so its value is bundled into the client JavaScript. The app needs no keys or tokens.

Then:

```bash
pnpm dev      # dev server at http://localhost:3000
pnpm build    # production build (also type-checks and lints)
pnpm start    # serve the production build
pnpm lint     # ESLint
pnpm test     # unit tests (Vitest)
pnpm typecheck
pnpm animals  # which animals are played at each site, and why: pnpm animals tenca, pnpm animals el aguilucho
```

The unit tests cover asset URLs, the map's projection, heights, pin grouping and labels, the moving sea's waves, and the data (`landmarks.json`, `places.json`, `windTurbines.json`): unique ids, a place for every reconstruction, coordinates on the map, sizes and camera limits, and asset paths inside the bucket. They don't drive the map or the splat viewer. Before deploying, check a production build with `pnpm build && pnpm start`: the dev server doesn't minify, and minifier problems only show up in production builds.

## Adding or editing a place

[src/data/places.json](src/data/places.json) holds the places, in the order of the list. Their texts are the project's record forms' ("fichas de registro de sitio patrimonial"); the fields are described in [src/types/site.ts](src/types/site.ts) (`Place`).

- `scenes` names the place's reconstructions by their id in `landmarks.json`, with a `label` for each when there are several. Every reconstruction belongs to one place; a test checks it.
- `memory` is a list of blocks: `text` for what the researchers wrote, `quote` for someone's own words, with `by` and, where recorded, `when`. Quotes stay as recorded, except for spelling.
- `photos` name files in the bucket: `<file>_v1.webp`, 1800 pixels wide, and `<file>_thumb_v1.webp`, 720. The pipeline's `tools/place_photos.py` makes them from the survey's originals, without their location data, and crops out people who could be recognised.

## Adding or editing a site

**How a scene is made, from the drone's photos to the live page, is in [docs/reconstruction/](docs/reconstruction/README.md)**: the set-up, every step with its commands, the checks, what was tried and was worse, and publishing. Read it before building, redoing or repairing a scene. The scripts are in [pipeline/](pipeline/README.md), as copies: they run in `~/datasets/pircas-work` on the machine that built the scenes, beside the photos and the measurements. This section is the app's side only: the files and the entry.

1. Upload the scene's files, a preview JPEG and a small square thumbnail (about 160 px) to the root of the R2 bucket, with the pipeline's `upload_r2.py` (its key is kept outside the repo). It won't overwrite a file the bucket already has with other content, because the live site loads files by name: give a rebuilt file a new name (`pirca14_land_v2.psplat`) and switch `landmarks.json` to it in the same commit, so the live site changes only when that commit is deployed.
2. Add an entry to [src/data/landmarks.json](src/data/landmarks.json). The pipeline's `first_entry.py` writes a new place's whole entry, `near_app.py` a new version's file names into one that is there:

   ```json
   {
     "id": "pirca14",
     "name": "Pirca",
     "lat": -29.0,
     "lng": -71.5,
     "heading": 54.5,
     "metersPerUnit": 1.625,
     "description": "Descripción en español…",
     "gsplatUrl": "pirca14_land_v1.psplat",
     "gsplatLightUrl": "pirca14_land_v1_light.psplat",
     "gsplatHeadsetUrl": "pirca14_land_v1_light_tree.psplat",
     "previewUrl": "pirca14_preview.jpg",
     "thumbnailUrl": "pirca14_thumb.jpg",
     "sun": { "bearing": 35, "elevation": 48 },
     "view": { "maxDistance": 22.5, "radius": 7.8 },
     "environment": {
       "background": "#9cbfdf",
       "far": 15000,
       "land": {
         "mesh": "pirca14_land_v1_land.bin", "rise": 2, "columns": 1024, "rows": 240, "inner": 9, "near": 0.05, "far": 60000, "evenRows": 192, "photos": 68,
         "texture": "pirca14_land_v1_land.webp", "smallTexture": "pirca14_land_v1_land_4k.webp",
         "above": "pirca14_land_v1_above.webp", "smallAbove": "pirca14_land_v1_above_4k.webp",
         "middle": { "url": "pirca14_land_v1_middle.webp", "metres": 40 },
         "grain": { "url": "pirca14_land_v1_grain.webp", "metres": 4.4, "rock": 2 }
       },
       "skyPhoto": { "url": "pirca14_land_v1_sky.webp", "smallUrl": "pirca14_land_v1_sky_2k.webp", "top": 90, "bottom": -2 }
     }
   }
   ```

   - `id` becomes the URL: `/scene/pirca14`. Add it to its place's `scenes` in `places.json` too.
   - `description` is what the reconstruction shows; the place's story goes in `places.json`.
   - `heading` says which way is north in the scene: it's the turn the pipeline gave the scene (`heading` in its `scenes.json`). The night sky, the camanchaca's wind and the wind turbines need it.
   - `metersPerUnit` is the site's real size: meters per splat viewer unit. The pipeline scales each site so its main structure is 8 units across, so this is the structure's diameter in meters divided by 8. VR and the effects need it.
   - `view` limits the camera, in viewer units: `maxDistance` is how far it may zoom out, and `radius` how far from the site's centre it may go: as far as the splats were made to be looked at from. Without it the viewer uses 14 and 14. Never limit its angle.
   - `environment` is what surrounds the splat (see `SceneEnvironment` in [src/types/site.ts](src/types/site.ts)). Every live site but pirca0 has `land` and `skyPhoto`, the surroundings from its photos; [docs/reconstruction/13-files-and-formats.md](docs/reconstruction/13-files-and-formats.md) says what is in each file. `land.movingSea` names the file that makes the photos' sea move, so far at Pozo de Agua Dulce, at Pirca Las Locitas on the beach, at Pirca del Rubio Mugre, at Pirca del Chango Amaro, at Pircas de Amaro and at the three pircas of Caleta Ardiles ([how it was made](docs/reconstruction/15-moving-sea.md)); it fits one version of the land's `mesh` only. On a steep beach `land.beach` goes with it, the picture of the ground its waves uncover, and on a shore of boulders or in a harbour among rocks `land.rocks` (a site that sees the same shore from farther off names the nearer one's). A site on a hill that sees only open water has `land.openSea` and no picture. `land.coast` is the far coast and hills in layers with outlines of their own, so far at Pirca del Rubio Mugre; its `mesh` must be the one that lies low behind them. The viewer still draws the older kinds too: a terrain and a sky (`terrainUrl`, `skyUrl`: pirca0), or a bubble (`skyGradient`, `rim` and, by the coast, `sea`). `background` is the haze colour.
   - `environment.scrubUrl` (pirca0 only) is the plants and stones scattered on that terrain: a small JSON file the pipeline's `scrub_atlas.py` writes, naming an atlas image cut out of the site's photos, which goes next to it in the bucket.
   - A `.psplat` is a third to a half of the `.splat`'s size with the same picture; the pipeline's `prepare_splat.mjs` makes it. A scene of more than 2 million splats, and the version headsets load, need its `--tree`, so visitors' browsers don't have to build the level-of-detail tree.
   - `sun` is where the sun stood in the site's photos (`bearing` from north and `elevation`, degrees, from the pipeline's `sun_position.py`) and how hard its shadows were (`shadows`, 1 under a clear sky, about 0.35 under cloud). The plants' shadows and the light on the site's people follow it. Without it they get pirca0's early-afternoon sun.
   - `gsplatUrl`, `previewUrl`, `thumbnailUrl` and the environment's URLs are paths inside the bucket. The app also accepts a full URL, which is handy for testing a local file, but `pnpm test` rejects one in a committed site.
   - `previewUrl` is the picture on the button that opens the scene. `thumbnailUrl` is drawn on the map pin; without it, the pin uses the preview.

Places close enough that their pins overlap are fine: they become one pin with their number, and clicking it flies in until they part.

The map has 13 places with 18 reconstructions. All but Quebrada Cachinales are shown in their real surroundings, out to the horizon: the land and the sky were measured and painted from the site's own photos (`environment.land` and `environment.skyPhoto`, written by the pipeline's `surround_*.py`), and the splat lies on that same land. Quebrada Cachinales (`pirca0`) is a phone capture of 59 photos and keeps its original splat with the synthetic terrain, plants and sky around it: its version with surroundings from the photos was live on 25 December 2026 and the user preferred this one. It has the real wind turbines of Cabo Leones II drawn on its horizon ([src/data/windTurbines.json](src/data/windTurbines.json)). The other sites are drone captures of October and November 2026; seven of them were captured again on 21 and 22 November, and only the new capture is kept.

To try scene files before uploading them, put them in `public/local-splats/` (gitignored) and point a site's URLs at `http://localhost:<port>/local-splats/<file>` without committing that. Files in the bucket only load on `http://localhost:3000` (see the CORS note below).

### People

A site can have people walking it: `npcs` in its `landmarks.json` entry, each with a `name`, a `model` (a `.glb` in the bucket) and the `walkSpeed` of the model's walk animation (metres a second at its own speed). [src/effects/npc.ts](src/effects/npc.ts) finds the ground she can walk (open, gently sloping, clear of the walls and bushes the site analysis found, on the splat's own ground) and has her wander it: to a spot, often by the walls, at her own unhurried pace, then standing a while to look around, mostly at the site or the visitor. When the visitor is near and in front of her (within 5 m), she turns her head to look at them, walking or standing. The walk's playback follows her speed, so her feet don't slide.

The characters are inspired by members of the Chango families of these sites, and go on the live site only with their OK. The first, Doña Estermila Álvarez Hidalgo, the families' matriarch, close to 90, was made for pirca0 and is waiting for that OK: she's in no `landmarks.json` entry and her model isn't in the bucket. To try her locally, add `"npcs": [{ "name": "Doña Estermila", "model": "http://localhost:<port>/local-splats/npc_estermila.glb", "walkSpeed": 0.289 }]` to pirca0's entry without committing it. They're built outside the repo, in `~/datasets/pircas-work/npc/` (its README): a MakeHuman body and clothes in Blender, and CMU motion capture moved onto it.

### Wind turbines

[src/data/windTurbines.json](src/data/windTurbines.json) lists the real turbines around a site, and [src/utils/windTurbines.ts](src/utils/windTurbines.ts) draws them with turning rotors, each at its true compass bearing and scaled to look as big as the real one. pirca0 has all 295 within 20 km, in seven farms. The pipeline's `tools/turbines/osm_turbines.py` writes them from OpenStreetMap, with each farm's hub height and rotor diameter, which OpenStreetMap rarely has (the script lists them and their sources; one group of 24 near the site matches no farm found, and is drawn as the area's most common model). Each entry ends with a distance and a base elevation, which place it:

- **On a site with terrain** (pirca0), the turbines stand on the terrain at their real distances, and its hills hide their bases as the real ridge does in pirca0's photo. The pipeline writes the two numbers from the same terrain: `env_build.py <id> <out> --turbines <this repo>/src/data/windTurbines.json`. Re-run it whenever the terrain is rebuilt.
- **On a full splat without terrain**, they're a backdrop drawn much nearer than they are, standing where the splat's ground meets the sky below each of them; anywhere else they'd float above the horizon when the camera rises. A splat's far ground is a soft smear, so those numbers are fitted to renders from about 30 camera positions, with the scripts in `~/datasets/pircas-work/tools/turbines/`.

`sky` holds the sky colours behind the turbines, measured from renders; blades thinner than a pixel are faded toward them.

`windFrom` sets which way the rotors face. For pirca0 it's 200°, which shows the rotors almost side-on from the site, as in its photo.

## Project layout

```
src/
  app/
    page.tsx                  map page
    scene/[id]/page.tsx       a reconstruction's page
    layout.tsx, globals.css   fonts, colours and the two surfaces (paper and glass)
    not-found.tsx             404 page
  components/
    map/
      MapExplorer.tsx         the map page: the map, and the panel with the list or a place's story
      RegionMap.tsx           the relief map with its pins, names and buttons
      PlaceList.tsx           the list of places and the credits
      useSelectedPlace.ts     the open place, kept in the address
    place/
      PlaceStory.tsx          a place's story, on the map and in its scenes
      PhotoGallery.tsx        its photos, small and full screen
    scene/
      GSplatViewer.tsx        splat viewer (Spark): loading, surroundings, camera limits, VR
      ScenePlace.tsx          over a scene: back to the map, the place's card and its story
      SceneEffectsPanel.tsx   the "Efectos" panel: night, camanchaca, graphics settings
      SceneSound.tsx          the sound button and its panel: what is heard here, each on or off, and who recorded it
      SceneLoading.tsx, SceneCredits.tsx, PanelToggle.tsx
    ui/
      Panel.tsx               the paper panel: at the side, or a sheet at the bottom on a phone
      Icon.tsx                the line icons
  map/
    regionScene.ts            draws the relief map with three.js: camera flights, mist, the sea's waves, sharper tiles close by
    relief.ts                 builds the relief: the coast in fine pieces, coarser from afar, and the region round it
    region.ts                 where the map's files go, its projection, heights and names
    tiles.worker.ts           fetches and unpacks the map's close-by tiles, cuts them in strips, and works out the shore for its waves
    shore.ts                  how far from the shore each piece of sea is, and how much the waves break there
    life.ts                   the whales, boats, gulls and pelicans on the map: where each one is, and when
    lifeShapes.ts             their shapes and sizes, and the shaders that move and colour them
    route.ts                  a smooth course through given points, for the whales and boats
    pins.ts                   groups overlapping pins and picks the names that fit
    passInput.ts              lets the map be dragged and zoomed from its pins and names
  splats/                     a scene's splats, handled in a worker so the page never waits for them
    splatScene.ts             the page's side: loads a scene and has Spark sort it through the worker
    splat.worker.ts           downloads, unpacks and sorts the splats, and reads the site off them
    depthSort.ts              the order to draw them in, from where the camera is
    nearView.ts               which of them are near the view: the others aren't drawn
    motionDetail.ts           how sharp to draw while the camera moves, on a device that can't keep up
    leanShader.ts             a shorter pixel shader for the splats than Spark's, for the same picture
    frontToBack.ts            a faster way to paint them while the camera moves, on a device that can't keep up
    depthSort.c               the sort's core, built into depthSortCore.ts by tools/build-depth-sort.sh
    preparedSplat.ts          the .psplat format (prepareSplat.ts writes it, for the pipeline)
  effects/                    the scene effects, built from the splat when a scene loads
    siteAnalysis.ts           reads ground, walls and bushes off the splats
    sceneEffects.ts           turns effects on and off across the splat, terrain, sky and turbines
    photoLand.ts, photoSky.ts, splatLand.ts, photoSea.ts, nightSky.ts, camanchaca.ts, daylight.ts, seabirds.ts, scrub.ts
    movingSea.ts              the waves of the photos' sea, where it moves: over the sandbars of a flat beach
    steepBeach.ts             the same for a cove that ends on a steep beach
    rockyShore.ts             and for a shore of rocks: boulders, a harbour, or open surf; seaParts.ts has what the three share
    farCoast.ts               headlands and hills far off, in layers with outlines of their own
    npc.ts                    people who walk a site: finds the walkable ground, wanders, walks and idles
  utils/
    assetUrl.ts               bucket paths to R2 URLs
    placeViews.ts             a place's middle and pictures, for the map
    sceneEnvironment.ts       sky around a splat, and the terrain with its detail texture where there is one
    meshAntialias.ts          smooths the meshes' edges (FXAA) without touching the splats
    photoPoses.ts             the photos' camera positions, drawn as wireframe pyramids (Efectos > Cámaras de las fotos)
    windTurbines.ts           real wind turbines on a scene's terrain or backdrop, with turning rotors
    walkArea.ts               where a visitor can walk in VR: ground height, walls and bushes, edge of the detailed area
    vrWalk.ts                 the VR session: walking and turning with the controllers, kept inside the walk area
  sound/                      what is heard in a scene (Web Audio)
    sceneSound.ts             puts it together: each sound on or off, start on the first click, listener follows the camera
    soundscape.ts             a site's sounds and their places; wind strength, and shelter behind walls
    sea.ts, wind.ts, life.ts, spots.ts  the sea, the wind and bushes, the animals, and what only one site has
    turbineSound.ts           the nearest wind turbines, recorded under two real ones, each from where it stands
    soundFiles.ts             loads the recordings
    soundTexts.ts, soundChoice.ts  what the panel says, and what the visitor turned off
  data/places.json            the places and their stories
  data/landmarks.json         the reconstructions
  data/windTurbines.json      wind turbines near the sites, by site id
  data/soundscapes.json       what is heard at each site; sounds.json has the recordings, soundCredits.json who made them
  data/siteAnimals.json       our record of which animal is played where, when and on what evidence (pnpm animals; not shown)
  types/site.ts               the types of all three
public/data/stars.json        the star catalogue for the night sky
next.config.js                two webpack rules: the deployed site's list, and a fix for Safari
```

## Configuration notes

- **Map view.** The views, the camera's limits and the mist are at the top of [src/map/regionScene.ts](src/map/regionScene.ts); the relief's cells, of [src/map/relief.ts](src/map/relief.ts); pin sizes and how names are written, in [src/components/map/RegionMap.tsx](src/components/map/RegionMap.tsx); how many whales, boats and birds there are, and where they go, at the top of [src/map/life.ts](src/map/life.ts). The map's pictures and heights are baked by the pipeline's `tools/region_*.py`; if they change, give them a new version number there and in [src/map/region.ts](src/map/region.ts).
- **Splat viewer.** Camera start position, up vector, scene scale and the default camera limits are set in [src/components/scene/GSplatViewer.tsx](src/components/scene/GSplatViewer.tsx). The camera can look from any angle, but it can't zoom out past the site's `maxDistance`, leave the circle of its `radius`, or go below a standing visitor's eye height.
- **Effects.** Colours and fog distances are at the top of [src/effects/sceneEffects.ts](src/effects/sceneEffects.ts). The night sky uses today's date at the chosen hour, in Chile's summer time (UTC-3).
- **Sound.** What is heard at a site comes from [src/data/soundscapes.json](src/data/soundscapes.json), written by the splat pipeline (`tools/sound_sites.py`): how loud the sea is, and from where, comes from a model of the surf along the real coast (the shoreline the scenes' surroundings were built with, and the land in its way), and the animals are species recorded around these places. No two sites share the recording of their shore or their lead animal. The recordings are public ones from similar shores and deserts, many of them in Chile, not from the sites. Levels are the constants at the top of each file in [src/sound/](src/sound); the pipeline's `tools/sound_render/render.py` renders every site with this code, faster than real time, and prints how loud each sound is and how far it stands out. Nearly all the animals' recordings, the crickets', the cliffs' wind and one distant sea are licensed for non-commercial use only (CC BY-NC and BY-NC-SA). At El aguilucho, a majada where the survey tells of goats kept until the late 1980s, the panel also offers their bells, off by default: a memory of the place, not something there today.
- **VR.** Headsets (and computers with one attached) get a **Ver en VR** button. The left stick walks where you look, the right stick turns in 30° steps, and walking around the room works too. Without controllers, a pinch held with the left hand walks where you look, and one with the right hand picks up a coin: throw it and you jump to where it lands (a controller's triggers do the same). Visitors stay on the ground and can't walk through walls or bushes or past the well-captured part of the scene; all of that is read off the splats when the scene loads ([src/utils/walkArea.ts](src/utils/walkArea.ts), tuned in `WALK_CONFIG`). Speed, turning and headset rendering settings are in `VR_CONFIG` in [src/utils/vrWalk.ts](src/utils/vrWalk.ts). Phones don't get VR.
- **Credits.** The map's list ends with the survey's and the map data's credits (Copernicus Sentinel-2 and elevation model, CBERS-4A imagery © INPE under CC BY 4.0, NOAA's ETOPO 2022, OpenStreetMap for names). Scenes show credits their data's licences ask for: OpenStreetMap for the wind turbines, Copernicus (elevation data and Sentinel-2 imagery) for the terrain and the far relief, CBERS-4A imagery (© INPE, CC BY 4.0) for the far ground where a scene shows it from above (`aboveFar`) and for hills recreated after it (`coast.recreated`), and the CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu, created with funding from NSF EIA-0196217) for the people's movement. The people's bodies and clothes are MakeHuman's, public domain (CC0). The sounds' recordings are credited in each scene's sound panel, only those heard there; the star catalogue is d3-celestial's `stars.6.json`.
- **Rendering.** The map only redraws when something changes, to save battery.
- **R2 bucket.** The browser loads assets straight from the bucket, so its CORS rule must allow `GET` from every origin the site runs on. It lists `https://splatacama.vercel.app` and `http://localhost:3000`. Vercel preview deployments and other local ports aren't on the list, so the map and the scenes fail to load there until they're added.

## Offline version

A build with `NEXT_PUBLIC_LOCAL_ASSETS=1` needs no internet: the map, the photos and the scenes load from `public/local-assets/` (gitignored) instead of the R2 bucket. The pipeline that builds the scenes fills it from the machine's own disks (`tools/app_local_assets.py <app dir>` in `~/datasets/pircas-work`), then:

```bash
NEXT_PUBLIC_LOCAL_ASSETS=1 pnpm build && pnpm start
```

Rerun the tool and rebuild after the data in `src/data/` changes.

// One reconstruction: a scene page of its own (src/data/landmarks.json)
export interface Site {
  id: string;
  // Shown on a developer's machine only: the deployed site has no pin and no scene page for it (src/data/sites.ts)
  localOnly?: boolean;
  name: string;
  lat: number;
  lng: number;
  // What this reconstruction shows, in Spanish. The place's own story is in places.json
  description: string;
  gsplatUrl: string;
  // A lighter version of the scene (fewer splats, a smaller file) that phones, tablets and headsets load instead:
  // their GPUs and connections can't take the full one
  gsplatLightUrl?: string;
  // The same with the tree for its level of detail, for headsets, which draw only part of it at a time
  gsplatHeadsetUrl?: string;
  previewUrl?: string;
  // Small square image, for the map's pins and the lists
  thumbnailUrl?: string;
  // Which way is north in the splat scene: the turn tools/ply_to_splat.py gave it (`heading` in the splat pipeline's
  // scenes.json), in degrees. North points along (sin h, 0, cos h) in the viewer's frame and east along
  // (cos h, 0, -sin h). The night sky, the camanchaca's wind and the wind turbines use it.
  heading: number;
  // Metres per splat viewer unit, the site's real size. The splat pipeline scales each site so its main structure is
  // 8 units across, so this is the structure's diameter / 8. VR shows the scene at real size with it, and the effects
  // (fog, night sky, people) are built in metres.
  metersPerUnit: number;
  // The sun of the site's photos, for the shadows of its people and of the plants around it
  sun?: SiteSun;
  // How far the splat viewer's camera may go; unset fields use the viewer's defaults
  view?: SceneView;
  // Terrain and sky drawn around the splat, for a splat cropped to the site
  environment?: SceneEnvironment;
  // People who walk the site (src/effects/npc.ts)
  npcs?: SceneNpc[];
  // The drone's 360 degree photo of the site. The viewer doesn't show it (its button was removed on purpose); the splat
  // pipeline reads it, and photoPoses.ts marks where it was taken
  pano?: ScenePano;
  // Where every photo the site was reconstructed from was taken: a JSON file in the R2 bucket, written by the
  // pipeline's site_cameras.py in the viewer's frame (see src/utils/photoPoses.ts for its layout)
  photoPosesUrl?: string;
  // Draw the splat with the trainer's blur instead of the renderer's anti-aliased one (see GSplatViewer.tsx): for
  // models that come out washed otherwise. Check a site in the app both ways (?blur=plain, ?blur=aa) before setting it.
  plainBlur?: boolean;
  // The same for the gsplatLightUrl scene, when it is an older model that needs the other blur. Defaults to plainBlur.
  lightPlainBlur?: boolean;
}

// A 360 degree photo taken at a site and registered in its reconstruction by the splat pipeline (pano_register.py
// finds where it was taken and how it is turned; pano_site.py writes this entry).
export interface ScenePano {
  // Equirectangular image in the R2 bucket, 8192 pixels wide
  url: string;
  // The same at 4096 pixels, for phones
  smallUrl?: string;
  // Where it was taken, in the viewer's frame and units
  position: number[];
  // The turn (x, y, z, w) from the photo's frame to the viewer's. The photo's frame is a camera's looking at the
  // image centre: x right, y up, z back.
  quaternion: number[];
  // How far each pixel of the photo is (not shown either)
  depth?: PanoDepth;
}

// A 360 photo's depth map: estimated from the photo alone by a depth model (Depth Any Panoramas) and scaled to the
// site's reconstruction by the pipeline's pano_depth_fit.py.
export interface PanoDepth {
  // PNG in the R2 bucket, equirectangular like the photo. Each pixel holds 16 bits in its red (high) and green (low)
  // bytes: the distance is near * (far / near) ^ (value / 65535) metres, and 65535 is the sky.
  url: string;
  near: number;
  far: number;
  // How far the camera may move from the photo's viewpoint, in metres: about half the distance to the nearest thing
  // in the photo. Farther, the gaps behind things (which one photo can't fill) open too wide.
  reach: number;
}

// Where the sun stood when a site was photographed: its compass bearing and its elevation, in degrees (the splat
// pipeline's sun_position.py works them out from the photos' time and place), and how hard its shadows were: 1 under
// a clear sky (the default), toward 0 under cloud.
export interface SiteSun {
  bearing: number;
  elevation: number;
  shadows?: number;
}

// A person who walks a site: a rigged glTF character with "walk" and "idle" animations, made by the pipeline's npc
// tools (outside the repo). Inspired by real people of the Chango families of these sites, with their OK.
export interface SceneNpc {
  name: string;
  // Path in the R2 bucket
  model: string;
  // How fast the walk animation moves at its own speed (metres a second): the app plays it faster or slower to keep
  // her feet in step with how fast she goes
  walkSpeed: number;
  // How fast she walks (metres a second; npc.ts has a default)
  pace?: number;
}

// Camera limits for one site, in viewer units (the site's main structure spans about 8). The camera may look from
// any angle, but not from too far away or from outside the part of the scene captured in detail.
export interface SceneView {
  // How far the camera may zoom out from the point it orbits
  maxDistance?: number;
  // How far from the site's centre the camera may go, measured on the ground: about where the splat starts to fade
  radius?: number;
  // Where the start camera (and the reset button's) looks down from, in degrees above the horizon, for a site
  // photographed only from high up: it opens on the view that holds up best. Only a starting view: the camera is
  // never limited in angle, only in distance and to staying above the ground (the user's rule).
  startElevation?: number;
  // Which side the camera starts from, as a compass bearing from the centre (degrees), and how far away in viewer units;
  // without them, the usual corner and distance
  startBearing?: number;
  startDistance?: number;
  // false: no VR button. For sites photographed from high up or from one side only, where walking at eye level
  // would go through blur and needles.
  vr?: boolean;
  // How close the camera may zoom in to the point it orbits (the default is 1)
  minDistance?: number;
}

// Surroundings for a site whose splat covers only the site itself (the photos saw the ground farther out only
// edge-on, so a splat of it is all needles and smears). Built by the splat pipeline's env_build.py, in viewer units.
export interface SceneEnvironment {
  // Without it the site is a bubble: its splat fades out into the sky's haze toward the land it doesn't show (baked
  // into the file by the pipeline's splat_bubble.py), with the sky around and, by the coast, `sea`.
  // glTF terrain out to the horizon. Its "terrain_under" nodes lie under the splat: they are drawn without writing
  // depth, so the splat always covers them and they show only through holes. Its materials can carry a tiling detail
  // texture (extras.detail; see addTerrainDetail in sceneEnvironment.ts).
  terrainUrl?: string;
  // Equirectangular sky for a sphere around the camera, drawn behind everything
  skyUrl?: string;
  // ... or a sky of a few colours, in place of a picture: [elevation in degrees (-90 to 90), red, green, blue (sRGB,
  // 0-255)], from low to high, as the site's photos had it (the pipeline's sky_gradient.py). The clouds and the sun are
  // drawn over it as over a picture.
  skyGradient?: number[][];
  // The land around the site, measured and coloured from the site's own photos (src/effects/photoLand.ts)
  land?: SceneLand;
  // The sky of the day the site was photographed, from the same photos (src/effects/photoSky.ts), in place of the drawn
  // one by day
  skyPhoto?: ScenePhotoSky;
  // Without terrain: where the splat fades into the sky, and by the coast, the sea
  rim?: SceneRim;
  sea?: SceneSea;
  // The site's plants for the land around it: a JSON file naming their atlas image, which lies next to it, and each
  // kind's size (see src/effects/scrub.ts; the pipeline's scrub_atlas.py cuts them out of the site's photos)
  scrubUrl?: string;
  // How far the plants stand as cut-out cards: metres per metre of a plant's size (the default is 130: a 1.3 m shrub
  // to about 110 m). Lower for an atlas cut from the drone's oblique shots (the second batch's), whose plants are
  // flat ovals that read as stickers on the slopes.
  scrubReach?: number;
  // How much the terrain's brightest sand is tinted a warm sand colour, 0 to 1 (the default is 0.15). High where far
  // dunes came out a bluish white that read as snow (the second batch); low where the site's own sand is as pale
  // and the land must meet the splat's.
  paleSand?: number;
  // The haze colour the terrain fades to at the horizon, also drawn behind everything
  background?: string;
  // Camera far plane (viewer units), for terrain reaching the horizon; the default is 1000
  far?: number;
}

// Real wind turbines near a site, drawn by src/utils/windTurbines.ts: each at its true compass direction from `origin`,
// scaled to look as big as the real one. On a site with terrain they stand on it at their real distances; without,
// they're a backdrop on the splat's horizon. src/data/windTurbines.json holds them by site id. pirca0 has every turbine
// within 20 km in OpenStreetMap (fetched 2026-11-09; the pipeline's tools/turbines/osm_turbines.py writes them): seven
// farms, the nearest 530 m away, and Cabo Leones II's row in its photo. Pirca 1 and 2 have none within 25 km, and
// Pirca 3's, 9-25 km north, are hidden behind the ridge north of it.
export interface SceneTurbines {
  // [lat, lng] where the scene was captured: bearings and distances to the turbines are measured from here
  origin: number[];
  // Compass bearing the wind blows from; the rotors face it
  windFrom: number;
  // The sky behind the turbines at 0, 4 and 8 degrees above the horizon (CSS colours, measured from renders): blades
  // thinner than a pixel are drawn a little wider and faded toward it
  sky: string[];
  // [lat, lng, hub height in metres, rotor diameter in metres, distance, base elevation] for each turbine. The sizes
  // are its wind farm's model (osm_turbines.py lists them and their sources). Distance (viewer units, from the site centre) and base elevation (degrees above level,
  // seen from the site centre at ground height) place its base: on a site with terrain, where the terrain is under the
  // turbine (the pipeline's env_build.py --turbines writes them); without, where the splat's horizon is below it, so
  // the two stay together as the camera moves, fitted to renders from many camera positions (README, "Wind turbines").
  turbines: number[][];
}

// Where the splat of a site without terrain fades out: the pipeline's splat_bubble.py blends its colours into one of haze
// there, and the app swaps that for the sky's own behind it (createRim in src/effects/sceneEffects.ts)
export interface SceneRim {
  // A PNG in the R2 bucket, north up, `half` metres each way from the site's centre: the haze's share of a splat's colour
  map: string;
  half: number;
  // The haze's colour (sRGB, 0-255)
  haze: number[];
}

// The sea at a site without terrain (src/effects/photoSea.ts): its water ends at the shoreline found in the site's own
// photos and has their colours. In metres east, north and up from the site's centre.
export interface SceneSea {
  // The maps' name in the R2 bucket, without their endings (_shore.png, _coast.png, _sea_colour.png, _sea_photo.png
  // and _fade.png; photoSea.ts says what each holds)
  maps: string;
  // The water's height
  level: number;
  // How far each way the maps reach: the shoreline's, the coast's farther out, and the photos' own water
  half: number;
  far: number;
  photoHalf: number;
  // The open sea's colour looking down into it and seen from low down (sRGB, 0-255), as the photos have them
  deep?: number[];
  grazing?: number[];
  // The sea fades into the sky over `width` metres toward the land that isn't shown; `half`: that map's reach
  fade: { half: number; width: number };
}

// A place of the heritage survey (src/data/places.json), with one or more reconstructions. Its texts are the project's
// record forms' ("fichas"): people's words are quoted as recorded, with only their spelling corrected.
export interface Place {
  id: string;
  name: string;
  otherNames?: string;
  // What kind of place it is (majada, refugio, ...), what it is built of, and where it is
  kind: string;
  construction?: string;
  locality: string;
  // Its reconstructions: ids in landmarks.json, with a name for each where there are several
  scenes: { id: string; label?: string }[];
  // The form's own sections
  summary: string;
  use?: string;
  memory: MemoryBlock[];
  meaning?: string;
  archaeology?: string;
  state?: string;
  notes?: string;
  sources: string[];
  photos: PlacePhoto[];
}

// Told by the project's researchers, or by someone of the community in their own words
export type MemoryBlock =
  | { text: string }
  | { quote: string; by?: string; when?: string; note?: string };

// A photo of the survey: `file` is its name in the R2 bucket without the ending (photoUrl in src/utils/assetUrl.ts)
export interface PlacePhoto {
  file: string;
  width: number;
  height: number;
  caption: string;
}

// The land around a site out to the horizon (src/effects/photoLand.ts; the pipeline's surround_export.py writes it)
export interface SceneLand {
  // Its vertices: (inner + rows + 1) rows of `columns` pairs of uint16. Column c lies c * 360 / columns degrees from
  // north, clockwise; the first number v is its distance from the site's centre, near * (far / near) ^ (v / 65535) metres,
  // the second its height over it, (v / 65535 - 0.5) * rise times that distance. The first `inner` rows only close the middle,
  // under the splat, so that no sky shows through a gap in it: their heights are (v / 65535 - 0.5) * 40 metres, their
  // colours those of `middle`
  // After them, a byte a vertex: how much of its height is something that stands on the ground (a bush, a rock), in
  // steps of 2 cm. Then another: which photo painted it (255: none). Then another: how much the ground's brightness
  // varies over a hand's width, times 510 (255: it's water). Then the photos' places, three int16 each: cm east, north
  // and up from the site's centre. Then, with `evenRows`, a uint16 a vertex: how far down the picture it lies, v / 65535.
  // Near the site the rows lie as if there were `evenRows` of them, evenly; far out where the ground needs them.
  // Last, 2 * rows bits a column (lowest first): the triangles between it and the next one, outwards from the first row under
  // the picture. 1: the triangle's far corner is this column's next row, 0: the next column's
  mesh: string;
  evenRows?: number;
  photos: number;
  columns: number;
  rows: number;
  inner: number;
  near: number;
  far: number;
  rise: number;
  // Its colours, on the same grid: 8192 pixels round, and half that for phones and headsets
  texture: string;
  smallTexture?: string;
  // The same as seen from above (the first is as the low-flying drone saw it, where bushes and rocks hide what lies
  // behind them)
  above?: string;
  smallAbove?: string;
  // From about this many metres on, where the photos show nothing but streaks, the picture from above is a satellite's:
  // real ground, so there it takes over at flatter angles too. The satellite's licence asks for a credit (SceneCredits)
  aboveFar?: number;
  // The ground's fine grain for a visitor standing close: a tile this many metres wide, red for bare ground, green for
  // low plants, 128 where it changes nothing. Blue, if there's `rock`, is the site's rock seen straight on, this many
  // metres wide: for faces so steep that the pictures are stretched over them
  grain?: { url: string; metres: number; rock?: number };
  // The middle from straight above, north up, this many metres wide
  middle?: { url: string; metres: number };
  // Where the waves of the picture's sea move (src/effects/movingSea.ts): the sea's own mesh, with what the site's photos
  // say about it. Without it the sea is as still as the photo
  movingSea?: string;
  // With it, on a steep beach (src/effects/steepBeach.ts): the ground its waves uncover and the water without their foam
  beach?: string;
  // With it, on a shore of boulders (src/effects/rockyShore.ts): the water without foam, and how readily it turns white. (Of a
  // site that sees the same shore from farther off: the nearer one's)
  rocks?: string;
  // With it, where the site lies on a hill and sees nothing but open water, hundreds of metres off: no shore, and no picture
  openSea?: boolean;
  // The coast and the hills far off, in layers with outlines of their own (src/effects/farCoast.ts): their picture, a smaller
  // one for phones and headsets, and where each point of them lies. The land's `mesh` must be one that lies low behind them.
  // `recreated`: no photo shows some of the hills. A satellite's picture says where their rocks are, and its licence asks for
  // a credit (SceneCredits)
  coast?: { url: string; smallUrl: string; mesh: string; recreated?: boolean };
}

// The sky from a site's own photos (src/effects/photoSky.ts; the pipeline's surround_sky.py paints it)
export interface ScenePhotoSky {
  // Its left edge is north and it runs clockwise; its rows go from `top` to `bottom` degrees above the horizon
  url: string;
  smallUrl?: string;
  top: number;
  bottom: number;
}

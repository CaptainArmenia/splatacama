/**
 * The scene effects the viewer's "Efectos" panel turns on: night (the real night sky over the site) and the
 * camanchaca (coastal fog), and its graphics settings. Each changes several parts of the scene at once: the splat, the terrain and sky around it, the wind turbines and the page background.
 *
 * The effects are built in a "metric" frame: metres, y up, the site at the origin (see siteAnalysis.ts). A group
 * inside the scene's world group turns and scales them into the viewer's frame (y down, viewer units), so in VR,
 * where the world is shown upright at real size, they come along.
 */
import * as THREE from 'three';
import { dyno, type SparkRenderer, type SplatMesh } from '@sparkjsdev/spark';
import { createCamanchaca, FOG_WISPS, type Camanchaca } from '@/effects/camanchaca';
import { createDaylight, createSplatShadow, sunDirection, type Daylight } from '@/effects/daylight';
import { createSeabirds } from '@/effects/seabirds';
import { loadScrub, type Scrub } from '@/effects/scrub';
import { createNightSky, type NightSky } from '@/effects/nightSky';
import { createPhotoSea, type PhotoSea } from '@/effects/photoSea';
import type { SiteAnalysis } from '@/effects/siteAnalysis';
import {
  cloudShadowEdge, cloudShadowField, cloudShadowLight, skyColourAt, terrainAnisotropy, type LoadedEnvironment,
} from '@/utils/sceneEnvironment';
import { createNpc, type Npc } from '@/effects/npc';
import type { SceneNpc, SceneRim, SceneSea, SiteSun } from '@/types/site';
import type { PhotoLand } from '@/effects/photoLand';
import type { PhotoSky } from '@/effects/photoSky';
import { joinSplats } from '@/effects/splatLand';
import { assetUrl } from '@/utils/assetUrl';
import type { WindTurbines } from '@/utils/windTurbines';

const NIGHT = {
  // Everything lit by daylight is multiplied by this: moonless, a little blue
  tint: new THREE.Color(0.2, 0.24, 0.36),
  fogTint: new THREE.Color(0.16, 0.18, 0.26),
  background: new THREE.Color('#03050b'),
};

const FOG = {
  color: new THREE.Color('#cfd4d8'),
  nightColor: new THREE.Color('#14171d'),
  // Where the terrain starts to fade into the fog and where it's gone (metres)
  near: 15,
  far: 300,
};

// How much of the sky the clouds cover when they're on (0 to 1; see sceneEnvironment.ts): fair-weather cumulus
const CLOUD_COVER = 0.62;

// Which way the Pacific's swell runs onto the coast (compass bearing): in from the south-west
const SWELL_BEARING = 60;

// Chile's coast keeps UTC-3 in the southern summer (and UTC-4 in winter; the night sky uses -3 all year)
const UTC_OFFSET_HOURS = -3;

export type SceneEffectsOptions = {
  // The scene in the viewer's frame; VR turns and scales it
  world: THREE.Group;
  scene: THREE.Scene;
  renderer: THREE.WebGLRenderer;
  // What draws the splats
  spark: SparkRenderer;
  // The scene's main splat mesh, in the .splat file's frame, inside `world`
  splat: SplatMesh;
  metersPerFileUnit: number;
  site: { lat: number; lng: number; heading: number; metersPerUnit: number; sun?: SiteSun };
  analysis: SiteAnalysis;
  // Metres from the site centre where the splat starts to fade (its crop), or the edge of its detail
  splatRadius: number;
  environment: LoadedEnvironment | null;
  // The plants of the land around the site (SceneEnvironment.scrubUrl)
  scrubUrl?: string;
  scrubReach?: number;
  // The sea of a site without terrain (SceneEnvironment.sea)
  sea?: SceneSea;
  // The land around the site, from its own photos (SceneEnvironment.land), and the sky over it (skyPhoto): both load
  // while the splats do. The effects own them from here on
  land: PhotoLand | null;
  photoSky: PhotoSky | null;
  // At a site without terrain: the sky's colours (SceneEnvironment.skyGradient), and where the splat fades into them
  skyGradient?: number[][];
  rim?: SceneRim;
  turbines: WindTurbines | null;
  // The page background by day
  background: THREE.Color;
  // Camera far plane, viewer units
  far: number;
  // People who walk the site
  npcs?: SceneNpc[];
};

export type SceneEffects = {
  readonly splat: SplatMesh;
  setNight: (on: boolean, hour: number) => void;
  setFog: (on: boolean) => void;
  /** Clouds in the sky, their shadows on the land and their reflection in the sea */
  setClouds: (on: boolean) => void;
  /** The sun's disc, and the haze brighter and warmer toward it */
  setAtmosphere: (on: boolean) => void;
  /** Gulls and pelicans flying round the site (by day) */
  setBirds: (on: boolean) => void;
  /** One of the gulls now in the sky, as its way through it (metric frame, seconds from now): its call is heard from
   * there. Null when none is drawn. */
  pickGull: () => ((seconds: number) => THREE.Vector3) | null;
  /** A light camanchaca, always about: wisps in drifting patches, and banks of mist low over the sea far off */
  setMist: (on: boolean) => void;
  /**
   * The high-quality mode, for computers: clouds with depth (sceneEnvironment.ts), and their shadows crossing the
   * site's own splats as they cross the land. Off while a headset shows the scene.
   */
  setQuality: (on: boolean) => void;
  /**
   * While a VR headset shows the scene: the terrain is shaded more simply (TerrainLight.lite) and the Bruma costera's
   * wisps aren't drawn. Thousands of large, faint splats over the whole view are costly for a headset's GPU, and in a
   * Quest 3 they showed as a wall of tiny dots around the site. Its banks of mist on the terrain stay.
   */
  setHeadset: (on: boolean) => void;
  /** Call every frame before rendering, with the camera */
  update: (seconds: number, deltaSeconds: number, camera: THREE.Camera) => void;
  /** Whether anything in the camera's view moves by itself: if not, the picture stays as it is until the camera moves */
  isMoving: (camera: THREE.Camera) => boolean;
  /** The same for the sea of the photos' land */
  isSeaMoving: (camera: THREE.Camera) => boolean;
  /** How far its waves get in a second in the camera's view, the fastest of them, as a share of the picture's height */
  seaSpeed: (camera: THREE.Camera) => number;
  /** Whether that sea is all that moves here, but for the birds: behind splats that don't (meshAntialias.setApart) */
  onlySeaMoves: () => boolean;
  dispose: () => void;
};

// Hides the splats far from the site (by `hide`, 0 to 1), in the .splat file's frame: at night and in fog they
// would show daytime sky. A cropped splat with terrain only keeps a dome of sky splats far out (crop_center.py); a
// full splat has its sky on a shell a few dozen metres out, above the horizon, and smears beyond.
// People standing on the site darken the splats in their shadow (`shadow`, from createSplatShadow).
// In the high-quality mode the clouds' shadows cross them too (`cloud`, from createCloudShade).
// The rim of a site without terrain is painted one colour of haze in the file; `rim` (createRim) repaints it in that of
// the sky behind it.
function siteSplatModifier(hide: any, shadow: ReturnType<typeof createSplatShadow>, cloud: CloudShade, rim: Rim | null,
  metersPerFileUnit: number, cropped: boolean) {
  return dyno.dynoBlock({ gsplat: dyno.Gsplat }, { gsplat: dyno.Gsplat }, ({ gsplat }: any) => {
    const d = new dyno.Dyno({
      inTypes: {
        gsplat: dyno.Gsplat, hide: 'float', from: 'vec3', to: 'vec3', sun: 'vec3', strength: 'float',
        cloudField: 'vec3', cloudEdge: 'vec3', cloudLight: 'vec3',
        ...(rim ? RIM_TYPES : {}),
      },
      outTypes: { gsplat: dyno.Gsplat },
      statements: ({ inputs, outputs }: any) => dyno.unindentLines(`
        ${outputs.gsplat} = ${inputs.gsplat};
        vec3 c = ${inputs.gsplat}.center * ${metersPerFileUnit.toFixed(4)};
        float far = length(c.xz);
        ${cropped
          ? 'float sky = smoothstep(300.0, 600.0, far);'
          : 'float sky = max(smoothstep(20.0, 35.0, far) * smoothstep(0.0, 0.04, -c.y / max(far, 1.0)), smoothstep(120.0, 200.0, far));'}
        ${outputs.gsplat}.rgba.a *= 1.0 - ${inputs.hide} * sky;
        ${shadow.glsl(outputs.gsplat, inputs, metersPerFileUnit.toFixed(4))}
        if (${inputs.cloudEdge}.z > 0.0) {
          float field = ${inputs.cloudField}.x + dot(${inputs.cloudField}.yz, c.xz);
          float shaded = ${inputs.cloudEdge}.z * smoothstep(${inputs.cloudEdge}.x, ${inputs.cloudEdge}.x + ${inputs.cloudEdge}.y, field);
          ${outputs.gsplat}.rgba.rgb *= mix(vec3(1.0), ${inputs.cloudLight}, shaded);
        }
        ${rim ? rimGLSL(rim, inputs, outputs) : ''}
      `),
    });
    return { gsplat: d.apply({ gsplat, hide, ...shadow.uniforms, ...cloud, ...(rim?.uniforms ?? {}) }).gsplat };
  });
}

// The clouds' shadow over the site, for its splats: the cloud layer's noise at the site's centre and how it changes
// across the site (cloudField: value, per metre of x, per metre of z, the .splat file's frame), the
// level above which it is cloud, how wide that edge is and how strong the shadow (cloudEdge; strength 0: none), and
// what the shadow leaves of the light (cloudLight)
type CloudShade = { cloudField: any; cloudEdge: any; cloudLight: any };
const createCloudShade = (): CloudShade => ({
  cloudField: dyno.dynoVec3(new THREE.Vector3()),
  cloudEdge: dyno.dynoVec3(new THREE.Vector3(1, 1, 0)),
  cloudLight: dyno.dynoVec3(new THREE.Vector3(1, 1, 1)),
});
// The rim of a site without terrain (SceneRim). The pipeline fades the splat there into one colour of haze, `share` of it
// by place. The sky behind the rim is seldom that colour: greyer below the horizon, brighter and warmer toward the sun,
// and one plain colour at night and in fog, so a pale line stood round the site. That share is taken out again here and
// the sky's own colour put in, as seen from the site's centre: at the splat's height (four of the sky's colours,
// RIM_KNOTS degrees up) and on its side of the sun (as sceneEnvironment.ts terrainHazeTint).
// (no higher than 5: a visitor mostly stands higher than the centre and sees the rim lower than from there, and the deep
// blue of the sky higher up was a blue sheet on the side of a steep valley, Aguada Panucillo)
const RIM_KNOTS = [-25, -4, 1, 5];
const RIM_EYE_HEIGHT = 3;
const RIM_TYPES = {
  rimMap: 'sampler2D', rimHaze: 'vec3', rimLowest: 'vec3', rimLow: 'vec3', rimHigh: 'vec3', rimHighest: 'vec3',
  rimSun: 'vec3', rimPlain: 'vec3', rimPlainOn: 'float',
} as const;
type Rim = { uniforms: Record<keyof typeof RIM_TYPES, any>; half: number; heading: number };
async function createRim(rim: SceneRim, gradient: number[][], heading: number): Promise<Rim> {
  const map = await new THREE.TextureLoader().loadAsync(assetUrl(rim.map));
  map.colorSpace = THREE.NoColorSpace;
  map.generateMipmaps = false;
  map.minFilter = map.magFilter = THREE.LinearFilter;
  const colour = (rgb: number[]) => dyno.dynoVec3(new THREE.Vector3(rgb[0], rgb[1], rgb[2]).divideScalar(255));
  const [rimLowest, rimLow, rimHigh, rimHighest] = RIM_KNOTS.map(elevation => colour(skyColourAt(gradient, elevation)));
  return {
    half: rim.half, heading: THREE.MathUtils.degToRad(heading),
    uniforms: {
      rimMap: dyno.dynoSampler2D(map), rimHaze: colour(rim.haze), rimLowest, rimLow, rimHigh, rimHighest,
      // The way to the sun over the ground (x, z in the .splat file's frame), and how much the haze glows toward it
      rimSun: dyno.dynoVec3(new THREE.Vector3(1, 0, 0)),
      // The background's colour at night and in fog, before the splats' own tint
      rimPlain: dyno.dynoVec3(new THREE.Vector3()), rimPlainOn: dyno.dynoFloat(0),
    },
  };
}
const rimGLSL = ({ half, heading }: Rim, inputs: any, outputs: any) => {
  const [cos, sin] = [Math.cos(heading).toFixed(6), Math.sin(heading).toFixed(6)];
  const between = (k: number) => `clamp((elevation - ${RIM_KNOTS[k].toFixed(1)}) / ${(RIM_KNOTS[k + 1] - RIM_KNOTS[k]).toFixed(1)}, 0.0, 1.0)`;
  return `
        // (east and north of the site's centre, metres)
        vec2 rimAt = vec2(c.x * (${cos}) - c.z * (${sin}), c.x * (${sin}) + c.z * (${cos})) / ${(2 * half).toFixed(1)} + 0.5;
        float share = textureLod(${inputs.rimMap}, rimAt, 0.0).r;
        if (share > 0.0) {
          float elevation = degrees(atan(-c.y - ${RIM_EYE_HEIGHT.toFixed(1)}, max(far, 0.1)));
          vec3 behind = mix(${inputs.rimLowest}, ${inputs.rimLow}, ${between(0)});
          behind = mix(behind, ${inputs.rimHigh}, ${between(1)});
          behind = mix(behind, ${inputs.rimHighest}, ${between(2)});
          float side = 0.5 + 0.5 * dot(c.xz / max(far, 0.1), ${inputs.rimSun}.xy);
          vec3 glow = mix(vec3(0.8, 0.87, 0.98), vec3(1.32, 1.18, 0.97), side * side);
          glow = mix(glow, vec3(1.0), smoothstep(0.0, 27.0, elevation));
          behind = min(behind * pow(mix(vec3(1.0), glow, ${inputs.rimSun}.z), vec3(1.0 / 2.2)), 1.0);
          behind = mix(behind, ${inputs.rimPlain}, ${inputs.rimPlainOn});
          ${outputs.gsplat}.rgba.rgb = clamp(${outputs.gsplat}.rgba.rgb + share * (behind - ${inputs.rimHaze}), 0.0, 1.0);
        }`;
};

// How far from the site's centre the noise is read to find how it changes across the site (metres)
const CLOUD_SHADE_SPAN = 40;

export async function createSceneEffects(options: SceneEffectsOptions): Promise<SceneEffects> {
  const { world, scene, renderer, metersPerFileUnit, site, analysis, environment, turbines, splat, land, photoSky } = options;

  const metric = new THREE.Group();
  metric.name = 'scene-effects';
  metric.quaternion.set(1, 0, 0, 0); // 180 degrees about x: y up becomes y down
  metric.scale.setScalar(1 / site.metersPerUnit);
  world.add(metric);

  // Compass directions in the metric frame (see Site.heading for the viewer's)
  const h = THREE.MathUtils.degToRad(site.heading);
  const compass = {
    east: new THREE.Vector3(Math.cos(h), 0, Math.sin(h)),
    north: new THREE.Vector3(Math.sin(h), 0, -Math.cos(h)),
  };

  // The site's splat mesh: night recolours it, and night and fog thin it out far away
  const hideFar = dyno.dynoFloat(0);
  // The light the site's people stand in, and their shadows on the splats
  const daylight: Daylight | null = options.npcs?.length ? createDaylight(scene, metric, renderer, analysis, compass, site.sun) : null;
  const shadow = createSplatShadow(daylight?.sun ?? new THREE.Vector3(0, 1, 0));
  // The terrain's sun and swell, in its frame (the metric frame turned over: y and z flip)
  if (environment) {
    const toSun = daylight?.sun ?? sunDirection(compass, site.sun);
    environment.light.sun.value.set(toSun.x, -toSun.y, -toSun.z).normalize();
    const b = THREE.MathUtils.degToRad(SWELL_BEARING);
    const swell = compass.north.clone().multiplyScalar(Math.cos(b)).addScaledVector(compass.east, Math.sin(b));
    environment.light.swell.value.set(swell.x, -swell.z).normalize();
    environment.light.siteShadow.value = site.sun?.shadows ?? 1;
  }
  const shadowAt = new THREE.Vector3(0, -1000, 0);
  const cloudShade = createCloudShade();
  // (without it the rim keeps the file's one colour)
  const rim = options.rim && options.skyGradient
    ? await createRim(options.rim, options.skyGradient, site.heading).catch((e: unknown) => {
      console.error("Error loading the scene's rim:", e);
      return null;
    })
    : null;
  if (rim && environment) {
    const { x, z } = environment.light.sun.value;
    rim.uniforms.rimSun.value.set(x, z, 0).normalize();
  }
  splat.objectModifier = siteSplatModifier(hideFar, shadow, cloudShade, rim, metersPerFileUnit, !!environment);
  splat.updateGenerator();

  // The sea of a site without terrain; without it the scene still works, its shore against the sky
  const sea: PhotoSea | null = environment && options.sea
    ? await createPhotoSea(options.sea, environment.light, compass, terrainAnisotropy(renderer)).catch((e: unknown) => {
      console.error('Error loading the sea:', e);
      return null;
    })
    : null;
  if (sea) metric.add(sea.mesh);

  if (land) world.add(land.group);
  if (photoSky) world.add(photoSky.mesh);

  // Stars past the terrain and inside the far plane
  const sky: NightSky = await createNightSky(site, compass, options.far * 0.9 * site.metersPerUnit);
  metric.add(sky.group);
  const fog: Camanchaca = createCamanchaca(analysis.groundAt(0, 0), compass);
  metric.add(fog.mesh);
  // The Bruma costera setting: a far lighter camanchaca, in patches, always about (and banks of mist on the terrain)
  const mist: Camanchaca = createCamanchaca(analysis.groundAt(0, 0), compass, FOG_WISPS);
  metric.add(mist.mesh);
  let mistOn = false;
  let headset = false;
  let quality = false;
  let cloudsOn = false;
  const birds = createSeabirds(analysis.groundAt(0, 0));
  metric.add(birds.mesh);
  let birdsOn = false;

  // People walking the site, on the splat's ground; they appear when their model has loaded
  const npcs: Npc[] = [];
  let disposed = false;

  // The plants of the land around, on the terrain; they appear when their atlas has loaded
  let scrub: Scrub | null = null;
  if (environment && options.scrubUrl) {
    loadScrub(options.scrubUrl, environment, metric, analysis, daylight?.sun ?? sunDirection(compass, site.sun),
      site.sun?.shadows ?? 1, site.metersPerUnit, terrainAnisotropy(renderer), options.scrubReach)
      .then(loaded => {
        if (disposed) {
          loaded.dispose();
          return;
        }
        scrub = loaded;
        metric.add(loaded.mesh);
        apply();
      })
      .catch(error => console.warn('Scrub failed to load', error));
  }

  for (const spec of options.npcs ?? []) {
    createNpc(spec, metric, analysis, options.splatRadius, daylight!)
      .then(npc => {
        if (disposed) npc.dispose();
        else npcs.push(npc);
      })
      .catch((e: unknown) => console.error(`Error loading ${spec.name}:`, e));
  }

  // The terrain fades into the camanchaca with three.js fog. It's always set, far away when off, so turning it on
  // and off doesn't recompile the terrain's shaders.
  const unitsPerMetre = 1 / site.metersPerUnit;
  const sceneFog = new THREE.Fog(FOG.color.clone(), 1e8, 1e9);
  scene.fog = sceneFog;
  // Land and splats meet all over: they fade into the fog alike
  const updateSplatFog = land ? joinSplats(options.spark, sceneFog) : null;

  let night = false;
  let fogOn = false;

  // Night and fog both change the background, the terrain, the sky and the far splats
  const apply = () => {
    const tint = night ? NIGHT.tint : new THREE.Color(1, 1, 1);
    splat.recolor.copy(tint);
    fog.mesh.recolor.copy(night ? NIGHT.fogTint : new THREE.Color(1, 1, 1));
    fog.mesh.updateVersion();
    mist.mesh.recolor.copy(fog.mesh.recolor);
    // (the land's photos have the day's own haze)
    mist.mesh.visible = mistOn && !fogOn && !headset && !land;
    if (environment) environment.light.mist.value = mistOn && !fogOn ? 1 : 0;
    if (environment) environment.light.quality.value = quality && !headset ? 1 : 0;
    // The splats' colours are multiplied as they're stored, the meshes' as light: the same tint, decoded, for those
    const landTint = tint.clone().convertSRGBToLinear();
    for (const mesh of environment?.terrain ?? []) (mesh.material as THREE.MeshBasicMaterial).color.copy(landTint);
    scrub?.setTint(landTint);
    land?.setNight(night, landTint);
    if (environment?.sky) environment.sky.visible = !night && !fogOn && !photoSky;
    if (photoSky) photoSky.mesh.visible = !night && !fogOn;
    if (environment) environment.light.day.value = night || fogOn ? 0 : 1;
    birds.mesh.visible = birdsOn && !night;
    sky.group.visible = night;
    daylight?.setNight(night);
    shadow.uniforms.strength.value = night || fogOn || !npcs.length ? 0 : 1;

    const fogColor = night ? FOG.nightColor : FOG.color;
    turbines?.setConditions(night, fogOn ? fogColor : night ? NIGHT.background : null);
    sceneFog.color.copy(fogColor);
    sceneFog.near = fogOn ? FOG.near * unitsPerMetre : 1e8;
    sceneFog.far = fogOn ? FOG.far * unitsPerMetre : 1e9;
    fog.mesh.visible = fogOn;
    updateSplatFog?.();
    renderer.setClearColor(fogOn ? fogColor : night ? NIGHT.background : options.background, 1);

    // A site without terrain: its sea and its rim go to the background instead of the day's sky
    const plain = fogOn ? fogColor : night ? NIGHT.background : null;
    sea?.setConditions(night, plain, fogOn ? [FOG.near, FOG.far] : null);
    if (rim) {
      rim.uniforms.rimPlainOn.value = plain ? 1 : 0;
      if (plain) {
        // (the colour as stored, before the night's tint multiplies it)
        const paint = plain.getRGB({ r: 0, g: 0, b: 0 }, THREE.SRGBColorSpace);
        rim.uniforms.rimPlain.value.set(paint.r / tint.r, paint.g / tint.g, paint.b / tint.b);
      }
    }

    hideFar.value = night || fogOn ? 1 : 0;
    splat.updateVersion();
  };

  const metricCamera = new THREE.Vector3();
  // Whether the splats are drawn with the clouds' shadow now
  let cloudShaded = false;

  // Only the plain day over the photos' land is known to stand still, but for its sea and the birds. The drawn terrain has
  // its sea and clouds, the night its stars, the fog its drift
  const standsStill = () => !!land
    && !(environment?.terrain.length || sea || night || fogOn || mist.mesh.visible || turbines || npcs.length || scrub);

  return {
    splat,
    setNight(on, hour) {
      night = on;
      if (on) {
        // Tonight (or this morning, for hours past midnight) at the site
        const today = new Date();
        const utc = Date.UTC(today.getFullYear(), today.getMonth(), today.getDate()) + (hour - UTC_OFFSET_HOURS) * 3600e3;
        sky.setTime(new Date(utc));
      }
      apply();
    },
    setFog(on) {
      fogOn = on;
      apply();
    },
    setClouds(on) {
      cloudsOn = on;
      if (environment) environment.light.clouds.value = on ? CLOUD_COVER : 0;
    },
    setQuality(on) {
      quality = on;
      apply();
    },
    setAtmosphere(on) {
      if (environment) environment.light.glow.value = on ? 1 : 0;
      if (rim) {
        rim.uniforms.rimSun.value.z = on ? 1 : 0;
        splat.updateVersion();
      }
    },
    setBirds(on) {
      birdsOn = on;
      apply();
    },
    pickGull: () => (birds.mesh.visible ? birds.pickGull() : null),
    setMist(on) {
      mistOn = on;
      apply();
    },
    setHeadset(on) {
      headset = on;
      if (environment) environment.light.lite.value = on ? 1 : 0;
      apply();
    },
    update(seconds, deltaSeconds, camera) {
      sky.update(seconds);
      land?.sea?.setTime(seconds);
      if (birds.mesh.visible) birds.update(seconds);
      camera.getWorldPosition(metricCamera);
      fog.update(seconds, metric.worldToLocal(metricCamera));
      mist.update(seconds, metricCamera);
      for (const npc of npcs) npc.update(deltaSeconds, metricCamera);
      // Her shadow follows her: the splats are redrawn when she has moved a centimetre
      if (npcs.length && !night && !fogOn && npcs[0].feet.distanceToSquared(shadowAt) > 1e-4) {
        shadowAt.copy(npcs[0].feet);
        shadow.uniforms.from.value.copy(npcs[0].feet).setY(npcs[0].feet.y + 0.1);
        shadow.uniforms.to.value.copy(npcs[0].head).setY(npcs[0].head.y - 0.14);
        shadow.uniforms.strength.value = 1;
        splat.updateVersion();
      }
      turbines?.update(seconds);
      scrub?.update(seconds, metricCamera);

      // The high-quality mode's clouds, and their shadow over the site's own splats: the same shadow the terrain
      // shader draws on the land, from the cloud layer's noise at the site and its slope across it
      // (not with the land from the photos: their own sky and light are on it)
      const volumeClouds = !!environment && !land && quality && !headset && cloudsOn && !night && !fogOn;
      if (environment && volumeClouds) {
        environment.updateClouds(renderer, camera);
        const { light } = environment;
        const at = cloudShadowField(light, 0, 0);
        const { edge, width } = cloudShadowEdge(light);
        const field = cloudShade.cloudField.value as THREE.Vector3;
        // (the splats' colours are multiplied as they're stored, the land's as light: the same factor, encoded)
        const left = cloudShadowLight(-light.sun.value.y, cloudShade.cloudLight.value);
        left.set(left.x ** (1 / 2.2), left.y ** (1 / 2.2), left.z ** (1 / 2.2));
        // (the splats are redrawn as the noise changes: at once while a shadow's edge is near enough to show on the
        // site, and now and then otherwise)
        const near = at > edge - 0.08 && at < edge + width + 0.08;
        if (!cloudShaded || edge !== cloudShade.cloudEdge.value.x || Math.abs(at - field.x) > (near ? 4e-4 : 0.03)) {
          field.set(at,
            (cloudShadowField(light, CLOUD_SHADE_SPAN, 0) - at) / CLOUD_SHADE_SPAN,
            (cloudShadowField(light, 0, CLOUD_SHADE_SPAN) - at) / CLOUD_SHADE_SPAN);
          cloudShade.cloudEdge.value.set(edge, width, light.siteShadow.value);
          cloudShaded = true;
          splat.updateVersion();
        }
      } else if (cloudShaded) {
        cloudShade.cloudEdge.value.z = 0;
        cloudShaded = false;
        splat.updateVersion();
      }
    },
    isMoving: camera => !standsStill() || (birds.mesh.visible && birds.inView(camera)),
    isSeaMoving: camera => land?.sea?.inView(camera) ?? false,
    seaSpeed: camera => land?.sea?.speed(camera) ?? 0,
    onlySeaMoves: () => !!land?.sea && standsStill(),
    dispose() {
      disposed = true;
      for (const npc of npcs) npc.dispose();
      daylight?.dispose();
      scrub?.dispose();
      sea?.dispose();
      land?.dispose();
      photoSky?.dispose();
      rim?.uniforms.rimMap.value.dispose();
      sky.dispose();
      fog.dispose();
      mist.dispose();
      birds.dispose();
      metric.removeFromParent();
      scene.fog = null;
      splat.removeFromParent();
      splat.dispose();
    },
  };
}

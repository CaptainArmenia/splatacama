// The sea of a site shown without terrain (SceneEnvironment.sea), drawn on its own flat surface and cut at the
// shoreline the splat pipeline found in the site's drone photos (~/datasets/pircas-work/tools/shoreline.py). The
// pipeline's maps, in the R2 bucket under the site's `maps` name, north up, in metres east and north of its centre:
//   _shore.png       R: distance from the shoreline (128 + 4 per metre; sea above 128), G: how often the photos saw
//                    white water there, B: how sure the map is there (the photos saw it), A: the model's footprint;
//                    `half` metres each way
//   _coast.png       the same distance from the elevation model's coast (128 + 1 per 4 m), `far` metres each way, for
//                    where the photos didn't see
//   _sea_colour.png  the water's own colour as the photos saw it looking down
//   _sea_photo.png   the photos' own water laid on the sea's plane, `photoHalf` metres each way; alpha: how well they
//                    saw it. Drawn where they did: real surf, frozen as photographed.
//   _fade.png        metres (1 per level) from the land the model doesn't show, `fade.half` each way: the sea fades
//                    into the sky toward it, as the model does (tools/splat_bubble.py)
// The water is still, on purpose (no fronts running in, no drawn foam): wave slopes at four scales, the sky and its
// clouds reflected, the sun's glitter, over the photos' own water colour. Splats are drawn after it and tested against
// its depth, so rocks rise out of it and what the model has under the sea is hidden.
import * as THREE from 'three';
import type { SceneSea } from '@/types/cesium';
import { assetUrl } from '@/utils/assetUrl';
import { SEA_SHADER_PARTS, type TerrainLight } from '@/utils/sceneEnvironment';

// How far the surface reaches (metres), and how far it runs in under the detected shoreline (metres): the splat's rocks
// and sand stand over it there and make the water's edge themselves, and where the model has a gap by the shore the
// photos' own picture of that ground shows (the pipeline lays it out that far inland), not the page's background
const SEA_REACH = 30000;
const UNDER_SHORE = 30.0;

const VERTEX = `
  varying vec3 vMetric;
  varying vec2 vEnu;
  attribute vec2 enu;
  void main() {
    vMetric = position;
    vEnu = enu;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }`;

const FRAGMENT = `
  precision highp float;
  varying vec3 vMetric;
  varying vec2 vEnu;
  uniform vec3 seaEye;
  uniform vec2 seaExtent;
  uniform sampler2D shoreMap;
  uniform sampler2D coastMap;
  uniform sampler2D colourMap;
  uniform sampler2D photoMap;
  uniform float seaPhotoHalf;
  uniform vec2 seaFade;
  uniform sampler2D fadeMap;
  uniform vec4 seaPlain;
  uniform vec2 seaFog;
  uniform float seaLight;
  uniform vec3 seaDeep;
  uniform vec3 seaMirror;
  uniform float terrainDay;
  uniform sampler2D terrainSky;
  uniform vec3 terrainAir;
  uniform vec3 terrainWater;
  uniform sampler2D seaNormals;
  uniform sampler2D seaFoam;
  ${SEA_SHADER_PARTS.skyLight}
  float detailNoise(vec2 p) { return cloudNoise(p); }
  const float seaStill = 0.0;
  float terrainFresnel(float c) { return 0.02 + 0.98 * pow(1.0 - clamp(c, 0.0, 1.0), 5.0); }
  void main() {
    // Metres from the shoreline (sea positive): the photos' map where it is sure, the elevation model's coast beyond
    float coast = (texture2D(coastMap, vEnu / (2.0 * seaExtent.y) + 0.5).r * 255.0 - 128.0) * 4.0;
    float broadCoast = coast;   // the coast's general line, for the swell's fronts
    float sure = 0.0, foamSeen = 0.0, footprint = 0.0;
    vec2 nearUv = vEnu / (2.0 * seaExtent.x) + 0.5;
    if (all(lessThan(abs(vEnu), vec2(seaExtent.x - 2.0)))) {
      vec4 shore = texture2D(shoreMap, nearUv);
      vec2 fromEdge = (seaExtent.x - abs(vEnu)) / 20.0;
      sure = smoothstep(0.1, 0.4, shore.b) * clamp(min(fromEdge.x, fromEdge.y), 0.0, 1.0);
      coast = mix(coast, (shore.r * 255.0 - 128.0) / 4.0, sure);
      foamSeen = shore.g / 1.5 * sure;
      footprint = shore.a;
    }
    // Sea everywhere it is; under the land only inside the model's footprint (the map's alpha), as far in as the
    // photos' picture of the ground is laid, for the gaps in the model there. Land outside the footprint is not shown:
    // plain sea there, which fades into the sky below.
    bool beyondModel = footprint < 0.5;
    if (!beyondModel && coast < -${UNDER_SHORE.toFixed(1)}) discard;

    // From here on in the terrain's frame (y down), as its sea: metres across, the eye, the size of a pixel
    vec2 pm = vec2(vMetric.x, -vMetric.z);
    vec3 toEyeMetric = seaEye - vMetric;
    float fromEye = length(toEyeMetric);
    vec3 toEye = normalize(vec3(toEyeMetric.x, -toEyeMetric.y, -toEyeMetric.z));
    float foot = max(length(fwidth(pm)), 1e-3);
    float sunUp = max(-terrainSun.y, 0.1);
    float shadowed = 0.0;
    if (terrainClouds > 0.0) shadowed = 0.8 * cloudCover(pm + terrainSun.xz / sunUp * ${SEA_SHADER_PARTS.cloudHeight.toFixed(1)}, true);

    float gust = 0.6 + 0.8 * detailNoise(pm / 180.0 + terrainSwell * seaStill * 0.01);
    // The waves calm down in the lee of the rocks, in the last metres before the shore
    float open = 0.45 + 0.55 * smoothstep(0.0, 12.0, coast);
    vec2 slope = vec2(0.0);
    float rough = 0.006;
    for (int i = 0; i < 4; i++) {
      float fi = float(i);
      float size = 52.0 * pow(0.36, fi);
      float turn = (fi - 1.5) * 0.22;
      vec2 dir = mat2(cos(turn), sin(turn), -sin(turn), cos(turn)) * terrainSwell;
      vec2 across = vec2(-dir.y, dir.x);
      vec2 uv = vec2(dot(pm, dir), dot(pm, across)) / size + vec2(fi * 0.37, fi * 0.61)
        - vec2(seaStill * sqrt(9.81 * size / 37.7) / size, 0.0);
      vec3 t = texture2D(seaNormals, uv).rgb;
      vec2 st = t.rg * 2.0 - 1.0;
      float spread = ${SEA_SHADER_PARTS.seaSlope.toFixed(3)} * 3.0 * gust * (i < 2 ? open : 1.0);
      slope += (dir * st.x + across * st.y) * spread;
      rough += max(2.0 * t.b - dot(st, st), 0.0) * 0.5 * spread * spread;
    }
    vec3 waveNormal = normalize(vec3(-slope.x, -1.0, -slope.y));
    float facing = max(dot(waveNormal, toEye), 1e-3);
    // How much it mirrors: from close by each wave's own slope (so the waves show, as light and dark faces); where a
    // pixel spans many waves, their average
    float mirrorAverage = terrainFresnel(max(cos(max(acos(facing) - atan(sqrt(rough)), 0.0)), 0.28));
    float fresnel = mix(mirrorAverage, terrainFresnel(max(facing, 0.06)), 1.0 - smoothstep(0.15, 1.5, foot));
    vec3 mirrored = reflect(-toEye, waveNormal);
    float skyUp = asin(clamp(-mirrored.y, 0.004, 1.0)) + atan(sqrt(rough));
    // What the water mirrors: the sky as it was over the photos, worked back from the sea's colour in them toward
    // the horizon (seaMirror), brighter or darker with the panorama's own sky around its mean, and the clouds
    vec3 panorama = textureLod(terrainSky, vec2(0.25, 0.5 + skyUp / 3.14159), 0.0).rgb;
    vec3 overhead = textureLod(terrainSky, vec2(0.25, 0.75), 6.0).rgb;
    float brighter = clamp(dot(panorama, vec3(0.33)) / max(dot(overhead, vec3(0.33)), 0.05), 0.75, 1.35);
    // (slopes that mirror the sky just over the horizon mirror its haze: the far sea and the waves' far faces are paler)
    vec3 skyColour = mix(mix(seaMirror * brighter, terrainAir, 0.55), seaMirror * brighter, smoothstep(0.0, 0.25, skyUp)) * terrainHazeTint(mirrored);
    if (terrainClouds > 0.0) {
      float mirroredUp = max(-mirrored.y, 0.02);
      float far = ${SEA_SHADER_PARTS.cloudHeight.toFixed(1)} / mirroredUp;
      float reflected = cloudCover(pm + mirrored.xz * far, true) * smoothstep(0.0, 0.08, mirroredUp) * exp(-far / ${SEA_SHADER_PARTS.cloudFade.toFixed(1)});
      skyColour = mix(skyColour, vec3(0.8, 0.82, 0.86), 0.6 * reflected);
    }
    vec3 halfway = normalize(terrainSun + toEye);
    float nh = max(dot(waveNormal, halfway), 1e-3);
    float m2 = 2.0 * rough;
    float facets = exp(-(1.0 - nh * nh) / (nh * nh * m2)) / (3.14159 * m2 * nh * nh * nh * nh);
    float glitter = terrainDay * step(0.0, -terrainSun.y) * facets * terrainFresnel(dot(toEye, halfway))
      / (4.0 * max(-toEye.y, 0.1)) * 3.14159 / sunUp;

    // The water's own colour: what the photos saw looking down where they did (the pale green over sand and in the
    // churned coves, dark over weed and deep rock), the open sea's beyond
    // (the map all the way to its border, easing into the open sea's colour over its last 60 m)
    vec2 inMap = (seaExtent.x - abs(vEnu)) / 60.0;
    // (... and only near the shore, where the photos looked down into it: further out their colour was a dark square
    // on the sea, seen from above)
    float fromPhotos = clamp(min(inMap.x, inMap.y), 0.0, 1.0) * (1.0 - smoothstep(40.0, 150.0, coast));
    // (never much darker than the open sea: weed and shadow in the photos were dark blots on the water from above)
    vec3 seenColour = texture2D(colourMap, clamp(nearUv, 0.002, 0.998)).rgb;
    seenColour *= max(1.0, 0.8 * dot(seaDeep, vec3(0.33)) / max(dot(seenColour, vec3(0.33)), 1e-3));
    vec3 body = mix(seaDeep, seenColour, fromPhotos);
    // The open sea is not one colour: broad patches a little lighter and darker (depth, plankton, wind), still
    body *= (0.88 + 0.24 * detailNoise(pm / 160.0 + 3.0)) * (0.95 + 0.1 * detailNoise(pm / 41.0 + 11.0));
    // (where the photos have land outside the model, plain open sea)
    float plainSea = beyondModel ? smoothstep(1.0, -1.0, coast) : 0.0;
    body = mix(body, seaDeep, plainSea);
    vec3 water = body * (1.0 - 0.3 * shadowed) * (1.0 - fresnel) + skyColour * fresnel
      + min(0.12 * glitter, 0.3) * (1.0 - shadowed);   // (stronger, it was white dots all over the sea from above)

    // (No drawn foam and nothing that moves: the fronts running in, the drifting lace and the whitecaps were
    // removed for good at the user's word, 23 Nov 2026: "Remove the animated wave effects for good, it sucks". The
    // white water is the photos' own, where they have it.)
    vec4 photo = vec4(0.0);
    if (all(lessThan(abs(vEnu), vec2(seaPhotoHalf)))) photo = texture2D(photoMap, vEnu / (2.0 * seaPhotoHalf) + 0.5);
    photo.a *= 1.0 - plainSea;
    // Near the site, the water as the photos have it: their own surf and shallows, lit as on their day, under a
    // little of the moving sea's reflection and glitter (more from low down, where water mirrors more)
    if (photo.a > 0.0) {
      vec3 real = photo.rgb * (1.0 - 0.3 * shadowed);
      // (from close by a pixel of the photos' water spans many on the screen: the foam's lace gives its bright
      // parts a grain, so they don't blur into fog)
      float close = 1.0 - smoothstep(0.02, 0.12, foot);
      float bright = smoothstep(0.25, 0.7, dot(photo.rgb, vec3(0.33)));
      float grain = texture2D(seaFoam, pm / 2.1 + vec2(seaStill * 0.01, 0.0)).r * texture2D(seaFoam, mat2(0.8, 0.6, -0.6, 0.8) * pm / 0.83).r;
      real *= 1.0 + close * bright * (1.7 * grain - 0.4);
      real = mix(real, skyColour, 0.7 * max(fresnel - 0.04, 0.0)) + min(0.08 * glitter, 0.2) * (1.0 - shadowed);
      water = mix(water, real, photo.a);
    }
    float through = 1.0 - exp(-fromEye / ${SEA_SHADER_PARTS.hazeMetres.toFixed(1)});
    water = mix(water, terrainAir * terrainHazeTint(-toEye), through);
    // At night and in fog the sky is one plain colour (seaPlain, on when its alpha is 1): the far sea goes to it
    water *= seaLight;
    if (seaPlain.a > 0.5) water = mix(water, seaPlain.rgb, max(through, smoothstep(seaFog.x, seaFog.y, fromEye)));
    // With no terrain drawn, the sea would end in a hard line along every coast the model doesn't show. It fades into
    // the sky behind it as it nears that hidden land (past the map, every coast is hidden land). The open sea and the
    // water at the model's own shore stay whole.
    float fromHidden = coast;
    vec2 inFade = (seaFade.x - abs(vEnu)) / 60.0;
    float mapped = clamp(min(inFade.x, inFade.y), 0.0, 1.0);
    if (mapped > 0.0) fromHidden = mix(fromHidden, texture2D(fadeMap, vEnu / (2.0 * seaFade.x) + 0.5).r * 255.0, mapped);
    float gone = 1.0 - smoothstep(0.0, seaFade.y, fromHidden);
    if (gone > 0.995) discard;
    vec3 behind = seaPlain.a > 0.5 ? seaPlain.rgb
      : textureLod(terrainSky, vec2(0.25, 0.5 + asin(clamp(toEye.y, -1.0, 1.0)) / 3.14159), 0.0).rgb * terrainHazeTint(-toEye);
    gl_FragColor = vec4(mix(water, behind, gone), 1.0);
    #include <colorspace_fragment>
  }`;

export type PhotoSea = {
  mesh: THREE.Mesh;
  /**
   * The light on the water: by day `plain` is null; at night and in fog it is the one colour the sky then has, `night`
   * darkens the water, and `fog` is where it starts to fade into that colour and where it's gone (metres).
   */
  setConditions: (night: boolean, plain: THREE.Color | null, fog: [number, number] | null) => void;
  dispose: () => void;
};

// How much of its daylight the sea keeps at night: moonless
const NIGHT_LIGHT = 0.05;

/** The sea of a site, for the effects' metric frame (metres, y up); `compass` is that frame's east and north. */
export async function createPhotoSea(
  sea: SceneSea, light: TerrainLight, compass: { east: THREE.Vector3; north: THREE.Vector3 }, anisotropy: number,
): Promise<PhotoSea> {
  const loader = new THREE.TextureLoader();
  const [shoreMap, coastMap, colourMap, photoMap, fadeMap] = await Promise.all(
    ['_shore.png', '_coast.png', '_sea_colour.png', '_sea_photo.png', '_fade.png'].map(end => loader.loadAsync(assetUrl(sea.maps + end))));
  for (const map of [shoreMap, coastMap, fadeMap]) {
    map.colorSpace = THREE.NoColorSpace;
    map.generateMipmaps = false;
    map.minFilter = map.magFilter = THREE.LinearFilter;
  }
  for (const map of [colourMap, photoMap]) {
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = anisotropy;
  }

  // A disc of rings, finer toward the site
  const positions: number[] = [];
  const enu: number[] = [];
  const index: number[] = [];
  const spokes = 64;
  const radii = [0];
  for (let r = 12; r < SEA_REACH; r *= 1.35) radii.push(r);
  radii.push(SEA_REACH);
  const point = new THREE.Vector3();
  for (const r of radii) {
    for (let k = 0; k < spokes; k++) {
      const angle = (2 * Math.PI * k) / spokes;
      const e = r * Math.cos(angle), n = r * Math.sin(angle);
      point.copy(compass.east).multiplyScalar(e).addScaledVector(compass.north, n);
      // (curving down with the earth, as the terrain does: flat, it stood tens of metres over the far coasts)
      positions.push(point.x, sea.level - (r * r) / (2 * 6.4e6), point.z);
      enu.push(e, n);
    }
  }
  for (let ring = 0; ring + 1 < radii.length; ring++) {
    for (let k = 0; k < spokes; k++) {
      const a = ring * spokes + k, b = ring * spokes + ((k + 1) % spokes);
      index.push(a, b, a + spokes, b, b + spokes, a + spokes);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('enu', new THREE.Float32BufferAttribute(enu, 2));
  geometry.setIndex(index);

  // The open sea's colour looking down, and the sky it mirrors: from the photos' sea seen from low down, which is
  // the water's own colour with about a fifth of the sky's over it (the shader's rough-sea reflection at most)
  const deep = sea.deep ? new THREE.Color().setRGB(sea.deep[0] / 255, sea.deep[1] / 255, sea.deep[2] / 255, THREE.SRGBColorSpace)
    : light.water.value.clone();
  const mirror = new THREE.Color(0.25, 0.42, 0.7);
  if (sea.grazing) {
    const low = new THREE.Color().setRGB(sea.grazing[0] / 255, sea.grazing[1] / 255, sea.grazing[2] / 255, THREE.SRGBColorSpace);
    mirror.setRGB(
      THREE.MathUtils.clamp((low.r - 0.79 * deep.r) / 0.21, 0.02, 1.2),
      THREE.MathUtils.clamp((low.g - 0.79 * deep.g) / 0.21, 0.02, 1.2),
      THREE.MathUtils.clamp((low.b - 0.79 * deep.b) / 0.21, 0.02, 1.2));
  }
  // The water's own colour for the open sea. The photos' open sea, seen from low down, is mostly mirrored sky: at half
  // the scenes it came out a pale grey-blue (Pozo Agua Dulce 147, 172, 194), and the sea looked milky from above.
  // The paler it is, the more it is darkened and drawn toward this coast's deep blue (as Pirca del Rubio Mugre's
  // photos have it, looking down from the cliff); the mirrored sky above stays as the photos give it.
  let body = deep;
  if (sea.deep) {
    const [r, g, b] = sea.deep;
    const lum = 0.3 * r + 0.59 * g + 0.11 * b;
    const pale = THREE.MathUtils.smoothstep(lum, 95, 150);
    const dim = Math.min(1, 95 / Math.max(lum, 1));
    const toward = [45, 92, 140];
    const mixed = [r, g, b].map((v, k) => (v * dim) * (1 - 0.55 * pale) + toward[k] * 0.55 * pale);
    body = new THREE.Color().setRGB(mixed[0] / 255, mixed[1] / 255, mixed[2] / 255, THREE.SRGBColorSpace);
  }
  const eye = { value: new THREE.Vector3() };
  const material = new THREE.ShaderMaterial({
    vertexShader: VERTEX,
    fragmentShader: FRAGMENT,
    side: THREE.DoubleSide,
    uniforms: {
      seaEye: eye, seaExtent: { value: new THREE.Vector2(sea.half, sea.far) },
      shoreMap: { value: shoreMap }, coastMap: { value: coastMap }, colourMap: { value: colourMap },
      seaDeep: { value: body }, seaMirror: { value: mirror },
      photoMap: { value: photoMap }, seaPhotoHalf: { value: sea.photoHalf },
      seaFade: { value: new THREE.Vector2(sea.fade.half, sea.fade.width) }, fadeMap: { value: fadeMap },
      seaPlain: { value: new THREE.Vector4(0, 0, 0, 0) }, seaFog: { value: new THREE.Vector2(1e8, 1e9) }, seaLight: { value: 1 },
      terrainSun: light.sun, terrainSwell: light.swell, terrainTime: light.time, terrainClouds: light.clouds,
      terrainGlow: light.glow, terrainLite: light.lite, terrainQuality: light.quality,
      terrainSiteShadow: light.siteShadow, terrainNoiseMap: light.noise, terrainDay: light.day,
      terrainSky: light.sky, terrainAir: light.air, terrainWater: light.water,
      seaNormals: light.seaNormals, seaFoam: light.seaFoam,
    },
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'sea';
  mesh.frustumCulled = false;
  mesh.onBeforeRender = (_renderer, _scene, camera) => {
    // (matrixWorld as it is: see the sky in sceneEnvironment.ts)
    eye.value.copy(mesh.worldToLocal(eye.value.setFromMatrixPosition(camera.matrixWorld)));
    light.time.value = performance.now() / 1000;
  };
  return {
    mesh,
    setConditions(night, plain, fog) {
      const { seaPlain, seaFog, seaLight } = material.uniforms;
      seaPlain.value.set(plain?.r ?? 0, plain?.g ?? 0, plain?.b ?? 0, plain ? 1 : 0);
      seaFog.value.set(fog?.[0] ?? 1e8, fog?.[1] ?? 1e9);
      seaLight.value = night ? NIGHT_LIGHT : 1;
    },
    dispose: () => {
      geometry.dispose();
      material.dispose();
      for (const map of [shoreMap, coastMap, colourMap, photoMap, fadeMap]) map.dispose();
    },
  };
}

import * as THREE from 'three';
import type { SceneLand } from '@/types/site';
import { assetUrl } from '@/utils/assetUrl';
import { loadPicture } from '@/utils/picture';
import { loadFarCoast } from '@/effects/farCoast';
import { loadMovingSea } from '@/effects/movingSea';
import { loadRockyShore } from '@/effects/rockyShore';
import { loadSteepBeach } from '@/effects/steepBeach';

/**
 * The land around a site, out to the horizon, as the site's own photos measured and saw it (the pipeline's surround_*.py):
 * one surface, as one grid of vertices, with one picture on it. The splat lies on the same surface and thins out over it,
 * so there is no edge between the two to hide. It's drawn unlit, once, without blending: next to the splats its cost
 * doesn't show.
 *
 * The grid follows the ground outwards along compass bearings, with rows close together where the ground can look large
 * from where the camera can go (rock faces), so nothing is smeared up the side of a rock.
 */

// The surface is cut into this many sectors, and each into bands from the middle outwards: what is out of view isn't drawn
const SECTORS = 32;
const BANDS = 8;

// The splats sit in and on the surface: half of each would sink into it. So the surface's depth (not its place on the
// screen) is that of ground this much lower, in metres, as far out as there are splats. A bush or a rock is a rounded
// hump in it, a little wider than itself: there its depth is that of the ground under it, or it would cover its splats
const SUNK = 0.6;
const SPLATS_END = [105, 140];

// On the first picture, what stands on the ground is drawn out behind itself along the line of sight of the photo that saw
// it, as a shadow would be. From near that line it looks right; from elsewhere it turns to brush strokes. So by how far the
// eye is off it (sideways or upwards, in heights of the thing), the land goes over to its picture from above
const OFF_LINE = [0.3, 0.9];
// ... and not where the view is shallow (sines of 3 and 6 degrees): far off, what stands up still looks right
const STEEP_ENOUGH = [0.05, 0.1];
// ... but beyond where the picture from above is a satellite's, real ground, it takes over from a third of a degree to one:
// out there the photos' streaks are a hundred metres long, and stand in the distance like a cliff for an eye 10 m up or more
const STEEP_ENOUGH_FAR = [0.006, 0.018];

// The ground's grain, close by: as strong as the ground's brightness varies there anyway (in stops, for a share of 1;
// the grain's own spread is 0.31). Not on what stands higher than this (metres): it's laid flat
const GRAIN = 3.2 / 0.31;
const GRAIN_FLAT = [0.12, 0.45];

// Down a face this steep (its slope: rise by run) the pictures run out into streaks, unless the eye is within this angle
// (its cosine) of the photo that saw it and the picture has a row this often (metres). Close to the site it has their
// colour there, evened out sideways (over this share of the round), and the grain of rock over it, as strong as rock's
// brightness varies (in stops). Farther out than this (metres) nobody sees it well
const STEEP = [0.9, 1.7];
const STEEP_RISE = [0.12, 0.3];
const STEEP_LINE = [0.95, 0.99];
const STEEP_ROWS = [0.04, 0.09];
const STEEP_WIDE = 0.006;
const STEEP_GRAIN = 0.75 / 0.29;
const STEEP_UNTIL = [32, 45];

// By day the sea is as bright as the sky it mirrors, and far hills as the haze before them (all of it, from the second of
// these distances on, in metres). At night the sky is black, and this much of the light the near land gets is left there
const NIGHT_SKYLIT = 0.1;
const HAZE = [800, 5000];
// The roughness that says a vertex is water
const WATER = 255;

export type PhotoLand = {
  group: THREE.Group;
  /** What is left of the light (all of it by day); fog comes from the scene's */
  setNight: (night: boolean, tint: THREE.Color) => void;
  /**
   * The sea, if it moves: its clock, in seconds; whether any of it is in the view; and how far its waves get there in a
   * second, the fastest of them, as a share of the picture's height
   */
  sea: {
    setTime: (seconds: number) => void;
    inView: (camera: THREE.Camera) => boolean;
    speed: (camera: THREE.Camera) => number;
  } | null;
  dispose: () => void;
};

// What a piece of it is drawn as: 'land' is all of it, but where the sea moves (loadSea). There 'sea' is open water, and 'shore' where
// the two meet
type Kind = 'land' | 'shore' | 'sea';

// Which kind of sea a site has shows in what else it needs: a steep beach and a shore of boulders each have a picture. (Open
// water far below is that of boulders without any)
const loadSea = (land: SceneLand, file: string, anisotropy: number) => land.beach ? loadSteepBeach(file, land.beach, anisotropy)
  : land.rocks || land.openSea ? loadRockyShore(file, land.rocks, anisotropy) : loadMovingSea(file, anisotropy);

export async function createPhotoLand(
  land: SceneLand, heading: number, metersPerUnit: number, renderer: THREE.WebGLRenderer, anisotropy: number, small: boolean,
  seaMayMove: boolean,
): Promise<PhotoLand> {
  const aboveName = small && land.smallAbove ? land.smallAbove : land.above;
  const skyLight = { value: 1 };
  // How much of its light a place this many metres off owes to the sky
  const skylitAt = (metres: number) => THREE.MathUtils.smoothstep(metres, HAZE[0], HAZE[1]);
  const [bytes, texture, above, grain, middle, sea, coast] = await Promise.all([
    fetch(assetUrl(land.mesh)).then(response => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.arrayBuffer();
    }),
    loadPicture(small && land.smallTexture ? land.smallTexture : land.texture),
    aboveName ? loadPicture(aboveName) : null,
    land.grain ? loadPicture(land.grain.url, true) : null,
    land.middle ? loadPicture(land.middle.url) : null,
    // (without its files the sea is as still as the rest of the picture)
    land.movingSea && seaMayMove ? loadSea(land, land.movingSea, Math.min(anisotropy, small ? 4 : 8)).catch((error: unknown) => {
      console.warn('The sea stands still: its files did not load', error);
      return null;
    }) : null,
    land.coast ? loadFarCoast(land.coast, heading, metersPerUnit, anisotropy, small, skyLight, skylitAt) : null,
  ]);
  if (grain) {
    grain.wrapS = THREE.RepeatWrapping;
    grain.wrapT = THREE.RepeatWrapping;
    grain.anisotropy = Math.min(anisotropy, 4);
    grain.needsUpdate = true;
  }
  for (const map of [texture, above, middle]) {
    if (!map) continue;
    map.colorSpace = THREE.SRGBColorSpace;
    if (map !== middle) map.wrapS = THREE.RepeatWrapping;
    map.anisotropy = anisotropy;
    map.needsUpdate = true;
  }
  // (from here on the pictures themselves may be gone, see loadPicture)
  const { width: pictureWidth, height: pictureHeight } = texture.image as { width: number; height: number };
  for (const map of [texture, above, middle, grain]) if (map) renderer.initTexture(map);

  // Two numbers a vertex: how far from the centre, and how steeply up or down from it
  const { columns, inner, near, far, photos } = land;
  const asVec2 = ([a, b]: number[]) => `vec2(${a.toFixed(3)}, ${b.toFixed(3)})`;
  const steepEnough = land.aboveFar
    ? `mix(${asVec2(STEEP_ENOUGH)}, ${asVec2(STEEP_ENOUGH_FAR)}, smoothstep(${((0.8 * land.aboveFar) / metersPerUnit).toFixed(2)}, ${((1.2 * land.aboveFar) / metersPerUnit).toFixed(2)}, length(place.xz)))`
    : asVec2(STEEP_ENOUGH);
  const rows = inner + land.rows;
  const packed = new Uint16Array(bytes, 0, columns * (rows + 1) * 2);
  const vertices = columns * (rows + 1);
  const standing = new Uint8Array(bytes, packed.byteLength, vertices);
  const photo = new Uint8Array(bytes, packed.byteLength + vertices, vertices);
  const roughness = new Uint8Array(bytes, packed.byteLength + 2 * vertices, vertices);
  const cameraBytes = packed.byteLength + 3 * vertices;
  const cameras = new Int16Array(bytes.slice(cameraBytes, cameraBytes + photos * 6));
  // Far out each bearing has rows of its own, closest together at the skylines: where on the picture each one lies, and
  // which triangles join it to the next bearing (see SceneLand.mesh)
  const ownRows = cameraBytes + photos * 6;
  const rowAt = land.evenRows ? new Uint16Array(bytes.slice(ownRows, ownRows + 2 * vertices)) : null;
  const joins = land.evenRows ? new Uint8Array(bytes, ownRows + 2 * vertices) : null;
  const position = new Float32Array((columns + 1) * (rows + 1) * 3);
  const stand = new Float32Array((columns + 1) * (rows + 1));
  const rough = new Float32Array((columns + 1) * (rows + 1));
  const skylit = new Float32Array((columns + 1) * (rows + 1));
  const face = new Float32Array((columns + 1) * (rows + 1) * 3);
  const seenFrom = new Float32Array((columns + 1) * (rows + 1) * 3);
  const uv = new Float32Array((columns + 1) * (rows + 1) * 2);
  const turn = THREE.MathUtils.degToRad(heading);
  const spread = Math.log(far / near) / 65535;
  // Metres east, north and up, turned into the viewer's frame (see Site.heading)
  const place = (into: Float32Array, at: number, east: number, north: number, up: number) => {
    into[at * 3] = (east * Math.cos(turn) + north * Math.sin(turn)) / metersPerUnit;
    into[at * 3 + 1] = -up / metersPerUnit;
    into[at * 3 + 2] = (north * Math.cos(turn) - east * Math.sin(turn)) / metersPerUnit;
  };
  for (let row = 0; row <= rows; row++) {
    for (let column = 0; column <= columns; column++) {
      const from = (row * columns + (column % columns)) * 2;
      const at = row * (columns + 1) + column;
      const distance = near * Math.exp(packed[from] * spread);
      const bearing = (column / columns) * 2 * Math.PI;
      const up = (packed[from + 1] / 65535 - 0.5) * (row < inner ? 40 : land.rise * distance);
      const [east, north] = [distance * Math.sin(bearing), distance * Math.cos(bearing)];
      place(position, at, east, north, up);
      // Where no photo saw, the picture is a guess: seen from the ground itself, no eye is near that line
      const camera = photo[from / 2] < photos ? photo[from / 2] * 3 : -1;
      if (camera < 0) place(seenFrom, at, east, north, up);
      else place(seenFrom, at, cameras[camera] * 0.01, cameras[camera + 1] * 0.01, cameras[camera + 2] * 0.01);
      stand[at] = standing[from / 2] * 0.02 / metersPerUnit;
      const water = roughness[from / 2] === WATER;
      skylit[at] = water ? 1 : skylitAt(distance);
      rough[at] = water ? 0 : roughness[from / 2] / 510;
      uv[at * 2] = column / columns;
      // (below 0 under the splats' middle, where the picture has no rows of its own)
      uv[at * 2 + 1] = rowAt && row > inner ? rowAt[from / 2] / 65535 : (row - inner) / land.rows;
    }
  }
  // Which way a steep face looks (x and z, without their signs), as far as it is one, and whether its rows lie far apart
  const line = (columns + 1) * 3;
  const metresARow = (metersPerUnit * (land.evenRows ?? land.rows)) / pictureHeight;
  for (let row = inner; row <= rows && land.grain?.rock; row++) {
    for (let column = 0; column <= columns; column++) {
      const at = row * line + column * 3;
      const distance = Math.hypot(position[at], position[at + 2]) * metersPerUnit;
      if (distance > STEEP_UNTIL[1]) continue;
      let [downX, downZ, rise, apart] = [0, 0, 0, 0];
      // The four next to it (the last column is the first one again); of the two on either side, the steeper counts
      for (let side = 0; side < 4; side++) {
        const next = side === 0 ? at - line : side === 1 ? at + line
          : row * line + ((column + (side === 2 ? columns - 1 : 1)) % columns) * 3;
        if (next < inner * line || next >= position.length) continue;
        const x = position[next] - position[at];
        const up = Math.abs(position[next + 1] - position[at + 1]);
        const z = position[next + 2] - position[at + 2];
        const run2 = Math.max(x * x + z * z, 1e-12);
        rise = Math.max(rise, up);
        if (side < 2) apart = Math.max(apart, Math.sqrt(run2 + up * up));
        downX = Math.max(downX, (up * Math.abs(x)) / run2);
        downZ = Math.max(downZ, (up * Math.abs(z)) / run2);
      }
      const slope = Math.hypot(downX, downZ);
      const much = THREE.MathUtils.smoothstep(slope, STEEP[0], STEEP[1])
        * THREE.MathUtils.smoothstep(rise * metersPerUnit, STEEP_RISE[0], STEEP_RISE[1])
        * (1 - THREE.MathUtils.smoothstep(distance, STEEP_UNTIL[0], STEEP_UNTIL[1]));
      if (!much) continue;
      face[at] = (downX / slope) * much;
      face[at + 1] = (downZ / slope) * much;
      face[at + 2] = THREE.MathUtils.smoothstep(apart * metresARow, STEEP_ROWS[0], STEEP_ROWS[1]);
    }
  }
  const positions = new THREE.BufferAttribute(position, 3);
  const uvs = new THREE.BufferAttribute(uv, 2);
  const stands = new THREE.BufferAttribute(stand, 1);
  const roughs = new THREE.BufferAttribute(rough, 1);
  const skylits = new THREE.BufferAttribute(skylit, 1);
  const faces = new THREE.BufferAttribute(face, 3);
  const seenFroms = new THREE.BufferAttribute(seenFrom, 3);

  const changeShader = (shader: THREE.WebGLProgramParametersWithUniforms, kind: Kind) => {
    const hasSea = sea !== null && kind !== 'land';
    shader.vertexShader = shader.vertexShader.replace('#include <project_vertex>', `#include <project_vertex>
      {
        // All in the land's own frame, which VR turns and scales. (y points down there: the eye's height over this place
        // is the place's y less the eye's)
        vec3 place = transformed;
        vec3 eye = (cameraPosition - modelMatrix[3].xyz) * mat3(modelMatrix) / dot(modelMatrix[0].xyz, modelMatrix[0].xyz);
        float over = max(place.y - eye.y, ${(0.4 / metersPerUnit).toFixed(4)});
        float sunk = clamp((${(SUNK / metersPerUnit).toFixed(4)} + 1.3 * stand) / over, 0.004, 0.35);
        sunk *= 1.0 - smoothstep(${(SPLATS_END[0] / metersPerUnit).toFixed(2)}, ${(SPLATS_END[1] / metersPerUnit).toFixed(2)}, length(place.xz));
        vec4 lower = projectionMatrix * vec4(mvPosition.xyz * (1.0 + sunk), 1.0);
        gl_Position.z = lower.z / lower.w * gl_Position.w;
        // Where a thing one high would end on the ground, drawn out from the eye's side and from the photo's: how far
        // apart those two ends look from the eye
        vec2 fromEye = (eye.xz - place.xz) / over;
        vec2 apart = (seenFrom.xz - place.xz) / max(place.y - seenFrom.y, 1e-3) - fromEye;
        float reach = length(fromEye);
        float rise = 1.0 / sqrt(1.0 + reach * reach);
        vec2 along = fromEye / max(reach, 1e-4);
        float off = length(vec2(apart.x * along.y - apart.y * along.x, dot(apart, along) * rise));
        if (seenFrom.y > place.y - 1e-3) off = 9.0;
        vec2 steepEnough = ${steepEnough};
        vAbove = smoothstep(${OFF_LINE[0].toFixed(2)}, ${OFF_LINE[1].toFixed(2)}, off) * smoothstep(steepEnough.x, steepEnough.y, rise);
        vGround = place.xz * ${(metersPerUnit / (land.grain?.metres ?? 1)).toFixed(5)};
        vSkylit = skylit;
        vec3 fromPhoto = seenFrom - place;
        vFace = face.xy * max(face.z, 1.0 - smoothstep(${STEEP_LINE[0].toFixed(2)}, ${STEEP_LINE[1].toFixed(2)}, dot(normalize(eye - place), fromPhoto / max(length(fromPhoto), 1e-3))));
        vUp = -place.y;
        // (back to metres east and north, on the middle's picture)
        vMiddle = vec2(0.5) + ${(metersPerUnit / (land.middle?.metres ?? 1)).toFixed(6)} * vec2(
          dot(place.xz, vec2(${Math.cos(turn).toFixed(6)}, ${(-Math.sin(turn)).toFixed(6)})),
          -dot(place.xz, vec2(${Math.sin(turn).toFixed(6)}, ${Math.cos(turn).toFixed(6)})));${hasSea ? sea.shader.vertex(turn, metersPerUnit) : ''}
        vGrain = ${GRAIN.toFixed(2)} * rough * (1.0 - smoothstep(${(GRAIN_FLAT[0] / metersPerUnit).toFixed(3)}, ${(GRAIN_FLAT[1] / metersPerUnit).toFixed(3)}, stand));
      }`).replace('#include <common>', '#include <common>\nattribute float stand;\nattribute float rough;\nattribute float skylit;\nattribute vec3 face;\nattribute vec3 seenFrom;\nvarying float vAbove;\nvarying vec2 vGround;\nvarying float vGrain;\nvarying float vSkylit;\nvarying vec2 vMiddle;\nvarying vec2 vFace;\nvarying float vUp;' + (hasSea ? sea.shader.vertexHead : ''));
    shader.uniforms.skyLight = skyLight;
    if (hasSea) Object.assign(shader.uniforms, sea.uniforms);
    if (above) shader.uniforms.aboveMap = { value: above };
    if (grain) shader.uniforms.grainMap = { value: grain };
    if (middle) shader.uniforms.middleMap = { value: middle };
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
        varying float vAbove;
        varying vec2 vGround;
        varying float vGrain;
        varying float vSkylit;
        varying vec2 vMiddle;
        varying vec2 vFace;
        varying float vUp;
        uniform float skyLight;
        uniform sampler2D aboveMap;
        uniform sampler2D grainMap;
        uniform sampler2D middleMap;`);
    const seaPicture = `
          vec2 stillX, stillY;
          vec3 seaPicture(vec2 shift) {
            vec3 still = textureGrad(map, vMapUv + shift, stillX, stillY).rgb;
            ${above ? 'still = mix(still, textureGrad(aboveMap, vMapUv + shift, stillX, stillY).rgb, smoothstep(0.35, 0.65, vAbove));' : ''}
            return still;
          }`;
    const seaSteps = `
          stillX = dFdx(vMapUv);
          stillY = dFdy(vMapUv);`;
    if (hasSea && kind === 'sea') {
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <map_pars_fragment>', `#include <map_pars_fragment>${seaPicture}
          vec3 seaStill() { return seaPicture(vec2(0.0)); }${sea.shader.fragmentHead}`)
        .replace('#include <map_fragment>', `${seaSteps}
          diffuseColor.rgb *= movingSea() * mix(1.0, skyLight, vSkylit);`);
      return;
    }
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <map_pars_fragment>', `#include <map_pars_fragment>${hasSea ? `${seaPicture}
        vec3 stillColour;
        vec3 seaStill() { return stillColour; }${sea.shader.fragmentHead}` : ''}`)
      .replace('#include <map_fragment>', `
        vec4 landColour = texture2D(map, vMapUv);
        ${above ? `{
          // (a short passage from one to the other: half of each at once looks like a double exposure)
          landColour.rgb = mix(landColour.rgb, texture2D(aboveMap, vMapUv).rgb, smoothstep(0.35, 0.65, vAbove));
        }` : ''}
        ${grain && land.grain?.rock ? `{
          float steep = min(1.0, length(vFace));
          vec2 across = vec2(vGround.x, vUp * ${(metersPerUnit / land.grain.metres).toFixed(5)}) * ${(land.grain.metres / land.grain.rock).toFixed(5)};
          vec2 along = vec2(vGround.y * ${(land.grain.metres / land.grain.rock).toFixed(5)}, across.y);
          float turned = smoothstep(0.35, 0.65, vFace.x * vFace.x / (dot(vFace, vFace) + 1e-6));
          float rock = mix(texture2D(grainMap, across).b, texture2D(grainMap, along).b, turned) * 2.0 - 1.0;
          if (steep > 0.0) {
            // (their mean in stops: light edges drawn out over a face in the shade hardly count)
            vec4 even = vec4(0.0);
            for (float side = -4.0; side <= 4.0; side++) {
              even += vec4(log2(textureLod(map, vMapUv + vec2(side * ${(STEEP_WIDE / 9).toFixed(6)}, 0.0), ${Math.log2(pictureWidth / 2048).toFixed(1)}).rgb + 0.004), 1.0) * (1.0 - side * side / 25.0);
            }
            landColour.rgb = mix(landColour.rgb, exp2(even.rgb / even.a + ${STEEP_GRAIN.toFixed(2)} * rock), steep);
          }
        }` : ''}
        ${grain ? `{
          // Grey ground has the gravel's grain, coloured ground that of low plants. From afar both even out to nothing
          vec2 fine = texture2D(grainMap, vGround).rg * 2.0 - 1.0;
          float most = max(landColour.r, max(landColour.g, landColour.b));
          float hue = 1.0 - min(landColour.r, min(landColour.g, landColour.b)) / max(most, 1e-3);
          landColour.rgb *= exp2(vGrain * (1.0 - min(1.0, length(vFace))) * mix(fine.r, fine.g, smoothstep(0.42, 0.62, hue)));
        }` : ''}
        ${middle ? `{
          // Under the splats the picture has no rows of its own
          vec2 stepX = dFdx(vMiddle), stepY = dFdy(vMiddle);
          float within = smoothstep(0.0, 0.3, -vMapUv.y * ${land.rows.toFixed(1)});
          if (within > 0.0) landColour.rgb = mix(landColour.rgb, textureGrad(middleMap, vMiddle, stepX, stepY).rgb, within);
        }` : ''}
        ${hasSea ? `${seaSteps}
        stillColour = landColour.rgb;
        landColour.rgb = movingSea();` : ''}
        landColour.rgb *= mix(1.0, skyLight, vSkylit);
        diffuseColor *= landColour;`);
  };
  const createMaterial = (kind: Kind) => {
    const material = new THREE.MeshBasicMaterial({ map: texture, side: THREE.DoubleSide });
    material.onBeforeCompile = shader => changeShader(shader, kind);
    // (three.js would take the three for one: they all run the same function)
    material.customProgramCacheKey = () => `photo-land ${kind}`;
    return material;
  };
  const material = createMaterial('land');

  const group = new THREE.Group();
  group.name = 'photo-land';
  const geometries: THREE.BufferGeometry[] = [];
  // In patches, for the graphics chip to be given only those in the view: a phone took 4 milliseconds a frame for the whole
  // land, of which it shows a tenth
  const width = columns / SECTORS;
  const patches = Array.from({ length: SECTORS * BANDS }, () => [] as number[]);
  let triangles = 0;
  const add = (column: number, a: number, b: number, c: number) => {
    // (the moving sea has triangles of its own)
    if (sea?.takes(triangles++)) return;
    const row = Math.floor(Math.min(a, b, c) / (columns + 1));
    patches[Math.floor(column / width) * BANDS + Math.min(BANDS - 1, Math.floor((row * BANDS) / rows))].push(a, b, c);
  };
  for (let column = 0; column < columns; column++) {
    for (let row = 0; row < (joins ? inner : rows); row++) {
      const a = row * (columns + 1) + column;
      const c = a + columns + 1;
      add(column, a, c, a + 1);
      add(column, a + 1, c, c + 1);
    }
    if (!joins) continue;
    // With rows of their own, two bearings are joined by the zigzag that keeps crests whole. Row to row there was a notch
    // in the skyline wherever a crest passes from one row to another
    let a = inner * (columns + 1) + column;
    let b = a + 1;
    for (let step = 0; step < 2 * land.rows; step++) {
      const own = (joins[column * (land.rows / 4) + (step >> 3)] >> (step & 7)) & 1;
      const next = (own ? a : b) + columns + 1;
      add(column, a, next, b);
      if (own) a = next;
      else b = next;
    }
  }
  const point = new THREE.Vector3();
  const addPatch = (patch: ArrayLike<number>, attributes: Record<string, THREE.BufferAttribute>, of: THREE.Material) => {
    const box = new THREE.Box3();
    for (let i = 0; i < patch.length; i++) box.expandByPoint(point.fromBufferAttribute(attributes.position, patch[i]));
    const geometry = new THREE.BufferGeometry();
    for (const [name, values] of Object.entries(attributes)) geometry.setAttribute(name, values);
    geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(patch), 1));
    geometry.boundingBox = box;
    geometry.boundingSphere = box.getBoundingSphere(new THREE.Sphere());
    geometries.push(geometry);
    const mesh = new THREE.Mesh(geometry, of);
    group.add(mesh);
    return mesh;
  };
  const landAttributes = { position: positions, uv: uvs, stand: stands, rough: roughs, skylit: skylits, face: faces, seenFrom: seenFroms };
  for (const patch of patches) if (patch.length) addPatch(patch, landAttributes, material);

  const seaMaterials: THREE.MeshBasicMaterial[] = [];
  const seaPatches: THREE.Mesh[] = [];
  if (sea) {
    const count = sea.places.length / 2;
    const from = (attribute: THREE.BufferAttribute) => {
      const { itemSize, array } = attribute;
      const values = new Float32Array(count * itemSize);
      for (let i = 0; i < count; i++) {
        const at = (sea.places[i * 2] * (columns + 1) + (sea.places[i * 2 + 1] % columns)) * itemSize;
        for (let k = 0; k < itemSize; k++) values[i * itemSize + k] = array[at + k];
      }
      return new THREE.BufferAttribute(values, itemSize);
    };
    const [position, uv, stand, skylit] = [from(positions), from(uvs), from(stands), from(skylits)];
    for (let i = 0; i < count; i++) {
      uv.setX(i, sea.places[i * 2 + 1] / columns);
      if (sea.isOpen?.(i)) skylit.setX(i, 1);
      if (!sea.surface) continue;
      position.setY(i, position.getY(i) - sea.surface.lift(i) / metersPerUnit);
      // (what the shader adds to its depth comes to nothing then: SUNK)
      const hides = sea.surface.hides(i);
      stand.setX(i, (1 - hides) * stand.getX(i) - (hides * SUNK) / 1.3 / metersPerUnit);
    }
    const seaAttributes = {
      position, uv, stand, rough: from(roughs), skylit, face: from(faces),
      seenFrom: from(seenFroms), ...sea.attributes,
    };
    for (const kind of ['sea', 'shore'] as const) {
      const all = kind === 'sea' ? sea.triangles.open : sea.triangles.shore;
      const sectors = Array.from({ length: SECTORS }, () => [] as number[]);
      for (let i = 0; i < all.length; i += 3) {
        sectors[Math.floor((sea.places[all[i] * 2 + 1] % columns) / width)].push(all[i], all[i + 1], all[i + 2]);
      }
      const its = createMaterial(kind);
      seaMaterials.push(its);
      for (const sector of sectors) if (sector.length) seaPatches.push(addPatch(sector, seaAttributes, its));
    }
  }
  if (coast) group.add(coast.group);
  const view = new THREE.Frustum();
  const viewMatrix = new THREE.Matrix4();
  const clip = new THREE.Vector4();

  return {
    group,
    setNight(night, tint) {
      for (const each of [material, ...seaMaterials]) each.color.copy(tint);
      coast?.setTint(tint);
      skyLight.value = night ? NIGHT_SKYLIT : 1;
    },
    sea: sea && {
      setTime: sea.setTime,
      inView(camera) {
        view.setFromProjectionMatrix(viewMatrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
        return seaPatches.some(mesh => view.intersectsObject(mesh));
      },
      speed(camera) {
        viewMatrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(group.matrixWorld);
        const { position } = seaPatches[0].geometry.attributes;
        const aspect = camera.projectionMatrix.elements[5] / camera.projectionMatrix.elements[0];
        let most = 0;
        for (let i = 0; i < position.count; i++) {
          const { x, y, z } = point.fromBufferAttribute(position as THREE.BufferAttribute, i);
          clip.set(x, y, z, 1).applyMatrix4(viewMatrix);
          if (clip.w <= 0 || Math.abs(clip.x) > clip.w || Math.abs(clip.y) > clip.w) continue;
          const [atX, atY] = [clip.x / clip.w, clip.y / clip.w];
          // (as far as a wave gets in a tenth of a second)
          const [east, north] = sea.wayAt(i).map(way => way / metersPerUnit / 10);
          clip.set(x + east * Math.cos(turn) + north * Math.sin(turn), y, z + north * Math.cos(turn) - east * Math.sin(turn), 1).applyMatrix4(viewMatrix);
          if (clip.w > 0) most = Math.max(most, 5 * Math.hypot((clip.x / clip.w - atX) * aspect, clip.y / clip.w - atY));
        }
        return most;
      },
    },
    dispose() {
      group.removeFromParent();
      for (const geometry of geometries) geometry.dispose();
      for (const each of [material, ...seaMaterials]) each.dispose();
      texture.dispose();
      above?.dispose();
      grain?.dispose();
      middle?.dispose();
      sea?.dispose();
      coast?.dispose();
    },
  };
}

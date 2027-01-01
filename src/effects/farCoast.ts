import * as THREE from 'three';
import { assetUrl } from '@/utils/assetUrl';
import { loadPicture } from '@/utils/picture';

/**
 * The coast and the hills far off: headlands, islands and ridges, one behind the other. Each is a thin sheet with a picture,
 * bent over the ground at its true distances, with its own outline before the sky and the sea. The picture is the photos'
 * own, or where no photo sees the ground (behind a crest) it is put together from the ground and the rocks beside it. The
 * land's own mesh (photoLand.ts) can't show such things: its points lie a third of a degree apart, so a headland comes out
 * as a smooth dune. Behind the sheets over the water that mesh lies low (the pipeline's tools/far_coast makes both).
 *
 * They have no depth of their own: they are drawn from the back to the front over the sky, before the splats, and only those
 * in the view.
 */

/** One layer: a grid over bearings and heights as seen from one place, each point as far off as the ground is there */
type Layer = {
  columns: number;
  rows: number;
  /** Degrees from north of its first and last column, and over the level of its first (upper) and last row */
  bearings: number[];
  heights: number[];
  /** Left, top, right and bottom of its picture, as shares of the picture's width and of its upper half's height */
  picture: number[];
  /** Where it is seen from, if not from the others' place: a hill behind a ridge only shows from higher up */
  place?: number[];
};

/** What the file starts with, as JSON */
export type CoastFacts = {
  /** The place it is seen from: metres east, north and up from the site's centre */
  place: number[];
  /** What the distances' numbers stand for, in metres */
  near: number;
  far: number;
  /** From the back to the front */
  layers: Layer[];
};

// The land's mesh is drawn a little deeper than it lies (SUNK there), and passes close behind these layers where they fade
// out into it: so their depth is that of something nearer by this share
const NEARER = 0.03;

/**
 * The file (SceneLand.coast.mesh): how many bytes the JSON takes, as a uint32, the JSON, and then for each layer, row by row, a
 * uint16 a point: 0 where nothing of it shows, or v for a distance of near * (far / near) ^ ((v - 1) / 65534)
 */
export function readCoast(bytes: ArrayBuffer) {
  const [length] = new Uint32Array(bytes, 0, 1);
  const facts: CoastFacts = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 4, length)));
  const distances = new Uint16Array(bytes, 4 + length);
  const position: number[] = []; // metres east, north and up
  const uv: number[] = [];
  const layers: number[][] = []; // each one's triangles
  let from = 0;
  for (const { columns, rows, bearings, heights, picture, place = facts.place } of facts.layers) {
    const pointAt = new Int32Array((columns + 1) * (rows + 1)).fill(-1);
    for (let row = 0; row <= rows; row++) {
      for (let column = 0; column <= columns; column++) {
        const at = row * (columns + 1) + column;
        const value = distances[from + at];
        if (!value) continue;
        const [across, down] = [column / columns, row / rows];
        const bearing = THREE.MathUtils.degToRad(THREE.MathUtils.lerp(bearings[0], bearings[1], across));
        const height = THREE.MathUtils.degToRad(THREE.MathUtils.lerp(heights[0], heights[1], down));
        const distance = facts.near * (facts.far / facts.near) ** ((value - 1) / 65534);
        const level = distance * Math.cos(height);
        pointAt[at] = position.length / 3;
        position.push(
          place[0] + level * Math.sin(bearing),
          place[1] + level * Math.cos(bearing),
          place[2] + distance * Math.sin(height),
        );
        uv.push(
          THREE.MathUtils.lerp(picture[0], picture[2], across),
          THREE.MathUtils.lerp(picture[1], picture[3], down) / 2,
        );
      }
    }
    // From its top downwards: what is lower in a layer is nearer, and has to cover what is behind it
    const index: number[] = [];
    for (let row = 0; row < rows; row++) {
      for (let column = 0; column < columns; column++) {
        const at = row * (columns + 1) + column;
        const [a, b, c, d] = [at, at + 1, at + columns + 1, at + columns + 2].map(i => pointAt[i]);
        if (Math.min(a, b, c, d) < 0) continue;
        index.push(a, c, b, b, c, d);
      }
    }
    layers.push(index);
    from += pointAt.length;
  }
  return { position, uv, layers };
}

export type FarCoast = {
  group: THREE.Group;
  setTint: (tint: THREE.Color) => void;
  dispose: () => void;
};

/**
 * `skyLight`: how much of the sky's light is left (see NIGHT_SKYLIT in photoLand.ts); `skylit`: how much a place this many
 * metres off owes to it
 */
export async function loadFarCoast(
  coast: { url: string; smallUrl: string; mesh: string }, heading: number, metersPerUnit: number, anisotropy: number, small: boolean,
  skyLight: THREE.IUniform<number>, skylit: (metres: number) => number,
): Promise<FarCoast> {
  const [bytes, picture] = await Promise.all([
    fetch(assetUrl(coast.mesh)).then(response => {
      if (!response.ok) throw new Error(`HTTP ${response.status}: ${coast.mesh}`);
      return response.arrayBuffer();
    }),
    loadPicture(small ? coast.smallUrl : coast.url),
  ]);
  picture.colorSpace = THREE.SRGBColorSpace;
  picture.anisotropy = anisotropy;
  picture.needsUpdate = true;

  const { position, uv, layers } = readCoast(bytes);
  const turn = THREE.MathUtils.degToRad(heading);
  const count = position.length / 3;
  const places = new Float32Array(count * 3);
  const shares = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    // (into the viewer's frame, as in photoLand.ts)
    const [east, north, up] = position.slice(i * 3, i * 3 + 3);
    places[i * 3] = (east * Math.cos(turn) + north * Math.sin(turn)) / metersPerUnit;
    places[i * 3 + 1] = -up / metersPerUnit;
    places[i * 3 + 2] = (north * Math.cos(turn) - east * Math.sin(turn)) / metersPerUnit;
    shares[i] = skylit(Math.hypot(east, north));
  }
  const positions = new THREE.BufferAttribute(places, 3);
  const uvs = new THREE.BufferAttribute(new Float32Array(uv), 2);
  const skylits = new THREE.BufferAttribute(shares, 1);

  const material = new THREE.MeshBasicMaterial({ map: picture, transparent: true, depthWrite: false, side: THREE.DoubleSide });
  // (three.js would draw each layer twice, its backs and then its fronts)
  material.forceSinglePass = true;
  material.onBeforeCompile = shader => {
    shader.uniforms.skyLight = skyLight;
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute float skylit;\nvarying float vSkylit;')
      .replace('#include <project_vertex>', `#include <project_vertex>
        vSkylit = skylit;
        vec4 nearer = projectionMatrix * vec4(mvPosition.xyz * ${(1 - NEARER).toFixed(3)}, 1.0);
        gl_Position.z = nearer.z / nearer.w * gl_Position.w;`);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nvarying float vSkylit;\nuniform float skyLight;')
      // The picture's lower half says how much of each pixel the layer covers. (As the picture's own transparency it would
      // change the colours in Safari.) The colours go on past the outlines
      .replace('#include <map_fragment>', `
        float shows = clamp((texture2D(map, vMapUv + vec2(0.0, 0.5)).g - 0.02) / 0.96, 0.0, 1.0);
        diffuseColor.rgb *= texture2D(map, vMapUv).rgb * mix(1.0, skyLight, vSkylit);
        diffuseColor.a = shows;`);
  };
  material.customProgramCacheKey = () => 'far-coast';
  const group = new THREE.Group();
  group.name = 'far-coast';
  const geometries = layers.map((index, i) => {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', positions);
    geometry.setAttribute('uv', uvs);
    geometry.setAttribute('skylit', skylits);
    geometry.setIndex(index);
    // Its own points alone, for three.js to leave it out when it isn't in the view
    geometry.boundingSphere = new THREE.Sphere().setFromPoints([...new Set(index)].map(at => new THREE.Vector3().fromBufferAttribute(positions, at)));
    const mesh = new THREE.Mesh(geometry, material);
    // One over the other, and all before the splats, which are transparent too
    mesh.renderOrder = -1 + i / layers.length / 2;
    group.add(mesh);
    return geometry;
  });
  return {
    group,
    setTint: tint => material.color.copy(tint),
    dispose() {
      for (const geometry of geometries) geometry.dispose();
      material.dispose();
      picture.dispose();
    },
  };
}

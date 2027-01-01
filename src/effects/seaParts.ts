import * as THREE from 'three';
import { assetUrl } from '@/utils/assetUrl';
import { loadPicture } from '@/utils/picture';

/**
 * What the three kinds of moving sea share. On a flat beach (movingSea.ts) the water's edge stays and the waves come over
 * sandbars; on a steep one, in a cove (steepBeach.ts), each wave breaks at the beach's foot and runs up it; and on a shore
 * of boulders (rockyShore.ts) the water turns white among them. All are the land's own picture of the sea, of which each
 * pixel works out what the waves do to it: no surface moves.
 */
export type MovingSea = {
  uniforms: Record<string, THREE.IUniform>;
  attributes: Record<string, THREE.BufferAttribute>;
  /** Which vertices of the land these are: row and column, by turns */
  places: Uint16Array;
  /** How far a wave gets in a second at one of these vertices, in metres east and north */
  wayAt: (vertex: number) => number[];
  /** Of the open sea, and between it and the shore */
  triangles: { open: Uint16Array; shore: Uint16Array };
  /** Whether one of the land's own triangles, by its number, gives way to these */
  takes: (triangle: number) => boolean;
  /**
   * Where the water doesn't lie on the land's own surface, which dips under the edge of the splats: how many metres higher
   * it is at a vertex, and how much of the splats under it that hides (0: as the land does, 1: all)
   */
  surface?: { lift: (vertex: number) => number; hides: (vertex: number) => number };
  /** Whether a vertex is open water even if the land's mesh has it as land: at night it's as dark as the sea round it */
  isOpen?: (vertex: number) => boolean;
  /**
   * For the land's vertex shader: `eye` and `place` are in its frame. For the pixel shader: movingSea(), the sea's colour
   * there. The land's own shader defines before that what it shows without waves: seaStill(), which is only asked for
   * where it shows, and seaPicture(shift), its picture of the open sea this far from here
   */
  shader: { vertexHead: string; vertex: (turn: number, metersPerUnit: number) => string; fragmentHead: string };
  setTime: (seconds: number) => void;
  dispose: () => void;
};

// The same for every site, made by the pipeline's tools/moving_sea/tiles.py: real foam (green: its height field, red: that
// squared, blue: its light and shade); four smooth fields of noise; and the slopes of small waves (red and green)
const FOAM = 'sea_foam_v1.webp';
const NOISE = 'sea_noise_v1.bin';
const RIPPLES = 'sea_ripples_v1.webp';
// Of the noise, in pixels
const NOISE_SIZE = 256;
// The foam's tile is this many metres wide
export const FOAM_TILE = 24;
// The shader's clock starts again after this many seconds: all that moves by it has then gone on by whole tiles
export const CLOCK = 18000;

export const asFloat = (value: number) => value.toFixed(4);

// Four numbers from 0 to 1 that are always the same for a number
export function fourRandom(n: number) {
  const part = (x: number) => x - Math.floor(x);
  let p = [0.1031, 0.1030, 0.0973, 0.1099].map(by => part(n * by));
  const sum = p[0] * (p[3] + 33.33) + p[1] * (p[2] + 33.33) + p[2] * (p[0] + 33.33) + p[3] * (p[1] + 33.33);
  p = p.map(x => x + sum);
  return [(p[0] + p[1]) * p[2], (p[0] + p[2]) * p[1], (p[1] + p[2]) * p[3], (p[2] + p[3]) * p[0]].map(part);
}

/**
 * A site's file for its moving sea (SceneLand.movingSea; the pipeline's tools/moving_sea/pack_sea.py writes it). It holds
 * the sea's own triangles, which take the place of the land's: those of the open sea are far larger, since it is flat. (A
 * headset saw the land's 4 pixels wide and half a pixel high, and worked out each pixel of sea 8 times.) First 3 uint32:
 * how many vertices, triangles of open sea, and triangles between it and the shore. Then for all vertices:
 *
 * - 2 uint16: its row and column in the land's mesh (the columns go on past the last one, once round);
 * - 3 float32: metres from the water's edge, metres along the shore, and how much later than at the site a wave gets to
 *   the shore there, in seconds;
 * - 4 bytes: the water's colour without foam, sRGB, and how strong a wave must be to break there;
 * - 4 bytes: 255 for sea; how much of the still picture can stay, where it shows no foam; and the way the waves run, east
 *   and north;
 * - 4 bytes: how much the metres along the shore grow in a metre east and a metre north (127: 2), and two to spare.
 *
 * Then the triangles, 3 uint16 each, and from the next multiple of 4 on a bit for each of the land's own triangles, in the
 * order photoLand.ts makes them: whether these take its place. All that from byte `start` on
 */
export function readSeaFile(bytes: ArrayBuffer, start = 0) {
  const [vertices, open, shore] = new Uint32Array(bytes, start, 3);
  let at = start + 12;
  const next = (length: number) => (at += length) - length;
  const places = new Uint16Array(bytes, next(vertices * 4), vertices * 2);
  const tide = new Float32Array(bytes, next(vertices * 12), vertices * 3);
  const water = new Uint8Array(bytes, next(vertices * 4), vertices * 4);
  const sea = new Uint8Array(bytes, next(vertices * 4), vertices * 4);
  const along = new Int8Array(bytes, next(vertices * 4), vertices * 4);
  const triangles = new Uint16Array(bytes, next((open + shore) * 6), (open + shore) * 3);
  const taken = new Uint8Array(bytes, Math.ceil(at / 4) * 4);
  return {
    places, tide, water, sea, along,
    triangles: { open: triangles.subarray(0, open * 3), shore: triangles.subarray(open * 3) },
    takes: (triangle: number) => ((taken[triangle >> 3] >> (triangle & 7)) & 1) === 1,
  };
}

/**
 * The file of a place that has more to say of its waves (not a flat beach's): a 0, how many bytes that takes, what it is, as
 * JSON, and then the sea as readSeaFile reads it
 */
export function readSeaWithFacts<Facts>(bytes: ArrayBuffer) {
  const [mark, length] = new Uint32Array(bytes, 0, 2);
  if (mark !== 0) throw new Error('This is the sea of a flat beach');
  const facts: Facts = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 8, length)));
  return { facts, mesh: readSeaFile(bytes, 8 + length) };
}

/** For the vertex shader (MovingSea.attributes) */
export const seaAttributes = ({ tide, water, sea, along }: ReturnType<typeof readSeaFile>) => ({
  seaTide: new THREE.BufferAttribute(tide, 3),
  seaWater: new THREE.BufferAttribute(water, 4, true),
  isSea: new THREE.BufferAttribute(sea, 4, true),
  seaAlong: new THREE.BufferAttribute(along, 4, true),
});

export async function loadBytes(file: string) {
  const response = await fetch(assetUrl(file));
  if (!response.ok) throw new Error(`HTTP ${response.status}: ${file}`);
  return response.arrayBuffer();
}

/**
 * The noise: four fields in one texture, as plain numbers. (A picture would have to carry the fourth as its transparency,
 * and Safari changes a picture's colours where it is transparent)
 */
async function loadNoise() {
  const noise = new THREE.DataTexture(new Uint8Array(await loadBytes(NOISE)), NOISE_SIZE, NOISE_SIZE);
  noise.minFilter = THREE.LinearMipmapLinearFilter;
  noise.magFilter = THREE.LinearFilter;
  noise.generateMipmaps = true;
  return noise;
}

/** The foam (none for a sea that doesn't draw any), the noise and the small waves: SEA_PARTS reads them */
export async function loadSeaTiles(anisotropy: number, foamPicture: string | null = FOAM) {
  const [foam, noise, ripples] = await Promise.all([
    foamPicture ? loadPicture(foamPicture, true) : null, loadNoise(), loadPicture(RIPPLES, true),
  ]);
  for (const map of [foam, noise, ripples]) {
    if (!map) continue;
    map.wrapS = THREE.RepeatWrapping;
    map.wrapT = THREE.RepeatWrapping;
    map.anisotropy = map === noise ? 1 : anisotropy;
    map.needsUpdate = true;
  }
  return {
    uniforms: { seaFoam: { value: foam }, seaNoise: { value: noise }, seaRipples: { value: ripples } },
    dispose() {
      foam?.dispose();
      noise.dispose();
      ripples.dispose();
    },
  };
}

export const SEA_PARTS = `
  uniform sampler2D seaFoam;
  uniform sampler2D seaNoise;
  uniform sampler2D seaRipples;

  // Four smooth fields in one reading, each with a spread of 1. 'coarse': 0 for all there is in it, 1 more for each halving
  vec4 seaField(vec2 at, float coarse) {
    return textureLod(seaNoise, at, coarse) * 6.0 - 3.0;
  }

  // How much of the finest there is shows in the pixel: from 1 to 0, where a pixel is metres of sea and all of it evens out
  float seaDetail;
  // The foam with that share of cover: how much of it is at this point. (y: its light and shade)
  vec2 seaLace(vec2 at, vec2 stepX, vec2 stepY, float cover, float soft) {
    float high = 0.0, spread = 1.0, light = 0.0;
    if (seaDetail > 0.0) {
      vec3 tile = textureGrad(seaFoam, at / ${asFloat(FOAM_TILE)}, stepX / ${asFloat(FOAM_TILE)}, stepY / ${asFloat(FOAM_TILE)}).rgb;
      high = tile.g * 6.0 - 3.0;
      // What the pixel evens out, it still has as spread: so that from afar the foam covers as much as from near
      spread = mix(1.0, max(tile.r * 9.0 - high * high, 0.0), seaDetail * seaDetail);
      high *= seaDetail;
      light = (tile.b * 6.0 - 3.0) * seaDetail;
    }
    float p = clamp(cover, 0.0005, 0.9995);
    float level = 4.91 * (pow(1.0 - p, 0.14) - pow(p, 0.14));
    return vec2(1.0 / (1.0 + exp(-1.702 * (high - level) / sqrt(soft * soft + spread))), light);
  }`;

/** For the seas whose water is a picture between the waves */
export const SEA_TWO = `
  // Two of one picture in one: each drifts, fades out, and starts again while the other is there. Half of each at once is
  // paler than either, so what they are off its even colour counts for more then
  vec3 seaTwo(vec3 one, vec3 two, vec3 even, float second) {
    float first = 1.0 - second;
    return max(even + (first * (one - even) + second * (two - even)) / sqrt(first * first + second * second), 0.0);
  }`;

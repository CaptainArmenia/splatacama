import * as THREE from 'three';
import { assetUrl } from '@/utils/assetUrl';
import { loadPicture } from '@/utils/picture';

/**
 * The waves of the land from the photos (photoLand.ts), moving. Nothing is modelled or drawn: each point of the still
 * water works out which wave passed it last and how long ago, and shows what real water does then, as measured on the
 * drone's own video of a beach nearby:
 *
 * - A front comes in at 4 to 5 metres a second and slows down with the depth, and on the beach to a stop.
 * - The foam doesn't travel with it. It stays where the front left it, drifts back a little, and opens into lace: from
 *   covering all of the water to half of it in some 8 seconds. Its shapes are real foam's (seaFoam: the height field
 *   whose level sets are the video's foam at any share of cover).
 * - Waves break over the site's own sandbars and pass its channels green, as often as the site's photos show it.
 * - A front stands up from the water: for an eye low over the shore it hides what's behind it. The point behind it
 *   that the eye would see works out where its line of sight meets the front, so no surface has to move.
 */

// The same for every site, made by the pipeline's tools/moving_sea/tiles.py: real foam (green: its height field, red: that
// squared, blue: its light and shade); four smooth fields of noise; and the slopes of small waves (red and green)
const FOAM = 'sea_foam_v1.webp';
const NOISE = 'sea_noise_v1.bin';
const RIPPLES = 'sea_ripples_v1.webp';
// Of the noise, in pixels
const NOISE_SIZE = 256;

// Seconds between waves
export const PERIOD = 14.5;
// The waves' numbers start again after this many
export const WAVES = 512;
// Under way at once, at the most, from the shore to where they stop moving, all along the coast: 28, and as many small ones
export const UNDER_WAY = 56;
// What the shader is told of each (writeWave)
export const WAVE_NUMBERS = 12;
// The foam's tile is this many metres wide
const FOAM_TILE = 24;
// Out here the waves pass into the still picture of the sea (metres from the water's edge)
const REACH = [380, 470];
// The shader's clock starts again after this many seconds: all that moves by it has then gone on by whole tiles
const CLOCK = 18000;

const asFloat = (value: number) => value.toFixed(4);

// Seconds a front still runs when it has this many metres to go (as seaToGo in the shader)
const toGo = (metres: number) => metres < 11.8 ? Math.sqrt(Math.max(metres, 0) * 6.667) : 32.92 * Math.sqrt(6.37 + 0.06076 * metres) - 78.763;

// Four numbers from 0 to 1 that are always the same for a number
function fourRandom(n: number) {
  const part = (x: number) => x - Math.floor(x);
  let p = [0.1031, 0.1030, 0.0973, 0.1099].map(by => part(n * by));
  const sum = p[0] * (p[3] + 33.33) + p[1] * (p[2] + 33.33) + p[2] * (p[0] + 33.33) + p[3] * (p[1] + 33.33);
  p = p.map(x => x + sum);
  return [(p[0] + p[1]) * p[2], (p[0] + p[2]) * p[1], (p[1] + p[2]) * p[3], (p[2] + p[3]) * p[0]].map(part);
}

/**
 * What makes a wave what it is, wherever it is seen: WAVE_NUMBERS numbers for the shader (seaWaves). `id` is its number,
 * and `due` how many seconds from now the still water's edge expects it
 */
function writeWave(id: number, isLittle: boolean, due: number, to: Float32Array, at: number) {
  const random = fourRandom(id + 7);
  const own = fourRandom(id + 611).map(x => x - 0.5);
  const long = Math.max(Math.hypot(...own), 0.05);
  // They come in sets of eight or so. Between two of them runs a small one, that the bars have set free
  const size = isLittle ? 0.62 + 0.24 * random[0] : 0.70 + 0.36 * random[0] + 0.16 * Math.sin(id * 0.785398);
  // Its mix of the fields that make the waves differ along the shore
  for (let i = 0; i < 4; i++) to[at + i] = own[i] / long;
  // When it comes, how that swings along the shore, and its size (0.6 to 1.2)
  to[at + 4] = due + 4.6 * (random[1] - 0.5);
  to[at + 5] = 3.2 * Math.cos(2 * Math.PI * random[2]);
  to[at + 6] = 3.2 * Math.sin(2 * Math.PI * random[2]);
  to[at + 7] = size;
  for (let i = 0; i < 4; i++) to[at + 8 + i] = random[i];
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
 * order photoLand.ts makes them: whether these take its place
 */
export function readSeaFile(bytes: ArrayBuffer) {
  const [vertices, open, shore] = new Uint32Array(bytes, 0, 3);
  let at = 12;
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
    /** Of the open sea, and between it and the shore */
    triangles: { open: triangles.subarray(0, open * 3), shore: triangles.subarray(open * 3) },
    /** Whether one of the land's own triangles, by its number, gives way to these */
    takes: (triangle: number) => ((taken[triangle >> 3] >> (triangle & 7)) & 1) === 1,
  };
}

/**
 * The first wave the shader needs, counted from the one the still water's edge expects now: the last that has run out at
 * any vertex, and the two before it
 */
function firstWave({ tide, sea }: ReturnType<typeof readSeaFile>) {
  let from = Infinity;
  for (let vertex = 0; vertex < sea.length / 4; vertex++) {
    if (sea[vertex * 4] === 0 || tide[vertex * 3] > REACH[1]) continue;
    from = Math.min(from, Math.floor((toGo(tide[vertex * 3] + 1.5) - tide[vertex * 3 + 2] + 6) / PERIOD) - 3);
  }
  return from;
}

/** Writes the waves under way at a time (seaWaves), from `from` on, and returns how many of them have passed the edge */
export function writeWaves(seconds: number, from: number, to: Float32Array) {
  const periods = seconds / PERIOD;
  const whole = Math.floor(periods);
  for (let i = 0; i < UNDER_WAY; i++) {
    const n = from + i / 2;
    writeWave((((whole + n) % WAVES) + WAVES) % WAVES, i % 2 === 1, (n - (periods - whole)) * PERIOD, to, i * WAVE_NUMBERS);
  }
  return 2 * (periods - whole - from);
}

async function loadBytes(file: string) {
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

export async function loadMovingSea(file: string, anisotropy: number) {
  const [bytes, foam, noise, ripples] = await Promise.all([
    loadBytes(file), loadPicture(FOAM, true), loadNoise(), loadPicture(RIPPLES, true),
  ]);
  for (const map of [foam, noise, ripples]) {
    map.wrapS = THREE.RepeatWrapping;
    map.wrapT = THREE.RepeatWrapping;
    map.anisotropy = map === noise ? 1 : anisotropy;
    map.needsUpdate = true;
  }

  const mesh = readSeaFile(bytes);
  const { places, tide, water, sea, along, triangles, takes } = mesh;
  const from = firstWave(mesh);
  const uniforms = {
    seaFoam: { value: foam },
    seaNoise: { value: noise },
    seaRipples: { value: ripples },
    // The waves under way (writeWave), and how many of them have passed the still water's edge
    seaWaves: { value: new Float32Array(UNDER_WAY * WAVE_NUMBERS) },
    seaPassed: { value: 0 },
    seaSeconds: { value: 0 },
  };

  return {
    uniforms,
    attributes: {
      seaTide: new THREE.BufferAttribute(tide, 3),
      seaWater: new THREE.BufferAttribute(water, 4, true),
      isSea: new THREE.BufferAttribute(sea, 4, true),
      seaAlong: new THREE.BufferAttribute(along, 4, true),
    },
    /** Which vertices of the land these are: row and column, by turns */
    places,
    /** How far a wave gets in a second at one of these vertices, in metres east and north */
    wayAt(vertex: number) {
      const metres = Math.max(tide[vertex * 3], 0);
      const pace = metres > REACH[1] ? 0 : Math.sqrt(Math.min(6.37 + 0.06076 * metres, 0.6 * Math.max(metres, 0.2)));
      return [2, 3].map(i => (sea[vertex * 4 + i] / 127.5 - 1) * pace);
    },
    triangles,
    takes,
    setTime(seconds: number) {
      uniforms.seaPassed.value = writeWaves(seconds, from, uniforms.seaWaves.value);
      uniforms.seaSeconds.value = seconds % CLOCK;
    },
    dispose() {
      foam.dispose();
      noise.dispose();
      ripples.dispose();
    },
  };
}

/** For the land's vertex shader: `eye` and `place` are in its frame, `east` and `north` its directions there */
export const SEA_VERTEX_HEAD = `
  attribute vec3 seaTide;
  attribute vec4 seaWater;
  attribute vec4 isSea;
  attribute vec4 seaAlong;
  varying vec3 vTide;
  varying vec4 vWater;
  varying vec3 vToEye;
  varying vec2 vPlan;
  varying vec4 vSea;
  varying vec2 vAlong;`;

export const seaVertex = (turn: number, metersPerUnit: number) => `
        {
          vec2 east = vec2(${asFloat(Math.cos(turn))}, ${asFloat(-Math.sin(turn))});
          vec2 north = vec2(${asFloat(Math.sin(turn))}, ${asFloat(Math.cos(turn))});
          vPlan = ${asFloat(metersPerUnit)} * vec2(dot(place.xz, east), dot(place.xz, north));
          vec3 toEye = eye - place;
          vToEye = ${asFloat(metersPerUnit)} * vec3(dot(toEye.xz, east), dot(toEye.xz, north), -toEye.y);
          vTide = seaTide;
          vWater = vec4(pow(seaWater.rgb, vec3(2.2)), seaWater.a);
          vSea = vec4(isSea.xy, isSea.zw * 2.0 - 1.0);
          vAlong = 2.0 * seaAlong.xy;
        }`;

/**
 * For the pixel shader: movingSea() is the sea's colour there. Its still picture comes from `seaStill()`, which the land's
 * own shader defines before this: it is only asked for where it shows
 */
export const SEA_FRAGMENT_HEAD = `
  varying vec3 vTide;
  varying vec4 vWater;
  varying vec3 vToEye;
  varying vec2 vPlan;
  varying vec4 vSea;
  varying vec2 vAlong;
  uniform sampler2D seaFoam;
  uniform sampler2D seaNoise;
  uniform sampler2D seaRipples;
  uniform vec4 seaWaves[${3 * UNDER_WAY}];
  uniform float seaPassed;
  uniform float seaSeconds;

  // Four smooth fields in one reading, each with a spread of 1. 'coarse': 0 for all there is in it, 1 more for each halving
  vec4 seaField(vec2 at, float coarse) {
    return textureLod(seaNoise, at, coarse) * 6.0 - 3.0;
  }
  // Seconds a front still runs when it has this many metres to go: over the bars at the pace of shallow water, up the
  // beach as something thrown up a slope
  float seaToGo(float metres) {
    bool close = metres < 11.8;
    float root = sqrt(close ? 6.667 * max(metres, 0.0) : 6.37 + 0.06076 * metres);
    return close ? root : 32.92 * root - 78.763;
  }
  float seaLeft(float seconds) {
    if (seconds < 8.87) return 0.15 * seconds * max(seconds, 0.0);
    float root = (seconds - 8.87) / 32.92 + 2.662;
    return (root * root - 6.37) / 0.06076;
  }
  float seaPace(float left) {
    return sqrt(min(6.37 + 0.06076 * max(left, 0.0), 0.6 * max(left, 0.2)));
  }

  struct SeaWave {
    float age;     // seconds since its front passed here (below 0: it hasn't)
    float left;    // metres from here to where its run ends
    float run;     // seconds until its front gets there
    float broken;  // below 0: green, above: white
    int which;     // its place in seaWaves
  };
  bool isLittle(SeaWave wave) {
    return (wave.which & 1) == 1;
  }
  float seaSize(SeaWave wave) {
    return seaWaves[3 * wave.which + 1].w;
  }

  // What makes the waves differ along the shore: a few fields, of which each wave has a mix of its own
  vec4 seaWide, seaWider, seaFine, seaPieces, seaPatches, seaRag;
  // The same, put together for all waves: what of a wave's mix makes it late, reach less far, and break (close to the
  // shore, and out on the bars); and how far along the shore it is, as an angle's sine and cosine
  vec4 seaLate, seaShort, seaStrong, seaStrongFar;
  vec2 seaSwing;

  // A wave, for the point 'tide', once it is known how it breaks there
  SeaWave seaWave(int which, vec3 tide, float broken) {
    vec4 own = seaWaves[3 * which];
    vec4 made = seaWaves[3 * which + 1];
    SeaWave wave;
    wave.which = which;
    wave.broken = broken;
    // (up to a metre and a half onto the dry sand, and evenly so)
    float reach = 24.0 * (1.10 - made.w) + dot(seaShort, own);
    reach = 0.5 * (reach - 1.5 + sqrt((reach + 1.5) * (reach + 1.5) + 9.0));
    wave.left = tide.x - reach;
    wave.run = made.x + tide.z + dot(seaSwing, made.yz) + dot(seaLate, own);
    wave.age = wave.left > 0.0 ? seaToGo(wave.left) - wave.run : -1000.0;
    return wave;
  }

  // Share of the water under foam, this long after a broken front passed
  float seaCover(float age) {
    return 0.50 * exp(-age / 3.2) + 0.30 * exp(-age * age / 150.0) + 0.16 * exp(-age / 24.0);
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
  }

  // How high the wave stands: as much as the depth can carry (this far out), at the most
  float seaHeight(SeaWave wave, float metres) {
    return (0.08 + 0.0046 * clamp(metres, 0.0, 330.0)) * (0.35 + 0.75 * seaSize(wave)) * smoothstep(-1.0, 18.0, wave.left)
      * (isLittle(wave) ? 0.8 * smoothstep(-0.12, 0.10, wave.broken) : 1.0);
  }
  // Where on the wave's face the line of sight ends that would reach the water 'at' metres behind its crest (or before
  // it, below 0): metres from the crest, below 0 on the face. 'fall': how much that line falls in a metre
  float seaFace(float at, float height, float foot, float fall) {
    float start = min(at, 0.0);
    float x = start - foot;
    for (int i = 0; i < 4; i++) x = mix(x, min(start, -foot * sqrt(max(log(height / max((at - x) * fall, 1e-4)), 0.0))), 0.75);
    return x;
  }

  // What is the same for all of a pixel: the way the waves run there; the way to the eye, how much of it is against
  // theirs and how much it rises in a metre; how the metres along the shore grow, a metre east and a metre north from
  // here; and the pixel's size, on the water and along a crest that stands up
  vec2 seaWay, seaAcross, seaAlongShore, seaStepX, seaStepY;
  float seaFacing, seaDip, seaPixelAlong;

  // The water a wave has passed, with the foam it left. 'roller': how much of it is foam at the least
  vec3 seaFoamed(vec3 sea, SeaWave wave, float roller, vec3 tide, vec2 plan) {
    // (a green one leaves none)
    if (wave.broken < -0.12) return sea;
    vec4 own = seaWaves[3 * wave.which];
    vec2 random = seaWaves[3 * wave.which + 2].xy;
    float open = smoothstep(14.0, 40.0, tide.x);
    // Out on the bars the foam is thick, and stays white for longer: most where the wave breaks hardest
    float thick = smoothstep(45.0, 115.0, tide.x);
    float broken = smoothstep(-0.12, 0.12, wave.broken);
    float age = wave.age * (1.0 + 0.16 * seaPatches.x) * mix(1.2, mix(1.15, 0.42, smoothstep(0.0, 0.7, wave.broken)), thick);
    // It goes along with the wave for a second, then back with the water that runs off
    float drift = 0.8 * min(seaPace(tide.x), seaPace(wave.left)) * (1.0 - exp(-wave.age / 1.1)) - 0.55 * wave.age;
    float cover = broken * seaCover(age) * mix(0.40, 1.0, smoothstep(-1.0, 15.0, wave.left)) * mix(0.42, 1.0, smoothstep(30.0, 110.0, tide.x))
      * mix(exp(-wave.age / 6.0), 1.0, open);
    cover = clamp(cover + cover * (1.0 - cover) * (0.75 * dot(seaPatches, own.ywzx) + 0.45 * dot(seaPieces, own.xzwy)), 0.0, 1.0);
    vec2 lace = seaLace(plan - seaWay * drift + 97.0 * random, seaStepX, seaStepY, max(cover, roller), 0.42 + 0.13 * smoothstep(4.0, 14.0, wave.age));
    float fresh = exp(-age / mix(5.0, 9.0, thick));
    vec3 foam = mix(mix(vec3(0.64, 0.72, 0.78), vec3(0.76, 0.82, 0.87), thick), vec3(0.99, 1.0, 1.0), fresh) * (1.0 + 0.06 * lace.y);
    // (the air it beats into the water makes that milky)
    sea = mix(sea, vec3(0.47, 0.64, 0.72), mix(0.16, 0.36, thick) * open * broken * exp(-age / 6.0));
    return mix(sea, foam, lace.x * mix(0.84, 1.0, fresh));
  }

  // How much of a point is the roller of a wave whose front has got 'back' metres past it. That is all foam: a metre or
  // two of it by the shore, twelve far out; most where the wave breaks hardest, less and less towards the ends of a piece
  float seaRoller(SeaWave wave, float back, float metres, float pixel) {
    float white = smoothstep(-0.10, 0.22, wave.broken);
    float deep = (1.3 + 0.052 * clamp(metres, 0.0, 230.0)) * seaSize(wave) * max(0.1, 1.0 + 0.25 * seaPatches.z + 0.22 * seaRag.z)
      * mix(0.35, 1.0, smoothstep(-1.0, 15.0, wave.left)) * white * mix(0.6, 1.6, smoothstep(0.0, 0.7, wave.broken));
    return smoothstep(0.0, 0.4, white) * (1.0 - smoothstep(0.5 * deep, 1.3 * deep + pixel, back)) * min(1.0, 1.6 * deep / pixel)
      * (1.0 - smoothstep(1.2, 3.5, wave.age) * (1.0 - smoothstep(4.0, 14.0, wave.left)));
  }
  float seaBack(SeaWave wave) {
    return wave.age < 900.0 ? wave.left - seaLeft(wave.run) : 1e3;
  }

  // The sea with a wave standing on it, 'at' metres towards the shore from the point (below 0: that far out from it). The
  // line of sight to a point behind a crest ends on its face, if it doesn't pass over it; so does the one to a point close
  // before it, a little higher up than the point. 'lying': the water the wave is made of, as it lay there
  vec3 seaStanding(vec3 sea, vec3 lying, SeaWave wave, float at, vec3 tide, float pixel, float fall) {
    float height = seaHeight(wave, tide.x);
    if (height < 0.02 || at < -7.0 * height - 1.0) return sea;
    float up = max(at, 0.0) * fall;
    // How much of the wave's height a pixel sees at once, at least of this
    float grain = 0.5 * pixel * fall / height;
    if (up > height * (1.7 + 1.4 * grain)) return sea;
    vec4 random = seaWaves[3 * wave.which + 2];
    float white = smoothstep(-0.10, 0.22, wave.broken);
    // Where along the crest that is: that far from the point towards the eye. (On a slant through the noise, which else
    // would show its tile again and again)
    float along = tide.y + max(at, 0.0) / seaFacing * dot(seaAcross, seaAlongShore);
    vec4 rough = seaField(vec2(along / 14.0 + random.x, 0.271 * along / 14.0 + 0.13 * seaSeconds + random.y), max(0.0, log2(seaPixelAlong * 18.0)));
    vec4 rougher = seaDetail > 0.0
      ? seaDetail * seaField(vec2(along / 3.4 + random.z, 0.183 * along / 3.4 + 0.33 * seaSeconds), max(0.0, log2(seaPixelAlong * 75.0))) : vec4(0.0);
    height *= max(0.4, 1.0 + 0.15 * seaPatches.w + 0.10 * seaFine.z + white * (0.07 * rough.x + 0.035 * rougher.x) - 0.06 * (1.0 - white) * rough.x);
    // (a green wave leans, a broken one is a wall of foam)
    float foot = height * mix(3.6, 0.7, white);
    // (of a pixel larger than the face, the part that shows most of it, and as much as it covers)
    float x = seaFace(at > 0.0 ? at : min(at + 0.3 * pixel, 0.0), height, foot, fall);
    float share = at > 0.0 ? clamp((at - x) * fall / height, 0.0, 1.0) : exp(-x * x / (foot * foot));
    // (its top isn't an edge: the water behind it lies almost as high)
    float soft = max(0.22, 1.2 * grain);
    float hides = clamp((at + 1.6 * foot) / pixel, 0.0, 1.0) * (at > 0.0 ? 1.0 - smoothstep(-soft, soft, up / height - 1.0 + 0.2 * (1.0 - white)) : 1.0);
    // Green: the water as it lay there, foam and all. The steeper it stands the less sky it mirrors, for an eye that
    // looks along the water; and near its top the light comes through
    float steep = min(-2.33 * x / foot * share, 1.0) * smoothstep(0.03, 0.45, height) * mix(1.0, 0.3, smoothstep(0.25, 1.2, seaDip));
    float clear = smoothstep(35.0, 110.0, tide.x);
    vec3 green = lying * (1.0 - mix(vec3(0.34, 0.37, 0.42), vec3(0.33, 0.25, 0.26), clear) * steep);
    green += vec3(-0.01, 0.03, 0.02) * clear * smoothstep(0.55, 1.0, share) * hides * smoothstep(0.2, 0.7, height) * (1.0 - smoothstep(0.2, 0.8, seaDip));
    // White: foam that tumbles from the crest down, as far as it has broken, at most to the foot
    float blur = clamp(grain, 0.08, 0.6);
    float spilt = smoothstep(-blur, blur, share - 1.0 + mix(0.72 + 0.16 * rough.z, 0.90, smoothstep(25.0, 90.0, tide.x)) * white + 0.05 * rougher.z)
      * smoothstep(0.03, 0.06 + blur, share + 0.03 * rougher.x);
    float turning = seaDetail == 0.0 ? 0.0 : textureGrad(seaFoam, vec2(along, 1.6 * ((1.0 - share) * height - x) - 0.8 * seaSeconds + 40.0 * random.x) / 9.0,
      vec2(seaPixelAlong / 9.0, 0.0), vec2(0.0, 0.2 * pixel * fall)).b * 6.0 - 3.0;
    vec3 tumbling = vec3(0.98, 0.99, 1.0) * (0.95 + 0.015 * rough.y + 0.025 * turning + 0.05 * share);
    return mix(sea, mix(green, tumbling, spilt * smoothstep(0.02, 0.15, white)), hides);
  }

  // The sea at a point, 'pixel' metres of it the way the waves run. 'water': its colour without foam
  vec3 seaAt(vec3 tide, vec2 plan, float pixel, vec3 water) {
    // (what is worked out below for a point is what a front does from half a pixel before it on)
    tide.x += min(0.5 * pixel, 8.0);
    float fall = seaDip / seaFacing;
    float open = smoothstep(14.0, 40.0, tide.x);

    // How strong a wave must be to break here. Out on the bars it breaks over a hundred metres of its crest and more, closer
    // in by pieces of twenty; and the small ones do close to the shore only
    vec4 strong = mix(seaStrong, seaStrongFar, smoothstep(50.0, 160.0, tide.x));
    float need = 0.63 + 1.60 * (vWater.a - 0.5) + 0.7 * smoothstep(250.0, 420.0, tide.x) + 0.30 * smoothstep(18.0, 55.0, tide.x);
    float needLittle = need - 0.14 + 3.0 * smoothstep(75.0, 130.0, tide.x);

    // The wave that passed last, the two before it, and the next. (They can overtake each other)
    int first = int(seaPassed + (seaToGo(max(tide.x + 1.5, 0.0)) - tide.z + 6.0) * ${asFloat(2 / PERIOD)});
    bool hasLittle = tide.x <= 130.0;
    SeaWave now, before, older, next;
    now.age = 1000.0; before.age = 1000.0; older.age = 1000.0; next.age = -1000.0;
    for (int i = 0; i < 6; i++) {
      int which = clamp(first - i, 0, ${UNDER_WAY - 1});
      bool little = (which & 1) == 1;
      if (little && !hasLittle) continue;
      float broken = seaWaves[3 * which + 1].w + dot(strong, seaWaves[3 * which]) - (little ? needLittle : need);
      if (little && broken < -0.12) continue;
      SeaWave wave = seaWave(which, tide, broken);
      if (wave.age < 0.0) { if (wave.age > next.age) next = wave; }
      else if (wave.age < now.age) { older = before; before = now; now = wave; }
      else if (wave.age < before.age) { older = before; before = wave; }
      else if (wave.age < older.age) older = wave;
      // (one that has overtaken the last of these would hardly show)
      if (older.age < 900.0) break;
    }

    // What the ones before left
    vec3 sea = water;
    if (older.age < 30.0 && tide.x < 150.0) sea = seaFoamed(sea, older, 0.0, tide, plan);
    float backBefore = seaBack(before);
    if (before.age < 900.0) sea = seaFoamed(sea, before, seaRoller(before, backBefore, tide.x, pixel), tide, plan);
    vec3 unstirred = sea;

    // The front that passed last, and its foam
    bool passed = now.age < 900.0;
    float back = seaBack(now);
    if (passed) {
      // (where it stands up, its foot is the edge)
      float edge = clamp((back + 1.1 * seaHeight(now, tide.x) * smoothstep(-0.10, 0.05, now.broken)) / pixel, 0.0, 1.0);
      // (up the beach its water is a sheet, full of sand)
      vec3 behind = mix(sea, vec3(0.235, 0.235, 0.30), 0.55 * (1.0 - open) * exp(-now.age / 4.5) * smoothstep(0.0, 2.0, now.left));
      behind = seaFoamed(behind, now, seaRoller(now, back, tide.x, pixel), tide, plan);
      sea = mix(sea, behind, edge);
    }

    // The waves stand up from the water: the next one, over a point close before it, and then those that hide the point,
    // the nearest to the eye last
    if (next.age > -900.0) sea = seaStanding(sea, sea, next, max(next.age, -60.0) * min(seaPace(tide.x), seaPace(next.left)), tide, pixel, fall);
    if (passed) sea = seaStanding(sea, unstirred, now, back, tide, pixel, fall);
    if (before.age < 900.0) sea = seaStanding(sea, water, before, backBefore, tide, pixel, fall);
    return sea;
  }

  vec3 movingSea() {
    vec3 tide = vTide;
    vec3 tideX = dFdx(tide), tideY = dFdy(tide);
    seaStepX = dFdx(vPlan);
    seaStepY = dFdy(vPlan);
    if (tide.x > ${asFloat(REACH[1])}) return seaStill();

    seaWay = normalize(vSea.zw);
    vec2 crest = vec2(-seaWay.y, seaWay.x);
    float level = max(length(vToEye.xy), 1e-3);
    seaAcross = vToEye.xy / level;
    seaDip = vToEye.z / level;
    seaFacing = max(dot(seaAcross, seaWay), 0.04);
    seaPixelAlong = length(seaStepX) / max(seaFacing, 0.25);
    seaAlongShore = vAlong;

    seaWide = seaField(vec2(tide.y / 760.0, tide.x / 1300.0), 0.0);
    seaWider = seaField(vec2(tide.y / 760.0 + 0.37, tide.x / 1300.0 + 0.61), 0.0);
    seaFine = seaField(vec2(tide.y / 420.0, tide.x / 420.0), 0.0);
    seaRag = seaField(vec2(tide.y / 31.0, tide.x / 60.0), max(0.0, log2(seaPixelAlong * 8.0)));
    seaPieces = seaField(vec2(tide.y / 210.0 + 0.19, tide.x / 330.0 + 0.43), 0.0);
    seaPatches = seaField(vec2(tide.y / 150.0, tide.x / 74.0), 0.0);
    seaLate = 0.45 * seaWide + 0.20 * seaFine.yzwx + 0.05 * seaRag.wxyz + 0.22 * seaPieces.zyxw;
    seaShort = 3.5 * seaWider.zwxy + 1.1 * seaFine.wxyz + 0.25 * seaRag;
    seaStrong = 0.16 * seaWider + 0.24 * seaFine.zwxy + 0.34 * seaPieces.wzyx;
    seaStrongFar = 0.34 * seaWider + 0.17 * seaFine.zwxy + 0.08 * seaPieces.wzyx;
    seaSwing = vec2(sin(tide.y / 105.0), cos(tide.y / 105.0));

    // The water. By the edge and out past the waves the picture itself, where no foam lies still on it; between, that
    // picture's water, with ripples that move: small waves that run to the shore, and the wind's across them
    float own = vSea.y * max(1.0 - smoothstep(10.0, 26.0, tide.x), smoothstep(${asFloat(REACH[0] - 60)}, ${asFloat(REACH[0] + 40)}, tide.x));
    vec2 shore = texture2D(seaRipples, vec2(tide.y / 23.0, tide.x / 15.0 + 0.055 * seaSeconds)).rg - 0.5;
    vec2 wind = texture2D(seaRipples, vPlan / 31.0 + vec2(0.012, 0.027) * seaSeconds).rg - 0.5;
    // (for an eye that looks along the water, the small ones hide behind the larger)
    vec2 turnedPlan = vec2(vPlan.x * 0.8 - vPlan.y * 0.6, vPlan.x * 0.6 + vPlan.y * 0.8);
    float shallow = 1.0 - smoothstep(0.06, 0.2, seaDip);
    vec2 fine = mix(texture2D(seaRipples, turnedPlan / 6.1 + vec2(-0.03, 0.09) * seaSeconds).rg,
      texture2D(seaRipples, turnedPlan / 47.0 + vec2(-0.008, 0.024) * seaSeconds).rg, shallow) - 0.5;
    float choppy = (0.9 * dot(crest, seaAcross) * shore.x + 1.0 * seaFacing * shore.y + 0.8 * dot(wind, seaAcross) + (0.8 + 0.3 * shallow) * dot(fine, seaAcross))
      * (1.0 + 0.25 * seaFine.w);
    choppy *= smoothstep(6.0, 34.0, tide.x) * mix(1.4, 2.2, smoothstep(90.0, 190.0, tide.x)) / (0.7 + 1.3 * seaDip);
    // (their bright sides mirror the pale sky over the horizon)
    vec3 water = vWater.rgb * exp2(choppy > 0.0 ? choppy : 0.75 * choppy) * mix(vec3(1.0), vec3(1.10, 1.0, 0.92), clamp(1.6 * choppy, 0.0, 1.0));
    // (all of it is that picture at the shore's edge, and far out)
    float fades = 1.0 - vSea.x * (1.0 - smoothstep(${asFloat(REACH[0])}, ${asFloat(REACH[1])}, tide.x));
    vec3 still = own > 0.0 || fades > 0.002 ? seaStill() : vec3(0.0);
    water = mix(water, still, own);

    // Towards the horizon a pixel is many metres of sea: what it shows is worked out for a few points of it, or thin lines
    // of foam would blink there. (Those are few pixels)
    float pace = seaPace(tide.x);
    float pixel = max(abs(tideX.x - pace * tideX.z) + abs(tideY.x - pace * tideY.z), 0.01);
    float points = clamp(ceil(pixel / 5.0), 1.0, 3.0);
    seaDetail = 1.0 - smoothstep(3.0, 5.0, pixel);
    vec3 sea = vec3(0.0);
    for (float i = 0.5; i < points; i++) {
      float shift = i / points - 0.5;
      sea += seaAt(tide + shift * tideY, vPlan + shift * seaStepY, pixel / points, water);
    }
    return mix(sea / points, still, fades);
  }`;

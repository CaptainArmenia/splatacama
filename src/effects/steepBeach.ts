import * as THREE from 'three';
import { asFloat, CLOCK, fourRandom, loadBytes, loadSeaTiles, type MovingSea, readSeaFile, SEA_PARTS, seaAttributes } from '@/effects/seaParts';
import { loadPicture } from '@/utils/picture';

/**
 * The waves of a cove that ends on a steep beach of gravel, moving in the land's own picture (photoLand.ts). It is another
 * sea than a flat beach's (movingSea.ts). No lines of surf follow each other over sandbars: one wave at a time comes in
 * green, stands up at the foot of the beach and breaks there, nearly at once all along. It runs up the gravel for some five
 * seconds, its foam opens and is gone soon after, the water runs back and leaves the stones bare and shining, and the next
 * one is there. All that as measured on the site's own photos, which the drone took a few seconds apart.
 *
 * What a wave uncovers and what lies under its foam are pictures too, put together from those photos: the wet gravel, and
 * the water without foam (the pipeline's tools/moving_sea/beach_pictures.py).
 */

/** What the pipeline measured on the site's photos, at the start of its file */
export type BeachFacts = {
  /**
   * Seconds between waves. `slow`: with t seconds to go a front still has slow x t x t metres to run, on its last `from`
   * metres; farther out its pace is that of water that gets deeper, the root of pace[0] + pace[1] x metres. `reach`:
   * between these distances the waves pass into the still picture. `mean_run`: how far a usual one runs up
   */
  waves: { period: number; slow: number; from: number; pace: number[]; mean_run: number; reach: number[] };
  /**
   * The two pictures in one: metres along the beach from its left edge to its right one, and metres seaward from where
   * most waves end, of the first and the last row of each. `rows`: of the bare gravel, of the gap, and of the water
   */
  picture: { along: number[]; bare: number[]; water: number[]; rows: number[] };
};

// The waves' numbers start again after this many
export const BEACH_WAVES = 512;
// Under way at once, at the most: the last three that have run out, and those between the beach and where they fade
export const BEACH_UNDER_WAY = 9;
// What the shader is told of each (writeWave)
export const BEACH_WAVE_NUMBERS = 12;
// The first of them, counted from the one that ends its run now
const FROM = -3;

/**
 * What makes a wave what it is: BEACH_WAVE_NUMBERS numbers for the shader (seaWaves). `due`: seconds from now to the end of
 * its run
 */
function writeWave(id: number, due: number, to: Float32Array, at: number) {
  const random = fourRandom(id + 7);
  // They come in sets of seven or so: a few large ones after each other, and then hardly any
  const size = THREE.MathUtils.clamp(0.90 + 0.20 * Math.sin(id * 0.8976) + 0.36 * (random[0] - 0.5), 0.55, 1.25);
  // When it comes; its size; how much later at one end of the beach than at the other (seconds a metre)
  to[at] = due + 2.4 * (random[1] - 0.5);
  to[at + 1] = size;
  to[at + 2] = 0.022 * (random[2] - 0.5);
  to[at + 3] = 0;
  // Where it ends: that much of the way down to where waves break, or of the way up to where the largest end. And where it
  // breaks, the larger the farther out
  to[at + 4] = 0.9 * Math.max(1 - size, 0);
  to[at + 5] = 4 * Math.max(size - 1, 0);
  to[at + 6] = 0.58 + 0.43 * size;
  to[at + 7] = 0;
  for (let i = 0; i < 4; i++) to[at + 8 + i] = random[i];
}

/** Writes the waves under way at a time (seaWaves), and returns which of them ends its run now, as a place in that list */
export function writeBeachWaves(seconds: number, period: number, to: Float32Array) {
  const periods = seconds / period;
  const whole = Math.floor(periods);
  for (let i = 0; i < BEACH_UNDER_WAY; i++) {
    const n = FROM + i;
    writeWave((((whole + n) % BEACH_WAVES) + BEACH_WAVES) % BEACH_WAVES, (n - (periods - whole)) * period, to, i * BEACH_WAVE_NUMBERS);
  }
  return periods - whole - FROM;
}

/** The site's file: a 0, how many bytes its facts take, those (as JSON), and then the sea as on a flat beach */
export function readBeachFile(bytes: ArrayBuffer) {
  const [mark, length] = new Uint32Array(bytes, 0, 2);
  if (mark !== 0) throw new Error('This is the sea of a flat beach');
  const facts: BeachFacts = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 8, length)));
  return { facts, mesh: readSeaFile(bytes, 8 + length) };
}

export async function loadSteepBeach(file: string, picture: string, anisotropy: number): Promise<MovingSea> {
  const [bytes, tiles, beach] = await Promise.all([loadBytes(file), loadSeaTiles(anisotropy), loadPicture(picture)]);
  beach.colorSpace = THREE.SRGBColorSpace;
  beach.anisotropy = anisotropy;
  // (past its ends, where the beach goes on for a few metres to the rocks, it is itself turned over)
  beach.wrapS = THREE.MirroredRepeatWrapping;
  beach.needsUpdate = true;
  const { facts, mesh } = readBeachFile(bytes);
  const { waves } = facts;
  const { places, tide, sea, triangles, takes } = mesh;
  const uniforms = {
    ...tiles.uniforms,
    seaBeach: { value: beach },
    seaWaves: { value: new Float32Array(BEACH_UNDER_WAY * BEACH_WAVE_NUMBERS) },
    seaPassed: { value: 0 },
    seaSeconds: { value: 0 },
  };
  return {
    uniforms,
    attributes: {
      ...seaAttributes(mesh),
      seaClear: new THREE.BufferAttribute(new Uint8Array(mesh.along.buffer, mesh.along.byteOffset, mesh.along.length), 4, true),
    },
    places,
    wayAt(vertex: number) {
      const metres = Math.max(tide[vertex * 3], 0);
      const pace = metres > waves.reach[1] ? 0
        : metres < waves.from ? 2 * Math.sqrt(waves.slow * Math.max(metres, 0.2)) : Math.sqrt(waves.pace[0] + waves.pace[1] * metres);
      return [2, 3].map(i => (sea[vertex * 4 + i] / 127.5 - 1) * pace);
    },
    triangles,
    takes,
    shader: { vertexHead: VERTEX_HEAD, vertex, fragmentHead: fragmentHead(facts) },
    setTime(seconds: number) {
      uniforms.seaPassed.value = writeBeachWaves(seconds, waves.period, uniforms.seaWaves.value);
      uniforms.seaSeconds.value = seconds % CLOCK;
    },
    dispose() {
      tiles.dispose();
      beach.dispose();
    },
  };
}

const VERTEX_HEAD = `
  attribute vec3 seaTide;
  attribute vec4 seaWater;
  attribute vec4 isSea;
  attribute vec4 seaClear;
  varying vec3 vTide;
  varying vec4 vBeach;
  varying vec3 vToEye;
  varying vec2 vPlan;
  varying vec4 vSea;
  varying vec4 vClear;`;

// (`east` and `north` are its directions in the land's frame)
const vertex = (turn: number, metersPerUnit: number) => `
        {
          vec2 east = vec2(${asFloat(Math.cos(turn))}, ${asFloat(-Math.sin(turn))});
          vec2 north = vec2(${asFloat(Math.sin(turn))}, ${asFloat(Math.cos(turn))});
          vPlan = ${asFloat(metersPerUnit)} * vec2(dot(place.xz, east), dot(place.xz, north));
          vec3 toEye = eye - place;
          vToEye = ${asFloat(metersPerUnit)} * vec3(dot(toEye.xz, east), dot(toEye.xz, north), -toEye.y);
          vTide = seaTide;
          vBeach = seaWater * vec4(12.75, 6.375, 25.5, 1.0);
          vSea = vec4(isSea.xy, isSea.zw * 2.0 - 1.0);
          vClear = vec4(pow(seaClear.rgb, vec3(2.2)), seaClear.a);
        }`;

const fragmentHead = ({ waves, picture }: BeachFacts) => {
  const { slow, from, pace: [still, deeper], period, reach } = waves;
  const seconds = Math.sqrt(from / slow);
  const root = Math.sqrt(still + deeper * from);
  // How long a usual wave takes from where it breaks to where it ends
  const seconds6 = Math.sqrt(waves.mean_run / slow);
  const { along, bare, water, rows } = picture;
  const all = rows[0] + rows[1] + rows[2];
  // Rows in a metre, and which row 0 metres is
  const scales = [bare, water].map(([a, b], i) => rows[i * 2] / (b - a));
  const zeros = [-bare[0] * scales[0], rows[0] + rows[1] - water[0] * scales[1]];
  return `
  varying vec3 vTide;   // metres seaward from where most waves end, metres along the beach, seconds a wave ends later there
  varying vec4 vBeach;  // metres from there out to where they break, and up to where the largest end; metres to a rock; how much beach there is
  varying vec3 vToEye;
  varying vec2 vPlan;
  varying vec4 vSea;
  varying vec4 vClear;  // the water's colour there without foam, and how much of the foam in the land's picture stays between waves
  uniform sampler2D seaBeach;
  uniform vec4 seaWaves[${3 * BEACH_UNDER_WAY}];
  uniform float seaPassed;
  uniform float seaSeconds;

${SEA_PARTS}

  // Seconds a front still runs when it has this many metres to go
  float seaToGo(float metres) {
    return metres < ${asFloat(from)} ? sqrt(max(metres, 0.0) * ${asFloat(1 / slow)})
      : ${asFloat(seconds)} + ${asFloat(2 / deeper)} * (sqrt(${asFloat(still)} + ${asFloat(deeper)} * metres) - ${asFloat(root)});
  }
  float seaLeft(float seconds) {
    if (seconds < ${asFloat(seconds)}) return ${asFloat(slow)} * seconds * max(seconds, 0.0);
    float root = (seconds - ${asFloat(seconds)}) * ${asFloat(deeper / 2)} + ${asFloat(root)};
    return (root * root - ${asFloat(still)}) * ${asFloat(1 / deeper)};
  }
  float seaPace(float left) {
    return left < ${asFloat(from)} ? 2.0 * sqrt(${asFloat(slow)} * max(left, 0.0)) : sqrt(${asFloat(still)} + ${asFloat(deeper)} * left);
  }

  struct SeaWave {
    float left;    // metres from here to where its run ends
    float run;     // seconds until its front gets there (below 0: since then)
    float age;     // seconds since its front passed here (below 0: until it does)
    float back;    // metres its front has got past here
    float breaks;  // metres from here out to where it breaks (below 0: it has done so farther in)
    float size;
    int which;
  };

  // What is the same for all of a pixel: the way the waves run; how much of the way to the eye is against that, how much
  // of it is along the beach, and how much it rises in a metre; the pixel's size on the ground, and its width across that way
  vec2 seaWay, seaStepX, seaStepY;
  float seaFacing, seaAside, seaDip, seaAcross;
  // What is ragged along the beach: over a metre or two, and over less than half a metre
  vec4 seaRag, seaFine;

  // A wave, for the point 'tide'
  SeaWave seaWave(int which, vec3 tide) {
    vec4 comes = seaWaves[3 * which], made = seaWaves[3 * which + 1], random = seaWaves[3 * which + 2];
    // Its own way of being late, short and early to break along the beach, in pieces of 3 to 12 metres
    vec4 own = seaField(vec2(tide.y / 95.0 + random.x, random.y + tide.x / 900.0), 0.0);
    float ragged = 0.05 * seaRag.x * (0.4 + abs(own.w)) + 0.025 * seaFine.x;
    float end = vBeach.x * made.x - vBeach.y * made.y + (0.10 + 0.035 * vBeach.x) * own.y + ragged;
    SeaWave wave;
    wave.which = which;
    wave.size = comes.y;
    wave.left = tide.x - end;
    float breaks = max(vBeach.x * made.z, end + 0.6);
    wave.breaks = breaks * (1.0 + 0.12 * clamp(1.4 * own.z, -1.4, 1.2)) + 0.16 * seaRag.y + 0.05 * seaFine.y - tide.x;
    // (it breaks all along at about the same time, and where it runs farther up it takes longer to)
    wave.run = comes.x + comes.z * (tide.y - 40.0) + 0.17 * own.x + (seaToGo(breaks - end) - ${asFloat(seconds6)}) * (1.0 - smoothstep(9.0, 45.0, tide.x));
    wave.age = wave.left > 0.0 ? seaToGo(wave.left) - wave.run : -1000.0;
    wave.back = wave.left - seaLeft(wave.run);
    return wave;
  }
  // Metres from where it breaks to where it ends
  float seaRun(SeaWave wave) {
    return wave.breaks + wave.left;
  }

  // The beach's own pictures, this far along it and seaward: the wet gravel, or the water
  vec3 seaGravel(vec2 at, vec2 stepX, vec2 stepY) {
    vec2 scale = vec2(${asFloat(1 / (along[1] - along[0]))}, ${asFloat(scales[0] / all)});
    vec2 on = vec2((at.x - ${asFloat(along[0])}) * scale.x, clamp((${asFloat(zeros[0])} + at.y * ${asFloat(scales[0])}) / ${asFloat(all)}, ${asFloat(1 / all)}, ${asFloat((rows[0] - 1) / all)}));
    return textureGrad(seaBeach, on, stepX * scale, stepY * scale).rgb;
  }
  vec3 seaClear(vec2 at, vec2 stepX, vec2 stepY) {
    vec2 scale = vec2(${asFloat(1 / (along[1] - along[0]))}, ${asFloat(scales[1] / all)});
    // (above its first row it is that picture turned over)
    float metres = ${asFloat(water[0])} + abs(at.y - ${asFloat(water[0])});
    vec2 on = vec2((at.x - ${asFloat(along[0])}) * scale.x, clamp((${asFloat(zeros[1])} + metres * ${asFloat(scales[1])}) / ${asFloat(all)}, ${asFloat((rows[0] + rows[1] + 1) / all)}, ${asFloat(1 - 1 / all)}));
    return textureGrad(seaBeach, on, stepX * scale, stepY * scale).rgb;
  }

  // Two of one picture in one: each drifts, fades out, and starts again while the other is there. Half of each at once is
  // paler than either, so what they are off its even colour counts for more then
  vec3 seaTwo(vec3 one, vec3 two, vec3 even, float second) {
    float first = 1.0 - second;
    return max(even + (first * (one - even) + second * (two - even)) / sqrt(first * first + second * second), 0.0);
  }

  // How high a wave stands now, and how much of the way from where it breaks to its end it has done (below 0: it hasn't
  // broken, that many times this way before): it rises to where it breaks and sinks as it runs up
  vec2 seaHeight(SeaWave wave) {
    float run = seaRun(wave);
    float done = 1.0 - seaLeft(wave.run) / run;
    float high = (0.11 + 0.050 * run) * wave.size;
    return vec2(high * (done < 0.0 ? 0.25 + 0.75 * exp(done * run / 4.5) : 1.0 - 0.94 * smoothstep(0.0, 0.7, done)), done);
  }

  // Where on its face the line of sight ends that would reach the water 'at' metres behind its crest (or before it, below 0):
  // metres from the crest, below 0 on the face. 'fall': how much that line falls in a metre
  float seaMeets(float at, float height, float foot, float fall) {
    float low = at - height / fall, high = min(at, 0.0), narrow = 1.0 / (foot * foot);
    float x = 0.5 * (low + high);
    for (int i = 0; i < 4; i++) {
      float stands = height * exp(-x * x * narrow);
      x = clamp(x + ((at - x) * fall - stands) / (fall - 2.0 * x * narrow * stands), low, high);
    }
    return x;
  }

  // The sea with a wave standing on it, for a point before its crest or behind it. The line of sight to a point behind it
  // ends on its face, if it doesn't pass over it; and what lies before it, if it is wet, mirrors that face. ('beach':
  // seaOnBeach there. The foam behind a wave doesn't show through it)
  vec3 seaStanding(vec3 sea, SeaWave wave, vec3 tide, float pixel, vec4 beach) {
    vec2 stands = seaHeight(wave);
    if (stands.x < 0.03 || wave.back > 3.5 * stands.x * max(seaFacing, 0.35) / seaDip || wave.back < -4.0 * stands.x * (1.0 + 1.0 / max(seaDip, 0.2)) - pixel) return sea;
    // Its crest is ahead in some places and behind in others: which way it faces here
    float turns = (seaWave(wave.which, vec3(tide.x, tide.y + 1.5, tide.z)).back - wave.back) / 1.5;
    float l = sqrt(1.0 + turns * turns);
    float facing = max((seaFacing - turns * seaAside) / l, 0.12), aside = (seaAside + turns * seaFacing) / l;
    float at = wave.back / l, fall = seaDip / facing;
    // (what the eye sees at a point behind it is the wave some way nearer to it, and so farther along)
    float crest = tide.y + max(at, 0.0) / facing * aside;
    if (at > 0.0) stands = seaHeight(seaWave(wave.which, vec3(tide.x, crest, tide.z)));
    float height = stands.x;
    float white = smoothstep(0.0, 0.18, stands.y);
    float close = stands.y < 0.0 ? exp(stands.y * seaRun(wave) / 3.5) : 1.0;
    // (its crest falls on its foot, and it is steeper from then on)
    float foot = height * mix(mix(8.0, 2.1, close), 1.1, smoothstep(0.0, 0.25, stands.y));
    float up = max(at, 0.0) * fall;
    float grain = 0.5 * pixel * fall / height;
    if (up > height * (2.0 + 1.4 * grain)) return sea;
    vec4 random = seaWaves[3 * wave.which + 2];
    // How far apart on its face two pixels beside each other are
    float along = seaAcross / facing;
    // (where it breaks its top is ragged, and splashes)
    vec4 rough = seaField(vec2(crest / 9.0 + random.x, 0.21 * crest / 9.0 + 0.16 * seaSeconds + random.y), max(0.0, log2(along * 28.0)));
    vec4 rougher = seaField(vec2(crest / 2.6 + random.z, 0.17 * crest / 2.6 + 0.40 * seaSeconds), max(0.0, log2(along * 98.0)));
    height *= max(0.3, 1.0 + 0.05 * rough.y + white * (0.12 * rough.x + 0.06 * rougher.x));
    float x = seaMeets(at > 0.0 ? at : min(at + 0.3 * pixel, 0.0), height, foot, fall);
    float share = at > 0.0 ? clamp((at - x) * fall / height, 0.0, 1.0) : exp(-x * x / (foot * foot));
    float soft = max(mix(0.22, 0.12, white), 1.2 * grain);
    float hides = clamp((at + 1.7 * foot) / pixel, 0.0, 1.0) * (at > 0.0 ? 1.0 - smoothstep(-soft, soft, up / height - 1.0 + 0.2 * (1.0 - white)) : 1.0);
    // Its image on the wet beach before it, broken by the ripples there
    float under = max(-at - 0.8 * foot, 0.0) * fall / height;
    float image = beach.a * smoothstep(0.0, -0.4 * foot, at) * (1.0 - smoothstep(0.55, 1.15, under + 0.12 * rough.z)) * (0.04 + 0.90 * pow(1.0 - seaDip / sqrt(1.0 + seaDip * seaDip), 5.0));
    sea = mix(sea, mix(vec3(0.04, 0.09, 0.10), vec3(0.85, 0.88, 0.92), smoothstep(-0.2, 0.3, under - 1.0 + 4.6 * stands.y)), clamp(image * (1.0 + 0.5 * rougher.z), 0.0, 1.0));
    // Green: its face is steep and mirrors the high sky, not the pale one over the horizon
    float steep = clamp(-2.33 * x / foot * share, 0.0, 1.0) * close;
    vec3 green = mix(at > 0.0 ? beach.rgb : sea, vec3(0.026, 0.066, 0.076) * (1.0 + 0.16 * rougher.y), 0.86 * steep);
    // As it topples, foam spills from its crest down and covers it. (Its pattern lies on the face, and tumbles down it)
    vec2 on = vec2(tide.y + (at - x) / facing * aside, 1.5 * (1.0 - share) * height - x - 0.9 * seaSeconds) + 97.0 * random.xy;
    float grows = max(along, seaAcross);
    vec4 lumps = seaField(on / 8.0, max(0.0, log2(grows * 32.0)));
    float spilt = smoothstep(-0.22, 0.22, share - 1.0 + 4.6 * stands.y + 0.13 * lumps.x + 0.07 * rough.x);
    vec2 lace = seaLace(on / 0.5, vec2(along, 0.0) / 0.5, vec2(0.0, max(seaAcross, 0.5 * along)) / 0.5, spilt, 0.35);
    vec3 foam = vec3(0.94, 0.96, 0.98) * min(0.82 + 0.16 * share + 0.05 * lace.y + 0.05 * lumps.y, 1.03);
    // (before that the sun glitters along its top)
    green = mix(green, vec3(0.95), close * (1.0 - white) * smoothstep(1.1, 1.9, lace.y) * smoothstep(0.35, 0.9, share));
    return mix(sea, mix(green, foam, lace.x), hides);
  }

  // The land's own picture was taken with foam in it: at the foot of the rocks, and where waves break at the cove's mouth.
  // It comes with each wave and is gone before the next, but for what the photos show to stay
  vec3 seaWhites(vec3 water, SeaWave now, bool passed, float out_, float pixel) {
    const vec3 light = vec3(0.2126, 0.7152, 0.0722);
    float even = dot(vClear.rgb, light);
    float white = smoothstep(1.35 * even + 0.03, 2.1 * even + 0.08, dot(water, light));
    if (white <= 0.0) return water;
    float shown = vClear.a;
    vec4 patches = seaField(vPlan / 11.0 + (passed ? seaWaves[3 * now.which + 2].xy : vec2(0.0)), max(0.0, log2(pixel * 23.0)));
    if (passed) {
      float lasts = mix(4.0, 7.0, smoothstep(100.0, 170.0, out_)) * (1.0 + 0.2 * patches.y);
      shown += (1.0 - shown) * smoothstep(0.0, 0.8, now.age) * exp(-pow(max(now.age, 0.0) / lasts, 1.5)) * min(1.15 * now.size, 1.0);
    }
    shown = clamp(shown + 1.8 * shown * (1.0 - shown) * patches.x, 0.0, 1.0);
    return mix(water, vClear.rgb * (1.1 + 0.16 * patches.z + 0.10 * patches.w), white * (1.0 - shown));
  }

  // The wash round a rock: white as the wave gets there, then it opens and is gone
  vec3 seaWashed(vec3 sea, SeaWave now, vec3 tide, float pixel) {
    float reaches = 0.4 + 1.4 * now.size, rock = vBeach.z;
    if (rock > reaches + 1.0 || now.age > 9.0) return sea;
    vec4 random = seaWaves[3 * now.which + 2];
    vec4 rough = seaField(vPlan / 6.5 + random.zw, max(0.0, log2(pixel * 40.0)));
    float cover = exp(-pow(max(now.age, 0.0) / 2.4, 1.4)) * smoothstep(0.0, 0.35, now.age) * (1.0 - smoothstep(0.35 * reaches, reaches, rock + 0.55 * rough.x));
    vec2 lace = seaLace((vPlan + 97.0 * random.xy) / 0.5, seaStepX / 0.5, seaStepY / 0.5, clamp(cover * (1.0 + 0.3 * rough.y), 0.0, 1.0), 0.42);
    return mix(sea, vec3(0.88, 0.91, 0.94) * (1.0 + 0.07 * lace.y), lace.x);
  }

  // The foam a wave has left at a point, on the water there
  vec3 seaFoamed(vec3 sea, SeaWave wave, vec3 tide, vec2 stepX, vec2 stepY, float pixel) {
    float since = max(-wave.run, 0.0), age = wave.age;
    // It goes up with the wave, slower than its front, and back down with the water
    float drift = 0.85 * seaPace(wave.left) * (1.0 - exp(-age / 1.1)) - 0.20 * since * since;
    float broken = smoothstep(-0.5, 0.5, wave.breaks - drift);
    if (broken <= 0.0) return sea;
    vec4 random = seaWaves[3 * wave.which + 2];
    vec2 from = vec2(tide.y, tide.x + drift);
    vec4 patches = seaField(from / vec2(26.0, 17.0) + random.zw, 0.0);
    float lasts = clamp(2.6 * wave.size * wave.size * sqrt(seaRun(wave) / 7.5), 1.1, 4.2) * (1.0 + 0.16 * patches.z);
    float cover = 0.93 * exp(-pow(max(age, 0.0) / lasts, 1.7)) + 0.07 * exp(-age / 5.0);
    cover += cover * (1.0 - cover) * (0.9 * patches.x + 0.5 * patches.y);
    // Most of it is where the wave fell. The sheet that runs on up the beach carries less, behind a white edge
    float edge = wave.run > 0.0 ? wave.back : wave.left;
    cover *= mix(mix(0.50, 1.0, exp(-edge * edge / 0.45)), 1.0, 1.0 - smoothstep(1.8, 4.2, wave.breaks - drift + 0.7 * patches.y));
    // Where it stopped, a thin white line stays for a moment
    cover = max(cover, 0.8 * exp(-since / 1.1) * (1.0 - smoothstep(0.10, 0.32, wave.left)));
    // (its front is ragged)
    cover *= mix(0.35, 1.0, smoothstep(0.0, max(0.12, pixel), (wave.run > 0.0 ? wave.back : wave.left) + 0.5 * pixel));
    vec2 lace = seaLace((from + 97.0 * random.xy) / 0.55, stepX / 0.55, stepY / 0.55, clamp(cover * broken, 0.0, 1.0), 0.42);
    float fresh = exp(-age / 3.0);
    sea = mix(sea, vec3(0.30, 0.46, 0.56), 0.35 * broken * exp(-age / 1.8));
    return mix(sea, mix(vec3(0.62, 0.71, 0.78), vec3(0.93, 0.95, 0.97), fresh) * (1.0 + 0.07 * lace.y + 0.04 * patches.w), lace.x * mix(0.85, 1.0, fresh));
  }

  // The beach at a point: bare, or under the water a wave has brought there. And how much it mirrors
  vec4 seaOnBeach(vec3 tide, vec3 water, SeaWave now, bool passed, vec2 stepX, vec2 stepY, float pixel) {
    // Down here the water never quite leaves it
    float foot = 0.92 * vBeach.x + 0.10 * seaRag.z + 0.05 * seaFine.z;
    if (tide.x > foot + 2.0) return vec4(water, 0.8);
    vec3 gravel = seaGravel(vec2(tide.y, tide.x), stepX, stepY);
    float up = smoothstep(-vBeach.y - 1.1, -vBeach.y - 0.3, tide.x);
    if (up < 1.0) gravel = mix(seaStill(), gravel, up);
    // The sky over it, in what water is on it: more of it the lower the eye
    vec4 lies = seaField(vec2(tide.y / 38.0, tide.x / 10.0), 0.0);
    vec3 shining = gravel * mix(vec3(1.10, 1.58, 2.15), vec3(0.98, 1.22, 1.50), smoothstep(0.15, 0.9, seaDip));
    if (!passed) return vec4(mix(gravel, water, smoothstep(0.0, 1.2, tide.x - foot)), 0.5);
    float since = max(-now.run, 0.0), end = tide.x - now.left;
    float edge = now.run > 0.0 ? seaLeft(now.run) : min(0.22 * since * since, foot - end);
    float depth = now.left - edge;
    // Over the gravel it is a sheet, that gets thinner as it runs off. (Behind a wave that has only just broken it is deep)
    float film = max(smoothstep(0.0, 1.6, depth), now.run > 0.0 ? smoothstep(foot - 1.8, foot, end + edge) : 0.0) * mix(0.75 * exp(-since / 3.0), 1.0, smoothstep(foot - 2.5, foot + 0.6, tide.x));
    // What it uncovered shines, first all of it and then where some of it lies in the hollows
    float bared = since - sqrt(now.left / 0.22);
    float shines = smoothstep(-0.35, 0.5, 0.9 - bared / 2.6 + 0.32 * lies.x + 0.18 * lies.y);
    return vec4(mix(mix(gravel, shining, depth < 0.0 ? shines : 1.0), water, film), depth < 0.0 ? max(0.8 * shines, 0.8 * film) : 0.9);
  }

  vec3 movingSea() {
    vec3 tide = vTide;
    vec3 tideX = dFdx(tide), tideY = dFdy(tide);
    seaStepX = dFdx(vPlan);
    seaStepY = dFdy(vPlan);
    vec2 stepX = tideX.yx, stepY = tideY.yx;
    if (tide.x > ${asFloat(reach[1])}) return seaStill();
    seaWay = normalize(vSea.zw);
    float level = max(length(vToEye.xy), 1e-3);
    seaDip = vToEye.z / level;
    seaFacing = dot(vToEye.xy / level, seaWay);
    seaAside = dot(vToEye.xy / level, vec2(seaWay.y, -seaWay.x));
    vec2 across = vec2(-vToEye.y, vToEye.x) / level;
    seaAcross = max(max(abs(dot(seaStepX, across)), abs(dot(seaStepY, across))), 0.002);
    float pixel = max(abs(tideX.x) + abs(tideY.x), 0.01);
    seaDetail = 1.0 - smoothstep(1.5, 3.0, pixel);
    float along = max(length(vec2(tideX.y, tideY.y)), 0.005);
    seaRag = seaField(vec2(tide.y / 17.0, 0.37), max(0.0, log2(along * 15.0)));
    seaFine = seaField(vec2(tide.y / 4.3, 0.71), max(0.0, log2(along * 60.0)));

    // The wave that passed last, and the next
    int next = int(seaPassed + (seaToGo(max(tide.x + 1.0, 0.0)) - tide.z + 3.0) * ${asFloat(1 / period)});
    SeaWave now, comes;
    bool passed = false, coming = false;
    for (int i = 0; i < 5; i++) {
      SeaWave wave = seaWave(clamp(next - i, 0, ${BEACH_UNDER_WAY - 1}), tide);
      // (it doesn't get as far up as here)
      if (wave.left <= 0.0) continue;
      if (wave.age < 0.0) { comes = wave; coming = true; }
      else { now = wave; passed = true; break; }
    }

    // The water's two pictures, one that comes in as the other goes out: half a metre of drift each
    vec4 slowly = seaField(vPlan / 90.0, 0.0);
    float first = fract(seaSeconds / 2.8 + 0.12 * slowly.x), second = fract(first + 0.5);
    float share = abs(2.0 * first - 1.0);
    vec2 drift = (vec2(first, second) - 0.5) * 2.8 * 0.45;
    float own = vSea.y;
    vec3 water = vec3(0.0);
    if (own > 0.0) {
      // (what a metre east and a metre north are on the land's picture)
      float area = seaStepX.x * seaStepY.y - seaStepY.x * seaStepX.y;
      vec2 east = (stillX * seaStepY.y - stillY * seaStepX.y) / area;
      vec2 north = (stillY * seaStepX.x - stillX * seaStepY.x) / area;
      vec2 way = east * seaWay.x + north * seaWay.y;
      water = seaTwo(seaPicture(-way * drift.x), seaPicture(-way * drift.y), textureGrad(map, vMapUv, 12.0 * stillX, 12.0 * stillY).rgb, share);
      water = seaWhites(water, now, passed, tide.x, pixel);
    }
    if (own < 1.0) {
      vec2 at = vec2(tide.y, tide.x);
      water = mix(seaTwo(seaClear(at + vec2(0.0, drift.x), stepX, stepY), seaClear(at + vec2(0.0, drift.y), stepX, stepY), seaClear(at, 12.0 * stepX, 12.0 * stepY), share), water, own);
    }

    // Out in the cove: the side of a wave towards the beach is darker, the one behind it lighter
    float face = coming ? -comes.age / 1.5 : 9.0, rear = passed ? now.age / 1.9 : 9.0;
    float swell = -face * exp(0.5 - 0.5 * face * face) + 0.55 * rear * exp(0.5 - 0.5 * rear * rear);
    water *= exp2(mix(0.34, 0.12, smoothstep(0.1, 0.6, seaDip)) * swell * smoothstep(3.0, 12.0, tide.x));

    vec3 sea = water;
    float beach = vBeach.w * (1.0 - smoothstep(24.0, 30.0, tide.x));
    if (beach > 0.0) {
      vec4 lies = seaOnBeach(tide, water, now, passed, stepX, stepY, pixel);
      sea = lies.rgb;
      if (passed && now.age < 14.0) sea = seaFoamed(sea, now, tide, stepX, stepY, pixel);
      if (coming) sea = seaStanding(sea, comes, tide, pixel, lies);
      if (passed && now.run > 0.0) sea = seaStanding(sea, now, tide, pixel, lies);
      sea = mix(water, sea, beach);
    }
    if (passed) sea = seaWashed(sea, now, tide, pixel);
    float fades = 1.0 - vSea.x * (1.0 - smoothstep(${asFloat(reach[0])}, ${asFloat(reach[1])}, tide.x));
    return fades > 0.002 ? mix(sea, seaStill(), fades) : sea;
  }`;
};

import * as THREE from 'three';
import {
  asFloat, CLOCK, fourRandom, loadBytes, loadSeaTiles, type MovingSea, readSeaWithFacts, SEA_PARTS, SEA_TWO, seaAttributes,
} from '@/effects/seaParts';
import { loadPicture } from '@/utils/picture';

/**
 * The waves of a shore of boulders, moving in the land's own picture (photoLand.ts). It is another sea than those of the
 * beaches: no wave is seen coming (movingSea.ts), and none runs up a slope (steepBeach.ts). The water is deep up to the
 * rocks, and a swell that gets to them breaks there: a ragged front of solid white runs in among them, faster than one can
 * walk, and stands at their foot for a second or two. Then the foam drifts back out, opens into threads over milky water, and
 * is gone some ten seconds later. All this as measured on the drone's video of the site and on its photos.
 *
 * How readily each spot turns white is a picture, made of the site's photos, and so is the water without foam (the
 * pipeline's tools/moving_sea/rocks_pictures.py).
 */

/** What the pipeline measured, at the start of the site's file */
export type RockFacts = {
  /**
   * Seconds between waves; metres a second their front makes by the shore, and out at sea; between which distances from the
   * shore they pass into the still picture; and how many are under way at once at the most, where that's far out
   * (ROCK_UNDER_WAY)
   */
  waves: { period: number; near: number; far: number; reach: number[]; under?: number };
  /**
   * The pictures in one, from above, north up: the water without foam; the same close by, finer, with the gravel that the
   * waves cover as it lies there at the lowest water (or several of these, where the visitors get close to more than one
   * place); how readily each spot turns white; and the rocks. Where the surf is wide, also the shapes its foam had at a few
   * moments, from the photos: how much whiter each spot was than what lies round it. Each wave opens up one of them.
   * (A site farther off on the same shore has the same file, laid where it belongs in that one's frame. And one that sees
   * nothing but open water, far below, has none: there is the land's own picture, and whitecaps)
   */
  picture?: { size: number[]; calm: Part; near: Near | Near[]; ready: Part; rocks: Part; foams?: Part[] };
  /** What its water does otherwise than WATER, which is that of the first such shore */
  water?: Partial<Water>;
};
/** What differs from one such shore to the next: how the wind blows on it, and how deep and bright it looks */
type Water = {
  /**
   * The land's picture of the open sea goes with the wind: which way (degrees from north), metres a second, and for how many
   * seconds a piece of it is there. Where it goes fast, only from this many metres off the shore on as fast as that (`free`)
   */
  drift: { way: number; pace: number; lasts: number; free?: number };
  /** By how many stops a swell darkens the side towards the shore: seen flat, and from high up */
  swell?: number[];
  /**
   * For a site that sees the shore from far off, and has the pictures of the site by it. What that one's water without foam is
   * multiplied by: it was seen from close by and above, and at another hour. How much of its colour is that of the land's own
   * picture: water seen flat mirrors more of the sky, and shows less of what is in it. (The rocks are the land's own, too.)
   * And how much readier it is for the white, in spreads of the foam's height, everywhere and not only by the rocks: a
   * breaker stands a metre high and hides the dark water behind it
   */
  tone?: number[];
  flat?: number;
  whiter?: number;
  /**
   * The small waves where the picture without foam counts: three sets of them that cross. Which way each runs (degrees from
   * north), how many metres of water its tile covers, how many tiles it goes on in a second (CLOCK), how much it counts, and
   * what makes it stronger in some places than in others (without that they look woven)
   */
  ripples: { way: number; metres: number; pace: number; share: number; patches: string }[];
  /**
   * How much lighter and darker they make the water (stops), by how much more the dark ones count than the light ones (on a
   * grey day a steep side shows the deep, and the rest the sky), and how much of them goes over the land's own picture too
   */
  contrast: number;
  skew?: number;
  over?: number;
  /**
   * Whitecaps out on open water: crests that topple over in the wind, go along with their wave for a second or two, and leave
   * a patch of foam that fades. Each square of `each` metres has one at a time, a new one every so many seconds (CLOCK). About
   * how wide and how high they look, in metres, and how far the strongest are from the water's colour to white
   */
  caps?: { each: number; every: number; wide: number; high: number; light: number };
  /**
   * The colour of water milky with air (light, not sRGB). Where the water is darker than `milky` without foam, so is this, in
   * proportion: a cove over dark cobbles beside a bright surf
   */
  milk: number[];
  milky?: number;
  /** Whether stones that no splats have lie in the picture of the water: no small waves go over them, and no water on gravel */
  stones?: boolean;
  /** Where thick surf breaks on a reef: what its foam does otherwise than COURSE says (the pipeline's course.py) */
  course?: Partial<typeof COURSE>;
  /**
   * How light foam gets there, how little lighter thick foam is than that and how soft its curve is (FOAM_LIGHT), and which
   * colour goes with a light (FOAM_COLOUR). With `milky`, curve and colour are these over water as light as that, and the
   * usual ones over dark water
   */
  white?: Partial<typeof FOAM_LIGHT & typeof FOAM_COLOUR>;
  /** How many metres a second the foam drifts back out once its wave has passed */
  back: number;
  /**
   * Where gravel lies in shelter, a wave ends on it as one thin line: by how much denser its front is there, for how many
   * seconds, how long what it leaves stays as it is, how much darker its steep face is just before that (stops), and by how
   * much denser the foam is at the water's edge while it runs up
   */
  line?: { front: number; lasts: number; holds: number; dark: number; edge: number };
};
/**
 * The west, east, south and north end of what a picture shows, in metres from the site, and where it lies in the file: its
 * first column and row, and how many it has
 */
type Part = { box: number[]; at: number[] };
/** One of the water close by, and how much of its foam is the fine net of the tile, where the site has pictures of foam */
type Near = Part & { lace?: number };

/**
 * The course a spot takes (tools/moving_sea/course.py has the same numbers, and says how they were measured). The front
 * passes `late` seconds after a wave gets there, and by `ragged` more or less from spot to spot. How white the water is from
 * then on, in spreads of the foam's own height: denser by `front` for `lasts` seconds or so, the same until `holds`, and then
 * less by `falls` a second. A wave twice the size is that much `stronger`
 */
const COURSE = { late: 1, ragged: 0.85, front: 1, lasts: 0.6, holds: 2.6, falls: 0.5, stronger: 2.2 };

// The foam between boulders is no sheet that opens, as on a beach, but a net of fine threads. So these shores have a tile of
// their own, of that foam (the pipeline's tools/moving_sea/rocks_foam.py), this many metres wide. It lies along the waves' way
// (degrees from north)
const FOAM = 'sea_foam_rocks_v1.webp';
const FOAM_LIES = (() => {
  const [metres, way] = [16.384, 135];
  const [east, north] = [Math.sin(THREE.MathUtils.degToRad(way)), Math.cos(THREE.MathUtils.degToRad(way))];
  return [-north, east, east, north].map(x => asFloat(x / metres));
})();
// In the photos, how light such water is follows from the height in the foam's relief by one curve at any share of cover. How
// light it gets at the most, how soft the curve is, in spreads of that height, and how far a step of the course takes it
const FOAM_LIGHT = { most: 0.85, soft: 1.2, step: 1.06, thick: 0.3 };
// How much of its relief is that of the site's own pictures of foam, where there are any (RockFacts.picture)
const SHAPES = 0.85;
// Its colour at a light of 0 to 1: this times the light to the power of that
const FOAM_COLOUR = { of: [0.95, 1.005, 1.13], power: [1.165, 0.978, 0.89] };
// The water between the threads is milky with air, the more of them there are round it, and most of all beside them. How much
// of it there is for each part of white; and at what share of the threads' pace it clears
const MILK = { share: 2.6, clears: 0.7 };

// The water of a cove in the lee of the wind, looked at from close by. Its small waves run every which way, most of them away
// from the open sea
const WATER: Water = {
  drift: { way: 104, pace: 0.45, lasts: 2.8 },
  ripples: [
    { way: 150, metres: 31, pace: 0.035, share: 0.9, patches: 'slowly.y' },
    { way: 112, metres: 9, pace: 0.08, share: 1.2, patches: 'seaRag.y' },
    { way: 187, metres: 6.3, pace: 0.1, share: 1.2, patches: 'seaRag.z' },
  ],
  contrast: 2.8,
  milk: [0.05, 0.1, 0.15],
  back: 0.32,
};
// How much more the small waves change the water's red than its blue: a light one mirrors the sky, a dark one shows the deep
const RIPPLE_COLOUR = [1.27, 1.01, 0.8];

// The waves' numbers start again after this many
export const ROCK_WAVES = 512;
// Under way at once, at the most, from those that have long passed at the near end to those still far out. (Where the site
// lies on a hill and the sea is seen for kilometres, there are more: RockFacts.waves.under)
export const ROCK_UNDER_WAY = 12;
// What the shader is told of each (writeWave)
export const ROCK_WAVE_NUMBERS = 8;
// The first of them, counted from the one that gets to the rocks now
const FROM = -4;

/** What makes a wave what it is: ROCK_WAVE_NUMBERS numbers for the shader (seaWaves). `due`: seconds until it's at the rocks */
function writeWave(id: number, due: number, to: Float32Array, at: number) {
  const random = fourRandom(id + 7);
  to[at] = due + 3 * (random[1] - 0.5);
  // They come in sets of seven or so, a few large ones after each other. Of the smallest hardly any foam is seen
  to[at + 1] = THREE.MathUtils.clamp(0.88 + 0.22 * Math.sin(id * 0.8976) + 0.36 * (random[0] - 0.5), 0.5, 1.2);
  // (which of the pictures of foam it has: there are up to four)
  to[at + 2] = id % 12;
  to[at + 3] = 0;
  for (let i = 0; i < 4; i++) to[at + 4 + i] = random[i];
}

/** Writes the waves under way at a time (seaWaves), and returns which of them gets to the rocks now, as a place in that list */
export function writeRockWaves(seconds: number, period: number, to: Float32Array) {
  const periods = seconds / period;
  const whole = Math.floor(periods);
  for (let i = 0; i < to.length / ROCK_WAVE_NUMBERS; i++) {
    const n = FROM + i;
    writeWave((((whole + n) % ROCK_WAVES) + ROCK_WAVES) % ROCK_WAVES, (n - (periods - whole)) * period, to, i * ROCK_WAVE_NUMBERS);
  }
  return periods - whole - FROM;
}

/** `picture`: RockFacts.picture, or none where the site sees only open water. No foam is drawn there but whitecaps */
export async function loadRockyShore(file: string, picture: string | undefined, anisotropy: number): Promise<MovingSea> {
  const [bytes, tiles, rocks] = await Promise.all([
    loadBytes(file), loadSeaTiles(anisotropy, picture ? FOAM : null), picture ? loadPicture(picture) : null,
  ]);
  if (rocks) {
    rocks.colorSpace = THREE.SRGBColorSpace;
    rocks.anisotropy = anisotropy;
    rocks.needsUpdate = true;
  }
  const { facts, mesh } = readSeaWithFacts<RockFacts>(bytes);
  if (!picture !== !facts.picture) throw new Error(`${file} and ${picture} don't go together`);
  const { waves } = facts;
  const { drift } = { ...WATER, ...facts.water };
  const { places, tide, water, sea, triangles, takes } = mesh;
  const { seaTide, isSea } = seaAttributes(mesh);
  const uniforms = {
    ...tiles.uniforms,
    seaRocks: { value: rocks },
    seaWaves: { value: new Float32Array((waves.under ?? ROCK_UNDER_WAY) * ROCK_WAVE_NUMBERS) },
    seaPassed: { value: 0 },
    seaSeconds: { value: 0 },
  };
  return {
    uniforms,
    attributes: {
      seaTide,
      isSea,
      seaClear: new THREE.BufferAttribute(new Uint8Array(mesh.along.buffer, mesh.along.byteOffset, mesh.along.length), 4, true),
    },
    places,
    // (out at sea nothing but the water's own small waves goes anywhere)
    wayAt(vertex: number) {
      const metres = tide[vertex * 3];
      const pace = metres > waves.reach[1] ? 0 : Math.max(metres < 15 ? waves.near : 0.5, drift.pace);
      return [2, 3].map(i => (sea[vertex * 4 + i] / 127.5 - 1) * pace);
    },
    triangles,
    takes,
    surface: { lift: vertex => water[vertex * 4] / 80, hides: vertex => water[vertex * 4 + 1] / 255 },
    isOpen: vertex => tide[vertex * 3] > 8,
    shader: { vertexHead: VERTEX_HEAD, vertex, fragmentHead: fragmentHead(facts) },
    setTime(seconds: number) {
      uniforms.seaPassed.value = writeRockWaves(seconds, waves.period, uniforms.seaWaves.value);
      uniforms.seaSeconds.value = seconds % CLOCK;
    },
    dispose() {
      tiles.dispose();
      rocks?.dispose();
    },
  };
}

const VERTEX_HEAD = `
  attribute vec3 seaTide;
  attribute vec4 isSea;
  attribute vec4 seaClear;
  varying vec3 vTide;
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
          vSea = vec4(isSea.xy, isSea.zw * 2.0 - 1.0);
          vClear = vec4(pow(seaClear.rgb, vec3(2.2)), seaClear.a);
        }`;

// (east and north, of a way in degrees from north)
const towards = (way: number) => [Math.sin(THREE.MathUtils.degToRad(way)), Math.cos(THREE.MathUtils.degToRad(way))];
const sumOf = (ripples: Water['ripples']) => ripples.map(({ way, metres, pace, share, patches }) => {
  const [east, north] = towards(way);
  // (the tile's waves run along its second axis)
  const turn = (what: string) => `vec2(dot(${what}, vec2(${asFloat(north)}, ${asFloat(-east)})), dot(${what}, vec2(${asFloat(east)}, ${asFloat(north)})))`;
  const by = asFloat(1 / metres);
  return `${asFloat(share)} * (1.0 + 0.45 * ${patches}) * dot(textureGrad(seaRipples, ${turn('bent')} * ${by} - vec2(0.0, ${asFloat(pace)} * seaSeconds), ${turn('seaStepX')} * ${by}, ${turn('seaStepY')} * ${by}).rg - 0.5, ${turn('towards')})`;
}).join('\n        + ');
const corner = (box: number[], east: number, north: number) => `vec2(${asFloat(box[east])}, ${asFloat(box[north])})`;

const fragmentHead = ({ waves: { period, reach, under = ROCK_UNDER_WAY }, picture, water }: RockFacts) => {
  const { late, ragged, front, lasts, holds, falls, stronger } = { ...COURSE, ...water?.course };
  const { drift, ripples, contrast, skew, over, caps, milk, milky, stones, line, back, tone, flat, whiter, swell = [0.16, 0.05] } = { ...WATER, ...water };
  const nears: Near[] = picture ? [picture.near].flat() : [];
  const laces = picture?.foams && nears.some(near => near.lace);
  const white = { ...FOAM_LIGHT, ...FOAM_COLOUR, ...water?.white };
  const asVec3 = (of: number[]) => `vec3(${of.map(asFloat).join(', ')})`;
  const byWater = (usual: string, there: string) => milky && usual !== there ? `mix(${usual}, ${there}, seaMilky)` : there;
  const [driftEast, driftNorth] = towards(drift.way).map(asFloat);
  // (what is otherwise where a wave ends as a thin line)
  const orLine = (usual: number, there?: number) => line ? `mix(${asFloat(usual)}, ${asFloat(there!)}, seaLine)` : asFloat(usual);
  // Reads one of the pictures at a place
  const look = ({ box: [west, east, south, north], at: [column, row, wide, high] }: Part, shift = '') => {
    const asVec2 = (x: number, y: number) => `vec2(${(x / picture!.size[0]).toFixed(7)}, ${(y / picture!.size[1]).toFixed(7)})`;
    return `
    const vec2 scale = ${asVec2(wide / (east - west), -high / (north - south))};
    vec2 on = clamp(${asVec2(column, row)} + (plan - vec2(${asFloat(west)}, ${asFloat(north)})) * scale, ${asVec2(column + 0.5, row + 0.5)}, ${asVec2(column + wide - 0.5, row + high - 0.5)});
    vec3 shows = textureGrad(seaRocks, on${shift}, seaStepX * scale, seaStepY * scale).rgb;`;
  };
  return `
  varying vec3 vTide;   // metres to the shore; how high the gravel lies there, from the lowest water's edge (0) to the highest's (1), and -1.2 where there's none; seconds a wave is later there
  varying vec3 vToEye;
  varying vec2 vPlan;
  varying vec4 vSea;
  varying vec4 vClear;  // the water's colour there without foam, and how much of the foam in the land's picture stays between waves
${picture ? `  uniform sampler2D seaRocks;
` : ''}  uniform vec4 seaWaves[${2 * under}];
  uniform float seaPassed;
  uniform float seaSeconds;

${SEA_PARTS}
${SEA_TWO}

  // What is the same for all of a pixel: the way the waves run; its size; how much the way to the eye rises in a metre;
  // whether it is so close that small bubbles are seen; and what is ragged: over some metres, and over less than one
  vec2 seaWay, seaStepX, seaStepY;
  float seaDip, seaClose;
  vec4 seaRag, seaFine;
  // How much readier for the white a place is that lies at the shore, and most of all at the water's edge on gravel, wherever
  // that is just then. And how much less white the water gets in a second: on gravel the foam stays for longer
  float seaBrink = 0.0, seaFalls = ${asFloat(falls)};${milky ? `
  // How light water milky with air is here, of what it is over the open sea
  float seaMilky = 1.0;` : ''}${line ? `
  // Whether a wave ends here as a thin line, on gravel in shelter
  float seaLine = 0.0;` : ''}${laces ? `
  // How much of the foam's relief is that of the site's own pictures of it
  float seaShapes = ${asFloat(SHAPES)};` : ''}

${picture ? `  // The site's own picture of the water without foam, from above: the finer ones where those reach
  vec3 seaBare(vec2 plan) {
    vec2 within;
    float close, left = 1.0;
    vec3 bare = vec3(0.0);${nears.map(near => `
    within = min(plan - ${corner(near.box, 0, 2)}, ${corner(near.box, 1, 3)} - plan);
    close = left * smoothstep(0.2, 1.7, min(within.x, within.y));
    if (close > 0.0) {${look(near)}
      bare += close * shows;
      left -= close;${laces && near.lace ? `
      seaShapes = mix(seaShapes, ${asFloat(1 - near.lace)}, close);` : ''}
    }`).join('')}
    if (left > 0.0) {${look(picture.calm)}
      bare += left * shows;
    }
    return bare${tone ? ` * ${asVec3(tone)}` : ''};
  }
${picture.foams ? `
  // The foam of one moment (which: a wave's own), in spreads of its height
  float seaShape(vec2 plan, float which) {
    const vec2 places[${picture.foams.length}] = vec2[${picture.foams.length}](${picture.foams.map(({ at }) => `vec2(${((at[0] - picture.foams![0].at[0]) / picture.size[0]).toFixed(7)}, ${((at[1] - picture.foams![0].at[1]) / picture.size[1]).toFixed(7)})`).join(', ')});
    vec2 other = places[int(mod(which + 0.5, ${asFloat(picture.foams.length)}))];${look(picture.foams[0], ' + other')}
    return 6.33 * pow(max(shows.g, 0.0031), ${asFloat(1 / 2.4)}) - 3.33;
  }` : ''}
  // How readily the water turns white, in spreads of the foam's own height, and whether rock or land stands out of it. (Both
  // are a picture's grey)
  float seaReady(vec2 plan) {${look(picture.ready)}
    return 6.33 * pow(max(shows.g, 0.0031), ${asFloat(1 / 2.4)}) - 3.33;
  }
  float seaRock(vec2 plan) {${look(picture.rocks)}
    return smoothstep(0.12, 0.45, shows.g);
  }
` : ''}
  struct SeaWave {
    float age;     // seconds since its front passed here (below 0: until it does)
    float size;
    float shape;   // which picture of foam it has
    vec4 random;
  };
  SeaWave seaWave(int which) {
    vec4 comes = seaWaves[2 * which];
    SeaWave wave;
    wave.random = seaWaves[2 * which + 1];
    // Its own way of being late and strong here and there, in pieces of 6 to 20 metres
    vec4 own = seaField(vPlan / 150.0 + wave.random.xy, 0.0);
    wave.age = -comes.x - vTide.z - ${asFloat(late)} + ${asFloat(ragged)} * (0.85 * own.x + 0.13 * seaRag.x);
    wave.size = comes.y * (1.0 + 0.12 * own.y);
    wave.shape = comes.z;
    return wave;
  }
  // The light on a wave's sides: the one towards the shore is darker than flat water, the one behind it a little lighter
  float seaShades(float age) {
    float side = age / (age < 0.0 ? 1.7 : 2.1);
    return (age < 0.0 ? 1.0 : 0.6) * side * exp(0.5 - 0.5 * side * side);
  }
${picture ? `  // How high the water stands on the gravel, from its lowest (0) to its highest (1, a usual wave's). It's there in two
  // seconds, and runs off until the next one comes: in half of the photos it stands above the middle
  float seaRises(SeaWave wave) {
    return wave.size * (smoothstep(-0.8, 1.8, wave.age) - smoothstep(4.0, 13.5, wave.age));
  }
  // How high the foam's relief stands out at a level (thick foam gets no whiter than so: it has its own light and shade)
  float seaStands(float level) {
    return ${asFloat(FOAM_LIGHT.step)} * level / (1.0 + ${asFloat(white.thick)} * max(level, 0.0));
  }

  // The white water of a wave at a point, on what is there: how deep that is on gravel, and whether it is clear of rocks
  vec3 seaFoamed(vec3 sea, SeaWave wave, float depth, float clear) {
    float age = wave.age;
    if (age <= -0.4 || clear <= 0.0 || depth < -0.12) return sea;
    float passed = max(age, 0.0);
    // It rushes in, and drifts back out with the water
    float back = ${asFloat(back)} * max(passed - 1.6, 0.0);
    float moved = 2.4 * (1.0 - exp(-passed / 1.1)) - back;
    float level = seaReady(vPlan + seaWay * back) + seaBrink + ${asFloat(stronger)} * (wave.size - 1.0) + 0.30 * seaRag.y
      + ${orLine(front, line?.front)} * exp(-passed * ${orLine(1 / lasts, line && 1 / line.lasts)}) - seaFalls * max(passed - ${orLine(holds, line?.holds)}, 0.0);${line ? `
    level += ${asFloat(line.edge)} * seaLine * (1.0 - smoothstep(0.0, 0.3, depth)) * exp(-0.7 * max(passed - 2.0, 0.0));` : ''}
    float air = level + ${asFloat(1 - MILK.clears)} * seaFalls * max(passed - ${orLine(holds, line?.holds)}, 0.0);
    if (air < -3.5) return sea;
    float high = 0.0, spread = 1.0;
    if (seaDetail > 0.0) {
      const mat2 lies = mat2(${FOAM_LIES.join(', ')});
      vec2 on = lies * (vPlan - seaWay * moved);
      vec2 tile = textureGrad(seaFoam, on + wave.random.xy, lies * seaStepX, lies * seaStepY).rg;
      high = tile.g * 6.0 - 3.0;
      // (as seaLace: what the pixel evens out it still has as spread)
      spread = mix(1.0, max(tile.r * 9.0 - high * high, 0.0), seaDetail * seaDetail);
      high *= seaDetail;
      if (seaClose > 0.0) {
        // (from close by the tile is coarse. Foam is much the same at a quarter of its size: bubbles)
        float small = textureGrad(seaFoam, 4.0 * on + wave.random.zw, 4.0 * (lies * seaStepX), 4.0 * (lies * seaStepY)).g * 6.0 - 3.0;
        high = (high + 0.5 * seaClose * small) / (1.0 + 0.118 * seaClose);
      }
    }${picture.foams ? `
    // (the tile for what is fine, and the real foam for the rest. Of that too what a pixel evens out stays as spread)
    float whole = 1.0 / (1.0 + 0.16 * dot(seaStepX, seaStepX) + 0.16 * dot(seaStepY, seaStepY));
    high = ${laces ? 'seaShapes' : asFloat(SHAPES)} * seaShape(vPlan - seaWay * moved, wave.shape) + ${laces ? 'sqrt(1.0 - seaShapes * seaShapes)' : asFloat(Math.sqrt(1 - SHAPES ** 2))} * high;
    spread = ${laces ? 'seaShapes * seaShapes' : asFloat(SHAPES ** 2)} * (1.0 - whole) + ${laces ? '(1.0 - seaShapes * seaShapes)' : asFloat(1 - SHAPES ** 2)} * spread;` : ''}
    float milk = ${asFloat(MILK.share)} / (1.0 + exp(-1.702 / ${asFloat(Math.sqrt(FOAM_LIGHT.soft ** 2 + 1))} * seaStands(air))) * max(1.0 + 0.45 * high, 0.0);
    sea = mix(sea, ${milky ? 'seaMilky * ' : ''}vec3(${milk.map(asFloat).join(', ')}), min(milk, 0.9) * clear * smoothstep(0.0, 0.8, age) * smoothstep(0.0, 0.7, depth));
    float light = ${asFloat(white.most)} / (1.0 + exp(-1.702 * (high + seaStands(level)) / sqrt(${byWater(asFloat(FOAM_LIGHT.soft ** 2), asFloat(white.soft ** 2))} + spread)));
    // Its front is an edge where it is thick, as ragged as the foam itself, and thin foam comes slowly
    light *= smoothstep(0.0, mix(1.4, 0.16, smoothstep(-1.4, 0.2, level)), age + ${picture.foams ? '0.25' : '0.10'} * high);
    // (and so is its edge on the gravel)
    light *= clear * smoothstep(0.0, 0.02, depth + 0.03 * high);
    vec3 foam = ${byWater(asVec3(FOAM_COLOUR.of), asVec3(white.of))} * pow(vec3(light), ${byWater(asVec3(FOAM_COLOUR.power), asVec3(white.power))});
    // (no foam makes what is there darker)
    return max(sea, mix(sea, foam, smoothstep(0.0, 0.16, light)));
  }

` : ''}  // The land's own picture was taken with foam in it. Where that shows, it comes with each wave and is gone before the next
  vec3 seaWhites(vec3 water, SeaWave now, SeaWave comes) {
    const vec3 light = vec3(0.2126, 0.7152, 0.0722);
    float even = dot(vClear.rgb, light);
    float white = smoothstep(1.35 * even + 0.03, 2.1 * even + 0.08, dot(water, light));
    if (white <= 0.0) return water;
    float shown = max(smoothstep(0.0, 0.5, now.age) * (1.0 - smoothstep(${asFloat(holds)}, ${asFloat(holds + 3.2 / falls)}, now.age)) * min(1.15 * now.size, 1.0),
      smoothstep(0.0, 0.5, comes.age) * min(1.15 * comes.size, 1.0));
    shown = mix(vClear.a, 1.0, shown);
    shown = clamp(shown + 1.8 * shown * (1.0 - shown) * (0.7 * seaRag.y + 0.5 * seaRag.z), 0.0, 1.0);
    return mix(water, vClear.rgb * (1.1 + 0.12 * seaRag.w), white * (1.0 - shown));
  }

${caps ? `
  // Four numbers from 0 to 1, always the same for a square of the sea and its turn
  vec4 seaOdds(ivec3 of) {
    uvec4 v = uvec4(of, of.x ^ of.y) * 1664525u + 1013904223u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    v ^= v >> 16u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    return vec4(v >> 8u) / 16777215.0;
  }
  // The whitecaps. What is seen of a crest from so far off is how wide it is across the view, and how high it stands
  vec3 seaCaps(vec3 sea, vec2 toEye) {
    ivec2 square = ivec2(floor(vPlan / ${asFloat(caps.each)}));
    float turns = seaSeconds / ${asFloat(caps.every)} + seaOdds(ivec3(square, -1)).x;
    vec4 odds = seaOdds(ivec3(square, int(mod(floor(turns), ${asFloat(CLOCK / caps.every)}))));
    float age = fract(turns) * ${asFloat(caps.every)};
    vec2 from = vPlan - (vec2(square) + 0.5 + 0.5 * (odds.xy - 0.5)) * ${asFloat(caps.each)} - seaWay * 6.0 * (1.0 - exp(-0.8 * age));
    vec2 side = vec2(-toEye.y, toEye.x);
    // (half of each; the crest sinks while its foam spreads; and no smaller than a pixel, but fainter then)
    vec2 size = vec2(${asFloat(caps.wide / 2)} * (0.5 + odds.z + 0.3 * age), ${asFloat(caps.high / 2)} * (0.7 + 0.6 * odds.z) / (1.0 + 0.3 * age));
    vec2 pixel = vec2(abs(dot(seaStepX, side)) + abs(dot(seaStepY, side)), (abs(dot(seaStepX, toEye)) + abs(dot(seaStepY, toEye))) * seaDip);
    vec2 seen = sqrt(size * size + 0.25 * pixel * pixel);
    vec2 off = vec2(dot(from, side), dot(from, toEye) * seaDip) / seen;
    float light = ${asFloat(caps.light)} * (0.25 + 0.75 * odds.w * odds.w) * smoothstep(0.0, 0.3, age) * exp(-0.7 * max(age - 1.0, 0.0));
    return mix(sea, vec3(0.88, 0.92, 0.94), light * size.x * size.y / (seen.x * seen.y) * exp(-dot(off, off)));
  }

` : ''}  vec3 movingSea() {
    float metres = vTide.x;
    seaStepX = dFdx(vPlan);
    seaStepY = dFdy(vPlan);
    if (metres > ${asFloat(reach[1])}) return seaStill();
    seaWay = normalize(vSea.zw);
    float level = max(length(vToEye.xy), 1e-3);
    seaDip = vToEye.z / level;
    float pixel = max(max(length(seaStepX), length(seaStepY)), 0.005);${flat ? `
    // (seen so flat a pixel is metres of water long and a foot wide: across, the finest still shows)
    float across = abs(seaStepX.x * seaStepY.y - seaStepY.x * seaStepX.y) / pixel;
    seaDetail = 1.0 - smoothstep(1.5, 3.0, across);
    pixel = sqrt(pixel * across);` : `
    seaDetail = 1.0 - smoothstep(1.5, 3.0, pixel);`}
    seaClose = 1.0 - smoothstep(0.006, 0.013, pixel);
    seaRag = seaField(vPlan / 29.0, max(0.0, log2(pixel * 9.0)));
    seaFine = seaField(vPlan / 7.7 + 0.31, max(0.0, log2(pixel * 33.0)));

    // The next wave, the one that passed last and the one before it
    int next = int(floor(seaPassed - vTide.z * ${asFloat(1 / period)})) + 1;
    SeaWave comes = seaWave(clamp(next, 0, ${under - 1})), now = seaWave(clamp(next - 1, 0, ${under - 1}));

    // The water: out at sea the land's own picture, two of it in one that each drift along with the wind; and by the rocks
    // the one without foam, where the small waves go on
    float own = vSea.y;
    vec3 water = vec3(0.0);
    vec4 slowly = seaField(vPlan / 90.0, ${drift.free ? '4.0' : '0.0'});
    vec2 towards = vToEye.xy / level;
    vec2 bent = vPlan + 0.3 * slowly.zw;
    float choppy = 0.0;
    if (${over ? 'true' : 'own < 1.0'}) {
      choppy = ${asFloat(contrast)} / (0.7 + 1.3 * min(seaDip, 1.2)) * (${sumOf(ripples)});${skew ? `
      choppy -= ${asFloat(skew)} * choppy * choppy;` : ''}
    }
    if (own > 0.0) {
      float first = fract(seaSeconds / ${asFloat(drift.lasts)} + 0.12 * slowly.x), second = fract(first + 0.5);
      vec2 drift = (vec2(first, second) - 0.5) * ${asFloat(drift.lasts * drift.pace)};
      // (what a metre east and a metre north are on the land's picture)
      float area = seaStepX.x * seaStepY.y - seaStepY.x * seaStepX.y;
      vec2 toEast = (stillX * seaStepY.y - stillY * seaStepX.y) / area;
      vec2 toNorth = (stillY * seaStepX.x - stillX * seaStepY.x) / area;
      vec2 way = ${drift.free ? `smoothstep(0.0, ${asFloat(drift.free)}, metres) * ` : ''}(toEast * ${driftEast} + toNorth * ${driftNorth});
      water = seaTwo(seaPicture(-way * drift.x), seaPicture(-way * drift.y), textureGrad(map, vMapUv, 12.0 * stillX, 12.0 * stillY).rgb, abs(2.0 * first - 1.0));
      ${over ? `
      // (not on foam, and more of them where the picture itself hardly goes anywhere)
      float even = dot(vClear.rgb, vec3(0.2126, 0.7152, 0.0722));
      vec3 waves = exp2(${drift.free ? `mix(1.0, ${asFloat(over)}, smoothstep(0.0, ${asFloat(drift.free)}, metres))` : asFloat(over)} * choppy * vec3(${RIPPLE_COLOUR.map(asFloat).join(', ')}));
      water *= mix(waves, vec3(1.0), smoothstep(1.35 * even + 0.03, 2.1 * even + 0.08, dot(water, vec3(0.2126, 0.7152, 0.0722))));` : ''}
      water = seaWhites(water, now, comes);${caps ? `
      if (own >= 1.0 && metres > 60.0) water = seaCaps(water, towards);` : ''}
    }
${picture ? `    float depth = 1.0;
    // (no foam on the rocks: those are splats, and where these have a gap what lies under them shows)
    float rock = own < 1.0 ? seaRock(vPlan) : 0.0;
    if (own < 1.0) {
      seaBrink = ${whiter === undefined ? '0.3 - 0.3 * smoothstep(2.0, 4.0, metres)' : asFloat(whiter)};
      vec3 bare = seaBare(vPlan), chop = exp2(choppy * ${stones ? '(1.0 - rock) * ' : ''}vec3(${RIPPLE_COLOUR.map(asFloat).join(', ')}));${flat ? `
      bare = mix(bare, vClear.rgb, ${asFloat(flat)} * (1.0 - rock));` : ''}${milky ? `
      seaMilky = clamp(dot(bare, vec3(0.2126, 0.7152, 0.0722)) * ${asFloat(1 / milky)}, 0.2, 1.0);` : ''}
      if (vTide.y <= -1.15) bare *= chop;
      if (vTide.y > -1.15) {
        // Gravel that the waves cover and uncover: the deeper the water on it, the less of it shows. The picture has it as
        // it is at the lowest water
        float least = 0.04 - vTide.y;
        depth = least + 1.02 * max(seaRises(comes), seaRises(now)) + 0.030 * seaRag.z + 0.016 * seaFine.x;
        float line = 0.12 * pixel;
        float covers = smoothstep(-line, line, depth), covered = smoothstep(-line, line, least);
        float film = smoothstep(0.0, 0.9, depth), was = smoothstep(0.0, 0.9, least);
        bare = mix(bare * mix(vec3(1.0), vec3(0.80, 0.95, 1.0), covers * (1.0 - covered)), vClear.rgb, clamp((film - was) / max(1.0 - was, 0.05), 0.0, 1.0)${stones ? ' * (1.0 - rock)' : ''});
        // (on a few centimetres of water there are hardly any small waves)
        bare *= mix(vec3(1.0), chop, 0.25 * covers + 0.75 * smoothstep(0.0, 0.7, depth));
        float gravel = smoothstep(-0.9, -0.2, vTide.y);${line ? `
        seaLine = smoothstep(-1.15, -0.95, vTide.y);` : ''}
        seaBrink += (1.5 * (1.0 - smoothstep(0.0, 0.36, depth)) - 0.5) * gravel;
        seaFalls *= 1.0 - 0.2 * gravel;
      }
      water = mix(bare, water, own);
    }
` : ''}
    // The swell itself is hardly seen. (Of both: a wave can be the last one by the clock, and still be on its way)
    float swell = seaShades(comes.age) + seaShades(now.age);
    water *= exp2(mix(${swell.map(x => x.toFixed(2)).join(', ')}, smoothstep(0.1, 0.6, seaDip)) * swell * smoothstep(2.0, 10.0, metres));${line ? `
    // (but where it ends as a line that side is steep by then, and dark)
    float steep = min(abs(comes.age + 0.7), abs(now.age + 0.7)) / 0.45;
    water *= exp2(-${asFloat(line.dark)} * seaLine * smoothstep(0.3, 0.9, depth) * exp(-steep * steep));` : ''}

    vec3 sea = water;
${picture ? `    if (own < 1.0) {
      float clear = 1.0 - rock;
      SeaWave before = seaWave(clamp(next - 2, 0, ${under - 1}));
      sea = seaFoamed(sea, before, depth, clear);
      sea = seaFoamed(sea, now, depth, clear);
      sea = seaFoamed(sea, comes, depth, clear);
      sea = mix(sea, water, own);${flat ? `
      // (the rocks are those of the land's own picture, as they stand seen from the site: dark beside the water)
      const vec3 light = vec3(0.2126, 0.7152, 0.0722);
      vec3 stands = seaPicture(vec2(0.0));
      sea = mix(stands, sea, smoothstep(0.35, 0.62, dot(stands, light) / dot(vClear.rgb, light)));` : ''}
    }
` : ''}    float fades = 1.0 - vSea.x * (1.0 - smoothstep(${asFloat(reach[0])}, ${asFloat(reach[1])}, metres));
    return fades > 0.002 ? mix(sea, seaStill(), fades) : sea;
  }`;
};

import * as THREE from 'three';

// The shapes of the whales, boats and birds on the map (life.ts), and the shaders that move and colour them. They are handed
// to the graphics chip once. After that a frame needs only a few numbers for each: NUMBERS lines of four, told below.

// Real sizes in metres: lengths, and the birds' from wing tip to wing tip
export const WHALE_LENGTH = 22;
export const BOAT_LENGTH = 9;
const GULL_SPAN = 1.35;
const PELICAN_SPAN = 2.3;
/** How many times its size each is drawn from close by, on the sea and in the air: as they are, nothing of them could be seen */
export const LARGER = { sea: 2.5, gull: 8, pelican: 7 };

/** Lines of four numbers a whale, a boat, a home of gulls and a file of pelicans take */
export const NUMBERS = { whale: 3, boat: 4, gulls: 1, file: 2 };

// A whale's way through the water, in its own lengths: it breathes three times close to the surface, arches higher the last
// time and swims on a little deeper, where it can still be made out, then comes back up
export const DIVE = 12;
export const BREATHS = [1.4, 2.9, 4.5];
/** How far a boat's wake goes, in its lengths, seen from close by */
export const WAKE = 20;
/** Kilometres a second as drawn, a gull's round its loops and a pelican's past the coast: 9 and 11 metres, larger as they are */
const GULL_SPEED = 0.009 * LARGER.gull;
export const PELICAN_SPEED = 0.011 * LARGER.pelican;

export type Colour = readonly [red: number, green: number, blue: number];
type Pair = readonly [number, number];
type Point = readonly [right: number, up: number, forward: number];

/** How a boat is painted: a band along the top of its sides, the sides under it, inside; and whether it has an arch and a flag */
export interface BoatLook { band: Colour; hull: Colour; inside: Colour; arch?: boolean; flag?: boolean; crew: 0 | 2 | 9 }
/** Where each bird of a file of pelicans flies: how many spans behind the first, and how many to its right (less than FILE_SPANS / 2) */
export type FileShape = readonly Pair[];
const FILE_SPANS = 16;

// What a corner belongs to
const enum Part { Whale, Glow, Foam, Ring, Blow, Wake, BoatShadow, Boat, Gull, Pelican }

const FOAM: Colour = [236, 243, 242];
const SHADOW: Colour = [16, 18, 22];

/** Triangles that never change, gathered piece by piece */
class Shape {
  private readonly position: number[] = [];
  private readonly colour: number[] = [];
  private readonly about: number[] = [];
  private readonly mine: number[] = [];
  readonly index: number[] = [];
  // Where the numbers begin of the one that is being added, and what tells a bird from the others with the same numbers (0 to 1)
  first = 0;
  self: readonly [number, number, number, number] = [0, 0, 0, 0];

  /** A corner; what a, b and c are depends on the part (see the shader). u and v: its place in a soft shape, 1 at the rim */
  add(part: Part, a: number, b: number, c: number, [red, green, blue]: Colour, alpha = 1, u = 0, v = 0): number {
    this.position.push(a, b, c);
    this.colour.push(red, green, blue, Math.round(alpha * 255));
    this.about.push(Math.round(u * 127), Math.round(v * 127), part, this.first);
    this.mine.push(...this.self.map(share => Math.round(share * 255)));
    return this.position.length / 3 - 1;
  }

  /** Corners counterclockwise as seen from where the face shows */
  face(...corners: number[]) {
    for (let i = 2; i < corners.length; i++) this.index.push(corners[0], corners[i - 1], corners[i]);
  }

  /** The same, showing from both sides */
  leaf(...corners: number[]) {
    this.face(...corners);
    this.face(...[...corners].reverse());
  }

  /**
   * A flat piece of a boat, its corners clockwise as seen from where it shows. The shader is told the way it faces: right and
   * forward as u and v, up as alpha
   */
  panel(colour: Colour, ...points: Point[]) {
    const facing = new THREE.Vector3();
    const [a, b] = [new THREE.Vector3(), new THREE.Vector3()];
    points.forEach((point, i) => facing.add(a.set(...point).cross(b.set(...points[(i + 1) % points.length]))));
    const { x, y, z } = facing.normalize();
    this.face(...points.map(point => this.add(Part.Boat, ...point, colour, y * 0.5 + 0.5, x, z)).reverse());
  }

  /** The same, showing from both sides */
  sheet(colour: Colour, ...points: Point[]) {
    this.panel(colour, ...points);
    this.panel(colour, ...[...points].reverse());
  }

  /** A soft patch, which the shader spreads out */
  patch(part: Part, colour: Colour, alpha: number, a = 0) {
    this.face(...([[-1, -1], [1, -1], [1, 1], [-1, 1]] as const).map(([u, v]) => this.add(part, a, 0, 0, colour, alpha, u, v)));
  }

  /** A soft band along `steps`: `at` adds its left and right corners */
  band(steps: number, at: (step: number, side: -1 | 1) => number) {
    let before: Pair | null = null;
    for (let step = 0; step <= steps; step++) {
      const now: Pair = [at(step, -1), at(step, 1)];
      if (before) this.face(now[0], now[1], before[1], before[0]);
      before = now;
    }
  }

  geometry(): THREE.BufferGeometry {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(this.position, 3));
    geometry.setAttribute('colour', new THREE.Uint8BufferAttribute(this.colour, 4, true));
    geometry.setAttribute('about', new THREE.Int8BufferAttribute(this.about, 4));
    geometry.setAttribute('mine', new THREE.Uint8BufferAttribute(this.mine, 4, true));
    geometry.setIndex(this.index);
    return geometry;
  }
}

// ---- A whale: a fin whale, long and slender ----

// Half its width, in lengths of its own, every GIRTH_STEP from the snout to the root of its tail. It is about as high
const GIRTH_STEP = 0.06;
const GIRTH = [0.004, 0.033, 0.049, 0.06, 0.067, 0.071, 0.073, 0.074, 0.072, 0.068, 0.061, 0.053, 0.044, 0.034, 0.024, 0.015, 0.009];
// The rings its skin is made of between two of those, and the faces from one side over its back to the other
const RINGS = 3;
const ARC = 10;
// Fins on the right side: how far back, how far out
const FLIPPER: Pair[] = [[0.235, 0.05], [0.31, 0.055], [0.375, 0.128], [0.335, 0.118]];
const FLUKE: Pair[] = [[0.93, 0], [0.995, 0], [1.012, 0.055], [1.045, 0.124], [0.972, 0.055]];

function addWhale(shape: Shape) {
  shape.patch(Part.Glow, [150, 208, 206], 0.2);
  shape.patch(Part.Foam, FOAM, 0.34);
  // Rings on the water, so many seconds after it breathed
  for (const late of [1.4, 3.2]) {
    const sides = 28;
    shape.band(sides, (step, side) => {
      const turn = (-step / sides) * 2 * Math.PI;
      return shape.add(Part.Ring, Math.cos(turn), Math.sin(turn), late, FOAM, 0.4, -side);
    });
  }
  // How far back, out to the right and up from its middle line; its colour comes from the shader, which is told here how
  // squarely the skin faces right and up
  const point = (back: number, out: number, above: number, right: number, up: number) =>
    shape.add(Part.Whale, back, out, above, [127.5 + 127.5 * right, 255 * up, 0]);
  for (const side of [1, -1]) {
    for (const fin of [FLIPPER, FLUKE]) {
      const corners = fin.map(([back, out]) => point(back, out * side, fin === FLIPPER ? -0.02 : 0, 0, 0.5));
      shape.face(...(side > 0 ? corners : [...corners].reverse()));
    }
  }
  const angles = Array.from({ length: ARC + 1 }, (_, i) => (i / ARC) * Math.PI);
  let before = 0;
  for (let ring = 0; ring <= (GIRTH.length - 1) * RINGS; ring++) {
    const at = Math.floor(ring / RINGS);
    const girth = THREE.MathUtils.lerp(GIRTH[at], GIRTH[at + 1] ?? 0, (ring % RINGS) / RINGS);
    const [first] = angles.map(angle => point((ring / RINGS) * GIRTH_STEP, Math.cos(angle) * girth, Math.sin(angle) * girth, Math.cos(angle), Math.sin(angle)));
    if (ring) for (let i = 0; i < ARC; i++) shape.face(first + i, before + i, before + i + 1, first + i + 1);
    before = first;
  }
  // The small fin on its back
  shape.leaf(point(0.7, 0, 0.045, 0, 0.3), point(0.765, 0, 0.034, 0, 0.3), point(0.775, 0, 0.074, 0, 0.3));
}

// ---- A boat of these landing places: long, open and narrow, its bow high and sharp, two colours along its sides, often a
// white arch over the stern, and an engine behind. After the drone's photo of them at anchor beside the pier ----

// Its ribs in metres, from the bow: how far forward; half the width and the height of the side's top; the same place at the
// water: how far forward, half the width
const RIBS = [
  { top: [0.05, 1.62, 4.5], water: [0.02, 3.8] },
  { top: [0.52, 1.37, 3.6], water: [0.13, 3.15] },
  { top: [0.88, 1.15, 2.5], water: [0.5, 2.3] },
  { top: [1.1, 0.98, 1], water: [0.82, 1] },
  { top: [1.16, 0.88, -1], water: [0.95, -1] },
  { top: [1.08, 0.85, -3], water: [0.92, -3] },
  { top: [0.98, 0.87, -4.5], water: [0.84, -4.4] },
] as const;
// How much of the side's height the band takes, how wide the side's top is, and how high the floor is
const BAND = 0.42;
const RIM = 0.17;
const FLOOR = 0.34;

const VEST: Colour = [244, 112, 36];
const HAIR: Colour = [70, 50, 40];

const shade = (colour: Colour, by: number) => colour.map(level => Math.min(level * by, 255)) as unknown as Colour;

/** Foam and small waves behind a boat: one broad band whose picture the other shader paints */
function addWake(shape: Shape) {
  // Lengths from the boat's middle, back; then shares of the rest of its wake
  const steps = [...[-0.44, -0.25, 0, 0.3, 0.6].map(near => [near, 0]), ...Array.from({ length: 13 }, (_, i) => [0.6, ((i + 1) / 13) ** 1.3])];
  shape.band(steps.length - 1, (step, side) => shape.add(Part.Wake, steps[step][0], side, steps[step][1], FOAM));
  shape.patch(Part.BoatShadow, SHADOW, 0.4);
}

function addBoat(shape: Shape, { band, hull, inside, arch, flag, crew }: BoatLook) {
  const mirrored = (points: Point[], side: number): Point[] => (side > 0 ? points : points.map(([right, up, forward]): Point => [-right, up, forward]).reverse());
  const both = (colour: Colour, ...points: Point[]) => { for (const side of [1, -1]) shape.panel(colour, ...mirrored(points, side)); };
  // From the water up over the edge and down to the floor, one rib after the other
  const lines = RIBS.map(({ top: [wide, high, forward], water: [narrow, along] }) => {
    const at = (up: number): Point => [THREE.MathUtils.lerp(narrow, wide, up), high * up, THREE.MathUtils.lerp(along, forward, up)];
    const within = Math.max(wide - RIM, 0);
    return [at(0), at(1 - BAND), at(1), [within, high, forward - (wide < 0.1 ? 0.3 : 0)], [Math.max(within - 0.14, 0), FLOOR, forward - (wide < 0.1 ? 0.5 : 0)]] as Point[];
  });
  for (let i = 1; i < lines.length; i++) {
    const [a, b] = [lines[i - 1], lines[i]];
    [hull, band, shade(band, 1.18), shade(inside, 0.8)].forEach((colour, k) => both(colour, a[k], b[k], b[k + 1], a[k + 1]));
    both(inside, a[4], b[4], [0, FLOOR, b[4][2]], [0, FLOOR, a[4][2]]);
  }
  const [stern] = lines.slice(-1);
  [hull, band].forEach((colour, k) => {
    const [right, up] = [stern[k], stern[k + 1]];
    shape.panel(colour, right, [-right[0], right[1], right[2]], [-up[0], up[1], up[2]], up);
  });
  shape.panel(shade(inside, 0.8), [0.82, 0.86, -4.3], [-0.82, 0.86, -4.3], [-0.7, FLOOR, -4.25], [0.7, FLOOR, -4.25]);

  // A box standing on `low`, without its underside
  const box = (colour: Colour, right: number, forward: number, wide: number, long: number, low: number, high: number) => {
    const corner = (x: number, y: number, z: number): Point => [right + x * wide, y, forward + z * long];
    shape.panel(colour, corner(-1, high, -1), corner(-1, high, 1), corner(1, high, 1), corner(1, high, -1));
    for (const [x, z] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const [p, q]: Pair[] = [[x + z, z - x], [x - z, z + x]];
      shape.panel(shade(colour, 0.86), corner(q[0], low, q[1]), corner(p[0], low, p[1]), corner(p[0], high, p[1]), corner(q[0], high, q[1]));
    }
  };
  // The covered bow, benches and the engine
  both(shade(band, 1.08), [0, 1.6, 4.35], [0.36, 1.34, 3.55], [0.6, 1.17, 2.7], [0, 1.22, 2.55]);
  for (const forward of [1.7, 0.1, -1.5]) shape.panel(shade(inside, 1.12), [-0.85, 0.68, forward - 0.17], [-0.85, 0.68, forward + 0.17], [0.85, 0.68, forward + 0.17], [0.85, 0.68, forward - 0.17]);
  box([34, 36, 42], 0, -4.75, 0.24, 0.34, 0.3, 1.35);
  // Those who came to see the whales sit two by two in orange vests; at the engine stands who steers
  const seats: Pair[] = crew === 9 ? [2.05, 1.05, 0.05, -0.95].flatMap(forward => [[-0.46, forward], [0.46, forward]] as Pair[]) : crew ? [[0.35, 0.6]] : [];
  for (const [right, forward] of seats) {
    box(crew === 9 ? VEST : [206, 168, 40], right, forward, 0.27, 0.22, 0.6, 1.2);
    box(HAIR, right, forward, 0.13, 0.13, 1.2, 1.46);
  }
  if (crew) {
    box([52, 66, 92], -0.3, -3.7, 0.26, 0.2, 0.6, 1.55);
    box(HAIR, -0.3, -3.7, 0.13, 0.13, 1.55, 1.8);
  }
  if (arch) {
    const white: Colour = [240, 242, 240];
    for (const side of [1, -1]) {
      shape.sheet(white, [0.92 * side, 0.85, -3.05], [0.92 * side, 0.85, -2.7], [0.78 * side, 2.2, -2.7], [0.78 * side, 2.2, -3.05]);
      shape.sheet(white, [1.02 * side, 0.85, -2.88], [0.8 * side, 0.85, -2.88], [0.66 * side, 2.2, -2.88], [0.88 * side, 2.2, -2.88]);
    }
    box(white, 0, -2.88, 0.86, 0.19, 2.02, 2.24);
  }
  if (flag) {
    const pole: Colour = [200, 200, 196];
    shape.sheet(pole, [0.62, 0.85, -4.25], [0.7, 0.85, -4.25], [0.7, 2.6, -4.25], [0.62, 2.6, -4.25]);
    shape.sheet([238, 240, 240], [0.66, 2.3, -4.25], [0.66, 2.3, -5.05], [0.66, 2.62, -5.05], [0.66, 2.62, -4.25]);
    shape.sheet([206, 32, 40], [0.66, 1.98, -4.25], [0.66, 1.98, -5.05], [0.66, 2.3, -5.05], [0.66, 2.3, -4.25]);
  }
}

// ---- Birds, in parts of their span: how far out, how far forward. Wings bend at the shoulder and at the WRIST ----

const WRIST = 0.23;
const WHITE: Colour = [244, 245, 243];

function addBird(shape: Shape, part: Part.Gull | Part.Pelican, wings: [Colour, Pair[]][], body: [Colour, Pair[]][]) {
  for (const side of [1, -1]) {
    for (const [colour, corners] of wings) shape.leaf(...corners.map(([out, forward]) => shape.add(part, out * side, forward, 0, colour, 1, 1)));
  }
  for (const [colour, corners] of body) {
    const right = corners.map(([out, forward]) => shape.add(part, out, forward, 0.025, colour));
    const left = corners.filter(([out]) => out > 0).reverse().map(([out, forward]) => shape.add(part, -out, forward, 0.025, colour));
    shape.leaf(...right, ...left);
  }
}

// A kelp gull: white with dark wings, white along their back edge, bent well back from the wrist
const GULL_WING: Colour = [66, 70, 77];
const addGull = (shape: Shape) => addBird(shape, Part.Gull, [
  [WHITE, [[0.02, -0.03], [WRIST, 0.05], [WRIST, -0.025], [0.02, -0.095]]],
  [WHITE, [[WRIST, 0.04], [0.41, -0.075], [0.37, -0.12], [WRIST, -0.025]]],
  [GULL_WING, [[0.02, 0.075], [WRIST, 0.15], [WRIST, 0.01], [0.02, -0.06]]],
  [GULL_WING, [[WRIST, 0.15], [0.35, 0.06], [0.5, -0.17], [0.39, -0.09], [WRIST, 0.01]]],
], [
  [WHITE, [[0, 0.21], [0.028, 0.15], [0.05, 0.04], [0.024, -0.12], [0.036, -0.19], [0, -0.205]]],
]);

// A Peruvian pelican: grey-brown, its head pale over a long bill, its wings broad, pale before and dark behind
const addPelican = (shape: Shape) => addBird(shape, Part.Pelican, [
  [[52, 48, 48], [[0.03, 0], [WRIST, 0.035], [WRIST, -0.085], [0.03, -0.1]]],
  [[46, 43, 45], [[WRIST, 0.115], [0.37, 0.075], [0.49, -0.035], [0.47, -0.095], [0.36, -0.1], [WRIST, -0.085]]],
  [[158, 150, 138], [[0.03, 0.08], [WRIST, 0.115], [WRIST, 0.035], [0.03, 0]]],
], [
  [[104, 96, 88], [[0, 0.1], [0.045, 0.07], [0.058, -0.03], [0.034, -0.14], [0.042, -0.2], [0, -0.21]]],
  [[212, 164, 96], [[0, 0.36], [0.016, 0.2], [0, 0.18]]],
  [[238, 230, 206], [[0, 0.215], [0.026, 0.19], [0.03, 0.1], [0, 0.08]]],
]);

/**
 * All of them in one piece. Their numbers follow each other in this order: boats, whales, homes of gulls (`gulls` tells how many
 * live in each), files of pelicans. The first group of it is soft or under water, the second solid
 */
export function lifeGeometry(boats: readonly BoatLook[], whales: number, gulls: readonly number[], files: readonly FileShape[], random: () => number): THREE.BufferGeometry {
  const shape = new Shape();
  const each = (count: number, first: number, lines: number, add: (i: number) => void) => {
    for (let i = 0; i < count; i++) {
      shape.first = first + i * lines;
      add(i);
    }
    return first + count * lines;
  };
  each(boats.length, 0, NUMBERS.boat, () => addWake(shape));
  const firstWhale = boats.length * NUMBERS.boat;
  const firstGulls = each(whales, firstWhale, NUMBERS.whale, () => addWhale(shape));
  // What the whales breathe out goes over all of them
  each(whales, firstWhale, NUMBERS.whale, () => { for (let i = 0; i < 5; i++) shape.patch(Part.Blow, FOAM, 0.62, (i + 0.4) / 5); });
  const solidFrom = shape.index.length;
  each(boats.length, 0, NUMBERS.boat, i => addBoat(shape, boats[i]));
  const firstFile = each(gulls.length, firstGulls, NUMBERS.gulls, i => {
    for (let gull = 0; gull < gulls[i]; gull++) {
      // How wide its loops are, on which side of its home, how high, and when it beats its wings
      shape.self = [random(), (gull + 0.5 * random()) / gulls[i], random(), random()];
      addGull(shape);
    }
  });
  each(files.length, firstFile, NUMBERS.file, i => {
    for (const [behind, right] of files[i]) {
      shape.self = [behind / FILE_SPANS, 0.5 + right / FILE_SPANS, random(), 0];
      addPelican(shape);
    }
  });
  const geometry = shape.geometry();
  geometry.addGroup(0, solidFrom, 0);
  geometry.addGroup(solidFrom, shape.index.length - solidFrom, 1);
  return geometry;
}

const float = (value: number) => (Number.isInteger(value) ? value.toFixed(1) : String(value));

// What tells the rest from a wake in the second shader
const NO_WAKE = '#define NO_WAKE -1000.0';

/** `sky`: the shader text the map's haze is made with. `lines`: of numbers */
export const lifeVertexShader = (sky: string, lines: number) => /* glsl */`
attribute vec4 colour;      // as on the screen, not linear, and how solid
attribute vec4 about;       // the place in a soft shape (127 at its rim), the part, and where its numbers begin
attribute vec4 mine;        // what tells a bird from the others with the same numbers
uniform vec4 uNumbers[${lines}];
uniform float uMetre;       // how long a metre of a whale is drawn, in kilometres
uniform float uPixel;       // the kilometres a pixel covers where the view is centred
uniform float uTime;
uniform float uHazeDistance;
uniform float uLifeShown;
varying vec4 vColour;
varying vec2 vSoft;
varying vec4 vTrail;
${NO_WAKE}
${sky}
const float SEA = ${float(LARGER.sea / 1000)};    // the same from close by
float hump(float from) {
  float share = 1.0 - min(from * from / 0.3844, 1.0);
  return share * share;
}
// How high the middle line of a whale's body is, in its lengths, at a point of its way: below 0 under water
float heightAt(float way) {
  float at = mod(way, ${float(DIVE)});
  float under = 0.09 + 0.10 * smoothstep(5.1, 6.9, at) * (1.0 - smoothstep(10.0, 11.8, at));
  return 0.066 * (hump(at - ${float(BREATHS[0])}) + hump(at - ${float(BREATHS[1])})) + 0.088 * hump(at - ${float(BREATHS[2])}) - under;
}
// The line through four points a third apart
vec2 through(vec4 ab, vec4 cd, float t) {
  float a = t - 1.0 / 3.0;
  float b = t - 2.0 / 3.0;
  float c = t - 1.0;
  return -4.5 * a * b * c * ab.xy + 13.5 * t * b * c * ab.zw - 13.5 * t * a * c * cd.xy + 4.5 * t * a * b * cd.zw;
}
vec2 wayThrough(vec4 ab, vec4 cd, float t, vec2 otherwise) {
  vec2 way = through(ab, cd, t - 0.02) - through(ab, cd, t + 0.02);
  return dot(way, way) > 1e-12 ? normalize(way) : otherwise;
}
void main() {
  int part = int(about.z);
  int first = int(about.w);
  vec4 one = uNumbers[first];
  vec2 soft = about.xy / 127.0;
  vec3 place;
  vec3 tone = colour.rgb;
  float solid = colour.a;
  vTrail = vec4(0.0, 0.0, 0.0, NO_WAKE);
  vSoft = soft;
  // Things on the sea are drawn a little nearer than they are, or its surface would show through them
  float nearer = 0.0004;

  if (part <= ${Part.Blow}) {
    // A whale. Where its snout, its middle (one) and its tail (two) are; its way; the seconds since it breathed out; and
    // (three) where it came up and where it breathed out
    vec4 two = uNumbers[first + 1];
    vec4 three = uNumbers[first + 2];
    float size = ${float(WHALE_LENGTH)} * uMetre;
    // Where they are small on the screen the water hides them less
    float small = 1.0 - smoothstep(14.0, 45.0, size / uPixel);
    float back = part == ${Part.Whale} ? position.x : 0.45;
    vec2 at = one.xy * (1.0 - back) * (1.0 - 2.0 * back) + one.zw * 4.0 * back * (1.0 - back) + two.xy * back * (2.0 * back - 1.0);
    vec2 ahead = normalize(one.xy * (3.0 - 4.0 * back) + one.zw * (8.0 * back - 4.0) + two.xy * (1.0 - 4.0 * back));
    vec2 right = vec2(-ahead.y, ahead.x);
    float since = two.w;
    if (part == ${Part.Whale}) {
      // The tail beats up and down
      float beat = 0.03 * back * back * sin(uTime * 1.7 - back * 3.4);
      float y = (heightAt(two.z - back) + beat + position.z) * size;
      vec2 facing = vec2(colour.r * 2.0 - 1.0, colour.g);
      place = vec3(at.x + right.x * position.y * size, y, at.y + right.y * position.y * size);
      if (y > 0.0) {
        float light = clamp(dot(vec3(right.x * facing.x, facing.y, right.y * facing.x), SUN), 0.0, 1.0);
        tone = mix(vec3(0.173, 0.204, 0.227), vec3(0.439, 0.494, 0.518), light * light);
      } else {
        // Under water it is moved onto the surface along the line of sight, where the land can hide it, and shows the less the
        // deeper it is
        place = mix(place, cameraPosition, -y / (cameraPosition.y - y));
        tone = mix(vec3(0.408, 0.690, 0.706), vec3(0.157, 0.361, 0.416), (0.85 - 0.6 * small) * facing.y * facing.y);
        solid = (0.8 + 0.2 * small) * exp(y / ((0.13 + 0.25 * small) * size));
      }
    } else if (part == ${Part.Glow}) {
      // Water brighter round it than elsewhere, which sets it off
      place = vec3(at.x, 0.0, at.y) + size * (0.85 * soft.y * vec3(ahead.x, 0.0, ahead.y) + 0.30 * soft.x * vec3(right.x, 0.0, right.y));
      solid *= (1.0 + 1.6 * small) * min(exp((heightAt(two.z - 0.4) + 0.09) / 0.2), 1.0);
    } else if (part == ${Part.Foam}) {
      // It comes up in one spot, all its length passing through: there its back leaves foam and rings on the water
      place = vec3(three.x, 0.0, three.y) + size * (0.40 * soft.y * vec3(ahead.x, 0.0, ahead.y) + 0.13 * soft.x * vec3(right.x, 0.0, right.y));
      solid *= sin(3.1416 * clamp((since - 0.4) / 7.0, 0.0, 1.0));
    } else if (part == ${Part.Ring}) {
      float age = clamp((since - position.z) / 7.0, 0.0, 1.0);
      float radius = (0.16 + 0.85 * pow(age, 0.7)) * size + soft.x * max((0.02 + 0.03 * age) * size, 1.1 * uPixel);
      place = vec3(three.x + position.x * radius, 0.0, three.y + position.y * radius);
      solid *= min(age * 6.0, 1.0) * pow(1.0 - age, 1.5) * (1.0 - small);
    } else {
      // What it breathes out: a tall, thin cloud that the wind takes along. From far away it is what tells of a whale, so it
      // stays larger than the whale does
      float metre = max(uMetre, 0.8 * uPixel);
      float high = position.x;
      float age = min(since, 3.4);
      float drift = age * (0.5 + high) * 1.5;
      place = vec3(three.z + 0.64 * drift * metre, (0.8 + 9.0 * high * (1.0 - exp(-3.2 * age))) * metre, three.w - 0.77 * drift * metre);
      place += (0.7 + 1.5 * high + 0.7 * age) * metre * (soft.x * vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]) + soft.y * vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]));
      solid *= (1.0 + 0.5 * small) * min(age * 7.0, 1.0) * pow(1.0 - age / 3.4, 1.4) * (1.0 - 0.35 * high);
    }
  } else if (part <= ${Part.Boat}) {
    // A boat. Where it is and three places on its way behind it, as far as its wake goes (one, two); and (three) its bearing,
    // how fast it goes (0 to 1), how many of its lengths its wake goes, and how many it has come. Last, how long a metre of it is
    vec4 two = uNumbers[first + 1];
    vec4 three = uNumbers[first + 2];
    float metre = uNumbers[first + 3].x;
    // At rest it swings a little
    float bearing = three.x + 0.09 * max(1.0 - 3.0 * three.y, 0.0) * sin(uTime * 0.23 + about.w);
    vec2 ahead = vec2(cos(bearing), sin(bearing));
    if (part == ${Part.Wake}) {
      float size = ${float(BOAT_LENGTH)} * metre;
      float behind = position.x + position.z * max(three.z - 0.6, 0.0);
      float t = clamp(behind / max(three.z, 0.01), 0.0, 1.0);
      vec2 at = behind > 0.0 ? through(one, two, t) : one.xy - ahead * behind * size;
      vec2 way = behind > 0.0 ? wayThrough(one, two, t, ahead) : ahead;
      float from = behind + 0.44;
      // As broad as the waves either side of it, then as the foam alone
      float wide = max(min(0.30 + 0.25 * from, max(6.2 - 0.32 * from, 0.8)), 2.0 * uPixel / size) * step(0.001, three.y);
      place = vec3(at.x - way.y * position.y * wide * size, 0.0, at.y + way.x * position.y * wide * size);
      vTrail = vec4(from, position.y * wide, three.w - behind, pow(three.y, 1.5) * (1.0 - smoothstep(0.7, 1.0, t)));
      vSoft = vec2(0.0);
    } else if (part == ${Part.BoatShadow}) {
      // It lies away from the sun
      vec2 local = vec2(1.75, 5.0) * soft * metre;
      place = vec3(one.x + ahead.x * local.y - ahead.y * local.x + 1.3 * metre, 0.0, one.y + ahead.y * local.y + ahead.x * local.x + 0.75 * metre);
    } else {
      // Its bow rises as it goes, and the swell rocks it
      vec3 local = position;
      local.y += local.z * (0.035 * three.y + 0.014 * sin(uTime * 1.1 + about.w)) + local.x * 0.04 * sin(uTime * 1.4 + 1.7 * about.w);
      place = vec3(one.x + (ahead.x * local.z - ahead.y * local.x) * metre, local.y * metre, one.y + (ahead.y * local.z + ahead.x * local.x) * metre);
      vec3 facing = vec3(ahead.x * soft.y - ahead.y * soft.x, colour.a * 2.0 - 1.0, ahead.y * soft.y + ahead.x * soft.x);
      tone *= 0.60 + 0.20 * facing.y + 0.50 * max(dot(facing, SUN), 0.0);
      solid = 1.0;
      vSoft = vec2(0.0);
    }
  } else {
    float span;
    vec2 ahead;
    float lean;
    float beating;    // how much it beats its wings, or glides
    float beat;
    float seen = 1.0;
    vec3 pale;        // its colour where it is only a speck
    // How many times larger than from close by it is drawn, and its loops or its file with it
    float grown = uMetre / SEA;
    float higher = 0.65 + 0.35 * grown;
    if (part == ${Part.Gull}) {
      // A gull. Its home, how high it flies there, and when that began (one). It goes round in wide loops, and these go slowly
      // round its home, each gull's on another side of it: they keep apart, and never make a swarm
      // The smallest of all, it gets a third larger still where it would be lost
      span = ${float((GULL_SPAN * LARGER.gull) / 1000)} * grown * (1.0 + 0.35 * smoothstep(1.2, 2.5, grown));
      float turn = mine.z < 0.7 ? 1.0 : -1.0;
      float radius = 0.09 + 0.09 * mine.x;
      float angle = turn * ${float(GULL_SPEED)} / radius * uTime + 40.0 * mine.w;
      float side = 6.2832 * mine.y + 0.04 * uTime + one.w;
      vec2 loop = vec2(cos(angle), sin(angle));
      vec2 aside = vec2(cos(side), sin(side));
      vec2 off = grown * (0.3 * aside + radius * loop);
      place = vec3(one.x + off.x, one.z * higher + grown * (0.05 * mine.x + 0.006 * sin(1.7 * angle)), one.y + off.y);
      pale = vec3(0.98, 0.98, 0.97);
      ahead = normalize(turn * ${float(GULL_SPEED)} * vec2(-loop.y, loop.x) + 0.3 * 0.04 * vec2(-aside.y, aside.x));
      lean = 0.34 * turn;
      beating = smoothstep(0.30, 0.55, sin(0.55 * uTime + 40.0 * mine.w));
      beat = 16.3 * uTime + 40.0 * mine.w;
    } else {
      // A pelican. Where the first of its file is and the way it goes, always straight on (one); and how high they fly, when they
      // beat their wings, which goes through the file from the first to the last, and how far they are out of the mist (two).
      // Each keeps its place behind the first, but not quite
      vec4 two = uNumbers[first + 1];
      span = ${float((PELICAN_SPAN * LARGER.pelican) / 1000)} * grown;
      ahead = one.zw;
      float behind = ${float(FILE_SPANS)} * mine.x;
      vec3 loose = 0.12 * sin(vec3(0.47, 0.80, 0.33) * uTime + vec3(17.0, 9.0, 29.0) * mine.z);
      vec2 at = one.xy + span * ((loose.x - behind) * ahead + (${float(FILE_SPANS)} * (mine.y - 0.5) + loose.z) * vec2(-ahead.y, ahead.x));
      pale = vec3(0.80, 0.78, 0.73);
      place = vec3(at.x, two.x * higher + span * (0.5 * mine.z + loose.y), at.y);
      lean = 0.0;
      beating = smoothstep(-0.15, 0.25, sin(0.42 * uTime - 0.3 * behind + two.y));
      beat = 8.8 * uTime - 0.55 * behind;
      seen = two.z;
    }
    // As a sign on a map would be, it is drawn plainer the smaller it is: thicker, since its narrow wings would vanish, and pale,
    // since dark ones would be lost on the sea
    float wide = span / uPixel;
    float thick = clamp(10.0 / wide, 1.0, 2.6);
    tone = mix(tone, pale, 0.9 * (1.0 - smoothstep(4.0, 10.0, wide)));
    solid = seen * smoothstep(0.6, 2.0, wide);
    // Gliding, the wings are bent like an M
    float out_ = position.x;
    float high = position.z;
    if (soft.x > 0.5) {
      float inner = 0.14 + beating * 0.52 * sin(beat);
      float outer = -0.10 + beating * 0.72 * sin(beat - 0.7);
      float arm = min(abs(position.x), ${WRIST});
      float hand = abs(position.x) - arm;
      out_ = sign(position.x) * (arm * cos(inner) + hand * cos(outer));
      high = arm * sin(inner) + hand * sin(outer);
    }
    float side = out_ * cos(lean) + high * sin(lean);
    float along = thick * position.y;
    place += span * vec3(ahead.x * along - ahead.y * side, high * cos(lean) - out_ * sin(lean), ahead.y * along + ahead.x * side);
    vSoft = vec2(0.0);
  }

  vec3 toEye = cameraPosition - place;
  float distance = length(toEye);
  // The air between, as over the ground (regionScene.ts) but half as thick: they are small, and there to be seen
  float haze = 0.5 * pow(distance / uHazeDistance, 2.2);
  vColour = vec4(mix(skyToward(-toEye / distance), pow(tone, vec3(2.2)), exp(-haze * vec3(0.72, 1.0, 1.36))), solid * uLifeShown);
  gl_Position = projectionMatrix * viewMatrix * vec4(place, 1.0);
  gl_Position.z -= nearer;
}`;

/** `noise`: the shader text of the map's own */
export const lifeFragmentShader = (noise: string) => /* glsl */`
varying vec4 vColour;
varying vec2 vSoft;
varying vec4 vTrail;        // a boat's wake, in the boat's lengths: how far behind its bow, how far to the right of its middle line,
                            // a measure along its way that stays with the water; and how strong it is, NO_WAKE for all else
${NO_WAKE}
${noise}
void main() {
  // (taken here: inside a branch slopes are undefined)
  vec2 slope = fwidth(vTrail.xy);
  // (at the rim of a sliver the strength can come out a little below 0)
  if (vTrail.w > 0.5 * NO_WAKE) {
    float strength = clamp(vTrail.w, 0.0, 1.0);
    float from = vTrail.x;
    float side = abs(vTrail.y);
    float pixel = max(slope.x, slope.y);
    float fine = 1.0 - smoothstep(0.05, 0.22, pixel);

    // The water its engine churns: white and closed behind the boat, breaking up into patches as it gets older
    float age = max(from - 0.95, 0.0);
    float grain = 0.5;
    if (fine > 0.0) grain = mix(0.5, 0.62 * noise(vec2(vTrail.z * 3.6, vTrail.y * 9.0)) + 0.38 * noise(vec2(vTrail.z * 9.5, vTrail.y * 23.0) + 7.0), fine);
    float wide = 0.10 + 0.11 * (1.0 - exp(-0.8 * age)) + 0.011 * age;
    float drawn = max(wide, 0.8 * pixel);
    float within = 1.0 - smoothstep(0.45 * drawn, drawn * (0.8 + 0.5 * grain) + 0.5 * pixel, side);
    float left = exp(-age / 4.5);
    float foam = within * step(0.0001, age) * smoothstep(0.92 - 1.1 * left, 1.35 - 1.1 * left, grain + 0.22) * (0.35 + 0.65 * left);
    // and a smooth lane that stays for longer
    float lane = 0.17 * within * smoothstep(0.0, 0.6, age) * exp(-age / 9.0);
    float white = (foam + lane) * mix(1.0, wide / drawn, 0.3);

    // The waves from its bow: foam beside the boat, then short crests one behind the other along two lines, lit on one side
    float away = (side - 0.09 - 0.19 * from) / (0.045 + 0.030 * from);
    float along = exp(-away * away) * (1.0 - smoothstep(8.0, 13.5, from));
    white = max(white, along * exp(-from / 1.3) * (0.35 + 0.9 * grain) * smoothstep(0.0, 0.25, from));
    float crest = sin((0.643 * from - 0.766 * side) * 22.0 + 2.2 * grain);
    float swell = along * exp(-from / 6.0) * mix(0.35, crest, fine);
    white = max(white, 0.30 * max(swell, 0.0));
    float dark = 0.30 * max(-swell, 0.0) * (1.0 - white);

    float shown = white + dark;
    if (shown * strength < 0.004) discard;
    gl_FragColor = vec4(mix(vec3(0.010, 0.050, 0.085), vColour.rgb, white / shown), min(shown, 1.0) * strength * vColour.a);
  } else {
    float inside = max(1.0 - dot(vSoft, vSoft), 0.0);
    gl_FragColor = vec4(vColour.rgb, vColour.a * inside * inside * (3.0 - 2.0 * inside));
  }
  #include <colorspace_fragment>
}`;

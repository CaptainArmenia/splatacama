import * as THREE from 'three';
import {
  BOAT_LENGTH, BREATHS, DIVE, LARGER, lifeFragmentShader, lifeGeometry, lifeVertexShader, NUMBERS, PELICAN_SPEED, WAKE, WHALE_LENGTH,
  type BoatLook, type FileShape,
} from './lifeShapes';
import { Route, type Place, type Spot } from './route';

// What lives on the map: fin whales, the boats of the two landing places, gulls and pelicans. They are signs, as the pins are,
// not something seen in the pictures. Up close each has its size among the houses, a few times larger than life (LARGER); as one
// goes back they shrink on the screen, but not as fast as the land (grownAt). And each has its place: none of them comes out of
// nothing or goes, wherever one looks.
// Nothing here asks for a frame or a file: they move on in the frames the map draws anyway for its sea. A frame works out
// where each one is; its shape and the way it moves are the graphics chip's (lifeShapes.ts). Kilometres, x east, y up, z south.

const { clamp, euclideanModulo } = THREE.MathUtils;

/** A whale: where its middle is, its length on the map, and whether it is up to breathe */
export interface SeenWhale { x: number; z: number; length: number; breathing: boolean }

export interface Life {
  mesh: THREE.Mesh;
  /** Moves everything on by so many seconds, for a view in which a pixel covers so many kilometres; `shown` from 0 to 1 */
  update: (seconds: number, pixel: number, shown: number) => void;
  whales: readonly SeenWhale[];
  dispose: () => void;
}

// The kilometres a metre on the sea takes on the map, seen from close by
const METRE = LARGER.sea / 1000;
// Close by is where a pixel covers fewer kilometres than this: from about 2 km away on a laptop
const CLOSE_BY = 0.0014;
/**
 * How many times larger than from close by all that lives on the map is drawn, where a pixel covers so many kilometres: enough
 * to be seen. It is one number for everything, so that nothing looks like a giant beside the rest: from anywhere a whale is as
 * long as two and a half boats, as in life, and a gull spans half of one or a little more. They go as many times faster, too
 */
export const grownAt = (pixel: number) => Math.max(pixel / CLOSE_BY, 1) ** 0.65;
// At anchor there is only room for boats so many times larger; one that leaves gets larger by 1 every so many kilometres
const ROOM = 1.5;
const CLEARING = 0.13;
/** The same for a boat that is so many kilometres from its anchorage */
export const boatGrownAt = (grown: number, off: number) => Math.min(grown, ROOM + off / CLEARING);

// Metres a second
const WHALE_SPEED = 3;
const BOAT_SPEED = 9;
// The metres a boat takes to get to its speed, or to stop
const BOAT_EASING = 45;
// A boat lets another one pass that comes as close as this many metres
const PASSING = 45;

// The whales' rounds over deep water, where the boats look for them: off the village, north and south of it, and before Isla
// Damas; and where in its dive each begins
export const WHALE_ROUTES: { spots: Spot[]; way: number }[] = [
  { spots: [[-9.3, -0.4], [-8.2, 0.9], [-6.6, 0.7], [-5.9, -0.7], [-6.8, -1.9], [-8.5, -1.7]], way: 0.4 },
  { spots: [[-8.9, 8.1], [-7.9, 9.3], [-6.9, 8.6], [-7.1, 7.3], [-8.2, 6.9]], way: 7.6 },
  { spots: [[-8.6, -5.6], [-7.3, -4.4], [-6.3, -5.7], [-6.4, -7.6], [-7.7, -8.6], [-9, -7.3]], way: 4.2 },
  { spots: [[-7.1, -14.5], [-6.1, -13.6], [-5, -14.1], [-4.9, -15], [-5.9, -15.5], [-6.9, -15.2]], way: 10.3 },
];

// The boats, painted as those in the drone's photo of the caleta (31 October 2026), with a white arch or without
const NAVY: BoatLook = { band: [44, 52, 118], hull: [122, 36, 46], inside: [206, 208, 204], arch: true, crew: 9 };
const RED_ON_WHITE: BoatLook = { band: [176, 42, 46], hull: [228, 234, 236], inside: [212, 216, 212], arch: true, crew: 9 };
const ORANGE: BoatLook = { band: [222, 146, 42], hull: [178, 98, 90], inside: [206, 186, 148], flag: true, crew: 2 };
const YELLOW: BoatLook = { band: [214, 160, 40], hull: [206, 148, 34], inside: [198, 180, 140], flag: true, crew: 2 };
const YELLOW_ON_RED: BoatLook = { band: [212, 168, 44], hull: [138, 36, 46], inside: [204, 200, 188], crew: 0 };
const MAROON: BoatLook = { band: [134, 34, 48], hull: [120, 30, 44], inside: [200, 196, 190], crew: 0 };
const PALE: BoatLook = { band: [214, 228, 224], hull: [178, 208, 204], inside: [196, 204, 202], crew: 0 };
const TURQUOISE: BoatLook = { band: [92, 198, 188], hull: [72, 172, 166], inside: [172, 138, 104], crew: 2 };
const WHITE_ON_BLUE: BoatLook = { band: [232, 238, 240], hull: [58, 108, 178], inside: [208, 212, 210], arch: true, crew: 9 };

// Each boat's round: from where it lies at anchor out, to where it stops for a while, and back. It turns at its anchorage, so
// that is the first point, between the way in and the way out. In Caleta Chañaral de Aceituno they lie north of the pier; the
// way in passes north of the rock before it, the way out south
const TURN = [[0, 0], [-0.0082, -0.0198], [-0.028, -0.028]] as const;
const round = ([east, north]: Spot, ...out: Spot[]): Spot[] => [
  ...TURN.map(([x, y]) => [east + x, north + y] as const), ...out, ...TURN.slice(1).reverse().map(([x, y]) => [east + x, north - y] as const),
];
const caleta = (east: number, ...out: Spot[]) => round([east, 0.409], [-3.24, 0.352], [-3.47, 0.42], [-3.8, 0.58], ...out, [-3.8, 0.73], [-3.45, 0.525], [-3.27, 0.466]);
const choros = (east: number, ...out: Spot[]) => round([east, -18.34], [-0.99, -18.37], ...out, [-1.02, -18.285]);
export const BOATS: { spots: Spot[]; stop: Spot; look: BoatLook }[] = [
  // To Isla Chañaral, along its sheltered side, and back
  { spots: caleta(-3.118, [-4.2, 0.64], [-5.1, 1.4], [-6.7, 2.8], [-8.4, 4.1], [-9.5, 4.9], [-9.6, 5.8], [-8.6, 6], [-6.9, 4.7], [-5.1, 2.9], [-4.2, 1.5]), stop: [-9.5, 4.9], look: NAVY },
  // West, to look for whales
  { spots: caleta(-3.146, [-4.2, 0.56], [-4.6, 0.1], [-5, -0.8], [-5.7, -1.2], [-6.1, -0.4], [-5.7, 0.7], [-4.9, 1.05], [-4.2, 0.86]), stop: [-5.7, -1.2], look: RED_ON_WHITE },
  // North along the cliffs
  { spots: caleta(-3.174, [-4.3, 0.72], [-5.1, 1.8], [-5.6, 3.6], [-5.9, 5.6], [-6, 7.2], [-5.5, 7.7], [-5.1, 6.4], [-4.8, 4.4], [-4.4, 2.4], [-4, 1.15]), stop: [-5.5, 7.7], look: ORANGE },
  // Round the point to the bay south of the village
  { spots: caleta(-3.202, [-4.15, 0.52], [-4.4, 0.1], [-4.4, -0.6], [-3.8, -1.4], [-2.8, -1.95], [-2.3, -2.7], [-3, -3.3], [-4.2, -2.7], [-5.1, -1.5], [-5.3, 0.2], [-4.8, 0.95], [-4.2, 0.85]), stop: [-2.3, -2.7], look: YELLOW },
  // From Punta de Choros past Isla Choros to Isla Damas
  { spots: choros(-0.86, [-1.7, -18.45], [-2.8, -18.7], [-4.2, -19.4], [-5.6, -20.2], [-6.6, -20], [-6.4, -19.1], [-5.4, -18.4], [-5.45, -17.2], [-4.6, -17.2], [-3, -17.7], [-1.7, -18.1]), stop: [-5.45, -17.2], look: WHITE_ON_BLUE },
  // From Punta de Choros north
  { spots: choros(-0.888, [-1.6, -18.35], [-2.4, -17.7], [-3, -16.7], [-3.8, -15.7], [-4.3, -14.6], [-3.9, -14.3], [-3.1, -15.3], [-2.3, -16.4], [-1.9, -17.4], [-1.5, -18]), stop: [-3.9, -14.3], look: TURQUOISE },
];
// Those that stay at anchor, and the bearing of their bows (0 east, a quarter turn south)
export const MOORED: { at: Spot; bearing: number; look: BoatLook }[] = [
  { at: [-3.088, 0.422], bearing: 2.7, look: YELLOW_ON_RED },
  { at: [-3.084, 0.386], bearing: 3, look: PALE },
  { at: [-3.108, 0.362], bearing: 2.8, look: MAROON },
  { at: [-0.812, -18.352], bearing: 2.5, look: ORANGE },
  { at: [-0.79, -18.384], bearing: 2.9, look: PALE },
];

// The gulls' homes, off the shore, where they can be seen against the water: how high there they fly (metres above the sea as the map
// draws it) and how many. Only a few, far apart: more than these, or two homes close to each other, look like a swarm from far away
export const GULLS: { home: Spot; height: number; count: number }[] = [
  { home: [-3.65, 0.45], height: 90, count: 3 },
  { home: [-4.6, 5.6], height: 220, count: 2 },
  { home: [-9.5, 4.6], height: 230, count: 3 },
  { home: [-5.8, 13.8], height: 150, count: 2 },
  { home: [-1.4, -2.5], height: 90, count: 2 },
  { home: [-3.6, -5.3], height: 120, count: 2 },
  { home: [-5, -9.4], height: 130, count: 1 },
  { home: [-1.5, -18.2], height: 90, count: 2 },
  { home: [-6.4, -17.2], height: 110, count: 2 },
  { home: [-2.5, -19.9], height: 120, count: 1 },
  { home: [-7.6, -19.9], height: 230, count: 3 },
];

// How pelicans keep together, in spans behind the first and to its right: an arrow, with more of them on one side or on both alike
const arrow = (left: number, right: number): FileShape => [
  [0, 0], ...Array.from({ length: left }, (_, i) => [1.15 * (i + 1), -(i + 1)] as const), ...Array.from({ length: right }, (_, i) => [1.15 * (i + 1), i + 1] as const),
];
// Each file of them flies in a straight line past the whole coast, out of the mist at one end of the map and into that at the other:
// three to the south not far from the shore, and one to the north over the islands, whose line crosses none of the others. The hills
// under their lines are lower than they fly: `height`, in metres above the sea as the map draws it. They take turns, in this order
export const FILES: { from: Spot; to: Spot; height: number; shape: FileShape }[] = [
  { from: [-7.9, 52], to: [-2.3, -42], height: 110, shape: arrow(4, 4) },
  { from: [-5.2, -42], to: [-12.8, 52], height: 100, shape: arrow(5, 5) },
  { from: [-10.8, 52], to: [-1.4, -42], height: 80, shape: arrow(2, 5) },
  { from: [-9.3, 52], to: [-1.8, -42], height: 100, shape: arrow(3, 3) },
];
// Within so many kilometres of either end the mist takes them in
const INTO_MIST = 12;
// There is one file on the map at a time, and the next one sets out when it is gone. Only one time in so many (SELDOM) the next one
// follows as soon as it has this share of its way behind it: then there are two for a while, never three
const SELDOM = 1 / 15;
const FOLLOWING = 0.2;
// The share of its way the first one has behind it when the map opens: there it comes into the opening view
const BEGUN = 0.38;

export interface Boat extends Place {
  route: Route;
  // How far along its round it stops, where it is, and for how many seconds it still waits there
  stop: number;
  along: number;
  wait: number;
  // From 0 standing to 1 at full speed
  pace: number;
  // From 0 to 1, how much it holds back to let another one pass
  held: number;
  // How far it has come, in its own lengths as they were drawn: what the foam of its wake goes by
  come: number;
}

export const boatOn = (route: Route, stop: number, along: number): Boat => ({ ...route.at(along, { x: 0, z: 0, east: 0, south: 0 }), route, stop, along, wait: 0, pace: 1, held: 0, come: 0 });

/** Whether a boat, the i-th, lets another one pass: one before it in the list, under way close by and not behind it */
export function letsPass(boats: readonly Boat[], i: number, grown: number): boolean {
  const boat = boats[i];
  return boats.some(({ x, z, wait }, k) => {
    if (k >= i || wait > 0) return false;
    const away = Math.hypot(x - boat.x, z - boat.z);
    return away < PASSING * METRE * grown && (x - boat.x) * boat.east + (z - boat.z) * boat.south > -0.3 * away;
  });
}

/** Moves a boat on along its round, which begins and ends at its anchorage; `grown`: see grownAt */
export function sail(boat: Boat, seconds: number, grown: number, pause: () => number) {
  if (boat.wait > 0) {
    boat.wait -= seconds;
    boat.pace = 0;
    return;
  }
  const out = boat.along < boat.stop;
  const [last, next] = out ? [0, boat.stop] : [boat.stop, boat.route.length];
  boat.pace = clamp(Math.min(boat.along - last, next - boat.along) / (BOAT_EASING * METRE * grown), 0.12, 1) * (1 - 0.85 * boat.held);
  const went = BOAT_SPEED * boat.pace * seconds;
  boat.along += went * METRE * grown;
  boat.come += went / BOAT_LENGTH;
  if (boat.along < next) return;
  boat.along = out ? boat.stop : 0;
  boat.wait = pause();
}

/** Seconds since a whale at a point of its dive breathed out; far too many when it hasn't lately */
export function sinceBreath(way: number): number {
  // Its blowhole comes out a little before the middle of the arch its back makes
  const lengths = way + 0.12 - ([...BREATHS].reverse().find(at => way >= at - 0.12) ?? -Infinity);
  return Math.min((lengths * WHALE_LENGTH) / WHALE_SPEED, 999);
}

interface Whale {
  route: Route;
  along: number;
  way: number;
  // When it last breathed out, in seconds ago, and how far along its snout was then
  since: number;
  breathed: number;
  seen: SeenWhale;
}

/** `sky`: the map's shader text and uniforms for its haze and time, and its noise */
export function createLife(sky: { text: string; noise: string; uniforms: Record<string, THREE.IUniform> }, random: () => number = Math.random): Life {
  const whales: Whale[] = WHALE_ROUTES.map(({ spots, way }) => {
    const route = new Route(spots, true);
    return { route, along: random() * route.length, way, since: 0, breathed: 0, seen: { x: 0, z: 0, length: 0, breathing: false } };
  });
  // They begin spread over their rounds, the first one just leaving
  const boats: Boat[] = BOATS.map(({ spots, stop }, i) => {
    const route = new Route(spots, true, 0.006);
    return boatOn(route, route.nearest(stop), route.length * euclideanModulo(0.02 + i * 0.47, 1));
  });
  // The file that set out last, and the share of its way after which the next one does. Those that wait are at the end of theirs, in
  // the mist
  let latest = Math.floor(random() * FILES.length);
  let until = 1;
  const files = FILES.map(({ from: [x, north], to }, i) => {
    const length = Math.hypot(to[0] - x, to[1] - north);
    return { x, z: -north, east: (to[0] - x) / length, south: (north - to[1]) / length, length, along: i === latest ? BEGUN * length : length };
  });

  const firstMoored = boats.length * NUMBERS.boat;
  const firstWhale = firstMoored + MOORED.length * NUMBERS.boat;
  const firstGulls = firstWhale + whales.length * NUMBERS.whale;
  const firstFile = firstGulls + GULLS.length * NUMBERS.gulls;
  const lines = firstFile + files.length * NUMBERS.file;
  const numbers = new Float32Array(lines * 4);
  // These stay as they are
  MOORED.forEach(({ at: [east, north], bearing }, i) => {
    numbers.set([east, -north, east, -north, east, -north, east, -north, bearing, 0, 0, 0], (firstMoored + i * NUMBERS.boat) * 4);
  });
  GULLS.forEach(({ home: [east, north], height }, i) => numbers.set([east, -north, height / 1000, random() * 7], (firstGulls + i * NUMBERS.gulls) * 4));
  files.forEach(({ east, south }, i) => numbers.set([0, 0, east, south, FILES[i].height / 1000, i * 1.9], (firstFile + i * NUMBERS.file) * 4));

  const uniforms = { ...sky.uniforms, uNumbers: { value: numbers }, uMetre: { value: 0 }, uPixel: { value: 0 }, uLifeShown: { value: 0 } };
  const geometry = lifeGeometry([...BOATS, ...MOORED].map(({ look }) => look), whales.length, GULLS.map(({ count }) => count), FILES.map(({ shape }) => shape), random);
  // What is soft lies over what is behind it; what is solid hides it
  const materials = [false, true].map(depthWrite => new THREE.ShaderMaterial({
    uniforms, vertexShader: lifeVertexShader(sky.text, lines), fragmentShader: lifeFragmentShader(sky.noise), transparent: true, depthWrite,
  }));
  const mesh = new THREE.Mesh(geometry, materials);
  mesh.frustumCulled = false;
  mesh.matrixAutoUpdate = false;

  const place: Place = { x: 0, z: 0, east: 0, south: 0 };
  /** Writes where a route is at some point of it, as the numbers `at` and `at + 1` */
  const put = (route: Route, along: number, at: number) => {
    route.at(along, place);
    numbers[at] = place.x;
    numbers[at + 1] = place.z;
  };

  const placeBoat = (boat: Boat, at: number, grown: number) => {
    const metre = METRE * grown;
    const length = BOAT_LENGTH * metre;
    // Its wake begins where it last stood. From far away it is shorter for the boat's size, or it would reach across the bay
    const wake = Math.min((WAKE * length) / grown ** 0.6, boat.along < boat.stop ? boat.along : boat.along - boat.stop);
    for (let i = 1; i < 4; i++) put(boat.route, boat.along - (i / 3) * wake, at + i * 2);
    boat.route.at(boat.along, boat);
    numbers[at] = boat.x;
    numbers[at + 1] = boat.z;
    numbers[at + 8] = Math.atan2(boat.south, boat.east);
    numbers[at + 9] = boat.wait > 0 ? 0 : boat.pace;
    numbers[at + 10] = wake / length;
    numbers[at + 11] = boat.come;
    numbers[at + 12] = metre;
  };

  const placeWhale = (whale: Whale, at: number, length: number) => {
    const { route, along, way, seen } = whale;
    const since = sinceBreath(way);
    if (since < whale.since) whale.breathed = along;
    whale.since = since;
    put(route, along, at);
    put(route, along - 0.5 * length, at + 2);
    Object.assign(seen, { x: place.x, z: place.z, length, breathing: since < 9 });
    put(route, along - length, at + 4);
    numbers[at + 6] = way;
    numbers[at + 7] = since;
    // It comes up a little further on than its snout was; the blowhole is a sixth of its length behind that
    put(route, whale.breathed + 0.12 * length, at + 8);
    put(route, whale.breathed - 0.17 * length, at + 10);
  };

  const pause = () => 12 + random() * 25;
  return {
    mesh,
    whales: whales.map(({ seen }) => seen),
    update(seconds, pixel, shown) {
      const grown = grownAt(pixel);
      uniforms.uMetre.value = METRE * grown;
      uniforms.uPixel.value = pixel;
      uniforms.uLifeShown.value = shown;
      boats.forEach((boat, i) => {
        const size = boatGrownAt(grown, Math.min(boat.along, boat.route.length - boat.along));
        boat.held = clamp(boat.held + (letsPass(boats, i, size) ? 1 : -1) * seconds, 0, 1);
        sail(boat, seconds, size, pause);
        placeBoat(boat, i * NUMBERS.boat * 4, size);
      });
      for (let at = firstMoored; at < firstWhale; at += NUMBERS.boat) numbers[at * 4 + 12] = METRE * boatGrownAt(grown, 0);
      whales.forEach((whale, i) => {
        whale.way = euclideanModulo(whale.way + (WHALE_SPEED * seconds) / WHALE_LENGTH, DIVE);
        whale.along = euclideanModulo(whale.along + WHALE_SPEED * METRE * grown * seconds, whale.route.length);
        placeWhale(whale, (firstWhale + i * NUMBERS.whale) * 4, WHALE_LENGTH * METRE * grown);
      });
      const last = files[latest];
      if (last.along >= until * last.length) {
        // (one that follows another is not followed itself)
        until = until === 1 && random() < SELDOM ? FOLLOWING : 1;
        latest = (latest + 1) % files.length;
        files[latest].along = 0;
      }
      files.forEach((file, i) => {
        file.along = Math.min(file.along + PELICAN_SPEED * grown * seconds, file.length);
        const at = (firstFile + i * NUMBERS.file) * 4;
        numbers[at] = file.x + file.east * file.along;
        numbers[at + 1] = file.z + file.south * file.along;
        numbers[at + 6] = Math.min(file.along / INTO_MIST, (file.length - file.along) / INTO_MIST, 1);
      });
    },
    dispose() {
      geometry.dispose();
      materials.forEach(material => material.dispose());
    },
  };
}

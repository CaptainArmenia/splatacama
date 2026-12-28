import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { boatGrownAt, boatOn, BOATS, createLife, FILES, grownAt, GULLS, letsPass, MOORED, sail, sinceBreath, WHALE_ROUTES } from './life';
import { BREATHS, DIVE, LARGER, NUMBERS, PELICAN_SPEED, WHALE_LENGTH } from './lifeShapes';
import { REGION } from './region';
import { Route } from './route';

// The kilometres a pixel covers from so many kilometres away, in a window 860 pixels high
const from = (distance: number) => 0.000711 * distance;
const life = (random = () => 0.4) => createLife({ text: '', noise: '', uniforms: { uTime: { value: 0 } } }, random);
const material = (made: ReturnType<typeof life>) => (made.mesh.material as THREE.ShaderMaterial[])[0];
const numbersOf = (made: ReturnType<typeof life>) => material(made).uniforms.uNumbers.value as Float32Array;
const firstWhale = (BOATS.length + MOORED.length) * NUMBERS.boat;
const firstGulls = firstWhale + WHALE_ROUTES.length * NUMBERS.whale;
const firstFile = firstGulls + GULLS.length * NUMBERS.gulls;

describe('sizes', () => {
  // Those of a whale on the screen, in pixels
  const whale = (distance: number) => (WHALE_LENGTH * LARGER.sea * grownAt(from(distance))) / 1000 / from(distance);

  it('are true to the map from close by', () => {
    for (const distance of [0, 1.4, 1.9]) expect(grownAt(from(distance))).toBe(1);
  });

  it('shrink on the screen as one goes back, but less than the land does', () => {
    for (let distance = 2.1; distance < 95; distance *= 1.1) {
      expect(whale(distance * 1.1)).toBeLessThan(whale(distance));
      expect(grownAt(from(distance * 1.1))).toBeGreaterThan(grownAt(from(distance)));
    }
  });

  it('are enough to see a whale from the opening view, and no more', () => {
    expect(whale(44.5)).toBeGreaterThan(12);
    expect(whale(44.5)).toBeLessThan(20);
  });

  it('leave the boats at anchor room, and give them that of the rest once they are out', () => {
    const grown = grownAt(from(44.5));
    expect(boatGrownAt(grown, 0)).toBeLessThan(2);
    expect(boatGrownAt(grown, 1)).toBe(grown);
    expect(boatGrownAt(1, 0)).toBe(1);
  });
});

describe('sail', () => {
  const round = new Route([[0, 0], [2, 1], [4, 0], [2, -1]], true);
  const setOut = () => boatOn(round, round.nearest([4, 0]), 0);

  it('takes a boat out, lets it wait there, and back to where it began', () => {
    const boat = setOut();
    const stops: number[] = [];
    let before = 0;
    for (let i = 0; i < 40000 && stops.length < 4; i++) {
      sail(boat, 0.05, 2, () => 3);
      if (boat.wait > 0 && before <= 0) stops.push(boat.along);
      before = boat.wait;
    }
    expect(stops).toEqual([boat.stop, 0, boat.stop, 0]);
  });

  it('is slow near its stops and when it holds back, and fast otherwise', () => {
    const boat = setOut();
    sail(boat, 0.05, 1, () => 3);
    expect(boat.pace).toBeLessThan(0.2);
    boat.along = boat.stop / 2;
    sail(boat, 0.05, 1, () => 3);
    expect(boat.pace).toBe(1);
    boat.held = 1;
    sail(boat, 0.05, 1, () => 3);
    expect(boat.pace).toBeLessThan(0.2);
  });
});

describe('letsPass', () => {
  const line = new Route([[0, 0], [10, 0]]);
  const [first, second] = [boatOn(line, 10, 1.05), boatOn(line, 10, 1)];

  it('has the later of two boats in the list wait for the one close ahead of it', () => {
    expect(letsPass([first, second], 1, 1)).toBe(true);
    expect(letsPass([first, second], 0, 1)).toBe(false);
  });

  it('minds none that is far off, behind, or at rest', () => {
    expect(letsPass([boatOn(line, 10, 2), second], 1, 1)).toBe(false);
    expect(letsPass([boatOn(line, 10, 0.95), second], 1, 1)).toBe(false);
    expect(letsPass([{ ...first, wait: 5 }, second], 1, 1)).toBe(false);
  });

  it('keeps them farther from each other the larger they are drawn', () => {
    const ahead = boatOn(line, 10, 1.4);
    expect(letsPass([ahead, second], 1, 1)).toBe(false);
    expect(letsPass([ahead, second], 1, 5)).toBe(true);
  });
});

describe('sinceBreath', () => {
  it('counts from each of the three breaths in a dive', () => {
    for (const breath of BREATHS) {
      expect(sinceBreath(breath - 0.13)).toBeGreaterThan(9);
      expect(sinceBreath(breath - 0.11)).toBeCloseTo(0.07, 1);
    }
    expect(sinceBreath(0)).toBeGreaterThan(100);
    expect(sinceBreath(DIVE - 0.01)).toBeGreaterThan(9);
  });
});

describe('createLife', () => {
  it('keeps everything on the coast the map shows closely', () => {
    const { west, east, south, north } = REGION.coastExtent;
    const spots = [...[...WHALE_ROUTES, ...BOATS].flatMap(route => route.spots), ...MOORED.map(({ at }) => at), ...GULLS.map(({ home }) => home)];
    for (const [x, y] of spots) expect(x > west && x < east && y > south && y < north, `${x}, ${y}`).toBe(true);
    // A boat stops at a point of its own way
    for (const { spots: way, stop } of BOATS) expect(way).toContainEqual(stop);
  });

  it('gives the shader as many numbers as its shapes ask for, all of them numbers, for minutes on end', () => {
    const made = life();
    const numbers = numbersOf(made);
    const about = made.mesh.geometry.getAttribute('about');
    const last = Math.max(...Array.from({ length: about.count }, (_, i) => about.getW(i)));
    expect((last + NUMBERS.file) * 4).toBe(numbers.length);
    expect(last + NUMBERS.file).toBe(firstFile + FILES.length * NUMBERS.file);
    expect(material(made).vertexShader).toContain(`uNumbers[${numbers.length / 4}]`);
    for (let i = 0; i < 6000; i++) {
      made.update(0.04, from(i % 3 ? 44.5 : 3), 1);
      if (i % 50 === 0) expect(numbers.every(Number.isFinite)).toBe(true);
    }
    made.dispose();
  });

  it('never lets anything jump, also while the view goes in and out', () => {
    let seed = 7;
    const made = life(() => (seed = (seed * 16807) % 2147483647) / 2147483647);
    const numbers = numbersOf(made);
    // The places of the boats and whales, and of the first pelican of each file
    const places = [...BOATS.map((_, k) => k * NUMBERS.boat), ...WHALE_ROUTES.map((_, k) => firstWhale + k * NUMBERS.whale), ...FILES.map((_, k) => firstFile + k * NUMBERS.file)];
    made.update(0.04, from(3), 1);
    let before = numbers.slice();
    let farthest = 0;
    for (let i = 0; i < 20000; i++) {
      const pixel = from(1.4 * 60 ** (0.5 - 0.5 * Math.cos(i / 300)));
      made.update(0.04, pixel, 1);
      for (const at of places) {
        // (a file begins its line again where the mist hides it)
        if (at >= firstFile && numbers[at * 4 + 6] < 0.1) continue;
        const went = Math.hypot(numbers[at * 4] - before[at * 4], numbers[at * 4 + 1] - before[at * 4 + 1]);
        farthest = Math.max(farthest, went / grownAt(pixel));
      }
      before = numbers.slice();
    }
    // At most as far as the fastest of them, a pelican, gets in that time
    expect(farthest).toBeLessThan(PELICAN_SPEED * 0.041);
  });

  it('keeps whales and boats at sea in proportion from anywhere, and the gulls at home', () => {
    const made = life();
    const numbers = numbersOf(made);
    const homes = () => Array.from(numbers.slice(firstGulls * 4, firstFile * 4));
    const metre = (boat: number) => numbers[(boat * NUMBERS.boat + 3) * 4];
    made.update(0.04, from(1.4), 1);
    const before = homes();
    for (const distance of [1.4, 8, 44.5, 95]) {
      made.update(0.04, from(distance), 1);
      const { uMetre } = material(made).uniforms;
      // (the second boat begins half way round, the ones after BOATS lie at anchor)
      expect(metre(1)).toBeCloseTo(uMetre.value, 6);
      expect(made.whales[0].length).toBeCloseTo(WHALE_LENGTH * uMetre.value, 6);
      MOORED.forEach((_, k) => expect(metre(BOATS.length + k)).toBeLessThan((2 * LARGER.sea) / 1000));
      expect(homes()).toEqual(before);
    }
  });

  it('has only a few gulls together', () => {
    for (const { home: [east, north], count } of GULLS) {
      expect(count).toBeLessThan(4);
      for (const { home } of GULLS) if (home[0] !== east) expect(Math.hypot(home[0] - east, home[1] - north)).toBeGreaterThan(1.5);
    }
  });

  it('flies every file of pelicans straight on, from the mist on one side of the map into that on the other', () => {
    const made = life();
    const numbers = numbersOf(made);
    const { coastExtent } = REGION;
    const hidden = new Set<number>();
    const inSight = new Set<number>();
    for (let i = 0; i < 6000; i++) {
      made.update(0.2, from(44.5), 1);
      FILES.forEach(({ from: [x, north], to: [toX, toNorth] }, k) => {
        const at = (firstFile + k * NUMBERS.file) * 4;
        const length = Math.hypot(toX - x, toNorth - north);
        const [way, aside] = [[toX - x, north - toNorth], [toNorth - north, toX - x]].map(([a, b]) => ((numbers[at] - x) * a + (numbers[at + 1] + north) * b) / length);
        expect(Math.abs(aside)).toBeLessThan(0.001);
        expect(numbers[at + 2]).toBeCloseTo((toX - x) / length, 5);
        expect(numbers[at + 3]).toBeCloseTo((north - toNorth) / length, 5);
        // In full sight all along the coast, out of sight at either end
        const shown = numbers[at + 6];
        if (-numbers[at + 1] > coastExtent.south && -numbers[at + 1] < coastExtent.north) expect(shown).toBe(1);
        if (Math.min(way, length - way) < 0.12) expect(shown).toBeLessThan(0.02);
        if (shown < 0.02) hidden.add(k);
        if (shown === 1) inSight.add(k);
      });
    }
    // Each has had its turn
    expect(hidden.size).toBe(FILES.length);
    expect(inSight.size).toBe(FILES.length);
  });

  it('has one file of pelicans on the map at a time, very seldom two, and never more', () => {
    // The share of the time with none, one, two... of them out of the mist, or partly
    const shares = (random: () => number) => {
      const made = life(random);
      const numbers = numbersOf(made);
      const steps = [0, 0, 0, 0, 0];
      for (let i = 0; i < 30000; i++) {
        made.update(2, from(44.5), 1);
        steps[FILES.filter((_, k) => numbers[(firstFile + k * NUMBERS.file) * 4 + 6] > 0).length]++;
      }
      return steps.map(count => count / 30000);
    };
    let seed = 7;
    const [none, one, two, ...more] = shares(() => (seed = (seed * 16807) % 2147483647) / 2147483647);
    expect(none).toBeLessThan(0.02);
    expect(one).toBeGreaterThan(0.9);
    expect(two).toBeGreaterThan(0.02);
    expect(two).toBeLessThan(0.08);
    expect(more).toEqual([0, 0]);
    // However the dice fall
    expect(shares(() => 0).slice(3)).toEqual([0, 0]);
    expect(shares(() => 0.99)[2]).toBe(0);
  });

  it('tells where the whales are, and which are up to breathe', () => {
    const made = life();
    made.update(0.04, from(8), 1);
    expect(made.whales).toHaveLength(WHALE_ROUTES.length);
    const breaths = new Set<number>();
    for (let i = 0; i < 3000; i++) {
      made.update(0.04, from(8), 1);
      made.whales.forEach(({ breathing }, k) => breathing && breaths.add(k));
    }
    expect(breaths.size).toBe(WHALE_ROUTES.length);
  });
});

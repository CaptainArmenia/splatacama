import { describe, expect, it } from 'vitest';
import { Route, type Place, type Spot } from './route';

const at = (route: Route, along: number) => route.at(along, { x: 0, z: 0, east: 0, south: 0 } as Place);

describe('Route', () => {
  const line = new Route([[0, 0], [1, 0], [3, 0]]);
  const round: Spot[] = [[0, 1], [1, 0], [0, -1], [-1, 0]];

  it('goes through its points at an even pace, north being up', () => {
    expect(line.length).toBeCloseTo(3, 2);
    expect(at(line, 1.5)).toMatchObject({ x: expect.closeTo(1.5, 2), z: expect.closeTo(0, 5), east: expect.closeTo(1, 5) });
    const north = new Route([[0, 0], [0, 2]]);
    expect(at(north, 1)).toMatchObject({ z: expect.closeTo(-1, 2), south: expect.closeTo(-1, 5) });
  });

  it('stops at its ends, or goes round and round', () => {
    expect(at(line, -5).x).toBeCloseTo(0, 5);
    expect(at(line, 99).x).toBeCloseTo(3, 5);
    const circle = new Route(round, true);
    const { x, z } = at(circle, 0.3);
    expect(at(circle, 0.3 + circle.length)).toMatchObject({ x: expect.closeTo(x, 4), z: expect.closeTo(z, 4) });
    expect(at(circle, 0.3 - circle.length)).toMatchObject({ x: expect.closeTo(x, 4), z: expect.closeTo(z, 4) });
  });

  it('turns without a jerk, also where it closes', () => {
    const circle = new Route(round, true);
    let sharpest = 1;
    for (let along = 0; along < circle.length * 1.2; along += 0.004) {
      const a = at(circle, along);
      const b = at(circle, along + 0.004);
      sharpest = Math.min(sharpest, a.east * b.east + a.south * b.south);
    }
    expect(sharpest).toBeGreaterThan(0.9995);
  });

  it('finds the point of it nearest to a place', () => {
    expect(line.nearest([1.2, 4])).toBeCloseTo(1.2, 1);
  });
});

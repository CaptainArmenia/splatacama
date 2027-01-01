import { describe, expect, it } from 'vitest';
import { type CoastFacts, readCoast } from './farCoast';

// A file with these facts and distances, as the pipeline writes it
function file(facts: CoastFacts, distances: number[]) {
  let json = JSON.stringify(facts);
  while (json.length % 4) json += ' ';
  const bytes = new ArrayBuffer(4 + json.length + distances.length * 2);
  new Uint32Array(bytes, 0, 1)[0] = json.length;
  new Uint8Array(bytes, 4, json.length).set(new TextEncoder().encode(json));
  new Uint16Array(bytes, 4 + json.length).set(distances);
  return bytes;
}

const facts: CoastFacts = {
  place: [10, 20, 5],
  near: 100,
  far: 10000,
  layers: [{ columns: 2, rows: 2, bearings: [0, 180], heights: [30, -30], picture: [0, 0.5, 0.5, 1] }],
};
const FAR = 65535; // 10000 m
const HALF = 32768; // 1000 m: half of the way from 100 to 10000 in the logarithm

describe('readCoast', () => {
  it('puts each point where its bearing, height and distance say', () => {
    const { position, uv } = readCoast(file(facts, [FAR, FAR, FAR, HALF, HALF, HALF, 1, 1, 1]));
    const at = (point: number) => position.slice(point * 3, point * 3 + 3);
    const close = (values: number[], expected: number[]) => values.forEach((value, i) => expect(value).toBeCloseTo(expected[i], 6));
    // The first row: 30 degrees up, 10 km away; north, east and south
    close(at(0), [10, 20 + 10000 * Math.cos(Math.PI / 6), 5 + 5000]);
    close(at(1), [10 + 10000 * Math.cos(Math.PI / 6), 20, 5 + 5000]);
    // The middle one is level; the last one 30 degrees down and 100 m away
    close(at(3), [10, 1020, 5]);
    close(at(8), [10, 20 - 100 * Math.cos(Math.PI / 6), 5 - 50]);
    // Its picture is in the right half of the file's upper half, from there down
    expect(uv.slice(0, 2)).toEqual([0, 0.25]);
    expect(uv.slice(-2)).toEqual([0.5, 0.5]);
  });

  it('sees a layer from its own place if it has one', () => {
    const [layer] = facts.layers;
    const { position } = readCoast(file({ ...facts, layers: [layer, { ...layer, place: [0, 0, 30] }] }, Array(18).fill(FAR)));
    for (const [axis, moved] of [-10, -20, 25].entries()) expect(position[9 * 3 + axis] - position[axis]).toBeCloseTo(moved, 6);
  });

  it('leaves out the cells with a point that shows nothing', () => {
    expect(readCoast(file(facts, Array(9).fill(FAR))).layers[0]).toHaveLength(4 * 6);
    const { position, layers: [index] } = readCoast(file(facts, [0, FAR, FAR, FAR, FAR, FAR, FAR, FAR, FAR]));
    expect(position).toHaveLength(8 * 3);
    expect(index).toHaveLength(3 * 6);
    expect(Math.max(...index)).toBe(7);
  });

  it('keeps the layers apart, each with its own points, and goes through them from the top down', () => {
    const two = { ...facts, layers: [facts.layers[0], facts.layers[0]] };
    const { layers } = readCoast(file(two, Array(18).fill(FAR)));
    expect(layers.map(index => [index.length, Math.min(...index), Math.max(...index)])).toEqual([[4 * 6, 0, 8], [4 * 6, 9, 17]]);
    for (const index of layers) {
      for (let cell = 1; cell < 4; cell++) expect(Math.min(...index.slice(cell * 6, cell * 6 + 6))).toBeGreaterThan(Math.min(...index.slice(cell * 6 - 6, cell * 6)));
    }
  });
});

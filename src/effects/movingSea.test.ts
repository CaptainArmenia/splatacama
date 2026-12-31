import { describe, expect, it } from 'vitest';
import { PERIOD, UNDER_WAY, WAVE_NUMBERS, WAVES, writeWaves } from './movingSea';
import { readSeaFile } from './seaParts';

const waves = (seconds: number, from = -5) => {
  const to = new Float32Array(UNDER_WAY * WAVE_NUMBERS);
  const passed = writeWaves(seconds, from, to);
  return { passed, at: (i: number) => Array.from(to.subarray(i * WAVE_NUMBERS, (i + 1) * WAVE_NUMBERS)) };
};
// When it comes is the fifth of a wave's numbers, its size the eighth. All others stay with it as it comes in
const [COMES, SIZE] = [4, 7];
const itsOwn = (wave: number[]) => wave.filter((_, i) => i !== COMES);

describe('the waves under way', () => {
  it('are the same ones a period later, each two places on', () => {
    const [before, after] = [waves(100), waves(100 + PERIOD)];
    for (let i = 2; i < UNDER_WAY; i++) {
      itsOwn(before.at(i)).forEach((value, k) => expect(itsOwn(after.at(i - 2))[k]).toBeCloseTo(value, 5));
      expect(after.at(i - 2)[COMES]).toBeCloseTo(before.at(i)[COMES] - PERIOD, 3);
    }
  });

  it('come closer by the time that passes, with no jump when the next one counts as passed', () => {
    const edge = 7 * PERIOD;
    const [before, after] = [waves(edge - 0.01), waves(edge + 0.01)];
    // (the list has moved on by one large wave and one small one; the count of those that have passed starts again)
    expect(before.passed - after.passed).toBeCloseTo(2, 1);
    for (let i = 2; i < UNDER_WAY; i++) expect(after.at(i - 2)[COMES]).toBeCloseTo(before.at(i)[COMES] - 0.02, 3);
  });

  it('start again after their number runs out, without a jump', () => {
    const [first, later] = [waves(3), waves(3 + WAVES * PERIOD)];
    for (let i = 0; i < UNDER_WAY; i++) later.at(i).forEach((value, k) => expect(value).toBeCloseTo(first.at(i)[k], 3));
  });

  it('come one after another, large ones and small ones by turns', () => {
    for (const seconds of [0, 50, 1234.5]) {
      const { at } = waves(seconds);
      for (let i = 0; i < UNDER_WAY; i++) {
        const size = at(i)[SIZE];
        expect(size).toBeGreaterThan(0.5);
        expect(size).toBeLessThan(i % 2 ? 0.87 : 1.23);
        // (never so late or early that it would change places with the next but one)
        if (i > 1) expect(at(i)[COMES]).toBeGreaterThan(at(i - 2)[COMES]);
      }
    }
  });
});

describe("a site's file", () => {
  // Three vertices, one triangle of open sea, one at the shore, and ten of the land's triangles, of which 0, 3 and 9 give way
  const bytes = (() => {
    const file = new ArrayBuffer(12 + 3 * 28 + 2 * 6 + 2);
    const view = new DataView(file);
    let at = 0;
    const put = (size: 1 | 2 | 4, ...values: number[]) => values.forEach(value => {
      if (size === 4) view.setUint32(at, value, true);
      else if (size === 2) view.setUint16(at, value, true);
      else view.setUint8(at, value);
      at += size;
    });
    put(4, 3, 1, 1);
    put(2, 40, 1000, 41, 1000, 41, 1024);
    for (const value of [12.5, -30, 0.25, 14, -31, 0.5, 15, -32, 0.75]) { view.setFloat32(at, value, true); at += 4; }
    put(1, 60, 90, 100, 128, 61, 91, 101, 129, 62, 92, 102, 130);
    put(1, 255, 0, 255, 128, 255, 10, 254, 127, 0, 255, 128, 128);
    for (const value of [64, -64, 0, 0, 1, 2, 0, 0, 3, 4, 0, 0]) view.setInt8(at++, value);
    put(2, 0, 1, 2, 2, 1, 0);
    put(1, 0b00001001, 0b00000010);
    return file;
  })();

  it('is read as it is laid out', () => {
    const { places, tide, water, sea, along, triangles, takes } = readSeaFile(bytes);
    expect([...places]).toEqual([40, 1000, 41, 1000, 41, 1024]);
    expect([...tide]).toEqual([12.5, -30, 0.25, 14, -31, 0.5, 15, -32, 0.75]);
    expect([...water.subarray(8)]).toEqual([62, 92, 102, 130]);
    expect([...sea.subarray(0, 4)]).toEqual([255, 0, 255, 128]);
    expect([...along.subarray(0, 2)]).toEqual([64, -64]);
    expect([...triangles.open]).toEqual([0, 1, 2]);
    expect([...triangles.shore]).toEqual([2, 1, 0]);
    expect(Array.from({ length: 10 }, (_, i) => i).filter(takes)).toEqual([0, 3, 9]);
  });
});

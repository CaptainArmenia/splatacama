import { describe, expect, it } from 'vitest';
import { ROCK_UNDER_WAY, ROCK_WAVE_NUMBERS, ROCK_WAVES, writeRockWaves } from './rockyShore';

const PERIOD = 13;
const waves = (seconds: number) => {
  const to = new Float32Array(ROCK_UNDER_WAY * ROCK_WAVE_NUMBERS);
  const passed = writeRockWaves(seconds, PERIOD, to);
  return { passed, at: (i: number) => Array.from(to.subarray(i * ROCK_WAVE_NUMBERS, (i + 1) * ROCK_WAVE_NUMBERS)) };
};
// Of a wave's numbers the first is when it's at the rocks, the second its size. All others stay with it as it comes in
const [COMES, SIZE] = [0, 1];
const itsOwn = (wave: number[]) => wave.filter((_, i) => i !== COMES);

describe('the waves of a shore of boulders', () => {
  it('are the same ones a period later, each a place on', () => {
    const [before, after] = [waves(100), waves(100 + PERIOD)];
    for (let i = 1; i < ROCK_UNDER_WAY; i++) {
      itsOwn(before.at(i)).forEach((value, k) => expect(itsOwn(after.at(i - 1))[k]).toBeCloseTo(value, 5));
      expect(after.at(i - 1)[COMES]).toBeCloseTo(before.at(i)[COMES] - PERIOD, 3);
    }
  });

  it('come closer by the time that passes, with no jump when the list moves on', () => {
    const edge = 7 * PERIOD;
    const [before, after] = [waves(edge - 0.01), waves(edge + 0.01)];
    expect(before.passed - after.passed).toBeCloseTo(1, 1);
    for (let i = 1; i < ROCK_UNDER_WAY; i++) expect(after.at(i - 1)[COMES]).toBeCloseTo(before.at(i)[COMES] - 0.02, 3);
  });

  it('start again after their number runs out, without a jump', () => {
    const [first, later] = [waves(3), waves(3 + ROCK_WAVES * PERIOD)];
    for (let i = 0; i < ROCK_UNDER_WAY; i++) later.at(i).forEach((value, k) => expect(value).toBeCloseTo(first.at(i)[k], 3));
  });

  it('come one after another, and some of them hardly at all', () => {
    const sizes: number[] = [];
    for (let n = 0; n < ROCK_WAVES; n++) {
      const { at } = waves(n * PERIOD);
      sizes.push(at(0)[SIZE]);
      expect(at(1)[COMES] - at(0)[COMES]).toBeGreaterThan(PERIOD - 3.1);
    }
    expect(Math.min(...sizes)).toBeGreaterThanOrEqual(0.5);
    expect(Math.max(...sizes)).toBeLessThan(1.201);
    expect(sizes.filter(size => size > 1).length).toBeGreaterThan(ROCK_WAVES / 5);
    expect(sizes.filter(size => size < 0.75).length).toBeGreaterThan(ROCK_WAVES / 5);
  });
});

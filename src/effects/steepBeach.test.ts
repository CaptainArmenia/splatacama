import { describe, expect, it } from 'vitest';
import { readSeaWithFacts } from './seaParts';
import { BEACH_UNDER_WAY, BEACH_WAVE_NUMBERS, BEACH_WAVES, writeBeachWaves } from './steepBeach';

const PERIOD = 12.75;
const waves = (seconds: number) => {
  const to = new Float32Array(BEACH_UNDER_WAY * BEACH_WAVE_NUMBERS);
  const passed = writeBeachWaves(seconds, PERIOD, to);
  return { passed, at: (i: number) => Array.from(to.subarray(i * BEACH_WAVE_NUMBERS, (i + 1) * BEACH_WAVE_NUMBERS)) };
};
// Of a wave's numbers the first is when it comes, the second its size. All others stay with it as it comes in
const [COMES, SIZE] = [0, 1];
const itsOwn = (wave: number[]) => wave.filter((_, i) => i !== COMES);

describe('the waves of a steep beach', () => {
  it('are the same ones a period later, each a place on', () => {
    const [before, after] = [waves(100), waves(100 + PERIOD)];
    for (let i = 1; i < BEACH_UNDER_WAY; i++) {
      itsOwn(before.at(i)).forEach((value, k) => expect(itsOwn(after.at(i - 1))[k]).toBeCloseTo(value, 5));
      expect(after.at(i - 1)[COMES]).toBeCloseTo(before.at(i)[COMES] - PERIOD, 3);
    }
  });

  it('come closer by the time that passes, with no jump when the next one has run out', () => {
    const edge = 7 * PERIOD;
    const [before, after] = [waves(edge - 0.01), waves(edge + 0.01)];
    // (the list has moved on by one; the count of those that have passed starts again)
    expect(before.passed - after.passed).toBeCloseTo(1, 1);
    for (let i = 1; i < BEACH_UNDER_WAY; i++) expect(after.at(i - 1)[COMES]).toBeCloseTo(before.at(i)[COMES] - 0.02, 3);
  });

  it('start again after their number runs out, without a jump', () => {
    const [first, later] = [waves(3), waves(3 + BEACH_WAVES * PERIOD)];
    for (let i = 0; i < BEACH_UNDER_WAY; i++) later.at(i).forEach((value, k) => expect(value).toBeCloseTo(first.at(i)[k], 3));
  });

  it('come one after another, some large and some small, never two at once', () => {
    const sizes: number[] = [];
    for (let n = 0; n < BEACH_WAVES; n++) {
      const { at } = waves(n * PERIOD);
      sizes.push(at(0)[SIZE]);
      expect(at(1)[COMES] - at(0)[COMES]).toBeGreaterThan(PERIOD - 3);
    }
    expect(Math.min(...sizes)).toBeGreaterThanOrEqual(0.55);
    expect(Math.max(...sizes)).toBeLessThanOrEqual(1.25);
    expect(sizes.filter(size => size > 1).length).toBeGreaterThan(BEACH_WAVES / 5);
    expect(sizes.filter(size => size < 0.8).length).toBeGreaterThan(BEACH_WAVES / 5);
  });
});

describe("a steep beach's file", () => {
  const facts = {
    waves: { period: 12.75, slow: 0.3, from: 9, pace: [2, 0.5], mean_run: 7, reach: [300, 400] },
    picture: { along: [-18, 84], bare: [-7, 11], water: [1, 14], rows: [592, 8, 424] },
  };
  // Its facts, and then a sea of one vertex with neither triangles of its own nor any of the land's to replace
  const file = (() => {
    const text = JSON.stringify(facts);
    const said = new TextEncoder().encode(text + ' '.repeat((4 - (text.length % 4)) % 4));
    const bytes = new ArrayBuffer(8 + said.length + 12 + 28 + 4);
    new Uint32Array(bytes, 0, 2).set([0, said.length]);
    new Uint8Array(bytes, 8, said.length).set(said);
    new Uint32Array(bytes, 8 + said.length, 3).set([1, 0, 0]);
    new Uint16Array(bytes, 8 + said.length + 12, 2).set([40, 1000]);
    new Float32Array(bytes, 8 + said.length + 16, 3).set([12.5, -30, 0.25]);
    new Uint8Array(bytes, 8 + said.length + 28, 12).set([60, 90, 100, 128, 255, 0, 255, 128, 40, 80, 120, 200]);
    return bytes;
  })();

  it('is read as it is laid out: its facts, and the sea after them', () => {
    const { facts: read, mesh } = readSeaWithFacts(file);
    expect(read).toEqual(facts);
    expect([...mesh.places]).toEqual([40, 1000]);
    expect([...mesh.tide]).toEqual([12.5, -30, 0.25]);
    expect([...mesh.water]).toEqual([60, 90, 100, 128]);
    // (the last four bytes are a colour here, and count from 0 to 255)
    expect([...new Uint8Array(mesh.along.buffer, mesh.along.byteOffset, 4)]).toEqual([40, 80, 120, 200]);
    expect(mesh.triangles.open).toHaveLength(0);
    expect(mesh.takes(0)).toBe(false);
  });

  it("isn't taken for a flat beach's", () => {
    expect(() => readSeaWithFacts(new Uint32Array([3, 1, 1]).buffer)).toThrow();
  });
});

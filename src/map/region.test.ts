import { describe, expect, it } from 'vitest';
import landmarks from '@/data/landmarks.json';
import { decodeHeights, detailTilesNear, heightAt, MAP_LABELS, REGION, toMap } from './region';

const inside = (box: typeof REGION.extent, { x, z }: { x: number; z: number }) =>
  x > box.west && x < box.east && -z > box.south && -z < box.north;

describe('toMap', () => {
  it('puts every site on the detailed coast, and every name on the map', () => {
    for (const site of landmarks) expect(inside(REGION.coastExtent, toMap(site)), site.id).toBe(true);
    for (const label of MAP_LABELS) expect(inside(REGION.extent, toMap(label)), label.name).toBe(true);
  });

  it('has east as x and south as z', () => {
    const a = toMap({ lat: -29.1, lng: -71.5 });
    expect(toMap({ lat: -29.1, lng: -71.4 }).x).toBeGreaterThan(a.x);
    expect(toMap({ lat: -29.2, lng: -71.5 }).z).toBeGreaterThan(a.z);
  });
});

describe('heights', () => {
  // Two by two: 0 m of sea and 100 m north, 16 m and 4000.25 m south. In quarter metres the steps are 0 and 400, 64 and
  // 15937, written as twice that; down is written odd
  const heights = decodeHeights(new Uint8Array([
    0, 800 >> 8, 0, 31874 >> 8,
    0, 800 & 255, 128, 31874 & 255,
    255, 0, 0, 0,
  ]), { columns: 2, rows: 2, box: REGION.extent });

  it('reads metres and the sea from the file', () => {
    expect([...heights.metres]).toEqual([0, 100, 16, 4000.25]);
    expect([...heights.sea]).toEqual([255, 0, 0, 0]);
    // 10 m, then 2.5 m down
    expect([...decodeHeights(new Uint8Array([0, 0, 80, 19, 0, 0]), { columns: 2, rows: 1, box: REGION.extent }).metres]).toEqual([10, 7.5]);
    expect(() => decodeHeights(new Uint8Array(5), { columns: 2, rows: 2, box: REGION.extent })).toThrow();
  });

  it('gives the corner cells at the corners, and values between them inside', () => {
    const { west, east, north, south } = REGION.extent;
    expect(heightAt(heights, west - 5, -north - 5)).toBeCloseTo(0, 3);
    expect(heightAt(heights, west, -south)).toBeCloseTo(16, 0);
    const middle = heightAt(heights, (west + east) / 2, -(north + south) / 2);
    expect(middle).toBeCloseTo((0 + 100 + 16 + 4000.25) / 4, 1);
  });
});

describe('detailTilesNear', () => {
  it('gives every site its own tile first', () => {
    for (const site of landmarks) {
      const { x, z } = toMap(site);
      const [tile] = detailTilesNear(x, z, 5, 6);
      expect(inside(tile.box, { x, z }), site.id).toBe(true);
    }
  });

  it('covers the detailed coast exactly', () => {
    const { side, columns, rows } = REGION.detail;
    const { west, east, south, north } = REGION.coastExtent;
    expect(west + columns * side).toBeCloseTo(east);
    expect(north - rows * side).toBeCloseTo(south);
  });

  it('keeps to the count and the reach, and leaves out tiles that do not exist', () => {
    expect(detailTilesNear(0, 0, 100, 6)).toHaveLength(6);
    expect(detailTilesNear(0, 0, 100, 100)).toHaveLength(REGION.detail.columns * REGION.detail.rows - REGION.detail.missing.length);
    expect(detailTilesNear(-11, -17, 0, 6)).toEqual([]);
  });
});

import { describe, expect, it } from 'vitest';
import { SHORE_REACH, shorePicture } from './shore';

// 80 by 60 cells of 32 m. `land` says which are land
const picture = (land: (column: number, row: number) => boolean) => {
  const columns = 80;
  const rows = 60;
  const sea = Uint8Array.from({ length: columns * rows }, (_, at) => (land(at % columns, Math.floor(at / columns)) ? 0 : 255));
  const pixels = shorePicture({ columns, rows, sea, box: { west: 0, east: columns * 0.032, south: 0, north: rows * 0.032 } });
  return (column: number, row: number) => {
    const at = ((rows - 1 - row) * columns + column) * 4;
    const [share, root, one, other] = pixels.slice(at, at + 4);
    return { share, kilometres: (root / 255) ** 2 * SHORE_REACH, strength: Math.max(one, other) };
  };
};

describe('shorePicture', () => {
  const eastCoast = picture(column => column >= 50);

  it('tells how far the sea is from the shore, and where it is sea', () => {
    expect(eastCoast(60, 30)).toEqual({ share: 0, kilometres: 0, strength: 0 });
    for (const cells of [3, 10, 25]) {
      const { share, kilometres } = eastCoast(50 - cells, 30);
      expect(share).toBe(255);
      expect(Math.abs(kilometres - (cells - 0.5) * 0.032)).toBeLessThan(0.02);
    }
  });

  it('has waves break where the shore faces the south-west, not behind the land', () => {
    const strongest = (at: ReturnType<typeof picture>, column: number) => Math.max(...Array.from({ length: 40 }, (_, i) => at(column, 10 + i).strength));
    expect(strongest(eastCoast, 47)).toBeGreaterThan(150);
    expect(strongest(picture(column => column < 30), 33)).toBe(0);
  });

  it('takes no notice of rocks, which are too small for a shore', () => {
    const withRock = picture((column, row) => column >= 50 || (column >= 20 && column < 24 && row >= 30 && row < 34));
    expect(withRock(18, 31).kilometres).toBeCloseTo(eastCoast(18, 31).kilometres, 5);
    expect(withRock(21, 31).share).toBe(0);
  });
});

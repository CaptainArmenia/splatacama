import type { Heights } from './region';

// What the waves that come in to the shore go by (regionScene.ts): how far from it each cell of the sea is and how much the
// waves break there. Worked out once, away from the page (tiles.worker.ts), from the coast's heights and their sea.

// Distances are told up to so many kilometres
export const SHORE_REACH = 3;
// The way the swell goes: from the south-west
const SWELL = { east: 0.64, north: 0.77 };
// Land of fewer cells (32 m) than this has no shore: rocks, and white water taken for land. The islands have hundreds
const SMALLEST = 100;
// How long the stretches are along which a wave breaks, in cells
const STRETCH = 11;

/** The land that hangs together in pieces large enough: 1 in their cells */
function largeLand(sea: Uint8Array, columns: number): Uint8Array {
  const large = new Uint8Array(sea.length);
  const seen = new Uint8Array(sea.length);
  const piece = new Int32Array(sea.length);
  for (let start = 0; start < sea.length; start++) {
    if (sea[start] >= 128 || seen[start]) continue;
    let size = 0;
    const take = (at: number) => {
      if (at < 0 || at >= sea.length || seen[at] || sea[at] >= 128) return;
      seen[at] = 1;
      piece[size++] = at;
    };
    take(start);
    for (let i = 0; i < size; i++) {
      take(piece[i] - 1);
      take(piece[i] + 1);
      take(piece[i] - columns);
      take(piece[i] + columns);
    }
    if (size >= SMALLEST) for (let i = 0; i < size; i++) large[piece[i]] = 1;
  }
  return large;
}

/** The nearest large land's column and row less each cell's own */
function toLand(land: Uint8Array, columns: number, rows: number) {
  const across = new Int16Array(land.length).fill(9999);
  const down = new Int16Array(land.length).fill(9999);
  for (let at = 0; at < land.length; at++) if (land[at]) across[at] = down[at] = 0;
  const ask = (at: number, right: number, below: number) => {
    const beside = at + below * columns + right;
    const x = across[beside] + right;
    const y = down[beside] + below;
    if (x * x + y * y >= across[at] ** 2 + down[at] ** 2) return;
    across[at] = x;
    down[at] = y;
  };
  // Handed on from cell to neighbour, once going down and once going up
  for (const step of [1, -1]) {
    for (let k = 1; k < rows; k++) {
      const row = (step > 0 ? k : rows - 1 - k) * columns;
      for (let i = 1; i < columns - 1; i++) {
        const at = row + (step > 0 ? i : columns - 1 - i);
        if (land[at]) continue;
        ask(at, 0, -step);
        ask(at, -step, 0);
        ask(at, -1, -step);
        ask(at, 1, -step);
      }
      for (let i = columns - 2; i > 0; i--) {
        const at = row + (step > 0 ? i : columns - 1 - i);
        if (!land[at]) ask(at, step, 0);
      }
    }
  }
  return { across, down };
}

const smooth = (share: number) => {
  const t = Math.min(Math.max(share, 0), 1);
  return t * t * (3 - 2 * t);
};

/** Slow ups and downs from 0 to 1, about STRETCH cells long */
function stretches(column: number, row: number, seed: number): number {
  const x = column / STRETCH;
  const y = row / STRETCH;
  const i = Math.floor(x);
  const j = Math.floor(y);
  const level = (a: number, b: number) => {
    const wild = Math.sin(a * 127.1 + b * 311.7 + seed * 74.7) * 43758.5453;
    return wild - Math.floor(wild);
  };
  const u = smooth(x - i);
  const v = smooth(y - j);
  return (level(i, j) * (1 - u) + level(i + 1, j) * u) * (1 - v) + (level(i, j + 1) * (1 - u) + level(i + 1, j + 1) * u) * v;
}

/**
 * A picture of the coast's cells, row by row from the south-west: how much of each is sea (red); the square root of its
 * distance to the shore, full from SHORE_REACH on, so finer close in (green); and how strongly the waves break there, for one
 * wave (blue) and another (alpha): not everywhere at once, and hardly where the shore looks away from the swell
 */
export function shorePicture({ columns, rows, box, sea }: Omit<Heights, 'metres'>): Uint8Array<ArrayBuffer> {
  const cell = (box.east - box.west) / columns;
  const land = largeLand(sea, columns);
  const { across, down } = toLand(land, columns, rows);
  const away = new Float32Array(sea.length);
  for (let at = 0; at < away.length; at++) if (!land[at]) away[at] = Math.min((Math.hypot(across[at], down[at]) - 0.5) * cell, SHORE_REACH);
  // Evened out, or the waves would show the cells' corners
  for (let round = 0; round < 2; round++) {
    for (const step of [1, columns]) {
      let before = away[0];
      for (let at = step; at < away.length - step; at++) {
        if (step > 1) before = away[at - step];
        const here = away[at];
        if (!land[at]) away[at] = (before + 2 * here + away[at + step]) / 4;
        if (step === 1) before = here;
      }
    }
  }

  const picture = new Uint8Array(sea.length * 4);
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      const at = row * columns + column;
      const to = ((rows - 1 - row) * columns + column) * 4;
      picture[to] = sea[at];
      picture[to + 1] = 255 * Math.sqrt(away[at] / SHORE_REACH);
      if (land[at] || away[at] > SHORE_REACH / 2) continue;
      const toward = (across[at] * SWELL.east - down[at] * SWELL.north) / Math.hypot(across[at], down[at]);
      const open = 255 * smooth((toward + 0.5) / 0.9);
      if (!open) continue;
      picture[to + 2] = open * smooth((stretches(column, row, 1) - 0.15) / 0.55);
      picture[to + 3] = open * smooth((stretches(column, row, 2) - 0.15) / 0.55);
    }
  }
  return picture;
}

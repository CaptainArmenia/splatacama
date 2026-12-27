// The map's piece of coast: pictures and two grids of heights in the R2 bucket, baked by the splat pipeline's tools/region_*.py from open
// data (Copernicus Sentinel-2 and CBERS-4A imagery, the Copernicus elevation model and ETOPO 2022's sea depths), and the
// numbers that place them. The hills' light and shade are painted into the pictures, with the relief exaggerated as
// EXAGGERATION says. Everything on the map is in kilometres from ORIGIN: x east, y up, z south.

const ORIGIN = { lat: -29.08, lng: -71.46 };
const KM_PER_DEGREE = { lat: 110.83708, lng: 97.36389 };

export interface Box { west: number; east: number; south: number; north: number }

/** A file of heights: a grid of cells over `box`, each with the height at its middle */
export interface HeightGrid { file: string; columns: number; rows: number; box: Box }

const EXTENT: Box = { west: -34.8, east: 40.8, south: -45, north: 54.9 };

export const REGION = {
  // The whole map, 30 m a pixel
  colour: 'region_colour_v2.webp',
  extent: EXTENT,
  // The coast the places are on, 10 m a pixel
  coast: 'region_coast_v2.webp',
  coastExtent: { west: -12, east: 8.48, south: -23, north: 17.96 } as Box,
  // The same coast at 2 m a pixel, in square tiles loaded as one comes close (tools/region_cbers.py and region_detail.py).
  // Columns from the west and rows from the north; tiles of open sea alone don't exist
  detail: { file: 'region_detail_v3', side: 5.12, columns: 4, rows: 8, missing: ['0_0', '0_1', '0_3', '0_4', '0_5'] },
  // Heights over `extent`, 75 m a cell (see decodeHeights)
  heights: { file: 'region_height_v1.bin', columns: 1008, rows: 1332, box: EXTENT } as HeightGrid,
  // The coast's at 32 m, about as fine as the elevation model is (tools/region_relief.py): the first and last cells' middles
  // are on the coast's edges, so the box is half a cell larger
  coastHeights: { file: 'region_coast_height_v1.bin', columns: 641, rows: 1281, box: { west: -12.016, east: 8.496, south: -23.016, north: 17.976 } } as HeightGrid,
};

export const EXAGGERATION = 1.5;

export interface LatLng { lat: number; lng: number }

/** A place's position on the map: kilometres east (x) and south (z) of its origin */
export function toMap({ lat, lng }: LatLng): { x: number; z: number } {
  return { x: (lng - ORIGIN.lng) * KM_PER_DEGREE.lng, z: -(lat - ORIGIN.lat) * KM_PER_DEGREE.lat };
}

export interface DetailTile { path: string; box: Box }

/** The detail tiles nearest to a map position, nearest first, up to `count` and no farther than `reach` kilometres */
export function detailTilesNear(x: number, z: number, reach: number, count: number): DetailTile[] {
  const { file, side, columns, rows, missing } = REGION.detail;
  const { west, north } = REGION.coastExtent;
  const near: (DetailTile & { away: number })[] = [];
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      const name = `${column}_${row}`;
      if (missing.includes(name)) continue;
      const box = { west: west + column * side, east: west + (column + 1) * side, north: north - row * side, south: north - (row + 1) * side };
      const away = Math.hypot(Math.max(box.west - x, x - box.east, 0), Math.max(box.south + z, -z - box.north, 0));
      if (away <= reach) near.push({ path: `${file}_${name}.webp`, box, away });
    }
  }
  return near.sort((a, b) => a.away - b.away).slice(0, count).map(({ path, box }) => ({ path, box }));
}

export type LabelKind = 'town' | 'island' | 'sea';

/** Names written on the map. Positions: OpenStreetMap. */
export const MAP_LABELS: (LatLng & { name: string; kind: LabelKind })[] = [
  { name: 'Caleta Chañaral de Aceituno', lat: -29.07819, lng: -71.49027, kind: 'town' },
  { name: 'Carrizalillo', lat: -29.10264, lng: -71.40823, kind: 'town' },
  { name: 'Punta de Choros', lat: -29.24707, lng: -71.46162, kind: 'town' },
  { name: 'Los Choros', lat: -29.29072, lng: -71.30927, kind: 'town' },
  { name: 'Isla Chañaral', lat: -29.03383, lng: -71.57719, kind: 'island' },
  { name: 'Isla Damas', lat: -29.23535, lng: -71.5263, kind: 'island' },
  { name: 'Isla Choros', lat: -29.26698, lng: -71.5406, kind: 'island' },
  { name: 'Isla Gaviota', lat: -29.26055, lng: -71.47982, kind: 'island' },
  { name: 'Océano Pacífico', lat: -29.14, lng: -71.66, kind: 'sea' },
];

/** The ground's heights in metres above the sea on a regular grid, and how much of each cell is sea (0 to 255) */
export interface Heights {
  columns: number;
  rows: number;
  box: Box;
  // Row by row from the north-west corner
  metres: Float32Array;
  sea: Uint8Array<ArrayBuffer>;
}

/**
 * Reads the heights file, unzipped: three planes of a byte a cell, row by row from the north-west. The first two are the
 * high and low bytes of the height's step from the cell to its west, in quarter metres, with steps 0, -1, 1, -2, 2...
 * written as 0, 1, 2, 3, 4...; the third is the sea's share. (They aren't kept in a picture because some browsers add
 * noise to the pixels a page reads from one.)
 */
export function decodeHeights(bytes: Uint8Array, { columns, rows, box }: Omit<HeightGrid, 'file'>): Heights {
  const cells = columns * rows;
  if (bytes.length !== cells * 3) throw new Error(`Relief of ${bytes.length} bytes, not ${cells * 3}`);
  const metres = new Float32Array(cells);
  for (let row = 0; row < rows; row++) {
    let height = 0;
    for (let i = row * columns; i < (row + 1) * columns; i++) {
      const code = bytes[i] * 256 + bytes[cells + i];
      height += code % 2 ? -(code + 1) / 2 : code / 2;
      metres[i] = height / 4;
    }
  }
  return { columns, rows, box, metres, sea: new Uint8Array(bytes.slice(cells * 2)) };
}

/** The ground's height in metres at a map position, between the grid's points; past the edge, the edge's own */
export function heightAt({ columns, rows, box, metres }: Heights, x: number, z: number): number {
  const { west, east, south, north } = box;
  const column = Math.min(Math.max(((x - west) / (east - west)) * columns - 0.5, 0), columns - 1.001);
  const row = Math.min(Math.max(((z + north) / (north - south)) * rows - 0.5, 0), rows - 1.001);
  const i = Math.floor(column);
  const j = Math.floor(row);
  const u = column - i;
  const v = row - j;
  const at = (di: number, dj: number) => metres[(j + dj) * columns + i + di];
  return (at(0, 0) * (1 - u) + at(1, 0) * u) * (1 - v) + (at(0, 1) * (1 - u) + at(1, 1) * u) * v;
}

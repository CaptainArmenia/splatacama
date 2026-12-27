import * as THREE from 'three';
import { EXAGGERATION, heightAt, REGION, type Heights } from './region';

// The map's relief: the region in large cells round the coast the places are on, which has finer heights and is cut into
// square pieces, drawn finer the closer they are. The land's looks depend only on where on the ground it is, not on its
// cells, so a piece can change under the visitor's eyes. Kilometres, x east, y up, z south.

const REGION_CELL = 0.2;
// The relief goes on this far past its data, inside the mist
const SKIRT = 60;
// The region is cut into pieces of this many cells a side, so those out of view aren't drawn
const PIECE_CELLS = 100;

// The coast's pieces, in cells of its heights a side (each costs a drawing call, which adds up more than its triangles do);
// and how many of those go into one that is drawn, from how far away
export const COAST_PIECE = 128;
export const COAST_LEVELS = [{ step: 1, from: 0 }, { step: 2, from: 8 }, { step: 4, from: 20 }];
// A piece's edges have a hem hanging from them, which closes the gaps beside a piece of another level
const HEM = 0.08;
// This near the coast's own edge its heights go over into the region's surface, so that there is no step
const EDGE = 1.5;

/** The land's height on the map, exaggerated, at a position */
export function landAt({ region, coast }: { region: Heights; coast: Heights }, x: number, z: number): number {
  const { west, east, south, north } = REGION.coastExtent;
  const near = x >= west && x <= east && -z >= south && -z <= north;
  return (heightAt(near ? coast : region, x, z) / 1000) * EXAGGERATION;
}

/** Grid lines along one axis: with one on either edge of the coast, to the data's ends, then the skirt */
function gridLines(from: number, to: number, coastFrom: number, coastTo: number): number[] {
  const lines: number[] = [];
  const add = (start: number, end: number, cell: number) => {
    const cells = Math.max(1, Math.round((end - start) / cell));
    for (let i = 0; i < cells; i++) lines.push(start + ((end - start) * i) / cells);
  };
  add(from - SKIRT, from, SKIRT / 4);
  add(from, coastFrom, REGION_CELL);
  add(coastFrom, coastTo, REGION_CELL);
  add(coastTo, to, REGION_CELL);
  add(to, to + SKIRT, SKIRT / 4);
  lines.push(to + SKIRT);
  return lines;
}

/** The region's grid: its lines, and the heights where they cross */
function regionGrid(heights: Heights) {
  const { extent, coastExtent } = REGION;
  const xs = gridLines(extent.west, extent.east, coastExtent.west, coastExtent.east);
  const zs = gridLines(-extent.north, -extent.south, -coastExtent.north, -coastExtent.south);
  return { xs, zs, metres: Float32Array.from(zs.flatMap(z => xs.map(x => heightAt(heights, x, z)))) };
}
type RegionGrid = ReturnType<typeof regionGrid>;

/** The land around the coast, in pieces that can be left out when they are out of view */
function regionPieces({ xs, zs, metres }: RegionGrid): THREE.BufferGeometry[] {
  const { west, east, south, north } = REGION.coastExtent;
  const onCoast = (i: number, j: number) => {
    const x = (xs[i] + xs[i + 1]) / 2;
    const z = (zs[j] + zs[j + 1]) / 2;
    return x > west && x < east && -z > south && -z < north;
  };
  const pieces: THREE.BufferGeometry[] = [];
  for (let top = 0; top < zs.length - 1; top += PIECE_CELLS) {
    for (let left = 0; left < xs.length - 1; left += PIECE_CELLS) {
      const positions: number[] = [];
      const index: number[] = [];
      const numbers = new Map<number, number>();
      const corner = (at: number) => {
        let number = numbers.get(at);
        if (number === undefined) {
          number = numbers.size;
          numbers.set(at, number);
          positions.push(xs[at % xs.length], (metres[at] / 1000) * EXAGGERATION, zs[Math.floor(at / xs.length)]);
        }
        return number;
      };
      for (let j = top; j < Math.min(top + PIECE_CELLS, zs.length - 1); j++) {
        for (let i = left; i < Math.min(left + PIECE_CELLS, xs.length - 1); i++) {
          const a = j * xs.length + i;
          const b = a + xs.length;
          if (onCoast(i, j) || (!metres[a] && !metres[a + 1] && !metres[b] && !metres[b + 1])) continue;
          index.push(corner(a), corner(b), corner(a + 1), corner(a + 1), corner(b), corner(b + 1));
        }
      }
      if (index.length) pieces.push(geometryOf(new Float32Array(positions), index));
    }
  }
  return pieces;
}

function geometryOf(positions: Float32Array, index: number[]): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setIndex(new THREE.BufferAttribute(new Uint16Array(index), 1));
  geometry.computeBoundingSphere();
  return geometry;
}

/** Takes the coast's heights over into the region's surface, as its cells draw it, toward the coast's edges. Changes `coast` */
function joinEdges(coast: Heights, { xs, zs, metres }: RegionGrid) {
  const { west, east, south, north } = REGION.coastExtent;
  const cellOf = (lines: number[], at: number) => {
    let low = 0;
    let high = lines.length - 2;
    while (low < high) {
      const middle = (low + high + 1) >> 1;
      if (lines[middle] <= at) low = middle;
      else high = middle - 1;
    }
    return low;
  };
  const surface = (x: number, z: number) => {
    const i = cellOf(xs, x);
    const j = cellOf(zs, z);
    const u = (x - xs[i]) / (xs[i + 1] - xs[i]);
    const v = (z - zs[j]) / (zs[j + 1] - zs[j]);
    const at = j * xs.length + i;
    return (metres[at] * (1 - u) + metres[at + 1] * u) * (1 - v) + (metres[at + xs.length] * (1 - u) + metres[at + xs.length + 1] * u) * v;
  };
  for (let row = 0; row < coast.rows; row++) {
    const z = -north + ((north - south) * row) / (coast.rows - 1);
    for (let column = 0; column < coast.columns; column++) {
      const x = west + ((east - west) * column) / (coast.columns - 1);
      const inside = Math.min(x - west, east - x, north + z, -south - z);
      if (inside >= EDGE) continue;
      const own = THREE.MathUtils.smoothstep(inside, 0, EDGE);
      const at = row * coast.columns + column;
      coast.metres[at] = coast.metres[at] * own + surface(x, z) * (1 - own);
    }
  }
}

/** One square of the coast, `step` of its heights' cells to a drawn one, around its own middle; null where it is all sea */
function coastPiece({ columns, metres }: Heights, left: number, top: number, step: number, cell: number): THREE.BufferGeometry | null {
  const side = COAST_PIECE / step + 1;
  const index: number[] = [];
  const land = new Float32Array(side * side);
  for (let j = 0; j < side; j++) for (let i = 0; i < side; i++) land[j * side + i] = metres[(top + j * step) * columns + left + i * step];
  for (let j = 0; j < side - 1; j++) {
    for (let i = 0; i < side - 1; i++) {
      const a = j * side + i;
      const b = a + side;
      if (land[a] || land[a + 1] || land[b] || land[b + 1]) index.push(a, b, a + 1, a + 1, b, b + 1);
    }
  }
  if (!index.length) return null;

  const positions = new Float32Array((side * side + 4 * side) * 3);
  const put = (number: number, at: number, drop: number) => {
    positions[number * 3] = ((at % side) * step - COAST_PIECE / 2) * cell;
    positions[number * 3 + 1] = (land[at] / 1000) * EXAGGERATION - drop;
    positions[number * 3 + 2] = (Math.floor(at / side) * step - COAST_PIECE / 2) * cell;
  };
  for (let at = 0; at < side * side; at++) put(at, at, 0);
  // The hem, each edge followed from left to right as seen from outside
  const last = side - 1;
  const edges = [
    (k: number) => last * side + k,                // south
    (k: number) => last - k,                       // north
    (k: number) => (last - k) * side + last,       // east
    (k: number) => k * side,                       // west
  ];
  edges.forEach((edge, e) => {
    const first = side * side + e * side;
    for (let k = 0; k < side; k++) {
      put(first + k, edge(k), HEM);
      if (k && (land[edge(k)] || land[edge(k - 1)])) index.push(edge(k - 1), first + k - 1, first + k, edge(k - 1), first + k, edge(k));
    }
  });
  return geometryOf(positions, index);
}

/**
 * The map's land under one material, and last one level plane under all of it for the sea. The plane also closes the seams a
 * rounding could open between pieces: what is drawn depends only on where on the ground it is. The coast's heights are
 * changed a little along its edges, to meet the region's.
 */
export function buildRelief(region: Heights, coast: Heights, material: THREE.Material): THREE.Group {
  const relief = new THREE.Group();
  const grid = regionGrid(region);
  for (const geometry of regionPieces(grid)) relief.add(new THREE.Mesh(geometry, material));

  joinEdges(coast, grid);
  const { west, east, north } = REGION.coastExtent;
  const cell = (east - west) / (coast.columns - 1);
  for (let top = 0; top + COAST_PIECE < coast.rows; top += COAST_PIECE) {
    for (let left = 0; left + COAST_PIECE < coast.columns; left += COAST_PIECE) {
      const piece = new THREE.LOD();
      piece.position.set(west + (left + COAST_PIECE / 2) * cell, 0, -north + (top + COAST_PIECE / 2) * cell);
      let finer: THREE.BufferGeometry | null = null;
      for (const { step, from } of COAST_LEVELS) {
        // (an islet can fall between the points of the larger cells)
        finer = coastPiece(coast, left, top, step, cell) ?? finer;
        if (finer) piece.addLevel(new THREE.Mesh(finer, material), from, 0.05);
      }
      if (finer) relief.add(piece);
    }
  }

  const { xs, zs } = grid;
  const width = xs[xs.length - 1] - xs[0];
  const depth = zs[zs.length - 1] - zs[0];
  const sea = new THREE.Mesh(new THREE.PlaneGeometry(width, depth, 16, 16).rotateX(-Math.PI / 2).translate(xs[0] + width / 2, 0, zs[0] + depth / 2), material);
  // After the land that hides some of it
  sea.renderOrder = 1;
  relief.add(sea);

  // Nothing in it moves: where its pieces are is worked out once here, not again for every frame
  relief.updateMatrixWorld(true);
  relief.traverse(piece => { piece.matrixAutoUpdate = false; });
  return relief;
}

import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { COAST_LEVELS, COAST_PIECE, buildRelief, landAt } from './relief';
import { EXAGGERATION, REGION, type HeightGrid, type Heights } from './region';

// A made-up coast: sea to the west of x = -4 km, and rising, wavy land from there
const metresAt = (x: number, z: number) => Math.max(0, (x + 4) * 25 + Math.min(x + 4, 1) * 30 * Math.sin(x * 1.3) * Math.cos(z * 0.9));
function sample({ columns, rows, box }: HeightGrid): Heights {
  const metres = new Float32Array(columns * rows);
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      metres[row * columns + column] = metresAt(
        box.west + ((column + 0.5) / columns) * (box.east - box.west), -box.north + ((row + 0.5) / rows) * (box.north - box.south),
      );
    }
  }
  return { columns, rows, box, metres, sea: new Uint8Array(columns * rows) };
}

const heights = { region: sample(REGION.heights), coast: sample(REGION.coastHeights) };
const relief = buildRelief(heights.region, heights.coast, new THREE.MeshBasicMaterial());
const down = new THREE.Vector3(0, -1, 0);
/** The height of what is drawn at a position, as seen from `from` kilometres above it */
const drawnAt = (x: number, z: number, from: number) =>
  new THREE.Raycaster(new THREE.Vector3(x, from, z), down).intersectObjects(relief.children, false)[0]?.point.y;
const EXACT = 1e-3;

describe('the relief', () => {
  it("cuts the coast's heights into whole pieces", () => {
    const { columns, rows, box } = REGION.coastHeights;
    const { west, east, south, north } = REGION.coastExtent;
    expect([(columns - 1) % COAST_PIECE, (rows - 1) % COAST_PIECE]).toEqual([0, 0]);
    // The first and last cells' middles are on the coast's edges
    const half = (box.east - box.west) / columns / 2;
    expect([box.west + half, box.east - half, box.south + half, box.north - half].map(edge => edge.toFixed(6)))
      .toEqual([west, east, south, north].map(edge => edge.toFixed(6)));
  });

  it('is as high as the land there, near and far, on the coast and around it', () => {
    for (const [x, z] of [[-3.1, 0.3], [0.45, -7.77], [6.2, 11.1], [3.3, -16.9], [20.5, 3.2], [2.2, 30.7]]) {
      const land = landAt(heights, x, z);
      expect(land).toBeGreaterThan(0.01);
      for (const { from } of COAST_LEVELS) expect(Math.abs(drawnAt(x, z, from + 1.5) - land), `${x}, ${z} from ${from}`).toBeLessThan(0.004);
    }
  });

  it('has no step at the edge of the coast', () => {
    const { east, south, north } = REGION.coastExtent;
    for (const z of [-15.05, -3.33, 0.01, 9.87, 20.4]) {
      expect(Math.abs(drawnAt(east - EXACT, z, 3) - drawnAt(east + EXACT, z, 3)), `east edge at ${z}`).toBeLessThan(0.002);
    }
    for (const edge of [-north, -south]) {
      for (const x of [0.02, 3.33, 7.9]) {
        expect(Math.abs(drawnAt(x, edge - EXACT, 3) - drawnAt(x, edge + EXACT, 3)), `edge ${edge} at ${x}`).toBeLessThan(0.002);
      }
    }
  });

  it('leaves the open sea to one level plane, the last to be drawn', () => {
    expect(drawnAt(-9, 2, 3)).toBeCloseTo(0, 6);
    const sea = relief.children[relief.children.length - 1] as THREE.Mesh;
    expect(sea.renderOrder).toBe(1);
    expect(relief.children.filter(piece => (piece as THREE.LOD).isLOD).length).toBeLessThan(200);
  });

  it('exaggerates the heights as the pictures do', () => {
    expect(landAt(heights, 20.5, 3.2)).toBeCloseTo((metresAt(20.5, 3.2) / 1000) * EXAGGERATION, 3);
  });

  it('has its pieces in their places from the start, and leaves them there', () => {
    let pieces = 0;
    relief.traverse(piece => {
      const place = new THREE.Vector3().setFromMatrixPosition(piece.matrixWorld);
      const meant = piece.parent instanceof THREE.LOD ? piece.parent.position : piece.position;
      expect(place.distanceTo(meant)).toBeLessThan(1e-6);
      expect(piece.matrixAutoUpdate).toBe(false);
      if (piece instanceof THREE.LOD) pieces++;
    });
    expect(pieces).toBeGreaterThan(10);
  });
});

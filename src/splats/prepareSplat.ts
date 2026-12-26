import { HALF_FLOATS, packedLength, type PackedScene } from './packed';
import {
  childStarts, expectedSize, HEADER_BYTES, inOrder, PLANES, PREPARED_MAGIC, TREE_PLANES, zigzag,
} from './preparedSplat';

/**
 * Writes prepared scenes (see preparedSplat.ts). Not part of the app: the pipeline's tools/prepare_splat.mjs and the
 * tests use it.
 */

/** A copy of the scene with its splats in the order given (for each place, the splat that goes there) */
function reordered({ count, packed, tree }: PackedScene, order: Uint32Array): PackedScene {
  const next: PackedScene = { count, packed: new Uint32Array(packedLength(count)), tree: tree && new Uint32Array(count * 4) };
  for (let i = 0; i < count; i++) {
    const from = order[i] * 4;
    for (let word = 0; word < 4; word++) {
      next.packed[i * 4 + word] = packed[from + word];
      if (tree) next.tree![i * 4 + word] = tree[from + word];
    }
  }
  return next;
}

/** A tree's splats in the order the file has them: down each branch before going across */
function orderTree(scene: PackedScene): PackedScene {
  const tree = scene.tree!;
  const order = new Uint32Array(scene.count);
  const waiting: [number, number][] = [[0, 0]];
  let next = 1;
  while (waiting.length) {
    const [place, from] = waiting.pop()!;
    order[place] = from;
    const children = tree[from * 4 + 2];
    for (let child = children - 1; child >= 0; child--) waiting.push([next + child, tree[from * 4 + 3] + child]);
    next += children;
  }
  if (next !== scene.count) throw new Error(`The tree reaches ${next} of ${scene.count} splats`);
  const ordered = reordered(scene, order);
  const starts = childStarts(scene.count, splat => ordered.tree![splat * 4 + 2]);
  for (let i = 0; i < scene.count; i++) ordered.tree![i * 4 + 3] = starts[i];
  return ordered;
}

/** Splats without a tree, along a curve through space that keeps neighbours together (Morton's), finer near the site */
function orderAlongCurve(scene: PackedScene): PackedScene {
  const { count, packed } = scene;
  const STEPS = 2 ** 17 - 1;
  const spread = Float64Array.from({ length: STEPS + 1 }, (_, value) => {
    let bits = 0;
    for (let bit = 0; bit < 17; bit++) if (value & (1 << bit)) bits += 2 ** (3 * bit);
    return bits;
  });
  const halves = [(at: number) => packed[at + 1] & 0xffff, (at: number) => packed[at + 1] >>> 16, (at: number) => packed[at + 2] & 0xffff];
  const near = halves.map(half => (i: number) => Math.asinh(HALF_FLOATS[half(i * 4)] * 20));
  let [lowest, highest] = [[0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < count; i++) {
    const at = near.map(axis => axis(i));
    lowest = lowest.map((value, axis) => Math.min(value, at[axis]));
    highest = highest.map((value, axis) => Math.max(value, at[axis]));
  }
  const width = Math.max(...highest.map((value, axis) => value - lowest[axis]), 1e-9);
  const place = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    for (let axis = 0; axis < 3; axis++) place[i] += spread[Math.floor(((near[axis](i) - lowest[axis]) / width) * STEPS)] * 2 ** axis;
  }
  // (splats in the same place stay in the file's order: it decides which is drawn over which)
  return reordered(scene, Uint32Array.from({ length: count }, (_, i) => i).sort((a, b) => place[a] - place[b] || a - b));
}

/** Puts a scene's splats in the order a prepared file has them */
export const ordered = (scene: PackedScene) => (scene.tree ? orderTree(scene) : orderAlongCurve(scene));

/** The bytes of a prepared file before they are zipped. The scene must be `ordered` */
export function encodePrepared({ count, packed, tree }: PackedScene): Uint8Array {
  const bytes = new Uint8Array(HEADER_BYTES + count * (PLANES + (tree ? TREE_PLANES : 0)));
  const header = new DataView(bytes.buffer);
  header.setUint32(0, PREPARED_MAGIC, true);
  header.setUint32(4, count, true);
  header.setUint32(8, tree ? 1 : 0, true);
  const put = (plane: number, i: number, value: number) => { bytes[HEADER_BYTES + plane * count + i] = value; };
  const before = [0, 0, 0, 0, 0, 0];
  for (let i = 0; i < count; i++) {
    const [colour, xy, z, scales] = packed.subarray(i * 4, i * 4 + 4);
    [xy & 0xffff, xy >>> 16, z & 0xffff].forEach((half, axis) => {
      const value = inOrder(half);
      const step = zigzag(value - before[axis]);
      before[axis] = value;
      put(axis * 2, i, step & 255);
      put(axis * 2 + 1, i, step >>> 8);
    });
    const green = (colour >>> 8) & 255;
    [green, (colour & 255) - green, ((colour >>> 16) & 255) - green].forEach((value, n) => {
      put(6 + n, i, value - before[3 + n]);
      before[3 + n] = value;
    });
    [colour >>> 24, z >>> 16, z >>> 24, scales >>> 24, scales, scales >>> 8, scales >>> 16].forEach((value, n) => put(9 + n, i, value));
    if (!tree) continue;
    const [, zSize, children] = tree.subarray(i * 4, i * 4 + 3);
    if (tree[i * 4] !== xy || (zSize & 0xffff) !== (z & 0xffff) || children > 0xffff) throw new Error(`Splat ${i}: not as Spark builds its tree`);
    const size = zigzag((zSize >>> 16) - expectedSize(scales));
    [size, size >>> 8, children, children >>> 8].forEach((value, n) => put(PLANES + n, i, value));
  }
  return bytes;
}

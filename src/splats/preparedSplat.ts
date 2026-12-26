import { packedLength, SCALES, type PackedScene } from './packed';

/**
 * Prepared scenes (.psplat files): a scene's splats just as Spark holds them once it has read a .splat file and, for a
 * scene drawn by level of detail, the tree Spark builds over them. The browser then has neither to do: the tree alone
 * took a fast computer 5 to 10 seconds. Nothing is lost on the way: every bit is as Spark would have it.
 *
 * The file is a gzip stream, about a third of the .splat's size without a tree and 60% with one. In it: 16 bytes
 * (magic, how many splats, 1 if there is a tree, 0) and then the splats' bytes sorted by meaning, all the first bytes,
 * then all the second ones and so on (PLANES), each as its difference from the splat before where neighbours are alike.
 * That works because the splats are in an order that keeps neighbours together (prepareSplat.ts, which writes them).
 *
 * The tree is stored as little more than how many children each splat has: first the root, then its children side by
 * side, then the first child's children, and so on down before going across (childStarts).
 */
export const PREPARED_MAGIC = 0x31505350; // "PSP1"
export const HEADER_BYTES = 16;
export const PLANES = 16;
export const TREE_PLANES = 4;

/** Where each splat's children start, from how many each has; 0 for those without */
export function childStarts(count: number, childrenOf: (splat: number) => number): Uint32Array {
  const starts = new Uint32Array(count);
  const waiting = [0];
  let next = 1;
  while (waiting.length) {
    const splat = waiting.pop()!;
    const children = childrenOf(splat);
    if (!children) continue;
    starts[splat] = next;
    next += children;
    if (next > count) throw new Error('A prepared scene has a broken tree');
    for (let child = next - 1; child >= next - children; child--) waiting.push(child);
  }
  if (next !== count) throw new Error('A prepared scene has a broken tree');
  return starts;
}

// A tree node's size is twice the mean of its splat's scales, or near it: only the difference is stored, in steps of the
// 16-bit float it is kept as. In whole numbers, so every browser gets the same
const SCALE_STEPS = Float64Array.from(SCALES, scale => Math.round(scale * 2 ** 24));
const floatBits = new Uint32Array(1);
const floatValue = new Float32Array(floatBits.buffer);
/** The 16-bit float (its bits, cut off, not rounded) of the size expected of a splat with these scales */
export function expectedSize(scales: number): number {
  const sum = SCALE_STEPS[scales & 255] + SCALE_STEPS[(scales >>> 8) & 255] + SCALE_STEPS[(scales >>> 16) & 255];
  floatValue[0] = sum / 3 / 2 ** 23;
  const exponent = (floatBits[0] >>> 23) - 112;
  return exponent <= 0 ? 0 : Math.min(0x7bff, (exponent << 10) | ((floatBits[0] >>> 13) & 1023));
}

/** Differences between 16-bit numbers as small whole numbers, whichever way they go */
export const zigzag = (difference: number) => ((difference << 1) ^ ((difference << 16) >> 31)) & 0xffff;
const unzigzag = (value: number) => (value >>> 1) ^ -(value & 1);
/** 16-bit floats (their bits) as whole numbers in the order of their values, and back */
export const inOrder = (half: number) => (half & 0x8000 ? 0xffff - half : 0x8000 + half);
const fromOrder = (value: number) => (value & 0x8000 ? value - 0x8000 : 0xffff - value);

/** The scene in a prepared file's bytes (unzipped) */
export function decodePrepared(bytes: Uint8Array): PackedScene {
  const header = new DataView(bytes.buffer, bytes.byteOffset, HEADER_BYTES);
  const count = header.getUint32(4, true);
  const hasTree = header.getUint32(8, true) === 1;
  if (header.getUint32(0, true) !== PREPARED_MAGIC
    || bytes.byteLength !== HEADER_BYTES + count * (PLANES + (hasTree ? TREE_PLANES : 0))) {
    throw new Error('Not a prepared scene, or cut short');
  }
  const plane = (n: number) => bytes.subarray(HEADER_BYTES + n * count, HEADER_BYTES + (n + 1) * count);
  const [xLow, xHigh, yLow, yHigh, zLow, zHigh, green, red, blue, opacity, turnA, turnB, turnC, scaleX, scaleY, scaleZ] =
    Array.from({ length: PLANES }, (_, n) => plane(n));

  const packed = new Uint32Array(packedLength(count));
  let [x, y, z, g, r, b] = [0, 0, 0, 0, 0, 0];
  for (let i = 0, at = 0; i < count; i++, at += 4) {
    x = (x + unzigzag(xLow[i] | (xHigh[i] << 8))) & 0xffff;
    y = (y + unzigzag(yLow[i] | (yHigh[i] << 8))) & 0xffff;
    z = (z + unzigzag(zLow[i] | (zHigh[i] << 8))) & 0xffff;
    g = (g + green[i]) & 255;
    r = (r + red[i]) & 255;
    b = (b + blue[i]) & 255;
    packed[at] = ((r + g) & 255) | (g << 8) | (((b + g) & 255) << 16) | (opacity[i] << 24);
    packed[at + 1] = fromOrder(x) | (fromOrder(y) << 16);
    packed[at + 2] = fromOrder(z) | (turnA[i] << 16) | (turnB[i] << 24);
    packed[at + 3] = scaleX[i] | (scaleY[i] << 8) | (scaleZ[i] << 16) | (turnC[i] << 24);
  }
  if (!hasTree) return { count, packed, tree: null };

  const [sizeLow, sizeHigh, childrenLow, childrenHigh] = Array.from({ length: TREE_PLANES }, (_, n) => plane(PLANES + n));
  const starts = childStarts(count, splat => childrenLow[splat] | (childrenHigh[splat] << 8));
  const tree = new Uint32Array(count * 4);
  for (let i = 0, at = 0; i < count; i++, at += 4) {
    const size = (expectedSize(packed[at + 3]) + unzigzag(sizeLow[i] | (sizeHigh[i] << 8))) & 0xffff;
    tree[at] = packed[at + 1];
    tree[at + 1] = (packed[at + 2] & 0xffff) | (size << 16);
    tree[at + 2] = childrenLow[i] | (childrenHigh[i] << 8);
    tree[at + 3] = starts[i];
  }
  return { count, packed, tree };
}

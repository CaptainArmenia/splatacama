/**
 * The splats as Spark holds and draws them ("packed"): 16 bytes each, in four 32-bit words,
 *   red green blue opacity | x y (16-bit floats) | z (16-bit float), quaternion a, b | scale x, y, z, quaternion c
 * and, for a scene drawn by level of detail, Spark's tree over them: four words for each splat,
 *   x y | z, size (16-bit floats) | how many children it has | where the first one is
 * A splat without children is one of the scene's own; the others stand in for their children from afar.
 */
export type PackedScene = {
  count: number;
  // As long as Spark's texture for them (packedLength), so longer than `count` splats
  packed: Uint32Array;
  tree: Uint32Array | null;
};

const TEXTURE_SIDE = 2048;

/** The words a packed array needs for `count` splats: whole rows of Spark's texture, whole layers past the first */
export function packedLength(count: number): number {
  const rows = Math.max(1, Math.ceil(count / TEXTURE_SIDE));
  const texels = rows <= TEXTURE_SIDE ? rows * TEXTURE_SIDE : Math.ceil(rows / TEXTURE_SIDE) * TEXTURE_SIDE ** 2;
  return texels * 4;
}

/** What each 16-bit float is as a number */
export const HALF_FLOATS = (() => {
  const values = new Float32Array(65536);
  for (let bits = 0; bits < 65536; bits++) {
    const exponent = (bits >> 10) & 31;
    const fraction = bits & 1023;
    const size = exponent === 31 ? (fraction ? NaN : Infinity)
      : exponent ? 2 ** (exponent - 15) * (1 + fraction / 1024) : 2 ** -14 * (fraction / 1024);
    values[bits] = bits & 0x8000 ? -size : size;
  }
  return values;
})();

// Scales are stored as logarithms between these two, in steps of 1/254 of the way (0 is a scale of nothing)
const LN_SCALE_MIN = -12;
const LN_SCALE_MAX = 9;
/** What each stored scale is, in the .splat file's units */
export const SCALES = Float64Array.from({ length: 256 }, (_, step) => (
  step ? Math.exp(LN_SCALE_MIN + ((step - 1) / 254) * (LN_SCALE_MAX - LN_SCALE_MIN)) : 0));

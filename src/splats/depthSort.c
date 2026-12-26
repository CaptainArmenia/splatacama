// The core of DepthSort (depthSort.ts), for browsers with WebAssembly's vector instructions: it does what `sortFrom`
// there does, four splats at a time. Built into depthSortCore.ts by `tools/build-depth-sort.sh`; nothing else is needed.
#include <wasm_simd128.h>

typedef unsigned int u32;
typedef unsigned long long u64;

enum { RUN = 256, BOX = 7, PLANES = 8, DIGITS = 2048 };
enum { NONE, SOME, ALL };

// A splat to sort: its number, and in the lower half its distance squared, as a float's bits, which sort like it
static u64 pairOf(u32 splat, u32 bits) { return (u64)splat << 32 | bits; }

static int whereIsBox(const float *planes, const float *box) {
  int where = ALL;
  for (int p = 0; p < PLANES; p++, planes += 5) {
    float middle = planes[3], half = 0;
    for (int axis = 0; axis < 3; axis++) {
      middle += planes[axis] * box[axis];
      half += __builtin_fabsf(planes[axis]) * box[3 + axis];
    }
    if (middle + half + planes[4] * box[6] < 0) return NONE;
    if (middle - half < 0) where = SOME;
  }
  return where;
}

static u32 areIn(const v128_t planes[PLANES][5], v128_t x, v128_t y, v128_t z, v128_t reach) {
  v128_t least = wasm_f32x4_const_splat(0);
  for (int p = 0; p < PLANES; p++) {
    const v128_t *n = planes[p];
    v128_t inside = wasm_f32x4_add(wasm_f32x4_add(wasm_f32x4_mul(n[0], x), wasm_f32x4_mul(n[1], y)),
      wasm_f32x4_add(wasm_f32x4_add(wasm_f32x4_mul(n[2], z), n[3]), wasm_f32x4_mul(n[4], reach)));
    least = wasm_f32x4_min(least, inside);
  }
  return wasm_i32x4_bitmask(wasm_f32x4_ge(least, wasm_f32x4_const_splat(0)));
}

// Writes the numbers of the pairs, from the farthest to the nearest. In two passes of 11 bits, over as many of the bits as
// matter between the farthest and the nearest
static void sortPairs(u64 *pairs, u64 *halfway, u32 count, u32 *order) {
  static u32 low[DIGITS], high[DIGITS];
  if (!count) return;
  u32 least = ~0u, most = 0;
  for (u32 i = 0; i < count; i++) {
    u32 bits = (u32)pairs[i];
    if (bits < least) least = bits;
    if (bits > most) most = bits;
  }
  int shift = 0;
  while ((most - least) >> shift >= DIGITS * DIGITS) shift++;
  __builtin_memset(low, 0, sizeof low);
  __builtin_memset(high, 0, sizeof high);
  for (u32 i = 0; i < count; i++) {
    u32 key = (most - (u32)pairs[i]) >> shift;
    low[key % DIGITS]++;
    high[key / DIGITS]++;
  }
  for (u32 digit = 0, inLow = 0, inHigh = 0; digit < DIGITS; digit++) {
    u32 many = low[digit];
    low[digit] = inLow;
    inLow += many;
    many = high[digit];
    high[digit] = inHigh;
    inHigh += many;
  }
  for (u32 i = 0; i < count; i++) halfway[low[((most - (u32)pairs[i]) >> shift) % DIGITS]++] = pairs[i];
  for (u32 i = 0; i < count; i++) order[high[((most - (u32)halfway[i]) >> shift) / DIGITS]++] = halfway[i] >> 32;
}

typedef struct { float distance; u32 from, count, isWhole; } Run;

static void sortRuns(Run *runs, u32 count) {
  static const u32 gaps[] = { 1750, 701, 301, 132, 57, 23, 10, 4, 1 };
  for (u32 g = 0; g < sizeof gaps / sizeof *gaps; g++) {
    u32 gap = gaps[g];
    for (u32 i = gap; i < count; i++) {
      Run run = runs[i];
      u32 at = i;
      for (; at >= gap && runs[at - gap].distance < run.distance; at -= gap) runs[at] = runs[at - gap];
      runs[at] = run;
    }
  }
}

// `splats`: x y z reach each; `boxes`: null for a choice of the splats, whose others are then sorted one by one like the
// rest; `views`: the planes of the tight view, then of the wide one; `pairs`, `halfway`, `others`: room for `count` pairs
// each; `counts`: how many are in the view, and in the wider one
__attribute__((export_name("sort")))
void sort(const float *splats, const float *boxes, u32 count, const float *eye, const float *views, u32 *order, u64 *pairs,
  u64 *halfway, u64 *others, Run *runs, u32 *counts) {
  v128_t planes[2][PLANES][5];
  for (int i = 0; i < 2 * PLANES * 5; i++) (&planes[0][0][0])[i] = wasm_f32x4_splat(views[i]);
  const v128_t eyeX = wasm_f32x4_splat(eye[0]), eyeY = wasm_f32x4_splat(eye[1]), eyeZ = wasm_f32x4_splat(eye[2]);
  // Those in the view are gathered from the start of `pairs`, those round it from its end
  u64 *tight = pairs, *wide = pairs + count, *other = others;
  u32 *otherNumber = (u32 *)others;
  u32 runCount = 0;

  for (u32 first = 0; first < count; first += RUN) {
    const u32 many = count - first < RUN ? count - first : RUN;
    int isWide = SOME, isTight = SOME;
    if (boxes) {
      const float *box = boxes + first / RUN * BOX;
      const float x = box[0] - eye[0], y = box[1] - eye[1], z = box[2] - eye[2];
      isWide = whereIsBox(views + PLANES * 5, box);
      Run *run = &runs[runCount];
      *run = (Run){ x * x + y * y + z * z, first, many, 1 };
      if (isWide == NONE) {
        runCount++;
        continue;
      }
      isTight = whereIsBox(views, box);
    }
    const u32 *otherBefore = otherNumber;
    for (u32 i = 0; i < many; i += 4) {
      const float *at = splats + (first + i) * 4;
      const v128_t a = wasm_v128_load(at), b = wasm_v128_load(at + 4), c = wasm_v128_load(at + 8), d = wasm_v128_load(at + 12);
      const v128_t xy1 = wasm_i32x4_shuffle(a, b, 0, 4, 1, 5), xy2 = wasm_i32x4_shuffle(c, d, 0, 4, 1, 5);
      const v128_t zr1 = wasm_i32x4_shuffle(a, b, 2, 6, 3, 7), zr2 = wasm_i32x4_shuffle(c, d, 2, 6, 3, 7);
      const v128_t x = wasm_i64x2_shuffle(xy1, xy2, 0, 2), y = wasm_i64x2_shuffle(xy1, xy2, 1, 3);
      const v128_t z = wasm_i64x2_shuffle(zr1, zr2, 0, 2), reach = wasm_i64x2_shuffle(zr1, zr2, 1, 3);
      const v128_t dx = wasm_f32x4_sub(x, eyeX), dy = wasm_f32x4_sub(y, eyeY), dz = wasm_f32x4_sub(z, eyeZ);
      u32 bits[4];
      wasm_v128_store(bits, wasm_f32x4_add(wasm_f32x4_add(wasm_f32x4_mul(dx, dx), wasm_f32x4_mul(dy, dy)), wasm_f32x4_mul(dz, dz)));
      const u32 lanes = many - i < 4 ? many - i : 4;
      const u32 inTight = isTight == ALL ? 15 : isTight == NONE ? 0 : areIn(planes[0], x, y, z, reach);
      const u32 inWide = inTight | (isWide == ALL ? 15 : areIn(planes[1], x, y, z, reach));
      for (u32 lane = 0; lane < lanes; lane++) {
        const u32 splat = first + i + lane;
        const u64 pair = pairOf(splat, bits[lane]);
        if (inTight >> lane & 1) *tight++ = pair;
        else if (inWide >> lane & 1) *--wide = pair;
        else if (boxes) *otherNumber++ = splat;
        else *other++ = pair;
      }
    }
    if (boxes && otherNumber > otherBefore) {
      Run *run = &runs[runCount++];
      run->from = otherBefore - (u32 *)others;
      run->count = otherNumber - otherBefore;
      run->isWhole = 0;
    }
  }

  const u32 inTight = tight - pairs, inWide = inTight + (pairs + count - wide);
  sortPairs(pairs, halfway, inTight, order);
  sortPairs(wide, halfway, inWide - inTight, order + inTight);
  u32 *to = order + inWide;
  if (boxes) {
    sortRuns(runs, runCount);
    for (u32 r = 0; r < runCount; r++) {
      const Run *run = &runs[r];
      if (run->isWhole) for (u32 i = 0; i < run->count; i++) *to++ = run->from + i;
      else for (u32 i = 0; i < run->count; i++) *to++ = ((u32 *)others)[run->from + i];
    }
  } else sortPairs(others, halfway, other - others, to);
  counts[0] = inTight;
  counts[1] = inWide;
}

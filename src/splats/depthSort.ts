import { DEPTH_SORT_CORE } from './depthSortCore';
import type { NearView } from './nearView';
import { HALF_FLOATS, SCALES } from './packed';

/**
 * Sorts a scene's splats from the farthest to the nearest, as they have to be drawn. Runs in a worker (splat.worker.ts).
 *
 * Spark has the graphics chip work out every splat's distance and reads the answer back, and the browser stops the page
 * until the chip has caught up with all it was given: with a large scene, a third of the time while the camera moved.
 * The splats themselves don't move, so their distances can as well be worked out here, from the same numbers. The order is
 * the same as Spark's, but for splats less than 1/65,000 of their distance apart.
 *
 * How long it takes is how old an order is when it shows, and how many splats have to be drawn to be ready for where the
 * camera may have got to. So most browsers do it in WebAssembly, four splats at a time (depthSort.c); the same is written
 * out here for those that can't (Safari before 16.4), and to say what it does.
 */
export class DepthSort {
  // All the scene's splats, kept where a level of detail draws a choice of them: for each its middle, x y z, in the
  // .splat file's frame, and how far from there it is drawn at the most
  private all: Float32Array | null = null;
  // The same for the splats drawn
  private splats: Float32Array = new Float32Array(0);
  // The middle and the half size (x y z each) of the box round every RUN of them, which is small in a prepared file: it
  // has neighbours next to each other (prepareSplat.ts); and the most any of them reaches. Null for a choice of the splats
  private boxes: Float32Array | null = null;
  // For each splat to sort, its key and its number, side by side; and room to sort them in
  private pairs = new Uint32Array(0);
  private halfway = new Uint32Array(0);
  private readonly lowCounts = new Uint32Array(DIGIT + 1);
  private readonly highCounts = new Uint32Array(DIGIT + 1);
  private readonly core: Core | null;

  constructor(hasCore = true) {
    this.core = hasCore ? startCore() : null;
  }

  /** Takes the scene's splats (packed.ts); `chosen` if only a choice of them is drawn, to be given to `choose` */
  setSplats(packed: Uint32Array, count: number, chosen: boolean) {
    const { core } = this;
    const splats = core && !chosen ? core.makeRoom(count, true) : new Float32Array(count * 4);
    for (let i = 0, at = 0; i < count; i++, at += 4) {
      const xy = packed[at + 1];
      const scales = packed[at + 3];
      splats[at] = HALF_FLOATS[xy & 0xffff];
      splats[at + 1] = HALF_FLOATS[xy >>> 16];
      splats[at + 2] = HALF_FLOATS[packed[at + 2] & 0xffff];
      // (one that stands in for several can be more than opaque, and is then drawn wider, by Spark's shader)
      const opacity = chosen ? (packed[at] >>> 24) / 127.5 : 1;
      const deviations = WIDEST_DRAWN + 0.7 * Math.max(0, Math.min(opacity * 4 - 3, 5) - 1);
      splats[at + 3] = SCALES[Math.max(scales & 255, (scales >>> 8) & 255, (scales >>> 16) & 255)] * deviations;
    }
    this.all = chosen ? splats : null;
    this.boxes = chosen ? null : boxesRound(splats, count);
    if (!chosen) this.splats = splats;
    if (core && this.boxes) core.setBoxes(this.boxes);
  }

  /** The splats now drawn, by their numbers in the scene */
  choose(chosen: Uint32Array) {
    const { all } = this;
    if (!all) return;
    if (this.splats.length < chosen.length * 4) this.splats = this.core?.makeRoom(chosen.length, false) ?? new Float32Array(chosen.length * 4);
    const { splats } = this;
    for (let i = 0, at = 0; i < chosen.length; i++) {
      const from = chosen[i] * 4;
      splats[at++] = all[from];
      splats[at++] = all[from + 1];
      splats[at++] = all[from + 2];
      splats[at++] = all[from + 3];
    }
  }

  /**
   * Fills `order` with the first `count` splats, farthest first, seen from a point in the .splat file's frame. With
   * `near`, those in the view come first, then those in the wider one round it, and then the others. Returns how many
   * are in the view, and how many in the wider one, with those.
   *
   * The others are only drawn when the camera has got away from that view, until the next order is in. So where they come
   * in runs, these are put in order and not each of their splats: most of a scene then costs next to nothing.
   */
  sortFrom(eye: readonly [number, number, number], near: NearView | null, count: number, order: Uint32Array): [number, number] {
    if (this.core) return this.core.sort(eye, near, count, order);
    this.makeRoom(count);
    const { splats, pairs } = this;
    const [eyeX, eyeY, eyeZ] = eye;
    const distanceTo = (at: number) => {
      const x = splats[at] - eyeX;
      const y = splats[at + 1] - eyeY;
      const z = splats[at + 2] - eyeZ;
      return Math.sqrt(x * x + y * y + z * z);
    };
    // (numbers in arrays of their own kind: this is most of the work)
    const tight = Float64Array.from(near?.tight ?? []);
    const wide = Float64Array.from(near?.wide ?? []);
    const isIn = (planes: Float64Array, at: number) => {
      const x = splats[at];
      const y = splats[at + 1];
      const z = splats[at + 2];
      const reach = splats[at + 3];
      for (let plane = 0; plane < planes.length; plane += 5) {
        if (planes[plane] * x + planes[plane + 1] * y + planes[plane + 2] * z + planes[plane + 3] + planes[plane + 4] * reach < 0) return false;
      }
      return true;
    };
    // (without boxes, all are one run, of which nothing is known)
    const { boxes } = this;
    const run = boxes ? RUN : count;
    let tightCount = 0;
    let wideCount = 0;
    // The others wait at the end of `order`, from the back, to be moved to their places
    let othersFrom = count;
    const runs: { distance: number; from: number; to: number }[] = [];
    for (let first = 0, box = 0; first < count; first += run, box += BOX) {
      const end = Math.min(count, first + run);
      const to = othersFrom;
      const isWide = boxes ? whereIsBox(wide, boxes, box) : SOME;
      if (isWide === NONE) for (let i = end - 1; i >= first; i--) order[--othersFrom] = i;
      else {
        const isTight = boxes ? whereIsBox(tight, boxes, box) : SOME;
        for (let i = first, at = first * 4; i < end; i++, at += 4) {
          FLOAT[0] = distanceTo(at);
          const key = keyOf(BITS[0]);
          if (isTight === ALL || (isTight === SOME && isIn(tight, at))) {
            tightCount++;
            pairs[wideCount * 2] = key + FIRST;
          } else if (isWide === ALL || isIn(wide, at)) pairs[wideCount * 2] = key;
          else {
            order[--othersFrom] = i;
            continue;
          }
          pairs[wideCount * 2 + 1] = i;
          wideCount++;
        }
      }
      if (othersFrom < to && boxes) runs.push({ distance: distanceTo(first * 4), from: othersFrom, to });
    }
    if (boxes) {
      const others = this.halfway.subarray(wideCount, count);
      let place = 0;
      for (const { from, to } of runs.sort((one, other) => other.distance - one.distance)) {
        others.set(order.subarray(from, to), place);
        place += to - from;
      }
      order.set(others, wideCount);
      this.sortPairs(wideCount, order);
    } else {
      const others = order.slice(wideCount, count).reverse();
      this.sortPairs(wideCount, order);
      for (let i = 0; i < others.length; i++) {
        FLOAT[0] = distanceTo(others[i] * 4);
        pairs[i * 2] = keyOf(BITS[0]);
        pairs[i * 2 + 1] = others[i];
      }
      this.sortPairs(others.length, order.subarray(wideCount));
    }
    return [tightCount, wideCount];
  }

  /** How far one of the splats drawn is from a point */
  distance(splat: number, [x, y, z]: readonly [number, number, number]): number {
    const { splats } = this;
    return Math.hypot(splats[splat * 4] - x, splats[splat * 4 + 1] - y, splats[splat * 4 + 2] - z);
  }

  /**
   * The same from distances already known, as the bits of 32-bit floats. Those at infinity are left out; returns how many
   * are in.
   */
  sortKeys(from: Uint32Array, count: number, order: Uint32Array): number {
    this.makeRoom(count);
    const { pairs } = this;
    let active = 0;
    for (let i = 0; i < count; i++) {
      if (from[i] >= INFINITE) continue;
      pairs[active * 2] = keyOf(from[i]);
      pairs[active * 2 + 1] = i;
      active++;
    }
    this.sortPairs(active, order);
    return active;
  }

  private makeRoom(count: number) {
    if (this.pairs.length >= count * 2) return;
    this.pairs = new Uint32Array(count * 2);
    this.halfway = new Uint32Array(count * 2);
  }

  /** Puts the numbers of the first `count` pairs in `order`, from the highest key to the lowest; equals stay as they are */
  private sortPairs(count: number, order: Uint32Array) {
    const { pairs, halfway, lowCounts, highCounts } = this;
    lowCounts.fill(0);
    highCounts.fill(0);
    for (let i = 0; i < count * 2; i += 2) {
      const key = pairs[i];
      lowCounts[key & DIGIT]++;
      highCounts[key >>> 11]++;
    }
    // By the lower 11 bits, then by the higher 11, keeping the order found. The counts become places. (A pair's two halves
    // side by side, and two passes instead of the three for all of a float: 63 milliseconds on a phone that took 107)
    for (const digits of [lowCounts, highCounts]) {
      for (let digit = DIGIT, place = 0; digit >= 0; digit--) {
        const many = digits[digit];
        digits[digit] = place;
        place += many;
      }
    }
    for (let i = 0; i < count * 2; i += 2) {
      const key = pairs[i];
      const place = lowCounts[key & DIGIT]++ * 2;
      halfway[place] = key;
      halfway[place + 1] = pairs[i + 1];
    }
    for (let i = 0; i < count * 2; i += 2) order[highCounts[halfway[i] >>> 11]++] = halfway[i + 1];
  }
}

/** depthSort.c, with the splats in its memory */
type Core = {
  /** Room for so many splats, x y z and reach each, to be filled in; `inRuns` if they come in runs with boxes round them */
  makeRoom: (count: number, inRuns: boolean) => Float32Array;
  setBoxes: (boxes: Float32Array) => void;
  sort: (eye: readonly [number, number, number], near: NearView | null, count: number, order: Uint32Array) => [number, number];
};
function startCore(): Core | null {
  const code = Uint8Array.from(atob(DEPTH_SORT_CORE), letter => letter.charCodeAt(0));
  if (typeof WebAssembly === 'undefined' || !WebAssembly.validate(code)) return null;
  const memory = new WebAssembly.Memory({ initial: 2 });
  const { exports } = new WebAssembly.Instance(new WebAssembly.Module(code), { env: { memory } });
  const sort = exports.sort as (...places: number[]) => void;
  const start = (exports.__heap_base as WebAssembly.Global).value as number;
  // Where each array is, in bytes
  let at = { splats: 0, boxes: 0, eye: 0, views: 0, order: 0, pairs: 0, halfway: 0, others: 0, runs: 0, counts: 0 };
  return {
    makeRoom(count, inRuns) {
      const runs = Math.ceil(count / RUN);
      let end = start;
      const next = (bytes: number) => {
        const from = Math.ceil(end / 16) * 16;
        end = from + bytes;
        return from;
      };
      at = {
        // (it reads four at a time, past the last)
        splats: next((count + 3) * 16), boxes: inRuns ? next(runs * BOX * 4) : 0, eye: next(12), views: next(2 * 8 * 5 * 4), order: next(count * 4),
        pairs: next(count * 8), halfway: next(count * 8), others: next(count * (inRuns ? 4 : 8)), runs: next(inRuns ? runs * 16 : 0), counts: next(8),
      };
      const missing = end - memory.buffer.byteLength;
      if (missing > 0) memory.grow(Math.ceil(missing / 65536));
      return new Float32Array(memory.buffer, at.splats, count * 4);
    },
    setBoxes(boxes) {
      new Float32Array(memory.buffer, at.boxes, boxes.length).set(boxes);
    },
    sort(eye, near, count, order) {
      new Float32Array(memory.buffer, at.eye, 3).set(eye);
      // (planes of nothing but 0 have everything in)
      const views = new Float32Array(memory.buffer, at.views, 80).fill(0);
      if (near) {
        views.set(near.tight);
        views.set(near.wide, 40);
      }
      sort(at.splats, at.boxes, count, at.eye, at.views, at.order, at.pairs, at.halfway, at.others, at.runs, at.counts);
      order.set(new Uint32Array(memory.buffer, at.order, count));
      const [tight, wide] = new Uint32Array(memory.buffer, at.counts, 2);
      return [tight, wide];
    },
  };
}

const INFINITE = 0x7f800000;
const DIGIT = 2047;
// A distance as a key of 21 bits, which sorts like it: a float's own bits, 5 of its exponent (from 2^-16 to 2^16) and 16
// of what comes after. With the 22nd, a splat comes before all without it
const FIRST = 1 << 21;
const SMALLEST = (127 - 16) << 23;
const keyOf = (bits: number) => Math.min(FIRST - 1, Math.max(0, bits - SMALLEST) >>> 7);
const FLOAT = new Float32Array(1);
const BITS = new Uint32Array(FLOAT.buffer);
const RUN = 256;
const BOX = 7;
// A splat is drawn out to this many standard deviations at the most (GSplatViewer's SPLAT_STD_DEV; rounded up, for the
// rounding of its scales)
const WIDEST_DRAWN = 2.9;

function boxesRound(splats: Float32Array, count: number): Float32Array {
  const boxes = new Float32Array(Math.ceil(count / RUN) * BOX);
  for (let first = 0, box = 0; first < count; first += RUN, box += BOX) {
    for (let i = first; i < Math.min(count, first + RUN); i++) boxes[box + 6] = Math.max(boxes[box + 6], splats[i * 4 + 3]);
    for (let axis = 0; axis < 3; axis++) {
      let low = Infinity;
      let high = -Infinity;
      for (let i = first; i < Math.min(count, first + RUN); i++) {
        low = Math.min(low, splats[i * 4 + axis]);
        high = Math.max(high, splats[i * 4 + axis]);
      }
      boxes[box + axis] = (low + high) / 2;
      // (and a little, for what is lost in rounding)
      boxes[box + 3 + axis] = ((high - low) / 2) * 1.0001 + 1e-6 * Math.max(Math.abs(low), Math.abs(high));
    }
  }
  return boxes;
}

/** How many of a box's splats are within the planes round a view, as far as the box can tell */
const [NONE, SOME, ALL] = [0, 1, 2];
function whereIsBox(planes: Float64Array, boxes: Float32Array, box: number): number {
  let where = ALL;
  for (let plane = 0; plane < planes.length; plane += 5) {
    let middle = planes[plane + 3];
    let half = 0;
    for (let axis = 0; axis < 3; axis++) {
      middle += planes[plane + axis] * boxes[box + axis];
      half += Math.abs(planes[plane + axis]) * boxes[box + 3 + axis];
    }
    if (middle + half + planes[plane + 4] * boxes[box + 6] < 0) return NONE;
    // (a splat's reach only ever helps it to be in)
    if (middle - half < 0) where = SOME;
  }
  return where;
}

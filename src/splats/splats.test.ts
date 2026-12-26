import { describe, expect, it } from 'vitest';
import { parsePacked } from '@/effects/siteAnalysis';
import * as THREE from 'three';
import { DepthSort } from './depthSort';
import { ViewChoice } from './nearView';
import { HALF_FLOATS, packedLength, SCALES, type PackedScene } from './packed';
import { decodePrepared, expectedSize } from './preparedSplat';
import { encodePrepared, ordered } from './prepareSplat';

// The same "random" numbers every time
const numbers = (seed: number) => () => {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return seed / 2 ** 32;
};
const anyHalf = (random: () => number) => Math.floor(random() * 0x5000) | (random() < 0.5 ? 0x8000 : 0);

const someSplats = (count: number, seed = 1): PackedScene => {
  const random = numbers(seed);
  const packed = new Uint32Array(packedLength(count));
  for (let i = 0; i < count; i++) {
    packed.set([random() * 2 ** 32, anyHalf(random) | (anyHalf(random) << 16), anyHalf(random) | ((random() * 65536) << 16), random() * 2 ** 32], i * 4);
  }
  return { count, packed, tree: null };
};
// A tree over them as Spark lays one out: each splat's children side by side, anywhere after it
const withTree = (scene: PackedScene, seed = 2): PackedScene => {
  const random = numbers(seed);
  const tree = new Uint32Array(scene.count * 4);
  for (let i = 0; i < scene.count; i++) {
    tree[i * 4] = scene.packed[i * 4 + 1];
    tree[i * 4 + 1] = (scene.packed[i * 4 + 2] & 0xffff) | (Math.floor(random() * 0x7c00) << 16);
  }
  const open = [0];
  let next = 1;
  while (next < scene.count) {
    const [splat] = open.splice(Math.floor(random() * open.length), 1);
    const children = Math.min(scene.count - next, 1 + Math.floor(random() * 5));
    tree.set([children, next], splat * 4 + 2);
    for (let child = 0; child < children; child++) open.push(next++);
  }
  return { ...scene, tree };
};
const splatsOf = ({ count, packed }: PackedScene) => Array.from({ length: count }, (_, i) => packed.slice(i * 4, i * 4 + 4).join());
// Each branch written out, whatever the order its splats are kept in
const branch = ({ packed, tree }: PackedScene, splat = 0): string => {
  const [children, first] = tree!.subarray(splat * 4 + 2, splat * 4 + 4);
  const below = Array.from({ length: children }, (_, child) => branch({ count: 0, packed, tree }, first + child));
  return `${packed.slice(splat * 4, splat * 4 + 4).join()}/${tree![splat * 4 + 1]}[${below.join(';')}]`;
};

describe('prepared scenes', () => {
  it('come back bit for bit', () => {
    for (const scene of [someSplats(1), someSplats(5000), withTree(someSplats(1)), withTree(someSplats(5000))]) {
      const sent = ordered(scene);
      const received = decodePrepared(encodePrepared(sent));
      expect(received.count).toBe(sent.count);
      expect(received.packed).toEqual(sent.packed);
      expect(received.tree).toEqual(sent.tree);
    }
  });

  it('keep every splat, and the tree over them, when they are put in order', () => {
    const plain = someSplats(3000);
    expect(splatsOf(ordered(plain)).sort()).toEqual(splatsOf(plain).sort());
    const tree = withTree(someSplats(3000));
    expect(branch(ordered(tree))).toBe(branch(tree));
  });

  it('are refused when they are something else or cut short', () => {
    const bytes = encodePrepared(ordered(someSplats(100)));
    expect(() => decodePrepared(bytes.subarray(0, bytes.length - 1))).toThrow();
    expect(() => decodePrepared(new Uint8Array(3200))).toThrow();
  });

  it('fill whole rows and layers of the texture Spark keeps them in', () => {
    expect(packedLength(1)).toBe(2048 * 4);
    expect(packedLength(2049)).toBe(2 * 2048 * 4);
    expect(packedLength(2048 * 2048)).toBe(2048 * 2048 * 4);
    expect(packedLength(2048 * 2048 + 1)).toBe(2 * 2048 * 2048 * 4);
  });

  it('expect a tree node to be twice as large as its scales, on average', () => {
    const steps = 160 | (170 << 8) | (180 << 16);
    const mean = (SCALES[160] + SCALES[170] + SCALES[180]) / 3;
    expect(HALF_FLOATS[expectedSize(steps)] / (2 * mean)).toBeCloseTo(1, 2);
    expect(expectedSize(0)).toBe(0);
  });
});

describe('reading prepared splats', () => {
  it('gives metres with y up, and only the scene\'s own splats of a tree', () => {
    // 1, 2 and 3 as 16-bit floats
    const packed = new Uint32Array(packedLength(2));
    packed.set([10 | (20 << 8) | (30 << 16) | (51 << 24), 0x3c00 | (0x4000 << 16), 0x4200, 100 | (120 << 8) | (110 << 16)], 4);
    const own = parsePacked({ count: 2, packed, tree: new Uint32Array([0, 0, 1, 1, 0, 0, 0, 0]) }, 2);
    expect(own.count).toBe(1);
    expect([own.x(0), own.y(0), own.z(0)]).toEqual([2, -4, -6]);
    expect(own.maxScale(0)).toBeCloseTo(2 * SCALES[120]);
    expect(own.alpha(0)).toBeCloseTo(0.4);
    expect([own.r(0), own.g(0), own.b(0)].map(v => Math.round(v * 255))).toEqual([10, 20, 30]);
    const all = parsePacked({ count: 2, packed, tree: null }, 2);
    expect(all.count).toBe(2);
    expect(all.alpha(1)).toBeCloseTo(0.2);
  });
});

// In WebAssembly, and as it is written out for browsers without
describe.each([['in WebAssembly', true], ['written out', false]])('DepthSort, %s', (_, hasCore) => {
  const { count, packed } = someSplats(4000, 3);
  const eye: [number, number, number] = [0.3, -0.2, 0.1];
  const distance = (i: number) => Math.fround(Math.hypot(
    HALF_FLOATS[packed[i * 4 + 1] & 0xffff] - eye[0], HALF_FLOATS[packed[i * 4 + 1] >>> 16] - eye[1], HALF_FLOATS[packed[i * 4 + 2] & 0xffff] - eye[2]));

  it('puts the farthest first', () => {
    const sorter = new DepthSort(hasCore);
    sorter.setSplats(packed, count, false);
    const order = new Uint32Array(count);
    expect(sorter.sortFrom(eye, null, count, order)).toEqual([count, count]);
    expect(new Set(order).size).toBe(count);
    // (as exactly as its keys tell distances apart)
    for (let i = 1; i < count; i++) expect(distance(order[i - 1]) * (1 + 2 ** -15)).toBeGreaterThanOrEqual(distance(order[i]));
  });

  it('sorts a choice of the splats, by their places in the choice', () => {
    const sorter = new DepthSort(hasCore);
    sorter.setSplats(packed, count, true);
    const chosen = Uint32Array.from({ length: 500 }, (_, i) => i * 7 + 3);
    sorter.choose(chosen);
    const order = new Uint32Array(500);
    expect(sorter.sortFrom(eye, null, 500, order)).toEqual([500, 500]);
    for (let i = 1; i < 500; i++) expect(distance(chosen[order[i - 1]])).toBeGreaterThanOrEqual(distance(chosen[order[i]]) * (1 - 1e-6));
  });

  it('leaves out what is at infinity, and keeps the order of equals', () => {
    const keys = new Uint32Array(new Float32Array([2, Infinity, 5, 2, 0, 5]).buffer);
    const order = new Uint32Array(6);
    expect(new DepthSort(hasCore).sortKeys(keys, 6, order)).toBe(4 + 1);
    expect([...order.subarray(0, 5)]).toEqual([2, 5, 0, 3, 4]);
  });
});

describe.each([['in WebAssembly', true], ['written out', false]])('the splats near a view, sorted %s', (_, hasCore) => {
  // A phone's upright view, of splats scaled up and turned over as in the viewer
  const cameraAt = (x: number, y: number, z: number, turnX = 0, turnY = 0) => {
    const camera = new THREE.PerspectiveCamera(50, 0.5, 0.1, 5000);
    camera.position.set(x, y, z);
    camera.rotation.set(turnX, turnY, 0, 'YXZ');
    camera.updateMatrixWorld();
    return camera;
  };
  const splats = new THREE.Group();
  splats.scale.setScalar(10);
  splats.rotation.set(0.1, 0.7, Math.PI);
  splats.updateMatrixWorld();
  const count = 20000;
  const random = numbers(5);
  const loose = new Uint32Array(packedLength(count));
  const half = (v: number) => THREE.DataUtils.toHalfFloat(v);
  for (let i = 0; i < count; i++) {
    const far = random() < 0.5 ? 1 : 8;
    // (round ones, from a size of 2e-5 to 0.12: for its width, a splat reaches farthest if it is round)
    const size = 60 + Math.floor(random() * 55);
    loose.set([100 << 24, half((random() - 0.5) * far) | (half((random() - 0.5) * far) << 16), half((random() - 0.5) * far), size * 0x10101], i * 4);
  }
  // As a prepared file has them, neighbours together
  const { packed } = ordered({ count, packed: loose, tree: null });
  const centre = (i: number) => new THREE.Vector3(
    HALF_FLOATS[packed[i * 4 + 1] & 0xffff], HALF_FLOATS[packed[i * 4 + 1] >>> 16], HALF_FLOATS[packed[i * 4 + 2] & 0xffff]);
  // As Spark's vertex shader decides it: its middle isn't too far outside, and some of it is on the screen, here 1080
  // pixels across and 2160 down
  const isDrawn = (i: number, camera: THREE.Camera, clip: number) => {
    const p = centre(i).applyMatrix4(splats.matrixWorld).applyMatrix4(camera.matrixWorldInverse);
    if (p.z >= 0) return false;
    const { x, y, w } = new THREE.Vector4(p.x, p.y, p.z, 1).applyMatrix4(camera.projectionMatrix);
    if (Math.abs(x) > clip * w || Math.abs(y) > clip * w) return false;
    const { elements } = camera.projectionMatrix;
    const size = SCALES[packed[i * 4 + 3] & 255] * 10;
    const reach = (lens: number, pixels: number, out: number) => (
      Math.sqrt(8) * Math.sqrt(((size * lens * pixels / 2) / p.z) ** 2 * (1 + (out / p.z) ** 2) + 0.3) / (pixels / 2));
    return Math.abs(x / w) <= 1 + reach(elements[0], 1080, p.x) && Math.abs(y / w) <= 1 + reach(elements[5], 2160, p.y);
  };
  const sorter = new DepthSort(hasCore);
  sorter.setSplats(packed, count, false);
  const sorted = (view: ViewChoice, camera: THREE.Camera) => {
    const order = new Uint32Array(count);
    const eye = splats.worldToLocal(camera.position.clone()).toArray();
    const [tight, wide] = sorter.sortFrom(eye, view.near, count, order);
    return { tight, wide, order, eye };
  };

  it('come first, in the order they have among all, then those round it, and the others follow from far to near', () => {
    const camera = cameraAt(3, -2, 12);
    const view = new ViewChoice(camera, splats, 1.4, null);
    const { tight, wide: near, order, eye } = sorted(view, camera);
    expect(tight).toBeGreaterThan(count * 0.05);
    expect(near).toBeGreaterThan(tight * 1.2);
    expect(near).toBeLessThan(count * 0.6);
    expect(new Set(order).size).toBe(count);
    const isTight = new Set(order.subarray(0, tight));
    const isNear = new Set(order.subarray(0, near));
    const all = new Uint32Array(count);
    sorter.sortFrom(eye, null, count, all);
    // (as exactly as keys tell distances apart: which of two as far away comes first may differ)
    const far = (i: number) => centre(i).distanceTo(new THREE.Vector3(...eye));
    const isInOrder = (some: Uint32Array) => some.every((i, k) => !k || far(some[k - 1]) * (1 + 2 ** -15) >= far(i));
    expect([all, order.slice(0, tight), order.slice(tight, near)].map(isInOrder)).toEqual([true, true, true]);
    expect(isTight.isSubsetOf(isNear)).toBe(true);
    // Few of those in the view could have been left out: they are drawn from here, or nearly
    const drawn = all.filter(i => isDrawn(i, camera, 1.4));
    expect(drawn.length / tight).toBeGreaterThan(0.75);
    const mean = (from: number, to: number) => (
      order.slice(from, to).reduce((sum, i) => sum + centre(i).distanceTo(new THREE.Vector3(...eye)), 0) / (to - from));
    const third = Math.floor((count - near) / 3);
    expect(mean(near, near + third)).toBeGreaterThan(mean(near + third, near + 2 * third));
    expect(mean(near + third, near + 2 * third)).toBeGreaterThan(mean(near + 2 * third, count));
    // The same ones are near, whether they are looked for run by run or, in a choice of the splats, one by one
    const choice = new DepthSort(hasCore);
    choice.setSplats(packed, count, true);
    choice.choose(Uint32Array.from({ length: count }, (_, i) => i));
    const oneByOne = new Uint32Array(count);
    expect(choice.sortFrom(eye, view.near, count, oneByOne)).toEqual([tight, near]);
    expect(new Set(oneByOne.subarray(0, tight))).toEqual(isTight);
    expect(new Set(oneByOne.subarray(0, near))).toEqual(isNear);
    expect([oneByOne.slice(0, tight), oneByOne.slice(tight, near), oneByOne.slice(near)].map(isInOrder)).toEqual([true, true, true]);
  });

  it('hold all that is drawn from any view they are said to cover', () => {
    const next = numbers(9);
    const some = (most: number) => (next() - 0.5) * 2 * most;
    const covered = { tight: 0, wide: 0 };
    for (let round = 0; round < 80; round++) {
      // The camera's last step, up to 6 degrees, and where it goes on to from there
      const at = [some(15), some(5), some(15), some(1), some(3)];
      const step = [some(0.5), some(0.2), some(0.5), some(0.04), some(0.1)];
      const after = (steps: number) => cameraAt(...at.map((v, k) => v + steps * step[k]) as [number, number, number, number, number]);
      const view = new ViewChoice(after(0), splats, 1.4, round % 4 ? new ViewChoice(after(-1), splats, 1.4, null) : null);
      if (!view.near) continue;
      const { order, ...near } = sorted(view, after(0));
      for (const which of ['tight', 'wide'] as const) {
        const isNear = new Set(order.subarray(0, near[which]));
        for (const steps of [0, 0.5, 1, 1.2, 1.5, 1.8, 2, 2.3]) {
          const camera = after(steps);
          if (!view.covers(camera, which)) continue;
          covered[which]++;
          for (let i = 0; i < count; i++) if (!isNear.has(i) && isDrawn(i, camera, 1.4)) throw new Error(`splat ${i} is missing in round ${round}, ${which}`);
        }
      }
    }
    expect(covered.tight).toBeGreaterThan(200);
    expect(covered.wide).toBeGreaterThan(400);
  });

  it('hold all that either eye of a headset is shown, also when the eyes look outwards', () => {
    const next = numbers(11);
    const some = (most: number) => (next() - 0.5) * 2 * most;
    // Each eye sees farther to its own side and downwards, like a Meta Quest 3's
    const headsetAt = (at: number[], outwards: number) => {
      const head = cameraAt(at[0], at[1], at[2], at[3], at[4]);
      const eyes = [-1, 1].map(side => {
        const eye = new THREE.PerspectiveCamera();
        const [outer, inner] = [1.38, 0.84];
        eye.projectionMatrix.makePerspective(...(side < 0 ? [-outer, inner] : [-inner, outer]).map(v => v * 0.1) as [number, number], 0.0966, -0.1428, 0.1, 5000);
        eye.matrixWorld.copy(head.matrixWorld)
          .multiply(new THREE.Matrix4().makeRotationY(-side * outwards).setPosition(side * 0.032, 0, -0.02));
        eye.matrixWorldInverse.copy(eye.matrixWorld).invert();
        return eye;
      });
      const both = new THREE.ArrayCamera(eyes);
      both.matrixWorld.copy(head.matrixWorld);
      return both;
    };
    let covered = 0;
    let shares = 0;
    for (let round = 0; round < 40; round++) {
      const outwards = round % 2 ? 0.09 : 0;
      const at = [some(8), some(2), some(8), some(0.4), some(3)];
      const step = [some(0.1), some(0.05), some(0.1), some(0.05), some(0.1)];
      const after = (steps: number) => headsetAt(at.map((v, k) => v + steps * step[k]), outwards);
      const view = new ViewChoice(after(0), splats, 1.4, round % 4 ? new ViewChoice(after(-1), splats, 1.4, null) : null, 0.6);
      if (!view.near) continue;
      const order = new Uint32Array(count);
      const near = sorter.sortFrom([0, 0, 0], view.near, count, order);
      shares += near[0] / count;
      for (const which of ['tight', 'wide'] as const) {
        const isNear = new Set(order.subarray(0, near[which === 'tight' ? 0 : 1]));
        for (const steps of [0, 0.5, 0.9, 1.1, 1.4, 1.7]) {
          const headset = after(steps);
          if (!view.covers(headset, which)) continue;
          covered++;
          for (const eye of headset.cameras) {
            for (let i = 0; i < count; i++) if (!isNear.has(i) && isDrawn(i, eye, 1.4)) throw new Error(`splat ${i} is missing in round ${round}, ${which}`);
          }
        }
      }
    }
    expect(covered).toBeGreaterThan(80);
    expect(shares / 40).toBeLessThan(0.7);
    // When the head turns so fast that the wider view would be nearly all round, the view itself still has its edges
    const still = [0, 0, 0, 0, 0];
    const glance = new ViewChoice(headsetAt([0, 0, 0, 0, 0.2], 0), splats, 1.4, new ViewChoice(headsetAt(still, 0), splats, 1.4, null), 0.6);
    const [tight, wide] = sorter.sortFrom([0, 0, 0], glance.near, count, new Uint32Array(count));
    expect(tight).toBeLessThan(wide);
    expect(tight).toBeLessThan(count);
    // Another headset's eyes are another view
    expect(new ViewChoice(headsetAt([0, 0, 0, 0, 0], 0), splats, 1.4, null).covers(headsetAt([0, 0, 0, 0, 0], 0.09), 'wide')).toBe(false);
  });

  it('are chosen for where a moving camera will be when they are shown', () => {
    const steps = [0, 1, 2, 3].map(step => cameraAt(12 * Math.sin(0.07 * step), 0, 12 * Math.cos(0.07 * step), 0, 0.07 * step));
    const view = new ViewChoice(steps[1], splats, 1.4, new ViewChoice(steps[0], splats, 1.4, null));
    expect(steps.map(camera => view.covers(camera, 'tight'))).toEqual([false, false, true, true]);
    // and at rest, for where it is
    expect(new ViewChoice(steps[1], splats, 1.4, new ViewChoice(steps[1], splats, 1.4, null)).covers(steps[1], 'tight')).toBe(true);
    // but not when it has jumped
    const jumped = new ViewChoice(cameraAt(0, 0, 12, 0, 1.6), splats, 1.4, view);
    expect([jumped.near, jumped.isLoose]).toEqual([null, true]);
    expect(new ViewChoice(cameraAt(0, 0, 12, 0, 1.6), splats, 1.4, jumped).isLoose).toBe(false);
  });

  it('cover neither a view far from it nor one through another lens', () => {
    const view = new ViewChoice(cameraAt(0, 0, 12), splats, 1.4, null);
    expect(view.covers(cameraAt(0, 0, 12), 'wide')).toBe(true);
    expect(view.covers(cameraAt(0, 0, 30), 'wide')).toBe(false);
    expect(view.covers(cameraAt(0, 0, 12, 0, 0.2), 'wide')).toBe(false);
    const wide = cameraAt(0, 0, 12);
    wide.aspect = 1;
    wide.updateProjectionMatrix();
    expect(view.covers(wide, 'wide')).toBe(false);
    expect(view.hasLensOf(wide)).toBe(false);
  });
});

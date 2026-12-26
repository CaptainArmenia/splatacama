import { PackedSplats, SplatFileType, SplatMesh, type SparkRenderer } from '@sparkjsdev/spark';
import * as THREE from 'three';
import { withLookups, type SiteAnalysis } from '@/effects/siteAnalysis';
import type { WalkArea } from '@/utils/walkArea';
import { ViewChoice } from './nearView';
import type { FromWorker, Loaded, LoadRequest, ToWorker } from './splat.worker';

/**
 * A scene's splats, loaded and sorted by a worker of its own (splat.worker.ts) so the page never waits for them.
 */
export type SplatScene = {
  /** Loads the scene; `onProgress` gets the bytes received and, if known, how many there are, then `null` when all are in */
  load: (request: LoadRequest, onProgress: (progress: { received: number; total: number } | null) => void) => Promise<LoadedScene>;
  /** From now on `spark` has the worker sort this mesh's splats. Call it once the mesh is ready */
  sortFor: (spark: SparkRenderer, mesh: SplatMesh) => void;
  dispose: () => void;
};
export type LoadedScene = {
  /** Makes the mesh; `leveled` draws it by level of detail, up to Spark's `lodSplatCount` splats */
  createMesh: (leveled: boolean) => Promise<SplatMesh>;
  // How many splats it has, and whether it comes with the tree for its level of detail
  count: number;
  hasTree: boolean;
  analysis: SiteAnalysis;
  walkArea: WalkArea | null;
};

// A scene drawn by level of detail is large: each new order means 8 MB to the graphics chip and all its splats written
// again. So they are at least this far apart, in milliseconds and in frames (for a chip that is already behind). On a
// fast computer that is 20 a second; it was 8 when the page waited for them
const LEVELED_SORT_INTERVAL = 32;
const LEVELED_SORT_FRAMES = 3;
// Writing to a texture the chip is still drawing with makes the page wait for it, so there are this many to take turns
const TEXTURES_IN_TURN = 3;
// An order of the splats, on its way to the chip or there: which view it is for, how many come first in it (nearView.ts)
// and are drawn in all, how far the closest are, and how many rows of its texture are written
type Order = {
  view: ViewChoice;
  near: [number, number];
  active: number;
  closest: number;
  numbers: Uint32Array;
  texture: THREE.DataTexture;
  rows: number;
  mappingVersion: number;
};
// Splats in a row of that texture, as Spark has it: 4096 pixels of four
const ROW = 16384;
const UPLOADED_IN = 2;
// The splats' places are written anew when the camera has moved this much of the way to the closest ones (a splat is then
// at most half a pixel off on a phone, and most far less), and when it has rested for so many milliseconds
const EXACT_WITHIN = 0.7;
const RESTING = 250;

export function createSplatScene(): SplatScene {
  const worker = new Worker(new URL('./splat.worker.ts', import.meta.url));
  const post = (message: ToWorker, arrays: ArrayBufferView[] = []) => (
    worker.postMessage(message, arrays.map(array => array.buffer as ArrayBuffer)));
  let onLoad: ((message: FromWorker) => void) | null = null;
  let onError: ((error: Error) => void) | null = null;
  const sorts = new Map<number, (message: FromWorker & { type: 'sorted' }) => void>();
  worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
    if (data.type !== 'sorted') return onLoad?.(data);
    sorts.get(data.id)?.(data);
    sorts.delete(data.id);
  };
  worker.onerror = event => onError?.(new Error(event.message || 'The scene worker failed'));
  let sorterHasSplats = false;
  let lastSort = 0;

  const createMesh = async ({ scene, file }: Loaded, leveled: boolean) => {
    if (file) {
      const mesh = new SplatMesh({ fileBytes: file, fileType: SplatFileType.SPLAT, lod: leveled });
      await mesh.initialized;
      return mesh;
    }
    const { count, packed, tree } = scene!;
    if (tree) {
      const lodSplats = new PackedSplats({
        packedArray: packed, numSplats: count, extra: { lodTree: tree }, splatEncoding: { ...ENCODING, lodOpacity: true },
      });
      return new SplatMesh({ packedSplats: new PackedSplats({ lodSplats }) });
    }
    const splats = new PackedSplats({ packedArray: packed, numSplats: count });
    if (leveled) {
      // (a headset on a computer, at a scene that comes without its tree)
      await splats.createLodSplats();
      sorterHasSplats = false;
    }
    return new SplatMesh({ packedSplats: splats });
  };

  return {
    load(request, onProgress) {
      return new Promise((resolve, reject) => {
        onError = reject;
        onLoad = message => {
          if (message.type === 'progress') onProgress(message);
          else if (message.type === 'unpacking') onProgress(null);
          else if (message.type === 'failed') reject(new Error(message.message));
          else if (message.type === 'loaded') {
            const { loaded } = message;
            sorterHasSplats = loaded.scene !== null;
            resolve({
              createMesh: leveled => createMesh(loaded, leveled),
              count: loaded.count, hasTree: !!loaded.scene?.tree, analysis: withLookups(loaded.grids), walkArea: loaded.walkArea,
            });
          }
        };
        post({ type: 'load', request });
      });
    },

    sortFor(renderer, mesh) {
      // What this takes over isn't part of Spark's public interface. If an update of Spark has changed it, Spark goes on
      // sorting by itself, as slowly as before
      const spark = renderer as any;
      if (['updateInternal', 'driveSort', 'updateLodIndices', 'onBeforeRender', 'setDirty'].some(name => typeof spark[name] !== 'function')
        || ['sortWorker', 'orderingTexture', 'accumulators', 'current', 'display', 'sortedCenter', 'sortedDir', 'sortDirty', 'clipXY', 'latestMappingVersion'].some(name => !(name in spark))
        || typeof spark.current?.mappingChanged !== 'function') {
        console.warn('Spark has changed: its splats are sorted by Spark itself (splatScene.ts)');
        return;
      }
      const tree = (mesh.packedSplats as any)?.lodSplats;
      const drawn = tree ?? mesh.packedSplats;
      if (!sorterHasSplats) {
        const packed = drawn.packedArray.slice();
        post({ type: 'splats', packed, count: drawn.numSplats, chosen: !!tree }, [packed]);
        sorterHasSplats = true;
      }
      // With other splats about (the fog's wisps, the stars) it is done Spark's way: the worker only knows this mesh's
      const isAlone = () => spark.current.mapping.length === 1 && spark.current.mapping[0].node === mesh;

      // 1. The orders' way to the graphics chip. A texture it still draws with isn't written to
      const textures: THREE.DataTexture[] = [];
      let turn = 0;
      const nextTexture = (rows: number) => {
        turn = (turn + 1) % TEXTURES_IN_TURN;
        if (!textures[turn] || textures[turn].image.height < rows) {
          textures[turn]?.dispose();
          const texture = new THREE.DataTexture(new Uint32Array(rows * ROW), ROW / 4, rows, THREE.RGBAIntegerFormat, THREE.UnsignedIntType);
          texture.internalFormat = 'RGBA32UI';
          texture.needsUpdate = true;
          spark.renderer.initTexture(texture);
          textures[turn] = texture;
        }
        return textures[turn];
      };
      const upload = (order: Order, splats: number) => {
        const rows = Math.ceil(Math.min(splats, order.active) / ROW) - order.rows;
        if (rows <= 0) return;
        const { state, properties } = spark.renderer as THREE.WebGLRenderer;
        const gl = spark.renderer.getContext() as WebGL2RenderingContext;
        const [flipped, multiplied] = [gl.getParameter(gl.UNPACK_FLIP_Y_WEBGL), gl.getParameter(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL)];
        state.activeTexture(gl.TEXTURE0);
        state.bindTexture(gl.TEXTURE_2D, (properties.get(order.texture) as any).__webglTexture);
        gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, order.rows, ROW / 4, rows, gl.RGBA_INTEGER, gl.UNSIGNED_INT, order.numbers, order.rows * ROW);
        state.unbindTexture();
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, flipped);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, multiplied);
        order.rows += rows;
      };

      // 2. A sort. Spark's own reads the distances back from the chip and has a worker of its own; this has neither
      let camera: THREE.Camera | null = null;
      let sorting: ViewChoice | null = null;
      let coming: Order | null = null;
      let shown: Order | null = null;
      const spare: Uint32Array[] = [];
      // When the last sort began, how long it took to come back, and how long it was since the one before, in milliseconds
      let [sortBegan, sortTook, sortsApart] = [0, 1, 1];
      const eye = new THREE.Vector3();
      const driveSort = spark.driveSort.bind(spark);
      spark.driveSort = async () => {
        if (!isAlone() || !camera) return driveSort();
        const { current } = spark;
        if (spark.isDisposed || spark.sorting || !spark.sortDirty || spark.latestMappingVersion !== current.mappingVersion || current.mappingChanged()) return;
        spark.sorting = true;
        spark.sortDirty = false;
        const now = performance.now();
        [spark.lastSortTime, sortsApart, sortBegan] = [now, now - sortBegan, now];
        const view = new ViewChoice(camera, mesh, spark.clipXY, sorting, sortTook / sortsApart);
        sorting = view;
        const from = mesh.worldToLocal(eye.setFromMatrixPosition(camera.matrixWorld)).toArray();
        spark.maxSplats = Math.max(spark.maxSplats, Math.ceil(current.maxSplats / ROW) * ROW);
        let numbers = spare.pop();
        if (!numbers || numbers.length < spark.maxSplats) numbers = new Uint32Array(spark.maxSplats);
        const sorted = await new Promise<FromWorker & { type: 'sorted' }>(resolve => {
          sorts.set(++lastSort, resolve);
          post({ type: 'sort', id: lastSort, from, near: view.near, count: current.numSplats, order: numbers }, [numbers]);
        });
        if (spark.isDisposed) return;
        sortTook = performance.now() - sortBegan;
        coming = {
          view, near: sorted.near, active: sorted.active, closest: sorted.closest * mesh.matrixWorld.getMaxScaleOnAxis(),
          numbers: sorted.order, texture: nextTexture(sorted.order.length / ROW), rows: 0, mappingVersion: current.mappingVersion,
        };
        // (`sorting` stays on until it is shown, in the next frames)
        spark.setDirty();
      };
      const show = (order: Order) => {
        if (shown) spare.push(shown.numbers);
        shown = order;
        coming = null;
        spark.orderingTexture = order.texture;
        spark.activeSplats = order.active;
        // (as Spark does: splats that have been added or taken away show with the first order that knows of it)
        if (spark.current.mappingVersion === order.mappingVersion && spark.current.mappingVersion !== spark.display.mappingVersion) {
          spark.accumulators.push(spark.display);
          spark.display = spark.current;
        }
        spark.sorting = false;
      };
      // (Spark's way, with this worker, from the distances it has read back)
      const sparks = spark.sortWorker;
      spark.sortWorker = {
        async call(name: string, { numSplats, readback, ordering }: any) {
          if (name !== 'sortSplats32') throw new Error(`Spark asks its sorting worker for something new: ${name}`);
          const sorted = await new Promise<FromWorker & { type: 'sorted' }>(resolve => {
            sorts.set(++lastSort, resolve);
            post({ type: 'sort', id: lastSort, from: readback, near: null, count: numSplats, order: ordering }, [ordering, readback]);
          });
          spark.orderingTexture = nextTexture(sorted.order.length / ROW);
          [shown, coming, sorting] = [null, null, null];
          return { activeSplats: sorted.active, ordering: sorted.order, readback: sorted.from };
        },
        dispose() {
          for (const texture of textures) texture?.dispose();
        },
      };
      // (a sort under way still ends in Spark's own worker)
      if (sparks) setTimeout(() => sparks.dispose(), 5000);
      spark.readPause = 0;

      // 3. The worker has to know which splats the level of detail has chosen
      if (tree) {
        const updateLodIndices = spark.updateLodIndices.bind(spark);
        const choicesInTurn: any[] = [];
        spark.updateLodIndices = (meshes: Map<string, SplatMesh>, choices: Record<string, { lodId: number; numSplats: number; indices: Uint32Array }>) => {
          for (const [id, { lodId, numSplats, indices }] of Object.entries(choices)) {
            if (meshes.get(id) !== mesh) continue;
            const splats = indices.slice(0, numSplats);
            post({ type: 'choose', splats }, [splats]);
            const instance = spark.lodInstances.get(mesh);
            if (!instance) continue;
            choicesInTurn.push(instance);
            if (choicesInTurn.length < TEXTURES_IN_TURN) spark.lodInstances.delete(mesh);
            // (Spark makes the tree anew, under another id, when a photo has covered the scene for a while)
            else spark.lodInstances.set(mesh, Object.assign(choicesInTurn.shift(), { lodId }));
          }
          updateLodIndices(meshes, choices);
        };
      }

      // 4. Spark writes all the splats again, as seen from the camera, each time that has moved: 18 milliseconds of a slow
      // phone's chip, in one frame. The splats don't change by it, only how exactly their places are kept (16 bits, as from
      // the camera). So it is done when the camera has got far, against how close the closest splats are, and once it rests
      let restsSince = 0;
      const lastSeen = new THREE.Matrix4();
      const updateInternal = spark.updateInternal.bind(spark);
      spark.updateInternal = (request: { camera: THREE.Camera }) => {
        if (isAlone() && camera && spark.current.numSplats) {
          const { camera: viewer } = request;
          viewer.getWorldPosition(eye);
          const moved = eye.distanceTo(spark.current.viewOrigin);
          const isResting = performance.now() - restsSince > RESTING;
          const isFar = moved > (isResting ? 0 : EXACT_WITHIN * ((coming ?? shown)?.closest ?? 0));
          if (isFar) spark.sortedCenter.setScalar(-Infinity);
          else {
            // (Spark sees no change of view then)
            spark.sortedCenter.copy(eye);
            viewer.getWorldDirection(spark.sortedDir);
            if (!sorting || sorting.isOutdated(viewer)) spark.sortDirty = true;
          }
        }
        return updateInternal(request);
      };

      // A new order for each sort that is done, as soon as it is
      const interval = tree ? LEVELED_SORT_INTERVAL : 0;
      const framesApart = tree ? LEVELED_SORT_FRAMES : 1;
      let framesSince = framesApart;
      const onBeforeRender = spark.onBeforeRender.bind(spark);
      spark.onBeforeRender = (...args: any[]) => {
        framesSince++;
        // (in VR it is one eye's: the choice is made for both, in the middle between them)
        const { xr } = spark.renderer;
        const viewer: THREE.Camera = xr.isPresenting ? xr.getCamera() : args[2];
        camera = viewer;
        if (!lastSeen.equals(viewer.matrixWorld)) {
          lastSeen.copy(viewer.matrixWorld);
          restsSince = performance.now();
        }
        // The order that has come goes to the chip in two frames, not to hold up one; what is only needed later, after that.
        // Once the camera rests, all of it, to be there when it moves off
        const next = coming ?? shown;
        if (next) {
          const first = next.near[0];
          const isResting = performance.now() - restsSince > RESTING;
          upload(next, isResting ? next.active : Math.min(next.near[1], next.rows * ROW + first / UPLOADED_IN));
          if (coming && coming.rows * ROW >= Math.min(first, coming.active)) show(coming);
        }
        const isDue = framesSince >= framesApart && performance.now() - spark.lastSortTime >= interval;
        spark.autoUpdate = !isAlone() || (!spark.sorting && isDue);
        const { lastSortTime } = spark;
        onBeforeRender(...args);
        // (it may start one right away)
        if (spark.lastSortTime !== lastSortTime) framesSince = 0;
        // 5. The chip gets only the splats in the view, which are the first in the order (nearView.ts). If the camera has
        // got away from them, it gets those round it too, and at last all, as Spark would do: some at the edge may be
        // drawn in the wrong order for a frame or two
        if (shown) {
          const place = (['tight', 'wide'] as const).findIndex(which => shown!.view.covers(viewer, which));
          const count = Math.min(place < 0 ? Infinity : shown.near[place], shown.active);
          upload(shown, count);
          spark.geometry.instanceCount = count;
        }
        if (coming) spark.setDirty();
      };
    },

    dispose() {
      worker.terminate();
      onLoad = null;
      onError = null;
      sorts.clear();
    },
  };
}

// Spark's own
const ENCODING = { rgbMin: 0, rgbMax: 1, lnScaleMin: -12, lnScaleMax: 9, sh1Max: 1, sh2Max: 1, sh3Max: 1 };

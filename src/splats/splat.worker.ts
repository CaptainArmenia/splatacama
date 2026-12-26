import { analyzeSite, parsePacked, parseSplat, type ParsedSplat, type SiteGrids } from '@/effects/siteAnalysis';
import { buildWalkArea, type WalkArea } from '@/utils/walkArea';
import { DepthSort } from './depthSort';
import type { NearView } from './nearView';
import type { PackedScene } from './packed';
import { decodePrepared, HEADER_BYTES, PLANES, TREE_PLANES } from './preparedSplat';

/**
 * A scene's worker: downloads and unpacks its splats, reads the site off them, and then sorts them for each new view
 * (depthSort.ts), all without holding up the page. See splatScene.ts, its other end.
 */

export type LoadRequest = {
  // A prepared scene (.psplat), or a .splat file, which is handed on as it is for Spark to read
  url: string;
  metersPerFileUnit: number;
  // For analyzeSite, in metres
  siteRadius: number;
  half: number;
  // Where visitors in VR start (see buildWalkArea); null: nobody will walk here
  walkFrom: { x: number; z: number } | null;
};
export type Loaded = {
  // One or the other
  scene: PackedScene | null;
  file: Uint8Array | null;
  // The scene's own splats, how many
  count: number;
  grids: SiteGrids;
  walkArea: WalkArea | null;
};
export type ToWorker =
  | { type: 'load'; request: LoadRequest }
  | { type: 'splats'; packed: Uint32Array; count: number; chosen: boolean }
  | { type: 'choose'; splats: Uint32Array }
  // From a point, those near a view first, or from distances already known
  | { type: 'sort'; id: number; from: [number, number, number] | Uint32Array; near: NearView | null; count: number; order: Uint32Array };
export type FromWorker =
  | { type: 'progress'; received: number; total: number }
  | { type: 'unpacking' }
  | { type: 'loaded'; loaded: Loaded }
  | { type: 'failed'; message: string }
  // (`near`: how many come first, in the view, and with those in the wider one round it; `closest`: how far the closest of
  // those in the view are, but for a few that float about)
  | { type: 'sorted'; id: number; active: number; near: [number, number]; closest: number; order: Uint32Array; from: [number, number, number] | Uint32Array };

const scope = self as unknown as {
  postMessage: (message: FromWorker, transfer: Transferable[]) => void;
  onmessage: ((event: MessageEvent<ToWorker>) => void) | null;
};
const send = (message: FromWorker, arrays: ArrayBufferView[] = []) => (
  scope.postMessage(message, [...new Set(arrays.map(array => array.buffer as ArrayBuffer))]));

const joined = (chunks: Uint8Array[], length: number) => {
  const bytes = new Uint8Array(length);
  let at = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, at);
    at += chunk.byteLength;
  }
  return bytes;
};

/**
 * Downloads a file, handing each piece on as it comes. (Its reader is left as it is at the end: releasing it can hang
 * Safari 26 for good after a large file, see webpack/sparkWorkerFix.js. For the same reason nothing here is piped.)
 */
async function download(url: string, onPiece: (piece: Uint8Array) => void | Promise<void>) {
  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error(`No se pudo descargar la escena (HTTP ${response.status})`);
  const total = Number(response.headers.get('content-length')) || 0;
  const reader = response.body.getReader();
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    received += value.byteLength;
    send({ type: 'progress', received, total });
    await onPiece(value);
  }
}

/** A prepared scene, unzipped while it downloads */
async function downloadPrepared(url: string): Promise<PackedScene> {
  const unzip = new DecompressionStream('gzip');
  const input = unzip.writable.getWriter();
  const output = unzip.readable.getReader();
  const unzipped = (async () => {
    // Its size is in its first bytes; until those are in, the pieces are kept
    let bytes: Uint8Array | null = null;
    let first: Uint8Array[] = [];
    let length = 0;
    for (;;) {
      const { done, value } = await output.read();
      if (done) break;
      if (bytes) {
        if (length + value.byteLength > bytes.byteLength) throw new Error('A prepared scene is longer than it says');
        bytes.set(value, length);
      } else first.push(value);
      length += value.byteLength;
      if (!bytes && length >= HEADER_BYTES) {
        const start = joined(first, length);
        first = [];
        const header = new DataView(start.buffer);
        const planes = PLANES + (header.getUint32(8, true) === 1 ? TREE_PLANES : 0);
        bytes = new Uint8Array(Math.max(length, HEADER_BYTES + header.getUint32(4, true) * planes));
        bytes.set(start);
      }
    }
    if (!bytes || length !== bytes.byteLength) throw new Error('A prepared scene is cut short');
    return bytes;
  })();
  // (an error in the zip shows in `unzipped`, or first here, and is the same one)
  unzipped.catch(() => {});
  await download(url, piece => input.write(piece as Uint8Array<ArrayBuffer>));
  send({ type: 'unpacking' });
  await input.close();
  return decodePrepared(await unzipped);
}

async function load({ url, metersPerFileUnit, siteRadius, half, walkFrom }: LoadRequest): Promise<Loaded> {
  let scene: PackedScene | null = null;
  let file: Uint8Array | null = null;
  let splats: ParsedSplat;
  if (/\.psplat(\?|$)/.test(url)) {
    scene = await downloadPrepared(url);
    splats = parsePacked(scene, metersPerFileUnit);
  } else {
    const pieces: Uint8Array[] = [];
    let length = 0;
    await download(url, piece => {
      pieces.push(piece);
      length += piece.byteLength;
    });
    send({ type: 'unpacking' });
    file = joined(pieces, length);
    splats = parseSplat(file, metersPerFileUnit);
  }
  const grids = analyzeSite(splats, siteRadius, half);
  const walkArea = walkFrom && buildWalkArea(splats, walkFrom, siteRadius);
  if (scene) sorter.setSplats(scene.packed, scene.count, scene.tree !== null);
  return { scene, file, count: splats.count, grids, walkArea };
}

const sorter = new DepthSort();
const FLOATING = 0.02;

scope.onmessage = ({ data }) => {
  if (data.type === 'load') {
    load(data.request).then(loaded => {
      const { scene, file } = loaded;
      send({ type: 'loaded', loaded }, [scene?.packed, scene?.tree, file].filter(array => !!array));
    }, (error: unknown) => send({ type: 'failed', message: error instanceof Error ? error.message : String(error) }));
  } else if (data.type === 'splats') sorter.setSplats(data.packed, data.count, data.chosen);
  else if (data.type === 'choose') sorter.choose(data.splats);
  else {
    const { id, from, near, count, order } = data;
    if (Array.isArray(from)) {
      const counts = sorter.sortFrom(from, near, count, order);
      const closest = counts[0] ? sorter.distance(order[Math.floor(counts[0] * (1 - FLOATING))], from) : Infinity;
      send({ type: 'sorted', id, active: count, near: counts, closest, order, from }, [order]);
    } else {
      const active = sorter.sortKeys(from, count, order);
      send({ type: 'sorted', id, active, near: [active, active], closest: 0, order, from }, [order, from]);
    }
  }
};

import type { Heights } from './region';
import { shorePicture } from './shore';

/**
 * Fetches and unpacks the map's close-by tiles away from the page, and cuts them in strips that regionScene.ts hands to the
 * graphics chip one per frame. Safari unpacks a picture on the thread that asks for it (25 ms a tile) and takes as long
 * again to hand over a whole one, so the map stumbled at each tile that arrived. It also works out
 * where waves come in to the shore (shore.ts).
 */

export type TileRequest = { path: string; url: string };
/** `strips` go from the north down; empty when the tile failed */
export type TileAnswer = { path: string; strips: ImageBitmap[]; error?: string };
export type ShoreRequest = { coast: Omit<Heights, 'metres'> };
export type ShoreAnswer = { shore: Uint8Array<ArrayBuffer> };

const STRIP_ROWS = 256;
/** The pixels as they are in the file: the graphics chip reads them as sRGB */
const AS_THEY_ARE: ImageBitmapOptions = { colorSpaceConversion: 'none', premultiplyAlpha: 'none' };

const scope = self as unknown as {
  postMessage: (message: TileAnswer | ShoreAnswer, transfer: Transferable[]) => void;
  onmessage: ((event: MessageEvent<TileRequest | ShoreRequest>) => void) | null;
};
const answer = (message: TileAnswer) => scope.postMessage(message, message.strips);

async function cut(file: Blob): Promise<ImageBitmap[]> {
  const tile = await createImageBitmap(file, AS_THEY_ARE);
  const strips: ImageBitmap[] = [];
  for (let top = 0; top < tile.height; top += STRIP_ROWS) {
    strips.push(await createImageBitmap(tile, 0, top, tile.width, Math.min(STRIP_ROWS, tile.height - top), AS_THEY_ARE));
  }
  tile.close();
  return strips;
}

// They are fetched side by side but unpacked one after the other: a tile takes 26 MB unpacked, twice that while it is cut,
// and a phone may ask for six at once
let last: Promise<unknown> = Promise.resolve();

scope.onmessage = async ({ data }) => {
  if ('coast' in data) {
    const shore = shorePicture(data.coast);
    scope.postMessage({ shore }, [shore.buffer]);
    return;
  }
  const { path, url } = data;
  try {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const file = await response.blob();
    const strips = last.then(() => cut(file), () => cut(file));
    last = strips;
    answer({ path, strips: await strips });
  } catch (error) {
    answer({ path, strips: [], error: String(error) });
  }
};

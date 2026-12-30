/**
 * Prepares a scene's .splat for the app: a .psplat with the splats as Spark holds them and, with --tree, the tree for its
 * level of detail, made here by Spark's own code instead of in every visitor's browser (format: the app's
 * src/splats/preparedSplat.ts). Every value is as Spark would have it; the file is checked by reading it back.
 *
 *   node tools/prepare_splat.mjs <in.splat> <out.psplat> [--tree]
 *
 * --tree: for a scene over the app's SPLAT_BUDGET (2 million), and for the version headsets load. REPO is the app's folder
 * (default ~/repos/splatacama). Run it again for every file if Spark is updated and its encoding or its tree has changed.
 */
import fs from 'node:fs';
import module from 'node:module';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import zlib from 'node:zlib';

const REPO = process.env.REPO ?? path.join(os.homedir(), 'repos/splatacama');
const [input, output] = process.argv.slice(2).filter(arg => !arg.startsWith('--'));
const wantsTree = process.argv.includes('--tree');

// Spark's worker, which decodes files and builds the trees, run here
const spark = fs.readFileSync(path.join(REPO, 'node_modules/@sparkjsdev/spark/dist/spark.module.js'), 'utf8');
const code = (0, eval)(`(${spark.split('\n').find(line => line.startsWith('var jsContent = ')).slice('var jsContent = '.length).replace(/;\s*$/, '')})`);
const wasm = Buffer.from(spark.match(/base64ToUint8\)\("([A-Za-z0-9+/=]+)"/)[1], 'base64');
const listeners = new Set();
let answer;
globalThis.self = {
  postMessage: message => { if (message.status === undefined) answer(message); },
  addEventListener: (_, listener) => listeners.add(listener),
  removeEventListener: (_, listener) => listeners.delete(listener),
};
const send = data => { for (const listener of [...listeners]) listener({ data }); };
const log = console.log;
console.log = () => {};
(0, eval)(code);
send({ name: 'init-wasm', module: await WebAssembly.compile(wasm) });
const call = (name, args) => new Promise((resolve, reject) => {
  answer = ({ result, error }) => (error === undefined ? resolve(result) : reject(error));
  send({ id: 1, name, args });
});

// The app's own code for the format (its imports leave out .ts)
module.registerHooks({
  resolve: (specifier, context, next) => next(/^\.\.?\/[^.]+$/.test(specifier) ? `${specifier}.ts` : specifier, context),
});
const app = file => import(pathToFileURL(path.join(REPO, 'src/splats', file)).href);
const { encodePrepared, ordered } = await app('prepareSplat.ts');
const { decodePrepared } = await app('preparedSplat.ts');

const file = fs.readFileSync(input);
const read = await call('loadPackedSplats', { fileBytes: new Uint8Array(file), fileType: 'splat', lod: wantsTree || undefined });
const splats = wantsTree ? read.lodSplats : read;
const expected = { rgbMin: 0, rgbMax: 1, lnScaleMin: -12, lnScaleMax: 9, lodOpacity: wantsTree };
for (const [name, value] of Object.entries(expected)) {
  if ((splats.splatEncoding[name] ?? false) !== value) throw new Error(`Spark encodes differently now: ${name} is ${splats.splatEncoding[name]}`);
}
const scene = ordered({ count: splats.numSplats, packed: splats.packedArray, tree: wantsTree ? splats.extra.lodTree : null });
const zipped = zlib.gzipSync(encodePrepared(scene), { level: 9 });

const back = decodePrepared(new Uint8Array(zlib.gunzipSync(zipped)));
const same = (a, b) => (a === null && b === null) || Buffer.compare(Buffer.from(a.buffer, a.byteOffset, a.byteLength), Buffer.from(b.buffer, b.byteOffset, b.byteLength)) === 0;
if (back.count !== scene.count || !same(back.packed, scene.packed) || !same(back.tree, scene.tree)) throw new Error('It does not come back as it was');
fs.writeFileSync(output, zipped);
log(`${path.basename(output)}: ${(file.length / 1e6).toFixed(1)} -> ${(zipped.length / 1e6).toFixed(1)} MB, ${file.length / 32} splats${wantsTree ? `, ${scene.count} with the tree` : ''}`);

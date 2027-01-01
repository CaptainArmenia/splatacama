// sea_shader.mjs <the app's folder> <site>_sea_v<n>.bin <out.txt> [src/effects/rockyShore.ts]          the pixel shader of a shore of boulders as the app would make it from its source right now, for that site's file
// With SHADER=<out.txt> every script here that opens a page puts it in place of the page's own (page.py): a change of the shader, or of the numbers in the file, is seen in seconds and without a build. What the vertex shader does isn't in it.
// It needs the app's packages (pnpm install): rolldown, which the tests bring along.
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const [app, sea, out, file = 'src/effects/rockyShore.ts'] = process.argv.slice(2);
const store = path.join(path.resolve(app), 'node_modules/.pnpm');
const packer = fs.readdirSync(store).find(name => /^rolldown@/.test(name));
const { rolldown } = await import(pathToFileURL(`${store}/${packer}/node_modules/rolldown/dist/index.mjs`));
const entry = path.resolve(app, file);
const bundle = await rolldown({
  input: entry,
  external: ['three'],
  resolve: { alias: { '@': path.resolve(app, 'src') } },
  plugins: [{ name: 'let-it-out', transform: (code, id) => (id === entry ? `${code}\nexport { fragmentHead };\n` : undefined) }],
  logLevel: 'silent',
});
const { output } = await bundle.generate({ format: 'esm' });
// (beside the app's packages for a moment: it imports three.js)
const made = path.join(path.resolve(app), 'node_modules', `.sea_shader_${process.pid}.mjs`);
fs.writeFileSync(made, output[0].code);
try {
  const { fragmentHead } = await import(pathToFileURL(made));
  const bytes = fs.readFileSync(sea);
  const facts = JSON.parse(bytes.subarray(8, 8 + bytes.readUInt32LE(4)).toString());
  fs.writeFileSync(out, fragmentHead(facts));
  console.log(out, fs.statSync(out).size, 'bytes');
} finally {
  fs.unlinkSync(made);
}

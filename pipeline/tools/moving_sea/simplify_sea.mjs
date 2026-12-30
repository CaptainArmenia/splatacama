// simplify_sea.mjs <folder> <three.js's meshopt_simplifier.module.js>: called by coarse.py. Makes the open sea's triangles fewer
// Reads place.f32 (3 numbers a point: where it lies, spread out flat), traits.f32 (what else it has, each measured in how far it may be off), index.u32 (the triangles), ring.f32 (metres from the centre) and info.json. Writes coarse.u32
// It works ring by ring, each looser than the one inside it; the edges between rings stay, so every round has them elsewhere
import { readFileSync, writeFileSync } from 'node:fs';

const [folder, library] = process.argv.slice(2);
const { MeshoptSimplifier } = await import(library);
await MeshoptSimplifier.ready;
const read = (name, Kind) => new Kind(new Uint8Array(readFileSync(`${folder}/${name}`)).buffer);
const { traits: count, error, loose, rounds } = JSON.parse(readFileSync(`${folder}/info.json`));
const [place, traits, ring] = ['place.f32', 'traits.f32', 'ring.f32'].map(name => read(name, Float32Array));
let index = read('index.u32', Uint32Array);
for (const edges of rounds) {
  const rings = Array.from({ length: edges.length - 1 }, () => []);
  for (let i = 0; i < index.length; i += 3) {
    const [a, b, c] = index.subarray(i, i + 3);
    const metres = (ring[a] + ring[b] + ring[c]) / 3;
    let k = 0;
    while (k < edges.length - 2 && metres >= edges[k + 1]) k++;
    rings[k].push(a, b, c);
  }
  const left = [];
  rings.forEach((triangles, k) => {
    if (!triangles.length) return;
    const weights = Array(count).fill(1 / Math.max(1, edges[k] / loose));
    const [fewer] = MeshoptSimplifier.simplifyWithAttributes(new Uint32Array(triangles), place, 3, traits, count, weights, null, 0, error, ['LockBorder', 'ErrorAbsolute']);
    for (const vertex of fewer) left.push(vertex);
  });
  index = new Uint32Array(left);
}
writeFileSync(`${folder}/coarse.u32`, index);

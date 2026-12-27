// Which animals are played at each site, by day and by night, and why. For us, not for visitors: a look into
// src/data/siteAnimals.json, which the splat pipeline's tools/sound_species.py writes and the tests compare with the app.
//
//   pnpm animals                      every site
//   pnpm animals el aguilucho         a place, or an animal: every word has to be somewhere in the line
//   pnpm animals tenca cachinales     whether one is played there, and on what evidence
//   pnpm animals night pequén
//   ... --json, --csv                 the same lines, for another program
import { readFileSync } from 'node:fs';

const record = JSON.parse(readFileSync(new URL('../src/data/siteAnimals.json', import.meta.url), 'utf8'));
const plain = text => text.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase();
const args = process.argv.slice(2);
const words = args.filter(arg => !arg.startsWith('--')).flatMap(arg => plain(arg).split(/[\s,]+/)).filter(Boolean);
const rows = record.filter(row => {
  const line = plain([row.site, row.place, row.when, row.animal, row.species].join(' '));
  return words.every(word => line.includes(word));
});

const columns = {
  Site: row => row.site,
  Place: row => row.place,
  When: row => row.when,
  Animal: row => row.animal,
  Species: row => row.species,
  'Nearest sighting': row => row.why ?? `${row.nearestKm} km`,
  'Within 10 km': row => row.within10Km ?? '',
  'Within 30 km': row => row.within30Km ?? '',
};

if (args.includes('--json')) {
  console.log(JSON.stringify(rows, null, 2));
} else if (args.includes('--csv')) {
  const cell = value => (/[",\n]/.test(value) ? `"${String(value).replaceAll('"', '""')}"` : String(value));
  const all = { ...columns, Recordings: row => row.recordings.join(' ') };
  console.log([Object.keys(all), ...rows.map(row => Object.values(all).map(value => value(row)))].map(line => line.map(cell).join(',')).join('\n'));
} else if (!rows.length) {
  console.log(`Nothing in the record with "${words.join(' ')}".`);
  process.exitCode = 1;
} else if (!words.length) {
  for (const site of new Set(rows.map(row => row.site))) {
    const here = rows.filter(row => row.site === site);
    console.log(`\n${here[0].place} (${site})`);
    for (const when of new Set(here.map(row => row.when))) {
      console.log(`  ${when.padEnd(13)}${here.filter(row => row.when === when).map(row => row.animal).join(', ')}`);
    }
  }
} else {
  const table = [Object.keys(columns), ...rows.map(row => Object.values(columns).map(value => String(value(row))))];
  const widths = table[0].map((_, i) => Math.max(...table.map(line => line[i].length)));
  for (const line of table) console.log(line.map((text, i) => text.padEnd(widths[i])).join('  ').trimEnd());
}

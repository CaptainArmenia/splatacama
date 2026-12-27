import { describe, expect, it } from 'vitest';
import siteAnimals from '@/data/siteAnimals.json';
import { sites } from '@/data/sites';
import soundCredits from '@/data/soundCredits.json';
import soundscapeData from '@/data/soundscapes.json';
import type { Mood, Soundscape } from './soundscape';
import { animalsNow } from './soundTexts';

type Row = { site: string; place: string; when: string; animal: string; species: string; recordings: string[]; nearestKm?: number; within30Km?: number; why?: string };
const RECORD = siteAnimals as Row[];
const SOUNDSCAPES = soundscapeData as unknown as Record<string, Soundscape>;
const DAY: Mood = { night: false, hour: 15, fog: false };
const NIGHT: Mood = { night: true, hour: 24, fog: false };
const STALE = "siteAnimals.json isn't what the app plays: run the pipeline's `tools/sound_species.py sightings <app folder>`";

describe('siteAnimals.json, our record of which animal is played where (pnpm animals)', () => {
  it('says just what the app plays', () => {
    for (const { id } of sites) {
      const listed = (when: string) => RECORD.filter(row => row.site === id && row.when === when).map(({ animal }) => animal);
      const soundscape = SOUNDSCAPES[id];
      expect(listed('day'), `${id}: ${STALE}`).toEqual(animalsNow(soundscape, DAY));
      expect(listed('night'), `${id}: ${STALE}`).toEqual(animalsNow(soundscape, NIGHT));
      expect(listed('always'), `${id}: ${STALE}`).toEqual(soundscape.horses ? ['caballos'] : []);
      expect(listed('if turned on'), `${id}: ${STALE}`).toEqual(soundscape.goats ? ['cabras'] : []);
    }
    expect([...new Set(RECORD.map(({ site }) => site))].sort()).toEqual(sites.map(({ id }) => id).sort());
  });

  it('gives the evidence for each, and its recordings', () => {
    const urls = new Set(Object.values(soundCredits as Record<string, { url: string }[]>).flat().map(({ url }) => url));
    for (const { place, animal, species, recordings, nearestKm, within30Km, why } of RECORD) {
      const what = `${animal}, ${place}`;
      expect(species, what).toMatch(/^[A-Z][a-z]+ [a-z]+$/);
      expect(recordings.length, what).toBeGreaterThan(0);
      for (const url of recordings) expect(urls.has(url), `${what}: ${url}`).toBe(true);
      // A bird is played only where it has been seen within 30 km (hardly anyone reports crickets)
      if (!why && animal !== 'grillos') {
        expect(nearestKm, what).toBeLessThan(30);
        expect(within30Km, what).toBeGreaterThan(0);
      }
    }
  });
});

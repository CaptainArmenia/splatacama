import { existsSync } from 'node:fs';
import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { sites } from '@/data/sites';
import soundCredits from '@/data/soundCredits.json';
import soundscapeData from '@/data/soundscapes.json';
import type { SiteAnalysis } from '@/effects/siteAnalysis';
import { awake, SPECIES } from './life';
import { DEFAULT_CHOICE, SOUND_NAMES, soundsOf } from './sceneSound';
import { parseChoice } from './soundChoice';
import { atEars, SOUNDS } from './soundFiles';
import { atHeight, shelterAt, SiteFrame, windStrength, type Mood, type Soundscape } from './soundscape';
import { animalsNow, directionName, distanceName, soundCreditsOf, soundText } from './soundTexts';
import { TURBINE_RECORDINGS } from './turbineSound';

const SOUNDSCAPES = soundscapeData as unknown as Record<string, Soundscape>;
const DAY: Mood = { night: false, hour: 15, fog: false };
const NIGHT: Mood = { night: true, hour: 24, fog: false };
const FOG: Mood = { ...DAY, fog: true };

describe('soundscapes.json', () => {
  it('has every site, and only sites', () => {
    expect(Object.keys(SOUNDSCAPES).sort()).toEqual(sites.map(({ id }) => id).sort());
  });

  it('names only sounds and animals there are recordings of', () => {
    for (const { sea, air, plants, birds, nightBirds } of Object.values(SOUNDSCAPES)) {
      for (const sound of [...sea.map(({ sound }) => sound), air, ...(plants ? [plants] : [])]) {
        expect(SOUNDS[sound]?.file).toMatch(/^sound_[a-z_]+_v\d+\.mp3$/);
      }
      for (const name of [...birds, ...nightBirds]) {
        const calls = SOUNDS[SPECIES[name]?.set]?.clips?.[name];
        expect(calls?.length, name).toBeGreaterThan(0);
      }
    }
  });

  it('keeps every call inside its file', () => {
    for (const { clips, seconds } of Object.values(SOUNDS)) {
      for (const [from, length] of Object.values(clips ?? {}).flat()) {
        expect(from).toBeGreaterThanOrEqual(0);
        expect(from + length).toBeLessThanOrEqual(seconds + 0.05);
      }
    }
  });

  // (they once shared a handful of recordings at slightly different levels, and ten of them sounded alike)
  it('gives every place a shore and a voice of its own', () => {
    const all = Object.values(SOUNDSCAPES);
    const voices = all.map(({ birds }) => birds[0]);
    expect(new Set(voices).size).toBe(voices.length);
    const shores = all.filter(({ sea }) => sea.length).map(({ sea }) => sea[0].sound);
    expect(new Set(shores).size).toBe(shores.length);
  });

  it('has no recording nobody hears', () => {
    const heard = new Set<string>(['horses', 'well', 'goats', 'crickets', 'wind_cactus', ...TURBINE_RECORDINGS.map(([name]) => name)]);
    for (const { sea, air, plants, birds, nightBirds } of Object.values(SOUNDSCAPES)) {
      for (const name of [...sea.map(({ sound }) => sound), air, ...(plants ? [plants] : [])]) heard.add(name);
      for (const name of [...birds, ...nightBirds]) heard.add(SPECIES[name].set);
    }
    expect(Object.keys(SOUNDS).filter(name => !heard.has(name))).toEqual([]);
  });

  it('says who recorded each sound, and under what licence', () => {
    const credits = soundCredits as Record<string, { by: string; licence: string; url: string }[]>;
    for (const soundscape of Object.values(SOUNDSCAPES)) {
      for (const { what, credits: list } of soundCreditsOf(soundscape, true)) {
        expect(list?.length, what).toBeGreaterThan(0);
        for (const { by, licence, url } of list) {
          expect(by).toBeTruthy();
          expect(licence).toBeTruthy();
          expect(url).toMatch(/^https:\/\//);
        }
      }
    }
    expect(Object.keys(credits).length).toBeGreaterThan(0);
  });
});

// The offline version's folder, where there is one: the sounds are in it too
it.skipIf(!existsSync('public/local-assets'))('the offline version has every sound', () => {
  for (const { file } of Object.values(SOUNDS)) expect(existsSync(`public/local-assets/${file}`), file).toBe(true);
});

describe('SiteFrame', () => {
  const near = (a: THREE.Vector3, b: [number, number, number]) => a.toArray().forEach((value, i) => expect(value).toBeCloseTo(b[i], 5));

  it("puts north where the viewer has it: (sin h, 0, cos h), y down (landmarks.json's heading)", () => {
    for (const heading of [0, 37, 90, 251]) {
      const angle = THREE.MathUtils.degToRad(heading);
      near(new SiteFrame(heading, 1).toViewer(new SiteFrame(heading, 1).toward(0, 1)), [Math.sin(angle), 0, Math.cos(angle)]);
    }
  });

  it('puts east on the right of who looks north from above', () => {
    const frame = new SiteFrame(37, 1);
    const north = frame.toward(0, 1);
    const east = frame.toward(90, 1);
    // (in the metric frame, y up: north x up = east)
    near(new THREE.Vector3().crossVectors(north, new THREE.Vector3(0, 1, 0)), east.toArray() as [number, number, number]);
  });

  it('comes back from the viewer', () => {
    const frame = new SiteFrame(120, 1.5);
    const point = new THREE.Vector3(3, 2, -7);
    near(frame.toMetric(frame.toViewer(point)), [3, 2, -7]);
    expect(frame.toViewer(point).length()).toBeCloseTo(point.length() / 1.5, 5);
  });
});

describe('atEars', () => {
  // Looking north, the metric frame's -z
  const right = new THREE.Vector3(1, 0, 0);

  it('makes the ear toward the sea hear it louder and brighter', () => {
    const [left, rightEar] = atEars(new THREE.Vector3(1, 0, 0), right);
    expect(rightEar.db).toBeGreaterThan(left.db);
    expect(rightEar.highsDb).toBeGreaterThan(left.highsDb);
  });

  it('makes both hear the same of what is ahead or behind, duller behind', () => {
    const ahead = atEars(new THREE.Vector3(0, 0, -1), right);
    const behind = atEars(new THREE.Vector3(0, 0, 1), right);
    expect(ahead[0].highsDb).toBeCloseTo(0);
    expect(behind[0].highsDb).toBeLessThan(ahead[0].highsDb);
    for (const [left, rightEar] of [ahead, behind]) expect(left.db).toBeCloseTo(rightEar.db);
  });
});

describe('the wind', () => {
  it('drops at night, in the camanchaca and near the ground', () => {
    const open: [number, number] = [0.9, 1.1];
    expect(windStrength(open, NIGHT, 2)).toBeLessThan(windStrength(open, DAY, 2));
    expect(windStrength(open, FOG, 2)).toBeLessThan(windStrength(open, DAY, 2));
    expect(windStrength(open, DAY, 2)).toBeLessThan(windStrength(open, DAY, 30));
    for (let hour = 18; hour < 32; hour += 0.5) expect(windStrength(open, { ...NIGHT, hour }, 2)).toBeGreaterThan(0);
  });

  it('is kept off by a wall upwind, not by one downwind, and not over its top', () => {
    // A wall 1.2 m high at x = 2, and open ground
    const cell = 0.2;
    const half = 12;
    const analysis = {
      n: 120, cell, half,
      cellOf: (x: number, z: number) => (Math.abs(x) >= half || Math.abs(z) >= half ? -1
        : Math.floor((z + half) / cell) * 120 + Math.floor((x + half) / cell)),
      topAt: (x: number) => (Math.abs(x - 2) < 0.3 ? 1.2 : 0),
    } as unknown as SiteAnalysis;
    const from = new THREE.Vector3(1, 0, 0);
    expect(shelterAt(analysis, new THREE.Vector3(0.5, 1.6, 0), from)).toBeGreaterThan(0.8);
    expect(shelterAt(analysis, new THREE.Vector3(0.5, 1.6, 0), from.clone().negate())).toBeLessThan(0.2);
    expect(shelterAt(analysis, new THREE.Vector3(0.5, 6, 0), from)).toBe(0);
    // (nothing is known off the map)
    expect(shelterAt(analysis, new THREE.Vector3(50, 1.6, 0), from)).toBe(0);
  });

  it("is strong at the water's edge and a breeze back from it", () => {
    for (const [name, { shore, wind }] of Object.entries(SOUNDSCAPES)) {
      if (shore < 100) expect(wind[0], name).toBeGreaterThan(0.65);
      else if (shore < 2000) expect(wind[0], name).toBeLessThan(0.5);
    }
  });

  it('goes from the value at the ground to the one high up', () => {
    expect(atHeight([1, 5], 0)).toBe(1);
    expect(atHeight([1, 5], 30)).toBeCloseTo(5, 5);
    expect(atHeight([1, 5], 300)).toBe(5);
  });
});

describe('the panel', () => {
  it('offers only what a site has', () => {
    expect(soundsOf(SOUNDSCAPES.pirca0, true)).toEqual(['wind', 'life', 'turbines']);
    expect(soundsOf(SOUNDSCAPES['pirca2-02'], false)).toEqual(['sea', 'wind', 'life', 'spots']);
    expect(soundsOf(SOUNDSCAPES.pirca13, false)).toEqual(['sea', 'wind', 'life', 'goats']);
    expect(soundsOf(undefined, false)).toEqual([]);
  });

  it('has something to say of every sound, at any hour', () => {
    for (const soundscape of Object.values(SOUNDSCAPES)) {
      for (const mood of [DAY, NIGHT, FOG]) {
        for (const name of soundsOf(soundscape, true)) {
          const { label, description } = soundText(name, soundscape, mood);
          expect(label).toBeTruthy();
          expect(description).toMatch(/^[A-ZÁÉÍÓÚÑ].*\.$/);
          expect(description).not.toMatch(/undefined|NaN/);
        }
      }
    }
  });

  it('names the animals of the hour', () => {
    expect(animalsNow(SOUNDSCAPES.pirca13, DAY)).toContain('aguilucho');
    expect(animalsNow(SOUNDSCAPES.pirca13, NIGHT)).toEqual(['pequén', 'gallina ciega', 'grillos']);
    // Before dawn the chincol already sings
    expect(awake(SOUNDSCAPES.pirca13, { ...NIGHT, hour: 29 })).toContain('chincol');
  });

  it('names the kind of shore only where it is heard from near', () => {
    expect(soundText('sea', SOUNDSCAPES['pirca2-02'], DAY).description).toMatch(/^Las olas en la playa, a unos 150 metros/);
    expect(soundText('sea', SOUNDSCAPES['pirca2-06'], DAY).description).toMatch(/^El oleaje, a unos 250 metros/);
    expect(soundText('sea', SOUNDSCAPES.pirca11, DAY).description).toMatch(/^El oleaje lejano: la orilla está a 1 km/);
  });

  it('names the side the sea is on, unless it is on several', () => {
    expect(soundText('sea', SOUNDSCAPES['pirca2-09'], DAY).description).toMatch(/hacia el suroeste\.$/);
    expect(soundText('sea', SOUNDSCAPES['pirca2-05'], DAY).description).toMatch(/por varios lados\.$/);
  });

  it('writes directions and distances as one says them', () => {
    expect([0, 44, 91, 180, 260, 359].map(directionName)).toEqual(['norte', 'noreste', 'este', 'sur', 'oeste', 'norte']);
    expect([21, 144, 1021, 2811].map(distanceName)).toEqual(['unos 20 metros', 'unos 150 metros', '1 km', '2,8 km']);
  });

  it('keeps what a visitor chose before there were so many sounds', () => {
    expect(parseChoice(null, null)).toEqual(DEFAULT_CHOICE);
    expect(parseChoice('{"wind":true,"turbines":true}', null)).toEqual(DEFAULT_CHOICE);
    expect(parseChoice('{"wind":true,"turbines":false}', null)).toEqual({ ...DEFAULT_CHOICE, turbines: false });
    // Who had turned everything off doesn't get new sounds
    const off = Object.fromEntries(SOUND_NAMES.map(name => [name, false]));
    expect(parseChoice('{"wind":false,"turbines":false}', null)).toEqual(off);
    expect(parseChoice(null, '1')).toEqual(off);
    expect(parseChoice('not JSON', null)).toEqual(DEFAULT_CHOICE);
    const mine = { ...DEFAULT_CHOICE, goats: true, sea: false };
    expect(parseChoice(JSON.stringify(mine), '1')).toEqual(mine);
  });
});

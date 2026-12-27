import * as THREE from 'three';
import {
  between, bushClumps, dbToGain, glideTo, shelterAt, smoothstep, windFrom, windStrength, type Ear, type Mood, type SiteFrame,
  type Soundscape,
} from './soundscape';
import type { SiteAnalysis } from '@/effects/siteAnalysis';
import { createPlace, createPlacedOutput, playLoop, type SoundLibrary } from './soundFiles';

/**
 * The wind, from recordings of it over ground like the site's (dry grass, scrub, rocks, a headland), made to fit where
 * the visitor is: as strong as the site is open, the hour and the camanchaca let it be, more so higher up, and weaker and
 * duller down behind the pirca's walls, which is what they were built for. The bushes nearest to the visitor, where there
 * are any, rustle from where they stand, and at the cactus its spines hiss, no louder than the wind around them.
 *
 * The recordings had their own gusts evened out: here one gust strength moves everything the wind touches at once. It
 * drifts, and now and then swells, gently (stronger gusts were too much).
 *
 * It's strong at the water's edge and on the cliffs only. Back from the shore it's a breeze that comes and goes, with
 * lulls in which the animals and the far waves are heard: with the same steady wind everywhere, it drowned them out.
 */

const WIND = {
  // Levels (dB) at a wind of 1 (soundscape.ts), and how steeply each grows with it: dB for ten times the wind. In gusts
  // and behind the walls, and (`Place`) from one site, hour or height to another: the noise of wind at the ears falls
  // steeply with it, and the bushes are still heard in a breeze
  airDb: -8.5,
  airSlope: 28,
  airPlaceSlope: 50,
  bushDb: -16.5,
  bushSlope: 44,
  bushPlaceSlope: 26,
  cactusDb: -14,
  cactusSlope: 40,
  // How much deeper its lulls and swells are where the wind is weak: over rough ground it comes unevenly
  gustier: [0.9, 1.7] as const,
  // The air's low-pass (Hz) at a wind of 1: a gust is brighter, and so is a windier place, but hardly. (Any duller, and
  // calm wind sounded like a distant plane.)
  airCutoffHz: 7500,
  gustPower: 1.4,
  placePower: 0.2,
  // Behind a wall it's duller, by much more
  shelterPower: 0.5,
  // The ear toward the wind hears it louder by this much each way (dB)
  earDb: 2.5,
  // How much of the wind the best shelter takes, and in the bushes, which stand in it still
  shelter: 0.62,
  bushShelter: 0.2,
  // A bush is heard from this near (metres), half as loud twice as far; two at a time, changed no oftener than this
  bushMetres: 3,
  bushEverySeconds: 4,
  // Gust strength (0 to 1): drifts around `mean`, pulled back toward it over `returnSeconds`, with gusts on top
  mean: 0.35,
  returnSeconds: 7,
  drift: 0.12,
  gustEverySeconds: [8, 20] as const,
  gustRiseSeconds: [2, 4] as const,
  gustFallSeconds: [5, 10] as const,
  gustSize: [0.1, 0.3] as const,
  // How often the gusts get a new target (seconds); they glide there
  step: 0.25,
  // Seconds in which the wind follows the visitor, and comes in at the start
  glide: 0.5,
  fadeSeconds: 3,
};

export type Wind = {
  /** Plans the gusts up to `until` (the context's time, seconds); call ahead of time, as often as convenient */
  schedule: (until: number) => void;
  update: (ear: Ear, mood: Mood) => void;
  /** The site as read off the splats: its walls shelter and its bushes rustle once it's known */
  setSite: (analysis: SiteAnalysis | null) => void;
  dispose: () => void;
};

/** The wind relative to its mean at a gust strength of `gust` (0 to 1): from two thirds of it to a third more */
export const gustWind = (gust: number) => 0.65 + 0.7 * gust;

/** The strength of the gusts, 0 to 1, one step after another */
export function createGusts(start: number, random: () => number = Math.random) {
  let strength = WIND.mean;
  let nextGust = start + between(WIND.gustEverySeconds, random);
  let bump = { start: -1, rise: 1, fall: 1, size: 0 };
  return (t: number) => {
    // Drift: back toward the mean, and a random nudge
    strength += ((WIND.mean - strength) * WIND.step) / WIND.returnSeconds + WIND.drift * Math.sqrt(WIND.step) * (random() * 2 - 1);
    strength = Math.min(1, Math.max(0, strength));
    if (t >= nextGust) {
      bump = { start: t, rise: between(WIND.gustRiseSeconds, random), fall: between(WIND.gustFallSeconds, random), size: between(WIND.gustSize, random) };
      nextGust = t + between(WIND.gustEverySeconds, random);
    }
    const since = t - bump.start;
    const swell = bump.start < 0 ? 0 : since < bump.rise ? smoothstep(0, bump.rise, since) : Math.exp(-(since - bump.rise) / bump.fall);
    return Math.min(1, strength + bump.size * swell);
  };
}

export function createWind(context: BaseAudioContext, output: AudioNode, library: SoundLibrary, soundscape: Soundscape,
  frame: SiteFrame, random: () => number = Math.random): Wind {
  let disposed = false;
  const players: AudioBufferSourceNode[] = [];
  const nodes: AudioNode[] = [];
  const gain = (value: number) => {
    const node = context.createGain();
    node.gain.value = value;
    nodes.push(node);
    return node;
  };

  // Everything the wind moves comes in slowly. Then two factors, multiplied: the gusts, planned ahead, and the wind
  // where the visitor is, which follows them
  const fadeIn = (node: GainNode) => node.gain.setTargetAtTime(1, context.currentTime, WIND.fadeSeconds / 3);

  // The air at the ears: the same recording twice, out of step, one to each side
  const airGusts = gain(1);
  const airHere = gain(0);
  const airIn = gain(0);
  const air = context.createBiquadFilter();
  air.type = 'lowpass';
  air.Q.value = -4;
  nodes.push(air);
  const sides = context.createChannelMerger(2);
  nodes.push(sides);
  const ears = [gain(1), gain(1)];
  ears.forEach((ear, side) => ear.connect(sides, 0, side));
  sides.connect(air).connect(airGusts).connect(airHere).connect(airIn).connect(output);

  // The bushes: two places, moved to the nearest ones
  const bushGusts = gain(1);
  const bushHere = gain(0);
  const bushIn = gain(0);
  const placed = createPlacedOutput(context, output);
  nodes.push(placed);
  bushGusts.connect(bushHere).connect(bushIn).connect(placed);
  const bushes = [0, 1].map(() => {
    const panner = createPlace(context, { x: 0, y: 0, z: 0 }, 'inverse', WIND.bushMetres / frame.metersPerUnit, 1);
    const level = gain(0);
    level.connect(panner).connect(bushGusts);
    nodes.push(panner);
    return { panner, level, at: null as THREE.Vector3 | null, changed: -Infinity };
  });

  // The cactus' spines
  const cactusGusts = soundscape.cactus ? gain(1) : null;
  const cactusHere = gain(0);
  const cactusIn = gain(0);
  if (cactusGusts) {
    const panner = createPlace(context, frame.toViewer(new THREE.Vector3(0, 2.5, 0)), 'inverse', 5 / frame.metersPerUnit, 1);
    cactusGusts.connect(cactusHere).connect(cactusIn).connect(panner).connect(placed);
    nodes.push(panner);
  }

  const start = (name: string, into: AudioNode[], fade: GainNode) => library.load(name).then(buffer => {
    if (!buffer || disposed) return;
    const from = random();
    into.forEach((node, i) => {
      const player = playLoop(context, buffer, name, (from + i / into.length) % 1, 1 + 0.015 * i);
      player.connect(node);
      players.push(player);
    });
    fadeIn(fade);
  });
  start(soundscape.air, ears, airIn);
  if (cactusGusts) start('wind_cactus', [cactusGusts], cactusIn);

  let analysis: SiteAnalysis | null = null;
  let clumps: THREE.Vector3[] = [];
  let bushesStarted = false;

  const gusts = createGusts(context.currentTime, random);
  const uneven = Math.min(WIND.gustier[1], Math.max(WIND.gustier[0], 1 / soundscape.wind[0]));
  let planned = context.currentTime;

  // Each voice takes the nearest bush the other hasn't, once it's clearly nearer than its own
  const followBushes = (ear: Ear) => {
    const now = context.currentTime;
    for (const voice of bushes) {
      const taken = bushes.map(({ at }) => at);
      let nearest: THREE.Vector3 | null = null;
      for (const clump of clumps) {
        if (taken.includes(clump) && clump !== voice.at) continue;
        if (!nearest || clump.distanceToSquared(ear.position) < nearest.distanceToSquared(ear.position)) nearest = clump;
      }
      if (!nearest || nearest === voice.at) continue;
      if (voice.at && (now - voice.changed < WIND.bushEverySeconds
        || nearest.distanceTo(ear.position) > 0.7 * voice.at.distanceTo(ear.position))) continue;
      // Out, over to the other bush, and in again
      const { x, y, z } = frame.toViewer(nearest);
      const moveAt = voice.at ? now + 0.5 : now;
      voice.level.gain.setTargetAtTime(0, now, 0.12);
      voice.panner.positionX.setValueAtTime(x, moveAt);
      voice.panner.positionY.setValueAtTime(y, moveAt);
      voice.panner.positionZ.setValueAtTime(z, moveAt);
      voice.level.gain.setTargetAtTime(1, moveAt, 0.4);
      voice.at = nearest;
      voice.changed = now;
    }
  };

  return {
    schedule(until) {
      for (; planned < until; planned += WIND.step) {
        const wind = gustWind(gusts(planned));
        const change = Math.log10(wind) * uneven;
        const glide = WIND.step * 1.5;
        airGusts.gain.setTargetAtTime(dbToGain(change * WIND.airSlope), planned, glide);
        air.frequency.setTargetAtTime(WIND.airCutoffHz * wind ** WIND.gustPower, planned, glide);
        bushGusts.gain.setTargetAtTime(dbToGain(change * WIND.bushSlope), planned, glide);
        cactusGusts?.gain.setTargetAtTime(dbToGain(change * WIND.cactusSlope), planned, glide);
      }
    },
    update(ear, mood) {
      const now = context.currentTime;
      const upwind = frame.toward(windFrom(mood), 1);
      const shelter = analysis ? shelterAt(analysis, ear.position, upwind) : 0;
      const wind = windStrength(soundscape.wind, mood, ear.height);
      const open = Math.log10(wind);
      const sheltered = Math.log10(1 - WIND.shelter * shelter);
      const toGain = (param: AudioParam, db: number) => glideTo(param, dbToGain(db), now, WIND.glide);
      toGain(airHere.gain, WIND.airDb + (soundscape.airDb ?? 0) + open * WIND.airPlaceSlope + sheltered * WIND.airSlope);
      toGain(bushHere.gain, WIND.bushDb + (soundscape.plantsDb ?? 0) + open * WIND.bushPlaceSlope + Math.log10(1 - WIND.bushShelter * shelter) * WIND.bushSlope);
      toGain(cactusHere.gain, WIND.cactusDb + open * WIND.bushPlaceSlope);
      // (the low-pass follows the gusts by its frequency, and the visitor by its detune, in cents: the two multiply)
      glideTo(air.detune, (open * WIND.placePower + sheltered * WIND.shelterPower) * Math.log2(10) * 1200, now, WIND.glide);
      const side = ear.right.dot(upwind) * WIND.earDb;
      toGain(ears[0].gain, -side);
      toGain(ears[1].gain, side);
      followBushes(ear);
    },
    setSite(value) {
      analysis = value;
      clumps = value && soundscape.plants ? bushClumps(value) : [];
      if (soundscape.plants && clumps.length && !bushesStarted) {
        bushesStarted = true;
        start(soundscape.plants, bushes.map(({ level }) => level), bushIn);
      }
    },
    dispose() {
      disposed = true;
      for (const player of players) player.stop();
      for (const node of nodes) node.disconnect();
    },
  };
}

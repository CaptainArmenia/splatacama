import * as THREE from 'three';
import { between, dbToGain, type Mood, type SiteFrame, type Soundscape } from './soundscape';
import { createPlace, playLoop, SOUNDS, type SoundLibrary } from './soundFiles';

/**
 * The animals heard at a site: only species with sightings nearby, in recordings checked to be theirs (the pipeline's
 * tools/sound_species.py), each behaving as it does. A bird picks a perch, a stretch of shore or a way across the sky,
 * calls from there a few times at its own pace, and falls silent for a while before calling from somewhere else. By
 * night the day's birds stop, and owls, nightjars and crickets take over.
 */

type Habits = {
  /** The set its calls are in (a name in sounds.json) */
  set: string;
  /** Where it calls from: the top of a bush, the ground, the water's edge, or the air */
  from: 'bush' | 'ground' | 'shore' | 'sky';
  /** Calls in a row, the seconds between them, and the seconds of silence after */
  calls: readonly [number, number];
  pause: readonly [number, number];
  rest: readonly [number, number];
  /** How far from the site's centre (metres; at the shore, the shore's own distance) */
  metres: readonly [number, number];
  /** How loud (dB) from 10 m away */
  level: number;
};

export const SPECIES: Record<string, Habits> = {
  'gaviota dominicana': { set: 'birds_shore', from: 'sky', calls: [1, 3], pause: [2, 6], rest: [25, 60], metres: [30, 90], level: -1 },
  garuma: { set: 'birds_shore', from: 'sky', calls: [1, 3], pause: [1.5, 5], rest: [35, 90], metres: [25, 80], level: -9 },
  'churrete costero': { set: 'birds_shore', from: 'shore', calls: [1, 2], pause: [3, 8], rest: [35, 90], metres: [15, 60], level: 4 },
  'pilpilén negro': { set: 'birds_shore', from: 'shore', calls: [1, 3], pause: [2, 5], rest: [40, 95], metres: [20, 70], level: 3 },
  zarapito: { set: 'birds_shore', from: 'shore', calls: [1, 2], pause: [3, 7], rest: [50, 120], metres: [20, 80], level: 0 },
  chincol: { set: 'birds_scrub', from: 'bush', calls: [3, 6], pause: [7, 12], rest: [35, 80], metres: [8, 35], level: -13 },
  diuca: { set: 'birds_scrub', from: 'bush', calls: [2, 5], pause: [4, 8], rest: [40, 95], metres: [10, 40], level: -8 },
  tapaculo: { set: 'birds_scrub', from: 'ground', calls: [2, 4], pause: [5, 10], rest: [45, 110], metres: [15, 45], level: -13 },
  tenca: { set: 'birds_scrub', from: 'bush', calls: [2, 4], pause: [2, 6], rest: [35, 85], metres: [10, 40], level: -9 },
  minero: { set: 'birds_scrub', from: 'ground', calls: [1, 2], pause: [4, 9], rest: [25, 65], metres: [12, 45], level: -10 },
  aguilucho: { set: 'birds_scrub', from: 'sky', calls: [1, 1], pause: [6, 12], rest: [90, 200], metres: [40, 110], level: -14 },
  'gallina ciega': { set: 'night', from: 'ground', calls: [5, 11], pause: [1.1, 1.9], rest: [50, 130], metres: [20, 60], level: -19 },
  pequén: { set: 'night', from: 'ground', calls: [1, 2], pause: [8, 18], rest: [50, 130], metres: [20, 60], level: -16 },
};

const LIFE = {
  // The first call, the species that stands for the site, comes soon, and each of the others this long after the one
  // before: all are heard within a minute, and it's never long without any
  firstSeconds: [4, 9] as const,
  othersSeconds: [8, 14] as const,
  // Air dulls what is far: a low-pass of this at 10 m, falling with distance
  airCutoffHz: 14000,
  // In the camanchaca the birds call less, and are muffled
  fogRest: 1.8,
  fogCutoffHz: 3500,
  // Before dawn (hours, counting on past midnight) the chincol already sings
  dawnHour: 28,
  // How far a bird in the air gets in a second, metres
  flight: 7,
  cricketDb: -24.5,
  // How a call fades with distance: less from the air, with nothing in the way
  rolloff: 0.9,
  skyRolloff: 0.6,
  fadeSeconds: 2.5,
};

/** Which species are heard now */
export function awake(soundscape: Soundscape, mood: Mood): string[] {
  if (!mood.night) return soundscape.birds;
  const early = mood.hour >= LIFE.dawnHour && soundscape.birds.includes('chincol') ? ['chincol'] : [];
  return [...soundscape.nightBirds, ...early];
}

/** One of the gulls drawn in the sky: where it is `seconds` from now (metric frame), for its call to come from it */
export type GullPath = (seconds: number) => THREE.Vector3;

export type Life = {
  /** Plans the calls up to `until` (the context's time, seconds) */
  schedule: (until: number) => void;
  setMood: (mood: Mood) => void;
  setBushes: (clumps: THREE.Vector3[]) => void;
  dispose: () => void;
};

export function createLife(context: BaseAudioContext, output: AudioNode, library: SoundLibrary, soundscape: Soundscape,
  frame: SiteFrame, options: {
    /** Told of each call: whose, and when it starts and ends (the context's time) */
    onCall?: (species: string, start: number, end: number) => void;
    /** A gull in the sky, or null if none is drawn */
    pickGull?: () => GullPath | null;
    random?: () => number;
  } = {}): Life {
  const { onCall, pickGull, random = Math.random } = options;
  let disposed = false;
  let mood: Mood = { night: false, hour: 22, fog: false };
  let clumps: THREE.Vector3[] = [];
  const buffers = new Map<string, AudioBuffer>();

  // By day and by night, each with its own volume to change over
  const muffle = context.createBiquadFilter();
  muffle.type = 'lowpass';
  muffle.frequency.value = 20000;
  muffle.connect(output);
  const day = context.createGain();
  const night = context.createGain();
  night.gain.value = 0;
  day.connect(muffle);
  night.connect(muffle);

  type Singer = { species: string; habits: Habits; next: number; left: number; clip: number; at: THREE.Vector3; path: GullPath | null };
  let singers: Singer[] = [];
  let busyUntil = 0;

  const shore = [...soundscape.sea].filter(({ metres }) => metres < 600).sort((a, b) => a.metres - b.metres)[0];
  const choosePlace = (habits: Habits): THREE.Vector3 => {
    const metres = between(habits.metres, random);
    if (habits.from === 'shore' && shore) {
      const away = Math.max(metres, Math.min(shore.metres, 90) * between([0.8, 1.2], random));
      return frame.toward(shore.bearing + between([-35, 35], random), away, 1 - soundscape.aboveSea);
    }
    if (habits.from === 'bush' && clumps.length) {
      // (one of the nearer bushes that isn't at the visitor's feet)
      const good = clumps.filter(({ x, z }) => Math.hypot(x, z) > 6);
      if (good.length) return good[Math.floor(random() * good.length)].clone();
    }
    const up = habits.from === 'sky' ? between([14, 32], random) : habits.from === 'bush' ? 1 : 0.2;
    return frame.toward(random() * 360, metres, up);
  };

  const wake = () => {
    const now = context.currentTime;
    const names = awake(soundscape, mood).filter(name => buffers.has(SPECIES[name].set));
    // (the site's own voice first, the rest in any order)
    const order = names.slice(0, 1).concat(names.slice(1).sort(() => random() - 0.5));
    singers = order.map((species, i) => ({
      species, habits: SPECIES[species], left: 0, clip: Math.floor(random() * 100), at: new THREE.Vector3(), path: null,
      next: now + between(LIFE.firstSeconds, random) + i * between(LIFE.othersSeconds, random),
    }));
  };

  const call = (singer: Singer, start: number) => {
    const { habits, species } = singer;
    const buffer = buffers.get(habits.set);
    const clips = SOUNDS[habits.set].clips?.[species];
    if (!buffer || !clips) return 0;
    const [from, length] = clips[singer.clip % clips.length];
    singer.clip += 1 + Math.floor(random() * Math.max(1, clips.length - 1));
    const rate = 1 + 0.03 * (random() * 2 - 1);
    const seconds = length / rate;

    const player = context.createBufferSource();
    player.buffer = buffer;
    player.playbackRate.value = rate;
    const metres = Math.max(1, singer.at.length());
    const air = context.createBiquadFilter();
    air.type = 'lowpass';
    air.frequency.value = Math.max(2500, LIFE.airCutoffHz * Math.min(1, (10 / metres) ** 0.35));
    const level = context.createGain();
    level.gain.value = dbToGain(habits.level + between([-3, 1], random));
    const panner = createPlace(context, frame.toViewer(singer.path ? singer.path(start - context.currentTime) : singer.at),
      'inverse', 10 / frame.metersPerUnit, habits.from === 'sky' ? LIFE.skyRolloff : LIFE.rolloff);
    if (habits.from === 'sky') {
      // It flies on while it calls
      const ahead = singer.path ? singer.path(start + seconds - context.currentTime)
        : singer.at.clone().add(frame.toward(random() * 360, LIFE.flight * seconds));
      const to = frame.toViewer(ahead);
      const origin = [panner.positionX.value, panner.positionY.value, panner.positionZ.value];
      [panner.positionX, panner.positionY, panner.positionZ].forEach((param, i) => {
        param.setValueAtTime(origin[i], start);
        param.linearRampToValueAtTime([to.x, to.y, to.z][i], start + seconds);
      });
      singer.at.copy(ahead);
    }
    player.connect(air).connect(level).connect(panner).connect(SPECIES[species].set === 'night' || mood.night ? night : day);
    player.start(start, from, length);
    player.onended = () => panner.disconnect();
    onCall?.(species, start, start + seconds);
    return seconds;
  };

  // Crickets: a couple of them, near bushes, each at its own pitch
  const crickets = context.createGain();
  crickets.gain.value = 0;
  crickets.connect(night);
  const cricketPlayers: AudioBufferSourceNode[] = [];
  let cricketsAsked = false;
  const startCrickets = () => {
    if (cricketsAsked || !soundscape.crickets) return;
    cricketsAsked = true;
    library.load('crickets').then(buffer => {
      if (!buffer || disposed) return;
      const count = soundscape.crickets > 0.7 ? 3 : 2;
      for (let i = 0; i < count; i++) {
        const spot = clumps.length > count ? clumps[Math.floor(random() * clumps.length)] : frame.toward(random() * 360, between([8, 25], random));
        const panner = createPlace(context, frame.toViewer(spot), 'inverse', 8 / frame.metersPerUnit, 0.8);
        const player = playLoop(context, buffer, 'crickets', random(), 0.95 + 0.05 * i + 0.02 * random());
        player.connect(panner).connect(crickets);
        cricketPlayers.push(player);
      }
      crickets.gain.setTargetAtTime(dbToGain(LIFE.cricketDb + 20 * Math.log10(soundscape.crickets)), context.currentTime, 1.5);
    });
  };

  const loadSets = (names: string[]) => {
    for (const set of new Set(names.map(name => SPECIES[name].set))) {
      if (buffers.has(set)) continue;
      library.load(set).then(buffer => {
        if (!buffer || disposed || buffers.has(set)) return;
        buffers.set(set, buffer);
        wake();
      });
    }
  };
  loadSets(soundscape.birds);

  return {
    schedule(until) {
      for (const singer of singers) {
        while (singer.next < until) {
          const { habits } = singer;
          const start = Math.max(singer.next, context.currentTime + 0.05);
          if (singer.left === 0) {
            // A new turn: not while another is in the middle of a call
            if (start < busyUntil) {
              singer.next = busyUntil + between([0.5, 4], random);
              continue;
            }
            singer.left = Math.round(between(habits.calls, random));
            singer.path = habits.from === 'sky' && singer.species !== 'aguilucho' ? pickGull?.() ?? null : null;
            singer.at.copy(singer.path ? singer.path(start - context.currentTime) : choosePlace(habits));
          }
          const seconds = call(singer, start);
          busyUntil = Math.max(busyUntil, start + seconds + 0.6);
          singer.left--;
          singer.next = start + seconds + (singer.left > 0 ? between(habits.pause, random)
            : between(habits.rest, random) * (mood.fog ? LIFE.fogRest : 1));
        }
      }
    },
    setMood(value) {
      const before = awake(soundscape, mood).join();
      mood = { ...value };
      const now = context.currentTime;
      const glide = LIFE.fadeSeconds / 3;
      day.gain.setTargetAtTime(mood.night ? 0 : 1, now, glide);
      night.gain.setTargetAtTime(mood.night ? 1 : 0, now, glide);
      muffle.frequency.setTargetAtTime(mood.fog ? LIFE.fogCutoffHz : 20000, now, glide);
      if (mood.night) startCrickets();
      loadSets(awake(soundscape, mood));
      if (awake(soundscape, mood).join() !== before) wake();
    },
    setBushes(value) {
      clumps = value;
    },
    dispose() {
      disposed = true;
      singers = [];
      for (const player of cricketPlayers) player.stop();
      for (const node of [day, night, crickets, muffle]) node.disconnect();
    },
  };
}

import * as THREE from 'three';
import { between, dbToGain, type Mood, type SiteFrame, type Soundscape } from './soundscape';
import { createPlace, createPlacedOutput, playLoop, SOUNDS, type SoundLibrary } from './soundFiles';

/**
 * The animals heard at a site: only species with sightings nearby, in recordings checked to be theirs (the pipeline's
 * tools/sound_species.py), each behaving as it does. A bird picks a perch, a stretch of shore or a way across the sky,
 * calls from there a few times at its own pace, and falls silent for a while before calling from somewhere else. Every
 * site has a voice of its own, the first of its animals, which is heard most. By night the day's birds stop, and owls,
 * nightjars and crickets take over.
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
  /** An insect: this many at a time, going on under the birds' calls, and only by day */
  insects?: number;
};

export const SPECIES: Record<string, Habits> = {
  // Of the shore and the sky over it
  'gaviota dominicana': { set: 'call_gaviota', from: 'sky', calls: [1, 3], pause: [2, 6], rest: [25, 60], metres: [30, 90], level: -1 },
  garuma: { set: 'call_garuma', from: 'sky', calls: [1, 3], pause: [1.5, 5], rest: [35, 90], metres: [25, 80], level: -9 },
  'gaviotín monja': { set: 'call_gaviotin', from: 'sky', calls: [1, 3], pause: [2, 6], rest: [30, 70], metres: [25, 70], level: -3 },
  'churrete costero': { set: 'call_churrete', from: 'shore', calls: [1, 2], pause: [3, 8], rest: [35, 90], metres: [15, 60], level: 4 },
  'pilpilén negro': { set: 'call_pilpilen_negro', from: 'shore', calls: [1, 3], pause: [2, 5], rest: [40, 95], metres: [20, 70], level: 3 },
  pilpilén: { set: 'call_pilpilen', from: 'shore', calls: [1, 3], pause: [2, 6], rest: [35, 85], metres: [20, 70], level: 3 },
  zarapito: { set: 'call_zarapito', from: 'shore', calls: [1, 2], pause: [3, 7], rest: [50, 120], metres: [20, 80], level: 2 },
  vuelvepiedras: { set: 'call_vuelvepiedras', from: 'shore', calls: [1, 3], pause: [2, 6], rest: [30, 80], metres: [12, 45], level: 1 },
  lile: { set: 'call_lile', from: 'shore', calls: [1, 2], pause: [4, 9], rest: [50, 120], metres: [25, 70], level: 1 },
  // Of the scrub and the open ground
  chincol: { set: 'call_chincol', from: 'bush', calls: [3, 6], pause: [7, 12], rest: [35, 80], metres: [8, 35], level: -13 },
  diuca: { set: 'call_diuca', from: 'bush', calls: [2, 5], pause: [4, 8], rest: [40, 95], metres: [10, 40], level: -8 },
  tapaculo: { set: 'call_tapaculo', from: 'ground', calls: [2, 4], pause: [5, 10], rest: [45, 110], metres: [15, 45], level: -13 },
  tenca: { set: 'call_tenca', from: 'bush', calls: [2, 4], pause: [2, 6], rest: [35, 85], metres: [10, 40], level: -9 },
  tijeral: { set: 'call_tijeral', from: 'bush', calls: [1, 3], pause: [4, 9], rest: [40, 95], metres: [8, 35], level: -14 },
  chercán: { set: 'call_chercan', from: 'ground', calls: [2, 5], pause: [4, 8], rest: [35, 85], metres: [8, 35], level: -11 },
  minero: { set: 'call_minero', from: 'ground', calls: [1, 2], pause: [4, 9], rest: [25, 65], metres: [12, 45], level: -10 },
  bandurrilla: { set: 'call_bandurrilla', from: 'ground', calls: [1, 3], pause: [5, 11], rest: [45, 100], metres: [15, 45], level: -12 },
  perdicita: { set: 'call_perdicita', from: 'ground', calls: [1, 2], pause: [5, 12], rest: [45, 110], metres: [15, 45], level: -9 },
  gorrión: { set: 'call_gorrion', from: 'bush', calls: [2, 5], pause: [1.5, 5], rest: [12, 40], metres: [8, 30], level: -13 },
  queltehue: { set: 'call_queltehue', from: 'ground', calls: [1, 2], pause: [4, 10], rest: [60, 140], metres: [35, 90], level: -8 },
  bandurria: { set: 'call_bandurria', from: 'sky', calls: [1, 3], pause: [3, 7], rest: [40, 90], metres: [35, 100], level: -3 },
  aguilucho: { set: 'call_aguilucho', from: 'sky', calls: [1, 2], pause: [6, 12], rest: [45, 100], metres: [40, 110], level: -12 },
  cernícalo: { set: 'call_cernicalo', from: 'sky', calls: [1, 2], pause: [5, 11], rest: [50, 120], metres: [25, 70], level: -11 },
  'halcón peregrino': { set: 'call_halcon', from: 'sky', calls: [1, 2], pause: [5, 11], rest: [50, 120], metres: [40, 100], level: -5 },
  // Insects
  cigarras: { set: 'call_cigarra', from: 'bush', calls: [2, 4], pause: [0, 0.3], rest: [8, 25], metres: [6, 22], level: -17, insects: 2 },
  abejas: { set: 'call_abejas', from: 'bush', calls: [1, 3], pause: [0.5, 4], rest: [2, 7], metres: [3, 12], level: -20, insects: 3 },
  // Of the night
  'gallina ciega': { set: 'night', from: 'ground', calls: [5, 11], pause: [1.1, 1.9], rest: [50, 130], metres: [20, 60], level: -19 },
  pequén: { set: 'night', from: 'ground', calls: [1, 2], pause: [8, 18], rest: [50, 130], metres: [20, 60], level: -16 },
  huairavo: { set: 'call_huairavo', from: 'sky', calls: [1, 3], pause: [4, 10], rest: [50, 120], metres: [30, 90], level: 1 },
};

// The birds that call from one of the gulls drawn in the sky
const GULLS = ['gaviota dominicana', 'garuma', 'gaviotín monja'];

const LIFE = {
  // Over all the animals' own levels (dB)
  db: -6.5,
  // The first call, the species that stands for the site, comes soon, and each of the others this long after the one
  // before: all are heard within a minute, and it's never long without any
  firstSeconds: [4, 9] as const,
  othersSeconds: [8, 14] as const,
  // The voice of the place is silent for this much of its usual time, and the others for this much
  leadRest: 0.5,
  othersRest: 1.4,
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
  const here = context.createGain();
  here.gain.value = dbToGain(LIFE.db + (soundscape.lifeDb ?? 0));
  const placed = createPlacedOutput(context, output);
  muffle.connect(here).connect(placed);
  const day = context.createGain();
  const night = context.createGain();
  night.gain.value = 0;
  day.connect(muffle);
  night.connect(muffle);

  type Singer = { species: string; habits: Habits; rests: number; next: number; left: number; clip: number; at: THREE.Vector3; path: GullPath | null };
  let singers: Singer[] = [];
  let busy = { until: 0, species: '' };

  const shore = [...soundscape.sea].filter(({ metres }) => metres < 600).sort((a, b) => a.metres - b.metres)[0];
  const choosePlace = (habits: Habits): THREE.Vector3 => {
    const metres = between(habits.metres, random);
    if (habits.from === 'shore' && shore) {
      const away = Math.max(metres, Math.min(shore.metres, 90) * between([0.8, 1.2], random));
      return frame.toward(shore.bearing + between([-35, 35], random), away, 1 - soundscape.aboveSea);
    }
    if (habits.from === 'bush' && clumps.length) {
      // (one of the nearer bushes that isn't at the visitor's feet; an insect's, as near as insects are heard)
      const [near, far] = habits.insects ? habits.metres : [6, Infinity];
      const good = clumps.filter(({ x, z }) => Math.hypot(x, z) > near && Math.hypot(x, z) < far);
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
    singers = order.flatMap((species, i) => {
      const habits = SPECIES[species];
      const count = habits.insects ?? (i === 0 && !mood.night ? soundscape.flock ?? 1 : 1);
      const rests = habits.insects ? 1 : (i === 0 ? LIFE.leadRest : LIFE.othersRest) / (soundscape.bustle ?? 1);
      return Array.from({ length: count }, (_, k) => ({
        species, habits, rests, left: 0, clip: Math.floor(random() * 100), at: new THREE.Vector3(), path: null,
        next: now + between(LIFE.firstSeconds, random) + i * between(LIFE.othersSeconds, random) + k * between([1, 9], random),
      }));
    });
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

  // (all of them before the first call, or each that arrives would start the order over)
  const loadSets = (names: string[]) => {
    const sets = [...new Set(names.map(name => SPECIES[name].set))].filter(set => !buffers.has(set));
    if (!sets.length) return;
    Promise.all(sets.map(set => library.load(set))).then(loaded => {
      if (disposed) return;
      loaded.forEach((buffer, i) => {
        if (buffer) buffers.set(sets[i], buffer);
      });
      wake();
    });
  };
  loadSets(soundscape.birds);

  return {
    schedule(until) {
      for (const singer of singers) {
        while (singer.next < until) {
          const { habits } = singer;
          const start = Math.max(singer.next, context.currentTime + 0.05);
          if (singer.left === 0) {
            // A new turn: not while another species is in the middle of a call (the insects go on under them)
            if (start < busy.until && busy.species !== singer.species && !habits.insects) {
              singer.next = busy.until + between([0.5, 4], random);
              continue;
            }
            singer.left = Math.round(between(habits.calls, random));
            singer.path = GULLS.includes(singer.species) ? pickGull?.() ?? null : null;
            singer.at.copy(singer.path ? singer.path(start - context.currentTime) : choosePlace(habits));
          }
          const seconds = call(singer, start);
          if (!habits.insects) busy = { until: Math.max(busy.until, start + seconds + 0.6), species: singer.species };
          singer.left--;
          singer.next = start + seconds + (singer.left > 0 ? between(habits.pause, random)
            : between(habits.rest, random) * singer.rests * (mood.fog ? LIFE.fogRest : 1));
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
      for (const node of [day, night, crickets, muffle, here, placed]) node.disconnect();
    },
  };
}

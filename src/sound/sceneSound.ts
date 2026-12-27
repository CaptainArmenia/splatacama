import * as THREE from 'three';
import type { SiteAnalysis } from '@/effects/siteAnalysis';
import type { TurbineVoice } from '@/utils/windTurbines';
import { createLife, type GullPath, type Life } from './life';
import { createSea, type Sea } from './sea';
import { createSoundLibrary, type SoundLibrary } from './soundFiles';
import { bushClumps, dbToGain, SiteFrame, type Ear, type Mood, type Soundscape } from './soundscape';
import { createSpots, type Spots } from './spots';
import { createTurbineSound, pinkNoise, type TurbineSound } from './turbineSound';
import { createWind, type Wind } from './wind';

const SOUND = {
  volume: 0.7,
  // Fade when a sound starts or is turned on or off
  fadeSeconds: 1.5,
  // The noise the turbines share
  noiseSeconds: 12,
  // Gusts and calls are planned this far ahead, every `planEverySeconds`, so slow timers can't leave a gap
  planAheadSeconds: 3,
  planEverySeconds: 1,
  // What depends on where the visitor is (the sea's level, the shelter of the walls) is worked out this often, seconds
  followEverySeconds: 0.2,
};

/** The scene's sounds that can be turned on and off, each by itself */
export const SOUND_NAMES = ['sea', 'wind', 'life', 'spots', 'turbines', 'goats'] as const;
export type SoundName = (typeof SOUND_NAMES)[number];
/** Which of them play */
export type SoundChoice = Record<SoundName, boolean>;

/** Everything but the goats, which are only a memory (see spots.ts) */
export const DEFAULT_CHOICE: SoundChoice = { sea: true, wind: true, life: true, spots: true, turbines: true, goats: false };

/** The sounds this scene has */
export function soundsOf(soundscape: Soundscape | undefined, hasTurbines: boolean): SoundName[] {
  return SOUND_NAMES.filter(name => {
    if (name === 'turbines') return hasTurbines;
    if (!soundscape) return false;
    if (name === 'goats') return !!soundscape.goats;
    if (name === 'sea') return soundscape.sea.length > 0;
    // (the cactus' spines are part of the wind)
    return name !== 'spots' || !!(soundscape.horses || soundscape.well);
  });
}

/** An animal's call: whose, and when it's heard, on the page's clock (performance.now()) */
export type Call = { species: string; start: number; end: number };

export type SceneSound = {
  /** Call from the handler of every touch, click and key press: browsers only let sound start, or go on after a phone
   * call, from there. The first call starts it, unless all is off; while it plays, it does nothing. */
  unlock: () => void;
  setSounds: (choice: SoundChoice) => void;
  /** The site: what is heard there, which way its scene is turned and how large it's drawn. Null for none. */
  setPlace: (place: { soundscape: Soundscape; heading: number; metersPerUnit: number } | null) => void;
  /** The site as read off the splats, once they're there: the walls that shelter from the wind, the bushes that rustle */
  setSite: (analysis: SiteAnalysis | null) => void;
  /** The scene's wind turbines (positions in the frame setListener's `frame` holds), or null for none */
  setTurbines: (voices: TurbineVoice[] | null, unitsPerMetre: number) => void;
  setNight: (night: boolean, hour: number) => void;
  setFog: (fog: boolean) => void;
  /** Where the drawn gulls are asked for, so that a gull's call comes from one of them; null when there are none */
  setGulls: (pick: (() => GullPath | null) | null) => void;
  /** Call every frame: the listener follows the camera, in `frame`'s coordinates (the scene's world group) */
  setListener: (camera: THREE.Camera, frame: THREE.Object3D) => void;
  /** Tells of each animal's call, a moment before it's heard. Returns what stops it. */
  onCall: (listener: (call: Call) => void) => () => void;
  dispose: () => void;
};

// What plays at one site
type Voices = { sea: Sea; wind: Wind; life: Life; spots: Spots };

/**
 * The scenes' sound, with the Web Audio API: each place sounds like where it is. The sea comes from its real shore
 * (sea.ts), the wind is as strong as the site is open to it and drops behind the walls (wind.ts), the coast's animals
 * call by day and by night (life.ts), and some sites have a sound of their own (spots.ts, turbineSound.ts).
 *
 * Browsers only let a page start sound after the visitor interacts with it, so nothing plays or downloads until
 * `unlock()` is called from a touch, a click or a key press. Sound pauses while the tab is hidden, and with every sound
 * off.
 */
export function createSceneSound(): SceneSound {
  let context: AudioContext | null = null;
  let library: SoundLibrary | null = null;
  let master: GainNode | null = null;
  // Each sound has its own volume under the master, so each can be turned off
  let buses: Record<SoundName, GainNode> | null = null;
  let voices: Voices | null = null;
  let place: { soundscape: Soundscape; frame: SiteFrame } | null = null;
  let analysis: SiteAnalysis | null = null;
  let noise: AudioBuffer | null = null;
  let turbines: TurbineSound | null = null;
  let turbineVoices: { voices: TurbineVoice[]; unitsPerMetre: number } | null = null;
  let choice: SoundChoice = { ...DEFAULT_CHOICE };
  let mood: Mood = { night: false, hour: 22, fog: false };
  let pickGull: (() => GullPath | null) | null = null;
  let unlocked = false;
  let disposed = false;
  let planTimer: ReturnType<typeof setInterval> | undefined;
  let suspendTimer: ReturnType<typeof setTimeout> | undefined;
  const callListeners = new Set<(call: Call) => void>();

  const silent = () => !soundsOf(place?.soundscape, !!turbineVoices?.voices.length).some(name => choice[name]);

  const plan = () => {
    if (!context || !voices || context.state !== 'running') return;
    const until = context.currentTime + SOUND.planAheadSeconds;
    voices.wind.schedule(until);
    if (choice.life) voices.life.schedule(until);
    voices.spots.schedule(until);
  };

  const applySite = () => {
    if (!voices) return;
    voices.wind.setSite(analysis);
    voices.life.setBushes(analysis ? bushClumps(analysis) : []);
  };

  const startVoices = () => {
    if (voices) {
      for (const voice of Object.values(voices)) voice.dispose();
      voices = null;
    }
    if (!context || !library || !buses || !place) return;
    const { soundscape, frame } = place;
    const now = context;
    voices = {
      sea: createSea(context, buses.sea, library, soundscape, frame),
      wind: createWind(context, buses.wind, library, soundscape, frame),
      life: createLife(context, buses.life, library, soundscape, frame, {
        pickGull: () => pickGull?.() ?? null,
        onCall: (species, start, end) => {
          const zero = performance.now() - now.currentTime * 1000;
          for (const listener of callListeners) listener({ species, start: zero + start * 1000, end: zero + end * 1000 });
        },
      }),
      spots: createSpots(context, buses.spots, buses.goats, library, soundscape, frame),
    };
    if (choice.goats) voices.spots.startGoats();
    voices.life.setMood(mood);
    applySite();
    plan();
  };

  const startTurbines = () => {
    turbines?.dispose();
    turbines = null;
    if (!context || !buses || !turbineVoices?.voices.length) return;
    noise ??= pinkNoise(context, SOUND.noiseSeconds);
    turbines = createTurbineSound(context, buses.turbines, noise, turbineVoices.voices, turbineVoices.unitsPerMetre);
  };

  const fade = (param: AudioParam, to: number) => {
    if (!context) return;
    const now = context.currentTime;
    param.cancelScheduledValues(now);
    param.setValueAtTime(param.value, now);
    param.linearRampToValueAtTime(to, now + SOUND.fadeSeconds);
  };

  // (refused outside a touch or a click: the next one asks again)
  const wakeUp = () => {
    if (context && context.state !== 'running' && !silent() && !document.hidden) context.resume().catch(() => {});
  };

  // Fades each sound to match `choice`. With all off, the context is suspended after the fade, so it uses no CPU.
  const applyChoice = () => {
    if (!context || !master || !buses) return;
    clearTimeout(suspendTimer);
    for (const name of SOUND_NAMES) fade(buses[name].gain, choice[name] ? 1 : 0);
    if (choice.goats) voices?.spots.startGoats();
    fade(master.gain, silent() ? 0 : SOUND.volume * dbToGain(place?.soundscape.gain ?? 0));
    if (silent()) suspendTimer = setTimeout(() => context?.suspend(), SOUND.fadeSeconds * 1000 + 100);
    else wakeUp();
  };

  const start = () => {
    const created = new AudioContext();
    context = created;
    // (its listener hasn't been placed yet)
    heardFrom.identity();
    library = createSoundLibrary(created);
    master = created.createGain();
    master.gain.value = 0;
    master.connect(created.destination);
    const bus = () => {
      const gain = created.createGain();
      gain.gain.value = 0;
      gain.connect(master!);
      return gain;
    };
    buses = { sea: bus(), wind: bus(), life: bus(), spots: bus(), turbines: bus(), goats: bus() };
    planTimer = setInterval(plan, SOUND.planEverySeconds * 1000);
    startVoices();
    startTurbines();
    applyChoice();
  };

  // Nothing is downloaded for who has all sounds off
  const startOnce = () => {
    if (!context && unlocked && !silent()) start();
  };

  const onVisibilityChange = () => {
    if (!context) return;
    if (document.hidden) context.suspend();
    else wakeUp();
  };
  document.addEventListener('visibilitychange', onVisibilityChange);

  const heardFrom = new THREE.Matrix4();
  const position = new THREE.Vector3();
  const forward = new THREE.Vector3();
  const up = new THREE.Vector3();
  const toFrame = new THREE.Matrix4();
  let followed = -Infinity;

  // What changes with the visitor's place, over the panners' own work
  const follow = () => {
    if (!context || !voices || !place || context.currentTime - followed < SOUND.followEverySeconds) return;
    followed = context.currentTime;
    const metric = place.frame.toMetric(position);
    const right = new THREE.Vector3().crossVectors(forward, up);
    const ear: Ear = {
      position: metric,
      // (a direction: turned into the metric frame, not scaled)
      right: new THREE.Vector3(right.x, -right.y, -right.z).normalize(),
      height: Math.max(0, metric.y - (analysis ? analysis.groundAt(metric.x, metric.z) : 0)),
    };
    voices.sea.update(ear, mood);
    voices.wind.update(ear, mood);
  };

  return {
    unlock() {
      if (disposed) return;
      unlocked = true;
      startOnce();
      wakeUp();
    },
    setSounds(value) {
      choice = { ...value };
      startOnce();
      applyChoice();
    },
    setPlace(value) {
      place = value ? { soundscape: value.soundscape, frame: new SiteFrame(value.heading, value.metersPerUnit) } : null;
      analysis = null;
      startVoices();
      applyChoice();
    },
    setSite(value) {
      analysis = value;
      applySite();
    },
    setTurbines(list, unitsPerMetre) {
      turbineVoices = list ? { voices: list, unitsPerMetre } : null;
      startTurbines();
    },
    setNight(night, hour) {
      mood = { ...mood, night, hour };
      voices?.life.setMood(mood);
      followed = -Infinity;
    },
    setFog(fog) {
      mood = { ...mood, fog };
      voices?.life.setMood(mood);
      followed = -Infinity;
    },
    setGulls(pick) {
      pickGull = pick;
    },
    setListener(camera, frame) {
      if (!context || silent() || context.state !== 'running') return;
      // The camera's position and its forward and up directions, in the frame's coordinates (in VR the frame is
      // turned and scaled, and the camera is the headset's)
      toFrame.copy(frame.matrixWorld).invert().multiply(camera.matrixWorld);
      if (toFrame.equals(heardFrom)) {
        follow();
        return;
      }
      heardFrom.copy(toFrame);
      position.setFromMatrixPosition(toFrame);
      forward.set(0, 0, -1).transformDirection(toFrame);
      up.set(0, 1, 0).transformDirection(toFrame);
      const listener = context.listener;
      if (listener.positionX) {
        const t = context.currentTime;
        listener.positionX.setValueAtTime(position.x, t);
        listener.positionY.setValueAtTime(position.y, t);
        listener.positionZ.setValueAtTime(position.z, t);
        listener.forwardX.setValueAtTime(forward.x, t);
        listener.forwardY.setValueAtTime(forward.y, t);
        listener.forwardZ.setValueAtTime(forward.z, t);
        listener.upX.setValueAtTime(up.x, t);
        listener.upY.setValueAtTime(up.y, t);
        listener.upZ.setValueAtTime(up.z, t);
      } else {
        // Firefox has only the older calls
        listener.setPosition(position.x, position.y, position.z);
        listener.setOrientation(forward.x, forward.y, forward.z, up.x, up.y, up.z);
      }
      follow();
    },
    onCall(listener) {
      callListeners.add(listener);
      return () => callListeners.delete(listener);
    },
    dispose() {
      disposed = true;
      clearInterval(planTimer);
      clearTimeout(suspendTimer);
      document.removeEventListener('visibilitychange', onVisibilityChange);
      callListeners.clear();
      turbines?.dispose();
      if (voices) for (const voice of Object.values(voices)) voice.dispose();
      voices = null;
      context?.close();
      context = null;
    },
  };
}

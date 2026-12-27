import type * as THREE from 'three';
import soundData from '@/data/sounds.json';
import { assetUrl } from '@/utils/assetUrl';
import { dbToGain, glideTo } from './soundscape';

/** A sound cut by the splat pipeline's tools/sound_files.py: a loop, or a set of calls laid one after another */
export type SoundFile = {
  file: string;
  /** How long one turn of a loop is, in seconds */
  seconds: number;
  /** In a set: each animal's calls, as [start, length] in seconds */
  clips?: Record<string, number[][]>;
};

export const SOUNDS = soundData as Record<string, SoundFile>;

// A loop's file goes on half a second past one turn, and is played from here to here plus `seconds`: whatever silence
// a browser's decoder adds in front, the seam doesn't show
const LOOP_FROM = 0.2;

export type SoundLibrary = { load: (name: string) => Promise<AudioBuffer | null> };

/** Fetches and decodes sounds, each once. One that doesn't load is left out: the rest play without it. */
export function createSoundLibrary(context: BaseAudioContext): SoundLibrary {
  const loading = new Map<string, Promise<AudioBuffer | null>>();
  return {
    load(name) {
      let sound = loading.get(name);
      if (!sound) {
        sound = fetch(new URL(assetUrl(SOUNDS[name].file), window.location.href))
          .then(response => {
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            return response.arrayBuffer();
          })
          .then(bytes => context.decodeAudioData(bytes))
          .catch((e: unknown) => {
            console.error(`Error loading the sound ${name}:`, e);
            return null;
          });
        loading.set(name, sound);
      }
      return sound;
    },
  };
}

/** Starts a loop somewhere in its turn (`from`, 0 to 1) */
export function playLoop(context: BaseAudioContext, buffer: AudioBuffer, name: string, from: number, rate = 1): AudioBufferSourceNode {
  const { seconds } = SOUNDS[name];
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.loop = true;
  source.loopStart = LOOP_FROM;
  source.loopEnd = LOOP_FROM + seconds;
  source.playbackRate.value = rate;
  source.start(0, LOOP_FROM + from * seconds);
  return source;
}

/** A panner that places a sound for headphones, in the frame of the listener */
export function createPlace(context: BaseAudioContext, at: { x: number; y: number; z: number }, model: DistanceModelType,
  refDistance: number, rolloff: number): PannerNode {
  const panner = context.createPanner();
  panner.panningModel = 'HRTF';
  panner.distanceModel = model;
  panner.refDistance = refDistance;
  panner.rolloffFactor = rolloff;
  panner.maxDistance = 1e6;
  panner.positionX.value = at.x;
  panner.positionY.value = at.y;
  panner.positionZ.value = at.z;
  return panner;
}

// What the browsers' 3D positioning takes from a sound's highs, on average over all directions: 3 dB at 1 kHz, 4 to 6 dB
// above, in Chrome's engine as in Safari's (measured with noise, 2026-12-27). Distant waves were so dull that they were
// taken for a plane.
const PLACED_SHELF = { hz: 800, db: 6.5 };

/** Where the sounds placed with `createPlace` go: on to `output`, with the highs they lost given back */
export function createPlacedOutput(context: BaseAudioContext, output: AudioNode): AudioNode {
  const shelf = context.createBiquadFilter();
  shelf.type = 'highshelf';
  shelf.frequency.value = PLACED_SHELF.hz;
  shelf.gain.value = PLACED_SHELF.db;
  shelf.connect(output);
  return shelf;
}

// How a broad sound reaches the two ears (dB): how much louder the one toward it hears it, and softer the other, and how
// much the highs, over `hz`, differ on top of that. What is behind is a little duller for both.
const EARS = { db: 1.5, hz: 1500, highsToward: 1.5, highsAway: 5, highsBehind: 3, glide: 0.15 };

/** How the left ear and the right one hear a broad sound (dB), from the direction it comes from and the one of the right
 * ear, both of length 1 in the metric frame */
export function atEars(toward: THREE.Vector3, right: THREE.Vector3): { db: number; highsDb: number }[] {
  const across = toward.dot(right);
  // (ahead is up × right)
  const behind = Math.max(0, toward.z * right.x - toward.x * right.z);
  return [-across, across].map(facing => ({
    db: facing * EARS.db,
    highsDb: facing * (facing > 0 ? EARS.highsToward : EARS.highsAway) - behind * EARS.highsBehind,
  }));
}

export type Ears = {
  input: AudioNode;
  face: (toward: THREE.Vector3, right: THREE.Vector3) => void;
  disconnect: () => void;
};

/**
 * Places a broad sound, such as the sea, by plain differences between the ears. The browsers' 3D positioning colours it
 * another way from every direction, by up to 8 dB in a third of an octave, and big waves sounded like a car (2026-12-27).
 * No delay between the ears: it would hollow the sound out where one speaker plays both, as a phone's does.
 */
export function createEars(context: BaseAudioContext, output: AudioNode): Ears {
  const input = context.createGain();
  const merger = context.createChannelMerger(2);
  merger.connect(output);
  const ears = [0, 1].map(channel => {
    const highs = context.createBiquadFilter();
    highs.type = 'highshelf';
    highs.frequency.value = EARS.hz;
    const level = context.createGain();
    input.connect(highs).connect(level).connect(merger, 0, channel);
    return { highs, level };
  });
  return {
    input,
    face(toward, right) {
      atEars(toward, right).forEach(({ db, highsDb }, i) => {
        glideTo(ears[i].level.gain, dbToGain(db), context.currentTime, EARS.glide);
        glideTo(ears[i].highs.gain, highsDb, context.currentTime, EARS.glide);
      });
    },
    disconnect() {
      for (const node of [input, merger, ...ears.flatMap(({ highs, level }) => [highs, level])]) node.disconnect();
    },
  };
}

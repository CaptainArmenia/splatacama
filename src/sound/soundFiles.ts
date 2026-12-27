import soundData from '@/data/sounds.json';
import { assetUrl } from '@/utils/assetUrl';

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

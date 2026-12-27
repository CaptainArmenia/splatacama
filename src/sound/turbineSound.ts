import type { TurbineVoice } from '@/utils/windTurbines';
import { dbToGain } from './soundscape';
import { createPlace, createPlacedOutput, playLoop, type SoundLibrary } from './soundFiles';

/**
 * The sound of the nearest wind turbines, each from where it stands: recordings made under two real ones, with the
 * swish of their blades and the whine of the generator, played at the rate the rotor turns on screen. Farther turbines
 * are quieter and duller, as air absorbs high sounds over distance; past the nearest few they're lost under the wind.
 */

const TURBINE = {
  // How many of the nearest turbines are heard
  voices: 8,
  // At this distance (metres) a turbine is as loud as `db`; twice as far, half as loud
  refMetres: 400,
  db: -17,
  // Air absorption: the low-pass a turbine is heard through, from this cutoff at 300 m, falling with distance
  airCutoffHz: 9000,
  fadeSeconds: 3,
};

/** The recordings, taken in turn, and how many blades pass each second in them */
export const TURBINE_RECORDINGS = [['turbine_whine', 9 / 14.26], ['turbine_swish', 12 / 17.4]] as const;

export type TurbineSound = { dispose: () => void };

/** Sounds for the nearest turbines in `voices`, into `output`, placed in the same frame (and units) as the listener */
export function createTurbineSound(context: BaseAudioContext, output: AudioNode, library: SoundLibrary, voices: TurbineVoice[],
  unitsPerMetre: number, random: () => number = Math.random): TurbineSound {
  let disposed = false;
  const players: AudioBufferSourceNode[] = [];
  const placed = createPlacedOutput(context, output);
  const nodes: AudioNode[] = [placed];
  const nearest = [...voices].sort((a, b) => a.metres - b.metres).slice(0, TURBINE.voices);

  nearest.forEach(({ position, metres, bladePassHz }, index) => {
    const [name, recordedHz] = TURBINE_RECORDINGS[index % TURBINE_RECORDINGS.length];
    const air = context.createBiquadFilter();
    air.type = 'lowpass';
    air.frequency.value = Math.max(700, TURBINE.airCutoffHz * Math.min(1, 300 / metres) ** 1.2);
    const panner = createPlace(context, position, 'inverse', TURBINE.refMetres * unitsPerMetre, 1);
    const level = context.createGain();
    level.gain.value = 0;
    air.connect(panner).connect(level).connect(placed);
    nodes.push(air, panner, level);
    const from = random();
    library.load(name).then(buffer => {
      if (!buffer || disposed) return;
      const player = playLoop(context, buffer, name, from, bladePassHz / recordedHz);
      player.connect(air);
      players.push(player);
      level.gain.setTargetAtTime(dbToGain(TURBINE.db), context.currentTime, TURBINE.fadeSeconds / 3);
    });
  });

  return {
    dispose() {
      disposed = true;
      for (const player of players) player.stop();
      for (const node of nodes) node.disconnect();
    },
  };
}

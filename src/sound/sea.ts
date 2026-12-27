import { atHeight, dbToGain, glideTo, type Ear, type Mood, type SiteFrame, type Soundscape } from './soundscape';
import { createEars, playLoop, type SoundLibrary } from './soundFiles';

/**
 * The sea, from where the shore is: recordings of surf on the same kind of shore, one for each stretch the coast model
 * found to matter, each from its own direction and out of step with the others. The main stretch is well over the rest:
 * alike in strength, they'd fill one another's silences, and no single wave would stand out. It all gets louder toward the
 * water, and clearer from above, where the land isn't in the way.
 */

const SEA = {
  // Over each source's own level (dB)
  level: -3,
  // A shore is a long line, not a point: twice as near is 4 dB louder, not 6
  rolloff: 0.7,
  // No nearer than this for the distance's sake, metres
  nearest: 8,
  // At night the wind drops and the sea carries; the camanchaca muffles it
  nightDb: 2,
  fogDb: -2,
  fogDull: 0.55,
  // Seconds in which it follows the visitor, and comes in at the start
  glide: 0.6,
  fadeSeconds: 4,
};

export type Sea = { update: (ear: Ear, mood: Mood) => void; dispose: () => void };

export function createSea(context: BaseAudioContext, output: AudioNode, library: SoundLibrary, soundscape: Soundscape,
  frame: SiteFrame, random: () => number = Math.random): Sea {
  let disposed = false;
  const nodes: { disconnect: () => void }[] = [];
  const sources: AudioBufferSourceNode[] = [];
  // It comes in slowly, over what follows the visitor
  const comingIn = context.createGain();
  comingIn.gain.value = 0;
  comingIn.connect(output);
  nodes.push(comingIn);
  const voices = soundscape.sea.map(source => {
    const air = context.createBiquadFilter();
    air.type = 'lowpass';
    // (in dB: 0.5, the slope the pipeline fitted the cutoffs with)
    air.Q.value = -6;
    const gain = context.createGain();
    gain.gain.value = 0;
    const ears = createEars(context, comingIn);
    air.connect(gain).connect(ears.input);
    nodes.push(air, gain, ears);
    return { source, at: frame.toward(source.bearing, source.metres, -soundscape.aboveSea), air, gain, ears, playing: false };
  });

  let last: { ear: Ear; mood: Mood } | null = null;
  const apply = () => {
    if (!last) return;
    const { ear, mood } = last;
    const now = context.currentTime;
    for (const { source, at, air, gain, ears, playing } of voices) {
      if (!playing) continue;
      const toward = at.clone().sub(ear.position);
      const metres = toward.length();
      ears.face(toward.divideScalar(metres), ear.right);
      // (a source's level is the one heard from the site's centre)
      const nearer = (source.metres / Math.max(metres, Math.min(SEA.nearest, source.metres))) ** SEA.rolloff;
      const db = SEA.level + atHeight(source.level, ear.height) + (mood.night ? SEA.nightDb : 0) + (mood.fog ? SEA.fogDb : 0);
      glideTo(gain.gain, dbToGain(db) * nearer, now, SEA.glide);
      glideTo(air.frequency, atHeight(source.cutoff, ear.height) * (mood.fog ? SEA.fogDull : 1), now, SEA.glide);
    }
  };

  // Each recording's voices start spread over its turn, so no wave breaks twice at once
  const names = [...new Set(soundscape.sea.map(({ sound }) => sound))];
  for (const name of names) {
    library.load(name).then(buffer => {
      if (!buffer || disposed) return;
      const same = voices.filter(({ source }) => source.sound === name);
      const from = random();
      same.forEach((voice, i) => {
        const player = playLoop(context, buffer, name, (from + i / same.length) % 1, 1 + 0.02 * (i - (same.length - 1) / 2));
        player.connect(voice.air);
        sources.push(player);
        voice.playing = true;
      });
      apply();
      comingIn.gain.setTargetAtTime(1, context.currentTime, SEA.fadeSeconds / 3);
    });
  }

  return {
    update(ear, mood) {
      last = { ear: { ...ear, position: ear.position.clone() }, mood };
      apply();
    },
    dispose() {
      disposed = true;
      for (const source of sources) source.stop();
      for (const node of nodes) node.disconnect();
    },
  };
}

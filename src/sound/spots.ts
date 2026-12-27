import { between, dbToGain, type SiteFrame, type Soundscape } from './soundscape';
import { createPlace, createPlacedOutput, playLoop, SOUNDS, type SoundLibrary } from './soundFiles';

/**
 * What sounds at one site only, from where it is: the two horses in Las Pircas' corral snort now and then, and in the
 * well water drips, heard from beside it. At El aguilucho, a majada where goats were kept until the late 1980s, their
 * bells can be turned on: a memory, not something there today, so they are off until asked for.
 */

const SPOTS = {
  // A snort from one of the horses this often, heard from this near (metres), half as loud twice as far
  horseEverySeconds: [16, 50] as const,
  horseMetres: 5,
  horseDb: -6,
  dripEverySeconds: [0.8, 4.5] as const,
  dripMetres: 2.5,
  dripDb: -14,
  // The goats graze round the majada at this distance (metres), this fast (degrees a second)
  goatMetres: 18,
  goatWander: 0.6,
  goatDb: -6.5,
  // Seconds in which the bells come nearer and go off again
  goatSwell: [9, 20] as const,
};

export type Spots = {
  /** Plans what sounds up to `until` (the context's time, seconds) */
  schedule: (until: number) => void;
  /** Fetches the goats' bells and starts them; nothing at a site without them, or the second time */
  startGoats: () => void;
  dispose: () => void;
};

/** Calls from a set, one at a time and at random intervals, from one of `places` */
function createCaller(context: BaseAudioContext, buffer: AudioBuffer, clips: number[][], places: AudioNode[],
  every: readonly [number, number], db: number, random: () => number) {
  let next = context.currentTime + between(every, random) * 0.5;
  let last = -1;
  return (until: number) => {
    for (; next < until; next += between(every, random)) {
      const pick = (last + 1 + Math.floor(random() * (clips.length - 1))) % clips.length;
      last = pick;
      const player = context.createBufferSource();
      player.buffer = buffer;
      player.playbackRate.value = 1 + 0.08 * (random() * 2 - 1);
      const level = context.createGain();
      level.gain.value = dbToGain(db + between([-5, 1], random));
      player.connect(level).connect(places[Math.floor(random() * places.length)]);
      const [from, length] = clips[pick];
      player.start(Math.max(next, context.currentTime), from, length);
      player.onended = () => level.disconnect();
    }
  };
}

/** `goats` is where the bells go, with a volume of their own; the rest goes to `output` */
export function createSpots(context: BaseAudioContext, output: AudioNode, goats: AudioNode, library: SoundLibrary,
  soundscape: Soundscape, frame: SiteFrame, random: () => number = Math.random): Spots {
  let disposed = false;
  const callers: ((until: number) => void)[] = [];
  const places: PannerNode[] = [];
  const placed = createPlacedOutput(context, output);
  const placedGoats = createPlacedOutput(context, goats);
  const players: AudioBufferSourceNode[] = [];
  const place = (east: number, north: number, up: number, metres: number, rolloff: number, into: AudioNode) => {
    const panner = createPlace(context, frame.toViewer(frame.fromCompass(east, up, north)), 'inverse', metres / frame.metersPerUnit, rolloff);
    panner.connect(into);
    places.push(panner);
    return panner;
  };
  const addCaller = (set: string, animal: string, at: PannerNode[], every: readonly [number, number], db: number) => {
    library.load(set).then(buffer => {
      const clips = SOUNDS[set].clips?.[animal];
      if (buffer && clips && !disposed) callers.push(createCaller(context, buffer, clips, at, every, db, random));
    });
  };

  if (soundscape.horses) {
    addCaller('horses', 'horse', soundscape.horses.map(([east, north]) => place(east, north, 0.5, SPOTS.horseMetres, 1.1, placed)),
      SPOTS.horseEverySeconds, SPOTS.horseDb);
  }
  if (soundscape.well) {
    addCaller('well', 'drip', [place(soundscape.well[0], soundscape.well[1], 0, SPOTS.dripMetres, 1.5, placed)],
      SPOTS.dripEverySeconds, SPOTS.dripDb);
  }

  // The goats, walking slowly round the majada
  let goatPanner: PannerNode | null = null;
  let goatLevel: GainNode | null = null;
  let goatAngle = random() * 360;
  let planned = context.currentTime;
  let nextSwell = planned;

  return {
    startGoats() {
      if (goatPanner || !soundscape.goats) return;
      goatPanner = createPlace(context, frame.toViewer(frame.toward(goatAngle, SPOTS.goatMetres, 0.5)), 'inverse',
        12 / frame.metersPerUnit, 1);
      const level = context.createGain();
      level.gain.value = 0;
      level.connect(goatPanner).connect(placedGoats);
      goatLevel = level;
      places.push(goatPanner);
      planned = nextSwell = context.currentTime;
      library.load('goats').then(buffer => {
        if (!buffer || disposed) return;
        const player = playLoop(context, buffer, 'goats', random());
        player.connect(level);
        players.push(player);
      });
    },
    schedule(until) {
      for (const caller of callers) caller(until);
      if (!goatPanner || !goatLevel) return;
      for (; planned < until; planned += 1) {
        goatAngle += SPOTS.goatWander;
        const metres = SPOTS.goatMetres + 5 * Math.sin(planned * 0.05);
        const to = frame.toViewer(frame.toward(goatAngle, metres, 0.5));
        goatPanner.positionX.linearRampToValueAtTime(to.x, planned + 1);
        goatPanner.positionY.linearRampToValueAtTime(to.y, planned + 1);
        goatPanner.positionZ.linearRampToValueAtTime(to.z, planned + 1);
        if (planned >= nextSwell) {
          const seconds = between(SPOTS.goatSwell, random);
          goatLevel.gain.setTargetAtTime(dbToGain(SPOTS.goatDb + between([-7, 0], random)), planned, seconds / 4);
          nextSwell = planned + seconds;
        }
      }
    },
    dispose() {
      disposed = true;
      for (const player of players) player.stop();
      for (const node of [...places, placed, placedGoats]) node.disconnect();
    },
  };
}

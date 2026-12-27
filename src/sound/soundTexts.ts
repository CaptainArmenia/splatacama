import soundCredits from '@/data/soundCredits.json';
import { awake, SPECIES } from './life';
import type { SoundName } from './sceneSound';
import type { Mood, SeaSource, Soundscape } from './soundscape';

/** What the sound panel says of each sound at a site, in Spanish */

const DIRECTIONS = ['norte', 'noreste', 'este', 'sureste', 'sur', 'suroeste', 'oeste', 'noroeste'];

export const directionName = (bearing: number) => DIRECTIONS[Math.round((((bearing % 360) + 360) % 360) / 45) % 8];

/** "unos 30 metros", "1 km", "2,8 km" */
export function distanceName(metres: number) {
  if (metres < 950) {
    const step = metres < 100 ? 10 : 50;
    return `unos ${Math.max(step, Math.round(metres / step) * step)} metros`;
  }
  return `${(Math.round(metres / 100) / 10).toLocaleString('es-CL', { maximumFractionDigits: 1 })} km`;
}

const SHORES: Record<string, string> = {
  sea_rocks: 'Las olas contra las rocas',
  sea_cove: 'Las olas entre las rocas de la caleta',
  sea_cliff: 'El golpe de las olas al pie del acantilado',
  sea_cobbles: 'Las olas sobre los bolones de la playa',
  sea_sand: 'Las olas en la playa',
  sea_beach: 'Las rompientes de la playa abierta',
  sea_shingle: 'Las olas chicas sobre la grava',
  sea_pebbles: 'Las olas que arrastran las piedras chicas de la caleta',
  sea_headland: 'Las olas grandes contra las rocas, abajo',
  sea_boulders: 'Las olas entre los bloques de roca',
};

// What the wind does to what grows there
const PLANTS: Record<string, string> = {
  wind_leaves: 'Mueve las hojas de los arbustos.',
  wind_bushes: 'Pasa entre los arbustos.',
};

const loudest = (sea: SeaSource[]) => sea.reduce((a, b) => (b.level[0] > a.level[0] ? b : a));

function seaText({ sea, shore, seaAround }: Soundscape, mood: Mood) {
  if (shore < 500) {
    // (the near shore's own waves, where there are any: the rest is the coast behind them)
    const near = sea.filter(({ sound }) => sound in SHORES);
    const waves = near.length ? near : sea;
    const main = loudest(waves);
    const where = seaAround ? 'por varios lados' : `sobre todo hacia el ${directionName(main.bearing)}`;
    // (farther off, the recording isn't of the shore there)
    return `${shore < 200 ? SHORES[main.sound] : 'El oleaje'}, a ${distanceName(shore)}, ${where}.`;
  }
  // (from everywhere the shore is: no direction to name)
  return `El oleaje lejano: la orilla está a ${distanceName(shore)}. ${mood.night
    ? 'Con menos viento, de noche se oye mejor.' : 'De noche, con menos viento, se oye mejor.'}`;
}

function windText({ wind, walls, cactus, plants }: Soundscape, mood: Mood) {
  const [open] = wind;
  let text = mood.night ? 'De noche amaina y viene del sur.'
    : open > 0.9 ? 'Fuerte, del suroeste, sin nada que lo ataje.'
      : open < 0.6 ? 'Una brisa del suroeste: en la orilla sopla más fuerte.'
        : 'Del suroeste, como casi todas las tardes en esta costa.';
  if (mood.fog) text = 'Con la camanchaca corre apenas.';
  if (plants && !mood.fog) text = `${text} ${PLANTS[plants]}`;
  if (cactus) return `${text} De cerca, silba entre las espinas del cactus.`;
  return walls ? `${text} Se calma al bajar tras los muros de piedra.` : text;
}

const sentence = (names: string[]) => {
  const list = names.length > 1 ? `${names.slice(0, -1).join(', ')} y ${names[names.length - 1]}` : names[0] ?? '';
  return list.charAt(0).toUpperCase() + list.slice(1);
};

/** The animals heard now, by the names people here give them */
export function animalsNow(soundscape: Soundscape, mood: Mood): string[] {
  return [...awake(soundscape, mood), ...(mood.night && soundscape.crickets ? ['grillos'] : [])];
}

export function soundText(name: SoundName, soundscape: Soundscape | undefined, mood: Mood): { label: string; description: string } {
  switch (name) {
    case 'sea':
      return { label: 'Mar', description: soundscape ? seaText(soundscape, mood) : '' };
    case 'wind':
      return { label: 'Viento', description: soundscape ? windText(soundscape, mood) : '' };
    case 'life': {
      const animals = soundscape ? animalsNow(soundscape, mood) : [];
      return { label: 'Animales', description: animals.length ? `${sentence(animals)}.` : 'Callados a esta hora.' };
    }
    case 'spots':
      return soundscape?.well
        ? { label: 'Pozo', description: 'Gotas de agua, al acercarse a la caseta.' }
        : { label: 'Caballos', description: 'Resoplan los dos que descansan en el corral.' };
    case 'goats':
      return { label: 'Cabras, un recuerdo', description: 'En esta majada se cuidaron cabras hasta fines de los años 80. Así pudieron sonar sus cencerros.' };
    case 'turbines':
      return { label: 'Aerogeneradores', description: 'El zumbido y el giro de los más cercanos, desde donde están.' };
  }
}

export type SoundCredit = { by: string; place: string; licence: string; url: string };
const CREDITS = soundCredits as Record<string, SoundCredit[]>;

const RECORDED: Record<string, string> = {
  sea_rocks: 'Olas en las rocas', sea_cove: 'Olas entre rocas', sea_cliff: 'Olas en el acantilado',
  sea_cobbles: 'Olas en los bolones', sea_sand: 'Olas en la playa', sea_beach: 'Olas en una playa abierta', sea_shingle: 'Olas en la grava',
  sea_pebbles: 'Olas en las piedras chicas', sea_headland: 'Olas grandes en las rocas', sea_boulders: 'Olas y viento en una caleta',
  sea_inlet: 'Olas en una playa de piedras', sea_clifftop: 'Oleaje desde lo alto', sea_open: 'Olas en la costa abierta', sea_swell: 'Oleaje en una playa grande',
  sea_murmur: 'Olas chicas en una bahía', sea_deep: 'Olas en una playa', sea_rollers: 'Rompientes en un día sin viento',
  wind_air: 'Viento en el pasto seco', wind_scrub: 'Viento en pasto y matorral', wind_rocks: 'Viento entre rocas', wind_headland: 'Viento fuerte en una pared de roca',
  wind_leaves: 'Viento en un arbusto', wind_bushes: 'Viento en los arbustos', wind_cactus: 'Viento en un cactus', crickets: 'Grillos', horses: 'Caballos',
  well: 'Gotas', goats: 'Cencerros', turbines: 'Aerogeneradores',
};

/** The recordings heard at a site: what of, who made them, where, and their licence */
export function soundCreditsOf(soundscape: Soundscape, hasTurbines = false): { what: string; credits: SoundCredit[] }[] {
  const names = new Set([
    ...soundscape.sea.map(({ sound }) => sound), soundscape.air, ...(soundscape.plants ? [soundscape.plants] : []), ...(soundscape.cactus ? ['wind_cactus'] : []),
    ...soundscape.birds, ...soundscape.nightBirds, ...(soundscape.crickets ? ['crickets'] : []),
    ...(soundscape.horses ? ['horses'] : []), ...(soundscape.well ? ['well'] : []), ...(soundscape.goats ? ['goats'] : []),
    ...(hasTurbines ? ['turbines'] : []),
  ]);
  return [...names].map(name => ({ what: RECORDED[name] ?? sentence([name]), credits: CREDITS[name] }));
}

/** Whether a name is an animal's, for the tests */
export const isSpecies = (name: string) => name in SPECIES;

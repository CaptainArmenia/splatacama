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
};

const loudest = (sea: SeaSource[]) => sea.reduce((a, b) => (b.level[0] > a.level[0] ? b : a));

/** Whether it comes from several sides with much the same strength (4 dB), as on a point: no single direction to name */
function onSeveralSides(sea: SeaSource[]) {
  const alike = sea.filter(({ level }) => level[0] > loudest(sea).level[0] - 4);
  const sum = (part: (angle: number) => number) => alike.reduce((total, { bearing }) => total + part((bearing * Math.PI) / 180), 0);
  return Math.hypot(sum(Math.sin), sum(Math.cos)) / alike.length < 0.7;
}

function seaText({ sea, shore }: Soundscape, mood: Mood) {
  if (shore < 500) {
    const waves = sea.filter(({ sound }) => sound !== 'sea_far');
    const main = loudest(waves);
    const where = onSeveralSides(waves) ? 'por varios lados' : `sobre todo hacia el ${directionName(main.bearing)}`;
    // (farther off, the recording isn't of the shore there)
    return `${shore < 200 ? SHORES[main.sound] : 'El oleaje'}, a ${distanceName(shore)}, ${where}.`;
  }
  // (from everywhere the shore is: no direction to name)
  return `El oleaje lejano: la orilla está a ${distanceName(shore)}. ${mood.night
    ? 'Con menos viento, de noche se oye mejor.' : 'De noche, con menos viento, se oye mejor.'}`;
}

function windText({ wind, walls, cactus }: Soundscape, mood: Mood) {
  const [open] = wind;
  let text = mood.night ? 'De noche amaina y viene del sur.'
    : open > 1.05 ? 'Fuerte, del suroeste, sin nada que lo ataje.'
      : open < 0.6 ? 'Una brisa del suroeste: en la orilla sopla más fuerte.'
        : 'Del suroeste, como casi todas las tardes en esta costa.';
  if (mood.fog) text = 'Con la camanchaca corre apenas.';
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
  sea_cobbles: 'Olas en los bolones', sea_sand: 'Olas en la playa', sea_far: 'Mar lejano', wind_air: 'Viento en el pasto seco',
  wind_bushes: 'Viento en los arbustos', wind_cactus: 'Viento en un cactus', crickets: 'Grillos', horses: 'Caballos',
  well: 'Gotas', goats: 'Cencerros',
};

/** The recordings heard at a site: what of, who made them, where, and their licence */
export function soundCreditsOf(soundscape: Soundscape): { what: string; credits: SoundCredit[] }[] {
  const names = new Set([
    ...soundscape.sea.map(({ sound }) => sound), 'wind_air', 'wind_bushes', ...(soundscape.cactus ? ['wind_cactus'] : []),
    ...soundscape.birds, ...soundscape.nightBirds, ...(soundscape.crickets ? ['crickets'] : []),
    ...(soundscape.horses ? ['horses'] : []), ...(soundscape.well ? ['well'] : []), ...(soundscape.goats ? ['goats'] : []),
  ]);
  return [...names].map(name => ({ what: RECORDED[name] ?? sentence([name]), credits: CREDITS[name] }));
}

/** Whether a name is an animal's, for the tests */
export const isSpecies = (name: string) => name in SPECIES;

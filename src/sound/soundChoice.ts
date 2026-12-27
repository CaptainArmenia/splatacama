import { DEFAULT_CHOICE, SOUND_NAMES, type SoundChoice } from './sceneSound';

// Remembered in this browser, so a visitor's choice holds on the next scene. Before, it had only the wind and the
// turbines; and before that there was one switch for all of it, under OLD_MUTED_KEY.
const STORAGE_KEY = 'splatacama.sounds';
const OLD_MUTED_KEY = 'splatacama.soundMuted';

const ALL_OFF = Object.fromEntries(SOUND_NAMES.map(name => [name, false])) as SoundChoice;

/** The choice as it was stored, by this version or an earlier one: sounds it doesn't know of are on, as at first,
 * unless the visitor had turned off all there were */
export function parseChoice(stored: string | null, oldMuted: string | null): SoundChoice {
  try {
    const value = JSON.parse(stored ?? 'null');
    if (value && typeof value === 'object') {
      const known = SOUND_NAMES.filter(name => typeof value[name] === 'boolean');
      const base = known.length && !known.some(name => value[name]) ? ALL_OFF : DEFAULT_CHOICE;
      return { ...base, ...Object.fromEntries(known.map(name => [name, value[name]])) };
    }
  } catch {
    // Not ours, or damaged: as if there were none
  }
  return oldMuted === '1' ? ALL_OFF : DEFAULT_CHOICE;
}

/** The visitor's choice; with storage blocked, everything on, as at first */
export function readChoice(): SoundChoice {
  try {
    return parseChoice(localStorage.getItem(STORAGE_KEY), localStorage.getItem(OLD_MUTED_KEY));
  } catch {
    return DEFAULT_CHOICE;
  }
}

export function storeChoice(choice: SoundChoice) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(choice));
  } catch {
    // Storage blocked: the choice just isn't remembered
  }
}

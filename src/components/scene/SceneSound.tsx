'use client';
import { useEffect, useRef, useState } from 'react';
import Icon from '@/components/ui/Icon';
import PanelToggle from './PanelToggle';
import type { SceneSound as SceneSoundEngine, SoundChoice } from '@/utils/sceneSound';

// Remembered in this browser, so a visitor's choice holds on the next scene. (Before there was one switch for all of
// it, under OLD_MUTED_KEY: muted then means everything off.)
const STORAGE_KEY = 'splatacama.sounds';
const OLD_MUTED_KEY = 'splatacama.soundMuted';

const readStoredChoice = (): SoundChoice => {
  try {
    const stored = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? 'null');
    if (stored && typeof stored.wind === 'boolean' && typeof stored.turbines === 'boolean') return stored;
    const off = localStorage.getItem(OLD_MUTED_KEY) === '1';
    return { wind: !off, turbines: !off };
  } catch {
    return { wind: true, turbines: true };
  }
};

/**
 * The scene's sound button and the panel it opens, with a switch for each sound (sceneSound.ts): the wind, and the
 * wind turbines' on scenes that have them. The first click or key press anywhere starts the sound.
 */
export default function SceneSound({ sound, hasTurbines }: { sound: SceneSoundEngine | null; hasTurbines: boolean }) {
  const [choice, setChoice] = useState<SoundChoice>({ wind: true, turbines: true });
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!sound) return;
    const stored = readStoredChoice();
    setChoice(stored);
    sound.setSounds(stored);

    // Browsers block sound until the visitor interacts, so the first click or key press anywhere starts it
    const unlock = () => sound.unlock();
    window.addEventListener('pointerdown', unlock, { capture: true, once: true });
    window.addEventListener('keydown', unlock, { capture: true, once: true });
    return () => {
      window.removeEventListener('pointerdown', unlock, { capture: true });
      window.removeEventListener('keydown', unlock, { capture: true });
    };
  }, [sound]);

  // A click anywhere else closes the panel
  useEffect(() => {
    if (!open) return;
    const close = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    window.addEventListener('pointerdown', close);
    return () => window.removeEventListener('pointerdown', close);
  }, [open]);

  const change = (next: SoundChoice) => {
    setChoice(next);
    sound?.setSounds(next);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Storage blocked: the choice just isn't remembered
    }
  };

  // Silent when every sound this scene has is off
  const silent = !choice.wind && (!hasTurbines || !choice.turbines);
  const label = silent ? 'Sonido: apagado' : 'Sonido';

  return (
    <div ref={rootRef} className="relative">
      <button
        onClick={() => setOpen(!open)}
        className={`glass flex h-10 w-10 items-center justify-center rounded-full transition-colors hover:bg-clay ${open ? 'bg-clay' : ''}`}
        title={label}
        aria-label={label}
        aria-expanded={open}
      >
        <Icon name={silent ? 'silent' : 'sound'} />
      </button>

      {open && (
        <div className="glass absolute right-0 mt-2 w-72 max-w-[calc(100vw-1.5rem)] space-y-1 rounded-xl p-2 shadow-xl">
          <PanelToggle
            label="Viento"
            description="La brisa sobre el terreno abierto."
            on={choice.wind}
            onChange={(on) => change({ ...choice, wind: on })}
          />
          {hasTurbines && (
            <PanelToggle
              label="Aerogeneradores"
              description="El zumbido y el giro de los más cercanos, desde donde están."
              on={choice.turbines}
              onChange={(on) => change({ ...choice, turbines: on })}
            />
          )}
        </div>
      )}
    </div>
  );
}

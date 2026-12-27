'use client';
import { useEffect, useMemo, useRef, useState } from 'react';
import Icon from '@/components/ui/Icon';
import { DEFAULT_CHOICE, soundsOf, type SceneSound as SceneSoundEngine, type SoundChoice } from '@/sound/sceneSound';
import { readChoice, storeChoice } from '@/sound/soundChoice';
import type { Mood, Soundscape } from '@/sound/soundscape';
import { soundCreditsOf, soundText } from '@/sound/soundTexts';
import PanelToggle from './PanelToggle';

type Props = {
  sound: SceneSoundEngine | null;
  soundscape?: Soundscape;
  hasTurbines: boolean;
  mood: Mood;
};

/**
 * The scene's sound button and the panel it opens: what is heard at this place, each sound with its switch
 * (src/sound/sceneSound.ts), and who recorded it. An animal's name lights up while it calls. The first click, touch or
 * key press anywhere starts the sound.
 */
export default function SceneSound({ sound, soundscape, hasTurbines, mood }: Props) {
  const [choice, setChoice] = useState<SoundChoice>(DEFAULT_CHOICE);
  const [open, setOpen] = useState(false);
  const [calling, setCalling] = useState<string | null>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const names = useMemo(() => soundsOf(soundscape, hasTurbines), [soundscape, hasTurbines]);

  useEffect(() => {
    if (!sound) return;
    const stored = readChoice();
    setChoice(stored);
    sound.setSounds(stored);

    // Browsers block sound until the visitor interacts, so the first click, touch or key press anywhere starts it. (With
    // a touch, only once the finger is lifted; and a phone call or a locked phone stops it until the next one.)
    const unlock = () => sound.unlock();
    const events = ['pointerdown', 'pointerup', 'touchend', 'keydown'] as const;
    for (const event of events) window.addEventListener(event, unlock, { capture: true, passive: true });
    return () => {
      for (const event of events) window.removeEventListener(event, unlock, { capture: true });
    };
  }, [sound]);

  // Which animal is calling, while the panel shows them
  useEffect(() => {
    if (!sound || !open) return;
    const timers = new Set<ReturnType<typeof setTimeout>>();
    const after = (milliseconds: number, run: () => void) => {
      const timer = setTimeout(() => {
        timers.delete(timer);
        run();
      }, Math.max(0, milliseconds));
      timers.add(timer);
    };
    const stop = sound.onCall(({ species, start, end }) => {
      const now = performance.now();
      after(start - now, () => setCalling(species));
      after(end - now + 400, () => setCalling(current => (current === species ? null : current)));
    });
    return () => {
      stop();
      timers.forEach(clearTimeout);
      setCalling(null);
    };
  }, [sound, open]);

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
    storeChoice(next);
  };

  if (!names.length) return null;
  // Silent when every sound this scene has is off
  const silent = !names.some(name => choice[name]);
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
        // (nearly opaque on a phone, where with the recordings open it covers the place's card)
        <div className="glass absolute right-0 mt-2 max-h-[calc(100dvh-6rem)] w-80 max-w-[calc(100vw-1.5rem)] space-y-1 overflow-y-auto rounded-xl p-2 shadow-xl max-md:bg-night/95">
          <div className="px-2 pt-1 pb-1 text-xs font-medium text-white/65">Qué se oye aquí</div>
          {names.map(name => {
            const text = soundText(name, soundscape, mood);
            return (
              <PanelToggle
                key={name}
                label={text.label}
                description={name === 'life' ? <Calling text={text.description} species={choice.life ? calling : null} /> : text.description}
                on={choice[name]}
                onChange={(on) => change({ ...choice, [name]: on })}
              />
            );
          })}
          {soundscape && <Recordings soundscape={soundscape} hasTurbines={hasTurbines} />}
        </div>
      )}
    </div>
  );
}

/** The animals' names, with the one that is calling lit up */
function Calling({ text, species }: { text: string; species: string | null }) {
  const at = species ? text.toLowerCase().indexOf(species) : -1;
  if (!species || at < 0) return text;
  return (
    <>
      {text.slice(0, at)}
      <span className="font-medium text-white underline decoration-clay decoration-2 underline-offset-2">{text.slice(at, at + species.length)}</span>
      {text.slice(at + species.length)}
    </>
  );
}

function Recordings({ soundscape, hasTurbines }: { soundscape: Soundscape; hasTurbines: boolean }) {
  return (
    <details className="border-t border-white/15 px-2 pt-2 pb-1 text-xs text-white/65">
      <summary className="cursor-pointer font-medium transition-colors hover:text-white">De dónde vienen las grabaciones</summary>
      <p className="mt-2 text-white/75">
        No se grabaron en este lugar: son de sitios parecidos, muchas de Chile, puestas en la dirección y a la distancia
        que corresponde. Están recortadas y limpiadas.
      </p>
      <ul className="mt-2 space-y-1">
        {soundCreditsOf(soundscape, hasTurbines).map(({ what, credits }) => (
          <li key={what}>
            {what}:{' '}
            {credits.map(({ by, place, licence, url }, i) => (
              <span key={url}>
                {i > 0 && '; '}
                <a href={url} target="_blank" rel="noopener noreferrer" className="hover:underline">{by}, {place}</a> ({licence})
              </span>
            ))}
          </li>
        ))}
      </ul>
    </details>
  );
}

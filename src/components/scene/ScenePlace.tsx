'use client';
import { useEffect, useState } from 'react';
import Link from 'next/link';
import Icon from '@/components/ui/Icon';
import Panel, { type SheetSize } from '@/components/ui/Panel';
import PlaceStory from '@/components/place/PlaceStory';
import { placeHref } from '@/components/map/useSelectedPlace';
import type { PlaceWithScenes } from '@/data/places';

/** Over a scene: the way back to the map, the place's card with its other scenes, and its story in a panel */
export default function ScenePlace({ place, sceneId }: { place: PlaceWithScenes; sceneId: string }) {
  const [open, setOpen] = useState(false);
  const [size, setSize] = useState<SheetSize>('half');
  const mapHref = placeHref(place.id);

  // Escape closes the story, unless it is closing one of its photos
  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !document.querySelector('dialog[open]')) setOpen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open]);

  return (
    <>
      <Link href={mapHref} className="glass absolute top-[max(0.75rem,env(safe-area-inset-top))] left-3 z-30 flex h-10 items-center gap-1.5 rounded-full pr-4 pl-3 text-sm font-medium transition-colors hover:bg-clay md:top-4 md:left-4">
        <Icon name="back" className="h-4 w-4" />
        Volver al mapa
      </Link>

      <div className="glass absolute right-3 bottom-[calc(0.75rem+env(safe-area-inset-bottom))] left-3 z-10 rounded-2xl p-3 shadow-xl md:right-auto md:bottom-4 md:left-4 md:w-80 md:p-4">
        <button onClick={() => setOpen(true)} className="group flex w-full items-center gap-3 text-left" aria-expanded={open}>
          <span className="min-w-0 flex-1">
            <span className="block font-serif text-xl leading-tight font-medium">{place.name}</span>
            <span className="mt-0.5 block truncate text-[13px] text-white/70">{place.kind} · {place.locality}</span>
          </span>
          <span className="flex h-10 items-center gap-2 rounded-full bg-clay px-3.5 text-sm font-medium transition-colors group-hover:bg-clay-deep">
            <Icon name="book" />
            Historia
          </span>
        </button>
        {place.scenes.length > 1 && (
          <nav aria-label="Reconstrucciones de este lugar" className="mt-3 flex gap-1 overflow-x-auto md:flex-wrap border-t border-white/12 pt-2.5 text-[13px] font-medium">
            {place.scenes.map(scene => (scene.id === sceneId
              ? <span key={scene.id} aria-current="page" className="rounded-full bg-white/18 px-3 py-1 whitespace-nowrap">{scene.label}</span>
              : <Link key={scene.id} href={`/scene/${scene.id}`} className="rounded-full px-3 py-1 whitespace-nowrap text-white/75 transition-colors hover:bg-white/10 hover:text-white">{scene.label}</Link>
            ))}
          </nav>
        )}
      </div>

      {open && (
        <div className="contents animate-[rise-in_0.3s_ease-out]">
          <Panel
            label={`Historia: ${place.name}`}
            size={size}
            onSizeChange={next => (next === 'peek' ? setOpen(false) : setSize(next))}
            header={(
              <div className="flex items-center justify-between px-3 pb-2 sm:px-4 md:pt-4">
                <Link href={mapHref} className="flex items-center gap-1.5 rounded-full px-2 py-1 text-sm font-medium text-clay hover:bg-paper-deep">
                  <Icon name="map" className="h-4 w-4" />
                  Ver en el mapa
                </Link>
                <button onClick={() => setOpen(false)} aria-label="Cerrar la historia" className="rounded-full p-2 text-ink-soft hover:bg-paper-deep hover:text-ink">
                  <Icon name="close" />
                </button>
              </div>
            )}
          >
            <PlaceStory place={place} currentScene={sceneId} />
          </Panel>
        </div>
      )}
    </>
  );
}

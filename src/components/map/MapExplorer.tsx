'use client';
import { useEffect, useMemo, useState } from 'react';
import dynamic from 'next/dynamic';
import Icon from '@/components/ui/Icon';
import Panel, { PANEL_MARGIN, PANEL_WIDTH, sheetHeight, WIDE_SCREEN, type SheetSize } from '@/components/ui/Panel';
import PlaceStory from '@/components/place/PlaceStory';
import PlaceList from './PlaceList';
import { useSelectedPlace } from './useSelectedPlace';
import type { PlaceWithScenes } from '@/data/places';
import type { Insets } from '@/map/regionScene';

// The map needs a browser; the panel with the places is in the page from the start
const RegionMap = dynamic(() => import('./RegionMap'), { ssr: false });

/** What the panel covers of the map, for the map to centre its views in the rest */
function usePanelInsets(size: SheetSize): Insets {
  const [insets, setInsets] = useState<Insets>({ top: 0, right: 0, bottom: 0, left: PANEL_WIDTH + PANEL_MARGIN });
  useEffect(() => {
    const wide = window.matchMedia(WIDE_SCREEN);
    const update = () => setInsets(wide.matches
      ? { top: 0, right: 0, bottom: 0, left: PANEL_WIDTH + PANEL_MARGIN }
      // The whole sheet leaves no map to centre in: it keeps the half one's
      : { top: 0, right: 0, bottom: sheetHeight(size === 'full' ? 'half' : size, window.innerHeight), left: 0 });
    update();
    window.addEventListener('resize', update);
    return () => window.removeEventListener('resize', update);
  }, [size]);
  return insets;
}

/** The map page: the relief map with its pins, and the panel with the list of places or one place's story */
export default function MapExplorer({ places }: { places: PlaceWithScenes[] }) {
  const ids = useMemo(() => places.map(({ id }) => id), [places]);
  const [selectedId, select] = useSelectedPlace(ids);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [size, setSize] = useState<SheetSize>('half');
  const insets = usePanelInsets(size);
  const selected = places.find(({ id }) => id === selectedId);

  const open = (id: string | null) => {
    select(id);
    setHoveredId(null);
    // Leave some map in view: that is where it flies to
    setSize('half');
  };

  return (
    <main className="fixed inset-0 overflow-hidden">
      <RegionMap places={places} selectedId={selectedId} hoveredId={hoveredId} onSelect={open} onHover={setHoveredId} insets={insets} />
      <Panel
        label={selected ? selected.name : 'Lugares'}
        size={size}
        onSizeChange={setSize}
        contentKey={selectedId ?? ''}
        header={selected ? (
          <div className="flex items-center px-3 pb-2 sm:px-4 md:pt-4">
            <button onClick={() => open(null)} className="flex items-center gap-1 rounded-full py-1 pr-3 pl-1 text-sm font-medium text-clay hover:bg-paper-deep">
              <Icon name="back" className="h-4 w-4" />
              Todos los lugares
            </button>
          </div>
        ) : (
          <div className="px-5 pb-3 sm:px-6 md:pt-6 md:pb-4">
            <h1 className="font-serif text-3xl font-medium tracking-tight md:text-4xl">Splatacama</h1>
            <p className="mt-0.5 text-sm text-clay md:mt-1">Patrimonio chango en 3D</p>
          </div>
        )}
      >
        {selected
          ? <PlaceStory place={selected} />
          : <PlaceList places={places} hoveredId={hoveredId} onSelect={open} onHover={setHoveredId} />}
      </Panel>
    </main>
  );
}

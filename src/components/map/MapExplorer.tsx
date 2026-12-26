'use client';
import { useEffect, useMemo, useState } from 'react';
import dynamic from 'next/dynamic';
import Icon from '@/components/ui/Icon';
import Panel, { PANEL_MARGIN, PANEL_WIDTH, sheetHeight, WIDE_SCREEN, type SheetSize } from '@/components/ui/Panel';
import PlaceStory from '@/components/place/PlaceStory';
import PlaceList from './PlaceList';
import { useSelectedPlace } from './useSelectedPlace';
import type { PlaceWithScenes } from '@/data/places';
import type { Covered, Insets } from '@/map/regionScene';

// The map needs a browser; the panel with the places is in the page from the start
const RegionMap = dynamic(() => import('./RegionMap'), { ssr: false });

// The panel's corners are round, and a phone's bars can move it a little: this far inside its edges the map is surely hidden
const COVER_MARGIN = 20;
const SHEET_COVER_MARGIN = 48;
// A phone's sheet moves for 300 ms after it is let go
const SHEET_RESTS_MS = 700;

/**
 * What the panel means for the map: `insets`, for the map to centre its views in the rest, and `covered`, the part it hides,
 * which needn't be drawn. A phone's sheet hides only what it hides at rest: from the moment it is touched until it has
 * stopped the map is drawn under it too, so it never uncovers a hole
 */
function usePanelOverMap(size: SheetSize): { insets: Insets; covered: Covered | null; onTouch: () => void } {
  const [screen, setScreen] = useState<{ wide: boolean; width: number; height: number } | null>(null);
  useEffect(() => {
    const wide = window.matchMedia(WIDE_SCREEN);
    // Asked anew each time: during a resize, as when a phone is turned, Safari's older queries still give the old answer
    const update = () => setScreen({ wide: window.matchMedia(WIDE_SCREEN).matches, width: window.innerWidth, height: window.innerHeight });
    update();
    window.addEventListener('resize', update);
    wide.addEventListener('change', update);
    return () => {
      window.removeEventListener('resize', update);
      wide.removeEventListener('change', update);
    };
  }, []);

  const [held, setHeld] = useState(false);
  // The size the sheet has come to rest at
  const [resting, setResting] = useState<SheetSize | null>(size);
  useEffect(() => {
    if (!held) {
      const timer = window.setTimeout(() => setResting(size), SHEET_RESTS_MS);
      return () => window.clearTimeout(timer);
    }
    const release = () => setHeld(false);
    window.addEventListener('pointerup', release);
    window.addEventListener('pointercancel', release);
    return () => {
      window.removeEventListener('pointerup', release);
      window.removeEventListener('pointercancel', release);
    };
  }, [held, size]);
  const onTouch = () => {
    setHeld(true);
    setResting(null);
  };

  const wide = screen?.wide ?? true;
  const width = screen?.width ?? 0;
  const height = screen?.height ?? 0;
  const insets = useMemo(() => (wide
    ? { top: 0, right: 0, bottom: 0, left: PANEL_WIDTH + PANEL_MARGIN }
    // The whole sheet leaves no map to centre in: it keeps the half one's
    : { top: 0, right: 0, bottom: sheetHeight(size === 'full' ? 'half' : size, height), left: 0 }), [wide, size, height]);
  // (on a wide screen the panel never moves)
  const sheet = wide ? null : resting && Math.min(sheetHeight(resting, height), sheetHeight(size, height));
  const covered = useMemo(() => {
    if (!width) return null;
    if (wide) {
      const edge = PANEL_MARGIN + COVER_MARGIN;
      return { left: edge, top: edge, right: PANEL_MARGIN + PANEL_WIDTH - COVER_MARGIN, bottom: height - edge, width, height };
    }
    return sheet === null ? null : { left: 0, top: height - sheet + SHEET_COVER_MARGIN, right: width, bottom: height, width, height };
  }, [wide, width, height, sheet]);
  return { insets, covered, onTouch };
}

/** The map page: the relief map with its pins, and the panel with the list of places or one place's story */
export default function MapExplorer({ places }: { places: PlaceWithScenes[] }) {
  const ids = useMemo(() => places.map(({ id }) => id), [places]);
  const [selectedId, select] = useSelectedPlace(ids);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [size, setSize] = useState<SheetSize>('half');
  const { insets, covered, onTouch } = usePanelOverMap(size);
  const selected = places.find(({ id }) => id === selectedId);

  const open = (id: string | null) => {
    select(id);
    setHoveredId(null);
    // Leave some map in view: that is where it flies to
    setSize('half');
  };

  return (
    <main className="fixed inset-0 overflow-hidden select-none">
      <RegionMap places={places} selectedId={selectedId} hoveredId={hoveredId} onSelect={open} onHover={setHoveredId} insets={insets} covered={covered} />
      <Panel
        label={selected ? selected.name : 'Lugares'}
        size={size}
        onSizeChange={setSize}
        onTouch={onTouch}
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

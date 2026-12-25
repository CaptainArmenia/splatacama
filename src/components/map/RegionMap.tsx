'use client';
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import Icon, { type IconName } from '@/components/ui/Icon';
import { groupOverlapping, labelsThatFit, type LabelBox } from '@/map/pins';
import { MAP_LABELS, type LabelKind } from '@/map/region';
import { createRegionScene, type Insets, type MapPoint, type RegionScene } from '@/map/regionScene';
import { pinPicture, placeCenter } from '@/utils/placeViews';
import type { PlaceWithScenes } from '@/data/places';

// Pins closer than this on the screen become one (pixels)
const GROUP_DISTANCE = 55;
// A pin: its round photo above the spot, on a short stem
const PIN_SIZE = 50;
const PIN_HEIGHT = 66;

// The names on the map: how they are written, how wide a letter comes out, and from how close (km) and how far they show
const LABEL_STYLES: Record<LabelKind, { className: string; letter: number; from: number; to: number }> = {
  town: { className: 'text-[12px] font-medium text-white/95', letter: 6.6, from: 0, to: 70 },
  island: { className: 'font-serif text-[14px] text-white/90 italic', letter: 6.4, from: 0, to: 80 },
  sea: { className: 'font-serif text-lg tracking-[0.18em] text-white/75 italic', letter: 12, from: 14, to: 400 },
};
// White names must read over pale sand as well as over the sea: a soft shadow close round the letters, and behind a place's
// name a blurred shade without an edge
const LABEL_SHADOW = '[text-shadow:0_0_2px_rgb(27_24_21/0.8),0_0_4px_rgb(27_24_21/0.7),0_1px_6px_rgb(27_24_21/0.6),0_0_12px_rgb(27_24_21/0.6)]';
const NAME_SHADE = "isolate before:absolute before:-inset-x-1.5 before:inset-y-0 before:-z-10 before:rounded-full before:bg-night/50 before:blur-[6px] before:content-['']";

function MapButton({ label, icon, onClick, children }: { label: string; icon?: IconName; onClick: () => void; children?: ReactNode }) {
  return (
    <button onClick={onClick} title={label} aria-label={label} className="flex h-10 w-10 items-center justify-center transition-colors hover:bg-clay">
      {icon ? <Icon name={icon} /> : children}
    </button>
  );
}

interface RegionMapProps {
  places: PlaceWithScenes[];
  selectedId: string | null;
  // The place pointed at in the list
  hoveredId: string | null;
  onSelect: (id: string) => void;
  onHover: (id: string | null) => void;
  insets: Insets;
}

/** The relief map with a pin on every place. `places` must stay the same: the map is built once from them. */
export default function RegionMap({ places, selectedId, hoveredId, onSelect, onHover, insets }: RegionMapProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<RegionScene | null>(null);
  const pointsRef = useRef(new Map<string, MapPoint>());
  const elementsRef = useRef(new Map<string, HTMLElement>());
  const needleRef = useRef<SVGSVGElement>(null);
  const controlsRef = useRef<HTMLDivElement>(null);
  const insetsRef = useRef(insets);
  const placeEverythingRef = useRef<((heading?: number) => void) | null>(null);
  const [state, setState] = useState<'loading' | 'ready' | 'failed'>('loading');
  // The pins on the screen: each group's place ids, joined
  const [groups, setGroups] = useState<string[]>([]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    let scene: RegionScene;
    try {
      scene = createRegionScene(container, places.map(placeCenter));
    } catch (error) {
      console.error('Error starting the map:', error);
      setState('failed');
      return;
    }
    sceneRef.current = scene;
    let gone = false;

    let shownGroups = '';
    const placeEverything = (heading?: number) => {
      const points = pointsRef.current;
      if (!points.size) return;
      const spots = new Map([...points].map(([id, point]) => [id, scene.project(point)]));
      const visible = places.filter(({ id }) => spots.get(id)!.onScreen).map(({ id }) => ({ id, ...spots.get(id)! }));
      const next = groupOverlapping(visible, GROUP_DISTANCE).map(ids => ids.join('+'));
      if (next.join() !== shownGroups) {
        shownGroups = next.join();
        setGroups(next);
      }

      const controls = controlsRef.current;
      const taken: Omit<LabelBox, 'id'>[] = controls
        ? [{ left: controls.offsetLeft, top: controls.offsetTop, width: controls.offsetWidth, height: controls.offsetHeight }]
        : [];
      const labels: (LabelBox & { x: number; y: number })[] = [];
      const label = (id: string, x: number, y: number, width: number, top: number) =>
        labels.push({ id, x, y, left: x - width / 2, top: y + top, width, height: 18 });
      for (const key of next) {
        const members = key.split('+').map(id => spots.get(id)!);
        const x = members.reduce((sum, spot) => sum + spot.x, 0) / members.length;
        const y = members.reduce((sum, spot) => sum + spot.y, 0) / members.length;
        const element = elementsRef.current.get(key);
        if (element) {
          element.style.transform = `translate(${x}px, ${y}px)`;
          // Nearer pins over farther ones
          element.style.zIndex = String(1000 - Math.round(Math.min(...members.map(spot => spot.distance)) * 10));
        }
        taken.push({ left: x - PIN_SIZE / 2, top: y - PIN_HEIGHT, width: PIN_SIZE, height: PIN_HEIGHT });
        const name = members.length === 1 ? places.find(place => place.id === key)!.name : '';
        if (name) label(`name:${key}`, x, y, name.length * 6.8 + 6, 5);
      }
      for (const { name, kind } of MAP_LABELS) {
        const spot = spots.get(name);
        const style = LABEL_STYLES[kind];
        if (spot?.onScreen && spot.distance > style.from && spot.distance < style.to) label(name, spot.x, spot.y, name.length * style.letter + 8, -9);
      }
      // Whole names only: none cut by the map's edge or by a panel
      const { top, right, bottom, left } = insetsRef.current;
      const whole = labels.filter(label => label.left > left && label.left + label.width < container.clientWidth - right
        && label.top > top && label.top + label.height < container.clientHeight - bottom);
      const fit = labelsThatFit(whole, taken);
      for (const [id, element] of elementsRef.current) {
        if (!id.startsWith('name:')) continue;
        element.style.opacity = fit.has(id) ? '1' : '0';
        element.style.pointerEvents = fit.has(id) ? 'auto' : 'none';
      }
      for (const { name } of MAP_LABELS) {
        const element = elementsRef.current.get(name);
        if (!element) continue;
        const spot = spots.get(name)!;
        element.style.opacity = fit.has(name) ? '1' : '0';
        element.style.transform = `translate(${spot.x}px, ${spot.y}px) translate(-50%, -50%)`;
      }
      if (heading !== undefined && needleRef.current) needleRef.current.style.transform = `rotate(${-heading}deg)`;
    };
    placeEverythingRef.current = placeEverything;
    scene.onFrame(placeEverything);
    scene.ready.then(() => {
      if (gone) return;
      pointsRef.current = new Map([
        ...places.map(place => [place.id, scene.pointAt(placeCenter(place))] as const),
        ...MAP_LABELS.map(label => [label.name, scene.pointAt(label)] as const),
      ]);
      placeEverything();
      setState('ready');
    }).catch((error: unknown) => {
      if (gone) return;
      console.error('Error loading the map:', error);
      setState('failed');
    });

    return () => {
      gone = true;
      sceneRef.current = null;
      placeEverythingRef.current = null;
      pointsRef.current = new Map();
      setGroups([]);
      setState('loading');
      scene.dispose();
    };
  }, [places]);

  useEffect(() => {
    insetsRef.current = insets;
    sceneRef.current?.setInsets(insets);
  }, [insets]);

  // Pins that just appeared get their positions before the browser paints them
  useLayoutEffect(() => {
    placeEverythingRef.current?.();
  }, [groups]);

  useEffect(() => {
    const place = places.find(({ id }) => id === selectedId);
    if (place && state === 'ready') sceneRef.current?.flyTo([placeCenter(place)]);
  }, [selectedId, state, places]);

  const keep = (id: string) => (element: HTMLElement | null) => {
    if (element) elementsRef.current.set(id, element);
    else elementsRef.current.delete(id);
  };

  return (
    <div className="absolute inset-0 overflow-hidden bg-mist">
      <div ref={containerRef} className="absolute inset-0 cursor-grab active:cursor-grabbing" />

      <div className={`pointer-events-none absolute inset-0 isolate overflow-hidden transition-opacity duration-1000 ${state === 'ready' ? 'opacity-100 delay-500' : 'opacity-0'}`}>
        {MAP_LABELS.map(({ name, kind }) => (
          <span key={name} ref={keep(name)} className={`absolute top-0 left-0 whitespace-nowrap opacity-0 transition-opacity duration-300 ${LABEL_STYLES[kind].className} ${LABEL_SHADOW}`}>
            {name}
          </span>
        ))}

        {groups.map(key => {
          const members = key.split('+').map(id => places.find(place => place.id === id)!);
          const single = members.length === 1;
          const highlighted = members.some(({ id }) => id === selectedId || id === hoveredId);
          const picture = pinPicture(members[0]);
          return (
            <div key={key} ref={keep(key)} className="absolute top-0 left-0">
              <button
                onClick={() => (single ? onSelect(key) : sceneRef.current?.flyTo(members.map(placeCenter)))}
                onMouseEnter={() => single && onHover(key)}
                onMouseLeave={() => onHover(null)}
                aria-label={single ? members[0].name : `${members.length} lugares: ${members.map(({ name }) => name).join(', ')}. Acercar`}
                title={single ? members[0].name : members.map(({ name }) => name).join(' · ')}
                className="group pointer-events-auto absolute bottom-0 left-0 z-10 flex w-[50px] origin-bottom -translate-x-1/2 animate-[pin-in_0.25s_ease-out] flex-col items-center"
              >
                <span
                  className={`relative block h-[50px] w-[50px] rounded-full border-[3px] bg-paper-deep shadow-[0_1px_3px_rgb(27_24_21/0.45),0_5px_16px_rgb(27_24_21/0.5)] transition-all duration-200 group-hover:scale-110 ${highlighted ? 'scale-110 border-clay' : 'border-paper'} ${single ? '' : 'outline-[2.5px] outline-offset-[1.5px] outline-paper/80 outline-solid'}`}
                >
                  {picture && <img src={picture} alt="" className="h-full w-full rounded-full object-cover" draggable={false} />}
                  {!single && (
                    <span className="absolute -top-2 -right-2 flex h-5.5 min-w-5.5 items-center justify-center rounded-full bg-clay px-1 text-xs font-semibold text-white">
                      {members.length}
                    </span>
                  )}
                </span>
                <span className={`relative h-3 w-[2.5px] shadow-[0_0_4px_rgb(27_24_21/0.45)] ${highlighted ? 'bg-clay' : 'bg-paper'}`} />
                <span className={`relative -mt-px h-2 w-2 rounded-full shadow-[0_0_5px_rgb(27_24_21/0.55)] ${highlighted ? 'bg-clay' : 'bg-paper'}`} />
              </button>
              {single && (
                // (the pin's button says the same to a keyboard or a screen reader)
                <span ref={keep(`name:${key}`)} aria-hidden="true" onClick={() => onSelect(key)} onMouseEnter={() => onHover(key)} onMouseLeave={() => onHover(null)} className={`absolute top-[5px] left-0 -translate-x-1/2 cursor-pointer text-[13px] font-semibold whitespace-nowrap text-white transition-opacity duration-300 ${LABEL_SHADOW} ${NAME_SHADE}`}>
                  {members[0].name}
                </span>
              )}
            </div>
          );
        })}
      </div>

      {state === 'loading' && (
        <p role="status" className="absolute top-1/3 right-0 left-0 text-center font-serif text-lg text-ink-soft italic md:top-1/2 md:left-[432px]">
          Cargando el mapa…
        </p>
      )}
      {state === 'failed' && (
        <p role="alert" className="absolute top-1/3 right-0 left-0 px-8 text-center font-serif text-lg text-ink-soft md:top-1/2 md:left-[432px]">
          No se pudo cargar el mapa. Los lugares siguen en la lista.
        </p>
      )}

      {state === 'ready' && (
        <div ref={controlsRef} className="glass absolute top-[max(0.75rem,env(safe-area-inset-top))] right-3 z-30 flex flex-col divide-y divide-white/10 overflow-hidden rounded-xl md:top-auto md:right-4 md:bottom-10">
          <MapButton label="Poner el norte arriba" onClick={() => sceneRef.current?.faceNorth()}>
            <svg ref={needleRef} viewBox="0 0 24 24" className="h-6 w-6" aria-hidden="true">
              <path d="M12 2.5 15.2 12H8.8z" fill="#e0643c" />
              <path d="M12 21.5 8.8 12h6.4z" fill="currentColor" opacity="0.75" />
            </svg>
          </MapButton>
          <div className="hidden divide-y divide-white/10 md:block">
            <MapButton label="Acercar" icon="plus" onClick={() => sceneRef.current?.zoom(0.6)} />
            <MapButton label="Alejar" icon="minus" onClick={() => sceneRef.current?.zoom(1 / 0.6)} />
          </div>
          <MapButton label="Ver toda la costa" icon="home" onClick={() => sceneRef.current?.flyHome()} />
        </div>
      )}
      <p className={`pointer-events-none absolute right-4 bottom-3 hidden text-right text-[11px] text-white/85 transition-opacity duration-1000 lg:block ${LABEL_SHADOW} ${state === 'ready' ? 'opacity-100 delay-1000' : 'opacity-0'}`}>
        Copernicus Sentinel-2 y DEM · ETOPO 2022 · © colaboradores de OpenStreetMap
      </p>
    </div>
  );
}

'use client';
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import Icon, { type IconName } from '@/components/ui/Icon';
import { passInput } from '@/map/passInput';
import { groupOverlapping, labelsThatFit, type LabelBox } from '@/map/pins';
import { MAP_LABELS, type LabelKind } from '@/map/region';
import { createRegionScene, type Covered, type Insets, type MapPoint, type RegionScene } from '@/map/regionScene';
import { pinPicture, placeCenter } from '@/utils/placeViews';
import type { PlaceWithScenes } from '@/data/places';

// Pins closer than this on the screen become one (pixels)
const GROUP_DISTANCE = 55;
// A pin: its round photo above the spot, on a short stem
const PIN_SIZE = 50;
const PIN_HEIGHT = 66;

// The names on the map: how they are written, how wide a letter comes out, from how close (km) and how far they show, and
// how far below their spot they stand (pixels: a town's under its dot, an island's on it)
const LABEL_STYLES: Record<LabelKind, { className: string; letter: number; from: number; to: number; drop: number }> = {
  town: { className: 'text-[12px] font-medium text-white/95', letter: 6.6, from: 0, to: 70, drop: 13 },
  island: { className: 'font-serif text-[14px] text-white/90 italic', letter: 6.4, from: 0, to: 80, drop: 0 },
  sea: { className: 'font-serif text-lg tracking-[0.18em] text-white/75 italic', letter: 12, from: 14, to: 400, drop: 0 },
};
// White names must read over pale sand as well as over the sea: a soft shadow close round the letters, and behind a place's
// name a blurred shade without an edge
const LABEL_SHADOW = '[text-shadow:0_0_2px_rgb(27_24_21/0.8),0_0_4px_rgb(27_24_21/0.7),0_1px_6px_rgb(27_24_21/0.6),0_0_12px_rgb(27_24_21/0.6)]';
const NAME_SHADE = "isolate before:absolute before:-inset-x-1.5 before:inset-y-0 before:-z-10 before:rounded-full before:bg-night/50 before:blur-[6px] before:content-['']";

/** Sets a style only if it isn't so already: Safari paints an element again for some that are set to what they were */
function put(element: HTMLElement, name: 'opacity' | 'pointer-events' | 'z-index' | '--dot', value: string) {
  if (element.style.getPropertyValue(name) !== value) element.style.setProperty(name, value);
}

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
  covered: Covered | null;
}

/** The relief map with a pin on every place. `places` must stay the same: the map is built once from them. */
export default function RegionMap({ places, selectedId, hoveredId, onSelect, onHover, insets, covered }: RegionMapProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  // The pins and names over it
  const overRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<RegionScene | null>(null);
  const pointsRef = useRef(new Map<string, MapPoint>());
  const elementsRef = useRef(new Map<string, HTMLElement>());
  const whaleRef = useRef<HTMLDivElement>(null);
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
    const stopPassing = passInput(overRef.current!, scene.canvas);
    let gone = false;

    // On whole pixels of the screen, where a layer that only moves stays sharp
    const pixels = window.devicePixelRatio || 1;
    const snap = (at: number) => Math.round(at * pixels) / pixels;
    let shownGroups = '';
    // What the pins and the names that show take up
    let covered: Omit<LabelBox, 'id'>[] = [];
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
      const feet: { x: number; y: number }[] = [];
      const labels: (LabelBox & { x: number; y: number })[] = [];
      const label = (id: string, x: number, y: number, width: number, top: number) =>
        labels.push({ id, x, y, left: x - width / 2, top: y + top, width, height: 18 });
      const pins = next.map(key => {
        const members = key.split('+').map(id => spots.get(id)!);
        return {
          key, single: members.length === 1,
          x: members.reduce((sum, spot) => sum + spot.x, 0) / members.length,
          y: members.reduce((sum, spot) => sum + spot.y, 0) / members.length,
          distance: Math.min(...members.map(spot => spot.distance)),
        };
      });
      // Nearer pins over farther ones: by their order, which seldom changes, as Safari paints a pin again when its number does
      [...pins].sort((a, b) => b.distance - a.distance).forEach(({ key }, rank) => {
        const element = elementsRef.current.get(key);
        if (element) put(element, 'z-index', String(rank + 1));
      });
      for (const { key, single, x, y } of pins) {
        const element = elementsRef.current.get(key);
        if (element) element.style.transform = `translate(${snap(x)}px, ${snap(y)}px)`;
        feet.push({ x, y });
        taken.push({ left: x - PIN_SIZE / 2, top: y - PIN_HEIGHT, width: PIN_SIZE, height: PIN_HEIGHT });
        const name = single ? places.find(place => place.id === key)!.name : '';
        if (name) label(`name:${key}`, x, y, name.length * 6.8 + 6, 5);
      }
      for (const { name, kind } of MAP_LABELS) {
        const spot = spots.get(name);
        const style = LABEL_STYLES[kind];
        if (spot?.onScreen && spot.distance > style.from && spot.distance < style.to) label(name, spot.x, spot.y + style.drop, name.length * style.letter + 8, -9);
      }
      // Whole names only: none cut by the map's edge or by a panel
      const { top, right, bottom, left } = insetsRef.current;
      const whole = labels.filter(label => label.left > left && label.left + label.width < container.clientWidth - right
        && label.top > top && label.top + label.height < container.clientHeight - bottom);
      const fit = labelsThatFit(whole, taken);
      for (const [id, element] of elementsRef.current) {
        if (!id.startsWith('name:')) continue;
        put(element, 'opacity', fit.has(id) ? '1' : '0');
        put(element, 'pointer-events', fit.has(id) ? 'auto' : 'none');
      }
      for (const { name, kind } of MAP_LABELS) {
        const element = elementsRef.current.get(name);
        if (!element) continue;
        const spot = spots.get(name)!;
        put(element, 'opacity', fit.has(name) ? '1' : '0');
        // A town's dot next to a pin's foot would look like a second foot
        if (kind === 'town') put(element, '--dot', feet.some(foot => Math.hypot(foot.x - spot.x, foot.y - spot.y) < 16) ? '0' : '1');
        element.style.transform = `translate(${snap(spot.x)}px, ${snap(spot.y + LABEL_STYLES[kind].drop)}px)`;
      }
      covered = [...taken, ...whole.filter(({ id }) => fit.has(id))];
      if (heading !== undefined && needleRef.current) needleRef.current.style.transform = `rotate(${-heading}deg)`;
    };
    placeEverythingRef.current = placeEverything;
    scene.onFrame(placeEverything);
    scene.onWhale(at => {
      const element = whaleRef.current;
      if (!element) return;
      // Where it would cover a pin or a name, the whale goes without its own
      const free = at && !covered.some(({ left, top, width, height }) => at.x + 38 > left && at.x - 38 < left + width && at.y + 20 > top && at.y < top + height);
      put(element, 'opacity', free ? '1' : '0');
      if (free) element.style.transform = `translate(${snap(at.x)}px, ${snap(at.y)}px)`;
    });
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
      stopPassing();
      scene.dispose();
    };
  }, [places]);

  useEffect(() => {
    insetsRef.current = insets;
    sceneRef.current?.setInsets(insets);
  }, [insets]);

  useEffect(() => {
    sceneRef.current?.setCovered(covered);
  }, [covered]);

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

      <div ref={overRef} className={`pointer-events-none absolute inset-0 isolate touch-none overflow-hidden transition-opacity duration-1000 ${state === 'ready' ? 'opacity-100 delay-500' : 'opacity-0'}`}>
        {/* Every name and pin is a layer of its own: the browser paints its shadows once and then only moves it. Painted
            again in every frame, they took Safari longer than the map itself */}
        {MAP_LABELS.map(({ name, kind }) => (
          <div key={name} ref={keep(name)} className="absolute top-0 left-0 opacity-0 transition-opacity duration-300 will-change-transform">
            <span className={`absolute -translate-x-1/2 -translate-y-1/2 whitespace-nowrap ${LABEL_STYLES[kind].className} ${LABEL_SHADOW} ${kind === 'town' ? `${NAME_SHADE} after:absolute after:-top-1.5 after:left-1/2 after:h-1.5 after:w-1.5 after:-translate-x-1/2 after:rounded-full after:bg-white/95 after:opacity-(--dot) after:shadow-[0_0_4px_rgb(27_24_21/0.7)] after:content-['']` : ''}`}>
              {name}
            </span>
          </div>
        ))}

        {/* A whale's: the one pointed at, or now and then one that is up to breathe */}
        <div ref={whaleRef} aria-hidden="true" className="absolute top-0 left-0 opacity-0 transition-opacity duration-700 will-change-transform">
          <span className={`absolute top-0 -translate-x-1/2 font-serif text-[13px] whitespace-nowrap text-white/90 italic ${LABEL_SHADOW}`}>Ballena fin</span>
        </div>

        {groups.map(key => {
          const members = key.split('+').map(id => places.find(place => place.id === id)!);
          const single = members.length === 1;
          const highlighted = members.some(({ id }) => id === selectedId || id === hoveredId);
          const picture = pinPicture(members[0]);
          return (
            <div key={key} ref={keep(key)} className="absolute top-0 left-0 will-change-transform">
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
            <svg ref={needleRef} viewBox="0 0 24 24" className="h-6 w-6 will-change-transform" aria-hidden="true">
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
        Copernicus Sentinel-2 y DEM · CBERS-4A © INPE · ETOPO 2022 · © colaboradores de OpenStreetMap
      </p>
    </div>
  );
}

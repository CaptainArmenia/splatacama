import Icon from '@/components/ui/Icon';
import { placePicture } from '@/utils/placeViews';
import type { PlaceWithScenes } from '@/data/places';

interface PlaceListProps {
  places: PlaceWithScenes[];
  hoveredId: string | null;
  onSelect: (id: string) => void;
  onHover: (id: string | null) => void;
}

/** The map's opening panel: every place, and where all this comes from */
export default function PlaceList({ places, hoveredId, onSelect, onHover }: PlaceListProps) {
  const scenes = places.reduce((sum, place) => sum + place.scenes.length, 0);
  return (
    <div className="px-3 pb-8 sm:px-4">
      <p className="hidden px-2 pb-5 text-[15px] leading-relaxed text-ink/85 select-text md:block">
        Pircas, majadas y aguadas de la costa del desierto de Atacama, reconstruidas en 3D y contadas por la comunidad
        changa. {places.length} lugares, {scenes} reconstrucciones.
      </p>
      <ul>
        {places.map(place => {
          const picture = placePicture(place);
          return (
            <li key={place.id} className="border-t border-ink/10 first:border-t-0">
              <button
                onClick={() => onSelect(place.id)}
                onMouseEnter={() => onHover(place.id)}
                onMouseLeave={() => onHover(null)}
                className={`group flex w-full items-center gap-4 rounded-lg p-2 text-left transition-colors ${hoveredId === place.id ? 'bg-paper-deep' : ''}`}
              >
                <span className="h-16 w-20 flex-shrink-0 overflow-hidden rounded-md bg-paper-deep">
                  {picture && <img src={picture} alt="" loading="lazy" className="h-full w-full object-cover" />}
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block font-serif text-lg leading-tight font-medium">{place.name}</span>
                  <span className="mt-1 block truncate text-[13px] text-ink-soft">{place.kind} · {place.locality}</span>
                </span>
                <Icon name="next" className="h-4 w-4 text-ink-soft transition-transform group-hover:translate-x-0.5 group-hover:text-clay" />
              </button>
            </li>
          );
        })}
      </ul>

      <footer className="mt-8 space-y-3 border-t border-ink/10 px-2 pt-5 text-[13px] leading-relaxed text-ink-soft select-text">
        <p>
          Los relatos, las descripciones y las fotografías son del registro de sitios patrimoniales del proyecto FONPAT
          2026-133183, «Plataforma para la apreciación virtual del patrimonio chango».
        </p>
        <p>
          Mapa: contiene datos Copernicus Sentinel modificados (2026); de cerca, imágenes CBERS-4A © INPE, Brasil (2022 a
          2026), modificadas, con licencia <a href="https://creativecommons.org/licenses/by/4.0/deed.es" target="_blank" rel="noopener noreferrer" className="underline hover:text-clay">CC BY 4.0</a>;
          Copernicus DEM © DLR e.V., © Airbus; ETOPO 2022 (NOAA); nombres © colaboradores de <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer" className="underline hover:text-clay">OpenStreetMap</a>.
          El relieve está exagerado 1,5 veces.
        </p>
      </footer>
    </div>
  );
}

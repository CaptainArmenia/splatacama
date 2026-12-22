import Icon from '@/components/ui/Icon';
import type { PanoMode as PanoViewMode } from '@/utils/panoView';

// The site's 360 degree photo: not in use, or the camera at its viewpoint showing the photo, the photo with depth
// or the scene
export type PanoMode = 'off' | PanoViewMode;

const MODES: { mode: PanoViewMode; label: string; title?: string }[] = [
  { mode: 'photo', label: 'Foto 360°' },
  { mode: 'relief', label: 'Foto 3D', title: 'La foto con relieve: su profundidad, estimada por un modelo, deja moverse un poco dentro de ella' },
  { mode: 'scene', label: 'Escena 3D' },
];

interface PanoBarProps {
  mode: PanoMode;
  onModeChange: (mode: PanoMode) => void;
  // The photo has a depth map, for "Foto 3D"
  hasDepth: boolean;
  loading: boolean;
  failed: boolean;
  depthColours: boolean;
  onDepthColoursChange: (on: boolean) => void;
}

/** At the 360 degree photo's viewpoint: switches between the photo and the scene seen from there, and leaves it */
export default function PanoBar({ mode, onModeChange, hasDepth, loading, failed, depthColours, onDepthColoursChange }: PanoBarProps) {
  return (
    <div className="absolute bottom-[calc(var(--card)+1.5rem+env(safe-area-inset-bottom))] left-3 z-20 flex flex-col items-start gap-2 md:left-1/2 md:-translate-x-1/2 md:items-center xl:bottom-4">
      {(loading || failed) && (
        <span className="glass rounded-full px-3 py-1.5 text-xs" role="status">
          {failed ? 'No se pudo cargar la foto 360°' : 'Cargando foto 360°…'}
        </span>
      )}
      {mode === 'relief' && !loading && !failed && (
        <button
          onClick={() => onDepthColoursChange(!depthColours)}
          aria-pressed={depthColours}
          className={`glass flex items-center gap-2 rounded-full px-3 py-1.5 text-xs transition-colors hover:bg-clay ${depthColours ? 'bg-clay' : ''}`}
          title="Colores según la distancia: rojo lo cercano, azul lo lejano"
        >
          <span className="h-2.5 w-6 rounded-full bg-gradient-to-r from-red-600 via-yellow-300 to-blue-600" aria-hidden="true" />
          Mapa de profundidad
        </button>
      )}
      {mode !== 'photo' && !loading && (
        <span className="hidden text-xs text-white [text-shadow:0_1px_4px_rgb(27_24_21/0.9)] md:block">
          Arrastra para mirar. Rueda o teclas W A S D para moverte
        </span>
      )}
      <div className="glass flex items-center gap-1 rounded-full p-1 text-sm font-medium shadow-lg">
        {MODES.filter(item => item.mode !== 'relief' || hasDepth).map(item => (
          <button
            key={item.mode}
            onClick={() => onModeChange(item.mode)}
            aria-pressed={mode === item.mode}
            className={`rounded-full px-3 py-1.5 whitespace-nowrap transition-colors ${mode === item.mode ? 'bg-clay' : 'hover:bg-white/10'}`}
            title={item.title}
          >
            {item.label}
          </button>
        ))}
        <button
          onClick={() => onModeChange('off')}
          className="rounded-full p-1.5 text-white/75 transition-colors hover:bg-white/10 hover:text-white"
          title="Salir del punto de vista de la foto"
          aria-label="Salir del punto de vista de la foto"
        >
          <Icon name="close" className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
}

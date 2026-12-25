'use client';
import { useEffect, useRef, useState } from 'react';
import Icon from '@/components/ui/Icon';
import PanelToggle from './PanelToggle';
import type { GraphicsSettings } from '@/utils/graphicsSettings';
import { isHeadsetBrowser } from '@/utils/vrWalk';

type Props = {
  night: boolean;
  onNightChange: (on: boolean) => void;
  // Hours after midnight of today; past 24 is tomorrow morning
  hour: number;
  onHourChange: (hour: number) => void;
  fog: boolean;
  onFogChange: (on: boolean) => void;
  graphics: GraphicsSettings;
  onGraphicsChange: (change: Partial<GraphicsSettings>) => void;
  // The sky and the light are the photos' own: nothing to set about clouds and haze
  photoSky?: boolean;
  // The photos' camera positions drawn in the scene; undefined at a site without them
  photoPoses?: boolean;
  onPhotoPosesChange: (on: boolean) => void;
};

const formatHour = (hour: number) => {
  const minutes = Math.round(hour * 60) % (24 * 60);
  return `${String(Math.floor(minutes / 60)).padStart(2, '0')}:${String(minutes % 60).padStart(2, '0')}`;
};

/** The scene's "Efectos" button and the panel it opens (see src/effects/sceneEffects.ts) */
export default function SceneEffectsPanel(props: Props) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  // A click anywhere else closes the panel
  useEffect(() => {
    if (!open) return;
    const close = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    window.addEventListener('pointerdown', close);
    return () => window.removeEventListener('pointerdown', close);
  }, [open]);

  return (
    <div ref={rootRef} className="relative">
      <button
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        className={`glass flex h-10 items-center gap-2 rounded-full px-3.5 text-sm font-medium transition-colors hover:bg-clay ${open ? 'bg-clay' : ''}`}
      >
        <Icon name="sparkles" />
        Efectos
      </button>

      {open && (
        <div className="glass absolute right-0 mt-2 max-h-[calc(100dvh-6rem)] w-80 max-w-[calc(100vw-1.5rem)] space-y-1 overflow-y-auto rounded-xl p-2 shadow-xl max-md:-right-12">
          <PanelToggle
            label="Noche"
            description="Las estrellas y la Vía Láctea reales sobre este lugar, a la hora elegida."
            on={props.night}
            onChange={props.onNightChange}
          />
          {props.night && (
            <label className="flex items-center gap-2 px-2 pb-1 text-xs text-white/75">
              Hora
              <input
                type="range"
                min={19}
                max={29}
                step={0.25}
                value={props.hour}
                onChange={(event) => props.onHourChange(Number(event.target.value))}
                className="flex-1 accent-clay"
              />
              <output className="w-10 text-right font-mono text-white">{formatHour(props.hour)}</output>
            </label>
          )}
          <PanelToggle
            label="Camanchaca"
            description="La niebla costera que entra desde el Pacífico."
            on={props.fog}
            onChange={props.onFogChange}
          />

          {props.photoPoses !== undefined && (
            <PanelToggle
              label="Cámaras de las fotos"
              description="Dónde estaba y hacia dónde miraba el dron en cada foto con la que se reconstruyó este lugar."
              on={props.photoPoses}
              onChange={props.onPhotoPosesChange}
            />
          )}

          <div className="mt-2 border-t border-white/15 px-2 pt-3 text-xs font-medium text-white/65">
            Gráficos
          </div>
          {!isHeadsetBrowser() && !props.photoSky && (
            <PanelToggle
              label="Calidad alta"
              description="Para computadores: nubes con volumen iluminadas por el sol, y su sombra pasando sobre el sitio."
              on={props.graphics.quality}
              onChange={(on) => props.onGraphicsChange({ quality: on })}
            />
          )}
          {!props.photoSky && (
            <>
              <PanelToggle
                label="Nubes"
                description="Nubes que pasan con el viento, su sombra sobre los cerros y su reflejo en el mar."
                on={props.graphics.clouds}
                onChange={(on) => props.onGraphicsChange({ clouds: on })}
              />
              <PanelToggle
                label="Luz atmosférica"
                description="El sol en el cielo y la bruma más clara y cálida hacia él."
                on={props.graphics.atmosphere}
                onChange={(on) => props.onGraphicsChange({ atmosphere: on })}
              />
              <PanelToggle
                label="Bruma costera"
                description="Una camanchaca muy tenue: jirones que pasan con el viento y bancos de bruma baja sobre el mar."
                on={props.graphics.mist}
                onChange={(on) => props.onGraphicsChange({ mist: on })}
              />
            </>
          )}
          <PanelToggle
            label="Aves marinas"
            description="Gaviotas que planean en círculos y una fila de pelícanos a lo largo de la costa."
            on={props.graphics.birds}
            onChange={(on) => props.onGraphicsChange({ birds: on })}
          />
        </div>
      )}
    </div>
  );
}

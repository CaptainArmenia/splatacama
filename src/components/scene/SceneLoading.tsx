import Icon from '@/components/ui/Icon';

export type LoadProgress = { stage: 'downloading' | 'processing'; percent: number };

/** Over a scene while it downloads and gets ready */
export function SceneLoading({ progress: { stage, percent } }: { progress: LoadProgress }) {
  return (
    <div className="pointer-events-none absolute inset-0 z-20 flex items-center justify-center" role="status" aria-live="polite">
      <div className="glass w-72 max-w-[80vw] rounded-xl px-5 py-4 shadow-xl">
        <p className="flex items-baseline justify-between text-sm font-medium">
          {stage === 'downloading' ? 'Descargando la escena' : 'Preparando la escena'}
          {stage === 'downloading' && <span className="font-mono text-xs text-white/70">{percent}%</span>}
        </p>
        <div className="mt-3 h-1 w-full overflow-hidden rounded-full bg-white/20">
          <div
            className={`h-full rounded-full bg-[#d9693f] transition-[width] duration-200 ${stage === 'processing' ? 'animate-pulse' : ''}`}
            style={{ width: `${percent}%` }}
          />
        </div>
      </div>
    </div>
  );
}

/** When a scene couldn't be loaded */
export function SceneError({ message }: { message: string }) {
  return (
    <div className="absolute inset-0 z-20 flex items-center justify-center bg-night/60 p-6" role="alert">
      <div className="max-w-sm rounded-2xl bg-paper p-6 text-ink shadow-xl">
        <h2 className="flex items-center gap-2 font-serif text-xl font-medium">
          <Icon name="alert" className="h-6 w-6 text-clay" />
          No se pudo cargar la escena
        </h2>
        <p className="mt-3 text-sm leading-relaxed text-ink-soft select-text">{message}</p>
        <button onClick={() => window.location.reload()} className="mt-5 w-full rounded-full bg-clay px-4 py-2.5 text-sm font-medium text-white transition-colors hover:bg-clay-deep">
          Intentar de nuevo
        </button>
      </div>
    </div>
  );
}

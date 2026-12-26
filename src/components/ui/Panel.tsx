'use client';
import { useEffect, useRef, useState, type PointerEvent, type ReactNode } from 'react';

// On a phone the panel is a sheet at the bottom: a strip, half the screen, or nearly all of it
export type SheetSize = 'peek' | 'half' | 'full';

export const PANEL_WIDTH = 416;
export const PANEL_MARGIN = 16;
// Wide enough for the panel to stand beside the map or the scene (Tailwind's md)
export const WIDE_SCREEN = '(min-width: 768px)';

const PEEK = 104;
export const sheetHeight = (size: SheetSize, screen: number) =>
  Math.round(size === 'peek' ? PEEK : size === 'half' ? screen * 0.5 : screen - 48);

interface PanelProps {
  label: string;
  size: SheetSize;
  onSizeChange: (size: SheetSize) => void;
  // A finger or the mouse went down on it: it may be about to move
  onTouch?: () => void;
  // Stays in place while the rest scrolls; on a phone, dragging it changes the sheet's size
  header?: ReactNode;
  // The scroll goes back to the top when this changes
  contentKey?: string;
  children: ReactNode;
}

/** The paper panel: beside the map or the scene on a computer, a sheet at the bottom on a phone */
export default function Panel({ label, size, onSizeChange, onTouch, header, contentKey, children }: PanelProps) {
  const panelRef = useRef<HTMLElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const [dragHeight, setDragHeight] = useState<number | null>(null);
  // The browser ends a drag with a click on whatever is under it, which isn't one
  const dragged = useRef(false);

  useEffect(() => {
    scrollRef.current?.scrollTo(0, 0);
  }, [contentKey]);

  // A press beside the panel lets go of the text selected in it. The browser leaves it selected, since nothing there can be
  useEffect(() => {
    const letGo = (event: globalThis.PointerEvent) => {
      if (!panelRef.current?.contains(event.target as Node)) window.getSelection()?.removeAllRanges();
    };
    document.addEventListener('pointerdown', letGo, true);
    return () => document.removeEventListener('pointerdown', letGo, true);
  }, []);

  // Pulls the sheet up or down by its header. The window follows the pointer: it leaves the header at once.
  const startDrag = (event: PointerEvent<HTMLDivElement>) => {
    dragged.current = false;
    if (window.matchMedia(WIDE_SCREEN).matches) return;
    const { clientY: start, pointerId } = event;
    const screen = window.innerHeight;
    const from = sheetHeight(size, screen);
    let now = from;
    const move = (moved: globalThis.PointerEvent) => {
      if (moved.pointerId !== pointerId) return;
      const up = start - moved.clientY;
      if (!dragged.current && Math.abs(up) < 6) return;
      dragged.current = true;
      now = Math.min(Math.max(from + up, PEEK), sheetHeight('full', screen));
      setDragHeight(now);
    };
    const end = (ended: globalThis.PointerEvent) => {
      if (ended.pointerId !== pointerId) return;
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', end);
      window.removeEventListener('pointercancel', end);
      setDragHeight(null);
      if (!dragged.current) return;
      const sizes = (['peek', 'half', 'full'] as const).map(name => ({ name, height: sheetHeight(name, screen) }));
      // A clear pull goes to the next size that way, a short one to the nearest
      const toward = sizes.filter(({ height }) => (now > from ? height > from : height < from));
      const pool = Math.abs(now - from) > 50 && toward.length ? toward : sizes;
      onSizeChange(pool.reduce((best, next) => (Math.abs(next.height - now) < Math.abs(best.height - now) ? next : best)).name);
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', end);
    window.addEventListener('pointercancel', end);
  };

  const height = { peek: `${PEEK}px`, half: '50dvh', full: 'calc(100dvh - 48px)' }[size];
  return (
    <section
      ref={panelRef}
      aria-label={label}
      onPointerDownCapture={onTouch}
      className={`absolute inset-x-0 bottom-0 z-40 flex h-(--sheet) flex-col overflow-hidden rounded-t-2xl bg-paper text-ink shadow-[0_-8px_30px_rgb(27_24_21/0.25)] md:inset-x-auto md:top-4 md:bottom-4 md:left-4 md:h-auto md:w-[416px] md:rounded-2xl md:shadow-[0_12px_40px_rgb(27_24_21/0.28)] ${dragHeight === null ? 'transition-[height] duration-300 ease-out' : ''}`}
      style={{ '--sheet': dragHeight === null ? height : `${dragHeight}px` } as React.CSSProperties}
    >
      <div
        className="flex-shrink-0 touch-none md:touch-auto"
        onPointerDown={startDrag}
        onClickCapture={event => {
          if (!dragged.current) return;
          event.preventDefault();
          event.stopPropagation();
        }}
      >
        <button
          className="flex w-full justify-center pt-2.5 pb-1.5 md:hidden"
          onClick={() => onSizeChange(size === 'full' ? 'half' : size === 'half' ? 'full' : 'half')}
          aria-label={size === 'full' ? 'Achicar el panel' : 'Agrandar el panel'}
        >
          <span className="h-1 w-10 rounded-full bg-ink/25" />
        </button>
        {header}
      </div>
      <div ref={scrollRef} className="paper-scroll min-h-0 flex-1 overflow-y-auto overscroll-contain pb-[env(safe-area-inset-bottom)]">
        {children}
      </div>
    </section>
  );
}

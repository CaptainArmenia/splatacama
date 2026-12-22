const PATHS = {
  back: 'M15 5l-7 7 7 7',
  next: 'M9 5l7 7-7 7',
  close: 'M6 6l12 12M18 6L6 18',
  arrow: 'M5 12h14M13 6l6 6-6 6',
  plus: 'M12 5v14M5 12h14',
  minus: 'M5 12h14',
  // The whole coast again, or the scene's first view
  home: 'M4 11.5 12 4l8 7.5M6.5 9.5V20h11V9.5',
  reset: 'M4 4v5h5M20 20v-5h-5M5.6 15a7 7 0 0 0 12.8 1.5M18.4 9A7 7 0 0 0 5.6 7.5',
  map: 'M9 4 3.5 6v14L9 18l6 2 5.5-2V4L15 6 9 4zM9 4v14M15 6v14',
  book: 'M12 6.5C10 5 7 4.5 4 5v13.5c3-.5 6 0 8 1.5 2-1.5 5-2 8-1.5V5c-3-.5-6 0-8 1.5zM12 6.5V20',
  cube: 'M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3zM4 7.5l8 4.5 8-4.5M12 12v9',
  sphere: 'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM3 12c2.5 2 5.5 3 9 3s6.5-1 9-3M12 3c-2 2.5-3 5.5-3 9s1 6.5 3 9',
  headset: 'M3 9a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v6a2 2 0 0 1-2 2h-4l-2-3h-2l-2 3H5a2 2 0 0 1-2-2V9z',
  sparkles: 'M9.8 15.9 9 18.8l-.8-2.9a4.5 4.5 0 0 0-3.1-3.1L2.3 12l2.8-.8a4.5 4.5 0 0 0 3.1-3.1L9 5.3l.8 2.8a4.5 4.5 0 0 0 3.1 3.1l2.9.8-2.9.8a4.5 4.5 0 0 0-3.1 3.1zM18.3 8.7 18 9.8l-.3-1.1a3.4 3.4 0 0 0-2.4-2.4L14.3 6l1-.3a3.4 3.4 0 0 0 2.4-2.4L18 2.3l.3 1a3.4 3.4 0 0 0 2.4 2.4l1 .3-1 .3a3.4 3.4 0 0 0-2.4 2.4z',
  sound: 'M19.1 5.6a9 9 0 0 1 0 12.8M16.5 8.3a5.3 5.3 0 0 1 0 7.4M6.8 8.3l4.7-4.8a.8.8 0 0 1 1.3.6v15.8a.8.8 0 0 1-1.3.6l-4.7-4.8H4.5c-.9 0-1.7-.5-1.9-1.3a9 9 0 0 1 0-4.8c.2-.8 1-1.3 1.9-1.3h2.3z',
  silent: 'M17.3 9.8l4.5 4.5M21.8 9.8l-4.5 4.5M6.8 8.3l4.7-4.8a.8.8 0 0 1 1.3.6v15.8a.8.8 0 0 1-1.3.6l-4.7-4.8H4.5c-.9 0-1.7-.5-1.9-1.3a9 9 0 0 1 0-4.8c.2-.8 1-1.3 1.9-1.3h2.3z',
  alert: 'M12 8v4.5M12 16h.01M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18z',
} as const;

export type IconName = keyof typeof PATHS;

/** A line icon, sized and coloured by its text (decorative: the button around it says what it does) */
export default function Icon({ name, className = 'h-5 w-5' }: { name: IconName; className?: string }) {
  return (
    <svg xmlns="http://www.w3.org/2000/svg" className={`flex-shrink-0 ${className}`} fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={PATHS[name]} />
    </svg>
  );
}

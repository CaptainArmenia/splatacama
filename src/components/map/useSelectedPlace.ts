'use client';
import { useCallback, useSyncExternalStore } from 'react';

// The open place is kept in the address (/?lugar=el-aguilucho), so it can be shared, and the browser's back button
// returns to the list
const PARAMETER = 'lugar';
const CHANGE = 'splatacama:lugar';

export const placeHref = (id: string) => `/?${PARAMETER}=${id}`;

function subscribe(listener: () => void) {
  window.addEventListener('popstate', listener);
  window.addEventListener(CHANGE, listener);
  return () => {
    window.removeEventListener('popstate', listener);
    window.removeEventListener(CHANGE, listener);
  };
}

export function useSelectedPlace(ids: string[]): [string | null, (id: string | null) => void] {
  const asked = useSyncExternalStore(subscribe, () => new URLSearchParams(window.location.search).get(PARAMETER), () => null);
  const select = useCallback((id: string | null) => {
    window.history.pushState(null, '', id ? placeHref(id) : '/');
    window.dispatchEvent(new Event(CHANGE));
  }, []);
  return [asked && ids.includes(asked) ? asked : null, select];
}

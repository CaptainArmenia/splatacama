import landmarkData from './landmarks.json';
import type { Site } from '@/types/site';

// Leaves out the sites marked `localOnly` in landmarks.json when `hide` is set
export function visibleSites(all: Site[], hide: boolean): Site[] {
  return hide ? all.filter(site => !site.localOnly) : all;
}

// The sites the map and the scene pages show. The deployed site leaves out the `localOnly` ones, so they have no pin
// and their scene pages return a 404; a build on a developer's machine shows them all. next.config.js sets the flag
// on Vercel's builds.
export const sites: Site[] = visibleSites(landmarkData, process.env.NEXT_PUBLIC_HIDE_LOCAL_ONLY_SITES === '1');

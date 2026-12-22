import placeData from './places.json';
import { sites } from './sites';
import type { Place, Site } from '@/types/site';

// What the pages need of each of a place's reconstructions
export interface PlaceScene extends Pick<Site, 'id' | 'lat' | 'lng' | 'description' | 'previewUrl' | 'thumbnailUrl'> {
  label?: string;
}

export interface PlaceWithScenes extends Omit<Place, 'scenes'> {
  scenes: PlaceScene[];
}

/** The places with their reconstructions' details, without the scenes (and places) this build doesn't show */
export function joinScenes(places: Place[], shown: Site[]): PlaceWithScenes[] {
  return places
    .map(place => ({
      ...place,
      scenes: place.scenes.flatMap(({ id, label }) => {
        const site = shown.find(candidate => candidate.id === id);
        if (!site) return [];
        const { lat, lng, description, previewUrl, thumbnailUrl } = site;
        return [{ id, label, lat, lng, description, previewUrl, thumbnailUrl }];
      }),
    }))
    .filter(place => place.scenes.length > 0);
}

// For server components: they hand the pages' client parts only what they show
export const places: PlaceWithScenes[] = joinScenes(placeData, sites);

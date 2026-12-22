import type { PlaceWithScenes } from '@/data/places';
import type { LatLng } from '@/map/region';
import { assetUrl, photoUrl } from './assetUrl';

/** The middle of a place's reconstructions */
export function placeCenter({ scenes }: PlaceWithScenes): LatLng {
  return {
    lat: scenes.reduce((sum, scene) => sum + scene.lat, 0) / scenes.length,
    lng: scenes.reduce((sum, scene) => sum + scene.lng, 0) / scenes.length,
  };
}

/** A place's picture for the list: its first survey photo, or its reconstruction's */
export function placePicture(place: PlaceWithScenes): string | undefined {
  return place.photos.length ? photoUrl(place.photos[0].file, 'small') : pinPicture(place);
}

/** The one for its pin, where a small square is enough */
export function pinPicture({ scenes }: PlaceWithScenes): string | undefined {
  const picture = scenes[0].thumbnailUrl ?? scenes[0].previewUrl;
  return picture && assetUrl(picture);
}

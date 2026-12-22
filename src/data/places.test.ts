import { describe, expect, it } from 'vitest';
import landmarks from './landmarks.json';
import placeData from './places.json';
import { joinScenes } from './places';
import type { Place, Site } from '@/types/site';

const places: Place[] = placeData;
const sites: Site[] = landmarks;

describe('places.json', () => {
  it('has unique ids that are safe in a URL', () => {
    const ids = places.map(place => place.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const id of ids) expect(id).toMatch(/^[a-z0-9-]+$/);
  });

  it('gives every reconstruction one place', () => {
    const scenes = places.flatMap(place => place.scenes.map(scene => scene.id));
    expect([...scenes].sort()).toEqual(sites.map(site => site.id).sort());
  });

  it.each(places.map(place => [place.id, place] as const))('%s has its story, sources and photos', (_, place) => {
    for (const text of [place.name, place.kind, place.locality, place.summary]) expect(text.trim()).not.toBe('');
    expect(place.memory.length).toBeGreaterThan(0);
    expect(place.sources.length).toBeGreaterThan(0);
    // Several reconstructions need names to tell them apart
    if (place.scenes.length > 1) {
      const labels = place.scenes.map(scene => scene.label);
      expect(labels.every(Boolean)).toBe(true);
      expect(new Set(labels).size).toBe(labels.length);
    }
    for (const photo of place.photos) {
      expect(photo.file).toMatch(/^[\w-]+$/);
      expect(photo.width).toBeGreaterThan(0);
      expect(photo.height).toBeGreaterThan(0);
      expect(photo.caption.trim()).not.toBe('');
    }
  });

  it('keeps the forms\' notes for the researchers out', () => {
    expect(JSON.stringify(places)).not.toMatch(/registro requerido|priorizar|ficha unificada|por verificar/i);
  });
});

describe('joinScenes', () => {
  it('leaves out the scenes a build hides, and places left without any', () => {
    const [first] = places.filter(place => place.scenes.length > 1);
    const shown = sites.filter(site => site.id === first.scenes[0].id);
    const joined = joinScenes(places, shown);
    expect(joined.map(place => place.id)).toEqual([first.id]);
    expect(joined[0].scenes).toHaveLength(1);
    expect(joined[0].scenes[0].lat).toBe(shown[0].lat);
  });
});

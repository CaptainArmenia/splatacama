import type { Metadata } from 'next';
import { notFound } from 'next/navigation';
import GSplatViewer from '@/components/scene/GSplatViewer';
import ScenePlace from '@/components/scene/ScenePlace';
import { places } from '@/data/places';
import { sites } from '@/data/sites';
import soundscapes from '@/data/soundscapes.json';
import windTurbines from '@/data/windTurbines.json';
import type { Soundscape } from '@/sound/soundscape';
import type { SceneTurbines } from '@/types/site';
import { assetUrl } from '@/utils/assetUrl';

type Props = { params: Promise<{ id: string }> };

const findPlace = (id: string) => places.find(place => place.scenes.some(scene => scene.id === id));

// The site list is static, so every scene page can be built ahead of time (the deployed site's list leaves out the
// sites marked localOnly: see src/data/sites.ts)
export function generateStaticParams() {
  return sites.map(({ id }) => ({ id }));
}

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const { id } = await params;
  const place = findPlace(id);
  const scene = place?.scenes.find(candidate => candidate.id === id);
  if (!place || !scene) return {};
  const title = scene.label && scene.label !== place.name ? `${place.name}, ${scene.label}` : place.name;
  return {
    title,
    description: place.summary,
    openGraph: {
      title, description: place.summary, locale: 'es_CL', type: 'article',
      ...(scene.previewUrl ? { images: [assetUrl(scene.previewUrl)] } : {}),
    },
  };
}

export default async function ScenePage({ params }: Props) {
  const { id } = await params;
  const site = sites.find(candidate => candidate.id === id);
  if (!site) notFound();
  const place = findPlace(id);
  const turbines = (windTurbines as Record<string, SceneTurbines>)[id];
  const soundscape = (soundscapes as unknown as Record<string, Soundscape>)[id];

  return (
    // --card: how tall the place's card is, for what stands above it on a phone
    <main
      className="fixed inset-0 overflow-hidden select-none"
      style={{ '--card': place && place.scenes.length > 1 ? '7.75rem' : '4.5rem' } as React.CSSProperties}
    >
      <GSplatViewer site={site} turbines={turbines} soundscape={soundscape} />
      {place && <ScenePlace place={place} sceneId={id} />}
    </main>
  );
}

import type { ReactNode } from 'react';
import Link from 'next/link';
import Icon from '@/components/ui/Icon';
import PhotoGallery from './PhotoGallery';
import { assetUrl } from '@/utils/assetUrl';
import type { PlaceScene, PlaceWithScenes } from '@/data/places';
import type { MemoryBlock } from '@/types/site';

/** One of a place's reconstructions, as a card that opens its scene */
function SceneCard({ scene, name, here, wide }: { scene: PlaceScene; name: string; here: boolean; wide: boolean }) {
  const title = scene.label ?? 'Explorar en 3D';
  const picture = (
    <>
      {scene.previewUrl && (
        <img src={assetUrl(scene.previewUrl)} alt="" className="absolute inset-0 h-full w-full object-cover transition-transform duration-500 group-hover:scale-[1.03]" />
      )}
      <span className="absolute inset-0 bg-gradient-to-t from-night/85 via-night/15 to-transparent" />
      <span className="absolute inset-x-0 bottom-0 flex items-center gap-2 p-3 text-sm font-medium">
        <Icon name="cube" className="h-4.5 w-4.5" />
        <span className="min-w-0 flex-1 truncate">{title}</span>
        {!here && <Icon name="arrow" className="h-4.5 w-4.5 transition-transform group-hover:translate-x-0.5" />}
      </span>
      {here && <span className="absolute top-2 left-2 rounded-full bg-paper px-2 py-0.5 text-xs font-medium text-ink">Estás aquí</span>}
    </>
  );
  const shape = `group relative block overflow-hidden rounded-lg bg-night text-white select-none ${wide ? 'col-span-full aspect-[16/9]' : 'aspect-[4/3]'}`;
  if (here) return <div className={`${shape} ring-2 ring-clay ring-offset-2 ring-offset-paper`} aria-current="page">{picture}</div>;
  return (
    <Link href={`/scene/${scene.id}`} className={shape} aria-label={`Explorar en 3D: ${scene.label ? `${name}, ${scene.label}` : name}`}>
      {picture}
    </Link>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section>
      <h2 className="mb-3 flex items-center gap-3 text-xs font-semibold tracking-[0.12em] text-clay uppercase after:h-px after:flex-1 after:bg-clay/25">
        {title}
      </h2>
      <div className="space-y-4 text-[15px] leading-relaxed text-ink/90">{children}</div>
    </section>
  );
}

/** Someone's own words */
function Testimony({ block }: { block: Extract<MemoryBlock, { quote: string }> }) {
  return (
    <figure className="relative pl-7">
      <span className="absolute -top-1 left-0 font-serif text-5xl leading-none text-clay select-none" aria-hidden="true">“</span>
      <blockquote className="font-serif text-lg leading-[1.5] text-ink">{block.quote}</blockquote>
      <figcaption className="mt-2 text-sm text-ink-soft">
        <span className="font-medium text-ink">{block.by ?? 'Relato oral'}</span>
        {block.when && <>, {block.when}</>}
        {block.note && <span className="block">{block.note}</span>}
      </figcaption>
    </figure>
  );
}

/**
 * A place's story from the heritage survey, on the map and beside its scenes: what it is, its reconstructions and
 * photos, what the community remembers of it, and where that was recorded.
 */
export default function PlaceStory({ place, currentScene }: { place: PlaceWithScenes; currentScene?: string }) {
  const only = place.scenes.length === 1;
  const facts = [place.kind, place.construction, place.locality].filter(Boolean);
  const current = place.scenes.find(scene => scene.id === currentScene);
  const described = current ? [current] : place.scenes;

  return (
    <article className="space-y-8 px-5 pt-1 pb-8 select-text sm:px-6">
      <header>
        <h1 className="font-serif text-[2rem] leading-[1.1] font-medium text-balance">{place.name}</h1>
        {place.otherNames && <p className="mt-1.5 font-serif text-base text-ink-soft italic">{place.otherNames}</p>}
        <p className="mt-3 text-sm text-ink-soft">{facts.join(' · ')}</p>
      </header>

      {/* Beside its own scene, a place with a single one has nowhere else to go */}
      {!(only && current) && (
        <div className="grid grid-cols-2 gap-3">
          {place.scenes.map((scene, i) => (
            // An odd one out takes the whole width
            <SceneCard key={scene.id} scene={scene} name={place.name} here={scene.id === currentScene} wide={i === 0 && place.scenes.length % 2 === 1} />
          ))}
        </div>
      )}

      <p className="font-serif text-xl leading-snug text-pretty">{place.summary}</p>

      {place.photos.length > 0 && <PhotoGallery photos={place.photos} placeName={place.name} />}

      <Section title="Memoria">
        {place.memory.map((block, i) => ('quote' in block ? <Testimony key={i} block={block} /> : <p key={i}>{block.text}</p>))}
      </Section>
      {place.use && <Section title="Usos"><p>{place.use}</p></Section>}
      {place.meaning && <Section title="Lo que significa"><p>{place.meaning}</p></Section>}
      {place.archaeology && <Section title="Arqueología"><p>{place.archaeology}</p></Section>}
      {(place.state || place.notes) && (
        <Section title="Estado actual">
          {place.state && <p>{place.state}</p>}
          {place.notes && <p>{place.notes}</p>}
        </Section>
      )}
      <Section title={only || current ? 'La reconstrucción' : 'Las reconstrucciones'}>
        {described.map(scene => (
          <p key={scene.id}>
            {scene.label && <strong className="font-medium text-ink">{scene.label}. </strong>}
            {scene.description}
          </p>
        ))}
      </Section>
      <Section title="Fuentes">
        <ul className="space-y-2 text-[13px] leading-normal text-ink-soft">
          {place.sources.map(source => <li key={source}>{source}</li>)}
        </ul>
      </Section>
    </article>
  );
}

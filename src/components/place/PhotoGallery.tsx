'use client';
import { useEffect, useRef, useState } from 'react';
import Icon from '@/components/ui/Icon';
import { photoUrl } from '@/utils/assetUrl';
import type { PlacePhoto } from '@/types/site';

/** A place's photos in its story: small, and full screen with their captions when one is opened */
export default function PhotoGallery({ photos, placeName }: { photos: PlacePhoto[]; placeName: string }) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [shown, setShown] = useState<number | null>(null);
  const photo = shown === null ? null : photos[shown];
  const several = photos.length > 1;

  useEffect(() => {
    if (shown !== null && !dialogRef.current?.open) dialogRef.current?.showModal();
  }, [shown]);

  const step = (by: number) => setShown(current => (current === null ? null : (current + by + photos.length) % photos.length));

  return (
    <>
      <ul className={`grid gap-2 select-none ${several ? 'grid-cols-2' : ''}`}>
        {photos.map((item, i) => (
          // An odd one out takes the whole width
          <li key={item.file} className={several && photos.length % 2 === 1 && i === 0 ? 'col-span-2' : ''}>
            <button
              onClick={() => setShown(i)}
              className="group block w-full overflow-hidden rounded-lg bg-paper-deep"
              aria-label={`Ver la foto: ${item.caption}`}
            >
              <img
                src={photoUrl(item.file, 'small')}
                alt={item.caption}
                loading="lazy"
                className={`w-full object-cover transition-transform duration-500 group-hover:scale-[1.03] ${several && !(photos.length % 2 === 1 && i === 0) ? 'aspect-[4/3]' : 'aspect-[16/10]'}`}
              />
            </button>
          </li>
        ))}
      </ul>

      <dialog
        ref={dialogRef}
        onClose={() => setShown(null)}
        onClick={event => {
          if (event.target === event.currentTarget) event.currentTarget.close();
        }}
        onKeyDown={event => {
          if (!several) return;
          if (event.key === 'ArrowRight') step(1);
          if (event.key === 'ArrowLeft') step(-1);
        }}
        aria-label={`Fotos de ${placeName}`}
        className="m-0 h-dvh max-h-none w-screen max-w-none bg-transparent p-0 text-white select-none backdrop:bg-night/92"
      >
        {photo && (
          <div className="pointer-events-none flex h-full flex-col items-center justify-center gap-3 p-4 pt-16 sm:p-10">
            <img
              key={photo.file}
              src={photoUrl(photo.file, 'full')}
              alt={photo.caption}
              width={photo.width}
              height={photo.height}
              // The small copy, already here, shows while the full one loads
              style={{ backgroundImage: `url("${photoUrl(photo.file, 'small')}")` }}
              className="pointer-events-auto h-auto max-h-full min-h-0 w-auto max-w-full rounded-md bg-cover bg-center object-contain"
            />
            <p className="max-w-2xl text-center font-serif text-lg leading-snug" aria-live="polite">
              {photo.caption}
              {several && <span className="ml-3 font-sans text-sm text-white/60">{shown! + 1} de {photos.length}</span>}
            </p>
            {several && (
              <>
                <button onClick={() => step(-1)} aria-label="Foto anterior" className="glass pointer-events-auto absolute top-1/2 left-3 -translate-y-1/2 rounded-full p-3 hover:bg-clay">
                  <Icon name="back" />
                </button>
                <button onClick={() => step(1)} aria-label="Foto siguiente" className="glass pointer-events-auto absolute top-1/2 right-3 -translate-y-1/2 rounded-full p-3 hover:bg-clay">
                  <Icon name="next" />
                </button>
              </>
            )}
            <button onClick={() => dialogRef.current?.close()} aria-label="Cerrar la foto" className="glass pointer-events-auto absolute top-3 right-3 rounded-full p-2.5 hover:bg-clay">
              <Icon name="close" />
            </button>
          </div>
        )}
      </dialog>
    </>
  );
}

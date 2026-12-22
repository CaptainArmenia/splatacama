/**
 * The URL a landmark asset (a .splat scene, preview photo or pin thumbnail) is loaded from.
 *
 * Bucket paths ("pirca13.splat") become URLs on the site's R2 bucket (NEXT_PUBLIC_R2_PUBLIC_DOMAIN), which the
 * browser fetches directly. That needs the bucket's CORS rule to allow the page's origin; it lists production
 * and http://localhost:3000. Full URLs are used as they are.
 *
 * A build with NEXT_PUBLIC_LOCAL_ASSETS=1 (the offline version, see README) loads them from this site's
 * public/local-assets/ folder instead, so scenes open with no internet.
 */
export function assetUrl(path: string): string {
  if (/^https?:\/\//.test(path)) return path;

  const normalizedPath = path.replace(/^\/+/, '');
  if (process.env.NEXT_PUBLIC_LOCAL_ASSETS === '1') return `/local-assets/${normalizedPath}`;
  const r2PublicDomain = process.env.NEXT_PUBLIC_R2_PUBLIC_DOMAIN;
  if (!r2PublicDomain) {
    console.warn('NEXT_PUBLIC_R2_PUBLIC_DOMAIN is not set; loading assets from this site instead of R2');
    return `/${normalizedPath}`;
  }
  return `https://${r2PublicDomain}/${normalizedPath}`;
}

/** The URL of a place's photo from the heritage survey (PlacePhoto.file): 1800 pixels wide, or its 720 pixel copy */
export function photoUrl(file: string, size: 'full' | 'small'): string {
  return assetUrl(`${file}${size === 'small' ? '_thumb' : ''}_v1.webp`);
}

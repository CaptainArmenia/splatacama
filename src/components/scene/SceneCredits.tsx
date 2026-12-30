import type { Site } from '@/types/site';

/**
 * The credits a scene's data asks for: OpenStreetMap's, Copernicus' and CBERS-4A's licences, the depth model's, and the
 * CMU motion capture database, which asks to be acknowledged.
 */
export default function SceneCredits({ site, hasTurbines }: { site: Site; hasTurbines: boolean }) {
  const { environment, pano, npcs } = site;
  const land = environment?.land;
  const credits: { text: string; href?: string }[] = [];
  if (hasTurbines) credits.push({ text: 'Aerogeneradores © colaboradores de OpenStreetMap', href: 'https://www.openstreetmap.org/copyright' });
  if (environment?.terrainUrl || environment?.sea || land) {
    const what = environment?.terrainUrl ? 'Terreno' : !land ? 'Línea de costa' : environment?.sea ? 'Costa y relieve lejano' : 'Relieve lejano';
    credits.push({ text: `${what}: Copernicus DEM © DLR e.V., © Airbus; contiene datos Copernicus Sentinel modificados (2026)` });
  }
  if (land?.aboveFar) {
    credits.push({ text: 'Suelo lejano visto desde lo alto: imagen CBERS-4A © INPE, Brasil (2024), modificada, CC BY 4.0', href: 'https://creativecommons.org/licenses/by/4.0/deed.es' });
  }
  if (pano?.depth) credits.push({ text: 'Profundidad de la foto 360°: Depth Any Panoramas (Insta360 Research)', href: 'https://github.com/Insta360-Research-Team/DAP' });
  if (npcs?.length) credits.push({ text: 'Movimiento: CMU Graphics Lab Motion Capture Database', href: 'http://mocap.cs.cmu.edu' });
  if (!credits.length) return null;

  return (
    <ul className="hidden max-w-xs text-right text-[11px] leading-tight text-white/85 [text-shadow:0_0_3px_rgb(27_24_21/0.9),0_1px_5px_rgb(27_24_21/0.8)] lg:block xl:max-w-sm">
      {credits.map(({ text, href }) => (
        <li key={text}>
          {href ? <a href={href} target="_blank" rel="noopener noreferrer" className="hover:underline">{text}</a> : text}
        </li>
      ))}
    </ul>
  );
}

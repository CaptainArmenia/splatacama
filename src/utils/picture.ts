import * as THREE from 'three';
import { assetUrl } from './assetUrl';

/**
 * A picture as a texture, unpacked off the page's thread. three.js's own TextureLoader leaves that to the moment the
 * texture is first drawn, with everything waiting: more than a second for the land's two large pictures. `flip` puts its
 * first row at the top of the texture, as TextureLoader does; the texture itself is never flipped.
 */
export async function loadPicture(file: string, flip = false): Promise<THREE.Texture> {
  const url = assetUrl(file);
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status}: ${file}`);
  const picture = await response.blob();
  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(picture, {
      imageOrientation: flip ? 'flipY' : 'none', premultiplyAlpha: 'none', colorSpaceConversion: 'none',
    });
  } catch {
    // An older browser that can't do it like this
    const texture = await new THREE.TextureLoader().loadAsync(url);
    texture.flipY = flip;
    return texture;
  }
  const texture = new THREE.Texture(bitmap);
  texture.flipY = false;
  texture.needsUpdate = true;
  // The graphics chip has its own copy from here on
  texture.onUpdate = () => {
    bitmap.close();
    texture.onUpdate = null;
  };
  return texture;
}

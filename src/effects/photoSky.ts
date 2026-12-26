import * as THREE from 'three';
import type { ScenePhotoSky } from '@/types/site';
import { loadPicture } from '@/utils/picture';

/**
 * The sky of the day a site was photographed, out of the same photos as its land (the pipeline's surround_sky.py), so
 * the light, the haze and the horizon's colour are the land's own. A picture on a dome that follows the camera, drawn
 * behind everything.
 */

const RADIUS = 500; // viewer units; its depth is the far plane's whatever its size
const COLUMNS = 96;
const ROWS = 60;

export type PhotoSky = {
  mesh: THREE.Mesh;
  dispose: () => void;
};

export async function createPhotoSky(sky: ScenePhotoSky, heading: number, renderer: THREE.WebGLRenderer, small: boolean): Promise<PhotoSky> {
  const texture = await loadPicture(small && sky.smallUrl ? sky.smallUrl : sky.url);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = THREE.RepeatWrapping;
  renderer.initTexture(texture);

  // A dome of bearings and elevations, in the viewer's frame (y down; see Site.heading for its north). Below the
  // picture's lowest row that row carries on.
  const position: number[] = [];
  const uv: number[] = [];
  const index: number[] = [];
  const turn = THREE.MathUtils.degToRad(heading);
  for (let row = 0; row <= ROWS; row++) {
    const elevation = 90 - (row / ROWS) * 180;
    const up = Math.sin(THREE.MathUtils.degToRad(elevation));
    const out = Math.cos(THREE.MathUtils.degToRad(elevation));
    for (let column = 0; column <= COLUMNS; column++) {
      const bearing = (column / COLUMNS) * 2 * Math.PI + turn;
      position.push(RADIUS * out * Math.sin(bearing), -RADIUS * up, RADIUS * out * Math.cos(bearing));
      uv.push(column / COLUMNS, (sky.top - elevation) / (sky.top - sky.bottom));
    }
  }
  for (let row = 0; row < ROWS; row++) {
    for (let column = 0; column < COLUMNS; column++) {
      const a = row * (COLUMNS + 1) + column;
      const c = a + COLUMNS + 1;
      index.push(a, c, a + 1, a + 1, c, c + 1);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geometry.setIndex(index);

  const material = new THREE.MeshBasicMaterial({ map: texture, side: THREE.DoubleSide, depthWrite: false, fog: false, toneMapped: false });
  material.onBeforeCompile = shader => {
    shader.vertexShader = shader.vertexShader
      .replace('#include <project_vertex>', '#include <project_vertex>\ngl_Position.z = gl_Position.w;');
  };
  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'photo-sky';
  mesh.frustumCulled = false;
  // After the land, for the pixels where it still shows (as the drawn sky, sceneEnvironment.ts)
  mesh.renderOrder = 0.5;
  const eye = new THREE.Vector3();
  mesh.onBeforeRender = (_renderer, _scene, camera) => {
    // (matrixWorld as it is: in VR the camera is an eye, whose matrix three.js has already set)
    eye.setFromMatrixPosition(camera.matrixWorld);
    mesh.position.copy(mesh.parent ? mesh.parent.worldToLocal(eye) : eye);
    mesh.updateMatrixWorld();
  };

  return {
    mesh,
    dispose() {
      mesh.removeFromParent();
      geometry.dispose();
      material.dispose();
      texture.dispose();
    },
  };
}

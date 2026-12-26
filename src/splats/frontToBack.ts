import * as THREE from 'three';
import type { LeanSplats } from './leanShader';

/**
 * Paints the splats from the nearest to the farthest, into a picture of their own of any size, and stops at each pixel after so many
 * layers.
 *
 * Spark paints them from the farthest to the nearest, all of them: a phone's pixel gets 40 to 100 layers, of which the
 * nearest 25 or so cover 99 % of it. The graphics chip can count the layers of each pixel (the stencil) and leave out the
 * rest before working out their colours. It can't tell how covered a pixel is, so faint layers count like solid ones, and
 * so does a splat's whole square: hence the high numbers. In a simulation of all sites from four sides, stopping after 48
 * layers changed the picture by 0.06 of 255 at the worst one (`_speed/seen/closing.c` in the pipeline's folder).
 *
 * Only for a picture that is gone in a moment, while the camera moves on a slow device (motionDetail.ts): from the front,
 * colours are rounded more often on their way, and end up 1 of 255 off on average. A picture that is looked at is Spark's.
 *
 * With fog, whose thousands of wisps are hardly there, that rounding shows as blue blotches, and they would use up the
 * count before anything solid. Then they are painted as at rest, over the meshes and from the farthest, only with fewer
 * pixels.
 *
 * Tried: counting only solid layers, with a second shape in the middle of each splat for it (slower); and a stop after 32
 * layers (5 % faster, and one pixel in ten visibly different).
 */
export type FrontToBack = {
  /** What the splats are painted into; it has the meshes' depth, to leave out those behind them */
  target: THREE.WebGLRenderTarget;
  /** Paints the splats, the only thing to be seen in the scene just now; `drawMeshes` puts the meshes' picture there */
  render: (scene: THREE.Scene, camera: THREE.Camera, drawMeshes: () => void) => void;
  dispose: () => void;
};

const LAYERS = 48;

/** `depth`: the meshes', with a stencil; `isAlone`: whether the scene's own splats are all there is (no wisps of fog) */
export function createFrontToBack(renderer: THREE.WebGLRenderer, splats: LeanSplats, depth: THREE.DepthTexture, isAlone: () => boolean): FrontToBack {
  const { apart } = splats;
  apart.stencilFunc = THREE.GreaterStencilFunc;
  apart.stencilRef = LAYERS;
  apart.stencilZPass = THREE.IncrementStencilOp;
  const target = new THREE.WebGLRenderTarget(1, 1, {
    depthTexture: depth, stencilBuffer: true,
  });
  const clearColour = new THREE.Color();
  return {
    target,
    render(scene, camera, drawMeshes) {
      const { autoClear } = renderer;
      renderer.getClearColor(clearColour);
      const clearAlpha = renderer.getClearAlpha();
      renderer.setRenderTarget(target);
      renderer.setClearColor(0x000000, 0);
      renderer.clear(true, false, true);
      renderer.setClearColor(clearColour, clearAlpha);
      renderer.autoClear = false;
      if (!isAlone()) drawMeshes();
      // (three.js counts, and leaves out, only with this on)
      apart.stencilWrite = isAlone();
      splats.paintApart(isAlone() ? 'nearest' : 'farthest');
      renderer.render(scene, camera);
      splats.paintApart(null);
      renderer.autoClear = autoClear;
      renderer.setRenderTarget(null);
    },
    dispose() {
      target.dispose();
      apart.dispose();
    },
  };
}

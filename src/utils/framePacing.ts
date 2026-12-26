import type * as THREE from 'three';

/**
 * Keeps the page from getting ahead of the graphics chip. A browser lets a page hand over several pictures that the chip
 * hasn't drawn yet, and then has it wait for all of them: on a slow device pictures came 8 milliseconds apart, then 60 or
 * more, and showed where the finger had been a tenth of a second before.
 */
export type FramePacing = {
  /** Whether the chip still has as much to draw as it should: leave this frame out */
  isBehind: () => boolean;
  /** Call it after each picture */
  drawn: () => void;
  dispose: () => void;
};

// With one picture in the making and one waiting, the chip always has work
const AHEAD = 2;
// A picture that takes longer than this, in milliseconds, isn't waited for: the browser may have stopped answering
const LOST = 1000;

export function createFramePacing(renderer: THREE.WebGLRenderer, ahead = AHEAD): FramePacing {
  const gl = renderer.getContext() as WebGL2RenderingContext;
  let pictures: { fence: WebGLSync; since: number }[] = [];
  return {
    isBehind() {
      const now = performance.now();
      while (pictures.length && (now - pictures[0].since > LOST
        || gl.getSyncParameter(pictures[0].fence, gl.SYNC_STATUS) !== gl.UNSIGNALED)) gl.deleteSync(pictures.shift()!.fence);
      return pictures.length >= ahead;
    },
    drawn() {
      const fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      if (!fence) return;
      gl.flush();
      pictures.push({ fence, since: performance.now() });
    },
    dispose() {
      for (const { fence } of pictures) gl.deleteSync(fence);
      pictures = [];
    },
  };
}

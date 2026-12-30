import * as THREE from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { FXAAShader } from 'three/addons/shaders/FXAAShader.js';
import { createFrontToBack } from '@/splats/frontToBack';
import type { LeanSplats } from '@/splats/leanShader';

/**
 * Antialiasing for the scene's meshes (terrain, sky, wind turbines), leaving the splats as they are.
 *
 * The renderer runs without multisampling, as Spark advises: it would multiply the cost of every splat and doesn't
 * help them. So mesh edges stair-step, along the terrain's ridgelines and the turbines' outlines. Here the meshes are
 * drawn first into a screen-sized texture, copied to the screen through FXAA (a one-pass filter that smooths edges)
 * together with their depth, and then the splats are drawn over them as before, depth-tested against the meshes.
 * It costs a full-screen pass and the texture; filtering the whole frame instead would also blur the splats.
 * In a hurry, the meshes and the splats, painted from the front (frontToBack.ts), go into textures of their own, with
 * fewer pixels than the screen if need be, and are put together on it. The page's own canvas keeps its size: to change it
 * took a phone's browser 100 milliseconds, at the start of every move.
 * Where the sea moves (setApart), the splats always go into a picture of their own. While the camera is still that one is
 * kept, and only the meshes, the sea among them, are drawn again under it: a tenth of the work.
 *
 * In VR (renderXR) the frame goes to the headset's image instead of the page, and the same three steps run with
 * multisampling in place of FXAA: the meshes are drawn into a 4-sample texture the size of the headset's image (both
 * eyes side by side, as three.js lays them out), copied to it with their depth, and the splats drawn over. Without it
 * the horizon and the hills' outlines were stair-steps that crawled with every move of the head; multisampling the
 * headset's whole image instead smoothed them too, but every splat was then blended into four samples and the frame
 * rate fell.
 */

export type MeshAntialias = {
  /**
   * Draws `scene` as renderer.render would, with the meshes smoothed; `splats` is the SparkRenderer. `areKept`: the
   * splats are as they were in the last picture, and so is the camera (it only counts after setApart)
   */
  render: (scene: THREE.Scene, camera: THREE.Camera, splats: THREE.Object3D, areKept?: boolean) => void;
  /** Whether the splats are painted into a picture of their own, to be kept while only meshes move */
  setApart: (on: boolean) => void;
  /**
   * How many samples the meshes are drawn with before the filter (0: one): the high-quality mode's 4 keep what is
   * thinner than a pixel, a far turbine's blades or a ridge's line, from breaking up, which the filter alone can't
   */
  setSamples: (samples: number) => void;
  /**
   * For pictures that are some of many in a move, on a slow device: painted faster, and hardly any different, with this
   * share of the screen's pixels across (and down). Null: as they should be
   */
  setHurried: (share: number | null) => void;
  /** The same in a VR session, into the headset's image */
  renderXR: (scene: THREE.Scene, camera: THREE.Camera, splats: THREE.Object3D) => void;
  dispose: () => void;
};

const ONE = new THREE.Vector2(1, 1);

/** `isAlone`: whether the scene's own splats are the only ones */
export function createMeshAntialias(renderer: THREE.WebGLRenderer, lean: LeanSplats | null, isAlone: () => boolean): MeshAntialias {
  // 8-bit sRGB storage, read back as linear: no banding in the dark night scenes
  const target = new THREE.WebGLRenderTarget(1, 1, { depthTexture: new THREE.DepthTexture(1, 1) });
  target.texture.colorSpace = THREE.SRGBColorSpace;

  const smoothing = FXAAShader.fragmentShader
    .replace('uniform vec2 resolution;', 'uniform vec2 resolution;\nuniform sampler2D tDepth;')
    // FXAA's thresholds are for brightness as seen; the texture reads back linear
    .replace('return dot( Sample( tex2D, uv ).rgb, vec3( 0.3, 0.59, 0.11 ) );',
      'return dot( sqrt( Sample( tex2D, uv ).rgb ), vec3( 0.3, 0.59, 0.11 ) );')
    .replace('gl_FragColor = ApplyFXAA( tDiffuse, resolution.xy, vUv );', `
      gl_FragColor = linearToOutputTexel( vec4( ApplyFXAA( tDiffuse, resolution.xy, vUv ).rgb, 1.0 ) );
      gl_FragDepth = texture( tDepth, vUv ).x;`);
  const material = new THREE.ShaderMaterial({
    uniforms: {
      tDiffuse: { value: target.texture },
      tDepth: { value: target.depthTexture },
      resolution: { value: new THREE.Vector2() },
    },
    vertexShader: FXAAShader.vertexShader,
    // At an edge the filter mixes the land with the sky behind it. Splats that stand behind the edge have to cover
    // such a pixel, or its share of sky is left as a thin light line along their foot: it counts as the farther one
    fragmentShader: smoothing.replace('gl_FragDepth = texture( tDepth, vUv ).x;', `
      gl_FragDepth = texture( tDepth, vUv ).x;
      if ( distance( gl_FragColor.rgb, linearToOutputTexel( texture( tDiffuse, vUv ) ).rgb ) > 0.01 ) {
        vec2 x = vec2( resolution.x, 0.0 ), y = vec2( 0.0, resolution.y );
        gl_FragDepth = max( gl_FragDepth, max(
          max( texture( tDepth, vUv + x ).x, texture( tDepth, vUv - x ).x ),
          max( texture( tDepth, vUv + y ).x, texture( tDepth, vUv - y ).x ) ) );
      }`),
    depthTest: true,
    depthWrite: true,
    depthFunc: THREE.AlwaysDepth,
  });
  const quad = new FullScreenQuad(material);
  const size = new THREE.Vector2();
  const hidden: THREE.Object3D[] = [];

  const createHurry = (splats: LeanSplats) => {
    // (the splats count their layers in the stencil that comes with the meshes' depth)
    const depth = new THREE.DepthTexture(1, 1, THREE.UnsignedInt248Type);
    depth.format = THREE.DepthStencilFormat;
    const meshes = new THREE.WebGLRenderTarget(1, 1, { depthTexture: depth, stencilBuffer: true });
    meshes.texture.colorSpace = THREE.SRGBColorSpace;
    const painter = createFrontToBack(renderer, splats, depth, isAlone);
    // As above, with the splats' picture over it. Where they cover a pixel all but for a trace, that trace is what
    // rounding has lost and not something to see through them
    const together = new THREE.ShaderMaterial({
      uniforms: { tDiffuse: { value: meshes.texture }, tSplats: { value: painter.target.texture }, resolution: { value: new THREE.Vector2() } },
      vertexShader: material.vertexShader,
      fragmentShader: smoothing
        .replace('uniform sampler2D tDepth;', 'uniform sampler2D tSplats;')
        .replace('gl_FragColor = linearToOutputTexel(', `
      vec4 splats = texture( tSplats, vUv );
      if ( splats.a >= 0.98 ) {
        gl_FragColor = vec4( splats.rgb / splats.a, 1.0 );
        return;
      }
      gl_FragColor = linearToOutputTexel(`)
        .replace('gl_FragDepth = texture( tDepth, vUv ).x;', `
      gl_FragColor.rgb = mix( gl_FragColor.rgb * ( 1.0 - splats.a ) + splats.rgb, splats.rgb / max( splats.a, 0.5 ), smoothstep( 0.95, 0.98, splats.a ) );`),
      depthTest: false,
      depthWrite: false,
    });
    // The meshes alone, smoothed, with their colours as they are for the screen
    const under = new THREE.ShaderMaterial({
      uniforms: { tDiffuse: { value: meshes.texture }, resolution: together.uniforms.resolution },
      vertexShader: material.vertexShader,
      fragmentShader: smoothing
        .replace('uniform sampler2D tDepth;', '')
        .replace('linearToOutputTexel(', 'sRGBTransferOETF(')
        .replace('gl_FragDepth = texture( tDepth, vUv ).x;', ''),
      depthTest: false,
      depthWrite: false,
    });
    return { meshes, painter, together, quad: new FullScreenQuad(together), under, underQuad: new FullScreenQuad(under) };
  };
  const hurry = lean && createHurry(lean);
  let share: number | null = null;

  const createApart = (splats: LeanSplats) => {
    // (with the meshes' depth, to leave out what is behind them)
    const picture = new THREE.WebGLRenderTarget(1, 1, { depthTexture: target.depthTexture });
    // The meshes smoothed, as above, and the splats' picture over them
    const together = new THREE.ShaderMaterial({
      uniforms: { tDiffuse: { value: target.texture }, tSplats: { value: picture.texture }, resolution: material.uniforms.resolution },
      vertexShader: material.vertexShader,
      fragmentShader: smoothing
        .replace('uniform sampler2D tDepth;', 'uniform sampler2D tSplats;')
        .replace('gl_FragColor = linearToOutputTexel(', `
      vec4 splats = texture( tSplats, vUv );
      if ( splats.a > 0.998 ) {
        gl_FragColor = vec4( splats.rgb, 1.0 );
        return;
      }
      gl_FragColor = linearToOutputTexel(`)
        .replace('gl_FragDepth = texture( tDepth, vUv ).x;', `
      gl_FragColor.rgb = gl_FragColor.rgb * ( 1.0 - splats.a ) + splats.rgb;`),
      depthTest: false,
      depthWrite: false,
    });
    const clearColour = new THREE.Color();
    return {
      picture, together, quad: new FullScreenQuad(together),
      paint(scene: THREE.Scene, camera: THREE.Camera) {
        const { autoClear } = renderer;
        renderer.getClearColor(clearColour);
        const clearAlpha = renderer.getClearAlpha();
        renderer.setRenderTarget(picture);
        renderer.setClearColor(0x000000, 0);
        renderer.clear(true, false, false);
        renderer.setClearColor(clearColour, clearAlpha);
        renderer.autoClear = false;
        splats.apart.stencilWrite = false;
        splats.paintApart('farthest');
        renderer.render(scene, camera);
        splats.paintApart(null);
        renderer.autoClear = autoClear;
        renderer.setRenderTarget(null);
      },
    };
  };
  let apart: ReturnType<typeof createApart> | null = null;
  // Whether the splats' own picture is there, and of the size of the screen
  let hasPicture = false;
  const setApart = (on: boolean) => {
    if (!lean || on === (apart !== null)) return;
    hasPicture = false;
    if (on) {
      apart = createApart(lean);
      return;
    }
    apart?.picture.dispose();
    apart?.together.dispose();
    apart?.quad.dispose();
    apart = null;
  };

  // VR: the multisampled texture (made when a session first draws) and a plain copy of it, colour and depth
  let xrTarget: THREE.WebGLRenderTarget | null = null;
  const copyMaterial = new THREE.ShaderMaterial({
    uniforms: { tDiffuse: { value: null }, tDepth: { value: null } },
    vertexShader: 'varying vec2 vUv;\nvoid main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
    fragmentShader: `
      uniform sampler2D tDiffuse;
      uniform sampler2D tDepth;
      varying vec2 vUv;
      void main() {
        gl_FragColor = linearToOutputTexel(vec4(texture2D(tDiffuse, vUv).rgb, 1.0));
        gl_FragDepth = texture2D(tDepth, vUv).x;
      }`,
    depthTest: true,
    depthWrite: true,
    depthFunc: THREE.AlwaysDepth,
  });
  const copyQuad = new FullScreenQuad(copyMaterial);

  // Draws the splats over what's there, with everything else hidden for this pass (splat meshes aren't drawn
  // themselves: Spark's renderer draws them all)
  const renderSplats = (scene: THREE.Scene, camera: THREE.Camera, splats: THREE.Object3D, paint?: () => void) => {
    scene.traverseVisible(object => {
      const drawn = object as THREE.Object3D & { isMesh?: boolean; isPoints?: boolean; isLine?: boolean; isSprite?: boolean };
      if (object !== splats && (drawn.isMesh || drawn.isPoints || drawn.isLine || drawn.isSprite)) hidden.push(object);
    });
    for (const object of hidden) object.visible = false;
    if (paint) paint();
    else {
      const { autoClear } = renderer;
      renderer.autoClear = false;
      renderer.render(scene, camera);
      renderer.autoClear = autoClear;
    }
    for (const object of hidden) object.visible = true;
    hidden.length = 0;
  };

  return {
    render(scene, camera, splats, areKept = false) {
      renderer.getDrawingBufferSize(size);
      if (hurry && share !== null) {
        const { meshes, painter, together, underQuad } = hurry;
        hasPicture = false;
        size.multiplyScalar(share).round().max(ONE);
        if (meshes.width !== size.x || meshes.height !== size.y) {
          // (they share the depth, which goes with either)
          painter.target.dispose();
          meshes.setSize(size.x, size.y);
          painter.target.setSize(size.x, size.y);
        }
        together.uniforms.resolution.value.set(1 / size.x, 1 / size.y);
        // 1. The meshes, into a texture, 2. the splats, into theirs, and 3. both to the screen, the meshes smoothed
        splats.visible = false;
        renderer.setRenderTarget(meshes);
        renderer.render(scene, camera);
        splats.visible = true;
        renderSplats(scene, camera, splats, () => painter.render(scene, camera, () => underQuad.render(renderer)));
        renderer.setRenderTarget(null);
        hurry.quad.render(renderer);
        return;
      }
      if (target.width !== size.x || target.height !== size.y || (apart && apart.picture.width !== size.x)) {
        // (they share the depth, which goes with either)
        apart?.picture.dispose();
        target.setSize(size.x, size.y);
        apart?.picture.setSize(size.x, size.y);
        hasPicture = false;
      }
      material.uniforms.resolution.value.set(1 / size.x, 1 / size.y);

      // 1. The meshes, into the texture
      splats.visible = false;
      renderer.setRenderTarget(target);
      renderer.render(scene, camera);
      splats.visible = true;

      if (apart) {
        // 2. The splats, into theirs, unless they are there, and 3. both to the screen, the meshes smoothed
        if (!areKept || !hasPicture) renderSplats(scene, camera, splats, () => apart!.paint(scene, camera));
        hasPicture = true;
        renderer.setRenderTarget(null);
        apart.quad.render(renderer);
        return;
      }

      // 2. To the screen, smoothed, with their depth
      renderer.setRenderTarget(null);
      quad.render(renderer);

      // 3. The splats over them
      renderSplats(scene, camera, splats);
    },
    setApart,
    setSamples(samples) {
      if (target.samples === samples) return;
      target.samples = samples;
      // (its buffers are made again, with the samples, when next drawn to)
      target.dispose();
      apart?.picture.dispose();
      hasPicture = false;
    },
    setHurried(to) {
      share = to;
    },
    renderXR(scene, camera, splats) {
      // The headset's image for this frame, which three.js has made the render target
      const headset = renderer.getRenderTarget();
      if (!headset) {
        renderer.render(scene, camera);
        return;
      }
      if (!xrTarget || xrTarget.width !== headset.width || xrTarget.height !== headset.height) {
        xrTarget?.depthTexture?.dispose();
        xrTarget?.dispose();
        xrTarget = new THREE.WebGLRenderTarget(headset.width, headset.height, {
          samples: 4, depthTexture: new THREE.DepthTexture(headset.width, headset.height),
        });
        xrTarget.texture.colorSpace = THREE.SRGBColorSpace;
        // The Meta Quest's browser has a cheaper way to multisample (WEBGL_multisampled_render_to_texture), which
        // three.js uses when it can. The first version of this pass drew no splats on the Quest, and the likely
        // reason is that the depth doesn't come out of that path, so the copy put every mesh at the eye. Turned off
        // for this texture: the depth is then resolved like the colour, as on a computer.
        (renderer.properties.get(xrTarget) as any).__useRenderToTexture = false;
        copyMaterial.uniforms.tDiffuse.value = xrTarget.texture;
        copyMaterial.uniforms.tDepth.value = xrTarget.depthTexture;
      }

      // 1. The meshes for both eyes, multisampled
      splats.visible = false;
      renderer.setRenderTarget(xrTarget);
      renderer.render(scene, camera);
      splats.visible = true;

      // 2. To the headset's image, with their depth. The copy is one quad over both eyes, drawn with its own camera:
      // while `xr.enabled` is on, three.js draws everything with the eyes' cameras.
      renderer.setRenderTarget(headset);
      renderer.xr.enabled = false;
      copyQuad.render(renderer);
      renderer.xr.enabled = true;

      // 3. The splats over them, not multisampled
      renderSplats(scene, camera, splats);
    },
    dispose() {
      xrTarget?.depthTexture?.dispose();
      xrTarget?.dispose();
      copyMaterial.dispose();
      copyQuad.dispose();
      setApart(false);
      target.depthTexture?.dispose();
      target.dispose();
      material.dispose();
      quad.dispose();
      if (!hurry) return;
      hurry.meshes.depthTexture?.dispose();
      hurry.meshes.dispose();
      hurry.painter.dispose();
      hurry.together.dispose();
      hurry.quad.dispose();
      hurry.under.dispose();
      hurry.underQuad.dispose();
    },
  };
}

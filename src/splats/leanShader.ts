import type { SparkRenderer } from '@sparkjsdev/spark';
import * as THREE from 'three';

/**
 * How the splats get to the graphics chip and onto the screen, with less work than Spark's way and the same picture. All
 * of it matters on phones most (Galaxy S21, 2026-12-26, hot):
 *
 * - The colours are worked out in 16-bit numbers instead of 32, without what Spark's pixel shader is handed and does for
 *   settings the site doesn't use: a third off the whole frame.
 * - The splats are drawn in groups. Spark draws each as an object of its own, and 300,000 objects take the chip 12
 *   milliseconds even if they do nothing; in groups, 3.
 * - `apart` paints them into a picture of their own, if need be from the nearest to the farthest, to stop at each pixel
 *   after so many layers (frontToBack.ts).
 *
 * Call it before anything else changes the vertex shader (joinSplats in splatLand.ts does).
 */
export type LeanSplats = {
  /** Has the next drawing painted by `apart`, from the nearest splat on or from the farthest, or (null) by Spark's material */
  paintApart: (from: 'nearest' | 'farthest' | null) => void;
  apart: THREE.ShaderMaterial;
};

// Splats in a group: their corners are numbered in 16 bits
const GROUP = 128;

export function drawLean(spark: SparkRenderer): LeanSplats | null {
  const own = spark as unknown as THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial>;
  const { material, geometry } = own;
  let isAsItWas = PARTS_OF_THE_PIXEL_SHADER.every(part => material.fragmentShader.includes(part))
    && geometry.getAttribute('position')?.count === 4;
  let vertex = material.vertexShader;
  for (const [from, to] of CHANGES) {
    if (vertex.split(from).length !== 2) isAsItWas = false;
    vertex = vertex.replace(from, to);
  }
  if (!isAsItWas) {
    console.warn('Spark has changed: its splats are painted its own way (leanShader.ts)');
    return null;
  }
  material.vertexShader = vertex;
  material.fragmentShader = pixelShader('if (z2 > reach * reach || alpha < minAlpha) discard;');
  Object.assign(material.uniforms, { splatCount: { value: 0 }, fromFront: { value: false } });
  material.needsUpdate = true;

  const corners = geometry.getAttribute('position');
  const positions = new Float32Array(GROUP * 4 * 3);
  const index = new Uint16Array(GROUP * 6);
  const square = Array.from(geometry.index!.array);
  for (let splat = 0; splat < GROUP; splat++) {
    positions.set(corners.array, splat * 4 * 3);
    index.set(square.map(corner => corner + splat * 4), splat * 6);
  }
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));

  // The same for a picture of their own. From the front, nothing may be discarded: the chip could then no longer leave out
  // covered pixels beforehand
  const apart = new THREE.ShaderMaterial({
    glslVersion: material.glslVersion, uniforms: material.uniforms, defines: material.defines,
    vertexShader: vertex, fragmentShader: pixelShader('alpha = z2 > reach * reach || alpha < minAlpha ? 0.0 : alpha;'),
    transparent: true, depthWrite: false, side: THREE.DoubleSide, premultipliedAlpha: true,
    blending: THREE.CustomBlending,
  });
  apart.allowOverride = false;

  // three.js calls this after the mesh's own onBeforeRender, which says how many splats are to be drawn
  let from: 'nearest' | 'farthest' | null = null;
  const group = () => {
    const splats = geometry.instanceCount;
    material.uniforms.splatCount.value = splats;
    material.uniforms.fromFront.value = from === 'nearest';
    // (their own picture keeps their colours as they are for the screen)
    if (from) material.uniforms.encodeLinear.value = false;
    own.material.uniformsNeedUpdate = true;
    geometry.instanceCount = Math.ceil(splats / GROUP);
  };
  material.onBeforeRender = group;
  apart.onBeforeRender = group;
  return {
    apart,
    paintApart(to) {
      from = to;
      own.material = from ? apart : material;
      // Each layer goes behind what is there, or over it
      [apart.blendSrc, apart.blendDst] = from === 'nearest'
        ? [THREE.OneMinusDstAlphaFactor, THREE.OneFactor] : [THREE.OneFactor, THREE.OneMinusSrcAlphaFactor];
      // (joinSplats changes Spark's once the land is there)
      if (from && apart.vertexShader !== material.vertexShader) {
        apart.vertexShader = material.vertexShader;
        apart.needsUpdate = true;
      }
    },
  };
}

const PARTS_OF_THE_PIXEL_SHADER = [
  'z2 > (adjustedStdDev * adjustedStdDev)',
  'rgba.a * exp(-0.5 * z2)',
  'exp((rgba.a*rgba.a - 1.0) / 2.718281828459045)',
  '1.0 - pow(1.0 - exp(-0.5 * z2), a)',
  'rgba.a < minAlpha',
];

const CHANGES: [string, string][] = [
  // Which splat of the order it is: the group's number and the corner's say
  ['ivec2 orderingCoord = ivec2((gl_InstanceID >> 2) & 4095, gl_InstanceID >> 14);', `int place = gl_InstanceID * ${GROUP} + (gl_VertexID >> 2);
    if (place >= splatCount) {
        return;
    }
    if (fromFront) place = splatCount - 1 - place;
    ivec2 orderingCoord = ivec2((place >> 2) & 4095, place >> 14);`],
  ['[gl_InstanceID & 3]', '[place & 3]'],
  // What the pixels don't need isn't handed to them
  ['out vec3 vNdc;', 'uniform bool encodeLinear;\nuniform int splatCount;\nuniform bool fromFront;'],
  ['flat out uint vSplatIndex;', ''],
  ['flat out float adjustedStdDev;', 'float adjustedStdDev;'],
  ['vSplatIndex = splatIndex;', ''],
  ['vNdc = gl_Position.xyz / gl_Position.w;', ''],
  // (a splat has one colour, so it is converted here, once, if at all: asking at each pixel took a third longer)
  ['vNdc = ndc;', 'if (encodeLinear) vRgba.rgb = srgbToLinear(vRgba.rgb);'],
];

const pixelShader = (outside: string) => `
precision mediump float;
in vec4 vRgba;
in vec2 vSplatUv;
uniform highp float maxStdDev;
uniform highp float minAlpha;
out vec4 fragColor;
void main() {
    float z2 = dot(vSplatUv, vSplatUv);
    float reach = maxStdDev;
    float alpha = exp(-0.5 * z2);
    if (vRgba.a <= 1.0) {
        alpha *= vRgba.a;
    } else {
        reach += 0.7 * (vRgba.a - 1.0);
        alpha = 1.0 - pow(1.0 - alpha, exp((vRgba.a * vRgba.a - 1.0) / 2.718281828459045));
    }
    ${outside}
    fragColor = vec4(vRgba.rgb * alpha, alpha);
}`;

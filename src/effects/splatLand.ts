import * as THREE from 'three';
import type { SparkRenderer } from '@sparkjsdev/spark';

/**
 * What the splats need to meet the land around them (photoLand.ts) without a mark. Two changes to Spark's shader:
 *
 * - The scene's fog, by distance from the eye and as strong as three.js draws it on the meshes. Spark leaves it out, and a
 *   rock made of splats would stand clear and dark on land that is half gone in fog.
 * - Depth. Spark gives all of a splat the depth of its middle, so the land cuts a long one lying on the ground off along a
 *   straight line. Here each splat has the depth of the plane it lies in: what its shape says of the depth at each of its
 *   points (the mean of the one given the other).
 *
 * Returns what to call when the fog has changed.
 */
export function joinSplats(spark: SparkRenderer, fog: THREE.Fog): () => void {
  const material = spark.material as THREE.ShaderMaterial;
  const colour = { value: new THREE.Vector3() };
  const reach = { value: new THREE.Vector2(1e8, 1e9) };
  Object.assign(material.uniforms, { splatFogColour: colour, splatFogReach: reach });
  const changes: [string, string][] = [
    ['void main() {', 'uniform vec3 splatFogColour;\nuniform vec2 splatFogReach;\n\nvoid main() {'],
    ['vRgba = rgba;', `vRgba = rgba;
    vRgba.rgb = mix(vRgba.rgb, splatFogColour, smoothstep(splatFogReach.x, splatFogReach.y, -viewCenter.z));`],
    ['gl_Position = vec4(ndc.xy * clipCenter.w, clipCenter.zw);', `gl_Position = vec4(ndc.xy * clipCenter.w, clipCenter.zw);
    if (!isOrthographic) {
      // How depth goes with the place on the screen, along the splat's two axes there (in pixels; a needle seen end on
      // says little: hence the half pixel). Spark's J has both of the screen's axes turned round: hence the minus
      vec2 withDepth = (transpose(J) * cov3D[2]).xy;
      float farther = position.x * scale1 * dot(withDepth, eigenVec1) / (eigen1 + 0.5) + position.y * scale2 * dot(withDepth, eigenVec2) / (eigen2 + 0.5);
      float depth = ndc.z - projectionMatrix[3][2] * farther / (viewCenter.z * viewCenter.z);
      gl_Position.z = clamp(depth, -0.9999, 0.9999) * clipCenter.w;
    }`],
  ];
  let shader = material.vertexShader;
  for (const [from, to] of changes) {
    if (shader.split(from).length !== 2) console.warn(`Spark's shader has changed, a splat may show where it meets the land: no single "${from}"`);
    else shader = shader.replace(from, to);
  }
  material.vertexShader = shader;
  material.needsUpdate = true;
  const update = () => {
    // (splats are stored and mixed as displayed)
    const { r, g, b } = fog.color.getRGB({ r: 0, g: 0, b: 0 }, THREE.SRGBColorSpace);
    colour.value.set(r, g, b);
    reach.value.set(fog.near, fog.far);
  };
  update();
  return update;
}

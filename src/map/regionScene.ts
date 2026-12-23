import * as THREE from 'three';
import { MapControls } from 'three/examples/jsm/controls/MapControls.js';
import { assetUrl } from '@/utils/assetUrl';
import { decodeHeights, detailTilesNear, EXAGGERATION, heightAt, REGION, toMap, type DetailTile, type Heights, type LatLng } from './region';

// The map: the region's relief under its satellite picture, dissolving into sea mist at the edges. It draws a frame when
// something changes, and a slow run of frames for the sea's movement. Kilometres, x east, y up, z south.

// Cells of the relief, in kilometres: fine along the coast the places are on, coarse elsewhere
const FINE_CELL = 0.1;
const COARSE_CELL = 0.3;
// The relief goes on this far past its data, inside the mist
const SKIRT = 60;

// The sharper tiles: how many are drawn at once (each has its own texture unit), from how close they are loaded, and how
// long one takes to fade in
const DETAIL_SLOTS = 6;
const DETAIL_FROM = 16;
const DETAIL_FADE_MS = 500;

// Where the camera may go. It keeps looking at a point on this piece of coast
const TARGET_LIMITS = { west: -10, east: 14, south: -23, north: 19 };
const MIN_DISTANCE = 2.4;
const MAX_DISTANCE = 95;
const MAX_POLAR_ANGLE = THREE.MathUtils.degToRad(80);
const CLEARANCE = 0.12;

const HOME_PITCH = 36;
const PLACE_PITCH = 34;
// How far from a place the camera stops
const PLACE_DISTANCE = 8;
// Pins stand above their spots: views leave this much more room at the top (pixels)
const PIN_ROOM = 52;
const FLIGHT_MS = 1700;
const REVEAL_MS = 1900;
// The sea's own frames, when nothing else moves: about 24 a second, on a phone 15 to spare its battery
const SEA_FRAME_MS = window.matchMedia('(pointer: coarse)').matches ? 66 : 40;
const WAVES_URL = '/textures/sea_normals.png';

// What a view is: the point on the ground it looks at, from how far, toward which compass bearing and how steeply down
// (degrees)
interface View { x: number; z: number; distance: number; heading: number; pitch: number }

// The part of the canvas that panels cover, in pixels from each side: views are centred in the rest
export interface Insets { top: number; right: number; bottom: number; left: number }

export interface MapPoint { x: number; y: number; z: number }
export interface Projected { x: number; y: number; onScreen: boolean; distance: number }

export interface RegionScene {
  // Once the relief and its pictures are there
  ready: Promise<void>;
  // A place on the ground, for project()
  pointAt: (place: LatLng) => MapPoint;
  // Where a point falls on the canvas, in pixels
  project: (point: MapPoint) => Projected;
  // Called after every frame drawn, with the compass bearing up the screen (degrees)
  onFrame: (listener: (heading: number) => void) => void;
  setInsets: (insets: Insets) => void;
  // To one place, or back far enough to see several
  flyTo: (places: LatLng[]) => void;
  // The opening view, over all the places
  flyHome: () => void;
  // Closer (below 1) or farther
  zoom: (factor: number) => void;
  faceNorth: () => void;
  dispose: () => void;
}

const VERTEX = /* glsl */`
varying vec3 vPosition;
void main() {
  vPosition = (modelMatrix * vec4(position, 1.0)).xyz;
  gl_Position = projectionMatrix * viewMatrix * vec4(vPosition, 1.0);
}`;

const SKY = /* glsl */`
uniform vec3 uMist;
uniform vec3 uSky;
// The mist all around, opening to the sky above it
vec3 skyToward(vec3 direction) {
  return mix(uMist, uSky, smoothstep(0.02, 0.42, direction.y));
}`;

const NOISE = /* glsl */`
float hash(vec2 p) {
  vec3 q = fract(vec3(p.xyx) * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}
float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + 1.0), f.x), f.y);
}
float fbm(vec2 p) {
  float sum = 0.0;
  float weight = 0.5;
  for (int i = 0; i < 5; i++) {
    sum += weight * noise(p);
    p = mat2(1.6, 1.2, -1.2, 1.6) * p;
    weight *= 0.5;
  }
  return sum;
}`;

const FRAGMENT = /* glsl */`
uniform sampler2D uColour;
uniform sampler2D uCoast;
uniform sampler2D uSea;
uniform vec4 uExtent;       // west, east, south, north
uniform vec4 uCoastExtent;
uniform sampler2D uDetail[${DETAIL_SLOTS}];
uniform vec4 uDetailBox[${DETAIL_SLOTS}];
uniform float uDetailShown[${DETAIL_SLOTS}];
uniform float uHazeDistance;
uniform float uReveal;
uniform vec3 uDeepSea;
uniform sampler2D uWaves;
uniform float uWavesShown;
uniform float uViewDistance;
uniform float uTime;        // seconds, for the sea; it stands still when the visitor asked for less motion
varying vec3 vPosition;
${SKY}
${NOISE}
// The waves' slopes at a point: a tiling picture of them (red east, green north, 0.5 level) at a size in kilometres,
// two layers of it going different ways. What is too small to see averages out to level in the picture's smaller copies
vec2 wavesAt(vec2 ground, float size, vec2 groundX, vec2 groundY) {
  mat2 turned = mat2(0.8, 0.6, -0.6, 0.8);
  vec2 one = textureGrad(uWaves, ground / size + uTime * vec2(0.011, 0.006), groundX / size, groundY / size).rg;
  vec2 two = textureGrad(uWaves, turned * ground / (size * 1.7) + uTime * vec2(-0.005, 0.009), turned * groundX / (size * 1.7), turned * groundY / (size * 1.7)).rg;
  return one + two - 1.0;
}
vec2 inBox(vec4 box, vec2 east_north) {
  return (east_north - box.xz) / (box.yw - box.xz);
}
// How far inside a box, in kilometres; negative outside
float depthIn(vec4 box, vec2 east_north) {
  vec2 near = min(east_north - box.xz, box.yw - east_north);
  return min(near.x, near.y);
}
void main() {
  vec2 ground = vec2(vPosition.x, -vPosition.z);
  vec3 toEye = cameraPosition - vPosition;
  float distance = length(toEye);
  vec3 direction = -toEye / distance;

  vec3 colour = texture2D(uColour, inBox(uExtent, ground)).rgb;
  float inCoast = smoothstep(0.0, 0.8, depthIn(uCoastExtent, ground));
  if (inCoast > 0.0) colour = mix(colour, texture2D(uCoast, inBox(uCoastExtent, ground)).rgb, inCoast);
  // The sharper tiles over it, where they are loaded (row 0 of their pictures is the north edge). Slope sizes are taken
  // out here: inside a branch they are undefined
  vec2 groundX = dFdx(ground);
  vec2 groundY = dFdy(ground);
  float pixel = max(length(groundX), length(groundY));
  float detailed = 0.0;
  ${Array.from({ length: DETAIL_SLOTS }, (_, i) => `
  if (uDetailShown[${i}] > 0.0 && depthIn(uDetailBox[${i}], ground) >= 0.0) {
    vec4 box = uDetailBox[${i}];
    vec2 size = vec2(box.y - box.x, box.z - box.w);
    vec3 sharp = textureGrad(uDetail[${i}], vec2(ground.x - box.x, ground.y - box.w) / size, groundX / size, groundY / size).rgb;
    float shown = uDetailShown[${i}] * inCoast;
    colour = mix(colour, sharp, shown);
    detailed = max(detailed, shown);
  }`).join('')}
  float sea = texture2D(uSea, inBox(uExtent, ground)).r;

  // Closer than the picture's own pixels (10 m; 2.5 m in the tiles) the ground gets a grain, so it doesn't turn to a blur
  float close = 1.0 - mix(smoothstep(0.004, 0.016, pixel), smoothstep(0.0008, 0.0035, pixel), detailed);
  if (close > 0.0) {
    float grain = noise(ground * 95.0) * 0.5 + noise(ground * 240.0 + 7.0) * 0.32 + noise(ground * 610.0 + 3.0) * 0.18;
    colour *= 1.0 + (grain - 0.5) * 0.42 * close * (1.0 - sea);
  }

  // West of the picture the open sea goes on, in one colour
  colour = mix(colour, uDeepSea, smoothstep(-2.0, 14.0, uExtent.x + 12.0 - ground.x));

  // The sea takes the sky's light seen from low down, and moves a little: two layers of waves drift across each other,
  // lighter where they face the map's sun, darker behind, and the surf breathes. The waves are drawn larger from
  // farther away (between one size and the next it blends), so there is a slight movement at every zoom
  float grazing = pow(1.0 - clamp(-direction.y, 0.0, 1.0), 4.0);
  colour = mix(colour, uSky, sea * grazing * 0.22);
  if (uWavesShown > 0.0) {
    float level = log2(uViewDistance);
    float size = exp2(floor(level)) * 0.16;
    vec2 slope = mix(wavesAt(ground, size, groundX, groundY), wavesAt(ground, size * 2.0, groundX, groundY), fract(level));
    float light = dot(slope, vec2(-0.866, 0.5));             // the sun of the pictures, west-north-west
    float foam = smoothstep(0.40, 0.72, dot(colour, vec3(0.3, 0.5, 0.2)));
    float wash = sin(uTime * 0.7 + noise(ground * 4.0) * 9.0);
    vec3 moved = colour * (1.0 + 0.40 * light) + vec3(0.55, 0.62, 0.64) * pow(max(light, 0.0), 2.0) * 0.5;
    colour = mix(colour, mix(moved, colour * (0.95 + 0.07 * wash), foam), sea * uWavesShown);
  }

  // Mist: at the edges of what is mapped (but the sea's), in banks; with the distance; and over everything until the map is ready
  float banks = fbm(ground * 0.11 + 3.7);
  float inside = min(uExtent.y - ground.x, min(ground.y - uExtent.z, uExtent.w - ground.y));
  float edge = 1.0 - smoothstep(1.0, 15.0, inside + (banks - 0.5) * 20.0);
  float haze = 1.0 - exp(-pow(distance / uHazeDistance, 2.2));
  float veil = 1.0 - smoothstep(0.0, 0.45, uReveal * 1.45 - banks);
  float mist = 1.0 - (1.0 - edge) * (1.0 - haze) * (1.0 - veil);
  gl_FragColor = vec4(mix(colour, skyToward(direction), mist), 1.0);
  #include <colorspace_fragment>
}`;

const SKY_FRAGMENT = /* glsl */`
varying vec3 vPosition;
${SKY}
void main() {
  gl_FragColor = vec4(skyToward(normalize(vPosition - cameraPosition)), 1.0);
  #include <colorspace_fragment>
}`;

/** Grid lines along one axis: fine between `fineFrom` and `fineTo`, coarse to the data's ends, then the skirt */
function gridLines(from: number, to: number, fineFrom: number, fineTo: number): number[] {
  const lines: number[] = [];
  const add = (start: number, end: number, cell: number) => {
    const cells = Math.max(1, Math.round((end - start) / cell));
    for (let i = 0; i < cells; i++) lines.push(start + ((end - start) * i) / cells);
  };
  add(from - SKIRT, from, SKIRT / 4);
  add(from, fineFrom, COARSE_CELL);
  add(fineFrom, fineTo, FINE_CELL);
  add(fineTo, to, COARSE_CELL);
  add(to, to + SKIRT, SKIRT / 4);
  lines.push(to + SKIRT);
  return lines;
}

function buildRelief(heights: Heights): THREE.BufferGeometry {
  const { extent, coastExtent } = REGION;
  const xs = gridLines(extent.west, extent.east, coastExtent.west, coastExtent.east);
  const zs = gridLines(-extent.north, -extent.south, -coastExtent.north, -coastExtent.south);
  const positions = new Float32Array(xs.length * zs.length * 3);
  let at = 0;
  for (const z of zs) {
    for (const x of xs) {
      positions[at++] = x;
      positions[at++] = (heightAt(heights, x, z) / 1000) * EXAGGERATION;
      positions[at++] = z;
    }
  }
  const index = new Uint32Array((xs.length - 1) * (zs.length - 1) * 6);
  at = 0;
  for (let j = 0; j < zs.length - 1; j++) {
    for (let i = 0; i < xs.length - 1; i++) {
      const corner = j * xs.length + i;
      index.set([corner, corner + xs.length, corner + 1, corner + 1, corner + xs.length, corner + xs.length + 1], at);
      at += 6;
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  return geometry;
}

async function loadHeights(signal: AbortSignal): Promise<Heights> {
  const response = await fetch(assetUrl(REGION.heights), { signal });
  if (!response.ok || !response.body) throw new Error(`No se pudo descargar el relieve (HTTP ${response.status})`);
  const unzipped = response.body.pipeThrough(new DecompressionStream('gzip'));
  return decodeHeights(new Uint8Array(await new Response(unzipped).arrayBuffer()), REGION.heightColumns, REGION.heightRows);
}

const easeInOut = (t: number) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2);

/** Draws the map into `container`. `places` are what the opening view must show. Throws if there is no WebGL. */
export function createRegionScene(container: HTMLElement, places: LatLng[]): RegionScene {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  const canvas = renderer.domElement;
  canvas.style.display = 'block';
  canvas.tabIndex = 0;
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', 'Mapa en relieve de la costa. Las flechas del teclado lo mueven.');
  canvas.style.outline = 'none';
  container.appendChild(canvas);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 400);
  const controls = new MapControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.09;
  controls.rotateSpeed = 0.5;
  controls.zoomToCursor = true;
  controls.minDistance = MIN_DISTANCE;
  controls.maxDistance = MAX_DISTANCE;
  controls.maxPolarAngle = MAX_POLAR_ANGLE;
  controls.listenToKeyEvents(canvas);

  const box = ({ west, east, south, north }: typeof REGION.extent) => new THREE.Vector4(west, east, south, north);
  const uniforms = {
    uColour: { value: null as THREE.Texture | null },
    uCoast: { value: null as THREE.Texture | null },
    uSea: { value: null as THREE.Texture | null },
    uExtent: { value: box(REGION.extent) },
    uCoastExtent: { value: box(REGION.coastExtent) },
    uMist: { value: new THREE.Color('#d9dedb') },
    uSky: { value: new THREE.Color('#8fb0c4') },
    uHazeDistance: { value: 100 },
    uReveal: { value: 0 },
    uDeepSea: { value: new THREE.Color('#0c2c46') },
    uTime: { value: 0 },
    uWaves: { value: null as THREE.Texture | null },
    uWavesShown: { value: 0 },
    uViewDistance: { value: 10 },
    uDetail: { value: Array<THREE.Texture | null>(DETAIL_SLOTS).fill(null) },
    uDetailBox: { value: Array.from({ length: DETAIL_SLOTS }, () => new THREE.Vector4()) },
    uDetailShown: { value: Array<number>(DETAIL_SLOTS).fill(0) },
  };
  const material = new THREE.ShaderMaterial({ uniforms, vertexShader: VERTEX, fragmentShader: FRAGMENT });
  const sky = new THREE.Mesh(
    new THREE.SphereGeometry(200, 32, 24),
    new THREE.ShaderMaterial({ uniforms, vertexShader: VERTEX, fragmentShader: SKY_FRAGMENT, side: THREE.BackSide, depthWrite: false, depthTest: false }),
  );
  sky.renderOrder = -1;
  sky.frustumCulled = false;
  scene.add(sky);

  const abort = new AbortController();
  let heights: Heights | null = null;
  let relief: THREE.Mesh | null = null;
  let disposed = false;
  const groundAt = (x: number, z: number) => (heights ? (heightAt(heights, x, z) / 1000) * EXAGGERATION : 0);

  const stillness = window.matchMedia('(prefers-reduced-motion: reduce)');
  const listeners: ((heading: number) => void)[] = [];
  let width = 0;
  let height = 0;
  let insets: Insets = { top: 0, right: 0, bottom: 0, left: 0 };
  // How far the view's centre is moved off the canvas's, in pixels: where it is, and where it is going
  const shift = { x: 0, y: 0 };
  let flight: { from: View; to: View; lift: number; start: number } | null = null;
  // Until the visitor moves the map, it stays on the opening view when the window or the panels change
  let atHome = true;
  let revealStart = 0;
  let frame = 0;
  let lastTime = 0;
  // The sea moves: while the map shows and the visitor has not asked for less motion, a frame is drawn every SEA_FRAME_MS
  // even when nothing else changes
  let seaTimer = 0;
  let seaClock = 0;
  let lastSea = 0;
  let seaFrame = false;

  const currentView = (): View => {
    const offset = camera.position.clone().sub(controls.target);
    const distance = offset.length();
    return {
      x: controls.target.x, z: controls.target.z, distance,
      heading: THREE.MathUtils.radToDeg(Math.atan2(-offset.x, offset.z)),
      pitch: THREE.MathUtils.radToDeg(Math.asin(offset.y / distance)),
    };
  };
  const setView = ({ x, z, distance, heading, pitch }: View, target: THREE.PerspectiveCamera = camera) => {
    const h = THREE.MathUtils.degToRad(heading);
    const p = THREE.MathUtils.degToRad(pitch);
    target.position.set(x - Math.sin(h) * Math.cos(p) * distance, Math.sin(p) * distance, z + Math.cos(h) * Math.cos(p) * distance);
    target.lookAt(x, 0, z);
    target.updateMatrixWorld();
    if (target === camera) controls.target.set(x, 0, z);
  };

  // The free part of the canvas, between the panels
  const free = () => ({
    width: Math.max(width - insets.left - insets.right, 120),
    height: Math.max(height - insets.top - PIN_ROOM - insets.bottom, 120),
  });
  const shiftGoal = () => ({ x: (insets.left - insets.right) / 2, y: (insets.top + PIN_ROOM - insets.bottom) / 2 });

  /** The view of a list of places from a bearing and a slope that fits them in the free part of the canvas */
  const viewFitting = (points: MapPoint[], heading: number, pitch: number, margin: number): View => {
    const area = free();
    const trial = new THREE.PerspectiveCamera(camera.fov, width / height, camera.near, camera.far);
    const halfWidth = Math.max(area.width / 2 - margin, 40) / (width / 2);
    const halfHeight = Math.max(area.height / 2 - margin, 40) / (height / 2);
    const view: View = {
      x: points.reduce((sum, p) => sum + p.x, 0) / points.length,
      z: points.reduce((sum, p) => sum + p.z, 0) / points.length,
      distance: MIN_DISTANCE * 2, heading, pitch,
    };
    const corner = new THREE.Vector3();
    const h = THREE.MathUtils.degToRad(heading);
    // Centre what it sees, then step back until it fits; a few rounds settle both
    for (let round = 0; round < 40; round++) {
      setView(view, trial);
      const seen = { left: Infinity, right: -Infinity, bottom: Infinity, top: -Infinity };
      let behind = false;
      for (const point of points) {
        corner.set(point.x, point.y, point.z).applyMatrix4(trial.matrixWorldInverse);
        if (corner.z > -0.5) behind = true;
        corner.applyMatrix4(trial.projectionMatrix);
        seen.left = Math.min(seen.left, corner.x);
        seen.right = Math.max(seen.right, corner.x);
        seen.bottom = Math.min(seen.bottom, corner.y);
        seen.top = Math.max(seen.top, corner.y);
      }
      if (behind) {
        view.distance *= 1.5;
        continue;
      }
      const reach = view.distance * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
      const right = ((seen.left + seen.right) / 2) * reach * trial.aspect;
      const forward = (((seen.bottom + seen.top) / 2) * reach) / Math.sin(THREE.MathUtils.degToRad(pitch));
      view.x += (Math.cos(h) * right + Math.sin(h) * forward) * 0.8;
      view.z += (Math.sin(h) * right - Math.cos(h) * forward) * 0.8;
      const fill = Math.max((seen.right - seen.left) / 2 / halfWidth, (seen.top - seen.bottom) / 2 / halfHeight);
      view.distance = THREE.MathUtils.clamp(view.distance * THREE.MathUtils.lerp(1, fill, 0.8), PLACE_DISTANCE, MAX_DISTANCE);
    }
    return view;
  };

  const pointAt = (place: LatLng): MapPoint => {
    const { x, z } = toMap(place);
    return { x, y: groundAt(x, z), z };
  };
  // On a wide screen from the sea, with the coast running across and the hills behind it; on a narrow one along the coast
  const homeView = (): View => {
    const area = free();
    const points = places.map(pointAt);
    const margin = Math.min(90, area.width * 0.14);
    return area.width > area.height * 1.1
      ? viewFitting(points, 62, HOME_PITCH, margin)
      : viewFitting(points, 14, 50, margin);
  };

  const invalidate = () => {
    seaFrame = false;
    if (!frame && !disposed) frame = requestAnimationFrame(draw);
  };
  const scheduleSea = () => {
    window.clearTimeout(seaTimer);
    if (disposed || stillness.matches || document.hidden || !relief) return;
    seaTimer = window.setTimeout(() => {
      if (frame) return;
      invalidate();
      seaFrame = true;
    }, SEA_FRAME_MS);
  };
  const onVisibility = () => {
    lastSea = 0;
    if (!document.hidden) invalidate();
  };
  document.addEventListener('visibilitychange', onVisibility);

  const fly = (to: View) => {
    const from = currentView();
    // The short way round
    from.heading = to.heading + THREE.MathUtils.euclideanModulo(from.heading - to.heading + 180, 360) - 180;
    if (stillness.matches) {
      setView(to);
    } else {
      // Far from here it rises on the way, so the coast passes below instead of rushing by
      const travel = Math.hypot(to.x - from.x, to.z - from.z);
      const lift = Math.max(0, Math.log((travel * 1.3) / Math.max(from.distance, to.distance)));
      flight = { from, to, lift, start: 0 };
    }
    invalidate();
  };

  /** Keeps the view on the mapped coast and the camera off the ground */
  const keepInLimits = () => {
    const { target } = controls;
    const x = THREE.MathUtils.clamp(target.x, TARGET_LIMITS.west, TARGET_LIMITS.east);
    const z = THREE.MathUtils.clamp(target.z, -TARGET_LIMITS.north, -TARGET_LIMITS.south);
    camera.position.x += x - target.x;
    camera.position.z += z - target.z;
    target.set(x, 0, z);
    camera.position.y = Math.max(camera.position.y, groundAt(camera.position.x, camera.position.z) + CLEARANCE);
  };

  // The sharper tiles in their slots. A tile keeps its slot while it is among the nearest; a new one takes the slot of one
  // that no longer is
  const slots: { path: string; texture: THREE.Texture | null; shownFrom: number }[] = Array.from({ length: DETAIL_SLOTS }, () => ({ path: '', texture: null, shownFrom: 0 }));
  const failedTiles = new Set<string>();
  const loadTile = async (slot: number, { path, box: tileBox }: DetailTile) => {
    try {
      const response = await fetch(assetUrl(path), { signal: abort.signal });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      // Decoded off the main thread, so the map doesn't stop while one arrives
      const image = await createImageBitmap(await response.blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
      if (disposed || slots[slot].path !== path) {
        image.close();
        return;
      }
      const texture = new THREE.Texture(image);
      texture.flipY = false;
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      texture.onUpdate = () => image.close();
      texture.needsUpdate = true;
      slots[slot].texture = texture;
      slots[slot].shownFrom = 0;
      uniforms.uDetail.value[slot] = texture;
      uniforms.uDetailBox.value[slot].copy(box(tileBox));
      invalidate();
    } catch (error) {
      // The 10 m picture stays there
      if (!disposed) {
        failedTiles.add(path);
        slots[slot].path = '';
        console.warn(`Map detail ${path} failed to load`, error);
      }
    }
  };
  const updateDetail = (distance: number, time: number): boolean => {
    if (!flight && distance < DETAIL_FROM) {
      const wanted = detailTilesNear(controls.target.x, controls.target.z, distance * 0.9, DETAIL_SLOTS).filter(({ path }) => !failedTiles.has(path));
      for (const tile of wanted) {
        if (slots.some(({ path }) => path === tile.path)) continue;
        const slot = slots.findIndex(({ path }) => !path || !wanted.some(other => other.path === path));
        if (slot < 0) break;
        slots[slot].texture?.dispose();
        slots[slot] = { path: tile.path, texture: null, shownFrom: 0 };
        uniforms.uDetail.value[slot] = null;
        uniforms.uDetailShown.value[slot] = 0;
        void loadTile(slot, tile);
      }
    }
    let fading = false;
    slots.forEach((slot, i) => {
      if (!slot.texture) return;
      slot.shownFrom ||= time;
      uniforms.uDetailShown.value[i] = stillness.matches ? 1 : Math.min((time - slot.shownFrom) / DETAIL_FADE_MS, 1);
      if (uniforms.uDetailShown.value[i] < 1) fading = true;
    });
    return fading;
  };

  const draw = (time: number) => {
    frame = 0;
    if (disposed || !width || !height) return;
    const elapsed = lastTime ? Math.min(time - lastTime, 100) : 16;
    const seaOnly = seaFrame;
    seaFrame = false;
    let more = false;

    if (flight) {
      flight.start ||= time;
      const t = Math.min((time - flight.start) / FLIGHT_MS, 1);
      const s = easeInOut(t);
      const { from, to, lift } = flight;
      const mix = (key: keyof View) => THREE.MathUtils.lerp(from[key], to[key], s);
      setView({
        x: mix('x'), z: mix('z'), heading: mix('heading'), pitch: mix('pitch'),
        distance: Math.exp(THREE.MathUtils.lerp(Math.log(from.distance), Math.log(to.distance), s) + lift * 4 * s * (1 - s)),
      });
      if (t === 1) flight = null;
      more = true;
    } else if (controls.update()) {
      more = true;
    }
    keepInLimits();

    // Glide the view's centre to the middle of what the panels leave free
    const goal = shiftGoal();
    const ease = stillness.matches ? 1 : 1 - Math.exp(-elapsed / 110);
    shift.x += (goal.x - shift.x) * ease;
    shift.y += (goal.y - shift.y) * ease;
    if (Math.hypot(goal.x - shift.x, goal.y - shift.y) > 0.5) more = true;
    else Object.assign(shift, goal);
    camera.setViewOffset(width, height, -shift.x, -shift.y, width, height);

    if (relief && uniforms.uReveal.value < 1) {
      revealStart ||= time;
      uniforms.uReveal.value = stillness.matches ? 1 : Math.min((time - revealStart) / REVEAL_MS, 1);
      more = true;
    }
    if (!stillness.matches) {
      seaClock += lastSea ? Math.min(time - lastSea, 250) / 1000 : 0;
      lastSea = time;
      uniforms.uTime.value = seaClock;
    }
    // The haze keeps its place in the picture, near or far
    const distance = camera.position.distanceTo(controls.target);
    uniforms.uHazeDistance.value = 30 + distance * 2.4;
    uniforms.uViewDistance.value = distance;
    if (uniforms.uWaves.value && uniforms.uWavesShown.value < 1) uniforms.uWavesShown.value = Math.min(uniforms.uWavesShown.value + elapsed / 1500, 1);
    if (relief && updateDetail(distance, time)) more = true;
    sky.position.copy(camera.position);
    camera.updateMatrixWorld();
    renderer.render(scene, camera);
    // The pins only when the view may have changed, not for the sea's own frames
    if (!seaOnly) {
      const { heading } = currentView();
      listeners.forEach(listener => listener(heading));
    }

    lastTime = more ? time : 0;
    if (more) invalidate();
    else scheduleSea();
  };

  const resize = () => {
    width = container.clientWidth;
    height = container.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    if (atHome && !flight) setView(homeView());
    invalidate();
  };
  const observer = new ResizeObserver(resize);
  observer.observe(container);

  controls.addEventListener('change', invalidate);
  // The visitor takes over, also in the middle of a flight
  controls.addEventListener('start', () => {
    atHome = false;
    flight = null;
  });

  const loadPicture = async (path: string) => {
    const texture = await new THREE.TextureLoader().loadAsync(assetUrl(path));
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    return texture;
  };
  const load = async () => {
    const [colour, coast, loadedHeights] = await Promise.all([
      loadPicture(REGION.colour), loadPicture(REGION.coast), loadHeights(abort.signal),
    ]);
    if (disposed) {
      colour.dispose();
      coast.dispose();
      return;
    }
    heights = loadedHeights;
    // Row 0 of the heights is the north edge; a data texture starts from the south
    const { columns, rows } = heights;
    const seaRows = new Uint8Array(columns * rows);
    for (let j = 0; j < rows; j++) seaRows.set(heights.sea.subarray(j * columns, (j + 1) * columns), (rows - 1 - j) * columns);
    const sea = new THREE.DataTexture(seaRows, columns, rows, THREE.RedFormat);
    sea.minFilter = THREE.LinearFilter;
    sea.magFilter = THREE.LinearFilter;
    sea.unpackAlignment = 1;
    sea.needsUpdate = true;
    uniforms.uColour.value = colour;
    uniforms.uCoast.value = coast;
    uniforms.uSea.value = sea;
    relief = new THREE.Mesh(buildRelief(heights), material);
    scene.add(relief);
    if (atHome && width) setView(homeView());
    invalidate();
    // The waves come after the map; without them the sea is still
    if (stillness.matches) return;
    new THREE.TextureLoader().loadAsync(WAVES_URL).then(waves => {
      if (disposed) {
        waves.dispose();
        return;
      }
      waves.wrapS = waves.wrapT = THREE.RepeatWrapping;
      waves.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      uniforms.uWaves.value = waves;
      invalidate();
    }).catch((error: unknown) => console.warn('The sea stays still:', error));
  };

  const projected = new THREE.Vector3();
  return {
    ready: load(),
    pointAt,
    project({ x, y, z }) {
      projected.set(x, y, z);
      const distance = projected.distanceTo(camera.position);
      projected.project(camera);
      const px = (projected.x * 0.5 + 0.5) * width;
      const py = (-projected.y * 0.5 + 0.5) * height;
      return { x: px, y: py, distance, onScreen: projected.z < 1 && px > -40 && px < width + 40 && py > -10 && py < height + 80 };
    },
    onFrame(listener) {
      listeners.push(listener);
      invalidate();
    },
    setInsets(next) {
      insets = next;
      if (atHome && !flight && width) setView(homeView());
      invalidate();
    },
    flyTo(list) {
      atHome = false;
      const points = list.map(pointAt);
      const { heading } = currentView();
      const to = points.length === 1
        ? { x: points[0].x, z: points[0].z, distance: PLACE_DISTANCE, heading, pitch: PLACE_PITCH }
        : viewFitting(points, heading, HOME_PITCH + 6, 110);
      fly(to);
    },
    flyHome() {
      atHome = true;
      fly(homeView());
    },
    zoom(factor) {
      atHome = false;
      const view = flight?.to ?? currentView();
      fly({ ...view, distance: THREE.MathUtils.clamp(view.distance * factor, MIN_DISTANCE, MAX_DISTANCE) });
    },
    faceNorth() {
      atHome = false;
      fly({ ...(flight?.to ?? currentView()), heading: 0 });
    },
    dispose() {
      disposed = true;
      abort.abort();
      cancelAnimationFrame(frame);
      window.clearTimeout(seaTimer);
      document.removeEventListener('visibilitychange', onVisibility);
      observer.disconnect();
      controls.dispose();
      uniforms.uColour.value?.dispose();
      uniforms.uCoast.value?.dispose();
      uniforms.uSea.value?.dispose();
      slots.forEach(({ texture }) => texture?.dispose());
      uniforms.uWaves.value?.dispose();
      relief?.geometry.dispose();
      material.dispose();
      sky.geometry.dispose();
      sky.material.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      canvas.remove();
    },
  };
}

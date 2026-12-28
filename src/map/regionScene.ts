import * as THREE from 'three';
import { MapControls } from 'three/examples/jsm/controls/MapControls.js';
import { assetUrl } from '@/utils/assetUrl';
import { decodeHeights, detailTilesNear, REGION, toMap, type HeightGrid, type Heights, type LatLng } from './region';
import { createLife, type SeenWhale } from './life';
import { buildRelief, landAt } from './relief';
import { SHORE_REACH } from './shore';
import type { ShoreAnswer, ShoreRequest, TileAnswer, TileRequest } from './tiles.worker';

// The map: the region's relief under its satellite picture, dissolving into sea mist at the edges. It draws a frame when
// something changes, and goes on at rest for the sea and what lives on the map. Kilometres, x east, y up, z south.

// Where the mist closes in: the data's box with its corners rounded off, and more open sea to the west, where the drawn
// sea goes on past the picture
const MIST_BOX = { ...REGION.extent, west: REGION.extent.west - 12 };
const MIST_CORNER = 24;

// The sharper tiles: how many are drawn at once (each has its own texture unit), from how close they are loaded, how far
// around at least, and how long one takes to fade in
const DETAIL_SLOTS = 6;
const DETAIL_FROM = 16;
const DETAIL_REACH = 3;
const DETAIL_FADE_MS = 500;

// Where the camera may go. It keeps looking at a point on this piece of coast
const TARGET_LIMITS = { west: -10, east: 14, south: -23, north: 19 };
const MIN_DISTANCE = 1.4;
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
// At rest, the least time from one frame to the next: every frame of the screen is drawn, or every other one where they
// come faster than 90 a second. (With 20 a second birds and boats went in jerks as soon as the map stood still.) About 20
// a second are enough while a panel hides more than MOSTLY of the map, and are all that is asked of a device that can't
// keep up, where more than LATE_MS go by between two
const REST_FRAME_MS = 10.5;
const SLOW_REST_FRAME_MS = 40;
const MOSTLY = 0.7;
const LATE_MS = 22;
// How long a whale that comes up to breathe is named, and how long none is after it: a hint now and then
const NAMED_MS = 7000;
const UNNAMED_MS = 25000;
const WAVES_URL = '/textures/sea_normals.png';
// As the page's own background (--color-mist in globals.css)
const MIST = '#d9dedb';

// What a view is: the point on the ground it looks at, from how far, toward which compass bearing and how steeply down
// (degrees)
interface View { x: number; z: number; distance: number; heading: number; pitch: number }

// The part of the canvas that panels cover, in pixels from each side: views are centred in the rest
export interface Insets { top: number; right: number; bottom: number; left: number }

// A piece of the canvas that nothing shows through, in pixels from its top left corner, and the canvas it was measured on
export interface Covered { left: number; top: number; right: number; bottom: number; width: number; height: number }

export interface MapPoint { x: number; y: number; z: number }
export interface Projected { x: number; y: number; onScreen: boolean; distance: number }

export interface RegionScene {
  // What it draws on: it takes the mouse, the fingers and the keys
  canvas: HTMLCanvasElement;
  // Once the relief and its pictures are there
  ready: Promise<void>;
  // A place on the ground, for project()
  pointAt: (place: LatLng) => MapPoint;
  // Where a point falls on the canvas, in pixels
  project: (point: MapPoint) => Projected;
  // Called after every frame drawn, with the compass bearing up the screen (degrees)
  onFrame: (listener: (heading: number) => void) => void;
  // Called while a whale should be named, with where under it on the canvas (pixels), and with null when none should be
  onWhale: (listener: (at: { x: number; y: number } | null) => void) => void;
  setInsets: (insets: Insets) => void;
  // What an opaque panel hides, which is then not drawn; null while the panel moves
  setCovered: (covered: Covered | null) => void;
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
// Less than one step of the screen's colours, so the sky's and the mist's slow gradients don't show as bands
float dither(vec2 pixel) {
  return (fract(52.9829189 * fract(dot(pixel, vec2(0.06711056, 0.00583715)))) - 0.5) / 255.0;
}
uniform vec3 uMist;
uniform vec3 uSky;
// Toward the sun painted into the pictures (tools/region_map.py): west-north-west, 26 degrees up
const vec3 SUN = vec3(-0.778, 0.438, -0.449);
// The mist all around, opening to the sky just above the horizon, a little warmer on the sun's side
vec3 skyToward(vec3 direction) {
  float sunward = max(dot(direction.xz / max(length(direction.xz), 0.0001), normalize(SUN.xz)), 0.0);
  vec3 low = uMist * mix(vec3(1.0), vec3(1.04, 1.01, 0.97), sunward * sunward);
  return mix(low, uSky, smoothstep(-0.01, 0.24, direction.y));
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
}`;

// The mist's banks, worked out once into a picture that repeats every BANKS_CELLS cells of its coarsest noise: how thick
// they are (red), and how much of the sun a spot gets past the bank beside it (green, 0.5 level)
const BANKS_CELLS = 16;
const BANKS_PIXELS = 1024;
const BANKS_FRAGMENT = /* glsl */`
varying vec2 vUv;
float hash(vec2 p) {
  vec3 q = fract(vec3(mod(p, ${BANKS_CELLS.toFixed(1)}).xyx) * 0.1031 + 0.37);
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
    p = mat2(2.0, 1.0, -1.0, 2.0) * p;     // whole numbers, so every layer repeats with the picture
    weight *= 0.5;
  }
  return sum;
}
void main() {
  vec2 p = vUv * ${BANKS_CELLS.toFixed(1)};
  float body = fbm(p);
  gl_FragColor = vec4(body, 0.5 + body - fbm(p + 0.22 * vec2(-0.866, 0.5)), 0.0, 1.0);
}`;

const FRAGMENT = /* glsl */`
uniform sampler2D uColour;
uniform sampler2D uCoast;
uniform sampler2D uSea;
uniform sampler2D uCoastSea;
uniform vec4 uExtent;       // west, east, south, north
uniform vec4 uCoastExtent;
uniform vec4 uCoastSeaBox;
uniform sampler2D uDetail[${DETAIL_SLOTS}];
uniform vec4 uDetailBox[${DETAIL_SLOTS}];
uniform float uDetailShown[${DETAIL_SLOTS}];
uniform vec4 uMistBox;
uniform float uHazeDistance;
uniform float uReveal;
uniform vec3 uDeepSea;
uniform sampler2D uWaves;
uniform float uWavesShown;
uniform float uViewDistance;
uniform float uTime;        // seconds, for the sea; it stands still when the visitor asked for less motion
uniform sampler2D uBanks;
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
// The same for a box with round corners
float depthInRounded(vec4 box, float corner, vec2 east_north) {
  vec2 past = abs(east_north - 0.5 * (box.xz + box.yw)) - 0.5 * (box.yw - box.xz) + corner;
  return corner - length(max(past, 0.0)) - min(max(past.x, past.y), 0.0);
}
// A size over the ground as the banks' picture counts it
const float BANKS = 1.0 / ${BANKS_CELLS.toFixed(1)};
void main() {
  vec2 ground = vec2(vPosition.x, -vPosition.z);
  vec3 toEye = cameraPosition - vPosition;
  float distance = length(toEye);
  vec3 direction = -toEye / distance;
  // Slope sizes are taken here: inside a branch they are undefined
  vec2 groundX = dFdx(ground);
  vec2 groundY = dFdy(ground);

  // Mist: in banks round the edges of what is mapped, drifting in from the sea; and over everything until the map is ready
  vec2 drift = uTime * vec2(0.030, 0.018);
  float inside = depthInRounded(uMistBox, ${MIST_CORNER.toFixed(1)}, ground);
  float mist = 0.0;
  // (25 km in, not even the farthest bank reaches: most of the map skips the work)
  if (inside < 25.0 || uReveal < 1.0) {
    float scale = 0.11 * BANKS;
    float banks = textureGrad(uBanks, (ground - drift) * scale, groundX * scale, groundY * scale).r;
    float edge = 1.0 - smoothstep(1.0, 15.0, inside + (banks - 0.5) * 20.0);
    float veil = 1.0 - smoothstep(0.0, 0.45, uReveal * 1.45 - banks);
    mist = 1.0 - (1.0 - edge) * (1.0 - veil);
  }

  // The air between: it takes the red out of what is far and puts blue in, before everything goes pale
  vec3 air = skyToward(direction);
  float haze = pow(distance / uHazeDistance, 2.2);
  vec3 colour = air;

  if (mist < 1.0) {
    // The region's picture and sea, and over them the coast's: where that covers them they aren't read, which saves time
    float inCoast = smoothstep(0.0, 0.8, depthIn(uCoastExtent, ground));
    float sea = 0.0;
    vec4 atCoast = vec4(0.0);      // see shorePicture (shore.ts)
    if (inCoast < 1.0) {
      vec2 size = uExtent.yw - uExtent.xz;
      colour = textureGrad(uColour, inBox(uExtent, ground), groundX / size, groundY / size).rgb;
      sea = textureLod(uSea, inBox(uExtent, ground), 0.0).r;
    }
    if (inCoast > 0.0) {
      vec2 size = uCoastExtent.yw - uCoastExtent.xz;
      colour = mix(colour, textureGrad(uCoast, inBox(uCoastExtent, ground), groundX / size, groundY / size).rgb, inCoast);
      atCoast = textureLod(uCoastSea, inBox(uCoastSeaBox, ground), 0.0);
      sea = mix(sea, atCoast.r, inCoast);
    }
    // The sharper tiles over it, where they are loaded (row 0 of their pictures is the north edge)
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

    // Closer than the picture's own pixels (10 m; 2.5 m in the tiles) the ground gets a grain, so it doesn't turn to a blur
    float pixel = max(length(groundX), length(groundY));
    float close = (1.0 - mix(smoothstep(0.004, 0.016, pixel), smoothstep(0.0008, 0.0035, pixel), detailed)) * (1.0 - sea);
    if (close > 0.0) {
      float grain = noise(ground * 95.0) * 0.5 + noise(ground * 240.0 + 7.0) * 0.32 + noise(ground * 610.0 + 3.0) * 0.18;
      colour *= 1.0 + (grain - 0.5) * 0.42 * close;
    }

    // West of the picture the open sea goes on, in one colour
    colour = mix(colour, uDeepSea, smoothstep(-2.0, 14.0, uExtent.x + 12.0 - ground.x));

    if (sea > 0.0) {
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
        vec3 moved = colour * (1.0 + 0.40 * light) + vec3(0.55, 0.62, 0.64) * pow(max(light, 0.0), 2.0) * 0.5;
        // The sun's glitter on the water, looking toward it
        vec3 facet = normalize(vec3(-slope.x * 0.30, 1.0, slope.y * 0.30));
        float glitter = pow(max(dot(facet, normalize(SUN - direction)), 0.0), 160.0);
        moved += vec3(1.0, 0.9, 0.74) * glitter * 0.16;
        float foam = smoothstep(0.40, 0.72, dot(colour, vec3(0.3, 0.5, 0.2)));
        // Waves come in to the shore, drawn farther apart from farther away: each a band of foam, ragged where it thins out
        // behind, that grows as it comes. In the surf of the picture the foam comes with them and goes
        float apart = 0.03 + 0.008 * uViewDistance;
        float waves = atCoast.g * atCoast.g * ${SHORE_REACH.toFixed(1)} / apart;
        float surf = max(1.0 - 0.5 * waves, foam);
        if (surf > 0.0 && atCoast.b + atCoast.a > 0.0) {
          float coming = waves + uTime * 0.11;
          float wave = floor(coming);
          float since = coming - wave;                    // 0 at its front, 1 at the next one's
          float strength = surf * mix(atCoast.b, atCoast.a, 0.5 + 0.5 * sin(wave * 2.4)) * inCoast;
          float broken = smoothstep(0.0, 0.12, since) * smoothstep(0.0, 0.55, strength - 1.5 * since + 0.6 * light);
          // Not over rocks and sand, which the sea's coarser outline takes in here and there: they aren't blue
          moved = mix(moved, vec3(0.70, 0.78, 0.79), broken * 0.8 * smoothstep(0.0, 0.05, colour.b - colour.r));
          foam *= 0.72 + 0.28 * broken;
        }
        if (foam > 0.0) moved = mix(moved, colour, foam);
        colour = mix(colour, moved, sea * uWavesShown);
      }
    }
    colour = mix(air, colour, exp(-haze * vec3(0.72, 1.0, 1.36)));
  }

  if (mist > 0.0) {
    // From above the banks have a lit and a shaded side; far out they flatten into the air
    float scale = 0.075 * BANKS;
    vec2 bank = textureGrad(uBanks, (ground - drift * 0.7) * scale + 0.41, groundX * scale, groundY * scale).rg;
    float shown = (1.0 - smoothstep(12.0, 48.0, -inside)) * exp(-haze * 0.9);
    vec3 top = air * (1.0 + shown * clamp((bank.g - 0.5) * 1.1, -0.16, 0.10));
    top *= mix(vec3(1.0), vec3(0.87, 0.92, 0.96), shown * smoothstep(0.55, 0.25, bank.r));
    colour = mix(colour, top, mist);
  }
  gl_FragColor = vec4(colour, 1.0);
  #include <colorspace_fragment>
  gl_FragColor.rgb += dither(gl_FragCoord.xy);
}`;

// A rectangle of the screen (left, bottom, right, top, from -1 to 1), nearer than anything
const COVER_VERTEX = /* glsl */`
uniform vec4 uCover;
void main() {
  gl_Position = vec4(mix(uCover.xy, uCover.zw, uv), -1.0, 1.0);
}`;

const SKY_FRAGMENT = /* glsl */`
varying vec3 vPosition;
${SKY}
void main() {
  gl_FragColor = vec4(skyToward(normalize(vPosition - cameraPosition)), 1.0);
  #include <colorspace_fragment>
  gl_FragColor.rgb += dither(gl_FragCoord.xy);
}`;

async function loadHeights(grid: HeightGrid, signal: AbortSignal): Promise<Heights> {
  const response = await fetch(assetUrl(grid.file), { signal });
  if (!response.ok || !response.body) throw new Error(`No se pudo descargar el relieve (HTTP ${response.status})`);
  const unzipped = response.body.pipeThrough(new DecompressionStream('gzip'));
  return decodeHeights(new Uint8Array(await new Response(unzipped).arrayBuffer()), grid);
}

/** A grid of cells as a picture, row by row from the south-west; one byte a cell, or four */
function gridTexture(pixels: Uint8Array<ArrayBuffer>, { columns, rows }: { columns: number; rows: number }): THREE.DataTexture {
  const texture = new THREE.DataTexture(pixels, columns, rows, pixels.length > columns * rows ? THREE.RGBAFormat : THREE.RedFormat);
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.unpackAlignment = 1;
  texture.needsUpdate = true;
  return texture;
}

/** How much of each cell of a grid is sea */
function seaTexture(heights: Heights): THREE.DataTexture {
  const { columns, rows, sea } = heights;
  // Row 0 of the heights is the north edge
  const seaRows = new Uint8Array(columns * rows);
  for (let j = 0; j < rows; j++) seaRows.set(sea.subarray(j * columns, (j + 1) * columns), (rows - 1 - j) * columns);
  return gridTexture(seaRows, heights);
}

/** The picture of the mist's banks (BANKS_FRAGMENT) */
function drawBanks(renderer: THREE.WebGLRenderer): THREE.WebGLRenderTarget {
  const target = new THREE.WebGLRenderTarget(BANKS_PIXELS, BANKS_PIXELS, {
    wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, minFilter: THREE.LinearMipmapLinearFilter, generateMipmaps: true, depthBuffer: false,
    anisotropy: Math.min(4, renderer.capabilities.getMaxAnisotropy()),
  });
  const quad = new THREE.Mesh(
    new THREE.PlaneGeometry(2, 2),
    new THREE.ShaderMaterial({ vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }', fragmentShader: BANKS_FRAGMENT, depthTest: false }),
  );
  quad.frustumCulled = false;
  renderer.setRenderTarget(target);
  renderer.render(quad, new THREE.Camera());
  renderer.setRenderTarget(null);
  quad.geometry.dispose();
  quad.material.dispose();
  return target;
}

const easeInOut = (t: number) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2);

/** Draws the map into `container`. `places` are what the opening view must show. Throws if there is no WebGL. */
export function createRegionScene(container: HTMLElement, places: LatLng[]): RegionScene {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(MIST);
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

  const banks = drawBanks(renderer);

  const box = ({ west, east, south, north }: typeof REGION.extent) => new THREE.Vector4(west, east, south, north);
  const uniforms = {
    uColour: { value: null as THREE.Texture | null },
    uCoast: { value: null as THREE.Texture | null },
    uSea: { value: null as THREE.Texture | null },
    uCoastSea: { value: null as THREE.Texture | null },
    uExtent: { value: box(REGION.extent) },
    uCoastExtent: { value: box(REGION.coastExtent) },
    uCoastSeaBox: { value: box(REGION.coastHeights.box) },
    uMistBox: { value: box(MIST_BOX) },
    uMist: { value: new THREE.Color(MIST) },
    uSky: { value: new THREE.Color('#86adc6') },
    uHazeDistance: { value: 100 },
    uReveal: { value: 0 },
    uDeepSea: { value: new THREE.Color('#0c2c46') },
    uTime: { value: 0 },
    uWaves: { value: null as THREE.Texture | null },
    uWavesShown: { value: 0 },
    uBanks: { value: banks.texture },
    uViewDistance: { value: 10 },
    uDetail: { value: Array<THREE.Texture | null>(DETAIL_SLOTS).fill(null) },
    uDetailBox: { value: Array.from({ length: DETAIL_SLOTS }, () => new THREE.Vector4()) },
    uDetailShown: { value: Array<number>(DETAIL_SLOTS).fill(0) },
  };
  const material = new THREE.ShaderMaterial({ uniforms, vertexShader: VERTEX, fragmentShader: FRAGMENT });
  // The sky last, only where nothing stands before it
  const sky = new THREE.Mesh(
    new THREE.SphereGeometry(camera.far * 0.95, 32, 24),
    new THREE.ShaderMaterial({ uniforms, vertexShader: VERTEX, fragmentShader: SKY_FRAGMENT, side: THREE.BackSide, depthWrite: false }),
  );
  sky.renderOrder = 2;
  sky.frustumCulled = false;
  scene.add(sky);

  // Under the panel there is no need to draw: a rectangle without colour goes first, and what is behind it is skipped
  const cover = new THREE.Mesh(
    new THREE.PlaneGeometry(2, 2),
    new THREE.ShaderMaterial({
      uniforms: { uCover: { value: new THREE.Vector4() } }, vertexShader: COVER_VERTEX, fragmentShader: 'void main() { gl_FragColor = vec4(0.0); }',
      colorWrite: false, depthFunc: THREE.AlwaysDepth,
    }),
  );
  cover.renderOrder = -1;
  cover.frustumCulled = false;
  cover.visible = false;
  scene.add(cover);

  // What moves on the sea and in the air
  const life = createLife({ text: SKY, noise: NOISE, uniforms });
  let lifeShown = 0;
  // The whale that is named: the one pointed at, or else now and then one that has come up to breathe, since `namedAt`
  let named: SeenWhale | null = null;
  let namedAt = -Infinity;
  let whaleListener: ((at: { x: number; y: number } | null) => void) | null = null;
  // Where the mouse is over the map, or where a finger last tapped it and until when that counts
  let pointer: { x: number; y: number; until: number } | null = null;
  scene.add(life.mesh);

  const abort = new AbortController();
  let heights: { region: Heights; coast: Heights } | null = null;
  let relief: THREE.Group | null = null;
  let disposed = false;
  const groundAt = (x: number, z: number) => (heights ? landAt(heights, x, z) : 0);

  const stillness = window.matchMedia('(prefers-reduced-motion: reduce)');
  const listeners: ((heading: number) => void)[] = [];
  const projected = new THREE.Vector3();
  let width = 0;
  let height = 0;
  let insets: Insets = { top: 0, right: 0, bottom: 0, left: 0 };
  let covered: Covered | null = null;
  // The share of the canvas that is covered
  let hidden = 0;
  // How far the view's centre is moved off the canvas's, in pixels: where it is, and where it is going
  const shift = { x: 0, y: 0 };
  let flight: { from: View; to: View; lift: number; start: number } | null = null;
  // Until the visitor moves the map, it stays on the opening view when the window or the panels change
  let atHome = true;
  let revealStart = 0;
  let frame = 0;
  let lastTime = 0;
  // The sea and what lives on the map move by themselves: while it shows and the visitor has not asked for less motion, it
  // goes on drawing when nothing else changes. `resting`: the next frame is only for them. `gap`: the usual time between
  // such frames since the map last moved
  let seaClock = 0;
  let lastSea = 0;
  let resting = false;
  let gap = 0;
  // Where the camera was in the last frame. The controls report a change in every frame while it is at its nearest or its
  // farthest, for a rounding, and the map would never come to rest: a change only counts when the camera has moved
  const drawnFrom = { position: new THREE.Vector3(), quaternion: new THREE.Quaternion() };
  const hasMoved = () => camera.position.distanceToSquared(drawnFrom.position) > 1e-12 || 1 - Math.abs(camera.quaternion.dot(drawnFrom.quaternion)) > 1e-12;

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

  const placeCover = () => {
    cover.visible = false;
    hidden = 0;
    if (!covered || !width || !height) return;
    const { left, top, right, bottom } = covered;
    // When the window changes size the panel has moved before anyone says so. A phone's bars shift it by less than its margin
    if (Math.abs(covered.width - width) > 1 || Math.abs(covered.height - height) > 16) return;
    cover.visible = right > left && bottom > top;
    if (cover.visible) hidden = ((right - left) * (bottom - top)) / (width * height);
    cover.material.uniforms.uCover.value.set((2 * left) / width - 1, 1 - (2 * bottom) / height, (2 * right) / width - 1, 1 - (2 * top) / height);
  };

  const invalidate = () => {
    resting = false;
    if (!frame && !disposed) frame = requestAnimationFrame(draw);
  };
  const goOnAtRest = () => {
    if (stillness.matches || document.hidden || !relief) return;
    invalidate();
    resting = true;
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
  // They come from a worker in strips (tiles.worker.ts), and each frame hands one on: a whole tile would stop the map
  const tileWorker = new Worker(new URL('./tiles.worker.ts', import.meta.url));
  const arriving: { path: string; strips: ImageBitmap[]; texture: THREE.Texture | null; row: number }[] = [];
  tileWorker.onmessage = ({ data }: MessageEvent<TileAnswer | ShoreAnswer>) => {
    if ('shore' in data) {
      uniforms.uCoastSea.value?.dispose();
      uniforms.uCoastSea.value = gridTexture(data.shore, REGION.coastHeights);
      return;
    }
    const { path, strips, error } = data;
    if (!error) {
      arriving.push({ path, strips, texture: null, row: 0 });
      invalidate();
      return;
    }
    // The 10 m picture stays there
    failedTiles.add(path);
    const slot = slots.find(other => other.path === path);
    if (slot) slot.path = '';
    console.warn(`Map detail ${path} failed to load`, error);
  };
  const dropTile = () => {
    const tile = arriving.shift();
    tile?.strips.forEach(strip => strip.close());
    tile?.texture?.dispose();
  };
  /** Hands the next strip of the tile that came first to the graphics chip. True while there may be more */
  const takeStrip = (): boolean => {
    const [tile] = arriving;
    if (!tile) return false;
    const slot = slots.findIndex(({ path, texture }) => path === tile.path && !texture);
    if (slot < 0) {
      // No longer among the nearest
      dropTile();
      return true;
    }
    if (!tile.texture) {
      const side = tile.strips[0].width;
      tile.texture = new THREE.Texture({ width: side, height: side });
      tile.texture.flipY = false;
      tile.texture.colorSpace = THREE.SRGBColorSpace;
      tile.texture.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      // Only room for it, so far
      tile.texture.source.dataReady = false;
      tile.texture.needsUpdate = true;
      renderer.initTexture(tile.texture);
    }
    const strip = tile.strips.shift()!;
    // (the smaller copies for farther away are made once, after the last strip)
    tile.texture.generateMipmaps = !tile.strips.length;
    renderer.copyTextureToTexture(new THREE.Texture(strip), tile.texture, null, new THREE.Vector2(0, tile.row));
    tile.row += strip.height;
    strip.close();
    if (!tile.strips.length) {
      slots[slot].texture = tile.texture;
      uniforms.uDetail.value[slot] = tile.texture;
      arriving.shift();
    }
    return true;
  };
  const updateDetail = (distance: number, time: number): boolean => {
    if (!flight && distance < DETAIL_FROM) {
      const wanted = detailTilesNear(controls.target.x, controls.target.z, Math.max(distance * 0.9, DETAIL_REACH), DETAIL_SLOTS).filter(({ path }) => !failedTiles.has(path));
      for (const tile of wanted) {
        if (slots.some(({ path }) => path === tile.path)) continue;
        const slot = slots.findIndex(({ path }) => !path || !wanted.some(other => other.path === path));
        if (slot < 0) break;
        slots[slot].texture?.dispose();
        slots[slot] = { path: tile.path, texture: null, shownFrom: 0 };
        uniforms.uDetail.value[slot] = null;
        uniforms.uDetailShown.value[slot] = 0;
        uniforms.uDetailBox.value[slot].copy(box(tile.box));
        tileWorker.postMessage({ path: tile.path, url: assetUrl(tile.path) } satisfies TileRequest);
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

  const project = ({ x, y, z }: MapPoint): Projected => {
    projected.set(x, y, z);
    const distance = projected.distanceTo(camera.position);
    projected.project(camera);
    const px = (projected.x * 0.5 + 0.5) * width;
    const py = (-projected.y * 0.5 + 0.5) * height;
    return { x: px, y: py, distance, onScreen: projected.z < 1 && px > -40 && px < width + 40 && py > -10 && py < height + 80 };
  };

  const nameWhale = (time: number, pixel: number) => {
    if (!whaleListener) return;
    if (pointer && time > pointer.until) pointer = null;
    const shown = life.whales.filter(({ x, z }) => project({ x, y: 0, z }).onScreen);
    const pointed = pointer && shown.find(whale => {
      const { x, y } = project({ x: whale.x, y: 0, z: whale.z });
      return Math.hypot(x - pointer!.x, y - pointer!.y) < Math.max((0.6 * whale.length) / pixel, 22);
    });
    const before = named;
    if (pointed) {
      named = pointed;
    } else if (!named?.breathing || !shown.includes(named) || time - namedAt > NAMED_MS) {
      const rested = time - namedAt > NAMED_MS + UNNAMED_MS;
      named = (rested && shown.find(({ breathing }) => breathing)) || null;
      if (named) namedAt = time;
    }
    if (named) {
      // On the water before it, as the visitor looks at it
      const nearer = (0.7 * named.length) / Math.hypot(camera.position.x - named.x, camera.position.z - named.z);
      const { x, y } = project({ x: named.x + (camera.position.x - named.x) * nearer, y: 0, z: named.z + (camera.position.z - named.z) * nearer });
      whaleListener({ x, y });
    } else if (before) {
      whaleListener(null);
    }
  };

  const draw = (time: number) => {
    frame = 0;
    if (disposed || !width || !height) return;
    const atRest = resting;
    if (atRest && time - lastSea < (hidden > MOSTLY || gap > LATE_MS ? SLOW_REST_FRAME_MS : REST_FRAME_MS)) {
      goOnAtRest();
      return;
    }
    gap = atRest ? THREE.MathUtils.lerp(gap, Math.min(time - lastSea, 40), 0.04) : 0;
    const elapsed = lastTime ? Math.min(time - lastTime, 100) : 16;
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
    } else if (controls.update() && hasMoved()) {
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
    let sinceSea = 0;
    if (!stillness.matches) {
      sinceSea = lastSea ? Math.min(time - lastSea, 250) / 1000 : 0;
      seaClock += sinceSea;
      lastSea = time;
      uniforms.uTime.value = seaClock;
    }
    // The haze keeps its place in the picture, near or far
    const distance = camera.position.distanceTo(controls.target);
    uniforms.uHazeDistance.value = 30 + distance * 2.4;
    uniforms.uViewDistance.value = distance;
    if (uniforms.uWaves.value && uniforms.uWavesShown.value < 1) uniforms.uWavesShown.value = Math.min(uniforms.uWavesShown.value + elapsed / 1500, 1);
    if (takeStrip()) more = true;
    if (relief && updateDetail(distance, time)) more = true;
    sky.position.copy(camera.position);
    camera.updateMatrixWorld();
    life.mesh.visible = uniforms.uReveal.value >= 1 && !stillness.matches;
    if (life.mesh.visible) {
      lifeShown = Math.min(lifeShown + sinceSea / 1.5, 1);
      const pixel = (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * distance) / height;
      life.update(sinceSea, pixel, lifeShown);
      nameWhale(time, pixel);
    } else if (named) {
      named = null;
      whaleListener?.(null);
    }
    renderer.render(scene, camera);
    drawnFrom.position.copy(camera.position);
    drawnFrom.quaternion.copy(camera.quaternion);
    // The pins only when the view may have changed, not at rest
    if (!atRest || more) {
      const { heading } = currentView();
      listeners.forEach(listener => listener(heading));
    }

    lastTime = more ? time : 0;
    if (more) invalidate();
    else goOnAtRest();
  };

  const resize = () => {
    width = container.clientWidth;
    height = container.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height);
    placeCover();
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    if (atHome && !flight) setView(homeView());
    invalidate();
  };
  const observer = new ResizeObserver(resize);
  observer.observe(container);

  controls.addEventListener('change', () => {
    if (hasMoved()) invalidate();
  });
  // The visitor takes over, also in the middle of a flight
  controls.addEventListener('start', () => {
    atHome = false;
    flight = null;
  });

  // (this only takes note; the next frame looks whether a whale is there)
  const point = ({ offsetX, offsetY, pointerType, type, timeStamp }: PointerEvent) => {
    if (pointerType === 'mouse') pointer = type === 'pointerleave' ? null : { x: offsetX, y: offsetY, until: Infinity };
    else if (type === 'pointerdown') pointer = { x: offsetX, y: offsetY, until: timeStamp + 5000 };
  };
  for (const type of ['pointermove', 'pointerdown', 'pointerleave'] as const) canvas.addEventListener(type, point);

  const loadPicture = async (path: string) => {
    const texture = await new THREE.TextureLoader().loadAsync(assetUrl(path));
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    return texture;
  };
  const load = async () => {
    const [colour, coast, regionHeights, coastHeights] = await Promise.all([
      loadPicture(REGION.colour), loadPicture(REGION.coast), loadHeights(REGION.heights, abort.signal), loadHeights(REGION.coastHeights, abort.signal),
    ]);
    if (disposed) {
      colour.dispose();
      coast.dispose();
      return;
    }
    heights = { region: regionHeights, coast: coastHeights };
    uniforms.uColour.value = colour;
    uniforms.uCoast.value = coast;
    uniforms.uSea.value = seaTexture(regionHeights);
    uniforms.uCoastSea.value = seaTexture(coastHeights);
    relief = buildRelief(regionHeights, coastHeights, material);
    scene.add(relief);
    if (atHome && width) setView(homeView());
    invalidate();
    // The waves come after the map; without them the sea is still
    if (stillness.matches) return;
    const { columns, rows, box, sea } = coastHeights;
    tileWorker.postMessage({ coast: { columns, rows, box, sea } } satisfies ShoreRequest);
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

  return {
    canvas,
    ready: load(),
    pointAt,
    project,
    onFrame(listener) {
      listeners.push(listener);
      invalidate();
    },
    onWhale(listener) {
      whaleListener = listener;
    },
    setInsets(next) {
      insets = next;
      if (atHome && !flight && width) setView(homeView());
      invalidate();
    },
    setCovered(next) {
      covered = next;
      placeCover();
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
      document.removeEventListener('visibilitychange', onVisibility);
      observer.disconnect();
      controls.dispose();
      uniforms.uColour.value?.dispose();
      uniforms.uCoast.value?.dispose();
      uniforms.uSea.value?.dispose();
      uniforms.uCoastSea.value?.dispose();
      tileWorker.terminate();
      while (arriving.length) dropTile();
      slots.forEach(({ texture }) => texture?.dispose());
      uniforms.uWaves.value?.dispose();
      relief?.traverse(piece => (piece as THREE.Mesh).geometry?.dispose());
      banks.dispose();
      material.dispose();
      sky.geometry.dispose();
      sky.material.dispose();
      cover.geometry.dispose();
      cover.material.dispose();
      life.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      canvas.remove();
    },
  };
}

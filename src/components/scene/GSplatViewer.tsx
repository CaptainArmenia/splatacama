'use client';
import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { isMobile, SparkRenderer, type SplatMesh } from '@sparkjsdev/spark';
import type { Site, SceneTurbines } from '@/types/site';
import { assetUrl } from '@/utils/assetUrl';
import { isHeadsetBrowser, isVRSupported, VRWalk } from '@/utils/vrWalk';
import { loadSceneEnvironment, terrainAnisotropy, type LoadedEnvironment } from '@/utils/sceneEnvironment';
import { addWindTurbines, type WindTurbines } from '@/utils/windTurbines';
import { createMeshAntialias, type MeshAntialias } from '@/utils/meshAntialias';
import { createPhotoLand } from '@/effects/photoLand';
import { createPhotoSky } from '@/effects/photoSky';
import type { SiteAnalysis } from '@/effects/siteAnalysis';
import { createSceneEffects, type SceneEffects } from '@/effects/sceneEffects';
import { DEFAULT_GRAPHICS, loadGraphics, saveGraphics, type GraphicsSettings } from '@/utils/graphicsSettings';
import { createSceneSound, type SceneSound as SceneSoundEngine } from '@/sound/sceneSound';
import type { Soundscape } from '@/sound/soundscape';
import { createPanoView, type PanoView } from '@/utils/panoView';
import { createPhotoPoses, type PhotoPoses } from '@/utils/photoPoses';
import { drawLean } from '@/splats/leanShader';
import { createFramePacing } from '@/utils/framePacing';
import { loadMotionLevel, MotionDetail, saveMotionLevel } from '@/splats/motionDetail';
import { createSplatScene } from '@/splats/splatScene';
import Icon from '@/components/ui/Icon';
import PanoBar, { type PanoMode } from './PanoBar';
import SceneCredits from './SceneCredits';
import SceneEffectsPanel from './SceneEffectsPanel';
import { SceneError, SceneLoading, type LoadProgress } from './SceneLoading';
import SceneSound from './SceneSound';

type Props = {
  site: Site;
  // Real wind turbines near the site (windTurbines.json)
  turbines?: SceneTurbines;
  // What is heard there (soundscapes.json)
  soundscape?: Soundscape;
  backgroundColor?: string;
  onError?: (errorMessage: string) => void;
};

// Where the camera starts, and where the reset button puts it back. Scenes are y-down (camera.up [0, -1, 0])
// and drawn at SCENE_SCALE.
const INITIAL_CAMERA_POSITION = [7, -2.5, 5];
const INITIAL_CAMERA_LOOK_AT = [0, 0, 0];
const SCENE_SCALE = 10;

// The site's main structure is about 8 viewer units across (see Site.metersPerUnit)
const SITE_RADIUS_UNITS = 4;

// The most splats drawn in a frame outside VR. A scene with more is drawn through Spark's level-of-detail tree, which
// picks them by distance: at a 2880 x 1800 window a 3.1 million splat scene ran at 52-58 frames a second whole and at
// 72-81 with this budget, for a start view about 13% softer. Its file has the tree in it (src/splats/preparedSplat.ts);
// building it here takes 5 to 10 s.
const SPLAT_BUDGET = 2_000_000;

// Camera limits for sites without their own (landmarks.json `view`). The camera may look from any angle, but away
// from where the photos were taken splat scenes turn to smears and needles, so it can't zoom out past maxDistance
// or leave the circle of `radius` around the site. The point it orbits stays within half that circle: close-ups of
// the circle's edge, where the splat fades out, look smeared.
const DEFAULT_VIEW = { maxDistance: 14, radius: 14 };
const MIN_DISTANCE = 1;
const MAX_TARGET_RADIUS = 0.5;
// How far the orbit centre may be panned up from the site's ground (viewer units; y points down)
const MAX_PAN_HEIGHT = 1.5;
// The camera stays at least at a standing visitor's eye height above the ground, and this far above anything
// standing on it (walls, bushes), in metres: lower, it ends up in the bushes or under the ground
const EYE_HEIGHT = 1.5;
const CAMERA_CLEARANCE = 0.5;

// Camera far plane without terrain (viewer units)
const DEFAULT_FAR = 1000;

// Spark's default splat footprint, and a smaller one for VR that draws faster at a small cost at splat edges
const SPLAT_STD_DEV = Math.sqrt(8);
const VR_SPLAT_STD_DEV = Math.sqrt(5);

// While nothing changes, nothing is drawn (it would cost as much as while moving): only every IDLE_FRAME_INTERVAL, in
// milliseconds, for whatever arrives late. It goes on for this long after the camera stops, for the splats to be sorted
// from there, and after a change of the settings
const IDLE_FRAME_INTERVAL = 500;
const AWAKE_AFTER_MOVE = 250;
const AWAKE_AFTER_CHANGE = 1500;
// (less often on a device that is slow to draw it, and warms up)
const IDLE_FRAME_INTERVAL_WHEN_SLOW = 3000;
// ... and seldom where the sea moves, on a slow device not at all: a picture that takes longer than the others shows as a
// halt of its waves. But first the splats settle: they are only sorted and placed as they will stay after a rest
const IDLE_FRAME_INTERVAL_AT_SEA = 5000;
// While only the sea moves, only as many pictures are drawn as can be told apart, for a phone to stay cool: the fastest
// wave goes this far from one to the next, in pixels. But they are never more than this apart, in milliseconds
const SEA_STEP = 0.7;
const SEA_FRAME_INTERVAL = 1000 / 30;
// (a screen's frame that comes this much too early will do)
const EARLY = 4;
// The camera glides to a stop for seconds after it looks still. It has moved once anything 1 viewer unit away would be
// this far (in viewer units, or as an angle) from where it was last drawn: a fiftieth of a pixel on a large screen
const CAMERA_STILL = 1e-5;
// To the eye it has stopped when it moves by less than this from one frame to the next, half a pixel or so, and it is on
// its way again when it is this far from where it stopped: a finger that rests on the screen is never quite still
const CAMERA_STOPPED = 4e-4;
const CAMERA_LEFT = 4e-3;
// The sharp picture of a camera that has stopped comes over the one of its last move in this long, in milliseconds
const SHARPENING = 350;

const isSameView = (a: THREE.Matrix4, b: THREE.Matrix4, within = CAMERA_STILL) => (
  a.elements.every((value, i) => Math.abs(value - b.elements[i]) < within));
/** The same, where moving counts by how far off the things looked at are */
const looksSame = (a: THREE.Matrix4, b: THREE.Matrix4, distance: number, within: number) => (
  a.elements.every((value, i) => Math.abs(value - b.elements[i]) < (i < 12 ? within : within * distance)));

// The camera follows the pointer with a glide: this much of the way that is left in a 60th of a second
const GLIDE = 0.05;
// A slow device draws moving scenes with fewer pixels (motionDetail.ts), but never fewer than this across each CSS pixel
const LOWEST_PIXEL_RATIO = 0.75;

export default function GSplatViewer({ site, turbines, soundscape, backgroundColor = '#f5f5f5', onError }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<{ camera: THREE.PerspectiveCamera; controls: OrbitControls; start: THREE.Vector3 } | null>(null);
  const vrRef = useRef<VRWalk | null>(null);
  // Has the scene drawn for a while though the camera is still: call it after changing anything in it
  const wakeRef = useRef<() => void>(() => {});
  const effectsRef = useRef<SceneEffects | null>(null);
  // This device has to draw fewer pixels while the scene moves (motionDetail.ts)
  const isSlowRef = useRef(false);
  const panoRef = useRef<PanoView | null>(null);
  const [panoReady, setPanoReady] = useState(false);
  const [panoMode, setPanoMode] = useState<PanoMode>('off');
  const [panoLoading, setPanoLoading] = useState(false);
  const [panoError, setPanoError] = useState(false);
  const [depthColours, setDepthColours] = useState(false);
  // The pyramids showing where each photo of the site was taken from
  const posesRef = useRef<PhotoPoses | null>(null);
  const [showPoses, setShowPoses] = useState(false);
  // Counts the views asked for, so a slow download's end doesn't change the label of a later choice
  const panoRequest = useRef(0);
  const [error, setError] = useState<string | null>(null);
  const [loadProgress, setLoadProgress] = useState<LoadProgress | null>({ stage: 'downloading', percent: 0 });
  const [vrReady, setVrReady] = useState(false);
  const [vrError, setVrError] = useState(false);

  const [effectsReady, setEffectsReady] = useState(false);
  useEffect(() => {
    posesRef.current?.setVisible(showPoses);
    wakeRef.current();
  }, [showPoses, effectsReady]);
  const [night, setNight] = useState(false);
  const [hour, setHour] = useState(22);
  const [fog, setFog] = useState(false);
  const mood = { night, hour, fog };
  // The graphics settings, remembered in this browser
  const [graphics, setGraphics] = useState<GraphicsSettings>(DEFAULT_GRAPHICS);
  const graphicsRef = useRef(graphics);
  const meshAntialiasRef = useRef<MeshAntialias | null>(null);
  useEffect(() => {
    setGraphics(loadGraphics());
  }, []);
  const changeGraphics = (change: Partial<GraphicsSettings>) => {
    setGraphics(previous => {
      const next = { ...previous, ...change };
      saveGraphics(next);
      return next;
    });
  };

  // The scene's sound: one for the page, kept across scene changes
  const [sound, setSound] = useState<SceneSoundEngine | null>(null);
  const soundRef = useRef<SceneSoundEngine | null>(null);
  useEffect(() => {
    const engine = createSceneSound();
    soundRef.current = engine;
    setSound(engine);
    return () => {
      engine.dispose();
      soundRef.current = null;
    };
  }, []);
  const { heading: siteHeading, metersPerUnit: siteMetersPerUnit } = site;
  useEffect(() => {
    soundRef.current?.setPlace(soundscape
      ? { soundscape, heading: siteHeading, metersPerUnit: siteMetersPerUnit } : null);
  }, [soundscape, siteHeading, siteMetersPerUnit]);

  // What the viewer is built from, as a string, so new but equal objects don't restart it
  const sceneKey = JSON.stringify({
    url: site.gsplatUrl, lightUrl: site.gsplatLightUrl, headsetUrl: site.gsplatHeadsetUrl, view: site.view, environment: site.environment, turbines, npcs: site.npcs,
    lat: site.lat, lng: site.lng, heading: site.heading, metersPerUnit: site.metersPerUnit, sun: site.sun,
    pano: site.pano, photoPosesUrl: site.photoPosesUrl, plainBlur: site.plainBlur,
    lightPlainBlur: site.lightPlainBlur,
  });

  // Keep the latest onError without making it restart the viewer
  const onErrorRef = useRef(onError);
  useEffect(() => {
    onErrorRef.current = onError;
  }, [onError]);

  useEffect(() => {
    effectsRef.current?.setNight(night, hour);
    soundRef.current?.setNight(night, hour);
    wakeRef.current();
  }, [effectsReady, night, hour]);
  useEffect(() => {
    effectsRef.current?.setFog(fog);
    soundRef.current?.setFog(fog);
    wakeRef.current();
  }, [effectsReady, fog]);
  useEffect(() => {
    graphicsRef.current = graphics;
    effectsRef.current?.setClouds(graphics.clouds);
    effectsRef.current?.setAtmosphere(graphics.atmosphere);
    effectsRef.current?.setBirds(graphics.birds && !isSlowRef.current);
    effectsRef.current?.setMist(graphics.mist);
    effectsRef.current?.setQuality(graphics.quality);
    meshAntialiasRef.current?.setSamples(graphics.quality ? 4 : 0);
    wakeRef.current();
  }, [effectsReady, graphics]);

  // The 360 degree photo: go to its viewpoint (showing the photo, or the scene from there), or leave it
  const changePanoMode = (mode: PanoMode) => {
    const pano = panoRef.current;
    if (!pano) return;
    setPanoMode(mode);
    const request = ++panoRequest.current;
    setPanoError(false);
    if (mode === 'off') {
      setPanoLoading(false);
      pano.exit();
      return;
    }
    setPanoLoading(true);
    pano.show(mode)
      .catch((e: unknown) => {
        console.error('Error loading the 360 photo:', e);
        if (request === panoRequest.current) setPanoError(true);
      })
      .finally(() => {
        // Only the latest choice decides what the label says
        if (request === panoRequest.current) setPanoLoading(false);
      });
  };
  useEffect(() => {
    panoRef.current?.setDepthColours(depthColours);
  }, [depthColours, panoReady]);
  // Escape leaves the photo's viewpoint
  useEffect(() => {
    if (panoMode === 'off') return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      panoRef.current?.exit();
      setPanoMode('off');
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [panoMode]);

  // Reset camera to initial position
  const resetCamera = () => {
    const viewer = viewerRef.current;
    if (!viewer) return;
    panoRef.current?.exit();
    setPanoMode('off');
    viewer.camera.position.copy(viewer.start);
    viewer.controls.target.fromArray(INITIAL_CAMERA_LOOK_AT);
    viewer.controls.update();
  };

  const enterVR = () => {
    setVrError(false);
    panoRef.current?.exit();
    setPanoMode('off');
    vrRef.current?.enter().catch((e: unknown) => {
      console.error('Error starting VR:', e);
      setVrError(true);
    });
  };

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const { url, lightUrl, headsetUrl, view, environment: env, turbines: turbineConfig, npcs, lat, lng, heading, metersPerUnit, sun, pano: panoConfig, photoPosesUrl, plainBlur, lightPlainBlur } = JSON.parse(sceneKey);
    const limits = { ...DEFAULT_VIEW, ...view };
    const background = new THREE.Color(env?.background ?? backgroundColor);
    const far = env?.far ?? DEFAULT_FAR;

    // On trial, for comparing versions of a scene on the live site without changing it for visitors:
    // ?splat=<file in the bucket> loads that splat instead of the site's, and ?noenv leaves out the terrain mesh, the
    // sky and the plants, to see a splat that carries its own surroundings. ?stillsea keeps the sea a still picture
    // where it moves.
    const trial = new URLSearchParams(window.location.search);
    const trialSplat = trial.get('splat');
    // Phones, tablets and headsets load the site's lighter scene, where it has one
    const usesLightScene = Boolean(lightUrl) && (isMobile() || isHeadsetBrowser());
    const siteSplatUrl = usesLightScene ? (isHeadsetBrowser() && headsetUrl) || lightUrl : url;
    // The lighter scene can be an older model that needs the other blur (see usePlainBlur below)
    const sitePlainBlur = usesLightScene && lightPlainBlur !== undefined ? lightPlainBlur : plainBlur;
    const splatUrl = trialSplat && /^[\w.-]+\.p?splat$/.test(trialSplat) ? trialSplat : siteSplatUrl;
    // ?lod=<splats> draws at most that many splats a frame on any device, to try a budget (see SPLAT_BUDGET)
    const trialBudget = Number(trial.get('lod')) || 0;
    const splatOnly = trial.has('noenv');
    const seaMayMove = !trial.has('stillsea') && !window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    let cancelled = false;

    // A container React doesn't manage, for the canvas
    const viewerContainer = document.createElement('div');
    viewerContainer.style.width = '100%';
    viewerContainer.style.height = '100%';
    viewerContainer.setAttribute('data-gsplat-container', 'true');
    container.appendChild(viewerContainer);

    // Multisampling is off, as Spark advises (it multiplies the cost of every splat on a computer's GPU), and the
    // meshes' edges are smoothed by createMeshAntialias instead. But that pass doesn't run in VR, where the horizon and
    // the hills' outlines then showed as stair-steps crawling with every move of the head. A headset's GPU resolves
    // multisampling tile by tile at little cost, and three.js gives the VR image 4 samples when the context has it on,
    // so a headset's own browser gets it.
    //
    // On trial, with ?vrmesh in the address: multisampling only the meshes in VR too (meshAntialias.renderXR), which
    // should cost less, since the splats are then blended into one sample instead of four. It is not the default
    // until it has been seen working on a headset: its first version drew no splats at all on the Meta Quest.
    const meshPassInVR = new URLSearchParams(window.location.search).has('vrmesh');
    const renderer = new THREE.WebGLRenderer({ antialias: isHeadsetBrowser() && !meshPassInVR });
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.setClearColor(background, 1);
    renderer.domElement.style.display = 'block';
    viewerContainer.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(50, 1, 0.1, far);
    camera.up.set(0, -1, 0);
    // The start view: from the usual side, distance and angle, where the site doesn't give its own
    const start = new THREE.Vector3().fromArray(INITIAL_CAMERA_POSITION);
    if (limits.startBearing !== undefined) {
      const side = THREE.MathUtils.degToRad(limits.startBearing + heading);
      const level = Math.hypot(start.x, start.z);
      start.set(level * Math.sin(side), start.y, level * Math.cos(side));
    }
    if (limits.startDistance) start.setLength(limits.startDistance);
    if (limits.startElevation) {
      const distance = start.length();
      const elevation = THREE.MathUtils.degToRad(limits.startElevation);
      const level = Math.hypot(start.x, start.z);
      start.set((start.x / level) * distance * Math.cos(elevation), -distance * Math.sin(elevation),
        (start.z / level) * distance * Math.cos(elevation));
    }
    camera.position.copy(start);
    camera.lookAt(new THREE.Vector3().fromArray(INITIAL_CAMERA_LOOK_AT));
    // VR moves the visitor by moving this rig; on the desktop it stays put
    const rig = new THREE.Group();
    rig.add(camera);
    scene.add(rig);
    // Everything drawn for the site, in the viewer's frame. VR shows it upright and at real size.
    const world = new THREE.Group();
    world.name = 'site';
    scene.add(world);
    // Brush, which trains the splats, widens each one by 0.3 px on screen and leaves its opacity alone. Spark by
    // default widens it and lowers its opacity to match (anti-aliasing), which fades the small splats: a model
    // that draws its dark detail with small splats over large pale ones then comes out washed. `plainBlur` in
    // landmarks.json draws a site as it was trained; ?blur=plain or ?blur=aa tries the other on any site.
    const blurTrial = new URLSearchParams(window.location.search).get('blur');
    const usePlainBlur = blurTrial === 'plain' || (blurTrial !== 'aa' && sitePlainBlur === true);
    const spark = new SparkRenderer({
      renderer, maxStdDev: SPLAT_STD_DEV, ...(usePlainBlur ? { preBlurAmount: 0.3, blurAmount: 0 } : {}),
    });
    // Smooths the meshes' edges (terrain, turbines) without touching the splats; in VR only on trial (see above)
    // (?paint=spark leaves Spark its own way of painting, to compare)
    const lean = trial.get('paint') === 'spark' ? null : drawLean(spark);
    const meshAntialias = createMeshAntialias(renderer, lean, () => (spark as any).current.mapping.length <= 1);
    meshAntialiasRef.current = meshAntialias;
    meshAntialias.setSamples(graphicsRef.current.quality ? 4 : 0);
    scene.add(spark);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.rotateSpeed = 0.5;
    controls.enableDamping = true;
    controls.dampingFactor = GLIDE;
    controls.keys = { LEFT: 'KeyA', UP: 'KeyW', RIGHT: 'KeyD', BOTTOM: 'KeyS' };
    controls.listenToKeyEvents(window);
    controls.target.fromArray(INITIAL_CAMERA_LOOK_AT);
    // The camera is limited in distance only (and kept above the ground, below): never in angle
    controls.minDistance = limits.minDistance ?? MIN_DISTANCE;
    controls.maxDistance = limits.maxDistance;
    viewerRef.current = { camera, controls, start };

    // Keep the camera above what's under it; true if it had to move
    let analysis: SiteAnalysis | null = null;
    const liftAboveGround = () => {
      const position = camera.position;
      // The site analysis is in metres with y up (see siteAnalysis.ts); before it's ready, the site's ground level
      const x = position.x * metersPerUnit;
      const z = -position.z * metersPerUnit;
      const lowest = analysis
        ? Math.max(analysis.groundAt(x, z) + EYE_HEIGHT, analysis.topAt(x, z) + CAMERA_CLEARANCE)
        : EYE_HEIGHT;
      const floor = -lowest / metersPerUnit;
      if (position.y <= floor) return false;
      position.y = floor;
      return true;
    };
    // Keep the camera inside the site's circle and above what's under it, and the orbit centre near the ground
    const keepCameraInLimits = () => {
      const target = controls.target;
      const targetRadius = Math.hypot(target.x, target.z);
      const maxTargetRadius = limits.radius * MAX_TARGET_RADIUS;
      if (targetRadius > maxTargetRadius) {
        target.x *= maxTargetRadius / targetRadius;
        target.z *= maxTargetRadius / targetRadius;
      }
      target.y = THREE.MathUtils.clamp(target.y, -MAX_PAN_HEIGHT, 0);

      const position = camera.position;
      const radius = Math.hypot(position.x, position.z);
      let moved = false;
      if (radius > limits.radius) {
        const scale = limits.radius / radius;
        position.x *= scale;
        position.z *= scale;
        moved = true;
      }
      if (liftAboveGround()) moved = true;
      if (moved) camera.lookAt(target);
    };
    controls.addEventListener('change', keepCameraInLimits);
    controls.update();

    const resize = () => {
      const width = viewerContainer.clientWidth;
      const height = viewerContainer.clientHeight;
      // The headset sets the size while VR is on
      if (!width || !height || renderer.xr.isPresenting) return;
      renderer.setSize(width, height);
      // (a canvas of another size is empty until it is drawn)
      wakeRef.current();
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
    };
    resize();
    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(viewerContainer);

    // Where each photo of the site was taken from, drawn when asked for
    const photoPoses = photoPosesUrl
      ? createPhotoPoses({ url: photoPosesUrl, world, metersPerUnit, pano: panoConfig?.position })
      : null;
    posesRef.current = photoPoses;

    // The site's 360 degree photo, shown from the point it was taken at
    const pano = panoConfig ? createPanoView({ pano: panoConfig, renderer, camera, controls, metersPerUnit }) : null;
    panoRef.current = pano;

    // What of this frame would differ from the last one drawn: all of it, only the sea, or nothing
    let awakeUntil = 0;
    let lastDrawn = 0;
    let lastPicture = 0;
    let seaInterval: number | null = null;
    // Whether the splats have been drawn since the camera came to rest, and nothing new came of it
    let hasSettled = false;
    wakeRef.current = () => { awakeUntil = performance.now() + AWAKE_AFTER_CHANGE; };
    wakeRef.current();
    const drawnFrom = new THREE.Matrix4();
    const drawnWith = new THREE.Matrix4();
    const whatChanges = (effects: SceneEffects | null): 'everything' | 'sea' | null => {
      const now = performance.now();
      camera.updateMatrixWorld();
      // (`dirty`: Spark has a new order of the splats, or a new choice of them)
      if (spark.dirty || !isSameView(drawnFrom, camera.matrixWorld) || !drawnWith.equals(camera.projectionMatrix)) {
        awakeUntil = Math.max(awakeUntil, now + AWAKE_AFTER_MOVE);
        hasSettled = false;
      }
      const atSea = effects?.isSeaMoving(camera) ?? false;
      let idleInterval = motion.isReduced ? IDLE_FRAME_INTERVAL_WHEN_SLOW : IDLE_FRAME_INTERVAL;
      if (atSea) idleInterval = !hasSettled ? IDLE_FRAME_INTERVAL : motion.isReduced ? Infinity : IDLE_FRAME_INTERVAL_AT_SEA;
      if (now >= awakeUntil && now - lastDrawn < idleInterval && effects && !effects.isMoving(camera)) {
        if (!atSea) return null;
        seaInterval ??= Math.min(SEA_FRAME_INTERVAL, (1000 * SEA_STEP) / (effects.seaSpeed(camera) * renderer.domElement.height)) - EARLY;
        if (now - lastPicture < seaInterval) return null;
        lastPicture = now;
        return 'sea';
      }
      hasSettled = now >= awakeUntil;
      lastDrawn = now;
      lastPicture = now;
      seaInterval = null;
      drawnFrom.copy(camera.matrixWorld);
      drawnWith.copy(camera.projectionMatrix);
      return 'everything';
    };

    // While anything moves, a device that can't keep up draws fewer pixels (motionDetail.ts); all of them again once it
    // is still
    const motion = new MotionDetail(loadMotionLevel());
    isSlowRef.current = motion.isReduced;
    let savedLevel = motion.level;
    let resolution = 1;
    const seenFrom = new THREE.Matrix4();
    // The last picture of a move lies over the sharp one that follows, and fades: else it would jump into focus
    const softPicture = document.createElement('canvas');
    softPicture.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;opacity:0;pointer-events:none';
    viewerContainer.appendChild(softPicture);
    const shareOf = (step: number) => Math.min(1, Math.max(step, LOWEST_PIXEL_RATIO / window.devicePixelRatio));
    // Draws once as in a move, for the shaders and buffers to be there when the camera moves: they take a moment. (On a
    // fast device only the shaders, hardly with any pixels)
    const prepareToHurry = () => {
      meshAntialias.setHurried(motion.isReduced ? shareOf(motion.resolution) : 0.1);
      meshAntialias.render(scene, camera, spark);
      meshAntialias.setHurried(null);
    };
    const adaptResolution = (time: number, effects: SceneEffects | null) => {
      camera.updateMatrixWorld();
      const hasStopped = !motion.isHurried && motion.isReduced;
      const distance = Math.max(1, camera.position.distanceTo(controls.target));
      const hasMoved = !looksSame(seenFrom, camera.matrixWorld, distance, hasStopped ? CAMERA_LEFT : CAMERA_STOPPED);
      if (hasMoved || !hasStopped) seenFrom.copy(camera.matrixWorld);
      const wasHurried = motion.isHurried;
      const next = !effects || pano?.active ? 1 : motion.frame(time, hasMoved || effects.isMoving(camera));
      // The birds are never still, and would keep a slow device from ever drawing the whole picture
      if (motion.isReduced !== isSlowRef.current) {
        isSlowRef.current = motion.isReduced;
        effects?.setBirds(graphicsRef.current.birds && !motion.isReduced);
      }
      const hasNewLevel = motion.level !== savedLevel;
      if (hasNewLevel) {
        savedLevel = motion.level;
        saveMotionLevel(savedLevel);
      }
      if (wasHurried && !motion.isHurried) awakeUntil = Math.max(awakeUntil, performance.now() + AWAKE_AFTER_MOVE);
      if (next === resolution) {
        meshAntialias.setHurried(motion.isHurried ? shareOf(next) : null);
        return;
      }
      softPicture.style.transition = 'none';
      softPicture.style.opacity = '0';
      if (next === 1 && !pano?.active) {
        // The rest of the glide, too slow to see, would have the sharp picture drawn many times
        const { _sphericalDelta: turn, _panOffset: pan } = controls as unknown as { _sphericalDelta?: THREE.Spherical; _panOffset?: THREE.Vector3 };
        turn?.set(0, 0, 0);
        pan?.set(0, 0, 0);
        // (the canvas has a picture only until the browser has shown it)
        meshAntialias.render(scene, camera, spark);
        softPicture.width = renderer.domElement.width;
        softPicture.height = renderer.domElement.height;
        softPicture.getContext('2d')?.drawImage(renderer.domElement, 0, 0);
        softPicture.style.opacity = '1';
        requestAnimationFrame(() => requestAnimationFrame(() => {
          softPicture.style.transition = `opacity ${SHARPENING}ms`;
          softPicture.style.opacity = '0';
        }));
      }
      resolution = next;
      // (what the next move takes, made ready while nothing moves)
      if (hasNewLevel && !motion.isHurried) prepareToHurry();
      meshAntialias.setHurried(motion.isHurried ? shareOf(next) : null);
      awakeUntil = Math.max(awakeUntil, performance.now() + AWAKE_AFTER_MOVE);
    };

    // How many milliseconds the graphics chip takes for a whole picture: it has to finish before it can answer
    const timePicture = () => {
      const gl = renderer.getContext();
      const pixel = new Uint8Array(4);
      const finish = () => gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
      const times = [0, 1, 2].map(() => {
        finish();
        const began = performance.now();
        meshAntialias.render(scene, camera, spark);
        finish();
        return performance.now() - began;
      });
      return Math.min(...times);
    };

    // setAnimationLoop rather than requestAnimationFrame: in VR the headset drives the frames
    let vr: VRWalk | null = null;
    let effects: SceneEffects | null = null;
    let lastTime = 0;
    const pacing = createFramePacing(renderer);
    renderer.setAnimationLoop((time: number) => {
      if (!renderer.xr.isPresenting && pacing.isBehind()) return;
      const sinceLast = lastTime ? (time - lastTime) / 1000 : 0;
      const deltaSeconds = Math.min(sinceLast, 0.1);
      lastTime = time;
      // (so that the camera is as quick to follow at any frame rate)
      controls.dampingFactor = 1 - (1 - GLIDE) ** (Math.min(sinceLast, 0.5) * 60);
      if (vr?.active) vr.update(deltaSeconds);
      else if (pano?.active) pano.update(deltaSeconds);
      else controls.update();
      if (!renderer.xr.isPresenting) adaptResolution(time, effects);
      effects?.update(time / 1000, deltaSeconds, camera);
      soundRef.current?.setListener(camera, world);
      if (renderer.xr.isPresenting) {
        if (meshPassInVR) meshAntialias.renderXR(scene, camera, spark);
        else renderer.render(scene, camera);
      }
      else {
        const changes = pano?.active ? 'everything' : whatChanges(effects);
        if (!changes) return;
        meshAntialias.setApart(effects?.onlySeaMoves() ?? false);
        // The photo is drawn over the scene; while it covers the frame the scene isn't drawn
        if (!pano?.covers) meshAntialias.render(scene, camera, spark, changes === 'sea');
        pano?.render();
        pacing.drawn();
      }
    });

    const splatScene = createSplatScene();
    let mesh: SplatMesh | null = null;
    let environment: LoadedEnvironment | null = null;
    // What was asked for besides the splats: thrown away when it comes, if the visitor has left by then
    const surroundings: Promise<{ dispose: () => void } | null>[] = [];
    let windTurbines: WindTurbines | null = null;
    const load = async () => {
      try {
        setError(null);
        setLoadProgress({ stage: 'downloading', percent: 0 });

        // Everything downloads together; the bar shows the splat and the terrain, once their sizes are known
        const received = { splat: 0, terrain: 0 };
        const totals = { splat: 0, terrain: 0 };
        const showProgress = () => {
          if (cancelled || !totals.splat || (env?.terrainUrl && !splatOnly && !totals.terrain)) return;
          const percent = Math.min(100, Math.floor(((received.splat + received.terrain) / (totals.splat + totals.terrain)) * 100));
          // Only re-render when the shown number changes
          setLoadProgress(prev => (prev?.percent === percent ? prev : { stage: 'downloading', percent }));
        };
        // Without any of these the scene still works, cut off at the edge of the site
        const orNothing = <T,>(what: string, loading: Promise<T> | null) => (
          (loading ?? Promise.resolve(null)).catch((e: unknown) => {
            console.error(`Error loading ${what}:`, e);
            return null;
          }));
        const smallPictures = isMobile() || isHeadsetBrowser();
        const environmentLoaded = orNothing('scene environment', env && !splatOnly
          ? loadSceneEnvironment(env, terrainAnisotropy(renderer), (loaded, total) => {
            received.terrain = loaded;
            totals.terrain = total;
            showProgress();
          }) : null).then(loaded => {
          if (!loaded) totals.terrain = 1;
          return loaded;
        });
        const landLoaded = orNothing('the land around the site', env?.land && !splatOnly
          ? createPhotoLand(env.land, heading, metersPerUnit, renderer, terrainAnisotropy(renderer), smallPictures, seaMayMove) : null);
        const photoSkyLoaded = orNothing("the photos' sky", env?.skyPhoto && !splatOnly
          ? createPhotoSky(env.skyPhoto, heading, renderer, smallPictures) : null);
        surroundings.push(environmentLoaded, landLoaded, photoSkyLoaded);

        // The splats, and what is read off them: the site, for the effects and the camera's floor (metres, y up), and
        // where a visitor can walk in VR, which only headsets need, and only at sites that hold up at eye level
        const metersPerFileUnit = metersPerUnit * SCENE_SCALE;
        const walks = limits.vr !== false && await isVRSupported();
        if (cancelled) return;
        const loaded = await splatScene.load({
          url: new URL(assetUrl(splatUrl), window.location.href).href, metersPerFileUnit,
          siteRadius: SITE_RADIUS_UNITS * metersPerUnit, half: (limits.radius + 2) * metersPerUnit,
          walkFrom: walks ? { x: INITIAL_CAMERA_POSITION[0], z: -INITIAL_CAMERA_POSITION[2] } : null,
        }, progress => {
          if (cancelled) return;
          if (!progress) {
            setLoadProgress({ stage: 'processing', percent: 100 });
            return;
          }
          received.splat = progress.received;
          totals.splat = progress.total;
          showProgress();
        });
        if (cancelled) return;
        const { walkArea } = loaded;

        // By level of detail, Spark draws at most a budget of splats per frame, chosen from a tree over them. Headsets
        // need it: Spark's budget for them (500k splats on a Quest) is below a scene's splat count (about 1M). So does a
        // scene above SPLAT_BUDGET anywhere else. Under the budget the whole scene is drawn.
        const splatBudget = trialBudget || SPLAT_BUDGET;
        const overBudget = loaded.count > splatBudget;
        if (walkArea === null && (overBudget || loaded.hasTree)) spark.lodSplatCount = splatBudget;
        mesh = await loaded.createMesh(walkArea !== null || overBudget);
        if (cancelled) {
          mesh.dispose();
          return;
        }
        mesh.scale.setScalar(SCENE_SCALE);
        splatScene.sortFor(spark, mesh);
        const [loadedEnvironment, land, photoSky] = await Promise.all([environmentLoaded, landLoaded, photoSkyLoaded]);
        if (cancelled) {
          mesh.dispose();
          return;
        }
        environment = loadedEnvironment;
        world.add(mesh);
        if (environment) world.add(environment.group);
        analysis = loaded.analysis;
        soundRef.current?.setSite(analysis);
        // Lift the start camera out of the ground now that it's known: on a slope it can start below it
        if (liftAboveGround()) camera.lookAt(controls.target);

        if (turbineConfig) {
          windTurbines = addWindTurbines(world, turbineConfig, heading, environment ? { haze: background } : null);
          soundRef.current?.setTurbines(windTurbines.voices, 1 / metersPerUnit);
        }

        effects = await createSceneEffects({
          world, scene, renderer, spark, splat: mesh, metersPerFileUnit, analysis, environment, turbines: windTurbines,
          site: { lat, lng, heading, metersPerUnit, sun },
          splatRadius: limits.radius * metersPerUnit,
          background, far, npcs, scrubUrl: splatOnly ? undefined : env?.scrubUrl, scrubReach: env?.scrubReach,
          sea: env?.sea, land, photoSky,
          skyGradient: env?.skyGradient, rim: env?.rim,
        });
        // (the effects own these now)
        mesh = null;
        surroundings.length = 0;
        surroundings.push(environmentLoaded);
        if (cancelled) {
          effects.dispose();
          return;
        }
        effectsRef.current = effects;
        soundRef.current?.setGulls(() => effects?.pickGull() ?? null);

        setEffectsReady(true);
        // The panel stays until the splats are there: chosen and sorted for the first time, a moment later
        for (let i = 0; i < 100 && !cancelled && !spark.activeSplats; i++) await new Promise(resolve => setTimeout(resolve, 50));
        if (cancelled) return;
        if (!pano?.active && !renderer.xr.isPresenting) {
          motion.expect(timePicture());
          prepareToHurry();
        }
        setLoadProgress(null);
        setPanoReady(pano !== null);

        if (walkArea) {
          vr = new VRWalk(renderer, camera, rig, world, walkArea, metersPerUnit, far * metersPerUnit, (active) => {
            spark.maxStdDev = active ? VR_SPLAT_STD_DEV : SPLAT_STD_DEV;
            effects?.setHeadset(active);
          });
          vrRef.current = vr;
          setVrReady(true);
        }
      } catch (err) {
        if (cancelled) return;
        console.error("Error initializing splat viewer:", err);
        const errorMsg = err instanceof Error ? err.message : 'Error desconocido';
        setLoadProgress(null);
        setError(errorMsg);
        onErrorRef.current?.(errorMsg);
      }
    };

    load();

    return () => {
      cancelled = true;
      splatScene.dispose();
      pacing.dispose();
      wakeRef.current = () => {};
      viewerRef.current = null;
      vrRef.current = null;
      effectsRef.current = null;
      panoRef.current = null;
      posesRef.current = null;
      photoPoses?.dispose();
      setPanoReady(false);
      setPanoMode('off');
      setDepthColours(false);
      setVrReady(false);
      setEffectsReady(false);
      vr?.dispose();
      renderer.setAnimationLoop(null);
      pano?.dispose();
      resizeObserver.disconnect();
      controls.removeEventListener('change', keepCameraInLimits);
      controls.stopListenToKeyEvents();
      controls.dispose();
      effects?.dispose();
      mesh?.dispose();
      if (windTurbines) soundRef.current?.setTurbines(null, 1);
      soundRef.current?.setSite(null);
      soundRef.current?.setGulls(null);
      windTurbines?.dispose();
      for (const loading of surroundings) loading.then(loaded => loaded?.dispose());
      spark.dispose();
      meshAntialias.dispose();
      meshAntialiasRef.current = null;
      renderer.dispose();
      renderer.forceContextLoss();
      viewerContainer.remove();
    };
  }, [sceneKey, backgroundColor]);

  return (
    <div className="absolute inset-0">
      <div
        ref={containerRef}
        className="absolute inset-0"
        style={{
          backgroundColor,
          touchAction: 'none', // Prevent default touch behaviors that interfere with camera controls
          userSelect: 'none',  // Prevent text selection on touch
          WebkitUserSelect: 'none',
          WebkitTouchCallout: 'none'
        }}
      />

      {loadProgress && !error && <SceneLoading progress={loadProgress} />}
      {error && <SceneError message={error} />}

      {/* Effects and sound */}
      <div className="absolute top-[max(0.75rem,env(safe-area-inset-top))] right-3 z-30 flex items-start gap-2 md:top-4 md:right-4">
        {effectsReady && (
          <SceneEffectsPanel
            night={night} onNightChange={setNight}
            hour={hour} onHourChange={setHour}
            fog={fog} onFogChange={setFog}
            graphics={graphics} onGraphicsChange={changeGraphics}
            photoSky={!!site.environment?.skyPhoto}
            photoPoses={site.photoPosesUrl ? showPoses : undefined} onPhotoPosesChange={setShowPoses}
          />
        )}
        <SceneSound sound={sound} soundscape={soundscape} hasTurbines={!!turbines} mood={mood} />
      </div>

      {/* At the 360 degree photo's viewpoint: the photo or the scene, and the way out */}
      {panoMode !== 'off' && (
        <PanoBar
          mode={panoMode} onModeChange={changePanoMode} hasDepth={!!site.pano?.depth}
          loading={panoLoading} failed={panoError}
          depthColours={depthColours} onDepthColoursChange={setDepthColours}
        />
      )}

      {/* Views of the scene: over the place's card on a phone, in the corner on a computer */}
      <div className="absolute right-3 bottom-[calc(var(--card)+1.5rem+env(safe-area-inset-bottom))] flex flex-col items-end gap-2 md:right-4 md:bottom-4 md:flex-row md:items-center">
        <SceneCredits site={site} hasTurbines={!!turbines} />
        {vrError && (
          <span role="alert" className="glass rounded-full px-3 py-2 text-sm">No se pudo iniciar la realidad virtual</span>
        )}
        {/* The drone's 360 degree photo of the site, at sites that have one */}
        {panoReady && panoMode === 'off' && (
          <button
            onClick={() => changePanoMode('photo')}
            className="glass flex h-10 items-center gap-2 rounded-full px-3.5 text-sm font-medium transition-colors hover:bg-clay"
            title="Compara la foto 360° del dron con la reconstrucción, desde el mismo punto"
          >
            <Icon name="sphere" />
            Foto 360°
          </button>
        )}
        {/* Only on devices with a VR headset, once the scene is ready */}
        {vrReady && (
          <button
            onClick={enterVR}
            className="glass flex h-10 items-center gap-2 rounded-full px-3.5 text-sm font-medium transition-colors hover:bg-clay"
            title="Stick izquierdo: caminar. Stick derecho: girar."
          >
            <Icon name="headset" />
            Ver en VR
          </button>
        )}
        <button
          onClick={resetCamera}
          // On a phone the photo's own bar takes its place
          className={`glass flex h-10 w-10 items-center justify-center rounded-full transition-colors hover:bg-clay ${panoMode === 'off' ? '' : 'max-md:hidden'}`}
          title="Volver a la vista inicial"
          aria-label="Volver a la vista inicial"
        >
          <Icon name="reset" />
        </button>
      </div>
    </div>
  );
}

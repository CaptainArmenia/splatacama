'use client';
import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { isMobile, SparkRenderer, SplatFileType, SplatMesh } from '@sparkjsdev/spark';
import type { Site, SceneTurbines } from '@/types/site';
import { assetUrl } from '@/utils/assetUrl';
import { buildWalkArea } from '@/utils/walkArea';
import { isHeadsetBrowser, isVRSupported, VRWalk } from '@/utils/vrWalk';
import { loadSceneEnvironment, terrainAnisotropy, type LoadedEnvironment } from '@/utils/sceneEnvironment';
import { addWindTurbines, type WindTurbines } from '@/utils/windTurbines';
import { createMeshAntialias, type MeshAntialias } from '@/utils/meshAntialias';
import { analyzeSite, parseSplat, SPLAT_RECORD_BYTES, type SiteAnalysis } from '@/effects/siteAnalysis';
import { createSceneEffects, type SceneEffects } from '@/effects/sceneEffects';
import { DEFAULT_GRAPHICS, loadGraphics, saveGraphics, type GraphicsSettings } from '@/utils/graphicsSettings';
import { createSceneSound, type SceneSound as SceneSoundEngine } from '@/utils/sceneSound';
import { createPanoView, type PanoView } from '@/utils/panoView';
import { createPhotoPoses, type PhotoPoses } from '@/utils/photoPoses';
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
// 72-81 with this budget, for a start view about 13% softer. The tree takes about 4 s longer to come up sharp.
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

// Downloads a file, reporting the bytes received and the total when the server sends its length
async function download(url: string, signal: AbortSignal, onProgress: (received: number, total: number) => void) {
  const response = await fetch(url, { signal });
  if (!response.ok || !response.body) throw new Error(`No se pudo descargar la escena (HTTP ${response.status})`);
  const total = Number(response.headers.get('content-length')) || 0;
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    onProgress(received, total);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

// Lets the loading panel repaint before a long synchronous step
const nextFrame = () => new Promise(resolve => setTimeout(resolve, 0));

export default function GSplatViewer({ site, turbines, backgroundColor = '#f5f5f5', onError }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<{ camera: THREE.PerspectiveCamera; controls: OrbitControls; start: THREE.Vector3 } | null>(null);
  const vrRef = useRef<VRWalk | null>(null);
  const effectsRef = useRef<SceneEffects | null>(null);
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
  }, [showPoses, effectsReady]);
  const [night, setNight] = useState(false);
  const [hour, setHour] = useState(22);
  const [fog, setFog] = useState(false);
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

  // The wind and the turbines' sound: one for the page, kept across scene changes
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

  // What the viewer is built from, as a string, so new but equal objects don't restart it
  const sceneKey = JSON.stringify({
    url: site.gsplatUrl, lightUrl: site.gsplatLightUrl, view: site.view, environment: site.environment, turbines, npcs: site.npcs,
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
  }, [effectsReady, night, hour]);
  useEffect(() => {
    effectsRef.current?.setFog(fog);
  }, [effectsReady, fog]);
  useEffect(() => {
    graphicsRef.current = graphics;
    effectsRef.current?.setClouds(graphics.clouds);
    effectsRef.current?.setAtmosphere(graphics.atmosphere);
    effectsRef.current?.setBirds(graphics.birds);
    effectsRef.current?.setMist(graphics.mist);
    effectsRef.current?.setQuality(graphics.quality);
    meshAntialiasRef.current?.setSamples(graphics.quality ? 4 : 0);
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
    const { url, lightUrl, view, environment: env, turbines: turbineConfig, npcs, lat, lng, heading, metersPerUnit, sun, pano: panoConfig, photoPosesUrl, plainBlur, lightPlainBlur } = JSON.parse(sceneKey);
    const limits = { ...DEFAULT_VIEW, ...view };
    const background = new THREE.Color(env?.background ?? backgroundColor);
    const far = env?.far ?? DEFAULT_FAR;

    // On trial, for comparing versions of a scene on the live site without changing it for visitors:
    // ?splat=<file in the bucket> loads that splat instead of the site's, and ?noenv leaves out the terrain mesh, the
    // sky and the plants, to see a splat that carries its own surroundings.
    const trial = new URLSearchParams(window.location.search);
    const trialSplat = trial.get('splat');
    // Phones, tablets and headsets load the site's lighter scene, where it has one
    const usesLightScene = Boolean(lightUrl) && (isMobile() || isHeadsetBrowser());
    const siteSplatUrl = usesLightScene ? lightUrl : url;
    // The lighter scene can be an older model that needs the other blur (see usePlainBlur below)
    const sitePlainBlur = usesLightScene && lightPlainBlur !== undefined ? lightPlainBlur : plainBlur;
    const splatUrl = trialSplat && /^[\w.-]+\.splat$/.test(trialSplat) ? trialSplat : siteSplatUrl;
    // ?lod=<splats> draws at most that many splats a frame on any device, to try a budget (see SPLAT_BUDGET)
    const trialBudget = Number(trial.get('lod')) || 0;
    const splatOnly = trial.has('noenv');

    let cancelled = false;
    const downloadAbort = new AbortController();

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
    const meshAntialias = createMeshAntialias(renderer);
    meshAntialiasRef.current = meshAntialias;
    meshAntialias.setSamples(graphicsRef.current.quality ? 4 : 0);
    scene.add(spark);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.rotateSpeed = 0.5;
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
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

    // setAnimationLoop rather than requestAnimationFrame: in VR the headset drives the frames
    let vr: VRWalk | null = null;
    let effects: SceneEffects | null = null;
    let lastTime = 0;
    renderer.setAnimationLoop((time: number) => {
      const deltaSeconds = lastTime ? Math.min((time - lastTime) / 1000, 0.1) : 0;
      lastTime = time;
      if (vr?.active) vr.update(deltaSeconds);
      else if (pano?.active) pano.update(deltaSeconds);
      else controls.update();
      effects?.update(time / 1000, deltaSeconds, camera);
      soundRef.current?.setListener(camera, world);
      if (renderer.xr.isPresenting) {
        if (meshPassInVR) meshAntialias.renderXR(scene, camera, spark);
        else renderer.render(scene, camera);
      }
      else {
        // The photo is drawn over the scene; while it covers the frame the scene isn't drawn
        if (!pano?.covers) meshAntialias.render(scene, camera, spark);
        pano?.render();
      }
    });

    let mesh: SplatMesh | null = null;
    let environment: LoadedEnvironment | null = null;
    let windTurbines: WindTurbines | null = null;
    const load = async () => {
      try {
        setError(null);
        setLoadProgress({ stage: 'downloading', percent: 0 });

        // The splat and the terrain download together; the bar shows both once their sizes are known
        const received = { splat: 0, terrain: 0 };
        const totals = { splat: 0, terrain: 0 };
        const showProgress = () => {
          if (cancelled || !totals.splat || (env?.terrainUrl && !splatOnly && !totals.terrain)) return;
          const percent = Math.min(100, Math.floor(((received.splat + received.terrain) / (totals.splat + totals.terrain)) * 100));
          // Only re-render when the shown number changes
          setLoadProgress(prev => (prev?.percent === percent ? prev : { stage: 'downloading', percent }));
        };
        // Without it the scene still works, cut off at the edge of the site
        const environmentLoaded = env && !splatOnly
          ? loadSceneEnvironment(env, terrainAnisotropy(renderer), (loaded, total) => {
            received.terrain = loaded;
            totals.terrain = total;
            showProgress();
          }).catch((e: unknown) => {
            console.error('Error loading scene environment:', e);
            totals.terrain = 1;
            return null;
          })
          : Promise.resolve(null);
        const bytes = await download(assetUrl(splatUrl), downloadAbort.signal, (got, total) => {
          received.splat = got;
          totals.splat = total;
          showProgress();
        });
        if (cancelled) return;
        setLoadProgress({ stage: 'processing', percent: 100 });
        await nextFrame();

        // The site read off the splats, for the effects and the camera's floor (metres, y up)
        const metersPerFileUnit = metersPerUnit * SCENE_SCALE;
        const file = parseSplat(bytes, metersPerFileUnit);
        const siteAnalysis = analyzeSite(file, SITE_RADIUS_UNITS * metersPerUnit, (limits.radius + 2) * metersPerUnit);
        // Where a visitor can walk in VR, read off the splats; only headsets need it, and only at sites that hold up at
        // eye level
        const walkArea = (limits.vr !== false && await isVRSupported())
          ? buildWalkArea(bytes, metersPerFileUnit, { x: INITIAL_CAMERA_POSITION[0], z: -INITIAL_CAMERA_POSITION[2] },
            SITE_RADIUS_UNITS * metersPerUnit)
          : null;
        if (cancelled) return;

        // lod: Spark builds a level-of-detail tree in a worker and then draws at most a budget of splats per frame.
        // Headsets need it: Spark's budget for them (500k splats on a Quest) is below a scene's splat count (about
        // 1M). So does a scene above SPLAT_BUDGET anywhere else. Under the budget the whole scene is drawn, and
        // building the tree would only add seconds to loading. Spark keeps the bytes it's given (they move to its
        // worker), so it gets a copy: the site analysis reads the original.
        const splatBudget = trialBudget || SPLAT_BUDGET;
        const overBudget = bytes.byteLength / SPLAT_RECORD_BYTES > splatBudget;
        if (walkArea === null && overBudget) spark.lodSplatCount = splatBudget;
        mesh = new SplatMesh({ fileBytes: bytes.slice(), fileType: SplatFileType.SPLAT, lod: walkArea !== null || overBudget });
        mesh.scale.setScalar(SCENE_SCALE);
        world.add(mesh);
        const [, loadedEnvironment] = await Promise.all([mesh.initialized, environmentLoaded]);
        environment = loadedEnvironment;
        if (cancelled) {
          environment?.dispose();
          return;
        }
        if (environment) world.add(environment.group);
        analysis = siteAnalysis;
        // Lift the start camera out of the ground now that it's known: on a slope it can start below it
        if (liftAboveGround()) camera.lookAt(controls.target);

        if (turbineConfig) {
          windTurbines = addWindTurbines(world, turbineConfig, heading, environment ? { haze: background } : null);
          soundRef.current?.setTurbines(windTurbines.voices, 1 / metersPerUnit);
        }

        effects = await createSceneEffects({
          world, scene, renderer, spark, splat: mesh, file, analysis: siteAnalysis, environment, turbines: windTurbines,
          site: { lat, lng, heading, metersPerUnit, sun },
          splatRadius: limits.radius * metersPerUnit,
          background, far, npcs, scrubUrl: splatOnly ? undefined : env?.scrubUrl, scrubReach: env?.scrubReach,
          sea: env?.sea, land: splatOnly ? undefined : env?.land, skyPhoto: splatOnly ? undefined : env?.skyPhoto,
          smallTextures: isMobile() || isHeadsetBrowser(),
          skyGradient: env?.skyGradient, rim: env?.rim,
        });
        if (cancelled) {
          effects.dispose();
          return;
        }
        mesh = null; // the effects own it now
        effectsRef.current = effects;

        setEffectsReady(true);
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
        // Unmounting aborts the download, which lands here too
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
      downloadAbort.abort();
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
      windTurbines?.dispose();
      environment?.dispose();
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
        <SceneSound sound={sound} hasTurbines={!!turbines} />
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

import * as THREE from 'three';
import { groundHeight, isWalkable, walk, type WalkArea } from '@/utils/walkArea';

export const VR_CONFIG = {
  walkSpeed: 1.4, // meters per second with the stick pushed all the way
  stickDeadZone: 0.15,
  // Turning is in steps, which is easier on the stomach than smooth turning. The stick has to come back toward the
  // middle before the next step.
  snapTurnDegrees: 30,
  snapTurnPush: 0.7,
  snapTurnRelease: 0.35,
  // How quickly the view follows the ground up and down slopes (seconds)
  heightSmoothing: 0.12,
  // Rendering resolution and fixed foveation for the headset. Splats are expensive to draw, so these trade some
  // sharpness for frame rate (Spark's own VR helper renders at 0.5).
  framebufferScale: 0.75,
  foveation: 1,
  // Eye height when the headset can't tell where the floor is
  fallbackEyeHeight: 1.6,
  // A bigger jump of the head in one frame is the headset recentering, not the visitor walking
  maxFrameJump: 0.5,
  // Moving without controllers, with hand tracking. A pinch (thumb on index finger) counts as a controller's
  // trigger: held with the left hand, it walks where the head faces at walkSpeed. With the right hand, it picks up
  // a coin; throw it and let go, and the visitor jumps to where it lands.
  // Throws from a seat are short, so the coin flies this many times faster than the hand, up to maxThrowSpeed
  throwBoost: 2,
  maxThrowSpeed: 12, // meters per second
  // A slower hand drops the coin instead of throwing it (meters per second)
  minThrowSpeed: 1,
  // The throw's speed is the hand's fastest over throwSpeedSpan seconds within the last throwWindow seconds
  // before letting go: hands tend to slow down, and tracking to lag, right at the release
  throwSpeedSpan: 0.05,
  throwWindow: 0.15,
  coinRadius: 0.025, // meters
  maxFlightSeconds: 4,
  // Seconds the landing spot shows before the jump, and the fade to black and back around it
  landingPause: 0.35,
  fadeSeconds: 0.15,
};

const UP = new THREE.Vector3(0, 1, 0);
const GRAVITY = 9.81;
const COIN_COLOR = 0xf0b23a;
const MARKER_COLOR = 0xea580c; // orange-600, the site's accent

// Headset browsers, which can say "Android" or "Mobile" in their user agent too
const HEADSET_BROWSER = /Quest|OculusBrowser|VisionOS|XRBrowser|Pico|Lynx|MagicLeap/i;

/** A VR headset's own browser: its GPU is a phone's, drawing two views */
export const isHeadsetBrowser = () => HEADSET_BROWSER.test(navigator.userAgent);

/**
 * Whether to offer VR: a headset, or a computer with one attached. Phones can report VR support too, but a phone
 * held to the face with no controllers is a poor way to walk a site, so they keep the normal view (Spark's own VR
 * helper skips phones the same way).
 */
export async function isVRSupported(): Promise<boolean> {
  const userAgent = navigator.userAgent;
  if (!HEADSET_BROWSER.test(userAgent) && /Android|Mobile/i.test(userAgent)) return false;
  try {
    return !!navigator.xr && (await navigator.xr.isSessionSupported('immersive-vr'));
  } catch {
    return false;
  }
}

/**
 * Walking through a splat scene in a VR headset. The camera sits in a `rig` group; the headset moves the camera
 * inside the rig, and this moves the rig: the left stick walks, the right stick turns. Without controllers, a held
 * left-hand pinch walks and a coin thrown with the right hand jumps (see VR_CONFIG). The walk area keeps the
 * visitor on the ground, out of walls and bushes, and inside the part of the scene that was captured in detail.
 * Walking in the room is held to the same limits; a jump lands on the nearest spot it allows.
 *
 * While the session runs, the scene's world group (the splat and everything drawn with it) is shown upright and at
 * real size (see toUprightMeters in walkArea.ts); when it ends, it and the camera go back to how the desktop viewer
 * had them.
 */
export class VRWalk {
  private session: XRSession | null = null;
  private eyeOffset = 0;
  private lastHead: { x: number; z: number } | null = null;
  private turnReady = true;
  private desktopState: {
    worldPosition: THREE.Vector3;
    worldQuaternion: THREE.Quaternion;
    worldScale: THREE.Vector3;
    cameraPosition: THREE.Vector3;
    cameraQuaternion: THREE.Quaternion;
    fov: number;
    near: number;
    far: number;
  } | null = null;
  private readonly head = new THREE.Vector3();
  private readonly headQuaternion = new THREE.Quaternion();
  private readonly headEuler = new THREE.Euler();
  private readonly move = new THREE.Vector3();
  private readonly turn = new THREE.Quaternion();

  // Hands-free movement: the hand (or controller) holding its pinch to walk, and the coin while it's held (with
  // the hand's recent positions in the room, for the throw), flying, and after it lands
  private walkSource: XRInputSource | null = null;
  private heldCoin: { source: XRInputSource; samples: { time: number; position: THREE.Vector3 }[] } | null = null;
  private coinFlight: { velocity: THREE.Vector3; seconds: number; fromX: number; fromZ: number } | null = null;
  private landing: { seconds: number; to: { x: number; z: number } | null; jumped: boolean } | null = null;
  private clock = 0;
  private readonly hand = new THREE.Vector3();
  // The coin and the landing marker live in the scene; the fade is a black shell around the head
  private readonly props = new THREE.Group();
  private readonly coin = new THREE.Mesh(
    new THREE.CylinderGeometry(VR_CONFIG.coinRadius, VR_CONFIG.coinRadius, 0.004, 24),
    new THREE.MeshBasicMaterial({ color: COIN_COLOR })
  );
  // The landing marker: a ring on the ground, and a thin post that still shows from afar, where the ring is edge-on
  private readonly markerMaterial = new THREE.MeshBasicMaterial({
    color: MARKER_COLOR, transparent: true, opacity: 0.85, depthTest: false, depthWrite: false,
  });
  private readonly markerRing = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.4, 40).rotateX(-Math.PI / 2), this.markerMaterial);
  private readonly markerPost = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 1.4, 8).translate(0, 0.7, 0), this.markerMaterial);
  private readonly marker = new THREE.Group();
  private readonly fadeMaterial = new THREE.MeshBasicMaterial({
    color: 0x000000, side: THREE.BackSide, transparent: true, opacity: 0, depthTest: false, depthWrite: false,
  });
  private readonly fade = new THREE.Mesh(new THREE.SphereGeometry(0.3, 16, 8), this.fadeMaterial);

  constructor(
    private readonly renderer: THREE.WebGLRenderer,
    private readonly camera: THREE.PerspectiveCamera,
    private readonly rig: THREE.Group,
    private readonly world: THREE.Object3D,
    private readonly area: WalkArea,
    // Metres per unit of the world group, and the camera's far plane in VR (metres)
    private readonly metersPerWorldUnit: number,
    private readonly far: number,
    private readonly onActiveChange: (active: boolean) => void
  ) {
    // Drawn last and through the splats: the marker shows where the visitor will stand even behind a wall
    this.markerRing.renderOrder = this.markerPost.renderOrder = Number.MAX_SAFE_INTEGER - 1;
    this.fade.renderOrder = Number.MAX_SAFE_INTEGER;
    this.fade.frustumCulled = false;
    this.marker.add(this.markerRing, this.markerPost);
    this.props.add(this.coin, this.marker);
    this.resetHandsFree();
  }

  /** True while the headset shows the scene (not yet while the session is starting) */
  get active() {
    return this.session !== null && this.renderer.xr.isPresenting;
  }

  async enter() {
    if (this.session || !navigator.xr) return;
    const session = await navigator.xr.requestSession('immersive-vr', { optionalFeatures: ['local-floor', 'hand-tracking'] });

    // 'local-floor' puts the reference space's origin on the floor, so the headset's height is the visitor's
    // real eye height. Without it, assume a typical one.
    let referenceSpaceType: XRReferenceSpaceType = 'local-floor';
    try {
      await session.requestReferenceSpace('local-floor');
    } catch {
      referenceSpaceType = 'local';
    }
    this.eyeOffset = referenceSpaceType === 'local' ? VR_CONFIG.fallbackEyeHeight : 0;

    const { world, camera } = this;
    this.desktopState = {
      worldPosition: world.position.clone(),
      worldQuaternion: world.quaternion.clone(),
      worldScale: world.scale.clone(),
      cameraPosition: camera.position.clone(),
      cameraQuaternion: camera.quaternion.clone(),
      fov: camera.fov,
      near: camera.near,
      far: camera.far,
    };
    world.position.set(0, 0, 0);
    world.quaternion.set(1, 0, 0, 0); // 180 degrees about x: y-down becomes y-up
    world.scale.setScalar(this.metersPerWorldUnit);
    camera.near = 0.05;
    camera.far = this.far;

    const { spawn } = this.area;
    this.rig.position.set(spawn.x, groundHeight(this.area, spawn.x, spawn.z) + this.eyeOffset, spawn.z);
    this.rig.quaternion.setFromAxisAngle(UP, spawn.yaw);
    this.lastHead = null;
    this.turnReady = true;
    this.resetHandsFree();
    this.rig.parent?.add(this.props);
    camera.add(this.fade);

    const xr = this.renderer.xr;
    xr.enabled = true;
    xr.setReferenceSpaceType(referenceSpaceType);
    xr.setFramebufferScaleFactor(VR_CONFIG.framebufferScale);
    xr.setFoveation(VR_CONFIG.foveation);
    session.addEventListener('end', this.onSessionEnd);
    session.addEventListener('selectstart', this.onSelectStart);
    session.addEventListener('selectend', this.onSelectEnd);
    this.session = session;
    try {
      await xr.setSession(session);
    } catch (error) {
      session.removeEventListener('end', this.onSessionEnd);
      this.onSessionEnd();
      session.end().catch(() => {});
      throw error;
    }
    this.onActiveChange(true);
  }

  /** Call once per frame while the session runs, before rendering */
  update(deltaSeconds: number) {
    if (!this.active) return;
    const { rig, area, head } = this;

    // Where the head is in the scene: between the eyes, whose poses in the room three has already read from the
    // headset for this frame (the camera itself only gets this frame's pose when rendering)
    const xrCamera = this.renderer.xr.getCamera();
    const eyes = xrCamera.cameras;
    if (eyes.length >= 2) head.copy(eyes[0].position).add(eyes[1].position).multiplyScalar(0.5);
    else head.copy(xrCamera.position);
    rig.updateMatrixWorld();
    head.applyMatrix4(rig.matrixWorld);

    if (!this.lastHead) {
      // First frame: move the rig so the visitor's head is at the start point
      rig.position.x += area.spawn.x - head.x;
      rig.position.z += area.spawn.z - head.z;
      this.lastHead = { x: area.spawn.x, z: area.spawn.z };
      return;
    }
    if (Math.hypot(head.x - this.lastHead.x, head.z - this.lastHead.z) > VR_CONFIG.maxFrameJump) {
      // The headset recentered: keep the visitor where they were
      rig.position.x += this.lastHead.x - head.x;
      rig.position.z += this.lastHead.z - head.z;
      head.x = this.lastHead.x;
      head.z = this.lastHead.z;
    }

    this.clock += deltaSeconds;
    if (this.walkSource && !this.hasInputSource(this.walkSource)) this.walkSource = null;
    this.updateCoin(deltaSeconds);

    const { moveX, moveY: stickY, turnX } = this.readSticks();
    // A held pinch walks straight ahead, like the stick pushed all the way forward
    const moveY = this.walkSource && Math.hypot(moveX, stickY) <= VR_CONFIG.stickDeadZone ? -1 : stickY;

    if (this.turnReady && Math.abs(turnX) > VR_CONFIG.snapTurnPush) {
      // Turn the rig about the head, so the visitor turns on the spot
      this.turn.setFromAxisAngle(UP, (-Math.sign(turnX) * VR_CONFIG.snapTurnDegrees * Math.PI) / 180);
      rig.position.sub(head).applyQuaternion(this.turn).add(head);
      rig.quaternion.premultiply(this.turn);
      this.turnReady = false;
    } else if (Math.abs(turnX) < VR_CONFIG.snapTurnRelease) {
      this.turnReady = true;
    }

    // Walk where the head is facing, on the level. Stick y is negative when pushed forward.
    this.move.set(0, 0, 0);
    const push = Math.hypot(moveX, moveY);
    if (push > VR_CONFIG.stickDeadZone) {
      this.headQuaternion.copy(rig.quaternion).multiply(xrCamera.quaternion);
      this.headEuler.setFromQuaternion(this.headQuaternion, 'YXZ');
      const speed = (VR_CONFIG.walkSpeed * Math.min(1, (push - VR_CONFIG.stickDeadZone) / (1 - VR_CONFIG.stickDeadZone))) / push;
      this.move.set(moveX * speed * deltaSeconds, 0, moveY * speed * deltaSeconds).applyAxisAngle(UP, this.headEuler.y);
    }

    // Both kinds of movement, walking in the room and with the stick, go through the walk area from the last
    // allowed spot; the rig takes up whatever was refused, so the head stays where it may be
    const to = walk(area, this.lastHead.x, this.lastHead.z, head.x + this.move.x, head.z + this.move.z);
    rig.position.x += to.x - head.x;
    rig.position.z += to.z - head.z;
    this.lastHead = to;

    const floor = groundHeight(area, to.x, to.z) + this.eyeOffset;
    rig.position.y += (floor - rig.position.y) * (1 - Math.exp(-deltaSeconds / VR_CONFIG.heightSmoothing));
  }

  dispose() {
    if (this.session) {
      this.session.removeEventListener('end', this.onSessionEnd);
      this.session.end().catch(() => {});
      this.onSessionEnd();
    }
    for (const mesh of [this.coin, this.markerRing, this.markerPost, this.fade]) mesh.geometry.dispose();
    for (const material of [this.coin.material, this.markerMaterial, this.fadeMaterial]) material.dispose();
  }

  // A pinch with hand tracking, or a controller's trigger
  private onSelectStart = (event: XRInputSourceEvent) => {
    const source = event.inputSource;
    if (source.handedness === 'left') {
      this.walkSource = source;
    } else if (source.handedness === 'right' && !this.heldCoin && !this.coinFlight && !this.landing) {
      this.heldCoin = { source, samples: [] };
    }
  };

  private onSelectEnd = (event: XRInputSourceEvent) => {
    if (event.inputSource === this.walkSource) this.walkSource = null;
    if (event.inputSource === this.heldCoin?.source) this.releaseCoin();
  };

  /** The coin in the hand, in flight, and the jump once it lands */
  private updateCoin(deltaSeconds: number) {
    const { coin, rig, area, head } = this;
    rig.updateMatrixWorld();

    const held = this.heldCoin;
    if (held && !this.hasInputSource(held.source)) {
      // The hand was lost mid-throw: let go with the speed measured so far
      this.releaseCoin();
    } else if (held && this.readHand(held.source)) {
      held.samples.push({ time: this.clock, position: this.hand.clone() });
      const oldest = this.clock - VR_CONFIG.throwWindow - VR_CONFIG.throwSpeedSpan;
      while (held.samples.length > 2 && held.samples[0].time < oldest) held.samples.shift();
      coin.position.copy(this.hand).applyMatrix4(rig.matrixWorld);
      coin.visible = true;
    }

    const flight = this.coinFlight;
    if (flight) {
      flight.seconds += deltaSeconds;
      flight.velocity.y -= GRAVITY * deltaSeconds;
      coin.position.addScaledVector(flight.velocity, deltaSeconds);
      coin.rotation.x += deltaSeconds * 15;
      const rest = groundHeight(area, coin.position.x, coin.position.z) + VR_CONFIG.coinRadius;
      if ((flight.velocity.y < 0 && coin.position.y <= rest) || flight.seconds > VR_CONFIG.maxFlightSeconds) {
        coin.position.y = rest;
        coin.rotation.set(0, 0, 0);
        this.coinFlight = null;
        const to = this.standingSpot(coin.position.x, coin.position.z, flight.fromX, flight.fromZ);
        this.landing = { seconds: 0, to, jumped: false };
        if (to) {
          this.marker.position.set(to.x, groundHeight(area, to.x, to.z) + 0.03, to.z);
          this.marker.visible = true;
        }
      }
    }

    const landing = this.landing;
    if (!landing) return;
    landing.seconds += deltaSeconds;
    const { fadeSeconds } = VR_CONFIG;
    const t = landing.seconds - VR_CONFIG.landingPause;
    if (!landing.to) {
      if (t >= 0) this.resetHandsFree();
      return;
    }
    if (!landing.jumped && t >= fadeSeconds) {
      // Fully faded out: move the rig so the head stands on the landing spot
      const { to } = landing;
      rig.position.x += to.x - head.x;
      rig.position.z += to.z - head.z;
      rig.position.y = groundHeight(area, to.x, to.z) + this.eyeOffset;
      head.x = to.x;
      head.z = to.z;
      this.lastHead = { x: to.x, z: to.z };
      landing.jumped = true;
      coin.visible = false;
      this.marker.visible = false;
    }
    if (t >= 2 * fadeSeconds) {
      this.resetHandsFree();
      return;
    }
    this.setFade(t <= 0 ? 0 : t < fadeSeconds ? t / fadeSeconds : 2 - t / fadeSeconds);
  }

  /** Lets go of the coin: thrown with the hand's speed, or dropped if the hand was nearly still */
  private releaseCoin() {
    const held = this.heldCoin;
    this.heldCoin = null;
    const velocity = held ? this.throwVelocity(held.samples) : null;
    if (!held || !velocity || !this.lastHead) {
      this.coin.visible = false;
      return;
    }
    this.rig.updateMatrixWorld();
    velocity.applyQuaternion(this.rig.quaternion).multiplyScalar(VR_CONFIG.throwBoost).clampLength(0, VR_CONFIG.maxThrowSpeed);
    this.coin.position.copy(held.samples[held.samples.length - 1].position).applyMatrix4(this.rig.matrixWorld);
    this.coin.visible = true;
    this.coinFlight = { velocity, seconds: 0, fromX: this.lastHead.x, fromZ: this.lastHead.z };
  }

  /** The hand's fastest velocity in the room before letting go (see throwWindow), or null if below minThrowSpeed */
  private throwVelocity(samples: { time: number; position: THREE.Vector3 }[]) {
    const last = samples[samples.length - 1];
    if (!last) return null;
    const { throwSpeedSpan, throwWindow } = VR_CONFIG;
    let best: THREE.Vector3 | null = null;
    let bestSpeed = VR_CONFIG.minThrowSpeed;
    let from = 0;
    for (const sample of samples) {
      if (sample.time < last.time - throwWindow) continue;
      // The latest sample at least throwSpeedSpan earlier
      while (from + 1 < samples.length && samples[from + 1].time <= sample.time - throwSpeedSpan) from++;
      const seconds = sample.time - samples[from].time;
      if (seconds < throwSpeedSpan / 2) continue;
      const velocity = sample.position.clone().sub(samples[from].position).divideScalar(seconds);
      const speed = velocity.length();
      if (speed > bestSpeed) {
        best = velocity;
        bestSpeed = speed;
      }
    }
    return best;
  }

  /**
   * Where to stand for a coin that landed at (x, z), thrown from (fromX, fromZ): there if a visitor may stand
   * there, otherwise the nearest such spot back along the throw. Null if there is none.
   */
  private standingSpot(x: number, z: number, fromX: number, fromZ: number) {
    const steps = Math.ceil(Math.hypot(x - fromX, z - fromZ) / (this.area.cellSize / 2));
    for (let s = 0; s <= steps; s++) {
      const f = steps ? s / steps : 0;
      const spotX = x + (fromX - x) * f;
      const spotZ = z + (fromZ - z) * f;
      if (isWalkable(this.area, spotX, spotZ)) return { x: spotX, z: spotZ };
    }
    return null;
  }

  /**
   * Where a hand holds the coin, in the room (the rig's frame), into `this.hand`: between the thumb and index finger
   * tips with hand tracking, at the grip with a controller. False if the hand isn't tracked this frame.
   */
  private readHand(source: XRInputSource) {
    const frame = this.renderer.xr.getFrame();
    const space = this.renderer.xr.getReferenceSpace();
    if (!frame || !space) return false;
    const thumb = source.hand?.get('thumb-tip');
    const index = source.hand?.get('index-finger-tip');
    if (thumb && index && frame.getJointPose) {
      const a = frame.getJointPose(thumb, space)?.transform.position;
      const b = frame.getJointPose(index, space)?.transform.position;
      if (a && b) {
        this.hand.set((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2);
        return true;
      }
    }
    const position = frame.getPose(source.gripSpace ?? source.targetRaySpace, space)?.transform.position;
    if (!position) return false;
    this.hand.set(position.x, position.y, position.z);
    return true;
  }

  private hasInputSource(source: XRInputSource) {
    for (const s of this.session?.inputSources ?? []) if (s === source) return true;
    return false;
  }

  private setFade(opacity: number) {
    this.fadeMaterial.opacity = Math.min(Math.max(opacity, 0), 1);
    this.fade.visible = this.fadeMaterial.opacity > 0;
  }

  private resetHandsFree() {
    this.walkSource = null;
    this.heldCoin = null;
    this.coinFlight = null;
    this.landing = null;
    this.coin.visible = false;
    this.marker.visible = false;
    this.setFade(0);
  }

  private readSticks() {
    let moveX = 0;
    let moveY = 0;
    let turnX = 0;
    for (const source of this.session?.inputSources ?? []) {
      const axes = source.gamepad?.axes;
      if (!axes) continue;
      // The 'xr-standard' layout puts the thumbstick on axes 2 and 3; some controllers only have 0 and 1
      const x = axes.length >= 4 ? axes[2] : (axes[0] ?? 0);
      const y = axes.length >= 4 ? axes[3] : (axes[1] ?? 0);
      if (source.handedness === 'right') {
        turnX = x;
      } else {
        moveX = x;
        moveY = y;
      }
    }
    return { moveX, moveY, turnX };
  }

  private onSessionEnd = () => {
    this.session?.removeEventListener('selectstart', this.onSelectStart);
    this.session?.removeEventListener('selectend', this.onSelectEnd);
    this.session = null;
    this.lastHead = null;
    this.resetHandsFree();
    this.props.removeFromParent();
    this.fade.removeFromParent();
    this.renderer.xr.enabled = false;
    this.rig.position.set(0, 0, 0);
    this.rig.quaternion.identity();
    const state = this.desktopState;
    if (state) {
      this.world.position.copy(state.worldPosition);
      this.world.quaternion.copy(state.worldQuaternion);
      this.world.scale.copy(state.worldScale);
      this.camera.position.copy(state.cameraPosition);
      this.camera.quaternion.copy(state.cameraQuaternion);
      this.camera.scale.set(1, 1, 1);
      this.camera.fov = state.fov;
      this.camera.near = state.near;
      this.camera.far = state.far;
      this.camera.zoom = 1;
      this.camera.updateProjectionMatrix();
      this.desktopState = null;
    }
    this.onActiveChange(false);
  };
}

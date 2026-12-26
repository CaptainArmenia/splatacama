import * as THREE from 'three';

/**
 * Which splats are in a view or near it. Most of a scene is out of a phone's narrow view (60 to 85 % of it), and Spark
 * has the graphics chip fetch every splat before it finds that out: on a phone, most of a frame's time.
 *
 * It goes by the shape of the view and how it moves, whatever the device. A headset's two eyes count as one view that
 * holds both: they get the same splats, and each may look a little outwards.
 */

/**
 * The splats that reach into the view, and those that reach into a wider one round it, for when the camera does more
 * than was foreseen. Each is eight planes in the .splat file's frame, of five numbers: x y z and a number, which
 * multiplied with a splat's middle, and the last with how far it reaches from there, give nothing below 0 for a splat
 * that is in (all five are 0 where there is no edge). Four planes are the view's edges. The other four are Spark's: it leaves out what has its middle too far
 * outside, however large it is.
 */
export type NearView = { tight: readonly number[]; wide: readonly number[] };

// While the camera moves, an order is shown from when its sort is done until the next one's is. So its splats are chosen
// for the way the camera will go in that time if it goes on as since the last sort: for the views at some places on it
// (`along`, in times between two sorts, from when it is done), each a little wider for what can't be foreseen: turned
// (radians) and moved (the viewer's units) so much, and so much of what it does between two sorts (`around`). The wider
// ones are also for a camera that stops, or turns back
const TIGHT = { turn: THREE.MathUtils.degToRad(1), move: 0.1, around: 0.15, along: [0, 0.6, 1.2] };
const WIDE = { turn: THREE.MathUtils.degToRad(8), move: 1.2, around: 0.5, along: [-1.2, -0.4, 0.4, 1.2, 2] };
// Turning this much between two sorts (radians), it has jumped, and says nothing about where to. (A slow phone turns 30
// degrees in between: with all splats for that its frames took longer, so it turned further still, and never got out.)
// And to a side where the view goes further out than this, no plane is worth it
const FASTEST = THREE.MathUtils.degToRad(70);
const WIDEST = THREE.MathUtils.degToRad(80);
// "Near" is turned out sideways and upwards, which is a little less in the corners
const IN_THE_CORNERS = 0.8;
// A camera this close to where it was (the viewer's units, radians) needs no other order of the splats
const SAME_PLACE = 0.001;
const SAME_WAY = TIGHT.turn / 4;
// How far a view reaches to its right, left, top and bottom may differ this much, for each unit into it, and be the same
// view: a headset works its eyes out anew for each frame
const SAME_REACH = 0.002;

/** The splats chosen for the view a sort is made for, and the views they are good for */
export class ViewChoice {
  // The camera's place at the sort
  private readonly position = new THREE.Vector3();
  private readonly rotation = new THREE.Quaternion();
  private readonly reach: Reach | null;
  // The planes round the tight and the wide view, in the camera's frame at the sort: to its right, left, top and bottom, for
  // its own edges and for Spark's. Each is how far out it goes for each unit into the view, and how far out it starts
  private readonly planes: { edges: Plane[]; drawn: Plane[] }[] = [];
  /** For the sort; null: all splats */
  readonly near: NearView | null = null;
  /** Made on the move, so with many splats or all: worth another sort once this one is in, even if the camera has stopped */
  readonly isLoose: boolean;

  /**
   * `camera`: in VR, three.js' camera for both eyes; `clip`: how far outside the view's edges Spark still draws a
   * splat's centre (1: at them); `last`: the sort before this one; `sortTakes`: how long a sort takes, as a share of the
   * time between two
   */
  constructor(camera: THREE.Camera, splats: THREE.Object3D, private readonly clip: number, last: ViewChoice | null, sortTakes = 1) {
    camera.matrixWorld.decompose(this.position, this.rotation, SCALE);
    this.reach = reachOf(camera, clip);
    const from = last ?? this;
    const turned = from.rotation.angleTo(this.rotation);
    const moved = from.position.distanceTo(this.position);
    this.isLoose = turned > TIGHT.turn || moved > TIGHT.move;

    const edges = reachOf(camera, 1);
    if (!this.reach || !edges || turned > FASTEST) return;
    const way = new Way(from.position, from.rotation, this.position, this.rotation);
    for (const { turn, move, around, along } of [TIGHT, WIDE]) {
      const at = along.map(time => way.at((time < 0 ? 0 : Math.min(1, sortTakes)) + time));
      const round = (sides: number[], apart: number) => sides.map((_, side) => {
        // The least that holds the views at all those places
        let out = -Infinity;
        for (const { rotation } of at) out = Math.max(out, outermost(rotation, sides, side));
        const angle = Math.atan(out) + (turn + around * turned) / IN_THE_CORNERS;
        if (angle > WIDEST) return NO_PLANE;
        out = Math.tan(angle);
        const spare = (move + around * moved + apart) * (1 + Math.abs(out));
        return { out, start: Math.max(...at.map(({ position }) => startOf(position, out, side))) + spare };
      });
      this.planes.push({ edges: round(edges.sides, edges.apart), drawn: round(this.reach.sides, this.reach.apart) });
    }

    const m = MATRIX.compose(this.position, this.rotation, SCALE.set(1, 1, 1)).invert().multiply(splats.matrixWorld).elements;
    const size = splats.matrixWorld.getMaxScaleOnAxis();
    const [tight, wide] = this.planes.map(({ edges: own, drawn }) => {
      // For each side: (how far into the view) * out + start - (how far out to that side). Towards the edge a splat is drawn
      // longer, and as Spark has it, for where its middle is: at most where it leaves it out
      const numbers = ({ out, start }: Plane, side: number, outer: number) => {
        if (out === Infinity) return [0, 0, 0, 0, 0];
        const [row, sign] = [side >> 1, side % 2 ? -1 : 1];
        return [
          ...[0, 4, 8].map(column => -m[column + 2] * out - sign * m[column + row]),
          -m[14] * out + start - sign * m[12 + row],
          outer && size * Math.hypot(1, outer),
        ];
      };
      return [...own.flatMap((plane, side) => numbers(plane, side, outerMost(drawn[side].out))), ...drawn.flatMap((plane, side) => numbers(plane, side, 0))];
    });
    this.near = { tight, wide };
  }

  /** Whether everything to be drawn from here is among those chosen for the view, or for the wider one */
  covers(camera: THREE.Camera, which: 'tight' | 'wide'): boolean {
    if (!this.near || !this.reach || !this.hasLensOf(camera)) return false;
    const chosen = which === 'tight' ? 0 : 1;
    const edges = reachOf(camera, 1);
    if (!edges) return false;
    camera.matrixWorld.decompose(POSITION, ROTATION, SCALE);
    const { position, rotation } = seenFrom(this.position, this.rotation, POSITION, ROTATION);
    const { edges: own, drawn } = this.planes[chosen];
    const { sides, apart } = this.reach;
    const isIn = (planes: Plane[], of: number[]) => planes.every(({ out, start }, side) => (
      out === Infinity || (outermost(rotation, of, side) <= out && startOf(position, out, side) + apart * (1 + Math.abs(out)) <= start)));
    return isIn(own, edges.sides) && isIn(drawn, sides);
  }

  /** Whether this view has moved on from the one a sort was made for, or that one was only a guess */
  isOutdated(camera: THREE.Camera): boolean {
    if (this.isLoose || !this.hasLensOf(camera)) return true;
    camera.matrixWorld.decompose(POSITION, ROTATION, SCALE);
    return POSITION.distanceTo(this.position) > SAME_PLACE || ROTATION.angleTo(this.rotation) > SAME_WAY;
  }

  /** Whether it was made with the lens the camera has now */
  hasLensOf(camera: THREE.Camera): boolean {
    const reach = reachOf(camera, this.clip);
    if (!reach || !this.reach) return reach === this.reach;
    const { sides, apart } = this.reach;
    return Math.abs(reach.apart - apart) < SAME_REACH && reach.sides.every((side, i) => Math.abs(side - sides[i]) < SAME_REACH);
  }
}

type Plane = { out: number; start: number };
const NO_PLANE: Plane = { out: Infinity, start: 0 };
// (a splat's middle is nowhere drawn further out than this)
const outerMost = (out: number) => Math.min(Math.abs(out), Math.tan(WIDEST));
type Place = { position: THREE.Vector3; rotation: THREE.Quaternion };

/** How far out to one side the outermost of a turned view's corners goes, for each unit into the frame it is turned in */
function outermost(rotation: THREE.Quaternion, sides: number[], side: number): number {
  let most = -Infinity;
  for (const x of [sides[0], -sides[1]]) {
    for (const y of [sides[2], -sides[3]]) {
      CORNER.set(x, y, -1).applyQuaternion(rotation);
      // (a corner that looks to the side or back: no plane holds it)
      if (!(CORNER.z < 0)) return Infinity;
      most = Math.max(most, (side >> 1 ? CORNER.y : CORNER.x) * (side % 2 ? -1 : 1) / -CORNER.z);
    }
  }
  return most;
}
/** How far out a plane has to start to hold a point */
const startOf = (point: THREE.Vector3, out: number, side: number) => (side >> 1 ? point.y : point.x) * (side % 2 ? -1 : 1) + point.z * out;

/** A place in the frame of another */
function seenFrom(position: THREE.Vector3, rotation: THREE.Quaternion, of: THREE.Vector3, turned: THREE.Quaternion): Place {
  const back = rotation.clone().invert();
  return { position: of.clone().sub(position).applyQuaternion(back), rotation: back.multiply(turned) };
}

/**
 * The way a camera goes on that has got from one place to another: round the same axis, at the same pace, as one that
 * circles a point does
 */
class Way {
  private readonly axis = new THREE.Vector3(0, 1, 0);
  private readonly angle: number;
  private readonly middle = new THREE.Vector3();
  private readonly shift = new THREE.Vector3();

  constructor(from: THREE.Vector3, fromRotation: THREE.Quaternion, private readonly to: THREE.Vector3, private readonly toRotation: THREE.Quaternion) {
    const turn = toRotation.clone().multiply(fromRotation.clone().invert()).normalize();
    if (turn.w < 0) turn.set(-turn.x, -turn.y, -turn.z, -turn.w);
    this.angle = 2 * Math.acos(Math.min(1, turn.w));
    this.shift.subVectors(to, from);
    // (hardly turned: straight on)
    if (this.angle < 1e-3) {
      this.angle = 0;
      return;
    }
    this.axis.set(turn.x, turn.y, turn.z).normalize();
    // Along the axis it goes straight, and round it in a circle: its middle is where both ends are as far from
    const across = this.shift.clone().addScaledVector(this.axis, -this.shift.dot(this.axis));
    this.middle.copy(from).addScaledVector(across, 0.5).addScaledVector(this.axis.clone().cross(across), 0.5 / Math.tan(this.angle / 2));
    this.shift.sub(across);
  }

  /** Where it will be after so many times as long as that took, in the frame of where it is */
  at(time: number): Place {
    const turn = new THREE.Quaternion().setFromAxisAngle(this.axis, this.angle * time);
    const position = this.to.clone();
    if (this.angle) position.sub(this.middle).applyQuaternion(turn).add(this.middle);
    position.addScaledVector(this.shift, time);
    return seenFrom(this.to, this.toRotation, position, turn.multiply(this.toRotation));
  }
}

/**
 * How far a view reaches to its right, left, top and bottom for each unit into it, and how far its eyes are from its
 * middle; null if it isn't one that narrows to a point, or can't be held between four planes
 */
type Reach = { sides: number[]; apart: number };
function reachOf(camera: THREE.Camera, clip: number): Reach | null {
  const both = camera as THREE.ArrayCamera;
  const isHeadset = both.isArrayCamera && both.cameras.length > 0;
  const sides = [-Infinity, -Infinity, -Infinity, -Infinity];
  let apart = 0;
  if (isHeadset) TO_VIEW.copy(camera.matrixWorld).invert();
  for (const eye of isHeadset ? both.cameras : [camera]) {
    const { elements } = eye.projectionMatrix;
    if (elements[11] !== -1 || !(elements[0] > 0) || !(elements[5] > 0)) return null;
    if (isHeadset) {
      FROM_EYE.multiplyMatrices(TO_VIEW, eye.matrixWorld);
      apart = Math.max(apart, POSITION.setFromMatrixPosition(FROM_EYE).applyMatrix4(camera.matrixWorld)
        .distanceTo(MOVED.setFromMatrixPosition(camera.matrixWorld)));
    }
    for (const [x, y] of CORNERS) {
      CORNER.set((x * clip + elements[8]) / elements[0], (y * clip + elements[9]) / elements[5], -1);
      if (isHeadset) CORNER.transformDirection(FROM_EYE);
      const depth = -CORNER.z;
      if (!(depth > 0)) return null;
      sides[0] = Math.max(sides[0], CORNER.x / depth);
      sides[1] = Math.max(sides[1], -CORNER.x / depth);
      sides[2] = Math.max(sides[2], CORNER.y / depth);
      sides[3] = Math.max(sides[3], -CORNER.y / depth);
    }
  }
  return { sides, apart };
}
const CORNERS = [[1, 1], [1, -1], [-1, 1], [-1, -1]] as const;
const CORNER = new THREE.Vector3();
const TO_VIEW = new THREE.Matrix4();
const FROM_EYE = new THREE.Matrix4();
const MATRIX = new THREE.Matrix4();
const POSITION = new THREE.Vector3();
const ROTATION = new THREE.Quaternion();
const SCALE = new THREE.Vector3();
const MOVED = new THREE.Vector3();

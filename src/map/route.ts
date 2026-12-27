import * as THREE from 'three';

/** A point of the map in kilometres east and north of its origin */
export type Spot = readonly [east: number, north: number];

/** Where something on a route is, and the way it goes there (of length 1) */
export interface Place { x: number; z: number; east: number; south: number }

/**
 * A smooth line through some points, measured out: a distance along it gives a place. A closed one goes round and round.
 * `step`: the kilometres between the points it stores, less than its tightest turn needs
 */
export class Route {
  readonly length: number;
  private readonly points: Float32Array;
  private readonly last: number;

  constructor(spots: readonly Spot[], private readonly closed = false, step = 0.02) {
    const curve = new THREE.CatmullRomCurve3(spots.map(([east, north]) => new THREE.Vector3(east, 0, -north)), closed, 'centripetal');
    curve.arcLengthDivisions = spots.length * 100;
    this.length = curve.getLength();
    this.last = Math.ceil(this.length / step);
    this.points = new Float32Array(curve.getSpacedPoints(this.last).flatMap(({ x, z }) => [x, z]));
  }

  at(along: number, place: Place): Place {
    const { points, last, closed } = this;
    const share = along / this.length;
    const at = (closed ? THREE.MathUtils.euclideanModulo(share, 1) : THREE.MathUtils.clamp(share, 0, 1)) * last;
    const i = Math.min(Math.floor(at), last - 1);
    const t = at - i;
    // The way between two points turns evenly from the way at one to the way at the other
    const beside = (k: number) => (closed ? THREE.MathUtils.euclideanModulo(k, last) : THREE.MathUtils.clamp(k, 0, last)) * 2;
    const [a, b, c, d] = [beside(i - 1), i * 2, (i + 1) * 2, beside(i + 2)];
    place.x = points[b] + (points[c] - points[b]) * t;
    place.z = points[b + 1] + (points[c + 1] - points[b + 1]) * t;
    const east = (points[c] - points[a]) * (1 - t) + (points[d] - points[b]) * t;
    const south = (points[c + 1] - points[a + 1]) * (1 - t) + (points[d + 1] - points[b + 1]) * t;
    const size = Math.hypot(east, south) || 1;
    place.east = east / size;
    place.south = south / size;
    return place;
  }

  /** How far along it comes closest to a point */
  nearest([east, north]: Spot): number {
    let best = Infinity;
    let at = 0;
    for (let i = 0; i <= this.last; i++) {
      const away = Math.hypot(this.points[i * 2] - east, this.points[i * 2 + 1] + north);
      if (away < best) [best, at] = [away, i];
    }
    return (at / this.last) * this.length;
  }
}

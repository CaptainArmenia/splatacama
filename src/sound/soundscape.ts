import * as THREE from 'three';
import type { SiteAnalysis } from '@/effects/siteAnalysis';

/** One direction the sea is heard from */
export type SeaSource = {
  /** The recording (a name in sounds.json) */
  sound: string;
  /** Where: degrees clockwise from north, and metres from the site's centre */
  bearing: number;
  metres: number;
  /** How loud (dB) and how dull (a low-pass, Hz) it arrives: at a visitor's ear, and 30 m up */
  level: [number, number];
  cutoff: [number, number];
};

/**
 * What is heard at a site (src/data/soundscapes.json, written by the splat pipeline's tools/sound_sites.py: the sea's
 * directions, levels and dullness come from a model of the surf along the real coast and the land in its way).
 */
export type Soundscape = {
  /** Metres to the nearest shore, and how high the site stands over the sea */
  shore: number;
  aboveSea: number;
  /** All of it louder by this much (dB): the calm places are turned up a little, as ears do */
  gain?: number;
  /** None far inland */
  sea: SeaSource[];
  /** Whether it comes from several sides alike, as on a point: no single direction to name */
  seaAround?: boolean;
  /** How strong the wind is, 1 being the water's edge: at a visitor's ear, and 30 m up */
  wind: [number, number];
  /** Its recordings: the wind over this ground, and in what grows here (none where nothing rustles), each with how much
   * louder or softer than usual (dB) */
  air: string;
  airDb?: number;
  plants?: string;
  plantsDb?: number;
  /** The animals heard by day and at night (names in SPECIES). The first is the voice of the place: heard first, and most
   * often. How many of it there are, each calling from a place of its own (1), and how busy they all are (1 is usual) */
  birds: string[];
  nightBirds: string[];
  flock?: number;
  bustle?: number;
  /** How much louder than usual they are here (dB), to be heard over this shore */
  lifeDb?: number;
  /** How many crickets at night, 0 to 1 */
  crickets: number;
  /** Whether there are stone walls to get out of the wind behind */
  walls?: boolean;
  /** What sounds only here, by where it is: metres east and north of the site's centre */
  horses?: [number, number][];
  well?: [number, number];
  cactus?: boolean;
  /** A former majada where goats were kept: their bells can be turned on, as a memory */
  goats?: boolean;
};

/** The effects that change what is heard; `hour` counts on past midnight (27 is 3 in the morning) */
export type Mood = { night: boolean; hour: number; fog: boolean };

/** The visitor's ears, in the site's metric frame (metres, y up; see siteAnalysis.ts) */
export type Ear = {
  position: THREE.Vector3;
  /** Toward the right ear */
  right: THREE.Vector3;
  /** Metres above the ground */
  height: number;
};

/** Turns places around the site into the frame the scene is drawn in, which the sounds are placed in too */
export class SiteFrame {
  private readonly cos: number;
  private readonly sin: number;

  constructor(heading: number, readonly metersPerUnit: number) {
    this.cos = Math.cos(THREE.MathUtils.degToRad(heading));
    this.sin = Math.sin(THREE.MathUtils.degToRad(heading));
  }

  /** From metres east, up and north of the site's centre to the metric frame (metres, y up) */
  fromCompass(east: number, up: number, north: number): THREE.Vector3 {
    return new THREE.Vector3(east * this.cos + north * this.sin, up, east * this.sin - north * this.cos);
  }

  /** The point `metres` away in a compass direction, in the metric frame */
  toward(bearing: number, metres: number, up = 0): THREE.Vector3 {
    const angle = THREE.MathUtils.degToRad(bearing);
    return this.fromCompass(Math.sin(angle) * metres, up, Math.cos(angle) * metres);
  }

  /** From the metric frame to the viewer's (y down, in its units), and back: turning about x does both */
  toViewer(point: THREE.Vector3): THREE.Vector3 {
    return new THREE.Vector3(point.x, -point.y, -point.z).divideScalar(this.metersPerUnit);
  }

  toMetric(point: THREE.Vector3): THREE.Vector3 {
    return new THREE.Vector3(point.x, -point.y, -point.z).multiplyScalar(this.metersPerUnit);
  }
}

export const dbToGain = (db: number) => 10 ** (db / 20);
export const between = ([low, high]: readonly [number, number], random = Math.random) => low + random() * (high - low);
export const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

const targets = new WeakMap<AudioParam, number>();
/** Glides a parameter to a value, unless it's there or on its way already: with an event for every call, they'd pile up
 * while the visitor stands still */
export function glideTo(param: AudioParam, value: number, now: number, seconds: number) {
  const target = targets.get(param);
  if (target !== undefined && Math.abs(value - target) <= 0.01 * Math.abs(target)) return;
  targets.set(param, value);
  param.setTargetAtTime(value, now, seconds);
}

/** Between a value at a visitor's ear and one 30 m up, `height` metres above the ground: most of it changes low down,
 * where the land first stops being in the way */
export function atHeight([low, high]: readonly [number, number], height: number) {
  return low + (high - low) * Math.min(1, Math.max(0, (height - 1.6) / 28.4)) ** 0.7;
}

// This coast's wind through the day (Open-Meteo's reanalysis, Nov 2025 to Jan 2026), as a share of the afternoon's
// 6 m/s: from the southwest by day, weaker and from the south at night, weakest before dawn. [hour, share]
const WIND_BY_HOUR = [[19, 0.95], [21, 0.8], [24, 0.66], [27, 0.58], [30, 0.48]];
const WIND_FROM = { day: 215, night: 175 };
// The camanchaca comes in on calm air
const FOG_WIND = 0.6;
// The ears are taken this much lower than the camera, which can't go under a standing visitor's eyes: at the walls it's
// as if one sat down behind them
const SITTING = 0.7;
// How far upwind a wall or a rock still shelters, metres
const SHELTER_REACH = 9;

/** Where the wind comes from, in degrees */
export const windFrom = (mood: Mood) => (mood.night ? WIND_FROM.night : WIND_FROM.day);

/** How strong the wind is, 1 being this coast's afternoon over open ground: by the hour, the fog and the height */
export function windStrength(open: readonly [number, number], mood: Mood, height: number) {
  let share = 1;
  if (mood.night) {
    const next = WIND_BY_HOUR.findIndex(([hour]) => hour >= mood.hour);
    if (next < 0) share = WIND_BY_HOUR[WIND_BY_HOUR.length - 1][1];
    else if (next === 0) share = WIND_BY_HOUR[0][1];
    else {
      const [[h0, s0], [h1, s1]] = [WIND_BY_HOUR[next - 1], WIND_BY_HOUR[next]];
      share = s0 + ((s1 - s0) * (mood.hour - h0)) / (h1 - h0);
    }
  }
  // (wind grows with height, as over any rough ground)
  const lift = Math.min(1.5, (Math.max(height, 1.5) / 2) ** 0.14);
  return atHeight(open, height) * share * (mood.fog ? FOG_WIND : 1) * lift;
}

/**
 * How sheltered the visitor is from the wind, 0 to 1, by what stands upwind of them: the walls were built for this. A
 * wall shelters who is lower than its top and close behind it. `upwind` points to where the wind comes from.
 */
export function shelterAt(analysis: SiteAnalysis, position: THREE.Vector3, upwind: THREE.Vector3): number {
  const ear = position.y - SITTING;
  const base = Math.atan2(upwind.z, upwind.x);
  let sum = 0;
  const rays = [-0.4, 0, 0.4];
  for (const turn of rays) {
    const dx = Math.cos(base + turn);
    const dz = Math.sin(base + turn);
    let steepest = -Infinity;
    for (let d = 0.4; d < SHELTER_REACH; d += 0.2) {
      const x = position.x + dx * d;
      const z = position.z + dz * d;
      if (analysis.cellOf(x, z) < 0) break;
      // (farther walls shelter less: the wind comes down again behind them)
      steepest = Math.max(steepest, (analysis.topAt(x, z) - ear) / d - 0.03 * d);
    }
    sum += smoothstep(-0.4, 0.25, steepest);
  }
  return sum / rays.length;
}

/** The site's bushes, as the middles of clumps (metric frame, at their tops), the largest first */
export function bushClumps(analysis: SiteAnalysis, clumpMetres = 1.6, most = 60): THREE.Vector3[] {
  const { n, cell, half, bush, captured, top } = analysis;
  const size = Math.max(1, Math.round(clumpMetres / cell));
  const clumps: { cells: number; at: THREE.Vector3 }[] = [];
  for (let z0 = 0; z0 < n; z0 += size) {
    for (let x0 = 0; x0 < n; x0 += size) {
      let cells = 0;
      let x = 0;
      let z = 0;
      let y = -Infinity;
      for (let zz = z0; zz < Math.min(n, z0 + size); zz++) {
        for (let xx = x0; xx < Math.min(n, x0 + size); xx++) {
          const k = zz * n + xx;
          if (!bush[k] || !captured[k]) continue;
          cells++;
          x += xx;
          z += zz;
          y = Math.max(y, top[k]);
        }
      }
      if (cells < size * size * 0.15) continue;
      clumps.push({ cells, at: new THREE.Vector3(-half + (x / cells + 0.5) * cell, y, -half + (z / cells + 0.5) * cell) });
    }
  }
  return clumps.sort((a, b) => b.cells - a.cells).slice(0, most).map(({ at }) => at);
}

import { describe, expect, it } from 'vitest';
import { MotionDetail } from './motionDetail';

/** Moves the camera for some seconds on a device that takes `cost(resolution)` milliseconds a frame, on a 60 Hz screen */
const move = (motion: MotionDetail, from: number, seconds: number, cost: (resolution: number) => number) => {
  let now = from;
  let resolution = 1;
  const drawn: number[] = [];
  while (now < from + seconds * 1000) {
    resolution = motion.frame(now, true);
    drawn.push(resolution);
    now += Math.max(1, Math.ceil(cost(resolution) / 16.7)) * 16.7;
  }
  return { now, resolution, drawn };
};
const phone = (speed: number) => (resolution: number) => (30 * resolution ** 2 + 12) * speed;

describe('MotionDetail', () => {
  it('leaves a device that keeps up alone', () => {
    const motion = new MotionDetail();
    expect(new Set(move(motion, 0, 20, () => 12).drawn)).toEqual(new Set([1]));
    // also when a frame now and then is late
    let late = 0;
    move(motion, 21_000, 20, () => (late++ % 6 ? 12 : 60));
    expect(motion.isReduced).toBe(false);
  });

  it('makes a slow one faster within a second, and draws every pixel once the camera has stopped', () => {
    const motion = new MotionDetail();
    const { now, resolution } = move(motion, 0, 1, phone(1));
    expect(phone(1)(resolution)).toBeLessThan(34);
    expect(motion.isReduced).toBe(true);
    // A finger that rests for a moment changes nothing
    expect(motion.frame(now + 100, false)).toBe(resolution);
    expect(motion.frame(now + 300, false)).toBe(resolution);
    expect(motion.frame(now + 500, false)).toBe(1);
    expect(motion.frame(now + 5000, false)).toBe(1);
    // and the next move is as fast from its first frame
    expect(motion.frame(now + 5016, true)).toBe(resolution);
  });

  it('gives the pixels back when the browser saves the battery', () => {
    const motion = new MotionDetail();
    // The browser draws 30 frames a second, to save the battery
    expect(move(motion, 0, 10, () => 33).resolution).toBe(1);
  });

  it('keeps to fewer pixels on a slow device whose frames vary a lot', () => {
    // (a phone that is hot, whose chip changes its pace all the time)
    const paces = [1.3, 1.9, 1.5, 2.4, 1.2, 2.1, 1.7];
    let frame = 0;
    const { drawn } = move(new MotionDetail(), 0, 20, resolution => phone(paces[frame++ % 7])(resolution));
    expect(new Set(drawn.slice(20))).toEqual(new Set([0.6]));
  });

  it('goes down further when the device gets hot, and up again once it has cooled, over several short moves', () => {
    const motion = new MotionDetail();
    let { now, resolution } = move(motion, 0, 5, phone(0.6));
    const cool = resolution;
    ({ now, resolution } = move(motion, now, 5, phone(1.4)));
    expect(resolution).toBeLessThan(cool);
    for (let drag = 0; drag < 60; drag++) {
      ({ now, resolution } = move(motion, now, 0.8, phone(0.35)));
      motion.frame(now += 1000, false);
    }
    expect(resolution).toBe(1);
  });

  it('settles: it does not keep trying what was too much', () => {
    const motion = new MotionDetail();
    // Fast at the step it goes to, too slow at the one above
    const drawn: number[] = [];
    for (let drag = 0, now = 0; drag < 60; drag++, now += 1000) {
      const moved = move(motion, now, 2, resolution => (resolution > 0.75 ? 40 : 14));
      drawn.push(...moved.drawn);
      motion.frame(now = moved.now + 1000, false);
    }
    let changes = 0;
    for (let i = 1; i < drawn.length; i++) if (drawn[i] !== drawn[i - 1]) changes++;
    expect(changes).toBeLessThan(13);
    expect(drawn.filter(resolution => resolution > 0.75).length).toBeLessThan(drawn.length * 0.03);
  });

  it('tries more pixels between two moves, not in one', () => {
    const motion = new MotionDetail(4);
    const { now, drawn } = move(motion, 0, 3, () => 12);
    expect(new Set(drawn)).toEqual(new Set([0.6]));
    motion.frame(now + 1000, false);
    expect(motion.frame(now + 2000, true)).toBe(0.7);
    expect(new Set(move(motion, now + 2016, 20, () => 12).drawn)).toEqual(new Set([0.7]));
  });

  it('begins with what a still picture says it can do', () => {
    const begin = (took: number) => {
      const motion = new MotionDetail();
      motion.expect(took);
      return motion.frame(0, true);
    };
    expect([12, 35, 45, 90].map(begin)).toEqual([1, 1, 0.6, 0.6]);
    // (and what it knows from the last scene counts for more)
    const known = new MotionDetail(1);
    known.expect(90);
    expect(known.level).toBe(1);
  });

  it('goes on from an earlier level, if there is such a one', () => {
    expect(new MotionDetail(2).frame(0, true)).toBeLessThan(1);
    // (the first step down hurries, and keeps every pixel)
    const first = new MotionDetail(1);
    expect([first.frame(0, true), first.isHurried]).toEqual([1, true]);
    expect([first.frame(5000, false), first.isHurried]).toEqual([1, false]);
    expect([99, -1, NaN, 1.5].map(level => new MotionDetail(level).level)).toEqual([4, 0, 0, 1]);
  });
});

/**
 * How to draw a scene while the camera moves. A device that can't draw it smoothly as it should be hurries until the
 * camera has stopped: first by painting the splats another way (frontToBack.ts), then with somewhat fewer pixels too.
 * What it can do is measured as it goes, not guessed from what it is: the same phone draws half as fast once it is warm.
 *
 * Only the pixels are fewer, never the splats: with a scene's splats merged to half as many, a phone's picture keeps 74 %
 * of its sharpness and changes to the eye, against 92 % with 0.7 of the pixels across (Ña María, 2026-12-26).
 */

// The share of the screen's pixels across (and down), from all to fewest. `cost`: how long a frame takes with each,
// against the others, to know how many steps to go down at once. All but the first are painted in a hurry
const STEPS = [{ resolution: 1, cost: 1 }, ...[1, 0.85, 0.7, 0.6].map(resolution => ({ resolution, cost: 0.25 + 0.45 * resolution ** 2 }))];

// Milliseconds a frame: more than SLOW is too slow, and it goes for AIM, 60 frames a second. After moving as fast as FAST
// for a while in all, it tries more, from the next move on: to change takes a phone 150 milliseconds, a jolt in a move
const SLOW = 21;
const AIM = 16;
const FAST = 18;
const TRY_MORE_AFTER = 1200;
// A browser that saves the battery draws 30 frames a second, whatever they take. So when fewer pixels leave a frame no
// shorter than this share of what it was, and both were about that long, they are given back. (Not when frames take
// longer: how long varies too much then to tell, and a slow phone was left with all its pixels)
const WORTH_IT = 0.88;
const BATTERY_SAVER = 37;
// After a step that proved too much, that one isn't tried again for this long, and twice as long each time
const TRY_AGAIN_AFTER = 20_000;
// The first frames after a change say nothing yet, for this long; then this many are measured. Fewer will do when they
// are very slow
const SETTLING = 200;
const MEASURED = 8;
const MEASURED_WHEN_SLOW = 4;
const VERY_SLOW = 60;
// A still picture that takes longer than this, before anything has moved, won't do for a moving one. (It says less than
// frames that follow one another: a chip at rest is slow to start)
const SLOW_WHEN_STILL = 40;
// A pause this long, in milliseconds, is no frame
const NOT_A_FRAME = 1000;
// The camera has stopped when it hasn't moved for this long: not at each halt of the finger
const STOPPED_AFTER = 400;

export class MotionDetail {
  private step: number;
  private lastFrame = -Infinity;
  private lastMove = -Infinity;
  private changedAt = -Infinity;
  private fastFor = 0;
  private gaps: number[] = [];
  // More than 1 while the browser is found to save the battery: what is slow, then
  private pace = 1;
  // The step it came down from last, and what a frame took there
  private before: { step: number; typical: number } | null = null;
  // It has come up to this step, from the next, which was fast enough
  private hasClimbed = false;
  private readonly retryAt = STEPS.map(() => 0);
  private readonly failures = STEPS.map(() => 0);
  /** Whether the next picture is to be painted in a hurry */
  isHurried = false;

  /** `level`: that of an earlier one, to go on from */
  constructor(level = 0) {
    this.step = Math.min(STEPS.length - 1, Math.max(0, Math.floor(level) || 0));
  }

  /** 0 to draw a moving scene like a still one, more to hurry more */
  get level(): number {
    return this.step;
  }

  /** The share of the screen's pixels across that a moving scene is drawn with */
  get resolution(): number {
    return STEPS[this.step].resolution;
  }

  /** Whether this device has had to hurry */
  get isReduced(): boolean {
    return this.step > 0;
  }

  /** Before the first move: how many milliseconds a whole picture took, for that move to begin with what the device can do */
  expect(took: number) {
    if (this.step === 0 && took > SLOW_WHEN_STILL) this.step = this.stepFor(took);
  }

  /** Call it for each frame, with the time in milliseconds and whether the camera has moved: the share of the pixels across */
  frame(now: number, hasMoved: boolean): number {
    const gap = now - this.lastFrame;
    const wasMoving = this.lastFrame - this.lastMove < STOPPED_AFTER;
    this.lastFrame = now;
    if (hasMoved) this.lastMove = now;
    if (now - this.lastMove >= Math.max(STOPPED_AFTER, Math.min(gap, NOT_A_FRAME))) {
      this.gaps = [];
      this.isHurried = false;
      if (this.step && this.fastFor > TRY_MORE_AFTER && now > this.retryAt[this.step - 1]) this.change(this.step - 1, now);
      return 1;
    }
    if (!wasMoving) this.changedAt = this.step ? now : -Infinity;
    // (while the finger rests, frames may be left out, and say nothing)
    else if (hasMoved && gap < NOT_A_FRAME && now - this.changedAt > SETTLING) this.measure(gap, now);
    this.isHurried = this.step > 0;
    return STEPS[this.step].resolution;
  }

  private measure(gap: number, now: number) {
    this.gaps.push(gap);
    if (this.gaps.length > MEASURED) this.gaps.shift();
    const sorted = [...this.gaps].sort((a, b) => a - b);
    const typical = sorted[sorted.length >> 1];
    if (this.gaps.length < (typical > VERY_SLOW ? MEASURED_WHEN_SLOW : MEASURED)) return;
    const { before } = this;
    this.before = null;
    if (typical < SLOW) this.pace = 1;
    else if (before && before.typical < BATTERY_SAVER && typical < BATTERY_SAVER && typical > before.typical * WORTH_IT) {
      this.pace = Math.max(1, typical / SLOW);
      this.failures[before.step]--;
      this.retryAt[before.step] = 0;
      this.change(before.step, now);
      return;
    }
    if (typical > SLOW * this.pace * 1.1) {
      this.failures[this.step]++;
      this.retryAt[this.step] = now + TRY_AGAIN_AFTER * 2 ** (this.failures[this.step] - 1);
      if (this.step === STEPS.length - 1) return;
      this.before = { step: this.step, typical };
      this.change(this.hasClimbed ? this.step + 1 : this.stepFor(typical / this.pace), now);
    } else if (typical > FAST * this.pace) this.fastFor = 0;
    else this.fastFor += gap;
  }

  /** The next step with which a frame would be fast enough, when it now takes so long */
  private stepFor(typical: number): number {
    const affordable = (STEPS[this.step].cost * AIM) / typical;
    const next = STEPS.findIndex(({ cost }, step) => step > this.step && cost <= affordable);
    return next < 0 ? STEPS.length - 1 : next;
  }

  private change(step: number, now: number) {
    this.hasClimbed = step < this.step;
    this.step = step;
    this.gaps = [];
    this.changedAt = now;
    this.fastFor = 0;
  }
}

// The level is kept while the tab is open, so that the next scene starts with it
const STORED_AS = 'splatacama-motion-level';
export function loadMotionLevel(): number {
  try {
    return Number(sessionStorage.getItem(STORED_AS)) || 0;
  } catch {
    return 0;
  }
}
export function saveMotionLevel(level: number) {
  try {
    sessionStorage.setItem(STORED_AS, String(level));
  } catch {
    // (a browser that keeps nothing: each scene finds out for itself)
  }
}

import { describe, expect, it } from 'vitest';
import { groupOverlapping, labelsThatFit } from './pins';

describe('groupOverlapping', () => {
  it('leaves points that are apart alone', () => {
    expect(groupOverlapping([{ id: 'a', x: 0, y: 0 }, { id: 'b', x: 100, y: 0 }], 44)).toEqual([['a'], ['b']]);
  });

  it('groups points closer than the distance, not those exactly at it', () => {
    expect(groupOverlapping([
      { id: 'a', x: 0, y: 0 },
      { id: 'b', x: 44, y: 0 },
      { id: 'c', x: 10, y: 10 },
    ], 44)).toEqual([['a', 'c'], ['b']]);
  });

  it('puts each point in one group only', () => {
    // b is within reach of both a and c, but a groups first and takes it
    expect(groupOverlapping([
      { id: 'a', x: 0, y: 0 },
      { id: 'b', x: 30, y: 0 },
      { id: 'c', x: 60, y: 0 },
    ], 44)).toEqual([['a', 'b'], ['c']]);
  });
});

describe('labelsThatFit', () => {
  const box = (id: string, left: number, top = 0) => ({ id, left, top, width: 50, height: 10 });

  it('keeps labels that touch nothing', () => {
    expect([...labelsThatFit([box('a', 0), box('b', 60), box('c', 0, 20)])]).toEqual(['a', 'b', 'c']);
  });

  it('drops the later of two that overlap, and what it would have hidden stays', () => {
    expect([...labelsThatFit([box('a', 0), box('b', 40), box('c', 80)])]).toEqual(['a', 'c']);
  });

  it('keeps labels off the places already taken', () => {
    expect([...labelsThatFit([box('a', 0), box('b', 100)], [{ left: 10, top: 5, width: 5, height: 20 }])]).toEqual(['b']);
  });
});

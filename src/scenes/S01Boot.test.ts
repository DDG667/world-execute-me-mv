import { describe, expect, it } from 'vitest';
import { mulberry32 } from '../core/math';
import { PCB_TRACE_ROUTES, route45, routeInsideBoard } from './S01Boot';

type Pair = [[number, number], [number, number]];

// Exact production order: the 22 BGA spines and inner fans, then the
// four-sided peripheral buses and mid-board interconnects.
const expectedRoutes: Pair[] = [
  [[0, 3.86], [0, 0.98]],
  [[0, -3.86], [0, -0.98]],
  [[-3.28, 3.86], [-0.4, 0.98]],
  [[3.28, 3.86], [0.4, 0.98]],
  [[-3.28, -3.86], [-0.4, -0.98]],
  [[3.28, -3.86], [0.4, -0.98]],
  [[-3.68, 3.86], [-0.8, 0.98]],
  [[3.68, 3.86], [0.8, 0.98]],
  [[-3.68, -3.86], [-0.8, -0.98]],
  [[3.68, -3.86], [0.8, -0.98]],
  [[-4.31, 3.86], [-0.99, 0.54]],
  [[4.31, 3.86], [0.99, 0.54]],
  [[-4.67, 3.86], [-0.99, 0.18]],
  [[4.67, 3.86], [0.99, 0.18]],
  [[-4.67, -3.86], [-0.99, -0.18]],
  [[4.67, -3.86], [0.99, -0.18]],
  [[-4.31, -3.86], [-0.99, -0.54]],
  [[4.31, -3.86], [0.99, -0.54]],
  [[-4, 3.86], [-1.45, 1.43]],
  [[4, 3.86], [1.45, 1.43]],
  [[-4, -3.86], [-1.45, -1.43]],
  [[4, -3.86], [1.45, -1.43]],
  [[-6.3, 3.86], [-5, 2.56]],
  [[6.3, 3.86], [5, 2.56]],
  [[-6.3, -3.86], [-5, -2.56]],
  [[6.3, -3.86], [5, -2.56]],
  [[-5.4, 3.86], [-4.1, 2.56]],
  [[5.4, 3.86], [4.1, 2.56]],
  [[-5.4, -3.86], [-4.1, -2.56]],
  [[5.4, -3.86], [4.1, -2.56]],
  [[-6.85, 2.9], [-5.55, 1.6]],
  [[6.85, 2.9], [5.55, 1.6]],
  [[-6.85, -2.9], [-5.55, -1.6]],
  [[6.85, -2.9], [5.55, -1.6]],
  [[-6.85, 1.5], [-5.55, 0.2]],
  [[6.85, 1.5], [5.55, 0.2]],
  [[-6.85, -1.5], [-5.55, -0.2]],
  [[6.85, -1.5], [5.55, -0.2]],
  [[-4.9, 0.55], [-3.6, 1.85]],
  [[4.9, 0.55], [3.6, 1.85]],
  [[-4.9, -0.55], [-3.6, -1.85]],
  [[4.9, -0.55], [3.6, -1.85]],
  [[-5.9, -0.45], [-4.6, -1.75]],
  [[5.9, -0.45], [4.6, -1.75]],
  [[-5.9, 0.45], [-4.6, 1.75]],
  [[5.9, 0.45], [4.6, 1.75]],
];

const routeKey = (start: readonly number[], end: readonly number[]) => (
  `${start[0].toFixed(6)},${start[1].toFixed(6)},${end[0].toFixed(6)},${end[1].toFixed(6)}`
);

describe('S01 PCB routing', () => {
  it('publishes exactly the 46 production routes in order', () => {
    expect(PCB_TRACE_ROUTES).toHaveLength(46);
    expect(expectedRoutes).toHaveLength(46);
    expect(PCB_TRACE_ROUTES).toEqual(expectedRoutes);
  });

  it('keeps all 46 production routes inside the rounded board', () => {
    const rng = mulberry32(0xb007c0de);
    for (const [start, end] of PCB_TRACE_ROUTES) {
      const points = route45(start, end, rng);
      expect(points.length).toBeGreaterThan(1);
      expect(points[0]).toEqual(start);
      expect(points[points.length - 1]).toEqual(end);
      expect(routeInsideBoard(points)).toBe(true);
    }
  });

  it('uses only ±45° segments, including safe-waypoint fallbacks', () => {
    const rng = mulberry32(0xb007c0de);
    for (const [start, end] of PCB_TRACE_ROUTES) {
      const points = route45(start, end, rng);
      for (let j = 1; j < points.length; j++) {
        const dx = Math.abs(points[j][0] - points[j - 1][0]);
        const dy = Math.abs(points[j][1] - points[j - 1][1]);
        expect(dx).toBeGreaterThan(0);
        expect(Math.abs(dx - dy)).toBeLessThan(1e-8);
      }
    }
  });

  it('mirrors every route across both board axes', () => {
    const routeKeys = new Set(PCB_TRACE_ROUTES.map(([start, end]) => routeKey(start, end)));
    expect(routeKeys.size).toBe(PCB_TRACE_ROUTES.length);
    for (const [start, end] of PCB_TRACE_ROUTES) {
      const [sx, sy] = start;
      const [ex, ey] = end;
      expect(routeKeys.has(routeKey([-sx, sy], [-ex, ey]))).toBe(true);
      expect(routeKeys.has(routeKey([sx, -sy], [ex, -ey]))).toBe(true);
    }
  });

  it('spreads copper across the left, right and outer board thirds', () => {
    const starts = PCB_TRACE_ROUTES.map(([start]) => start);
    const endpoints = PCB_TRACE_ROUTES.flatMap(([start, end]) => [start, end]);
    expect(Math.min(...endpoints.map(([x]) => x))).toBeLessThanOrEqual(-6.85);
    expect(Math.max(...endpoints.map(([x]) => x))).toBeGreaterThanOrEqual(6.85);
    expect(Math.min(...endpoints.map(([, y]) => y))).toBeLessThanOrEqual(-3.86);
    expect(Math.max(...endpoints.map(([, y]) => y))).toBeGreaterThanOrEqual(3.86);

    const leftOuter = PCB_TRACE_ROUTES.filter(([start, end]) => (
      start[0] < 0 && end[0] < 0 && Math.min(start[0], end[0]) <= -5.4
    ));
    const rightOuter = PCB_TRACE_ROUTES.filter(([start, end]) => (
      start[0] > 0 && end[0] > 0 && Math.max(start[0], end[0]) >= 5.4
    ));
    const topBottom = starts.filter(([, y]) => Math.abs(y) >= 3.86);
    expect(leftOuter.length).toBeGreaterThanOrEqual(8);
    expect(rightOuter.length).toBe(leftOuter.length);
    expect(topBottom.length).toBeGreaterThanOrEqual(24);
  });

  it('replays every route identically from the same seed', () => {
    for (const [start, end] of PCB_TRACE_ROUTES) {
      const a = route45(start, end, mulberry32(123));
      const b = route45(start, end, mulberry32(123));
      expect(a).toEqual(b);
    }
  });
});

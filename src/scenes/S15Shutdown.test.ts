import { describe, expect, it } from 'vitest';
import { mulberry32 } from '../core/math';
import { assignRouteLayers, productionRouteEndpoints, route45, routeIsValid, routesIntersect } from './S15Shutdown';

const endpoints = productionRouteEndpoints();

describe('S15 PCB routing', () => {
  it('keeps all 46 production routes connected, diagonal, in bounds and clear of the core', () => {
    expect(endpoints).toHaveLength(46);
    const rng = mulberry32(0xb007c0de);
    endpoints.forEach(({ start, end }) => {
      const points = route45(start, end, rng);
      expect(routeIsValid(points, start, end)).toBe(true);
      expect(points.length).toBeGreaterThan(1);
      expect(points.length).toBeLessThan(600);
      expect(points[0]).toEqual(start);
      expect(points.at(-1)).toEqual(end);
    });
  });

  it('replays the complete production routing deterministically', () => {
    const run = () => {
      const rng = mulberry32(0xb007c0de);
      return endpoints.map(({ start, end }) => route45(start, end, rng));
    };
    expect(run()).toEqual(run());
  });

  it('keeps S01-level copper density on the visible top routing plane', () => {
    const rng = mulberry32(0xb007c0de);
    const routes = endpoints.map(({ start, end }) => route45(start, end, rng));
    const segments = routes.reduce((total, route) => total + route.length - 1, 0);
    // 18 four-segment BGA fans + 4 five-segment straight fans + 8 outer top/bottom
    // buses + 8 edge buses + 8 mid-board interconnects (2 segments each).
    expect(segments).toBe(140);
    expect(routes.every(route => route.length - 1 >= 2 && route.length - 1 <= 5)).toBe(true);
  });

  it('spreads copper across all four edges, the outer thirds and internal fanout', () => {
    const all = endpoints.flatMap(({ start, end }) => [start, end]);
    expect(Math.min(...all.map(([x]) => x))).toBeLessThanOrEqual(-6.85);
    expect(Math.max(...all.map(([x]) => x))).toBeGreaterThanOrEqual(6.85);
    expect(Math.min(...all.map(([, y]) => y))).toBeLessThanOrEqual(-3.86);
    expect(Math.max(...all.map(([, y]) => y))).toBeGreaterThanOrEqual(3.86);

    const leftOuter = endpoints.filter(({ start, end }) => (
      start[0] < 0 && end[0] < 0 && Math.min(start[0], end[0]) <= -5.4
    ));
    const rightOuter = endpoints.filter(({ start, end }) => (
      start[0] > 0 && end[0] > 0 && Math.max(start[0], end[0]) >= 5.4
    ));
    expect(leftOuter.length).toBeGreaterThanOrEqual(8);
    expect(rightOuter.length).toBe(leftOuter.length);

    const topBottom = endpoints.filter(({ start }) => Math.abs(start[1]) >= 3.86);
    expect(topBottom.length).toBeGreaterThanOrEqual(24);

    const internal = endpoints.filter(({ start, end }) => (
      Math.max(Math.abs(start[0]), Math.abs(end[0])) < 6
      && Math.max(Math.abs(start[1]), Math.abs(end[1])) < 2
    ));
    expect(internal.length).toBeGreaterThanOrEqual(8);

    // 6 x 5 coverage cells over the 15 x 8.6 board: dense routing must reach most
    // of them instead of clustering in the central X.
    const rng = mulberry32(0xb007c0de);
    const cells = new Set<string>();
    endpoints.forEach(({ start, end }) => {
      route45(start, end, rng).forEach(([x, y]) => {
        cells.add(`${Math.floor((x + 7.5) / 2.5)},${Math.floor((y + 4.3) / 1.72)}`);
      });
    });
    expect(cells.size).toBeGreaterThanOrEqual(24);
  });

  it('mirrors every production endpoint across both board axes', () => {
    const key = ([x, y]: readonly [number, number]) => `${x.toFixed(6)},${y.toFixed(6)}`;
    const points = new Set(endpoints.flatMap(({ start, end }) => [start, end]).map(key));
    for (const { start, end } of endpoints) {
      for (const point of [start, end]) {
        expect(points.has(key([-point[0], point[1]]))).toBe(true);
        expect(points.has(key([point[0], -point[1]]))).toBe(true);
      }
    }
  });

  it('colors intersecting routes into deterministic PCB conflict layers', () => {
    const rng = mulberry32(0xb007c0de);
    const routes = endpoints.map(({ start, end }) => route45(start, end, rng));
    const layers = assignRouteLayers(routes);
    expect(layers).toHaveLength(routes.length);
    expect(layers.every(layer => layer >= 0 && layer < 4)).toBe(true);
    for (let i = 0; i < routes.length; i++) {
      for (let j = i + 1; j < routes.length; j++) {
        if (routesIntersect(routes[i], routes[j])) expect(layers[i]).not.toBe(layers[j]);
      }
    }
  });
});

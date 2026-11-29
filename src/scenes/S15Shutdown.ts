import * as THREE from 'three';
import type { SceneContext, SceneModule } from '../core/types';
import type { Cues } from '../timeline/types';
import { clamp, easeOut, gaussian, lerp, mulberry32, smooth, TAU } from '../core/math';
import { BaseScene } from './BaseScene';
import { HoloFrame } from './DepthKit';

const LAST_SAMPLE = 211.94449;
const HALVINGS = 18;
const SAMPLE_SIDE = 512;
const SAMPLE_COUNT = 2 ** HALVINGS;
const N_IN = SAMPLE_SIDE;
const HE_VARIANCE = 2 / N_IN;
const HE_SIGMA = Math.sqrt(HE_VARIANCE);
const HISTOGRAM_BINS = 65;
const POWER_CUTOFFS = [1, 0.87, 0.66, 0.76] as const;
const AFTERIMAGE_LAYERS = 4;
const BOARD_LAYERS = 4;
const BOARD_HALF_WIDTH = 7.5;
const BOARD_HALF_HEIGHT = 4.3;
const BOARD_CORNER_RADIUS = .28;
const ROUTE_SAFE_MARGIN = .18;
const ROUTE_GRID_STEP = .5;
const ROUTE_SEGMENT_LENGTH = .9;
const PAD_RADIUS = .125;
const ROUTE_CLEARANCE = PAD_RADIUS + ROUTE_SAFE_MARGIN;
// The board's quadratic corners bow inward; use a conservatively smaller radius.
const ROUTE_CORNER_RADIUS = BOARD_CORNER_RADIUS - .06;
const CORE_ROUTE_HALF = .88;
const TRACE_RADIUS = .009;
const TRACE_GLOW_RADIUS = .02;
const SOLID_PARTICLE_COUNT = 168;
const COPPER_ROUTE_Z = .025;
const ROUTE_LAYER_STAGGER = .0009;
const Y_AXIS = new THREE.Vector3(0, 1, 0);
const SILENT_AUDIO: SceneContext['audio'] = {
  rms: 0, bass: 0, mid: 0, treble: 0, onset: 0, beatPhase: 0, bands: [],
};

type Point2 = [number, number];

interface Timing {
  start: number;
  completion: number;
  end: number;
  lyricEnd: number;
  span: number;
  histogramEnd: number;
  solidsEnd: number;
  boardCollapseEnd: number;
}

interface TraceRoute {
  points: THREE.Vector3[];
  cumulative: number[];
  total: number;
  layer: number;
}

interface TraceSegment {
  route: number;
  layer: number;
  a: THREE.Vector3;
  b: THREE.Vector3;
  direction: THREE.Vector3;
  length: number;
  start: number;
}

interface MarkerSite {
  route: number;
  layer: number;
  distance: number;
  position: THREE.Vector3;
  pad: boolean;
}

interface SolidVisual {
  group: THREE.Group;
  faceMaterial: THREE.MeshStandardMaterial;
  edgeMaterial: THREE.LineBasicMaterial;
  vertexMaterial: THREE.PointsMaterial;
  core: THREE.Mesh;
  coreMaterial: THREE.MeshBasicMaterial;
  ringMeshes: THREE.Mesh[];
  ringMaterials: THREE.MeshBasicMaterial[];
  ringRotations: THREE.Euler[];
  particles: THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial>;
  particleBase: Float32Array;
  particleDrift: Float32Array;
  particleSeeds: Float32Array;
  particleCount: number;
  haloOuter: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
  haloInner: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
  card: HTMLDivElement;
  anchor: THREE.Vector3;
  origin: THREE.Vector3;
  rotation: THREE.Euler;
}

interface SolidParticles {
  base: Float32Array;
  drift: Float32Array;
  seeds: Float32Array;
  colors: Float32Array;
}

interface BoardLayer {
  group: THREE.Group;
  depth: number;
  delay: number;
}

interface PowerRail {
  group: THREE.Group;
  curve: THREE.CurvePath<THREE.Vector3>;
  material: THREE.MeshBasicMaterial;
  glowMaterial: THREE.MeshBasicMaterial;
  packets: THREE.InstancedMesh;
  packetMaterial: THREE.MeshBasicMaterial;
  cutoff: number;
  speed: number;
}

interface PowerLevels {
  vcc: number;
  clk: number;
  bus: number;
  draw: number;
}

interface AfterimageLayer {
  points: THREE.Points;
  material: THREE.PointsMaterial;
  positions: Float32Array;
  opacity: number;
}

interface DigitReel {
  window: HTMLSpanElement;
  reel: HTMLSpanElement;
}

interface SharedHudSnapshot {
  element: HTMLElement;
  opacity: string;
  visibility: string;
}

function readTiming(cues: Cues): Timing {
  const section = cues.sections.find(s => s.id.toUpperCase() === 'S15') ?? cues.sections.at(-1)!;
  const line = cues.lyrics.find(c => c.line === 86);
  const hit = line?.keywords.find(k => k.text.toUpperCase() === 'EXECUTION');
  const start = section.start;
  const end = Math.min(section.end, cues.duration || LAST_SAMPLE, LAST_SAMPLE);
  // Complete the reverse pass on L86's EXECUTION onset; release starts blackout.
  const completion = clamp(hit?.start ?? line?.start ?? end, start, end);
  const span = Math.max(0.001, completion - start);
  return {
    start,
    completion,
    end,
    lyricEnd: Math.min(end, Math.max(completion, hit?.end ?? line?.end ?? completion)),
    span,
    histogramEnd: start + span * 0.15,
    solidsEnd: start + span * 0.52,
    boardCollapseEnd: start + span * 0.94,
  };
}

function reverseBits(value: number, bits: number) {
  let reversed = 0;
  for (let i = 0; i < bits; i++) {
    reversed = (reversed << 1) | (value & 1);
    value >>>= 1;
  }
  return reversed >>> 0;
}

type DiagonalLeg = { dir: Point2; distance: number };

function roundedBoardClearance([x, y]: Point2): number {
  const qx = Math.abs(x) - BOARD_HALF_WIDTH + BOARD_CORNER_RADIUS;
  const qy = Math.abs(y) - BOARD_HALF_HEIGHT + BOARD_CORNER_RADIUS;
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0))
    + Math.min(Math.max(qx, qy), 0) - BOARD_CORNER_RADIUS;
}

function pointInsideBoard(point: Point2): boolean {
  return Number.isFinite(point[0]) && Number.isFinite(point[1])
    && roundedBoardClearance(point) <= -ROUTE_CLEARANCE + 1e-9;
}

function segmentInsideBoard(a: Point2, b: Point2): boolean {
  // The inset rounded rectangle is convex, so valid endpoints contain the whole segment.
  return pointInsideBoard(a) && pointInsideBoard(b);
}

function segmentAvoidsCore(a: Point2, b: Point2): boolean {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  let near = 0, far = 1;
  for (const [origin, delta] of [[a[0], dx], [a[1], dy]] as const) {
    if (Math.abs(delta) < 1e-12) {
      if (Math.abs(origin) < CORE_ROUTE_HALF - 1e-9) return false;
      continue;
    }
    const t0 = (-CORE_ROUTE_HALF - origin) / delta;
    const t1 = (CORE_ROUTE_HALF - origin) / delta;
    near = Math.max(near, Math.min(t0, t1));
    far = Math.min(far, Math.max(t0, t1));
    if (near > far) return true;
  }
  return far < 0 || near > 1;
}

function diagonalLegs(start: Point2, end: Point2): DiagonalLeg[] {
  const dx = end[0] - start[0];
  const dy = end[1] - start[1];
  const diagonal = (dx + dy) * 0.5;
  const antidiagonal = (dx - dy) * 0.5;
  const legs: DiagonalLeg[] = [];
  if (Math.abs(diagonal) > 1e-9) legs.push({ dir: diagonal >= 0 ? [1, 1] : [-1, -1], distance: Math.abs(diagonal) });
  if (Math.abs(antidiagonal) > 1e-9) legs.push({ dir: antidiagonal >= 0 ? [1, -1] : [-1, 1], distance: Math.abs(antidiagonal) });
  return legs;
}

function build45Points(start: Point2, end: Point2, legs: DiagonalLeg[]): Point2[] {
  const points: Point2[] = [[...start]];
  let x = start[0];
  let y = start[1];
  for (const leg of legs) {
    // Equal-length collinear steps keep mirror-related routes exactly mirrored and
    // put the via sites on an even pitch instead of a noisy random cadence.
    const steps = Math.max(1, Math.ceil(leg.distance / ROUTE_SEGMENT_LENGTH - 1e-9));
    const step = leg.distance / steps;
    for (let i = 0; i < steps; i++) {
      x += leg.dir[0] * step;
      y += leg.dir[1] * step;
      points.push([x, y]);
    }
  }
  points[points.length - 1] = [...end];
  return points;
}

function compactRoute(points: Point2[]): Point2[] {
  return points.filter((point, index) => index === 0 || Math.hypot(
    point[0] - points[index - 1][0], point[1] - points[index - 1][1],
  ) > 1e-9);
}

function routeLength(points: Point2[]): number {
  let total = 0;
  for (let i = 1; i < points.length; i++) total += Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]);
  return total;
}

export function routeIsValid(points: Point2[], start: Point2, end: Point2): boolean {
  if (points.length < 2) return false;
  if (Math.hypot(points[0][0] - start[0], points[0][1] - start[1]) > 1e-7
    || Math.hypot(points[points.length - 1][0] - end[0], points[points.length - 1][1] - end[1]) > 1e-7) return false;
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1], b = points[i];
    const dx = Math.abs(b[0] - a[0]), dy = Math.abs(b[1] - a[1]);
    if (dx + dy < 1e-9 || Math.abs(dx - dy) > 1e-7) return false;
    if (!segmentInsideBoard(a, b) || !segmentAvoidsCore(a, b)) return false;
  }
  return true;
}

function routeWaypoints(): Point2[] {
  const xExtent = BOARD_HALF_WIDTH - ROUTE_CLEARANCE;
  const yExtent = BOARD_HALF_HEIGHT - ROUTE_CLEARANCE;
  const xSteps = Math.floor(xExtent / ROUTE_GRID_STEP);
  const ySteps = Math.floor(yExtent / ROUTE_GRID_STEP);
  const points: Point2[] = [[0, 0]];
  for (let x = -xSteps; x <= xSteps; x++) {
    for (let y = -ySteps; y <= ySteps; y++) {
      if (x === 0 && y === 0) continue;
      const point: Point2 = [x * ROUTE_GRID_STEP, y * ROUTE_GRID_STEP];
      if (pointInsideBoard(point)) points.push(point);
    }
  }
  return points;
}

function safe45Fallback(start: Point2, end: Point2): Point2[] {
  const orders = (legs: DiagonalLeg[]) => legs.length === 2 ? [legs, [...legs].reverse()] : [legs];
  let best: Point2[] | undefined;
  let bestLength = Infinity;
  for (const waypoint of routeWaypoints()) {
    if (Math.hypot(waypoint[0] - start[0], waypoint[1] - start[1]) < 1e-9
      || Math.hypot(waypoint[0] - end[0], waypoint[1] - end[1]) < 1e-9) continue;
    const firstRoutes = orders(diagonalLegs(start, waypoint))
      .map(legs => build45Points(start, waypoint, legs))
      .filter(points => routeIsValid(points, start, waypoint));
    if (firstRoutes.length === 0) continue;
    const secondRoutes = orders(diagonalLegs(waypoint, end))
      .map(legs => build45Points(waypoint, end, legs))
      .filter(points => routeIsValid(points, waypoint, end));
    for (const first of firstRoutes) {
      for (const second of secondRoutes) {
        const combined = compactRoute([...first, ...second.slice(1)]);
        if (!routeIsValid(combined, start, end)) continue;
        const total = routeLength(combined);
        if (total < bestLength - 1e-9) {
          best = combined;
          bestLength = total;
        }
      }
    }
  }
  if (!best) throw new Error('S15 copper route cannot satisfy board, core-clearance and 45-degree constraints');
  return best;
}

export function route45(start: Point2, end: Point2, _rng: () => number): Point2[] {
  const legs = diagonalLegs(start, end);
  let best: Point2[] | undefined;
  let bestScore: number[] | undefined;
  const orders = legs.length === 2 ? [legs, [...legs].reverse()] : [legs];
  for (const order of orders) {
    const points = build45Points(start, end, order);
    if (!routeIsValid(points, start, end)) continue;
    const first = order[0];
    const bend: Point2 = first
      ? [start[0] + first.dir[0] * first.distance, start[1] + first.dir[1] * first.distance]
      : [...start];
    // Prefer the longest first leg (straight, unhurried entry), then the widest
    // vertical fan around the core. Mirror partners receive the mirrored score and
    // therefore mirror exactly; only symmetry-axis routes fall through to the x tie.
    const score = [first?.distance ?? 0, Math.abs(bend[1]), Math.abs(bend[0]), bend[0]];
    let better = bestScore === undefined;
    if (!better && bestScore) {
      for (let i = 0; i < score.length; i++) {
        if (Math.abs(score[i] - bestScore[i]) < 1e-9) continue;
        better = score[i] > bestScore[i];
        break;
      }
    }
    if (better) {
      best = points;
      bestScore = score;
    }
  }
  if (best) return best;
  return safe45Fallback(start, end);
}

function orientation(a: Point2, b: Point2, c: Point2): number {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

function pointOnSegment(a: Point2, b: Point2, p: Point2): boolean {
  return Math.abs(orientation(a, b, p)) < 1e-8
    && p[0] >= Math.min(a[0], b[0]) - 1e-8 && p[0] <= Math.max(a[0], b[0]) + 1e-8
    && p[1] >= Math.min(a[1], b[1]) - 1e-8 && p[1] <= Math.max(a[1], b[1]) + 1e-8;
}

function segmentsIntersect(a: Point2, b: Point2, c: Point2, d: Point2): boolean {
  const abC = orientation(a, b, c), abD = orientation(a, b, d);
  const cdA = orientation(c, d, a), cdB = orientation(c, d, b);
  const proper = ((abC > 1e-8 && abD < -1e-8) || (abC < -1e-8 && abD > 1e-8))
    && ((cdA > 1e-8 && cdB < -1e-8) || (cdA < -1e-8 && cdB > 1e-8));
  return proper || pointOnSegment(a, b, c) || pointOnSegment(a, b, d)
    || pointOnSegment(c, d, a) || pointOnSegment(c, d, b);
}

export function routesIntersect(a: Point2[], b: Point2[]): boolean {
  for (let i = 1; i < a.length; i++) {
    for (let j = 1; j < b.length; j++) {
      if (segmentsIntersect(a[i - 1], a[i], b[j - 1], b[j])) return true;
    }
  }
  return false;
}

export function assignRouteLayers(routes: Point2[][]): number[] {
  const conflicts = routes.map(() => new Set<number>());
  for (let i = 0; i < routes.length; i++) {
    for (let j = i + 1; j < routes.length; j++) {
      if (!routesIntersect(routes[i], routes[j])) continue;
      conflicts[i].add(j); conflicts[j].add(i);
    }
  }
  const order = routes.map((_, index) => index).sort((a, b) => conflicts[b].size - conflicts[a].size || a - b);
  const layers = routes.map(() => -1);
  for (const index of order) {
    const used = new Set([...conflicts[index]].map(neighbor => layers[neighbor]).filter(layer => layer >= 0));
    let layer = 0;
    while (used.has(layer)) layer++;
    if (layer >= BOARD_LAYERS) throw new Error('S15 route conflict graph requires more than four PCB layers');
    layers[index] = layer;
  }
  return layers;
}

export function productionRouteEndpoints(): Array<{ start: Point2; end: Point2 }> {
  // 46 traces in four mirrored bundles: four-sided BGA fan-out around the core,
  // outer top/bottom component buses, left/right edge buses into the side thirds,
  // and mid-board interconnects. Every endpoint has an exact partner across both
  // board axes, so the copper reads as a symmetric 4-layer board instead of one
  // central fan.
  const edgeY = 3.86;
  const routes: Array<{ start: Point2; end: Point2 }> = [];
  const bgaFan: Array<[number, number, number]> = [
    [3.28, 0.4, 0.98],
    [3.68, 0.8, 0.98],
    [4.31, 0.99, 0.54],
    [4.67, 0.99, 0.18],
    [4.0, 1.45, 1.43],
  ];
  for (const side of [1, -1] as const) {
    routes.push({ start: [0, edgeY * side], end: [0, 0.98 * side] });
    for (const [startX, endX, endY] of bgaFan) {
      for (const sign of [1, -1] as const) {
        routes.push({ start: [startX * sign, edgeY * side], end: [endX * sign, endY * side] });
      }
    }
  }
  const topBuses: Array<[number, number, number]> = [
    [6.3, 5.0, 2.56],
    [5.4, 4.1, 2.56],
  ];
  for (const side of [1, -1] as const) {
    for (const [startX, endX, endY] of topBuses) {
      for (const sign of [1, -1] as const) {
        routes.push({ start: [startX * sign, edgeY * side], end: [endX * sign, endY * side] });
      }
    }
  }
  const sideBuses: Array<[number, number, number, number]> = [
    [6.85, 2.9, 5.55, 1.6],
    [6.85, 1.5, 5.55, 0.2],
  ];
  for (const sideX of [1, -1] as const) {
    for (const sideY of [1, -1] as const) {
      for (const [startX, startY, endX, endY] of sideBuses) {
        routes.push({ start: [startX * sideX, startY * sideY], end: [endX * sideX, endY * sideY] });
      }
    }
  }
  const interconnects: Array<[number, number, number, number]> = [
    [4.9, 0.55, 3.6, 1.85],
    [5.9, -0.45, 4.6, -1.75],
  ];
  for (const sideX of [1, -1] as const) {
    for (const sideY of [1, -1] as const) {
      for (const [startX, startY, endX, endY] of interconnects) {
        routes.push({ start: [startX * sideX, startY * sideY], end: [endX * sideX, endY * sideY] });
      }
    }
  }
  return routes;
}

function buildSolidParticles(
  geometry: THREE.BufferGeometry,
  color: THREE.Color,
  rotation: THREE.Euler,
  seed: number,
): SolidParticles {
  const source = geometry.getAttribute('position');
  const index = geometry.getIndex();
  const triangleCount = Math.floor((index ? index.count : source.count) / 3);
  const triangles: Array<[THREE.Vector3, THREE.Vector3, THREE.Vector3]> = [];
  const cumulative = new Float32Array(triangleCount);
  const corner = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  const edgeA = new THREE.Vector3();
  const edgeB = new THREE.Vector3();
  const normal = new THREE.Vector3();
  let totalArea = 0;
  for (let triangle = 0; triangle < triangleCount; triangle++) {
    for (let cornerIndex = 0; cornerIndex < 3; cornerIndex++) {
      const vertex = triangle * 3 + cornerIndex;
      corner[cornerIndex].fromBufferAttribute(source, index ? index.getX(vertex) : vertex);
    }
    edgeA.subVectors(corner[1], corner[0]);
    edgeB.subVectors(corner[2], corner[0]);
    totalArea += normal.crossVectors(edgeA, edgeB).length() * 0.5;
    cumulative[triangle] = totalArea;
    triangles.push([corner[0].clone(), corner[1].clone(), corner[2].clone()]);
  }

  const count = SOLID_PARTICLE_COUNT;
  const rng = mulberry32(seed);
  const orientation = new THREE.Quaternion().setFromEuler(rotation);
  const base = new Float32Array(count * 3);
  const drift = new Float32Array(count * 3);
  const seeds = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const point = new THREE.Vector3();
  const highlight = new THREE.Color(0xfff2d4);
  const tint = new THREE.Color();
  for (let particle = 0; particle < count; particle++) {
    const pick = rng() * totalArea;
    let low = 0;
    let high = triangleCount - 1;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (cumulative[middle] > pick) high = middle;
      else low = middle + 1;
    }
    const triangle = triangles[low];
    let u = rng();
    let v = rng();
    if (u + v > 1) {
      u = 1 - u;
      v = 1 - v;
    }
    const weight = 1 - u - v;
    point.set(
      triangle[0].x * weight + triangle[1].x * u + triangle[2].x * v,
      triangle[0].y * weight + triangle[1].y * u + triangle[2].y * v,
      triangle[0].z * weight + triangle[1].z * u + triangle[2].z * v,
    );
    point.multiplyScalar(1.02 + rng() * 0.17);
    point.applyQuaternion(orientation);
    point.x += (rng() - 0.5) * 0.035;
    point.y += (rng() - 0.5) * 0.035;
    point.z += (rng() - 0.5) * 0.035;
    const offset = particle * 3;
    base[offset] = point.x;
    base[offset + 1] = point.y;
    base[offset + 2] = point.z;
    const radius = Math.max(0.001, point.length());
    const nx = point.x / radius;
    const ny = point.y / radius;
    const nz = point.z / radius;
    const swirl = rng() * TAU;
    // Outward + upward + sideways, never a gravity well: the cloud keeps lifting
    // even for particles sampled on the underside of the solid.
    drift[offset] = nx * (0.66 + rng() * 1.05) + Math.cos(swirl) * 0.24;
    drift[offset + 1] = Math.max(0.22, ny * 0.9) + 0.3 + rng() * 0.52;
    drift[offset + 2] = nz * (0.66 + rng() * 0.95) + Math.sin(swirl) * 0.26;
    seeds[offset] = rng() * TAU;
    seeds[offset + 1] = 0.55 + rng() * 0.9;
    seeds[offset + 2] = rng();
    tint.copy(color).lerp(highlight, rng() * 0.62).multiplyScalar(0.76 + rng() * 0.56);
    colors[offset] = tint.r;
    colors[offset + 1] = tint.g;
    colors[offset + 2] = tint.b;
  }
  return { base, drift, seeds, colors };
}

function setText(el: HTMLElement, text: string) {
  if (el.textContent !== text) el.textContent = text;
}

function setOpacity(el: HTMLElement, opacity: number) {
  const value = clamp(opacity).toFixed(3);
  if (el.style.opacity !== value) el.style.opacity = value;
}

function makeDigitReel(parent: HTMLElement, values: number): DigitReel {
  const window = document.createElement('span');
  window.className = 's15-digit-window';
  window.setAttribute('aria-hidden', 'true');
  const reel = document.createElement('span');
  reel.className = 's15-digit-reel';
  for (let value = 0; value < values; value++) {
    const digit = document.createElement('span');
    digit.textContent = String(value);
    reel.append(digit);
  }
  window.append(reel);
  parent.append(window);
  return { window, reel };
}

function setDigitReel(reel: DigitReel, value: number, values: number) {
  reel.reel.style.transform = `translateY(-${(value / values * 100).toFixed(3)}%)`;
}

class ShutdownScene extends BaseScene {
  id = 'S15';
  title = 'SHUTDOWN';

  private timing!: Timing;
  private board = new THREE.Group();
  private boardLayers: BoardLayer[] = [];
  private routes: TraceRoute[] = [];
  private segments: TraceSegment[] = [];
  private markers: MarkerSite[] = [];
  private solids: SolidVisual[] = [];
  private boardMaterials: THREE.Material[] = [];
  private powerRails: PowerRail[] = [];
  private powerLevels: PowerLevels = { vcc: 1, clk: 1, bus: 1, draw: 1 };
  private core = new THREE.Group();
  private coreMaterial!: THREE.MeshStandardMaterial;
  private coreDieMaterial!: THREE.MeshBasicMaterial;
  private coreRing!: THREE.Mesh;
  private coreRingMaterial!: THREE.MeshBasicMaterial;
  private coreHaloMaterial!: THREE.MeshBasicMaterial;
  private coreCaption!: HTMLDivElement;
  private executionShock = new THREE.Group();
  private shockRings: Array<{
    mesh: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
    delay: number;
    duration: number;
    startScale: number;
    maxScale: number;
    peak: number;
  }> = [];
  private collapseShards!: THREE.InstancedMesh<THREE.TetrahedronGeometry, THREE.MeshBasicMaterial>;
  private collapseShardMaterial!: THREE.MeshBasicMaterial;
  private collapseShardCount = 56;
  private collapseAngles = new Float32Array(0);
  private collapseRadii = new Float32Array(0);
  private corePulse!: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  private corePulseMaterial!: THREE.ShaderMaterial;
  private executionLight!: THREE.PointLight;
  private powerReadout!: HTMLDivElement;
  private afterimages: AfterimageLayer[] = [];
  private sampleValues!: Float32Array;
  private histogramCounts!: Uint32Array;
  private sampleMin = 0;
  private sampleMax = 1;
  private histogramPeak = 1;
  private sampleCloud!: THREE.Points;
  private sampleMaterial!: THREE.PointsMaterial;
  private closeup = 0;
  private ghostGroup = new THREE.Group();
  private ghostTraceMaterial!: THREE.LineBasicMaterial;
  private ghostShards!: THREE.InstancedMesh<THREE.TetrahedronGeometry, THREE.MeshBasicMaterial>;
  private ghostShardMaterial!: THREE.MeshBasicMaterial;
  private ghostShardSeeds = new Float32Array(0);
  private ghostShardCount = 26;
  private dieRings: THREE.Mesh[] = [];
  private dieRingMaterials: THREE.MeshBasicMaterial[] = [];
  private dieScanlineMaterial!: THREE.MeshBasicMaterial;
  private dieScanline!: THREE.Mesh;
  private dieCircuitMaterial!: THREE.LineBasicMaterial;
  private dieCircuit!: THREE.LineSegments;
  private histogramContent!: THREE.Group;
  private histogramFrame!: HoloFrame;
  private histogramMaterial!: THREE.MeshStandardMaterial;
  private histogramAxisMaterial!: THREE.LineBasicMaterial;
  private histogramBackdropMaterial!: THREE.MeshBasicMaterial;
  private histogramCurveMaterial!: THREE.LineBasicMaterial;
  private histogramBars!: THREE.InstancedMesh;
  private histogramCurve!: THREE.Line;
  private histogramCurveHeights!: Float32Array;
  private histogramScan!: THREE.Group;
  private histogramScanMaterial!: THREE.MeshBasicMaterial;
  private histogramWidth = 4.15;
  private histogramHeight = 2.15;
  private traceMesh!: THREE.InstancedMesh;
  private traceGlowMesh!: THREE.InstancedMesh;
  private traceMaterial!: THREE.MeshStandardMaterial;
  private traceGlowMaterial!: THREE.MeshBasicMaterial;
  private copperMaterial!: THREE.MeshStandardMaterial;
  private darkCopperMaterial!: THREE.MeshBasicMaterial;
  private solderMaterial!: THREE.MeshStandardMaterial;
  private viaMesh!: THREE.InstancedMesh;
  private viaHoleMesh!: THREE.InstancedMesh;
  private viaBarrelMesh!: THREE.InstancedMesh;
  private padMesh!: THREE.InstancedMesh;
  private padFillMesh!: THREE.InstancedMesh;
  private solderMesh!: THREE.InstancedMesh;
  private headPoints!: THREE.Points;
  private headPositions = new Float32Array(0);
  private routeHeads = new Float32Array(0);
  private headMaterial!: THREE.PointsMaterial;
  private dummy = new THREE.Object3D();
  private hiddenMatrix = new THREE.Matrix4().makeScale(0, 0, 0);
  private projection = new THREE.Vector3();
  private routePoint = new THREE.Vector3();
  private railPoint = new THREE.Vector3();
  private railTangent = new THREE.Vector3();
  private cameraBaseZ = 12.6;
  private hudAnchor = new THREE.Vector3(-3.2, 3.0, 1.35);
  private stageAnchor = new THREE.Vector3(0, 3.62, 1.1);
  private counter!: HTMLDivElement;
  private hud!: HTMLDivElement;
  private hudFrame!: THREE.LineSegments;
  private hudFrameMaterial!: THREE.LineBasicMaterial;
  private countDigits: DigitReel[] = [];
  private exponentDigit!: DigitReel;
  private stepReadout!: HTMLDivElement;
  private stageWord!: HTMLDivElement;
  private railTicks: HTMLElement[] = [];
  private histogramTitle!: HTMLDivElement;
  private histogramFormula!: HTMLElement;
  private matrixCaption!: HTMLDivElement;
  private boardCaption!: HTMLDivElement;
  private blackout!: HTMLDivElement;
  private cursor!: HTMLElement;
  private telemetry!: HTMLDivElement;
  private telemetryValues: HTMLElement[] = [];
  private telemetryMeters: HTMLElement[] = [];
  private telemetryFields: HTMLElement[] = [];
  private hudElements: HTMLElement[] = [];
  private sharedHud: SharedHudSnapshot[] = [];
  private progressElement: HTMLElement | null = null;

  constructor() {
    super(true, 42);
    this.scene.background = new THREE.Color(0x000000);
    this.camera.position.set(0, 0, 12.6);
    this.camera.lookAt(0, 0, 0);
  }

  init(ctx: SceneContext): void {
    super.init(ctx);
    this.timing = readTiming(ctx.cues);
    for (const selector of ['.top-rule', '.section-index', '.lyric-slot']) {
      const element = this.overlay.querySelector<HTMLElement>(selector);
      if (element) this.rememberSharedHud(element);
    }
    const host = this.overlay.parentElement;
    for (const selector of ['.progress', '.lyric-layer', '.hud', '.chapter-card', '.controls', '.render-badge']) {
      const element = host?.querySelector<HTMLElement>(selector);
      if (element) this.rememberSharedHud(element);
    }
    this.progressElement = host?.querySelector<HTMLElement>('.progress') ?? null;
    this.installTypography();
    this.buildLights();
    this.buildSamples();
    this.buildBoard();
    this.buildCore();
    this.buildExecutionShock();
    this.buildPowerRails();
    this.buildSolids();
    this.buildHistogram();
    this.buildInterface();
  }

  enter(t: number): void {
    this.update(t, this.ctx);
  }

  update(t: number, ctx: SceneContext): void {
    this.ctx = ctx;
    const steps = t >= this.timing.completion
      ? HALVINGS
      : Math.min(HALVINGS - 1, Math.floor(clamp((t - this.timing.start) / this.timing.span) * HALVINGS + 1e-9));
    const blackout = smooth((t - this.timing.lyricEnd) / 0.12);
    const hudOpacity = 1 - blackout;
    // Let the execution flash blow the shared grade open instead of clipping it.
    const flashIn = smooth((t - (this.timing.completion - 0.08)) / 0.1);
    const flashOut = Math.exp(-Math.max(0, t - this.timing.completion) / 0.75);
    const flash = t < this.timing.completion - 0.08 ? 0 : flashIn * flashOut;
    this.postOverride = {
      exposure: 0.76 + 0.16 * flash,
      threshold: 0.85 - 0.11 * flash,
      streak: 0.18 * flash,
      bloom: 0.36 + 0.1 * flash,
      halation: 0.12 + 0.14 * flash,
    };
    this.updateCamera(t, ctx.reducedMotion);
    this.camera.updateMatrixWorld(true);
    this.updatePower(t, steps, ctx.reducedMotion);
    this.updateCounter(t, steps, hudOpacity, ctx.reducedMotion);
    this.updateSamples(t, steps, hudOpacity);
    this.updateHistogram(t, hudOpacity, ctx.reducedMotion);
    this.updateSolids(t, hudOpacity, ctx.reducedMotion);
    this.updateBoard(t, ctx.reducedMotion);
    this.updateCore(t, ctx.reducedMotion);
    this.updateExecutionShock(t, ctx.reducedMotion);
    this.updatePowerRails(t, ctx.reducedMotion);
    this.updateEnding(t, blackout, ctx.reducedMotion);
  }

  override resize(width: number, height: number): void {
    super.resize(width, height);
    const aspect = width / Math.max(1, height);
    this.cameraBaseZ = 12.6 * Math.max(1, 1.78 / aspect);
    this.camera.position.set(0, 0, this.cameraBaseZ);
    this.camera.lookAt(0, 0, 0);
    this.camera.updateProjectionMatrix();
  }

  private updateCamera(t: number, reducedMotion: boolean) {
    const start = this.timing.start;
    const completion = this.timing.completion;
    const baseZ = this.cameraBaseZ;
    const closeStart = completion - 0.54;
    const close = smooth((t - closeStart) / Math.max(0.001, completion - closeStart));
    this.closeup = close;

    // Flat, front-on PCB view: the board plane stays parallel to the screen.
    // No arc, no low angle, no roll, no shake and no FOV punch; only a slow,
    // small push that keeps every solid/histogram/trace inside the frame.
    const progress = clamp((t - start) / Math.max(0.001, this.timing.span));
    const push = reducedMotion ? 0 : smooth(progress) * 0.22 + close * 0.28;
    this.camera.position.set(0, 0, baseZ - push);
    this.camera.up.set(0, 1, 0);
    this.camera.lookAt(0, 0, 0);
    if (this.camera instanceof THREE.PerspectiveCamera && this.camera.fov !== 42) {
      this.camera.fov = 42;
      this.camera.updateProjectionMatrix();
    }
  }

  override dispose(): void {
    for (const snapshot of this.sharedHud) {
      snapshot.element.style.opacity = snapshot.opacity;
      snapshot.element.style.visibility = snapshot.visibility;
    }
    this.histogramFrame?.dispose();
    this.traceMesh?.dispose();
    this.traceGlowMesh?.dispose();
    for (const mesh of [this.viaMesh, this.viaHoleMesh, this.viaBarrelMesh, this.padMesh, this.padFillMesh, this.solderMesh]) {
      mesh?.dispose();
    }
    this.histogramBars?.dispose();
    super.dispose();
    this.shockRings.length = 0;
    this.collapseAngles = new Float32Array(0);
    this.collapseRadii = new Float32Array(0);
  }

  private rememberSharedHud(element: HTMLElement) {
    if (this.sharedHud.some(snapshot => snapshot.element === element)) return;
    this.sharedHud.push({
      element,
      opacity: element.style.opacity,
      visibility: element.style.visibility,
    });
    this.trackHud(element);
  }

  private trackHud(element: HTMLElement) {
    if (!this.hudElements.includes(element)) this.hudElements.push(element);
  }

  private installTypography() {
    const style = document.createElement('style');
    style.textContent = `
      .scene-S15 .top-rule,.scene-S15 .section-index{transition:none}
      .scene-S15 .s15-hud{position:absolute;left:0;top:0;font-family:'IBM Plex Mono',monospace;pointer-events:none;transform-origin:left top;will-change:left,top,transform}
      .scene-S15 .s15-kicker{font-size:clamp(9px,.66vw,13px);line-height:1.4;letter-spacing:.22em;color:#b6cbc3;text-shadow:0 1px 10px #000;text-transform:uppercase}
      .scene-S15 .s15-counter{display:flex;align-items:baseline;margin-top:.38em;font-size:clamp(18px,1.75vw,34px);line-height:1.15;letter-spacing:.025em;color:#f0eadc;text-shadow:0 1px 10px #000,0 0 24px #d7b27a33;white-space:nowrap;transform-origin:left center;font-variant-numeric:tabular-nums}
      .scene-S15 .s15-counter-number{display:inline-flex}
      .scene-S15 .s15-counter-exponent{align-self:flex-start;margin-top:.08em;font-size:.54em}
      .scene-S15 .s15-digit-window{display:inline-block;height:1.15em;overflow:hidden;vertical-align:bottom;flex:none}
      .scene-S15 .s15-digit-reel{display:flex;flex-direction:column;will-change:transform}
      .scene-S15 .s15-digit-reel span{display:block;height:1.15em;flex:none}
      .scene-S15 .s15-counter-exponent .s15-digit-window{height:.7em}
      .scene-S15 .s15-counter-exponent .s15-digit-reel span{height:.7em}
      .scene-S15 .s15-step{margin-top:.6em;font-size:clamp(9px,.62vw,12px);letter-spacing:.16em;color:#b6cbc3;text-shadow:0 1px 10px #000;text-transform:uppercase}
      .scene-S15 .s15-rail{display:flex;gap:4px;margin-top:.85em}
      .scene-S15 .s15-tick{width:clamp(5px,.42vw,8px);height:2px;background:#dce6df24;box-shadow:0 0 8px #000}
      .scene-S15 .s15-stage{position:absolute;left:50%;top:7%;transform:translateX(-50%);font:500 clamp(10px,.76vw,15px)/1.4 'IBM Plex Mono',monospace;letter-spacing:.26em;color:#d8c7aa;text-align:center;white-space:nowrap;text-shadow:0 0 22px #d79a5533}
      .scene-S15 .s15-caption{position:absolute;transform:translateX(-50%);font:500 clamp(8px,.59vw,12px)/1.5 'IBM Plex Mono',monospace;letter-spacing:.14em;color:#b6cbc3;text-align:center;text-transform:uppercase;text-shadow:0 2px 14px #000;white-space:nowrap}
      .scene-S15 .s15-core-caption{color:#f0d7a5;letter-spacing:.2em;text-shadow:0 0 18px #d79a5544,0 2px 12px #000}
      .scene-S15 .s15-power-readout{position:absolute;transform:translateX(-50%);font:400 clamp(7px,.54vw,11px)/1.6 'IBM Plex Mono',monospace;letter-spacing:.13em;color:#d8c7aa;text-align:center;text-transform:uppercase;white-space:pre-line;pointer-events:none;text-shadow:0 0 18px #d79a5533,0 2px 12px #000}
      .scene-S15 .s15-solid-card{position:absolute;transform:translateX(-50%);min-width:9em;text-align:center;white-space:pre-line;font:400 clamp(8px,.55vw,11px)/1.5 'IBM Plex Mono',monospace;letter-spacing:.08em;text-shadow:0 2px 12px #000;padding:.34em .8em .4em;background:linear-gradient(180deg,#060d10e8,#03080af2);border:1px solid #ffffff16;border-radius:.75em;box-shadow:0 8px 22px #0009}
      .scene-S15 .s15-solid-card .name,.scene-S15 .s15-solid-card .counts{display:block}
      .scene-S15 .s15-solid-card .name{font-weight:500;letter-spacing:.15em}
      .scene-S15 .s15-solid-card .counts{opacity:.78}
      .scene-S15 .s15-formula{position:absolute;transform:translateX(-50%);font-size:clamp(13px,1.05vw,21px);color:#e8e5d8;font-family:'IBM Plex Serif',serif;text-shadow:0 2px 18px #000;white-space:nowrap}
      .scene-S15 .s15-telemetry{position:absolute;left:4%;right:4%;bottom:4%;display:flex;justify-content:space-between;gap:18px;padding-top:.55em;border-top:1px solid #a9c0b738;font:400 clamp(8px,.56vw,11px)/1.5 'IBM Plex Mono',monospace;letter-spacing:.12em;color:#93ada3;text-transform:uppercase;pointer-events:none;text-shadow:0 1px 10px #000}
      .scene-S15 .s15-telemetry-field{display:grid;grid-template-columns:auto auto;gap:.3em .8em;min-width:5.5em}
      .scene-S15 .s15-telemetry b{color:#e7eee8;font-weight:400;font-variant-numeric:tabular-nums;text-align:right}
      .scene-S15 .s15-meter{grid-column:1/-1;height:2px;overflow:hidden;background:#dce6df1f}
      .scene-S15 .s15-meter i{display:block;width:100%;height:100%;transform-origin:left center;will-change:transform}
      .scene-S15 .s15-blackout{position:absolute;inset:0;background:#000;opacity:0;pointer-events:none;z-index:20}
      .scene-S15 .s15-cursor-wrap{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);z-index:21;pointer-events:none}
      .scene-S15 .s15-cursor{display:block;width:clamp(12px,.78vw,15px);height:clamp(26px,1.85vw,36px);border-radius:1px;background:linear-gradient(180deg,#fff9ea,#f6d298);box-shadow:0 0 18px #ffe8bccc,0 0 42px #ffcf8a66}
    `;
    this.overlay.append(style);
  }

  private buildLights() {
    this.root.add(new THREE.AmbientLight(0x9bb7b0, 0.85));
    const key = new THREE.DirectionalLight(0xffe4bd, 2.1);
    key.position.set(-4, 6, 10);
    const rim = new THREE.DirectionalLight(0x7fa9c5, 1.25);
    rim.position.set(6, -3, 7);
    const copper = new THREE.PointLight(0xd27a3e, 18, 24, 2);
    copper.position.set(-6, 3, 5);
    this.root.add(key, rim, copper);
  }

  private buildSamples() {
    const rng = mulberry32(0x484549);
    this.sampleValues = new Float32Array(SAMPLE_COUNT);
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < SAMPLE_COUNT; i++) {
      const value = gaussian(rng) * HE_SIGMA;
      this.sampleValues[i] = value;
      min = Math.min(min, value);
      max = Math.max(max, value);
    }
    const padding = (max - min) * 0.035;
    this.sampleMin = min - padding;
    this.sampleMax = max + padding;
    const range = this.sampleMax - this.sampleMin;
    this.histogramCounts = new Uint32Array(HISTOGRAM_BINS);
    for (let i = 0; i < SAMPLE_COUNT; i++) {
      const bin = Math.min(HISTOGRAM_BINS - 1, Math.max(0,
        Math.floor((this.sampleValues[i] - this.sampleMin) / range * HISTOGRAM_BINS)));
      this.histogramCounts[bin]++;
    }
    this.histogramPeak = Math.max(...this.histogramCounts);

    const positions = new Float32Array(SAMPLE_COUNT * 3);
    const colors = new Float32Array(SAMPLE_COUNT * 3);
    const negative = new THREE.Color(0x467fa8);
    const positive = new THREE.Color(0xe3a15c);
    const color = new THREE.Color();
    for (let i = 0; i < SAMPLE_COUNT; i++) {
      const order = reverseBits(i, 18);
      const gx = (order & 511) ^ 256;
      const gy = (order >>> 9) ^ 256;
      positions[i * 3] = (gx / 511 - 0.5) * 3.2;
      positions[i * 3 + 1] = (gy / 511 - 0.5) * 3.2;
      positions[i * 3 + 2] = 0;
      const z = this.sampleValues[i] / HE_SIGMA;
      const strength = clamp(Math.abs(z) / 3.4);
      const mix = smooth((z + 2.8) / 5.6);
      color.copy(negative).lerp(positive, mix).multiplyScalar(0.1 + 0.92 * strength);
      colors[i * 3] = color.r;
      colors[i * 3 + 1] = color.g;
      colors[i * 3 + 2] = color.b;
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geometry.setDrawRange(0, SAMPLE_COUNT);
    this.sampleMaterial = new THREE.PointsMaterial({
      size: 0.01, vertexColors: true, transparent: true, opacity: 0.18,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.sampleCloud = new THREE.Points(geometry, this.sampleMaterial);
    this.sampleCloud.position.set(-0.65, -1, -0.25);
    this.sampleCloud.frustumCulled = false;
    this.root.add(this.sampleCloud);
  }

  private buildSolids() {
    const definitions: Array<{
      name: string; counts: string; color: string; geometry: THREE.BufferGeometry; rotation: THREE.Euler;
    }> = [
      { name: 'TETRAHEDRON', counts: '4 − 6 + 4 = 2', color: '#e8ba72', geometry: new THREE.TetrahedronGeometry(0.72, 0), rotation: new THREE.Euler(0.18, 0.3, 0.1) },
      { name: 'CUBE', counts: '8 − 12 + 6 = 2', color: '#d98958', geometry: new THREE.BoxGeometry(1.04, 1.04, 1.04), rotation: new THREE.Euler(0.32, 0.48, 0.12) },
      { name: 'OCTAHEDRON', counts: '6 − 12 + 8 = 2', color: '#e8e2d2', geometry: new THREE.OctahedronGeometry(0.76, 0), rotation: new THREE.Euler(0.1, 0.25, 0.05) },
      { name: 'DODECAHEDRON', counts: '20 − 30 + 12 = 2', color: '#8dbeb6', geometry: new THREE.DodecahedronGeometry(0.74, 0), rotation: new THREE.Euler(0.22, 0.4, 0.12) },
      { name: 'ICOSAHEDRON', counts: '12 − 30 + 20 = 2', color: '#91a9cb', geometry: new THREE.IcosahedronGeometry(0.74, 0), rotation: new THREE.Euler(0.15, 0.35, 0.08) },
    ];
    definitions.forEach((definition, index) => {
      const group = new THREE.Group();
      const x = (index - 2) * 2.35 + (index % 2 ? 0.22 : -0.22);
      const z = 1.05 + (index % 2) * 0.62;
      const y = 2 + ((index + 1) % 3) * 0.1;
      group.position.set(x, y, z);
      group.rotation.copy(definition.rotation);
      const color = new THREE.Color(definition.color);
      const faceMaterial = new THREE.MeshStandardMaterial({
        color, emissive: color, emissiveIntensity: 0.12, metalness: 0.25, roughness: 0.42,
        transparent: true, opacity: 0.56, side: THREE.DoubleSide, depthWrite: false,
      });
      const edgeMaterial = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.9 });
      const source = definition.geometry.getAttribute('position');
      const unique = new Map<string, THREE.Vector3>();
      for (let i = 0; i < source.count; i++) {
        const point = new THREE.Vector3().fromBufferAttribute(source, i);
        unique.set(`${point.x.toFixed(6)},${point.y.toFixed(6)},${point.z.toFixed(6)}`, point);
      }
      const vertexGeometry = new THREE.BufferGeometry().setFromPoints([...unique.values()]);
      const vertexMaterial = new THREE.PointsMaterial({
        color: 0xf1ecdc, size: 0.045, transparent: true, opacity: 0.95, depthWrite: false,
      });
      const coreMaterial = new THREE.MeshBasicMaterial({
        color, transparent: true, opacity: 0.24, wireframe: true,
        blending: THREE.AdditiveBlending, depthWrite: false,
      });
      const core = new THREE.Mesh(definition.geometry, coreMaterial);
      core.scale.setScalar(0.52);
      group.add(
        new THREE.Mesh(definition.geometry, faceMaterial),
        new THREE.LineSegments(new THREE.EdgesGeometry(definition.geometry, 1), edgeMaterial),
        new THREE.Points(vertexGeometry, vertexMaterial),
        core,
      );
      this.root.add(group);
      const ringMeshes: THREE.Mesh[] = [];
      const ringMaterials: THREE.MeshBasicMaterial[] = [];
      const ringRotations = [
        new THREE.Euler(0, 0, 0),
        new THREE.Euler(Math.PI / 2, 0.22, 0),
        new THREE.Euler(0.38, Math.PI / 2, -0.16),
      ];
      for (let ringIndex = 0; ringIndex < ringRotations.length; ringIndex++) {
        const ringMaterial = new THREE.MeshBasicMaterial({
          color, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false,
          blending: THREE.AdditiveBlending,
        });
        const ring = new THREE.Mesh(new THREE.TorusGeometry(0.82, 0.014, 6, 64), ringMaterial);
        ring.position.set(x, y, z);
        ring.visible = false;
        ringMeshes.push(ring);
        ringMaterials.push(ringMaterial);
        this.root.add(ring);
      }
      const card = document.createElement('div');
      card.className = 's15-solid-card';
      card.style.color = definition.color;
      const name = document.createElement('span');
      name.className = 'name';
      name.textContent = definition.name;
      const counts = document.createElement('span');
      counts.className = 'counts';
      counts.textContent = definition.counts;
      card.append(name, counts);
      this.overlay.append(card);
      this.trackHud(card);

      // The surface samples live at the solid's own centre in world space: the
      // group dissolves in place and these particles keep the original location.
      const particleData = buildSolidParticles(definition.geometry, color, definition.rotation, 0x51d000 + index * 977);
      const particleGeometry = new THREE.BufferGeometry();
      particleGeometry.setAttribute('position', new THREE.BufferAttribute(
        new Float32Array(particleData.base), 3,
      ).setUsage(THREE.DynamicDrawUsage));
      particleGeometry.setAttribute('color', new THREE.BufferAttribute(particleData.colors, 3));
      const particleMaterial = new THREE.PointsMaterial({
        size: 0.058, vertexColors: true, transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false,
      });
      const particles = new THREE.Points(particleGeometry, particleMaterial);
      particles.position.set(x, y, z);
      particles.frustumCulled = false;
      particles.visible = false;
      particles.renderOrder = 30;
      this.root.add(particles);

      const haloColor = color.clone().lerp(new THREE.Color(0xfff2d2), 0.3);
      const haloOuterMaterial = new THREE.MeshBasicMaterial({
        color: haloColor, transparent: true, opacity: 0, side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending, depthWrite: false,
      });
      const haloOuter = new THREE.Mesh(new THREE.RingGeometry(0.9, 1, 96), haloOuterMaterial);
      haloOuter.position.set(x, y, z + 0.16);
      haloOuter.visible = false;
      haloOuter.renderOrder = 31;
      this.root.add(haloOuter);
      const haloInnerMaterial = new THREE.MeshBasicMaterial({
        color: 0xfff2d2, transparent: true, opacity: 0, side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending, depthWrite: false,
      });
      const haloInner = new THREE.Mesh(new THREE.RingGeometry(0.962, 1, 128), haloInnerMaterial);
      haloInner.position.set(x, y, z + 0.19);
      haloInner.visible = false;
      haloInner.renderOrder = 32;
      this.root.add(haloInner);

      this.solids.push({
        group, faceMaterial, edgeMaterial, vertexMaterial, core, coreMaterial, ringMeshes, ringMaterials, ringRotations,
        particles, particleBase: particleData.base, particleDrift: particleData.drift,
        particleSeeds: particleData.seeds, particleCount: SOLID_PARTICLE_COUNT,
        haloOuter, haloInner, card,
        anchor: new THREE.Vector3(x, y - 1.16, z), origin: group.position.clone(), rotation: definition.rotation.clone(),
      });
    });
  }

  private buildBoard() {
    const track = <T extends THREE.Material>(material: T): T => {
      material.transparent = true;
      material.userData.s15Opacity = material.opacity;
      this.boardMaterials.push(material);
      return material;
    };
    const shape = new THREE.Shape();
    const x = BOARD_HALF_WIDTH;
    const y = BOARD_HALF_HEIGHT;
    const r = BOARD_CORNER_RADIUS;
    shape.moveTo(-x + r, -y);
    shape.lineTo(x - r, -y);
    shape.quadraticCurveTo(x, -y, x, -y + r);
    shape.lineTo(x, y - r);
    shape.quadraticCurveTo(x, y, x - r, y);
    shape.lineTo(-x + r, y);
    shape.quadraticCurveTo(-x, y, -x, y - r);
    shape.lineTo(-x, -y + r);
    shape.quadraticCurveTo(-x, -y, -x + r, -y);

    const addLayer = (
      depth: number,
      delay: number,
      thickness: number,
      material: THREE.MeshStandardMaterial,
      beveled = false,
      localZ = 0,
    ) => {
      const group = new THREE.Group();
      group.position.z = depth;
      const geometry = new THREE.ExtrudeGeometry(shape, beveled
        ? { depth: thickness, bevelEnabled: true, bevelSegments: 3, steps: 1, bevelSize: .07, bevelThickness: .055 }
        : { depth: thickness, bevelEnabled: false, steps: 1, curveSegments: 12 });
      const mesh = new THREE.Mesh(geometry, track(material));
      mesh.position.z = localZ;
      group.add(mesh);
      this.board.add(group);
      this.boardLayers.push({ group, depth, delay });
      return group;
    };

    // S01's edge-on stack: core, plated copper, solder mask and the top copper routing plane.
    const core = addLayer(-.29, .57, .18, new THREE.MeshStandardMaterial({
      color: 0x071a20, metalness: .28, roughness: .66,
    }), true);
    const bottomCore = new THREE.Mesh(
      new THREE.ExtrudeGeometry(shape, { depth: .18, bevelEnabled: false, steps: 1, curveSegments: 12 }),
      track(new THREE.MeshStandardMaterial({ color: 0x0a2428, metalness: .16, roughness: .74 })),
    );
    bottomCore.position.z = -.29;
    core.add(bottomCore);
    addLayer(-.405, .38, .02, new THREE.MeshStandardMaterial({
      color: 0x9a6037, emissive: 0x281007, emissiveIntensity: .18, metalness: .72, roughness: .34,
    }));
    addLayer(-.385, .19, .04, new THREE.MeshStandardMaterial({
      color: 0x183b3c, metalness: .3, roughness: .48,
    }));
    const top = addLayer(-.058, 0, .016, new THREE.MeshStandardMaterial({
      color: 0x8f552f, emissive: 0x211006, emissiveIntensity: .14, metalness: .66, roughness: .36,
    }));
    const topSolder = new THREE.Mesh(
      new THREE.ExtrudeGeometry(shape, { depth: .006, bevelEnabled: false, steps: 1, curveSegments: 12 }),
      track(new THREE.MeshStandardMaterial({ color: 0x0b2427, metalness: .24, roughness: .6 })),
    );
    topSolder.position.z = .015;
    top.add(topSolder);

    const backdrop = new THREE.Mesh(
      new THREE.PlaneGeometry(80, 50),
      new THREE.MeshBasicMaterial({ color: 0x03070a }),
    );
    backdrop.position.z = -.62;
    this.board.add(backdrop);

    const grid: number[] = [];
    for (let gx = -7; gx <= 7; gx += .5) grid.push(gx, -4, .023, gx, 4, .023);
    for (let gy = -4; gy <= 4; gy += .5) grid.push(-7, gy, .023, 7, gy, .023);
    const gridGeometry = new THREE.BufferGeometry();
    gridGeometry.setAttribute('position', new THREE.Float32BufferAttribute(grid, 3));
    top.add(new THREE.LineSegments(gridGeometry, track(new THREE.LineBasicMaterial({
      color: 0x37625f, transparent: true, opacity: .17,
    }))));
    const outline = [
      new THREE.Vector3(-7.34, -4.14, .038), new THREE.Vector3(7.34, -4.14, .038),
      new THREE.Vector3(7.34, 4.14, .038), new THREE.Vector3(-7.34, 4.14, .038),
      new THREE.Vector3(-7.34, -4.14, .038),
    ];
    const outlineGeometry = new THREE.BufferGeometry().setFromPoints(outline);
    top.add(new THREE.Line(outlineGeometry, track(new THREE.LineBasicMaterial({
      color: 0x81a79a, transparent: true, opacity: .28,
    }))));

    const rng = mulberry32(0xb007c0de);
    const endpoints = productionRouteEndpoints();
    const routed = endpoints.map(({ start, end }) => route45(start, end, rng));
    // Keep the deterministic conflict layering, but use it only for a sub-millimetre z stagger:
    // every route lives on the top copper plane, so no trace is buried under an opaque board layer.
    const conflictLayers = assignRouteLayers(routed);

    routed.forEach((routePoints, routeIndex) => {
      const layer = conflictLayers[routeIndex];
      // Traces live on the board itself at world z = COPPER_ROUTE_Z (.025), as in S01.
      // Keeping them out of the collapsing top-layer group prevents the retractions
      // from shrinking and vanishing with that layer's collapse animation.
      const z = COPPER_ROUTE_Z + layer * ROUTE_LAYER_STAGGER;
      const points = routePoints.map(([px, py]) => new THREE.Vector3(px, py, z));
      const cumulative = [0];
      let total = 0;
      for (let i = 1; i < points.length; i++) {
        const a = points[i - 1];
        const b = points[i];
        const length = a.distanceTo(b);
        total += length;
        cumulative.push(total);
        this.segments.push({
          route: routeIndex, layer, a, b, direction: b.clone().sub(a).normalize(), length, start: cumulative[i - 1],
        });
      }
      this.routes.push({ points, cumulative, total, layer });
      points.forEach((position, pointIndex) => {
        if (pointIndex > 0 && pointIndex < points.length - 1 && pointIndex % 2 === 0) {
          this.markers.push({ route: routeIndex, layer, distance: cumulative[pointIndex], position, pad: false });
        }
      });
      this.markers.push({ route: routeIndex, layer, distance: 0, position: points[0], pad: true });
      this.markers.push({ route: routeIndex, layer, distance: total, position: points[points.length - 1], pad: true });
    });
    this.headPositions = new Float32Array(this.routes.length * 3);
    this.routeHeads = new Float32Array(this.routes.length);

    this.traceMaterial = new THREE.MeshStandardMaterial({
      color: 0xc97939, emissive: 0x5a2109, emissiveIntensity: .25,
      metalness: .58, roughness: .3, transparent: true, opacity: 1,
    });
    this.traceGlowMaterial = new THREE.MeshBasicMaterial({
      color: 0xff9f50, transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    const traceGeometry = new THREE.CylinderGeometry(1, 1, 1, 6, 1, false);
    this.traceMesh = new THREE.InstancedMesh(traceGeometry, this.traceMaterial, this.segments.length);
    this.traceGlowMesh = new THREE.InstancedMesh(traceGeometry, this.traceGlowMaterial, this.segments.length);
    for (const mesh of [this.traceMesh, this.traceGlowMesh]) {
      mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      mesh.frustumCulled = false;
      this.board.add(mesh);
    }
    this.copperMaterial = track(new THREE.MeshStandardMaterial({
      color: 0xd99751, emissive: 0x321506, emissiveIntensity: .25,
      metalness: .62, roughness: .29,
    }));
    this.darkCopperMaterial = track(new THREE.MeshBasicMaterial({ color: 0x02090b }));
    this.solderMaterial = track(new THREE.MeshStandardMaterial({
      color: 0xc5d3c9, metalness: .86, roughness: .24,
    }));
    const vias = this.markers.filter(marker => !marker.pad);
    const pads = this.markers.filter(marker => marker.pad);
    this.viaMesh = new THREE.InstancedMesh(new THREE.TorusGeometry(.03, .007, 5, 14), this.copperMaterial, vias.length);
    this.viaHoleMesh = new THREE.InstancedMesh(new THREE.CircleGeometry(.019, 14), this.darkCopperMaterial, vias.length);
    this.viaBarrelMesh = new THREE.InstancedMesh(new THREE.CylinderGeometry(.021, .021, .09, 10), this.copperMaterial, vias.length);
    this.padMesh = new THREE.InstancedMesh(new THREE.RingGeometry(.056, PAD_RADIUS, 8), this.copperMaterial, pads.length);
    this.padFillMesh = new THREE.InstancedMesh(new THREE.CircleGeometry(.052, 8), this.darkCopperMaterial, pads.length);
    this.solderMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(.058, 10, 6), this.solderMaterial, pads.length);
    for (const mesh of [this.viaMesh, this.viaHoleMesh, this.viaBarrelMesh, this.padMesh, this.padFillMesh, this.solderMesh]) {
      mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      mesh.frustumCulled = false;
      this.board.add(mesh);
    }
    this.headMaterial = new THREE.PointsMaterial({
      color: 0xffd28b, size: .075, transparent: true, opacity: .9,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    const headGeometry = new THREE.BufferGeometry();
    headGeometry.setAttribute('position', new THREE.BufferAttribute(this.headPositions, 3).setUsage(THREE.DynamicDrawUsage));
    headGeometry.setDrawRange(0, this.routes.length);
    this.headPoints = new THREE.Points(headGeometry, this.headMaterial);
    this.headPoints.frustumCulled = false;
    this.board.add(this.headPoints);
    for (let layer = 0; layer < AFTERIMAGE_LAYERS; layer++) {
      const positions = new Float32Array(this.routes.length * 3);
      for (let route = 0; route < this.routes.length; route++) positions[route * 3 + 2] = -50;
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3).setUsage(THREE.DynamicDrawUsage));
      geometry.setDrawRange(0, this.routes.length);
      const opacity = [0.28, 0.2, 0.13, 0.08][layer];
      const material = new THREE.PointsMaterial({
        color: layer % 2 ? 0x88c9c1 : 0xf0ad62, size: .072 - layer * .012,
        transparent: true, opacity, blending: THREE.AdditiveBlending, depthWrite: false,
      });
      const points = new THREE.Points(geometry, material);
      points.frustumCulled = false;
      points.visible = false;
      this.afterimages.push({ points, material, positions, opacity });
      this.board.add(points);
    }
    this.root.add(this.board);

    // Board ghost: trace shadow and drifting shards survive the collapse for ~2.5 s.
    const ghostPositions = new Float32Array(this.segments.length * 6);
    this.segments.forEach((segment, index) => {
      ghostPositions.set([
        segment.a.x, segment.a.y, segment.a.z + 0.02,
        segment.b.x, segment.b.y, segment.b.z + 0.02,
      ], index * 6);
    });
    const ghostGeometry = new THREE.BufferGeometry();
    ghostGeometry.setAttribute('position', new THREE.BufferAttribute(ghostPositions, 3));
    this.ghostTraceMaterial = new THREE.LineBasicMaterial({
      color: 0xffb877, transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.ghostGroup.add(new THREE.LineSegments(ghostGeometry, this.ghostTraceMaterial));
    const ghostOutline = [
      new THREE.Vector3(-7.34, -4.14, 0.04), new THREE.Vector3(7.34, -4.14, 0.04),
      new THREE.Vector3(7.34, 4.14, 0.04), new THREE.Vector3(-7.34, 4.14, 0.04),
      new THREE.Vector3(-7.34, -4.14, 0.04),
    ];
    this.ghostGroup.add(new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(ghostOutline),
      this.ghostTraceMaterial,
    ));
    this.ghostShardMaterial = new THREE.MeshBasicMaterial({
      color: 0xd9a86a, transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.ghostShards = new THREE.InstancedMesh(
      new THREE.TetrahedronGeometry(0.07, 0), this.ghostShardMaterial, this.ghostShardCount,
    );
    this.ghostShards.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.ghostShards.frustumCulled = false;
    this.ghostShardSeeds = new Float32Array(this.ghostShardCount * 4);
    const ghostRng = mulberry32(0x60d5aa);
    for (let i = 0; i < this.ghostShardCount; i++) {
      this.ghostShardSeeds.set([
        ghostRng() * TAU,
        0.8 + ghostRng() * 6.2,
        -0.2 + ghostRng() * 0.5,
        ghostRng(),
      ], i * 4);
      this.ghostShards.setMatrixAt(i, this.hiddenMatrix);
    }
    this.ghostGroup.add(this.ghostShards);
    this.ghostGroup.visible = false;
    this.root.add(this.ghostGroup);
  }

  private buildCore() {
    this.coreMaterial = new THREE.MeshStandardMaterial({
      color: 0x101b20, emissive: 0x091114, metalness: 0.62, roughness: 0.34,
      transparent: true, opacity: 1,
    });
    const body = new THREE.Mesh(new THREE.BoxGeometry(1.5, 1.5, 0.18), this.coreMaterial);
    this.core.add(body);
    this.core.add(new THREE.LineSegments(
      new THREE.EdgesGeometry(body.geometry),
      new THREE.LineBasicMaterial({ color: 0xb9925c, transparent: true, opacity: 0.72 }),
    ));
    this.coreDieMaterial = new THREE.MeshBasicMaterial({
      color: 0xe7b96f, transparent: true, opacity: 0.82,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    const die = new THREE.Mesh(new THREE.BoxGeometry(0.88, 0.88, 0.045), this.coreDieMaterial);
    die.position.z = 0.12;
    this.core.add(die);
    const dieGrid = new THREE.GridHelper(0.78, 4, 0xffe2a8, 0x8b562c);
    dieGrid.rotation.x = Math.PI / 2;
    dieGrid.position.z = 0.148;
    const gridMaterials = Array.isArray(dieGrid.material) ? dieGrid.material : [dieGrid.material];
    gridMaterials.forEach(material => {
      material.transparent = true;
      material.opacity = 0.34;
      material.depthWrite = false;
    });
    this.core.add(dieGrid);

    // Die detail that resolves in the final close-up: circuit etch, inner rings, scanline.
    const circuit: number[] = [];
    const etch = [-0.3, -0.1, 0.1, 0.3];
    etch.forEach((offset, index) => {
      circuit.push(-0.36, offset, 0.152, 0.36, offset, 0.152);
      circuit.push(offset, -0.36, 0.152, offset, 0.36, 0.152);
      circuit.push(-0.36, offset + 0.04, 0.152, -0.2, offset + 0.04, 0.152);
      circuit.push(0.2, offset - 0.04, 0.152, 0.36, offset - 0.04, 0.152);
      if (index % 2 === 0) circuit.push(-0.24 + index * 0.14, -0.36, 0.152, -0.24 + index * 0.14, -0.2, 0.152);
      else circuit.push(0.12, 0.2, 0.152, 0.12, 0.36, 0.152);
    });
    const circuitGeometry = new THREE.BufferGeometry();
    circuitGeometry.setAttribute('position', new THREE.Float32BufferAttribute(circuit, 3));
    this.dieCircuitMaterial = new THREE.LineBasicMaterial({
      color: 0xffd99e, transparent: true, opacity: 0.42,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.dieCircuit = new THREE.LineSegments(circuitGeometry, this.dieCircuitMaterial);
    this.core.add(this.dieCircuit);
    [0.3, 0.2].forEach((radius, index) => {
      const material = new THREE.MeshBasicMaterial({
        color: index ? 0xffe9bf : 0xd7994e, transparent: true, opacity: 0.3,
        blending: THREE.AdditiveBlending, depthWrite: false,
      });
      const ring = new THREE.Mesh(new THREE.TorusGeometry(radius, 0.006, 4, 64), material);
      ring.position.z = 0.156 + index * 0.004;
      this.core.add(ring);
      this.dieRings.push(ring);
      this.dieRingMaterials.push(material);
    });
    this.dieScanlineMaterial = new THREE.MeshBasicMaterial({
      color: 0xfff2cf, transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.dieScanline = new THREE.Mesh(new THREE.PlaneGeometry(0.8, 0.018), this.dieScanlineMaterial);
    this.dieScanline.position.z = 0.166;
    this.core.add(this.dieScanline);
    const pinMaterial = new THREE.MeshStandardMaterial({
      color: 0xc99352, emissive: 0x321506, emissiveIntensity: 0.32,
      metalness: 0.72, roughness: 0.28,
    });
    const pins = new THREE.InstancedMesh(new THREE.BoxGeometry(0.22, 0.07, 0.05), pinMaterial, 28);
    let pin = 0;
    for (let side = 0; side < 4; side++) {
      for (let i = 0; i < 7; i++) {
        const along = (i - 3) * 0.18;
        const horizontal = side < 2;
        this.dummy.position.set(
          horizontal ? along : (side === 2 ? -0.82 : 0.82),
          horizontal ? (side === 0 ? -0.82 : 0.82) : along,
          -0.015,
        );
        this.dummy.rotation.set(0, 0, horizontal ? 0 : Math.PI / 2);
        this.dummy.scale.setScalar(1);
        this.dummy.updateMatrix();
        pins.setMatrixAt(pin++, this.dummy.matrix);
      }
    }
    pins.instanceMatrix.needsUpdate = true;
    this.core.add(pins);
    this.coreRingMaterial = new THREE.MeshBasicMaterial({
      color: 0xf0c27d, transparent: true, opacity: 0.36,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.coreRing = new THREE.Mesh(new THREE.TorusGeometry(1.02, 0.012, 6, 80), this.coreRingMaterial);
    this.coreRing.position.z = 0.1;
    this.coreHaloMaterial = new THREE.MeshBasicMaterial({
      color: 0xd9994f, transparent: true, opacity: 0,
      side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false,
    });
    const halo = new THREE.Mesh(new THREE.RingGeometry(0.92, 1.16, 72), this.coreHaloMaterial);
    halo.position.z = 0.04;
    this.core.add(this.coreRing, halo);
    this.core.position.set(0, 0, 0.48);
    this.root.add(this.core);
  }

  private buildExecutionShock() {
    this.executionShock.position.copy(this.core.position);
    const ringDefinitions = [
      { color: 0xffd28b, delay: 0, duration: 0.62, startScale: 0.35, maxScale: 3.4, peak: 0.55 },
      { color: 0x9fe0d4, delay: 0.06, duration: 0.72, startScale: 0.28, maxScale: 4.0, peak: 0.42 },
      { color: 0xfff2cf, delay: 0.12, duration: 0.82, startScale: 0.22, maxScale: 4.6, peak: 0.28 },
    ];
    ringDefinitions.forEach((definition, index) => {
      const material = new THREE.MeshBasicMaterial({
        color: definition.color, transparent: true, opacity: 0,
        side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
        depthWrite: false, depthTest: false,
      });
      const mesh = new THREE.Mesh(new THREE.RingGeometry(0.975, 1, 128), material);
      mesh.position.z = 0.1 + index * 0.012;
      mesh.renderOrder = 32 - index;
      mesh.visible = false;
      this.executionShock.add(mesh);
      this.shockRings.push({
        mesh, delay: definition.delay, duration: definition.duration,
        startScale: definition.startScale, maxScale: definition.maxScale, peak: definition.peak,
      });
    });

    this.collapseShardMaterial = new THREE.MeshBasicMaterial({
      color: 0xffffff, transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false, depthTest: false,
    });
    this.collapseShards = new THREE.InstancedMesh(
      new THREE.TetrahedronGeometry(0.052, 0), this.collapseShardMaterial, this.collapseShardCount,
    );
    this.collapseShards.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.collapseShards.frustumCulled = false;
    this.collapseShards.renderOrder = 31;
    this.collapseShards.count = 0;
    this.collapseAngles = new Float32Array(this.collapseShardCount);
    this.collapseRadii = new Float32Array(this.collapseShardCount);
    const rng = mulberry32(0x5157d1e);
    const shardPalette = [new THREE.Color(0xffd28b), new THREE.Color(0x9fe0d4), new THREE.Color(0xfff2cf)];
    for (let i = 0; i < this.collapseShardCount; i++) {
      this.collapseAngles[i] = rng() * TAU;
      this.collapseRadii[i] = 0.72 + rng() * 0.5;
      this.collapseShards.setColorAt(i, shardPalette[i % shardPalette.length]);
      this.collapseShards.setMatrixAt(i, this.hiddenMatrix);
    }
    if (this.collapseShards.instanceColor) this.collapseShards.instanceColor.needsUpdate = true;
    this.executionShock.add(this.collapseShards);

    this.corePulseMaterial = new THREE.ShaderMaterial({
      uniforms: {
        uOpacity: { value: 0 },
        uColor: { value: new THREE.Color(0xffd28b) },
      },
      vertexShader: `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        precision highp float;
        varying vec2 vUv;
        uniform vec3 uColor;
        uniform float uOpacity;
        void main() {
          vec2 p = vUv - 0.5;
          float r = length(p) * 2.0;
          if (r > 1.0) discard;
          float core = exp(-r * r * 9.0);
          float ring = exp(-pow((r - 0.58) * 9.0, 2.0));
          float rays = pow(max(0.0, cos(atan(p.y, p.x) * 12.0)), 20.0)
            * smoothstep(0.12, 0.48, r) * (1.0 - smoothstep(0.92, 1.0, r));
          float alpha = (core * 0.85 + ring * 0.70 + rays * 0.32) * uOpacity;
          if (alpha < 0.001) discard;
          gl_FragColor = vec4(uColor * alpha, alpha);
        }
      `,
      transparent: true, depthWrite: false, depthTest: false,
      blending: THREE.AdditiveBlending,
    });
    this.corePulse = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.corePulseMaterial);
    this.corePulse.position.z = 0.12;
    this.corePulse.renderOrder = 33;
    this.corePulse.visible = false;
    this.executionShock.add(this.corePulse);

    this.executionLight = new THREE.PointLight(0xffcf8a, 0, 9, 2);
    this.executionLight.position.z = 0.62;
    this.executionShock.add(this.executionLight);
    this.executionShock.visible = false;
    this.root.add(this.executionShock);
  }

  private buildPowerRails() {
    const definitions: Array<{
      color: number; speed: number;
      points: Array<[number, number, number]>;
    }> = [
      {
        color: 0xe5a45f, speed: 0.48,
        points: [[-7.05, 3.7, 0.05], [-5.95, 3.7, 0.09], [-2.45, 0.2, 0.58], [-0.72, 0.55, 0.7]],
      },
      {
        color: 0x91c9df, speed: 1.22,
        points: [[7.05, 3.45, 0.05], [5.95, 3.45, 0.09], [2.45, -0.05, 0.58], [0.72, 0.55, 0.7]],
      },
      {
        color: 0x91c7b5, speed: 0.82,
        points: [[-7.05, -3.55, 0.05], [-5.95, -3.55, 0.09], [-2.45, -0.05, 0.58], [-0.72, -0.55, 0.7]],
      },
      {
        color: 0xe8d5ac, speed: 0.68,
        points: [[7.05, -3.3, 0.05], [5.95, -3.3, 0.09], [2.45, 0.2, 0.58], [0.72, -0.55, 0.7]],
      },
    ];
    definitions.forEach((definition, railIndex) => {
      const group = new THREE.Group();
      const curve = new THREE.CurvePath<THREE.Vector3>();
      for (let i = 1; i < definition.points.length; i++) {
        curve.add(new THREE.LineCurve3(
          new THREE.Vector3(...definition.points[i - 1]),
          new THREE.Vector3(...definition.points[i]),
        ));
      }
      const material = new THREE.MeshBasicMaterial({
        color: definition.color, transparent: true, opacity: 0.58,
        blending: THREE.AdditiveBlending, depthWrite: false,
      });
      const glowMaterial = new THREE.MeshBasicMaterial({
        color: definition.color, transparent: true, opacity: 0.09,
        blending: THREE.AdditiveBlending, depthWrite: false,
      });
      group.add(
        new THREE.Mesh(new THREE.TubeGeometry(curve, 56, 0.026, 6, false), material),
        new THREE.Mesh(new THREE.TubeGeometry(curve, 56, 0.072, 6, false), glowMaterial),
      );
      const packetMaterial = new THREE.MeshBasicMaterial({
        color: definition.color, transparent: true, opacity: 0.95,
        blending: THREE.AdditiveBlending, depthWrite: false,
      });
      const packets = new THREE.InstancedMesh(new THREE.BoxGeometry(0.05, 0.15, 0.05), packetMaterial, 7);
      packets.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      packets.frustumCulled = false;
      group.add(packets);
      this.root.add(group);
      this.powerRails.push({
        group, curve, material, glowMaterial, packets, packetMaterial,
        cutoff: this.timing.start + this.timing.span * POWER_CUTOFFS[railIndex],
        speed: definition.speed,
      });
    });
  }

  private buildHistogram() {
    const baseY = -0.92;
    const height = this.histogramHeight;
    const width = this.histogramWidth;
    const range = this.sampleMax - this.sampleMin;
    this.histogramBackdropMaterial = new THREE.MeshBasicMaterial({
      color: 0x071015, transparent: true, opacity: 0.93, depthWrite: false,
    });
    const backdrop = new THREE.Mesh(new THREE.PlaneGeometry(width + 0.42, height + 0.38), this.histogramBackdropMaterial);
    backdrop.position.set(0, height / 2, -0.3);
    this.histogramContent = new THREE.Group();
    this.histogramContent.position.y = baseY;
    const axisPoints = [
      new THREE.Vector3(-width / 2 - 0.08, 0, 0.22),
      new THREE.Vector3(width / 2 + 0.08, 0, 0.22),
      new THREE.Vector3(-width / 2 - 0.08, 0, 0.22),
      new THREE.Vector3(-width / 2 - 0.08, height + 0.08, 0.22),
    ];
    this.histogramAxisMaterial = new THREE.LineBasicMaterial({ color: 0x78998e, transparent: true, opacity: 0.55 });
    const group = new THREE.Group();
    group.add(backdrop);
    group.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(axisPoints), this.histogramAxisMaterial));
    this.histogramFrame = new HoloFrame(this.scene, width + 0.5, height + 0.46, 0x719e94);
    this.histogramFrame.group.position.set(0, height / 2, -0.32);
    group.add(this.histogramFrame.group);
    this.histogramMaterial = new THREE.MeshStandardMaterial({
      color: 0xffffff, emissive: 0x101819, emissiveIntensity: 0.35,
      metalness: 0.22, roughness: 0.38, transparent: true, opacity: 0.9,
    });
    const bars = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 0.34), this.histogramMaterial, HISTOGRAM_BINS);
    bars.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    bars.frustumCulled = false;
    this.histogramBars = bars;
    const blue = new THREE.Color(0x497f9b);
    const copper = new THREE.Color(0xe5ab62);
    for (let i = 0; i < HISTOGRAM_BINS; i++) {
      const x = this.sampleMin + (i + 0.5) / HISTOGRAM_BINS * range;
      const t = (x - this.sampleMin) / range;
      const barHeight = this.histogramCounts[i] / this.histogramPeak * height;
      this.dummy.position.set(t * width - width / 2, barHeight / 2, 0);
      this.dummy.quaternion.identity();
      this.dummy.scale.set(width / HISTOGRAM_BINS * 0.72, barHeight, 1);
      this.dummy.updateMatrix();
      bars.setMatrixAt(i, this.dummy.matrix);
      bars.setColorAt(i, blue.clone().lerp(copper, t));
    }
    if (bars.instanceColor) bars.instanceColor.needsUpdate = true;
    this.histogramContent.add(bars);
    const floor: number[] = [];
    for (let i = 0; i <= 13; i++) {
      const x = -width / 2 + i / 13 * width;
      floor.push(x, 0.006, -0.24, x, 0.006, 0.24);
    }
    for (const z of [-0.24, 0, 0.24]) floor.push(-width / 2, 0.006, z, width / 2, 0.006, z);
    const floorGeometry = new THREE.BufferGeometry();
    floorGeometry.setAttribute('position', new THREE.Float32BufferAttribute(floor, 3));
    this.histogramContent.add(new THREE.LineSegments(floorGeometry, this.histogramAxisMaterial));
    const curvePoints: THREE.Vector3[] = [];
    const peakDensity = 1 / (Math.sqrt(Math.PI * 2) * HE_SIGMA);
    for (let i = 0; i <= 256; i++) {
      const sample = this.sampleMin + i / 256 * range;
      const density = Math.exp(-0.5 * (sample / HE_SIGMA) ** 2) / (Math.sqrt(Math.PI * 2) * HE_SIGMA);
      curvePoints.push(new THREE.Vector3(
        (sample - this.sampleMin) / range * width - width / 2,
        density / peakDensity * height,
        0.22,
      ));
    }
    this.histogramCurveMaterial = new THREE.LineBasicMaterial({ color: 0xffe1a6, transparent: true, opacity: 0.92 });
    const curvePositions = new Float32Array(curvePoints.length * 3);
    curvePoints.forEach((point, index) => point.toArray(curvePositions, index * 3));
    const curveGeometry = new THREE.BufferGeometry();
    curveGeometry.setAttribute('position', new THREE.BufferAttribute(curvePositions, 3).setUsage(THREE.DynamicDrawUsage));
    this.histogramCurveHeights = Float32Array.from(curvePoints.map(point => point.y));
    this.histogramCurve = new THREE.Line(curveGeometry, this.histogramCurveMaterial);
    this.histogramContent.add(this.histogramCurve);
    this.histogramScanMaterial = new THREE.MeshBasicMaterial({
      color: 0xffe1a6, transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.histogramScan = new THREE.Group();
    const scanFront = new THREE.Mesh(new THREE.PlaneGeometry(0.028, height + 0.16), this.histogramScanMaterial);
    scanFront.position.z = 0.24;
    const scanSide = new THREE.Mesh(new THREE.PlaneGeometry(0.52, height + 0.16), this.histogramScanMaterial);
    scanSide.rotation.y = Math.PI / 2;
    scanSide.position.z = -0.02;
    this.histogramScan.add(scanFront, scanSide);
    this.histogramScan.position.y = height / 2;
    this.histogramScan.visible = false;
    this.histogramContent.add(this.histogramScan);
    group.add(this.histogramContent);
    group.position.set(4.25, -0.9, 1.4);
    this.root.add(group);
  }

  private buildInterface() {
    const hud = document.createElement('div');
    this.hud = hud;
    hud.className = 's15-hud';
    const kicker = document.createElement('div');
    kicker.className = 's15-kicker';
    kicker.textContent = 'L86 / REVERSE BOOT';
    this.counter = document.createElement('div');
    this.counter.className = 's15-counter';
    const countLabel = document.createElement('span');
    countLabel.textContent = 'N = ';
    const countValue = document.createElement('span');
    countValue.className = 's15-counter-number';
    for (let digit = 0; digit < 6; digit++) this.countDigits.push(makeDigitReel(countValue, 10));
    const equals = document.createElement('span');
    equals.textContent = ' = 2';
    const exponent = document.createElement('span');
    exponent.className = 's15-counter-exponent';
    this.exponentDigit = makeDigitReel(exponent, HALVINGS + 1);
    this.counter.append(countLabel, countValue, equals, exponent);
    this.stepReadout = document.createElement('div');
    this.stepReadout.className = 's15-step';
    const rail = document.createElement('div');
    rail.className = 's15-rail';
    for (let i = 0; i < HALVINGS; i++) {
      const tick = document.createElement('span');
      tick.className = 's15-tick';
      rail.append(tick);
      this.railTicks.push(tick);
    }
    hud.append(kicker, this.counter, this.stepReadout, rail);
    this.overlay.append(hud);
    this.trackHud(hud);
    const hx = this.hudAnchor.x;
    const hy = this.hudAnchor.y;
    const hz = this.hudAnchor.z;
    const hw = 3.15;
    const hh = 1.28;
    const corner = 0.22;
    const bracket = [
      hx, hy, hz, hx + corner, hy, hz,
      hx, hy, hz, hx, hy - corner, hz,
      hx + hw, hy, hz, hx + hw - corner, hy, hz,
      hx + hw, hy, hz, hx + hw, hy - corner, hz,
      hx, hy - hh, hz, hx + corner, hy - hh, hz,
      hx, hy - hh, hz, hx, hy - hh + corner, hz,
      hx + hw, hy - hh, hz, hx + hw - corner, hy - hh, hz,
      hx + hw, hy - hh, hz, hx + hw, hy - hh + corner, hz,
    ];
    const bracketGeometry = new THREE.BufferGeometry();
    bracketGeometry.setAttribute('position', new THREE.Float32BufferAttribute(bracket, 3));
    this.hudFrameMaterial = new THREE.LineBasicMaterial({
      color: 0x9fb8ad, transparent: true, opacity: 0.3,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.hudFrame = new THREE.LineSegments(bracketGeometry, this.hudFrameMaterial);
    this.hudFrame.frustumCulled = false;
    this.root.add(this.hudFrame);

    this.stageWord = document.createElement('div');
    this.stageWord.className = 's15-stage';
    this.overlay.append(this.stageWord);
    this.trackHud(this.stageWord);
    this.boardCaption = document.createElement('div');
    this.boardCaption.className = 's15-caption';
    this.boardCaption.textContent = '4-LAYER PCB / Cu 45° ROUTING';
    this.overlay.append(this.boardCaption);
    this.trackHud(this.boardCaption);
    this.coreCaption = document.createElement('div');
    this.coreCaption.className = 's15-caption s15-core-caption';
    this.coreCaption.textContent = 'EXECUTION CORE / BUS ARMED';
    this.overlay.append(this.coreCaption);
    this.trackHud(this.coreCaption);
    this.powerReadout = document.createElement('div');
    this.powerReadout.className = 's15-power-readout';
    this.powerReadout.textContent = 'POWER / CORE ARMED';
    this.overlay.append(this.powerReadout);
    this.trackHud(this.powerReadout);
    this.matrixCaption = document.createElement('div');
    this.matrixCaption.className = 's15-caption';
    this.matrixCaption.textContent = 'N = 262144 / 512² WEIGHT MATRIX';
    this.overlay.append(this.matrixCaption);
    this.trackHud(this.matrixCaption);
    this.histogramTitle = document.createElement('div');
    this.histogramTitle.className = 's15-caption';
    this.histogramTitle.textContent = 'HE / KAIMING INITIALIZATION';
    this.overlay.append(this.histogramTitle);
    this.trackHud(this.histogramTitle);
    this.histogramFormula = this.equation('\\sigma^2=\\frac{2}{512}=0.00390625', 0, 0, false, 's15-formula');
    this.trackHud(this.histogramFormula);

    this.telemetry = document.createElement('div');
    this.telemetry.className = 's15-telemetry';
    const telemetryColors = ['#e5a45f', '#91c9df', '#91c7b5', '#e8d5ac'];
    (['VCC', 'CLK', 'BUS', 'DRAW'] as const).forEach((label, index) => {
      const field = document.createElement('span');
      field.className = 's15-telemetry-field';
      field.append(document.createTextNode(label));
      const value = document.createElement('b');
      value.textContent = ({ VCC: '1.80 V', CLK: '420 MHz', BUS: '18 / 18', DRAW: '11.7 W' } as const)[label];
      const meter = document.createElement('span');
      meter.className = 's15-meter';
      const fill = document.createElement('i');
      fill.style.background = telemetryColors[index];
      meter.append(fill);
      field.append(value, meter);
      this.telemetry.append(field);
      this.telemetryValues.push(value);
      this.telemetryMeters.push(fill);
      this.telemetryFields.push(field);
    });
    this.overlay.append(this.telemetry);
    this.trackHud(this.telemetry);

    this.blackout = document.createElement('div');
    this.blackout.className = 's15-blackout';
    this.blackout.setAttribute('aria-hidden', 'true');
    const cursorWrap = document.createElement('div');
    cursorWrap.className = 's15-cursor-wrap';
    cursorWrap.setAttribute('aria-hidden', 'true');
    this.cursor = document.createElement('span');
    this.cursor.className = 's15-cursor';
    cursorWrap.append(this.cursor);
    this.overlay.append(this.blackout, cursorWrap);
  }

  private updateCounter(t: number, steps: number, hudOpacity: number, reducedMotion: boolean) {
    const exponent = HALVINGS - steps;
    const count = 2 ** exponent;
    const interval = this.timing.span / HALVINGS;
    const boundary = this.timing.start + steps * interval;
    const previousExponent = Math.min(HALVINGS, exponent + (steps > 0 ? 1 : 0));
    const previousCount = 2 ** previousExponent;
    const roll = steps === 0 || steps === HALVINGS || reducedMotion
      ? 1
      : easeOut((t - boundary) / Math.min(0.09, interval * 0.24));
    this.countDigits.forEach((digit, index) => {
      const place = 10 ** (this.countDigits.length - 1 - index);
      const value = Math.floor(count / place) % 10;
      const previous = Math.floor(previousCount / place) % 10;
      setDigitReel(digit, previous + (value - previous) * roll, 10);
      digit.window.style.width = count < place ? `${(1 - roll).toFixed(3)}em` : '1em';
      digit.window.style.opacity = count < place ? (1 - roll).toFixed(3) : '1';
    });
    setDigitReel(this.exponentDigit, previousExponent + (exponent - previousExponent) * roll, HALVINGS + 1);
    const exponentWidth = String(previousExponent).length + (String(exponent).length - String(previousExponent).length) * roll;
    this.exponentDigit.window.style.width = `${(exponentWidth * 0.62).toFixed(3)}em`;
    this.counter.setAttribute('aria-label', `N = ${count} = 2^${exponent}`);
    const pulse = reducedMotion ? 0 : Math.sin(Math.PI * roll);
    this.counter.style.transform = `scale(${(1 + pulse * 0.024).toFixed(4)})`;
    this.counter.style.textShadow = `0 0 ${(20 + pulse * 22).toFixed(1)}px #d7b27a${Math.round(32 + pulse * 52).toString(16).padStart(2, '0')}`;
    setText(this.stepReadout, `${String(steps).padStart(2, '0')} / ${HALVINGS} HALVINGS`);
    this.railTicks.forEach((tick, index) => {
      tick.style.background = index < steps ? '#e6b52e' : '#dce6df24';
      tick.style.transform = `scaleY(${(1 + (index === steps - 1 ? pulse * 2.4 : 0)).toFixed(3)})`;
    });
    const status = t >= this.timing.completion + 0.24 ? 'EXECUTION / N = 1 / SETTLED'
      : t >= this.timing.completion ? 'EXECUTION / N = 1'
        : t >= this.timing.boardCollapseEnd ? 'EXECUTION / ARMED'
          : t >= this.timing.solidsEnd ? 'POWER ROUTING / RETRACTING'
            : t >= this.timing.histogramEnd ? 'OBJECTS / UNCREATING'
              : 'HE INITIALIZATION / FLATTENING';
    setText(this.stageWord, status);
    const collapse = clamp((t - this.timing.solidsEnd) / Math.max(0.001, this.timing.boardCollapseEnd - this.timing.solidsEnd));
    const activeLayer = Math.max(1, BOARD_LAYERS - Math.floor(collapse * BOARD_LAYERS));
    setText(this.boardCaption, collapse > 0.22
      ? `PCB / LAYER ${String(activeLayer).padStart(2, '0')} COLLAPSE`
      : t >= this.timing.solidsEnd ? 'POWER ROUTING / RETRACTING'
        : '4-LAYER PCB / Cu 45° ROUTING');
    const progress = clamp((t - this.timing.start) / this.timing.span);
    const spatialTilt = reducedMotion ? 0 : Math.sin(progress * Math.PI);
    const hudFade = hudOpacity * (1 - this.closeup * 0.52);
    this.place(this.hud, this.hudAnchor);
    this.hud.style.transform = `perspective(900px) rotateY(${(-spatialTilt * 2.4).toFixed(3)}deg) rotateX(${(spatialTilt * 1.4).toFixed(3)}deg)`;
    this.place(this.stageWord, this.stageAnchor);
    const frameFade = 1 - smooth((t - this.timing.completion) / 0.18);
    this.hudFrameMaterial.opacity = 0.3 * frameFade * hudFade;
    this.hudFrame.visible = frameFade * hudFade > 0.001;
    setOpacity(this.hud, hudFade);
    setOpacity(this.stageWord, hudFade);
    const boardCaptionFade = 1 - smooth((t - (this.timing.boardCollapseEnd - 0.24)) / 0.24);
    setOpacity(this.boardCaption, boardCaptionFade * hudFade);
    this.place(this.boardCaption, new THREE.Vector3(5.7, 3.25, 0.32));
    this.updateTelemetry(hudFade, t >= this.timing.completion);
  }

  private updatePower(t: number, steps: number, reducedMotion: boolean) {
    const progress = clamp((t - this.timing.start) / this.timing.span);
    const interval = this.timing.span / HALVINGS;
    const brownoutStart = this.timing.solidsEnd + this.timing.span * 0.08;
    const brownout = smooth((t - brownoutStart) / Math.max(0.001, this.timing.completion - brownoutStart));
    const drain = smooth((t - (this.timing.completion - interval * 1.35)) / (interval * 1.35));
    const cadence = (t - this.timing.start) / interval;
    const edgePulse = reducedMotion ? 0 : Math.exp(-(cadence - Math.floor(cadence)) * 7);
    const clkCutoff = this.timing.start + this.timing.span * POWER_CUTOFFS[1];
    const busCutoff = this.timing.start + this.timing.span * POWER_CUTOFFS[2];
    const drawCutoff = this.timing.start + this.timing.span * POWER_CUTOFFS[3];
    const vcc = (1 - brownout * 0.1) * (1 - drain);
    const clk = (1 - smooth(progress) * 0.28)
      * (1 - smooth((t - (clkCutoff - 0.54)) / 0.54)) * (1 - drain);
    const bus = (HALVINGS - steps) / HALVINGS * (1 - smooth((t - (busCutoff - 0.56)) / 0.56));
    const draw = vcc * vcc * (1 - progress * 0.12) * (1 + edgePulse * 0.08)
      * (1 - smooth((t - (drawCutoff - 0.54)) / 0.54));
    this.powerLevels.vcc = clamp(vcc);
    this.powerLevels.clk = clamp(clk);
    this.powerLevels.bus = clamp(bus);
    this.powerLevels.draw = clamp(draw);
  }

  private updateTelemetry(hudOpacity: number, settled: boolean) {
    const levels = [this.powerLevels.vcc, this.powerLevels.clk, this.powerLevels.bus, this.powerLevels.draw];
    setText(this.telemetryValues[0], `${(this.powerLevels.vcc * 1.8).toFixed(2)} V`);
    setText(this.telemetryValues[1], `${Math.round(this.powerLevels.clk * 420)} MHz`);
    setText(this.telemetryValues[2], `${Math.round(this.powerLevels.bus * HALVINGS)} / ${HALVINGS}`);
    setText(this.telemetryValues[3], `${(this.powerLevels.draw * 11.7).toFixed(1)} W`);
    levels.forEach((level, index) => {
      this.telemetryMeters[index].style.transform = `scaleX(${level.toFixed(3)})`;
      this.telemetryFields[index].style.opacity = (settled ? 0.78 + level * 0.22 : 0.48 + level * 0.52).toFixed(3);
    });
    this.telemetry.style.borderTopColor = settled ? '#d7b27a66' : '#a9c0b738';
    this.telemetry.style.color = settled ? '#d8c7aa' : '#93ada3';
    setOpacity(this.telemetry, hudOpacity);
  }

  private updateSamples(t: number, steps: number, hudOpacity: number) {
    const count = 2 ** (HALVINGS - steps);
    this.sampleCloud.geometry.setDrawRange(0, count);
    const fade = 1 - smooth((t - this.timing.completion) / 0.18);
    this.sampleMaterial.opacity = 0.18 * fade;
    this.sampleCloud.visible = fade > 0.001;
    setText(this.matrixCaption, `N = ${count} / 512² WEIGHT MATRIX`);
    setOpacity(this.matrixCaption, fade * hudOpacity);
    this.place(this.matrixCaption, new THREE.Vector3(-0.65, -2.95, -0.25));
  }

  private updateHistogram(t: number, hudOpacity: number, reducedMotion: boolean) {
    const flatten = smooth((t - this.timing.start - 0.12)
      / Math.max(0.001, this.timing.histogramEnd - this.timing.start - 0.12));
    const width = this.histogramWidth;
    const height = this.histogramHeight;
    const front = -width / 2 - 0.12 + flatten * (width + 0.24);
    this.histogramContent.scale.y = 1;
    for (let i = 0; i < HISTOGRAM_BINS; i++) {
      const x = (i + 0.5) / HISTOGRAM_BINS * width - width / 2;
      const localFlatten = reducedMotion ? flatten : easeOut((front - x + 0.14) / 0.28);
      const barHeight = Math.max(0.001, this.histogramCounts[i] / this.histogramPeak * height * (1 - localFlatten));
      this.dummy.position.set(x, barHeight / 2, 0);
      this.dummy.quaternion.identity();
      this.dummy.scale.set(width / HISTOGRAM_BINS * 0.72, barHeight, Math.max(0.001, 1 - localFlatten));
      this.dummy.updateMatrix();
      this.histogramBars.setMatrixAt(i, this.dummy.matrix);
    }
    this.histogramBars.instanceMatrix.needsUpdate = true;
    const curvePositions = this.histogramCurve.geometry.attributes.position;
    for (let i = 0; i < curvePositions.count; i++) {
      const x = i / (curvePositions.count - 1) * width - width / 2;
      const localFlatten = reducedMotion ? flatten : easeOut((front - x + 0.14) / 0.28);
      curvePositions.setY(i, this.histogramCurveHeights[i] * (1 - localFlatten));
      curvePositions.setZ(i, 0.22 * (1 - localFlatten));
    }
    curvePositions.needsUpdate = true;
    this.histogramScan.position.set(front, height / 2, 0);
    this.histogramScan.visible = !reducedMotion && flatten > 0 && flatten < 1;
    const group = this.histogramContent.parent!;
    group.visible = flatten < 1;
    const fade = 1 - smooth((flatten - 0.68) / 0.32);
    this.histogramMaterial.opacity = 0.9 * fade;
    this.histogramAxisMaterial.opacity = 0.55 * fade;
    this.histogramBackdropMaterial.opacity = 0.93 * fade;
    this.histogramCurveMaterial.opacity = 0.92 * fade;
    this.histogramScanMaterial.opacity = Math.sin(Math.PI * flatten) * 0.85 * fade;
    this.histogramFrame.update(t, SILENT_AUDIO, reducedMotion);
    this.histogramFrame.setOpacity(fade);
    const captionOpacity = (1 - smooth((flatten - 0.05) / 0.95)) * hudOpacity;
    setText(this.histogramTitle, flatten > 0.32 ? 'HE / FLATTENING TO ONE BIN' : 'HE / KAIMING INITIALIZATION');
    setOpacity(this.histogramTitle, captionOpacity);
    setOpacity(this.histogramFormula, captionOpacity);
    this.place(this.histogramTitle, new THREE.Vector3(4.25, -3.18, 1.4));
    this.place(this.histogramFormula, new THREE.Vector3(4.25, -3.55, 1.4));
  }

  private updateSolids(t: number, hudOpacity: number, reducedMotion: boolean) {
    const stagger = Math.max(0.001, (this.timing.solidsEnd - this.timing.histogramEnd) / this.solids.length);
    const duration = stagger * 0.82;
    const turn = reducedMotion ? 0 : 1;
    this.solids.forEach((solid, index) => {
      const reverseIndex = this.solids.length - 1 - index;
      const start = this.timing.histogramEnd + reverseIndex * stagger;
      const raw = Math.max(0, (t - start) / duration);
      const collapse = easeOut(raw);
      solid.group.visible = collapse < 1;
      // The solid never translates: it dissolves at its own origin while the
      // separate particle cloud and contracting halo carry the release.
      solid.group.position.copy(solid.origin);
      const tension = reducedMotion ? 0 : Math.sin(Math.PI * collapse) * 0.07;
      const size = Math.max(0.001, 1 - collapse * 0.3);
      solid.group.scale.set(size * (1 + tension), size * (1 - tension), size * (1 + tension * 0.5));
      solid.group.rotation.set(
        solid.rotation.x + collapse * 0.42 * turn,
        solid.rotation.y - collapse * 0.28 * turn,
        solid.rotation.z + collapse * 0.18 * turn,
      );
      solid.core.rotation.set(-collapse * 1.7 * turn, collapse * 1.2 * turn, collapse * 0.8 * turn);
      solid.core.scale.setScalar(0.52 * (1 - collapse * 0.45));
      solid.faceMaterial.opacity = 0.64 * (1 - collapse);
      solid.edgeMaterial.opacity = 0.9 * (1 - smooth((collapse - 0.3) / 0.7));
      solid.vertexMaterial.opacity = 0.95 * (1 - collapse);
      solid.coreMaterial.opacity = 0.26 * (1 - collapse);
      solid.ringMeshes.forEach((ring, ringIndex) => {
        const phase = clamp(collapse * (1 + ringIndex * 0.22) - ringIndex * 0.075);
        const base = solid.ringRotations[ringIndex];
        const direction = ringIndex % 2 ? -1 : 1;
        ring.visible = !reducedMotion && collapse > 0.01 && collapse < 0.99 && hudOpacity > 0;
        ring.position.copy(solid.origin);
        ring.position.z += 0.08 + ringIndex * 0.025;
        ring.scale.setScalar(1.65 - phase * 1.5 + ringIndex * 0.08);
        ring.rotation.set(
          base.x + phase * 0.85 * turn * direction,
          base.y + phase * 0.65 * turn,
          base.z + phase * 0.42 * turn * direction,
        );
        solid.ringMaterials[ringIndex].opacity = Math.sin(Math.PI * phase) * (0.62 - ringIndex * 0.15) * hudOpacity;
      });

      const particleLife = clamp(raw / 1.9);
      const particleOpacity = smooth(particleLife / 0.16)
        * (1 - smooth((particleLife - 0.46) / 0.54));
      solid.particles.material.opacity = particleOpacity * 0.96;
      const particlesVisible = particleOpacity > 0.004;
      solid.particles.visible = particlesVisible;
      if (particlesVisible) {
        const spread = easeOut(clamp(raw / 1.7)) * (reducedMotion ? 0.34 : 1);
        const base = solid.particleBase;
        const drift = solid.particleDrift;
        const seeds = solid.particleSeeds;
        const attribute = solid.particles.geometry.getAttribute('position') as THREE.BufferAttribute;
        const positions = attribute.array as Float32Array;
        for (let particle = 0; particle < solid.particleCount; particle++) {
          const offset = particle * 3;
          const phase = seeds[offset];
          const turbulence = seeds[offset + 1];
          const lift = seeds[offset + 2];
          positions[offset] = base[offset] + drift[offset] * spread
            + Math.sin(raw * (4.5 + turbulence * 3.4 + lift * 0.9) + phase) * 0.2 * spread;
          positions[offset + 1] = base[offset + 1] + drift[offset + 1] * spread
            + Math.cos(raw * (5.1 + turbulence * 2.8 + lift * 0.6) + phase * 1.7) * 0.16 * spread;
          positions[offset + 2] = base[offset + 2] + drift[offset + 2] * spread
            + Math.sin(raw * (6.2 + turbulence * 2.2 + lift * 0.8) + phase * 0.73) * 0.12 * spread;
        }
        attribute.needsUpdate = true;
      }

      // Contraction completes in roughly 0.38 s and the opacity is gone by about
      // 0.53 s: the solid is gone by 1.0 raw (about 0.49 s), so the halos no longer
      // hang in the frame while the slower particle cloud continues to fade.
      const haloPhase = clamp(raw / 1.34);
      const haloIn = smooth(haloPhase / 0.12);
      const haloOut = 1 - smooth((haloPhase - 0.28) / 0.54);
      solid.haloOuter.scale.setScalar(lerp(1.75, 0.2, smooth(clamp(haloPhase / 0.58))));
      solid.haloOuter.material.opacity = haloIn * haloOut * 0.56;
      solid.haloOuter.visible = haloPhase < 1 && solid.haloOuter.material.opacity > 0.004;
      solid.haloInner.scale.setScalar(lerp(1.36, 0.1, smooth(clamp(haloPhase / 0.52))));
      solid.haloInner.material.opacity = haloIn * (1 - smooth((haloPhase - 0.24) / 0.48)) * 0.9;
      solid.haloInner.visible = haloPhase < 1 && solid.haloInner.material.opacity > 0.004;

      setOpacity(solid.card, (1 - easeOut((collapse - 0.04) / 0.58)) * hudOpacity);
      this.place(solid.card, solid.anchor);
    });
  }

  private updateGhost(age: number, reducedMotion: boolean): void {
    const motion = reducedMotion ? 0 : 1;
    const traceFade = (1 - smooth(age / 1.6)) * smooth(age / 0.12) * 0.46;
    this.ghostTraceMaterial.opacity = traceFade;
    const shardFade = Math.max(0, 1 - smooth((age - 0.25) / 2.2)) * smooth(age / 0.2);
    this.ghostShardMaterial.opacity = 0.42 * shardFade;
    this.ghostShards.count = shardFade > 0.01 ? this.ghostShardCount : 0;
    if (this.ghostShards.count === 0) return;
    for (let i = 0; i < this.ghostShardCount; i++) {
      const seed = i * 4;
      const spin = this.ghostShardSeeds[seed + 3];
      const angle = this.ghostShardSeeds[seed] + age * (0.22 + spin * 0.5) * motion;
      const radius = this.ghostShardSeeds[seed + 1] * (1 + age * 0.16 * motion);
      const rise = (spin - 0.35) * 0.9 + age * (0.18 + spin * 0.4) * motion;
      this.dummy.position.set(
        Math.cos(angle) * radius,
        Math.sin(angle) * radius * 0.55 + rise,
        this.ghostShardSeeds[seed + 2] + 0.12 + age * 0.06 * motion,
      );
      this.dummy.rotation.set(age * (0.6 + spin), angle + age * 0.8, spin * age * 1.4);
      this.dummy.scale.setScalar(0.55 + spin * 0.8);
      this.dummy.updateMatrix();
      this.ghostShards.setMatrixAt(i, this.dummy.matrix);
    }
    this.ghostShards.instanceMatrix.needsUpdate = true;
  }

  private updateBoard(t: number, reducedMotion: boolean) {
    const ghostAge = t - this.timing.boardCollapseEnd;
    if (ghostAge >= 0) {
      this.board.visible = false;
      this.headPoints.visible = false;
      for (const layer of this.afterimages) layer.points.visible = false;
      this.ghostGroup.visible = ghostAge < 2.5;
      if (this.ghostGroup.visible) this.updateGhost(ghostAge, reducedMotion);
      return;
    }
    this.ghostGroup.visible = false;
    this.board.visible = true;
    this.headPoints.visible = true;
    const span = Math.max(0.001, this.timing.boardCollapseEnd - this.timing.solidsEnd);
    const collapseProgress = clamp((t - this.timing.solidsEnd) / span);
    const layerProgress = clamp((collapseProgress - 0.22) / 0.78);
    const turn = reducedMotion ? 0 : 1;
    const layerScales = this.boardLayers.map((layer, index) => {
      const collapse = smooth((layerProgress - layer.delay) / 0.4);
      const scale = Math.max(0.001, 1 - collapse);
      const separation = reducedMotion ? 0
        : Math.sin(clamp(collapseProgress / 0.22) * Math.PI) * (index - 1.5) * 0.045 * (1 - collapse);
      layer.group.scale.set(scale, scale, Math.max(0.02, 1 - collapse * 0.92));
      layer.group.position.z = layer.depth * (1 - collapse) + separation;
      layer.group.rotation.set(
        (index - 1.5) * 0.055 * collapse * turn,
        (index - 1.5) * 0.075 * collapse * turn,
        (index % 2 ? 1 : -1) * 0.025 * collapse * turn,
      );
      layer.group.visible = collapse < 1;
      layer.group.updateMatrix();
      return scale;
    });
    const stagger = span * 0.6 / Math.max(1, this.routes.length - 1);
    const duration = span * 0.4;
    const heads = this.routeHeads;
    this.routes.forEach((route, index) => {
      const reverseIndex = this.routes.length - 1 - index;
      const start = this.timing.solidsEnd + reverseIndex * stagger;
      const retract = easeOut((t - start) / duration);
      heads[index] = route.total * (1 - retract);
    });
    // The board is still visible here; traces retract independently of the layer peel.
    const tracesVisible = t < this.timing.boardCollapseEnd;
    this.segments.forEach((segment, index) => {
      const visible = tracesVisible ? clamp((heads[segment.route] - segment.start) / segment.length) : 0;
      if (visible <= 0) {
        this.traceMesh.setMatrixAt(index, this.hiddenMatrix);
        this.traceGlowMesh.setMatrixAt(index, this.hiddenMatrix);
        return;
      }
      const shown = segment.length * visible;
      this.dummy.position.copy(segment.a).addScaledVector(segment.direction, shown * 0.5);
      this.dummy.quaternion.setFromUnitVectors(Y_AXIS, segment.direction);
      this.dummy.scale.set(TRACE_RADIUS, shown, TRACE_RADIUS);
      this.dummy.updateMatrix();
      this.traceMesh.setMatrixAt(index, this.dummy.matrix);
      this.dummy.scale.set(TRACE_GLOW_RADIUS, shown, TRACE_GLOW_RADIUS);
      this.dummy.updateMatrix();
      this.traceGlowMesh.setMatrixAt(index, this.dummy.matrix);
    });
    this.traceMesh.instanceMatrix.needsUpdate = true;
    this.traceGlowMesh.instanceMatrix.needsUpdate = true;

    let viaIndex = 0;
    let padIndex = 0;
    this.markers.forEach(marker => {
      const visible = tracesVisible && heads[marker.route] > 1e-6 && marker.distance <= heads[marker.route] + 1e-6;
      this.dummy.position.copy(marker.position);
      this.dummy.rotation.set(0, 0, 0);
      this.dummy.scale.setScalar(visible ? 1 : 0);
      if (marker.pad) {
        this.dummy.position.z += .012;
        this.dummy.updateMatrix();
        this.padMesh.setMatrixAt(padIndex, this.dummy.matrix);
        this.dummy.position.z -= .004;
        this.dummy.updateMatrix();
        this.padFillMesh.setMatrixAt(padIndex, this.dummy.matrix);
        this.dummy.position.z += .023;
        this.dummy.scale.set(visible ? 1 : 0, visible ? 1 : 0, visible ? .35 : 0);
        this.dummy.updateMatrix();
        this.solderMesh.setMatrixAt(padIndex, this.dummy.matrix);
        padIndex++;
      } else {
        this.dummy.position.z += .008;
        this.dummy.updateMatrix();
        this.viaMesh.setMatrixAt(viaIndex, this.dummy.matrix);
        this.dummy.position.z -= .004;
        this.dummy.updateMatrix();
        this.viaHoleMesh.setMatrixAt(viaIndex, this.dummy.matrix);
        this.dummy.position.z -= .041;
        this.dummy.rotation.set(Math.PI / 2, 0, 0);
        this.dummy.updateMatrix();
        this.viaBarrelMesh.setMatrixAt(viaIndex, this.dummy.matrix);
        viaIndex++;
      }
    });
    for (const mesh of [this.viaMesh, this.viaHoleMesh, this.viaBarrelMesh, this.padMesh, this.padFillMesh, this.solderMesh]) {
      mesh.instanceMatrix.needsUpdate = true;
    }

    this.routes.forEach((route, index) => {
      const head = heads[index];
      const offset = index * 3;
      if (head <= 1e-5 || head >= route.total - 1e-6 || !tracesVisible) {
        this.headPositions[offset] = 0;
        this.headPositions[offset + 1] = 0;
        this.headPositions[offset + 2] = -50;
        return;
      }
      this.pointOnRoute(route, head, this.routePoint);
      this.routePoint.z += .025;
      this.headPositions[offset] = this.routePoint.x;
      this.headPositions[offset + 1] = this.routePoint.y;
      this.headPositions[offset + 2] = this.routePoint.z;
    });
    this.headPoints.geometry.attributes.position.needsUpdate = true;
    const boardFade = 1 - smooth((t - (this.timing.boardCollapseEnd - 0.12)) / 0.12);
    for (const material of this.boardMaterials) {
      material.opacity = material.userData.s15Opacity * boardFade;
    }
    this.traceMaterial.opacity = boardFade;
    this.traceMaterial.emissiveIntensity = .25 + this.powerLevels.vcc * .35;
    this.traceGlowMaterial.opacity = boardFade * (0.05 + this.powerLevels.vcc * 0.08) * (1 - collapseProgress * 0.35);
    this.headMaterial.opacity = .9 * boardFade;
    this.updateAfterimages(boardFade, tracesVisible, reducedMotion);
  }

  private updateAfterimages(boardFade: number, tracesVisible: boolean, reducedMotion: boolean) {
    if (reducedMotion) {
      for (const layer of this.afterimages) layer.points.visible = false;
      return;
    }
    this.afterimages.forEach((layer, layerIndex) => {
      layer.points.visible = boardFade > 0 && tracesVisible;
      layer.material.opacity = layer.opacity * boardFade;
      this.routes.forEach((route, routeIndex) => {
        const head = this.routeHeads[routeIndex];
        const offset = routeIndex * 3;
        if (!tracesVisible || head <= 1e-5 || head >= route.total - 1e-5) {
          layer.positions[offset] = 0;
          layer.positions[offset + 1] = 0;
          layer.positions[offset + 2] = -50;
          return;
        }
        const retract = 1 - head / route.total;
        const distance = head + 0.055 + (layerIndex + 1) * 0.072 + retract * 0.035;
        this.pointOnRoute(route, distance, this.routePoint);
        this.routePoint.z += 0.03;
        layer.positions[offset] = this.routePoint.x;
        layer.positions[offset + 1] = this.routePoint.y;
        layer.positions[offset + 2] = this.routePoint.z;
      });
      layer.points.geometry.attributes.position.needsUpdate = true;
    });
  }

  private pointOnRoute(route: TraceRoute, distance: number, target: THREE.Vector3) {
    const head = clamp(distance, 0, route.total);
    let segment = 0;
    while (segment < route.points.length - 2 && route.cumulative[segment + 1] < head) segment++;
    const a = route.points[segment];
    const b = route.points[segment + 1];
    const length = route.cumulative[segment + 1] - route.cumulative[segment];
    const mix = length > 0 ? (head - route.cumulative[segment]) / length : 0;
    target.copy(a).lerp(b, mix);
  }

  private updateCore(t: number, reducedMotion: boolean) {
    const intro = easeOut((t - this.timing.start) / 0.34);
    const settle = easeOut((t - this.timing.completion) / 0.24);
    const executing = t >= this.timing.completion;
    const impact = executing ? 1 + (1 - settle) * (reducedMotion ? 0 : 0.14) : 1;
    const armedScale = 0.86 + smooth((t - this.timing.start) / 0.5) * 0.14;
    const boost = 1 + this.closeup * 0.28;
    this.core.visible = intro > 0.001;
    this.core.scale.setScalar(intro * armedScale * impact * boost);
    this.core.position.y = (1 - intro) * 0.1 + (executing && !reducedMotion ? (1 - settle) * 0.06 : 0);
    const energy = executing ? 0.86 + settle * 0.14 : 0.5 + this.powerLevels.vcc * 0.5;
    this.coreMaterial.opacity = intro * (0.78 + energy * 0.22);
    this.coreDieMaterial.opacity = intro * energy;
    const motion = reducedMotion ? 0 : 1;
    const spin = clamp((t - this.timing.start) / (this.timing.span + 0.24)) * 0.75 * motion;
    this.coreRing.rotation.z = spin;
    const breathe = executing ? 0 : Math.sin((t - this.timing.start) * Math.PI * 1.4) * 0.025 * motion;
    this.coreRing.scale.setScalar(1 + breathe + (executing ? (1 - settle) * 0.08 * motion : 0));
    this.coreRingMaterial.opacity = intro * (executing ? 0.48 : 0.24 + this.powerLevels.vcc * 0.16);
    const scanPhase = ((t - this.timing.start) * 0.5 % 1 + 1) % 1;
    this.dieScanline.position.y = lerp(0.3, -0.3, scanPhase);
    this.dieScanlineMaterial.opacity = intro * (0.12 + this.closeup * 0.42) * (executing ? 0.5 : 1);
    this.dieCircuitMaterial.opacity = intro * (0.26 + energy * 0.34 + this.closeup * 0.18);
    this.dieRings.forEach((ring, index) => {
      ring.rotation.z = (index ? -1 : 1) * (t - this.timing.start) * (0.22 + index * 0.14) * motion;
      this.dieRingMaterials[index].opacity = intro * (0.14 + this.closeup * 0.4) * (executing ? 0.7 : 1);
    });
    const flash = executing ? Math.sin(Math.PI * clamp((t - this.timing.completion) / 0.36)) : 0;
    this.coreHaloMaterial.opacity = intro * flash * 0.42;
    setText(this.coreCaption, t >= this.timing.completion + 0.24
      ? 'EXECUTION / N = 1 / SETTLED'
      : executing ? 'EXECUTION / N = 1 / BUS QUIET' : 'EXECUTION CORE / BUS ARMED');
    const captionOpacity = executing
      ? smooth((t - this.timing.completion) / 0.1)
      : intro * 0.68 * (1 - smooth((t - (this.timing.completion - 0.16)) / 0.16));
    setOpacity(this.coreCaption, captionOpacity);
    this.place(this.coreCaption, new THREE.Vector3(0, -1.34, 0.58));
    const readoutOpacity = executing
      ? smooth((t - this.timing.completion) / 0.12)
        * (1 - smooth((t - (this.timing.lyricEnd - 0.06)) / 0.06))
      : 0;
    const vcc = this.powerLevels.vcc * 1.8;
    const clock = Math.round(this.powerLevels.clk * 420);
    const bus = Math.round(this.powerLevels.bus * HALVINGS);
    const draw = this.powerLevels.draw * 11.7;
    const busCount = 2 ** Math.round(this.powerLevels.bus * HALVINGS);
    setText(this.powerReadout, t >= this.timing.completion + 0.24
      ? 'POWER 0.00 W   ·   VCC 0.00 V   ·   CLK 0 MHz\n18 / 18 HALVINGS   ·   N = 1   ·   BUS QUIET'
      : 'POWER ' + draw.toFixed(1) + ' W   ·   VCC ' + vcc.toFixed(2) + ' V   ·   CLK ' + clock
        + ' MHz\n' + HALVINGS + ' / ' + HALVINGS + ' HALVINGS   ·   BUS ' + bus + ' / '
        + HALVINGS + '   ·   N = ' + busCount);
    setOpacity(this.powerReadout, readoutOpacity);
    this.place(this.powerReadout, new THREE.Vector3(0, -2.75, 0.58));
  }

  private updateExecutionShock(t: number, reducedMotion: boolean) {
    const completion = this.timing.completion;
    const since = t - completion;
    const active = t >= completion - 0.62 && t < this.timing.lyricEnd;
    this.executionShock.visible = active;
    if (!active) {
      for (const ring of this.shockRings) {
        ring.mesh.visible = false;
        ring.mesh.material.opacity = 0;
      }
      this.collapseShards.count = 0;
      this.collapseShardMaterial.opacity = 0;
      this.corePulse.visible = false;
      this.corePulseMaterial.uniforms.uOpacity.value = 0;
      this.executionLight.intensity = 0;
      return;
    }

    const collapse = smooth((t - (completion - 0.62)) / 0.62);
    const pulseProgress = clamp(since / 0.62);
    const burst = clamp(since / 0.9);
    this.shockRings.forEach((ring, index) => {
      if (reducedMotion) {
        const visible = index === 0 && since >= 0 && since < 0.9;
        ring.mesh.visible = visible;
        ring.mesh.material.opacity = visible ? 0.3 : 0;
        if (visible) {
          ring.mesh.scale.setScalar(2.1);
          ring.mesh.rotation.z = 0;
        }
        return;
      }
      const progress = clamp((since - ring.delay) / ring.duration);
      const visible = since >= ring.delay && progress < 1;
      ring.mesh.visible = visible;
      if (!visible) {
        ring.mesh.material.opacity = 0;
        return;
      }
      ring.mesh.scale.setScalar(ring.startScale + (ring.maxScale - ring.startScale) * easeOut(progress));
      ring.mesh.material.opacity = Math.pow(1 - progress, 1.6) * ring.peak;
      ring.mesh.rotation.z = (index % 2 ? -1 : 1) * progress * 0.24;
    });

    const pulseOpacity = since >= 0 && since < 0.86
      ? Math.pow(1 - pulseProgress, 1.25) * (reducedMotion ? 0.32 : 0.9)
      : 0;
    this.corePulse.visible = pulseOpacity > 0.001;
    this.corePulseMaterial.uniforms.uOpacity.value = pulseOpacity;
    this.corePulse.scale.setScalar(reducedMotion ? 1.55 : 1 + 1.5 * easeOut(pulseProgress));

    const shardsActive = !reducedMotion && t >= completion - 0.62 && t < completion + 0.94;
    this.collapseShards.count = shardsActive ? this.collapseShardCount : 0;
    if (shardsActive) {
      const collapseEase = easeOut(collapse);
      const burstEase = easeOut(burst);
      const radius = since < 0
        ? THREE.MathUtils.lerp(3.9, 0.62, collapseEase)
        : 0.62 + 2.9 * burstEase;
      const angleOffset = since < 0 ? collapseEase * 0.85 : burstEase * 0.55;
      this.collapseShardMaterial.opacity = since < 0
        ? 0.7 * collapse
        : 0.82 * Math.pow(1 - burst, 1.2);
      for (let i = 0; i < this.collapseShardCount; i++) {
        const angle = this.collapseAngles[i] + angleOffset;
        const distance = radius * this.collapseRadii[i];
        const scale = since < 0 ? 0.65 + 0.55 * collapse : 1.15 * (1 - 0.5 * burstEase);
        this.dummy.position.set(
          Math.cos(angle) * distance,
          Math.sin(angle) * distance,
          0.05 + (since < 0 ? (1 - collapse) * 0.28 : burstEase * 0.5) + (i % 7) * 0.006,
        );
        this.dummy.rotation.set(angle + burstEase * 1.6, angle * 0.7 - burstEase * 1.2, angle * 0.4);
        this.dummy.scale.setScalar(Math.max(0.001, scale));
        this.dummy.updateMatrix();
        this.collapseShards.setMatrixAt(i, this.dummy.matrix);
      }
      this.collapseShards.instanceMatrix.needsUpdate = true;
    } else {
      this.collapseShardMaterial.opacity = 0;
    }

    const flash = since >= 0 ? Math.pow(1 - clamp(since / 0.8), 2) : 0;
    this.executionLight.intensity = flash * (reducedMotion ? 0.28 : 42);
  }

  private updatePowerRails(t: number, reducedMotion: boolean) {
    const levels = [this.powerLevels.vcc, this.powerLevels.clk, this.powerLevels.bus, this.powerLevels.draw];
    this.powerRails.forEach((rail, railIndex) => {
      const level = levels[railIndex];
      const retract = easeOut((t - (rail.cutoff - 0.34)) / 0.34);
      rail.group.visible = t >= this.timing.start && t < rail.cutoff && level > 0.001;
      rail.group.scale.setScalar(Math.max(0.001, 1 - retract * 0.88));
      rail.material.opacity = 0.58 * level * (1 - retract * 0.55);
      rail.glowMaterial.opacity = 0.09 * level;
      rail.packetMaterial.opacity = 0.95 * level;
      for (let packet = 0; packet < rail.packets.count; packet++) {
        const threshold = packet / rail.packets.count;
        if (threshold > level || retract > 0.98) {
          rail.packets.setMatrixAt(packet, this.hiddenMatrix);
          continue;
        }
        const travel = reducedMotion
          ? threshold + railIndex * 0.07
          : (t - this.timing.start) * rail.speed + threshold + railIndex * 0.07;
        const u = travel - Math.floor(travel);
        rail.curve.getPointAt(u, this.railPoint);
        rail.curve.getTangentAt(u, this.railTangent);
        this.dummy.position.copy(this.railPoint);
        this.dummy.quaternion.setFromUnitVectors(Y_AXIS, this.railTangent);
        const pulse = reducedMotion ? 1 : 0.86 + Math.sin(travel * Math.PI * 2) * 0.14;
        this.dummy.scale.setScalar(pulse * (0.55 + level * 0.45));
        this.dummy.updateMatrix();
        rail.packets.setMatrixAt(packet, this.dummy.matrix);
      }
      rail.packets.instanceMatrix.needsUpdate = true;
    });
  }

  private updateEnding(t: number, blackout: number, reducedMotion: boolean) {
    setOpacity(this.blackout, blackout);
    this.root.visible = blackout < 0.999;
    const hudVisibility = blackout > 0.98 ? 'hidden' : 'visible';
    for (const element of this.hudElements) element.style.visibility = hudVisibility;
    const hudOpacity = 1 - blackout;
    const rule = this.overlay.querySelector<HTMLElement>('.top-rule');
    const index = this.overlay.querySelector<HTMLElement>('.section-index');
    if (rule) setOpacity(rule, hudOpacity);
    if (index) setOpacity(index, hudOpacity);
    if (this.progressElement) setOpacity(this.progressElement, hudOpacity);
    const cursorFade = smooth((t - this.timing.completion) / 0.18);
    const blinkPhase = ((t % 1) + 1) % 1;
    const lit = reducedMotion || blinkPhase < 0.85 ? 1 : 0.18;
    const breath = 0.5 + 0.5 * Math.sin(t * Math.PI * 2 / 1.6);
    this.cursor.style.visibility = cursorFade > 0 ? 'visible' : 'hidden';
    setOpacity(this.cursor, cursorFade * lit);
    const glow = 16 + breath * 14;
    this.cursor.style.boxShadow = `0 0 ${glow.toFixed(1)}px #ffe8bc${Math.round(190 + breath * 55).toString(16).padStart(2, '0')},0 0 ${(34 + breath * 22).toFixed(1)}px #ffcf8a${Math.round(80 + breath * 40).toString(16).padStart(2, '0')}`;
  }

  private place(el: HTMLElement, point: THREE.Vector3) {
    this.projection.copy(point).project(this.camera);
    el.style.left = `${(this.projection.x * 0.5 + 0.5) * 100}%`;
    el.style.top = `${(-this.projection.y * 0.5 + 0.5) * 100}%`;
  }
}

export const s15: SceneModule = { id: 'S15', title: 'SHUTDOWN', create: () => new ShutdownScene() };

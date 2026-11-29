import * as THREE from 'three';
import type { SceneContext, SceneModule } from '../core/types';
import type { AudioFrame, Cues, LyricCue } from '../timeline/types';
import { clamp, easeOut, gaussian, mulberry32, smooth, TAU } from '../core/math';
import { BaseScene } from './BaseScene';
import { DepthGrid, HoloFrame, OrbitalRig } from './DepthKit';
import { MotionHud, ParticleField } from './MotionKit';

const SAMPLE_SIDE = 512;
const SAMPLE_COUNT = SAMPLE_SIDE * SAMPLE_SIDE;
const N_IN = SAMPLE_SIDE;
const HE_VARIANCE = 2 / N_IN;
const HE_SIGMA = Math.sqrt(HE_VARIANCE);
const HISTOGRAM_BINS = 65;
const HISTOGRAM_STEP = 256;
const PULSE_ROUTE_CAPACITY = 24;
const PACKET_TRAILS = 3;
const PACKET_STRIDE = PACKET_TRAILS + 1;
const AFTERIMAGE_STRENGTH = [1, 0.46, 0.25, 0.13] as const;
const WAVEFORM_SEGMENTS = 128;
const SCANNER_TRAIL_SEGMENTS = 28;
const AMBIENT_PARTICLES = 240;
const BOARD_HALF_WIDTH = 7.5;
const BOARD_HALF_HEIGHT = 4.3;
const BOARD_CORNER_RADIUS = 0.28;
const ROUTE_SAFE_MARGIN = 0.18;
const ROUTE_GRID_STEP = 0.5;
const PAD_RADIUS = 0.125;
const ROUTE_CLEARANCE = PAD_RADIUS + ROUTE_SAFE_MARGIN;
// The board's quadratic corners bow inward; use a conservatively smaller radius.
const ROUTE_CORNER_RADIUS = BOARD_CORNER_RADIUS - 0.06;
const SOLID_CHOREOGRAPHY = [
  { scale: 0.52, overshoot: 0.12, opacity: 0.08, rest: [0.18, 0.3, 0.08], entry: [0.5, 0.72, 0.18], spin: 0.16 },
  { scale: 0.68, overshoot: -0.05, opacity: 0.16, rest: [0.32, 0.55, -0.12], entry: [-0.36, -0.58, 0.22], spin: -0.24 },
  { scale: 0.44, overshoot: 0.16, opacity: 0.12, rest: [0.08, -0.35, 0.2], entry: [0.62, 0.9, -0.16], spin: 0.36 },
  { scale: 0.6, overshoot: 0.08, opacity: 0.2, rest: [0.26, 0.8, -0.16], entry: [-0.48, -0.76, 0.26], spin: -0.5 },
  { scale: 0.48, overshoot: -0.1, opacity: 0.06, rest: [0.14, -0.6, 0.24], entry: [0.4, 0.66, -0.22], spin: 0.66 },
] as const;
const SOLID_DEPTH = [0.72, -0.42, 0.34, -0.68, -0.08] as const;
const Y_AXIS = new THREE.Vector3(0, 1, 0);
const CAM_INTRO_POS = new THREE.Vector3(6.4, -7.4, 8.8);
const CAM_POWER_POS = new THREE.Vector3(4.6, -6.1, 11.8);
const CAM_PIECES_POS = new THREE.Vector3(2.4, -4.4, 13.6);
const CAM_CREATION_POS = new THREE.Vector3(0, -1.25, 14.7);
const CAM_PARAMETERS_POS = new THREE.Vector3(0, -0.15, 15.2);
const CAM_INIT_POS = new THREE.Vector3(0, -0.05, 15.2);
const CAM_HANDOFF_POS = new THREE.Vector3(-5.7, 3.9, 4.4);
const CAM_INTRO_LOOK = new THREE.Vector3(-1, 0.5, 0);
const CAM_POWER_LOOK = new THREE.Vector3(-0.5, 0.1, 0);
const CAM_PIECES_LOOK = new THREE.Vector3(0, 0.15, 0.25);
const CAM_CREATION_LOOK = new THREE.Vector3(0, 0.25, 0.8);
const CAM_PARAMETERS_LOOK = new THREE.Vector3(-0.35, 0.25, 1.25);
const CAM_INIT_LOOK = new THREE.Vector3(0, 0.25, 1.35);
const CAM_HANDOFF_LOOK = new THREE.Vector3(-3.8, 1.6, 0.05);
const SILENT_AUDIO: AudioFrame = {
  rms: 0, bass: 0, mid: 0, treble: 0, onset: 0, beatPhase: 0, bands: [],
};

type Point2 = [number, number];
type DiagonalLeg = { dir: Point2; distance: number };

// Production copper order: 22 BGA spines and inner fans, then four-sided
// peripheral buses and mid-board interconnects. Every entry has an exact
// partner mirrored across both board axes.
export const PCB_TRACE_ROUTES: ReadonlyArray<[Point2, Point2]> = [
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
  // Outer top/bottom component buses, two lanes per side.
  [[-6.3, 3.86], [-5, 2.56]],
  [[6.3, 3.86], [5, 2.56]],
  [[-6.3, -3.86], [-5, -2.56]],
  [[6.3, -3.86], [5, -2.56]],
  [[-5.4, 3.86], [-4.1, 2.56]],
  [[5.4, 3.86], [4.1, 2.56]],
  [[-5.4, -3.86], [-4.1, -2.56]],
  [[5.4, -3.86], [4.1, -2.56]],
  // Left/right edge buses into the side thirds.
  [[-6.85, 2.9], [-5.55, 1.6]],
  [[6.85, 2.9], [5.55, 1.6]],
  [[-6.85, -2.9], [-5.55, -1.6]],
  [[6.85, -2.9], [5.55, -1.6]],
  [[-6.85, 1.5], [-5.55, 0.2]],
  [[6.85, 1.5], [5.55, 0.2]],
  [[-6.85, -1.5], [-5.55, -0.2]],
  [[6.85, -1.5], [5.55, -0.2]],
  // Internal mid-board interconnects, mirrored as rising and falling lanes.
  [[-4.9, 0.55], [-3.6, 1.85]],
  [[4.9, 0.55], [3.6, 1.85]],
  [[-4.9, -0.55], [-3.6, -1.85]],
  [[4.9, -0.55], [3.6, -1.85]],
  [[-5.9, -0.45], [-4.6, -1.75]],
  [[5.9, -0.45], [4.6, -1.75]],
  [[-5.9, 0.45], [-4.6, 1.75]],
  [[5.9, 0.45], [4.6, 1.75]],
];

type Face = number[];

interface Timing {
  sectionStart: number;
  sectionEnd: number;
  power: number;
  protection: number;
  pieces: number;
  creation: number;
  parameters: number;
  initialization: number;
  initializationEnd: number;
}

interface TraceRoute {
  points: THREE.Vector3[];
  lengths: number[];
  cumulative: number[];
  total: number;
  start: number;
  duration: number;
}

interface ViaSite {
  route: number;
  distance: number;
  position: THREE.Vector3;
  pad: boolean;
}

interface SolidDefinition {
  name: string;
  short: string;
  color: string;
  vertices: THREE.Vector3[];
  faces: Face[];
  edges: Array<[number, number]>;
}

interface SolidVisual {
  definition: SolidDefinition;
  group: THREE.Group;
  edgeMesh: THREE.InstancedMesh;
  vertexMesh: THREE.InstancedMesh;
  faceMaterial: THREE.ShaderMaterial;
  card: HTMLElement;
  start: number;
  duration: number;
  lastCounts: string;
}

interface LedgerRow {
  element: HTMLElement;
  counts: HTMLElement;
  euler: HTMLElement;
}

interface ComponentVisual {
  group: THREE.Group;
  base: THREE.Vector3;
  start: number;
  duration: number;
  spin: number;
}

interface SampleSummary {
  count: number;
  mean: number;
  std: number;
  histogram: Uint32Array;
}

const sub = (a: THREE.Vector3, b: THREE.Vector3) => a.clone().sub(b);
const dot = (a: THREE.Vector3, b: THREE.Vector3) => a.dot(b);
const cross = (a: THREE.Vector3, b: THREE.Vector3) => a.clone().cross(b);
const length = (a: THREE.Vector3) => a.length();

function keyword(cue: LyricCue | undefined, text: string) {
  return cue?.keywords.find(k => k.text.toUpperCase() === text.toUpperCase());
}

function readTiming(cues: Cues): Timing {
  const section = cues.sections.find(s => s.id.toUpperCase() === 'S01') ?? cues.sections[0];
  const line = (n: number) => cues.lyrics.find(c => c.line === n);
  const l1 = line(1);
  const l2 = line(2);
  const l3 = line(3);
  const l4 = line(4);
  const l5 = line(5);
  const l6 = line(6);
  const power = keyword(l1, 'power line')?.start ?? l1?.start ?? section.start;
  const protection = keyword(l2, 'PROTECTION')?.start ?? l2?.start ?? power;
  const pieces = l3?.start ?? protection;
  const creation = keyword(l4, 'OBJECT CREATION')?.start ?? l4?.start ?? pieces;
  const parameters = keyword(l5, 'data parameters')?.start ?? l5?.start ?? creation;
  const initialization = keyword(l6, 'INITIALIZATION')?.start ?? l6?.start ?? parameters;
  const requestedEnd = Math.max(l6?.end ?? initialization, keyword(l6, 'INITIALIZATION')?.end ?? initialization);
  const initializationEnd = Math.min(section.end, Math.max(initialization + 0.8, requestedEnd));
  return {
    sectionStart: section.start,
    sectionEnd: section.end,
    power,
    protection,
    pieces,
    creation,
    parameters,
    initialization,
    initializationEnd,
  };
}

function roundedBoardClearance([x, y]: Point2): number {
  const qx = Math.abs(x) - BOARD_HALF_WIDTH + ROUTE_CORNER_RADIUS;
  const qy = Math.abs(y) - BOARD_HALF_HEIGHT + ROUTE_CORNER_RADIUS;
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - ROUTE_CORNER_RADIUS;
}

function pointInsideBoard(point: Point2): boolean {
  return Number.isFinite(point[0]) && Number.isFinite(point[1])
    && roundedBoardClearance(point) <= -ROUTE_CLEARANCE + 1e-9;
}

function segmentInsideBoard(a: Point2, b: Point2): boolean {
  // The safe rounded board is convex, so valid endpoints contain the whole segment.
  return pointInsideBoard(a) && pointInsideBoard(b);
}

export function routeInsideBoard(points: Point2[]): boolean {
  return points.length >= 2 && points.every((point, index) => (
    pointInsideBoard(point) && (index === 0 || segmentInsideBoard(points[index - 1], point))
  ));
}

function compactRoute(points: Point2[]): Point2[] {
  return points.filter((point, index) => index === 0 || Math.hypot(
    point[0] - points[index - 1][0], point[1] - points[index - 1][1],
  ) > 1e-9);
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

function build45Points(start: Point2, end: Point2, legs: DiagonalLeg[], rng: () => number): Point2[] {
  const points: Point2[] = [[...start]];
  let x = start[0];
  let y = start[1];
  for (const leg of legs) {
    const steps = Math.max(1, Math.ceil(leg.distance / (0.74 + rng() * 0.3)));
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

function routeLength(points: Point2[]): number {
  let total = 0;
  for (let i = 1; i < points.length; i++) {
    total += Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]);
  }
  return total;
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
  const segmentRng = () => 0.5;
  const orders = (legs: DiagonalLeg[]) => legs.length === 2 ? [legs, [...legs].reverse()] : [legs];
  let best: Point2[] | undefined;
  let bestLength = Infinity;
  for (const waypoint of routeWaypoints()) {
    if (Math.hypot(waypoint[0] - start[0], waypoint[1] - start[1]) < 1e-9
      || Math.hypot(waypoint[0] - end[0], waypoint[1] - end[1]) < 1e-9) continue;
    const firstRoutes = orders(diagonalLegs(start, waypoint))
      .map(legs => build45Points(start, waypoint, legs, segmentRng))
      .filter(points => routeInsideBoard(points));
    if (firstRoutes.length === 0) continue;
    const secondRoutes = orders(diagonalLegs(waypoint, end))
      .map(legs => build45Points(waypoint, end, legs, segmentRng))
      .filter(points => routeInsideBoard(points));
    for (const first of firstRoutes) {
      for (const second of secondRoutes) {
        const combined = compactRoute([...first, ...second.slice(1)]);
        if (!routeInsideBoard(combined)) continue;
        const total = routeLength(combined);
        if (total < bestLength - 1e-9) {
          best = combined;
          bestLength = total;
        }
      }
    }
  }
  if (!best) throw new Error('S01 copper route cannot be contained within board bounds');
  return best;
}

export function route45(start: Point2, end: Point2, rng: () => number): Point2[] {
  const dx = end[0] - start[0];
  const dy = end[1] - start[1];
  if (Math.abs(dx) < 1e-9 && Math.abs(dy) > 1e-9) {
    // BGA-center spines have no horizontal run: bow them into a symmetric,
    // four-legged dogleg instead of forcing a lopsided 90° chevron.
    const dir = dy < 0 ? -1 : 1;
    const reach = Math.abs(dy) / 4;
    const centered: Point2[] = [
      [...start],
      [start[0] - reach, start[1] + dir * reach],
      [start[0] + reach, start[1] + dir * reach * 3],
      [...end],
    ];
    if (routeInsideBoard(centered)) return centered;
  } else if (Math.abs(Math.abs(dx) - Math.abs(dy)) < 1e-9) {
    return [[...start], [...end]];
  }
  const legs = diagonalLegs(start, end);
  if (legs.length === 2) {
    // Run the longer diagonal first so mirrored routes dogleg identically and
    // the short correction lands next to the pad instead of mid-board.
    if (legs[0].distance < legs[1].distance) legs.reverse();
    for (const order of [legs, [...legs].reverse()]) {
      const bend: Point2 = [
        start[0] + order[0].dir[0] * order[0].distance,
        start[1] + order[0].dir[1] * order[0].distance,
      ];
      const points: Point2[] = [[...start], bend, [...end]];
      if (routeInsideBoard(points)) return compactRoute(points);
    }
  }
  return safe45Fallback(start, end);
}

function convexFaces(vertices: THREE.Vector3[]): Face[] {
  const found = new Map<string, Face>();
  for (let i = 0; i < vertices.length; i++) {
    for (let j = i + 1; j < vertices.length; j++) {
      for (let k = j + 1; k < vertices.length; k++) {
        const normal = cross(sub(vertices[j], vertices[i]), sub(vertices[k], vertices[i]));
        if (normal.lengthSq() < 1e-12) continue;
        const plane = normal.dot(vertices[i]);
        let positive = 0;
        let negative = 0;
        const on: number[] = [];
        for (let q = 0; q < vertices.length; q++) {
          const side = normal.dot(vertices[q]) - plane;
          if (Math.abs(side) < 1e-7) on.push(q);
          else if (side > 0) positive++;
          else negative++;
        }
        if (on.length < 3 || (positive !== 0 && negative !== 0)) continue;
        const key = on.join(',');
        if (found.has(key)) continue;
        const centroid = on.reduce((sum, index) => sum.add(vertices[index]), new THREE.Vector3()).divideScalar(on.length);
        const n = normal.clone().normalize();
        const u = sub(vertices[on[0]], centroid).normalize();
        const v = cross(n, u).normalize();
        on.sort((a, b) => {
          const da = sub(vertices[a], centroid);
          const db = sub(vertices[b], centroid);
          return Math.atan2(da.dot(v), da.dot(u)) - Math.atan2(db.dot(v), db.dot(u));
        });
        const polygonNormal = cross(sub(vertices[on[1]], vertices[on[0]]), sub(vertices[on[2]], vertices[on[0]]));
        if (polygonNormal.dot(centroid) < 0) on.reverse();
        found.set(key, on);
      }
    }
  }
  return [...found.values()];
}

function solidDefinition(name: string, short: string, color: string, source: THREE.Vector3[]): SolidDefinition {
  const radius = Math.max(...source.map(v => v.length()));
  const vertices = source.map(v => v.clone().divideScalar(radius));
  const faces = convexFaces(vertices);
  const edgeKeys = new Set<string>();
  const edges: Array<[number, number]> = [];
  for (const face of faces) {
    for (let i = 0; i < face.length; i++) {
      const a = face[i];
      const b = face[(i + 1) % face.length];
      const key = a < b ? `${a}:${b}` : `${b}:${a}`;
      if (!edgeKeys.has(key)) {
        edgeKeys.add(key);
        edges.push(a < b ? [a, b] : [b, a]);
      }
    }
  }
  return { name, short, color, vertices, faces, edges };
}

function platonicSolids(): SolidDefinition[] {
  const signs = [-1, 1];
  const tetra = [
    new THREE.Vector3(1, 1, 1), new THREE.Vector3(1, -1, -1),
    new THREE.Vector3(-1, 1, -1), new THREE.Vector3(-1, -1, 1),
  ];
  const cube = signs.flatMap(x => signs.flatMap(y => signs.map(z => new THREE.Vector3(x, y, z))));
  const octa = [
    new THREE.Vector3(1, 0, 0), new THREE.Vector3(-1, 0, 0),
    new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, -1, 0),
    new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 0, -1),
  ];
  const phi = (1 + Math.sqrt(5)) / 2;
  const dodeca = signs.flatMap(x => signs.flatMap(y => signs.map(z => new THREE.Vector3(x, y, z))));
  const icosa: THREE.Vector3[] = [];
  for (const a of signs) {
    for (const b of signs) {
      dodeca.push(new THREE.Vector3(0, a / phi, b * phi));
      dodeca.push(new THREE.Vector3(a / phi, b * phi, 0));
      dodeca.push(new THREE.Vector3(b * phi, 0, a / phi));
      icosa.push(new THREE.Vector3(0, a, b * phi));
      icosa.push(new THREE.Vector3(a, b * phi, 0));
      icosa.push(new THREE.Vector3(b * phi, 0, a));
    }
  }
  return [
    solidDefinition('TETRAHEDRON', 'TET', '#e8ba72', tetra),
    solidDefinition('CUBE', 'CUB', '#d98958', cube),
    solidDefinition('OCTAHEDRON', 'OCT', '#e8e2d2', octa),
    solidDefinition('DODECAHEDRON', 'DOD', '#8dbeb6', dodeca),
    solidDefinition('ICOSAHEDRON', 'ICO', '#91a9cb', icosa),
  ];
}

function nearestBeat(beats: number[], t: number) {
  let lo = 0;
  let hi = beats.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (beats[mid] <= t) lo = mid + 1;
    else hi = mid;
  }
  return lo > 0 ? beats[lo - 1] : -Infinity;
}

function setText(el: HTMLElement, text: string) {
  if (el.textContent !== text) el.textContent = text;
}

function setOpacity(el: HTMLElement, opacity: number) {
  const value = clamp(opacity).toFixed(3);
  if (el.style.opacity !== value) el.style.opacity = value;
}

class BootScene extends BaseScene {
  id = 'S01';
  title = 'BOOT';

  private timing!: Timing;
  private beats: number[] = [];
  private bpm = 120;
  private board = new THREE.Group();
  private boardLayers = new THREE.Group();
  private copperLayer = new THREE.Group();
  private solderLayer = new THREE.Group();
  private solidStage = new THREE.Group();
  private weightStage = new THREE.Group();
  private histogramGroup = new THREE.Group();
  private fanInGroup = new THREE.Group();
  private matrixGroup = new THREE.Group();
  private waveformGroup = new THREE.Group();
  private routes: TraceRoute[] = [];
  private viaSites: ViaSite[] = [];
  private solids: SolidVisual[] = [];
  private components: ComponentVisual[] = [];
  private boardMaterials: THREE.Material[] = [];
  private dummy = new THREE.Object3D();
  private direction = new THREE.Vector3();
  private hiddenMatrix = new THREE.Matrix4().makeScale(0, 0, 0);
  private visibleSampleCount = 0;
  private traceMesh!: THREE.InstancedMesh;
  private traceGlowMesh!: THREE.InstancedMesh;
  private viaMesh!: THREE.InstancedMesh;
  private viaHoleMesh!: THREE.InstancedMesh;
  private viaBarrelMesh!: THREE.InstancedMesh;
  private padMesh!: THREE.InstancedMesh;
  private padFillMesh!: THREE.InstancedMesh;
  private solderMesh!: THREE.InstancedMesh;
  private traceMaterial!: THREE.MeshStandardMaterial;
  private traceGlowMaterial!: THREE.MeshBasicMaterial;
  private copperMaterial!: THREE.MeshStandardMaterial;
  private darkCopperMaterial!: THREE.MeshBasicMaterial;
  private boardMaterial!: THREE.MeshStandardMaterial;
  private solderMaterial!: THREE.MeshStandardMaterial;
  private protectionLine!: THREE.Line;
  private protectionGlow!: THREE.Line;
  private scannerHead!: THREE.Mesh;
  private scannerHalo!: THREE.Mesh;
  private scannerTail!: THREE.Line;
  private scannerTailMaterial!: THREE.LineBasicMaterial;
  private scannerTailPositions = new Float32Array((SCANNER_TRAIL_SEGMENTS + 1) * 3);
  private cursor!: THREE.Mesh;
  private pulsePoints!: THREE.Points;
  private pulsePositions = new Float32Array(PULSE_ROUTE_CAPACITY * PACKET_STRIDE * 3);
  private pulseStrengths = new Float32Array(PULSE_ROUTE_CAPACITY * PACKET_STRIDE);
  private pulseGeometry!: THREE.BufferGeometry;
  private pulseMaterial!: THREE.ShaderMaterial;
  private pulseBeamMesh!: THREE.InstancedMesh<THREE.CylinderGeometry, THREE.ShaderMaterial>;
  private pulseBeamMaterial!: THREE.ShaderMaterial;
  private pulseBeamStrengths = new Float32Array(PULSE_ROUTE_CAPACITY);
  private waveformLine!: THREE.Line;
  private waveformEcho!: THREE.Line;
  private waveformPositions = new Float32Array((WAVEFORM_SEGMENTS + 1) * 3);
  private waveformSweep!: THREE.Mesh;
  private waveformBackdropMaterial!: THREE.MeshBasicMaterial;
  private waveformFrameMaterial!: THREE.LineBasicMaterial;
  private waveformGridMaterial!: THREE.LineBasicMaterial;
  private waveformMaterial!: THREE.LineBasicMaterial;
  private waveformEchoMaterial!: THREE.LineBasicMaterial;
  private waveformSweepMaterial!: THREE.MeshBasicMaterial;
  private sampleValues!: Float32Array;
  private sampleTexture!: THREE.DataTexture;
  private histogramCheckpoints: Uint32Array[] = [];
  private sumCheckpoints: number[] = [];
  private squareSumCheckpoints: number[] = [];
  private sampleMin = -4 * HE_SIGMA;
  private sampleMax = 4 * HE_SIGMA;
  private matrixMaterial!: THREE.ShaderMaterial;
  private matrixBackdropMaterial!: THREE.MeshBasicMaterial;
  private matrixSlabMaterial!: THREE.MeshStandardMaterial;
  private matrixFrame!: HoloFrame;
  private histogramBackdropMaterial!: THREE.MeshBasicMaterial;
  private histogramSlabMaterial!: THREE.MeshStandardMaterial;
  private histogramFrame!: HoloFrame;
  private histogramMaterial!: THREE.MeshBasicMaterial;
  private histogramAxisMaterial!: THREE.LineBasicMaterial;
  private fanInMaterial!: THREE.LineBasicMaterial;
  private fanNodeMaterial!: THREE.PointsMaterial;
  private outputRingMaterial!: THREE.MeshBasicMaterial;
  private matrixBorderMaterial!: THREE.LineBasicMaterial;
  private histogramCurveMaterial!: THREE.LineBasicMaterial;
  private histogramBars!: THREE.InstancedMesh;
  private histogramCurve!: THREE.Line;
  private histogramBaseColors: THREE.Color[] = [];
  private histogramColor = new THREE.Color();
  private histogramBaseY = -0.92;
  private histogramHeight = 2.15;
  private histogramWidth = 4.15;
  private readonly camPos = new THREE.Vector3();
  private readonly camLook = new THREE.Vector3();
  private stageWord!: HTMLElement;
  private bootLog!: HTMLElement;
  private boardCaption!: HTMLElement;
  private objectCaption!: HTMLElement;
  private fanInCaption!: HTMLElement;
  private matrixFormula!: HTMLElement;
  private histogramFormula!: HTMLElement;
  private countReadout!: HTMLElement;
  private statsReadout!: HTMLElement;
  private protectionCaption!: HTMLElement;
  private bootTelemetry!: HTMLElement;
  private ambientParticles!: ParticleField;
  private motionHud!: MotionHud;
  private depthGrid!: DepthGrid;
  private solidOrbit!: OrbitalRig;
  private lastBootLog = '';
  private lastTelemetry = '';
  private ledger?: HTMLElement;
  private ledgerRows: LedgerRow[] = [];
  private ledgerTotalLeft?: HTMLElement;
  private ledgerTotalRight?: HTMLElement;
  private leaderPaths: SVGPathElement[] = [];
  private leaderDots: SVGCircleElement[] = [];
  private lastLedgerTotals = '';

  init(ctx: SceneContext): void {
    super.init(ctx);
    this.timing = readTiming(ctx.cues);
    this.bpm = ctx.cues.bpm;
    this.beats = ctx.cues.beats.filter(b => b >= this.timing.sectionStart && b <= this.timing.sectionEnd);
    this.installTypography();
    this.buildLights();
    this.buildBoard();
    this.buildSilkscreen();
    this.buildComponents();
    this.buildSolids();
    this.buildWeights();
    this.buildOverlay();
    this.buildWaveform();
    this.buildProtectionScanner();
    this.buildMotionAccents();
    for (const material of this.boardMaterials) {
      material.userData.s01Opacity = material.opacity;
      material.transparent = true;
    }
    this.traceMaterial.transparent = true;
  }

  enter(t: number): void {
    this.update(t, this.ctx);
  }

  private installTypography() {
    const style = document.createElement('style');
    style.textContent = `
      .scene-S01 .s01-kicker{position:absolute;font:500 clamp(9px,.66vw,13px)/1.4 'IBM Plex Mono',monospace;letter-spacing:.22em;color:#a9c8be;text-transform:uppercase}
      .scene-S01 .s01-stage{position:absolute;left:50%;top:12%;transform:translateX(-50%);font:500 clamp(13px,1.1vw,22px)/1 'IBM Plex Mono',monospace;letter-spacing:.34em;color:#f1dec0;text-align:center;text-shadow:0 0 24px #e8a45c55;white-space:nowrap}
      .scene-S01 .s01-boot-log{position:absolute;margin:0;color:#9fc2b5;font:400 clamp(9px,.64vw,12px)/1.65 'IBM Plex Mono',monospace;letter-spacing:.08em;text-shadow:0 0 16px #7fffd122}
      .scene-S01 .s01-caption{position:absolute;font:500 clamp(9px,.68vw,13px)/1.5 'IBM Plex Mono',monospace;letter-spacing:.13em;color:#c7d6ce;text-transform:uppercase;text-shadow:0 2px 14px #000}
      .scene-S01 .s01-solid-card{position:absolute;z-index:2;transform:translateX(-50%);min-width:0;padding:.16em .42em .14em;border-left:2px solid currentColor;background:linear-gradient(90deg,#050b0ee0,#050b0e66);text-align:center;white-space:nowrap;font:500 clamp(7px,.5vw,10px)/1.35 'IBM Plex Mono',monospace;letter-spacing:.16em;color:#dbe3da;text-shadow:0 2px 12px #000}
      .scene-S01 .s01-solid-card .name{font-weight:500;letter-spacing:.16em}
      .scene-S01 .s01-ledger{position:absolute;z-index:2;width:clamp(270px,24vw,460px);padding:.55em .8em .58em;background:linear-gradient(90deg,#050b0ee8,#050b0e66);border-left:1px solid #8dbeb677;border-top:1px solid #8dbeb622;color:#c7d6ce;font:400 clamp(7px,.52vw,10px)/1.45 'IBM Plex Mono',monospace;letter-spacing:.06em;text-shadow:0 1px 10px #000;white-space:nowrap}
      .scene-S01 .s01-ledger-head{display:flex;justify-content:space-between;gap:.8em;padding-bottom:.24em;margin-bottom:.2em;border-bottom:1px solid #8dbeb633;color:#e7d4ad;font-weight:500;letter-spacing:.14em}
      .scene-S01 .s01-ledger-row{padding:.09em 0}
      .scene-S01 .s01-ledger-line{display:flex;align-items:baseline;gap:.5em}
      .scene-S01 .s01-ledger-swatch{width:.55em;height:.55em;flex:0 0 auto;border-radius:50%;box-shadow:0 0 .55em currentColor}
      .scene-S01 .s01-ledger-name{color:#dbe3da;letter-spacing:.09em}
      .scene-S01 .s01-ledger-counts{margin-left:auto;color:#9fc2b5;font-variant-numeric:tabular-nums;letter-spacing:.02em}
      .scene-S01 .s01-ledger-euler{padding-left:1.15em;color:#e7d4ad;font-variant-numeric:tabular-nums;letter-spacing:.02em}
      .scene-S01 .s01-ledger-total{display:flex;justify-content:space-between;gap:.8em;margin-top:.26em;padding-top:.22em;border-top:1px solid #8dbeb633;color:#ffe0a8;font-variant-numeric:tabular-nums;letter-spacing:.07em}
      .scene-S01 .s01-leader-svg{position:absolute;inset:0;z-index:1;width:100%;height:100%;overflow:visible;pointer-events:none}
      .scene-S01 .s01-leader{fill:none;stroke-width:1.15;stroke-linecap:round;stroke-linejoin:round}
      .scene-S01 .s01-leader-dot{stroke:none}
      .scene-S01 .s01-formula{position:absolute;color:#e8e5d8;font-family:'IBM Plex Serif',serif;text-shadow:0 2px 18px #000;background:rgba(4,8,11,.66);padding:2px 9px;border-left:1px solid #e8ba7266}
      .scene-S01 .s01-readout{position:absolute;color:#d8e7dc;font:400 clamp(10px,.76vw,15px)/1.65 'IBM Plex Mono',monospace;letter-spacing:.05em;white-space:pre-line;text-shadow:0 0 18px #7fffd122}
      .scene-S01 .s01-readout strong{font-weight:500;color:#ffe0a8}
      .scene-S01 .s01-telemetry{position:absolute;z-index:3;padding-left:.9em;border-left:1px solid #88bdae44;color:#91b7aa;font:400 clamp(8px,.52vw,11px)/1.7 'IBM Plex Mono',monospace;letter-spacing:.1em;white-space:pre-line;text-shadow:0 0 14px #7fffd116}
      .scene-S01 .s01-telemetry strong{font-weight:500;color:#e7d4ad}
    `;
    this.overlay.append(style);
  }

  private buildLights() {
    this.scene.fog = new THREE.Fog(0x03090c, 13, 34);
    this.root.add(new THREE.HemisphereLight(0xb8d8ce, 0x071317, 1.35));
    const key = new THREE.DirectionalLight(0xffd3a8, 3.2);
    key.position.set(-4.5, 6.5, 10.5);
    this.root.add(key);
    const fill = new THREE.DirectionalLight(0x5aa9ba, 1.15);
    fill.position.set(6, -4, 9);
    this.root.add(fill);
    const rim = new THREE.PointLight(0x4fd0d8, 18, 28, 2);
    rim.position.set(7, 2.5, 6);
    this.root.add(rim);
    const copper = new THREE.PointLight(0xff6a2a, 6, 18, 2);
    copper.position.set(-6, 3, 4.5);
    this.root.add(copper);
    this.root.add(this.board, this.solidStage, this.weightStage);
  }

  private buildComponents() {
    const chip = new THREE.MeshStandardMaterial({ color: 0x090f13, metalness: 0.18, roughness: 0.52, transparent: true });
    const metal = new THREE.MeshStandardMaterial({ color: 0x8ba59e, metalness: 0.78, roughness: 0.27, transparent: true });
    const ceramic = new THREE.MeshStandardMaterial({ color: 0xb98b58, metalness: 0.08, roughness: 0.58, transparent: true });
    const band = new THREE.MeshStandardMaterial({ color: 0x311a13, metalness: 0.12, roughness: 0.48, transparent: true });
    this.solderMaterial = new THREE.MeshStandardMaterial({ color: 0xc5d3c9, metalness: 0.86, roughness: 0.24, transparent: true });
    this.boardMaterials.push(chip, metal, ceramic, band, this.solderMaterial);
    const box = (group: THREE.Group, size: [number, number, number], at: [number, number, number], material: THREE.Material) => {
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), material);
      mesh.position.set(...at);
      group.add(mesh);
      return mesh;
    };

    const microcontroller = new THREE.Group();
    box(microcontroller, [1.54, 1.54, 0.06], [0, 0, 0.03], ceramic);
    box(microcontroller, [1.42, 1.42, 0.26], [0, 0, 0.19], chip);
    box(microcontroller, [0.76, 0.76, 0.035], [0, 0, 0.338], chip);
    const pins = new THREE.InstancedMesh(new THREE.BoxGeometry(0.055, 0.24, 0.035), this.solderMaterial, 28);
    let pin = 0;
    for (let i = 0; i < 7; i++) {
      const p = -0.54 + i * 0.18;
      for (const side of [-1, 1]) {
        this.dummy.position.set(p, side * 0.81, 0.08);
        this.dummy.rotation.set(0, 0, 0);
        this.dummy.scale.set(1, 1, 1);
        this.dummy.updateMatrix();
        pins.setMatrixAt(pin++, this.dummy.matrix);
        this.dummy.position.set(side * 0.81, p, 0.08);
        this.dummy.rotation.set(0, 0, Math.PI / 2);
        this.dummy.updateMatrix();
        pins.setMatrixAt(pin++, this.dummy.matrix);
      }
    }
    microcontroller.add(pins);
    const notch = new THREE.Mesh(new THREE.CircleGeometry(0.095, 20), this.darkCopperMaterial);
    notch.position.set(0, 0.61, 0.323);
    microcontroller.add(notch);
    const balls = new THREE.InstancedMesh(new THREE.SphereGeometry(0.042, 8, 6), this.solderMaterial, 8);
    let ball = 0;
    for (const x of [-0.64, 0.64]) for (const y of [-0.64, 0.64]) {
      this.dummy.position.set(x, y, 0.018);
      this.dummy.rotation.set(0, 0, 0);
      this.dummy.scale.set(1, 1, 0.55);
      this.dummy.updateMatrix();
      balls.setMatrixAt(ball++, this.dummy.matrix);
    }
    microcontroller.add(balls);

    const capacitor = new THREE.Group();
    const can = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.2, 0.54, 28), metal);
    can.rotation.x = Math.PI / 2;
    can.position.z = 0.31;
    capacitor.add(can);
    const capTop = new THREE.Mesh(new THREE.CircleGeometry(0.178, 28), chip);
    capTop.position.z = 0.585;
    capacitor.add(capTop);
    box(capacitor, [0.23, 0.018, 0.008], [0, 0, 0.591], metal);
    box(capacitor, [0.018, 0.23, 0.008], [0, 0, 0.591], metal);

    const resistor = new THREE.Group();
    resistor.rotation.z = Math.PI / 4;
    box(resistor, [0.66, 0.22, 0.22], [0, 0, 0.16], ceramic);
    for (let i = 0; i < 4; i++) box(resistor, [0.035, 0.225, 0.228], [-0.2 + i * 0.13, 0, 0.16], band);
    box(resistor, [0.18, 0.035, 0.035], [-0.4, 0, 0.09], this.solderMaterial);
    box(resistor, [0.18, 0.035, 0.035], [0.4, 0, 0.09], this.solderMaterial);

    const crystal = new THREE.Group();
    box(crystal, [0.76, 0.34, 0.26], [0, 0, 0.2], metal);
    box(crystal, [0.18, 0.04, 0.04], [-0.45, 0, 0.08], this.solderMaterial);
    box(crystal, [0.18, 0.04, 0.04], [0.45, 0, 0.08], this.solderMaterial);

    const connector = new THREE.Group();
    box(connector, [0.92, 0.46, 0.42], [0, 0, 0.25], chip);
    box(connector, [0.68, 0.25, 0.05], [0, 0, 0.475], metal);
    box(connector, [0.56, 0.14, 0.02], [0, 0, 0.507], this.darkCopperMaterial);
    for (let i = 0; i < 6; i++) box(connector, [0.035, 0.19, 0.035], [-0.25 + i * 0.1, -0.31, 0.1], this.solderMaterial);

    const groups = [microcontroller, capacitor, resistor, crystal, connector];
    const bases = [
      new THREE.Vector3(0, 0, 0.01), new THREE.Vector3(2.25, 1.45, 0.01),
      new THREE.Vector3(-2.35, -1.35, 0.01), new THREE.Vector3(2.55, -1.7, 0.01),
      new THREE.Vector3(-2.7, 1.75, 0.01),
    ];
    const window = Math.max(0.5, this.timing.creation - this.timing.pieces);
    groups.forEach((group, i) => {
      group.position.copy(bases[i]);
      group.visible = false;
      this.board.add(group);
      this.components.push({
        group,
        base: bases[i],
        start: this.timing.pieces + window * (0.08 + i * 0.17),
        duration: Math.min(0.82, window * 0.42),
        spin: (i % 2 === 0 ? -1 : 1) * 0.22,
      });
    });
  }

  private buildSolids() {
    const geometry = new THREE.CylinderGeometry(1, 1, 1, 7, 1, false);
    const vertexGeometry = new THREE.IcosahedronGeometry(1, 0);
    const definitions = platonicSolids();
    const spacing = 2.05;
    this.solidOrbit = new OrbitalRig(this.scene, { radius: 3.55, color: 0x527d73, packets: 15 });
    this.solidStage.add(this.solidOrbit.group);
    this.solidOrbit.group.position.set(0, 0.55, 0.72);
    this.solidOrbit.setOpacity(0);
    this.addDisposer(() => this.solidOrbit.dispose());
    definitions.forEach((definition, index) => {
      const group = new THREE.Group();
      group.position.set((index - 2) * spacing, 0.55 + Math.abs(index - 2) * 0.035, 1.05 + SOLID_DEPTH[index]);
      const positions: number[] = [];
      const normals: number[] = [];
      const faceIds: number[] = [];
      definition.faces.forEach((face, faceIndex) => {
        const centroid = face.reduce((sum, vi) => sum.add(definition.vertices[vi]), new THREE.Vector3()).divideScalar(face.length);
        for (let i = 0; i < face.length; i++) {
          const a = centroid.clone().multiplyScalar(0.72);
          const b = definition.vertices[face[i]].clone().multiplyScalar(0.72);
          const c = definition.vertices[face[(i + 1) % face.length]].clone().multiplyScalar(0.72);
          const normal = cross(sub(b, a), sub(c, a)).normalize();
          for (const vertex of [a, b, c]) {
            positions.push(vertex.x, vertex.y, vertex.z);
            normals.push(normal.x, normal.y, normal.z);
            faceIds.push(faceIndex);
          }
        }
      });
      const faceGeometry = new THREE.BufferGeometry();
      faceGeometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      faceGeometry.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
      faceGeometry.setAttribute('aFace', new THREE.Float32BufferAttribute(faceIds, 1));
      const color = new THREE.Color(definition.color);
      const faceMaterial = new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
        uniforms: {
          uColor: { value: color },
          uAccent: { value: color.clone().lerp(new THREE.Color(0xffffff), 0.42) },
          uFaces: { value: 0 },
          uOpacity: { value: 1 },
        },
        vertexShader: `
          attribute float aFace;
          varying float vFace;
          varying vec3 vNormal;
          varying vec3 vView;
          void main(){
            vFace = aFace;
            vec4 mv = modelViewMatrix * vec4(position,1.0);
            vView = -mv.xyz;
            vNormal = normalize(normalMatrix * normal);
            gl_Position = projectionMatrix * mv;
          }
        `,
        fragmentShader: `
          uniform vec3 uColor;
          uniform vec3 uAccent;
          uniform float uFaces;
          uniform float uOpacity;
          varying float vFace;
          varying vec3 vNormal;
          varying vec3 vView;
          void main(){
            float reveal = clamp((uFaces-vFace)*1.7,0.0,1.0);
            if(reveal < .008) discard;
            vec3 n = normalize(vNormal);
            vec3 viewDir = normalize(vView);
            float fresnel = pow(1.0-abs(dot(n,viewDir)),2.2);
            float light = .38 + .62*abs(dot(n,normalize(vec3(-.45,.7,1.0))));
            vec3 c = mix(uColor,uAccent,fresnel*.68)*light + uAccent*reveal*.045;
            float alpha = uOpacity*reveal*(.24+.48*fresnel+.12*light);
            gl_FragColor = vec4(c,alpha);
          }
        `,
      });
      const faces = new THREE.Mesh(faceGeometry, faceMaterial);
      faces.renderOrder = 1;
      const edgeMaterial = new THREE.MeshStandardMaterial({
        color: definition.color, emissive: definition.color, emissiveIntensity: 0.17,
        metalness: 0.35, roughness: 0.31, transparent: true,
      });
      const edgeMesh = new THREE.InstancedMesh(geometry, edgeMaterial, definition.edges.length);
      edgeMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      edgeMesh.frustumCulled = false;
      edgeMesh.renderOrder = 2;
      const vertexMesh = new THREE.InstancedMesh(
        vertexGeometry,
        new THREE.MeshBasicMaterial({ color: 0xf1ecdc, transparent: true }),
        definition.vertices.length,
      );
      vertexMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      vertexMesh.frustumCulled = false;
      vertexMesh.renderOrder = 3;
      group.add(faces, edgeMesh, vertexMesh);
      this.solidStage.add(group);
      const card = this.label(definition.short, 0, 0, 's01-solid-card');
      card.style.color = definition.color;
      const window = Math.max(0.001, this.timing.parameters - this.timing.creation);
      const lead = window * 0.02;
      const duration = Math.min(0.34, window * 0.14);
      const stagger = (window * 0.82 - lead - duration) / Math.max(1, definitions.length - 1);
      this.solids.push({
        definition,
        group,
        edgeMesh,
        vertexMesh,
        faceMaterial,
        card,
        start: Math.min(this.timing.parameters - duration, this.timing.creation + lead + index * stagger),
        duration,
        lastCounts: '',
      });
    });
  }

  private buildWeights() {
    const rng = mulberry32(0x484549);
    this.sampleValues = new Float32Array(SAMPLE_COUNT);
    this.sumCheckpoints = [0];
    this.squareSumCheckpoints = [0];
    let sum = 0;
    let squareSum = 0;
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < SAMPLE_COUNT; i++) {
      const value = gaussian(rng) * HE_SIGMA;
      this.sampleValues[i] = value;
      sum += value;
      squareSum += value * value;
      min = Math.min(min, value);
      max = Math.max(max, value);
      if ((i + 1) % HISTOGRAM_STEP === 0 || i + 1 === SAMPLE_COUNT) {
        this.sumCheckpoints.push(sum);
        this.squareSumCheckpoints.push(squareSum);
      }
    }
    const padding = (max - min) * 0.035;
    this.sampleMin = min - padding;
    this.sampleMax = max + padding;
    const range = this.sampleMax - this.sampleMin;
    const bins = new Uint32Array(HISTOGRAM_BINS);
    this.histogramCheckpoints.push(bins.slice());
    for (let i = 0; i < SAMPLE_COUNT; i++) {
      const bin = Math.min(HISTOGRAM_BINS - 1, Math.max(0, Math.floor((this.sampleValues[i] - this.sampleMin) / range * HISTOGRAM_BINS)));
      bins[bin]++;
      if ((i + 1) % HISTOGRAM_STEP === 0 || i + 1 === SAMPLE_COUNT) this.histogramCheckpoints.push(bins.slice());
    }

    this.sampleTexture = new THREE.DataTexture(
      this.sampleValues, SAMPLE_SIDE, SAMPLE_SIDE, THREE.RedFormat, THREE.FloatType,
    );
    this.sampleTexture.minFilter = THREE.NearestFilter;
    this.sampleTexture.magFilter = THREE.NearestFilter;
    this.sampleTexture.generateMipmaps = false;
    this.sampleTexture.needsUpdate = true;

    this.matrixBackdropMaterial = new THREE.MeshBasicMaterial({
      color: 0x071015, transparent: true, opacity: 0.93, depthWrite: false,
    });
    const matrixBackdrop = new THREE.Mesh(new THREE.PlaneGeometry(5.18, 5.18), this.matrixBackdropMaterial);
    matrixBackdrop.position.z = -0.025;
    this.matrixGroup.add(matrixBackdrop);
    this.matrixSlabMaterial = new THREE.MeshStandardMaterial({
      color: 0x0b1b20, metalness: 0.58, roughness: 0.36, transparent: true, opacity: 0, depthWrite: false,
    });
    const matrixSlab = new THREE.Mesh(new THREE.BoxGeometry(5.34, 5.34, 0.18), this.matrixSlabMaterial);
    matrixSlab.position.z = -0.13;
    matrixSlab.renderOrder = -2;
    this.matrixGroup.add(matrixSlab);
    this.matrixFrame = new HoloFrame(this.scene, 5.5, 5.5, '#6f9f91');
    this.matrixGroup.add(this.matrixFrame.group);
    this.matrixFrame.group.position.z = 0.002;
    this.matrixFrame.setOpacity(0);
    this.addDisposer(() => this.matrixFrame.dispose());
    const borderPoints = [
      new THREE.Vector3(-2.59, -2.59, 0), new THREE.Vector3(2.59, -2.59, 0),
      new THREE.Vector3(2.59, 2.59, 0), new THREE.Vector3(-2.59, 2.59, 0),
      new THREE.Vector3(-2.59, -2.59, 0),
    ];
    this.matrixBorderMaterial = new THREE.LineBasicMaterial({ color: 0x70998f, transparent: true, opacity: 0.52 });
    this.matrixGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(borderPoints), this.matrixBorderMaterial));
    this.matrixMaterial = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: {
        uWeights: { value: this.sampleTexture },
        uSigma: { value: HE_SIGMA },
        uCount: { value: 0 },
        uPreview: { value: 0 },
        uOpacity: { value: 0 },
        uTime: { value: 0 },
        uSelectedRow: { value: 32 },
      },
      vertexShader: `
        varying vec2 vUv;
        void main(){
          vUv = uv;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0);
        }
      `,
      fragmentShader: `
        uniform sampler2D uWeights;
        uniform float uSigma;
        uniform float uCount;
        uniform float uPreview;
        uniform float uOpacity;
        uniform float uTime;
        uniform float uSelectedRow;
        varying vec2 vUv;
        void main(){
          const float BLOCK = 8.0;
          vec2 cell = floor(vUv*512.0);
          vec2 block = floor(cell/BLOCK);
          vec2 local = fract(cell/BLOCK);
          float first = block.y*4096.0 + block.x*BLOCK;
          float visible = 0.0;
          if (uPreview > 0.0) visible = step(first/262144.0,uPreview);
          if (uCount > 0.0) visible = max(visible,step(first,uCount-1.0));
          float acc = 0.0;
          for (int dx=0; dx<4; dx++) {
            for (int dy=0; dy<4; dy++) {
              vec2 sampleCell = block*BLOCK + vec2(float(dx)*2.0+1.0,float(dy)*2.0+1.0);
              acc += texture2D(uWeights,(sampleCell+0.5)/512.0).r;
            }
          }
          float z = (acc/16.0)*4.0/uSigma;
          float magnitude = clamp(abs(z)/2.4,0.0,1.0);
          vec3 negative = vec3(.10,.40,.66);
          vec3 positive = vec3(1.0,.58,.23);
          vec3 valueColor = mix(negative,positive,smoothstep(-2.4,2.4,z));
          vec3 color = mix(vec3(.012,.028,.034),valueColor*(.10+.60*magnitude),visible);
          // Macro-cell gutters and value bars make the field read as sampled data.
          float edge = min(min(local.x,1.0-local.x),min(local.y,1.0-local.y));
          float gutter = smoothstep(0.0,0.11,edge);
          color *= mix(0.20,1.0,gutter);
          float barHeight = 0.10+0.24*magnitude;
          float barWidth = 0.18+0.56*magnitude;
          float bar = step(abs(local.y-0.5),barHeight*0.5)*step(abs(local.x-0.5),barWidth*0.5);
          color += mix(negative,positive,step(0.0,z))*(bar*visible)*(.10+.22*magnitude);
          // Moving selected macro row and scan column.
          float selected = 1.0-step(1.0,abs(block.y-uSelectedRow));
          color += vec3(.30,.22,.06)*selected*.5;
          float scanColumn = mod(floor(uTime*5.0),64.0);
          float columnDistance = abs(block.x-scanColumn);
          columnDistance = min(columnDistance,64.0-columnDistance);
          color += vec3(.24,.78,.58)*exp(-columnDistance*.55)*visible*.16;
          float activeFill = max(uPreview,step(0.5,uCount));
          float frontRow = uCount > 0.0 ? uCount/512.0 : uPreview*512.0;
          float front = exp(-abs(cell.y-frontRow)*.10)*activeFill*step(frontRow,511.5);
          color += vec3(.55,1.0,.78)*front*visible*.18;
          gl_FragColor = vec4(color,uOpacity*visible);
        }
      `,
    });
    const matrix = new THREE.Mesh(new THREE.PlaneGeometry(5.12, 5.12), this.matrixMaterial);
    matrix.position.z = 0.012;
    this.matrixGroup.add(matrix);
    this.matrixGroup.position.set(-1.62, 0.3, 1.38);
    this.weightStage.add(this.matrixGroup);

    const fanPositions: number[] = [];
    const fanColors: number[] = [];
    const nodePositions: number[] = [];
    const negativeColor = new THREE.Color(0x467fa8);
    const positiveColor = new THREE.Color(0xe3a15c);
    const output = new THREE.Vector3(-4.03, 0.3, 1.43);
    for (let i = 0; i < N_IN; i++) {
      const y = -2.42 + i / (N_IN - 1) * 4.84;
      fanPositions.push(-5.72, y, 1.43, output.x, output.y, output.z);
      nodePositions.push(-5.72, y, 1.43);
      const weight = this.sampleValues[256 * N_IN + i] / HE_SIGMA;
      const color = (weight < 0 ? negativeColor : positiveColor).clone().multiplyScalar(0.2 + Math.min(1, Math.abs(weight) / 3) * 0.8);
      fanColors.push(color.r, color.g, color.b, color.r, color.g, color.b);
    }
    const fanGeometry = new THREE.BufferGeometry();
    fanGeometry.setAttribute('position', new THREE.Float32BufferAttribute(fanPositions, 3));
    fanGeometry.setAttribute('color', new THREE.Float32BufferAttribute(fanColors, 3));
    this.fanInMaterial = new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.fanInGroup.add(new THREE.LineSegments(fanGeometry, this.fanInMaterial));
    const nodeGeometry = new THREE.BufferGeometry();
    nodeGeometry.setAttribute('position', new THREE.Float32BufferAttribute(nodePositions, 3));
    this.fanNodeMaterial = new THREE.PointsMaterial({
      color: 0x8bc5b5, size: 0.027, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.fanInGroup.add(new THREE.Points(nodeGeometry, this.fanNodeMaterial));
    this.outputRingMaterial = new THREE.MeshBasicMaterial({ color: 0xffd28b, transparent: true, opacity: 0, side: THREE.DoubleSide });
    const outputRing = new THREE.Mesh(
      new THREE.RingGeometry(0.055, 0.088, 24),
      this.outputRingMaterial,
    );
    outputRing.position.copy(output);
    this.fanInGroup.add(outputRing);
    this.weightStage.add(this.fanInGroup);

    this.histogramBackdropMaterial = new THREE.MeshBasicMaterial({
      color: 0x071015, transparent: true, opacity: 0.93, depthWrite: false,
    });
    const histogramBackdrop = new THREE.Mesh(new THREE.PlaneGeometry(4.72, 3.78), this.histogramBackdropMaterial);
    histogramBackdrop.position.z = -0.03;
    this.histogramGroup.add(histogramBackdrop);
    this.histogramSlabMaterial = new THREE.MeshStandardMaterial({
      color: 0x0b1b20, metalness: 0.58, roughness: 0.36, transparent: true, opacity: 0, depthWrite: false,
    });
    const histogramSlab = new THREE.Mesh(new THREE.BoxGeometry(4.84, 3.9, 0.16), this.histogramSlabMaterial);
    histogramSlab.position.z = -0.115;
    histogramSlab.renderOrder = -2;
    this.histogramGroup.add(histogramSlab);
    this.histogramFrame = new HoloFrame(this.scene, 5.02, 4.08, '#6f9f91');
    this.histogramGroup.add(this.histogramFrame.group);
    this.histogramFrame.group.position.z = 0.002;
    this.histogramFrame.setOpacity(0);
    this.addDisposer(() => this.histogramFrame.dispose());
    const axisPoints = [
      new THREE.Vector3(-this.histogramWidth / 2 - 0.08, this.histogramBaseY, 0.105),
      new THREE.Vector3(this.histogramWidth / 2 + 0.08, this.histogramBaseY, 0.105),
      new THREE.Vector3(-this.histogramWidth / 2 - 0.08, this.histogramBaseY, 0.105),
      new THREE.Vector3(-this.histogramWidth / 2 - 0.08, this.histogramBaseY + this.histogramHeight + 0.08, 0.105),
    ];
    this.histogramAxisMaterial = new THREE.LineBasicMaterial({ color: 0x78998e, transparent: true, opacity: 0.55 });
    this.histogramGroup.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(axisPoints), this.histogramAxisMaterial));
    this.histogramMaterial = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.9 });
    this.histogramBars = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 0.11), this.histogramMaterial, HISTOGRAM_BINS);
    this.histogramBars.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.histogramBars.frustumCulled = false;
    for (let i = 0; i < HISTOGRAM_BINS; i++) {
      const x = this.sampleMin + (i + 0.5) / HISTOGRAM_BINS * range;
      const t = (x - this.sampleMin) / range;
      const color = new THREE.Color(0x497f9b).lerp(new THREE.Color(0xe5ab62), t);
      this.histogramBaseColors.push(color);
      this.histogramBars.setColorAt(i, color);
    }
    this.histogramGroup.add(this.histogramBars);
    const curvePoints: THREE.Vector3[] = [];
    const peak = 1 / (Math.sqrt(TAU) * HE_SIGMA);
    for (let i = 0; i <= 256; i++) {
      const x = this.sampleMin + i / 256 * range;
      const density = Math.exp(-0.5 * (x / HE_SIGMA) ** 2) / (Math.sqrt(TAU) * HE_SIGMA);
      curvePoints.push(new THREE.Vector3(
        (x - this.sampleMin) / range * this.histogramWidth - this.histogramWidth / 2,
        this.histogramBaseY + density / peak * this.histogramHeight,
        0.112,
      ));
    }
    this.histogramCurveMaterial = new THREE.LineBasicMaterial({ color: 0xffe1a6, transparent: true, opacity: 0.92 });
    this.histogramCurve = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(curvePoints),
      this.histogramCurveMaterial,
    );
    this.histogramGroup.add(this.histogramCurve);
    this.histogramGroup.position.set(2.55, 0.3, 1.4);
    this.weightStage.add(this.histogramGroup);
  }

  private sampleSummary(count: number): SampleSummary {
    const safeCount = Math.max(0, Math.min(SAMPLE_COUNT, Math.floor(count)));
    const checkpoint = Math.floor(safeCount / HISTOGRAM_STEP);
    const histogram = this.histogramCheckpoints[checkpoint].slice();
    let sum = this.sumCheckpoints[checkpoint];
    let squareSum = this.squareSumCheckpoints[checkpoint];
    const start = checkpoint * HISTOGRAM_STEP;
    const range = this.sampleMax - this.sampleMin;
    for (let i = start; i < safeCount; i++) {
      const value = this.sampleValues[i];
      sum += value;
      squareSum += value * value;
      const bin = Math.min(HISTOGRAM_BINS - 1, Math.max(0, Math.floor((value - this.sampleMin) / range * HISTOGRAM_BINS)));
      histogram[bin]++;
    }
    const mean = safeCount ? sum / safeCount : 0;
    const variance = safeCount ? Math.max(0, squareSum / safeCount - mean * mean) : 0;
    return { count: safeCount, mean, std: Math.sqrt(variance), histogram };
  }

  private buildOverlay() {
    this.stageWord = this.label('', 0.5, 0.12, 's01-stage');
    this.bootLog = this.terminal(['WORLD.EXECUTE / S01', 'BUS .............. IDLE'], 0.035, 0.085, 's01-boot-log');
    this.boardCaption = this.label('45° COPPER ROUTING / LIVE BUS', 0.035, 0.77, 's01-caption');
    this.objectCaption = this.label('FIVE EXACT PLATONIC SOLIDS / TOPOLOGY COUNTERS', 0.5, 0.19, 's01-caption');
    this.objectCaption.style.transform = 'translateX(-50%)';
    this.protectionCaption = this.label('PROTECTION RING / CLOSED', 0.5, 0.23, 's01-caption');
    this.protectionCaption.style.transform = 'translateX(-50%)';
    this.fanInCaption = this.label('512 INPUTS → 1 OUTPUT / ALL 512 WEIGHTS SHOWN', 0.32, 0.75, 's01-caption');
    this.matrixFormula = this.equation('y_j=\\sum_{i=1}^{512}w_{ji}x_i+b_j', 0.28, 0.22, true, 's01-formula');
    this.histogramFormula = this.equation('\\sigma^2=\\frac{2}{n_{in}}=\\frac{2}{512}=0.00390625', 0.61, 0.18, false, 's01-formula');
    this.countReadout = this.label('N = 262144 = 512²', 0.61, 0.67, 's01-readout');
    this.statsReadout = this.label('', 0.61, 0.735, 's01-readout');
    this.bootTelemetry = this.label('', 0.805, 0.085, 's01-telemetry');
    this.buildTopologyLedger();
    for (const el of [this.boardCaption, this.objectCaption, this.protectionCaption, this.fanInCaption, this.matrixFormula, this.histogramFormula, this.countReadout, this.statsReadout, this.bootTelemetry]) {
      setOpacity(el, 0);
    }
  }

  private buildTopologyLedger() {
    const svgNs = 'http://www.w3.org/2000/svg';
    const leaderSvg = document.createElementNS(svgNs, 'svg');
    leaderSvg.setAttribute('class', 's01-leader-svg');
    leaderSvg.setAttribute('aria-hidden', 'true');
    this.overlay.append(leaderSvg);
    const ledger = this.label('', 0.032, 0.59, 's01-ledger');
    ledger.style.overflow = 'hidden';
    const head = document.createElement('div');
    head.className = 's01-ledger-head';
    const headTitle = document.createElement('span');
    headTitle.textContent = 'TOPOLOGY LEDGER / LIVE';
    const headFormula = document.createElement('span');
    headFormula.textContent = 'χ = V − E + F';
    head.append(headTitle, headFormula);
    ledger.append(head);
    this.solids.forEach((solid) => {
      const row = document.createElement('div');
      row.className = 's01-ledger-row';
      const line = document.createElement('div');
      line.className = 's01-ledger-line';
      const swatch = document.createElement('i');
      swatch.className = 's01-ledger-swatch';
      swatch.style.color = solid.definition.color;
      swatch.style.background = solid.definition.color;
      const name = document.createElement('span');
      name.className = 's01-ledger-name';
      name.textContent = solid.definition.name;
      const counts = document.createElement('span');
      counts.className = 's01-ledger-counts';
      const euler = document.createElement('div');
      euler.className = 's01-ledger-euler';
      line.append(swatch, name, counts);
      row.append(line, euler);
      ledger.append(row);
      this.ledgerRows.push({ element: row, counts, euler });
      const path = document.createElementNS(svgNs, 'path');
      path.setAttribute('class', 's01-leader');
      path.setAttribute('stroke', solid.definition.color);
      path.style.display = 'none';
      leaderSvg.append(path);
      const dot = document.createElementNS(svgNs, 'circle');
      dot.setAttribute('class', 's01-leader-dot');
      dot.setAttribute('r', '2.1');
      dot.setAttribute('fill', solid.definition.color);
      dot.style.display = 'none';
      leaderSvg.append(dot);
      this.leaderPaths.push(path);
      this.leaderDots.push(dot);
    });
    const total = document.createElement('div');
    total.className = 's01-ledger-total';
    const totalLeft = document.createElement('span');
    totalLeft.textContent = 'Σ V 00 · E 00 · F 00';
    const totalRight = document.createElement('span');
    totalRight.textContent = 'χ 00';
    total.append(totalLeft, totalRight);
    ledger.append(total);
    this.ledger = ledger;
    this.ledgerTotalLeft = totalLeft;
    this.ledgerTotalRight = totalRight;
    setOpacity(ledger, 0);
  }

  private buildMotionAccents() {
    this.ambientParticles = new ParticleField(this.scene, {
      count: AMBIENT_PARTICLES,
      color: 0x77a99b,
      size: 0.026,
      bounds: new THREE.Vector3(10.5, 6.2, 4.6),
      speed: 0.18,
      opacity: 0.15,
      seed: 0x5101b007,
    });
    this.addDisposer(() => this.ambientParticles.dispose());
    this.depthGrid = new DepthGrid(this.scene, 30, '#31554f', -5.4);
    this.depthGrid.mesh.position.z = -1.5;
    this.depthGrid.setOpacity(0);
    this.addDisposer(() => this.depthGrid.dispose());
    this.motionHud = new MotionHud(this.overlay, {
      label: 'S01 / BUS TELEMETRY',
      code: 'HE / N(0, 2/512)',
      accent: '#83b6a5',
    });
    this.addDisposer(() => this.motionHud.dispose());
  }

  private buildBoard() {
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
    const boardGeometry = new THREE.ExtrudeGeometry(shape, {
      depth: 0.18, bevelEnabled: true, bevelSegments: 3, steps: 1, bevelSize: 0.07, bevelThickness: 0.055,
    });
    this.boardMaterial = new THREE.MeshStandardMaterial({
      color: 0x092321, metalness: 0.32, roughness: 0.58, transparent: true,
    });
    const board = new THREE.Mesh(boardGeometry, this.boardMaterial);
    board.position.z = -0.29;
    this.board.add(board);
    this.boardMaterials.push(this.boardMaterial);

    // Real edge-on layers: core, plated copper, solder mask and top copper.
    this.board.add(this.boardLayers);
    this.boardLayers.add(this.copperLayer, this.solderLayer);
    const addLayer = (depth: number, z: number, material: THREE.MeshStandardMaterial, parent = this.boardLayers) => {
      const geometry = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false, steps: 1, curveSegments: 12 });
      const mesh = new THREE.Mesh(geometry, material);
      mesh.position.z = z;
      parent.add(mesh);
      this.boardMaterials.push(material);
      return mesh;
    };
    addLayer(0.18, -0.58, new THREE.MeshStandardMaterial({
      color: 0x0a2a27, metalness: 0.2, roughness: 0.74, transparent: true,
    }));
    addLayer(0.02, -0.405, new THREE.MeshStandardMaterial({
      color: 0x955b30, emissive: 0x1f0c05, emissiveIntensity: 0.2, metalness: 0.74, roughness: 0.32, transparent: true,
    }), this.copperLayer);
    addLayer(0.04, -0.385, new THREE.MeshStandardMaterial({
      color: 0x103430, metalness: 0.34, roughness: 0.44, transparent: true,
    }), this.solderLayer);
    addLayer(0.016, -0.058, new THREE.MeshStandardMaterial({
      color: 0xae6833, emissive: 0x1d0b03, emissiveIntensity: 0.16, metalness: 0.7, roughness: 0.3, transparent: true,
    }), this.copperLayer);
    addLayer(0.006, -0.043, new THREE.MeshStandardMaterial({
      color: 0x0a3a34, emissive: 0x031512, emissiveIntensity: 0.42, metalness: 0.3, roughness: 0.5, transparent: true,
    }), this.solderLayer);

    const backdrop = new THREE.Mesh(
      new THREE.PlaneGeometry(80, 50),
      new THREE.MeshBasicMaterial({ color: 0x03070a }),
    );
    backdrop.position.z = -0.62;
    this.board.add(backdrop);

    const grid: number[] = [];
    for (let gx = -7; gx <= 7; gx += 0.5) grid.push(gx, -4, -0.035, gx, 4, -0.035);
    for (let gy = -4; gy <= 4; gy += 0.5) grid.push(-7, gy, -0.035, 7, gy, -0.035);
    const gridGeometry = new THREE.BufferGeometry();
    gridGeometry.setAttribute('position', new THREE.Float32BufferAttribute(grid, 3));
    const gridMaterial = new THREE.LineBasicMaterial({ color: 0x37625f, transparent: true, opacity: 0.17 });
    this.board.add(new THREE.LineSegments(gridGeometry, gridMaterial));
    this.boardMaterials.push(gridMaterial);

    const outline = [
      new THREE.Vector3(-7.34, -4.14, -0.02), new THREE.Vector3(7.34, -4.14, -0.02),
      new THREE.Vector3(7.34, 4.14, -0.02), new THREE.Vector3(-7.34, 4.14, -0.02),
      new THREE.Vector3(-7.34, -4.14, -0.02),
    ];
    const outlineMaterial = new THREE.LineBasicMaterial({ color: 0x81a79a, transparent: true, opacity: 0.28 });
    this.board.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(outline), outlineMaterial));
    this.boardMaterials.push(outlineMaterial);

    const rng = mulberry32(0xb007c0de);
    const traceTones = [
      0xd79a5a, 0xb56c33, 0xa35f2c, 0x9d5a2b, 0xc07d42, 0xc58a52,
    ];

    let segmentCount = 0;
    const segmentTones: THREE.Color[] = [];
    const routeWindow = Math.max(0.8, this.timing.power - this.timing.sectionStart);
    PCB_TRACE_ROUTES.forEach(([start, end], index) => {
      const planar = route45(start, end, rng);
      const points = planar.map(([px, py]) => new THREE.Vector3(px, py, 0.025));
      const lengths: number[] = [];
      const cumulative = [0];
      let total = 0;
      for (let i = 1; i < points.length; i++) {
        const d = points[i].distanceTo(points[i - 1]);
        lengths.push(d);
        total += d;
        cumulative.push(total);
        segmentCount++;
        segmentTones.push(new THREE.Color(traceTones[Math.floor(index / 2) % traceTones.length]));
      }
      const routeStart = this.timing.sectionStart + routeWindow * index / (PCB_TRACE_ROUTES.length * 1.45);
      const duration = Math.max(0.72, (this.timing.protection - routeStart) * 0.76);
      this.routes.push({ points, lengths, cumulative, total, start: routeStart, duration });
      for (const fraction of [0.34, 0.66]) {
        const distance = total * fraction;
        let segment = 0;
        while (segment < lengths.length - 1 && cumulative[segment + 1] < distance) segment++;
        const local = (distance - cumulative[segment]) / lengths[segment];
        const position = points[segment].clone().lerp(points[segment + 1], local);
        this.viaSites.push({ route: index, distance, position, pad: false });
      }
      this.viaSites.push({ route: index, distance: 0, position: points[0], pad: true });
      this.viaSites.push({ route: index, distance: total, position: points[points.length - 1], pad: true });
    });

    const segmentGeometry = new THREE.CylinderGeometry(1, 1, 1, 6, 1, false);
    this.traceMaterial = new THREE.MeshStandardMaterial({
      color: 0xffffff, emissive: 0x331405, emissiveIntensity: 0.16, metalness: 0.64, roughness: 0.34,
    });
    this.traceGlowMaterial = new THREE.MeshBasicMaterial({
      color: 0xff8a3c, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.traceMesh = new THREE.InstancedMesh(segmentGeometry, this.traceMaterial, segmentCount);
    this.traceGlowMesh = new THREE.InstancedMesh(segmentGeometry, this.traceGlowMaterial, segmentCount);
    segmentTones.forEach((tone, index) => this.traceMesh.setColorAt(index, tone));
    if (this.traceMesh.instanceColor) this.traceMesh.instanceColor.needsUpdate = true;
    this.traceMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.traceGlowMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.traceMesh.frustumCulled = false;
    this.traceGlowMesh.frustumCulled = false;
    this.board.add(this.traceMesh, this.traceGlowMesh);

    this.copperMaterial = new THREE.MeshStandardMaterial({
      color: 0xc98a4d, emissive: 0x2a1205, emissiveIntensity: 0.16, metalness: 0.6, roughness: 0.34, transparent: true,
    });
    this.boardMaterials.push(this.copperMaterial);
    this.darkCopperMaterial = new THREE.MeshBasicMaterial({ color: 0x02090b });
    const vias = this.viaSites.filter(v => !v.pad);
    const pads = this.viaSites.filter(v => v.pad);
    this.viaMesh = new THREE.InstancedMesh(new THREE.TorusGeometry(0.03, 0.007, 5, 14), this.copperMaterial, vias.length);
    this.viaHoleMesh = new THREE.InstancedMesh(new THREE.CircleGeometry(0.019, 14), this.darkCopperMaterial, vias.length);
    this.viaBarrelMesh = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.021, 0.021, 0.09, 10), this.copperMaterial, vias.length);
    this.padMesh = new THREE.InstancedMesh(new THREE.RingGeometry(0.056, PAD_RADIUS, 8), this.copperMaterial, pads.length);
    this.padFillMesh = new THREE.InstancedMesh(new THREE.CircleGeometry(0.052, 8), this.darkCopperMaterial, pads.length);
    this.solderMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(0.058, 10, 6), this.solderMaterial, pads.length);
    for (const mesh of [this.viaMesh, this.viaHoleMesh, this.padMesh, this.padFillMesh, this.viaBarrelMesh, this.solderMesh]) {
      mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      mesh.frustumCulled = false;
    }
    this.board.add(this.viaMesh, this.viaHoleMesh, this.padMesh, this.padFillMesh);
    this.copperLayer.add(this.viaBarrelMesh);
    this.solderLayer.add(this.solderMesh);

    const ringPoints = Array.from({ length: 181 }, (_, i) => {
      const angle = i / 180 * TAU;
      return new THREE.Vector3(Math.cos(angle) * 1.12, Math.sin(angle) * 1.12, 0.24);
    });
    const ringGeometry = new THREE.BufferGeometry().setFromPoints(ringPoints);
    const ringMaterial = new THREE.LineBasicMaterial({ color: 0xf0bd70, transparent: true, opacity: 0.9 });
    const ringGlowMaterial = new THREE.LineBasicMaterial({
      color: 0xff9a48, transparent: true, opacity: 0.22, blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.protectionLine = new THREE.Line(ringGeometry, ringMaterial);
    this.protectionGlow = new THREE.Line(ringGeometry, ringGlowMaterial);
    this.protectionLine.geometry.setDrawRange(0, 0);
    this.board.add(this.protectionLine, this.protectionGlow);

    this.cursor = new THREE.Mesh(
      new THREE.PlaneGeometry(0.14, 0.14),
      new THREE.MeshBasicMaterial({ color: 0xbcebd6, transparent: true, opacity: 0.9 }),
    );
    this.cursor.position.set(0, 0, 0.5);
    this.board.add(this.cursor);

    this.pulseGeometry = new THREE.BufferGeometry();
    this.pulseGeometry.setAttribute('position', new THREE.BufferAttribute(this.pulsePositions, 3).setUsage(THREE.DynamicDrawUsage));
    this.pulseGeometry.setAttribute('aStrength', new THREE.BufferAttribute(this.pulseStrengths, 1).setUsage(THREE.DynamicDrawUsage));
    this.pulseMaterial = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: { uPixelRatio: { value: 1 }, uOpacity: { value: 0 } },
      vertexShader: `
        uniform float uPixelRatio;
        attribute float aStrength;
        varying float vFade;
        varying float vStrength;
        void main(){
          vec4 mv = modelViewMatrix * vec4(position,1.0);
          gl_Position = projectionMatrix * mv;
          float size = mix(.58,1.0,aStrength);
          gl_PointSize = clamp(1.15 * size * uPixelRatio * 260.0 / max(1.0,-mv.z),2.0,42.0);
          vFade = position.z < -50.0 ? 0.0 : 1.0;
          vStrength = aStrength;
        }
      `,
      fragmentShader: `
        uniform float uOpacity;
        varying float vFade;
        varying float vStrength;
        void main(){
          vec2 p = gl_PointCoord - .5;
          float d = length(p);
          float glow = exp(-d*d*24.0);
          float core = 1.0-smoothstep(0.0,.16,d);
          vec3 c = mix(vec3(1.0,.32,.055),vec3(1.0,.95,.72),core*(.42+.58*vStrength));
          float alpha = (glow*.7+core)*uOpacity*vFade*vStrength;
          gl_FragColor = vec4(c,alpha);
        }
      `,
    });
    this.pulsePoints = new THREE.Points(this.pulseGeometry, this.pulseMaterial);
    this.pulsePoints.frustumCulled = false;
    this.board.add(this.pulsePoints);

    const beamGeometry = new THREE.CylinderGeometry(1, 1, 1, 6, 1, true);
    beamGeometry.translate(0, 0.5, 0);
    beamGeometry.setAttribute('aPulseStrength', new THREE.InstancedBufferAttribute(this.pulseBeamStrengths, 1));
    this.pulseBeamMaterial = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      uniforms: { uOpacity: { value: 0 } },
      vertexShader: `
        attribute float aPulseStrength;
        varying float vHeight;
        varying float vStrength;
        void main(){
          vHeight = uv.y;
          vStrength = aPulseStrength;
          gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position,1.0);
        }
      `,
      fragmentShader: `
        uniform float uOpacity;
        varying float vHeight;
        varying float vStrength;
        void main(){
          float fade = pow(max(0.0,1.0-vHeight),1.7);
          vec3 c = mix(vec3(1.0,.28,.04),vec3(.65,1.0,.84),vHeight);
          gl_FragColor = vec4(c,fade*vStrength*uOpacity*.24);
        }
      `,
    });
    this.pulseBeamMesh = new THREE.InstancedMesh(beamGeometry, this.pulseBeamMaterial, PULSE_ROUTE_CAPACITY);
    this.pulseBeamMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.pulseBeamMesh.frustumCulled = false;
    this.pulseBeamMesh.renderOrder = 4;
    for (let i = 0; i < PULSE_ROUTE_CAPACITY; i++) this.pulseBeamMesh.setMatrixAt(i, this.hiddenMatrix);
    this.board.add(this.pulseBeamMesh);
  }

  private buildSilkscreen() {
    const texture = this.canvasTexture(1024, 576, (c) => {
      const px = (x: number) => (x + 7.5) / 15 * 1024;
      const py = (y: number) => (4.3 - y) / 8.6 * 576;
      c.clearRect(0, 0, 1024, 576);
      // Faint soldermask hatch so the mask surface is not a flat fill.
      c.save();
      c.strokeStyle = 'rgba(126,172,158,0.05)';
      c.lineWidth = 1;
      for (let i = -1024; i < 1024; i += 26) {
        c.beginPath();
        c.moveTo(i, 0);
        c.lineTo(i + 576, 576);
        c.stroke();
      }
      c.restore();
      const silk = 'rgba(206,224,212,0.52)';
      c.strokeStyle = silk;
      c.fillStyle = silk;
      c.lineWidth = 1.2;
      // Board border and fiducials.
      c.strokeRect(px(-7.27), py(4.07), (14.54 / 15) * 1024, (8.14 / 8.6) * 576);
      for (const [fx, fy] of [[-6.9, 3.7], [6.9, 3.7], [-6.9, -3.7], [6.9, -3.7]] as const) {
        c.beginPath();
        c.arc(px(fx), py(fy), 7, 0, TAU);
        c.stroke();
        c.beginPath();
        c.arc(px(fx), py(fy), 2.2, 0, TAU);
        c.fill();
      }
      // Protection keep-out ring.
      c.save();
      c.setLineDash([5, 7]);
      c.strokeStyle = 'rgba(198,156,88,0.28)';
      c.beginPath();
      c.arc(px(0), py(0), 1.12 * 68.27, 0, TAU);
      c.stroke();
      c.restore();
      const silkText = (text: string, x: number, y: number, size = 10, align: CanvasTextAlign = 'center') => {
        c.save();
        c.fillStyle = 'rgba(206,224,212,0.56)';
        c.font = `600 ${size}px "IBM Plex Mono", monospace`;
        c.textAlign = align;
        c.textBaseline = 'middle';
        c.fillText(text, x, y);
        c.restore();
      };
      const outlineRect = (x: number, y: number, w: number, h: number) => {
        c.strokeRect(px(x) - w * 68.27 * 0.5, py(y) - h * 66.98 * 0.5, w * 68.27, h * 66.98);
      };
      c.lineWidth = 1;
      outlineRect(0, 0, 1.78, 1.78);
      silkText('U1', px(0), py(-1.03), 11);
      outlineRect(2.25, 1.45, 0.78, 0.78);
      silkText('C1', px(2.25), py(0.94), 10);
      c.save();
      c.translate(px(-2.35), py(-1.35));
      c.rotate(-Math.PI / 4);
      c.strokeRect(-0.5 * 68.27, -0.26 * 66.98, 68.27, 0.52 * 66.98);
      c.restore();
      silkText('R1', px(-2.35), py(-0.95), 10);
      outlineRect(2.55, -1.7, 0.98, 0.52);
      silkText('Y1', px(2.55), py(-1.23), 10);
      outlineRect(-2.7, 1.75, 1.14, 0.66);
      silkText('J1', px(-2.7), py(1.25), 10);
      // Tiny dielectric/copper ID text and scale ticks.
      silkText('WORLD.EXECUTE / HG-MAIN-01', px(-7.05), py(-3.88), 10, 'left');
      silkText('REV.03  ·  45° ROUTING', px(7.05), py(-3.88), 9, 'right');
      silkText('N(0, 2/512)  ·  262144 SAMPLES', px(7.05), py(3.88), 9, 'right');
      c.strokeStyle = 'rgba(206,224,212,0.22)';
      for (let i = 0; i < 11; i++) {
        const x = -6.6 + i * 1.32;
        c.beginPath();
        c.moveTo(px(x), py(-4.02));
        c.lineTo(px(x), py(-4.02 + (i % 5 === 0 ? 0.14 : 0.07)));
        c.stroke();
      }
    });
    const material = new THREE.MeshBasicMaterial({
      map: texture, transparent: true, opacity: 0.95, depthWrite: false, depthTest: true, toneMapped: false,
    });
    const silk = new THREE.Mesh(new THREE.PlaneGeometry(14.7, 8.42), material);
    silk.position.z = 0.048;
    silk.renderOrder = 1;
    this.board.add(silk);
    this.boardMaterials.push(material);
  }

  private buildWaveform() {
    this.waveformGroup.position.set(4.42, 2.52, 0.052);
    this.waveformBackdropMaterial = new THREE.MeshBasicMaterial({
      color: 0x061217, transparent: true, opacity: 0, depthWrite: false,
    });
    const backdrop = new THREE.Mesh(new THREE.PlaneGeometry(3.18, 1.14), this.waveformBackdropMaterial);
    this.waveformGroup.add(backdrop);

    const framePoints = [
      new THREE.Vector3(-1.59, -0.57, 0.009), new THREE.Vector3(1.59, -0.57, 0.009),
      new THREE.Vector3(1.59, 0.57, 0.009), new THREE.Vector3(-1.59, 0.57, 0.009),
      new THREE.Vector3(-1.59, -0.57, 0.009),
    ];
    this.waveformFrameMaterial = new THREE.LineBasicMaterial({
      color: 0x8bb9aa, transparent: true, opacity: 0, depthWrite: false,
    });
    this.waveformGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(framePoints), this.waveformFrameMaterial));

    const grid: number[] = [];
    for (let i = 1; i < 8; i++) {
      const x = -1.59 + i / 8 * 3.18;
      grid.push(x, -0.57, 0.007, x, 0.57, 0.007);
    }
    for (let i = 1; i < 4; i++) {
      const y = -0.57 + i / 4 * 1.14;
      grid.push(-1.59, y, 0.007, 1.59, y, 0.007);
    }
    const gridGeometry = new THREE.BufferGeometry();
    gridGeometry.setAttribute('position', new THREE.Float32BufferAttribute(grid, 3));
    this.waveformGridMaterial = new THREE.LineBasicMaterial({
      color: 0x416d65, transparent: true, opacity: 0, depthWrite: false,
    });
    this.waveformGroup.add(new THREE.LineSegments(gridGeometry, this.waveformGridMaterial));

    for (let i = 0; i <= WAVEFORM_SEGMENTS; i++) {
      this.waveformPositions[i * 3] = -1.42 + i / WAVEFORM_SEGMENTS * 2.84;
      this.waveformPositions[i * 3 + 1] = 0;
      this.waveformPositions[i * 3 + 2] = 0.026;
    }
    const waveformGeometry = new THREE.BufferGeometry();
    waveformGeometry.setAttribute('position', new THREE.BufferAttribute(this.waveformPositions, 3).setUsage(THREE.DynamicDrawUsage));
    this.waveformMaterial = new THREE.LineBasicMaterial({
      color: 0xffc777, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.waveformEchoMaterial = new THREE.LineBasicMaterial({
      color: 0xe8843e, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.waveformLine = new THREE.Line(waveformGeometry, this.waveformMaterial);
    this.waveformEcho = new THREE.Line(waveformGeometry, this.waveformEchoMaterial);
    this.waveformEcho.scale.y = 0.82;
    this.waveformEcho.position.set(0, -0.025, -0.01);
    this.waveformGroup.add(this.waveformEcho, this.waveformLine);

    this.waveformSweepMaterial = new THREE.MeshBasicMaterial({
      color: 0xc9f4df, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.waveformSweep = new THREE.Mesh(new THREE.PlaneGeometry(0.014, 1.02), this.waveformSweepMaterial);
    this.waveformSweep.position.set(-1.42, 0, 0.032);
    this.waveformGroup.add(this.waveformSweep);
    this.waveformGroup.visible = false;
    this.board.add(this.waveformGroup);
  }

  private buildProtectionScanner() {
    this.scannerHead = new THREE.Mesh(
      new THREE.CircleGeometry(0.043, 18),
      new THREE.MeshBasicMaterial({
        color: 0xffe7b0, transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }),
    );
    this.scannerHalo = new THREE.Mesh(
      new THREE.RingGeometry(0.052, 0.18, 28),
      new THREE.MeshBasicMaterial({
        color: 0xffa54d, transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }),
    );
    this.scannerHead.renderOrder = 5;
    this.scannerHalo.renderOrder = 4;

    const tailColors = new Float32Array((SCANNER_TRAIL_SEGMENTS + 1) * 3);
    const tailColor = new THREE.Color(0xffc878);
    for (let i = 0; i <= SCANNER_TRAIL_SEGMENTS; i++) {
      const fade = i / SCANNER_TRAIL_SEGMENTS;
      const intensity = 0.04 + 0.96 * fade * fade;
      tailColors[i * 3] = tailColor.r * intensity;
      tailColors[i * 3 + 1] = tailColor.g * intensity;
      tailColors[i * 3 + 2] = tailColor.b * intensity;
    }
    const tailGeometry = new THREE.BufferGeometry();
    tailGeometry.setAttribute('position', new THREE.BufferAttribute(this.scannerTailPositions, 3).setUsage(THREE.DynamicDrawUsage));
    tailGeometry.setAttribute('color', new THREE.BufferAttribute(tailColors, 3));
    this.scannerTailMaterial = new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.scannerTail = new THREE.Line(tailGeometry, this.scannerTailMaterial);
    this.scannerTail.renderOrder = 4;
    this.scannerTail.frustumCulled = false;
    this.scannerHead.visible = false;
    this.scannerHalo.visible = false;
    this.scannerTail.visible = false;
    this.board.add(this.scannerTail, this.scannerHalo, this.scannerHead);
  }

  update(t: number, ctx: SceneContext): void {
    this.ctx = ctx;
    const timing = this.timing;
    const intro = smooth((t - timing.sectionStart) / 0.55);
    const power = smooth((t - timing.power) / 0.3);
    const protection = smooth((t - timing.protection) / Math.max(0.12, timing.pieces - timing.protection));
    const dataMix = smooth((t - timing.parameters) / Math.max(0.01, timing.initialization - timing.parameters));
    const handoff = smooth((t - (timing.sectionEnd - 0.42)) / 0.42);
    const motionTime = ctx.reducedMotion ? 0 : t;
    this.pulseMaterial.uniforms.uPixelRatio.value = ctx.pixelRatio;
    this.ambientParticles.update(motionTime, SILENT_AUDIO, ctx.pixelRatio, ctx.reducedMotion);
    this.ambientParticles.points.visible = intro > 0.002 && handoff < 0.995;
    this.depthGrid.update(motionTime, SILENT_AUDIO, ctx.reducedMotion);
    this.depthGrid.setOpacity(intro * (1 - handoff) * 0.38);
    this.motionHud.update(motionTime, SILENT_AUDIO, ctx.reducedMotion);
    this.motionHud.element.style.opacity = String(0.42 * intro * (1 - handoff));
    this.updateCamera(t, ctx, dataMix, handoff);
    this.updateBoard(t, intro, power, protection, dataMix, handoff);
    this.updateComponents(t, dataMix, handoff);
    this.updateSolids(t, dataMix, handoff);
    this.updateWeights(t, handoff);
    this.updateOverlay(t, intro, power, protection, dataMix, handoff);
  }

  private solidFocusAt(t: number) {
    const center = this.timing.creation + 1.42;
    return Math.exp(-(((t - center) / 0.78) ** 2));
  }

  private updateCamera(t: number, ctx: SceneContext, dataMix: number, handoff: number) {
    const timing = this.timing;
    const position = this.camPos;
    const look = this.camLook;
    const stage = (a: number, b: number) => smooth((t - a) / Math.max(0.001, b - a));
    if (t < timing.power) {
      const p = stage(timing.sectionStart, timing.power);
      position.lerpVectors(CAM_INTRO_POS, CAM_POWER_POS, p);
      look.lerpVectors(CAM_INTRO_LOOK, CAM_POWER_LOOK, p);
    } else if (t < timing.pieces) {
      const p = stage(timing.power, timing.pieces);
      position.lerpVectors(CAM_POWER_POS, CAM_PIECES_POS, p);
      look.lerpVectors(CAM_POWER_LOOK, CAM_PIECES_LOOK, p);
    } else if (t < timing.creation) {
      const p = stage(timing.pieces, timing.creation);
      position.lerpVectors(CAM_PIECES_POS, CAM_CREATION_POS, p);
      look.lerpVectors(CAM_PIECES_LOOK, CAM_CREATION_LOOK, p);
    } else if (t < timing.parameters) {
      const p = stage(timing.creation, timing.parameters);
      position.lerpVectors(CAM_CREATION_POS, CAM_PARAMETERS_POS, p);
      look.lerpVectors(CAM_CREATION_LOOK, CAM_PARAMETERS_LOOK, p);
    } else {
      const p = stage(timing.parameters, timing.initialization);
      position.lerpVectors(CAM_PARAMETERS_POS, CAM_INIT_POS, p);
      look.lerpVectors(CAM_PARAMETERS_LOOK, CAM_INIT_LOOK, p);
    }
    if (handoff > 0) {
      position.lerp(CAM_HANDOFF_POS, handoff);
      look.lerp(CAM_HANDOFF_LOOK, handoff);
    }
    const motion = ctx.reducedMotion ? 0.12 : 1;
    const handoffDamp = 1 - handoff;
    const solidFocus = this.solidFocusAt(t) * (ctx.reducedMotion ? 0.35 : 1) * handoffDamp;
    position.z -= 1.75 * solidFocus;
    position.y += 0.62 * solidFocus;
    look.y += 0.34 * solidFocus;
    look.z += 0.12 * solidFocus;
    position.z -= 0.65 * dataMix * handoffDamp;
    const orbit = (0.05 + Math.sin(t * 0.17 + 0.6) * 0.07) * motion * handoffDamp * (0.55 + dataMix * 0.45)
      + Math.sin(t * 0.155 + 0.35) * 0.085 * dataMix * motion * handoffDamp;
    const dolly = 1 + Math.sin(t * 0.23 + 0.4) * 0.018 * motion * handoffDamp;
    position.sub(look).applyAxisAngle(Y_AXIS, orbit).multiplyScalar(dolly).add(look);
    position.x += Math.sin(t * 0.19 + 0.35) * 0.12 * motion;
    position.y += Math.cos(t * 0.15 + 0.8) * 0.08 * motion;
    position.z += Math.sin(t * 0.12 + 0.4) * 0.26 * motion * handoffDamp;
    look.x += Math.sin(t * 0.13 + 0.2) * 0.04 * motion * handoffDamp;
    look.y += Math.cos(t * 0.11 + 0.9) * 0.028 * motion * handoffDamp;
    look.z += Math.sin(t * 0.09 + 1.4) * 0.035 * motion * handoffDamp;
    this.camera.position.copy(position);
    this.camera.lookAt(look);
    this.camera.rotateZ(motion * handoffDamp * (
      Math.sin(t * 0.14 + 0.7) * 0.004 + solidFocus * 0.004
    ));
    this.camera.updateMatrixWorld();
  }

  private updateBoard(t: number, intro: number, power: number, protection: number, dataMix: number, handoff: number) {
    const beat = nearestBeat(this.beats, t);
    const beatAge = t - beat;
    const beatEnergy = t >= this.timing.power && beatAge >= 0 ? Math.exp(-beatAge * 9) : 0;
    const motionTime = this.ctx.reducedMotion ? 0 : t;
    const parallax = (this.ctx.reducedMotion ? 0.2 : 1) * (1 - dataMix) * (1 - handoff);
    this.board.position.set(
      Math.sin(motionTime * 0.11) * 0.045 * parallax,
      THREE.MathUtils.lerp(-0.55 * dataMix, 0, handoff),
      -0.22 * dataMix,
    );
    const layerParallax = power * (1 - dataMix) * parallax;
    this.boardLayers.position.x = Math.sin(motionTime * 0.07 + 0.8) * 0.012 * layerParallax;
    this.copperLayer.position.z = -0.035 * layerParallax;
    this.solderLayer.position.z = -0.07 * layerParallax;
    for (const material of this.boardMaterials) {
      const base = material.userData.s01Opacity as number;
      material.opacity = base * (1 - dataMix * 0.58) * (1 - handoff * 0.25);
    }
    this.traceMaterial.opacity = 1 - dataMix * 0.76;
    this.traceMaterial.emissiveIntensity = (0.12 + power * 0.38 + beatEnergy * 0.55) * (1 - dataMix * 0.52);
    this.traceGlowMaterial.opacity = intro * power * (0.035 + beatEnergy * 0.16) * (1 - dataMix * 0.78);

    let instance = 0;
    for (const route of this.routes) {
      const progress = smooth((t - route.start) / route.duration);
      const head = progress * route.total;
      for (let i = 0; i < route.lengths.length; i++) {
        const segmentLength = route.lengths[i];
        const grown = clamp((head - route.cumulative[i]) / segmentLength);
        if (grown <= 0.0001) {
          this.traceMesh.setMatrixAt(instance, this.hiddenMatrix);
          this.traceGlowMesh.setMatrixAt(instance, this.hiddenMatrix);
          instance++;
          continue;
        }
        const a = route.points[i];
        const b = route.points[i + 1];
        this.direction.set(b.x - a.x, b.y - a.y, 0).normalize();
        this.dummy.position.set(
          a.x + this.direction.x * segmentLength * grown * 0.5,
          a.y + this.direction.y * segmentLength * grown * 0.5,
          a.z,
        );
        this.dummy.quaternion.setFromUnitVectors(Y_AXIS, this.direction);
        this.dummy.scale.set(0.009, segmentLength * grown, 0.009);
        this.dummy.updateMatrix();
        this.traceMesh.setMatrixAt(instance, this.dummy.matrix);
        this.dummy.scale.set(0.02, segmentLength * grown, 0.02);
        this.dummy.updateMatrix();
        this.traceGlowMesh.setMatrixAt(instance, this.dummy.matrix);
        instance++;
      }
    }
    this.traceMesh.instanceMatrix.needsUpdate = true;
    this.traceGlowMesh.instanceMatrix.needsUpdate = true;

    let viaIndex = 0;
    let padIndex = 0;
    for (const site of this.viaSites) {
      const route = this.routes[site.route];
      const progress = smooth((t - route.start) / route.duration);
      const reveal = smooth(clamp((progress * route.total - site.distance + 0.07) / 0.09));
      this.dummy.position.copy(site.position);
      this.dummy.rotation.set(0, 0, 0);
      this.dummy.scale.setScalar(reveal);
      if (site.pad) {
        this.dummy.position.z += 0.012;
        this.dummy.updateMatrix();
        this.padMesh.setMatrixAt(padIndex, this.dummy.matrix);
        this.dummy.position.z -= 0.004;
        this.dummy.updateMatrix();
        this.padFillMesh.setMatrixAt(padIndex, this.dummy.matrix);
        this.dummy.position.z += 0.023;
        this.dummy.scale.set(reveal, reveal, reveal * 0.35);
        this.dummy.updateMatrix();
        this.solderMesh.setMatrixAt(padIndex, this.dummy.matrix);
        padIndex++;
      } else {
        this.dummy.position.z += 0.008;
        this.dummy.updateMatrix();
        this.viaMesh.setMatrixAt(viaIndex, this.dummy.matrix);
        this.dummy.position.z -= 0.004;
        this.dummy.updateMatrix();
        this.viaHoleMesh.setMatrixAt(viaIndex, this.dummy.matrix);
        this.dummy.position.z -= 0.041;
        this.dummy.rotation.set(Math.PI / 2, 0, 0);
        this.dummy.updateMatrix();
        this.viaBarrelMesh.setMatrixAt(viaIndex, this.dummy.matrix);
        viaIndex++;
      }
    }
    for (const mesh of [this.viaMesh, this.viaHoleMesh, this.padMesh, this.padFillMesh, this.viaBarrelMesh, this.solderMesh]) {
      mesh.instanceMatrix.needsUpdate = true;
    }

    const ringCount = protection <= 0 ? 0 : Math.max(2, Math.floor(protection * 181));
    this.protectionLine.geometry.setDrawRange(0, ringCount);
    (this.protectionLine.material as THREE.LineBasicMaterial).opacity = intro * (1 - dataMix) * 0.9;
    (this.protectionGlow.material as THREE.LineBasicMaterial).opacity = intro * power * (1 - dataMix) * 0.24;
    this.updateWaveform(t, intro, power, beatEnergy, dataMix, handoff);
    this.updateProtectionScanner(t, intro, power, protection, dataMix, handoff);
    this.cursor.visible = t < this.timing.power;
    const cursorMaterial = this.cursor.material as THREE.MeshBasicMaterial;
    cursorMaterial.opacity = intro * (1 - smooth((t - (this.timing.power - 0.25)) / 0.25));
    const blink = this.ctx.reducedMotion ? 1 : t * 2 % 1 < 0.56 ? 1 : 0.22;
    this.cursor.scale.setScalar(blink);

    for (let i = 0; i < this.pulsePositions.length; i += 3) {
      this.pulsePositions[i] = 0;
      this.pulsePositions[i + 1] = 0;
      this.pulsePositions[i + 2] = -100;
    }
    this.pulseStrengths.fill(0);
    const travel = clamp(60 / this.bpm * 0.72, 0.28, 0.9);
    const packetSpeed = 0.075 + 0.12 * (60 / Math.max(1, this.bpm));
    this.routes.forEach((route, routeIndex) => {
      if (routeIndex >= PULSE_ROUTE_CAPACITY) return;
      const revealed = smooth((t - route.start) / route.duration) * route.total;
      if (t < this.timing.power || revealed <= 0.001) return;
      let distance: number;
      let strength: number;
      if (!this.ctx.reducedMotion && beatAge >= 0 && beatAge < travel) {
        const delayed = beatAge - (routeIndex % 4) * 0.018;
        if (delayed < 0) return;
        distance = clamp(delayed / travel) * route.total;
        strength = 1;
      } else {
        const phase = ((motionTime * packetSpeed + routeIndex * 0.137) % 1 + 1) % 1;
        distance = phase * route.total;
        strength = 0.86;
      }
      if (distance > revealed + 0.02) return;
      this.writeRoutePacket(route, distance, routeIndex * PACKET_STRIDE, strength, 0.088);
    });
    if (handoff > 0 && this.routes.length > 8) {
      const handoffPoint = (PULSE_ROUTE_CAPACITY - 1) * PACKET_STRIDE;
      this.writeRoutePacket(this.routes[8], handoff * this.routes[8].total, handoffPoint, 0.96, 0.096);
    }
    for (let routeIndex = 0; routeIndex < PULSE_ROUTE_CAPACITY; routeIndex++) {
      const point = routeIndex * PACKET_STRIDE;
      const strength = this.pulseStrengths[point];
      if (strength > 0.001 && this.pulsePositions[point * 3 + 2] > -50) {
        const radius = 0.014 + strength * 0.009;
        this.dummy.position.set(this.pulsePositions[point * 3], this.pulsePositions[point * 3 + 1], 0.045);
        this.dummy.rotation.set(Math.PI / 2, 0, 0);
        this.dummy.scale.set(radius, 0.42 + strength * 0.55, radius);
        this.pulseBeamStrengths[routeIndex] = strength;
      } else {
        this.dummy.position.set(0, 0, 0);
        this.dummy.rotation.set(0, 0, 0);
        this.dummy.scale.set(0, 0, 0);
        this.pulseBeamStrengths[routeIndex] = 0;
      }
      this.dummy.updateMatrix();
      this.pulseBeamMesh.setMatrixAt(routeIndex, this.dummy.matrix);
    }
    this.pulseBeamMesh.instanceMatrix.needsUpdate = true;
    this.pulseBeamMesh.geometry.attributes.aPulseStrength.needsUpdate = true;
    this.pulseGeometry.attributes.position.needsUpdate = true;
    this.pulseGeometry.attributes.aStrength.needsUpdate = true;
    this.pulseMaterial.uniforms.uOpacity.value = intro * power * (1 - dataMix * 0.7) * (1 - handoff * 0.45);
    this.pulseBeamMaterial.uniforms.uOpacity.value = this.pulseMaterial.uniforms.uOpacity.value * 0.82;
    this.pulseBeamMesh.visible = this.pulseBeamMaterial.uniforms.uOpacity.value > 0.002;
  }

  private updateWaveform(t: number, intro: number, power: number, beatEnergy: number, dataMix: number, handoff: number) {
    const alpha = intro * power * (1 - dataMix) * (1 - handoff);
    this.waveformGroup.visible = alpha > 0.002;
    if (!this.waveformGroup.visible) return;
    const time = this.ctx.reducedMotion ? 0 : t;
    const amplitude = (0.11 + power * 0.17) * (0.94 + beatEnergy * 0.06);
    for (let i = 0; i <= WAVEFORM_SEGMENTS; i++) {
      const u = i / WAVEFORM_SEGMENTS;
      const fundamental = Math.sin(TAU * (u * 3.2 - time * 0.68));
      const harmonic = Math.sin(TAU * (u * 6.4 - time * 1.36) + 0.65) * 0.24;
      const ripple = Math.sin(TAU * (u * 12.8 - time * 2.04) + 1.1) * 0.06;
      const envelope = 0.88 + Math.sin(TAU * (u * 0.5 - time * 0.09)) * 0.12;
      this.waveformPositions[i * 3 + 1] = (fundamental + harmonic + ripple) * envelope * amplitude;
    }
    this.waveformLine.geometry.attributes.position.needsUpdate = true;
    const sweepPhase = ((time * 0.3) % 1 + 1) % 1;
    this.waveformSweep.position.x = -1.42 + sweepPhase * 2.84;
    this.waveformSweep.scale.y = 0.92 + beatEnergy * 0.08;
    this.waveformBackdropMaterial.opacity = alpha * 0.78;
    this.waveformFrameMaterial.opacity = alpha * 0.48;
    this.waveformGridMaterial.opacity = alpha * 0.24;
    this.waveformMaterial.opacity = alpha * 0.94;
    this.waveformEchoMaterial.opacity = alpha * 0.2;
    this.waveformSweepMaterial.opacity = alpha * 0.42;
  }

  private updateProtectionScanner(t: number, intro: number, power: number, protection: number, dataMix: number, handoff: number) {
    const alpha = intro * (1 - dataMix) * (1 - handoff) * (0.35 + power * 0.65) * smooth(protection * 3);
    const visible = alpha > 0.002;
    this.scannerHead.visible = visible;
    this.scannerHalo.visible = visible;
    this.scannerTail.visible = visible;
    if (!visible) return;
    const time = this.ctx.reducedMotion ? 0 : t;
    const angle = protection * TAU + (this.ctx.reducedMotion ? 0 : Math.max(0, t - this.timing.pieces) * 0.72);
    const pulse = this.ctx.reducedMotion ? 0 : Math.sin(time * 6.4) * 0.12;
    for (let i = 0; i <= SCANNER_TRAIL_SEGMENTS; i++) {
      const trailAngle = angle - i / SCANNER_TRAIL_SEGMENTS * 0.5;
      this.scannerTailPositions[i * 3] = Math.cos(trailAngle) * 1.12;
      this.scannerTailPositions[i * 3 + 1] = Math.sin(trailAngle) * 1.12;
      this.scannerTailPositions[i * 3 + 2] = 0.252 + i * 0.0001;
    }
    this.scannerTail.geometry.attributes.position.needsUpdate = true;
    this.scannerHead.position.set(Math.cos(angle) * 1.12, Math.sin(angle) * 1.12, 0.256);
    this.scannerHalo.position.set(Math.cos(angle) * 1.12, Math.sin(angle) * 1.12, 0.254);
    this.scannerHead.scale.setScalar(1 + pulse);
    this.scannerHalo.scale.setScalar(1 + pulse * 0.45);
    (this.scannerHead.material as THREE.MeshBasicMaterial).opacity = alpha * 0.96;
    (this.scannerHalo.material as THREE.MeshBasicMaterial).opacity = alpha * 0.28;
    this.scannerTailMaterial.opacity = alpha * 0.78;
  }

  private writeRoutePacket(route: TraceRoute, distance: number, firstPoint: number, strength: number, z: number) {
    const gap = Math.min(0.42, route.total * 0.035);
    for (let trail = 0; trail < PACKET_STRIDE; trail++) {
      const trailDistance = distance - gap * trail;
      if (trailDistance < 0) continue;
      const point = firstPoint + trail;
      this.writeRoutePosition(route, trailDistance, this.pulsePositions, point * 3, z + trail * 0.001);
      this.pulseStrengths[point] = strength * AFTERIMAGE_STRENGTH[trail];
    }
  }

  private writeRoutePosition(route: TraceRoute, distance: number, target: Float32Array, offset: number, z: number) {
    const d = clamp(distance, 0, route.total);
    let segment = 0;
    while (segment < route.lengths.length - 1 && route.cumulative[segment + 1] < d) segment++;
    const local = clamp((d - route.cumulative[segment]) / route.lengths[segment]);
    const a = route.points[segment];
    const b = route.points[segment + 1];
    target[offset] = THREE.MathUtils.lerp(a.x, b.x, local);
    target[offset + 1] = THREE.MathUtils.lerp(a.y, b.y, local);
    target[offset + 2] = z;
  }

  private updateComponents(t: number, dataMix: number, handoff: number) {
    for (const component of this.components) {
      const progress = clamp((t - component.start) / component.duration);
      const eased = easeOut(progress);
      component.group.visible = progress > 0 && handoff < 0.98;
      component.group.position.copy(component.base);
      component.group.position.z += (1 - eased) * 1.65;
      component.group.scale.setScalar(Math.max(0.001, eased));
      component.group.rotation.x = (1 - eased) * 0.16;
      component.group.rotation.z = component.spin * (1 - eased) * (1 - dataMix * 0.5);
    }
  }

  private updateSolids(t: number, dataMix: number, handoff: number) {
    const motionTime = this.ctx.reducedMotion ? 0 : t;
    const focus = this.solidFocusAt(t) * (this.ctx.reducedMotion ? 0.35 : 1);
    this.solidStage.visible = t >= this.timing.creation && handoff < 0.995;
    const parallax = this.ctx.reducedMotion ? 0.2 : 1;
    this.solidStage.position.set(
      Math.sin(motionTime * 0.09 + 1.2) * 0.05 * parallax * (1 - handoff),
      dataMix * 2.35 + focus * 0.18,
      dataMix * 1.55 + Math.sin(motionTime * 0.08 + 0.4) * 0.045 * parallax * (1 - handoff),
    );
    this.solidStage.rotation.set(
      Math.sin(motionTime * 0.06) * 0.012 * parallax * (1 - handoff),
      Math.sin(motionTime * 0.07 + 0.8) * 0.045 * parallax * (1 - handoff) + dataMix * 0.06,
      0,
    );
    this.solidStage.scale.setScalar((1 - dataMix * 0.42) * (1 + focus * 0.16));
    const initElapsed = clamp((t - this.timing.initialization) / Math.max(0.001, this.timing.initializationEnd - this.timing.initialization));
    const initFade = smooth(initElapsed);
    const solidAlpha = (1 - dataMix * 0.34) * (1 - initFade * 0.42);
    this.solidOrbit.update(motionTime, SILENT_AUDIO, this.ctx.reducedMotion);
    this.solidOrbit.setOpacity(solidAlpha * (1 - handoff) * 0.42);
    const ledgerReveal = smooth((t - (this.timing.creation + 0.5)) / 0.34);
    const ledgerAlpha = ledgerReveal * (1 - dataMix * 0.16) * (1 - handoff);
    let totalV = 0;
    let totalE = 0;
    let totalF = 0;
    this.solids.forEach((solid, index) => {
      const choreography = SOLID_CHOREOGRAPHY[index];
      const local = smooth((t - solid.start) / solid.duration);
      const vertexPhase = clamp(local / 0.28);
      const edgePhase = clamp((local - 0.16) / 0.5);
      const facePhase = clamp((local - 0.52) / 0.48);
      const vertexCount = Math.min(solid.definition.vertices.length, Math.floor(vertexPhase * solid.definition.vertices.length + 1e-7));
      const edgeCount = Math.min(solid.definition.edges.length, Math.floor(edgePhase * solid.definition.edges.length + 1e-7));
      const faceCount = Math.min(solid.definition.faces.length, Math.floor(facePhase * solid.definition.faces.length + 1e-7));
      const opacityIn = smooth(clamp(local / choreography.opacity));
      const alpha = solidAlpha * (1 - handoff) * opacityIn;
      const rotationMotion = this.ctx.reducedMotion ? 0 : 1;
      const solidTime = Math.max(0, t - solid.start);
      solid.group.visible = t >= solid.start;
      solid.group.scale.setScalar(this.ctx.reducedMotion ? 1 : Math.max(0.001,
        1 + (1 - easeOut(local)) * (choreography.scale - 1) + Math.sin(Math.PI * local) * choreography.overshoot,
      ));
      solid.group.rotation.set(
        choreography.rest[0] + rotationMotion * (Math.sin(motionTime * 0.23 + index) * 0.075 + (1 - local) * choreography.entry[0]),
        choreography.rest[1] + rotationMotion * (solidTime * choreography.spin + (1 - local) * choreography.entry[1]),
        choreography.rest[2] + rotationMotion * (Math.sin(motionTime * 0.19 + index * 0.8) * 0.07 + (1 - local) * choreography.entry[2]),
      );
      solid.definition.vertices.forEach((vertex, vertexIndex) => {
        const reveal = smooth(clamp(vertexPhase * solid.definition.vertices.length - vertexIndex));
        this.dummy.position.copy(vertex).multiplyScalar(0.72);
        this.dummy.rotation.set(0, 0, 0);
        this.dummy.scale.setScalar(0.026 * reveal);
        this.dummy.updateMatrix();
        solid.vertexMesh.setMatrixAt(vertexIndex, this.dummy.matrix);
      });
      solid.definition.edges.forEach(([ai, bi], edgeIndex) => {
        const reveal = clamp(edgePhase * solid.definition.edges.length - edgeIndex);
        if (reveal <= 0) {
          solid.edgeMesh.setMatrixAt(edgeIndex, this.hiddenMatrix);
          return;
        }
        const a = solid.definition.vertices[ai].clone().multiplyScalar(0.72);
        const b = solid.definition.vertices[bi].clone().multiplyScalar(0.72);
        this.direction.copy(b).sub(a);
        const edgeLength = this.direction.length();
        this.direction.normalize();
        this.dummy.position.copy(a).addScaledVector(this.direction, edgeLength * reveal * 0.5);
        this.dummy.quaternion.setFromUnitVectors(Y_AXIS, this.direction);
        this.dummy.scale.set(0.0085, edgeLength * reveal, 0.0085);
        this.dummy.updateMatrix();
        solid.edgeMesh.setMatrixAt(edgeIndex, this.dummy.matrix);
      });
      solid.vertexMesh.instanceMatrix.needsUpdate = true;
      solid.edgeMesh.instanceMatrix.needsUpdate = true;
      solid.faceMaterial.uniforms.uFaces.value = facePhase * solid.definition.faces.length;
      solid.faceMaterial.uniforms.uOpacity.value = alpha;
      (solid.edgeMesh.material as THREE.MeshStandardMaterial).opacity = alpha;
      (solid.vertexMesh.material as THREE.MeshBasicMaterial).opacity = alpha;
      const euler = vertexCount - edgeCount + faceCount;
      totalV += vertexCount;
      totalE += edgeCount;
      totalF += faceCount;
      const countText = `V${vertexCount}/${solid.definition.vertices.length}  E${edgeCount}/${solid.definition.edges.length}  F${faceCount}/${solid.definition.faces.length}`;
      const eulerText = `V−E+F = ${vertexCount}−${edgeCount}+${faceCount} = ${euler}`;
      const ledgerRow = this.ledgerRows[index];
      if (countText !== solid.lastCounts && ledgerRow) {
        ledgerRow.counts.textContent = countText;
        ledgerRow.euler.textContent = eulerText;
        solid.lastCounts = countText;
      }
    });
    if (this.ledgerTotalLeft && this.ledgerTotalRight) {
      const totals = `Σ V ${String(totalV).padStart(2, '0')} · E ${String(totalE).padStart(2, '0')} · F ${String(totalF).padStart(2, '0')}`;
      const chi = totalV - totalE + totalF;
      const totalKey = `${totals}|${chi}`;
      if (totalKey !== this.lastLedgerTotals) {
        this.ledgerTotalLeft.textContent = totals;
        this.ledgerTotalRight.textContent = `χ ${String(chi).padStart(2, '0')}`;
        this.lastLedgerTotals = totalKey;
      }
    }
    if (this.ledger) {
      this.ledger.style.visibility = ledgerAlpha > 0.002 ? 'visible' : 'hidden';
      setOpacity(this.ledger, ledgerAlpha);
    }
    this.solidStage.updateMatrixWorld(true);
    this.solids.forEach((solid, index) => {
      const local = smooth((t - solid.start) / solid.duration);
      const opacityIn = smooth(clamp(local / SOLID_CHOREOGRAPHY[index].opacity));
      const anchor = new THREE.Vector3(0, -0.96, 0).applyMatrix4(solid.group.matrixWorld);
      anchor.project(this.camera);
      const dataFocus = smooth((t - (this.timing.parameters + 0.30)) / 0.38);
      const visible = t >= solid.start && opacityIn > 0.002 && dataMix < 0.97 && handoff < 0.9 && dataFocus < 0.98 && anchor.z > -1 && anchor.z < 1;
      solid.card.style.visibility = visible ? 'visible' : 'hidden';
      const leader = this.leaderPaths[index];
      const dot = this.leaderDots[index];
      const leaderVisible = visible && ledgerAlpha > 0.002 && !!this.ledger && !!leader && !!dot;
      if (leader) leader.style.display = leaderVisible ? '' : 'none';
      if (dot) dot.style.display = leaderVisible ? '' : 'none';
      if (!visible) return;
      const sx = (anchor.x * 0.5 + 0.5) * this.ctx.width;
      const sy = (-anchor.y * 0.5 + 0.5) * this.ctx.height;
      solid.card.style.left = `${(anchor.x * 0.5 + 0.5) * 100}%`;
      solid.card.style.top = `${(-anchor.y * 0.5 + 0.5) * 100}%`;
      setOpacity(solid.card, (1 - dataMix * 0.32) * (1 - initFade * 0.5) * (1 - handoff) * (1 - dataFocus) * opacityIn);
      if (!leaderVisible || !leader || !dot || !this.ledger) return;
      const row = this.ledgerRows[index]?.element;
      if (!row) return;
      const rowRect = row.getBoundingClientRect();
      const ledgerRect = this.ledger.getBoundingClientRect();
      const targetX = ledgerRect.right + 7;
      const targetY = rowRect.top + rowRect.height * 0.5;
      const elbowX = sx - 16;
      const leaderAlpha = ledgerAlpha * 0.55;
      leader.setAttribute('d', `M ${sx.toFixed(1)} ${sy.toFixed(1)} L ${elbowX.toFixed(1)} ${sy.toFixed(1)} L ${targetX.toFixed(1)} ${targetY.toFixed(1)}`);
      leader.setAttribute('stroke-opacity', leaderAlpha.toFixed(3));
      dot.setAttribute('cx', sx.toFixed(1));
      dot.setAttribute('cy', sy.toFixed(1));
      dot.setAttribute('fill-opacity', (ledgerAlpha * 0.92).toFixed(3));
    });
  }

  private updateWeights(t: number, handoff: number) {
    const timing = this.timing;
    const motionTime = this.ctx.reducedMotion ? 0 : t;
    const duration = Math.max(0.001, timing.initializationEnd - timing.initialization);
    const progress = clamp((t - timing.initialization) / duration);
    const count = t < timing.initialization ? 0 : t >= timing.initializationEnd ? SAMPLE_COUNT : Math.floor(SAMPLE_COUNT * smooth(progress));
    const initMix = smooth(progress);
    const preview = t < timing.initialization
      ? smooth((t - timing.parameters) / Math.max(0.001, timing.initialization - timing.parameters))
      : 0;
    const weightAlpha = smooth((t - timing.parameters) / 0.42) * (1 - handoff);
    const histogramAlpha = weightAlpha * smooth((t - timing.initialization) / 0.28);
    const readoutAlpha = weightAlpha * smooth((t - timing.initialization + 0.08) / 0.18);
    this.visibleSampleCount = count;
    this.weightStage.visible = weightAlpha > 0.002;
    this.weightStage.position.set(
      -Math.sin(motionTime * 0.08) * 0.035 * (1 - handoff),
      Math.sin(motionTime * 0.06 + 0.5) * 0.018 * (1 - handoff),
      initMix * 0.14,
    );
    this.weightStage.rotation.set(
      Math.sin(motionTime * 0.05) * 0.01 * (1 - handoff),
      Math.sin(motionTime * 0.07 + 0.4) * 0.022 * (1 - handoff) + initMix * 0.028,
      0,
    );
    this.matrixGroup.visible = weightAlpha > 0.002;
    this.matrixGroup.position.set(THREE.MathUtils.lerp(-1.62, -2.25, initMix), 0.3 + initMix * 0.12, 1.38 + initMix * 0.16);
    this.matrixGroup.scale.setScalar(1 - initMix * 0.16);
    this.matrixMaterial.uniforms.uCount.value = count;
    this.matrixMaterial.uniforms.uPreview.value = preview;
    this.matrixMaterial.uniforms.uOpacity.value = weightAlpha;
    this.matrixMaterial.uniforms.uTime.value = motionTime;
    this.matrixMaterial.uniforms.uSelectedRow.value = ((motionTime * 2.2) % 64 + 64) % 64;
    this.matrixBackdropMaterial.opacity = 0.97 * weightAlpha;
    this.matrixBorderMaterial.opacity = 0.52 * weightAlpha;
    this.matrixSlabMaterial.opacity = 0.96 * weightAlpha;
    this.matrixFrame.update(motionTime, SILENT_AUDIO, this.ctx.reducedMotion);
    this.matrixFrame.setOpacity(weightAlpha);

    const fanAlpha = weightAlpha * preview * (1 - initMix);
    this.fanInMaterial.opacity = fanAlpha * 0.23;
    this.fanNodeMaterial.opacity = fanAlpha * 0.7;
    this.outputRingMaterial.opacity = fanAlpha * 0.92;
    this.fanInGroup.visible = fanAlpha > 0.002;
    this.histogramGroup.visible = histogramAlpha > 0.002;
    this.histogramGroup.position.set(2.55 + initMix * 0.12, 0.3 + initMix * 0.08, 1.4 + initMix * 0.24);
    this.histogramBackdropMaterial.opacity = 0.97 * histogramAlpha;
    this.histogramAxisMaterial.opacity = 0.55 * histogramAlpha;
    this.histogramMaterial.opacity = 0.9 * histogramAlpha;
    this.histogramCurveMaterial.opacity = 0.92 * histogramAlpha;
    this.histogramSlabMaterial.opacity = 0.96 * histogramAlpha;
    this.histogramFrame.update(motionTime, SILENT_AUDIO, this.ctx.reducedMotion);
    this.histogramFrame.setOpacity(histogramAlpha);

    const summary = this.sampleSummary(count);
    const range = this.sampleMax - this.sampleMin;
    const binWidth = range / HISTOGRAM_BINS;
    const peak = 1 / (Math.sqrt(TAU) * HE_SIGMA);
    const barWidth = this.histogramWidth / HISTOGRAM_BINS * 0.86;
    const shimmerCenter = ((motionTime * 3.6) % HISTOGRAM_BINS + HISTOGRAM_BINS) % HISTOGRAM_BINS;
    const initializationFront = progress * (HISTOGRAM_BINS - 1);
    for (let i = 0; i < HISTOGRAM_BINS; i++) {
      const density = count > 0 ? summary.histogram[i] / (count * binWidth) : 0;
      const height = density / peak * this.histogramHeight;
      const x = -this.histogramWidth / 2 + (i + 0.5) / HISTOGRAM_BINS * this.histogramWidth;
      const directDistance = Math.abs(i - shimmerCenter);
      const shimmerDistance = Math.min(directDistance, HISTOGRAM_BINS - directDistance);
      const shimmer = Math.exp(-(shimmerDistance * shimmerDistance) / 40.5);
      const fillGlint = progress > 0 && progress < 1 ? Math.exp(-Math.abs(i - initializationFront) * 0.7) * 0.16 : 0;
      const micro = 0.5 + 0.5 * Math.sin(motionTime * 2.2 + i * 0.73);
      this.histogramColor.copy(this.histogramBaseColors[i]).multiplyScalar(0.86 + shimmer * 0.14 + micro * 0.035 + fillGlint);
      this.histogramBars.setColorAt(i, this.histogramColor);
      this.dummy.position.set(x, this.histogramBaseY + height * 0.5, 0.035);
      this.dummy.rotation.set(0, 0, 0);
      this.dummy.scale.set(barWidth, Math.max(0.00001, height), 1);
      this.dummy.updateMatrix();
      this.histogramBars.setMatrixAt(i, this.dummy.matrix);
    }
    this.histogramBars.instanceMatrix.needsUpdate = true;
    if (this.histogramBars.instanceColor) this.histogramBars.instanceColor.needsUpdate = true;
    setOpacity(this.matrixFormula, weightAlpha * (1 - initMix * 0.25));
    setOpacity(this.fanInCaption, fanAlpha);
    setOpacity(this.histogramFormula, histogramAlpha);
    setOpacity(this.countReadout, readoutAlpha);
    setOpacity(this.statsReadout, readoutAlpha);
    setText(this.countReadout, `N = 262144 = 512²\nn = ${String(count).padStart(6, '0')} / 262144`);
    setText(this.statsReadout, `μ = ${summary.mean.toFixed(6)}\nσ = ${summary.std.toFixed(6)}   target ${HE_SIGMA.toFixed(4)}\nvariance = ${(summary.std * summary.std).toFixed(8)}`);
  }

  private updateOverlay(t: number, intro: number, power: number, protection: number, dataMix: number, handoff: number) {
    const timing = this.timing;
    const stages: Array<[number, string]> = [
      [timing.sectionStart, 'BOOT / STANDBY'],
      [timing.power, 'POWER LINE'],
      [timing.protection, 'PROTECTION'],
      [timing.pieces, 'PIECES / 05'],
      [timing.creation, 'OBJECT CREATION'],
      [timing.parameters, 'DATA PARAMETERS'],
      [timing.initialization, 'INITIALIZATION'],
    ];
    let stageIndex = 0;
    for (let i = 0; i < stages.length; i++) if (t >= stages[i][0]) stageIndex = i;
    const stageStart = stages[stageIndex][0];
    const stageAge = Math.max(0, t - stageStart);
    setText(this.stageWord, stages[stageIndex][1]);
    setOpacity(this.stageWord, intro * (0.2 + 0.8 * Math.exp(-stageAge * 2.6)) * (1 - handoff));
    const creationMix = smooth((t - timing.creation) / 0.42);
    setOpacity(this.boardCaption, intro * (1 - creationMix) * (1 - handoff));
    setText(this.boardCaption, power > 0.5 ? '45° COPPER ROUTING / POWER ONLINE' : '45° COPPER ROUTING / FABRICATION');
    setOpacity(this.objectCaption, smooth((t - timing.creation) / 0.18) * (1 - dataMix) * (1 - handoff));
    setOpacity(this.protectionCaption, smooth((t - timing.protection) / 0.12) * (1 - smooth((t - (timing.pieces - 0.15)) / 0.15)) * (1 - handoff));
    setOpacity(this.bootLog, intro * (1 - handoff));

    const lines = ['WORLD.EXECUTE / S01', `[00] BUS .............. ${power > 0.5 ? 'ONLINE' : 'IDLE'}`];
    if (t >= timing.power) lines.push('[01] POWER LINE ...... ENERGIZED');
    if (protection >= 0.999) lines.push('[02] PROTECTION ..... CLOSED');
    const placed = this.components.filter(c => t >= c.start + c.duration).length;
    if (placed > 0) lines.push(`[03] COMPONENTS ..... ${placed}/5`);
    const complete = this.solids.filter(s => t >= s.start + s.duration).length;
    if (complete > 0) lines.push(`[04] OBJECTS ........ ${complete}/5 · χ=2`);
    if (t >= timing.parameters) lines.push('[05] FAN_IN ......... 512');
    if (t >= timing.initialization) lines.push(`[06] HE INIT ........ ${String(this.visibleSampleCount).padStart(6, '0')}/262144`);
    const log = lines.join('\n');
    if (log !== this.lastBootLog) {
      this.bootLog.textContent = log;
      this.lastBootLog = log;
    }
    const liveRoutes = this.routes.filter(route => t >= route.start && smooth((t - route.start) / route.duration) > 0.001).length;
    const packetMode = this.ctx.reducedMotion ? 'HOLD' : 'FLOW';
    const telemetry = [
      `BUS ${(power * 5).toFixed(2)} V / ${power > 0.5 ? 'ONLINE' : 'ARMING'}`,
      `CLK ${this.bpm.toFixed(0)} BPM / ${(60000 / Math.max(1, this.bpm)).toFixed(1)} ms`,
      `TRACE ${String(liveRoutes).padStart(2, '0')}/${this.routes.length} · PKT ${this.routes.length * PACKET_STRIDE} ${packetMode}`,
      `HE ${String(this.visibleSampleCount).padStart(6, '0')}/262144`,
    ].join('\n');
    if (telemetry !== this.lastTelemetry) {
      this.bootTelemetry.textContent = telemetry;
      this.lastTelemetry = telemetry;
    }
    setOpacity(this.bootTelemetry, intro * (0.62 + power * 0.38) * (1 - handoff));
  }
}

export const s01: SceneModule = { id: 'S01', title: 'BOOT', create: () => new BootScene() };

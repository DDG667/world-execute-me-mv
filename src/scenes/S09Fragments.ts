import * as THREE from 'three';
import type { SceneContext, SceneModule } from '../core/types';
import { BaseScene } from './BaseScene';
import { DepthGrid, HoloFrame } from './DepthKit';
import { MotionHud, ParticleField } from './MotionKit';

const PAPER = '#eee7d5';
const RED = '#db493b';
const YELLOW = '#e6b52e';
const BLUE = '#316ac4';
const INK = '#07090c';
const HEAP_ROWS = [
  { offsets: [1, 5, 10, 13], sizes: [2, 3, 2, 2] },
  { offsets: [0, 5, 9, 14], sizes: [3, 2, 4, 2] },
  { offsets: [2, 7, 12], sizes: [3, 4, 2] },
  { offsets: [1, 4, 11], sizes: [2, 5, 3] },
] as const;
const CELL_PALETTE = [RED, YELLOW, BLUE, PAPER];
const ROOT_COLORS = [RED, YELLOW, '#75b7ff'];
const TAU = Math.PI * 2;
const SPARKS_PER_NODE = 3;
const TRAFFIC_PACKETS = 5;
const EDGE_PACKETS = 3;
const EDGE_ECHO_SEGMENTS = 5;
const EDGE_ARC_SEGMENTS = 4;
const CRACK_TIP_SPARKS = 2;
const CRACK_BRANCHES = 2;
const CELL_FLOW_POINTS = 6;
const RADAR_SCALE = 0.16;
const RADAR_SWEEP_POINTS = 9;
const BUS_BEAD_SIZE = 0.042;
const UP = new THREE.Vector3(0, 1, 0);

type Point2 = { x: number; y: number };

interface HeapBlock {
  id: number;
  row: number;
  index: number;
  start: number;
  size: number;
  target: number;
  group: THREE.Group;
  body: THREE.Mesh<THREE.BoxGeometry, THREE.MeshStandardMaterial>;
  label: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  canvas: HTMLCanvasElement;
  texture: THREE.CanvasTexture;
  lastAddress: number;
  width: number;
  height: number;
  depth: number;
  trail: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  dataLayers: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  addressTick: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
}

interface FractureCell {
  site: Point2;
  polygon: Point2[];
  centroid: Point2;
  group: THREE.Group;
  material: THREE.MeshStandardMaterial;
  baseColor: THREE.Color;
  thickness: number;
  tiltX: number;
  tiltY: number;
  outline: THREE.LineSegments<THREE.EdgesGeometry, THREE.LineBasicMaterial>;
  strata: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  edgeGlow: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;
  edgeGlowColors: Float32Array;
  edgeLight: number[];
  edgeFlow: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  edgeIndices: number[];
  edgeLengths: number[];
  staticLift: number;
  perimeter: number;
  flowOffset: number;
  flowRate: number;
  separationDelay: number;
  drift: Point2;
  rotation: number;
  lift: number;
}

interface GraphEdge {
  a: number;
  b: number;
  length: number;
  weight: number;
}

interface CrackEdge {
  edge: number;
  parent: number;
  child: number;
  distance: number;
  root: number;
}

interface ErrorEcho {
  line: THREE.LineLoop<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  delay: number;
  drift: number;
}

interface DistanceTag {
  mesh: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  node: number;
  distance: number;
}

interface FractureData {
  boundary: Point2[];
  sites: Point2[];
  cells: { site: Point2; polygon: Point2[]; centroid: Point2 }[];
  nodes: Point2[];
  edges: GraphEdge[];
  adjacency: { edge: number; other: number }[][];
  roots: number[];
  distance: number[];
  parent: number[];
  owner: number[];
  settledOrder: number[];
  tree: CrackEdge[];
  maxDistance: number;
}

interface SceneTiming {
  sectionStart: number;
  sectionEnd: number;
  l59: number;
  l60: number;
  l61: number;
  l62: number;
  fragmentStart: number;
  fragmentEnd: number;
  disheartenedStart: number;
}

interface FinalAttempt {
  x: number;
  strength: number;
  flash: number;
}

const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
const ctxAspect = (ctx: SceneContext) => ctx.height > 0 ? ctx.width / ctx.height : 16 / 9;
const smooth = (v: number) => {
  const x = clamp01(v);
  return x * x * (3 - 2 * x);
};
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/** Second erase attempt on the L62 beat: scans in from the right, reaches the
 *  locked cluster, then recoils without dropping a single reference. */
function finalAttempt(t: number, timing: SceneTiming): FinalAttempt {
  const start = timing.l62;
  const peak = timing.disheartenedStart - 0.56;
  const end = timing.disheartenedStart + 0.37;
  const enter = smooth((t - start) / Math.max(0.001, peak - start));
  const recoil = smooth((t - peak) / Math.max(0.001, end - peak));
  const strength = smooth((t - start) / 0.18) * (1 - smooth((t - (end - 0.22)) / 0.22));
  const flash = Math.exp(-Math.pow((t - peak) / 0.11, 2));
  return {
    x: lerp(lerp(2.95, -0.18, enter), 3.02, recoil),
    strength,
    flash,
  };
}

function mulberry32(seed: number) {
  return () => {
    let t = (seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash01(x: number, y: number, seed: number) {
  let h = Math.imul(x | 0, 0x45d9f3b) ^ Math.imul(y | 0, 0x119de1f3) ^ Math.imul(seed | 0, 0x27d4eb2d);
  h = Math.imul(h ^ (h >>> 16), 0x45d9f3b);
  h = Math.imul(h ^ (h >>> 16), 0x45d9f3b);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function beatPulse(t: number, beats: number[]) {
  let lo = 0;
  let hi = beats.length - 1;
  let found = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (beats[mid] <= t) {
      found = mid;
      lo = mid + 1;
    } else hi = mid - 1;
  }
  return found < 0 ? 0 : Math.exp(-Math.max(0, t - beats[found]) * 13);
}

function polygonCentroid(poly: Point2[]): Point2 {
  let twiceArea = 0;
  let x = 0;
  let y = 0;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % poly.length];
    const cross = a.x * b.y - b.x * a.y;
    twiceArea += cross;
    x += (a.x + b.x) * cross;
    y += (a.y + b.y) * cross;
  }
  if (Math.abs(twiceArea) < 1e-10) {
    return {
      x: poly.reduce((sum, p) => sum + p.x, 0) / poly.length,
      y: poly.reduce((sum, p) => sum + p.y, 0) / poly.length,
    };
  }
  return { x: x / (3 * twiceArea), y: y / (3 * twiceArea) };
}

/** Sutherland–Hodgman clipping by p's Voronoi half-plane against q. */
function clipVoronoi(poly: Point2[], p: Point2, q: Point2): Point2[] {
  const nx = q.x - p.x;
  const ny = q.y - p.y;
  const limit = (q.x * q.x + q.y * q.y - p.x * p.x - p.y * p.y) * 0.5;
  const value = (v: Point2) => nx * v.x + ny * v.y - limit;
  const output: Point2[] = [];
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % poly.length];
    const da = value(a);
    const db = value(b);
    const aInside = da <= 1e-10;
    const bInside = db <= 1e-10;
    if (aInside) output.push(a);
    if (aInside !== bInside) {
      const u = da / (da - db);
      output.push({ x: lerp(a.x, b.x, u), y: lerp(a.y, b.y, u) });
    }
  }
  return output;
}

function pointKey(p: Point2) {
  return `${Math.round(p.x * 1e5)},${Math.round(p.y * 1e5)}`;
}

function dijkstraForest(nodes: Point2[], edges: GraphEdge[], roots: number[]) {
  const adjacency: { edge: number; other: number }[][] = nodes.map(() => []);
  edges.forEach((edge, index) => {
    adjacency[edge.a].push({ edge: index, other: edge.b });
    adjacency[edge.b].push({ edge: index, other: edge.a });
  });
  const distance = nodes.map(() => Infinity);
  const parent = nodes.map(() => -1);
  const owner = nodes.map(() => -1);
  const settled = nodes.map(() => false);
  const settledOrder: number[] = [];
  roots.forEach((root, i) => {
    distance[root] = 0;
    owner[root] = i;
  });

  // Dense-array priority queue: exact Dijkstra, with node index as the tie-break.
  for (let step = 0; step < nodes.length; step++) {
    let u = -1;
    for (let v = 0; v < nodes.length; v++) {
      if (!settled[v] && (u < 0 || distance[v] < distance[u] - 1e-12 || (Math.abs(distance[v] - distance[u]) <= 1e-12 && v < u))) u = v;
    }
    if (u < 0 || !Number.isFinite(distance[u])) break;
    settled[u] = true;
    settledOrder.push(u);
    for (const link of adjacency[u]) {
      const v = link.other;
      if (settled[v]) continue;
      const candidate = distance[u] + edges[link.edge].weight;
      if (candidate < distance[v] - 1e-12) {
        distance[v] = candidate;
        parent[v] = u;
        owner[v] = owner[u];
      }
    }
  }

  const tree: CrackEdge[] = [];
  settledOrder.forEach(v => {
    if (parent[v] >= 0) tree.push({ edge: -1, parent: parent[v], child: v, distance: distance[v], root: owner[v] });
  });
  tree.forEach(crack => {
    crack.edge = edges.findIndex(edge => (edge.a === crack.parent && edge.b === crack.child) || (edge.a === crack.child && edge.b === crack.parent));
  });
  tree.sort((a, b) => a.distance - b.distance || a.child - b.child);
  return { adjacency, distance, parent, owner, settledOrder, tree, maxDistance: Math.max(...distance.filter(Number.isFinite)) };
}

function buildFractureData(): FractureData {
  const r = 2.25;
  const cut = 0.64;
  const boundary: Point2[] = [
    { x: -r + cut, y: -r }, { x: r - cut, y: -r },
    { x: r, y: -r + cut }, { x: r, y: r - cut },
    { x: r - cut, y: r }, { x: -r + cut, y: r },
    { x: -r, y: r - cut }, { x: -r, y: -r + cut },
  ];
  const random = mulberry32(0x59f0a6);
  const sites: Point2[] = [];
  let attempts = 0;
  while (sites.length < 24 && attempts++ < 12000) {
    const p = { x: lerp(-2.08, 2.08, random()), y: lerp(-2.08, 2.08, random()) };
    if (Math.abs(p.x) + Math.abs(p.y) > 2 * r - cut - 0.12) continue;
    if (sites.some(q => Math.hypot(p.x - q.x, p.y - q.y) < 0.43)) continue;
    sites.push(p);
  }

  const cells = sites.map(site => {
    let poly = boundary.map(p => ({ ...p }));
    for (const other of sites) {
      if (other === site) continue;
      poly = clipVoronoi(poly, site, other);
      if (poly.length === 0) break;
    }
    return { site, polygon: poly, centroid: polygonCentroid(poly) };
  });

  const nodes: Point2[] = [];
  const nodeIndex = new Map<string, number>();
  const edges: GraphEdge[] = [];
  const edgeIndex = new Map<string, number>();
  const indexOf = (p: Point2) => {
    const key = pointKey(p);
    let index = nodeIndex.get(key);
    if (index === undefined) {
      index = nodes.length;
      nodeIndex.set(key, index);
      nodes.push(p);
    }
    return index;
  };
  cells.forEach(cell => {
    for (let i = 0; i < cell.polygon.length; i++) {
      const a = cell.polygon[i];
      const b = cell.polygon[(i + 1) % cell.polygon.length];
      const ia = indexOf(a);
      const ib = indexOf(b);
      const key = ia < ib ? `${ia}:${ib}` : `${ib}:${ia}`;
      if (edgeIndex.has(key)) continue;
      const length = Math.hypot(a.x - b.x, a.y - b.y);
      const mx = Math.round((a.x + b.x) * 500);
      const my = Math.round((a.y + b.y) * 500);
      const weakness = 0.72 + 1.25 * hash01(mx, my, 0x51a9);
      edgeIndex.set(key, edges.length);
      edges.push({ a: ia, b: ib, length, weight: length * weakness });
    }
  });

  const nearest = (x: number, y: number) => {
    let best = 0;
    let bestDistance = Infinity;
    nodes.forEach((p, i) => {
      const d = (p.x - x) ** 2 + (p.y - y) ** 2;
      if (d < bestDistance) {
        best = i;
        bestDistance = d;
      }
    });
    return best;
  };
  const roots = [...new Set([nearest(-2.24, -1.42), nearest(-2.24, 0), nearest(-2.24, 1.42)])];
  return { boundary, sites, cells, nodes, edges, roots, ...dijkstraForest(nodes, edges, roots) };
}

function writeQuad(target: Float32Array, offset: number, a: Point2, b: Point2, width: number, z: number) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const length = Math.hypot(dx, dy) || 1;
  const nx = (-dy / length) * width * 0.5;
  const ny = (dx / length) * width * 0.5;
  const vertices = [
    a.x + nx, a.y + ny, z, a.x - nx, a.y - ny, z, b.x + nx, b.y + ny, z,
    b.x + nx, b.y + ny, z, a.x - nx, a.y - ny, z, b.x - nx, b.y - ny, z,
  ];
  target.set(vertices, offset);
}

class S09Fragments extends BaseScene {
  id = 'S09';
  title = 'FRAGMENTS';

  private fracture = buildFractureData();
  private blocks: HeapBlock[] = [];
  private cells: FractureCell[] = [];
  private heap = new THREE.Group();
  private fractureRig = new THREE.Group();
  private shards = new THREE.Group();
  private graph = new THREE.Group();
  private heapReadout!: HTMLElement;
  private graphReadout!: HTMLElement;
  private operationReadout!: HTMLElement;
  private disheartened!: HTMLElement;
  private phaseLabel!: HTMLElement;
  private heapTitle!: HTMLElement;
  private graphTitle!: HTMLElement;
  private equationVoronoi!: HTMLElement;
  private equationDijkstra!: HTMLElement;
  private secondaryTelemetry!: HTMLElement;
  private heapCursor!: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private freeCursor!: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private heapScanner!: THREE.Mesh<THREE.BoxGeometry, THREE.MeshBasicMaterial>;
  private heapScanTrail!: THREE.Mesh<THREE.BoxGeometry, THREE.MeshBasicMaterial>;
  private trafficStreams!: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private trafficBeads!: THREE.InstancedMesh<THREE.IcosahedronGeometry, THREE.MeshBasicMaterial>;
  private trafficPositions!: Float32Array;
  private trafficColors!: Float32Array;
  private readonly busBeadTransform = new THREE.Object3D();
  private readonly allocColor = new THREE.Color(YELLOW);
  private readonly freeColor = new THREE.Color(ROOT_COLORS[2]);
  private readonly busColor = new THREE.Color();
  private eraseBeam!: THREE.Mesh<THREE.BoxGeometry, THREE.MeshBasicMaterial>;
  private eraseAura!: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private eraseHead!: THREE.Mesh<THREE.BoxGeometry, THREE.MeshBasicMaterial>;
  private graphEdges!: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private graphEdges3D!: THREE.InstancedMesh<THREE.CylinderGeometry, THREE.MeshBasicMaterial>;
  private edgePulses!: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private edgePulsePositions!: Float32Array;
  private edgePulseColors!: Float32Array;
  private readonly treeDirections = new Map<number, number>();
  private readonly crackByEdge = new Map<number, CrackEdge>();
  private readonly nodeColor = new THREE.Color();
  private readonly crackColor = new THREE.Color();
  private readonly radarColor = new THREE.Color();
  private readonly pulseColor = new THREE.Color();
  private readonly errorColor = new THREE.Color(RED);
  private readonly attemptTint = new THREE.Color('#28333d');
  private graphNodes!: THREE.InstancedMesh<THREE.IcosahedronGeometry, THREE.MeshBasicMaterial>;
  private crackCore!: THREE.InstancedMesh<THREE.CylinderGeometry, THREE.MeshBasicMaterial>;
  private crackGlow!: THREE.InstancedMesh<THREE.CylinderGeometry, THREE.MeshBasicMaterial>;
  private crackBranches!: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private wavefront!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private waveRings!: THREE.InstancedMesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
  private settlementHalos!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private settlementSparks!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private branchPositions!: Float32Array;
  private branchColors!: Float32Array;
  private haloPositions!: Float32Array;
  private haloColors!: Float32Array;
  private haloSizes!: Float32Array;
  private haloAlphas!: Float32Array;
  private wavePositions!: Float32Array;
  private waveColors!: Float32Array;
  private waveSizes!: Float32Array;
  private sparkPositions!: Float32Array;
  private sparkColors!: Float32Array;
  private sparkSizes!: Float32Array;
  private errorEchoes: ErrorEcho[] = [];
  private readonly ringTransform = new THREE.Object3D();
  private readonly ringColor = new THREE.Color();
  private readonly segmentTransform = new THREE.Object3D();
  private readonly segmentStart = new THREE.Vector3();
  private readonly segmentEnd = new THREE.Vector3();
  private readonly segmentDirection = new THREE.Vector3();
  private readonly crackTip = new THREE.Vector3();
  private readonly branchStart = new THREE.Vector3();
  private readonly branchEnd = new THREE.Vector3();
  private weightFloor = 0;
  private weightSpan = 1;
  private cameraDistance = 8.4;
  private depthGrid!: DepthGrid;
  private holoFrame!: HoloFrame;
  private particleField!: ParticleField;
  private motionHud!: MotionHud;
  private hudCode!: HTMLElement;
  private lastHudCode = '';
  private orderTags: DistanceTag[] = [];
  private radar!: THREE.Group;
  private radarSweep!: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;
  private radarSweepPositions!: Float32Array;
  private radarNodes!: THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial>;
  private radarNodePositions!: Float32Array;
  private radarNodeColors!: Float32Array;

  private backdrop!: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  private heapX = -3.58;
  private heapWidth = 3.12;
  private heapRowHeight = 0.37;
  private heapTop = 1.38;
  private lastReadout = '';
  private lastGraphReadout = '';
  private lastOperation = '';
  private lastSecondaryTelemetry = '';

  constructor() {
    super(true, 42);
    this.camera.position.set(0, 0, this.cameraDistance);
    this.fractureRig.position.set(2.48, 0.06, 0);
    this.root.add(this.heap, this.fractureRig);
    this.fractureRig.add(this.shards, this.graph);
    this.heapCursor = new THREE.Mesh(
      new THREE.PlaneGeometry(0.022, 2.53),
      new THREE.MeshBasicMaterial({ color: PAPER, transparent: true, opacity: 0.85, blending: THREE.AdditiveBlending, depthWrite: false }),
    );
    this.freeCursor = new THREE.Mesh(
      new THREE.PlaneGeometry(0.018, 2.53),
      new THREE.MeshBasicMaterial({ color: BLUE, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false }),
    );
    this.heapCursor.position.z = 0.8;
    this.freeCursor.position.z = 0.79;
    this.heap.add(this.heapCursor, this.freeCursor);
    this.eraseBeam = new THREE.Mesh(
      new THREE.BoxGeometry(0.055, 4.7, 0.52),
      new THREE.MeshBasicMaterial({ color: PAPER, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }),
    );
    this.eraseBeam.position.z = 0.58;
    this.eraseAura = new THREE.Mesh(
      new THREE.PlaneGeometry(0.34, 4.7),
      new THREE.MeshBasicMaterial({ color: YELLOW, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }),
    );
    this.eraseHead = new THREE.Mesh(
      new THREE.BoxGeometry(0.58, 0.035, 0.5),
      new THREE.MeshBasicMaterial({ color: PAPER, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }),
    );
    this.eraseAura.position.z = 0.7;
    this.eraseAura.renderOrder = 12;
    this.eraseHead.position.z = 0.62;
    this.eraseHead.renderOrder = 13;
    this.graph.add(this.eraseBeam, this.eraseAura, this.eraseHead);
  }

  init(ctx: SceneContext): void {
    super.init(ctx);
    this.buildLights();
    this.buildBackdrop();
    this.buildDepth();
    this.buildHeap();
    this.buildFracture();
    this.buildGraph();
    this.buildOverlay();
    this.buildMotion();
    this.scene.fog = new THREE.FogExp2('#05070a', 0.012);
    this.resize(ctx.width, ctx.height);
  }

  private buildBackdrop() {
    const material = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uAspect: { value: ctxAspect(this.ctx) },
        uDistress: { value: 0 },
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
        uniform float uTime;
        uniform float uAspect;
        uniform float uDistress;
        float line(float value, float width) {
          float d = abs(fract(value - 0.5) - 0.5);
          return 1.0 - smoothstep(width, width * 2.0, d);
        }
        void main() {
          vec2 p = vUv - 0.5;
          p.x *= uAspect;
          float r = length(p);
          vec3 color = vec3(0.016, 0.025, 0.038);
          color += vec3(0.018, 0.038, 0.065) * exp(-3.8 * length(p - vec2(0.33, 0.02)));
          color += vec3(0.055, 0.009, 0.006) * uDistress * exp(-4.5 * length(p - vec2(-0.22, -0.18)));
          float grid = max(line(vUv.x * 32.0, 0.012), line(vUv.y * 18.0, 0.012));
          color += vec3(0.025, 0.04, 0.052) * grid * 0.32;
          float scan = 0.5 + 0.5 * sin(vUv.y * 950.0);
          color *= 0.975 + 0.025 * scan;
          color *= 1.0 - smoothstep(0.32, 0.82, r) * 0.72;
          gl_FragColor = vec4(color, 1.0);
        }
      `,
      depthWrite: false,
      depthTest: false,
    });
    this.backdrop = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
    this.backdrop.frustumCulled = false;
    this.backdrop.renderOrder = -100;
    this.scene.add(this.backdrop);
  }

  private buildDepth() {
    this.depthGrid = new DepthGrid(this.scene, 16, '#23465b', -2.48);
    this.depthGrid.setOpacity(0.2);
    this.holoFrame = new HoloFrame(this.scene, 5.25, 5.25, '#315a70');
    this.fractureRig.add(this.holoFrame.group);
    this.holoFrame.group.position.set(0, 0, -0.48);
    this.holoFrame.setOpacity(0.24);
    this.addDisposer(() => this.depthGrid.dispose());
    this.addDisposer(() => this.holoFrame.dispose());
  }

  private buildLights() {
    this.scene.add(new THREE.AmbientLight('#b7c6d8', 1.45));
    const key = new THREE.DirectionalLight('#fff1d2', 3.4);
    key.position.set(-3, 6, 8);
    const rim = new THREE.DirectionalLight(BLUE, 2.2);
    rim.position.set(6, -1, 4);
    const red = new THREE.PointLight(RED, 9, 12, 2);
    red.position.set(3.5, -2.8, 3);
    const bevel = new THREE.DirectionalLight('#ffe6c2', 0.95);
    bevel.position.set(-4.5, 3.5, -5.5);
    const kick = new THREE.DirectionalLight('#a8ccff', 0.45);
    kick.position.set(3.5, -4.5, 5.5);
    this.root.add(key, rim, red, bevel, kick);
  }

  private textTexture(text: string, color = PAPER, fontSize = 44, aspect = 4) {
    const height = 96;
    const width = Math.max(128, Math.min(2048, Math.round(height * aspect)));
    return this.canvasTexture(width, height, c => {
      c.clearRect(0, 0, width, height);
      c.fillStyle = color;
      c.font = `500 ${fontSize}px "IBM Plex Mono", monospace`;
      c.textAlign = 'center';
      c.textBaseline = 'middle';
      c.fillText(text, width / 2, height / 2);
    });
  }

  private textPlane(text: string, width: number, height: number, color = PAPER, fontSize = 44) {
    const texture = this.textTexture(text, color, fontSize, width / height);
    const material = new THREE.MeshBasicMaterial({ map: texture, transparent: true, depthWrite: false, side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width, height), material);
    mesh.renderOrder = 8;
    return mesh;
  }

  private buildHeap() {
    const panel = new THREE.Mesh(
      new THREE.PlaneGeometry(3.7, 3.72),
      new THREE.MeshBasicMaterial({ color: '#0b1118', transparent: true, opacity: 0.74, depthWrite: false }),
    );
    panel.position.set(this.heapX, 0.03, -0.5);
    this.heap.add(panel);

    const borderPoints = [
      new THREE.Vector3(this.heapX - 1.85, -1.83, -0.44), new THREE.Vector3(this.heapX + 1.85, -1.83, -0.44),
      new THREE.Vector3(this.heapX + 1.85, 1.89, -0.44), new THREE.Vector3(this.heapX - 1.85, 1.89, -0.44),
      new THREE.Vector3(this.heapX - 1.85, -1.83, -0.44),
    ];
    this.heap.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(borderPoints), new THREE.LineBasicMaterial({ color: '#637585', transparent: true, opacity: 0.32 })));

    const rowLabelX = this.heapX - 1.58;
    HEAP_ROWS.forEach((row, rowIndex) => {
      const y = this.heapTop - rowIndex * 0.72;
      const base = rowIndex * 0x4000;
      const rowLabel = this.textPlane(`0x${base.toString(16).toUpperCase().padStart(4, '0')}`, 0.58, 0.14, '#91a2b2', 36);
      rowLabel.position.set(rowLabelX, y + 0.29, 0.1);
      this.heap.add(rowLabel);

      const gridPoints: THREE.Vector3[] = [];
      for (let k = 0; k <= 16; k++) {
        const x = this.heapX - this.heapWidth / 2 + k / 16 * this.heapWidth;
        gridPoints.push(new THREE.Vector3(x, y - this.heapRowHeight / 2, -0.1), new THREE.Vector3(x, y + this.heapRowHeight / 2, -0.1));
      }
      const grid = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(gridPoints), new THREE.LineBasicMaterial({ color: '#344453', transparent: true, opacity: 0.34 }));
      this.heap.add(grid);

      const backing = new THREE.Mesh(
        new THREE.PlaneGeometry(this.heapWidth, this.heapRowHeight),
        new THREE.MeshBasicMaterial({ color: '#111b25', transparent: true, opacity: 0.95 }),
      );
      backing.position.set(this.heapX, y, -0.12);
      this.heap.add(backing);

      let target = 0;
      row.offsets.forEach((start, index) => {
        const size = row.sizes[index];
        const width = size / 16 * this.heapWidth;
        const height = 0.23 + size * 0.025;
        const depth = 0.16 + size * 0.05;
        const group = new THREE.Group();
        const color = CELL_PALETTE[(rowIndex + index) % CELL_PALETTE.length];
        const geometry = new THREE.BoxGeometry(width - 0.025, height, depth);
        const material = new THREE.MeshStandardMaterial({ color, roughness: 0.42, metalness: 0.16, emissive: color, emissiveIntensity: 0.075 });
        const body = new THREE.Mesh(geometry, material);
        group.add(body);

        const canvas = document.createElement('canvas');
        canvas.width = 320;
        canvas.height = 96;
        const texture = new THREE.CanvasTexture(canvas);
        texture.colorSpace = THREE.SRGBColorSpace;
        texture.minFilter = THREE.LinearFilter;
        const label = new THREE.Mesh(
          new THREE.PlaneGeometry(Math.min(width - 0.04, 0.72), 0.25),
          new THREE.MeshBasicMaterial({ map: texture, transparent: true, depthWrite: false }),
        );
        label.position.z = depth / 2 + 0.012;
        label.renderOrder = 5;
        group.add(label);

        const layerVertices: number[] = [];
        const layerCount = Math.min(4, size);
        for (let layer = 0; layer < layerCount; layer++) {
          const ly = layerCount === 1 ? 0 : (layer / (layerCount - 1) - 0.5) * height * 0.64;
          const lz = depth / 2 + 0.018;
          layerVertices.push(-width * 0.45, ly, lz, width * 0.45, ly, lz);
          for (let bit = 0; bit < 4; bit++) {
            const lx = -width * 0.4 + bit * width * 0.265;
            const tick = height * (0.035 + hash01(rowIndex * 16 + start + bit, layer, 0x59d8) * 0.035);
            layerVertices.push(lx, ly - tick, lz, lx, ly + tick, lz);
          }
        }
        const dataLayers = new THREE.LineSegments(
          new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(layerVertices, 3)),
          new THREE.LineBasicMaterial({ color: PAPER, transparent: true, opacity: 0.18, blending: THREE.AdditiveBlending, depthWrite: false }),
        );
        dataLayers.renderOrder = 6;
        group.add(dataLayers);

        const initialX = this.heapX - this.heapWidth / 2 + (start + size / 2) / 16 * this.heapWidth;
        group.position.set(initialX, y, 0.18);
        this.heap.add(group);

        const trail = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
          new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.22, blending: THREE.AdditiveBlending, depthWrite: false }),
        );
        trail.position.z = 0.03;
        this.heap.add(trail);

        const addressTick = new THREE.Mesh(
          new THREE.PlaneGeometry(0.018, this.heapRowHeight * 0.92),
          new THREE.MeshBasicMaterial({ color: PAPER, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }),
        );
        addressTick.position.z = 0.34;
        addressTick.renderOrder = 6;
        addressTick.visible = false;
        this.heap.add(addressTick);

        const block: HeapBlock = {
          id: this.blocks.length,
          row: rowIndex,
          index,
          start,
          size,
          target,
          group,
          body,
          label,
          canvas,
          texture,
          lastAddress: -1,
          width,
          height,
          depth,
          trail,
          dataLayers,
          addressTick,
        };
        this.blocks.push(block);
        this.drawHeapLabel(block, base + start * 1024);
        target += size;
      });
    });

    this.heapScanner = new THREE.Mesh(
      new THREE.BoxGeometry(0.022, this.heapRowHeight * 1.1, 0.58),
      new THREE.MeshBasicMaterial({ color: '#9ed8ff', transparent: true, opacity: 0.72, blending: THREE.AdditiveBlending, depthWrite: false }),
    );
    this.heapScanTrail = new THREE.Mesh(
      new THREE.BoxGeometry(0.1, this.heapRowHeight * 1.06, 0.72),
      new THREE.MeshBasicMaterial({ color: BLUE, transparent: true, opacity: 0.12, blending: THREE.AdditiveBlending, depthWrite: false }),
    );
    this.heapScanner.position.z = 0.44;
    this.heapScanTrail.position.z = 0.36;
    this.heapScanner.renderOrder = 9;
    this.heapScanTrail.renderOrder = 8;
    this.heap.add(this.heapScanner, this.heapScanTrail);

    const busX = this.heapX + this.heapWidth / 2 + 0.12;
    const busPoints = [
      new THREE.Vector3(busX, 1.53, 0.04), new THREE.Vector3(busX, -1.43, 0.04),
      new THREE.Vector3(busX, 1.53, 0.04), new THREE.Vector3(this.heapX + this.heapWidth / 2, 1.53, 0.04),
      new THREE.Vector3(busX, -1.43, 0.04), new THREE.Vector3(this.heapX + this.heapWidth / 2, -1.43, 0.04),
    ];
    this.heap.add(new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints(busPoints),
      new THREE.LineBasicMaterial({ color: '#7590a3', transparent: true, opacity: 0.26, depthWrite: false }),
    ));
    const allocTag = this.textPlane('ALLOC', 0.34, 0.1, YELLOW, 30);
    allocTag.position.set(busX + 0.26, 1.5, 0.08);
    const freeTag = this.textPlane('FREE', 0.32, 0.1, '#75b7ff', 30);
    freeTag.position.set(busX + 0.25, -1.47, 0.08);
    this.heap.add(allocTag, freeTag);

    const trafficVertices = HEAP_ROWS.length * 2 * TRAFFIC_PACKETS * 2;
    this.trafficPositions = new Float32Array(trafficVertices * 3);
    this.trafficColors = new Float32Array(trafficVertices * 3);
    const trafficGeometry = new THREE.BufferGeometry();
    trafficGeometry.setAttribute('position', new THREE.BufferAttribute(this.trafficPositions, 3).setUsage(THREE.DynamicDrawUsage));
    trafficGeometry.setAttribute('color', new THREE.BufferAttribute(this.trafficColors, 3).setUsage(THREE.DynamicDrawUsage));
    this.trafficStreams = new THREE.LineSegments(
      trafficGeometry,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.82, blending: THREE.AdditiveBlending, depthWrite: false }),
    );
    this.trafficStreams.frustumCulled = false;
    this.trafficStreams.renderOrder = 10;
    this.heap.add(this.trafficStreams);

    const beadCount = HEAP_ROWS.length * 2 * TRAFFIC_PACKETS;
    this.trafficBeads = new THREE.InstancedMesh(
      new THREE.IcosahedronGeometry(BUS_BEAD_SIZE, 1),
      new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false }),
      beadCount,
    );
    this.trafficBeads.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.trafficBeads.frustumCulled = false;
    this.trafficBeads.renderOrder = 11;
    for (let bead = 0; bead < beadCount; bead++) {
      this.busBeadTransform.scale.setScalar(0);
      this.busBeadTransform.updateMatrix();
      this.trafficBeads.setMatrixAt(bead, this.busBeadTransform.matrix);
      this.trafficBeads.setColorAt(bead, this.busColor.set(PAPER));
    }
    this.trafficBeads.instanceMatrix.needsUpdate = true;
    if (this.trafficBeads.instanceColor) this.trafficBeads.instanceColor.needsUpdate = true;
    this.heap.add(this.trafficBeads);
    this.addDisposer(() => this.trafficBeads.dispose());

    const ruler = this.textPlane('0x0000  +  1 KiB / CELL                                     0xFFFF', 3.12, 0.14, '#758899', 28);
    ruler.position.set(this.heapX, -1.62, 0.1);
    this.heap.add(ruler);
    const caption = this.textPlane('LIVE ALLOCATIONS  /  FIRST-FIT COMPACTION', 3.12, 0.14, '#c5d0d8', 32);
    caption.position.set(this.heapX, 1.67, 0.1);
    this.heap.add(caption);
  }

  private drawHeapLabel(block: HeapBlock, address: number) {
    if (block.lastAddress === address) return;
    block.lastAddress = address;
    const c = block.canvas.getContext('2d')!;
    c.clearRect(0, 0, block.canvas.width, block.canvas.height);
    const light = [YELLOW, PAPER].includes(CELL_PALETTE[(block.row + block.index) % CELL_PALETTE.length]);
    c.fillStyle = light ? INK : '#fff8e9';
    c.font = '500 42px "IBM Plex Mono", monospace';
    c.textAlign = 'center';
    c.textBaseline = 'middle';
    c.fillText(`0x${address.toString(16).toUpperCase().padStart(4, '0')}`, 160, 35);
    c.font = '400 24px "IBM Plex Mono", monospace';
    c.fillText(`B${String(block.id + 1).padStart(2, '0')} · ${block.size}K`, 160, 74);
    block.texture.needsUpdate = true;
  }

  private buildFracture() {
    this.graph.position.z = 0.08;

    const glowTexture = this.canvasTexture(256, 256, c => {
      const gradient = c.createRadialGradient(128, 128, 12, 128, 128, 128);
      gradient.addColorStop(0, '#316ac433');
      gradient.addColorStop(0.55, '#316ac414');
      gradient.addColorStop(1, '#316ac400');
      c.fillStyle = gradient;
      c.fillRect(0, 0, 256, 256);
    });
    const glow = new THREE.Mesh(
      new THREE.PlaneGeometry(6.1, 6.1),
      new THREE.MeshBasicMaterial({ map: glowTexture, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    glow.position.set(0, 0, -1.2);
    this.fractureRig.add(glow);

    const silhouette = new THREE.Shape();
    this.fracture.boundary.forEach((p, i) => i ? silhouette.lineTo(p.x, p.y) : silhouette.moveTo(p.x, p.y));
    silhouette.closePath();
    const back = new THREE.Mesh(
      new THREE.ExtrudeGeometry(silhouette, { depth: 0.22, bevelEnabled: true, bevelSize: 0.045, bevelThickness: 0.035, bevelSegments: 2, steps: 1 }),
      new THREE.MeshStandardMaterial({ color: '#101923', roughness: 0.62, metalness: 0.28 }),
    );
    back.position.z = -0.32;
    this.shards.add(back);
    const backEdges = new THREE.LineSegments(
      new THREE.EdgesGeometry(back.geometry, 24),
      new THREE.LineBasicMaterial({ color: '#6b7f90', transparent: true, opacity: 0.42 }),
    );
    backEdges.position.copy(back.position);
    this.shards.add(backEdges);

    const nodeByPoint = new Map(this.fracture.nodes.map((p, index) => [pointKey(p), index]));
    const edgeByNodes = new Map(this.fracture.edges.map((edge, index) => {
      const key = edge.a < edge.b ? `${edge.a}:${edge.b}` : `${edge.b}:${edge.a}`;
      return [key, index] as const;
    }));
    const random = mulberry32(0xf12a9);
    this.fracture.cells.forEach((cell, index) => {
      const shape = new THREE.Shape();
      cell.polygon.forEach((p, i) => i ? shape.lineTo(p.x, p.y) : shape.moveTo(p.x, p.y));
      shape.closePath();
      const thickness = 0.22 + hash01(index, 4, 0x59f1) * 0.26;
      const geometry = new THREE.ExtrudeGeometry(shape, {
        depth: thickness,
        bevelEnabled: true,
        bevelSegments: 3,
        steps: 1,
        bevelSize: 0.022,
        bevelThickness: 0.024,
        curveSegments: 1,
      });
      geometry.computeVertexNormals();
      const color = CELL_PALETTE[(index * 7 + Math.floor(index / 4)) % CELL_PALETTE.length];
      const material = new THREE.MeshStandardMaterial({
        color,
        roughness: 0.46,
        metalness: 0.18,
        emissive: color,
        emissiveIntensity: 0.035,
        side: THREE.DoubleSide,
        transparent: true,
      });
      material.color.multiplyScalar(0.88);
      const baseColor = material.color.clone();
      const mesh = new THREE.Mesh(geometry, material);
      mesh.position.z = 0.02;
      const outline = new THREE.LineSegments(
        new THREE.EdgesGeometry(geometry, 18),
        new THREE.LineBasicMaterial({ color: PAPER, transparent: true, opacity: 0.52 }),
      );
      outline.position.copy(mesh.position);
      const strataVertices: number[] = [];
      for (let ring = 0; ring < 2; ring++) {
        const inset = 0.78 - ring * 0.18;
        for (let edge = 0; edge < cell.polygon.length; edge++) {
          const a = cell.polygon[edge];
          const b = cell.polygon[(edge + 1) % cell.polygon.length];
          const az = thickness + 0.04;
          strataVertices.push(
            lerp(cell.centroid.x, a.x, inset), lerp(cell.centroid.y, a.y, inset), az,
            lerp(cell.centroid.x, b.x, inset), lerp(cell.centroid.y, b.y, inset), az,
          );
        }
      }
      const strata = new THREE.LineSegments(
        new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(strataVertices, 3)),
        new THREE.LineBasicMaterial({ color: '#d6e8ef', transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }),
      );
      strata.renderOrder = 7;
      const edgeGlowPositions = new Float32Array(cell.polygon.length * 18);
      const edgeGlowColors = new Float32Array(cell.polygon.length * 18);
      const edgeIndices = cell.polygon.map((p, edge) => {
        const a = nodeByPoint.get(pointKey(p)) ?? -1;
        const b = nodeByPoint.get(pointKey(cell.polygon[(edge + 1) % cell.polygon.length])) ?? -1;
        if (a < 0 || b < 0) return -1;
        return edgeByNodes.get(a < b ? `${a}:${b}` : `${b}:${a}`) ?? -1;
      });
      const edgeLight = cell.polygon.map((p, edge) => {
        const q = cell.polygon[(edge + 1) % cell.polygon.length];
        const mx = (p.x + q.x) * 0.5 - cell.centroid.x;
        const my = (p.y + q.y) * 0.5 - cell.centroid.y;
        const norm = Math.hypot(mx, my) || 1;
        const nx = mx / norm;
        const ny = my / norm;
        const key = Math.max(0, nx * -0.55 + ny * 0.72);
        const fill = Math.max(0, nx * 0.55 - ny * 0.58);
        return clamp01(0.42 + key * 0.78 + fill * 0.24);
      });
      cell.polygon.forEach((p, edge) => {
        writeQuad(edgeGlowPositions, edge * 18, p, cell.polygon[(edge + 1) % cell.polygon.length], 0.055, thickness + 0.06);
        const lit = 0.55 + edgeLight[edge] * 0.7;
        for (let vertex = 0; vertex < 6; vertex++) {
          edgeGlowColors.set([material.color.r * lit, material.color.g * lit, material.color.b * lit], edge * 18 + vertex * 3);
        }
      });
      const edgeGlowGeometry = new THREE.BufferGeometry();
      edgeGlowGeometry.setAttribute('position', new THREE.BufferAttribute(edgeGlowPositions, 3));
      edgeGlowGeometry.setAttribute('color', new THREE.BufferAttribute(edgeGlowColors, 3).setUsage(THREE.DynamicDrawUsage));
      const edgeGlow = new THREE.Mesh(
        edgeGlowGeometry,
        new THREE.MeshBasicMaterial({ color: '#ffffff', vertexColors: true, transparent: true, opacity: 0, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false }),
      );
      edgeGlow.renderOrder = 7;

      const edgeLengths = cell.polygon.map((p, edge) => Math.hypot(
        cell.polygon[(edge + 1) % cell.polygon.length].x - p.x,
        cell.polygon[(edge + 1) % cell.polygon.length].y - p.y,
      ));
      const perimeter = edgeLengths.reduce((sum, value) => sum + value, 0);
      const flowPositions = new Float32Array(CELL_FLOW_POINTS * 3);
      const flowColors = new Float32Array(CELL_FLOW_POINTS * 3);
      const flowColor = new THREE.Color(PAPER);
      for (let point = 0; point < CELL_FLOW_POINTS; point++) {
        const fade = 1 - point / (CELL_FLOW_POINTS - 1);
        flowColors.set([flowColor.r * fade, flowColor.g * fade, flowColor.b * fade], point * 3);
      }
      const flowGeometry = new THREE.BufferGeometry();
      flowGeometry.setAttribute('position', new THREE.BufferAttribute(flowPositions, 3).setUsage(THREE.DynamicDrawUsage));
      flowGeometry.setAttribute('color', new THREE.BufferAttribute(flowColors, 3));
      const edgeFlow = new THREE.Line(
        flowGeometry,
        new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }),
      );
      edgeFlow.frustumCulled = false;
      edgeFlow.renderOrder = 9;
      const group = new THREE.Group();
      group.add(mesh, outline, strata, edgeGlow, edgeFlow);
      this.shards.add(group);

      const length = Math.hypot(cell.centroid.x, cell.centroid.y) || 1;
      const radial = 0.16 + random() * 0.24;
      const tangent = (random() - 0.5) * 0.28;
      this.cells.push({
        site: cell.site,
        polygon: cell.polygon,
        centroid: cell.centroid,
        group,
        material,
        baseColor,
        thickness,
        tiltX: (hash01(index, 8, 0x59f1) - 0.5) * 0.32,
        tiltY: (hash01(index, 9, 0x59f1) - 0.5) * 0.4,
        outline,
        strata,
        edgeGlow,
        edgeGlowColors,
        edgeLight,
        edgeFlow,
        edgeIndices,
        edgeLengths,
        staticLift: (hash01(index, 12, 0x59f1) - 0.5) * 0.07,
        perimeter,
        flowOffset: hash01(index, 0, 0x59f1),
        flowRate: 0.12 + hash01(index, 1, 0x59f1) * 0.08,
        separationDelay: hash01(index, 7, 0x59f1) * 0.18,
        drift: {
          x: cell.centroid.x / length * radial - cell.centroid.y / length * tangent,
          y: cell.centroid.y / length * radial + cell.centroid.x / length * tangent,
        },
        rotation: (random() - 0.5) * 0.26,
        lift: 0.1 + random() * 0.34,
      });
    });

    const seedPositions = new Float32Array(this.fracture.sites.length * 3);
    this.fracture.sites.forEach((p, i) => {
      seedPositions.set([p.x, p.y, 0.5], i * 3);
    });
    const seeds = new THREE.Points(
      new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(seedPositions, 3)),
      new THREE.PointsMaterial({ color: PAPER, size: 1.8, sizeAttenuation: false, transparent: true, opacity: 0.8, depthWrite: false }),
    );
    seeds.renderOrder = 7;
    this.shards.add(seeds);

    const dimension = this.textPlane('OBJECT  world.bin   /   24 VORONOI CELLS', 3.55, 0.16, '#c9d4db', 30);
    dimension.position.set(-3.6, 2.8, 0.2);
    this.fractureRig.add(dimension);

    for (let i = 0; i < 3; i++) {
      const points = this.fracture.boundary.map(p => new THREE.Vector3(p.x, p.y, 1.04 + i * 0.008));
      const line = new THREE.LineLoop(
        new THREE.BufferGeometry().setFromPoints(points),
        new THREE.LineBasicMaterial({ color: i === 1 ? YELLOW : RED, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }),
      );
      line.visible = false;
      line.renderOrder = 13;
      this.graph.add(line);
      this.errorEchoes.push({ line, delay: i * 0.085, drift: (i - 1) * 0.014 });
    }
  }

  private nodeZ(node: number) {
    return 0.4 + hash01(node, 13, 0x59d8) * 0.1;
  }

  private edgeWeightUnit(edge: GraphEdge) {
    return clamp01((edge.weight / edge.length - this.weightFloor) / this.weightSpan);
  }

  private setNetworkPoint(edgeIndex: number, u: number, target: THREE.Vector3) {
    const edge = this.fracture.edges[edgeIndex];
    const a = this.fracture.nodes[edge.a];
    const b = this.fracture.nodes[edge.b];
    const arch = Math.sin(clamp01(u) * Math.PI) * (0.065 + this.edgeWeightUnit(edge) * 0.12);
    target.set(lerp(a.x, b.x, u), lerp(a.y, b.y, u), lerp(this.nodeZ(edge.a), this.nodeZ(edge.b), u) + arch);
  }

  private writeNetworkPoint(target: Float32Array, offset: number, edgeIndex: number, u: number) {
    this.setNetworkPoint(edgeIndex, u, this.segmentStart);
    target.set([this.segmentStart.x, this.segmentStart.y, this.segmentStart.z], offset);
  }

  private setSegment(mesh: THREE.InstancedMesh, index: number, radius: number) {
    if (radius <= 0) {
      this.segmentTransform.scale.setScalar(0);
      this.segmentTransform.updateMatrix();
      mesh.setMatrixAt(index, this.segmentTransform.matrix);
      return;
    }
    this.segmentDirection.subVectors(this.segmentEnd, this.segmentStart);
    const length = this.segmentDirection.length();
    this.segmentTransform.position.copy(this.segmentStart).add(this.segmentEnd).multiplyScalar(0.5);
    this.segmentTransform.quaternion.setFromUnitVectors(UP, this.segmentDirection.normalize());
    this.segmentTransform.scale.set(radius, length, radius);
    this.segmentTransform.updateMatrix();
    mesh.setMatrixAt(index, this.segmentTransform.matrix);
  }

  private buildGraph() {
    const edgePositions = new Float32Array(this.fracture.edges.length * EDGE_ARC_SEGMENTS * 6);
    const edgeColors = new Float32Array(this.fracture.edges.length * EDGE_ARC_SEGMENTS * 6);
    const low = new THREE.Color('#31465b');
    const high = new THREE.Color('#7390a8');
    const weights = this.fracture.edges.map(e => e.weight / e.length);
    const minWeight = Math.min(...weights);
    const maxWeight = Math.max(...weights);
    this.weightFloor = minWeight;
    this.weightSpan = maxWeight - minWeight || 1;
    this.fracture.edges.forEach((edge, i) => {
      const color = low.clone().lerp(high, this.edgeWeightUnit(edge));
      for (let segment = 0; segment < EDGE_ARC_SEGMENTS; segment++) {
        const offset = (i * EDGE_ARC_SEGMENTS + segment) * 6;
        this.writeNetworkPoint(edgePositions, offset, i, segment / EDGE_ARC_SEGMENTS);
        this.writeNetworkPoint(edgePositions, offset + 3, i, (segment + 1) / EDGE_ARC_SEGMENTS);
        edgeColors.set([color.r, color.g, color.b, color.r, color.g, color.b], offset);
      }
    });
    const edgeGeometry = new THREE.BufferGeometry();
    edgeGeometry.setAttribute('position', new THREE.BufferAttribute(edgePositions, 3));
    edgeGeometry.setAttribute('color', new THREE.BufferAttribute(edgeColors, 3));
    this.graphEdges = new THREE.LineSegments(
      edgeGeometry,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.graphEdges.renderOrder = 6;
    this.graph.add(this.graphEdges);

    this.graphEdges3D = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(1, 1, 1, 6, 1, true),
      new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
      this.fracture.edges.length * EDGE_ARC_SEGMENTS,
    );
    this.graphEdges3D.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.graphEdges3D.frustumCulled = false;
    this.graphEdges3D.renderOrder = 7;
    this.fracture.edges.forEach((edge, edgeIndex) => {
      const color = low.clone().lerp(high, this.edgeWeightUnit(edge));
      const radius = 0.006 + this.edgeWeightUnit(edge) * 0.008;
      for (let segment = 0; segment < EDGE_ARC_SEGMENTS; segment++) {
        const instance = edgeIndex * EDGE_ARC_SEGMENTS + segment;
        this.setNetworkPoint(edgeIndex, segment / EDGE_ARC_SEGMENTS, this.segmentStart);
        this.setNetworkPoint(edgeIndex, (segment + 1) / EDGE_ARC_SEGMENTS, this.segmentEnd);
        this.setSegment(this.graphEdges3D, instance, radius);
        this.graphEdges3D.setColorAt(instance, color);
      }
    });
    this.graphEdges3D.instanceMatrix.needsUpdate = true;
    if (this.graphEdges3D.instanceColor) this.graphEdges3D.instanceColor.needsUpdate = true;
    this.graph.add(this.graphEdges3D);
    this.addDisposer(() => this.graphEdges3D.dispose());

    this.fracture.tree.forEach(crack => {
      const edge = this.fracture.edges[crack.edge];
      this.treeDirections.set(crack.edge, edge.a === crack.parent ? 1 : -1);
      this.crackByEdge.set(crack.edge, crack);
    });
    const pulseVertices = this.fracture.edges.length * EDGE_PACKETS * EDGE_ECHO_SEGMENTS * 2;
    this.edgePulsePositions = new Float32Array(pulseVertices * 3);
    this.edgePulseColors = new Float32Array(pulseVertices * 3);
    const pulseGeometry = new THREE.BufferGeometry();
    pulseGeometry.setAttribute('position', new THREE.BufferAttribute(this.edgePulsePositions, 3).setUsage(THREE.DynamicDrawUsage));
    pulseGeometry.setAttribute('color', new THREE.BufferAttribute(this.edgePulseColors, 3).setUsage(THREE.DynamicDrawUsage));
    pulseGeometry.setDrawRange(0, 0);
    this.edgePulses = new THREE.LineSegments(
      pulseGeometry,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }),
    );
    this.edgePulses.frustumCulled = false;
    this.edgePulses.renderOrder = 8;
    this.graph.add(this.edgePulses);

    this.graphNodes = new THREE.InstancedMesh(
      new THREE.IcosahedronGeometry(0.027, 0),
      new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
      this.fracture.nodes.length,
    );
    this.graphNodes.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.graphNodes.frustumCulled = false;
    this.graphNodes.renderOrder = 8;
    this.fracture.nodes.forEach((p, i) => {
      this.segmentTransform.position.set(p.x, p.y, this.nodeZ(i));
      this.segmentTransform.quaternion.identity();
      this.segmentTransform.scale.setScalar(1);
      this.segmentTransform.updateMatrix();
      this.graphNodes.setMatrixAt(i, this.segmentTransform.matrix);
      this.graphNodes.setColorAt(i, this.ringColor.set(ROOT_COLORS[Math.max(0, this.fracture.owner[i])]));
    });
    this.graphNodes.instanceMatrix.needsUpdate = true;
    if (this.graphNodes.instanceColor) this.graphNodes.instanceColor.needsUpdate = true;
    this.graph.add(this.graphNodes);
    this.addDisposer(() => this.graphNodes.dispose());

    this.waveRings = new THREE.InstancedMesh(
      new THREE.RingGeometry(0.052, 0.064, 24),
      new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending }),
      this.fracture.nodes.length,
    );
    this.waveRings.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.waveRings.frustumCulled = false;
    this.waveRings.renderOrder = 10;
    this.fracture.nodes.forEach((_, i) => {
      this.ringTransform.scale.setScalar(0);
      this.ringTransform.updateMatrix();
      this.waveRings.setMatrixAt(i, this.ringTransform.matrix);
      this.ringColor.set(ROOT_COLORS[Math.max(0, this.fracture.owner[i])]);
      this.waveRings.setColorAt(i, this.ringColor);
    });
    this.waveRings.instanceMatrix.needsUpdate = true;
    if (this.waveRings.instanceColor) this.waveRings.instanceColor.needsUpdate = true;
    this.graph.add(this.waveRings);
    this.addDisposer(() => this.waveRings.dispose());

    const count = this.fracture.tree.length;
    const makeCrackMesh = (opacity: number, blending: THREE.Blending) => {
      const mesh = new THREE.InstancedMesh(
        new THREE.CylinderGeometry(1, 1, 1, 8, 1, true),
        new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity, depthWrite: false, blending }),
        count,
      );
      mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      mesh.frustumCulled = false;
      mesh.renderOrder = blending === THREE.AdditiveBlending ? 8 : 9;
      this.fracture.tree.forEach((crack, i) => {
        this.setSegment(mesh, i, 0);
        mesh.setColorAt(i, this.ringColor.set(ROOT_COLORS[crack.root]));
      });
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      this.graph.add(mesh);
      this.addDisposer(() => mesh.dispose());
      return mesh;
    };
    this.crackGlow = makeCrackMesh(0.24, THREE.AdditiveBlending);
    this.crackCore = makeCrackMesh(0.96, THREE.NormalBlending);

    const branchVertices = count * CRACK_BRANCHES * 2;
    this.branchPositions = new Float32Array(branchVertices * 3);
    this.branchColors = new Float32Array(branchVertices * 3);
    const branchGeometry = new THREE.BufferGeometry();
    branchGeometry.setAttribute('position', new THREE.BufferAttribute(this.branchPositions, 3).setUsage(THREE.DynamicDrawUsage));
    branchGeometry.setAttribute('color', new THREE.BufferAttribute(this.branchColors, 3).setUsage(THREE.DynamicDrawUsage));
    branchGeometry.setDrawRange(0, 0);
    this.crackBranches = new THREE.LineSegments(
      branchGeometry,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }),
    );
    this.crackBranches.frustumCulled = false;
    this.crackBranches.renderOrder = 9;
    this.graph.add(this.crackBranches);

    this.wavePositions = new Float32Array(this.fracture.nodes.length * 3);
    this.waveColors = new Float32Array(this.fracture.nodes.length * 3);
    this.waveSizes = new Float32Array(this.fracture.nodes.length);
    const waveGeometry = new THREE.BufferGeometry();
    waveGeometry.setAttribute('position', new THREE.BufferAttribute(this.wavePositions, 3).setUsage(THREE.DynamicDrawUsage));
    waveGeometry.setAttribute('color', new THREE.BufferAttribute(this.waveColors, 3).setUsage(THREE.DynamicDrawUsage));
    waveGeometry.setAttribute('size', new THREE.BufferAttribute(this.waveSizes, 1).setUsage(THREE.DynamicDrawUsage));
    waveGeometry.setDrawRange(0, 0);
    const waveMaterial = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      vertexShader: `
        attribute float size;
        varying vec3 vColor;
        void main() {
          vColor = color;
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          gl_PointSize = clamp(size * (320.0 / -mv.z), 2.0, 18.0);
          gl_Position = projectionMatrix * mv;
        }
      `,
      fragmentShader: `
        varying vec3 vColor;
        void main() {
          float r = length(gl_PointCoord - 0.5) * 2.0;
          if (r > 1.0) discard;
          float alpha = pow(1.0 - r, 1.6);
          gl_FragColor = vec4(vColor * (1.0 + 0.5 * alpha), alpha);
        }
      `,
      vertexColors: true,
    });
    this.wavefront = new THREE.Points(waveGeometry, waveMaterial);
    this.wavefront.frustumCulled = false;
    this.wavefront.renderOrder = 10;
    this.graph.add(this.wavefront);

    this.haloPositions = new Float32Array(this.fracture.nodes.length * 3);
    this.haloColors = new Float32Array(this.fracture.nodes.length * 3);
    this.haloSizes = new Float32Array(this.fracture.nodes.length);
    this.haloAlphas = new Float32Array(this.fracture.nodes.length);
    const haloGeometry = new THREE.BufferGeometry();
    haloGeometry.setAttribute('position', new THREE.BufferAttribute(this.haloPositions, 3).setUsage(THREE.DynamicDrawUsage));
    haloGeometry.setAttribute('color', new THREE.BufferAttribute(this.haloColors, 3).setUsage(THREE.DynamicDrawUsage));
    haloGeometry.setAttribute('size', new THREE.BufferAttribute(this.haloSizes, 1).setUsage(THREE.DynamicDrawUsage));
    haloGeometry.setAttribute('alpha', new THREE.BufferAttribute(this.haloAlphas, 1).setUsage(THREE.DynamicDrawUsage));
    haloGeometry.setDrawRange(0, 0);
    const haloMaterial = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      vertexColors: true,
      vertexShader: `
        attribute float size;
        attribute float alpha;
        varying vec3 vColor;
        varying float vAlpha;
        void main() {
          vColor = color;
          vAlpha = alpha;
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          gl_PointSize = clamp(size * (320.0 / -mv.z), 2.0, 42.0);
          gl_Position = projectionMatrix * mv;
        }
      `,
      fragmentShader: `
        varying vec3 vColor;
        varying float vAlpha;
        void main() {
          float r = length(gl_PointCoord - 0.5) * 2.0;
          if (r > 1.0) discard;
          float ring = smoothstep(0.2, 0.52, r) * (1.0 - smoothstep(0.52, 0.94, r));
          float core = pow(1.0 - r, 3.0);
          float a = vAlpha * (ring * 0.72 + core * 0.2);
          gl_FragColor = vec4(vColor * (1.0 + ring * 0.45), a);
        }
      `,
    });
    this.settlementHalos = new THREE.Points(haloGeometry, haloMaterial);
    this.settlementHalos.frustumCulled = false;
    this.settlementHalos.renderOrder = 9;
    this.graph.add(this.settlementHalos);

    const sparkCount = this.fracture.nodes.length * SPARKS_PER_NODE + count * CRACK_TIP_SPARKS;
    this.sparkPositions = new Float32Array(sparkCount * 3);
    this.sparkColors = new Float32Array(sparkCount * 3);
    this.sparkSizes = new Float32Array(sparkCount);
    const sparkGeometry = new THREE.BufferGeometry();
    sparkGeometry.setAttribute('position', new THREE.BufferAttribute(this.sparkPositions, 3).setUsage(THREE.DynamicDrawUsage));
    sparkGeometry.setAttribute('color', new THREE.BufferAttribute(this.sparkColors, 3).setUsage(THREE.DynamicDrawUsage));
    sparkGeometry.setAttribute('size', new THREE.BufferAttribute(this.sparkSizes, 1).setUsage(THREE.DynamicDrawUsage));
    sparkGeometry.setDrawRange(0, 0);
    this.settlementSparks = new THREE.Points(sparkGeometry, this.wavefront.material.clone());
    this.settlementSparks.frustumCulled = false;
    this.settlementSparks.renderOrder = 11;
    this.graph.add(this.settlementSparks);

    this.fracture.roots.forEach((node, i) => {
      const p = this.fracture.nodes[node];
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(0.065, 0.082, 32),
        new THREE.MeshBasicMaterial({ color: ROOT_COLORS[i], transparent: true, opacity: 0.9, side: THREE.DoubleSide, depthWrite: false }),
      );
      ring.position.set(p.x, p.y, this.nodeZ(node) + 0.055);
      ring.renderOrder = 11;
      this.graph.add(ring);
      const tag = this.textPlane(`S${i}`, 0.24, 0.12, ROOT_COLORS[i], 42);
      tag.position.set(p.x + 0.16, p.y + 0.13, this.nodeZ(node) + 0.075);
      this.graph.add(tag);
    });

    const orderRanks = new Set([1, 2, 3, 5, 8, 12, 18, 25, 34, 44]);
    this.fracture.settledOrder.forEach((node, order) => {
      if (!orderRanks.has(order)) return;
      const p = this.fracture.nodes[node];
      const distance = this.fracture.distance[node];
      const mesh = this.textPlane(`${String(order).padStart(2, '0')} d${distance.toFixed(3)}`, 0.46, 0.1, ROOT_COLORS[this.fracture.owner[node]], 30);
      mesh.position.set(p.x + 0.18, p.y - 0.15, this.nodeZ(node) + 0.16);
      mesh.material.opacity = 0;
      mesh.renderOrder = 12;
      this.graph.add(mesh);
      this.orderTags.push({ mesh, node, distance });
    });
    this.buildRadar();
  }

  private buildRadar() {
    const radar = new THREE.Group();
    radar.position.set(-3.42, 0.22, 0.88);
    const housing = new THREE.Mesh(
      new THREE.BoxGeometry(1.16, 1.08, 0.16),
      new THREE.MeshStandardMaterial({ color: '#0b1620', roughness: 0.34, metalness: 0.62 }),
    );
    housing.position.z = -0.02;
    radar.add(housing);
    const panel = new THREE.Mesh(
      new THREE.PlaneGeometry(1.04, 0.96),
      new THREE.MeshBasicMaterial({ color: '#071019', transparent: true, opacity: 0.94, depthWrite: false }),
    );
    panel.position.z = 0.065;
    panel.renderOrder = 13;
    radar.add(panel);
    const railMaterial = new THREE.MeshBasicMaterial({ color: '#6f8ba0', transparent: true, opacity: 0.52 });
    for (const sx of [-1, 1]) {
      const rail = new THREE.Mesh(new THREE.BoxGeometry(0.035, 1.02, 0.055), railMaterial);
      rail.position.set(sx * 0.555, 0, 0.09);
      radar.add(rail);
    }
    for (const sy of [-1, 1]) {
      const rail = new THREE.Mesh(new THREE.BoxGeometry(1.14, 0.035, 0.055), railMaterial);
      rail.position.set(0, sy * 0.505, 0.09);
      radar.add(rail);
    }
    for (const sx of [-1, 1]) {
      const foot = new THREE.Mesh(
        new THREE.BoxGeometry(0.14, 0.09, 0.24),
        new THREE.MeshStandardMaterial({ color: '#111d27', roughness: 0.48, metalness: 0.5 }),
      );
      foot.position.set(sx * 0.38, -0.57, -0.04);
      radar.add(foot);
    }
    const borderPoints = [
      new THREE.Vector3(-0.52, -0.48, 0), new THREE.Vector3(0.52, -0.48, 0),
      new THREE.Vector3(0.52, 0.48, 0), new THREE.Vector3(-0.52, 0.48, 0),
      new THREE.Vector3(-0.52, -0.48, 0),
    ];
    const border = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(borderPoints),
      new THREE.LineBasicMaterial({ color: '#6f8ba0', transparent: true, opacity: 0.48, depthWrite: false }),
    );
    border.position.z = 0.095;
    border.renderOrder = 14;
    radar.add(border);

    [0.12, 0.24, 0.37].forEach((radius, index) => {
      const points = Array.from({ length: 49 }, (_, step) => {
        const angle = step / 48 * TAU;
        return new THREE.Vector3(Math.cos(angle) * radius, Math.sin(angle) * radius, 0.105);
      });
      const ring = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(points),
        new THREE.LineBasicMaterial({ color: index === 2 ? BLUE : '#395468', transparent: true, opacity: index === 2 ? 0.34 : 0.24, depthWrite: false }),
      );
      ring.renderOrder = 14;
      radar.add(ring);
    });
    const axes = new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(-0.4, 0, 0.11), new THREE.Vector3(0.4, 0, 0.11),
        new THREE.Vector3(0, -0.4, 0.11), new THREE.Vector3(0, 0.4, 0.11),
      ]),
      new THREE.LineBasicMaterial({ color: '#4f697b', transparent: true, opacity: 0.3, depthWrite: false }),
    );
    axes.renderOrder = 14;
    radar.add(axes);

    const boundary = new THREE.LineLoop(
      new THREE.BufferGeometry().setFromPoints(this.fracture.boundary.map(p => new THREE.Vector3(p.x * RADAR_SCALE, p.y * RADAR_SCALE, 0.12))),
      new THREE.LineBasicMaterial({ color: PAPER, transparent: true, opacity: 0.34, depthWrite: false }),
    );
    boundary.renderOrder = 14;
    radar.add(boundary);
    const miniEdges = new Float32Array(this.fracture.edges.length * 6);
    this.fracture.edges.forEach((edge, index) => {
      const a = this.fracture.nodes[edge.a];
      const b = this.fracture.nodes[edge.b];
      const da = this.fracture.distance[edge.a];
      const db = this.fracture.distance[edge.b];
      const az = 0.13 + (Number.isFinite(da) ? da / this.fracture.maxDistance : 0) * 0.035;
      const bz = 0.13 + (Number.isFinite(db) ? db / this.fracture.maxDistance : 0) * 0.035;
      miniEdges.set([a.x * RADAR_SCALE, a.y * RADAR_SCALE, az, b.x * RADAR_SCALE, b.y * RADAR_SCALE, bz], index * 6);
    });
    const miniEdgeGeometry = new THREE.BufferGeometry();
    miniEdgeGeometry.setAttribute('position', new THREE.BufferAttribute(miniEdges, 3));
    const edgeMesh = new THREE.LineSegments(
      miniEdgeGeometry,
      new THREE.LineBasicMaterial({ color: '#6c8ca4', transparent: true, opacity: 0.2, depthWrite: false }),
    );
    edgeMesh.renderOrder = 14;
    radar.add(edgeMesh);

    this.fracture.roots.forEach((node, index) => {
      const p = this.fracture.nodes[node];
      const root = new THREE.Mesh(
        new THREE.RingGeometry(0.026, 0.036, 20),
        new THREE.MeshBasicMaterial({ color: ROOT_COLORS[index], transparent: true, opacity: 0.9, side: THREE.DoubleSide, depthWrite: false }),
      );
      root.position.set(p.x * RADAR_SCALE, p.y * RADAR_SCALE, 0.175);
      root.renderOrder = 16;
      radar.add(root);
    });

    this.radarSweepPositions = new Float32Array((RADAR_SWEEP_POINTS + 2) * 3);
    const sweepGeometry = new THREE.BufferGeometry();
    sweepGeometry.setAttribute('position', new THREE.BufferAttribute(this.radarSweepPositions, 3).setUsage(THREE.DynamicDrawUsage));
    const sweepIndices: number[] = [];
    for (let step = 0; step < RADAR_SWEEP_POINTS; step++) sweepIndices.push(0, step + 1, step + 2);
    sweepGeometry.setIndex(sweepIndices);
    this.radarSweep = new THREE.Mesh(
      sweepGeometry,
      new THREE.MeshBasicMaterial({ color: ROOT_COLORS[2], transparent: true, opacity: 0, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false }),
    );
    this.radarSweep.frustumCulled = false;
    this.radarSweep.renderOrder = 15;
    radar.add(this.radarSweep);

    this.radarNodePositions = new Float32Array(this.fracture.nodes.length * 3);
    this.radarNodeColors = new Float32Array(this.fracture.nodes.length * 3);
    const nodeGeometry = new THREE.BufferGeometry();
    nodeGeometry.setAttribute('position', new THREE.BufferAttribute(this.radarNodePositions, 3).setUsage(THREE.DynamicDrawUsage));
    nodeGeometry.setAttribute('color', new THREE.BufferAttribute(this.radarNodeColors, 3).setUsage(THREE.DynamicDrawUsage));
    nodeGeometry.setDrawRange(0, 0);
    this.radarNodes = new THREE.Points(
      nodeGeometry,
      new THREE.PointsMaterial({ vertexColors: true, size: 2.4, sizeAttenuation: false, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.radarNodes.frustumCulled = false;
    this.radarNodes.renderOrder = 16;
    radar.add(this.radarNodes);

    const title = this.textPlane('PATH RADAR', 0.74, 0.075, PAPER, 28);
    title.position.set(0, 0.405, 0.19);
    title.renderOrder = 17;
    const range = this.textPlane(`RANGE 0—${this.fracture.maxDistance.toFixed(2)} / ${this.fracture.nodes.length}N`, 0.86, 0.07, '#8fa9ba', 24);
    range.position.set(0, -0.415, 0.19);
    range.renderOrder = 17;
    radar.add(title, range);
    this.radar = radar;
    this.graph.add(radar);
  }

  private plate(el: HTMLElement, accent: string, padding = '4px 8px') {
    el.style.background = '#04070bd9';
    el.style.border = '1px solid #16232d55';
    el.style.borderLeft = `2px solid ${accent}`;
    el.style.padding = padding;
    el.style.boxShadow = '0 6px 22px #00000088';
  }

  private buildOverlay() {
    const heading = this.label('S09  /  FRAGMENTS', 0.035, 0.045, 's09-heading');
    heading.style.cssText += 'font-size:clamp(10px,.78vw,15px);letter-spacing:.24em;color:#d7dfdf';
    this.phaseLabel = this.label('01  HEAP COMPACTION', 0.035, 0.085, 's09-phase');
    this.phaseLabel.style.cssText += 'font-size:clamp(9px,.64vw,12px);letter-spacing:.16em;color:#8193a3';

    this.heapTitle = this.label('MEMORY / FIRST FIT', 0.035, 0.155, 's09-panel-title');
    this.heapTitle.style.cssText += 'font-size:clamp(9px,.68vw,13px);letter-spacing:.18em;color:#b7c5cf';

    // Graph readouts live in the dark gutter between the heap column and the fracture,
    // stacked top-down so they never sit on cells or on each other.
    this.graphTitle = this.label('FRACTURE / SHORTEST PATHS', 0.328, 0.088, 's09-panel-title');
    this.graphTitle.style.cssText += 'position:absolute;font-size:clamp(9px,.68vw,13px);letter-spacing:.18em;color:#c3d1da';
    this.plate(this.graphTitle, '#316ac466', '3px 8px');

    this.equationVoronoi = this.equation('V_i=\\{x:\\|x-p_i\\|\\leq\\|x-p_j\\|\\ \\forall j\\}', 0.328, 0.135, false, 's09-equation');
    this.equationVoronoi.style.cssText += 'position:absolute;font-size:clamp(9px,.72vw,14px);line-height:1.15;color:#9fb2c1';
    this.plate(this.equationVoronoi, '#316ac444', '1px 7px');

    this.equationDijkstra = this.equation('d(v)=\\min_{u\\sim v}\\,[d(u)+w(u,v)]', 0.328, 0.174, false, 's09-equation');
    this.equationDijkstra.style.cssText += 'position:absolute;font-size:clamp(9px,.8vw,16px);line-height:1.15;color:#d8dedb';
    this.plate(this.equationDijkstra, '#316ac444', '1px 7px');

    this.secondaryTelemetry = this.label('', 0.035, 0.782, 's09-secondary');
    this.secondaryTelemetry.style.cssText += 'font-size:clamp(9px,.55vw,11px);line-height:1.35;letter-spacing:.1em;color:#8ba3b6;white-space:pre';
    this.plate(this.secondaryTelemetry, '#8193a355', '3px 8px');

    this.heapReadout = this.terminal([
      'HEAP 0x0000—0xFFFF/64K',
      'LIVE 39K · FREE 25K',
      'FIRST-FIT → COMPACT',
    ], 0.035, 0.855, 's09-readout');
    this.heapReadout.style.cssText += 'font-size:clamp(9px,.61vw,12px);line-height:1.42;color:#aebfca;white-space:pre';
    this.plate(this.heapReadout, '#8193a366', '4px 9px');

    this.graphReadout = this.terminal([
      'MULTI-SOURCE DIJKSTRA',
      'w(u,v)=ℓ(u,v)·μ(u,v)',
      'SETTLED 00/54 · 0.00',
      'CRACK 00/00 · 0%',
    ], 0.328, 0.280, 's09-readout');
    this.graphReadout.style.cssText += 'font-size:clamp(9px,.61vw,12px);line-height:1.3;color:#a8bac7;white-space:pre';
    this.plate(this.graphReadout, '#316ac466', '2px 7px');

    this.operationReadout = this.terminal([
      'erase(pointless_FRAGMENTS);',
      'status: pending',
    ], 0.328, 0.214, 's09-operation');
    this.operationReadout.style.cssText += 'font-size:clamp(9px,.6vw,12px);line-height:1.3;color:#e6b52e;white-space:pre';
    this.plate(this.operationReadout, '#e6b52e', '2px 7px');

    this.disheartened = this.label('DISHEARTENED', 0.5, 0.59, 's09-disheartened');
    this.disheartened.style.cssText += 'transform:translateX(-50%);font-size:clamp(22px,3.4vw,66px);font-weight:500;letter-spacing:.2em;color:#eee7d5;text-shadow:0 2px 3px #05070aee, 0 -1px 2px #05070acc, 2px 0 2px #05070acc, -2px 0 2px #05070acc, 0 0 34px #db493b88;opacity:0;white-space:nowrap';
  }

  private buildMotion() {
    this.particleField = new ParticleField(this.scene, {
      count: 192,
      color: '#8fb7c8',
      size: 0.042,
      bounds: new THREE.Vector3(9.8, 5.4, 1.4),
      speed: 0.16,
      opacity: 0.2,
      seed: 0x59f0a6,
    });
    this.particleField.points.position.z = -0.85;
    this.root.add(this.particleField.points);
    this.motionHud = new MotionHud(this.overlay, {
      label: 'S09 / FRAGMENT TELEMETRY',
      code: 'PURE t / FIRST-FIT + DIJKSTRA',
      accent: BLUE,
    });
    const hudLabel = this.motionHud.element.querySelector<HTMLElement>('.motion-hud__label')!;
    hudLabel.style.top = '12.4%';
    this.hudCode = this.motionHud.element.querySelector<HTMLElement>('.motion-hud__code')!;
    this.addDisposer(() => this.particleField.dispose());
    this.addDisposer(() => this.motionHud.dispose());
  }

  private timing(ctx: SceneContext): SceneTiming {
    const section = ctx.cues.sections.find(s => s.id === this.id)!;
    const lyric = (line: number) => ctx.cues.lyrics.find(c => c.line === line)!;
    const l59 = lyric(59);
    const l60 = lyric(60);
    const l61 = lyric(61);
    const l62 = lyric(62);
    const fragment = l60.keywords.find(k => k.text.toUpperCase() === 'FRAGMENTS')!;
    const disheartened = l62.keywords.find(k => k.text.toUpperCase() === 'DISHEARTENED')!;
    return {
      sectionStart: section.start,
      sectionEnd: section.end,
      l59: l59.start,
      l60: l60.start,
      l61: l61.start,
      l62: l62.start,
      fragmentStart: fragment.start,
      fragmentEnd: fragment.end,
      disheartenedStart: disheartened.start,
    };
  }

  resize(width: number, height: number) {
    super.resize(width, height);
    const aspect = width > 0 && height > 0 ? width / height : 16 / 9;
    const halfHeight = Math.max(2.85, 5.7 / aspect);
    const camera = this.camera as THREE.PerspectiveCamera;
    camera.aspect = aspect;
    this.cameraDistance = Math.max(8.4, halfHeight / Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5)));
    camera.updateProjectionMatrix();
    if (this.backdrop) {
      const backdropScale = (this.cameraDistance + 1) / this.cameraDistance;
      this.backdrop.scale.set(halfHeight * aspect * backdropScale, halfHeight * backdropScale, 1);
      this.backdrop.position.z = -1;
      this.backdrop.material.uniforms.uAspect.value = aspect;
    }
  }

  update(t: number, ctx: SceneContext) {
    this.ctx = ctx;
    const timing = this.timing(ctx);
    const pulse = beatPulse(t, ctx.cues.beats);
    const compactionStart = Math.max(timing.sectionStart, timing.l59);
    const compactionEnd = Math.max(compactionStart + 0.2, timing.l61 + 0.25);
    const compact = smooth((t - compactionStart) / (compactionEnd - compactionStart));
    const crackStart = timing.fragmentStart + 0.08;
    const crackEnd = Math.max(crackStart + 1.55, timing.l61 + 0.35);
    const crackProgress = clamp01((t - crackStart) / (crackEnd - crackStart));
    const waveDistance = this.fracture.maxDistance * crackProgress;
    const fractureProgress = smooth((t - timing.fragmentStart) / 0.62);
    const graphReveal = smooth((t - timing.l60) / 0.45);
    const erasing = t >= timing.fragmentStart && t < timing.fragmentEnd;
    const eraseProgress = clamp01((t - timing.fragmentStart) / Math.max(0.001, timing.fragmentEnd - timing.fragmentStart));
    const eraseX = lerp(-2.48, 2.48, eraseProgress);
    const failed = t >= timing.fragmentEnd;
    const recovery = smooth((t - timing.fragmentEnd) / 0.24);
    const failurePulse = failed ? Math.exp(-(t - timing.fragmentEnd) * 4.5) : 0;
    const disheartened = smooth((t - timing.disheartenedStart) / 0.2);
    const attempt = finalAttempt(t, timing);

    this.particleField.update(t, ctx.audio, ctx.pixelRatio, ctx.reducedMotion);
    this.motionHud.update(t, ctx.audio, ctx.reducedMotion);
    this.depthGrid.update(t, ctx.audio, ctx.reducedMotion);
    this.holoFrame.update(t, ctx.audio, ctx.reducedMotion);
    this.backdrop.material.uniforms.uTime.value = t;
    this.backdrop.material.uniforms.uDistress.value = failurePulse * 0.9 + disheartened * 0.48 + attempt.flash * 0.35;
    this.graph.visible = t >= timing.l60;
    this.heap.visible = t >= timing.sectionStart - 0.05;
    this.shards.visible = t >= timing.sectionStart - 0.05;
    this.depthGrid.setOpacity(this.heap.visible || this.shards.visible ? 0.2 : 0);
    this.holoFrame.setOpacity(this.shards.visible ? 0.24 : 0);

    const scanClock = Math.max(0, t - timing.sectionStart) * 0.72;
    const scanStep = Math.floor(scanClock);
    const scanRow = ctx.reducedMotion ? 1 : scanStep % HEAP_ROWS.length;
    const scanPhase = ctx.reducedMotion ? 0.5 : scanClock - scanStep;
    const scannerX = this.heapX - this.heapWidth / 2 + scanPhase * this.heapWidth;
    const scannerY = this.heapTop - scanRow * 0.72;
    const scannerZ = ctx.reducedMotion ? 0.44 : 0.18 + (1 - scanPhase) * 0.48;
    this.heapScanner.position.set(scannerX, scannerY, scannerZ);
    this.heapScanTrail.position.set(scannerX - (ctx.reducedMotion ? 0.025 : 0.055), scannerY, scannerZ - 0.08);
    this.heapScanner.material.opacity = 0.58 + pulse * 0.18;
    this.heapScanTrail.material.opacity = ctx.reducedMotion ? 0.05 : 0.09 + pulse * 0.05;

    let relocated = 0;
    for (const block of this.blocks) {
      const rowProgress = smooth((compact - block.row * 0.075) / (1 - block.row * 0.075));
      const currentStart = lerp(block.start, block.target, rowProgress);
      const currentKiB = Math.round(currentStart);
      const base = block.row * 0x4000;
      const x = this.heapX - this.heapWidth / 2 + (currentStart + block.size / 2) / 16 * this.heapWidth;
      const movement = Math.sin(rowProgress * Math.PI);
      const moving = block.target !== block.start;
      const addressPhase = currentStart - Math.floor(currentStart);
      const addressPulse = Math.exp(-Math.min(addressPhase, 1 - addressPhase) * 24);
      const scanHit = block.row === scanRow ? smooth(1 - Math.abs(x - scannerX) / Math.max(0.04, block.width * 0.72)) : 0;
      block.group.position.x = x;
      block.group.position.z = 0.18 + movement * 0.07;
      block.body.material.emissiveIntensity = 0.06 + pulse * 0.07 + movement * 0.1 + scanHit * (ctx.reducedMotion ? 0.025 : 0.1) + (moving ? addressPulse * movement * (ctx.reducedMotion ? 0.025 : 0.11) : 0);
      block.dataLayers.material.opacity = 0.12 + scanHit * 0.48 + addressPulse * movement * 0.24;
      this.drawHeapLabel(block, base + currentKiB * 1024);
      relocated += Math.abs(currentStart - block.start) * 1024;

      const initialX = this.heapX - this.heapWidth / 2 + (block.start + block.size / 2) / 16 * this.heapWidth;
      const trailPositions = block.trail.geometry.attributes.position as THREE.BufferAttribute;
      trailPositions.setXYZ(0, initialX, block.group.position.y, 0.04);
      trailPositions.setXYZ(1, x, block.group.position.y, 0.04);
      trailPositions.needsUpdate = true;
      block.trail.material.opacity = moving ? movement * (ctx.reducedMotion ? 0.14 : 0.24 + addressPulse * 0.08) : 0;
      block.trail.visible = moving && movement > 0.002;
      block.addressTick.position.set(x + block.width / 2 - 0.012, block.group.position.y, block.group.position.z + block.depth / 2 + 0.055);
      const tickOpacity = Math.max(
        moving ? movement * (ctx.reducedMotion ? 0.14 : 0.12 + addressPulse * 0.7) : 0,
        scanHit * (ctx.reducedMotion ? 0.18 : 0.72),
      );
      block.addressTick.scale.x = ctx.reducedMotion ? 1 : 1 + Math.max(addressPulse, scanHit) * 2.2;
      block.addressTick.material.opacity = tickOpacity;
      block.addressTick.visible = tickOpacity > 0.002;
    }

    this.heapCursor.position.x = this.heapX + this.heapWidth / 2 - compact * this.heapWidth;
    this.heapCursor.position.y = 0.3;
    this.heapCursor.material.opacity = (1 - compact) * 0.8;
    this.heapCursor.visible = this.heapCursor.material.opacity > 0.001;
    this.freeCursor.position.x = this.heapX - this.heapWidth / 2 + 11 / 16 * this.heapWidth;
    this.freeCursor.position.y = this.heapTop - 0.72;
    this.freeCursor.scale.y = this.heapRowHeight / 2.53;
    this.freeCursor.material.opacity = compact * 0.58;
    this.freeCursor.visible = this.freeCursor.material.opacity > 0.001;
    this.updateHeapTraffic(t, compact, ctx.reducedMotion);

    this.updateFracture(t, timing, fractureProgress, waveDistance, erasing, eraseX, recovery, failurePulse, pulse, attempt, ctx.reducedMotion);
    this.updateCracks(graphReveal, waveDistance, pulse, t, crackStart, crackEnd, failurePulse, ctx.reducedMotion);
    this.updateCamera(t, timing, failurePulse, ctx.reducedMotion);
    this.updateOverlay(t, timing, compact, relocated, crackProgress, waveDistance, erasing, eraseProgress, recovery, failed, disheartened, ctx.reducedMotion);

    this.root.position.x = failed && !ctx.reducedMotion ? Math.sin(t * 47) * failurePulse * 0.018 : 0;
    this.root.position.y = !ctx.reducedMotion ? disheartened * Math.sin(t * 0.7) * 0.006 : 0;
  }

  private updateHeapTraffic(t: number, compact: number, reducedMotion: boolean) {
    const busX = this.heapX + this.heapWidth / 2 + 0.12;
    const transactionEnergy = 0.3 + Math.sin(clamp01(compact) * Math.PI) * 0.7;
    let vertex = 0;
    let bead = 0;
    HEAP_ROWS.forEach((row, rowIndex) => {
      const rowY = this.heapTop - rowIndex * 0.72;
      const used = row.sizes.reduce((sum, size) => sum + size, 0);
      const freeCells = 16 - used;
      const freeX = this.heapX - this.heapWidth / 2 + (used + freeCells / 2) / 16 * this.heapWidth;
      for (let kind = 0; kind < 2; kind++) {
        const allocate = kind === 0;
        const period = 2.35 + rowIndex * 0.17 + kind * 0.29;
        const color = allocate ? this.allocColor : this.freeColor;
        for (let packet = 0; packet < TRAFFIC_PACKETS; packet++) {
          const phase = reducedMotion
            ? (rowIndex * 0.13 + packet / TRAFFIC_PACKETS + kind * 0.07) % 1
            : ((t / period + rowIndex * 0.13 + packet / TRAFFIC_PACKETS + kind * 0.07) % 1 + 1) % 1;
          const tail = Math.max(0, phase - 0.055);
          this.writeTrafficPoint(allocate, tail, busX, rowY, freeX, rowIndex, vertex++);
          this.writeTrafficPoint(allocate, phase, busX, rowY, freeX, rowIndex, vertex++);
          const tailOffset = (vertex - 2) * 3;
          this.trafficColors[tailOffset] = color.r * 0.18;
          this.trafficColors[tailOffset + 1] = color.g * 0.18;
          this.trafficColors[tailOffset + 2] = color.b * 0.18;
          this.trafficColors[tailOffset + 3] = color.r;
          this.trafficColors[tailOffset + 4] = color.g;
          this.trafficColors[tailOffset + 5] = color.b;

          const headOffset = tailOffset + 3;
          const envelope = Math.sin(phase * Math.PI);
          this.busBeadTransform.position.set(
            this.trafficPositions[headOffset],
            this.trafficPositions[headOffset + 1],
            this.trafficPositions[headOffset + 2] + 0.015,
          );
          this.busBeadTransform.scale.setScalar(transactionEnergy * (0.5 + envelope * 0.8));
          this.busBeadTransform.updateMatrix();
          this.trafficBeads.setMatrixAt(bead, this.busBeadTransform.matrix);
          this.busColor.copy(color).multiplyScalar(0.35 + envelope * 0.65);
          this.trafficBeads.setColorAt(bead, this.busColor);
          bead++;
        }
      }
    });
    this.trafficStreams.material.opacity = 0.5 + transactionEnergy * 0.32;
    this.trafficBeads.material.opacity = 0.56 + transactionEnergy * 0.34;
    this.trafficStreams.geometry.attributes.position.needsUpdate = true;
    this.trafficStreams.geometry.attributes.color.needsUpdate = true;
    this.trafficBeads.instanceMatrix.needsUpdate = true;
    if (this.trafficBeads.instanceColor) this.trafficBeads.instanceColor.needsUpdate = true;
  }

  private writeTrafficPoint(
    allocate: boolean,
    progress: number,
    busX: number,
    rowY: number,
    freeX: number,
    rowIndex: number,
    vertex: number,
  ) {
    const vertical = Math.abs((allocate ? rowY : -1.43) - (allocate ? 1.53 : rowY));
    const horizontal = Math.abs(busX - freeX);
    const distance = clamp01(progress) * (vertical + horizontal);
    const x = allocate
      ? distance <= vertical ? busX : lerp(busX, freeX, (distance - vertical) / Math.max(0.001, horizontal))
      : distance <= horizontal ? lerp(freeX, busX, distance / Math.max(0.001, horizontal)) : busX;
    const y = allocate
      ? distance <= vertical ? lerp(1.53, rowY, distance / Math.max(0.001, vertical)) : rowY
      : distance <= horizontal ? rowY : lerp(rowY, -1.43, (distance - horizontal) / Math.max(0.001, vertical));
    const offset = vertex * 3;
    const z = 0.24 + rowIndex * 0.025 + Math.sin(clamp01(progress) * Math.PI) * 0.28;
    this.trafficPositions[offset] = x;
    this.trafficPositions[offset + 1] = y;
    this.trafficPositions[offset + 2] = z;
  }

  private updateCamera(t: number, timing: SceneTiming, failurePulse: number, reducedMotion: boolean) {
    const heapFocus = smooth((t - timing.sectionStart) / 0.5) * (1 - smooth((t - timing.l60) / 0.65));
    const fractureFocus = smooth((t - timing.l60) / 0.72);
    const waveFocus = smooth((t - timing.fragmentStart) / 0.32) * (1 - smooth((t - timing.fragmentEnd) / 0.78));
    const rejectionFocus = smooth((t - timing.fragmentEnd) / 0.2) * (1 - smooth((t - timing.disheartenedStart) / 0.95));
    const endingFocus = smooth((t - timing.disheartenedStart) / 1.15);
    const oblique = reducedMotion ? 0 : Math.sin(t * 0.157 + 0.45);
    const heave = reducedMotion ? 0 : Math.sin(t * 0.113 + 1.15);
    const arc = reducedMotion ? 0 : Math.sin(clamp01((t - timing.sectionStart) / Math.max(0.001, timing.sectionEnd - timing.sectionStart)) * Math.PI);
    const finalStart = timing.l62 - 0.12;
    const finalSpan = Math.max(0.001, timing.sectionEnd - 0.28 - finalStart);
    const finalBeat = reducedMotion ? 0 : smooth((t - finalStart) / finalSpan);
    const attemptPeak = timing.disheartenedStart - 0.56;
    const attemptFlash = reducedMotion ? 0 : Math.exp(-Math.pow((t - attemptPeak) / 0.11, 2));
    const drift = reducedMotion ? 0 : Math.sin(t * 0.31) * 0.014;
    const push = reducedMotion ? 0 : heapFocus * 0.018 + waveFocus * 0.026 - rejectionFocus * 0.012 + Math.sin(t * 0.23) * 0.003 + Math.sin(t * 0.157) * 0.004;
    const panX = reducedMotion ? 0 : -heapFocus * 0.22 + fractureFocus * 0.12 + waveFocus * 0.14 - rejectionFocus * 0.075 + endingFocus * 0.09 + drift + oblique * 0.05;
    const panY = reducedMotion ? 0 : -heapFocus * 0.035 + waveFocus * 0.052 - rejectionFocus * 0.028 + endingFocus * 0.018 + Math.sin(t * 0.27 + 0.8) * 0.022 + heave * 0.03;
    const shake = reducedMotion ? 0 : Math.max(failurePulse, attemptFlash * 0.65);
    const depthMotion = reducedMotion ? 0 : fractureFocus * (1 - endingFocus * 0.28);
    this.heap.position.set(-oblique * 0.045 - finalBeat * 0.05, heave * 0.014 - finalBeat * 0.01, oblique * 0.055 - finalBeat * 0.06);
    this.heap.rotation.y = reducedMotion ? 0 : Math.sin(t * 0.13 + 1.0) * 0.022 - finalBeat * 0.03;
    this.fractureRig.scale.setScalar(0.88);
    this.fractureRig.position.set(
      2.48 + Math.sin(t * 0.19) * 0.032 * depthMotion + oblique * 0.02,
      0.22 + Math.cos(t * 0.23 + 0.6) * 0.024 * depthMotion + heave * 0.012 - (reducedMotion ? 0.13 : heapFocus * 0.13),
      Math.sin(t * 0.17) * 0.07 * depthMotion + oblique * 0.03 + finalBeat * 0.1 + attemptFlash * 0.02,
    );
    this.fractureRig.rotation.set(
      -0.02 + Math.cos(t * 0.21) * 0.016 * depthMotion + shake * Math.sin(t * 37) * 0.003,
      -0.03 + Math.sin(t * 0.18 + 0.4) * 0.045 * depthMotion + oblique * 0.012 + finalBeat * 0.06 + shake * Math.cos(t * 31) * 0.004,
      Math.sin(t * 0.11) * 0.003 * depthMotion + shake * Math.sin(t * 43) * 0.003,
    );
    this.graph.position.z = 0.08 + depthMotion * (0.09 + Math.sin(t * 0.29) * 0.025) + heave * 0.015;
    this.graph.rotation.set(
      Math.cos(t * 0.25) * 0.009 * depthMotion,
      0.015 + Math.sin(t * 0.22 + 0.8) * 0.024 * depthMotion,
      waveFocus * -0.008,
    );
    const camera = this.camera as THREE.PerspectiveCamera;
    const dolly = reducedMotion ? 0 : -heapFocus * 0.1 + fractureFocus * 0.08 - waveFocus * 0.2 + rejectionFocus * 0.16 - endingFocus * 0.06 + failurePulse * 0.035 - arc * 0.12 * (1 - heapFocus) + oblique * 0.025 - finalBeat * 0.16;
    camera.position.set(panX + oblique * 0.02 + shake * Math.sin(t * 47) * 0.012, panY + 0.025 + heave * 0.01 + finalBeat * 0.015 + shake * Math.cos(t * 41) * 0.009, this.cameraDistance + dolly);
    camera.lookAt(panX * 0.3 + oblique * 0.018, panY * 0.3 - 0.008 + finalBeat * 0.006, 0.1);
    camera.rotateZ(reducedMotion ? 0 : -heapFocus * 0.004 + waveFocus * 0.006 + rejectionFocus * Math.sin(t * 0.8) * 0.004 + shake * Math.sin(t * 53) * 0.004 + oblique * 0.0035 + finalBeat * 0.011);
    if (Math.abs(camera.zoom - (1 + push)) > 1e-5) {
      camera.zoom = 1 + push;
      camera.updateProjectionMatrix();
    }
  }

  private updateFracture(
    t: number,
    timing: SceneTiming,
    progress: number,
    waveDistance: number,
    erasing: boolean,
    eraseX: number,
    recovery: number,
    failurePulse: number,
    pulse: number,
    attempt: FinalAttempt,
    reducedMotion: boolean,
  ) {
    this.cells.forEach((cell, index) => {
      const erased = erasing ? smooth((eraseX - cell.centroid.x + 0.13) / 0.26) : 0;
      const visibility = t < timing.fragmentStart ? 1 : erasing ? 1 - erased * 0.94 : lerp(0.06, 1, recovery);
      const shimmer = reducedMotion ? 0 : 0.5 + 0.5 * Math.sin(t * 2.3 - index * 0.72);
      const separation = smooth((progress - cell.separationDelay) / (1 - cell.separationDelay));
      const motion = reducedMotion ? 0 : progress * (1 - erased * 0.85);
      const beamDistance = Math.abs(cell.centroid.x - eraseX);
      const beamHeat = erasing ? Math.exp(-beamDistance * 7) * (1 - erased) : 0;
      const beamPush = reducedMotion ? 0 : beamHeat * 0.055;
      const pushDirection = cell.centroid.x >= eraseX ? 1 : -1;
      const attemptLatched = smooth((cell.centroid.x - attempt.x) / 0.55);
      const attemptBand = Math.exp(-Math.abs(cell.centroid.x - attempt.x) * 3.2);
      const attemptHeat = attempt.strength * (attemptBand * 0.9 + attemptLatched * 0.2) + attempt.flash * 0.42;
      const attemptDissolve = attempt.strength * attemptLatched;
      const attemptFlicker = reducedMotion ? 0.08 : 0.1 + 0.07 * Math.sin(t * 39 + index * 2.17) + 0.045 * Math.sin(t * 63 + index * 1.31);
      const attemptDim = 1 - Math.min(0.55, attemptDissolve * (0.3 + attemptFlicker * 0.55) + attemptHeat * 0.06);
      const attemptJitter = reducedMotion ? 0 : Math.sin(t * 31 + index * 1.7) * attemptDissolve * 0.022;
      const attemptTintMix = Math.min(0.6, attemptDissolve * 0.38 + attemptHeat * 0.08);
      cell.material.color.copy(cell.baseColor).lerp(this.attemptTint, attemptTintMix).multiplyScalar(attemptDim);
      cell.material.emissive.copy(cell.material.color);
      const microX = Math.sin(t * (0.47 + hash01(index, 2, 0x59f1) * 0.16) + index * 1.31) * 0.012 * motion;
      const microY = Math.cos(t * (0.41 + hash01(index, 3, 0x59f1) * 0.14) + index * 0.93) * 0.01 * motion;
      const microZ = Math.sin(t * 0.58 + index * 1.73) * 0.006 * motion;
      const relief = 0.18 + separation * 0.82;
      cell.group.position.set(
        cell.drift.x * separation + microX + pushDirection * beamPush,
        (cell.drift.y < 0 ? cell.drift.y * 0.35 : cell.drift.y * 0.78) * separation + microY - beamPush * 0.35,
        cell.staticLift + cell.lift * separation + microZ + beamPush * 0.7 + attemptJitter,
      );
      cell.group.rotation.z = cell.rotation * relief + Math.sin(t * 0.37 + index) * 0.007 * motion + pushDirection * beamHeat * 0.045
        + (reducedMotion ? 0 : Math.sin(t * 27 + index * 1.3) * attemptDissolve * 0.012);
      cell.group.rotation.x = cell.tiltX * relief + Math.cos(t * 0.31 + index * 1.4) * 0.006 * motion;
      cell.group.rotation.y = cell.tiltY * relief + pushDirection * beamHeat * 0.14;
      const stressBand = Math.max(0.05, this.fracture.maxDistance * 0.035);
      let cellStress = 0;
      const baseColor = cell.baseColor;
      cell.edgeIndices.forEach((graphEdgeIndex, edge) => {
        let stress = 0.035;
        const crack = graphEdgeIndex >= 0 ? this.crackByEdge.get(graphEdgeIndex) : undefined;
        if (crack) {
          const parentDistance = this.fracture.distance[crack.parent];
          const childDistance = this.fracture.distance[crack.child];
          const edgeProgress = clamp01((waveDistance - parentDistance) / Math.max(1e-6, childDistance - parentDistance));
          const tipStress = edgeProgress > 0 && edgeProgress < 1 ? Math.sin(edgeProgress * Math.PI) : 0;
          const afterglow = Math.exp(-Math.max(0, waveDistance - childDistance) * 4.5);
          stress = 0.07 + tipStress * 0.88 + afterglow * 0.24;
        } else if (graphEdgeIndex >= 0) {
          const graphEdge = this.fracture.edges[graphEdgeIndex];
          const nearest = Math.min(this.fracture.distance[graphEdge.a], this.fracture.distance[graphEdge.b]);
          if (Number.isFinite(nearest)) stress += Math.max(0, 1 - Math.abs(nearest - waveDistance) / stressBand) * 0.24;
        }
        stress = clamp01(stress + beamHeat * 0.95 + failurePulse * 0.2);
        cellStress = Math.max(cellStress, stress);
        const edgeLit = 0.55 + cell.edgeLight[edge] * 0.7;
        const brightness = visibility * separation * (0.1 + stress * 0.95) * edgeLit * attemptDim;
        const hot = clamp01(stress * 0.72);
        const redEdge = attemptHeat * (0.55 + cell.edgeLight[edge] * 0.5) * 0.8;
        const r = lerp(baseColor.r, 1, hot) * brightness + this.errorColor.r * redEdge;
        const g = lerp(baseColor.g, 1, hot) * brightness + this.errorColor.g * redEdge;
        const b = lerp(baseColor.b, 1, hot) * brightness + this.errorColor.b * redEdge;
        for (let vertex = 0; vertex < 6; vertex++) {
          const offset = edge * 18 + vertex * 3;
          cell.edgeGlowColors[offset] = r;
          cell.edgeGlowColors[offset + 1] = g;
          cell.edgeGlowColors[offset + 2] = b;
        }
      });
      cell.material.opacity = visibility;
      cell.material.depthWrite = visibility > 0.45;
      cell.material.emissiveIntensity = 0.045 + pulse * 0.045 + failurePulse * 0.24 + beamHeat * 0.34 + cellStress * 0.08 + attemptHeat * 0.28 + attemptDissolve * 0.07;
      cell.outline.material.opacity = (0.46 + separation * 0.18 + failurePulse * 0.3 + shimmer * separation * 0.05 + beamHeat * 0.4 + cellStress * 0.12) * attemptDim;
      cell.strata.material.opacity = visibility * separation * (0.1 + shimmer * 0.08 + beamHeat * 0.34 + cellStress * 0.16) * attemptDim;
      cell.strata.visible = cell.strata.material.opacity > 0.001;
      cell.edgeGlow.material.opacity = visibility * separation * 0.9;
      cell.edgeGlow.geometry.attributes.color.needsUpdate = true;
      cell.edgeGlow.visible = visibility * separation > 0.001;

      const flowDistance = (((reducedMotion ? 0 : t) * cell.flowRate * (1 + cellStress * 3 + beamHeat * 2.4) + cell.flowOffset * cell.perimeter) % cell.perimeter + cell.perimeter) % cell.perimeter;
      const flowPositions = cell.edgeFlow.geometry.attributes.position as THREE.BufferAttribute;
      for (let point = 0; point < CELL_FLOW_POINTS; point++) {
        this.writeCellFlowPoint(cell, flowDistance - point * Math.min(0.035, cell.perimeter * 0.02), point);
      }
      flowPositions.needsUpdate = true;
      cell.edgeFlow.material.opacity = visibility * separation * (reducedMotion ? 0.12 : 0.2 + shimmer * 0.26 + beamHeat * 0.4 + cellStress * 0.22 + attemptHeat * 0.2) * attemptDim;
      cell.edgeFlow.visible = visibility * separation > 0.001;
    });
    const attemptBeam = attempt.strength > 0.002;
    const beamX = erasing ? eraseX : attempt.x;
    const beamActive = erasing || attemptBeam;
    const beamJitter = attemptBeam && !reducedMotion
      ? Math.sin(t * 47) * 0.016 * attempt.strength + Math.sin(t * 83) * 0.008 * attempt.flash
      : 0;
    this.eraseBeam.position.x = beamX + beamJitter;
    this.eraseBeam.position.z = erasing ? 0.58 : 1.15;
    this.eraseBeam.material.color.set(erasing ? PAPER : RED);
    this.eraseBeam.scale.x = erasing
      ? (reducedMotion ? 1 : 1 + Math.sin(t * 31) * 0.18)
      : 1.7 + (reducedMotion ? 0 : attempt.flash * 0.5);
    this.eraseBeam.scale.z = erasing ? 1 : 0.12;
    this.eraseBeam.material.opacity = erasing
      ? (reducedMotion ? 0.58 : 0.58 + Math.sin(t * 31) * 0.16)
      : attempt.strength * (reducedMotion ? 0.45 : 0.5 + attempt.flash * 0.35);
    this.eraseBeam.visible = beamActive;
    this.eraseAura.position.x = beamX;
    this.eraseAura.position.z = erasing ? 0.7 : 1.2;
    this.eraseAura.material.color.set(erasing ? YELLOW : RED);
    this.eraseAura.scale.x = erasing ? 1 : 1.7;
    this.eraseAura.material.opacity = erasing
      ? (reducedMotion ? 0.08 : 0.1 + Math.sin(t * 23 + 0.8) * 0.035)
      : 0;
    this.eraseAura.visible = erasing;
    this.eraseHead.position.set(
      beamX,
      erasing
        ? (reducedMotion ? 0 : lerp(-2.28, 2.28, ((t * 0.82) % 1 + 1) % 1))
        : lerp(-2.1, 2.1, ((t * 1.13) % 1 + 1) % 1),
      erasing ? 0.64 : 1.18,
    );
    this.eraseHead.scale.z = erasing ? 1 : 0.12;
    this.eraseHead.material.color.set(erasing ? PAPER : RED);
    this.eraseHead.material.opacity = erasing
      ? (reducedMotion ? 0.45 : 0.68 + Math.sin(t * 37) * 0.2)
      : attempt.strength * (reducedMotion ? 0.4 : 0.5 + attempt.flash * 0.3);
    this.eraseHead.visible = beamActive;
    this.equationVoronoi.style.opacity = String(smooth((t - timing.l60) / 0.35));
    this.updateErrorEchoes(t, timing.fragmentEnd, reducedMotion, timing.disheartenedStart - 0.56);
  }

  private writeCellFlowPoint(cell: FractureCell, distance: number, point: number) {
    let remaining = ((distance % cell.perimeter) + cell.perimeter) % cell.perimeter;
    for (let edge = 0; edge < cell.edgeLengths.length; edge++) {
      const length = cell.edgeLengths[edge];
      if (remaining > length) {
        remaining -= length;
        continue;
      }
      const a = cell.polygon[edge];
      const b = cell.polygon[(edge + 1) % cell.polygon.length];
      const u = length > 1e-8 ? remaining / length : 0;
      const positions = cell.edgeFlow.geometry.attributes.position as THREE.BufferAttribute;
      positions.setXYZ(point, lerp(a.x, b.x, u), lerp(a.y, b.y, u), cell.thickness + 0.067);
      return;
    }
  }

  private updateErrorEchoes(t: number, failureTime: number, reducedMotion: boolean, finalFailure = -1) {
    this.errorEchoes.forEach((echo, index) => {
      const duration = 0.72 + index * 0.09;
      const firstAge = t - failureTime - echo.delay;
      const firstProgress = clamp01(firstAge / duration);
      const firstEnvelope = firstAge >= 0 && firstProgress < 1
        ? Math.sin(firstProgress * Math.PI) * (1 - firstProgress * 0.4)
        : 0;
      const secondDuration = duration * 0.85;
      const secondAge = finalFailure > 0 ? t - finalFailure - echo.delay * 0.6 : -1;
      const secondProgress = clamp01(secondAge / secondDuration);
      const secondEnvelope = secondAge >= 0 && secondProgress < 1
        ? Math.sin(secondProgress * Math.PI) * (1 - secondProgress * 0.35) * 0.6
        : 0;
      const useSecond = secondEnvelope > firstEnvelope;
      const age = useSecond ? secondAge : firstAge;
      const progress = useSecond ? secondProgress : firstProgress;
      const envelope = Math.max(firstEnvelope, secondEnvelope);
      echo.line.visible = envelope > 0.001;
      echo.line.scale.setScalar(reducedMotion ? 1 : 1 + progress * (0.025 + index * 0.012));
      echo.line.position.x = reducedMotion ? 0 : echo.drift * progress + Math.sin(age * (31 + index * 6)) * envelope * 0.008;
      echo.line.position.y = reducedMotion ? 0 : Math.cos(age * (27 + index * 5)) * envelope * 0.006;
      echo.line.rotation.z = reducedMotion ? 0 : Math.sin(age * (19 + index * 4)) * envelope * 0.006;
      echo.line.material.opacity = envelope * (0.52 - index * 0.08) * (useSecond ? 0.85 : 1);
    });
  }

  private updateCracks(reveal: number, waveDistance: number, pulse: number, t: number, crackStart: number, crackEnd: number, failurePulse: number, reducedMotion: boolean) {
    const motionTime = reducedMotion ? 0 : t;
    const graphVisible = reveal > 0.001;
    this.graphEdges.material.opacity = reveal * 0.34;
    this.graphEdges.visible = graphVisible;
    this.graphEdges3D.material.opacity = reveal * (0.5 + failurePulse * 0.14);
    this.graphEdges3D.visible = graphVisible;
    this.graphNodes.material.opacity = reveal * 0.72;
    this.graphNodes.visible = graphVisible;
    this.equationDijkstra.style.opacity = String(reveal);
    this.edgePulses.material.opacity = reveal * (0.88 + failurePulse * 0.12);
    this.edgePulses.visible = graphVisible;

    let pulseVertex = 0;
    const pulseColor = this.pulseColor;
    const errorColor = this.errorColor;
    this.fracture.edges.forEach((edge, index) => {
      const nearestDistance = Math.min(this.fracture.distance[edge.a], this.fracture.distance[edge.b]);
      const farthestDistance = Math.max(this.fracture.distance[edge.a], this.fracture.distance[edge.b]);
      const reached = Number.isFinite(nearestDistance) ? smooth((waveDistance - nearestDistance + 0.08) / 0.22) : 0;
      const settled = Number.isFinite(farthestDistance) && farthestDistance <= waveDistance + 1e-6;
      const direction = this.treeDirections.get(index) ?? (hash01(index, 6, 0x59e9) > 0.5 ? 1 : -1);
      const owner = Math.max(0, this.fracture.owner[edge.a] >= 0 ? this.fracture.owner[edge.a] : this.fracture.owner[edge.b]);
      const speed = 0.2 + hash01(index, 4, 0x59e9) * 0.08;
      for (let packet = 0; packet < EDGE_PACKETS; packet++) {
        const phase = ((motionTime * (speed + packet * 0.013) + hash01(index, 5, 0x59e9) + packet / EDGE_PACKETS + packet * 0.041) % 1 + 1) % 1;
        const head = direction > 0 ? phase : 1 - phase;
        const envelope = Math.sin(phase * Math.PI);
        const errorMix = failurePulse * (0.5 + 0.5 * Math.sin(motionTime * 17 + index * 0.7 + packet * 1.9));
        pulseColor.set(ROOT_COLORS[owner]).lerp(errorColor, errorMix);
        const strength = (0.16 + reached * 0.52 + (settled ? 0.3 : 0)) * envelope * (packet === 0 ? 1 : packet === 1 ? 0.68 : 0.42);
        for (let echo = 0; echo < EDGE_ECHO_SEGMENTS; echo++) {
          const start = clamp01(head - direction * echo * 0.032);
          const end = clamp01(head - direction * (echo + 1) * 0.032);
          const offset = pulseVertex * 3;
          this.writeNetworkPoint(this.edgePulsePositions, offset, index, start);
          this.writeNetworkPoint(this.edgePulsePositions, offset + 3, index, end);
          this.edgePulsePositions[offset + 2] += 0.025;
          this.edgePulsePositions[offset + 5] += 0.025;
          const fade = strength * Math.pow(0.58, echo);
          this.edgePulseColors.set([
            pulseColor.r * fade, pulseColor.g * fade, pulseColor.b * fade,
            pulseColor.r * fade * 0.72, pulseColor.g * fade * 0.72, pulseColor.b * fade * 0.72,
          ], offset);
          pulseVertex += 2;
        }
      }
    });
    this.edgePulses.geometry.setDrawRange(0, pulseVertex);
    this.edgePulses.geometry.attributes.position.needsUpdate = true;
    this.edgePulses.geometry.attributes.color.needsUpdate = true;

    let branchVertex = 0;
    let sparkCount = 0;
    this.fracture.tree.forEach((crack, crackIndex) => {
      const parentDistance = this.fracture.distance[crack.parent];
      const childDistance = this.fracture.distance[crack.child];
      const edgeProgress = clamp01((waveDistance - parentDistance) / Math.max(1e-6, childDistance - parentDistance));
      if (edgeProgress <= 0) {
        this.setSegment(this.crackCore, crackIndex, 0);
        this.setSegment(this.crackGlow, crackIndex, 0);
        return;
      }
      const a = this.fracture.nodes[crack.parent];
      const b = this.fracture.nodes[crack.child];
      const edge = this.fracture.edges[crack.edge];
      const forward = edge.a === crack.parent;
      const startU = forward ? 0 : 1;
      const endU = forward ? edgeProgress : 1 - edgeProgress;
      this.setNetworkPoint(crack.edge, startU, this.segmentStart);
      this.setNetworkPoint(crack.edge, endU, this.crackTip);
      this.segmentEnd.copy(this.crackTip);
      const color = this.crackColor.set(ROOT_COLORS[crack.root]);
      const growthEnergy = 1 - smooth((edgeProgress - 0.78) / 0.22);
      this.setSegment(this.crackCore, crackIndex, 0.013 + growthEnergy * 0.006);
      this.setSegment(this.crackGlow, crackIndex, 0.048 + growthEnergy * 0.03);
      if (edgeProgress < 0.999) {
        for (let tip = 0; tip < CRACK_TIP_SPARKS; tip++) {
          const angle = hash01(crack.child, tip, 0x59e9) * TAU + motionTime * (2.1 + tip * 0.7);
          const radius = reducedMotion ? 0 : (0.018 + hash01(crack.child, tip, 0x51a9) * 0.026) * (0.45 + growthEnergy);
          const offset = sparkCount * 3;
          this.sparkPositions.set([
            this.crackTip.x + Math.cos(angle) * radius,
            this.crackTip.y + Math.sin(angle) * radius,
            this.crackTip.z + 0.055 + tip * 0.006,
          ], offset);
          this.sparkColors.set([
            lerp(color.r, 1, growthEnergy * 0.45),
            lerp(color.g, 1, growthEnergy * 0.45),
            lerp(color.b, 1, growthEnergy * 0.45),
          ], offset);
          this.sparkSizes[sparkCount] = reducedMotion ? 0.045 : 0.04 + growthEnergy * 0.09;
          sparkCount++;
        }
      }

      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const length = Math.hypot(dx, dy) || 1;
      for (let branch = 0; branch < CRACK_BRANCHES; branch++) {
        const branchAt = 0.46 + branch * 0.23;
        const branchProgress = clamp01((edgeProgress - branchAt) / 0.2);
        if (branchProgress <= 0) continue;
        const branchU = forward ? branchAt : 1 - branchAt;
        this.setNetworkPoint(crack.edge, branchU, this.branchStart);
        const side = hash01(crack.child, branch, 0x59e9) > 0.5 ? 1 : -1;
        const branchLength = edge.length * (0.07 + hash01(crack.child, branch, 0x51a9) * 0.055) * branchProgress;
        const along = (hash01(crack.child, branch, 0x59d8) - 0.5) * branchLength * 0.7;
        this.branchEnd.set(
          this.branchStart.x - dy / length * side * branchLength + dx / length * along,
          this.branchStart.y + dx / length * side * branchLength + dy / length * along,
          this.branchStart.z + branchLength * 0.32,
        );
        const offset = branchVertex * 3;
        this.branchPositions.set([
          this.branchStart.x, this.branchStart.y, this.branchStart.z,
          this.branchEnd.x, this.branchEnd.y, this.branchEnd.z,
        ], offset);
        const fade = 0.45 + branchProgress * 0.55;
        this.branchColors.set([
          color.r * fade, color.g * fade, color.b * fade,
          color.r * fade * 0.55, color.g * fade * 0.55, color.b * fade * 0.55,
        ], offset);
        branchVertex += 2;
      }
    });
    this.crackCore.instanceMatrix.needsUpdate = true;
    this.crackGlow.instanceMatrix.needsUpdate = true;
    this.crackBranches.geometry.setDrawRange(0, branchVertex);
    this.crackBranches.geometry.attributes.position.needsUpdate = true;
    this.crackBranches.geometry.attributes.color.needsUpdate = true;
    this.crackBranches.material.opacity = reveal * (0.46 + failurePulse * 0.34);
    this.crackBranches.visible = reveal > 0.001 && branchVertex > 0;
    this.crackCore.material.opacity = 0.84 + pulse * 0.14;
    this.crackGlow.material.opacity = 0.21 + pulse * 0.12;

    let waveCount = 0;
    let haloCount = 0;
    const band = Math.max(0.035, this.fracture.maxDistance * 0.026);
    const ringLife = 0.48;
    const sparkLife = 0.62;
    this.waveRings.material.opacity = reveal * (reducedMotion ? 0.3 : 0.52);
    this.waveRings.visible = reveal > 0.001;
    this.settlementHalos.visible = reveal > 0.001;
    this.settlementSparks.visible = reveal > 0.001;
    this.fracture.nodes.forEach((p, i) => {
      const d = this.fracture.distance[i];
      if (!Number.isFinite(d)) return;
      const owner = Math.max(0, this.fracture.owner[i]);
      const reached = d <= waveDistance + 1e-6;
      const frontier = reached ? Math.max(0, 1 - Math.abs(d - waveDistance) / band) : 0;
      const settled = reached && d < waveDistance - band;
      this.ringColor.set(ROOT_COLORS[owner]).multiplyScalar(reached ? 0.58 + frontier * 0.72 : 0.16);
      if (frontier > 0) this.ringColor.lerp(this.nodeColor.set(PAPER), frontier * 0.5);
      this.graphNodes.setColorAt(i, this.ringColor);
      const color = this.nodeColor.set(ROOT_COLORS[owner]);
      if (reached) {
        if (frontier || !settled) {
          this.wavePositions.set([p.x, p.y, this.nodeZ(i) + 0.06], waveCount * 3);
          this.waveColors.set([color.r, color.g, color.b], waveCount * 3);
          this.waveSizes[waveCount] = reducedMotion ? 0.13 + frontier * 0.09 : 0.18 + frontier * 0.28;
          waveCount++;
        }
        const haloOffset = haloCount * 3;
        this.haloPositions.set([p.x, p.y, this.nodeZ(i) + 0.025], haloOffset);
        this.haloColors.set([color.r, color.g, color.b], haloOffset);
        this.haloSizes[haloCount] = reducedMotion ? 0.19 : 0.24 + frontier * 0.18 + Math.sin(motionTime * 1.7 + i) * 0.008;
        this.haloAlphas[haloCount] = (settled ? 0.22 : 0.34) + frontier * 0.28;
        haloCount++;
      }

      const settledAt = crackStart + d / this.fracture.maxDistance * (crackEnd - crackStart);
      const age = t - settledAt;
      const ringProgress = clamp01(age / ringLife);
      const ringActive = age >= 0 && ringProgress < 1;
      this.ringTransform.position.set(p.x, p.y, this.nodeZ(i) + 0.075);
      this.ringTransform.scale.setScalar(ringActive ? (reducedMotion ? 0.9 : 0.7 + ringProgress * 2.2) : 0);
      this.ringTransform.updateMatrix();
      this.waveRings.setMatrixAt(i, this.ringTransform.matrix);
      this.ringColor.set(ROOT_COLORS[owner]);
      if (ringActive) this.ringColor.multiplyScalar((1 - ringProgress) * (reducedMotion ? 0.55 : 1));
      else this.ringColor.set('#000000');
      this.waveRings.setColorAt(i, this.ringColor);

      if (age < 0 || age >= sparkLife) return;
      const sparkProgress = age / sparkLife;
      const fade = 1 - sparkProgress;
      const copies = reducedMotion ? 1 : SPARKS_PER_NODE;
      for (let k = 0; k < copies; k++) {
        const angle = hash01(i, k, 0x59e9) * TAU;
        const radius = reducedMotion ? 0 : (0.11 + hash01(i, k, 0x51a9) * 0.09) * sparkProgress;
        const offset = sparkCount * 3;
        this.sparkPositions.set([
          p.x + Math.cos(angle) * radius,
          p.y + Math.sin(angle) * radius + (reducedMotion ? 0 : Math.sin(sparkProgress * Math.PI) * 0.035),
          this.nodeZ(i) + 0.09,
        ], offset);
        this.sparkColors.set([color.r * fade, color.g * fade, color.b * fade], offset);
        this.sparkSizes[sparkCount] = reducedMotion ? 0.055 : 0.025 + 0.105 * fade;
        sparkCount++;
      }
    });
    if (this.graphNodes.instanceColor) this.graphNodes.instanceColor.needsUpdate = true;
    this.waveRings.instanceMatrix.needsUpdate = true;
    if (this.waveRings.instanceColor) this.waveRings.instanceColor.needsUpdate = true;
    const waveGeometry = this.wavefront.geometry;
    waveGeometry.setDrawRange(0, waveCount);
    waveGeometry.attributes.position.needsUpdate = true;
    waveGeometry.attributes.color.needsUpdate = true;
    waveGeometry.attributes.size.needsUpdate = true;
    const haloGeometry = this.settlementHalos.geometry;
    haloGeometry.setDrawRange(0, haloCount);
    haloGeometry.attributes.position.needsUpdate = true;
    haloGeometry.attributes.color.needsUpdate = true;
    haloGeometry.attributes.size.needsUpdate = true;
    haloGeometry.attributes.alpha.needsUpdate = true;
    const sparkGeometry = this.settlementSparks.geometry;
    sparkGeometry.setDrawRange(0, sparkCount);
    sparkGeometry.attributes.position.needsUpdate = true;
    sparkGeometry.attributes.color.needsUpdate = true;
    sparkGeometry.attributes.size.needsUpdate = true;
    for (const tag of this.orderTags) {
      const appear = smooth((waveDistance - tag.distance + 0.03) / 0.09);
      const fresh = Math.exp(-Math.max(0, waveDistance - tag.distance) * 5);
      tag.mesh.material.opacity = reveal * appear * 0.9;
      tag.mesh.visible = tag.mesh.material.opacity > 0.001;
      tag.mesh.scale.setScalar(1 + fresh * 0.12);
      tag.mesh.position.z = this.nodeZ(tag.node) + 0.16 + fresh * 0.04;
    }
    this.updateRadar(reveal, waveDistance, t, reducedMotion);
  }

  private updateRadar(reveal: number, waveDistance: number, t: number, reducedMotion: boolean) {
    this.radar.visible = reveal > 0.001;
    this.radar.scale.setScalar(0.76 + reveal * 0.02);
    this.radar.rotation.x = reducedMotion ? -0.08 : -0.08 + Math.sin(t * 0.15) * 0.01;
    this.radar.rotation.y = reducedMotion ? 0.03 : 0.03 + Math.cos(t * 0.13) * 0.012;
    this.radar.rotation.z = reducedMotion ? 0 : Math.sin(t * 0.11) * 0.012;
    this.radarSweep.material.opacity = reveal * (reducedMotion ? 0.3 : 0.68);
    this.radarSweep.visible = this.radarSweep.material.opacity > 0.001;
    this.radarNodes.material.opacity = reveal * 0.92;
    const angle = reducedMotion ? 0.65 : t * 0.78;
    this.radarSweepPositions.set([0, 0, 0.15], 0);
    for (let step = 0; step <= RADAR_SWEEP_POINTS; step++) {
      const radius = 0.37;
      const sweepAngle = angle - step / RADAR_SWEEP_POINTS * 0.62;
      this.radarSweepPositions.set([Math.cos(sweepAngle) * radius, Math.sin(sweepAngle) * radius, 0.15], (step + 1) * 3);
    }
    this.radarSweep.geometry.attributes.position.needsUpdate = true;

    const band = Math.max(0.035, this.fracture.maxDistance * 0.026);
    const color = this.radarColor;
    let count = 0;
    this.fracture.nodes.forEach((p, i) => {
      const d = this.fracture.distance[i];
      if (!Number.isFinite(d) || d > waveDistance + 1e-6) return;
      const frontier = Math.max(0, 1 - Math.abs(d - waveDistance) / band);
      const nodeAngle = Math.atan2(p.y, p.x);
      const delta = Math.abs(((nodeAngle - angle + Math.PI) % TAU + TAU) % TAU - Math.PI);
      const hit = Math.exp(-delta * 8);
      const offset = count * 3;
      this.radarNodePositions.set([p.x * RADAR_SCALE, p.y * RADAR_SCALE, 0.17 + d / this.fracture.maxDistance * 0.045], offset);
      color.set(ROOT_COLORS[Math.max(0, this.fracture.owner[i])]).multiplyScalar(0.45 + frontier * 0.75 + hit * 0.5);
      this.radarNodeColors.set([color.r, color.g, color.b], offset);
      count++;
    });
    this.radarNodes.geometry.setDrawRange(0, count);
    this.radarNodes.geometry.attributes.position.needsUpdate = true;
    this.radarNodes.geometry.attributes.color.needsUpdate = true;
  }

  private updateOverlay(
    t: number,
    timing: SceneTiming,
    compact: number,
    relocated: number,
    crackProgress: number,
    waveDistance: number,
    erasing: boolean,
    eraseProgress: number,
    recovery: number,
    failed: boolean,
    disheartened: number,
    reducedMotion: boolean,
  ) {
    const phase = t < timing.l60
      ? '01  HEAP COMPACTION'
      : t < timing.fragmentEnd
        ? '02  VORONOI FRACTURE / DIJKSTRA'
        : t < timing.disheartenedStart
          ? '03  ERASE REJECTED / REFS HELD'
          : '04  DISHEARTENED / PERSISTS';
    if (this.phaseLabel.textContent !== phase) this.phaseLabel.textContent = phase;
    this.heapTitle.style.opacity = String(1 - smooth((t - timing.l60) / 0.5) * 0.28);
    this.graphTitle.style.opacity = String(smooth((t - timing.l60) / 0.35));
    this.graphReadout.style.opacity = String(smooth((t - timing.l60) / 0.35));
    this.operationReadout.style.opacity = String(smooth((t - timing.l60) / 0.25));

    const heapText = compact >= 0.999
      ? `HEAP 0x0000—0xFFFF/64K\nLIVE 39K · FREE 25K\nCOMPACT · 14 · 0 HOLES`
      : `HEAP 0x0000—0xFFFF/64K\nLIVE 39K · FREE 25K\nFIRST-FIT ${String(Math.round(compact * 100)).padStart(3, '0')}% · Δ${(relocated / 1024).toFixed(1)}KiB`;
    if (heapText !== this.lastReadout) {
      this.heapReadout.textContent = heapText;
      this.lastReadout = heapText;
    }

    const frontierBand = Math.max(0.05, this.fracture.maxDistance * 0.035);
    let settled = 0;
    let frontierNodes = 0;
    let activeCracks = 0;
    this.fracture.distance.forEach(d => {
      if (!Number.isFinite(d) || d > waveDistance + 1e-6) return;
      settled++;
      if (Math.abs(d - waveDistance) <= frontierBand) frontierNodes++;
    });
    this.fracture.tree.forEach(crack => {
      const parentDistance = this.fracture.distance[crack.parent];
      const childDistance = this.fracture.distance[crack.child];
      if (parentDistance <= waveDistance && childDistance > waveDistance) activeCracks++;
    });
    const graphText = `MULTI-SOURCE DIJKSTRA\nw(u,v)=ℓ(u,v)·μ(u,v)\nSETTLED ${String(settled).padStart(2, '0')}/${this.fracture.nodes.length} · ${waveDistance.toFixed(2)}\nCRACK ${String(activeCracks).padStart(2, '0')}/${this.fracture.tree.length} · ${Math.round(crackProgress * 100)}%`;
    if (graphText !== this.lastGraphReadout) {
      this.graphReadout.textContent = graphText;
      this.lastGraphReadout = graphText;
    }

    const scanClock = Math.max(0, t - timing.sectionStart) * 0.72;
    const scanStep = Math.floor(scanClock);
    const scanRow = reducedMotion ? 1 : scanStep % HEAP_ROWS.length;
    const scanPhase = reducedMotion ? 0.5 : scanClock - scanStep;
    const scanAddress = scanRow * 0x4000 + Math.round(scanPhase * 15) * 1024;
    const telemetryTick = reducedMotion ? 0 : Math.floor(t * 12);
    const dataTick = Math.floor(hash01(scanAddress, telemetryTick, 0x59d8) * 0x10000);
    const rootRefs = new Array<number>(this.fracture.roots.length).fill(0);
    this.fracture.owner.forEach(owner => {
      if (owner >= 0 && owner < rootRefs.length) rootRefs[owner]++;
    });
    const rollbackLedger = t < timing.l60
      ? `HEAP 24 CELLS · ${this.fracture.nodes.length} NODES · ${this.fracture.edges.length} EDGES`
      : `ROLLBACK 24 REFS · OWNER ${rootRefs.map(count => String(count).padStart(2, '0')).join('/')} · ${failed ? 'EACCES' : 'RETAINED'}`;
    const secondary = `${t < timing.l60
      ? `SCAN 0x${scanAddress.toString(16).toUpperCase().padStart(4, '0')} · DATA 0x${dataTick.toString(16).toUpperCase().padStart(4, '0')} · BUS A${TRAFFIC_PACKETS}/F${TRAFFIC_PACKETS}`
      : `RADAR ${String(settled).padStart(2, '0')}/${this.fracture.nodes.length} · FRONT ${String(frontierNodes).padStart(2, '0')} · CRACK ${String(activeCracks).padStart(2, '0')}/${this.fracture.tree.length}`}\n${rollbackLedger}`;
    if (secondary !== this.lastSecondaryTelemetry) {
      this.secondaryTelemetry.textContent = secondary;
      this.lastSecondaryTelemetry = secondary;
    }

    const telemetry = t < timing.l60
      ? `FIT ${String(Math.round(compact * 100)).padStart(3, '0')}% · Δ ${(relocated / 1024).toFixed(1)} KiB · CAM ${this.camera.zoom.toFixed(3)}× · RMS ${this.ctx.audio.rms.toFixed(2)}`
      : `SET ${settled}/${this.fracture.nodes.length} · d ${waveDistance.toFixed(2)} · REF ${failed ? 'EACCES' : '24'} · CAM ${this.camera.zoom.toFixed(3)}× · RMS ${this.ctx.audio.rms.toFixed(2)}`;
    if (telemetry !== this.lastHudCode) {
      this.hudCode.textContent = telemetry;
      this.lastHudCode = telemetry;
    }
    this.motionHud.element.style.setProperty('--hud-accent', failed ? RED : t < timing.l60 ? YELLOW : BLUE);

    const operation = !failed
      ? erasing
        ? `erase(pointless_FRAGMENTS);\nscan ${String(Math.round(eraseProgress * 100)).padStart(3, '0')}% · deleting cells…`
        : 'erase(pointless_FRAGMENTS);\nstatus: pending'
      : disheartened > 0.02
        ? 'EACCES / ERASE FAILED\n24 REFS · PERSISTS'
        : recovery < 0.999
          ? `EACCES / ERASE FAILED\nRESTORING · ${String(Math.round(recovery * 100)).padStart(3, '0')}%`
          : 'EACCES / ERASE FAILED\n24 REFS RETAINED';
    if (operation !== this.lastOperation) {
      this.operationReadout.textContent = operation;
      this.operationReadout.style.color = failed ? '#ff7b68' : '#e6b52e';
      this.operationReadout.style.borderLeftColor = failed ? '#db493b' : '#e6b52e';
      this.lastOperation = operation;
    }

    this.disheartened.style.opacity = String(disheartened);
    this.disheartened.style.transform = `translateX(-50%) scale(${0.96 + disheartened * 0.04})`;
    this.disheartened.style.color = disheartened > 0.98 ? '#f2e9dc' : '#db493b';
  }
}

export const s09: SceneModule = { id: 'S09', title: 'FRAGMENTS', create: () => new S09Fragments() };

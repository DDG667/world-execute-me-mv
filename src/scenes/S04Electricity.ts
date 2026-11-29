import * as THREE from 'three';
import { BaseScene, circlePoints, line } from './BaseScene';
import { ParticleField } from './MotionKit';
import type { SceneContext, SceneModule } from '../core/types';
import type { Cues, LyricCue } from '../timeline/types';
import { clamp, fract, lerp, mulberry32, smooth } from '../core/math';

const TAU = Math.PI * 2;
const DEG = Math.PI / 180;
const VOGEL_ANGLE = 137.508 * DEG;
const PAPER = '#f2eee3';
const RED = '#e34b3f';
const YELLOW = '#e8b930';
const BLUE = '#2d68c4';
const CYAN = '#77d9e8';
const INK = '#04060b';
const RECT_HZ = 0.9;
const RC_TAU = 0.105;
const ARC_SPAN = 5;
const START_YEAR = 2026;
/** The plate camera sees only x ±aspect, while the stage art is authored to ±2.86. */
const STAGE_ZOOM = [0.7, 0.9, 0.6, 1.0, 0.65, 1.0];
/** Hold the B.C. payoff before cutting into the inspiral. */
const INSPIRAL_HOLD = 0.4;
/** Stylized GW frequency at coalescence; phase rate ∝ (t_c−t)^−3/8 stays exact. */
const GW_FREQ_SCALE = 2.0;
const SILENT_AUDIO: SceneContext['audio'] = {
  rms: 0, bass: 0, mid: 0, treble: 0, onset: 0, beatPhase: 0, bands: [],
};

interface CueWindow { start: number; end: number }
interface Timing {
  section: CueWindow;
  lines: LyricCue[];
  blind: CueWindow;
  ac: CueWindow;
  dc: CueWindow;
  bc: CueWindow;
  merger: CueWindow;
}
interface Stage {
  name: string;
  root: THREE.Group;
  overlays: HTMLElement[];
}
interface Trace {
  object: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  echoes: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>[];
  values: Float32Array;
  minX: number;
  maxX: number;
  baseY: number;
  scaleY: number;
  count: number;
}
interface ScopeSweep {
  beam: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  echoes: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>[];
  head: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
}
interface RectifierDiode {
  root: THREE.Group;
  triangle: THREE.Mesh<THREE.ExtrudeGeometry, THREE.MeshStandardMaterial>;
  bar: THREE.Mesh<THREE.BoxGeometry, THREE.MeshStandardMaterial>;
  glow: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  positive: boolean;
}
interface ChargePacket {
  mesh: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  path: THREE.Vector3[];
  lengths: number[];
  total: number;
  offset: number;
  rate: number;
  lane: number;
}
interface SignalPacket {
  mesh: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  offset: number;
}
interface TimeStream {
  curve: THREE.CatmullRomCurve3;
  packets: { mesh: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>; offset: number; width: number }[];
  epoch: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  streak: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  rate: number;
}
interface IrisRim {
  object: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  values: Float32Array;
}
interface VogelTracer {
  step: number;
  c: number;
  object: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  values: Float32Array;
  head: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
}
interface WaveRing {
  mesh: THREE.LineLoop<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  emitted: number;
  phase: number;
  orientation: THREE.Quaternion;
  spin: number;
}
interface ClockVisual {
  root: THREE.Group;
  hands: THREE.Group[];
  planes: THREE.Mesh<THREE.CircleGeometry, THREE.MeshStandardMaterial>[];
  live: HTMLElement;
  radius: number;
  rate: number;
  hourPeriod: number;
  tickPulse: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
  secondTrail: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  trailValues: Float32Array;
  tilt: THREE.Euler;
  phase: number;
}
interface VogelFamily {
  object: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  count: number;
  opacity: number;
}
interface EpochTrail {
  object: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  values: Float32Array;
  phase: number;
}
interface ArcFilament {
  mesh: THREE.Mesh<THREE.TubeGeometry, THREE.MeshBasicMaterial>;
  segments: number;
  phase: number;
}
interface BinaryBody {
  root: THREE.Group;
  sphere: THREE.Mesh<THREE.SphereGeometry, THREE.MeshPhysicalMaterial>;
  disk: THREE.Mesh<THREE.RingGeometry, THREE.ShaderMaterial>;
  halo: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  mass: number;
}

function cueFor(cues: Cues, n: number): LyricCue {
  const cue = cues.lyrics.find(item => item.line === n);
  if (!cue) throw new Error(`S04 requires lyric cue L${n}.`);
  return cue;
}

function wordWindow(cue: LyricCue, word: string, last = false): CueWindow {
  const hits = cue.keywords.filter(hit => hit.text.toLocaleLowerCase().includes(word.toLocaleLowerCase()));
  const hit = last ? hits.at(-1) : hits[0];
  if (hit) return { start: hit.start, end: hit.end };
  const text = cue.text.toLocaleLowerCase();
  const needle = word.toLocaleLowerCase();
  const index = last ? text.lastIndexOf(needle) : text.indexOf(needle);
  if (index < 0) return { start: cue.start, end: cue.end };
  const duration = cue.end - cue.start;
  const start = cue.start + duration * index / Math.max(1, text.length);
  const end = Math.min(cue.end, start + Math.max(0.09, duration * (needle.length + 1) / text.length));
  return { start, end };
}

/** Periodic steady-state solution of tau*v' + v = sin(x), 0 <= x <= pi. */
function rcHalfWave(x: number, frequency: number, tau: number) {
  const a = 1 / (TAU * frequency * tau);
  const q = Math.exp(-a * Math.PI);
  const v0 = a / (1 + a * a) * (1 + q) / (1 - q);
  const c = v0 + a / (1 + a * a);
  return c * Math.exp(-a * x) + (a * a * Math.sin(x) - a * Math.cos(x)) / (1 + a * a);
}

function rcValue(time: number) {
  const phase = ((time * TAU * RECT_HZ) % Math.PI + Math.PI) % Math.PI;
  return rcHalfWave(phase, RECT_HZ, RC_TAU);
}

/** Exact derivative of the periodic RC steady state, including the discharge slope. */
function rcSlope(time: number) {
  const phase = ((time * TAU * RECT_HZ) % Math.PI + Math.PI) % Math.PI;
  return (Math.sin(phase) - rcHalfWave(phase, RECT_HZ, RC_TAU)) / RC_TAU;
}

/** Continuous signed charge-flow phase; unlike a raw sign flip it never jumps at zero current. */
const RC_FLOW_SAMPLES = 2048;
const RC_FLOW_TABLE = new Float64Array(RC_FLOW_SAMPLES + 1);
for (let i = 0; i < RC_FLOW_SAMPLES; i++) {
  const phase = (i + 0.5) / RC_FLOW_SAMPLES * Math.PI;
  const slope = (Math.sin(phase) - rcHalfWave(phase, RECT_HZ, RC_TAU)) / RC_TAU;
  RC_FLOW_TABLE[i + 1] = RC_FLOW_TABLE[i] + (slope >= 0 ? 1 : -1) / RC_FLOW_SAMPLES;
}
function rcFlowPhase(time: number): number {
  const halfWaves = time * RECT_HZ * 2;
  const cycle = Math.floor(halfWaves);
  const scaled = fract(halfWaves) * RC_FLOW_SAMPLES;
  const index = Math.min(RC_FLOW_SAMPLES - 1, Math.floor(scaled));
  return cycle * RC_FLOW_TABLE[RC_FLOW_SAMPLES]
    + lerp(RC_FLOW_TABLE[index], RC_FLOW_TABLE[index + 1], scaled - index);
}

function writeText(element: HTMLElement, text: string): void {
  if (element.textContent !== text) element.textContent = text;
}

/** HUD text is quantized independently of the pure-t simulation to avoid needless layout work. */
function hudTime(time: number): number {
  return Math.floor(time * 20) / 20;
}

function makeGlowTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 64;
  const c = canvas.getContext('2d')!;
  const g = c.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0, 'rgba(255,255,255,1)');
  g.addColorStop(0.16, 'rgba(255,255,255,.95)');
  g.addColorStop(0.42, 'rgba(255,255,255,.25)');
  g.addColorStop(1, 'rgba(255,255,255,0)');
  c.fillStyle = g;
  c.fillRect(0, 0, 64, 64);
  return canvas;
}

function beatPulse(time: number, beats: number[]) {
  if (!beats.length) return 0;
  let lo = 0;
  let hi = beats.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (beats[mid] < time) lo = mid + 1;
    else hi = mid - 1;
  }
  const before = beats[Math.max(0, hi)] ?? time;
  const after = beats[Math.min(beats.length - 1, lo)] ?? time;
  const distance = Math.min(Math.abs(time - before), Math.abs(time - after));
  return Math.exp(-Math.pow(distance / 0.065, 2));
}

function polylineMetrics(path: THREE.Vector3[]) {
  const lengths: number[] = [];
  let total = 0;
  for (let i = 1; i < path.length; i++) {
    total += path[i - 1].distanceTo(path[i]);
    lengths.push(total);
  }
  return { lengths, total };
}

/** Hide wrapped flow endpoints so a packet never appears to streak back across the stage. */
function flowEnvelope(u: number, edge = 0.06): number {
  return smooth(u / edge) * smooth((1 - u) / edge);
}

/** Deterministic shell depth shared by sunflower points, parastichies and tracers. */
function sunflowerDepth(n: number): number {
  return Math.sin(n * 2.399963229728653) * Math.sqrt(Math.max(0, n) / 5000) * 0.3;
}

/** Closed concentric m=2 quadrupole ring; scaled outward by each wavefront. */
function gwQuadrupoleRing(color: THREE.ColorRepresentation, segments = 256): THREE.LineLoop<THREE.BufferGeometry, THREE.LineBasicMaterial> {
  const points: THREE.Vector3[] = [];
  for (let i = 0; i < segments; i++) {
    const theta = (i / segments) * TAU;
    const radius = 1 + 0.1 * Math.cos(2 * theta) + 0.03 * Math.cos(4 * theta);
    points.push(new THREE.Vector3(Math.cos(theta) * radius, Math.sin(theta) * radius, 0));
  }
  const line = new THREE.LineLoop(
    new THREE.BufferGeometry().setFromPoints(points),
    new THREE.LineBasicMaterial({
      color, transparent: true, opacity: 0, blending: THREE.NormalBlending, depthWrite: false,
    }),
  );
  line.renderOrder = 31;
  return line;
}

function samplePolyline(path: THREE.Vector3[], lengths: number[], total: number, u: number, target: THREE.Vector3) {
  const distance = clamp(u) * total;
  let lo = 0;
  let hi = lengths.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (lengths[mid] < distance) lo = mid + 1;
    else hi = mid;
  }
  const segment = lo;
  const start = segment === 0 ? 0 : lengths[segment - 1];
  const local = (distance - start) / Math.max(1e-6, lengths[segment] - start);
  target.lerpVectors(path[segment], path[segment + 1], clamp(local));
}

interface Discharge {
  nodes: THREE.Vector3[];
  colors: Float32Array;
  segments: Float32Array;
  path: THREE.Vector3[];
}

/** Niemeyer–Pietronero–Sinai dielectric breakdown growth on a seeded lattice. */
function growDischarge(): Discharge {
  const width = 63;
  const height = 31;
  const size = width * height;
  const maxNodes = 680;
  const eta = 1;
  const random = mulberry32(0x17acdc);
  const potential = new Float64Array(size);
  const occupied = new Uint8Array(size);
  const parent = new Int32Array(size);
  const depth = new Int16Array(size);
  const descendants = new Int32Array(size);
  const order: number[] = [];
  const frontier = new Set<number>();
  parent.fill(-1);
  const seed = (height >> 1) * width;
  const target = (height >> 1) * width + width - 1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) potential[y * width + x] = 1 - x / (width - 1);
  }
  occupied[seed] = 1;
  potential[seed] = 0;
  order.push(seed);

  const addFrontier = (index: number) => {
    const x = index % width;
    const y = Math.floor(index / width);
    const candidates = [[x + 1, y], [x - 1, y], [x, y + 1], [x, y - 1]] as const;
    for (const [nx, ny] of candidates) {
      if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
      const next = ny * width + nx;
      if (!occupied[next]) frontier.add(next);
    }
  };
  const relax = () => {
    const omega = 1.72;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const index = y * width + x;
        if (occupied[index]) {
          potential[index] = 0;
          continue;
        }
        if (x === 0) { potential[index] = 1; continue; }
        if (x === width - 1) { potential[index] = 0; continue; }
        const left = potential[index - 1];
        const right = potential[index + 1];
        const above = y === 0 ? potential[index + width] : potential[index - width];
        const below = y === height - 1 ? potential[index - width] : potential[index + width];
        potential[index] += omega * ((left + right + above + below) * 0.25 - potential[index]);
      }
    }
  };

  addFrontier(seed);
  let connected = false;
  while (order.length < maxNodes && frontier.size) {
    for (let sweep = 0; sweep < 28; sweep++) relax();
    const candidates = Array.from(frontier);
    let chosen = -1;
    const tx = target % width;
    const ty = Math.floor(target / width);
    for (const index of candidates) {
      const x = index % width;
      const y = Math.floor(index / width);
      if (Math.abs(x - tx) + Math.abs(y - ty) === 1) { chosen = target; break; }
    }
    if (chosen < 0) {
      let total = 0;
      const weights = candidates.map(index => {
        const weight = Math.pow(Math.abs(potential[index]), eta);
        total += weight;
        return weight;
      });
      let sample = random() * total;
      for (let i = 0; i < candidates.length; i++) {
        sample -= weights[i];
        if (sample <= 0) { chosen = candidates[i]; break; }
      }
      if (chosen < 0) chosen = candidates[candidates.length - 1];
    }
    const px = chosen % width;
    const py = Math.floor(chosen / width);
    const neighbours = [[px + 1, py], [px - 1, py], [px, py + 1], [px, py - 1]] as const;
    let predecessor = -1;
    for (const [x, y] of neighbours) {
      if (x < 0 || x >= width || y < 0 || y >= height) continue;
      const index = y * width + x;
      if (occupied[index]) { predecessor = index; break; }
    }
    if (predecessor < 0) { frontier.delete(chosen); continue; }
    parent[chosen] = predecessor;
    depth[chosen] = depth[predecessor] + 1;
    occupied[chosen] = 1;
    potential[chosen] = 0;
    order.push(chosen);
    frontier.delete(chosen);
    addFrontier(chosen);
    if (chosen === target) { connected = true; break; }
  }

  if (!connected) {
    let start = order[0];
    for (const index of order) if ((index % width) > (start % width)) start = index;
    const previous = new Int32Array(size);
    previous.fill(-2);
    previous[start] = -1;
    const queue = new Int32Array(size);
    let head = 0;
    let tail = 0;
    queue[tail++] = start;
    while (head < tail && previous[target] === -2) {
      const index = queue[head++];
      const x = index % width;
      const y = Math.floor(index / width);
      const neighbours = [[x + 1, y], [x, y + 1], [x, y - 1], [x - 1, y]] as const;
      for (const [nx, ny] of neighbours) {
        if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
        const next = ny * width + nx;
        if (previous[next] !== -2 || (occupied[next] && next !== target)) continue;
        previous[next] = index;
        queue[tail++] = next;
      }
    }
    if (previous[target] !== -2) {
      const route: number[] = [];
      for (let index = target; index !== -1; index = previous[index]) route.push(index);
      route.reverse();
      for (let i = 1; i < route.length; i++) {
        const index = route[i];
        parent[index] = route[i - 1];
        depth[index] = depth[route[i - 1]] + 1;
        occupied[index] = 1;
        order.push(index);
      }
    }
  }

  for (let i = order.length - 1; i > 0; i--) descendants[parent[order[i]]]++;
  const nodes = order.map(index => new THREE.Vector3(
    ((index % width) / (width - 1) - 0.5) * ARC_SPAN,
    (Math.floor(index / width) / (height - 1) - 0.5) * 2.1,
    // Display depth is deterministic and does not alter the lattice growth weights.
    Math.sin(index * 12.9898 + 78.233) * 0.11 + Math.cos(index * 0.61) * 0.055,
  ));
  const colors = new Float32Array(nodes.length * 3);
  const segments = new Float32Array(Math.max(0, nodes.length - 1) * 6);
  const nodeIndexByGrid = new Map(order.map((grid, index) => [grid, index]));
  const blue = new THREE.Color('#4c8dff');
  const cyan = new THREE.Color('#9eeaff');
  const red = new THREE.Color('#e34b3f');
  for (let i = 0; i < nodes.length; i++) {
    const tint = blue.clone().lerp(cyan, clamp(depth[order[i]] / 36));
    if (descendants[order[i]] > 5) tint.lerp(red, 0.28);
    colors.set([tint.r, tint.g, tint.b], i * 3);
    if (i === 0) continue;
    const a = nodes[i];
    const b = nodes[nodeIndexByGrid.get(parent[order[i]])!];
    segments.set([a.x, a.y, a.z, b.x, b.y, b.z], (i - 1) * 6);
  }
  const endpoint = occupied[target] ? target : order.reduce((best, index) => depth[index] > depth[best] ? index : best, order[0]);
  const main: number[] = [];
  for (let index = endpoint; index !== -1; index = parent[index]) main.push(index);
  main.reverse();
  const nodeByGrid = new Map(order.map((grid, index) => [grid, nodes[index]]));
  const path = main.map(index => nodeByGrid.get(index)!).filter(Boolean);
  if (path.length < 2) path.push(nodes[nodes.length - 1]);
  return { nodes, colors, segments, path };
}

class ElectricityScene extends BaseScene {
  readonly id = 'S04';
  readonly title = 'ELECTRICITY AND TIME';

  private timing!: Timing;
  private stages: Stage[] = [];
  private activeStage = -1;
  private stageTag!: HTMLElement;
  private rail: HTMLElement[] = [];
  private glow!: THREE.CanvasTexture;
  private plateCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 100);
  private orbitCamera = new THREE.PerspectiveCamera(42, 1, 0.01, 100);
  private backdrop = new THREE.Group();
  private motionParticles?: ParticleField;

  private arcRoot!: THREE.Group;
  private arcTree!: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private arcPoints!: THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial>;
  private arcCore!: THREE.Mesh<THREE.TubeGeometry, THREE.MeshBasicMaterial>;
  private arcFilaments: ArcFilament[] = [];
  private arcEchoes: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>[] = [];
  private arcField = new THREE.Group();
  private arcCharges!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private electrodes: THREE.Group[] = [];
  private gapRail!: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private arcFlash!: THREE.PointLight;
  private arcPrelude!: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private arcPlateMaterial!: THREE.MeshStandardMaterial;
  private arcElectrodeGlows: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>[] = [];
  private arcCount = 0;
  private coreSegments = 1;
  private arcReadout!: HTMLElement;

  private traces: Trace[] = [];
  private traceHeads: THREE.Mesh[] = [];
  private scopeSweeps: ScopeSweep[] = [];
  private rectifierStage!: THREE.Group;
  private rectifierSource = new THREE.Group();
  private rectifierBridge = new THREE.Group();
  private rectifierRC = new THREE.Group();
  private rectifierDiodes: RectifierDiode[] = [];
  private currentDots: ChargePacket[] = [];
  private signalPackets: SignalPacket[] = [];
  private capacitorPlates: THREE.Mesh<THREE.BoxGeometry, THREE.MeshStandardMaterial>[] = [];
  private capacitorDielectric!: THREE.Mesh<THREE.BoxGeometry, THREE.MeshPhysicalMaterial>;
  private capacitorGlow!: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private capacitorChargeMarks: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>[] = [];
  private dielectricDipoles!: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private dielectricPositions = new Float32Array(7 * 6);
  private rectifierStatus!: HTMLElement;
  private rippleReadout!: HTMLElement;
  private rectifierPhasor = new THREE.Group();
  private phasorVector!: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private phasorFold!: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private phasorArc!: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private phasorTip!: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private phasorFoldTip!: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private phasorReadout!: HTMLElement;
  private rcMean = 0;
  private rcRipple = 0;

  private iris!: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  private irisRims: IrisRim[] = [];
  private diffraction!: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  private diffractionScan!: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private apertureWavefronts: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>[] = [];
  private aperturePeaks: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>[] = [];
  private apertureGeometryValue = -1;
  private apertureReadout!: HTMLElement;
  private apertureStreaks: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>[] = [];
  private apertureBlackout!: HTMLElement;
  private apertureClosed!: HTMLElement;
  private vogelBlackout!: HTMLElement;

  private vogel!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private vogelRoot = new THREE.Group();
  private vogelLines = new THREE.Group();
  private vogelFamilies: VogelFamily[] = [];
  private vogelTracers: VogelTracer[] = [];
  private vogelTracerTime = -1;
  private vogelTracerReduced = false;
  private vogelReadout!: HTMLElement;

  private clocks: ClockVisual[] = [];
  private timeStreams: TimeStream[] = [];
  private yearReadout!: HTMLElement;
  private reverseReadout!: HTMLElement;
  private reversalBanner!: HTMLElement;
  private reversalSweep!: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private epochMarker!: THREE.Mesh;
  private epochStreaks: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>[] = [];
  private epochTrails: EpochTrail[] = [];
  private readonly streamTangent = new THREE.Vector3();

  private binaryRoot = new THREE.Group();
  private readonly orbitalPlane = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.48, -0.32, -0.18));
  private readonly orbitalScratch = new THREE.Vector3();
  private bodies: BinaryBody[] = [];
  private binaryTrails: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>[] = [];
  private waveRings: WaveRing[] = [];
  private gwEchoes: WaveRing[] = [];
  private ringdownRings: WaveRing[] = [];
  private binaryFlash!: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  private whiteout!: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  private mergerLight!: THREE.PointLight;
  private remnant!: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
  private remnantDisk!: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  private mergerJets: THREE.Mesh<THREE.ConeGeometry, THREE.MeshBasicMaterial>[] = [];
  private strainTrace!: Trace;
  private binaryReadout!: HTMLElement;
  private binaryStart = 0;
  private binaryDuration = 1;

  constructor() {
    super(false);
    this.camera = this.plateCamera;
    this.plateCamera.position.set(0, 0, 8);
    this.plateCamera.lookAt(0, 0, 0);
    this.orbitCamera.position.set(0, -2.65, 8.6);
    this.orbitCamera.lookAt(0, 0, 0);
    this.scene.background = new THREE.Color(INK);
    this.scene.add(new THREE.AmbientLight('#b9c8e8', 1.25));
    const key = new THREE.DirectionalLight('#fff0cf', 3.4);
    key.position.set(-3, 4, 6);
    this.scene.add(key);
    const rim = new THREE.PointLight('#4f86ff', 22, 20, 2);
    rim.position.set(3, -2, 4);
    this.scene.add(rim);
    this.scene.add(this.backdrop);
  }

  init(ctx: SceneContext): void {
    super.init(ctx);
    this.configureCues(ctx.cues);
    this.buildChrome();
    this.glow = this.canvasTexture(64, 64, c => c.drawImage(makeGlowTexture(), 0, 0));
    this.buildBackdrop();
    this.buildMotionField();
    this.buildArc();
    this.buildRectifier();
    this.buildAperture();
    this.buildVogel();
    this.buildReverse();
    this.buildInspiral();
    this.stages.forEach(stage => { stage.root.visible = true; });
    ctx.renderer.compile(this.scene, this.plateCamera);
    ctx.renderer.compile(this.scene, this.orbitCamera);
    this.stages.forEach(stage => { stage.root.visible = false; });
    this.resize(ctx.width, ctx.height);
    this.update(this.timing.section.start, ctx);
  }

  enter(t: number): void {
    this.update(t, this.ctx);
  }

  update(t: number, ctx: SceneContext): void {
    this.ctx = ctx;
    const time = Number.isFinite(t) ? t : this.timing.section.start;
    const [l17, l18, l19, l20, l21, , l23] = this.timing.lines;
    const active = time < l18.start ? 0
      : time < l19.start ? 1
        : time < l20.start ? 2
          : time < l21.start ? 3
            : time < l23.start + INSPIRAL_HOLD ? 4 : 5;
    this.setActive(active);
    this.updateCameraMotion(time, active);
    this.motionParticles?.update(time, SILENT_AUDIO, ctx.pixelRatio, ctx.reducedMotion);
    if (active === 0) this.updateArc(time);
    else if (active === 1) this.updateRectifier(time);
    else if (active === 2) this.updateAperture(time);
    else if (active === 3) this.updateVogel(time);
    else if (active === 4) this.updateReverse(time);
    else this.updateInspiral(time);
  }

  resize(width: number, height: number): void {
    const aspect = width / Math.max(1, height);
    const fit = Math.min(1, aspect / 1.55);
    this.root.scale.setScalar(fit);
    this.plateCamera.left = -aspect;
    this.plateCamera.right = aspect;
    this.plateCamera.top = 1;
    this.plateCamera.bottom = -1;
    this.plateCamera.updateProjectionMatrix();
    this.orbitCamera.aspect = aspect;
    this.orbitCamera.updateProjectionMatrix();
    if (this.vogel) this.vogel.material.uniforms.uPixelRatio.value = Math.min(this.ctx?.pixelRatio ?? 1, 2);
    if (this.arcCharges) this.arcCharges.material.uniforms.uPixelRatio.value = Math.min(this.ctx?.pixelRatio ?? 1, 2);
    this.clocks.forEach(clock => {
      const clockZoom = STAGE_ZOOM[4];
      clock.live.style.left = `${(0.5 + clock.root.position.x * fit * clockZoom / (2 * aspect)) * 100}%`;
      clock.live.style.top = `${(0.5 - (clock.root.position.y - clock.radius - 0.075) * fit * clockZoom / 2) * 100}%`;
    });
  }

  private updateCameraMotion(time: number, active: number): void {
    if (active === 5) {
      this.orbitCamera.position.set(0, -2.65, 8.6);
      const delta = time - this.timing.merger.start;
      const approach = delta < 0
        ? Math.pow(clamp(1 - Math.max(0, -delta) / this.binaryDuration, 0, 1), 3)
        : 1;
      this.orbitCamera.position.z -= 0.55 * approach;
      let fov = 42 - 4 * approach;
      if (!this.ctx.reducedMotion) {
        const drift = 0.14 * Math.sin(time * 0.21) * (0.35 + 0.65 * approach);
        this.orbitCamera.position.x += drift;
        this.orbitCamera.position.y += 0.09 * Math.cos(time * 0.17) * (0.3 + 0.7 * approach);
        this.orbitCamera.lookAt(0, 0, 0);
        this.orbitCamera.rotateZ(0.012 * Math.sin(time * 0.23) * (1 - Math.exp(-Math.max(0, delta) * 4)));
        const amplitude = delta < 0
          ? 0.004 * approach
          : 0.014 * Math.exp(-Math.max(0, delta) * 5.5);
        this.orbitCamera.position.x += amplitude * (Math.sin(time * 71) + 0.45 * Math.sin(time * 113));
        this.orbitCamera.position.y += amplitude * (Math.sin(time * 83 + 1.7) + 0.35 * Math.sin(time * 127));
        if (delta >= 0) {
          const kick = Math.exp(-delta * 7.5);
          const impactX = kick * (0.16 * Math.sin(delta * 83) + 0.045 * Math.sin(delta * 137));
          const impactY = kick * (0.11 * Math.cos(delta * 71) + 0.03 * Math.sin(delta * 119));
          this.orbitCamera.position.x += impactX;
          this.orbitCamera.position.y += impactY;
          this.orbitCamera.position.z -= 0.22 * kick;
          this.orbitCamera.lookAt(impactX * 0.12, impactY * 0.12, 0);
          fov += 2.5 * kick;
        }
      } else {
        this.orbitCamera.lookAt(0, 0, 0);
      }
      if (this.orbitCamera.fov !== fov) {
        this.orbitCamera.fov = fov;
        this.orbitCamera.updateProjectionMatrix();
      }
      return;
    }

    const cue = this.timing.lines[active];
    const local = clamp((time - cue.start) / Math.max(0.001, cue.end - cue.start));
    const eased = smooth(local);
    const breathing = Math.sin(local * Math.PI);
    const reversal = active === 4 ? Math.exp(-Math.pow((time - this.timing.bc.start) / 0.22, 2)) : 0;
    let zoom = STAGE_ZOOM[active];
    let panX = 0;
    let panY = 0;
    let roll = 0;
    if (!this.ctx.reducedMotion) {
      zoom *= 1 + 0.018 * breathing + 0.012 * reversal;
      if (active === 0) {
        panX = lerp(-0.1, 0.06, eased);
        panY = lerp(0.035, -0.02, eased);
      } else if (active === 1) {
        // Travel from the AC source through the bridge to the RC filter.
        panX = lerp(-0.2, 0.22, eased) + 0.02 * Math.sin(time * 0.31);
        panY = lerp(0.03, -0.02, eased);
        zoom *= 0.985 + 0.03 * Math.sin(local * Math.PI);
      } else if (active === 2) {
        panX = lerp(0.12, -0.08, eased);
        panY = lerp(0.02, -0.01, eased);
        roll = 0.012 * Math.sin(time * 0.19);
        zoom *= 1 - 0.035 * eased;
      } else if (active === 3) {
        panX = 0.03 * Math.sin(time * 0.17);
        panY = 0.02 * Math.cos(time * 0.21);
        roll = 0.026 * Math.sin(time * 0.15 + 0.6);
        zoom *= 1 + 0.025 * Math.sin(local * Math.PI * 0.9);
      } else if (active === 4) {
        panX = lerp(0.1, -0.08, eased);
        panY = 0.018 * Math.sin(time * 0.27);
        roll = 0.008 * Math.sin(time * 0.37);
        zoom *= 0.97 + 0.03 * (1 - eased);
      }
      panX += breathing * 0.012 * Math.sin(time * 0.43 + active * 1.7) + reversal * 0.018;
      panY += breathing * 0.009 * Math.cos(time * 0.37 + active);
    }
    this.plateCamera.position.set(panX, panY, 8);
    this.plateCamera.lookAt(0, 0, 0);
    if (roll) this.plateCamera.rotateZ(roll);
    if (this.plateCamera.zoom !== zoom) {
      this.plateCamera.zoom = zoom;
      this.plateCamera.updateProjectionMatrix();
    }
  }

  private configureCues(cues: Cues): void {
    const section = cues.sections.find(item => item.id === this.id);
    if (!section) throw new Error('S04 requires an S04 section cue.');
    const lines = Array.from({ length: 8 }, (_, i) => cueFor(cues, 17 + i));
    const l18 = lines[1];
    const l19 = lines[2];
    const l22 = lines[5];
    const l24 = lines[7];
    const bcHits = l22.keywords.filter(hit => /B\.?\s*C\.?/i.test(hit.text));
    this.timing = {
      section: { start: section.start, end: section.end },
      lines,
      blind: wordWindow(l19, 'blind'),
      ac: wordWindow(l18, 'AC'),
      dc: wordWindow(l18, 'DC', true),
      bc: bcHits.at(-1) ?? wordWindow(l22, 'B.C', true),
      merger: wordWindow(l24, 'deeply', true),
    };
  }

  private buildChrome(): void {
    const style = document.createElement('style');
    style.textContent = `
      .scene-S04 .lyric-layer{color:#f4efe2;text-shadow:0 2px 24px #000,0 0 38px #0009}
      .s04-tag{position:absolute;left:5%;top:8.2%;font:500 clamp(9px,.72vw,14px)/1.4 'IBM Plex Mono',monospace;letter-spacing:.2em;color:#dbe5edcc;text-shadow:0 1px 12px #000}
      .s04-rail{position:absolute;left:5%;top:11.5%;display:flex;gap:5px;width:31%}
      .s04-rail i{display:block;height:2px;flex:1;background:#eeeade26;transition:background .12s,box-shadow .12s}
      .s04-readout{position:absolute;width:max-content;max-width:min(30vw,360px);font:400 clamp(8px,.72vw,14px)/1.35 'IBM Plex Mono',monospace;font-variant-numeric:tabular-nums;letter-spacing:.06em;color:#d9e3e8;white-space:pre-line;text-shadow:0 1px 8px #000;background:linear-gradient(90deg,#04060bb8,#04060b38);border-left:1px solid #77d9e84d;padding:.38em .62em;pointer-events:none}
      .s04-year{position:absolute;font:500 clamp(34px,5.7vw,102px)/1 'IBM Plex Mono',monospace;font-variant-numeric:tabular-nums;letter-spacing:-.05em;color:#f2eee3;text-shadow:0 0 30px #000,0 0 36px #e8b93022;white-space:nowrap;pointer-events:none}
      .s04-small{width:max-content;max-width:42vw;white-space:nowrap;font-size:clamp(8px,.62vw,12px);letter-spacing:.13em;color:#aebcc7;text-shadow:0 1px 10px #000;background:#04060b96;padding:.08em .34em}
      .s04-warm{color:#f0ca70}.s04-cold{color:#80b8ff}.s04-red{color:#ef6a59}
      .s04-panel{position:absolute;font:500 clamp(9px,.66vw,12px)/1.4 'IBM Plex Mono',monospace;letter-spacing:.14em;color:#cbd6de;background:#04060bc4;border-top:1px solid #a7b8c738;padding:.22em .48em;pointer-events:none}
      .s04-flow{position:absolute;font:500 clamp(9px,.68vw,13px)/1.4 'IBM Plex Mono',monospace;letter-spacing:.1em;color:#dbe5ed;white-space:nowrap;text-shadow:0 0 12px #000;background:#04060b96;padding:.1em .35em;pointer-events:none}
      .s04-reverse-banner{position:absolute;font:500 clamp(9px,.72vw,14px)/1.4 'IBM Plex Mono',monospace;letter-spacing:.14em;color:#fff0dc;background:#04060be0;border-left:2px solid #e34b3f;border-right:2px solid #77d9e8;padding:.35em .7em;white-space:nowrap;pointer-events:none}
      .scene-S04 .equation .katex-display{margin:0}
    `;
    this.overlay.append(style);
    this.stageTag = this.label('01 / DIELECTRIC BREAKDOWN', 0.05, 0.082, 's04-tag');
    const rail = document.createElement('div');
    rail.className = 's04-rail';
    for (let i = 0; i < 6; i++) {
      const segment = document.createElement('i');
      rail.append(segment);
      this.rail.push(segment);
    }
    this.overlay.append(rail);
  }

  private newStage(name: string): Stage {
    const root = new THREE.Group();
    root.name = name;
    root.visible = false;
    this.root.add(root);
    const stage: Stage = { name, root, overlays: [] };
    this.stages.push(stage);
    return stage;
  }

  private place(stage: Stage, el: HTMLElement, x: number, y: number, anchor: 'left' | 'center' | 'right' = 'left') {
    el.style.left = `${x * 100}%`;
    el.style.top = `${y * 100}%`;
    el.style.textAlign = anchor;
    if (anchor === 'center') el.style.transform = 'translateX(-50%)';
    if (anchor === 'right') el.style.transform = 'translateX(-100%)';
    stage.overlays.push(el);
    return el;
  }

  private stageLabel(stage: Stage, text: string, x: number, y: number, anchor: 'left' | 'center' | 'right' = 'left', className = '') {
    return this.place(stage, this.label(text, x, y, className), x, y, anchor);
  }

  private stageEquation(stage: Stage, tex: string, x: number, y: number, display = false, anchor: 'left' | 'center' | 'right' = 'left') {
    const el = this.place(stage, this.equation(tex, x, y, display), x, y, anchor);
    // KaTeX blocks have no positioning of their own; without this the whole
    // stage's formulas flow at the overlay origin and clip against the frame.
    el.style.position = 'absolute';
    el.style.width = 'max-content';
    el.style.maxWidth = '90vw';
    return el;
  }

  private setActive(active: number): void {
    if (this.activeStage === active) return;
    this.activeStage = active;
    this.stages.forEach((stage, i) => {
      stage.root.visible = i === active;
      stage.overlays.forEach(el => { el.style.display = i === active ? '' : 'none'; });
    });
    this.camera = active === 5 ? this.orbitCamera : this.plateCamera;
    this.backdrop.visible = active !== 5;
    const colors = [CYAN, YELLOW, BLUE, YELLOW, RED, PAPER];
    this.stageTag.textContent = [
      '01 / DIELECTRIC BREAKDOWN', '02 / FULL-WAVE RECTIFIER', '03 / SIX-BLADE DIFFRACTION',
      '04 / VOGEL SPIRAL', '05 / REVERSE TIME', '06 / BINARY INSPIRAL',
    ][active];
    this.rail.forEach((el, i) => {
      el.style.background = i === active ? colors[i] : '#eeeade26';
      el.style.boxShadow = i === active ? `0 0 12px ${colors[i]}88` : 'none';
    });
  }

  private buildBackdrop(): void {
    const grid = new THREE.GridHelper(18, 36, '#52677d', '#52677d');
    grid.rotation.x = Math.PI / 2;
    grid.position.z = -1.6;
    const material = grid.material as THREE.Material;
    material.transparent = true;
    material.opacity = 0.045;
    material.depthWrite = false;
    this.backdrop.add(grid);
    const random = mulberry32(0x504);
    const positions: number[] = [];
    for (let i = 0; i < 620; i++) positions.push((random() - 0.5) * 16, (random() - 0.5) * 9, -1.2 - random());
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    this.backdrop.add(new THREE.Points(geometry, new THREE.PointsMaterial({
      color: '#b9d3e8', size: 0.008, transparent: true, opacity: 0.28, depthWrite: false,
    })));
  }

  private buildMotionField(): void {
    this.motionParticles = new ParticleField(this.scene, {
      count: 224,
      color: '#8fb7c8',
      size: 0.045,
      bounds: new THREE.Vector3(3.9, 2.1, 0.3),
      speed: 0.18,
      opacity: 0.16,
      seed: 0x2404,
    });
    this.motionParticles.points.position.z = -1.35;
    this.root.add(this.motionParticles.points);
  }

  private buildArc(): void {
    const stage = this.newStage('arc');
    this.arcRoot = stage.root;
    const discharge = growDischarge();
    this.arcCount = discharge.nodes.length;
    const segmentGeometry = new THREE.BufferGeometry();
    segmentGeometry.setAttribute('position', new THREE.Float32BufferAttribute(discharge.segments, 3));
    this.arcTree = new THREE.LineSegments(segmentGeometry, new THREE.LineBasicMaterial({
      color: '#79baff', transparent: true, opacity: 0.58, blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    const pointGeometry = new THREE.BufferGeometry();
    pointGeometry.setAttribute('position', new THREE.Float32BufferAttribute(discharge.nodes.flatMap(node => [node.x, node.y, node.z]), 3));
    pointGeometry.setAttribute('color', new THREE.Float32BufferAttribute(discharge.colors, 3));
    this.arcPoints = new THREE.Points(pointGeometry, new THREE.PointsMaterial({
      map: this.glow, size: 0.075, vertexColors: true, transparent: true, opacity: 0.82,
      blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: true,
    }));
    const curve = new THREE.CatmullRomCurve3(discharge.path, false, 'centripetal', 0.08);
    const tubularSegments = Math.max(96, Math.min(720, discharge.path.length * 2));
    this.arcCore = new THREE.Mesh(
      new THREE.TubeGeometry(curve, tubularSegments, 0.009, 5, false),
      new THREE.MeshBasicMaterial({ color: '#fff2c7', transparent: true, opacity: 0.96, blending: THREE.AdditiveBlending }),
    );
    this.coreSegments = tubularSegments;
    for (let i = 0; i < 5; i++) {
      const points: THREE.Vector3[] = [];
      for (let j = 0; j <= 112; j++) {
        const u = j / 112;
        const point = curve.getPoint(u);
        const taper = Math.sin(u * Math.PI);
        point.y += taper * (0.032 + i * 0.009) * Math.sin(u * TAU * (2 + i * 0.31) + i * 1.7);
        point.z += taper * (0.15 + i * 0.07) * Math.sin(u * TAU * (1.4 + i * 0.23) + i * 2.1);
        points.push(point);
      }
      const filamentCurve = new THREE.CatmullRomCurve3(points, false, 'centripetal');
      const segments = 192;
      const mesh = new THREE.Mesh(
        new THREE.TubeGeometry(filamentCurve, segments, 0.0035 + i * 0.0007, 5, false),
        new THREE.MeshBasicMaterial({
          color: i % 2 ? CYAN : '#6ea8ff', transparent: true, opacity: 0,
          blending: THREE.AdditiveBlending, depthWrite: false,
        }),
      );
      this.arcRoot.add(mesh);
      this.arcFilaments.push({ mesh, segments, phase: i * 1.37 });
    }
    this.arcRoot.add(this.arcTree, this.arcPoints, this.arcCore, this.arcField);
    for (let i = 0; i < 3; i++) {
      const echo = new THREE.LineSegments(segmentGeometry, new THREE.LineBasicMaterial({
        color: i === 1 ? CYAN : '#4c8dff', transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      echo.position.z = -0.018 - i * 0.008;
      echo.renderOrder = -1;
      this.arcRoot.add(echo);
      this.arcEchoes.push(echo);
    }

    const plateMaterial = new THREE.MeshStandardMaterial({
      color: '#647383', emissive: '#1b4f9e', emissiveIntensity: 0.08, metalness: 0.92, roughness: 0.23,
    });
    this.arcPlateMaterial = plateMaterial;
    const edgeMaterial = new THREE.LineBasicMaterial({ color: '#b7d9f2', transparent: true, opacity: 0.52 });
    for (let i = 0; i < 2; i++) {
      const group = new THREE.Group();
      const plate = new THREE.Mesh(new THREE.BoxGeometry(0.085, 1.28, 0.18), plateMaterial);
      const edges = new THREE.LineSegments(new THREE.EdgesGeometry(plate.geometry), edgeMaterial);
      const collar = new THREE.Mesh(new THREE.BoxGeometry(0.19, 0.13, 0.3), new THREE.MeshStandardMaterial({
        color: i ? '#9d3d32' : '#315f9e', emissive: i ? '#7a2a20' : '#1d3f72', emissiveIntensity: 0.08,
        metalness: 0.72, roughness: 0.32,
      }));
      collar.position.y = -0.7;
      const plateGlow = new THREE.Mesh(new THREE.PlaneGeometry(0.52, 1.62), new THREE.MeshBasicMaterial({
        map: this.glow, color: i ? '#e0644f' : '#5c95ff', transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      plateGlow.position.z = -0.03;
      group.add(plateGlow, plate, edges, collar);
      this.arcRoot.add(group);
      this.electrodes.push(group);
      this.arcElectrodeGlows.push(plateGlow);
    }
    this.arcPrelude = new THREE.Mesh(new THREE.PlaneGeometry(5.5, 1.85), new THREE.MeshBasicMaterial({
      map: this.glow, color: '#2f67b6', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    this.arcPrelude.position.set(0, 0.02, -0.24);
    this.arcPrelude.renderOrder = -2;
    this.arcRoot.add(this.arcPrelude);
    for (let i = 0; i < 11; i++) {
      const y = -0.56 + i * 0.112;
      const fieldLine = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(-ARC_SPAN / 2, y, -0.16),
          new THREE.Vector3(ARC_SPAN / 2, y, -0.16),
        ]),
        new THREE.LineDashedMaterial({
          color: '#5f91c7', transparent: true, opacity: 0.13, dashSize: 0.045, gapSize: 0.055,
        }),
      );
      fieldLine.computeLineDistances();
      this.arcField.add(fieldLine);
    }

    const chargePositions: number[] = [];
    const chargeSeeds: number[] = [];
    const chargeSigns: number[] = [];
    for (let row = 0; row < 7; row++) {
      for (let column = 0; column < 17; column++) {
        const x = lerp(-2.38, 2.38, column / 16);
        const y = lerp(-0.54, 0.54, row / 6);
        chargePositions.push(x, y, 0.12);
        chargeSeeds.push(x, y, row * 1.71 + column * 0.37);
        chargeSigns.push((row + column) % 2);
      }
    }
    const chargeGeometry = new THREE.BufferGeometry();
    chargeGeometry.setAttribute('position', new THREE.Float32BufferAttribute(chargePositions, 3));
    chargeGeometry.setAttribute('aSeed', new THREE.Float32BufferAttribute(chargeSeeds, 3));
    chargeGeometry.setAttribute('aSign', new THREE.Float32BufferAttribute(chargeSigns, 1));
    this.arcCharges = new THREE.Points(chargeGeometry, new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 }, uReveal: { value: 0 }, uField: { value: 0 },
        uMotion: { value: 1 }, uPixelRatio: { value: this.ctx.pixelRatio },
      },
      vertexShader: `
        attribute vec3 aSeed;attribute float aSign;
        uniform float uTime,uReveal,uField,uMotion,uPixelRatio;
        varying float vAlpha;varying vec3 vColor;
        void main(){
          float front=mix(-2.62,2.62,fract(uTime*.82));
          float wave=exp(-pow((aSeed.x-front)/.22,2.))*uReveal*uMotion;
          float polarization=aSign*(.012+.032*uField);
          vec3 p=position;
          p.x+=polarization+sin(uTime*5.+aSeed.z)*.007*uMotion*(1.-uReveal);
          p.y+=cos(uTime*4.1+aSeed.z)*.0035*uMotion;
          p.z+=wave*.035;
          gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);
          gl_PointSize=(4.2+4.5*wave)*uPixelRatio;
          vAlpha=(.12+.76*wave)*(.3+.7*uField);
          vColor=mix(vec3(.28,.68,1.),vec3(1.,.72,.2),aSign);
        }`,
      fragmentShader: `
        varying float vAlpha;varying vec3 vColor;
        void main(){
          vec2 p=gl_PointCoord-.5;
          float capsule=1.-smoothstep(.12,.25,length(vec2(p.x*.72,p.y*2.3)));
          float core=1.-smoothstep(0.,.12,length(p));
          gl_FragColor=vec4(mix(vColor,vec3(1.),core*.7),capsule*vAlpha);
        }`,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    }));
    this.arcCharges.frustumCulled = false;
    this.arcRoot.add(this.arcCharges);

    const railGeometry = new THREE.BufferGeometry();
    const left = -ARC_SPAN / 2;
    const right = ARC_SPAN / 2;
    railGeometry.setAttribute('position', new THREE.Float32BufferAttribute([
      left, -0.69, 0.03, right, -0.69, 0.03,
      left, -0.64, 0.03, left, -0.74, 0.03,
      right, -0.64, 0.03, right, -0.74, 0.03,
    ], 3));
    this.gapRail = new THREE.LineSegments(railGeometry, new THREE.LineBasicMaterial({
      color: '#e8b930', transparent: true, opacity: 0.7,
    }));
    this.arcRoot.add(this.gapRail);
    this.arcFlash = new THREE.PointLight('#9edaff', 0, 8, 2);
    this.arcFlash.position.set(0, 0, 0.7);
    this.arcRoot.add(this.arcFlash);

    this.stageEquation(stage, 'E=\\dfrac{V}{\\varepsilon}\\quad(\\varepsilon\\to0^{+})', 0.05, 0.165, true);
    this.stageLabel(stage, 'L17 / SWITCH MY CURRENT', 0.05, 0.285, 'left', 's04-small s04-cold');
    this.stageLabel(stage, 'DIELECTRIC BREAKDOWN MODEL · η = 1', 0.05, 0.77, 'left', 's04-small');
    this.stageLabel(stage, 'SEED 0x17ACDC / 63 × 31 LATTICE', 0.05, 0.815, 'left', 's04-small');
    this.stageLabel(stage, '− CHARGE  /  POLARIZATION  /  + CHARGE', 0.05, 0.845, 'left', 's04-small s04-cold');
    this.arcReadout = this.place(stage, this.label('', 0.79, 0.28, 's04-readout'), 0.79, 0.28, 'right');
    this.arcReadout.style.color = '#bfe7ff';
  }

  private updateArc(time: number): void {
    const cue = this.timing.lines[0];
    const progress = clamp((time - cue.start) / Math.max(0.001, cue.end - cue.start));
    // The opening phase is a charged-plate prelude: field lines and polarized
    // charge curtains carry the image before the streamer arrives.
    const prelude = 1 - smooth(progress / 0.45);
    const reveal = smooth(progress / 0.65);
    const gap = 1 - smooth(progress / 0.96);
    const span = ARC_SPAN * (1 - 0.16 * gap);
    this.arcRoot.scale.x = span / ARC_SPAN;
    const depthDrift = this.ctx.reducedMotion ? 0 : Math.sin(time * 0.22) * 0.025;
    this.arcRoot.rotation.set(-0.055 + depthDrift * 0.35, 0.07 + depthDrift, 0);
    this.electrodes[0].position.x = -ARC_SPAN / 2;
    this.electrodes[1].position.x = ARC_SPAN / 2;
    this.arcTree.geometry.setDrawRange(0, Math.floor(reveal * (this.arcCount - 1)) * 2);
    this.arcPoints.geometry.setDrawRange(0, Math.floor(reveal * this.arcCount));
    this.arcCore.geometry.setDrawRange(0, Math.floor(reveal * this.coreSegments) * 30);
    this.arcCharges.material.uniforms.uTime.value = time;
    this.arcCharges.material.uniforms.uReveal.value = reveal;
    this.arcCharges.material.uniforms.uField.value = Math.max(1 - gap, prelude * 0.92);
    this.arcCharges.material.uniforms.uMotion.value = this.ctx.reducedMotion ? 0 : 1;
    const displayTime = hudTime(time);
    const displayEpsilon = (1 - smooth((displayTime - cue.start) / (Math.max(0.001, cue.end - cue.start) * 0.96))) * 0.72;
    const displayField = displayEpsilon > 1e-5 ? 24 / displayEpsilon : Infinity;
    const mode = progress < 0.52 ? 'POLARIZING' : progress < 0.9 ? 'STREAMER FRONT' : 'CHANNEL LIVE';
    writeText(this.arcReadout, displayEpsilon > 1e-5
      ? `V  24.000 kV\nε  ${displayEpsilon.toFixed(3)} m\nE  ${displayField.toFixed(1)} kV/m\nη  1.000\nMODE  ${mode}`
      : 'V  24.000 kV\nε  → 0⁺ m\nE  → ∞\nBREAKDOWN\nMODE  CHANNEL LIVE');
    const beat = beatPulse(time, this.ctx.cues.beats);
    const contact = Math.exp(-Math.pow((progress - 0.9) / 0.055, 2));
    this.arcCore.material.opacity = 0.82 + 0.08 * beat + 0.2 * contact;
    this.arcPoints.material.opacity = 0.62 + 0.08 * beat + 0.16 * contact;
    this.arcPrelude.material.opacity = (0.16 * prelude + 0.018) * (0.86 + 0.1 * beat);
    this.arcPrelude.scale.set(0.9 + 0.1 * prelude, 0.94 + 0.06 * prelude, 1);
    this.arcPlateMaterial.emissiveIntensity = 0.08 + 0.5 * prelude + 0.12 * (1 - gap);
    this.arcElectrodeGlows.forEach((glow, i) => {
      glow.material.opacity = prelude * (0.24 + 0.08 * beat) + contact * 0.12 * (i ? 0.8 : 1);
      glow.scale.setScalar(0.9 + 0.12 * Math.sin(time * 5 + i * 2.1) * (this.ctx.reducedMotion ? 0 : 1));
    });
    this.arcFilaments.forEach((filament, i) => {
      filament.mesh.geometry.setDrawRange(0, Math.floor(reveal * filament.segments) * 30);
      filament.mesh.material.opacity = reveal * (0.1 + 0.025 * beat + 0.12 * contact) * (1 - i * 0.07)
        * (this.ctx.reducedMotion ? 0.55 : 1);
      filament.mesh.position.z = this.ctx.reducedMotion ? 0 : Math.sin(time * 0.7 + filament.phase) * 0.012 * contact;
    });
    this.arcField.children.forEach(child => {
      ((child as THREE.Line).material as THREE.LineDashedMaterial).opacity =
        0.06 + 0.46 * prelude + 0.32 * (1 - gap) + 0.04 * beat;
    });
    this.arcFlash.intensity = 2 + 18 * contact + 2.5 * beat;
    this.arcEchoes.forEach((echo, i) => {
      const afterimage = this.ctx.reducedMotion ? reveal : smooth((progress - 0.014 * (i + 1)) / 0.84);
      const flicker = 0.5 + 0.5 * Math.sin(time * (29 + i * 11) + i * 2.1);
      echo.material.opacity = afterimage * (this.ctx.reducedMotion
        ? 0.04
        : 0.025 + (0.11 * flicker + 0.045 * contact) * (1 - i * 0.16));
      echo.position.x = this.ctx.reducedMotion ? 0 : Math.sin(time * 37 + i * 1.9) * 0.006 * (1 - gap);
      echo.position.y = this.ctx.reducedMotion ? 0 : Math.cos(time * 43 + i * 2.7) * 0.004 * (1 - gap);
      const spread = this.ctx.reducedMotion ? 1 : 1 + flicker * 0.0015 * (i + 1);
      echo.scale.set(spread, 2 - spread, 1);
    });
  }

  private makeTrace(stage: Stage, color: THREE.ColorRepresentation, minX: number, maxX: number, baseY: number, scaleY: number, count = 240): Trace {
    const values = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      values[i * 3] = lerp(minX, maxX, i / (count - 1));
      values[i * 3 + 1] = baseY;
      values[i * 3 + 2] = 0.02;
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(values, 3).setUsage(THREE.DynamicDrawUsage));
    const object = new THREE.Line(geometry, new THREE.LineBasicMaterial({
      color, transparent: true, opacity: 0.96, blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    const echoes = [-0.045, -0.09].map((z, layer) => {
      const echo = new THREE.Line(geometry, new THREE.LineBasicMaterial({
        color, transparent: true, opacity: 0.13 / (layer + 1),
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      echo.position.z = z;
      stage.root.add(echo);
      return echo;
    });
    stage.root.add(object);
    return { object, echoes, values, minX, maxX, baseY, scaleY, count };
  }

  private buildRectifier(): void {
    const stage = this.newStage('rectifier');
    this.rectifierStage = stage.root;
    const cy = -0.28;
    const boardShape = new THREE.Shape();
    boardShape.moveTo(-2.72, cy - 0.43);
    boardShape.lineTo(2.72, cy - 0.43);
    boardShape.quadraticCurveTo(2.86, cy - 0.43, 2.86, cy - 0.29);
    boardShape.lineTo(2.86, cy + 0.29);
    boardShape.quadraticCurveTo(2.86, cy + 0.43, 2.72, cy + 0.43);
    boardShape.lineTo(-2.72, cy + 0.43);
    boardShape.quadraticCurveTo(-2.86, cy + 0.43, -2.86, cy + 0.29);
    boardShape.lineTo(-2.86, cy - 0.29);
    boardShape.quadraticCurveTo(-2.86, cy - 0.43, -2.72, cy - 0.43);
    for (const x of [-2.68, 2.68]) {
      for (const y of [cy - 0.29, cy + 0.29]) {
        const hole = new THREE.Path();
        hole.absarc(x, y, 0.042, 0, TAU, true);
        boardShape.holes.push(hole);
      }
    }
    const board = new THREE.Mesh(
      new THREE.ExtrudeGeometry(boardShape, {
        depth: 0.07, steps: 1, bevelEnabled: true, bevelThickness: 0.012, bevelSize: 0.014, bevelSegments: 2,
      }),
      new THREE.MeshStandardMaterial({ color: '#102b32', metalness: 0.38, roughness: 0.54 }),
    );
    board.position.z = -0.18;
    stage.root.add(board);
    const viaGeometry = new THREE.CylinderGeometry(0.025, 0.025, 0.09, 16);
    const viaMaterial = new THREE.MeshStandardMaterial({ color: '#b88b45', metalness: 0.86, roughness: 0.28 });
    for (const x of [-2.42, -1.36, 0.82, 2.5]) {
      for (const y of [cy - 0.32, cy + 0.32]) {
        const via = new THREE.Mesh(viaGeometry, viaMaterial);
        via.rotation.x = Math.PI / 2;
        via.position.set(x, y, -0.125);
        stage.root.add(via);
      }
    }
    const centers = [-2.48, 0, 2.48];
    const colors = [RED, CYAN, YELLOW];
    centers.forEach((x, i) => {
      const left = x - 0.82;
      const right = x + 0.82;
      const bottom = 0.02;
      const top = 0.53;
      const baseY = 0.275;
      const scopeBed = new THREE.Mesh(
        new THREE.BoxGeometry(1.64, 0.53, 0.075),
        new THREE.MeshStandardMaterial({ color: '#101d2a', metalness: 0.62, roughness: 0.36 }),
      );
      scopeBed.position.set(x, baseY, -0.105);
      const scopeGlass = new THREE.Mesh(
        new THREE.PlaneGeometry(1.53, 0.47),
        new THREE.MeshBasicMaterial({ color: '#07131f', transparent: true, opacity: 0.72, depthWrite: false }),
      );
      scopeGlass.position.set(x, baseY, -0.064);
      stage.root.add(scopeBed, scopeGlass);
      stage.root.add(line([
        new THREE.Vector3(left, bottom, -0.03), new THREE.Vector3(left, top, -0.03),
        new THREE.Vector3(right, top, -0.03), new THREE.Vector3(right, bottom, -0.03),
        new THREE.Vector3(left, bottom, -0.03),
      ], '#6c8092', 0.28));
      stage.root.add(line([new THREE.Vector3(left + 0.08, baseY, -0.02), new THREE.Vector3(right - 0.08, baseY, -0.02)], '#8b9aa7', 0.16));
      for (let tick = 1; tick < 6; tick++) {
        const tx = lerp(left, right, tick / 6);
        stage.root.add(line([new THREE.Vector3(tx, bottom, -0.03), new THREE.Vector3(tx, top, -0.03)], '#6c8092', 0.07));
      }
      const trace = this.makeTrace(stage, colors[i], left + 0.08, right - 0.08, baseY, 0.21);
      this.traces.push(trace);
      const head = new THREE.Mesh(new THREE.PlaneGeometry(0.13, 0.13), new THREE.MeshBasicMaterial({
        map: this.glow, color: colors[i], transparent: true, opacity: 0.9,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      head.position.set(trace.maxX, trace.baseY, 0.04);
      stage.root.add(head);
      this.traceHeads.push(head);

      const beam = line([
        new THREE.Vector3(0, -0.16, 0.055), new THREE.Vector3(0, 0.16, 0.055),
      ], colors[i], 0);
      beam.material.blending = THREE.AdditiveBlending;
      beam.material.depthWrite = false;
      beam.position.set(left, baseY, 0);
      const echoes = [0, 1].map(() => {
        const echo = line([
          new THREE.Vector3(0, -0.16, 0.052), new THREE.Vector3(0, 0.16, 0.052),
        ], colors[i], 0);
        echo.material.blending = THREE.AdditiveBlending;
        echo.material.depthWrite = false;
        echo.position.set(left, baseY, 0);
        stage.root.add(echo);
        return echo;
      });
      const sweepHead = new THREE.Mesh(new THREE.PlaneGeometry(0.11, 0.11), new THREE.MeshBasicMaterial({
        map: this.glow, color: colors[i], transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      stage.root.add(beam, sweepHead);
      this.scopeSweeps.push({ beam, echoes, head: sweepHead });
    });

    stage.root.add(this.rectifierSource, this.rectifierBridge, this.rectifierRC);
    const sourceX = -2.48;
    const radius = 0.22;
    this.rectifierSource.add(line(circlePoints(radius, 96, 0), PAPER, 0.82).translateX(sourceX).translateY(cy));
    const sourceWave: THREE.Vector3[] = [];
    for (let i = 0; i <= 32; i++) {
      const u = i / 32;
      sourceWave.push(new THREE.Vector3(sourceX + lerp(-0.14, 0.14, u), cy + Math.sin(u * TAU) * 0.065, 0.025));
    }
    this.rectifierSource.add(line(sourceWave, RED, 0.95));

    const inputLeft = new THREE.Vector3(-radius, cy, 0.03);
    const positive = new THREE.Vector3(0, cy + radius, 0.03);
    const inputRight = new THREE.Vector3(radius, cy, 0.03);
    const negative = new THREE.Vector3(0, cy - radius, 0.03);
    const addDiode = (a: THREE.Vector3, b: THREE.Vector3, conductsPositive: boolean) => {
      const direction = b.clone().sub(a).normalize();
      const midpoint = a.clone().add(b).multiplyScalar(0.5);
      const root = new THREE.Group();
      root.position.copy(midpoint);
      root.rotation.z = Math.atan2(direction.y, direction.x);
      const shape = new THREE.Shape();
      shape.moveTo(-0.052, -0.043);
      shape.lineTo(0.043, 0);
      shape.lineTo(-0.052, 0.043);
      shape.closePath();
      const tint = conductsPositive ? CYAN : YELLOW;
      const triangle = new THREE.Mesh(new THREE.ExtrudeGeometry(shape, {
        depth: 0.04, steps: 1, bevelEnabled: true, bevelThickness: 0.005, bevelSize: 0.004, bevelSegments: 1,
      }), new THREE.MeshStandardMaterial({
        color: tint, emissive: tint, emissiveIntensity: 0.22, metalness: 0.32, roughness: 0.3,
        transparent: true, opacity: 0.9, side: THREE.DoubleSide,
      }));
      triangle.position.z = 0.005;
      const bar = new THREE.Mesh(new THREE.BoxGeometry(0.014, 0.105, 0.05), new THREE.MeshStandardMaterial({
        color: tint, emissive: tint, emissiveIntensity: 0.22, metalness: 0.48, roughness: 0.28,
        transparent: true, opacity: 0.9,
      }));
      bar.position.set(0.058, 0, 0.026);
      const glow = new THREE.Mesh(new THREE.PlaneGeometry(0.22, 0.22), new THREE.MeshBasicMaterial({
        map: this.glow, color: tint, transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      glow.position.z = -0.01;
      root.add(glow, triangle, bar);
      this.rectifierBridge.add(root);
      this.rectifierBridge.add(line([a, midpoint.clone().addScaledVector(direction, -0.075)], PAPER, 0.72));
      this.rectifierBridge.add(line([midpoint.clone().addScaledVector(direction, 0.078), b], PAPER, 0.72));
      this.rectifierDiodes.push({ root, triangle, bar, glow, positive: conductsPositive });
    };
    addDiode(inputLeft, positive, true);
    addDiode(positive, inputRight, false);
    addDiode(inputRight, negative, false);
    addDiode(negative, inputLeft, true);
    [inputLeft, positive, inputRight, negative].forEach(node => {
      const junction = new THREE.Mesh(new THREE.CircleGeometry(0.022, 20), new THREE.MeshBasicMaterial({ color: PAPER }));
      junction.position.copy(node);
      junction.position.z = 0.02;
      this.rectifierBridge.add(junction);
    });
    this.rectifierBridge.add(line([
      new THREE.Vector3(-0.035, cy + radius + 0.075, 0.02), new THREE.Vector3(0.035, cy + radius + 0.075, 0.02),
      new THREE.Vector3(0, cy + radius + 0.04, 0.02), new THREE.Vector3(0, cy + radius + 0.11, 0.02),
    ], YELLOW, 0.9));
    this.rectifierBridge.add(line([
      new THREE.Vector3(-0.035, cy - radius - 0.075, 0.02), new THREE.Vector3(0.035, cy - radius - 0.075, 0.02),
    ], CYAN, 0.9));

    const resistor: THREE.Vector3[] = [new THREE.Vector3(1.12, cy + radius, 0.03)];
    for (let i = 0; i < 8; i++) resistor.push(new THREE.Vector3(1.18 + i * 0.052, cy + radius + (i % 2 ? 0.042 : -0.042), 0.03));
    resistor.push(new THREE.Vector3(1.61, cy + radius, 0.03));
    const capacitorX = 2.14;
    const capacitorReturnX = 2.26;
    this.rectifierRC.add(line(resistor, PAPER, 0.86));
    const plateMaterial = new THREE.MeshStandardMaterial({
      color: '#e0b64f', emissive: YELLOW, emissiveIntensity: 0.12, metalness: 0.82, roughness: 0.24,
    });
    for (const x of [capacitorX, capacitorReturnX]) {
      const plate = new THREE.Mesh(new THREE.BoxGeometry(0.035, 0.21, 0.11), plateMaterial);
      plate.position.set(x, cy + radius, 0.045);
      this.rectifierRC.add(plate);
      this.capacitorPlates.push(plate);
    }
    this.capacitorDielectric = new THREE.Mesh(
      new THREE.BoxGeometry(capacitorReturnX - capacitorX, 0.175, 0.075),
      new THREE.MeshPhysicalMaterial({
        color: CYAN, emissive: '#17384b', emissiveIntensity: 0.2, metalness: 0.08, roughness: 0.2,
        transparent: true, opacity: 0.18, depthWrite: false,
      }),
    );
    this.capacitorDielectric.position.set((capacitorX + capacitorReturnX) / 2, cy + radius, 0.045);
    this.rectifierRC.add(this.capacitorDielectric);
    this.rectifierRC.add(line([
      new THREE.Vector3(capacitorX - 0.075, cy + radius + 0.045, 0.03),
      new THREE.Vector3(capacitorX - 0.025, cy + radius + 0.045, 0.03),
      new THREE.Vector3(capacitorX - 0.05, cy + radius + 0.02, 0.03),
      new THREE.Vector3(capacitorX - 0.05, cy + radius + 0.07, 0.03),
    ], YELLOW, 0.85));
    this.rectifierRC.add(line([
      new THREE.Vector3(capacitorReturnX + 0.025, cy + radius + 0.045, 0.03),
      new THREE.Vector3(capacitorReturnX + 0.075, cy + radius + 0.045, 0.03),
    ], CYAN, 0.85));
    this.capacitorGlow = new THREE.Mesh(new THREE.PlaneGeometry(0.09, 0.22), new THREE.MeshBasicMaterial({
      map: this.glow, color: YELLOW, transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    this.capacitorGlow.position.set((capacitorX + capacitorReturnX) / 2, cy + radius, 0.055);
    this.rectifierRC.add(this.capacitorGlow);

    const makeChargeMarks = (x: number, positive: boolean) => {
      const values = new Float32Array(7 * (positive ? 12 : 6));
      for (let row = 0; row < 7; row++) {
        const y = cy + radius - 0.072 + row * 0.024;
        const offset = row * (positive ? 12 : 6);
        values.set([x - 0.014, y, 0.105, x + 0.014, y, 0.105], offset);
        if (positive) values.set([x, y - 0.014, 0.105, x, y + 0.014, 0.105], offset + 6);
      }
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(values, 3));
      const marks = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({
        color: positive ? YELLOW : CYAN, transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      marks.frustumCulled = false;
      this.rectifierRC.add(marks);
      this.capacitorChargeMarks.push(marks);
    };
    makeChargeMarks(capacitorX - 0.045, true);
    makeChargeMarks(capacitorReturnX + 0.045, false);
    const dipoleColors = new Float32Array(7 * 6);
    for (let row = 0; row < 7; row++) {
      dipoleColors.set([0.91, 0.73, 0.19, 0.47, 0.85, 0.91], row * 6);
    }
    const dipoleGeometry = new THREE.BufferGeometry();
    dipoleGeometry.setAttribute('position', new THREE.BufferAttribute(this.dielectricPositions, 3).setUsage(THREE.DynamicDrawUsage));
    dipoleGeometry.setAttribute('color', new THREE.BufferAttribute(dipoleColors, 3));
    this.dielectricDipoles = new THREE.LineSegments(dipoleGeometry, new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    this.dielectricDipoles.frustumCulled = false;
    this.rectifierRC.add(this.dielectricDipoles);

    const sourceTop = new THREE.Vector3(sourceX, cy + radius, 0.03);
    const sourceBottom = new THREE.Vector3(sourceX, cy - radius, 0.03);
    const inputPath = [
      sourceTop, new THREE.Vector3(-1.55, cy + radius, 0.03), new THREE.Vector3(-0.58, cy + radius, 0.03), inputLeft,
    ];
    const returnPath = [
      sourceBottom, new THREE.Vector3(-1.55, cy - radius, 0.03), new THREE.Vector3(0.58, cy - radius, 0.03), inputRight,
    ];
    const outputPath = [positive, ...resistor, new THREE.Vector3(capacitorX, cy + radius, 0.03)];
    const groundY = cy - radius;
    const dcReturnPath = [
      new THREE.Vector3(capacitorReturnX, cy + radius, 0.03),
      new THREE.Vector3(capacitorReturnX, groundY, 0.03),
      new THREE.Vector3(0, groundY, 0.03),
      negative,
    ];
    stage.root.add(line(inputPath, CYAN, 0.62), line(returnPath, YELLOW, 0.62));
    stage.root.add(line(outputPath, YELLOW, 0.7), line(dcReturnPath, '#8293a2', 0.6));
    stage.root.add(line([
      new THREE.Vector3(capacitorReturnX - 0.09, groundY, 0.03),
      new THREE.Vector3(capacitorReturnX + 0.09, groundY, 0.03),
      new THREE.Vector3(capacitorReturnX - 0.055, groundY - 0.05, 0.03),
      new THREE.Vector3(capacitorReturnX + 0.055, groundY - 0.05, 0.03),
      new THREE.Vector3(capacitorReturnX - 0.025, groundY - 0.09, 0.03),
      new THREE.Vector3(capacitorReturnX + 0.025, groundY - 0.09, 0.03),
    ], '#8293a2', 0.65));

    const currentGeometry = new THREE.PlaneGeometry(0.075, 0.075);
    [inputPath, returnPath, outputPath, dcReturnPath].forEach((path, lane) => {
      const metrics = polylineMetrics(path);
      for (let i = 0; i < 5; i++) {
        const mesh = new THREE.Mesh(currentGeometry, new THREE.MeshBasicMaterial({
          map: this.glow, color: lane < 2 ? CYAN : YELLOW, transparent: true, opacity: 0,
          blending: THREE.AdditiveBlending, depthWrite: false,
        }));
        mesh.position.z = 0.085;
        stage.root.add(mesh);
        this.currentDots.push({ mesh, path, ...metrics, offset: i / 5, rate: 0.23 + lane * 0.035, lane });
      }
    });

    const busY = -0.72;
    stage.root.add(line([new THREE.Vector3(-2.68, busY, 0.015), new THREE.Vector3(2.68, busY, 0.015)], '#526b80', 0.28));
    [-2.48, 0, capacitorReturnX].forEach(x => {
      stage.root.add(line([new THREE.Vector3(x, groundY - 0.08, 0), new THREE.Vector3(x, busY + 0.06, 0)], '#526b80', 0.16));
    });
    [-1.28, 0, 1.28].forEach((x, i) => {
      const arrow = new THREE.Mesh(new THREE.ConeGeometry(0.035, 0.1, 3), new THREE.MeshBasicMaterial({
        color: colors[i], transparent: true, opacity: 0.6,
      }));
      arrow.rotation.z = -Math.PI / 2;
      arrow.position.set(x, busY, 0.03);
      stage.root.add(arrow);
    });
    const signalGeometry = new THREE.PlaneGeometry(0.065, 0.065);
    for (let i = 0; i < 28; i++) {
      const mesh = new THREE.Mesh(signalGeometry, new THREE.MeshBasicMaterial({
        map: this.glow, color: RED, transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      mesh.position.z = 0.07;
      stage.root.add(mesh);
      this.signalPackets.push({ mesh, offset: i / 28 });
    }
    this.buildPhasor(stage);

    let minimum = Infinity;
    let maximum = -Infinity;
    let mean = 0;
    const samples = 8192;
    for (let i = 0; i < samples; i++) {
      const value = rcHalfWave(i / samples * Math.PI, RECT_HZ, RC_TAU);
      minimum = Math.min(minimum, value);
      maximum = Math.max(maximum, value);
      mean += value / samples;
    }
    const output = this.traces[2];
    this.rcMean = mean;
    this.rcRipple = maximum - minimum;
    const meanY = output.baseY + mean * output.scaleY;
    const meanLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(output.minX, meanY, 0),
        new THREE.Vector3(output.maxX, meanY, 0),
      ]),
      new THREE.LineDashedMaterial({ color: PAPER, transparent: true, opacity: 0.28, dashSize: 0.04, gapSize: 0.04 }),
    );
    meanLine.computeLineDistances();
    stage.root.add(meanLine);
    stage.root.add(line([
      new THREE.Vector3(output.maxX + 0.035, output.baseY + minimum * output.scaleY, 0),
      new THREE.Vector3(output.maxX + 0.035, output.baseY + maximum * output.scaleY, 0),
    ], YELLOW, 0.75));

    this.stageEquation(stage, 'v_{\\mathrm{in}}(t)=\\sin(\\omega t)', 0.09, 0.165, false, 'center');
    this.stageEquation(stage, 'v_{\\mathrm{r}}(t)=|v_{\\mathrm{in}}(t)|', 0.5, 0.165, false, 'center');
    this.stageEquation(stage, '\\tau\\dot v+v=v_{\\mathrm{r}}', 0.91, 0.165, false, 'center');
    this.stageLabel(stage, '01 / AC INPUT', 0.09, 0.215, 'center', 's04-panel s04-red');
    this.stageLabel(stage, '02 / FULL-WAVE BRIDGE', 0.5, 0.215, 'center', 's04-panel s04-cold');
    this.stageLabel(stage, '03 / RC LOW-PASS', 0.91, 0.215, 'center', 's04-panel s04-warm');
    this.stageLabel(stage, '~ AC SOURCE', 0.085, 0.49, 'center', 's04-flow s04-red');
    this.stageLabel(stage, 'D1–D4 / DIODE BRIDGE', 0.5, 0.49, 'center', 's04-flow s04-cold');
    this.stageLabel(stage, 'R → C / LOW-PASS', 0.915, 0.49, 'center', 's04-flow s04-warm');
    this.stageLabel(stage, 'sin ωt', 0.09, 0.815, 'center', 's04-small s04-red');
    this.stageLabel(stage, '|sin ωt|', 0.5, 0.815, 'center', 's04-small s04-cold');
    this.stageLabel(stage, 'RC / DC', 0.91, 0.815, 'center', 's04-small s04-warm');
    this.stageLabel(stage, 'f = 0.900 Hz', 0.09, 0.85, 'center', 's04-small');
    this.stageLabel(stage, 'BOTH HALF-CYCLES RETAINED', 0.5, 0.785, 'center', 's04-small');
    this.stageLabel(stage, 'τ = 105 ms', 0.91, 0.85, 'center', 's04-small');
    this.rectifierStatus = this.place(stage, this.label('', 0.03, 0.72, 's04-flow'), 0.03, 0.72, 'left');
    this.rippleReadout = this.place(stage, this.label('', 0.97, 0.715, 's04-readout s04-warm'), 0.97, 0.715, 'right');
    writeText(this.rippleReadout, `DC ${this.rcMean.toFixed(3)} V  ·  RIPPLE ${this.rcRipple.toFixed(3)} Vpp`);
  }

  private buildPhasor(stage: Stage): void {
    const radius = 0.16;
    // Live AC diagnostic: the rotating phasor is v_in and the vertical yellow
    // vector is its folded magnitude |v_in|, matching the bridge/RC readouts.
    this.rectifierPhasor.position.set(1.4, 0.45, 0.16);
    this.rectifierPhasor.add(line(circlePoints(radius, 64, 0), '#6c8092', 0.34));
    this.rectifierPhasor.add(line([
      new THREE.Vector3(-radius - 0.022, 0, 0), new THREE.Vector3(radius + 0.022, 0, 0),
    ], '#6c8092', 0.24));
    this.rectifierPhasor.add(line([
      new THREE.Vector3(0, -radius - 0.022, 0), new THREE.Vector3(0, radius + 0.022, 0),
    ], '#6c8092', 0.24));
    this.rectifierPhasor.add(line([
      new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, radius + 0.018, 0),
    ], YELLOW, 0.3));
    this.phasorVector = line([new THREE.Vector3(0, 0, 0), new THREE.Vector3(radius, 0, 0)], CYAN, 0.95);
    this.phasorFold = line([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, radius, 0)], YELLOW, 0.95);
    this.phasorArc = line(Array.from({ length: 25 }, () => new THREE.Vector3()), PAPER, 0.55);
    [this.phasorVector, this.phasorFold, this.phasorArc].forEach(object => { object.frustumCulled = false; });
    this.phasorTip = new THREE.Mesh(new THREE.PlaneGeometry(0.085, 0.085), new THREE.MeshBasicMaterial({
      map: this.glow, color: CYAN, transparent: true, opacity: 0.9,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    this.phasorFoldTip = new THREE.Mesh(new THREE.PlaneGeometry(0.07, 0.07), new THREE.MeshBasicMaterial({
      map: this.glow, color: YELLOW, transparent: true, opacity: 0.9,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    this.phasorTip.position.z = 0.02;
    this.phasorFoldTip.position.z = 0.02;
    this.rectifierPhasor.add(this.phasorVector, this.phasorFold, this.phasorArc, this.phasorTip, this.phasorFoldTip);
    stage.root.add(this.rectifierPhasor);
    this.phasorReadout = this.place(stage, this.label('', 0.95, 0.36, 's04-readout'), 0.95, 0.36, 'right');
    this.phasorReadout.style.whiteSpace = 'pre';
    this.phasorReadout.style.width = 'max-content';
    this.phasorReadout.style.color = '#bfe7ff';
    writeText(this.phasorReadout, 'PHASOR / AC DIAGNOSTIC\nωt   0.000 rad\nv_in +0.000 · v_r 0.000\nPAIR D1 + D3');
  }

  private updateRectifier(time: number): void {
    const window = 2.1;
    const travelTime = Math.max(0, time - this.timing.lines[1].start);
    const sourceReveal = smooth(travelTime / 0.16);
    const bridgeStart = this.timing.lines[1].start + 0.22;
    const rcStart = this.timing.dc.start - 0.64;
    const fold = smooth((time - bridgeStart) / 0.72);
    const smoothing = smooth((time - rcStart) / 0.64);
    const beat = beatPulse(time, this.ctx.cues.beats);
    const depthYaw = this.ctx.reducedMotion ? 0 : Math.sin(time * 0.19) * 0.018;
    this.rectifierStage.rotation.set(-0.02, 0.27 + depthYaw * 0.45, 0);
    this.traces.forEach((trace, index) => {
      const reveal = index === 0 ? sourceReveal : index === 1 ? fold : smoothing;
      for (let i = 0; i < trace.count; i++) {
        const u = i / (trace.count - 1);
        const sampleTime = time - (1 - u) * window;
        const sine = Math.sin(sampleTime * TAU * RECT_HZ);
        const rectified = Math.abs(sine);
        const value = index === 0 ? sine
          : index === 1 ? lerp(sine, rectified, fold)
            : lerp(rectified, rcValue(sampleTime), smoothing);
        trace.values[i * 3 + 1] = trace.baseY + value * trace.scaleY;
        trace.values[i * 3 + 2] = 0.035 + value * 0.085 + Math.sin(u * TAU * 2 + index * 0.8) * 0.012;
      }
      (trace.object.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
      this.traceHeads[index].position.y = trace.values[(trace.count - 1) * 3 + 1];
      this.traceHeads[index].position.z = trace.values[(trace.count - 1) * 3 + 2] + 0.018;
      trace.object.visible = reveal > 0.001;
      this.traceHeads[index].visible = trace.object.visible;
      trace.object.material.opacity = (0.9 + 0.05 * beat) * reveal;
      trace.echoes.forEach((echo, layer) => {
        echo.visible = trace.object.visible;
        echo.material.opacity = (0.13 / (layer + 1)) * reveal;
      });
      const sweep = this.scopeSweeps[index];
      const u = this.ctx.reducedMotion ? 1 : fract(travelTime * 0.82 + index * 0.17);
      const sweepFade = this.ctx.reducedMotion ? 1 : flowEnvelope(u, 0.035);
      const sweepX = lerp(trace.minX, trace.maxX, u);
      const sample = Math.round(u * (trace.count - 1));
      const sampleZ = trace.values[sample * 3 + 2];
      sweep.beam.position.set(sweepX, trace.baseY, sampleZ - 0.055);
      sweep.beam.material.opacity = 0.22 * reveal * sweepFade;
      sweep.echoes.forEach((echo, lag) => {
        echo.visible = !this.ctx.reducedMotion && trace.object.visible && sweepFade > 0.001;
        echo.position.x = sweepX - (lag + 1) * 0.045;
        echo.position.z = sampleZ - 0.052 - lag * 0.018;
        echo.material.opacity = 0.07 * (1 - lag * 0.25) * reveal * sweepFade;
      });
      sweep.head.position.set(sweepX, trace.values[sample * 3 + 1], sampleZ + 0.02);
      sweep.head.material.opacity = 0.86 * reveal * sweepFade;
      sweep.head.visible = trace.object.visible && sweepFade > 0.001;
    });

    const sourceScale = 0.88 + 0.12 * sourceReveal;
    this.rectifierSource.visible = sourceReveal > 0.001;
    this.rectifierSource.scale.setScalar(sourceScale);
    this.rectifierSource.position.set(-2.48 * (1 - sourceScale), -0.28 * (1 - sourceScale), 0);
    const bridgeScale = 0.82 + 0.18 * fold;
    this.rectifierBridge.visible = fold > 0.001;
    this.rectifierBridge.scale.setScalar(bridgeScale);
    this.rectifierBridge.position.set(0, -0.28 * (1 - bridgeScale), 0);
    this.rectifierBridge.rotation.z = this.ctx.reducedMotion ? 0 : (1 - fold) * -0.12;
    const rcScale = 0.86 + 0.14 * smoothing;
    this.rectifierRC.visible = smoothing > 0.001;
    this.rectifierRC.scale.setScalar(rcScale);
    this.rectifierRC.position.set(1.69 * (1 - rcScale), -0.06 * (1 - rcScale), 0);

    const sine = Math.sin(time * TAU * RECT_HZ);
    const magnitude = Math.abs(sine);
    const halfCycles = time * RECT_HZ * 2;
    const roundTrip = Math.floor(halfCycles / 2);
    const leg = fract(halfCycles / 2);
    const acTravel = roundTrip + (leg < 0.5 ? leg * 2 : (1 - leg) * 2);
    const rcTravel = rcFlowPhase(time) * 1.8;
    const slope = rcSlope(time);
    const rcCurrent = clamp(Math.abs(slope) / 6);
    const current = this.ctx.reducedMotion ? 0.65 : 0.55 + 0.45 * magnitude;
    this.rectifierDiodes.forEach(diode => {
      const conducting = sine >= 0 ? diode.positive : !diode.positive;
      const activity = conducting ? 0.58 + 0.42 * magnitude : 0.08;
      const tint = diode.positive ? CYAN : YELLOW;
      diode.triangle.material.color.set(conducting ? tint : '#405163');
      diode.bar.material.color.set(conducting ? tint : '#405163');
      diode.triangle.material.emissive.set(conducting ? tint : '#07101a');
      diode.bar.material.emissive.set(conducting ? tint : '#07101a');
      diode.triangle.material.emissiveIntensity = 0.08 + 0.3 * activity;
      diode.bar.material.emissiveIntensity = 0.08 + 0.3 * activity;
      diode.triangle.material.opacity = 0.28 + 0.72 * activity;
      diode.bar.material.opacity = 0.28 + 0.72 * activity;
      diode.glow.material.opacity = fold * activity * (0.12 + 0.2 * magnitude);
      diode.root.scale.setScalar(1 + (this.ctx.reducedMotion ? 0 : 0.07 * activity * magnitude));
    });
    this.currentDots.forEach(dot => {
      const laneReveal = dot.lane < 2 ? sourceReveal : fold * smoothing;
      const motion = dot.lane < 2 ? acTravel * 0.2 : rcTravel;
      const p = fract(dot.offset + (this.ctx.reducedMotion ? 0 : motion));
      const travelFade = flowEnvelope(p);
      samplePolyline(dot.path, dot.lengths, dot.total, p, dot.mesh.position);
      dot.mesh.position.z = 0.085;
      const tint = dot.lane === 0 ? (sine >= 0 ? CYAN : YELLOW)
        : dot.lane === 1 ? (sine >= 0 ? YELLOW : CYAN)
          : slope >= 0 ? YELLOW : CYAN;
      dot.mesh.material.color.set(tint);
      const drive = dot.lane < 2 ? current : 0.12 + 0.88 * rcCurrent;
      dot.mesh.material.opacity = 0.82 * laneReveal * drive * travelFade;
      dot.mesh.scale.setScalar(this.ctx.reducedMotion ? 0.9 : 0.7 + 0.3 * (dot.lane < 2 ? magnitude : rcCurrent));
      dot.mesh.visible = laneReveal > 0.001 && travelFade > 0.001;
    });

    const busY = -0.72;
    this.signalPackets.forEach(packet => {
      const u = fract(packet.offset + (this.ctx.reducedMotion ? 0 : travelTime * 0.22));
      const travelFade = flowEnvelope(u);
      const x = lerp(-2.62, 2.62, u);
      const sampleTime = time - (1 - u) * 0.65;
      const raw = Math.sin(sampleTime * TAU * RECT_HZ);
      const spatialFold = smooth((x + 0.72) / 0.92) * fold;
      const spatialRC = smooth((x - 1.05) / 1.05) * smoothing;
      const value = lerp(lerp(raw, Math.abs(raw), spatialFold), rcValue(sampleTime), spatialRC);
      const reveal = x < -0.65 ? sourceReveal : x < 1.1 ? fold : smoothing;
      packet.mesh.position.set(x, busY + value * 0.095, 0.07);
      packet.mesh.material.color.set(x < -0.65 ? RED : x < 1.1 ? CYAN : YELLOW);
      packet.mesh.material.opacity = 0.84 * reveal * travelFade;
      packet.mesh.scale.setScalar(0.72 + 0.28 * Math.abs(value));
      packet.mesh.visible = reveal > 0.001 && travelFade > 0.001;
    });
    const charge = clamp(rcValue(time));
    const chargeTint = slope >= 0 ? YELLOW : CYAN;
    this.capacitorPlates.forEach(plate => { plate.material.emissiveIntensity = 0.1 + charge * 0.42; });
    this.capacitorDielectric.material.opacity = smoothing * (0.12 + charge * 0.16);
    this.capacitorDielectric.material.emissiveIntensity = 0.12 + charge * 0.5;
    this.capacitorGlow.material.color.set(chargeTint);
    this.capacitorGlow.material.opacity = smoothing * (0.18 + 0.68 * charge);
    this.capacitorGlow.scale.set(0.45 + 0.85 * charge, 0.82 + 0.18 * charge, 1);
    this.capacitorChargeMarks.forEach((marks, index) => {
      marks.material.opacity = smoothing * (0.16 + 0.84 * charge) * (index === 0 ? 1 : 0.9);
    });
    const dipoleCenter = (2.14 + 2.26) * 0.5;
    const dipoleHalfWidth = 0.018 + 0.03 * charge;
    const dipoleDrift = this.ctx.reducedMotion ? 0 : Math.sin(time * 8.5) * 0.004 * rcCurrent * (slope >= 0 ? 1 : -1);
    for (let row = 0; row < 7; row++) {
      const y = -0.137 + row * 0.023;
      const offset = row * 6;
      this.dielectricPositions[offset] = dipoleCenter - dipoleHalfWidth + dipoleDrift;
      this.dielectricPositions[offset + 1] = y;
      this.dielectricPositions[offset + 2] = 0.108;
      this.dielectricPositions[offset + 3] = dipoleCenter + dipoleHalfWidth + dipoleDrift;
      this.dielectricPositions[offset + 4] = y;
      this.dielectricPositions[offset + 5] = 0.108;
    }
    (this.dielectricDipoles.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    this.dielectricDipoles.material.opacity = smoothing * (0.2 + 0.68 * charge);

    const displayTime = hudTime(time);
    const displayCharge = clamp(rcValue(displayTime));
    const displaySlope = rcSlope(displayTime);
    const phasorAngle = ((time * TAU * RECT_HZ) % TAU + TAU) % TAU;
    const phasorSin = Math.sin(phasorAngle);
    const phasorRadius = 0.16;
    const phasorVector = this.phasorVector.geometry.getAttribute('position') as THREE.BufferAttribute;
    phasorVector.setXYZ(0, 0, 0, 0);
    phasorVector.setXYZ(1, Math.cos(phasorAngle) * phasorRadius, Math.sin(phasorAngle) * phasorRadius, 0);
    phasorVector.needsUpdate = true;
    const phasorFold = this.phasorFold.geometry.getAttribute('position') as THREE.BufferAttribute;
    phasorFold.setXYZ(0, 0, 0, 0);
    phasorFold.setXYZ(1, 0, Math.abs(phasorSin) * phasorRadius, 0);
    phasorFold.needsUpdate = true;
    const phasorArc = this.phasorArc.geometry.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i < 25; i++) {
      const sample = phasorAngle * i / 24;
      phasorArc.setXYZ(i, Math.cos(sample) * 0.052, Math.sin(sample) * 0.052, 0.004);
    }
    phasorArc.needsUpdate = true;
    this.phasorVector.material.color.set(phasorSin >= 0 ? CYAN : RED);
    this.phasorTip.material.color.set(phasorSin >= 0 ? CYAN : RED);
    this.phasorTip.position.set(Math.cos(phasorAngle) * phasorRadius, Math.sin(phasorAngle) * phasorRadius, 0.02);
    this.phasorFoldTip.position.set(0, Math.abs(phasorSin) * phasorRadius, 0.02);
    this.rectifierPhasor.visible = sourceReveal > 0.001;
    this.phasorReadout.style.opacity = String(sourceReveal);
    const phasorDisplayAngle = ((displayTime * TAU * RECT_HZ) % TAU + TAU) % TAU;
    const phasorDisplaySin = Math.sin(phasorDisplayAngle);
    writeText(this.phasorReadout,
      `PHASOR / AC DIAGNOSTIC\nωt   ${phasorDisplayAngle.toFixed(3)} rad\nv_in ${phasorDisplaySin >= 0 ? '+' : ''}${phasorDisplaySin.toFixed(3)} · v_r ${Math.abs(phasorDisplaySin).toFixed(3)}\nPAIR ${phasorDisplaySin >= 0 ? 'D1 + D3' : 'D2 + D4'}`);
    const modeWord = Math.abs(displaySlope) < 0.06 ? 'HOLD' : displaySlope > 0 ? 'CHARGE' : 'DISCHARGE';
    const chargeMode = modeWord === 'HOLD' ? 'HOLD ≈' : modeWord === 'CHARGE' ? 'CHARGE ↑' : 'DISCHARGE ↓';
    writeText(this.rippleReadout,
      `V_C ${displayCharge.toFixed(3)} V\ndV_C/dt ${displaySlope >= 0 ? '+' : ''}${displaySlope.toFixed(2)} V/s\n${chargeMode}\nDC ${this.rcMean.toFixed(3)} V · Δ ${this.rcRipple.toFixed(3)} Vpp`);
    writeText(this.rectifierStatus, time < bridgeStart
      ? 'AC / CURRENT REVERSES EACH HALF-CYCLE'
      : time < this.timing.ac.start
        ? 'BRIDGE / POLARITY ROUTING ARMED'
        : time < this.timing.dc.start
          ? `FULL-WAVE / ${sine >= 0 ? 'D1 + D3' : 'D2 + D4'} CONDUCT · ${sine >= 0 ? '+' : '−'} LOBE FOLDED UP`
          : `RC / ${modeWord} · CAPACITOR ${modeWord === 'DISCHARGE' ? 'FEEDS LOAD' : 'HOLDS CHARGE'}`);
    this.rectifierStatus.style.color = time < bridgeStart ? '#ef6a59' : time < this.timing.ac.start ? '#dbe5ed' : time < this.timing.dc.start ? '#80b8ff' : slope >= 0 ? '#f0ca70' : '#77d9e8';
    this.rectifierStatus.style.opacity = String(sourceReveal);
    this.rippleReadout.style.opacity = String(smoothing);
  }

  private buildAperture(): void {
    const stage = this.newStage('aperture');
    const irisMaterial = new THREE.ShaderMaterial({
      uniforms: { uAperture: { value: 0.52 }, uBlade: { value: 0 } },
      vertexShader: `varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader: `
        uniform float uAperture;uniform float uBlade;varying vec2 vUv;
        void main(){
          vec2 p=(vUv-.5)*2.;float r=length(p);float a=atan(p.y,p.x);
          if(r>.93)discard;
          float sector=mod(floor((a-uBlade)/1.0471975512),6.);
          float boundary=uAperture/cos(mod(a,1.0471975512)-.5235987756);
          if(r<boundary){
            float lip=smoothstep(boundary,boundary+.035,r);
            gl_FragColor=vec4(mix(vec3(.002,.004,.008),vec3(.08,.16,.22),lip*.55),1.);return;
          }
          float seam=pow(1.-abs(sin((a-uBlade)*3.)),34.);
          float machining=.5+.5*sin(r*210.+sector*1.7);
          float shade=mod(sector,2.);
          vec3 metal=mix(vec3(.055,.075,.095),vec3(.12,.15,.18),shade*.7+machining*.12);
          metal+=vec3(.08,.16,.22)*seam;
          metal+=vec3(.18,.22,.25)*smoothstep(.89,.92,r)*(1.-smoothstep(.92,.93,r));
          float ticks=step(.955,abs(sin(a*24.)))*smoothstep(.84,.89,r);
          metal+=ticks*vec3(.22,.28,.32);
          gl_FragColor=vec4(metal,1.);
        }`,
    });
    this.iris = new THREE.Mesh(new THREE.PlaneGeometry(1.85, 1.85), irisMaterial);
    this.iris.position.set(-1.65, 0.03, 0.04);
    stage.root.add(this.iris);
    for (let i = 0; i < 6; i++) {
      const values = new Float32Array(26 * 3);
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.Float32BufferAttribute(values, 3).setUsage(THREE.DynamicDrawUsage));
      const rim = new THREE.Line(geometry, new THREE.LineBasicMaterial({
        color: i % 2 ? PAPER : CYAN, transparent: true, opacity: 0.2,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      rim.position.copy(this.iris.position);
      rim.position.z += 0.018;
      rim.frustumCulled = false;
      stage.root.add(rim);
      this.irisRims.push({ object: rim, values });
    }

    const diffractionMaterial = new THREE.ShaderMaterial({
      uniforms: {
        uAperture: { value: 0.52 }, uQ: { value: 2.1 }, uGain: { value: 18 }, uIntensity: { value: 1 },
      },
      vertexShader: `varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader: `
        uniform float uAperture;uniform float uQ;uniform float uGain;uniform float uIntensity;varying vec2 vUv;
        float sinc(float x){return abs(x)<.00001?1.-x*x/6.:sin(x)/x;}
        void main(){
          vec2 q=(vUv-.5)*2.*uQ*6.28318530718;float q2=dot(q,q);
          float radius=2.*uAperture/1.7320508076;float area=3.4641016151*uAperture*uAperture;
          vec2 sum=vec2(0.);float amplitude2=area*area;
          if(q2>.0004){
            for(int i=0;i<6;i++){
              float a0=float(i)*1.0471975512;float a1=a0+1.0471975512;
              vec2 va=radius*vec2(cos(a0),sin(a0));vec2 vb=radius*vec2(cos(a1),sin(a1));
              vec2 edge=vb-va;vec2 normal=vec2(edge.y,-edge.x);vec2 midpoint=(va+vb)*.5;
              float phase=dot(q,midpoint);float weight=dot(q,normal)/q2*sinc(dot(q,edge)*.5);
              sum+=weight*vec2(cos(phase),-sin(phase));
            }
            amplitude2=dot(sum,sum);
          }
          if(uAperture<.0001){gl_FragColor=vec4(0.);return;}
          float intensity=amplitude2/(area*area);
          float display=pow(log(1.+intensity*uGain)/log(1.+uGain),.62)*uIntensity;
          float edgeFade=1.-smoothstep(.72,1.02,length((vUv-.5)*2.));
          vec3 color=mix(vec3(.08,.2,.55),vec3(.72,.84,1.),smoothstep(.08,.78,display));
          color=mix(color,vec3(1.,.74,.28),smoothstep(.84,1.05,display));
          gl_FragColor=vec4(color*display*.68,display*edgeFade);
        }`,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.diffraction = new THREE.Mesh(new THREE.PlaneGeometry(3.05, 3.05), diffractionMaterial);
    this.diffraction.position.set(1.35, 0.03, 0.02);
    stage.root.add(this.diffraction);
    stage.root.add(line(circlePoints(1.28, 160, -0.02), '#6685a4', 0.16).translateX(1.35).translateY(0.03));
    stage.root.add(line([new THREE.Vector3(-0.76, 0.03, -0.01), new THREE.Vector3(-0.16, 0.03, -0.01)], '#79baff', 0.28));
    const beam = new THREE.Mesh(new THREE.ConeGeometry(0.82, 0.62, 48, 1, true), new THREE.MeshBasicMaterial({
      color: '#5e9dff', transparent: true, opacity: 0.045, side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    beam.rotation.z = Math.PI / 2;
    beam.position.set(-0.45, 0.03, -0.03);
    stage.root.add(beam);

    for (let i = 0; i < 7; i++) {
      const wavefront = line([
        new THREE.Vector3(0, -0.62, 0), new THREE.Vector3(0, 0.68, 0),
      ], '#5e9dff', 0);
      wavefront.material.blending = THREE.AdditiveBlending;
      wavefront.material.depthWrite = false;
      wavefront.position.set(-2.7, 0.03, 0.072);
      wavefront.visible = false;
      stage.root.add(wavefront);
      this.apertureWavefronts.push(wavefront);
    }
    this.diffractionScan = line(circlePoints(0.9, 128, 0), CYAN, 0);
    this.diffractionScan.material.blending = THREE.AdditiveBlending;
    this.diffractionScan.material.depthWrite = false;
    this.diffractionScan.position.set(1.35, 0.03, 0.065);
    stage.root.add(this.diffractionScan);
    for (let i = 0; i < 6; i++) {
      const angle = i * TAU / 6;
      const peak = new THREE.Mesh(new THREE.PlaneGeometry(0.13, 0.13), new THREE.MeshBasicMaterial({
        map: this.glow, color: i % 2 ? PAPER : YELLOW, transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      peak.position.set(1.35 + Math.cos(angle) * 0.94, 0.03 + Math.sin(angle) * 0.94, 0.07);
      stage.root.add(peak);
      this.aperturePeaks.push(peak);
    }

    // Explicit sixfold star: the hexagon's edge-integral already encodes these
    // maxima; these streaks give the eye a crisp six-point morphology.
    const streakMap = this.canvasTexture(256, 64, context => {
      const image = context.createImageData(256, 64);
      for (let y = 0; y < 64; y++) {
        const v = (y / 63 - 0.5) * 2;
        for (let x = 0; x < 256; x++) {
          const u = x / 255;
          const core = Math.exp(-u * u * 46);
          const ray = Math.exp(-u * 3.4) * Math.exp(-v * v * 26) * 0.9;
          const alpha = clamp(core * 0.9 + ray, 0, 1);
          const index = (y * 256 + x) * 4;
          const warm = Math.exp(-u * 1.4);
          image.data[index] = 255;
          image.data[index + 1] = Math.round(215 + 40 * warm);
          image.data[index + 2] = Math.round(220 + 25 * (1 - warm));
          image.data[index + 3] = Math.round(alpha * 255);
        }
      }
      context.putImageData(image, 0, 0);
    });
    const streakGeometry = new THREE.PlaneGeometry(2.2, 0.16);
    streakGeometry.translate(1.1, 0, 0);
    for (let i = 0; i < 6; i++) {
      const streak = new THREE.Mesh(streakGeometry, new THREE.MeshBasicMaterial({
        map: streakMap, color: '#dceaff', transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      streak.position.set(1.35, 0.03, 0.075);
      streak.rotation.z = i * TAU / 6;
      streak.renderOrder = 2;
      stage.root.add(streak);
      this.apertureStreaks.push(streak);
    }

    const blackout = document.createElement('div');
    blackout.style.cssText = 'position:absolute;inset:0;background:#04060b;opacity:0;z-index:6;pointer-events:none';
    stage.overlays.push(blackout);
    this.apertureBlackout = blackout;
    const closed = document.createElement('div');
    closed.textContent = 'APERTURE CLOSED / BLIND';
    closed.style.cssText = 'position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);z-index:7;opacity:0;padding:.55em 1.1em;border:1px solid #f2eee333;border-left:2px solid #ef6a59;border-right:2px solid #77d9e8;background:#04060be8;color:#f2eee3;font:500 clamp(12px,.9vw,20px)/1.4 "IBM Plex Mono",monospace;letter-spacing:.26em;text-shadow:0 0 22px #000;white-space:nowrap;pointer-events:none';
    stage.overlays.push(closed);
    this.apertureClosed = closed;

    this.stageEquation(stage, '\\widehat{A}(\\mathbf{q})=\\int_A e^{-2\\pi i\\mathbf{q}\\cdot\\mathbf{r}}\\,d^2r', 0.05, 0.165, true);
    this.stageLabel(stage, 'FRAUNHOFER DIFFRACTION · EXACT POLYGON EDGE INTEGRAL', 0.05, 0.285, 'left', 's04-small s04-cold');
    this.stageLabel(stage, 'SIX-BLADE IRIS', 0.225, 0.765, 'center', 's04-panel');
    this.stageLabel(stage, 'FAR FIELD / log |A|²', 0.735, 0.765, 'center', 's04-panel s04-warm');
    this.stageLabel(stage, 'PLANE WAVE → / λ SCAN', 0.225, 0.825, 'center', 's04-small s04-cold');
    this.stageLabel(stage, 'q-SPACE / SIXFOLD PROBE', 0.735, 0.825, 'center', 's04-small');
    this.apertureReadout = this.place(stage, this.label('', 0.945, 0.3, 's04-readout'), 0.945, 0.3, 'right');
  }

  private updateAperture(time: number): void {
    const localTime = Math.max(0, time - this.timing.lines[2].start);
    const close = smooth((time - this.timing.blind.start) / Math.max(0.001, this.timing.blind.end - this.timing.blind.start));
    const aperture = 0.52 * (1 - close);
    const light = Math.pow(aperture / 0.52, 0.45);
    this.iris.material.uniforms.uAperture.value = aperture;
    this.iris.material.uniforms.uBlade.value = close * 0.28;
    this.diffraction.material.uniforms.uAperture.value = aperture;
    this.diffraction.material.uniforms.uIntensity.value = Math.pow(aperture / 0.52, 4);
    this.apertureWavefronts.forEach((wavefront, i) => {
      const u = this.ctx.reducedMotion ? (i + 1) / 8 : fract(localTime * 0.58 + i / 7);
      wavefront.position.x = lerp(-2.72, -0.74, u);
      wavefront.material.opacity = Math.sin(u * Math.PI) * 0.2 * light;
      wavefront.visible = !this.ctx.reducedMotion && aperture > 0.002 && wavefront.material.opacity > 0.005;
    });
    const scanU = this.ctx.reducedMotion ? 0.62 : fract(localTime * 0.22);
    this.diffractionScan.scale.setScalar(0.1 + scanU * 1.08);
    this.diffractionScan.material.opacity = (this.ctx.reducedMotion ? 0.1 : 0.2 * flowEnvelope(scanU, 0.04)) * light;
    this.diffractionScan.visible = aperture > 0.002;
    this.aperturePeaks.forEach((peak, i) => {
      const phase = fract(localTime * 0.72 - i / 6);
      const pulse = this.ctx.reducedMotion ? 0.25 : Math.exp(-Math.pow((phase - 0.5) / 0.11, 2));
      peak.material.opacity = (0.10 + 0.46 * pulse) * light;
      peak.scale.setScalar(0.72 + 0.48 * pulse);
      peak.visible = aperture > 0.002;
    });
    this.apertureStreaks.forEach((streak, i) => {
      const phase = fract(localTime * 0.72 - i / 6);
      const pulse = this.ctx.reducedMotion ? 0.35 : Math.exp(-Math.pow((phase - 0.5) / 0.16, 2));
      streak.material.opacity = (0.20 + 0.42 * pulse) * light * (0.9 + 0.1 * Math.sin(localTime * 1.7 + i));
      streak.visible = aperture > 0.002;
      streak.rotation.z = i * TAU / 6 + (this.ctx.reducedMotion ? 0 : 0.018 * Math.sin(time * 0.7 + i));
    });
    const blackout = smooth((close - 0.74) / 0.2);
    this.apertureBlackout.style.opacity = String(blackout);
    this.apertureClosed.style.opacity = String(blackout * (this.ctx.reducedMotion ? 0.9 : 0.78 + 0.22 * Math.sin(time * 7.1)));
    const sector = TAU / 6;
    const apertureChanged = aperture !== this.apertureGeometryValue;
    this.apertureGeometryValue = aperture;
    this.irisRims.forEach((rim, blade) => {
      if (apertureChanged) {
        for (let i = 0; i < 26; i++) {
          const local = (i / 25 - 0.5) * sector;
          const angle = blade * sector + local;
          const radius = aperture / Math.cos(local);
          rim.values[i * 3] = Math.cos(angle) * radius;
          rim.values[i * 3 + 1] = Math.sin(angle) * radius;
          rim.values[i * 3 + 2] = 0;
        }
        (rim.object.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
      }
      const glint = Math.exp(-Math.pow((fract(time * 0.72 - blade / 6) - 0.5) / 0.09, 2));
      rim.object.material.opacity = 0.16 + (this.ctx.reducedMotion ? 0.04 : 0.34 * glint) * (0.4 + 0.6 * close);
      rim.object.visible = aperture > 0.002;
    });
    writeText(this.apertureReadout,
      `BLADES      06\nFAR-FIELD MAXIMA  06\nAPERTURE    ${(aperture / 0.52 * 100).toFixed(1)} %\nq-SCAN     ${(scanU * 100).toFixed(1)} %\nORDER      1 → 6`);
    this.apertureReadout.style.color = close > 0.98 ? '#ef6a59' : '#d9e3e8';
  }

  private buildVogel(): void {
    const stage = this.newStage('vogel');
    const count = 5000;
    const c = 0.0112;
    const positions = new Float32Array(count * 3);
    const angles = new Float32Array(count);
    const radii = new Float32Array(count);
    const depths = new Float32Array(count);
    const colors = new Float32Array(count * 3);
    const gold = new THREE.Color('#e8b930');
    const pale = new THREE.Color('#f2eee3');
    const blue = new THREE.Color('#5b8dff');
    const red = new THREE.Color('#e34b3f');
    for (let n = 0; n < count; n++) {
      const radius = c * Math.sqrt(n);
      const angle = (n * VOGEL_ANGLE) % TAU;
      const color = n % 89 === 0 ? blue : n % 55 === 0 ? pale : n % 34 === 0 ? red : gold;
      positions.set([Math.cos(angle) * radius, Math.sin(angle) * radius, sunflowerDepth(n)], n * 3);
      angles[n] = angle;
      radii[n] = radius;
      depths[n] = sunflowerDepth(n);
      colors.set([color.r, color.g, color.b], n * 3);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('aTheta', new THREE.BufferAttribute(angles, 1));
    geometry.setAttribute('aRadius', new THREE.BufferAttribute(radii, 1));
    geometry.setAttribute('aDepth', new THREE.BufferAttribute(depths, 1));
    geometry.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
    geometry.setAttribute('aN', new THREE.BufferAttribute(Float32Array.from({ length: count }, (_, n) => n), 1));
    const material = new THREE.ShaderMaterial({
      uniforms: {
        uSpin: { value: 0 }, uPixelRatio: { value: this.ctx.pixelRatio },
        uReveal: { value: 0 }, uTime: { value: 0 }, uMotion: { value: 1 },
      },
      vertexShader: `
        attribute float aTheta;attribute float aRadius;attribute float aDepth;attribute float aN;attribute vec3 aColor;
        uniform float uSpin;uniform float uPixelRatio;uniform float uReveal;uniform float uTime;uniform float uMotion;
        varying vec3 vColor;varying float vAngle;varying float vDepth;varying float vHighlight;varying float vVisible;
        void main(){
          float angle=aTheta+uSpin;vec3 p=vec3(cos(angle)*aRadius,sin(angle)*aRadius,aDepth);
          float pulseCenter=2500.-2500.*cos(uTime*1.05);
          float highlight=exp(-pow((aN-pulseCenter)/110.,2.))*uMotion;
          float visible=smoothstep(aN-80.,aN+80.,uReveal*5080.);
          gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);
          gl_PointSize=(3.1+1.4*aRadius+aDepth*.8)*(1.+highlight*.7)*uPixelRatio;
          vColor=aColor;vAngle=angle;vDepth=aDepth;vHighlight=highlight;vVisible=visible;
        }`,
      fragmentShader: `
        varying vec3 vColor;varying float vAngle;varying float vDepth;varying float vHighlight;varying float vVisible;
        void main(){
          vec2 p=gl_PointCoord-.5;float cs=cos(vAngle),sn=sin(vAngle);
          p=mat2(cs,-sn,sn,cs)*p;p.x*=1.32;
          float d=length(p);float alpha=1.-smoothstep(.16,.5,d);
          float glint=1.-smoothstep(0.,.18,d);
          float depthShade=.82+.18*clamp((vDepth+.3)/.6,0.,1.);
          vec3 color=mix(vColor,vec3(1.,.96,.78),vHighlight*.72);
          gl_FragColor=vec4(color*(.8+glint*.8+vHighlight*.45)*depthShade,alpha*.94*vVisible);
        }`,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.vogel = new THREE.Points(geometry, material);
    this.vogelRoot.add(this.vogel, this.vogelLines);
    this.vogelRoot.position.set(0.06, -0.02, 0);
    this.vogelRoot.scale.setScalar(1.24);
    stage.root.add(this.vogelRoot);

    const parastichies = [34, 55];
    parastichies.forEach((step, family) => {
      const segments: number[] = [];
      for (let n = 0; n + step < count; n++) {
        const r0 = c * Math.sqrt(n);
        const r1 = c * Math.sqrt(n + step);
        const a0 = n * VOGEL_ANGLE;
        const a1 = (n + step) * VOGEL_ANGLE;
        segments.push(
          Math.cos(a0) * r0, Math.sin(a0) * r0, sunflowerDepth(n),
          Math.cos(a1) * r1, Math.sin(a1) * r1, sunflowerDepth(n + step),
        );
      }
      const lineGeometry = new THREE.BufferGeometry();
      lineGeometry.setAttribute('position', new THREE.Float32BufferAttribute(segments, 3));
      const opacity = family ? 0.075 : 0.09;
      const familyLines = new THREE.LineSegments(lineGeometry, new THREE.LineBasicMaterial({
        color: family ? CYAN : YELLOW, transparent: true, opacity,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      this.vogelLines.add(familyLines);
      this.vogelFamilies.push({ object: familyLines, count: count - step, opacity });
      const trailCount = 20;
      const values = new Float32Array(trailCount * 3);
      const trailColors = new Float32Array(trailCount * 3);
      const tint = new THREE.Color(family ? CYAN : YELLOW);
      for (let i = 0; i < trailCount; i++) {
        const fade = Math.pow(1 - i / (trailCount - 1), 1.4);
        trailColors.set([tint.r * fade, tint.g * fade, tint.b * fade], i * 3);
      }
      const trailGeometry = new THREE.BufferGeometry();
      trailGeometry.setAttribute('position', new THREE.Float32BufferAttribute(values, 3).setUsage(THREE.DynamicDrawUsage));
      trailGeometry.setAttribute('color', new THREE.Float32BufferAttribute(trailColors, 3));
      const trail = new THREE.Line(trailGeometry, new THREE.LineBasicMaterial({
        vertexColors: true, transparent: true, opacity: 0.58,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      trail.frustumCulled = false;
      const head = new THREE.Mesh(new THREE.PlaneGeometry(0.16, 0.16), new THREE.MeshBasicMaterial({
        map: this.glow, color: tint, transparent: true, opacity: 0.82,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      head.position.z = 0.035;
      this.vogelLines.add(trail, head);
      this.vogelTracers.push({ step, c, object: trail, values, head });
    });
    [100, 900, 2500, 5000].forEach(n => {
      const ring = line(circlePoints(c * Math.sqrt(n), 128, -0.03), '#71879b', 0.13);
      this.vogelRoot.add(ring);
    });
    const center = new THREE.Mesh(new THREE.SphereGeometry(0.014, 20, 12), new THREE.MeshBasicMaterial({ color: PAPER }));
    this.vogelRoot.add(center);

    const blackout = document.createElement('div');
    blackout.style.cssText = 'position:absolute;inset:0;background:#04060b;opacity:1;z-index:6;pointer-events:none';
    stage.overlays.push(blackout);
    this.vogelBlackout = blackout;

    this.stageEquation(stage, 'r_n=c\\sqrt n,\\qquad \\theta_n=n\\cdot137.508^{\\circ}+\\varphi(t)', 0.05, 0.165, true);
    this.stageLabel(stage, 'VOGEL SPIRAL · GOLDEN-ANGLE PHYLLOTAXIS', 0.05, 0.285, 'left', 's04-small s04-warm');
    this.stageLabel(stage, 'FIBONACCI PARASTICHIES / 34 : 55', 0.05, 0.815, 'left', 's04-small');
    this.vogelReadout = this.place(stage, this.label('', 0.89, 0.3, 's04-readout'), 0.89, 0.3, 'right');
  }

  private updateVogel(time: number): void {
    const cue = this.timing.lines[3];
    const localTime = Math.max(0, time - cue.start);
    const reveal = this.ctx.reducedMotion ? 1 : smooth(localTime / Math.max(0.001, (cue.end - cue.start) * 0.78));
    const spin = this.ctx.reducedMotion ? 0 : localTime * 0.48;
    this.vogel.material.uniforms.uSpin.value = spin;
    this.vogel.material.uniforms.uReveal.value = reveal;
    this.vogel.material.uniforms.uTime.value = localTime;
    this.vogel.material.uniforms.uMotion.value = this.ctx.reducedMotion ? 0 : 1;
    this.vogelLines.rotation.z = spin;
    this.vogelFamilies.forEach((family, i) => {
      family.object.geometry.setDrawRange(0, Math.floor(reveal * family.count) * 2);
      const pulse = 0.5 + 0.5 * Math.sin(localTime * 2.4 + i * Math.PI);
      family.object.material.opacity = family.opacity * (0.8 + (this.ctx.reducedMotion ? 0 : 0.45 * pulse));
    });
    const depthDrift = this.ctx.reducedMotion ? 0 : Math.sin(localTime * 0.22) * 0.05;
    this.vogelRoot.rotation.set(
      -0.24 + depthDrift,
      0.28 + Math.cos(localTime * 0.17) * 0.08,
      this.ctx.reducedMotion ? 0 : Math.sin(localTime * 0.13) * 0.035,
    );
    this.vogelBlackout.style.opacity = String(1 - smooth(localTime / 0.46));
    const tracerReveal = smooth(localTime / 0.42);
    const beat = beatPulse(time, this.ctx.cues.beats);
    const updateTracerGeometry = this.vogelTracerReduced !== this.ctx.reducedMotion
      || (!this.ctx.reducedMotion && localTime !== this.vogelTracerTime);
    this.vogelTracerReduced = this.ctx.reducedMotion;
    this.vogelTracerTime = localTime;
    this.vogelTracers.forEach((tracer, family) => {
      if (updateTracerGeometry) {
        const headN = (family ? 1800 : 900) + (this.ctx.reducedMotion ? 0 : localTime * (family ? 16 : 24));
        for (let i = 0; i < tracer.values.length / 3; i++) {
          const n = headN - i * tracer.step;
          const radius = tracer.c * Math.sqrt(n);
          const angle = n * VOGEL_ANGLE;
          tracer.values[i * 3] = Math.cos(angle) * radius;
          tracer.values[i * 3 + 1] = Math.sin(angle) * radius;
          tracer.values[i * 3 + 2] = sunflowerDepth(n);
        }
        (tracer.object.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
      }
      tracer.head.position.set(tracer.values[0], tracer.values[1], tracer.values[2] + 0.025);
      tracer.object.material.opacity = 0.58 * tracerReveal;
      tracer.head.material.opacity = 0.82 * tracerReveal;
      tracer.head.scale.setScalar((this.ctx.reducedMotion ? 0.9 : 0.82 + 0.22 * beat) * tracerReveal);
    });
    const displayTime = hudTime(time);
    const displayLocal = Math.max(0, displayTime - cue.start);
    const head34 = 900 + (this.ctx.reducedMotion ? 0 : displayLocal * 24);
    const head55 = 1800 + (this.ctx.reducedMotion ? 0 : displayLocal * 16);
    writeText(this.vogelReadout,
      `N         5000 / ${(reveal * 100).toFixed(0)} %\nPARASTICHY 34 → ${Math.round(head34)}\nPARASTICHY 55 → ${Math.round(head55)}\nθ*        137.508°\nφ         ${(this.ctx.reducedMotion ? 0 : displayLocal * 0.48).toFixed(3)} rad`);
  }

  private makeClock(
    stage: Stage, x: number, y: number, radius: number, rate: number, hourPeriod: number,
    depth: number, tiltX: number, tiltY: number, phase: number,
  ): ClockVisual {
    const root = new THREE.Group();
    const tilt = new THREE.Euler(tiltX, tiltY, 0);
    root.position.set(x, y, depth);
    root.rotation.copy(tilt);
    const planes = [-0.07, 0, 0.07].map((z, layer) => {
      const plane = new THREE.Mesh(new THREE.CircleGeometry(radius * 0.985, 96), new THREE.MeshStandardMaterial({
        color: layer === 1 ? '#0b1825' : '#102235', metalness: 0.42, roughness: 0.44,
        transparent: true, opacity: layer === 1 ? 0.52 : 0.2, side: THREE.DoubleSide, depthWrite: false,
      }));
      plane.position.z = z;
      root.add(plane);
      root.add(line(circlePoints(radius * (1 - layer * 0.012), 128, z + 0.002), layer === 1 ? '#a7b8c7' : '#526b80', layer === 1 ? 0.58 : 0.24));
      return plane;
    });
    root.add(line(circlePoints(radius * 0.86, 128, 0.078), '#526b80', 0.15));
    const spacerMaterial = new THREE.MeshStandardMaterial({ color: '#72899b', metalness: 0.78, roughness: 0.32 });
    for (let i = 0; i < 3; i++) {
      const angle = i / 3 * TAU;
      const spacer = new THREE.Mesh(new THREE.CylinderGeometry(0.007, 0.007, 0.17, 10), spacerMaterial);
      spacer.rotation.x = Math.PI / 2;
      spacer.position.set(Math.cos(angle) * radius * 0.74, Math.sin(angle) * radius * 0.74, 0);
      root.add(spacer);
    }
    const ticks: number[] = [];
    for (let i = 0; i < 60; i++) {
      const angle = i / 60 * TAU;
      const major = i % 5 === 0;
      const inner = radius * (major ? 0.79 : 0.88);
      ticks.push(
        Math.sin(angle) * inner, Math.cos(angle) * inner, 0.08,
        Math.sin(angle) * radius * 0.96, Math.cos(angle) * radius * 0.96, 0.08,
      );
    }
    const tickGeometry = new THREE.BufferGeometry();
    tickGeometry.setAttribute('position', new THREE.Float32BufferAttribute(ticks, 3));
    root.add(new THREE.LineSegments(tickGeometry, new THREE.LineBasicMaterial({
      color: '#d3e0e8', transparent: true, opacity: 0.66,
    })));
    const hands: THREE.Group[] = [];
    const lengths = [radius * 0.46, radius * 0.65, radius * 0.8];
    const colors = [YELLOW, PAPER, RED];
    lengths.forEach((length, i) => {
      const hand = new THREE.Group();
      const handZ = 0.084 + i * 0.018;
      const shaft = new THREE.Mesh(new THREE.BoxGeometry(i === 2 ? 0.008 : 0.015, length, 0.012), new THREE.MeshBasicMaterial({
        color: colors[i], transparent: true, opacity: i === 2 ? 0.95 : 0.82,
      }));
      shaft.position.set(0, length / 2, handZ);
      hand.add(shaft);
      hand.add(line([new THREE.Vector3(0, -radius * 0.13, handZ), new THREE.Vector3(0, 0, handZ)], colors[i], 0.52));
      root.add(hand);
      hands.push(hand);
    });
    const trailValues = new Float32Array(24 * 3);
    const trailGeometry = new THREE.BufferGeometry();
    trailGeometry.setAttribute('position', new THREE.BufferAttribute(trailValues, 3).setUsage(THREE.DynamicDrawUsage));
    const secondTrail = new THREE.Line(trailGeometry, new THREE.LineBasicMaterial({
      color: RED, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    secondTrail.frustumCulled = false;
    root.add(secondTrail);
    const pin = new THREE.Mesh(new THREE.CylinderGeometry(radius * 0.035, radius * 0.035, 0.14, 24), new THREE.MeshBasicMaterial({ color: PAPER }));
    pin.rotation.x = Math.PI / 2;
    pin.position.z = 0.055;
    const tickPulse = new THREE.Mesh(new THREE.RingGeometry(radius * 0.97, radius * 1.005, 96), new THREE.MeshBasicMaterial({
      color: RED, transparent: true, opacity: 0.08, side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    tickPulse.position.z = 0.105;
    root.add(pin, tickPulse);
    stage.root.add(root);
    const live = this.place(stage, this.label('', 0, 0, 's04-readout'), 0, 0, 'center');
    return { root, hands, planes, live, radius, rate, hourPeriod, tickPulse, secondTrail, trailValues, tilt, phase };
  }

  private buildReverse(): void {
    const stage = this.newStage('reverse');
    this.clocks.push(this.makeClock(stage, -0.92, -0.03, 0.56, 12, 86400, 0.12, 0.07, -0.12, 0));
    this.clocks.push(this.makeClock(stage, 1.18, 0.24, 0.34, 3, 43200, -0.08, -0.12, 0.14, 1.7));
    this.clocks.push(this.makeClock(stage, 1.22, -0.42, 0.27, 30, 43200, 0.24, 0.1, -0.08, 3.1));
    const streamSpecs = [
      {
        points: [[-2.72, 0.54], [-2.28, 0.32], [-1.78, 0.44], [-1.46, 0.64]],
        rate: 0.26, color: CYAN, label: 'CLOCK STREAM / ×12', at: [0.055, 0.355] as const,
      },
      {
        points: [[0.62, 0.58], [1.34, 0.64], [2.04, 0.46], [2.72, 0.22]],
        rate: 0.34, color: YELLOW, label: 'CHRONO STREAM / ×30', at: [0.945, 0.255] as const,
      },
      {
        points: [[-2.72, -0.48], [-2.18, -0.30], [-1.72, -0.46], [-1.44, -0.65]],
        rate: 0.47, color: RED, label: 'TICK STREAM / 1 s', at: [0.055, 0.755] as const,
      },
      {
        points: [[0.58, -0.58], [1.32, -0.66], [2.08, -0.53], [2.72, -0.28]],
        rate: 0.61, color: PAPER, label: 'EPOCH STREAM / YEARS', at: [0.945, 0.755] as const,
      },
    ];
    streamSpecs.forEach(spec => {
      const curve = new THREE.CatmullRomCurve3(spec.points.map(([x, y]) => new THREE.Vector3(x, y, 0.015)), false, 'centripetal');
      const track = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(curve.getPoints(120)),
        new THREE.LineDashedMaterial({
          color: spec.color, transparent: true, opacity: 0.2, dashSize: 0.045, gapSize: 0.065,
          blending: THREE.AdditiveBlending, depthWrite: false,
        }),
      );
      track.computeLineDistances();
      stage.root.add(track);
      const packets: TimeStream['packets'] = [];
      for (let i = 0; i < 9; i++) {
        const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({
          color: spec.color, transparent: true, opacity: 0.45,
          blending: THREE.AdditiveBlending, depthWrite: false,
        }));
        mesh.position.z = 0.06;
        stage.root.add(mesh);
        packets.push({ mesh, offset: i / 9, width: 0.07 + (i % 3) * 0.035 });
      }
      const epoch = new THREE.Mesh(new THREE.PlaneGeometry(0.075, 0.075), new THREE.MeshBasicMaterial({
        color: spec.color, transparent: true, opacity: 0.8,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      epoch.rotation.z = Math.PI / 4;
      epoch.position.z = 0.09;
      const streak = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({
        color: spec.color, transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      streak.position.z = 0.075;
      stage.root.add(epoch, streak);
      this.timeStreams.push({ curve, packets, epoch, streak, rate: spec.rate });
      this.stageLabel(stage, spec.label, spec.at[0], spec.at[1], spec.at[0] < 0.5 ? 'left' : 'right', 's04-small');
    });

    stage.root.add(line([new THREE.Vector3(-2.72, -0.72, -0.02), new THREE.Vector3(2.72, -0.72, -0.02)], '#8b9aa7', 0.4));
    for (let i = 0; i <= 16; i++) {
      const x = lerp(-2.72, 2.72, i / 16);
      stage.root.add(line([new THREE.Vector3(x, -0.75, -0.02), new THREE.Vector3(x, -0.69, -0.02)], '#8b9aa7', i % 4 ? 0.2 : 0.55));
    }
    stage.root.add(line([new THREE.Vector3(0, -0.79, 0.01), new THREE.Vector3(0, -0.65, 0.01)], RED, 0.72));
    const arrow = line([new THREE.Vector3(-2.45, -0.72, 0), new THREE.Vector3(-2.72, -0.72, 0), new THREE.Vector3(-2.61, -0.66, 0)], RED, 0.9);
    stage.root.add(arrow);
    this.reversalSweep = new THREE.Mesh(new THREE.PlaneGeometry(0.04, 1.28), new THREE.MeshBasicMaterial({
      color: PAPER, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    this.reversalSweep.position.set(2.72, 0, 0.12);
    this.reversalSweep.visible = false;
    stage.root.add(this.reversalSweep);
    this.epochMarker = new THREE.Mesh(new THREE.PlaneGeometry(0.085, 0.085), new THREE.MeshBasicMaterial({ color: RED }));
    this.epochMarker.rotation.z = Math.PI / 4;
    this.epochMarker.position.set(2.72, -0.72, 0.03);
    stage.root.add(this.epochMarker);
    const streakGeometry = new THREE.PlaneGeometry(1, 1);
    for (let i = 0; i < 10; i++) {
      const streak = new THREE.Mesh(streakGeometry, new THREE.MeshBasicMaterial({
        color: i % 2 ? CYAN : RED, transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      streak.scale.set(0.16 + i * 0.075, 0.007 + i * 0.0015, 1);
      streak.position.set(2.72, -0.72, 0.025);
      streak.visible = false;
      stage.root.add(streak);
      this.epochStreaks.push(streak);
    }
    for (let trail = 0; trail < 6; trail++) {
      const count = 36;
      const values = new Float32Array(count * 3);
      const colors = new Float32Array(count * 3);
      const tint = new THREE.Color(trail % 2 ? CYAN : RED);
      for (let i = 0; i < count; i++) {
        const fade = Math.pow(1 - i / (count - 1), 1.6);
        colors.set([tint.r * fade, tint.g * fade, tint.b * fade], i * 3);
      }
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(values, 3).setUsage(THREE.DynamicDrawUsage));
      geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      const object = new THREE.Line(geometry, new THREE.LineBasicMaterial({
        vertexColors: true, transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      object.frustumCulled = false;
      stage.root.add(object);
      this.epochTrails.push({ object, values, phase: trail * 0.93 });
    }

    this.stageEquation(stage, 't\\mapsto -t,\\qquad \\dfrac{d\\tau}{dt}=-1', 0.05, 0.165, true);
    this.yearReadout = this.place(stage, this.label('', 0.57, 0.205, 's04-year'), 0.57, 0.205, 'center');
    this.reverseReadout = this.place(stage, this.label('', 0.04, 0.46, 's04-readout'), 0.04, 0.46, 'left');
    this.reversalBanner = this.place(stage, this.label('', 0.5, 0.112, 's04-reverse-banner'), 0.5, 0.112, 'center');
    this.stageLabel(stage, '24 H / ×12', 0.23, 0.69, 'center', 's04-small');
    this.stageLabel(stage, '12 H / ×3', 0.80, 0.34, 'center', 's04-small');
    this.stageLabel(stage, 'CHRONO / ×30', 0.80, 0.68, 'center', 's04-small');
    this.stageLabel(stage, 'B.C.', 0.15, 0.825, 'center', 's04-panel s04-red');
    this.stageLabel(stage, 'NO YEAR 0', 0.5, 0.825, 'center', 's04-small');
    this.stageLabel(stage, 'A.D.', 0.85, 0.825, 'center', 's04-panel s04-warm');
  }

  private updateReverse(time: number): void {
    const start = this.timing.lines[4].start;
    const end = this.timing.lines[5].end;
    const elapsed = time - start;
    const rate = (START_YEAR + 1) / Math.max(0.001, this.timing.bc.start - start);
    const virtualYear = START_YEAR - rate * elapsed;
    const bc = virtualYear <= 0;
    const year = bc ? Math.max(1, Math.ceil(-virtualYear)) : Math.max(1, Math.ceil(virtualYear));
    writeText(this.yearReadout, `${String(year).padStart(4, '0')} ${bc ? 'B.C.' : 'A.D.'}`);
    this.yearReadout.style.color = bc ? '#ef6a59' : '#f2eee3';
    const finalYear = START_YEAR - rate * (end - start);
    const progress = clamp((START_YEAR - virtualYear) / Math.max(0.001, START_YEAR - finalYear));
    const eraProgress = bc
      ? clamp(-virtualYear / Math.max(1, -finalYear))
      : clamp(virtualYear / START_YEAR);
    this.epochMarker.position.x = bc ? lerp(0, -2.72, eraProgress) : lerp(2.72, 0, eraProgress);
    const event = Math.exp(-Math.pow((time - this.timing.bc.start) / 0.08, 2));
    const reversalKick = smooth((time - (this.timing.bc.start - 0.32)) / 0.26)
      * (1 - smooth((time - (this.timing.bc.start + 0.04)) / 0.5));
    this.epochMarker.scale.setScalar(1 + event * 1.8);
    this.epochStreaks.forEach((streak, i) => {
      streak.visible = !this.ctx.reducedMotion && progress > 0.001 && progress < 0.999;
      streak.position.x = Math.min(2.72, this.epochMarker.position.x + (i + 1) * 0.04);
      streak.position.y = -0.72 + Math.sin(i * 2.3) * 0.035;
      streak.scale.set(0.16 + i * 0.075 + event * 0.32, 0.007 + i * 0.0015, 1);
      streak.material.opacity = (0.12 + 0.88 * event) * (1 - i / 10) * 0.4 * smooth(progress / 0.025);
    });
    const trailEnergy = this.ctx.reducedMotion ? 0
      : smooth(progress / 0.035) * (1 - smooth((progress - 0.9) / 0.1)) * (0.3 + 0.7 * reversalKick);
    this.epochTrails.forEach((trail, layer) => {
      trail.object.visible = trailEnergy > 0.001;
      if (!trail.object.visible) return;
      const length = Math.max(0.02, 2.72 - this.epochMarker.position.x);
      for (let i = 0; i < trail.values.length / 3; i++) {
        const u = i / (trail.values.length / 3 - 1);
        trail.values[i * 3] = this.epochMarker.position.x + u * length;
        trail.values[i * 3 + 1] = -0.72
          + Math.sin(u * Math.PI * 1.5 + trail.phase + elapsed * 1.8) * (0.035 + event * 0.05) * (1 - u);
        trail.values[i * 3 + 2] = 0.04 + layer * 0.002;
      }
      (trail.object.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
      trail.object.material.opacity = trailEnergy * (0.12 + event * 0.3) * (1 - layer * 0.08);
    });
    const sweepProgress = smooth((time - (this.timing.bc.start - 0.16)) / 0.32);
    this.reversalSweep.visible = !this.ctx.reducedMotion && event > 0.01;
    this.reversalSweep.position.x = lerp(2.72, -2.72, sweepProgress);
    this.reversalSweep.rotation.z = -0.12;
    this.reversalSweep.material.opacity = event * 0.78;
    writeText(this.reversalBanner, bc ? '1 A.D. → 1 B.C. / NO YEAR ZERO' : 'A.D. → B.C. / dτ/dt = −1');
    this.reversalBanner.style.opacity = String(event * 0.96);
    const displayTime = hudTime(time);
    const displayVirtualYear = START_YEAR - rate * (displayTime - start);
    const displayBc = displayVirtualYear <= 0;
    writeText(this.reverseReadout,
      `YEAR VALUE  ${displayVirtualYear >= 0 ? '+' : ''}${displayVirtualYear.toFixed(1)}\ndτ/dt       −1.000\nRATE        ${rate.toFixed(1)} yr/s\nEPOCH       ${displayBc ? 'REVERSED / B.C.' : 'ADVANCING / A.D.'}${Math.abs(virtualYear) < 1 ? '\n1 A.D. → 1 B.C.' : ''}`);

    const tangent = this.streamTangent;
    this.timeStreams.forEach(stream => {
      const flow = elapsed * stream.rate * (0.7 + 0.8 * reversalKick) + event * 0.18;
      stream.packets.forEach(packet => {
        const u = fract(packet.offset - (this.ctx.reducedMotion ? 0 : flow));
        stream.curve.getPoint(u, packet.mesh.position);
        stream.curve.getTangent(u, tangent);
        packet.mesh.rotation.z = Math.atan2(tangent.y, tangent.x);
        packet.mesh.scale.set(packet.width * (1 + event * 1.8), 0.012, 1);
        packet.mesh.material.opacity = this.ctx.reducedMotion ? 0.2 : 0.24 + 0.48 * reversalKick + 0.25 * event;
      });
      const epochU = this.ctx.reducedMotion ? 0.5
        : fract(0.86 - smooth((time - (this.timing.bc.start - 0.35)) / 0.7) * 0.72 + elapsed * stream.rate * 0.08);
      stream.curve.getPoint(epochU, stream.epoch.position);
      stream.curve.getTangent(epochU, tangent);
      stream.epoch.scale.setScalar(1 + event * 1.6);
      stream.epoch.material.opacity = 0.5 + 0.45 * event;
      stream.streak.position.copy(stream.epoch.position);
      stream.streak.position.z = 0.075;
      stream.streak.rotation.z = Math.atan2(tangent.y, tangent.x);
      stream.streak.scale.set(0.12 + event * 0.95, 0.016, 1);
      stream.streak.material.opacity = this.ctx.reducedMotion ? 0 : 0.05 + 0.88 * event;
      stream.streak.visible = !this.ctx.reducedMotion;
    });

    this.clocks.forEach(clock => {
      const depthDrift = this.ctx.reducedMotion ? 0 : Math.sin(elapsed * 0.22 + clock.phase) * 0.014;
      clock.root.rotation.set(clock.tilt.x + depthDrift, clock.tilt.y + depthDrift * 0.7, 0);
      const seconds = -elapsed * clock.rate;
      const tickPeriod = clock.rate > 6 ? 5 : 1;
      const tickRaw = Math.abs(seconds) / tickPeriod;
      const tickIndex = Math.floor(tickRaw);
      const tickPhase = fract(tickRaw);
      const tick = this.ctx.reducedMotion ? 0 : Math.exp(-Math.pow(tickPhase / 0.09, 2));
      clock.hands.forEach((hand, i) => {
        const period = i === 0 ? clock.hourPeriod : i === 1 ? 3600 : 60;
        const base = -(seconds / period) * TAU;
        const tickDirection = tickIndex % 2 === 0 ? -1 : 1;
        hand.rotation.z = base + (this.ctx.reducedMotion ? 0 : tickDirection * (1 - tick) * 0.012 * (i === 2 ? 0.65 : 1));
      });
      clock.secondTrail.visible = !this.ctx.reducedMotion;
      if (clock.secondTrail.visible) {
        const secondAngle = clock.hands[2].rotation.z;
        for (let i = 0; i < clock.trailValues.length / 3; i++) {
          const angle = secondAngle + i * 0.026;
          clock.trailValues[i * 3] = -Math.sin(angle) * clock.radius * 0.8;
          clock.trailValues[i * 3 + 1] = Math.cos(angle) * clock.radius * 0.8;
          clock.trailValues[i * 3 + 2] = 0.112;
        }
        (clock.secondTrail.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
        clock.secondTrail.material.opacity = (0.05 + 0.28 * tick) * (0.6 + 0.4 * event);
      }
      clock.tickPulse.material.opacity = 0.04 + 0.44 * tick + 0.3 * event;
      clock.tickPulse.scale.setScalar(1 + 0.08 * (1 - tick) + 0.18 * event);
      const displaySeconds = -(displayTime - start) * clock.rate;
      const wrapped = ((displaySeconds % 86400) + 86400) % 86400;
      const hours = Math.floor(wrapped / 3600);
      const minutes = Math.floor(wrapped % 3600 / 60);
      const secs = Math.floor(wrapped % 60);
      writeText(clock.live, clock.hourPeriod === 86400
        ? `−${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}:${String(secs).padStart(2, '0')}`
        : `−${String(Math.floor(Math.abs(displaySeconds) / 60)).padStart(2, '0')}:${String(Math.floor(Math.abs(displaySeconds) % 60)).padStart(2, '0')}`);
      clock.live.style.color = bc ? '#ef6a59' : '#d9e3e8';
    });
  }

  private orbitalPosition(phase: number, radius: number, target: THREE.Vector3): THREE.Vector3 {
    return target.set(Math.cos(phase) * radius, Math.sin(phase) * radius, 0).applyQuaternion(this.orbitalPlane);
  }

  private separationAt(time: number): number {
    const remaining = Math.max(0, this.timing.merger.start - time);
    return 2.45 * Math.pow(remaining / this.binaryDuration, 0.25);
  }

  private phaseAt(time: number): number {
    const ratio = Math.max(0, (this.timing.merger.start - time) / this.binaryDuration);
    return Math.PI + Math.PI * GW_FREQ_SCALE * this.binaryDuration * 1.6 * (1 - Math.pow(ratio, 0.625));
  }

  private buildInspiral(): void {
    const stage = this.newStage('inspiral');
    stage.root.add(this.binaryRoot);
    this.binaryStart = this.timing.lines[6].start;
    this.binaryDuration = Math.max(0.001, this.timing.merger.start - this.binaryStart);
    const colors = ['#ffb347', '#79baff'];
    const masses = [3, 2];
    masses.forEach((mass, i) => {
      const root = new THREE.Group();
      root.quaternion.copy(this.orbitalPlane);
      const sphere = new THREE.Mesh(new THREE.SphereGeometry(0.17, 48, 32), new THREE.MeshPhysicalMaterial({
        color: i ? '#07111e' : '#180d07', emissive: colors[i], emissiveIntensity: 0.72,
        metalness: 0.28, roughness: 0.24, clearcoat: 1, clearcoatRoughness: 0.16,
      }));
      root.add(sphere);
      const disk = new THREE.Mesh(new THREE.RingGeometry(0.105, 0.29, 128, 8), new THREE.ShaderMaterial({
        uniforms: { uTime: { value: 0 }, uColor: { value: new THREE.Color(colors[i]) } },
        vertexShader: `varying vec2 vLocal;void main(){vLocal=position.xy;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
        fragmentShader: `
          uniform float uTime;uniform vec3 uColor;varying vec2 vLocal;
          void main(){
            float r=length(vLocal);float a=atan(vLocal.y,vLocal.x);
            float radial=smoothstep(.105,.14,r)*(1.-smoothstep(.22,.29,r));
            float bands=.58+.42*sin(r*155.-uTime*8.+a*2.);
            float doppler=.72+.28*cos(a);
            gl_FragColor=vec4(uColor*(1.1+bands*.8)*doppler,radial*(.5+bands*.5));
          }`,
        transparent: true,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }));
      root.add(disk);
      const halo = new THREE.Mesh(new THREE.PlaneGeometry(0.92, 0.92), new THREE.ShaderMaterial({
        uniforms: { uColor: { value: new THREE.Color(colors[i]) }, uStrength: { value: 0.7 } },
        vertexShader: `varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
        fragmentShader: `
          uniform vec3 uColor;uniform float uStrength;varying vec2 vUv;
          void main(){vec2 p=(vUv-.5)*2.;float r=length(p);float a=atan(p.y,p.x);
            float glow=exp(-r*6.5)*(1.-smoothstep(.25,.5,r));
            float rays=pow(abs(cos(a*2.)),18.)*exp(-r*9.)*.12;
            gl_FragColor=vec4(uColor*(glow+rays)*uStrength,(glow+rays)*.72);}`,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }));
      root.add(halo);
      root.add(new THREE.Mesh(new THREE.TorusGeometry(0.215, 0.0045, 6, 128), new THREE.MeshBasicMaterial({
        color: colors[i], transparent: true, opacity: 0.65, blending: THREE.AdditiveBlending,
      })));
      const light = new THREE.PointLight(colors[i], 4, 2.4, 2);
      root.add(light);
      root.scale.setScalar(Math.cbrt(mass / 3));
      this.binaryRoot.add(root);
      this.bodies.push({ root, sphere, disk, halo, mass });
    });

    const trailCount = 480;
    masses.forEach((mass, bodyIndex) => {
      const positions = new Float32Array(trailCount * 3);
      for (let i = 0; i < trailCount; i++) {
        const u = i / (trailCount - 1);
        const time = lerp(this.binaryStart, this.timing.merger.start - 0.0001, u);
        const separation = this.separationAt(time);
        const phase = this.phaseAt(time) + (bodyIndex ? 0 : Math.PI);
        const radius = separation * (bodyIndex ? 3 : 2) / 5;
        this.orbitalPosition(phase, radius, this.orbitalScratch);
        positions.set([this.orbitalScratch.x, this.orbitalScratch.y, this.orbitalScratch.z - 0.04], i * 3);
      }
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      const trail = new THREE.Line(geometry, new THREE.LineBasicMaterial({
        color: colors[bodyIndex], transparent: true, opacity: 0.46,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      this.binaryRoot.add(trail);
      this.binaryTrails.push(trail);
    });

    for (let i = 0; i < 18; i++) {
      const emitted = this.binaryStart + (i + 0.35) / 14 * this.binaryDuration;
      const ring = gwQuadrupoleRing(i % 2 ? CYAN : YELLOW);
      ring.position.z = -0.08;
      ring.visible = false;
      this.binaryRoot.add(ring);
      this.waveRings.push({
        mesh: ring, emitted, phase: this.phaseAt(emitted), orientation: this.orbitalPlane.clone(), spin: i % 2 ? -0.4 : 0.4,
      });
    }
    for (let i = 0; i < 6; i++) {
      const emitted = this.binaryStart + (i + 0.65) / 6 * this.binaryDuration;
      const ring = gwQuadrupoleRing(i % 2 ? PAPER : CYAN);
      ring.position.z = 0.02;
      ring.renderOrder = 31;
      ring.visible = false;
      this.binaryRoot.add(ring);
      const orientation = this.orbitalPlane.clone()
        .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(
          0.022 * Math.sin(i * 1.7), 0.018 * Math.cos(i * 1.3), 0.03 * Math.sin(i * 0.9),
        )));
      this.gwEchoes.push({ mesh: ring, emitted, phase: this.phaseAt(emitted), orientation, spin: i % 2 ? -0.55 : 0.55 });
    }
    for (let i = 0; i < 4; i++) {
      const ring = gwQuadrupoleRing(i % 2 ? PAPER : CYAN);
      ring.position.z = 0;
      ring.visible = false;
      this.binaryRoot.add(ring);
      this.ringdownRings.push({
        mesh: ring,
        emitted: this.timing.merger.start + i * 0.11,
        phase: this.phaseAt(this.timing.merger.start) + i * 0.4,
        orientation: this.orbitalPlane.clone(),
        spin: i % 2 ? -0.32 : 0.32,
      });
    }
    const random = mulberry32(0x2404);
    const dust: number[] = [];
    for (let i = 0; i < 760; i++) {
      const radius = 2.8 + random() * 5;
      const angle = random() * TAU;
      dust.push(Math.cos(angle) * radius, Math.sin(angle) * radius, -2 - random() * 5);
    }
    const dustGeometry = new THREE.BufferGeometry();
    dustGeometry.setAttribute('position', new THREE.Float32BufferAttribute(dust, 3));
    this.binaryRoot.add(new THREE.Points(dustGeometry, new THREE.PointsMaterial({
      color: '#a6bed4', size: 0.018, transparent: true, opacity: 0.34, depthWrite: false,
    })));

    this.binaryFlash = new THREE.Mesh(new THREE.PlaneGeometry(4.5, 4.5), new THREE.ShaderMaterial({
      uniforms: { uFlash: { value: 0 }, uChromatic: { value: 0 } },
      vertexShader: `varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader: `
        uniform float uFlash;uniform float uChromatic;varying vec2 vUv;
        void main(){vec2 p=(vUv-.5)*2.;float r=length(p);float a=atan(p.y,p.x);
          float core=exp(-r*r*760.);float halo=exp(-r*13.)*.52;
          float horizontal=exp(-abs(p.y)*150.)*exp(-abs(p.x)*5.5);
          float vertical=exp(-abs(p.x)*170.)*exp(-abs(p.y)*6.5);
          float rays=pow(abs(cos(a*3.)),24.)*exp(-r*12.)*.24;
          float fringe=.5+.5*sin(a*9.+r*18.);
          vec3 chroma=mix(vec3(1.,.08,.02),vec3(.02,.62,1.),fringe)*rays*uChromatic;
          float energy=(core+halo+horizontal+vertical+rays)*uFlash;
          vec3 color=mix(vec3(1.,.63,.24),vec3(1.),core+halo)*energy+chroma*.65;
          gl_FragColor=vec4(color,clamp(energy+chroma.r*.65,0.,1.));}`,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      depthTest: false,
    }));
    this.binaryFlash.position.set(0, 0, 0.8);
    this.binaryFlash.visible = false;
    this.binaryRoot.add(this.binaryFlash);
    this.whiteout = new THREE.Mesh(new THREE.PlaneGeometry(14, 9), new THREE.ShaderMaterial({
      uniforms: { uWhiteout: { value: 0 }, uChromatic: { value: 0 }, uAge: { value: 0 } },
      vertexShader: `varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader: `
        uniform float uWhiteout;uniform float uChromatic;uniform float uAge;varying vec2 vUv;
        void main(){vec2 p=(vUv-.5)*2.;float r=length(p);float a=atan(p.y,p.x);
          float rays=pow(abs(sin(a*11.+uAge*7.)),22.)*exp(-r*5.);
          float split=.5+.5*sin((p.x+p.y)*90.-uAge*38.);
          vec3 fringe=mix(vec3(1.,.06,.02),vec3(.02,.52,1.),split);
          float rad=exp(-r*r*1.45);
          vec3 flashCol=mix(vec3(1.,.86,.62),vec3(1.),rad);
          vec3 color=mix(fringe*(.28+rays*.9),flashCol,clamp(uWhiteout*1.35,0.,1.));
          float alpha=clamp(uWhiteout*(.36+.50*rad)+uChromatic*(.055+rays*.24),0.,.86);
          gl_FragColor=vec4(color,alpha);}`,
      transparent: true,
      blending: THREE.NormalBlending,
      depthWrite: false,
      depthTest: false,
      toneMapped: false,
    }));
    this.whiteout.position.set(0, 0, 0);
    this.whiteout.renderOrder = 30;
    this.whiteout.visible = false;
    this.binaryRoot.add(this.whiteout);
    this.mergerLight = new THREE.PointLight('#fff1cf', 0, 24, 2);
    this.binaryRoot.add(this.mergerLight);
    this.remnant = new THREE.Mesh(new THREE.RingGeometry(0.965, 1, 180), new THREE.MeshBasicMaterial({
      color: '#fff0c9', transparent: true, opacity: 0, side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    this.remnant.position.z = 0.5;
    this.remnant.visible = false;
    this.binaryRoot.add(this.remnant);
    this.remnantDisk = new THREE.Mesh(new THREE.PlaneGeometry(1.6, 1.6), new THREE.ShaderMaterial({
      uniforms: { uAge: { value: 0 }, uEnergy: { value: 0 } },
      vertexShader: `varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader: `
        uniform float uAge;uniform float uEnergy;varying vec2 vUv;
        void main(){
          vec2 p=(vUv-.5)*2.;float r=length(p);float a=atan(p.y,p.x);
          float disk=smoothstep(.12,.2,r)*(1.-smoothstep(.42,.58,r));
          float ripple=.5+.5*sin(r*26.-uAge*10.);
          float quad=.5+.5*cos(a*2.+uAge*1.2);
          float hot=pow(ripple,3.)*(.35+.65*quad);
          vec3 color=mix(vec3(.12,.42,1.),vec3(1.,.72,.25),hot);
          float alpha=disk*(.15+hot*.7)*uEnergy;
          gl_FragColor=vec4(color*(.8+hot*1.2),alpha);
        }`,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      depthTest: false,
    }));
    this.remnantDisk.position.z = 0.42;
    this.remnantDisk.visible = false;
    this.binaryRoot.add(this.remnantDisk);
    const jetGeometry = new THREE.ConeGeometry(0.065, 1, 20, 1, true);
    for (let i = 0; i < 2; i++) {
      const jet = new THREE.Mesh(jetGeometry, new THREE.MeshBasicMaterial({
        color: i ? CYAN : YELLOW, transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
      }));
      jet.rotation.z = i ? 0 : Math.PI;
      jet.position.z = 0.4;
      jet.visible = false;
      this.binaryRoot.add(jet);
      this.mergerJets.push(jet);
    }
    this.strainTrace = this.makeTrace(stage, CYAN, -2.55, 0.15, -0.79, 0.14, 280);

    this.stageEquation(stage, 'a(t)=a_0\\left(\\dfrac{t_c-t}{T_0}\\right)^{1/4}', 0.05, 0.155, true, 'left');
    this.stageEquation(stage, 'f_{\\mathrm{GW}}(t)=f_0\\left(\\dfrac{t_c-t}{T_0}\\right)^{-3/8}', 0.84, 0.155, true, 'right');
    this.stageLabel(stage, 'CIRCULAR BINARY · m₁ : m₂ = 3 : 2 · f_GW = Ω / π', 0.05, 0.325, 'left', 's04-small');
    this.stageLabel(stage, 'h₊ / h₀ = (a₀ / a) cos 2Φ', 0.05, 0.765, 'left', 's04-small s04-cold');
    this.stageLabel(stage, 'QUADRUPOLE STRAIN / TIME →', 0.05, 0.815, 'left', 's04-small');
    this.stageLabel(stage, 'MERGER / FLASH · GW RIPPLE · RINGDOWN', 0.91, 0.56, 'right', 's04-small s04-warm');
    this.binaryReadout = this.place(stage, this.label('', 0.91, 0.33, 's04-readout'), 0.91, 0.33, 'right');
  }

  private updateInspiral(time: number): void {
    const remaining = Math.max(0, this.timing.merger.start - time);
    const ratio = remaining / this.binaryDuration;
    const separation = this.separationAt(time);
    const phase = this.phaseAt(time);
    const delta = time - this.timing.merger.start;
    const collision = delta >= 0;
    this.bodies.forEach((body, i) => {
      const radius = separation * (i ? 3 : 2) / 5;
      this.orbitalPosition(phase + (i ? 0 : Math.PI), radius, body.root.position);
      const shrink = collision ? Math.max(0, 1 - delta / 0.085) : 1;
      body.root.visible = shrink > 0.001;
      body.root.scale.setScalar(Math.cbrt(body.mass / 3) * shrink);
      body.sphere.rotation.y = this.ctx.reducedMotion ? 0 : time * 0.7 * (i ? -1 : 1);
      body.disk.rotation.z = -phase;
      body.disk.material.uniforms.uTime.value = this.ctx.reducedMotion ? 0 : time;
      body.halo.quaternion.copy(body.root.quaternion).invert().multiply(this.camera.quaternion);
      body.halo.material.uniforms.uStrength.value = remaining > 0 ? 0.55 + 0.5 * Math.pow(ratio, -0.18) : 0.5;
    });
    const progress = clamp((time - this.binaryStart) / this.binaryDuration);
    const snap = collision ? Math.exp(-Math.pow(delta / 0.022, 2)) : 0;
    const shock = collision ? Math.exp(-Math.pow((delta - 0.052) / 0.032, 2)) : 0;
    const white = collision && !this.ctx.reducedMotion ? Math.exp(-Math.pow((delta - 0.108) / 0.034, 2)) : 0;
    const chromatic = collision && !this.ctx.reducedMotion ? Math.exp(-Math.pow((delta - 0.07) / 0.075, 2)) : 0;
    // Lift the ring contrast while the merger whiteout fills the frame so the GW bands stay legible.
    const ringLift = 1 + 2.8 * white;
    this.binaryTrails.forEach(trail => {
      trail.geometry.setDrawRange(0, Math.max(2, Math.floor(progress * 479) + 1));
      trail.material.opacity = 0.6 * (1 - smooth((time - this.timing.merger.start + 0.04) / 0.34));
      trail.visible = trail.material.opacity > 0.002;
    });
    this.waveRings.forEach(ring => {
      const age = time - ring.emitted;
      ring.mesh.visible = age >= 0 && age < 4;
      if (!ring.mesh.visible) return;
      const radius = 0.08 + age * 0.92;
      ring.mesh.scale.setScalar(radius);
      ring.mesh.quaternion.copy(ring.orientation);
      ring.mesh.rotateZ(ring.phase + (this.ctx.reducedMotion ? 0 : age * ring.spin));
      ring.mesh.material.opacity = Math.min(1, 0.24 * Math.exp(-age * 1.35) * (0.5 + 0.5 * Math.exp(-age * 4)) * ringLift);
    });
    this.gwEchoes.forEach((ring, i) => {
      const age = time - ring.emitted;
      ring.mesh.visible = !this.ctx.reducedMotion && age >= 0 && age < 2.2;
      if (!ring.mesh.visible) return;
      const radius = 0.1 + age * (0.86 + i * 0.025);
      ring.mesh.scale.setScalar(radius);
      ring.mesh.quaternion.copy(ring.orientation);
      ring.mesh.rotateZ(ring.phase + (this.ctx.reducedMotion ? 0 : age * ring.spin));
      ring.mesh.material.opacity = Math.min(1, 0.16 * Math.exp(-age * 0.85) * (1 - smooth((age - 1.6) / 0.6)) * ringLift);
    });
    this.ringdownRings.forEach(ring => {
      const age = time - ring.emitted;
      ring.mesh.visible = collision && age >= 0 && age < 2.2;
      if (!ring.mesh.visible) return;
      const radius = 0.1 + age * (this.ctx.reducedMotion ? 0.55 : 1.15);
      ring.mesh.scale.setScalar(radius);
      ring.mesh.quaternion.copy(ring.orientation);
      ring.mesh.rotateZ(ring.phase + (this.ctx.reducedMotion ? 0 : age * ring.spin));
      ring.mesh.material.opacity = Math.min(1, 0.42 * Math.exp(-age * 1.8) * ringLift);
    });

    const flash = this.ctx.reducedMotion ? snap * 0.45 : snap + shock * 0.34 + white * 0.3;
    const afterglow = collision ? Math.exp(-delta / 0.32) : 0;
    this.binaryFlash.visible = flash > 0.001 || chromatic > 0.001;
    this.binaryFlash.material.uniforms.uFlash.value = flash;
    this.binaryFlash.material.uniforms.uChromatic.value = chromatic;
    this.binaryFlash.scale.setScalar(1 + shock * 0.16 + white * 0.22);
    this.binaryFlash.quaternion.copy(this.camera.quaternion);
    this.whiteout.visible = white > 0.001 || chromatic > 0.001;
    this.whiteout.material.uniforms.uWhiteout.value = white;
    this.whiteout.material.uniforms.uChromatic.value = chromatic;
    this.whiteout.material.uniforms.uAge.value = Math.max(0, delta);
    this.whiteout.quaternion.copy(this.camera.quaternion);
    this.mergerLight.intensity = 180 * snap + 120 * shock + 280 * white + 24 * afterglow;

    this.remnant.visible = collision;
    this.remnantDisk.visible = collision;
    if (collision) {
      this.remnant.scale.setScalar(0.08 + delta * 0.92);
      this.remnant.material.opacity = 0.72 * Math.exp(-delta * 2.7) + 0.2 * shock;
      this.remnant.quaternion.copy(this.camera.quaternion);
      this.remnantDisk.scale.setScalar(0.16 + Math.min(1.25, delta * 1.4));
      this.remnantDisk.quaternion.copy(this.camera.quaternion);
      this.remnantDisk.material.uniforms.uAge.value = this.ctx.reducedMotion ? 0 : delta;
      this.remnantDisk.material.uniforms.uEnergy.value = 0.85 * Math.exp(-delta * 2.6) + 0.12 * shock;
    }
    this.mergerJets.forEach((jet, i) => {
      const age = delta - 0.035;
      jet.visible = collision && age >= 0 && age < 0.9;
      if (!jet.visible) return;
      const length = 0.12 + 0.95 * smooth(age / 0.28);
      jet.scale.set(1, length, 1);
      jet.position.y = (i ? 1 : -1) * (0.12 + length * 0.5);
      jet.material.opacity = (this.ctx.reducedMotion ? 0.1 : 0.38) * Math.exp(-age * 3.2)
        * (1 - smooth((age - 0.52) / 0.38));
    });

    for (let i = 0; i < this.strainTrace.count; i++) {
      const u = i / (this.strainTrace.count - 1);
      const sampleTime = time - (1 - u) * 1.65;
      const post = Math.max(0, sampleTime - this.timing.merger.start);
      const sampleRatio = Math.max(0.018, (this.timing.merger.start - sampleTime) / this.binaryDuration);
      const amplitude = post > 0
        ? 2.8 * Math.exp(-post * 8.5)
        : Math.min(2.8, Math.pow(1 / sampleRatio, 0.25));
      const strain = Math.cos(2 * (this.phaseAt(sampleTime) + post * 14)) * amplitude;
      this.strainTrace.values[i * 3 + 1] = this.strainTrace.baseY + strain * this.strainTrace.scaleY;
      this.strainTrace.values[i * 3 + 2] = 0.045 + strain * 0.035;
    }
    (this.strainTrace.object.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    const displayTime = hudTime(time);
    const displayRemaining = Math.max(0, this.timing.merger.start - displayTime);
    const displayRatio = displayRemaining / this.binaryDuration;
    const displayPhase = this.phaseAt(displayTime);
    const displayDelta = displayTime - this.timing.merger.start;
    const displayAmplitude = displayDelta >= 0
      ? 2.8 * Math.exp(-displayDelta * 8.5)
      : Math.min(2.8, Math.pow(1 / Math.max(0.0001, displayRatio), 0.25));
    const displayStrain = Math.cos(2 * (displayPhase + Math.max(0, displayDelta) * 14)) * displayAmplitude;
    const mode = displayDelta < 0.052 ? 'COALESCENCE / FLASH' : displayDelta < 0.15 ? 'GW RIPPLE' : 'RINGDOWN';
    writeText(this.binaryReadout, displayRemaining > 0
      ? `t_c − t   ${displayRemaining.toFixed(3)} s\na / a₀    ${Math.pow(displayRatio, 0.25).toFixed(4)}\nf / f₀    ${Math.pow(displayRatio, -0.375).toFixed(3)}\nf_GW      ${(GW_FREQ_SCALE * Math.pow(displayRatio, -0.375)).toFixed(3)} Hz\nΦ / π     ${(displayPhase / Math.PI).toFixed(3)}\nh / h₀    ${displayStrain >= 0 ? '+' : ''}${displayStrain.toFixed(3)}`
      : `t_c − t   0.000 s\na / a₀    → 0\nf / f₀    → ∞\nf_RD      2.228 Hz\nh / h₀    ${displayStrain >= 0 ? '+' : ''}${displayStrain.toFixed(3)}\n${mode}`);
    this.binaryReadout.style.color = delta >= 0 ? '#f0ca70' : '#d9e3e8';
  }

  override dispose(): void {
    this.motionParticles?.dispose();
    super.dispose();
  }
}

export const s04: SceneModule = {
  id: 'S04',
  title: 'ELECTRICITY AND TIME',
  create: () => new ElectricityScene(),
};

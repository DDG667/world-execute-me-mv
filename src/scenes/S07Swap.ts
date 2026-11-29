import * as THREE from 'three';
import { BaseScene, circlePoints, line } from './BaseScene';
import { DepthGrid, HoloFrame, OrbitalRig } from './DepthKit';
import { MotionHud, ParticleField } from './MotionKit';
import type { SceneContext, SceneModule } from '../core/types';
import type { LyricCue, SectionCue } from '../timeline/types';

const TAU = Math.PI * 2;
const SUPER_TUBE_SIDES = 10;
const MORPH_GHOST_DELAYS = [.84, .56, .28, .12] as const;
const SUPER_KEYS: readonly [number, number][] = [
  [0, 2 / 3], [.12, 2 / 3], [.29, 1], [.39, 1], [.56, 2],
  [.66, 2], [.81, 4], [.88, 4], [.96, 8], [1, 8],
];
const SUPER_NAMES: readonly [number, string][] = [
  [2 / 3, 'ASTROID'], [1, 'DIAMOND'], [2, 'CIRCLE'], [4, 'SQUIRCLE'], [8, 'NEAR-SQUARE'],
];
const BEAT_STRIP_SAMPLES = 192;
const BEAT_STRIP_HALF_WIDTH = 1.14;
const BEAT_STRIP_SPAN = .45;
const SPARK_COUNT = 44;
const SPARK_PER_FLIP = 30;
const CURVATURE_COMB_SEGMENTS = 96;
const MORPH_LOG_MIN = Math.log2(2 / 3);
const MORPH_LOG_SPAN = Math.log2(8) - MORPH_LOG_MIN;
const F_BYTE = 0x46;
const M_BYTE = 0x4d;
const XOR_BYTE = F_BYTE ^ M_BYTE;
const FLIP_BITS = [0, 1, 3] as const;
const XOR_SOURCE_END = .42;
const XOR_OUTPUT_START = .32;
const XOR_COMMIT = .82;
const XOR_FLIP_START = .6;
const MASK_EXTENT = 1.6;
const MOIRE_WIDTH = 3.0;
const MOIRE_HEIGHT = 1.55;
const SUPER_BASE_SCALE = .84;
const PAPER = '#f2eee3';
const RED = '#e34b3f';
const YELLOW = '#e8b930';
const BLUE = '#2d68c4';
const CYAN = '#77d9e8';
const FORM_GHOST_COLORS = [CYAN, YELLOW, PAPER, BLUE, RED] as const;
const STAGE_SCALES = [.60, .54, .58, .62];
const STAGE_X = [0, .06, -.045, .035];
const STAGE_Y = [-.04, -.005, -.02, -.025];
const STAGE_CONTENT_Y = [-.08, -.02, -.03, -.02];
const STAGE_TILT = [0, -.018, .014, -.01];
const STAGE_Z = [0, -.06, .1, -.04];
const STAGE_GLYPHS = ['⊕', 'θ₂₄', 'σ₁', 'I(n)'];
const STAGE_CHANGES = ['IDENTITY', 'IDENTITY → TIME', 'TIME → ROLE', 'ROLE → FORM'];
const STAGE_MOVE_NAMES = ['BIT-WIPE', 'COVER-SPLIT', 'BRAID-SWEEP', 'FORM-IRIS'];
const STAGE_MOVES = [
  { x: 0, y: -.04, z: -.34, pitch: .025, yaw: -.04, roll: -.018 },
  { x: .34, y: .16, z: -.72, pitch: .06, yaw: -.1, roll: .07 },
  { x: -.3, y: -.15, z: .34, pitch: -.05, yaw: .085, roll: -.065 },
  { x: .12, y: .28, z: -.58, pitch: .04, yaw: -.06, roll: .045 },
] as const;
const STAGE_MASK_AXES: [number, number][] = [[1, .18], [.18, 1], [.76, -.65], [.82, .57]];
// One shared boundary per hand-off: the outgoing stage stays on the far side
// of the same edge that reveals the incoming stage, so the two never stack.
const TRANSITION_MASKS: readonly { kind: number; axis: readonly [number, number] }[] = [
  { kind: 0, axis: [1, .18] },
  { kind: 0, axis: [.72, .69] },
  { kind: 0, axis: [.76, -.65] },
  { kind: 3, axis: [1, 0] },
];
const TRANSITION_LEAD = .42;
const TRANSITION_TAIL = .62;
const TRANSITION_DURATION = TRANSITION_LEAD + TRANSITION_TAIL;
const CAMERA_X = [0, .13, -.11, .075];
const CAMERA_Y = [0, .045, -.035, .05];
const CAMERA_Z = [8, 7.86, 8.12, 7.94];
const CAMERA_LOOK_Z = [0, .035, -.045, .02];
const CAMERA_ROLL = [0, .012, -.01, .008];
const CAMERA_ZOOM = [1, 1.025, .985, 1.04];
const CAMERA_ARCS = [
  { x: 0, y: 0, z: 0, dolly: 0, roll: 0 },
  { x: .24, y: .1, z: -.12, dolly: .46, roll: .018 },
  { x: -.28, y: -.13, z: .16, dolly: -.34, roll: -.022 },
  { x: .17, y: .19, z: -.08, dolly: .58, roll: .014 },
] as const;
const SILENT_AUDIO: SceneContext['audio'] = {
  rms: 0, bass: 0, mid: 0, treble: 0, onset: 0, beatPhase: 0, bands: [],
};

const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
const fract = (v: number) => v - Math.floor(v);
const smooth = (v: number) => {
  const x = clamp01(v);
  return x * x * (3 - 2 * x);
};
const smoother = (v: number) => {
  const x = clamp01(v);
  return x * x * x * (x * (x * 6 - 15) + 10);
};
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const binary8 = (v: number) => v.toString(2).padStart(8, '0');
const hex2 = (v: number) => `0x${v.toString(16).toUpperCase().padStart(2, '0')}`;
const positiveDegrees = (radians: number) => ((radians * 180 / Math.PI) % 360 + 360) % 360;
const LANCZOS_COEFFICIENTS = [
  .99999999999980993, 676.5203681218851, -1259.1392167224028,
  771.32342877765313, -176.61502916214059, 12.507343278686905,
  -.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
] as const;
/** Lanczos approximation; only used for the exact superellipse area readout. */
const gamma = (z: number): number => {
  if (z < .5) return Math.PI / (Math.sin(Math.PI * z) * gamma(1 - z));
  const x = z - 1;
  let sum = LANCZOS_COEFFICIENTS[0];
  for (let i = 1; i < LANCZOS_COEFFICIENTS.length; i++) sum += LANCZOS_COEFFICIENTS[i] / (x + i);
  const t = x + 7.5;
  return Math.sqrt(TAU) * Math.pow(t, x + .5) * Math.exp(-t) * sum;
};
const superKeyRailU = (n: number) => clamp01((Math.log2(Math.max(1e-6, n)) - MORPH_LOG_MIN) / MORPH_LOG_SPAN);
const nearestSuperKeyIndex = (n: number) => {
  let nearest = 0;
  let distance = Infinity;
  SUPER_NAMES.forEach(([keyN], index) => {
    const next = Math.abs(n - keyN);
    if (next < distance) {
      distance = next;
      nearest = index;
    }
  });
  return nearest;
};
const superellipseName = (n: number) => {
  const nearest = SUPER_NAMES.reduce((best, item) => Math.abs(item[0] - n) < Math.abs(best[0] - n) ? item : best);
  if (Math.abs(nearest[0] - n) < .025) return nearest[1];
  const upperIndex = SUPER_NAMES.findIndex(item => item[0] > n);
  if (upperIndex < 0) return SUPER_NAMES[SUPER_NAMES.length - 1][1];
  if (upperIndex === 0) return SUPER_NAMES[0][1];
  const lower = SUPER_NAMES[upperIndex - 1];
  const upper = SUPER_NAMES[upperIndex];
  return `${lower[1]} → ${upper[1]}`;
};
const setText = (element: HTMLElement, text: string) => {
  if (element.textContent !== text) element.textContent = text;
};

class ClockHelixCurve extends THREE.Curve<THREE.Vector3> {
  constructor(
    private readonly center: THREE.Vector3,
    private readonly radius: number,
    private readonly height: number,
    private readonly start = 0,
    private readonly end = 1,
  ) {
    super();
  }

  override getPoint(t: number, target = new THREE.Vector3()): THREE.Vector3 {
    const u = lerp(this.start, this.end, clamp01(t));
    const angle = u * TAU;
    return target.set(
      this.center.x + this.radius * Math.cos(angle),
      this.center.y + (u - .5) * this.height,
      this.center.z + this.radius * Math.sin(angle),
    );
  }
}

interface Timing {
  start: number;
  end: number;
}

interface StageMask {
  edge: { value: number };
  enabled: { value: number };
  kind: { value: number };
  axis: { value: THREE.Vector2 };
  invert: { value: number };
}

interface Stage {
  index: number;
  root: THREE.Group;
  overlayRoot: HTMLElement;
  mask: StageMask;
  materials: THREE.Material[];
}

interface StageTransition {
  from: number;
  to: number;
  raw: number;
  progress: number;
  maskKind: number;
  maskAxis: THREE.Vector2;
  maskEdge: number;
  maskSlope: number;
}

interface FlipEvent {
  bit: number;
  start: number;
  duration: number;
  color: THREE.ColorRepresentation;
}

// Role exchange choreography. Card 0 (red F, left) leads; card 1 (blue M,
// right) answers a beat later. They cross on opposite depth/height arcs, flip
// near the end of travel and overshoot the destination slot before settling.
const IDENTITY_HOME_X = 1.03;
const IDENTITY_HOME_Y = .22;
const IDENTITY_TRAIL_DELAY = .085;
const IDENTITY_TRAIL_COUNT = 2;
const IDENTITY_BRIDGE_SEGMENTS = 40;
// The role move fills the first two thirds of its cue window; the remaining
// beat is a held, clearly readable "roles exchanged" state before the wipe.
const IDENTITY_CHOREO_SPAN = .68;

interface IdentityPose {
  x: number; y: number; z: number;
  rx: number; ry: number; rz: number;
  scale: number;
  arc: number;
  flip: number;
}

const SWAP_POSE: IdentityPose = { x: 0, y: 0, z: 0, rx: 0, ry: 0, rz: 0, scale: 1, arc: 0, flip: 0 };
const SWAP_GHOST_POSE: IdentityPose = { x: 0, y: 0, z: 0, rx: 0, ry: 0, rz: 0, scale: 1, arc: 0, flip: 0 };

/** Deterministic 0–1 pose of role card `i` during the identity hand-off. */
const identityPose = (i: number, u: number, out: IdentityPose): IdentityPose => {
  const lead = i === 0;
  const dir = lead ? 1 : -1;
  const begin = lead ? .06 : .13;
  const span = lead ? .84 : .81;
  const v = clamp01((clamp01(u) - begin) / span);
  const travel = smoother(v);
  const arc = Math.sin(Math.PI * travel);
  // Anticipation: a short pull away from the destination before the launch.
  const launch = smooth(clamp01(u / .12));
  const anti = Math.sin(Math.PI * clamp01(u / .16)) * (1 - launch) * (lead ? 1 : .72);
  // Overshoot past the far slot, then settle back onto it.
  const overshoot = Math.sin(Math.PI * clamp01((v - .74) / .26));
  out.x = -dir * IDENTITY_HOME_X + dir * (IDENTITY_HOME_X * 2 * travel)
    - dir * .052 * anti + dir * .062 * overshoot;
  // Both cards rise and shrink a little through the pass, which lifts their
  // bottom edges clear of the 0x00 bit register and reads as a depth move.
  const lift = .13 * arc;
  out.y = IDENTITY_HOME_Y + lift + (lead ? .11 : .03) * arc + (lead ? .02 : -.015) * anti;
  out.z = (lead ? .58 : -.34) * arc - (lead ? .10 : -.06) * anti;
  // Faces stay toward camera: a 26° presentation turn plus roll and pitch,
  // never an edge-on flip, so F/M and their bytes stay legible throughout.
  const turn = Math.sin(Math.PI * clamp01((u - .10) / .50));
  out.ry = dir * .46 * turn;
  out.rx = dir * (-.14 * arc + .05 * overshoot);
  out.rz = dir * (-.26 * arc + .07 * overshoot) + dir * .10 * turn;
  out.scale = (1 - .24 * arc) * (1 + (lead ? .03 : -.04) * arc);
  out.arc = arc;
  out.flip = turn;
  return out;
};

const xorValueAt = (t: number, events: readonly FlipEvent[]) => {
  let value = F_BYTE;
  let completed = 0;
  for (const event of events) {
    if (t >= event.start + event.duration * XOR_COMMIT) {
      value ^= 1 << event.bit;
      completed++;
    }
  }
  return { value, completed };
};

type Pair<T> = [T, T];
type GlyphFace = THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
type ProvenanceLine = THREE.Line<THREE.BufferGeometry, THREE.LineDashedMaterial>;
type ProvenancePacket = THREE.Mesh<THREE.OctahedronGeometry, THREE.MeshBasicMaterial>;

interface IdentityGhost {
  group: THREE.Group;
  shell: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;
  edge: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  glyph: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  backGlyph: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
}

interface XorVisual {
  cells: THREE.Mesh<THREE.BoxGeometry, THREE.MeshBasicMaterial>[];
  digits: THREE.Sprite[];
  markers: THREE.Mesh[];
  paths: THREE.QuadraticBezierCurve3[];
  provenancePaths: THREE.CatmullRomCurve3[];
  provenanceLanes: ProvenanceLine[];
  provenancePackets: ProvenancePacket[];
  operandPaths: Pair<THREE.CatmullRomCurve3>[];
  operandLanes: Pair<ProvenanceLine>[];
  operandPackets: Pair<ProvenancePacket>[];
  sparks: THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial>;
  sparkSeeds: Float32Array;
  byteGhosts: THREE.Sprite[];
  byteGhostEchoes: THREE.Sprite[];
  latticePaths: THREE.QuadraticBezierCurve3[];
  latticeLanes: ProvenanceLine[];
  latticePackets: ProvenancePacket[];
  identities: [THREE.Group, THREE.Group];
  identityBridge: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  identityBridgeCurve: THREE.CubicBezierCurve3;
  identityBridgeHead: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>;
  identityBridgeTwin: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>;
  identityGhosts: Pair<IdentityGhost[]>;
  identityArcs: THREE.Line<THREE.BufferGeometry, THREE.LineDashedMaterial>[];
  identityRings: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>[];
  xorSymbol: THREE.Sprite;
  fHalo: GlyphFace;
  mHalo: GlyphFace;
  bitRow: HTMLElement;
  liveByte: HTMLElement;
  liveFlips: HTMLElement;
  liveProvenance: HTMLElement;
}

interface ClockVisual {
  dialCenter: THREE.Vector3;
  helixCenter: THREE.Vector3;
  dialRadius: number;
  helixRadius: number;
  helixHeight: number;
  head: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>;
  ghost: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>;
  dialHead: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>;
  helixSweep: THREE.Mesh<THREE.TorusGeometry, THREE.MeshBasicMaterial>;
  dialHand: THREE.Mesh<THREE.BoxGeometry, THREE.MeshBasicMaterial>;
  pointer: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  connectors: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>[];
  trails: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>[];
  phaseRibbons: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>[];
  phasePackets: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>[];
  phaseRing: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  phaseArc: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  coverArcs: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>[];
  echoTrails: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>[];
  phaseEchoes: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>[];
  packetEchoes: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>[];
  dayPointer: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  dayOrbit: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>;
  u: number;
  trailSpan: number;
  trailCover: number;
  liveTime: HTMLElement;
  liveAngles: HTMLElement;
  liveWinding: HTMLElement;
}

interface BraidVisual {
  curves: [THREE.CubicBezierCurve3, THREE.CubicBezierCurve3];
  tokens: [THREE.Group, THREE.Group];
  tokenFaces: Pair<Pair<THREE.Sprite>>;
  strandTubes: THREE.Mesh<THREE.TubeGeometry, THREE.MeshStandardMaterial>[];
  strandGlows: THREE.Mesh<THREE.TubeGeometry, THREE.MeshBasicMaterial>[];
  roleTrails: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>[];
  endpointBadges: THREE.Sprite[];
  echoes: THREE.Group[];
  crossingRing: THREE.Mesh<THREE.TorusGeometry, THREE.MeshBasicMaterial>;
  crossingEcho: THREE.Mesh<THREE.TorusGeometry, THREE.MeshBasicMaterial>;
  packets: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>[];
  ripples: THREE.Mesh<THREE.TorusGeometry, THREE.MeshBasicMaterial>[];
  liveProgress: HTMLElement;
  liveEndpoint: HTMLElement;
  roleA: HTMLElement;
  roleB: HTMLElement;
}

interface FormOrbit {
  group: THREE.Group;
  ring: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  packets: THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial>;
  radius: number;
  speed: number;
  phase: number;
  tiltX: number;
  tiltY: number;
  count: number;
}

interface TranceVisual {
  grating: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  moireLayers: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>[];
  moireEchoes: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>[];
  moireRing: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  moireTicks: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  moireProbe: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  moireRadial: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  curvatureCanvas: HTMLCanvasElement;
  superGroup: THREE.Group;
  formOrbits: FormOrbit[];
  superTube: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;
  contour: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  contourEchoes: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>[];
  contourEchoN: Float64Array;
  combEcho: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  ribbon: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;
  glow: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;
  fill: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;
  dots: THREE.Mesh[];
  tracer: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  tracerHead: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>;
  beatProbe: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
  beatProbeDot: THREE.Mesh<THREE.CircleGeometry, THREE.MeshBasicMaterial>;
  morphGhosts: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>[];
  morphGhostN: Float64Array;
  formGhosts: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>[];
  curvatureComb: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  formAtlas: HTMLElement;
  formAtlasRows: HTMLElement[];
  invariantPanel: HTMLElement;
  invariantValues: HTMLElement[];
  morphRail: HTMLElement;
  morphMarker: HTMLElement;
  morphGhostMarker: HTMLElement;
  morphTicks: HTMLElement[];
  morphTickLabels: HTMLElement[];
  morphMarkerU: number;
  morphGhostU: number;
  beatStrip: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  beatFill: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;
  beatCursor: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  beatCursorDot: THREE.Mesh<THREE.CircleGeometry, THREE.MeshBasicMaterial>;
  beatLabel: HTMLElement;
  sparks: THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial>;
  sparkSeeds: Float32Array;
  centerline: Float32Array;
  superN: number;
  liveN: HTMLElement;
  liveName: HTMLElement;
  liveBeat: HTMLElement;
  liveMemory: HTMLElement;
  angleA: HTMLElement;
  angleB: HTMLElement;
  samples: number;
  radius: number;
}

class SwapScene extends BaseScene {
  readonly id = 'S07';
  readonly title = 'SWAP';

  private section!: SectionCue;
  private lines = new Map<number, LyricCue>();
  private timings = new Map<number, Timing>();
  private stages: Stage[] = [];
  private xorStage!: Stage;
  private clockStage!: Stage;
  private braidStage!: Stage;
  private tranceStage!: Stage;
  private flipEvents: FlipEvent[] = [];
  private zeroTexture!: THREE.Texture;
  private oneTexture!: THREE.Texture;
  private xor!: XorVisual;
  private clock!: ClockVisual;
  private braid!: BraidVisual;
  private trance!: TranceVisual;
  private stageTag!: HTMLElement;
  private railSegments: HTMLElement[] = [];
  private railKey = '';
  private transitionBlade!: HTMLElement;
  private transitionIris!: HTMLElement;
  private transitionMark!: HTMLElement;
  private transitionGlyph!: HTMLElement;
  private transitionCopy!: HTMLElement;
  private transitionTint = new THREE.Color();
  private transitionAccent = new THREE.Color();
  private identityTint = new THREE.Color();
  private clockHeadTint = new THREE.Color();
  private clockGhostTint = new THREE.Color();
  private clockTargetTint = new THREE.Color();
  private backdropMaterial!: THREE.ShaderMaterial;
  private holoFrames: HoloFrame[] = [];
  private stageAuras: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>[] = [];
  private stageRays: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>[] = [];
  private cameraCues: { time: number; weight: number; index: number }[] = [];
  private subShots: { stage: number; time: number; zoom: number; panX: number; panY: number; roll: number }[] = [];
  private xorGridMaterial!: THREE.ShaderMaterial;
  private braidMatrixCells: HTMLElement[] = [];
  private braidCrossingChips: HTMLElement[] = [];
  private commitRows: { label: HTMLElement; status: HTMLElement }[] = [];
  private commitSummary!: HTMLElement;
  private entryCore!: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private depthGrid!: DepthGrid;
  private orbitalRig!: OrbitalRig;
  private particleField!: ParticleField;
  private motionHud!: MotionHud;
  private motionSweep!: HTMLElement;
  private bitLabelFirst = new THREE.Vector3();
  private bitLabelLast = new THREE.Vector3();
  private bitLabelTop = new THREE.Vector3();
  private bridgeScratch = new THREE.Vector3();

  constructor() {
    super(false);
    this.camera.position.set(0, 0, 8);
    this.camera.lookAt(0, 0, 0);
    this.scene.add(new THREE.AmbientLight('#b9c8e8', 1.4));
    const key = new THREE.DirectionalLight('#fff2d2', 3.2);
    key.position.set(-3, 4, 6);
    this.scene.add(key);
    const rim = new THREE.PointLight('#4f86ff', 18, 18, 2);
    rim.position.set(3, -1, 4);
    this.scene.add(rim);
  }

  init(ctx: SceneContext): void {
    super.init(ctx);
    this.configureCues(ctx);
    this.buildChrome();
    this.buildBackground();
    this.buildMotion();
    this.xorStage = this.newStage('xor');
    this.clockStage = this.newStage('clock');
    this.braidStage = this.newStage('braid');
    this.tranceStage = this.newStage('trance');
    this.buildXor();
    this.buildClock();
    this.buildBraid();
    this.buildTrance();
    this.buildDepth();
    this.stages.forEach(stage => this.installStageMask(stage));
    this.xorStage.root.scale.setScalar(STAGE_SCALES[0]);
    this.xorStage.root.position.set(STAGE_X[0], STAGE_Y[0], 0);
    this.clockStage.root.scale.setScalar(STAGE_SCALES[1]);
    this.clockStage.root.position.set(STAGE_X[1], STAGE_Y[1], 0);
    this.braidStage.root.scale.setScalar(STAGE_SCALES[2]);
    this.braidStage.root.position.set(STAGE_X[2], STAGE_Y[2], 0);
    this.tranceStage.root.scale.setScalar(STAGE_SCALES[3]);
    this.tranceStage.root.position.set(STAGE_X[3], STAGE_Y[3], 0);
    this.trance.superGroup.scale.setScalar(SUPER_BASE_SCALE);
    this.resize(ctx.width, ctx.height);
    this.update(ctx.cues.sections.find(s => s.id === this.id)?.start ?? this.section.start, ctx);
  }

  enter(t: number): void {
    this.update(t, this.ctx);
  }

  update(t: number, ctx: SceneContext): void {
    this.ctx = ctx;
    const time = Number.isFinite(t) ? t : this.section.start;
    const stageStarts = [this.section.start, this.timing(44).start, this.timing(45).start, this.timing(47).start];
    const active = time >= stageStarts[3] ? 3 : time >= stageStarts[2] ? 2 : time >= stageStarts[1] ? 1 : 0;
    const transition = this.transitionAt(time);
    const drift = ctx.reducedMotion ? 0 : 1;
    // One sustained three-quarter view for XOR: the stage tilts so the cards
    // and the byte lattice separate in depth, revealing both at once.
    const xorReveal = !ctx.reducedMotion && active === 0
      ? smooth((time - 89.1) / .7) * (1 - smooth((time - 92.9) / .4))
      : 0;
    const xorTilt = xorReveal * .10;
    // The role exchange gets its own push-and-orbit: the camera leans in while
    // the cards lift and cross, then eases back out before the clock hand-off.
    const identityWindow = this.identityWindow();
    const swapProgress = drift && active === 0
      ? clamp01((time - identityWindow.start)
        / Math.max(.001, (identityWindow.end - identityWindow.start) * IDENTITY_CHOREO_SPAN))
      : 0;
    const swapArc = Math.sin(Math.PI * swapProgress);
    const accents = [RED, YELLOW, BLUE, CYAN];
    setText(this.stageTag, ['01 / XOR · IDENTITY', '02 / DOUBLE COVER · TIME', '03 / BRAID · ROLE', '04 / TRANCE · FORM'][active]);
    const railKey = `${active}:${transition?.to ?? -1}`;
    if (railKey !== this.railKey) {
      this.railKey = railKey;
      this.railSegments.forEach((segment, i) => {
        const lit = i === active || transition?.to === i;
        segment.style.background = lit ? accents[i] : '#eeeade33';
        segment.style.boxShadow = lit ? `0 0 14px ${accents[i]}88` : 'none';
      });
    }

    this.stages.forEach((stage, i) => {
      const incoming = transition?.to === i;
      const outgoing = transition?.from === i;
      const current = i === active;
      const visible = current || incoming === true || outgoing === true;
      stage.root.visible = visible;
      stage.overlayRoot.style.display = visible ? '' : 'none';
      stage.mask.enabled.value = visible && (incoming || outgoing) ? 1 : 0;
      if (!visible) return;
      // Text handoff: the outgoing overlay clears before the incoming text
      // becomes readable. The 3D stage mask still performs its full sweep.
      stage.overlayRoot.style.opacity = transition && (incoming || outgoing)
        ? (incoming
          ? smoother(clamp01((transition.progress - .46) / .54))
          : 1 - smoother(clamp01(transition.progress / .54))).toFixed(3)
        : '1';

      const entry = transition && incoming ? transition.progress : current ? (i === 0 ? this.entryProgress(i, time) : 1) : 0;
      const exit = outgoing ? transition.progress : 0;
      const enter = entry;
      const leave = exit;
      const stageAge = Math.max(0, time - stageStarts[i]);
      const settle = ctx.reducedMotion ? 0 : 1 - smooth(stageAge / 1.25);
      const travel = ctx.reducedMotion ? 0 : 1;
      const move = STAGE_MOVES[i];
      // Keep the hand-off readable: the stages drift less than the old
      // full-amplitude slide, so the wipe edge carries the transition.
      const moveGain = .76;
      const approach = incoming || (current && i === 0) ? 1 - enter : 0;
      const depart = outgoing ? leave : 0;
      const scale = ctx.reducedMotion
        ? STAGE_SCALES[i]
        : STAGE_SCALES[i] * (.97 + .03 * smooth(stageAge / .42));
      stage.root.scale.setScalar(ctx.reducedMotion
        ? scale
        : scale * lerp(.92, 1, enter) * (1 + .035 * leave));
      stage.root.position.set(
        STAGE_X[i] + (move.x * moveGain * approach - move.x * .38 * depart) * travel,
        STAGE_Y[i] + Math.sin(stageAge * .43) * .008 * drift * settle
          + (move.y * moveGain * approach + .03 * Math.sin(Math.PI * depart)) * travel,
        STAGE_Z[i] + (move.z * moveGain * approach - move.z * .3 * depart) * travel,
      );
      stage.root.rotation.x = Math.sin(stageAge * .27) * .016 * drift * settle
        + (move.pitch * moveGain * approach - move.pitch * .3 * depart) * travel;
      stage.root.rotation.y = Math.sin(stageAge * .23 + i * .7) * .022 * drift * settle
        + move.yaw * moveGain * approach * travel + (i === 0 ? xorTilt : 0);
      stage.root.rotation.z = STAGE_TILT[i] + Math.sin(stageAge * .31) * .006 * drift * settle
        + (move.roll * moveGain * approach - move.roll * .26 * depart) * travel;
      if (transition && (incoming || outgoing)) this.maskStage(stage, transition, incoming === true);
      else {
        stage.mask.edge.value = MASK_EXTENT;
        stage.mask.invert.value = 0;
      }
      const frame = this.holoFrames[i];
      frame.update(time, SILENT_AUDIO, ctx.reducedMotion);
      frame.setOpacity((current ? .12 : .08) + (incoming || outgoing ? .05 : 0));
      const aura = this.stageAuras[i];
      if (aura) {
        const birth = i === 0 ? lerp(.2, 1, smoother(this.entryProgress(0, time))) : 1;
        aura.material.opacity = (current ? .072 : .03) * birth + (transition ? .022 : 0);
        const auraPulse = ctx.reducedMotion ? 0 : Math.sin(stageAge * .33 + i * 1.3) * .03;
        aura.scale.set(1 + auraPulse, 1 + auraPulse * .5, 1);
      }
      const rays = this.stageRays[i];
      if (rays) {
        const birth = i === 0 ? lerp(.25, 1, smoother(this.entryProgress(0, time))) : 1;
        rays.material.opacity = (current ? .042 : .014) * birth + (transition ? .016 : 0);
        rays.rotation.z = time * .024 + i * 1.15;
        const rayPulse = ctx.reducedMotion ? 0 : Math.sin(stageAge * .27 + i) * .035;
        rays.scale.setScalar(1 + rayPulse * drift * settle);
      }
    });

    if (transition) {
      if (transition.from === 0 || transition.to === 0) this.updateXor(time);
      if (transition.from === 1 || transition.to === 1) this.updateClock(time);
      if (transition.from === 2 || transition.to === 2) this.updateBraid(time);
      if (transition.from === 3 || transition.to === 3) this.updateTrance(time);
    } else if (active === 0) this.updateXor(time);
    else if (active === 1) this.updateClock(time);
    else if (active === 2) this.updateBraid(time);
    else this.updateTrance(time);

    const cameraFrom = transition?.from ?? active;
    const cameraTo = transition?.to ?? active;
    const cameraBlend = transition ? transition.progress : 1;
    const snapBlend = transition ? smooth((transition.raw - .14) / .72) : 1;
    const cameraArc = CAMERA_ARCS[cameraTo];
    const arc = transition && !ctx.reducedMotion ? Math.sin(transition.raw * Math.PI) : 0;
    const dolly = transition && !ctx.reducedMotion ? arc * arc * cameraArc.dolly : 0;
    const cameraBaseX = lerp(CAMERA_X[cameraFrom], CAMERA_X[cameraTo], cameraBlend);
    const cameraBaseY = lerp(CAMERA_Y[cameraFrom], CAMERA_Y[cameraTo], cameraBlend);
    const cameraBaseZ = lerp(CAMERA_Z[cameraFrom], CAMERA_Z[cameraTo], cameraBlend);
    const transitionSweep = transition && !ctx.reducedMotion
      ? arc * (.14 * Math.sign(cameraTo - cameraFrom) + cameraArc.x)
      : 0;
    const activeAge = Math.max(0, time - stageStarts[active]);
    const cameraDrift = drift * (1 - smooth(activeAge / 1.4));
    // A second, much slower survey move spans the whole chapter. It is keyed
    // to absolute time only, so it never jumps across the stage hand-offs and
    // gives every shot a long eased push without fighting the transition arc.
    const surveyX = Math.sin(time * .117) * .085 * drift;
    const surveyY = Math.cos(time * .089 + 1.1) * .05 * drift;
    const surveyZ = Math.sin(time * .073 + .6) * .11 * drift;
    const surveyRoll = Math.sin(time * .053 + .3) * .004 * drift;
    let cueX = 0;
    let cueY = 0;
    let cueZ = 0;
    let cueRoll = 0;
    let cueZoom = 0;
    for (const cue of this.cameraCues) {
      const age = time - cue.time;
      if (age < 0 || age > .9) continue;
      const decay = Math.exp(-age * 6.4);
      const direction = Math.sin(cue.index * 12.9898 + 1.7);
      const cross = Math.cos(cue.index * 7.31 + .4);
      const kick = decay * cue.weight * drift;
      const cut = Math.max(0, 1 - age / .14) * cue.weight * drift;
      cueX += (direction * .018 + cross * .008) * kick;
      cueY += (cross * .013 - direction * .006) * kick;
      cueZ += .028 * kick + .030 * cut;
      cueRoll += cross * .0045 * kick;
      cueZoom += .007 * kick + .006 * cut;
    }
    let shot = this.subShots[0];
    let previousShot = shot;
    for (const candidate of this.subShots) {
      if (candidate.stage !== active || time < candidate.time) continue;
      previousShot = shot.stage === active ? shot : candidate;
      shot = candidate;
    }
    const shotBlend = shot === previousShot ? 1 : smooth((time - shot.time) / .34);
    const shotGate = ctx.reducedMotion ? 0 : transition ? 1 - Math.pow(Math.sin(transition.raw * Math.PI), 2) : 1;
    const shotZoom = lerp(previousShot.zoom, shot.zoom, shotBlend) * shotGate;
    const shotPanX = lerp(previousShot.panX, shot.panX, shotBlend) * shotGate;
    const shotPanY = lerp(previousShot.panY, shot.panY, shotBlend) * shotGate;
    const shotRoll = lerp(previousShot.roll, shot.roll, shotBlend) * shotGate;
    const xorCamX = xorReveal * .16;
    const xorCamY = xorReveal * .03;
    const xorLookX = xorReveal * .04;
    const xorCamZoom = -xorReveal * .012;
    const xorCamRoll = xorReveal * .004;
    // The exchange push is symmetric in/out, so the clock hand-off starts from
    // rest instead of inheriting a drifting camera.
    const swapCamX = swapArc * .085;
    const swapCamY = swapArc * .026;
    const swapCamZ = swapArc * .26;
    const swapLookX = swapArc * .032;
    const swapLookY = swapArc * .05;
    const swapCamRoll = swapArc * .006;
    const swapCamZoom = swapArc * .022;
    // Stage 4 breathes on a slow deterministic orbit; the look target trails the
    // camera so the grating, form and holo frame separate into real parallax.
    const orbitPhase = time * .16;
    const orbitWeight = drift * (active === 3 ? smooth(activeAge / 1.8) : 0);
    const orbitX = Math.sin(orbitPhase) * .1 * orbitWeight;
    const orbitY = Math.cos(orbitPhase * .78) * .045 * orbitWeight;
    const orbitZ = Math.cos(orbitPhase * .61) * .09 * orbitWeight;
    this.camera.position.set(
      cameraBaseX + Math.sin(time * .29) * .03 * cameraDrift + transitionSweep + orbitX + surveyX + cueX + shotPanX + xorCamX + swapCamX,
      cameraBaseY + Math.cos(time * .25) * .022 * cameraDrift + arc * cameraArc.y + orbitY + surveyY + cueY + shotPanY + xorCamY + swapCamY,
      cameraBaseZ + arc * cameraArc.z - dolly + orbitZ + surveyZ + cueZ - swapCamZ,
    );
    this.camera.lookAt(
      lerp(CAMERA_X[cameraFrom], CAMERA_X[cameraTo], snapBlend) * .24 + arc * cameraArc.x * .12 + orbitX * .55 + surveyX * .42 + cueX * .5 + shotPanX * .82 + xorLookX + swapLookX,
      lerp(CAMERA_Y[cameraFrom], CAMERA_Y[cameraTo], snapBlend) * .2 + arc * cameraArc.y * .1 + orbitY * .55 + surveyY * .38 + cueY * .45 + shotPanY * .82 + swapLookY,
      lerp(CAMERA_LOOK_Z[cameraFrom], CAMERA_LOOK_Z[cameraTo], snapBlend) + arc * cameraArc.z * .08 + orbitZ * .45 + surveyZ * .3 + cueZ * .3,
    );
    this.camera.rotateZ(lerp(CAMERA_ROLL[cameraFrom], CAMERA_ROLL[cameraTo], cameraBlend)
      + (transition && !ctx.reducedMotion ? arc * cameraArc.roll : 0)
      + Math.sin(orbitPhase) * .007 * orbitWeight + surveyRoll + cueRoll + shotRoll + xorCamRoll + swapCamRoll);
    const cameraZoom = lerp(CAMERA_ZOOM[cameraFrom], CAMERA_ZOOM[cameraTo], cameraBlend)
      + dolly * .12 + Math.sin(orbitPhase * .5) * .012 * orbitWeight
      + Math.sin(time * .041 + .5) * .008 * drift + cueZoom + shotZoom + xorCamZoom + swapCamZoom;
    if (this.camera.zoom !== cameraZoom) {
      this.camera.zoom = cameraZoom;
      this.camera.updateProjectionMatrix();
    }
    this.camera.updateMatrixWorld();
    this.updateBitLabels();
    const transitionPulse = transition ? Math.sin(transition.raw * Math.PI) : 0;
    const ambientTime = ctx.reducedMotion ? 0 : time;
    this.depthGrid.update(ambientTime, SILENT_AUDIO, ctx.reducedMotion);
    this.depthGrid.setOpacity(ctx.reducedMotion ? .065 : .085 + .045 * transitionPulse);
    this.orbitalRig.update(ambientTime, SILENT_AUDIO, ctx.reducedMotion);
    this.orbitalRig.setOpacity(ctx.reducedMotion ? .018 : .032 + .022 * transitionPulse);
    this.updateTransitionOverlay(transition);
    this.particleField.update(ambientTime, SILENT_AUDIO, ctx.pixelRatio, ctx.reducedMotion);
    this.motionHud.update(time, SILENT_AUDIO, ctx.reducedMotion);
    if (ctx.reducedMotion) this.motionSweep.style.transform = 'translateX(0%)';
    if (this.backdropMaterial) {
      this.backdropMaterial.uniforms.uTime.value = ambientTime;
      this.backdropMaterial.uniforms.uStage.value = transition ? lerp(transition.from, transition.to, transition.progress) : active;
      this.backdropMaterial.uniforms.uStageTime.value = ambientTime;
      this.backdropMaterial.uniforms.uMotion.value = ctx.reducedMotion ? 0 : 1;
      this.backdropMaterial.uniforms.uTransition.value = transition && !ctx.reducedMotion ? Math.sin(transition.raw * Math.PI) : 0;
      this.backdropMaterial.uniforms.uWipe.value = transition?.progress ?? 0;
      this.backdropMaterial.uniforms.uSweepSlope.value = transition?.maskSlope ?? 0;
      this.backdropMaterial.uniforms.uEntry.value = active === 0 ? this.entryProgress(0, time) : 1;
    }
  }

  resize(width: number, height: number): void {
    super.resize(width, height);
    const fit = Math.min(1, width / Math.max(1, height) / 1.5);
    this.root.scale.setScalar(fit);
  }

  private configureCues(ctx: SceneContext): void {
    this.section = ctx.cues.sections.find(s => s.id === this.id) ?? {
      id: this.id,
      title: this.title,
      start: 0,
      end: ctx.cues.duration,
      lineStart: 41,
      lineEnd: 48,
    };
    this.lines = new Map(ctx.cues.lyrics.map(cue => [cue.line, cue]));
    const span = this.section.end - this.section.start;
    for (let n = 41; n <= 48; n++) {
      const cue = this.lines.get(n);
      this.timings.set(n, cue
        ? { start: cue.start, end: cue.end }
        : { start: this.section.start + (n - 41) * span / 8, end: this.section.start + (n - 40) * span / 8 });
    }
    // Each sung line and keyword gets a short deterministic camera accent, so
    // the moves feel motivated by the phrase instead of drifting uniformly.
    this.cameraCues = [];
    for (let n = 41; n <= 48; n++) {
      const cue = this.lines.get(n);
      if (!cue) continue;
      this.cameraCues.push({ time: cue.start, weight: .55, index: n * 4 });
      cue.keywords.forEach((keyword, keywordIndex) => {
        this.cameraCues.push({
          time: keyword.start,
          weight: 1.15,
          index: n * 4 + keywordIndex + 1,
        });
      });
    }

    // Two or three motivated sub-shots per stage: the base wide, then a
    // keyword-locked reframe and a final survey. Values are add-ons to the
    // existing stage camera, so the authored hand-offs still own the cuts.
    const line42 = this.timing(42);
    const line44 = this.timing(44);
    const line45 = this.timing(45);
    const line47 = this.timing(47);
    const line48 = this.timing(48);
    const keywordTime = (line: number, word: string, fallback: number) =>
      this.keyword(line, word)?.start ?? fallback;
    this.subShots = [
      { stage: 0, time: -1e9, zoom: 0, panX: 0, panY: 0, roll: 0 },
      { stage: 0, time: line42.start, zoom: .025, panX: -.035, panY: .012, roll: -.006 },
      { stage: 0, time: keywordTime(42, 'F', line42.start + .45), zoom: .055, panX: -.075, panY: .02, roll: .008 },
      { stage: 0, time: keywordTime(42, 'M', line42.start + .75), zoom: .035, panX: .065, panY: -.008, roll: -.005 },
      { stage: 1, time: -1e9, zoom: 0, panX: 0, panY: 0, roll: 0 },
      { stage: 1, time: line44.start, zoom: .03, panX: -.03, panY: .008, roll: .004 },
      { stage: 1, time: keywordTime(44, 'AM', line44.start + .2), zoom: .06, panX: -.06, panY: .012, roll: -.008 },
      { stage: 1, time: keywordTime(44, 'PM', line44.start + .65), zoom: .045, panX: .065, panY: -.01, roll: .006 },
      { stage: 2, time: -1e9, zoom: 0, panX: 0, panY: 0, roll: 0 },
      { stage: 2, time: line45.start, zoom: .02, panX: 0, panY: .01, roll: 0 },
      { stage: 2, time: keywordTime(46, 'S', this.timing(46).start), zoom: .045, panX: -.055, panY: .015, roll: -.007 },
      { stage: 2, time: keywordTime(46, 'M', line45.start + 1.6), zoom: .03, panX: .06, panY: -.01, roll: .006 },
      { stage: 3, time: -1e9, zoom: 0, panX: 0, panY: 0, roll: 0 },
      { stage: 3, time: line47.start, zoom: .02, panX: -.02, panY: 0, roll: .004 },
      { stage: 3, time: line48.start, zoom: .055, panX: .06, panY: .012, roll: -.006 },
      { stage: 3, time: line48.start + (this.section.end - line48.start) * .8, zoom: .075, panX: .085, panY: -.008, roll: .004 },
    ];
  }

  private timing(n: number): Timing {
    return this.timings.get(n)!;
  }

  private keyword(n: number, text: string) {
    return this.lines.get(n)?.keywords.find(k => k.text.trim().toUpperCase() === text.toUpperCase());
  }

  private newStage(name: string): Stage {
    const root = new THREE.Group();
    root.name = name;
    root.visible = false;
    this.root.add(root);
    const overlayRoot = document.createElement('div');
    overlayRoot.style.cssText = `position:absolute;inset:0;pointer-events:none;z-index:${this.stages.length + 1};`;
    this.overlay.append(overlayRoot);
    const index = this.stages.length;
    const stage: Stage = {
      index,
      root,
      overlayRoot,
      mask: {
        edge: { value: MASK_EXTENT },
        enabled: { value: 0 },
        kind: { value: index },
        axis: { value: new THREE.Vector2(...STAGE_MASK_AXES[index]).normalize() },
        invert: { value: 0 },
      },
      materials: [],
    };
    this.stages.push(stage);
    return stage;
  }

  private transitionAt(t: number): StageTransition | null {
    if (this.ctx.reducedMotion) return null;
    const starts = [this.timing(44).start, this.timing(45).start, this.timing(47).start];
    for (let i = 0; i < starts.length; i++) {
      const raw = (t - starts[i] + TRANSITION_LEAD) / TRANSITION_DURATION;
      if (raw > 0 && raw < 1) {
        const progress = smoother(raw);
        const spec = TRANSITION_MASKS[i + 1];
        const radial = spec.kind > 2.5;
        const axis = new THREE.Vector2(spec.axis[0], spec.axis[1]).normalize();
        return {
          from: i,
          to: i + 1,
          raw,
          progress,
          maskKind: spec.kind,
          maskAxis: axis,
          maskEdge: radial
            ? lerp(0, MASK_EXTENT, progress)
            : lerp(-MASK_EXTENT, MASK_EXTENT, progress),
          maskSlope: radial || Math.abs(axis.x) < .001 ? 0 : axis.y / axis.x,
        };
      }
    }
    return null;
  }

  private entryProgress(index: number, t: number): number {
    if (index === 0) return this.ctx.reducedMotion ? 1 : smooth((t - this.section.start) / .62);
    const start = index === 1 ? this.timing(44).start : index === 2 ? this.timing(45).start : this.timing(47).start;
    return this.ctx.reducedMotion ? Number(t >= start) : smooth((t - start + TRANSITION_LEAD) / TRANSITION_DURATION);
  }

  private maskStage(stage: Stage, transition: StageTransition, incoming: boolean): void {
    stage.mask.kind.value = transition.maskKind;
    stage.mask.axis.value.copy(transition.maskAxis);
    stage.mask.edge.value = transition.maskEdge;
    // Incoming keeps the low side of the boundary; outgoing keeps the high
    // side. Sharing both axis and edge means the two covers never overlap.
    stage.mask.invert.value = incoming ? 0 : 1;
  }

  private installStageMask(stage: Stage): void {
    const materials = new Set<THREE.Material>();
    stage.root.traverse(object => {
      const renderable = object as THREE.Mesh;
      if (!renderable.material) return;
      const owned = Array.isArray(renderable.material) ? renderable.material : [renderable.material];
      owned.forEach(material => materials.add(material));
    });
    stage.materials = [...materials];
    stage.materials.forEach(material => {
      material.onBeforeCompile = shader => {
        shader.uniforms.uStageMaskEdge = stage.mask.edge;
        shader.uniforms.uStageMaskEnabled = stage.mask.enabled;
        shader.uniforms.uStageMaskKind = stage.mask.kind;
        shader.uniforms.uStageMaskAxis = stage.mask.axis;
        shader.uniforms.uStageMaskInvert = stage.mask.invert;
        shader.vertexShader = `varying vec2 vStageMaskNdc;\n${shader.vertexShader}`;
        if (shader.vertexShader.includes('#include <project_vertex>')) {
          shader.vertexShader = shader.vertexShader.replace(
            '#include <project_vertex>',
            '#include <project_vertex>\nvStageMaskNdc = gl_Position.xy / max(.0001, gl_Position.w);',
          );
        } else {
          shader.vertexShader = shader.vertexShader.replace(
            /gl_Position\s*=\s*[^;]+;/,
            match => `${match}\nvStageMaskNdc = gl_Position.xy / max(.0001, gl_Position.w);`,
          );
        }
        shader.fragmentShader = `varying vec2 vStageMaskNdc;\nuniform float uStageMaskEdge;\nuniform float uStageMaskEnabled;\nuniform float uStageMaskKind;\nuniform vec2 uStageMaskAxis;\nuniform float uStageMaskInvert;\n${shader.fragmentShader}`;
        shader.fragmentShader = shader.fragmentShader.replace(
          /void\s+main\s*\(\s*\)\s*\{/,
          `void main() {
            vec2 stageMaskP = vStageMaskNdc;
            float stageMaskQ = uStageMaskKind > 2.5
              ? length(stageMaskP * vec2(.86, 1.08))
              : dot(stageMaskP, uStageMaskAxis);
            float stageMaskSide = uStageMaskInvert > .5 ? -1.0 : 1.0;
            float stageMaskDelta = (stageMaskQ - uStageMaskEdge) * stageMaskSide;
            // Dissolve the last ~16 px of the wipe instead of cutting a hard
            // vector edge through the cards, strands and labels.
            float stageMaskNoise = fract(sin(dot(floor(gl_FragCoord.xy * .5), vec2(12.9898, 78.233))) * 43758.5453);
            if (uStageMaskEnabled > .5 && stageMaskDelta > (stageMaskNoise - .5) * .032) discard;`,
        );
      };
      material.customProgramCacheKey = () => 's07-stage-mask-v4';
    });
  }

  private updateTransitionOverlay(transition: StageTransition | null): void {
    if (!transition) {
      this.transitionBlade.style.display = 'none';
      this.transitionIris.style.display = 'none';
      this.transitionMark.style.display = 'none';
      this.stageTag.style.color = '#eeeadeaa';
      return;
    }
    const pulse = Math.pow(Math.sin(transition.raw * Math.PI), 2);
    const appear = smooth((transition.raw - .28) / .22) * (1 - smooth((transition.raw - .64) / .22));
    const accent = [RED, YELLOW, BLUE, CYAN][transition.to];
    const radial = transition.maskKind > 2.5;
    if (radial) {
      this.transitionBlade.style.display = 'none';
      this.transitionIris.style.display = '';
      this.transitionIris.style.width = `${transition.maskEdge / .86 * 100}%`;
      this.transitionIris.style.height = `${transition.maskEdge / 1.08 * 100}%`;
      this.transitionIris.style.borderColor = `${accent}bb`;
      this.transitionIris.style.boxShadow = `0 0 34px ${accent}55, inset 0 0 34px ${accent}33`;
      this.transitionIris.style.opacity = String(.78 * pulse);
    } else {
      // Put the light blade on the same line as the shader mask. The old
      // fixed left-to-right strip was perpendicular to the clock wipe.
      const angle = Math.atan2(transition.maskAxis.y, -transition.maskAxis.x);
      this.transitionBlade.style.display = '';
      this.transitionBlade.style.left = `${50 + transition.maskAxis.x * transition.maskEdge * 50}%`;
      this.transitionBlade.style.top = `${50 - transition.maskAxis.y * transition.maskEdge * 50}%`;
      this.transitionBlade.style.transform = `translate(-50%, -50%) rotate(${angle}rad)`;
      this.transitionBlade.style.opacity = String(.62 * pulse);
      this.transitionBlade.style.background = `linear-gradient(90deg, transparent, ${accent}66 34%, ${PAPER}dd 50%, ${accent}99 58%, transparent)`;
      this.transitionIris.style.display = 'none';
    }
    this.transitionMark.style.display = 'flex';
    this.transitionMark.style.opacity = String(.92 * appear);
    this.transitionMark.style.color = accent;
    this.transitionMark.style.transform = `translate(-50%, -50%) scale(${.94 + .1 * pulse})`;
    setText(this.transitionGlyph, STAGE_GLYPHS[transition.to]);
    setText(this.transitionCopy, `${STAGE_CHANGES[transition.to]}  /  ${STAGE_MOVE_NAMES[transition.to]}  /  ${String(transition.to + 1).padStart(2, '0')}`);
    this.transitionTint.set([PAPER, YELLOW, BLUE, CYAN][transition.from]);
    this.transitionTint.lerp(this.transitionAccent.set(accent), smoother((transition.raw - .18) / .64));
    this.stageTag.style.color = `#${this.transitionTint.getHexString()}aa`;
  }

  private place(stage: Stage, el: HTMLElement, x: number, y: number, anchor: 'left' | 'center' | 'right' = 'left') {
    el.style.left = `${x * 100}%`;
    el.style.top = `${y * 100}%`;
    // Absolute boxes shrink to the space right of `left`; without this, right/centre
    // anchors wrap long labels into the neighbouring row (e.g. 94% leaves only 6%).
    el.style.width = 'max-content';
    el.style.textAlign = anchor;
    if (anchor === 'center') el.style.transform = 'translateX(-50%)';
    if (anchor === 'right') el.style.transform = 'translateX(-100%)';
    stage.overlayRoot.append(el);
    return el;
  }

  private stageLabel(stage: Stage, text: string, x: number, y: number, anchor: 'left' | 'center' | 'right' = 'left') {
    const el = this.place(stage, this.label(text, x, y), x, y, anchor);
    el.style.fontVariantNumeric = 'tabular-nums';
    return el;
  }

  private stageEquation(stage: Stage, tex: string, x: number, y: number, display = false) {
    const el = this.equation(tex, x, y, display);
    el.style.position = 'absolute';
    el.style.width = 'max-content';
    el.style.maxWidth = '92vw';
    el.style.whiteSpace = 'nowrap';
    el.style.margin = '0';
    const katexDisplay = el.querySelector('.katex-display') as HTMLElement | null;
    if (katexDisplay) katexDisplay.style.margin = '0';
    return this.place(stage, el, x, y, 'center');
  }

  private stageHeading(stage: Stage, text: string, color: string) {
    const el = this.stageLabel(stage, text, .06, .065);
    el.style.color = color;
    el.style.fontSize = 'clamp(10px, .76vw, 15px)';
    el.style.fontWeight = '700';
    el.style.letterSpacing = '.2em';
    el.style.lineHeight = '1.35';
    el.style.textShadow = '0 2px 16px #000, 0 0 24px #0008';
    return el;
  }

  private stageDeck(stage: Stage, text: string, color = PAPER) {
    const el = this.stageLabel(stage, text, .5, .185, 'center');
    el.style.color = color;
    el.style.fontSize = 'clamp(11px, 1.02vw, 20px)';
    el.style.fontWeight = '600';
    el.style.letterSpacing = '.08em';
    el.style.lineHeight = '1.4';
    el.style.maxWidth = '92vw';
    el.style.textShadow = '0 2px 16px #000, 0 0 24px #0008';
    return el;
  }

  /** Keep all diagram geometry in one composed band below the equation header. */
  private sealStageContent(stage: Stage, offsetY: number): void {
    const content = new THREE.Group();
    content.name = `${stage.root.name}-content`;
    for (const child of [...stage.root.children]) content.add(child);
    content.position.y = offsetY;
    stage.root.add(content);
  }

  private textSprite(text: string, color = PAPER, size = 96, badge = false): THREE.Sprite {
    const texture = this.canvasTexture(256, 160, c => {
      c.clearRect(0, 0, 256, 160);
      if (badge) {
        c.fillStyle = '#05070add';
        c.strokeStyle = color;
        c.lineWidth = 3;
        c.beginPath();
        c.roundRect(38, 18, 180, 124, 22);
        c.fill();
        c.stroke();
      }
      c.fillStyle = color;
      c.font = `500 ${size}px "IBM Plex Mono", monospace`;
      c.textAlign = 'center';
      c.textBaseline = 'middle';
      c.fillText(text, 128, badge ? 82 : 80);
    });
    const material = new THREE.SpriteMaterial({ map: texture, transparent: true, depthWrite: false });
    const sprite = new THREE.Sprite(material);
    sprite.scale.set(badge ? 0.42 : 0.55, badge ? 0.2625 : 0.34375, 1);
    return sprite;
  }

  private fullWordSprite(text: string, color = PAPER): THREE.Sprite {
    const texture = this.canvasTexture(512, 128, c => {
      c.clearRect(0, 0, 512, 128);
      c.fillStyle = '#05070add';
      c.strokeStyle = color;
      c.lineWidth = 3;
      c.beginPath();
      c.roundRect(10, 12, 492, 104, 18);
      c.fill();
      c.stroke();
      c.fillStyle = color;
      c.font = '600 46px "IBM Plex Mono", monospace';
      c.textAlign = 'center';
      c.textBaseline = 'middle';
      c.fillText(text, 256, 65);
    });
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
      map: texture, transparent: true, depthWrite: false, depthTest: false,
    }));
    sprite.scale.set(1.12, .28, 1);
    sprite.renderOrder = 18;
    return sprite;
  }

  private buildChrome(): void {
    const kicker = this.label('WORLD.EXECUTE(ME);   /   S07', 0.035, 0.025);
    kicker.style.fontSize = 'clamp(8px, .62vw, 12px)';
    kicker.style.lineHeight = '1.2';
    kicker.style.letterSpacing = '.22em';
    kicker.style.color = '#eeeadeaa';
    kicker.style.zIndex = '20';
    this.stageTag = this.label('01 / XOR', 0.965, 0.025, 's07-stage-tag');
    this.stageTag.style.textAlign = 'right';
    this.stageTag.style.transform = 'translateX(-100%)';
    this.stageTag.style.whiteSpace = 'nowrap';
    this.stageTag.style.width = 'max-content';
    this.stageTag.style.maxWidth = '52vw';
    this.stageTag.style.fontSize = 'clamp(8px, .62vw, 12px)';
    this.stageTag.style.lineHeight = '1.2';
    this.stageTag.style.letterSpacing = '.2em';
    this.stageTag.style.color = '#eeeadeaa';
    this.stageTag.style.zIndex = '20';

    const rail = document.createElement('div');
    rail.style.cssText = 'position:absolute;left:3.5%;right:3.5%;bottom:3.2%;height:2px;display:grid;grid-template-columns:repeat(4,1fr);gap:6px;z-index:20;';
    this.railSegments = Array.from({ length: 4 }, () => {
      const segment = document.createElement('span');
      segment.style.cssText = 'display:block;height:2px;background:#eeeade33;';
      rail.append(segment);
      return segment;
    });
    this.overlay.append(rail);

    this.transitionBlade = document.createElement('div');
    this.transitionBlade.style.cssText = 'position:absolute;left:50%;top:50%;width:clamp(90px,15vw,250px);height:165vh;display:none;pointer-events:none;z-index:30;mix-blend-mode:screen;transform:translate(-50%,-50%);transform-origin:center;';
    this.transitionIris = document.createElement('div');
    this.transitionIris.style.cssText = 'position:absolute;left:50%;top:50%;width:0;height:0;display:none;pointer-events:none;z-index:29;border:1px solid transparent;border-radius:50%;transform:translate(-50%,-50%);mix-blend-mode:screen;';
    this.transitionMark = document.createElement('div');
    this.transitionMark.style.cssText = 'position:absolute;left:50%;top:50%;display:none;align-items:center;gap:clamp(12px,1.4vw,26px);width:max-content;max-width:84vw;padding:clamp(10px,.8vw,16px) clamp(16px,1.5vw,30px);pointer-events:none;z-index:40;text-align:left;mix-blend-mode:screen;transform:translate(-50%,-50%);background:linear-gradient(90deg,#05070a00,#05070ad9 18%,#05070ad9 82%,#05070a00);border-block:1px solid currentColor;';
    this.transitionGlyph = document.createElement('div');
    this.transitionGlyph.style.cssText = 'min-width:.7em;font:600 clamp(48px,6vw,92px)/.9 "IBM Plex Serif",serif;letter-spacing:-.06em;text-align:center;text-shadow:0 0 32px currentColor;';
    this.transitionCopy = document.createElement('div');
    this.transitionCopy.style.cssText = 'max-width:36vw;font:600 clamp(9px,.72vw,13px)/1.6 "IBM Plex Mono",monospace;letter-spacing:.16em;text-transform:uppercase;';
    this.transitionMark.append(this.transitionGlyph, this.transitionCopy);
    this.overlay.append(this.transitionIris, this.transitionBlade, this.transitionMark);
  }

  private buildBackground(): void {
    const material = new THREE.ShaderMaterial({
      depthWrite: false,
      depthTest: false,
      uniforms: {
        uTime: { value: 0 },
        uStage: { value: 0 },
        uStageTime: { value: 0 },
        uMotion: { value: 1 },
        uTransition: { value: 0 },
        uWipe: { value: 0 },
        uSweepSlope: { value: 0 },
        uEntry: { value: 0 },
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
        uniform float uStage;
        uniform float uStageTime;
        uniform float uMotion;
        uniform float uTransition;
        uniform float uWipe;
        uniform float uSweepSlope;
        uniform float uEntry;
        const vec3 PAPER_VEC = vec3(.95, .93, .89);
        float hash(vec2 p) {
          return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
        }
        float beam(vec2 uv, float center, float slope, float width) {
          float x = uv.x - (center + slope * (uv.y - .5));
          return exp(-x * x / width);
        }
        void main() {
          float s = clamp(uStage, 0.0, 3.0);
          float w0 = max(0.0, 1.0 - abs(s));
          float w1 = max(0.0, 1.0 - abs(s - 1.0));
          float w2 = max(0.0, 1.0 - abs(s - 2.0));
          float w3 = max(0.0, 1.0 - abs(s - 3.0));
          vec2 focus = vec2(-.10, .06) * w0 + vec2(.14, .02) * w1
                     + vec2(-.12, -.03) * w2 + vec2(.08, .05) * w3;
          vec2 p = vUv - .5 - focus;
          float radial = exp(-dot(p * vec2(1.15, 1.5), p * vec2(1.15, 1.5)) * 4.2);
          vec3 low = (vec3(.012, .006, .011) * w0 + vec3(.014, .010, .004) * w1
                   + vec3(.004, .008, .019) * w2 + vec3(.003, .013, .017) * w3) * .65;
          vec3 high = mix((vec3(.052, .016, .026) * w0 + vec3(.054, .033, .008) * w1
                    + vec3(.010, .026, .072) * w2 + vec3(.008, .040, .050) * w3) * .68, vec3(.012, .016, .024), .20);
          vec3 color = mix(low, high, radial);
          vec3 accent = vec3(.89, .29, .23) * w0 + vec3(.91, .73, .19) * w1
                      + vec3(.18, .42, .77) * w2 + vec3(.47, .85, .91) * w3;

          // A stage-local key pool and a cool sky fill give the flat colour
          // wash a light direction, so the diagram sits inside real space.
          vec2 poolP = (vUv - .5 - focus * .45) * vec2(1.05, 1.58);
          float pool = exp(-dot(poolP, poolP) * 7.2);
          vec2 haloP = (vUv - .5 - focus) * vec2(.82, .96);
          float stageHalo = exp(-dot(haloP, haloP) * 3.1);
          float sky = smoothstep(.08, .62, vUv.y) * (1.0 - smoothstep(.62, .98, vUv.y));
          color += accent * (pool * (.017 + .013 * uEntry) + stageHalo * .0085);
          color += mix(accent, vec3(.56, .65, .72), .55) * sky * .006;

          // Volumetric shafts rake down from the key side; slow drift keeps
          // the haze alive without ever moving the diagram itself.
          float shaftReveal = smoothstep(.04, .78, vUv.y);
          float shafts = beam(vUv, .20, -.62, .0019) * .7
                       + beam(vUv, .31, -.58, .0042) * .34
                       + beam(vUv, .10, -.70, .0090) * .20;
          float shaftNoise = .62 + .38 * sin(vUv.y * 7.0 - uTime * .09 + sin(vUv.x * 9.0) * 1.1);
          color += mix(accent, PAPER_VEC, .28) * shafts * shaftReveal * shaftNoise * .014;

          float haze = .5 + .5 * sin(vUv.y * 5.4 - uTime * .075
            + sin(vUv.x * 4.1 + uTime * .051) * 1.35 + sin(vUv.x * 11.0) * .55);
          color += mix(accent, vec3(.42, .48, .55), .5) * haze * .0045;

          vec2 cells = vUv * vec2(32.0, 18.0);
          float grid = step(.965, fract(cells.x)) + step(.965, fract(cells.y));
          float xorSeam = exp(-abs(p.x + p.y * .35) * 18.0);
          float motif0 = grid * .42 + xorSeam * .58;

          vec2 clockP = (vUv - .5) * vec2(1.5, 1.0);
          float clockR = length(clockP);
          float clockAngle = atan(clockP.y, clockP.x);
          float rings = pow(.5 + .5 * cos(clockR * 90.0 - uStageTime * .5 * uMotion), 18.0);
          float spokes = pow(abs(cos(clockAngle * 12.0)), 36.0);
          float sweep = .5 + .5 * cos(clockAngle - uStageTime * .35 * uMotion);
          float motif1 = (rings * .45 + spokes * .30 + sweep * .25) * (1.0 - smoothstep(.10, .80, clockR));

          float braidA = pow(.5 + .5 * cos((p.x + p.y) * 52.0 + uStageTime * .22 * uMotion), 14.0);
          float braidB = pow(.5 + .5 * cos((p.x - p.y) * 52.0 - uStageTime * .18 * uMotion), 14.0);
          float motif2 = (braidA + braidB) * .5;

          vec2 moireP = p * vec2(42.0, 28.0);
          float ga = .5 + .5 * cos(dot(moireP, vec2(1.0, .3)) + uStageTime * .16 * uMotion);
          float gb = .5 + .5 * cos(dot(moireP, vec2(-.45, 1.0)) - uStageTime * .13 * uMotion);
          float motif3 = pow(ga * gb, .65);

          vec3 motifInk = vec3(.89, .29, .23) * motif0 * w0
                        + vec3(.91, .73, .19) * motif1 * w1
                        + vec3(.18, .42, .77) * motif2 * w2
                        + vec3(.47, .85, .91) * motif3 * w3;
          color += motifInk * .036;
          float atmosphereVignette = 1.0 - .42 * smoothstep(.26, .86, length((vUv - .5) * vec2(.92, 1.08)));
          float floorFade = .42 + .58 * smoothstep(.02, .52, vUv.y);
          color *= atmosphereVignette * floorFade;
          float wipeX = mix(-.18, 1.18, uWipe);
          float wipeQ = vUv.x + uSweepSlope * (vUv.y - .5);
          float wipeSeam = exp(-abs(wipeQ - wipeX) * 34.0) * uTransition;
          float wipeWake = (1.0 - smoothstep(0.0, .16, abs(wipeQ - wipeX))) * uTransition;
          vec3 wipeInk = vec3(.89, .29, .23) * w0 + vec3(.91, .73, .19) * w1
                       + vec3(.18, .42, .77) * w2 + vec3(.47, .85, .91) * w3;
          color += wipeInk * (wipeSeam * .34 + wipeWake * .055);
          float scan = .5 + .5 * sin(vUv.y * 950.0);
          color += (scan - .5) * .004;
          color += (hash(floor(gl_FragCoord.xy)) - .5) * .006;
          float breath = .985 + .015 * sin(uTime * .37) * uMotion;
          gl_FragColor = vec4(color * breath, 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }
      `,
    });
    this.backdropMaterial = material;
    const backdrop = new THREE.Mesh(new THREE.PlaneGeometry(24, 16), material);
    backdrop.position.z = -3;
    backdrop.renderOrder = -100;
    this.root.add(backdrop);

    const frame = new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(-1.66, .83, -1), new THREE.Vector3(-1.48, .83, -1),
        new THREE.Vector3(-1.66, .83, -1), new THREE.Vector3(-1.66, .65, -1),
        new THREE.Vector3(1.66, .83, -1), new THREE.Vector3(1.48, .83, -1),
        new THREE.Vector3(1.66, .83, -1), new THREE.Vector3(1.66, .65, -1),
        new THREE.Vector3(-1.66, -.83, -1), new THREE.Vector3(-1.48, -.83, -1),
        new THREE.Vector3(-1.66, -.83, -1), new THREE.Vector3(-1.66, -.65, -1),
        new THREE.Vector3(1.66, -.83, -1), new THREE.Vector3(1.48, -.83, -1),
        new THREE.Vector3(1.66, -.83, -1), new THREE.Vector3(1.66, -.65, -1),
      ]),
      new THREE.LineBasicMaterial({ color: '#a9c1d2', transparent: true, opacity: .22 }),
    );
    this.root.add(frame);
  }

  private buildMotion(): void {
    this.particleField = new ParticleField(this.scene, {
      count: 95,
      color: '#8fb7c8',
      size: .012,
      bounds: new THREE.Vector3(3.6, 1.9, 1.2),
      speed: .16,
      opacity: .022,
      seed: 0x5707,
    });
    this.particleField.points.position.z = -1.4;
    this.motionHud = new MotionHud(this.overlay, {
      label: 'SWAP / PURE-t SIGNAL',
      code: 'XOR · 2:1 · σ₁ · I(n)',
      accent: CYAN,
    });
    this.motionSweep = this.motionHud.element.querySelector('.motion-hud__sweep') as HTMLElement;
    ['.motion-hud__label', '.motion-hud__time'].forEach(selector => {
      const el = this.motionHud.element.querySelector(selector) as HTMLElement;
      el.style.top = 'auto';
      el.style.bottom = '5.4%';
    });
    this.addDisposer(() => this.particleField.dispose());
    this.addDisposer(() => this.motionHud.dispose());
  }

  private buildDepth(): void {
    const accents = [RED, YELLOW, BLUE, CYAN];
    const frameSizes: [number, number][] = [[3.5, 1.55], [3.5, 1.72], [3.55, 1.76], [3.45, 1.72]];
    this.holoFrames = this.stages.map((stage, i) => {
      const frame = new HoloFrame(this.scene, frameSizes[i][0], frameSizes[i][1], accents[i]);
      frame.group.position.set(0, -.015, -.48);
      frame.group.name = `${stage.root.name}-holo-frame`;
      stage.root.add(frame.group);
      this.addDisposer(() => frame.dispose());
      return frame;
    });

    // A soft stage pool behind each diagram reads as a lit backdrop rather
    // than a flat coloured page, and gives the camera drift real parallax.
    const auraTexture = this.canvasTexture(512, 512, c => {
      const gradient = c.createRadialGradient(256, 246, 8, 256, 256, 250);
      gradient.addColorStop(0, '#ffffffa8');
      gradient.addColorStop(.28, '#ffffff38');
      gradient.addColorStop(.6, '#ffffff0c');
      gradient.addColorStop(1, '#ffffff00');
      c.fillStyle = gradient;
      c.fillRect(0, 0, 512, 512);
    });
    const rayTexture = this.canvasTexture(512, 512, c => {
      c.clearRect(0, 0, 512, 512);
      c.save();
      c.translate(256, 256);
      for (let i = 0; i < 22; i++) {
        c.rotate(TAU / 22);
        const gradient = c.createLinearGradient(0, 0, 252, 0);
        gradient.addColorStop(0, 'rgba(255,255,255,0)');
        gradient.addColorStop(.55, 'rgba(255,255,255,.035)');
        gradient.addColorStop(1, 'rgba(255,255,255,.16)');
        c.fillStyle = gradient;
        c.beginPath();
        c.moveTo(0, 0);
        c.lineTo(252, -7);
        c.lineTo(252, 7);
        c.closePath();
        c.fill();
      }
      c.restore();
      const core = c.createRadialGradient(256, 256, 2, 256, 256, 120);
      core.addColorStop(0, 'rgba(255,255,255,.22)');
      core.addColorStop(1, 'rgba(255,255,255,0)');
      c.fillStyle = core;
      c.fillRect(0, 0, 512, 512);
    });
    this.stageAuras = this.stages.map((stage, i) => {
      const material = new THREE.MeshBasicMaterial({
        map: auraTexture, color: accents[i], transparent: true, opacity: .1,
        depthWrite: false, blending: THREE.AdditiveBlending,
      });
      const aura = new THREE.Mesh(new THREE.PlaneGeometry(3.5, 2.15), material);
      aura.position.set(0, -.02, -.58);
      aura.renderOrder = -3;
      stage.root.add(aura);

      const floor = new THREE.Mesh(new THREE.PlaneGeometry(3.7, 2.15), material.clone());
      floor.material.opacity = .032;
      floor.position.set(0, -.5, -.012);
      floor.scale.set(1, .34, 1);
      aura.add(floor);

      const key = new THREE.PointLight(accents[i], 5.5, 9, 2);
      key.position.set(-.55, 1.35, 1.15);
      stage.root.add(key);
      return aura;
    });

    this.stageRays = this.stages.map((stage, i) => {
      const ray = new THREE.Mesh(
        new THREE.PlaneGeometry(4.2, 3.2),
        new THREE.MeshBasicMaterial({
          map: rayTexture, color: accents[i], transparent: true, opacity: .03,
          depthWrite: false, blending: THREE.AdditiveBlending,
        }),
      );
      ray.position.set(0, .06, -.62);
      ray.renderOrder = -3;
      stage.root.add(ray);
      return ray;
    });

    this.depthGrid = new DepthGrid(this.scene, 24, '#29465f', -1.08);
    this.depthGrid.mesh.position.z = -.72;
    this.root.add(this.depthGrid.mesh);
    this.addDisposer(() => this.depthGrid.dispose());

    this.orbitalRig = new OrbitalRig(this.scene, { radius: 2.04, color: CYAN, packets: 15, seed: 0x5707 });
    this.orbitalRig.group.position.set(0, -.02, -.82);
    this.orbitalRig.group.scale.setScalar(.76);
    this.root.add(this.orbitalRig.group);
    this.addDisposer(() => this.orbitalRig.dispose());
  }

  private buildXor(): void {
    const stage = this.xorStage;
    this.stageHeading(stage, '01  /  BIT PERMUTATION', RED);
    this.stageEquation(stage, '\\mathtt{0x46}\\oplus\\mathtt{0x4D}=\\mathtt{0x0B}', .5, .115, true);
    this.stageDeck(stage, 'F = FEMALE   ⊕   0x0B   ↔   M = MALE   /   ONLY b0 · b1 · b3 CHANGE');

    const glyph = (letter: string, word: string, byte: number, color: string) => this.canvasTexture(512, 512, c => {
      c.clearRect(0, 0, 512, 512);
      c.strokeStyle = `${color}22`;
      c.lineWidth = 1;
      for (let i = 0; i <= 8; i++) {
        const p = 56 + i * 50;
        c.beginPath(); c.moveTo(p, 42); c.lineTo(p, 392); c.stroke();
        c.beginPath(); c.moveTo(56, p - 14); c.lineTo(456, p - 14); c.stroke();
      }
      c.fillStyle = color;
      c.font = '500 268px "IBM Plex Mono", monospace';
      c.textAlign = 'center';
      c.textBaseline = 'middle';
      c.fillText(letter, 256, 190);
      c.font = '700 42px "IBM Plex Mono", monospace';
      c.fillText(word, 256, 366);
      c.font = '500 23px "IBM Plex Mono", monospace';
      c.fillStyle = '#eeeadebb';
      c.fillText(`ASCII / ${hex2(byte)}`, 256, 420);
      c.fillStyle = color;
      c.fillRect(92, 462, 328, 3);
    });

    const fMaterial = new THREE.MeshBasicMaterial({ map: glyph('F', 'FEMALE', F_BYTE, PAPER), transparent: true, depthWrite: false, side: THREE.DoubleSide });
    const mMaterial = new THREE.MeshBasicMaterial({ map: glyph('M', 'MALE', M_BYTE, PAPER), transparent: true, depthWrite: false, side: THREE.DoubleSide });
    const fGlyph = new THREE.Mesh(new THREE.PlaneGeometry(1.42, 1.42), fMaterial);
    const mGlyph = new THREE.Mesh(new THREE.PlaneGeometry(1.42, 1.42), mMaterial);
    // The extruded card's front bevel reaches z≈.016; keep the face planes
    // clear of it or they vanish as soon as the card starts to turn.
    fGlyph.position.z = .035;
    mGlyph.position.z = .035;

    const cardShape = new THREE.Shape();
    const cardW = .71;
    const cardH = .71;
    const cardR = .075;
    cardShape.moveTo(-cardW + cardR, -cardH);
    cardShape.lineTo(cardW - cardR, -cardH);
    cardShape.quadraticCurveTo(cardW, -cardH, cardW, -cardH + cardR);
    cardShape.lineTo(cardW, cardH - cardR);
    cardShape.quadraticCurveTo(cardW, cardH, cardW - cardR, cardH);
    cardShape.lineTo(-cardW + cardR, cardH);
    cardShape.quadraticCurveTo(-cardW, cardH, -cardW, cardH - cardR);
    cardShape.lineTo(-cardW, -cardH + cardR);
    cardShape.quadraticCurveTo(-cardW, -cardH, -cardW + cardR, -cardH);
    const cardGeometry = new THREE.ExtrudeGeometry(cardShape, {
      depth: .085, steps: 1, bevelEnabled: true, bevelSegments: 2,
      bevelSize: .018, bevelThickness: .016, curveSegments: 8,
    });
    cardGeometry.translate(0, 0, -.085);
    const makeIdentityCard = (color: string, glyph: GlyphFace, backSource: GlyphFace, halo: GlyphFace) => {
      const card = new THREE.Mesh(cardGeometry, new THREE.MeshStandardMaterial({
        color: '#111722', roughness: .3, metalness: .62,
        emissive: color, emissiveIntensity: .055,
      }));
      const edges = new THREE.LineSegments(
        new THREE.EdgesGeometry(cardGeometry, 32),
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: .48 }),
      );
      const backGlyph = backSource.clone();
      backGlyph.rotation.y = Math.PI;
      backGlyph.position.z = -.125;
      const group = new THREE.Group();
      group.add(card, edges, halo, glyph, backGlyph);
      return group;
    };

    const haloTexture = this.canvasTexture(256, 256, c => {
      const gradient = c.createRadialGradient(128, 128, 12, 128, 128, 128);
      gradient.addColorStop(0, '#ffffff88');
      gradient.addColorStop(.42, '#ffffff33');
      gradient.addColorStop(1, '#ffffff00');
      c.fillStyle = gradient;
      c.fillRect(0, 0, 256, 256);
    });
    const haloMaterial = (color: string) => new THREE.MeshBasicMaterial({
      map: haloTexture, color, transparent: true, opacity: .1, depthWrite: false,
      side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
    });
    const fHalo = new THREE.Mesh(new THREE.PlaneGeometry(1.5, 1.5), haloMaterial(RED));
    const mHalo = new THREE.Mesh(new THREE.PlaneGeometry(1.5, 1.5), haloMaterial(BLUE));
    fHalo.position.z = -.02;
    mHalo.position.z = -.02;
    const fIdentity = makeIdentityCard(RED, fGlyph, mGlyph, fHalo);
    const mIdentity = makeIdentityCard(BLUE, mGlyph, fGlyph, mHalo);
    fIdentity.position.set(-IDENTITY_HOME_X, IDENTITY_HOME_Y, 0);
    mIdentity.position.set(IDENTITY_HOME_X, IDENTITY_HOME_Y, 0);
    stage.root.add(fIdentity, mIdentity);

    // Ghosted role trails: two delayed silhouettes per card plus a faint
    // flight arc turn the exchange into a swept 3D move instead of a slide.
    const identityGhosts: Pair<IdentityGhost[]> = [[], []];
    const identityArcs: XorVisual['identityArcs'] = [];
    const flightArc = (from: THREE.Vector3, control: THREE.Vector3, to: THREE.Vector3, color: string) => {
      const curve = new THREE.QuadraticBezierCurve3(from, control, to);
      const arc = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(curve.getPoints(48)),
        new THREE.LineDashedMaterial({
          color, transparent: true, opacity: 0, dashSize: .035, gapSize: .05,
          depthWrite: false, blending: THREE.AdditiveBlending,
        }),
      );
      arc.computeLineDistances();
      arc.renderOrder = 6;
      stage.root.add(arc);
      return arc;
    };
    identityArcs.push(
      flightArc(
        new THREE.Vector3(-IDENTITY_HOME_X, IDENTITY_HOME_Y, 0),
        new THREE.Vector3(0, IDENTITY_HOME_Y + .60, .58 * 2),
        new THREE.Vector3(IDENTITY_HOME_X, IDENTITY_HOME_Y, 0),
        RED,
      ),
      flightArc(
        new THREE.Vector3(IDENTITY_HOME_X, IDENTITY_HOME_Y, 0),
        new THREE.Vector3(0, IDENTITY_HOME_Y + .10, -.34 * 2),
        new THREE.Vector3(-IDENTITY_HOME_X, IDENTITY_HOME_Y, 0),
        BLUE,
      ),
    );
    [RED, BLUE].forEach((color, cardIndex) => {
      const frontSource = cardIndex === 0 ? fMaterial : mMaterial;
      const backSource = cardIndex === 0 ? mMaterial : fMaterial;
      for (let trail = 0; trail < IDENTITY_TRAIL_COUNT; trail++) {
        const group = new THREE.Group();
        const shell = new THREE.Mesh(cardGeometry, new THREE.MeshBasicMaterial({
          color, transparent: true, opacity: 0, depthWrite: false,
          side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
        }));
        const edge = new THREE.LineSegments(
          new THREE.EdgesGeometry(cardGeometry, 32),
          new THREE.LineBasicMaterial({
            color, transparent: true, opacity: 0, depthWrite: false,
            blending: THREE.AdditiveBlending,
          }),
        );
        // The trail keeps its face: at low opacity the F/M glyph read as an
        // afterimage of the role that is leaving the slot.
        const glyphMaterial = (source: THREE.MeshBasicMaterial) => new THREE.MeshBasicMaterial({
          map: source.map, color, transparent: true, opacity: 0, depthWrite: false,
          blending: THREE.AdditiveBlending,
        });
        const glyph = new THREE.Mesh(new THREE.PlaneGeometry(1.42, 1.42), glyphMaterial(frontSource));
        glyph.position.z = .035;
        const backGlyph = new THREE.Mesh(new THREE.PlaneGeometry(1.42, 1.42), glyphMaterial(backSource));
        backGlyph.rotation.y = Math.PI;
        backGlyph.position.z = -.125;
        shell.renderOrder = 8;
        edge.renderOrder = 9;
        glyph.renderOrder = 10;
        backGlyph.renderOrder = 10;
        group.visible = false;
        group.add(shell, edge, glyph, backGlyph);
        stage.root.add(group);
        identityGhosts[cardIndex].push({ group, shell, edge, glyph, backGlyph });
      }
    });
    // Landing rings mark the two slots at the instant a role arrives in them.
    const identityRings = [-IDENTITY_HOME_X, IDENTITY_HOME_X].map((x, slot) => {
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(.43, .49, 64),
        new THREE.MeshBasicMaterial({
          color: slot === 0 ? BLUE : RED, transparent: true, opacity: 0, depthWrite: false,
          side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
        }),
      );
      ring.position.set(x, IDENTITY_HOME_Y, .05);
      ring.visible = false;
      ring.renderOrder = 10;
      stage.root.add(ring);
      return ring;
    });

    // Role tether: a live bezier re-routes between the two cards as they trade
    // places. Two packets ride it in opposite directions, so the hand-off stays
    // readable even while the faces are edge-on. The geometry is authored once
    // and re-pointed per frame.
    const identityBridgeCurve = new THREE.CubicBezierCurve3(
      new THREE.Vector3(-IDENTITY_HOME_X, IDENTITY_HOME_Y + .06, .18),
      new THREE.Vector3(-.4, .82, .5),
      new THREE.Vector3(.4, .82, .5),
      new THREE.Vector3(IDENTITY_HOME_X, IDENTITY_HOME_Y + .06, .18),
    );
    const bridgePositions = new Float32Array((IDENTITY_BRIDGE_SEGMENTS + 1) * 3);
    const bridgeGeometry = new THREE.BufferGeometry();
    bridgeGeometry.setAttribute('position', new THREE.BufferAttribute(bridgePositions, 3));
    for (let s = 0; s <= IDENTITY_BRIDGE_SEGMENTS; s++) {
      const point = identityBridgeCurve.getPoint(s / IDENTITY_BRIDGE_SEGMENTS);
      bridgePositions.set([point.x, point.y, point.z], s * 3);
    }
    const identityBridge = new THREE.Line(
      bridgeGeometry,
      new THREE.LineBasicMaterial({
        color: YELLOW, transparent: true, opacity: 0, depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
    );
    identityBridge.frustumCulled = false;
    identityBridge.renderOrder = 12;
    const makeBridgeHead = (color: string) => {
      const head = new THREE.Mesh(
        new THREE.SphereGeometry(.042, 16, 12),
        new THREE.MeshBasicMaterial({
          color, transparent: true, opacity: 0, depthWrite: false,
          blending: THREE.AdditiveBlending,
        }),
      );
      head.visible = false;
      head.renderOrder = 13;
      return head;
    };
    const identityBridgeHead = makeBridgeHead(RED);
    const identityBridgeTwin = makeBridgeHead(BLUE);
    stage.root.add(identityBridge, identityBridgeHead, identityBridgeTwin);

    // The S07 iris opens out of the singularity, so the stage is born as a
    // lit core that splits into the F/M cards instead of presenting a black frame.
    this.entryCore = new THREE.Mesh(
      new THREE.PlaneGeometry(1.5, 1.5),
      new THREE.MeshBasicMaterial({
        map: haloTexture, color: PAPER, transparent: true, opacity: 0,
        depthWrite: false, blending: THREE.AdditiveBlending,
      }),
    );
    this.entryCore.position.set(0, .22, .16);
    this.entryCore.renderOrder = 11;
    stage.root.add(this.entryCore);

    const xorSprite = this.textSprite('⊕', YELLOW, 104);
    xorSprite.position.set(0, .28, .08);
    xorSprite.scale.set(.48, .3, 1);
    stage.root.add(xorSprite);

    // The complete 256-byte space sits behind the proof as a fine bit lattice;
    // F, M and the XOR result are pinned in their exact byte cells.
    this.xorGridMaterial = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: {
        uTime: { value: 0 },
        uFlips: { value: 0 },
        uEntry: { value: 0 },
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
        uniform float uFlips;
        uniform float uEntry;
        const vec3 PAPER = vec3(.95, .93, .89);
        const vec3 RED = vec3(.89, .29, .23);
        const vec3 BLUE = vec3(.18, .42, .77);
        const vec3 GOLD = vec3(.91, .73, .19);
        const vec3 CYAN = vec3(.47, .85, .91);
        void main() {
          vec2 cellUv = vUv * 16.0;
          vec2 cell = floor(cellUv);
          vec2 f = fract(cellUv);
          float edge = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
          float border = 1.0 - smoothstep(0.0, 0.11, edge);
          float index = cell.x + cell.y * 16.0;
          float cellF = 1.0 - step(0.5, abs(index - 70.0));
          float cellM = 1.0 - step(0.5, abs(index - 77.0));
          float cellX = 1.0 - step(0.5, abs(index - 11.0));
          float highlight = max(cellF, max(cellM, cellX));
          float rowIndex = floor(vUv.y * 16.0);
          float rowF = 1.0 - step(0.5, abs(rowIndex - 4.0));
          float rowX = 1.0 - step(0.5, rowIndex);
          float bit0 = mod(index, 2.0);
          float bit1 = mod(floor(index / 2.0), 2.0);
          float bit3 = mod(floor(index / 8.0), 2.0);
          float bits = bit0 * .10 + bit1 * .08 + bit3 * .06;
          vec3 color = vec3(.004, .007, .012);
          color += vec3(.18, .30, .34) * border * .34;
          color += (RED * rowF * .045 + GOLD * rowX * .055) * (1.0 - border);
          color += RED * cellF * .55 + BLUE * cellM * .55 + GOLD * cellX * .65;
          color += PAPER * highlight * (1.0 - smoothstep(.02, .11, edge)) * .28;
          color += CYAN * bits * (1.0 - border) * .16;

          // The three annotated bytes carry their exact bit patterns as mini
          // columns; changed bits b0/b1/b3 are gold, the rest paper.
          float value = cellF * 70.0 + cellM * 77.0 + cellX * 11.0;
          float bitIndex = floor(f.x * 8.0);
          float bitSub = fract(f.x * 8.0);
          float bitSet = mod(floor(value / pow(2.0, bitIndex)), 2.0);
          float barMask = step(.18, f.y) * step(f.y, .18 + bitSet * .58)
            * step(.16, bitSub) * step(bitSub, .84);
          float changed = step(bitIndex, .5) + step(abs(bitIndex - 1.0), .5) + step(abs(bitIndex - 3.0), .5);
          color += highlight * (PAPER * barMask * .36 + GOLD * barMask * changed * .52);

          // A permutation front sweeps the byte space; a slower row front
          // follows the 0x00/0x40 annotated bands.
          float front = exp(-pow((vUv.x - fract(uTime * .085) - .5) * 6.0, 2.0));
          float rowFront = exp(-pow((vUv.y - fract(uTime * .17) - .5) * 11.0, 2.0));
          color += CYAN * front * (.06 + .05 * rowF);
          color += GOLD * rowFront * .04;
          color *= 1.0 + uFlips * .10 + .05 * sin(uTime * 1.7);
          float edgeA = smoothstep(0.0, .055, vUv.x) * smoothstep(0.0, .055, 1.0 - vUv.x)
                      * smoothstep(0.0, .075, vUv.y) * smoothstep(0.0, .075, 1.0 - vUv.y);
          gl_FragColor = vec4(color, (.30 + .08 * uEntry) * edgeA);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }
      `,
    });
    const xorGrid = new THREE.Mesh(new THREE.PlaneGeometry(2.8, 1.9), this.xorGridMaterial);
    xorGrid.position.set(0, .25, -.62);
    xorGrid.renderOrder = -2;
    stage.root.add(xorGrid);

    const latticeLabel = (text: string, color: string, x: number, y: number, scale: number) => {
      const sprite = this.textSprite(text, color, 44);
      sprite.scale.set(scale, scale * .625, 1);
      sprite.position.set(x, y, -.44);
      stage.root.add(sprite);
      return sprite;
    };
    latticeLabel('0x40 ROW', PAPER, -1.23, -.166, .48);
    latticeLabel('0x00 ROW', YELLOW, -1.23, -.641, .42);
    const cellTag = (text: string, color: string, x: number, y: number) => {
      const sprite = this.textSprite(text, color, 52, true);
      sprite.scale.set(.24, .15, 1);
      sprite.position.set(x, y, -.42);
      stage.root.add(sprite);
      return sprite;
    };
    cellTag('46', PAPER, -.263, -.166);
    cellTag('4D', PAPER, .963, -.166);
    cellTag('0B', PAPER, .613, -.641);

    const latticePaths: XorVisual['latticePaths'] = [
      new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(-.44, .3, .16),
        new THREE.Vector3(-.7, -.08, -.18),
        new THREE.Vector3(-.263, -.166, -.5),
      ),
      new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(.44, .3, .16),
        new THREE.Vector3(.95, -.08, -.18),
        new THREE.Vector3(.963, -.166, -.5),
      ),
      new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(0, .26, .18),
        new THREE.Vector3(.12, -.42, -.2),
        new THREE.Vector3(.613, -.641, -.5),
      ),
    ];
    const latticeColors = [RED, BLUE, YELLOW];
    const latticeLanes: XorVisual['latticeLanes'] = [];
    const latticePackets: XorVisual['latticePackets'] = [];
    latticePaths.forEach((path, index) => {
      const lane = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(path.getPoints(64)),
        new THREE.LineDashedMaterial({
          color: latticeColors[index], transparent: true, opacity: .22,
          dashSize: .03, gapSize: .045, depthWrite: false,
          blending: THREE.AdditiveBlending,
        }),
      );
      lane.computeLineDistances();
      lane.renderOrder = 6;
      const packet = new THREE.Mesh(
        new THREE.OctahedronGeometry(.032, 0),
        new THREE.MeshBasicMaterial({
          color: latticeColors[index], transparent: true, opacity: .8,
          depthWrite: false, blending: THREE.AdditiveBlending,
        }),
      );
      packet.renderOrder = 7;
      stage.root.add(lane, packet);
      latticeLanes.push(lane);
      latticePackets.push(packet);
    });

    const cue = this.timing(42);
    const fKeyword = this.keyword(42, 'F');
    const mKeyword = this.keyword(42, 'M');
    let starts = [cue.start + .22 * (cue.end - cue.start), cue.start + .5 * (cue.end - cue.start), cue.start + .76 * (cue.end - cue.start)];
    if (fKeyword && mKeyword && fKeyword.start < mKeyword.start) {
      starts = [fKeyword.start, (fKeyword.start + mKeyword.start) / 2, mKeyword.start];
    }
    const duration = Math.max(.08, Math.min(.26, (starts[2] - starts[0]) / 3));
    this.flipEvents = FLIP_BITS.map((bit, i) => ({ bit, start: starts[i], duration, color: [RED, YELLOW, BLUE][i] }));

    const paths: THREE.QuadraticBezierCurve3[] = [];
    const markers: THREE.Mesh[] = [];
    [.56, .32, .08].forEach((y, i) => {
      const path = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(-.43, y, .08),
        new THREE.Vector3(0, y + .2, .3),
        new THREE.Vector3(.43, y, .08),
      );
      paths.push(path);
      const trail = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(path.getPoints(48)),
        new THREE.LineDashedMaterial({ color: this.flipEvents[i].color, transparent: true, opacity: .24, dashSize: .035, gapSize: .035 }),
      );
      trail.computeLineDistances();
      stage.root.add(trail);
      const marker = new THREE.Mesh(
        new THREE.OctahedronGeometry(.055, 0),
        new THREE.MeshBasicMaterial({ color: this.flipEvents[i].color, transparent: true, opacity: .95 }),
      );
      marker.visible = false;
      markers.push(marker);
      stage.root.add(marker);
    });

    const fSourceTag = this.textSprite('Fᵢ', RED, 44);
    fSourceTag.position.set(-.54, .34, .12);
    fSourceTag.scale.set(.22, .1375, 1);
    const mSourceTag = this.textSprite('Mᵢ', BLUE, 44);
    mSourceTag.position.set(.54, .34, .12);
    mSourceTag.scale.set(.22, .1375, 1);
    stage.root.add(fSourceTag, mSourceTag);

    const provenancePaths: THREE.CatmullRomCurve3[] = [];
    const provenanceLanes: XorVisual['provenanceLanes'] = [];
    const provenancePackets: XorVisual['provenancePackets'] = [];
    const operandPaths: XorVisual['operandPaths'] = [];
    const operandLanes: XorVisual['operandLanes'] = [];
    const operandPackets: XorVisual['operandPackets'] = [];
    const makeProvenanceLane = (curve: THREE.CatmullRomCurve3, segments: number, color: THREE.ColorRepresentation) => {
      const lane = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(curve.getPoints(segments)),
        new THREE.LineDashedMaterial({
          color, transparent: true, opacity: 0,
          dashSize: .025, gapSize: .038, depthWrite: false,
          blending: THREE.AdditiveBlending,
        }),
      );
      lane.computeLineDistances();
      lane.geometry.setDrawRange(0, 0);
      lane.renderOrder = 10;
      return lane;
    };
    const makeProvenancePacket = (color: THREE.ColorRepresentation, size: number) => {
      const packet = new THREE.Mesh(
        new THREE.OctahedronGeometry(size, 0),
        new THREE.MeshBasicMaterial({
          color, transparent: true, opacity: 0,
          depthWrite: false, blending: THREE.AdditiveBlending,
        }),
      );
      packet.visible = false;
      packet.renderOrder = 14;
      return packet;
    };
    this.flipEvents.forEach((event, i) => {
      const displayIndex = 7 - event.bit;
      const targetX = (displayIndex - 3.5) * .255;
      const provenance = new THREE.CatmullRomCurve3([
        new THREE.Vector3(0, .28, .14),
        new THREE.Vector3(targetX * .42, -.04 - i * .045, .3),
        new THREE.Vector3(targetX, -.48, .15),
      ]);
      const lane = makeProvenanceLane(provenance, 72, event.color);
      const packet = makeProvenancePacket(event.color, .035);
      const sources: Pair<THREE.CatmullRomCurve3> = [
        new THREE.CatmullRomCurve3([
          new THREE.Vector3(-.68, .22, .16),
          new THREE.Vector3(-.36, .31 + i * .035, .24),
          new THREE.Vector3(0, .28, .14),
        ]),
        new THREE.CatmullRomCurve3([
          new THREE.Vector3(.68, .22, .16),
          new THREE.Vector3(.36, .31 + i * .035, .24),
          new THREE.Vector3(0, .28, .14),
        ]),
      ];
      const sourceLanes: Pair<ProvenanceLine> = [
        makeProvenanceLane(sources[0], 32, event.color),
        makeProvenanceLane(sources[1], 32, event.color),
      ];
      const sourcePackets: Pair<ProvenancePacket> = [
        makeProvenancePacket(event.color, .027),
        makeProvenancePacket(event.color, .027),
      ];
      provenancePaths.push(provenance);
      provenanceLanes.push(lane);
      provenancePackets.push(packet);
      operandPaths.push(sources);
      operandLanes.push(sourceLanes);
      operandPackets.push(sourcePackets);
      stage.root.add(lane, packet, ...sourceLanes, ...sourcePackets);
    });

    this.zeroTexture = this.canvasTexture(128, 128, c => {
      c.clearRect(0, 0, 128, 128);
      c.fillStyle = PAPER;
      c.font = '500 82px "IBM Plex Mono", monospace';
      c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText('0', 64, 68);
    });
    this.oneTexture = this.canvasTexture(128, 128, c => {
      c.clearRect(0, 0, 128, 128);
      c.fillStyle = PAPER;
      c.font = '500 82px "IBM Plex Mono", monospace';
      c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText('1', 64, 68);
    });

    const cells: XorVisual['cells'] = [];
    const digits: THREE.Sprite[] = [];
    for (let i = 0; i < 8; i++) {
      const bit = 7 - i;
      const eventIndex = FLIP_BITS.indexOf(bit as typeof FLIP_BITS[number]);
      const color = eventIndex >= 0 ? this.flipEvents[eventIndex].color : '#9ba8b2';
      const cellGeometry = new THREE.BoxGeometry(.205, .285, .12);
      const cell = new THREE.Mesh(
        cellGeometry,
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: eventIndex >= 0 ? .9 : .58 }),
      );
      cell.position.set((i - 3.5) * .255, -.415, .04);
      cell.userData.bit = bit;
      const edges = new THREE.LineSegments(
        new THREE.EdgesGeometry(cellGeometry),
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: .55 }),
      );
      cell.add(edges);
      const digit = new THREE.Sprite(new THREE.SpriteMaterial({ map: this.oneTexture, transparent: true, depthTest: true, depthWrite: false }));
      digit.scale.set(.15, .15, 1);
      digit.position.z = .066;
      digit.renderOrder = 20;
      cell.add(digit);
      cells.push(cell);
      digits.push(digit);
      stage.root.add(cell);
    }
    stage.root.add(line([new THREE.Vector3(-1.08, -.80, 0), new THREE.Vector3(1.08, -.80, 0)], '#eeeade', .22));

    const sparksPerFlip = SPARK_PER_FLIP;
    const sparkPositions = new Float32Array(this.flipEvents.length * sparksPerFlip * 3);
    const sparkColors = new Float32Array(sparkPositions.length);
    const sparkSeeds = new Float32Array(sparkPositions.length);
    sparkPositions.fill(999);
    this.flipEvents.forEach((event, eventIndex) => {
      const color = new THREE.Color(event.color);
      for (let j = 0; j < sparksPerFlip; j++) {
        const offset = (eventIndex * sparksPerFlip + j) * 3;
        sparkColors[offset] = color.r;
        sparkColors[offset + 1] = color.g;
        sparkColors[offset + 2] = color.b;
        sparkSeeds[offset] = j / sparksPerFlip * TAU + eventIndex * 1.73 + .16 * Math.sin(j * 2.31);
        sparkSeeds[offset + 1] = .34 + .52 * fract(Math.sin((j + 1) * 12.9898 + eventIndex * 78.233) * 43758.5453);
        sparkSeeds[offset + 2] = .07 * fract(Math.sin((j + 1) * 39.346 + eventIndex * 11.135) * 43758.5453);
      }
    });
    const sparkGeometry = new THREE.BufferGeometry();
    sparkGeometry.setAttribute('position', new THREE.BufferAttribute(sparkPositions, 3));
    sparkGeometry.setAttribute('color', new THREE.BufferAttribute(sparkColors, 3));
    const sparks = new THREE.Points(sparkGeometry, new THREE.PointsMaterial({
      size: 2.3, vertexColors: true, transparent: true, opacity: .9,
      depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    sparks.frustumCulled = false;
    sparks.renderOrder = 24;
    stage.root.add(sparks);

    let ghostValue = F_BYTE;
    const byteGhostValues: number[] = [];
    const byteGhosts = this.flipEvents.map(event => {
      ghostValue ^= 1 << event.bit;
      byteGhostValues.push(ghostValue);
      const ghost = this.textSprite(hex2(ghostValue), new THREE.Color(event.color).getStyle(), 58, true);
      ghost.scale.set(.34, .2125, 1);
      ghost.material.opacity = 0;
      ghost.visible = false;
      stage.root.add(ghost);
      return ghost;
    });
    // A second, mirrored byte afterimage per flip keeps the XOR provenance
    // busy without adding another readable value to the main row.
    const byteGhostEchoes = byteGhostValues.map((value, index) => {
      const event = this.flipEvents[index];
      const ghost = this.textSprite(hex2(value), new THREE.Color(event.color).getStyle(), 46, true);
      ghost.scale.set(.26, .1625, 1);
      ghost.material.opacity = 0;
      ghost.visible = false;
      ghost.renderOrder = 18;
      stage.root.add(ghost);
      return ghost;
    });

    const readout = this.place(stage, this.terminal([
      `F ${hex2(F_BYTE)} ${binary8(F_BYTE)}  ⊕  ${hex2(XOR_BYTE)} ${binary8(XOR_BYTE)}`,
      `M ${hex2(M_BYTE)} ${binary8(M_BYTE)}  ·  POPCOUNT(${hex2(XOR_BYTE)}) = 3`,
    ], .5, .225, 's07-xor-readout'), .5, .225, 'center');
    readout.style.fontSize = 'clamp(9px, .62vw, 12px)';
    readout.style.maxWidth = '44vw';
    readout.style.textAlign = 'center';
    // The live XOR/role readout lives in the clear band under the bit strip so
    // the lifting cards never sit on top of their own byte binding.
    const liveByte = this.stageLabel(stage, '', .5, .765, 'center');
    const liveFlips = this.stageLabel(stage, '', .5, .802, 'center');
    liveByte.style.color = PAPER;
    liveFlips.style.color = YELLOW;
    liveByte.style.fontSize = 'clamp(10px, .88vw, 17px)';
    liveFlips.style.fontSize = 'clamp(8px, .58vw, 11px)';
    const liveProvenance = this.stageLabel(stage, '', .06, .43);
    liveProvenance.style.color = '#eeeade99';
    liveProvenance.style.fontSize = 'clamp(8px, .5vw, 10px)';
    liveProvenance.style.letterSpacing = '.02em';
    liveProvenance.style.maxWidth = '9vw';
    liveProvenance.style.whiteSpace = 'pre-line';
    const byteDump = document.createElement('div');
    byteDump.style.cssText = 'position:absolute;display:grid;gap:2px;padding:5px 8px 6px;border-left:2px solid #e34b3f88;background:linear-gradient(90deg,#05070ad9,#05070a99 78%,#05070a00);font:400 clamp(9px,.62vw,12px)/1.4 "IBM Plex Mono",monospace;letter-spacing:.04em;text-transform:none;text-shadow:0 1px 8px #000;white-space:nowrap;';
    const byteDumpTitle = document.createElement('div');
    byteDumpTitle.textContent = 'BYTE LATTICE / 0x00–0xFF';
    byteDumpTitle.style.cssText = 'color:#e34b3f;letter-spacing:.13em;';
    const byteDumpRowF = document.createElement('div');
    byteDumpRowF.innerHTML = '<span style="color:#e34b3f">0x40</span> · F <b>46</b>  M <b>4D</b>';
    const byteDumpRowX = document.createElement('div');
    byteDumpRowX.innerHTML = '<span style="color:#e8b930">0x00</span> · XOR <b>0B</b>';
    const byteDumpBits = document.createElement('div');
    byteDumpBits.textContent = 'F 0100 0110 · M 0100 1101\n⊕ 0000 1011';
    byteDumpBits.style.cssText = 'color:#eeeade99;font-size:.92em;white-space:pre-line;';
    const byteDumpPop = document.createElement('div');
    byteDumpPop.textContent = 'POPCOUNT(0x0B) = 3 · b0 b1 b3';
    byteDumpPop.style.cssText = 'color:#eeeade66;font-size:.9em;';
    byteDump.append(byteDumpTitle, byteDumpRowF, byteDumpRowX, byteDumpBits, byteDumpPop);
    this.place(stage, byteDump, .035, .245);

    const rowKey = document.createElement('div');
    rowKey.style.cssText = 'position:absolute;display:grid;gap:2px;padding:5px 9px 6px;border-right:2px solid #e8b93088;background:linear-gradient(90deg,#05070a00,#05070a99 24%,#05070ad9);font:400 clamp(9px,.62vw,12px)/1.4 "IBM Plex Mono",monospace;letter-spacing:.04em;text-transform:none;text-shadow:0 1px 8px #000;white-space:nowrap;text-align:right;';
    const rowKeyTitle = document.createElement('div');
    rowKeyTitle.textContent = 'LATTICE ROW KEY';
    rowKeyTitle.style.cssText = 'color:#e8b930;letter-spacing:.13em;';
    const rowKeyF = document.createElement('div');
    rowKeyF.innerHTML = '<span style="color:#e34b3f">0x40</span> · F <b>46</b> · M <b>4D</b>';
    const rowKeyX = document.createElement('div');
    rowKeyX.innerHTML = '<span style="color:#e8b930">0x00</span> · XOR <b>0B</b>';
    rowKey.append(rowKeyTitle, rowKeyF, rowKeyX);
    this.place(stage, rowKey, .945, .40, 'right');

    const commitLedger = document.createElement('div');
    commitLedger.style.cssText = 'position:absolute;display:grid;gap:2px;padding:5px 8px 6px;border-left:2px solid #e8b93088;background:linear-gradient(90deg,#05070ad9,#05070a99 78%,#05070a00);font:400 clamp(9px,.62vw,12px)/1.4 "IBM Plex Mono",monospace;letter-spacing:.04em;text-transform:none;text-shadow:0 1px 8px #000;white-space:nowrap;';
    const ledgerTitle = document.createElement('div');
    ledgerTitle.textContent = 'COMMIT LEDGER / XOR';
    ledgerTitle.style.cssText = 'color:#e8b930;letter-spacing:.13em;';
    commitLedger.append(ledgerTitle);
    this.commitRows = [];
    ([['b0', '0→1'], ['b1', '1→0'], ['b3', '0→1']] as const).forEach(([bit, change]) => {
      const row = document.createElement('div');
      row.style.cssText = 'display:grid;grid-template-columns:3.2em 2.4em 5.4em;gap:6px;color:#eeeadeaa;';
      const label = document.createElement('span');
      label.textContent = `${bit} ${change}`;
      const status = document.createElement('span');
      status.textContent = 'PENDING';
      status.style.cssText = 'color:#eeeade66;text-align:right;';
      row.append(label, status);
      commitLedger.append(row);
      this.commitRows.push({ label, status });
    });
    this.commitSummary = document.createElement('div');
    this.commitSummary.textContent = 'COMMITS 0 / 3 · POPCOUNT 3';
    this.commitSummary.style.cssText = 'color:#eeeade77;font-size:.92em;';
    commitLedger.append(this.commitSummary);
    this.place(stage, commitLedger, .035, .47);
    const bitRow = document.createElement('div');
    bitRow.style.cssText = 'position:absolute;display:flex;transform:translateY(-100%);pointer-events:none;';
    for (let i = 0; i < 8; i++) {
      const cell = document.createElement('span');
      cell.textContent = `b${7 - i}`;
      cell.style.cssText = 'flex:1;text-align:center;color:#eeeade88;font-size:clamp(7px,.5vw,10px);letter-spacing:.04em;line-height:1.2;';
      bitRow.append(cell);
    }
    stage.overlayRoot.append(bitRow);
    this.stageLabel(stage, 'MASK 0x0B  ·  b0 b1 b3', .92, .645, 'right').style.color = '#eeeade88';
    this.sealStageContent(stage, STAGE_CONTENT_Y[0]);

    this.xor = {
      cells, digits, markers, paths, provenancePaths, provenanceLanes, provenancePackets,
      operandPaths, operandLanes, operandPackets, sparks, sparkSeeds, byteGhosts, byteGhostEchoes,
      latticePaths, latticeLanes, latticePackets,
      identities: [fIdentity, mIdentity],
      identityBridge, identityBridgeCurve, identityBridgeHead, identityBridgeTwin,
      identityGhosts, identityArcs, identityRings, xorSymbol: xorSprite,
      fHalo, mHalo, bitRow, liveByte, liveFlips, liveProvenance,
    };
  }

  /**
   * The identity exchange owns the gap between the last XOR commit and the
   * clock hand-off; both the cards and the camera read this one window.
   */
  private identityWindow(): { start: number; end: number } {
    const identityCue = this.timing(42);
    const start = Math.max(identityCue.end, ...this.flipEvents.map(event => event.start + event.duration * XOR_COMMIT));
    const nextTransition = this.timing(44).start - TRANSITION_LEAD;
    // Settle with a beat to spare so the swapped slots read before the wipe.
    const end = Math.max(start + .001, Math.min(start + 1.38, this.timing(43).end - .12, nextTransition - .12));
    return { start, end };
  }

  private updateXor(t: number): void {
    const { value, completed } = xorValueAt(t, this.flipEvents);
    const reduced = this.ctx.reducedMotion;
    this.xorGridMaterial.uniforms.uTime.value = reduced ? 0 : t;
    this.xorGridMaterial.uniforms.uFlips.value = completed;
    this.xorGridMaterial.uniforms.uEntry.value = this.entryProgress(0, t);
    const identity = this.identityWindow();
    const identityStart = identity.start;
    const identityEnd = identity.end;
    // The choreography runs on its own compact clock so the cards are already
    // mirrored and legible while the cue window is still open.
    const swapU = reduced ? (t >= identityStart ? 1 : 0) : clamp01((t - identityStart) / Math.max(.001, identityEnd - identityStart));
    const choreoU = reduced ? swapU : clamp01(swapU / IDENTITY_CHOREO_SPAN);
    const swapPulse = reduced ? 0 : Math.sin(Math.PI * choreoU);
    const swapLive = !reduced && choreoU > .004 && choreoU < .997;
    // Trails and the tether only exist while the roles are actually in flight.
    const trailActivity = swapLive ? Math.sin(Math.PI * clamp01((choreoU - .01) / .9)) : 0;
    const bridgeWindow = swapLive
      ? smooth(clamp01(choreoU / .10)) * (1 - smooth(clamp01((choreoU - .85) / .14)))
      : 0;
    const entry = this.entryProgress(0, t);
    const birth = reduced ? 1 : smoother(entry);
    const cardScale = reduced ? 1 : lerp(.42, 1, birth);
    this.xor.identities.forEach((identityCard, i) => {
      const pose = identityPose(i, choreoU, SWAP_POSE);
      // The byte and colour stay welded to the role: only the slot changes.
      this.identityTint.set(i === 0 ? RED : BLUE);
      identityCard.traverse(child => {
        const renderable = child as THREE.Mesh;
        if (renderable.material instanceof THREE.MeshStandardMaterial) {
          renderable.material.emissive.copy(this.identityTint);
          renderable.material.emissiveIntensity = .055 + .06 * pose.arc + .02 * pose.flip;
        }
        if (renderable.material instanceof THREE.LineBasicMaterial) {
          renderable.material.color.copy(this.identityTint);
          renderable.material.opacity = .48 + .26 * pose.arc;
        }
      });
      identityCard.position.set(pose.x, pose.y, pose.z);
      identityCard.rotation.set(pose.rx, pose.ry, pose.rz);
      identityCard.scale.setScalar(pose.scale * cardScale * .79);
      if (i === 0) this.xor.fHalo.material.color.copy(this.identityTint);
      else this.xor.mHalo.material.color.copy(this.identityTint);
      this.xor.identityGhosts[i].forEach((ghost, trail) => {
        const trailStrength = trailActivity * (trail === 0 ? 1 : .55);
        ghost.group.visible = trailStrength > .01;
        if (!ghost.group.visible) return;
        const ghostPose = identityPose(i, clamp01(choreoU - (trail + 1) * IDENTITY_TRAIL_DELAY), SWAP_GHOST_POSE);
        ghost.group.position.set(ghostPose.x, ghostPose.y, ghostPose.z);
        ghost.group.rotation.set(ghostPose.rx, ghostPose.ry, ghostPose.rz);
        ghost.group.scale.setScalar(ghostPose.scale * cardScale * .79 * (1 - .02 * (trail + 1)));
        const ghostTint = i === 0 ? RED : BLUE;
        ghost.shell.material.color.set(ghostTint);
        ghost.shell.material.opacity = trailStrength * .012;
        ghost.edge.material.color.set(ghostTint);
        ghost.edge.material.opacity = trailStrength * .24;
        ghost.glyph.material.color.set(ghostTint);
        ghost.glyph.material.opacity = trailStrength * .11;
        ghost.backGlyph.material.color.set(ghostTint);
        ghost.backGlyph.material.opacity = trailStrength * .11;
      });
    });
    // Re-route the role tether between the live card anchors and lift its arch
    // with the exchange, so the two role packets visibly trade sides.
    const cardA = this.xor.identities[0];
    const cardB = this.xor.identities[1];
    const bridgeCurve = this.xor.identityBridgeCurve;
    const bridgeMidX = (cardA.position.x + cardB.position.x) * .5;
    const bridgeLift = .30 + .40 * swapPulse;
    bridgeCurve.v0.set(cardA.position.x, cardA.position.y + .05, cardA.position.z + .16);
    bridgeCurve.v3.set(cardB.position.x, cardB.position.y + .05, cardB.position.z + .16);
    bridgeCurve.v1.set(lerp(cardA.position.x, bridgeMidX, .62), .22 + bridgeLift, .48);
    bridgeCurve.v2.set(lerp(cardB.position.x, bridgeMidX, .62), .22 + bridgeLift, .48);
    const bridgeAttribute = this.xor.identityBridge.geometry.getAttribute('position') as THREE.BufferAttribute;
    for (let s = 0; s <= IDENTITY_BRIDGE_SEGMENTS; s++) {
      bridgeCurve.getPoint(s / IDENTITY_BRIDGE_SEGMENTS, this.bridgeScratch);
      bridgeAttribute.setXYZ(s, this.bridgeScratch.x, this.bridgeScratch.y, this.bridgeScratch.z);
    }
    bridgeAttribute.needsUpdate = true;
    this.xor.identityBridge.material.opacity = .32 * bridgeWindow;
    this.xor.identityBridge.visible = bridgeWindow > .002;
    const bridgeHeads = [this.xor.identityBridgeHead, this.xor.identityBridgeTwin];
    const bridgeHeadU = smoother(clamp01((choreoU - .04) / .84));
    bridgeHeads.forEach((head, index) => {
      head.visible = bridgeWindow > .004;
      if (!head.visible) return;
      const headTravel = index === 0 ? bridgeHeadU : 1 - bridgeHeadU;
      bridgeCurve.getPoint(headTravel, head.position);
      head.material.opacity = .85 * bridgeWindow;
      head.scale.setScalar(.8 + .42 * Math.sin(Math.PI * headTravel));
    });
    this.xor.identityArcs.forEach((arc, i) => {
      arc.material.opacity = trailActivity * (i === 0 ? .16 : .12);
      arc.visible = arc.material.opacity > .003;
    });
    this.xor.identityRings.forEach((ring, slot) => {
      // Slot 0 (left) is filled by the trailing M card, slot 1 by the F card.
      const landing = slot === 0 ? .86 : .80;
      const age = clamp01((choreoU - landing) / .12);
      ring.visible = swapLive && choreoU >= landing;
      if (!ring.visible) return;
      const fade = 1 - age;
      ring.material.opacity = .22 * fade * fade;
      ring.scale.setScalar(.88 + .46 * age);
      ring.visible = ring.material.opacity > .003;
    });

    const coreFade = reduced ? 0 : (1 - smooth((entry - .48) / .52)) * (.52 + .48 * Math.sin(entry * Math.PI));
    this.entryCore.material.opacity = .62 * coreFade;
    this.entryCore.visible = this.entryCore.material.opacity > .002;
    const coreScale = reduced ? .8 : lerp(.22, 1.55, birth);
    this.entryCore.scale.set(coreScale, coreScale, 1);
    this.entryCore.rotation.z = reduced ? 0 : entry * .8;
    this.xor.latticeLanes.forEach((lane, index) => {
      const eventPulse = this.flipEvents[index]
        ? Math.max(0, 1 - Math.abs(t - this.flipEvents[index].start - this.flipEvents[index].duration * .5) / .22)
        : 0;
      lane.material.opacity = reduced ? .12 : .20 + .16 * eventPulse + .05 * Math.sin(t * .8 + index);
    });
    this.xor.latticePackets.forEach((packet, index) => {
      packet.visible = !reduced;
      if (!packet.visible) return;
      const travel = fract(t * .16 + index * .31);
      this.xor.latticePaths[index].getPoint(smooth(travel), packet.position);
      packet.rotation.set(t * 2.2 + index, t * 1.7, 0);
      const eventPulse = this.flipEvents[index]
        ? Math.max(0, 1 - Math.abs(t - this.flipEvents[index].start - this.flipEvents[index].duration * .5) / .24)
        : 0;
      packet.material.opacity = .30 + .18 * Math.sin(travel * Math.PI) + .42 * eventPulse;
      packet.scale.setScalar(.75 + .35 * Math.sin(travel * TAU) + .3 * eventPulse);
    });
    this.xor.xorSymbol.material.opacity = .9 * (1 - .78 * swapPulse);
    this.xor.sparks.visible = !reduced;
    const sparksPerFlip = SPARK_PER_FLIP;
    const sparkPositions = this.xor.sparks.geometry.getAttribute('position') as THREE.BufferAttribute;
    this.flipEvents.forEach((event, i) => {
      const p = clamp01((t - event.start) / event.duration);
      const committed = p >= XOR_COMMIT;
      const displayIndex = 7 - event.bit;
      const cell = this.xor.cells[displayIndex];
      const flipP = clamp01((p - XOR_FLIP_START) / (1 - XOR_FLIP_START));
      const flipArc = reduced || p <= XOR_FLIP_START || p >= 1
        ? 0
        : p < XOR_COMMIT
          ? Math.sin((p - XOR_FLIP_START) / (XOR_COMMIT - XOR_FLIP_START) * Math.PI * .5)
          : Math.sin(Math.PI * .5 + (p - XOR_COMMIT) / (1 - XOR_COMMIT) * Math.PI * .5);
      cell.rotation.y = flipArc * Math.PI;
      cell.rotation.x = reduced ? 0 : Math.sin(flipP * TAU) * .1;
      cell.position.z = .04 + (reduced ? 0 : Math.sin(flipP * Math.PI) * .16);
      cell.scale.setScalar(reduced ? 1 : .96 + .04 * Math.sin(flipP * Math.PI));
      cell.material.color.set(event.color);
      cell.material.opacity = committed ? 1 : .78;

      const marker = this.xor.markers[i];
      marker.visible = !reduced && p > XOR_FLIP_START && p < 1;
      if (marker.visible) {
        this.xor.paths[i].getPoint(smooth(flipP), marker.position);
        marker.rotation.set(t * 3, t * 4, t * 2);
        marker.scale.setScalar(.8 + .35 * Math.sin(flipP * Math.PI));
      }

      const sourceP = smooth(clamp01(p / XOR_SOURCE_END));
      this.xor.operandPaths[i].forEach((path, source) => {
        const lane = this.xor.operandLanes[i][source];
        lane.geometry.setDrawRange(0, Math.floor(sourceP * 33));
        lane.material.opacity = .1 + .2 * sourceP;
        const packet = this.xor.operandPackets[i][source];
        packet.visible = !reduced && p > 0 && p < XOR_SOURCE_END;
        if (packet.visible) {
          path.getPoint(sourceP, packet.position);
          packet.rotation.set(t * 2.4, t * 3.1 + source * Math.PI, 0);
          packet.material.opacity = .9 * Math.sin(sourceP * Math.PI);
        }
      });
      const outputP = smooth(clamp01((p - XOR_OUTPUT_START) / (1 - XOR_OUTPUT_START)));
      const lane = this.xor.provenanceLanes[i];
      lane.geometry.setDrawRange(0, Math.floor(outputP * 73));
      lane.material.opacity = .12 + .24 * outputP;
      const packet = this.xor.provenancePackets[i];
      packet.visible = !reduced && p > XOR_OUTPUT_START && p < 1;
      if (packet.visible) {
        this.xor.provenancePaths[i].getPoint(outputP, packet.position);
        packet.rotation.set(t * 2.4, t * 3.1, 0);
        packet.material.opacity = .9 * Math.sin(outputP * Math.PI);
      }

      if (!reduced) {
        for (let j = 0; j < sparksPerFlip; j++) {
          const index = i * sparksPerFlip + j;
          const offset = index * 3;
          const angle = this.xor.sparkSeeds[offset];
          const speed = this.xor.sparkSeeds[offset + 1];
          const delay = this.xor.sparkSeeds[offset + 2];
          const age = t - event.start - event.duration * XOR_COMMIT - delay;
          const life = .46;
          if (age > 0 && age < life) {
            const travel = speed * age;
            sparkPositions.setXYZ(index,
              cell.position.x + Math.cos(angle) * travel,
              cell.position.y + Math.sin(angle) * travel + .1 * age * age,
              .16 + .14 * Math.sin(age / life * Math.PI),
            );
          } else {
            sparkPositions.setXYZ(index, 999, 999, 999);
          }
        }
      }
      const ghost = this.xor.byteGhosts[i];
      const ghostP = clamp01((t - event.start - event.duration * XOR_COMMIT) / .78);
      // The byte afterimages hand the frame back to the role exchange: they
      // fade as the cards lift instead of competing with the hand-off.
      const ghostFade = 1 - smooth(clamp01(choreoU / .10));
      ghost.visible = !reduced && ghostP > 0 && ghostP < 1 && ghostFade > .01;
      if (ghost.visible) {
        ghost.position.set(
          lerp(-.92, .92, smooth(ghostP)),
          .22 + .16 * Math.sin(ghostP * Math.PI) - i * .055,
          .18,
        );
        ghost.material.opacity = .3 * Math.sin(ghostP * Math.PI) * ghostFade;
        ghost.scale.set(.34 * (.94 + .06 * Math.sin(ghostP * TAU)), .2125, 1);
      }
      const ghostEcho = this.xor.byteGhostEchoes[i];
      const echoP = clamp01((t - event.start - event.duration * XOR_COMMIT - .16) / .92);
      ghostEcho.visible = !reduced && echoP > 0 && echoP < 1 && ghostFade > .01;
      if (ghostEcho.visible) {
        ghostEcho.position.set(
          lerp(.95, -.95, smooth(echoP)),
          -.1 + .12 * Math.sin(echoP * Math.PI) + i * .035,
          .155,
        );
        ghostEcho.material.opacity = .17 * Math.sin(echoP * Math.PI) * ghostFade;
        ghostEcho.scale.set(.26 * (.9 + .1 * Math.sin(echoP * TAU)), .1625, 1);
      }
    });
    if (!reduced) sparkPositions.needsUpdate = true;
    this.xor.cells.forEach((cell, i) => {
      const bit = 7 - i;
      const event = this.flipEvents.find(e => e.bit === bit);
      if (!event) {
        cell.material.color.set('#9ba8b2');
        cell.material.opacity = .58;
      }
      const digit = this.xor.digits[i];
      const map = (value & (1 << bit)) ? this.oneTexture : this.zeroTexture;
      if (digit.material.map !== map) {
        digit.material.map = map;
        digit.material.needsUpdate = true;
      }
    });
    const commitPulse = reduced ? 0 : this.flipEvents.reduce((pulse, event) => {
      const age = t - event.start - event.duration * XOR_COMMIT;
      return age < 0 ? pulse : Math.max(pulse, Math.exp(-Math.pow(age / .18, 2)));
    }, 0);
    const haloOpacity = .09 + .09 * smooth(completed / 3) + .08 * commitPulse + .09 * (1 - birth) + .11 * swapPulse;
    this.xor.fHalo.material.opacity = haloOpacity;
    this.xor.mHalo.material.opacity = haloOpacity;
    const exchangeStarted = reduced ? t >= identityStart : swapU > 0;
    const exchangeDone = reduced ? t >= identityStart : choreoU >= 1;
    setText(this.xor.liveByte, exchangeDone
      ? `LEFT · M ${hex2(M_BYTE)}    /    RIGHT · F ${hex2(F_BYTE)}`
      : exchangeStarted
        ? `F ${hex2(F_BYTE)} → RIGHT   ·   M ${hex2(M_BYTE)} → LEFT`
        : `${hex2(value)}  ·  ${binary8(value)}`);
    setText(this.xor.liveFlips, completed < 3
      ? `BITS FLIPPED  ${completed} / 3`
      : exchangeDone
        ? `ROLES EXCHANGED  ·  XOR ${hex2(XOR_BYTE)} BINDS ${hex2(F_BYTE)} → ${hex2(M_BYTE)}`
        : exchangeStarted
          ? reduced
            ? 'F → RIGHT  /  M → LEFT  /  IDENTITY CUT'
            : `ROLE EXCHANGE  ${String(Math.round(choreoU * 100)).padStart(2, '0')} %  ·  F ${hex2(F_BYTE)} PASSES M ${hex2(M_BYTE)}  ·  BYTES LOCKED`
          : 'XOR SETTLED  ·  ROLES AT REST');
    setText(this.xor.liveProvenance, `${completed < 3 ? 'F → R' : 'F ⊕ 0x0B = M'}\nCOMMITS ${completed} / 3\nb0 0→1 · b1 1→0\nb3 0→1`);
    this.commitRows.forEach((row, index) => {
      const event = this.flipEvents[index];
      const done = t >= event.start + event.duration * XOR_COMMIT;
      row.status.textContent = done ? 'COMMIT' : 'PEND';
      row.status.style.color = done ? '#e8b930' : '#eeeade55';
      row.label.style.color = done ? '#f2eee3' : '#eeeade77';
      row.label.style.fontWeight = done ? '600' : '400';
    });
    setText(this.commitSummary, `COMMITS ${completed} / 3 · POPCOUNT 3`);
  }

  /** Anchor the eight bit captions to the projected cell row, not to a fixed 50% string. */
  private updateBitLabels(): void {
    if (!this.stages[0]?.root.visible || !this.xor?.bitRow) return;
    const first = this.xor.cells[0];
    const last = this.xor.cells[this.xor.cells.length - 1];
    first.getWorldPosition(this.bitLabelFirst).project(this.camera);
    last.getWorldPosition(this.bitLabelLast).project(this.camera);
    first.localToWorld(this.bitLabelTop.set(0, .18, 0)).project(this.camera);
    const left = (this.bitLabelFirst.x * .5 + .5) * 100;
    const right = (this.bitLabelLast.x * .5 + .5) * 100;
    const span = right - left;
    if (!Number.isFinite(span) || span < .0001) return;
    this.xor.bitRow.style.left = `${left - span / 14}%`;
    this.xor.bitRow.style.width = `${span * 8 / 7}%`;
    this.xor.bitRow.style.top = `${(-this.bitLabelTop.y * .5 + .5) * 100}%`;
  }

  private buildClock(): void {
    const stage = this.clockStage;
    this.stageHeading(stage, '02  /  DOUBLE COVER', YELLOW);
    this.stageEquation(stage, 'z=e^{i\\theta_{24}}\\longmapsto z^2=e^{2i\\theta_{24}}', .5, .115, true);
    this.stageDeck(stage, 'ONE 24 h HELIX TURN  /  TWO 12 h DIAL TURNS  /  z AND −z SHARE φ12');

    const dialCenter = new THREE.Vector3(.72, -.05, 0);
    const helixCenter = new THREE.Vector3(-1.08, -.05, .08);
    const dialRadius = .84;
    const helixRadius = .38;
    const helixHeight = 1.24;

    const faceTexture = this.canvasTexture(1024, 1024, c => {
      c.clearRect(0, 0, 1024, 1024);
      const gradient = c.createRadialGradient(512, 470, 40, 512, 512, 486);
      gradient.addColorStop(0, '#101d2aee');
      gradient.addColorStop(.72, '#09121bdd');
      gradient.addColorStop(1, '#05070aee');
      c.fillStyle = gradient;
      c.beginPath(); c.arc(512, 512, 486, 0, TAU); c.fill();
      c.strokeStyle = '#eeeade33'; c.lineWidth = 2;
      c.beginPath(); c.arc(512, 512, 472, 0, TAU); c.stroke();
      c.strokeStyle = RED; c.lineWidth = 5;
      c.beginPath(); c.arc(512, 512, 458, -Math.PI / 2, Math.PI * 1.5); c.stroke();
      c.strokeStyle = BLUE; c.lineWidth = 5;
      c.beginPath(); c.arc(512, 512, 444, -Math.PI / 2, Math.PI * 1.5); c.stroke();
      for (let i = 0; i < 60; i++) {
        const a = i / 60 * TAU - Math.PI / 2;
        const major = i % 5 === 0;
        const r0 = major ? 397 : 414;
        const r1 = 435;
        c.strokeStyle = major ? '#eeeadecc' : '#eeeade55';
        c.lineWidth = major ? 4 : 2;
        c.beginPath();
        c.moveTo(512 + Math.cos(a) * r0, 512 + Math.sin(a) * r0);
        c.lineTo(512 + Math.cos(a) * r1, 512 + Math.sin(a) * r1);
        c.stroke();
      }
      c.fillStyle = PAPER;
      c.font = '500 48px "IBM Plex Mono", monospace';
      c.textAlign = 'center'; c.textBaseline = 'middle';
      for (let n = 1; n <= 12; n++) {
        const a = n / 12 * TAU - Math.PI / 2;
        c.fillText(String(n), 512 + Math.cos(a) * 342, 512 + Math.sin(a) * 342);
      }
      c.font = '500 25px "IBM Plex Mono", monospace';
      c.fillStyle = RED; c.fillText('AM · COVER 1', 512, 700);
      c.fillStyle = BLUE; c.fillText('PM · COVER 2', 512, 734);
      c.fillStyle = '#eeeade77'; c.font = '400 18px "IBM Plex Mono", monospace';
      c.fillText('12 h DIAL', 512, 768);
    });
    const dialBody = new THREE.Mesh(
      new THREE.CylinderGeometry(dialRadius * 1.075, dialRadius * 1.075, .12, 96, 1, false),
      new THREE.MeshStandardMaterial({
        color: '#0b1420', roughness: .3, metalness: .72,
        emissive: BLUE, emissiveIntensity: .035,
      }),
    );
    dialBody.rotation.x = Math.PI / 2;
    dialBody.position.copy(dialCenter).setZ(-.12);
    stage.root.add(dialBody);
    const dialRim = new THREE.Mesh(
      new THREE.TorusGeometry(dialRadius * 1.055, .018, 10, 128),
      new THREE.MeshStandardMaterial({ color: PAPER, roughness: .24, metalness: .8, emissive: YELLOW, emissiveIntensity: .08 }),
    );
    dialRim.position.copy(dialCenter).setZ(-.045);
    stage.root.add(dialRim);
    const tickGeometry = new THREE.BoxGeometry(.014, .07, .026);
    const tickMaterial = new THREE.MeshStandardMaterial({ color: PAPER, roughness: .4, metalness: .45 });
    for (let i = 0; i < 12; i++) {
      const angle = i / 12 * TAU;
      const tick = new THREE.Mesh(tickGeometry, tickMaterial);
      tick.position.set(
        dialCenter.x + Math.cos(angle) * dialRadius * .965,
        dialCenter.y + Math.sin(angle) * dialRadius * .965,
        -.026,
      );
      tick.rotation.z = angle - Math.PI / 2;
      stage.root.add(tick);
    }
    const face = new THREE.Mesh(
      new THREE.PlaneGeometry(dialRadius * 2.383, dialRadius * 2.383),
      new THREE.MeshBasicMaterial({ map: faceTexture, transparent: true, depthWrite: false }),
    );
    face.position.copy(dialCenter).setZ(-.052);
    stage.root.add(face);
    stage.root.add(line(circlePoints(dialRadius * 1.04, 192, .01).map(p => p.add(dialCenter)), '#eeeade', .52));
    stage.root.add(line([
      dialCenter.clone().add(new THREE.Vector3(-.72, 0, .015)),
      dialCenter.clone().add(new THREE.Vector3(.72, 0, .015)),
    ], '#eeeade', .12));
    stage.root.add(line([
      dialCenter.clone().add(new THREE.Vector3(0, -.72, .015)),
      dialCenter.clone().add(new THREE.Vector3(0, .72, .015)),
    ], '#eeeade', .12));

    const helixPoints: THREE.Vector3[] = [];
    const helixColors: number[] = [];
    const red = new THREE.Color(RED);
    const blue = new THREE.Color(BLUE);
    for (let i = 0; i <= 320; i++) {
      const u = i / 320;
      const a = u * TAU;
      helixPoints.push(new THREE.Vector3(
        helixCenter.x + helixRadius * Math.cos(a),
        helixCenter.y + (u - .5) * helixHeight,
        helixCenter.z + helixRadius * Math.sin(a),
      ));
      const color = u < .5 ? red : blue;
      helixColors.push(color.r, color.g, color.b);
    }
    const helixGeometry = new THREE.BufferGeometry().setFromPoints(helixPoints);
    helixGeometry.setAttribute('color', new THREE.Float32BufferAttribute(helixColors, 3));
    stage.root.add(new THREE.Line(helixGeometry, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: .95 })));
    stage.root.add(new THREE.Points(helixGeometry, new THREE.PointsMaterial({
      size: .024, vertexColors: true, transparent: true, opacity: .58, depthWrite: false,
    })));
    [red, blue].forEach((color, i) => {
      const curve = new ClockHelixCurve(helixCenter, helixRadius, helixHeight, i * .5, (i + 1) * .5);
      const tube = new THREE.Mesh(
        new THREE.TubeGeometry(curve, 128, .026, 12, false),
        new THREE.MeshStandardMaterial({
          color, roughness: .24, metalness: .48,
          emissive: color, emissiveIntensity: .24,
        }),
      );
      const glow = new THREE.Mesh(
        new THREE.TubeGeometry(curve, 128, .052, 8, false),
        new THREE.MeshBasicMaterial({
          color, transparent: true, opacity: .09, depthWrite: false,
          blending: THREE.AdditiveBlending,
        }),
      );
      stage.root.add(tube, glow);
    });
    const phaseRibbons: ClockVisual['phaseRibbons'] = [];
    const phasePackets: ClockVisual['phasePackets'] = [];
    const ribbonSegments = 112;
    [red, blue].forEach((color, coverIndex) => {
      const geometry = new THREE.BufferGeometry();
      const positions = new Float32Array((ribbonSegments + 1) * 2 * 3);
      const indices: number[] = [];
      for (let i = 0; i <= ribbonSegments; i++) {
        const coverU = coverIndex * .5 + i / ribbonSegments * .5;
        const phase = coverU * TAU;
        const radial = .032;
        for (let side = 0; side < 2; side++) {
          const offset = (i * 2 + side) * 3;
          const width = (side === 0 ? -1 : 1) * radial;
          positions[offset] = helixCenter.x + (helixRadius + width) * Math.cos(phase);
          positions[offset + 1] = helixCenter.y + (coverU - .5) * helixHeight;
          positions[offset + 2] = helixCenter.z + (helixRadius + width) * Math.sin(phase);
        }
        if (i < ribbonSegments) {
          const a = i * 2;
          indices.push(a, a + 2, a + 1, a + 1, a + 2, a + 3);
        }
      }
      geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geometry.setIndex(indices);
      const ribbon = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
        color, transparent: true, opacity: .26, side: THREE.DoubleSide,
        depthWrite: false, blending: THREE.AdditiveBlending,
      }));
      ribbon.renderOrder = 6;
      const packet = new THREE.Mesh(
        new THREE.SphereGeometry(.042, 16, 12),
        new THREE.MeshBasicMaterial({
          color, transparent: true, opacity: .9, depthWrite: false,
          blending: THREE.AdditiveBlending,
        }),
      );
      packet.renderOrder = 9;
      phaseRibbons.push(ribbon);
      phasePackets.push(packet);
      stage.root.add(ribbon, packet);
    });
    const axis = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        helixCenter.clone().add(new THREE.Vector3(0, -helixHeight * .56, 0)),
        helixCenter.clone().add(new THREE.Vector3(0, helixHeight * .56, 0)),
      ]),
      new THREE.LineDashedMaterial({ color: '#eeeade', transparent: true, opacity: .28, dashSize: .04, gapSize: .04 }),
    );
    axis.computeLineDistances();
    stage.root.add(axis);

    const helixTitle = this.textSprite('24 h HELIX', PAPER, 42);
    helixTitle.position.set(helixCenter.x, helixCenter.y + .82, .1);
    helixTitle.scale.set(.72, .225, 1);
    stage.root.add(helixTitle);
    [['00', -.5], ['06', -.25], ['12', 0], ['18', .25], ['24', .5]].forEach(([text, y]) => {
      const sprite = this.textSprite(String(text), '#eeeadeaa', 38);
      sprite.position.set(helixCenter.x - .57, helixCenter.y + Number(y) * helixHeight, .1);
      sprite.scale.set(.27, .105, 1);
      stage.root.add(sprite);
    });
    const samePoint = this.textSprite('z ≡ −z', YELLOW, 46);
    samePoint.position.set(0, -.86, .18);
    samePoint.scale.set(.46, .14375, 1);
    stage.root.add(samePoint);
    const coverA = this.textSprite('z', RED, 70);
    coverA.position.set(-1.57, .38, .15);
    coverA.scale.set(.2, .125, 1);
    const coverB = this.textSprite('−z', BLUE, 58);
    coverB.position.set(-1.57, -.42, .15);
    coverB.scale.set(.28, .175, 1);
    stage.root.add(coverA, coverB);

    // A 24-hour day-cycle ring around the helix: one turn = one day, with
    // 00/06/12/18 anchors and the two 12 h covers marked on the rim.
    const dayTexture = this.canvasTexture(1024, 1024, c => {
      c.clearRect(0, 0, 1024, 1024);
      c.save();
      c.translate(512, 512);
      c.strokeStyle = '#eeeade22';
      c.lineWidth = 6;
      c.beginPath(); c.arc(0, 0, 464, 0, TAU); c.stroke();
      c.strokeStyle = `${RED}cc`;
      c.lineWidth = 5;
      c.beginPath(); c.arc(0, 0, 448, -Math.PI / 2, Math.PI / 2); c.stroke();
      c.strokeStyle = `${BLUE}cc`;
      c.beginPath(); c.arc(0, 0, 448, Math.PI / 2, Math.PI * 1.5); c.stroke();
      for (let i = 0; i < 24; i++) {
        const angle = i / 24 * TAU - Math.PI / 2;
        const major = i % 6 === 0;
        const inner = major ? 400 : 424;
        c.strokeStyle = major ? '#eeeadecc' : '#eeeade55';
        c.lineWidth = major ? 5 : 2;
        c.beginPath();
        c.moveTo(Math.cos(angle) * inner, Math.sin(angle) * inner);
        c.lineTo(Math.cos(angle) * 446, Math.sin(angle) * 446);
        c.stroke();
      }
      c.fillStyle = PAPER;
      c.font = '500 36px "IBM Plex Mono", monospace';
      c.textAlign = 'center';
      c.textBaseline = 'middle';
      const labels: [string, number][] = [['00', -Math.PI / 2], ['06', 0], ['12', Math.PI / 2], ['18', Math.PI]];
      labels.forEach(([text, angle]) => {
        c.fillText(text, Math.cos(angle) * 356, Math.sin(angle) * 356);
      });
      c.fillStyle = `${YELLOW}dd`;
      c.font = '500 26px "IBM Plex Mono", monospace';
      c.fillText('DAY CYCLE', 0, 300);
      c.fillStyle = '#eeeade88';
      c.font = '400 20px "IBM Plex Mono", monospace';
      c.fillText('24 h / ONE TURN', 0, 336);
      c.restore();
    });
    const dayRing = new THREE.Mesh(
      new THREE.PlaneGeometry(1.82, 1.82),
      new THREE.MeshBasicMaterial({ map: dayTexture, transparent: true, opacity: .82, depthWrite: false }),
    );
    dayRing.position.set(helixCenter.x, helixCenter.y, -.25);
    dayRing.renderOrder = -1;
    stage.root.add(dayRing);
    const dayPointer = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([helixCenter.clone(), helixCenter.clone()]),
      new THREE.LineBasicMaterial({ color: YELLOW, transparent: true, opacity: .6, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    dayPointer.frustumCulled = false;
    dayPointer.renderOrder = 8;
    const dayOrbit = new THREE.Mesh(
      new THREE.SphereGeometry(.036, 16, 12),
      new THREE.MeshBasicMaterial({ color: PAPER, transparent: true, opacity: .9, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    dayOrbit.renderOrder = 8;
    stage.root.add(dayPointer, dayOrbit);

    const head = new THREE.Mesh(new THREE.SphereGeometry(.06, 20, 14), new THREE.MeshBasicMaterial({ color: RED }));
    const ghost = new THREE.Mesh(new THREE.SphereGeometry(.047, 20, 14), new THREE.MeshBasicMaterial({ color: BLUE }));
    const dialHead = new THREE.Mesh(new THREE.SphereGeometry(.066, 20, 14), new THREE.MeshBasicMaterial({ color: YELLOW }));
    const helixSweep = new THREE.Mesh(
      new THREE.TorusGeometry(helixRadius * 1.2, .012, 8, 96),
      new THREE.MeshBasicMaterial({ color: YELLOW, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    helixSweep.rotation.x = Math.PI / 2;
    stage.root.add(head, ghost, dialHead, helixSweep);
    const dialPivot = new THREE.Mesh(
      new THREE.SphereGeometry(.035, 16, 12),
      new THREE.MeshBasicMaterial({ color: PAPER }),
    );
    dialPivot.position.copy(dialCenter).setZ(.08);
    stage.root.add(dialPivot);
    const dialHand = new THREE.Mesh(
      new THREE.BoxGeometry(dialRadius * .82, .018, .028),
      new THREE.MeshBasicMaterial({ color: YELLOW }),
    );
    dialHand.position.copy(dialCenter).setZ(.065);
    stage.root.add(dialHand);

    const pointer = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([dialCenter, dialCenter.clone()]),
      new THREE.LineBasicMaterial({ color: YELLOW, transparent: true, opacity: .95 }),
    );
    pointer.frustumCulled = false;
    stage.root.add(pointer);
    const connectors = [RED, BLUE].map(color => {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(41 * 3), 3));
      const connector = new THREE.Line(geometry, new THREE.LineBasicMaterial({ color, transparent: true, opacity: .38, depthWrite: false }));
      connector.frustumCulled = false;
      stage.root.add(connector);
      return connector;
    });

    const trails = [RED, BLUE, YELLOW].map(color => {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(33 * 3), 3));
      const colors = new Float32Array(33 * 3);
      const base = new THREE.Color(color);
      for (let i = 0; i <= 32; i++) {
        const fade = .06 + .94 * i / 32;
        colors[i * 3] = base.r * fade;
        colors[i * 3 + 1] = base.g * fade;
        colors[i * 3 + 2] = base.b * fade;
      }
      geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      const trail = new THREE.Line(geometry, new THREE.LineBasicMaterial({
        vertexColors: true, transparent: true, opacity: .62,
        depthWrite: false, blending: THREE.AdditiveBlending,
      }));
      trail.frustumCulled = false;
      trail.renderOrder = 7;
      stage.root.add(trail);
      return trail;
    });
    const phaseRing = line(
      circlePoints(dialRadius * 1.07, 192, .11).map(p => p.add(dialCenter)),
      YELLOW, .2,
    );
    const phaseArcGeometry = new THREE.BufferGeometry();
    phaseArcGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(129 * 3), 3));
    const phaseArc = new THREE.Line(phaseArcGeometry, new THREE.LineBasicMaterial({
      color: YELLOW, transparent: true, opacity: .82, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    phaseArc.frustumCulled = false;
    phaseArc.renderOrder = 8;
    const coverArcs = [RED, BLUE].map((color, coverIndex) => {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(129 * 3), 3));
      const arc = new THREE.Line(geometry, new THREE.LineBasicMaterial({
        color, transparent: true, opacity: .72, depthWrite: false, blending: THREE.AdditiveBlending,
      }));
      arc.frustumCulled = false;
      arc.renderOrder = 9 + coverIndex;
      stage.root.add(arc);
      return arc;
    });
    stage.root.add(phaseRing, phaseArc, ...coverArcs);

    const echoTrails = [0, 1].map(index => {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(41 * 3), 3));
      const trail = new THREE.Line(geometry, new THREE.LineBasicMaterial({
        color: index === 0 ? PAPER : CYAN, transparent: true, opacity: 0,
        depthWrite: false, blending: THREE.AdditiveBlending,
      }));
      trail.frustumCulled = false;
      trail.renderOrder = 8;
      stage.root.add(trail);
      return trail;
    });
    const phaseEchoes = [0, 1].map(index => {
      const ring = line(circlePoints(dialRadius * (1.15 + index * .06), 192, .105 + index * .006), index === 0 ? YELLOW : CYAN, .08);
      ring.renderOrder = 8;
      stage.root.add(ring);
      return ring;
    });
    const packetEchoes = [0, 1].map(index => {
      const packet = new THREE.Mesh(
        new THREE.SphereGeometry(.032, 14, 10),
        new THREE.MeshBasicMaterial({
          color: index === 0 ? PAPER : YELLOW, transparent: true, opacity: 0,
          depthWrite: false, blending: THREE.AdditiveBlending,
        }),
      );
      packet.renderOrder = 8;
      stage.root.add(packet);
      return packet;
    });

    const liveTime = this.stageLabel(stage, '', .5, .235, 'center');
    const liveAngles = this.stageLabel(stage, '', .06, .47);
    liveTime.style.color = PAPER;
    liveAngles.style.color = YELLOW;
    liveTime.style.fontSize = 'clamp(11px, 1.05vw, 20px)';
    liveTime.style.fontWeight = '700';
    liveTime.style.letterSpacing = '.08em';
    liveAngles.style.fontSize = 'clamp(9px, .72vw, 14px)';
    liveAngles.style.maxWidth = '16vw';
    liveAngles.style.whiteSpace = 'pre-line';
    this.stageLabel(stage, 'z AND −z → SAME DIAL POINT', .94, .64, 'right').style.color = '#eeeade99';
    this.stageLabel(stage, 'φ12 = 2θ24  ·  HAND = φ12 − π/2', .94, .695, 'right').style.color = '#eeeade99';
    const liveWinding = this.stageLabel(stage, '', .94, .75, 'right');
    liveWinding.style.color = CYAN;
    liveWinding.style.fontSize = 'clamp(9px, .72vw, 14px)';
    liveWinding.style.letterSpacing = '.04em';
    this.sealStageContent(stage, STAGE_CONTENT_Y[1]);

    this.clock = {
      dialCenter, helixCenter, dialRadius, helixRadius, helixHeight,
      head, ghost, dialHead, helixSweep, dialHand, pointer, connectors, trails,
      phaseRibbons, phasePackets, phaseRing, phaseArc, coverArcs,
      echoTrails, phaseEchoes, packetEchoes, dayPointer, dayOrbit,
      u: Number.NaN, trailSpan: Number.NaN, trailCover: Number.NaN, liveTime, liveAngles, liveWinding,
    };
  }

  private clockProgress(t: number): number {
    const cue = this.timing(44);
    const span = Math.max(.001, cue.end - cue.start);
    const am = this.keyword(44, 'AM');
    const pm = this.keyword(44, 'PM');
    const pmStart = pm && pm.start >= cue.start && pm.start <= cue.end ? pm.start : cue.start + span * .62;
    const amEnd = am && am.end >= cue.start && am.end <= pmStart ? am.end : Math.min(pmStart, cue.start + span * .18);
    if (this.ctx.reducedMotion) {
      if (t >= cue.end) return 1;
      if (t >= pmStart) return .5;
      return 0;
    }
    if (t <= amEnd) return 0;
    if (t < pmStart) return .5 * smooth((t - amEnd) / Math.max(.001, pmStart - amEnd));
    return .5 + .5 * smooth((t - pmStart) / Math.max(.001, cue.end - pmStart));
  }

  private updateClock(t: number): void {
    const u = clamp01(this.clockProgress(t));
    const theta = u * TAU;
    const mapped = theta * 2;
    const dialAngle = mapped - Math.PI * .5;
    const visual = this.clock;
    const reduced = this.ctx.reducedMotion;
    const phaseU = u;
    const ghostU = fract(phaseU + .5);
    const a = new THREE.Vector3();
    const b = new THREE.Vector3();
    const dialPoint = new THREE.Vector3();
    const control = new THREE.Vector3();
    const point = new THREE.Vector3();
    const helixPoint = (phase: number, coverU: number, target: THREE.Vector3) => target.set(
      visual.helixCenter.x + visual.helixRadius * Math.cos(phase),
      visual.helixCenter.y + (coverU - .5) * visual.helixHeight,
      visual.helixCenter.z + visual.helixRadius * Math.sin(phase),
    );
    helixPoint(theta, u, a);
    helixPoint(theta + Math.PI, ghostU, b);
    // The printed dial is a canvas: its y axis points down, so `HAND = φ12 − π/2`
    // is applied in that screen frame and converted back to three's +y-up frame.
    dialPoint.set(
      visual.dialCenter.x + visual.dialRadius * Math.cos(dialAngle),
      visual.dialCenter.y - visual.dialRadius * Math.sin(dialAngle),
      .12,
    );
    visual.head.position.copy(a);
    visual.ghost.position.copy(b);
    visual.dialHead.position.copy(dialPoint);
    const dayAngle = u * TAU - Math.PI * .5;
    const dayX = visual.helixCenter.x + Math.cos(dayAngle) * .79;
    const dayY = visual.helixCenter.y + Math.sin(dayAngle) * .79;
    const dayPositions = visual.dayPointer.geometry.getAttribute('position') as THREE.BufferAttribute;
    dayPositions.setXYZ(0, visual.helixCenter.x, visual.helixCenter.y, visual.helixCenter.z + .02);
    dayPositions.setXYZ(1, dayX, dayY, visual.helixCenter.z + .02);
    dayPositions.needsUpdate = true;
    visual.dayPointer.material.color.copy(visual.head.material.color);
    visual.dayPointer.material.opacity = .42 + .22 * (.5 + .5 * Math.sin(theta * 2));
    visual.dayOrbit.position.set(dayX, dayY, visual.helixCenter.z + .035);
    visual.dayOrbit.material.color.copy(visual.head.material.color);
    visual.dayOrbit.scale.setScalar(.75 + .25 * Math.sin(theta * 2));
    visual.dialHand.position.set(
      visual.dialCenter.x + Math.cos(dialAngle) * visual.dialRadius * .41,
      visual.dialCenter.y - Math.sin(dialAngle) * visual.dialRadius * .41,
      .065,
    );
    visual.dialHand.rotation.z = -dialAngle;
    // Blend the AM/PM cover colours through the hand-off instead of snapping
    // the head and ghost at the PM keyword.
    const coverBlend = reduced ? Number(phaseU >= .5) : smooth((phaseU - .44) / .12);
    this.clockHeadTint.set(RED).lerp(this.clockTargetTint.set(BLUE), coverBlend);
    this.clockGhostTint.set(BLUE).lerp(this.clockTargetTint.set(RED), coverBlend);
    visual.head.material.color.copy(this.clockHeadTint);
    visual.ghost.material.color.copy(this.clockGhostTint);
    visual.connectors[0].material.color.copy(this.clockHeadTint);
    visual.connectors[1].material.color.copy(this.clockGhostTint);
    if (!(Math.abs(visual.trailCover - coverBlend) <= .002)) {
      visual.trailCover = coverBlend;
      [this.clockHeadTint, this.clockGhostTint].forEach((color, trailIndex) => {
        const attribute = visual.trails[trailIndex].geometry.getAttribute('color') as THREE.BufferAttribute;
        for (let i = 0; i <= 32; i++) {
          const fade = .06 + .94 * i / 32;
          attribute.setXYZ(i, color.r * fade, color.g * fade, color.b * fade);
        }
        attribute.needsUpdate = true;
      });
    }
    visual.phasePackets[0].position.copy(a);
    visual.phasePackets[1].position.copy(b);
    visual.phasePackets[0].position.z += .055;
    visual.phasePackets[1].position.z += .055;
    visual.phasePackets[0].material.color.copy(visual.head.material.color);
    visual.phasePackets[1].material.color.copy(visual.ghost.material.color);
    const echoPhase = theta - .26;
    helixPoint(echoPhase, clamp01(u - .04), a);
    helixPoint(echoPhase + Math.PI, fract(clamp01(u - .04) + .5), b);
    visual.packetEchoes[0].position.copy(a);
    visual.packetEchoes[1].position.copy(b);
    visual.packetEchoes[0].position.z += .05;
    visual.packetEchoes[1].position.z += .05;
    visual.packetEchoes[0].material.color.copy(visual.head.material.color);
    visual.packetEchoes[1].material.color.copy(visual.ghost.material.color);
    visual.packetEchoes.forEach((packet, index) => {
      packet.material.opacity = .45 + .35 * (.5 + .5 * Math.sin(theta * 2 + index * Math.PI + 1.1));
      packet.scale.setScalar(.7 + .25 * Math.sin(theta + index * 2.1));
    });
    visual.phaseEchoes.forEach((ring, index) => {
      const pulse = .5 + .5 * Math.sin(theta * 2 + index * 1.7);
      ring.material.opacity = .05 + .10 * pulse;
      ring.scale.setScalar(1 + .008 * Math.sin(theta + index));
    });
    const amKeyword = this.keyword(44, 'AM');
    const pmKeyword = this.keyword(44, 'PM');
    const amPulse = !reduced && amKeyword ? Math.exp(-Math.pow((t - amKeyword.start) / .13, 2)) : 0;
    const pmPulse = !reduced && pmKeyword ? Math.exp(-Math.pow((t - pmKeyword.start) / .13, 2)) : 0;
    visual.phasePackets.forEach((packet, i) => {
      const packetPulse = .5 + .5 * Math.sin(theta * 2 + i * Math.PI);
      const wordPulse = i === 0 ? Math.max(amPulse, pmPulse) : 0;
      packet.scale.setScalar(.82 + .3 * packetPulse + .22 * wordPulse);
      packet.material.opacity = .55 + .4 * packetPulse + .2 * wordPulse;
    });
    visual.phaseRibbons.forEach((ribbon, i) => {
      const activeCover = i === 0 ? 1 - coverBlend : coverBlend;
      ribbon.material.opacity = .13 + .19 * activeCover + .08 * Math.sin(theta * 2 + i * Math.PI);
    });

    const trailSpan = reduced ? .035 : .12;
    if (visual.u !== u || visual.trailSpan !== trailSpan) {
      visual.u = u;
      visual.trailSpan = trailSpan;
      const pointerPositions = visual.pointer.geometry.getAttribute('position') as THREE.BufferAttribute;
      pointerPositions.setXYZ(0, visual.dialCenter.x, visual.dialCenter.y, .1);
      pointerPositions.setXYZ(1, dialPoint.x, dialPoint.y, dialPoint.z);
      pointerPositions.needsUpdate = true;

      [a, b].forEach((start, connectorIndex) => {
        const positions = visual.connectors[connectorIndex].geometry.getAttribute('position') as THREE.BufferAttribute;
        control.copy(start).lerp(dialPoint, .5);
        control.z += .48;
        control.y += connectorIndex === 0 ? .11 : -.11;
        for (let i = 0; i <= 40; i++) {
          const s = i / 40;
          const inv = 1 - s;
          point.copy(start).multiplyScalar(inv * inv)
            .addScaledVector(control, 2 * inv * s)
            .addScaledVector(dialPoint, s * s);
          positions.setXYZ(i, point.x, point.y, point.z);
        }
        positions.needsUpdate = true;
      });

      visual.trails.forEach((trail, trailIndex) => {
        const positions = trail.geometry.getAttribute('position') as THREE.BufferAttribute;
        for (let i = 0; i <= 32; i++) {
          const trailU = clamp01(u - (1 - i / 32) * trailSpan);
          const phase = trailU * TAU;
          if (trailIndex === 0) helixPoint(phase, trailU, point);
          else if (trailIndex === 1) helixPoint(phase + Math.PI, fract(trailU + .5), point);
          else point.set(
            visual.dialCenter.x + visual.dialRadius * Math.cos(phase * 2 - Math.PI * .5),
            visual.dialCenter.y - visual.dialRadius * Math.sin(phase * 2 - Math.PI * .5),
            .105,
          );
          positions.setXYZ(i, point.x, point.y, point.z);
        }
        positions.needsUpdate = true;
      });
      visual.echoTrails.forEach((trail, echoIndex) => {
        const positions = trail.geometry.getAttribute('position') as THREE.BufferAttribute;
        for (let i = 0; i <= 40; i++) {
          const trailU = clamp01(u - (1 - i / 40) * .09 - .045);
          const phase = trailU * TAU - .2;
          if (echoIndex === 0) helixPoint(phase, trailU, point);
          else helixPoint(phase + Math.PI, fract(trailU + .5), point);
          positions.setXYZ(i, point.x, point.y, point.z + .012);
        }
        positions.needsUpdate = true;
        trail.material.opacity = .13 + .06 * Math.sin(theta * 2 + echoIndex * Math.PI);
      });
      const phaseSweep = mapped % TAU;
      const phasePositions = visual.phaseArc.geometry.getAttribute('position') as THREE.BufferAttribute;
      for (let i = 0; i <= 128; i++) {
        const angle = -Math.PI * .5 + phaseSweep * i / 128;
        phasePositions.setXYZ(i,
          visual.dialCenter.x + visual.dialRadius * 1.07 * Math.cos(angle),
          visual.dialCenter.y - visual.dialRadius * 1.07 * Math.sin(angle),
          .13,
        );
      }
      phasePositions.needsUpdate = true;
      visual.coverArcs.forEach((arc, coverIndex) => {
        const progress = clamp01((mapped - coverIndex * TAU) / TAU);
        const positions = arc.geometry.getAttribute('position') as THREE.BufferAttribute;
        for (let i = 0; i <= 128; i++) {
          const angle = -Math.PI * .5 + progress * TAU * i / 128;
          positions.setXYZ(i,
            visual.dialCenter.x + visual.dialRadius * (1.08 + coverIndex * .025) * Math.cos(angle),
            visual.dialCenter.y - visual.dialRadius * (1.08 + coverIndex * .025) * Math.sin(angle),
            .115 + coverIndex * .008,
          );
        }
        positions.needsUpdate = true;
        arc.material.opacity = .12 + .58 * progress;
      });
    }

    const motion = reduced ? 0 : 1;
    const entry = this.entryProgress(1, t);
    const entryPulse = reduced ? 0 : Math.sin(entry * Math.PI);
    visual.helixSweep.position.set(
      visual.helixCenter.x,
      visual.helixCenter.y + (entry - .5) * visual.helixHeight,
      visual.helixCenter.z,
    );
    visual.helixSweep.scale.setScalar(1 + .24 * entryPulse);
    visual.helixSweep.material.opacity = .82 * entryPulse;
    visual.trails.forEach(trail => {
      trail.material.opacity = (.62 + .3 * entryPulse) * (reduced ? .55 : 1);
    });
    visual.phaseRing.material.opacity = .16 + .08 * (.5 + .5 * Math.sin(theta * 2)) * motion;
    visual.phaseArc.material.opacity = .74 + .12 * Math.sin(theta * 4) * motion;

    const minutes = Math.min(1440, Math.floor(u * 1440 + 1e-7));
    const hour24 = Math.floor(minutes / 60);
    const minute = minutes % 60;
    const period = minutes < 720 ? 'AM' : minutes === 1440 ? 'AM +1d' : 'PM';
    const hour12 = hour24 % 12 || 12;
    const cover = u >= 1 ? 'CYCLE +1d' : phaseU < .5 ? '1 / AM' : '2 / PM';
    setText(visual.liveTime, `${String(hour24).padStart(2, '0')}:${String(minute).padStart(2, '0')}  /  ${hour12}:${String(minute).padStart(2, '0')} ${period}`);
    setText(visual.liveAngles, `θ24 ${positiveDegrees(theta).toFixed(1)}° · φ12 ${positiveDegrees(mapped).toFixed(1)}°\nCOVER ${cover}`);
    setText(visual.liveWinding, `24 h WIND ${u.toFixed(3)} / 1.000   ·   DIAL ${(u * 2).toFixed(3)} TURNS`);
  }

  private buildBraid(): void {
    const stage = this.braidStage;
    this.stageHeading(stage, '03  /  BRAID GENERATOR', BLUE);
    this.stageEquation(stage, '\\sigma_1:\\;1\\mapsto2,\\quad 2\\mapsto1', .5, .115, true);
    this.stageDeck(stage, 'S = SADIST   ·   M = MASOCHIST   /   σ₁ EXCHANGES STRANDS 1 & 2');

    const curves: BraidVisual['curves'] = [
      new THREE.CubicBezierCurve3(
        new THREE.Vector3(-1.62, .38, 0),
        new THREE.Vector3(-.58, .38, .04),
        new THREE.Vector3(.58, -.38, .78),
        new THREE.Vector3(1.62, -.38, 0),
      ),
      new THREE.CubicBezierCurve3(
        new THREE.Vector3(-1.62, -.38, 0),
        new THREE.Vector3(-.58, -.38, -.04),
        new THREE.Vector3(.58, .38, -.7),
        new THREE.Vector3(1.62, .38, 0),
      ),
    ];
    const colors = [YELLOW, BLUE];
    const strandTubes: BraidVisual['strandTubes'] = [];
    const strandGlows: BraidVisual['strandGlows'] = [];
    curves.forEach((curve, i) => {
      const tube = new THREE.Mesh(
        new THREE.TubeGeometry(curve, 192, .052, 14, false),
        new THREE.MeshPhysicalMaterial({
          color: colors[i], roughness: .24, metalness: .38,
          clearcoat: .9, clearcoatRoughness: .18,
          emissive: colors[i], emissiveIntensity: .22,
        }),
      );
      tube.renderOrder = i === 0 ? 2 : 1;
      const glow = new THREE.Mesh(
        new THREE.TubeGeometry(curve, 192, .098, 10, false),
        new THREE.MeshBasicMaterial({
          color: colors[i], transparent: true, opacity: .12,
          depthWrite: false, blending: THREE.AdditiveBlending,
        }),
      );
      glow.renderOrder = i === 0 ? 4 : 3;
      strandTubes.push(tube);
      strandGlows.push(glow);
      stage.root.add(tube, glow);
      [0, 1].forEach(end => {
        const collar = new THREE.Mesh(
          new THREE.TorusGeometry(.07, .012, 8, 32),
          new THREE.MeshStandardMaterial({ color: colors[i], roughness: .26, metalness: .65 }),
        );
        collar.position.copy(end === 0 ? curve.getPoint(0) : curve.getPoint(1));
        collar.quaternion.setFromUnitVectors(
          new THREE.Vector3(0, 0, 1),
          (end === 0 ? curve.getTangent(0) : curve.getTangent(1)).normalize(),
        );
        stage.root.add(collar);
      });
    });

    const endpoints: [string, number, number, string][] = [
      ['S = SADIST', -1.62, .54, YELLOW], ['M = MASOCHIST', -1.62, -.54, BLUE],
      ['M = MASOCHIST', 1.62, -.54, YELLOW], ['S = SADIST', 1.62, .54, BLUE],
    ];
    endpoints.forEach(([text, x, y, color]) => {
      const sprite = this.fullWordSprite(text, color);
      sprite.scale.set(.95, .2375, 1);
      sprite.position.set(x, y, .12);
      stage.root.add(sprite);
    });
    const endpointBadges = [
      this.fullWordSprite('STRAND 1  S → M', YELLOW),
      this.fullWordSprite('STRAND 2  M → S', BLUE),
    ];
    endpointBadges.forEach((badge, i) => {
      badge.scale.set(.9, .225, 1);
      badge.position.set(1.62, i === 0 ? -.78 : .78, .14);
      badge.material.opacity = .24;
      badge.renderOrder = 17;
      stage.root.add(badge);
    });

    const makeToken = (letter: string, color: string) => {
      const token = new THREE.Group();
      const orb = new THREE.Mesh(
        new THREE.SphereGeometry(.085, 24, 16),
        new THREE.MeshStandardMaterial({ color, roughness: .2, metalness: .35, emissive: color, emissiveIntensity: .45 }),
      );
      const faces: Pair<THREE.Sprite> = [
        this.textSprite(letter, PAPER, 78, true),
        this.textSprite(letter === 'S' ? 'M' : 'S', PAPER, 78, true),
      ];
      faces.forEach((face, index) => {
        face.scale.set(.24, .15, 1);
        face.position.z = .09 + index * .002;
        face.material.depthTest = false;
        face.renderOrder = 20;
        face.visible = index === 0;
      });
      token.add(orb, ...faces);
      stage.root.add(token);
      return { token, faces };
    };
    const tokenVisuals = [makeToken('S', YELLOW), makeToken('M', BLUE)];
    const tokens: BraidVisual['tokens'] = [tokenVisuals[0].token, tokenVisuals[1].token];
    const tokenFaces: BraidVisual['tokenFaces'] = [tokenVisuals[0].faces, tokenVisuals[1].faces];
    const echoes: THREE.Group[] = [];
    for (let i = 0; i < 2; i++) {
      for (let j = 0; j < 2; j++) {
        const echo = new THREE.Group();
        const orb = new THREE.Mesh(
          new THREE.SphereGeometry(.062, 16, 10),
          new THREE.MeshBasicMaterial({
            color: colors[i], transparent: true, opacity: 0,
            depthWrite: false, blending: THREE.AdditiveBlending,
          }),
        );
        const letter = this.textSprite(String(i + 1), PAPER, 64, true);
        letter.scale.set(.2, .125, 1);
        letter.position.z = .07;
        letter.material.opacity = 0;
        orb.renderOrder = 5;
        letter.renderOrder = 6;
        echo.add(orb, letter);
        echo.visible = false;
        stage.root.add(echo);
        echoes.push(echo);
      }
    }

    const roleTrails: BraidVisual['roleTrails'] = colors.map((color, strand) => {
      const segments = 64;
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array((segments + 1) * 3), 3));
      const colorsAttribute = new Float32Array((segments + 1) * 3);
      const base = new THREE.Color(color);
      for (let i = 0; i <= segments; i++) {
        const fade = .08 + .92 * i / segments;
        colorsAttribute[i * 3] = base.r * fade;
        colorsAttribute[i * 3 + 1] = base.g * fade;
        colorsAttribute[i * 3 + 2] = base.b * fade;
      }
      geometry.setAttribute('color', new THREE.BufferAttribute(colorsAttribute, 3));
      const trail = new THREE.Line(geometry, new THREE.LineBasicMaterial({
        vertexColors: true, transparent: true, opacity: 0, depthWrite: false,
        blending: THREE.AdditiveBlending,
      }));
      trail.frustumCulled = false;
      trail.renderOrder = strand === 0 ? 8 : 7;
      stage.root.add(trail);
      return trail;
    });

    const packets = Array.from({ length: 4 }, (_, index) => {
      const strand = Math.floor(index / 2);
      const packet = new THREE.Mesh(
        new THREE.SphereGeometry(.032, 14, 10),
        new THREE.MeshBasicMaterial({
          color: colors[strand], transparent: true, opacity: 0,
          depthWrite: false, blending: THREE.AdditiveBlending,
        }),
      );
      packet.renderOrder = 9;
      stage.root.add(packet);
      return packet;
    });
    const ripples = [0, 1].map((_, index) => {
      const ripple = new THREE.Mesh(
        new THREE.TorusGeometry(.14, .006, 8, 64),
        new THREE.MeshBasicMaterial({
          color: index === 0 ? PAPER : CYAN, transparent: true, opacity: 0,
          depthWrite: false, blending: THREE.AdditiveBlending,
        }),
      );
      ripple.position.set(0, 0, .36 - index * .02);
      ripple.renderOrder = 5;
      stage.root.add(ripple);
      return ripple;
    });

    const sigma = this.textSprite('σ₁', '#eeeade', 128);
    sigma.position.set(0, .02, -.25);
    sigma.scale.set(1.05, .656, 1);
    sigma.material.opacity = .065;
    stage.root.add(sigma);
    const crossingRing = new THREE.Mesh(
      new THREE.TorusGeometry(.14, .009, 8, 64),
      new THREE.MeshBasicMaterial({ color: PAPER, transparent: true, opacity: .3, depthWrite: false }),
    );
    crossingRing.position.set(0, 0, .37);
    const crossingEcho = new THREE.Mesh(
      new THREE.TorusGeometry(.22, .006, 8, 80),
      new THREE.MeshBasicMaterial({ color: CYAN, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    crossingEcho.position.set(0, 0, .35);
    stage.root.add(crossingRing, crossingEcho);

    const roleA = this.stageLabel(stage, 'STRAND 1  ·  SADIST (S)  →  MASOCHIST (M)', .5, .225, 'center');
    const roleB = this.stageLabel(stage, 'STRAND 2  ·  MASOCHIST (M)  →  SADIST (S)', .5, .265, 'center');
    roleA.style.color = YELLOW;
    roleB.style.color = BLUE;
    roleA.style.fontSize = 'clamp(10px, .85vw, 17px)';
    roleB.style.fontSize = 'clamp(10px, .85vw, 17px)';
    roleA.style.fontWeight = '700';
    roleB.style.fontWeight = '700';
    roleA.style.letterSpacing = '.06em';
    roleB.style.letterSpacing = '.06em';
    const liveProgress = this.stageLabel(stage, '', .5, .745, 'center');
    liveProgress.style.color = PAPER;
    liveProgress.style.fontSize = 'clamp(9px, .72vw, 14px)';
    const liveEndpoint = this.stageLabel(stage, '', .5, .79, 'center');
    liveEndpoint.style.color = '#eeeade99';
    liveEndpoint.style.fontSize = 'clamp(8px, .62vw, 12px)';
    liveEndpoint.style.letterSpacing = '.04em';
    this.stageLabel(stage, 'PERMUTATION  (1 2)', .94, .225, 'right').style.color = '#eeeade99';
    this.stageLabel(stage, 'σ₁  ·  STRAND 1 CROSSES OVER STRAND 2', .06, .265).style.color = '#eeeade99';

    const algebra = document.createElement('div');
    algebra.style.cssText = 'position:absolute;display:grid;gap:4px;padding:7px 11px 8px;border-left:2px solid #e8b93088;background:linear-gradient(90deg,#05070ae6,#05070aaa 76%,#05070a00);font:400 clamp(9px,.72vw,13px)/1.45 "IBM Plex Mono",monospace;letter-spacing:.05em;text-transform:none;text-shadow:0 1px 8px #000;';
    const algebraTitle = document.createElement('div');
    algebraTitle.textContent = 'CROSSING ALGEBRA / ROLE MATRIX';
    algebraTitle.style.cssText = 'color:#e8b930;letter-spacing:.14em;';
    const matrix = document.createElement('div');
    matrix.style.cssText = 'display:grid;grid-template-columns:repeat(2,20px);gap:1px;color:#eeeadecc;';
    ['0', '1', '1', '0'].forEach((value, index) => {
      const cell = document.createElement('span');
      cell.textContent = value;
      cell.style.cssText = `display:grid;place-items:center;height:19px;border:1px solid ${index === 0 || index === 3 ? '#eeeade33' : '#e8b93088'};color:${index === 0 || index === 3 ? '#eeeade77' : '#f0cf72'};background:#05070a99;`;
      matrix.append(cell);
      this.braidMatrixCells.push(cell);
    });
    const matrixCopy = document.createElement('div');
    matrixCopy.textContent = 'P² = I · det P = −1';
    const roleCopy = document.createElement('div');
    roleCopy.textContent = 'S ⇒ M   ·   M ⇒ S';
    roleCopy.style.cssText = 'color:#b6d8db;';
    const word = document.createElement('div');
    word.style.cssText = 'display:flex;align-items:center;gap:4px;margin-top:2px;color:#eeeade99;';
    ['σ₁', 'σ₁⁻¹', 'σ₁'].forEach((label, index) => {
      const chip = document.createElement('span');
      chip.textContent = label;
      chip.style.cssText = 'padding:1px 4px;border:1px solid #6f9caa44;color:#8fa8ac;background:#071018aa;';
      word.append(chip);
      this.braidCrossingChips.push(chip);
    });
    const wordEquals = document.createElement('span');
    wordEquals.textContent = '= σ₁';
    word.append(wordEquals);
    algebra.append(algebraTitle, matrix, matrixCopy, roleCopy, word);
    this.place(stage, algebra, .06, .705);
    this.sealStageContent(stage, STAGE_CONTENT_Y[2]);

    this.braid = {
      curves, tokens, tokenFaces, strandTubes, strandGlows, roleTrails, endpointBadges,
      echoes, crossingRing, crossingEcho, packets, ripples, liveProgress, liveEndpoint, roleA, roleB,
    };
  }

  private braidProgress(t: number): number {
    const roleCue = this.timing(45);
    const swapCue = this.timing(46);
    const sKeyword = this.keyword(46, 'S');
    const mKeyword = this.keyword(46, 'M');
    const keyed = !!sKeyword && !!mKeyword && roleCue.start < sKeyword.start && sKeyword.start < mKeyword.start;
    if (keyed) {
      if (this.ctx.reducedMotion) {
        if (t >= swapCue.end) return 1;
        if (t >= mKeyword.start) return .66;
        if (t >= sKeyword.start) return .34;
        return 0;
      }
      if (t < sKeyword.start) return .34 * smooth((t - roleCue.start) / Math.max(.001, sKeyword.start - roleCue.start));
      if (t < mKeyword.start) return .34 + .32 * smooth((t - sKeyword.start) / Math.max(.001, mKeyword.start - sKeyword.start));
      return .66 + .34 * smooth((t - mKeyword.start) / Math.max(.30, swapCue.end - mKeyword.start));
    }
    const span = Math.max(.001, swapCue.end - roleCue.start);
    return this.ctx.reducedMotion
      ? Number(t >= roleCue.start + span * .5)
      : smooth((t - roleCue.start) / span);
  }

  private updateBraid(t: number): void {
    const sKeyword = this.keyword(46, 'S');
    const mKeyword = this.keyword(46, 'M');
    const reduced = this.ctx.reducedMotion;
    const u = clamp01(this.braidProgress(t));
    const crossing = Math.exp(-Math.pow((u - .5) / .12, 2));
    const sadistPulse = !reduced && sKeyword ? Math.exp(-Math.pow((t - sKeyword.start) / .13, 2)) : 0;
    const masochistPulse = !reduced && mKeyword ? Math.exp(-Math.pow((t - mKeyword.start) / .13, 2)) : 0;
    // Crossfade the S/M faces across the crossing instead of swapping the
    // sprite opacity on a single frame.
    const roleMix = reduced ? (u < .5 ? 0 : 1) : smooth((u - .41) / .18);
    const faceScales = [
      1 - smooth(clamp01(roleMix / .5)),
      smooth(clamp01((roleMix - .5) / .5)),
    ];
    this.braid.tokens.forEach((token, i) => {
      this.braid.tokenFaces[i].forEach((face, faceIndex) => {
        const faceScale = faceScales[faceIndex];
        face.material.opacity = faceScale;
        face.visible = faceScale > .001;
        face.scale.set(.24 * faceScale, .15 * faceScale, 1);
      });
      this.braid.curves[i].getPointAt(u, token.position);
      token.position.z += .075 + .06 * crossing;
      token.rotation.y = 0;
      const wordPulse = roleMix < .5
        ? i === 0 ? sadistPulse : masochistPulse
        : i === 1 ? sadistPulse : masochistPulse;
      token.scale.setScalar(1 + .28 * crossing + wordPulse * .12);
    });
    const trailSpan = reduced ? .045 : .22;
    const trailReveal = smooth((u - .08) / .16);
    const tokenPoint = new THREE.Vector3();
    this.braid.roleTrails.forEach((trail, strand) => {
      trail.material.opacity = reduced ? 0 : trailReveal * (.38 + .42 * crossing);
      if (reduced) return;
      const positions = trail.geometry.getAttribute('position') as THREE.BufferAttribute;
      for (let i = 0; i <= 64; i++) {
        const trailU = clamp01(u - (1 - i / 64) * trailSpan);
        this.braid.curves[strand].getPointAt(trailU, tokenPoint);
        positions.setXYZ(i, tokenPoint.x, tokenPoint.y, tokenPoint.z + .085);
      }
      positions.needsUpdate = true;
    });
    const endpointArrival = smooth((u - .78) / .22);
    this.braid.endpointBadges.forEach(badge => {
      badge.material.opacity = .24 + .76 * endpointArrival;
      const badgeScale = .96 + .04 * endpointArrival;
      badge.scale.set(.9 * badgeScale, .225 * badgeScale, 1);
      badge.position.z = .14 + (reduced ? 0 : .035 * Math.sin(endpointArrival * Math.PI));
    });
    const ring = this.braid.crossingRing;
    ring.material.opacity = .14 + .78 * crossing;
    ring.scale.setScalar(.72 + .72 * crossing);
    ring.rotation.z = reduced ? 0 : (u - .5) * Math.PI;
    const echo = this.braid.crossingEcho;
    echo.material.opacity = reduced ? .18 * crossing : .42 * crossing;
    echo.scale.setScalar(1.15 + .9 * crossing);
    echo.rotation.z = reduced ? 0 : -(u - .5) * Math.PI * 1.5;
    const motion = reduced ? 0 : 1;
    this.braid.strandTubes.forEach((tube, i) => {
      const wave = .5 + .5 * Math.sin((u * 2 - i * .23) * TAU);
      tube.material.emissiveIntensity = .2 + .82 * crossing + .1 * wave * motion;
      this.braid.strandGlows[i].material.opacity = .1 + .28 * crossing + .06 * wave * motion;
    });
    this.braid.echoes.forEach((echo, index) => {
      const strand = Math.floor(index / 2);
      const lag = index % 2;
      const delay = .06 + lag * .06;
      const echoU = clamp01(u - delay);
      const appear = smooth((u - .4 - delay) / .12);
      const fade = 1 - smooth((u - .95) / .05);
      const opacity = reduced ? 0 : (.2 - lag * .045) * appear * fade;
      echo.visible = opacity > .001;
      if (!echo.visible) return;
      this.braid.curves[strand].getPointAt(echoU, echo.position);
      echo.position.z += .035 - lag * .018;
      echo.scale.setScalar(1 - lag * .12);
      echo.traverse(child => {
        const renderable = child as THREE.Mesh;
        if (renderable.material && !Array.isArray(renderable.material)) renderable.material.opacity = opacity;
      });
    });
    const packetAppear = reduced ? 0 : smooth((u - .04) / .14);
    this.braid.packets.forEach((packet, index) => {
      const strand = Math.floor(index / 2);
      const lag = .16 + (index % 2) * .32;
      const packetU = clamp01(u + lag);
      this.braid.curves[strand].getPointAt(packetU, tokenPoint);
      packet.position.copy(tokenPoint);
      packet.position.z += .07;
      const arriveFade = 1 - smooth((packetU - .96) / .04);
      packet.material.opacity = packetAppear * arriveFade * (.42 + .18 * Math.sin(u * TAU * 2 + index));
      packet.scale.setScalar(.72 + .26 * Math.sin(u * TAU + index * 1.7));
      packet.visible = packet.material.opacity > .002;
    });
    const rippleAge = clamp01((u - .52) / .48);
    this.braid.ripples.forEach((ripple, index) => {
      const opacity = reduced || rippleAge <= 0 ? 0 : (1 - smooth(rippleAge)) * (index === 0 ? .34 : .18);
      ripple.material.opacity = opacity;
      ripple.visible = opacity > .002;
      if (!ripple.visible) return;
      ripple.position.z = .36 - index * .02;
      ripple.scale.setScalar(1 + rippleAge * (2.6 + index * .7));
      ripple.rotation.z = u * (index === 0 ? 1.1 : -1.4);
    });

    const phase = u < .34 ? 'APPROACH' : u < .66 ? 'ROLES EXCHANGING' : u < .999 ? 'ARRIVING' : 'SWAPPED';
    setText(this.braid.liveProgress, `σ₁   u = ${u.toFixed(3)}   /   ${phase}`);
    setText(this.braid.liveEndpoint, endpointArrival < .999
      ? 'ENDPOINTS  LEFT S / M   →   RIGHT M / S   ·   STRAND 1 OVER 2'
      : 'ENDPOINTS LOCKED  ·  STRAND 1 = M   /   STRAND 2 = S');
    this.braid.roleA.style.opacity = String(reduced ? .92 : .72 + .2 * smooth(u) + .08 * crossing);
    this.braid.roleB.style.opacity = String(reduced ? .92 : .72 + .2 * smooth(u) + .08 * crossing);
    this.braid.roleA.style.textShadow = `0 0 ${8 + 16 * crossing}px ${YELLOW}88`;
    this.braid.roleB.style.textShadow = `0 0 ${8 + 16 * crossing}px ${BLUE}88`;
    const wordStep = reduced ? Math.min(2, Math.floor(u * 3)) : Math.min(2, Math.floor(u * 2.7));
    this.braidCrossingChips.forEach((chip, index) => {
      const active = index === wordStep;
      chip.style.color = active ? PAPER : '#8fa8ac';
      chip.style.borderColor = active ? YELLOW : '#6f9caa44';
      chip.style.background = active ? '#211b0dc8' : '#071018aa';
      chip.style.boxShadow = active ? `0 0 10px ${YELLOW}44` : 'none';
    });
    const matrixPulse = .35 + .65 * crossing;
    this.braidMatrixCells.forEach((cell, index) => {
      const active = index === 1 || index === 2;
      cell.style.borderColor = active ? `${YELLOW}${Math.round(88 + 120 * matrixPulse).toString(16).padStart(2, '0')}` : '#eeeade33';
      cell.style.color = active ? PAPER : '#eeeade77';
      cell.style.background = active ? `rgba(33,27,13,${.35 + .45 * matrixPulse})` : '#05070a99';
    });
  }

  private buildTrance(): void {
    const stage = this.tranceStage;
    this.stageHeading(stage, '04  /  INTERFERENCE & FORM', CYAN);
    this.stageEquation(stage, 'I=G_A\\cdot G_B', .27, .115, false);
    this.stageEquation(stage, '|x|^n+|y|^n=r^n', .74, .115, false);
    const moireKey = this.stageLabel(stage, 'TWO ROTATING GRATINGS', .27, .185, 'center');
    const formKey = this.stageLabel(stage, 'LIVE SUPERELLIPSE', .74, .185, 'center');
    [moireKey, formKey].forEach(el => {
      el.style.color = PAPER;
      el.style.fontSize = 'clamp(10px, .9vw, 18px)';
      el.style.fontWeight = '600';
      el.style.letterSpacing = '.12em';
      el.style.textShadow = '0 2px 16px #000, 0 0 24px #0008';
    });

    const gratingMaterial = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: { value: 0 },
        uBreath: { value: 0 },
        uAngleA: { value: .28 },
        uAngleB: { value: -.42 },
        uScaleB: { value: 1 },
        uOpacity: { value: .92 },
        uSuperMix: { value: 0 },
        uStatePulse: { value: 0 },
        uBeatEnvelope: { value: 0 },
        uFieldSize: { value: new THREE.Vector2(MOIRE_WIDTH, MOIRE_HEIGHT) },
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
        uniform float uBreath;
        uniform float uAngleA;
        uniform float uAngleB;
        uniform float uScaleB;
        uniform float uOpacity;
        uniform float uSuperMix;
        uniform float uStatePulse;
        uniform float uBeatEnvelope;
        uniform vec2 uFieldSize;
        const vec3 PAPER = vec3(.95, .93, .89);
        const vec3 RED = vec3(.89, .29, .23);
        const vec3 BLUE = vec3(.18, .42, .77);
        void main() {
          vec2 p = (vUv - .5) * uFieldSize;
          vec2 ua = vec2(cos(uAngleA), sin(uAngleA));
          vec2 ub = vec2(cos(uAngleB), sin(uAngleB));
          float phaseA = 38.0 * dot(p, ua) + uBreath;
          float phaseB = 40.0 * uScaleB * dot(p, ub) - uBreath * .72;
          float ga = .5 + .5 * cos(phaseA);
          float gb = .5 + .5 * cos(phaseB);
          float transmission = ga * gb;
          float beat = .5 + .5 * cos(phaseA - phaseB);
          // Thin grating teeth carry the detail; the broad body stays dark so
          // bloom cannot dissolve the interference into a flat wash.
          float thinA = pow(ga, 14.0);
          float thinB = pow(gb, 14.0);
          float gaR = .5 + .5 * cos(phaseA + .05);
          float gbB = .5 + .5 * cos(phaseB - .05);
          vec3 color = vec3(.0035, .0075, .0135);
          color += PAPER * transmission * .055;
          color += PAPER * beat * .095;
          color += RED * thinA * .20;
          color += BLUE * thinB * .23;
          color += RED * pow(gaR, 14.0) * (1.0 - gb) * .10;
          color += BLUE * pow(gbB, 14.0) * (1.0 - ga) * .13;
          color += mix(RED, BLUE, .5 + .5 * sin(uAngleA - uAngleB)) * beat * .055;
          float beatCrest = pow(beat, 7.0);
          float beatContour = 1.0 - smoothstep(.006, .028, abs(beat - .5));
          float beatContourLow = 1.0 - smoothstep(.006, .030, abs(beat - .18));
          float beatHalo = exp(-pow((beat - .82) / .10, 2.0));
          color += vec3(.47, .85, .91) * (
            beatContour * (.075 + .065 * uBeatEnvelope)
            + beatContourLow * .034
            + beatHalo * uBeatEnvelope * .16
          );
          color += PAPER * beatCrest * uBeatEnvelope * .04;
          float raster = .5 + .5 * cos(vUv.x * 1320.0 + vUv.y * 11.0);
          color += (raster - .5) * .010;
          float scan = .5 + .5 * sin(vUv.y * 1020.0);
          color += (scan - .5) * .007;
          float edge = smoothstep(0.0, .075, vUv.x) * smoothstep(0.0, .075, 1.0 - vUv.x)
                     * smoothstep(0.0, .09, vUv.y) * smoothstep(0.0, .09, 1.0 - vUv.y);
          color += mix(vec3(.47, .85, .91), PAPER, .35) * uStatePulse * .12;
          color *= 1.0 - .58 * uSuperMix;
          gl_FragColor = vec4(color, uOpacity * edge);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }
      `,
    });
    const grating = new THREE.Mesh(new THREE.PlaneGeometry(MOIRE_WIDTH, MOIRE_HEIGHT), gratingMaterial);
    grating.position.set(0, -.025, -.16);
    grating.renderOrder = -5;
    const beatProbe = new THREE.Mesh(
      new THREE.RingGeometry(.052, .064, 48),
      new THREE.MeshBasicMaterial({
        color: CYAN, transparent: true, opacity: .9, depthWrite: false,
        depthTest: false, blending: THREE.AdditiveBlending,
      }),
    );
    const beatProbeDot = new THREE.Mesh(
      new THREE.CircleGeometry(.012, 20),
      new THREE.MeshBasicMaterial({ color: PAPER, transparent: true, opacity: .95, depthWrite: false, depthTest: false }),
    );
    beatProbe.position.z = .012;
    beatProbeDot.position.z = .014;
    beatProbe.renderOrder = 10;
    beatProbeDot.renderOrder = 11;
    grating.add(beatProbe, beatProbeDot);
    stage.root.add(grating);

    const moireLayers = [0, 1].map(layer => {
      const material = new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
        uniforms: {
          uTime: { value: 0 },
          uBreath: { value: 0 },
          uAngleA: { value: .28 },
          uAngleB: { value: -.42 },
          uScaleB: { value: 1 },
          uOpacity: { value: .105 },
          uFieldSize: { value: new THREE.Vector2(MOIRE_WIDTH, MOIRE_HEIGHT) },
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
          uniform float uBreath;
          uniform float uAngleA;
          uniform float uAngleB;
          uniform float uScaleB;
          uniform float uOpacity;
          uniform vec2 uFieldSize;
          const vec3 RED = vec3(.89, .29, .23);
          const vec3 BLUE = vec3(.18, .42, .77);
          void main() {
            vec2 p = (vUv - .5) * uFieldSize;
            vec2 ua = vec2(cos(uAngleA), sin(uAngleA));
            vec2 ub = vec2(cos(uAngleB), sin(uAngleB));
            float phaseA = 38.0 * dot(p, ua) + uBreath;
            float phaseB = 40.0 * uScaleB * dot(p, ub) - uBreath * .72;
            float ga = .5 + .5 * cos(phaseA);
            float gb = .5 + .5 * cos(phaseB);
            float g = ${layer === 0 ? 'ga' : 'gb'};
            vec3 color = ${layer === 0 ? 'RED' : 'BLUE'};
            float thin = pow(g, 12.0);
            float scan = .5 + .5 * sin(vUv.y * 780.0 + uTime * .15);
            float edge = smoothstep(0.0, .075, vUv.x) * smoothstep(0.0, .075, 1.0 - vUv.x)
                       * smoothstep(0.0, .09, vUv.y) * smoothstep(0.0, .09, 1.0 - vUv.y);
            color = color * (.18 + thin * .82) + (scan - .5) * .022;
            gl_FragColor = vec4(color, uOpacity * edge);
            #include <tonemapping_fragment>
            #include <colorspace_fragment>
          }
        `,
      });
      const plane = new THREE.Mesh(new THREE.PlaneGeometry(MOIRE_WIDTH, MOIRE_HEIGHT), material);
      plane.position.set(0, -.025, layer === 0 ? -.164 : -.156);
      plane.renderOrder = layer === 0 ? -8 : -7;
      stage.root.add(plane);
      return plane;
    });

    const moireEchoes = [0, 1].map(index => {
      const material = new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        uniforms: {
          uTime: { value: 0 },
          uBreath: { value: 0 },
          uAngleA: { value: .28 },
          uAngleB: { value: -.42 },
          uScaleB: { value: 1 },
          uOpacity: { value: .16 },
          uFieldSize: { value: new THREE.Vector2(MOIRE_WIDTH, MOIRE_HEIGHT) },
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
          uniform float uBreath;
          uniform float uAngleA;
          uniform float uAngleB;
          uniform float uScaleB;
          uniform float uOpacity;
          uniform vec2 uFieldSize;
          const vec3 PAPER = vec3(.95, .93, .89);
          const vec3 RED = vec3(.89, .29, .23);
          const vec3 CYAN = vec3(.47, .85, .91);
          void main() {
            vec2 p = (vUv - .5) * uFieldSize;
            vec2 ua = vec2(cos(uAngleA), sin(uAngleA));
            vec2 ub = vec2(cos(uAngleB), sin(uAngleB));
            float phaseA = 38.0 * dot(p, ua) + uBreath;
            float phaseB = 40.0 * uScaleB * dot(p, ub) - uBreath * .72;
            float ga = .5 + .5 * cos(phaseA);
            float gb = .5 + .5 * cos(phaseB);
            float thinA = pow(ga, 22.0);
            float thinB = pow(gb, 22.0);
            float beat = .5 + .5 * cos(phaseA - phaseB);
            float contour = 1.0 - smoothstep(.004, .022, abs(beat - .5));
            float raster = .5 + .5 * cos(vUv.x * 1650.0 + vUv.y * 13.0);
            float edge = smoothstep(0.0, .075, vUv.x) * smoothstep(0.0, .075, 1.0 - vUv.x)
                       * smoothstep(0.0, .09, vUv.y) * smoothstep(0.0, .09, 1.0 - vUv.y);
            vec3 color = RED * thinA * .24 + CYAN * thinB * .26
              + PAPER * contour * .09
              + CYAN * max(thinA, thinB) * raster * .03;
            gl_FragColor = vec4(color, uOpacity * edge);
            #include <tonemapping_fragment>
            #include <colorspace_fragment>
          }
        `,
      });
      const plane = new THREE.Mesh(new THREE.PlaneGeometry(MOIRE_WIDTH, MOIRE_HEIGHT), material);
      plane.position.set(0, -.025, -.15 + index * .004);
      plane.scale.set(1 - index * .012, 1 + index * .01, 1);
      plane.rotation.z = (index === 0 ? 1 : -1) * .004;
      plane.renderOrder = -6;
      stage.root.add(plane);
      return plane;
    });

    // Instrument bezel: an outer gauge, tick ring and vector arm sit around
    // the interference field, plus a weak radial grating for extra layering.
    const moireRing = line(circlePoints(1.12, 192, 0), CYAN, .16);
    moireRing.position.set(0, -.025, .035);
    moireRing.renderOrder = 1;
    const tickPositions: number[] = [];
    for (let i = 0; i < 48; i++) {
      const angle = i / 48 * TAU;
      const inner = i % 4 === 0 ? 1.015 : 1.065;
      tickPositions.push(
        Math.cos(angle) * inner, -.025 + Math.sin(angle) * inner, .038,
        Math.cos(angle) * 1.115, -.025 + Math.sin(angle) * 1.115, .038,
      );
    }
    const tickGeometry = new THREE.BufferGeometry();
    tickGeometry.setAttribute('position', new THREE.Float32BufferAttribute(tickPositions, 3));
    const moireTicks = new THREE.LineSegments(tickGeometry, new THREE.LineBasicMaterial({
      color: PAPER, transparent: true, opacity: .12, depthWrite: false,
      blending: THREE.AdditiveBlending, toneMapped: false,
    }));
    moireTicks.renderOrder = 1;
    const probeGeometry = new THREE.BufferGeometry();
    probeGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(2 * 3), 3));
    const moireProbe = new THREE.Line(probeGeometry, new THREE.LineBasicMaterial({
      color: CYAN, transparent: true, opacity: .5, depthWrite: false,
      blending: THREE.AdditiveBlending, toneMapped: false,
    }));
    moireProbe.frustumCulled = false;
    moireProbe.renderOrder = 2;
    stage.root.add(moireRing, moireTicks, moireProbe);

    const moireRadial = new THREE.Mesh(
      new THREE.PlaneGeometry(MOIRE_WIDTH, MOIRE_HEIGHT),
      new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        uniforms: {
          uTime: { value: 0 },
          uOpacity: { value: .55 },
          uAngleA: { value: .28 },
          uAngleB: { value: -.42 },
          uBreath: { value: 0 },
          uFieldSize: { value: new THREE.Vector2(MOIRE_WIDTH, MOIRE_HEIGHT) },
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
          uniform float uOpacity;
          uniform float uAngleA;
          uniform float uAngleB;
          uniform float uBreath;
          uniform vec2 uFieldSize;
          const vec3 PAPER = vec3(.95, .93, .89);
          const vec3 GOLD = vec3(.91, .73, .19);
          const vec3 CYAN = vec3(.47, .85, .91);
          void main() {
            vec2 p = (vUv - .5) * uFieldSize;
            float radius = length(p);
            float angle = atan(p.y, p.x);
            float rings = .5 + .5 * cos(radius * 44.0 - uTime * .34 + uBreath * .4);
            float spokes = pow(.5 + .5 * cos(angle * 20.0 + uAngleB * 2.4), 16.0);
            float cross = .5 + .5 * cos((angle + uAngleA) * 10.0);
            vec3 color = CYAN * rings * .10 + GOLD * spokes * .10 + PAPER * cross * .025;
            float edge = smoothstep(0.0, .075, vUv.x) * smoothstep(0.0, .075, 1.0 - vUv.x)
                       * smoothstep(0.0, .09, vUv.y) * smoothstep(0.0, .09, 1.0 - vUv.y);
            float fade = 1.0 - smoothstep(.58, .78, length(vUv - .5));
            gl_FragColor = vec4(color, (rings * .24 + spokes * .26 + .05) * uOpacity * edge * fade);
            #include <tonemapping_fragment>
            #include <colorspace_fragment>
          }
        `,
      }),
    );
    moireRadial.position.set(0, -.025, -.135);
    moireRadial.renderOrder = -5;
    stage.root.add(moireRadial);

    const superGroup = new THREE.Group();
    superGroup.position.z = .02;
    stage.root.add(superGroup);
    superGroup.add(line([new THREE.Vector3(-1.12, 0, 0), new THREE.Vector3(1.12, 0, 0)], '#eeeade', .13));
    superGroup.add(line([new THREE.Vector3(0, -1.02, 0), new THREE.Vector3(0, 1.02, 0)], '#eeeade', .13));
    superGroup.add(line(circlePoints(1.01, 160, -.01), '#eeeade', .12));

    const samples = 384;
    const radius = .91;
    const centerline = new Float32Array((samples + 1) * 3);
    const makeRibbonGeometry = () => {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array((samples + 1) * 2 * 3), 3));
      geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array((samples + 1) * 2 * 3), 3));
      const indices: number[] = [];
      for (let i = 0; i < samples; i++) {
        const a = i * 2;
        indices.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
      }
      geometry.setIndex(indices);
      return geometry;
    };
    const palette = [new THREE.Color(RED), new THREE.Color(YELLOW), new THREE.Color(PAPER), new THREE.Color(BLUE), new THREE.Color(CYAN), new THREE.Color(RED)];
    const writeColors = (geometry: THREE.BufferGeometry) => {
      const attribute = geometry.getAttribute('color') as THREE.BufferAttribute;
      for (let i = 0; i <= samples; i++) {
        const p = i / samples * (palette.length - 1);
        const index = Math.min(palette.length - 2, Math.floor(p));
        const color = palette[index].clone().lerp(palette[index + 1], p - index);
        attribute.setXYZ(i * 2, color.r, color.g, color.b);
        attribute.setXYZ(i * 2 + 1, color.r, color.g, color.b);
      }
      attribute.needsUpdate = true;
    };
    const ribbonGeometry = makeRibbonGeometry();
    const glowGeometry = makeRibbonGeometry();
    writeColors(ribbonGeometry);
    writeColors(glowGeometry);
    const ribbon = new THREE.Mesh(ribbonGeometry, new THREE.MeshBasicMaterial({
      vertexColors: true, transparent: true, opacity: .95, side: THREE.DoubleSide, depthWrite: false,
    }));
    const glow = new THREE.Mesh(glowGeometry, new THREE.MeshBasicMaterial({
      vertexColors: true, transparent: true, opacity: .16, side: THREE.DoubleSide,
      depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    ribbon.frustumCulled = false;
    glow.frustumCulled = false;
    ribbon.renderOrder = 4;
    glow.renderOrder = 3;
    superGroup.add(glow, ribbon);

    const fillGeometry = new THREE.BufferGeometry();
    fillGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array((samples + 2) * 3), 3));
    const fillIndices: number[] = [];
    for (let i = 0; i < samples; i++) fillIndices.push(0, i + 1, i + 2);
    fillGeometry.setIndex(fillIndices);
    const fill = new THREE.Mesh(fillGeometry, new THREE.MeshBasicMaterial({
      color: YELLOW, transparent: true, opacity: .04, side: THREE.DoubleSide,
      depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    fill.frustumCulled = false;
    fill.renderOrder = 2;
    superGroup.add(fill);

    const tubeRing = SUPER_TUBE_SIDES + 1;
    const tubeGeometry = new THREE.BufferGeometry();
    tubeGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array((samples + 1) * tubeRing * 3), 3));
    tubeGeometry.setAttribute('normal', new THREE.BufferAttribute(new Float32Array((samples + 1) * tubeRing * 3), 3));
    const tubeColors = new Float32Array((samples + 1) * tubeRing * 3);
    const tubeIndices: number[] = [];
    for (let i = 0; i <= samples; i++) {
      const p = i / samples * (palette.length - 1);
      const index = Math.min(palette.length - 2, Math.floor(p));
      const color = palette[index].clone().lerp(palette[index + 1], p - index);
      for (let j = 0; j <= SUPER_TUBE_SIDES; j++) {
        const offset = (i * tubeRing + j) * 3;
        tubeColors[offset] = color.r;
        tubeColors[offset + 1] = color.g;
        tubeColors[offset + 2] = color.b;
        if (i < samples && j < SUPER_TUBE_SIDES) {
          const a = i * tubeRing + j;
          const b = (i + 1) * tubeRing + j;
          tubeIndices.push(a, b, a + 1, b, b + 1, a + 1);
        }
      }
    }
    tubeGeometry.setAttribute('color', new THREE.BufferAttribute(tubeColors, 3));
    tubeGeometry.setIndex(tubeIndices);
    const superTube = new THREE.Mesh(tubeGeometry, new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: .22, metalness: .42,
      emissive: CYAN, emissiveIntensity: .11,
      transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false,
    }));
    superTube.frustumCulled = false;
    superTube.renderOrder = 5;
    superGroup.add(superTube);

    // A one-pixel core line rides the ribbon so the form keeps a crisp edge
    // after bloom and aberration instead of dissolving into a glow.
    const contourGeometry = new THREE.BufferGeometry();
    contourGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array((samples + 1) * 3), 3));
    const contour = new THREE.Line(contourGeometry, new THREE.LineBasicMaterial({
      color: PAPER, transparent: true, opacity: 0, depthWrite: false,
      blending: THREE.AdditiveBlending, toneMapped: false,
    }));
    contour.frustumCulled = false;
    contour.renderOrder = 6;
    superGroup.add(contour);
    const contourEchoes = [0, 1].map(index => {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(161 * 3), 3));
      const echo = new THREE.Line(geometry, new THREE.LineBasicMaterial({
        color: index === 0 ? CYAN : PAPER, transparent: true, opacity: 0,
        depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false,
      }));
      echo.frustumCulled = false;
      echo.renderOrder = 5.7 - index * .1;
      echo.visible = false;
      superGroup.add(echo);
      return echo;
    });

    const dots = Array.from({ length: 4 }, () => {
      const dot = new THREE.Mesh(new THREE.SphereGeometry(.026, 12, 8), new THREE.MeshBasicMaterial({ color: PAPER }));
      superGroup.add(dot);
      return dot;
    });

    const tracerSegments = 28;
    const tracerGeometry = new THREE.BufferGeometry();
    tracerGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array((tracerSegments + 1) * 3), 3));
    const tracerColors = new Float32Array((tracerSegments + 1) * 3);
    const tracerColor = new THREE.Color(CYAN);
    for (let i = 0; i <= tracerSegments; i++) {
      const fade = .08 + .92 * i / tracerSegments;
      tracerColors[i * 3] = tracerColor.r * fade;
      tracerColors[i * 3 + 1] = tracerColor.g * fade;
      tracerColors[i * 3 + 2] = tracerColor.b * fade;
    }
    tracerGeometry.setAttribute('color', new THREE.BufferAttribute(tracerColors, 3));
    const tracer = new THREE.Line(tracerGeometry, new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity: 0,
      depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    const tracerHead = new THREE.Mesh(
      new THREE.SphereGeometry(.032, 16, 10),
      new THREE.MeshBasicMaterial({ color: CYAN, transparent: true, opacity: 0, depthWrite: false }),
    );
    tracer.frustumCulled = false;
    tracer.renderOrder = 7;
    tracerHead.renderOrder = 8;
    superGroup.add(tracer, tracerHead);

    const morphGhosts: TranceVisual['morphGhosts'] = [BLUE, CYAN, PAPER, YELLOW].map((color, ghostIndex) => {
      const segments = 160;
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array((segments + 1) * 3), 3));
      const ghost = new THREE.Line(geometry, new THREE.LineBasicMaterial({
        color, transparent: true, opacity: 0, depthWrite: false,
        blending: THREE.AdditiveBlending,
      }));
      ghost.frustumCulled = false;
      ghost.renderOrder = 1 + ghostIndex * .1;
      ghost.position.z = -.018 * (ghostIndex + 1);
      ghost.visible = false;
      superGroup.add(ghost);
      return ghost;
    });
    const formGhosts: TranceVisual['formGhosts'] = SUPER_NAMES.map(([keyN], ghostIndex) => {
      const segments = 192;
      const exponent = 2 / keyN;
      const positions = new Float32Array((segments + 1) * 3);
      for (let i = 0; i <= segments; i++) {
        const theta = i / segments * TAU;
        const c = Math.cos(theta);
        const s = Math.sin(theta);
        positions[i * 3] = radius * Math.sign(c) * Math.pow(Math.abs(c), exponent);
        positions[i * 3 + 1] = radius * Math.sign(s) * Math.pow(Math.abs(s), exponent);
      }
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      const ghost = new THREE.Line(geometry, new THREE.LineBasicMaterial({
        color: FORM_GHOST_COLORS[ghostIndex], transparent: true, opacity: 0,
        depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false,
      }));
      ghost.frustumCulled = false;
      ghost.renderOrder = 1.4 + ghostIndex * .02;
      ghost.position.z = -.034 - ghostIndex * .006;
      ghost.visible = false;
      superGroup.add(ghost);
      return ghost;
    });

    // Curvature comb: outward normal spikes whose length tracks |κ(s)|.
    // It hugs the form's outside edge, so it never enters the fill or the lyric band.
    const combGeometry = new THREE.BufferGeometry();
    combGeometry.setAttribute('position', new THREE.BufferAttribute(
      new Float32Array(CURVATURE_COMB_SEGMENTS * 2 * 3), 3,
    ));
    const curvatureComb = new THREE.LineSegments(combGeometry, new THREE.LineBasicMaterial({
      color: CYAN, transparent: true, opacity: 0, depthWrite: false,
      blending: THREE.AdditiveBlending, toneMapped: false,
    }));
    curvatureComb.frustumCulled = false;
    curvatureComb.renderOrder = 2.2;
    curvatureComb.visible = false;
    superGroup.add(curvatureComb);
    const combEcho = new THREE.LineSegments(combGeometry, new THREE.LineBasicMaterial({
      color: CYAN, transparent: true, opacity: 0, depthWrite: false,
      blending: THREE.AdditiveBlending, toneMapped: false,
    }));
    combEcho.frustumCulled = false;
    combEcho.renderOrder = 2.1;
    combEcho.position.z = -.012;
    combEcho.scale.setScalar(1.028);
    combEcho.visible = false;
    superGroup.add(combEcho);

    // Two stage-local depth orbits add parallax around the form. They sit behind
    // the ribbon and outside r=1, so the fill, lyrics and invariant panel stay clear.
    const orbitSpecs = [
      { radius: 1.12, color: CYAN, tiltX: 1.02, tiltY: .18, speed: .14, phase: .4, count: 10 },
      { radius: 1.3, color: BLUE, tiltX: -1.12, tiltY: -.24, speed: -.1, phase: 2.1, count: 8 },
    ] as const;
    const formOrbits: FormOrbit[] = orbitSpecs.map(spec => {
      const group = new THREE.Group();
      group.position.z = -.12;
      group.rotation.set(spec.tiltX, spec.tiltY, .1);
      const ring = line(circlePoints(spec.radius, 192, 0), spec.color, .13);
      ring.renderOrder = 0;
      group.add(ring);
      const packetGeometry = new THREE.BufferGeometry();
      packetGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(spec.count * 3), 3));
      (packetGeometry.getAttribute('position') as THREE.BufferAttribute).setUsage(THREE.DynamicDrawUsage);
      const packets = new THREE.Points(packetGeometry, new THREE.PointsMaterial({
        color: spec.color, size: .032, transparent: true, opacity: .5,
        depthWrite: false, blending: THREE.AdditiveBlending, sizeAttenuation: true, toneMapped: false,
      }));
      packets.frustumCulled = false;
      packets.renderOrder = 1;
      group.add(packets);
      stage.root.add(group);
      return {
        group, ring, packets, radius: spec.radius, speed: spec.speed,
        phase: spec.phase, tiltX: spec.tiltX, tiltY: spec.tiltY, count: spec.count,
      };
    });

    const sparkSeeds = new Float32Array(SPARK_COUNT * 3);
    const sparkColors = new Float32Array(SPARK_COUNT * 3);
    const sparkPalette = [CYAN, PAPER, YELLOW, BLUE, RED].map(color => new THREE.Color(color));
    for (let i = 0; i < SPARK_COUNT; i++) {
      sparkSeeds[i * 3] = fract(Math.sin((i + 1) * 12.9898) * 43758.5453);
      sparkSeeds[i * 3 + 1] = fract(Math.sin((i + 1) * 78.233) * 43758.5453);
      sparkSeeds[i * 3 + 2] = fract(Math.sin((i + 1) * 39.425) * 43758.5453);
      const color = sparkPalette[i % sparkPalette.length];
      sparkColors[i * 3] = color.r;
      sparkColors[i * 3 + 1] = color.g;
      sparkColors[i * 3 + 2] = color.b;
    }
    const sparkGeometry = new THREE.BufferGeometry();
    sparkGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(SPARK_COUNT * 3), 3));
    sparkGeometry.setAttribute('color', new THREE.BufferAttribute(sparkColors, 3));
    const sparks = new THREE.Points(sparkGeometry, new THREE.PointsMaterial({
      size: .022, vertexColors: true, transparent: true, opacity: 0,
      depthWrite: false, blending: THREE.AdditiveBlending, sizeAttenuation: true, toneMapped: false,
    }));
    sparks.frustumCulled = false;
    sparks.renderOrder = 6;
    sparks.visible = false;
    superGroup.add(sparks);

    const beatStripGroup = new THREE.Group();
    beatStripGroup.position.set(0, -.88, .045);
    stage.root.add(beatStripGroup);
    const beatStripGeometry = new THREE.BufferGeometry();
    beatStripGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array((BEAT_STRIP_SAMPLES + 1) * 3), 3));
    const beatStrip = new THREE.Line(beatStripGeometry, new THREE.LineBasicMaterial({
      color: CYAN, transparent: true, opacity: 0, depthWrite: false,
      blending: THREE.AdditiveBlending, toneMapped: false,
    }));
    beatStrip.frustumCulled = false;
    beatStrip.renderOrder = 4;
    const beatFillGeometry = new THREE.BufferGeometry();
    beatFillGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array((BEAT_STRIP_SAMPLES + 1) * 2 * 3), 3));
    const beatFillIndices: number[] = [];
    for (let i = 0; i < BEAT_STRIP_SAMPLES; i++) {
      const a = i * 2;
      beatFillIndices.push(a, a + 2, a + 1, a + 1, a + 2, a + 3);
    }
    beatFillGeometry.setIndex(beatFillIndices);
    const beatFill = new THREE.Mesh(beatFillGeometry, new THREE.MeshBasicMaterial({
      color: CYAN, transparent: true, opacity: 0, side: THREE.DoubleSide,
      depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false,
    }));
    beatFill.frustumCulled = false;
    beatFill.renderOrder = 3;
    const beatBaseline = line([
      new THREE.Vector3(-BEAT_STRIP_HALF_WIDTH, 0, -.002),
      new THREE.Vector3(BEAT_STRIP_HALF_WIDTH, 0, -.002),
    ], '#eeeade', .12);
    beatBaseline.renderOrder = 2;
    const beatCursor = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, -.11, .004),
        new THREE.Vector3(0, .11, .004),
      ]),
      new THREE.LineBasicMaterial({
        color: CYAN, transparent: true, opacity: 0, depthWrite: false,
        blending: THREE.AdditiveBlending, toneMapped: false,
      }),
    );
    beatCursor.renderOrder = 5;
    const beatCursorDot = new THREE.Mesh(
      new THREE.CircleGeometry(.014, 16),
      new THREE.MeshBasicMaterial({ color: PAPER, transparent: true, opacity: 0, depthWrite: false, depthTest: false, toneMapped: false }),
    );
    beatCursorDot.renderOrder = 6;
    beatStripGroup.add(beatFill, beatStrip, beatBaseline, beatCursor, beatCursorDot);

    [ribbonGeometry, glowGeometry, fillGeometry, tubeGeometry, tracerGeometry, ...morphGhosts.map(ghost => ghost.geometry)]
      .forEach(geometry => {
        (geometry.getAttribute('position') as THREE.BufferAttribute).setUsage(THREE.DynamicDrawUsage);
        const normal = geometry.getAttribute('normal');
        if (normal) (normal as THREE.BufferAttribute).setUsage(THREE.DynamicDrawUsage);
      });
    (beatStripGeometry.getAttribute('position') as THREE.BufferAttribute).setUsage(THREE.DynamicDrawUsage);
    (beatFillGeometry.getAttribute('position') as THREE.BufferAttribute).setUsage(THREE.DynamicDrawUsage);
    (sparkGeometry.getAttribute('position') as THREE.BufferAttribute).setUsage(THREE.DynamicDrawUsage);

    const liveN = this.stageLabel(stage, '', .05, .29);
    const liveName = this.stageLabel(stage, '', .05, .37);
    liveN.style.color = PAPER;
    liveName.style.color = YELLOW;
    liveN.style.fontSize = 'clamp(10px, .82vw, 16px)';
    liveN.style.whiteSpace = 'pre-line';
    liveN.style.textTransform = 'none';
    liveN.style.transformOrigin = 'left center';
    liveName.style.fontSize = 'clamp(9px, .72vw, 14px)';
    liveName.style.maxWidth = '16vw';
    liveName.style.textTransform = 'none';
    const angleA = this.stageLabel(stage, '', .95, .30, 'right');
    const angleB = this.stageLabel(stage, '', .95, .37, 'right');
    angleA.style.color = RED;
    angleB.style.color = BLUE;
    angleA.style.fontSize = 'clamp(8px, .66vw, 12px)';
    angleB.style.fontSize = 'clamp(8px, .66vw, 12px)';
    angleA.style.maxWidth = '14vw';
    angleB.style.maxWidth = '14vw';
    angleA.style.textTransform = 'none';
    angleB.style.textTransform = 'none';
    const liveBeat = this.stageLabel(stage, '', .95, .56, 'right');
    liveBeat.style.color = CYAN;
    liveBeat.style.fontSize = 'clamp(8px, .62vw, 11px)';
    liveBeat.style.maxWidth = '14vw';
    liveBeat.style.whiteSpace = 'pre-line';
    liveBeat.style.textTransform = 'none';
    const liveMemory = this.stageLabel(stage, '', .05, .55);
    liveMemory.style.color = '#eeeade99';
    liveMemory.style.fontSize = 'clamp(8px, .62vw, 11px)';
    liveMemory.style.letterSpacing = '.04em';
    liveMemory.style.maxWidth = '13vw';
    liveMemory.style.whiteSpace = 'pre-line';
    liveMemory.style.textTransform = 'none';

    const formAtlas = document.createElement('div');
    formAtlas.style.cssText = 'position:absolute;display:grid;gap:3px;font:400 clamp(8px,.58vw,11px)/1.45 "IBM Plex Mono",monospace;letter-spacing:.08em;text-transform:none;text-shadow:0 1px 8px #000;';
    const formAtlasTitle = document.createElement('div');
    formAtlasTitle.textContent = 'FORM HISTORY / n-KEY GHOSTS';
    formAtlasTitle.style.cssText = `color:${CYAN};letter-spacing:.16em;margin-bottom:2px;`;
    formAtlas.append(formAtlasTitle);
    const formAtlasRows = SUPER_NAMES.map(([keyN, name], keyIndex) => {
      const row = document.createElement('div');
      const swatch = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      swatch.setAttribute('width', '22');
      swatch.setAttribute('height', '22');
      swatch.setAttribute('viewBox', '-11 -11 22 22');
      swatch.style.cssText = `flex:none;margin-right:5px;color:${FORM_GHOST_COLORS[keyIndex]};`;
      const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
      const exponent = 2 / keyN;
      let outline = '';
      for (let i = 0; i <= 40; i++) {
        const angle = i / 40 * TAU;
        const c = Math.cos(angle);
        const s = Math.sin(angle);
        const x = 9 * Math.sign(c) * Math.pow(Math.abs(c), exponent);
        const y = 9 * Math.sign(s) * Math.pow(Math.abs(s), exponent);
        outline += `${i === 0 ? 'M' : 'L'}${x.toFixed(2)} ${y.toFixed(2)}`;
      }
      path.setAttribute('d', outline);
      path.setAttribute('fill', 'none');
      path.setAttribute('stroke', 'currentColor');
      path.setAttribute('stroke-width', '1.2');
      swatch.append(path);
      row.append(swatch, document.createTextNode(`n=${keyN === 2 / 3 ? '2/3' : String(keyN)} · ${name}`));
      row.style.cssText = `display:flex;align-items:center;padding-left:7px;border-left:2px solid ${FORM_GHOST_COLORS[keyIndex]}55;white-space:nowrap;`;
      formAtlas.append(row);
      return row;
    });
    this.place(stage, formAtlas, .05, .615);

    // Exact live invariants, right-anchored below the beat readout. The panel
    // grows leftwards, so it can never push past the right screen edge.
    const invariantPanel = document.createElement('div');
    invariantPanel.style.cssText = 'position:absolute;display:grid;grid-template-columns:auto auto;column-gap:14px;row-gap:1px;align-items:baseline;padding:6px 0 6px 9px;border-left:2px solid #77d9e866;font:400 clamp(8px,.58vw,11px)/1.5 "IBM Plex Mono",monospace;letter-spacing:.06em;text-transform:none;text-shadow:0 1px 8px #000;background:linear-gradient(90deg,#05070a66,transparent 88%);';
    const invariantTitle = document.createElement('div');
    invariantTitle.textContent = 'LIVE INVARIANTS · r = 1';
    invariantTitle.style.cssText = `grid-column:1 / -1;color:${CYAN};letter-spacing:.16em;margin-bottom:1px;`;
    const invariantFormula = document.createElement('div');
    invariantFormula.textContent = 'A = 4r² Γ(1+1/n)² / Γ(1+2/n)';
    invariantFormula.style.cssText = 'grid-column:1 / -1;color:#eeeadebb;font-size:1.05em;margin-bottom:3px;white-space:nowrap;';
    invariantPanel.append(invariantTitle, invariantFormula);
    const invariantValues: HTMLElement[] = [];
    ['A / r²', 'P / r (NUM)', 'κ EXP 1−2/n', '2 / n'].forEach(labelText => {
      const labelEl = document.createElement('div');
      labelEl.textContent = labelText;
      labelEl.style.cssText = 'color:#eeeade77;white-space:nowrap;';
      const valueEl = document.createElement('div');
      valueEl.textContent = '';
      valueEl.style.cssText = `color:${PAPER};text-align:right;min-width:5.2em;font-variant-numeric:tabular-nums;white-space:nowrap;`;
      invariantPanel.append(labelEl, valueEl);
      invariantValues.push(valueEl);
    });
    const curvatureCanvas = document.createElement('canvas');
    curvatureCanvas.width = 320;
    curvatureCanvas.height = 52;
    curvatureCanvas.style.cssText = 'grid-column:1 / -1;width:clamp(190px,16vw,300px);height:auto;margin-top:5px;border-top:1px solid #77d9e833;opacity:.92;';
    invariantPanel.append(curvatureCanvas);
    const invariantFooter = document.createElement('div');
    invariantFooter.textContent = 'COMB ∝ |κ(s)| · OUTWARD NORMALS';
    invariantFooter.style.cssText = 'grid-column:1 / -1;color:#eeeade66;font-size:.94em;margin-top:3px;white-space:nowrap;';
    invariantPanel.append(invariantFooter);
    this.place(stage, invariantPanel, .95, .635, 'right');

    // Morph timeline: log2(n) ladder with a live marker and a delayed ghost marker.
    const morphRail = document.createElement('div');
    morphRail.style.cssText = 'position:absolute;display:flex;flex-direction:column;gap:3px;font:400 clamp(9px,.6vw,12px)/1.3 "IBM Plex Mono",monospace;letter-spacing:.06em;text-transform:none;text-shadow:0 1px 8px #000;';
    const morphTitle = document.createElement('div');
    morphTitle.textContent = 'MORPH TIMELINE · n-KEY LADDER';
    morphTitle.style.cssText = `color:${CYAN};letter-spacing:.14em;white-space:nowrap;`;
    const morphTrack = document.createElement('div');
    morphTrack.style.cssText = 'position:relative;height:17px;';
    const morphBaseline = document.createElement('span');
    morphBaseline.style.cssText = 'position:absolute;left:0;right:0;top:8px;height:1px;background:#eeeade33;';
    morphTrack.append(morphBaseline);
    const morphTicks: HTMLElement[] = [];
    const morphTickLabels: HTMLElement[] = [];
    const morphLabelRow = document.createElement('div');
    morphLabelRow.style.cssText = 'position:relative;height:12px;';
    SUPER_NAMES.forEach(([keyN, name], keyIndex) => {
      const u = superKeyRailU(keyN);
      const color = FORM_GHOST_COLORS[keyIndex];
      const tick = document.createElement('span');
      tick.title = `n=${keyN === 2 / 3 ? '2/3' : String(keyN)} · ${name}`;
      tick.style.cssText = `position:absolute;left:${(u * 100).toFixed(3)}%;top:5px;width:1px;height:7px;background:${color}66;transform:translateX(-50%);`;
      morphTrack.append(tick);
      morphTicks.push(tick);
      const keyLabel = document.createElement('span');
      keyLabel.textContent = keyN === 2 / 3 ? '2/3' : String(keyN);
      keyLabel.style.cssText = `position:absolute;left:${(u * 100).toFixed(3)}%;top:0;color:${color}aa;font-size:.94em;white-space:nowrap;transform:${keyIndex === 0 ? 'translateX(0)' : keyIndex === SUPER_NAMES.length - 1 ? 'translateX(-100%)' : 'translateX(-50%)'};`;
      morphLabelRow.append(keyLabel);
      morphTickLabels.push(keyLabel);
    });
    const morphGhostMarker = document.createElement('span');
    morphGhostMarker.style.cssText = 'position:absolute;left:0;top:4px;width:1px;height:9px;background:#eeeade;opacity:0;transform:translateX(-50%);';
    const morphMarker = document.createElement('span');
    morphMarker.style.cssText = `position:absolute;left:0;top:1px;width:2px;height:15px;background:${CYAN};box-shadow:0 0 9px ${CYAN};transform:translateX(-50%);`;
    const morphMarkerDot = document.createElement('span');
    morphMarkerDot.style.cssText = `position:absolute;left:50%;top:-3px;width:6px;height:6px;margin-left:-3px;border-radius:50%;background:${CYAN};box-shadow:0 0 8px ${CYAN};`;
    morphMarker.append(morphMarkerDot);
    morphTrack.append(morphGhostMarker, morphMarker);
    morphRail.append(morphTitle, morphTrack, morphLabelRow);
    this.place(stage, morphRail, .05, .75);

    const beatLabel = this.stageLabel(stage, 'MOIRÉ BEAT ENVELOPE · Δφ(s) ALONG ∇Δk · s ∈ [−0.45, +0.45]', .5, .835, 'center');
    beatLabel.style.color = '#eeeadebb';
    beatLabel.style.fontSize = 'clamp(8px, .56vw, 11px)';
    beatLabel.style.letterSpacing = '.14em';
    beatLabel.style.whiteSpace = 'nowrap';
    beatLabel.style.textTransform = 'none';
    this.stageLabel(stage, '2/3  →  1  →  2  →  4  →  8', .5, .225, 'center').style.color = '#eeeade88';
    this.sealStageContent(stage, STAGE_CONTENT_Y[3]);

    this.trance = {
      grating, moireLayers, moireEchoes, moireRing, moireTicks, moireProbe, moireRadial, superGroup, superTube, contour, contourEchoes, contourEchoN: new Float64Array(2).fill(Number.NaN), combEcho, ribbon, glow, fill, dots, tracer, tracerHead, curvatureCanvas,
      formOrbits,
      beatProbe, beatProbeDot, morphGhosts, morphGhostN: new Float64Array(morphGhosts.length).fill(Number.NaN),
      formGhosts, curvatureComb, formAtlas, formAtlasRows,
      invariantPanel, invariantValues, morphRail, morphMarker, morphGhostMarker, morphTicks, morphTickLabels,
      morphMarkerU: Number.NaN, morphGhostU: Number.NaN,
      beatStrip, beatFill, beatCursor, beatCursorDot, beatLabel,
      sparks, sparkSeeds, centerline, superN: Number.NaN, liveN, liveName, liveBeat, liveMemory, angleA, angleB, samples, radius,
    };
  }

  private sweepN(t: number, reduced = this.ctx.reducedMotion): number {
    const start = this.timing(48).start;
    const end = Math.max(start + .001, this.section.end);
    const p = clamp01((t - start) / (end - start));
    if (reduced) {
      let value = SUPER_KEYS[0][1];
      for (const [keyTime, keyValue] of SUPER_KEYS) {
        if (p < keyTime - 1e-9) break;
        value = keyValue;
      }
      return value;
    }
    for (let i = 0; i < SUPER_KEYS.length - 1; i++) {
      const [t0, n0] = SUPER_KEYS[i];
      const [t1, n1] = SUPER_KEYS[i + 1];
      if (p <= t1) return lerp(n0, n1, smooth((p - t0) / Math.max(.0001, t1 - t0)));
    }
    return 8;
  }

  private sweepNVelocity(t: number): number {
    if (this.ctx.reducedMotion) return 0;
    const start = this.timing(48).start;
    const duration = Math.max(.001, this.section.end - start);
    const p = clamp01((t - start) / duration);
    for (let i = 0; i < SUPER_KEYS.length - 1; i++) {
      const [t0, n0] = SUPER_KEYS[i];
      const [t1, n1] = SUPER_KEYS[i + 1];
      if (p <= t1) {
        const local = clamp01((p - t0) / Math.max(.0001, t1 - t0));
        return Math.abs((n1 - n0) * 6 * local * (1 - local) / (duration * (t1 - t0)));
      }
    }
    return 0;
  }

  private updateFormOrbits(t: number, alpha: number): void {
    const reduced = this.ctx.reducedMotion;
    this.trance.formOrbits.forEach((orbit, index) => {
      orbit.group.rotation.x = orbit.tiltX + (reduced ? 0 : Math.sin(t * .13 + index * 1.7) * .06);
      orbit.group.rotation.y = orbit.tiltY + (reduced ? 0 : Math.cos(t * .11 + index * 2.1) * .05);
      orbit.group.rotation.z = .1 + (reduced ? 0 : t * .035 * (index === 0 ? 1 : -1));
      const positions = orbit.packets.geometry.getAttribute('position') as THREE.BufferAttribute;
      for (let i = 0; i < orbit.count; i++) {
        const angle = orbit.phase + i / orbit.count * TAU + (reduced ? 0 : t * orbit.speed);
        positions.setXYZ(i, Math.cos(angle) * orbit.radius, Math.sin(angle) * orbit.radius, 0);
      }
      positions.needsUpdate = true;
      orbit.ring.material.opacity = .07 + .05 * alpha;
      orbit.packets.material.opacity = reduced ? .26 : .3 + .25 * alpha;
      orbit.group.visible = alpha > .001;
    });
  }

  private updateSuperellipse(n: number, alpha: number, t: number, morphActivity: number): void {
    const visual = this.trance;
    const reduced = this.ctx.reducedMotion;
    if (alpha <= .001) {
      visual.superGroup.visible = false;
      visual.morphGhosts.forEach(ghost => {
        ghost.visible = false;
        ghost.material.opacity = 0;
      });
      visual.formGhosts.forEach(ghost => {
        ghost.visible = false;
        ghost.material.opacity = 0;
      });
      visual.sparks.visible = false;
      visual.sparks.material.opacity = 0;
      visual.formAtlas.style.opacity = '0';
      visual.invariantPanel.style.opacity = '0';
      visual.morphRail.style.opacity = '0';
      visual.curvatureComb.visible = false;
      visual.curvatureComb.material.opacity = 0;
      visual.contourEchoes.forEach(echo => {
        echo.visible = false;
        echo.material.opacity = 0;
      });
      visual.combEcho.visible = false;
      visual.combEcho.material.opacity = 0;
      visual.tracer.material.opacity = 0;
      visual.tracerHead.material.opacity = 0;
      return;
    }

    const samples = visual.samples;
    const radius = visual.radius;
    const center = visual.centerline;
    if (visual.superN !== n) {
      const exponent = 2 / n;
      for (let i = 0; i <= samples; i++) {
        const theta = i / samples * TAU;
        const c = Math.cos(theta);
        const s = Math.sin(theta);
        const offset = i * 3;
        center[offset] = radius * Math.sign(c) * Math.pow(Math.abs(c), exponent);
        center[offset + 1] = radius * Math.sign(s) * Math.pow(Math.abs(s), exponent);
        center[offset + 2] = .04;
      }
      const ribbonPositions = visual.ribbon.geometry.getAttribute('position') as THREE.BufferAttribute;
      const glowPositions = visual.glow.geometry.getAttribute('position') as THREE.BufferAttribute;
      const tubePositions = visual.superTube.geometry.getAttribute('position') as THREE.BufferAttribute;
      const tubeNormals = visual.superTube.geometry.getAttribute('normal') as THREE.BufferAttribute;
      const fillPositions = visual.fill.geometry.getAttribute('position') as THREE.BufferAttribute;
      const contourPositions = visual.contour.geometry.getAttribute('position') as THREE.BufferAttribute;
      const tubeRing = SUPER_TUBE_SIDES + 1;
      fillPositions.setXYZ(0, 0, 0, .02);
      for (let i = 0; i <= samples; i++) {
        const offset = i * 3;
        const previous = ((i - 1 + samples) % samples) * 3;
        const next = ((i + 1) % samples) * 3;
        const dx = center[next] - center[previous];
        const dy = center[next + 1] - center[previous + 1];
        const length = Math.hypot(dx, dy);
        // The parametric superellipse runs counter-clockwise, so the outward
        // normal is (dy, −dx); (−dy, dx) inverted the tube lighting.
        const nx = length > 1e-8 ? dy / length : 1;
        const ny = length > 1e-8 ? -dx / length : 0;
        const x = center[offset];
        const y = center[offset + 1];
        const z = center[offset + 2];
        ribbonPositions.setXYZ(i * 2, x - nx * .009, y - ny * .009, z);
        ribbonPositions.setXYZ(i * 2 + 1, x + nx * .009, y + ny * .009, z);
        glowPositions.setXYZ(i * 2, x - nx * .029, y - ny * .029, z);
        glowPositions.setXYZ(i * 2 + 1, x + nx * .029, y + ny * .029, z);
        fillPositions.setXYZ(i + 1, x, y, .02);
        contourPositions.setXYZ(i, x, y, .062);
        for (let j = 0; j <= SUPER_TUBE_SIDES; j++) {
          const angle = j / SUPER_TUBE_SIDES * TAU;
          const cosine = Math.cos(angle);
          const sine = Math.sin(angle);
          const radialX = nx * cosine;
          const radialY = ny * cosine;
          const vertex = i * tubeRing + j;
          tubePositions.setXYZ(vertex, x + radialX * .028, y + radialY * .028, z + sine * .028);
          tubeNormals.setXYZ(vertex, radialX, radialY, sine);
        }
      }
      ribbonPositions.needsUpdate = true;
      glowPositions.needsUpdate = true;
      tubePositions.needsUpdate = true;
      tubeNormals.needsUpdate = true;
      fillPositions.needsUpdate = true;
      contourPositions.needsUpdate = true;

      // Numeric curvature from the same 384-point contour that feeds the ribbon.
      const curvature = new Float64Array(samples);
      const step = TAU / samples;
      for (let i = 0; i < samples; i++) {
        const previous = ((i - 1 + samples) % samples) * 3;
        const current = i * 3;
        const next = ((i + 1) % samples) * 3;
        const dx = (center[next] - center[previous]) / (2 * step);
        const dy = (center[next + 1] - center[previous + 1]) / (2 * step);
        const ddx = (center[next] - 2 * center[current] + center[previous]) / (step * step);
        const ddy = (center[next + 1] - 2 * center[current + 1] + center[previous + 1]) / (step * step);
        const speed = Math.hypot(dx, dy);
        curvature[i] = Math.abs(dx * ddy - dy * ddx) / Math.max(1e-6, speed * speed * speed);
      }
      for (let pass = 0; pass < 2; pass++) {
        const previous = curvature.slice();
        for (let i = 0; i < samples; i++) {
          curvature[i] = (previous[(i - 1 + samples) % samples] + 2 * previous[i] + previous[(i + 1) % samples]) / 4;
        }
      }
      const curvatureContext = visual.curvatureCanvas.getContext('2d');
      if (curvatureContext) {
        const width = visual.curvatureCanvas.width;
        const height = visual.curvatureCanvas.height;
        curvatureContext.clearRect(0, 0, width, height);
        curvatureContext.fillStyle = '#05070a88';
        curvatureContext.fillRect(0, 0, width, height);
        curvatureContext.strokeStyle = '#77d9e822';
        curvatureContext.lineWidth = 1;
        for (let g = 1; g < 4; g++) {
          const y = height * g / 4;
          curvatureContext.beginPath();
          curvatureContext.moveTo(0, y);
          curvatureContext.lineTo(width, y);
          curvatureContext.stroke();
        }
        let peak = 1e-6;
        for (let i = 0; i < samples; i++) peak = Math.max(peak, curvature[i]);
        curvatureContext.beginPath();
        for (let i = 0; i <= samples; i += 2) {
          const sample = i % samples;
          const x = sample / samples * width;
          const y = height - 3 - (curvature[sample] / peak) * (height - 9);
          if (i === 0) curvatureContext.moveTo(x, y);
          else curvatureContext.lineTo(x, y);
        }
        curvatureContext.strokeStyle = '#77d9e8';
        curvatureContext.lineWidth = 1.4;
        curvatureContext.stroke();
        curvatureContext.fillStyle = '#eeeade99';
        curvatureContext.font = '9px "IBM Plex Mono", monospace';
        curvatureContext.fillText('κ(s) ATLAS / 0 → 2π', 5, 11);
      }

      const combPositions = visual.curvatureComb.geometry.getAttribute('position') as THREE.BufferAttribute;
      for (let i = 0; i < CURVATURE_COMB_SEGMENTS; i++) {
        const sample = Math.floor(i / CURVATURE_COMB_SEGMENTS * samples) % samples;
        const previous = ((sample - 1 + samples) % samples) * 3;
        const next = ((sample + 1) % samples) * 3;
        const dx = center[next] - center[previous];
        const dy = center[next + 1] - center[previous + 1];
        const length = Math.hypot(dx, dy);
        const nx = length > 1e-8 ? dy / length : 1;
        const ny = length > 1e-8 ? -dx / length : 0;
        const x = center[sample * 3];
        const y = center[sample * 3 + 1];
        const spike = .014 + .105 * clamp01(curvature[sample] / 3.2);
        combPositions.setXYZ(i * 2, x + nx * .014, y + ny * .014, .055);
        combPositions.setXYZ(i * 2 + 1, x + nx * (.014 + spike), y + ny * (.014 + spike), .055);
      }
      combPositions.needsUpdate = true;

      let perimeter = 0;
      for (let i = 0; i < samples; i++) {
        const current = i * 3;
        const next = ((i + 1) % samples) * 3;
        perimeter += Math.hypot(center[next] - center[current], center[next + 1] - center[current + 1]);
      }
      perimeter /= radius;
      const gammaA = gamma(1 + 1 / n);
      const gammaB = gamma(1 + 2 / n);
      setText(visual.invariantValues[0], (4 * gammaA * gammaA / gammaB).toFixed(4));
      setText(visual.invariantValues[1], perimeter.toFixed(4));
      setText(visual.invariantValues[2], (1 - 2 / n).toFixed(3));
      setText(visual.invariantValues[3], (2 / n).toFixed(3));

      visual.formAtlasRows.forEach((row, keyIndex) => {
        const proximity = Math.exp(-Math.pow((n - SUPER_NAMES[keyIndex][0]) / .5, 2));
        row.style.opacity = String(.38 + .35 * proximity);
        row.style.color = '#eeeadeaa';
        row.style.borderLeftColor = `${FORM_GHOST_COLORS[keyIndex]}55`;
        row.style.fontWeight = '400';
        row.style.background = '';
      });
      const nearestKey = nearestSuperKeyIndex(n);
      const activeRow = visual.formAtlasRows[nearestKey];
      activeRow.style.opacity = '1';
      activeRow.style.color = '#f2eee3';
      activeRow.style.borderLeftColor = FORM_GHOST_COLORS[nearestKey];
      activeRow.style.fontWeight = '600';
      activeRow.style.background = 'linear-gradient(90deg, #77d9e82e, transparent 82%)';
      visual.morphTicks.forEach((tick, keyIndex) => {
        const active = keyIndex === nearestKey;
        const color = FORM_GHOST_COLORS[keyIndex];
        tick.style.background = active ? color : `${color}66`;
        tick.style.height = active ? '13px' : '7px';
        tick.style.top = active ? '2px' : '5px';
        tick.style.boxShadow = active ? `0 0 8px ${color}` : 'none';
        const keyLabel = visual.morphTickLabels[keyIndex];
        keyLabel.style.color = active ? PAPER : `${color}aa`;
        keyLabel.style.fontWeight = active ? '600' : '400';
      });
      visual.superN = n;
    }

    visual.ribbon.material.opacity = .76 * alpha;
    visual.glow.material.opacity = .055 * alpha;
    visual.superTube.material.opacity = .82 * alpha;
    visual.fill.material.opacity = .024 * alpha;
    visual.contour.material.opacity = .38 * alpha;
    const echoDelays = [.12, .26];
    visual.contourEchoes.forEach((echo, index) => {
      const echoN = reduced ? n : this.sweepN(t - echoDelays[index], false);
      const history = reduced ? 0 : clamp01(Math.abs(n - echoN) / 1.4);
      echo.material.opacity = alpha * .28 * history;
      echo.visible = !reduced && echo.material.opacity > .002;
      if (!echo.visible || visual.contourEchoN[index] === echoN) return;
      visual.contourEchoN[index] = echoN;
      const positions = echo.geometry.getAttribute('position') as THREE.BufferAttribute;
      const exponent = 2 / echoN;
      for (let i = 0; i <= 160; i++) {
        const angle = i / 160 * TAU;
        const c = Math.cos(angle);
        const s = Math.sin(angle);
        positions.setXYZ(i,
          radius * Math.sign(c) * Math.pow(Math.abs(c), exponent),
          radius * Math.sign(s) * Math.pow(Math.abs(s), exponent),
          .06 - index * .007,
        );
      }
      positions.needsUpdate = true;
    });
    visual.combEcho.visible = true;
    visual.combEcho.material.opacity = alpha * (reduced ? .06 : .12 + .14 * morphActivity);
    visual.superGroup.visible = true;
    visual.dots.forEach((dot, i) => {
      dot.position.set(i === 0 ? radius : i === 2 ? -radius : 0, i === 1 ? radius : i === 3 ? -radius : 0, .07);
    });

    visual.morphGhosts.forEach((ghost, ghostIndex) => {
      const ghostN = reduced ? n : this.sweepN(t - MORPH_GHOST_DELAYS[ghostIndex], false);
      const historyDelta = reduced ? 0 : clamp01(Math.abs(n - ghostN) / 2);
      const opacity = alpha * .24 * Math.pow(historyDelta, .65) * (1 - ghostIndex * .08) * morphActivity;
      ghost.material.opacity = opacity;
      ghost.visible = !reduced && opacity > .001;
      if (!ghost.visible || visual.morphGhostN[ghostIndex] === ghostN) return;
      visual.morphGhostN[ghostIndex] = ghostN;
      const positions = ghost.geometry.getAttribute('position') as THREE.BufferAttribute;
      const ghostExponent = 2 / ghostN;
      for (let i = 0; i <= 160; i++) {
        const theta = i / 160 * TAU;
        const c = Math.cos(theta);
        const s = Math.sin(theta);
        positions.setXYZ(i,
          radius * Math.sign(c) * Math.pow(Math.abs(c), ghostExponent),
          radius * Math.sign(s) * Math.pow(Math.abs(s), ghostExponent),
          0,
        );
      }
      positions.needsUpdate = true;
    });

    visual.formGhosts.forEach((ghost, ghostIndex) => {
      const proximity = Math.exp(-Math.pow((n - SUPER_NAMES[ghostIndex][0]) / .42, 2));
      const opacity = alpha * (.13 + .38 * proximity + .05 * proximity * morphActivity);
      ghost.material.opacity = opacity;
      ghost.visible = opacity > .002;
    });
    visual.formAtlas.style.opacity = String(alpha * .94);
    visual.invariantPanel.style.opacity = String(alpha * .96);
    visual.morphRail.style.opacity = String(alpha * .94);
    visual.curvatureComb.visible = true;
    visual.curvatureComb.material.opacity = alpha * (reduced ? .2 : .34);

    const superStart = this.timing(48).start;
    const phase = reduced ? .55 : ((t - superStart) * .36 % TAU + TAU) % TAU;
    const historySpan = reduced ? 0 : .22;
    const tracerPositions = visual.tracer.geometry.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i <= 28; i++) {
      const trail = 1 - i / 28;
      const theta = phase - trail * .62;
      const trailN = reduced ? n : this.sweepN(t - trail * historySpan, false);
      const c = Math.cos(theta);
      const s = Math.sin(theta);
      tracerPositions.setXYZ(i,
        radius * Math.sign(c) * Math.pow(Math.abs(c), 2 / trailN),
        radius * Math.sign(s) * Math.pow(Math.abs(s), 2 / trailN),
        .09,
      );
    }
    tracerPositions.needsUpdate = true;
    const headC = Math.cos(phase);
    const headS = Math.sin(phase);
    visual.tracerHead.position.set(
      radius * Math.sign(headC) * Math.pow(Math.abs(headC), 2 / n),
      radius * Math.sign(headS) * Math.pow(Math.abs(headS), 2 / n),
      .1,
    );
    visual.tracerHead.scale.setScalar(reduced ? 1 : 1 + .08 * Math.sin(phase * 2));
    visual.tracer.material.opacity = (reduced ? .62 : .88) * alpha;
    visual.tracerHead.material.opacity = .95 * alpha;

    const sparkPositions = visual.sparks.geometry.getAttribute('position') as THREE.BufferAttribute;
    const sparkExponent = 2 / n;
    const sparkTime = reduced ? 0 : t;
    for (let i = 0; i < SPARK_COUNT; i++) {
      const seedPhase = visual.sparkSeeds[i * 3];
      const seedSpeed = visual.sparkSeeds[i * 3 + 1];
      const seedRadius = visual.sparkSeeds[i * 3 + 2];
      const theta = seedPhase * TAU + sparkTime * (.18 + seedSpeed * .46);
      const c = Math.cos(theta);
      const s = Math.sin(theta);
      const sparkRadius = radius * (1 + (seedRadius - .5) * .055);
      sparkPositions.setXYZ(i,
        sparkRadius * Math.sign(c) * Math.pow(Math.abs(c), sparkExponent),
        sparkRadius * Math.sign(s) * Math.pow(Math.abs(s), sparkExponent),
        .074 + seedRadius * .018,
      );
    }
    sparkPositions.needsUpdate = true;
    visual.sparks.material.opacity = alpha * (reduced ? .5 : .72);
    visual.sparks.visible = true;
  }

  private updateBeatStrip(
    angleA: number,
    angleB: number,
    scaleB: number,
    breath: number,
    probeX: number,
    probeY: number,
    probeBeat: number,
    reduced: boolean,
  ): void {
    const visual = this.trance;
    const stripPositions = visual.beatStrip.geometry.getAttribute('position') as THREE.BufferAttribute;
    const fillPositions = visual.beatFill.geometry.getAttribute('position') as THREE.BufferAttribute;
    const cosA = Math.cos(angleA);
    const sinA = Math.sin(angleA);
    const cosB = Math.cos(angleB);
    const sinB = Math.sin(angleB);
    const gradientX = 38 * cosA - 40 * scaleB * cosB;
    const gradientY = 38 * sinA - 40 * scaleB * sinB;
    const gradientLength = Math.max(1e-4, Math.hypot(gradientX, gradientY));
    const unitX = gradientX / gradientLength;
    const unitY = gradientY / gradientLength;
    for (let i = 0; i <= BEAT_STRIP_SAMPLES; i++) {
      const sample = i / BEAT_STRIP_SAMPLES;
      const s = lerp(-BEAT_STRIP_SPAN, BEAT_STRIP_SPAN, sample);
      const px = probeX + s * unitX;
      const py = probeY + s * unitY;
      const phaseA = 38 * (px * cosA + py * sinA) + breath;
      const phaseB = 40 * scaleB * (px * cosB + py * sinB) - breath * .72;
      const beat = .5 + .5 * Math.cos(phaseA - phaseB);
      const y = (beat - .5) * .18;
      stripPositions.setXYZ(i, lerp(-BEAT_STRIP_HALF_WIDTH, BEAT_STRIP_HALF_WIDTH, sample), y, 0);
      fillPositions.setXYZ(i * 2, lerp(-BEAT_STRIP_HALF_WIDTH, BEAT_STRIP_HALF_WIDTH, sample), 0, 0);
      fillPositions.setXYZ(i * 2 + 1, lerp(-BEAT_STRIP_HALF_WIDTH, BEAT_STRIP_HALF_WIDTH, sample), y, 0);
    }
    stripPositions.needsUpdate = true;
    fillPositions.needsUpdate = true;
    visual.beatStrip.material.opacity = reduced ? .38 : .68;
    visual.beatFill.material.opacity = reduced ? .025 : .05;
    visual.beatCursor.position.x = 0;
    visual.beatCursorDot.position.set(0, (probeBeat - .5) * .18, .006);
    visual.beatCursorDot.scale.setScalar(reduced ? 1 : 1 + .18 * probeBeat);
    visual.beatCursor.material.opacity = reduced ? .18 : .3;
    visual.beatCursorDot.material.opacity = reduced ? .55 : .85;
    visual.beatLabel.style.opacity = reduced ? '.45' : '.68';
  }

  private updateTrance(t: number): void {
    const tranceCue = this.timing(47);
    const superCue = this.timing(48);
    const local = t - tranceCue.start;
    const reduced = this.ctx.reducedMotion;
    const drive = reduced ? 0 : local;
    const angleA = .28 + drive * .34;
    const angleB = -.42 - drive * .27;
    const scaleB = reduced ? 1 : 1 + .035 * Math.sin(local * .8);
    const superAlpha = reduced ? Number(t >= superCue.start) : smooth((t - superCue.start) / .35);
    const n = this.sweepN(t, reduced);
    const nVelocity = clamp01(this.sweepNVelocity(t) * .625);
    const formPulse = reduced ? 0 : Math.sqrt(nVelocity);
    const uniforms = this.trance.grating.material.uniforms;
    const shapeReveal = smooth(superAlpha);
    this.trance.grating.scale.setScalar(reduced ? 1 : 1 + .035 * (1 - shapeReveal));
    this.trance.grating.rotation.z = reduced ? 0 : -.045 * (1 - shapeReveal);
    uniforms.uTime.value = reduced ? 0 : local;
    uniforms.uBreath.value = reduced ? 0 : Math.sin(local * .82) * .42 + Math.sin(local * .31) * .16;
    const probeX = reduced ? .46 : .56 * Math.sin(local * .37);
    const probeY = reduced ? .18 : .3 * Math.cos(local * .29);
    const phaseA = 38 * (probeX * Math.cos(angleA) + probeY * Math.sin(angleA)) + uniforms.uBreath.value;
    const phaseB = 40 * scaleB * (probeX * Math.cos(angleB) + probeY * Math.sin(angleB)) - uniforms.uBreath.value * .72;
    const beatPhase = phaseA - phaseB;
    const beat = .5 + .5 * Math.cos(beatPhase);
    const beatEnvelope = beat * beat * (1 - .45 * superAlpha);
    const beatGradientX = 38 * Math.cos(angleA) - 40 * scaleB * Math.cos(angleB);
    const beatGradientY = 38 * Math.sin(angleA) - 40 * scaleB * Math.sin(angleB);
    const beatFrequency = Math.hypot(beatGradientX, beatGradientY);
    uniforms.uBeatEnvelope.value = beatEnvelope;
    uniforms.uAngleA.value = angleA;
    uniforms.uAngleB.value = angleB;
    uniforms.uScaleB.value = scaleB;
    uniforms.uOpacity.value = .92 - .48 * superAlpha;
    uniforms.uSuperMix.value = superAlpha;
    uniforms.uStatePulse.value = formPulse;
    this.trance.moireLayers.forEach(layer => {
      const layerUniforms = layer.material.uniforms;
      layerUniforms.uTime.value = reduced ? 0 : local;
      layerUniforms.uBreath.value = uniforms.uBreath.value;
      layerUniforms.uAngleA.value = angleA;
      layerUniforms.uAngleB.value = angleB;
      layerUniforms.uScaleB.value = scaleB;
      layerUniforms.uOpacity.value = .105 * (1 - .6 * superAlpha);
    });
    this.trance.moireEchoes.forEach((layer, index) => {
      const layerUniforms = layer.material.uniforms;
      layerUniforms.uTime.value = reduced ? 0 : local;
      layerUniforms.uBreath.value = uniforms.uBreath.value + (index === 0 ? .18 : -.18);
      layerUniforms.uAngleA.value = angleA + (index === 0 ? .004 : -.004);
      layerUniforms.uAngleB.value = angleB + (index === 0 ? -.003 : .003);
      layerUniforms.uScaleB.value = scaleB * (index === 0 ? 1.012 : .989);
      layerUniforms.uOpacity.value = (.15 + .02 * index) * (1 - .48 * superAlpha);
      layer.rotation.z = (index === 0 ? 1 : -1) * (.004 + Math.sin(local * .09 + index) * .0015);
    });
    const radialUniforms = this.trance.moireRadial.material.uniforms;
    radialUniforms.uTime.value = reduced ? 0 : local;
    radialUniforms.uAngleA.value = angleA;
    radialUniforms.uAngleB.value = angleB;
    radialUniforms.uBreath.value = uniforms.uBreath.value;
    radialUniforms.uOpacity.value = .5 * (1 - .55 * superAlpha);
    this.trance.moireRing.material.opacity = .10 + .14 * beatEnvelope;
    this.trance.moireTicks.material.opacity = .07 + .07 * beatEnvelope;
    const probeAngle = Math.atan2(beatGradientY, beatGradientX) + (reduced ? 0 : Math.sin(local * .23) * .12);
    const probePositions = this.trance.moireProbe.geometry.getAttribute('position') as THREE.BufferAttribute;
    probePositions.setXYZ(0, 0, -.025, .04);
    probePositions.setXYZ(1, Math.cos(probeAngle) * 1.12, -.025 + Math.sin(probeAngle) * 1.12, .04);
    probePositions.needsUpdate = true;
    this.trance.moireProbe.material.opacity = .32 + .4 * beatEnvelope;
    this.trance.moireTicks.rotation.z = reduced ? 0 : Math.sin(local * .07) * .025;
    this.trance.beatProbe.position.set(probeX, probeY, .012);
    this.trance.beatProbeDot.position.set(probeX, probeY, .014);
    this.trance.beatProbe.scale.setScalar(1 + .18 * beatEnvelope);
    this.trance.beatProbe.material.opacity = uniforms.uOpacity.value * (.72 + .28 * beat);
    this.trance.beatProbeDot.material.opacity = uniforms.uOpacity.value * .95;
    this.updateBeatStrip(angleA, angleB, scaleB, uniforms.uBreath.value, probeX, probeY, beat, reduced);
    this.updateSuperellipse(n, superAlpha, t, reduced ? 0 : nVelocity);
    this.updateFormOrbits(t, reduced ? superAlpha : .35 + .65 * superAlpha);
    const markerU = superKeyRailU(n);
    if (this.trance.morphMarkerU !== markerU) {
      this.trance.morphMarker.style.left = `${(markerU * 100).toFixed(3)}%`;
      this.trance.morphMarkerU = markerU;
    }
    const ghostN = reduced ? n : this.sweepN(t - .28, false);
    const ghostU = superKeyRailU(ghostN);
    if (this.trance.morphGhostU !== ghostU) {
      this.trance.morphGhostMarker.style.left = `${(ghostU * 100).toFixed(3)}%`;
      this.trance.morphGhostU = ghostU;
    }
    this.trance.morphGhostMarker.style.opacity = reduced
      ? '0'
      : String(.34 * clamp01(Math.abs(ghostU - markerU) * 7));
    this.trance.superGroup.scale.setScalar(SUPER_BASE_SCALE
      * (reduced ? 1 : lerp(.88, 1, shapeReveal) + .065 * formPulse));
    this.trance.superGroup.rotation.x = reduced ? 0 : .1 * (1 - shapeReveal) + Math.sin(local * .29) * .055;
    this.trance.superGroup.rotation.y = reduced ? 0 : Math.cos(local * .23) * .07;
    this.trance.superGroup.rotation.z = reduced ? 0 : .08 * (1 - shapeReveal);
    const readoutPulse = reduced ? superAlpha : clamp01(superAlpha * (.88 + .12 * Math.sin((t - superCue.start) * 4.4) + .22 * nVelocity));
    setText(this.trance.liveN, `n = ${n.toFixed(3)}\nr = 1 (normalized)`);
    setText(this.trance.liveName, superellipseName(n));
    this.trance.liveN.style.opacity = String(readoutPulse);
    this.trance.liveN.style.transform = reduced ? 'scale(1)' : `scale(${1 + .018 * nVelocity})`;
    this.trance.liveN.style.textShadow = `0 0 ${10 + (reduced ? 8 : 16) * nVelocity}px #77d9e8aa`;
    this.trance.liveName.style.opacity = String(superAlpha);
    this.trance.liveName.style.textShadow = `0 0 ${10 + 20 * formPulse}px ${CYAN}aa`;
    setText(this.trance.angleA, `G_A ${positiveDegrees(angleA).toFixed(1)}° · p(${probeX.toFixed(2)}, ${probeY.toFixed(2)})`);
    setText(this.trance.angleB, `G_B ${positiveDegrees(angleB).toFixed(1)}° ×${scaleB.toFixed(3)}`);
    setText(this.trance.liveBeat, `BEAT Δφ ${beatPhase.toFixed(3)} rad\nENV ${beatEnvelope.toFixed(3)} · |Δk| ${beatFrequency.toFixed(2)}\nλ ${(TAU / Math.max(.001, beatFrequency)).toFixed(2)} u`);
    this.trance.liveBeat.style.opacity = String(1 - .45 * superAlpha);
    const memory = MORPH_GHOST_DELAYS.map(delay =>
      `t−${delay.toFixed(2)}:${this.sweepN(t - delay, false).toFixed(2)}`);
    setText(this.trance.liveMemory, reduced
      ? 'MORPH MEMORY\nSTATIC KEYS / NO TRAILS'
      : `MORPH MEMORY\n${memory.slice(0, 2).join(' / ')}\n${memory.slice(2).join(' / ')}`);
    this.trance.liveMemory.style.opacity = String(superAlpha);
  }
}

export const s07: SceneModule = {
  id: 'S07',
  title: 'SWAP',
  create: () => new SwapScene(),
};

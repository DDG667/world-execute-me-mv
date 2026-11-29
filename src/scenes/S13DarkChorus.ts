import * as THREE from 'three';
import { BaseScene, circlePoints, line } from './BaseScene';
import type { SceneContext, SceneModule } from '../core/types';
import type { Cues, LyricCue, SectionCue } from '../timeline/types';
import { clamp, lerp, mulberry32, smooth, TAU } from '../core/math';
import gpt2Data from '../data/gpt2-attention.json';
import { ParticleField } from './MotionKit';
import { DepthGrid } from './DepthKit';

const GPT2 = gpt2Data as {
  tokens: Array<{ index: number; id: number; string: string; decoded: string }>;
  attention: Record<string, number[][]>;
};

const COLD = {
  background: '#02060b',
  fog: '#030912',
  ice: '#b9edf2',
  cyan: '#69c6d8',
  blue: '#2b6685',
  dim: '#132837',
  dead: '#071019',
};

const LAYER_COUNTS = [6, 10, 14, 18, 14, 10, 6] as const;
const INPUTS = [1.15, -0.42, 0.78, -1.08, 1.46, -0.66] as const;
const LAYER_DEPTH = 0.34;
const GRAVITY = 9.81;
const FLOOR_Y = -4.25;
const TRAIL_TRACKS = 4;
const TRAIL_SEGMENTS = 4;
const DUST_PER_RELIC = 10;
const REWARD_TRACER_POINTS = 24;
const REWARD_SURFACE_COLUMNS = 48;
const REWARD_SURFACE_ROWS = 5;
const BOOT_PACKETS = 28;
const ATTENTION_CELL = 0.079;
const ASH_PER_NEURON = 4;
const ASH_GRAVITY = 2.35;

const smoother = (x: number): number => {
  const value = clamp(x);
  return value * value * value * (value * (value * 6 - 15) + 10);
};

interface Timeline {
  section: SectionCue;
  start: number;
  end: number;
  l70: number;
  l71: number;
  exec71: number;
  l72: number;
  exec73: number;
  l74: number;
  exec75: number;
  trap76: number;
  trap77: number;
  beat: number;
  waves: number[];
  bootScan: number;
  bootRoute: number;
  bootCollapse: number;
  bootReady: number;
}

interface Neuron {
  position: THREE.Vector3;
  bias: number;
  weights: number[];
  baseZ: number;
  death: number;
  biasLoss: number;
}

interface NetworkLayer {
  neurons: Neuron[];
  raw: Float32Array;
  z: Float32Array;
  a: Float32Array;
}

interface NetworkEdge {
  layer: number;
  from: number;
  to: number;
  weight: number;
}

interface FallingRelic {
  name: string;
  group: THREE.Group;
  release: number;
  impact: number;
  hc: number;
  spin: THREE.Vector3;
  baseRotation: THREE.Euler;
  ring: THREE.Line;
  ringMaterial: THREE.LineBasicMaterial;
  echoRing: THREE.Line;
  echoRingMaterial: THREE.LineBasicMaterial;
  scar: THREE.Line;
  scarMaterial: THREE.LineBasicMaterial;
  flash: THREE.Sprite;
  flashMaterial: THREE.SpriteMaterial;
  shock: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
  shockMaterial: THREE.MeshBasicMaterial;
}

interface LayerRow {
  root: HTMLDivElement;
  bar: HTMLSpanElement;
  value: HTMLSpanElement;
  threshold: HTMLSpanElement;
}

interface LayerFrame {
  line: THREE.Line;
  material: THREE.LineBasicMaterial;
  label: THREE.Sprite;
  labelMaterial: THREE.SpriteMaterial;
  width: number;
  height: number;
  depth: number;
}

class DarkChorusScene extends BaseScene {
  id = 'S13';
  title = 'DARK CHORUS';

  private cues!: Cues;
  private timeline!: Timeline;
  private networkRoot = new THREE.Group();
  private bootRoot = new THREE.Group();
  private attentionRoot = new THREE.Group();
  private rewardRoot = new THREE.Group();
  private relicRoot = new THREE.Group();
  private layers: NetworkLayer[] = [];
  private edges: NetworkEdge[] = [];
  private relics: FallingRelic[] = [];
  private layerRows: LayerRow[] = [];
  private layerFrames: LayerFrame[] = [];
  private layerCenters: THREE.Vector3[] = [];
  private networkCenter = new THREE.Vector3();
  private networkSize = new THREE.Vector3();
  private attentionAnchor = new THREE.Vector3(0, 0.7, -7.15);
  private rewardAnchor = new THREE.Vector3(5.15, 1.45, -2.6);

  private bootCage?: THREE.LineSegments;
  private bootCageMaterial?: THREE.LineBasicMaterial;
  private bootSlices?: THREE.LineSegments;
  private bootSlicesMaterial?: THREE.LineBasicMaterial;
  private bootScan?: THREE.LineSegments;
  private bootScanMaterial?: THREE.LineBasicMaterial;
  private bootScanPlane?: THREE.Mesh;
  private bootScanPlaneMaterial?: THREE.MeshBasicMaterial;
  private bootPackets?: THREE.InstancedMesh;
  private bootPacketMaterial?: THREE.MeshBasicMaterial;
  private bootPacketLanes?: Float32Array;
  private bootTrails?: THREE.LineSegments;
  private bootTrailPositions?: Float32Array;
  private bootTrailMaterial?: THREE.LineBasicMaterial;
  private bootSlab?: THREE.Mesh;
  private bootSlabMaterial?: THREE.MeshBasicMaterial;
  private bootCore?: THREE.Mesh;
  private bootCoreMaterial?: THREE.MeshBasicMaterial;
  private bootCoreSprite?: THREE.Sprite;
  private bootCoreSpriteMaterial?: THREE.SpriteMaterial;
  private coreMesh?: THREE.InstancedMesh;
  private coreMaterial?: THREE.MeshBasicMaterial;
  private edgeLines?: THREE.LineSegments;
  private edgeMaterial?: THREE.LineBasicMaterial;
  private edgeColors?: Float32Array;
  private layerEdgeLines?: THREE.LineSegments;
  private layerEdgeMaterial?: THREE.LineBasicMaterial;
  private edgeLayerRanges: Array<{ start: number; count: number }> = [];
  private axonMesh?: THREE.InstancedMesh;
  private axonMaterial?: THREE.MeshBasicMaterial;
  private axonPulseMesh?: THREE.InstancedMesh;
  private axonPulseMaterial?: THREE.MeshBasicMaterial;
  private pulseDirection = new THREE.Vector3();
  private pulseUp = new THREE.Vector3(0, 1, 0);
  private halo?: THREE.Points;
  private haloMaterial?: THREE.PointsMaterial;
  private haloColors?: Float32Array;
  private deathRings?: THREE.InstancedMesh;
  private deathRingMaterial?: THREE.MeshBasicMaterial;
  private attentionMesh?: THREE.InstancedMesh;
  private attentionMaterial?: THREE.MeshBasicMaterial;
  private attentionTop?: THREE.InstancedMesh;
  private attentionTopMaterial?: THREE.MeshBasicMaterial;
  private attentionTopCells: Array<{ row: number; col: number; weight: number }> = [];
  private attentionDiagonal?: THREE.Line;
  private attentionDiagonalMaterial?: THREE.LineBasicMaterial;
  private attentionMatrix: number[][] = [];
  private attentionScan?: THREE.LineSegments;
  private attentionScanMaterial?: THREE.LineBasicMaterial;
  private attentionScanPositions?: Float32Array;
  private rewardLine?: THREE.Line;
  private rewardMaterial?: THREE.LineBasicMaterial;
  private rewardPositions?: Float32Array;
  private rewardBaseLine?: THREE.Line;
  private rewardBaseMaterial?: THREE.LineBasicMaterial;
  private rewardBasePositions?: Float32Array;
  private rewardPenaltyLine?: THREE.Line;
  private rewardPenaltyMaterial?: THREE.LineBasicMaterial;
  private rewardPenaltyPositions?: Float32Array;
  private rewardSurface?: THREE.Mesh;
  private rewardSurfaceMaterial?: THREE.MeshBasicMaterial;
  private rewardArea?: THREE.Mesh;
  private rewardAreaMaterial?: THREE.MeshBasicMaterial;
  private rewardAreaPositions?: Float32Array;
  private rewardGuide?: THREE.Line;
  private rewardGuideMaterial?: THREE.LineBasicMaterial;
  private rewardGuidePositions?: Float32Array;
  private rewardMarker?: THREE.Mesh;
  private rewardTracer?: THREE.Line;
  private rewardTracerMaterial?: THREE.LineBasicMaterial;
  private rewardTracerPositions?: Float32Array;
  private cityMesh?: THREE.InstancedMesh;
  private cityMaterial?: THREE.MeshStandardMaterial;
  private depthGrid?: DepthGrid;
  private particleField?: ParticleField;
  private fallTrails?: THREE.LineSegments;
  private fallTrailColors?: Float32Array;
  private fallBeams?: THREE.LineSegments;
  private fallBeamPositions?: Float32Array;
  private fallBeamColors?: Float32Array;
  private floorRingRoot?: THREE.Group;
  private ash?: THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial>;
  private ashPositions?: Float32Array;
  private ashColors?: Float32Array;
  private ashSources?: Float32Array;
  private ashSeeds?: Float32Array;
  private ashDeaths?: Float32Array;
  private impactDust?: THREE.Points;
  private impactDustPositions?: Float32Array;
  private impactDustColors?: Float32Array;
  private impactDustSeeds?: Float32Array;
  private impactSparks?: THREE.LineSegments;
  private impactSparkPositions?: Float32Array;
  private impactSparkColors?: Float32Array;
  private impactSparkSeeds?: Float32Array;
  private fallShots: number[] = [];
  private fallCity?: FallingRelic;
  private fallToken?: FallingRelic;
  private fallRoll = 0;
  private fallKick = 0;
  private layerFlatlines?: THREE.LineSegments;
  private layerFlatlineMaterial?: THREE.LineBasicMaterial;
  private layerFlatlinePositions?: Float32Array;
  private layerDeathTimes: number[] = [];
  private bootRing?: THREE.InstancedMesh;
  private bootRingMaterial?: THREE.MeshBasicMaterial;
  private impactLight?: THREE.PointLight;
  private impactTimes: number[] = [];
  private flashTexture?: THREE.Texture;
  private fallOrder: FallingRelic[] = [];
  private glow?: THREE.Sprite;

  private stageEl?: HTMLDivElement;
  private cueEl?: HTMLDivElement;
  private countsEl?: HTMLDivElement;
  private monitorEl?: HTMLDivElement;
  private gravityEl?: HTMLDivElement;
  private gravityValues?: HTMLDivElement;
  private attentionNote?: HTMLDivElement;
  private attentionScanLabel = '';
  private rewardNote?: HTMLDivElement;
  private rewardReadoutKey = '';
  private impactEl?: HTMLDivElement;
  private gravityFormula?: HTMLElement;
  private fallRailEl?: HTMLDivElement;
  private fallRailValue?: HTMLDivElement;
  private fallRailFill?: HTMLDivElement;
  private fallRailNow?: HTMLSpanElement;
  private fallRailFoot?: HTMLDivElement;
  private fallRailMarkers: HTMLSpanElement[] = [];
  private fallRailGroupTimes: number[] = [];
  private deathEl?: HTMLDivElement;
  private deathPct?: HTMLSpanElement;
  private deathStats?: HTMLDivElement;
  private deathStatValues: HTMLSpanElement[] = [];
  private deathLog?: HTMLDivElement;
  private deathTicks: Array<{ element: HTMLSpanElement; layer: number; index: number }> = [];
  private deathTickKey = '';
  private fallRailKey = '';
  private scratch = new THREE.Object3D();
  private scratchColor = new THREE.Color();
  private deadColor = new THREE.Color(COLD.dead);
  private cyanColor = new THREE.Color(COLD.cyan);
  private cameraTarget = new THREE.Vector3();
  private cameraPosition = new THREE.Vector3();
  private posePosition = new THREE.Vector3();
  private shotPosition = new THREE.Vector3();
  private shotTarget = new THREE.Vector3();

  constructor() {
    super(true, 40);
    this.scene.background = new THREE.Color(COLD.background);
    this.scene.fog = new THREE.FogExp2(COLD.fog, 0.027);
    this.networkRoot.name = 'dying ReLU network';
    this.bootRoot.name = 'ReLU network boot assembly';
    this.attentionRoot.name = 'real GPT-2 causal attention callback';
    this.rewardRoot.name = 'collapsed RLHF objective callback';
    this.relicRoot.name = 'earlier structures in free fall';
    this.root.add(this.networkRoot, this.bootRoot, this.attentionRoot, this.rewardRoot, this.relicRoot);
  }

  init(ctx: SceneContext): void {
    super.init(ctx);
    this.cues = ctx.cues;
    this.timeline = this.makeTimeline();
    this.createStyle();
    this.createLights();
    this.createAtmosphere();
    this.createNetwork();
    this.createForwardPulses();
    this.createNetworkBoot();
    this.configureDeaths();
    this.createLayerFlatlines();
    this.createNeuronAsh();
    this.createDeathPulses();
    this.createAttention();
    this.createReward();
    this.createRelics();
    this.createFloorDetail();
    this.createFallMotion();
    this.createOverlay();
    this.addDisposer(() => {
      this.coreMesh?.dispose();
      this.bootPackets?.dispose();
      this.bootRing?.dispose();
      this.deathRings?.dispose();
      this.attentionMesh?.dispose();
      this.attentionTop?.dispose();
      this.cityMesh?.dispose();
      this.axonMesh?.dispose();
      this.axonPulseMesh?.dispose();
    });
    this.addDisposer(() => this.particleField?.dispose());
    this.addDisposer(() => this.depthGrid?.dispose());
  }

  enter(t: number): void {
    this.update(t, this.ctx);
  }

  private lyric(lineNumber: number): LyricCue | undefined {
    return this.cues.lyrics.find(cue => cue.line === lineNumber);
  }

  private keyword(lineNumber: number, text: string) {
    const cue = this.lyric(lineNumber);
    return cue?.keywords.find(hit => hit.text.toLowerCase() === text.toLowerCase());
  }

  private attentionTokenLabel(index: number): string {
    const token = GPT2.tokens[index];
    const visible = token.string
      .replaceAll('Ġ', '▯')
      .replaceAll('Ċ', '↵')
      .replace(/[\r\n\t]/g, ' ')
      .slice(0, 12);
    return `#${token.id} "${visible}"`;
  }

  private makeTimeline(): Timeline {
    const section = this.cues.sections.find(cue => cue.id === 'S13') ?? {
      id: 'S13', title: 'DARK CHORUS', start: 0, end: this.cues.duration, lineStart: 70, lineEnd: 77,
    };
    const span = Math.max(0.001, section.end - section.start);
    const lineTime = (n: number, edge: 'start' | 'end' = 'start') => {
      const cue = this.lyric(n);
      if (cue) return cue[edge];
      const offset = edge === 'start' ? n - 70 : n - 69;
      return section.start + clamp(offset / 8) * span;
    };
    const hitTime = (n: number, text: string) => this.keyword(n, text)?.start ?? lineTime(n);
    const rawWaves = [
      hitTime(71, 'EXECUTION'), lineTime(72), hitTime(73, 'EXECUTION'), lineTime(74),
      hitTime(75, 'EXECUTION'), hitTime(76, 'trapped'), hitTime(77, 'trapped'), section.end,
    ];
    const waves: number[] = [];
    rawWaves.forEach((time, i) => {
      const bounded = clamp(time, section.start + 0.001, section.end - 0.001);
      waves.push(i ? Math.max(bounded, waves[i - 1]) : bounded);
    });
    const bootReady = Math.max(section.start + 0.001, waves[0] - 0.04);
    const bootSpan = Math.max(0.001, bootReady - section.start);
    return {
      section,
      start: section.start,
      end: section.end,
      l70: lineTime(70),
      l71: lineTime(71),
      exec71: hitTime(71, 'EXECUTION'),
      l72: lineTime(72),
      exec73: hitTime(73, 'EXECUTION'),
      l74: lineTime(74),
      exec75: hitTime(75, 'EXECUTION'),
      trap76: hitTime(76, 'trapped'),
      trap77: hitTime(77, 'trapped'),
      beat: 60 / Math.max(1, this.cues.bpm),
      waves,
      bootScan: section.start + bootSpan * 0.26,
      bootRoute: section.start + bootSpan * 0.58,
      bootCollapse: section.start + bootSpan * 0.76,
      bootReady,
    };
  }

  private createStyle(): void {
    const style = document.createElement('style');
    style.textContent = `
      .scene-S13 .equation{position:absolute}
      .scene-S13 .s13-stage{position:absolute;left:50%;top:10.5%;transform:translateX(-50%);color:#9fc7d2;font:500 clamp(10px,.82vw,15px)/1.4 'IBM Plex Mono',monospace;letter-spacing:.22em;text-transform:uppercase;text-shadow:0 0 18px #69c6d844;white-space:nowrap}
      .scene-S13 .s13-equation{color:#c8edf1;font-size:clamp(17px,1.55vw,29px);opacity:.9}
      .scene-S13 .s13-gravity{color:#bfe9ee;font-size:clamp(17px,1.45vw,27px);transition:opacity .2s}
      .scene-S13 .s13-panel{position:absolute;color:#9db9c4;font:400 clamp(9px,.72vw,13px)/1.65 'IBM Plex Mono',monospace;letter-spacing:.08em;text-transform:uppercase;text-shadow:0 1px 12px #000;white-space:pre-wrap}
      .scene-S13 .s13-cue{left:3%;top:23%;max-width:31%;color:#7393a1;padding:7px 12px 7px 0;background:linear-gradient(90deg,#02060bd9,#02060b99 72%,transparent)}
      .scene-S13 .s13-counts{left:3%;bottom:18%;padding-left:12px;border-left:1px solid #69c6d866;color:#c5e7eb}
      .scene-S13 .s13-monitor{right:3%;top:24%;width:250px;max-width:24vw;padding:10px 12px;background:linear-gradient(90deg,#02060bcc,#02060be6);border-left:1px solid #69c6d833}
      .scene-S13 .s13-monitor-sub{color:#547585;font-size:.86em;letter-spacing:.03em;margin:-4px 0 9px}
      .scene-S13 .s13-layer-row{display:grid;grid-template-columns:24px 48px 1fr 40px;gap:6px;align-items:center;margin:5px 0;color:#6f909e}
      .scene-S13 .s13-layer-row.is-dead{color:#314651}
      .scene-S13 .s13-bar{height:2px;background:#102431;overflow:hidden}
      .scene-S13 .s13-bar-fill{display:block;height:100%;background:linear-gradient(90deg,#2b6685,#b9edf2);box-shadow:0 0 8px #69c6d888;transform-origin:left}
      .scene-S13 .s13-layer-value{text-align:right;font-size:.8em;letter-spacing:0;white-space:nowrap}
      .scene-S13 .s13-threshold{text-align:right;font-size:.72em;color:#86a9b6;letter-spacing:0}
      .scene-S13 .s13-layer-row.is-dead .s13-threshold{color:#48616d}
      .scene-S13 .s13-gravity-panel{left:3%;bottom:27%;padding:10px 12px;background:linear-gradient(90deg,#02060bcc,#02060b00);border-left:1px solid #69c6d855;transition:opacity .2s}
      .scene-S13 .s13-attention{left:3%;top:43%;max-width:30%;color:#86a9b6;transition:opacity .2s;padding:8px 12px 8px 0;background:linear-gradient(90deg,#02060bd9,#02060b99 72%,transparent)}
      .scene-S13 .s13-reward{right:3%;bottom:19%;width:240px;max-width:24vw;color:#8eafb9;transition:opacity .2s;padding:9px 11px;background:linear-gradient(90deg,#02060bcc,#02060be6);border-left:1px solid #69c6d833}
      .scene-S13 .s13-impact{left:50%;top:45%;transform:translate(-50%,-50%);color:#d8f7f8;font:500 clamp(12px,1.15vw,21px)/1.4 'IBM Plex Mono',monospace;letter-spacing:.24em;text-transform:uppercase;text-shadow:0 0 24px #69c6d8aa;opacity:0}
      .scene-S13 .s13-caption{position:absolute;color:#587785;font:400 clamp(8px,.62vw,11px)/1.5 'IBM Plex Mono',monospace;letter-spacing:.13em;text-transform:uppercase}
      .scene-S13 .s13-caption-a{left:3%;top:31%}
      .scene-S13 .s13-caption-b{right:3%;bottom:12%}
      .scene-S13 .s13-fall-rail{left:3%;right:29%;top:.5%;padding:3px 14px;display:grid;grid-template-columns:minmax(0,1fr) auto;grid-template-areas:"head value" "track track" "foot foot";column-gap:16px;row-gap:2px;align-items:end;background:linear-gradient(90deg,#02060b00,#02060be8 4%,#02060be8 88%,#02060b00);border-bottom:1px solid #69c6d83d;box-shadow:0 12px 40px #0006;opacity:0;white-space:normal}
      .scene-S13 .s13-fall-head{grid-area:head;display:flex;justify-content:space-between;gap:12px;font:500 clamp(8px,.62vw,11px)/1.2 'IBM Plex Mono',monospace;letter-spacing:.16em;color:#8fb5c0;text-transform:uppercase;white-space:nowrap;overflow:hidden}
      .scene-S13 .s13-fall-head b{color:#c8edf1;font-weight:500}
      .scene-S13 .s13-fall-value{grid-area:value;font:500 clamp(12px,1vw,19px)/1.2 'IBM Plex Mono',monospace;letter-spacing:.03em;color:#d8f7f8;text-transform:uppercase;white-space:nowrap;text-align:right}
      .scene-S13 .s13-fall-track{grid-area:track;position:relative;height:clamp(12px,.75vw,15px);margin:2px 0 0;border-top:1px solid #69c6d83d}
      .scene-S13 .s13-fall-fill{position:absolute;left:0;top:-1px;height:2px;width:100%;background:linear-gradient(90deg,#2b6685,#b9edf2);box-shadow:0 0 9px #69c6d888;transform:scaleX(0);transform-origin:left}
      .scene-S13 .s13-fall-now{position:absolute;top:-5px;width:1px;height:11px;background:#d4f4f5;box-shadow:0 0 8px #b9edf2;transform:translateX(-50%)}
      .scene-S13 .s13-fall-mark{position:absolute;top:-1px;transform:translateX(-50%);display:flex;flex-direction:column;align-items:center;gap:1px;font:500 clamp(7px,.5vw,9px)/1 'IBM Plex Mono',monospace;letter-spacing:.02em;color:#547585;white-space:nowrap}
      .scene-S13 .s13-fall-mark i{width:3px;height:5px;background:#315d70}
      .scene-S13 .s13-fall-mark.is-falling{color:#d4f4f5}
      .scene-S13 .s13-fall-mark.is-falling i{background:#d4f4f5;box-shadow:0 0 9px #b9edf2}
      .scene-S13 .s13-fall-mark.is-past{color:#5c8fa0}
      .scene-S13 .s13-fall-mark.is-past i{background:#5c8fa0}
      .scene-S13 .s13-fall-footrow{grid-area:foot;display:flex;justify-content:space-between;gap:16px;align-items:baseline;font:400 clamp(8px,.6vw,10px)/1.3 'IBM Plex Mono',monospace;letter-spacing:.08em;color:#7393a1;text-transform:uppercase}
      .scene-S13 .s13-fall-foot{white-space:nowrap}
      .scene-S13 .s13-fall-floor{color:#547585;white-space:nowrap}
      .scene-S13 .s13-death{left:3%;bottom:1.2%;width:23vw;max-width:340px;min-width:210px;padding:6px 10px;background:linear-gradient(90deg,#02060bf2,#02060bcc);border-top:1px solid #69c6d82e;border-right:1px solid #69c6d833;box-shadow:0 -12px 40px #0006;opacity:0;white-space:normal}
      .scene-S13 .s13-death-head{display:flex;justify-content:space-between;gap:8px;font:500 clamp(7px,.55vw,10px)/1.2 'IBM Plex Mono',monospace;letter-spacing:.14em;color:#8fb5c0;text-transform:uppercase;white-space:nowrap}
      .scene-S13 .s13-death-pct{color:#b9edf2}
      .scene-S13 .s13-death-stats{display:grid;grid-template-columns:1.35fr 1fr 1fr;gap:2px 8px;margin-top:3px;font:500 clamp(9px,.7vw,12px)/1.25 'IBM Plex Mono',monospace;letter-spacing:.02em;color:#c8edf1;text-transform:uppercase;white-space:nowrap}
      .scene-S13 .s13-death-layers{display:flex;gap:clamp(3px,.28vw,6px);margin-top:4px}
      .scene-S13 .s13-death-layer{flex:1;min-width:0}
      .scene-S13 .s13-death-layer b{display:block;margin-bottom:2px;font:500 clamp(8px,.55vw,9px)/1 'IBM Plex Mono',monospace;letter-spacing:.02em;color:#6f909e;white-space:nowrap}
      .scene-S13 .s13-death-ticks{display:flex;gap:clamp(0px,.06vw,1px);height:8px}
      .scene-S13 .s13-death-tick{flex:1;min-width:0;background:#17303c}
      .scene-S13 .s13-death-tick.is-live{background:#b9edf2;box-shadow:0 0 6px #b9edf288}
      .scene-S13 .s13-death-tick.is-zero{background:#2b6685}
      .scene-S13 .s13-death-tick.is-dead{background:#12242e}
      .scene-S13 .s13-death-log{margin-top:4px;font:400 clamp(8px,.55vw,10px)/1.35 'IBM Plex Mono',monospace;letter-spacing:.02em;color:#7393a1;text-transform:uppercase;white-space:pre-line}
    `;
    this.overlay.append(style);
  }

  private createLights(): void {
    this.scene.add(new THREE.HemisphereLight('#b9edf2', '#01040a', 0.72));
    const key = new THREE.DirectionalLight('#8fd8e6', 2.1);
    key.position.set(-5, 10, 8);
    this.scene.add(key);
    const rim = new THREE.PointLight('#4b9fc2', 24, 28, 2);
    rim.position.set(3, 2, -5);
    this.scene.add(rim);
    this.impactLight = new THREE.PointLight('#ffd9a0', 0, 14, 2);
    this.impactLight.position.set(0, FLOOR_Y + 0.35, 0);
    this.scene.add(this.impactLight);
  }

  private createAtmosphere(): void {
    this.particleField = new ParticleField(this.scene, {
      count: 224,
      color: '#628b9c',
      size: 0.042,
      bounds: new THREE.Vector3(13, 7.5, 8),
      speed: 0.12,
      opacity: 0.18,
      seed: 0x13da7c,
    });
    this.particleField.points.position.set(0, 0.5, -4);
    this.root.add(this.particleField.points);

    const texture = this.canvasTexture(256, 256, c => {
      const gradient = c.createRadialGradient(128, 128, 0, 128, 128, 128);
      gradient.addColorStop(0, 'rgba(105,198,216,.7)');
      gradient.addColorStop(0.28, 'rgba(43,102,133,.28)');
      gradient.addColorStop(1, 'rgba(2,6,11,0)');
      c.fillStyle = gradient;
      c.fillRect(0, 0, 256, 256);
    });
    this.glow = new THREE.Sprite(new THREE.SpriteMaterial({
      map: texture, color: '#6ec5d8', transparent: true, opacity: 0.19,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    this.glow.scale.set(19, 13, 1);
    this.glow.position.set(0, 0.5, -4);
    this.root.add(this.glow);
  }
  private textSprite(text: string, scale = 0.42, color = '#9fc4cf'): THREE.Sprite {
    const texture = this.canvasTexture(256, 64, c => {
      c.fillStyle = 'rgba(2,6,11,.82)';
      c.fillRect(0, 0, 256, 64);
      c.strokeStyle = 'rgba(105,198,216,.28)';
      c.strokeRect(1, 1, 254, 62);
      c.fillStyle = color;
      c.font = '500 24px "IBM Plex Mono", monospace';
      c.textAlign = 'center';
      c.textBaseline = 'middle';
      c.fillText(text, 128, 33, 240);
    });
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
      map: texture, transparent: true, depthWrite: false, opacity: 0.92,
    }));
    sprite.scale.set(scale, scale * 0.25, 1);
    return sprite;
  }

  private createNetwork(): void {
    const rng = mulberry32(0x5a13c0de);
    let previous: Neuron[] | undefined;
    let neuronOffset = 0;

    LAYER_COUNTS.forEach((count, layerIndex) => {
      const neurons: Neuron[] = [];
      const cols = Math.ceil(Math.sqrt(count * 1.55));
      const rows = Math.ceil(count / cols);
      for (let i = 0; i < count; i++) {
        const weights = previous ? previous.map(() => (rng() * 2 - 1) * 0.74) : [];
        const bias = layerIndex === LAYER_COUNTS.length - 1
          ? 0.3 + rng() * 0.38
          : (rng() * 2 - 1) * 0.58 - 0.06;
        const baseZ = layerIndex === 0
          ? INPUTS[i]
          : weights.reduce((sum, weight, j) => sum + weight * Math.max(0, previous![j].baseZ), bias);
        const localDepth = ((i * 7 + layerIndex * 3) % 5 - 2) * 0.045;
        const position = new THREE.Vector3(
          (i % cols - (cols - 1) * 0.5) * 0.62 + (rng() - 0.5) * 0.025,
          (Math.floor(i / cols) - (rows - 1) * 0.5) * 0.62 + (rng() - 0.5) * 0.025,
          4.1 - layerIndex * 1.32 + localDepth,
        );
        const neuron: Neuron = {
          position, bias, weights, baseZ, death: Infinity, biasLoss: 0,
        };
        neurons.push(neuron);
        if (previous) {
          weights.forEach((weight, j) => this.edges.push({
            layer: layerIndex, from: j, to: i, weight,
          }));
        }
        neuronOffset++;
      }
      this.layers.push({
        neurons,
        raw: new Float32Array(count),
        z: new Float32Array(count),
        a: new Float32Array(count),
      });
      const center = new THREE.Vector3();
      neurons.forEach(neuron => center.add(neuron.position));
      this.layerCenters.push(center.multiplyScalar(1 / count));
      previous = neurons;
    });

    const minimum = new THREE.Vector3(Infinity, Infinity, Infinity);
    const maximum = new THREE.Vector3(-Infinity, -Infinity, -Infinity);
    this.layers.forEach(layer => layer.neurons.forEach(neuron => {
      minimum.min(neuron.position);
      maximum.max(neuron.position);
    }));
    this.networkCenter.copy(minimum).add(maximum).multiplyScalar(0.5);
    this.networkSize.copy(maximum).sub(minimum);
    this.networkSize.x += 1.8;
    this.networkSize.y += 1.6;
    this.networkSize.z += 1.2;

    this.coreMaterial = new THREE.MeshBasicMaterial({
      color: '#ffffff', transparent: true, opacity: 0.96,
    });
    this.coreMesh = new THREE.InstancedMesh(
      new THREE.IcosahedronGeometry(0.095, 1), this.coreMaterial, neuronOffset,
    );
    this.coreMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.coreMesh.frustumCulled = false;
    this.networkRoot.add(this.coreMesh);

    const edgePositions = new Float32Array(this.edges.length * 6);
    this.edges.forEach((edge, i) => {
      const source = this.layers[edge.layer - 1].neurons[edge.from].position;
      const target = this.layers[edge.layer].neurons[edge.to].position;
      edgePositions.set([source.x, source.y, source.z, target.x, target.y, target.z], i * 6);
    });
    this.edgeColors = new Float32Array(this.edges.length * 6);
    const edgeGeometry = new THREE.BufferGeometry();
    edgeGeometry.setAttribute('position', new THREE.BufferAttribute(edgePositions, 3));
    edgeGeometry.setAttribute('color', new THREE.BufferAttribute(this.edgeColors, 3).setUsage(THREE.DynamicDrawUsage));
    this.edgeMaterial = new THREE.LineBasicMaterial({
      color: '#ffffff', vertexColors: true, transparent: true, opacity: 0.52,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.edgeLines = new THREE.LineSegments(edgeGeometry, this.edgeMaterial);
    this.edgeLines.frustumCulled = false;
    this.networkRoot.add(this.edgeLines);

    // Second pass: only the layer in focus shows at full strength over the dim base web.
    const layerGeometry = new THREE.BufferGeometry();
    layerGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(edgePositions), 3));
    const layerEdgeMaterial = new THREE.LineBasicMaterial({
      color: '#b9f2f7', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.layerEdgeMaterial = layerEdgeMaterial;
    this.layerEdgeLines = new THREE.LineSegments(layerGeometry, layerEdgeMaterial);
    this.layerEdgeLines.frustumCulled = false;
    this.layerEdgeLines.renderOrder = 1;
    this.networkRoot.add(this.layerEdgeLines);
    this.edgeLayerRanges = this.layers.map((_, layerIndex) => {
      let start = -1;
      let count = 0;
      this.edges.forEach((edge, edgeIndex) => {
        if (edge.layer !== layerIndex) return;
        if (start < 0) start = edgeIndex;
        count++;
      });
      return { start: Math.max(0, start), count };
    });

    this.axonMaterial = new THREE.MeshBasicMaterial({
      color: '#ffffff', transparent: true, opacity: 0.18,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.axonMesh = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(0.006, 0.009, 1, 4, 1, true),
      this.axonMaterial,
      this.edges.length,
    );
    this.axonMesh.instanceMatrix.setUsage(THREE.StaticDrawUsage);
    this.axonMesh.frustumCulled = false;
    this.axonMesh.renderOrder = 2;
    const up = new THREE.Vector3(0, 1, 0);
    const direction = new THREE.Vector3();
    this.edges.forEach((edge, i) => {
      const source = this.layers[edge.layer - 1].neurons[edge.from].position;
      const target = this.layers[edge.layer].neurons[edge.to].position;
      direction.subVectors(target, source);
      const length = direction.length();
      this.scratch.position.copy(source).addScaledVector(direction, 0.5);
      this.scratch.quaternion.setFromUnitVectors(up, direction.normalize());
      this.scratch.scale.set(1, length, 1);
      this.scratch.updateMatrix();
      this.axonMesh!.setMatrixAt(i, this.scratch.matrix);
      this.axonMesh!.setColorAt(i, new THREE.Color('#102b38'));
    });
    this.networkRoot.add(this.axonMesh);

    const haloPositions = new Float32Array(neuronOffset * 3);
    this.haloColors = new Float32Array(neuronOffset * 3);
    let index = 0;
    this.layers.forEach(layer => layer.neurons.forEach(neuron => {
      haloPositions.set([neuron.position.x, neuron.position.y, neuron.position.z], index * 3);
      index++;
    }));
    const haloGeometry = new THREE.BufferGeometry();
    haloGeometry.setAttribute('position', new THREE.BufferAttribute(haloPositions, 3));
    haloGeometry.setAttribute('color', new THREE.BufferAttribute(this.haloColors, 3).setUsage(THREE.DynamicDrawUsage));
    const haloTexture = this.canvasTexture(64, 64, context => {
      const gradient = context.createRadialGradient(32, 32, 0, 32, 32, 32);
      gradient.addColorStop(0, 'rgba(255,255,255,.9)');
      gradient.addColorStop(.2, 'rgba(255,255,255,.45)');
      gradient.addColorStop(1, 'rgba(255,255,255,0)');
      context.fillStyle = gradient; context.fillRect(0, 0, 64, 64);
    });
    this.haloMaterial = new THREE.PointsMaterial({
      size: 0.14, map: haloTexture, vertexColors: true, transparent: true, opacity: 0.28,
      blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: true,
    });
    this.halo = new THREE.Points(haloGeometry, this.haloMaterial);
    this.halo.frustumCulled = false;
    this.halo.renderOrder = 4;
    this.networkRoot.add(this.halo);

    this.layers.forEach((layer, layerIndex) => {
      const xs = layer.neurons.map(neuron => neuron.position.x);
      const ys = layer.neurons.map(neuron => neuron.position.y);
      const left = Math.min(...xs) - 0.36;
      const right = Math.max(...xs) + 0.36;
      const bottom = Math.min(...ys) - 0.34;
      const top = Math.max(...ys) + 0.34;
      const center = this.layerCenters[layerIndex];
      const box = new THREE.BoxGeometry(1, 1, 1);
      const frame = new THREE.LineSegments(
        new THREE.EdgesGeometry(box),
        new THREE.LineBasicMaterial({
          color: '#285065', transparent: true, opacity: 0.2,
          blending: THREE.AdditiveBlending, depthWrite: false,
        }),
      );
      box.dispose();
      frame.position.copy(center);
      frame.scale.set(right - left, top - bottom, LAYER_DEPTH);
      this.networkRoot.add(frame);
      const label = this.textSprite(`L${layerIndex}`, 0.34, '#6f98a8');
      label.position.set(left - 0.12, top + 0.13, center.z + LAYER_DEPTH * 0.5);
      this.networkRoot.add(label);
      this.layerFrames.push({
        line: frame,
        material: frame.material as THREE.LineBasicMaterial,
        label,
        labelMaterial: label.material,
        width: right - left,
        height: top - bottom,
        depth: LAYER_DEPTH,
      });
    });
  }

  private createForwardPulses(): void {
    this.axonPulseMaterial = new THREE.MeshBasicMaterial({
      color: '#ffffff', transparent: true, opacity: 0.9,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.axonPulseMesh = new THREE.InstancedMesh(
      new THREE.IcosahedronGeometry(0.028, 0),
      this.axonPulseMaterial,
      this.edges.length,
    );
    this.axonPulseMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.axonPulseMesh.frustumCulled = false;
    this.axonPulseMesh.renderOrder = 3;
    this.networkRoot.add(this.axonPulseMesh);
  }

  private createNetworkBoot(): void {
    const rng = mulberry32(0x13b007);
    const vertices: number[] = [];
    const corners = [
      [-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5],
    ];
    for (let rib = 0; rib <= 8; rib++) {
      const z = rib / 8 - 0.5;
      for (let side = 0; side < 4; side++) {
        const a = corners[side];
        const b = corners[(side + 1) % 4];
        for (let dash = 0; dash < 6; dash++) {
          const from = (dash + 0.08) / 6;
          const to = (dash + 0.62) / 6;
          vertices.push(
            lerp(a[0], b[0], from), lerp(a[1], b[1], from), z,
            lerp(a[0], b[0], to), lerp(a[1], b[1], to), z,
          );
        }
      }
    }
    corners.forEach(([x, y]) => vertices.push(x, y, -0.5, x, y, 0.5));
    const cageGeometry = new THREE.BufferGeometry();
    cageGeometry.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));
    this.bootCageMaterial = new THREE.LineBasicMaterial({
      color: '#5f9cb2', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.bootCage = new THREE.LineSegments(cageGeometry, this.bootCageMaterial);
    this.bootCage.frustumCulled = false;
    this.bootRoot.add(this.bootCage);

    const sliceVertices: number[] = [];
    [-0.32, 0, 0.32].forEach(z => {
      for (let side = 0; side < 4; side++) {
        const a = corners[side];
        const b = corners[(side + 1) % 4];
        sliceVertices.push(a[0], a[1], z, b[0], b[1], z);
      }
    });
    const sliceGeometry = new THREE.BufferGeometry();
    sliceGeometry.setAttribute('position', new THREE.Float32BufferAttribute(sliceVertices, 3));
    this.bootSlicesMaterial = new THREE.LineBasicMaterial({
      color: '#69a5b8', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.bootSlices = new THREE.LineSegments(sliceGeometry, this.bootSlicesMaterial);
    this.bootSlices.frustumCulled = false;
    this.bootRoot.add(this.bootSlices);

    const scanGeometry = new THREE.BufferGeometry();
    scanGeometry.setAttribute('position', new THREE.Float32BufferAttribute([
      -0.5, -0.5, 0, 0.5, -0.5, 0,
      0.5, -0.5, 0, 0.5, 0.5, 0,
      0.5, 0.5, 0, -0.5, 0.5, 0,
      -0.5, 0.5, 0, -0.5, -0.5, 0,
    ], 3));
    this.bootScanMaterial = new THREE.LineBasicMaterial({
      color: '#c8f4f6', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.bootScan = new THREE.LineSegments(scanGeometry, this.bootScanMaterial);
    this.bootScan.frustumCulled = false;
    this.bootScan.renderOrder = 6;
    this.bootRoot.add(this.bootScan);
    this.bootScanPlaneMaterial = new THREE.MeshBasicMaterial({
      color: '#69c6d8', transparent: true, opacity: 0, side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.bootScanPlane = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), this.bootScanPlaneMaterial);
    this.bootRoot.add(this.bootScanPlane);

    this.bootPacketLanes = new Float32Array(BOOT_PACKETS * 3);
    for (let i = 0; i < BOOT_PACKETS; i++) {
      const angle = rng() * TAU;
      const radius = 0.18 + rng() * 0.28;
      this.bootPacketLanes.set([
        Math.cos(angle) * radius,
        Math.sin(angle) * radius,
        rng(),
      ], i * 3);
    }
    this.bootPacketMaterial = new THREE.MeshBasicMaterial({
      color: '#d4f4f5', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.bootPackets = new THREE.InstancedMesh(
      new THREE.BoxGeometry(0.055, 0.055, 0.2), this.bootPacketMaterial, BOOT_PACKETS,
    );
    this.bootPackets.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.bootPackets.frustumCulled = false;
    this.bootPackets.renderOrder = 5;
    this.bootRoot.add(this.bootPackets);

    this.bootTrailPositions = new Float32Array(BOOT_PACKETS * 6);
    const trailGeometry = new THREE.BufferGeometry();
    trailGeometry.setAttribute(
      'position',
      new THREE.BufferAttribute(this.bootTrailPositions, 3).setUsage(THREE.DynamicDrawUsage),
    );
    this.bootTrailMaterial = new THREE.LineBasicMaterial({
      color: '#9fe6f2', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.bootTrails = new THREE.LineSegments(trailGeometry, this.bootTrailMaterial);
    this.bootTrails.frustumCulled = false;
    this.bootTrails.renderOrder = 4;
    this.bootRoot.add(this.bootTrails);

    this.bootSlabMaterial = new THREE.MeshBasicMaterial({
      color: '#5fb4c8', transparent: true, opacity: 0, side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.bootSlab = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), this.bootSlabMaterial);
    this.bootSlab.frustumCulled = false;
    this.bootSlab.renderOrder = 3;
    this.bootRoot.add(this.bootSlab);

    this.bootCoreMaterial = new THREE.MeshBasicMaterial({
      color: '#eaffff', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.bootCore = new THREE.Mesh(new THREE.IcosahedronGeometry(0.17, 1), this.bootCoreMaterial);
    this.bootCore.renderOrder = 6;
    this.bootRoot.add(this.bootCore);
    this.bootCoreSpriteMaterial = new THREE.SpriteMaterial({
      map: this.glow?.material.map ?? null, color: '#7fdff0', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.bootCoreSprite = new THREE.Sprite(this.bootCoreSpriteMaterial);
    this.bootCoreSprite.scale.set(2.2, 2.2, 1);
    this.bootCoreSprite.renderOrder = 5;
    this.bootRoot.add(this.bootCoreSprite);

    this.bootRingMaterial = new THREE.MeshBasicMaterial({
      color: '#b9f2f7', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.bootRing = new THREE.InstancedMesh(
      new THREE.BoxGeometry(0.035, 0.035, 0.14), this.bootRingMaterial, 16,
    );
    this.bootRing.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.bootRing.frustumCulled = false;
    this.bootRing.renderOrder = 6;
    this.bootRoot.add(this.bootRing);

    this.bootRoot.position.copy(this.networkCenter);
  }

  private createDeathPulses(): void {
    const count = this.layers.reduce((sum, layer) => sum + layer.neurons.length, 0);
    this.deathRingMaterial = new THREE.MeshBasicMaterial({
      color: '#b9edf2', transparent: true, opacity: 0.42,
      blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
    });
    this.deathRings = new THREE.InstancedMesh(
      new THREE.RingGeometry(0.12, 0.145, 24), this.deathRingMaterial, count,
    );
    this.deathRings.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.deathRings.frustumCulled = false;
    this.deathRings.renderOrder = 5;
    this.networkRoot.add(this.deathRings);
  }

  private createNeuronAsh(): void {
    const total = this.layers.reduce((sum, layer) => sum + layer.neurons.length, 0);
    const count = total * ASH_PER_NEURON;
    this.ashPositions = new Float32Array(count * 3);
    this.ashColors = new Float32Array(count * 3);
    this.ashSources = new Float32Array(count * 3);
    this.ashSeeds = new Float32Array(count * 4);
    this.ashDeaths = new Float32Array(count);
    const rng = mulberry32(0x0a51c0de);
    let cursor = 0;
    this.layers.forEach(layer => layer.neurons.forEach(neuron => {
      for (let particle = 0; particle < ASH_PER_NEURON; particle++) {
        this.ashSources!.set([neuron.position.x, neuron.position.y, neuron.position.z], cursor * 3);
        this.ashPositions!.set([neuron.position.x, neuron.position.y, neuron.position.z], cursor * 3);
        this.ashSeeds!.set([
          rng() * TAU,
          0.08 + rng() * 0.34,
          0.3 + rng() * 0.9,
          rng(),
        ], cursor * 4);
        this.ashDeaths![cursor] = neuron.death;
        cursor++;
      }
    }));
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(this.ashPositions, 3).setUsage(THREE.DynamicDrawUsage));
    geometry.setAttribute('color', new THREE.BufferAttribute(this.ashColors, 3).setUsage(THREE.DynamicDrawUsage));
    const texture = this.canvasTexture(32, 32, context => {
      const gradient = context.createRadialGradient(16, 16, 0, 16, 16, 16);
      gradient.addColorStop(0, 'rgba(255,255,255,.92)');
      gradient.addColorStop(0.32, 'rgba(255,255,255,.34)');
      gradient.addColorStop(1, 'rgba(255,255,255,0)');
      context.fillStyle = gradient;
      context.fillRect(0, 0, 32, 32);
    });
    this.ash = new THREE.Points(geometry, new THREE.PointsMaterial({
      color: '#ffffff', map: texture, vertexColors: true, size: 0.075,
      transparent: true, opacity: 0.78, blending: THREE.AdditiveBlending,
      depthWrite: false, sizeAttenuation: true,
    }));
    this.ash.frustumCulled = false;
    this.ash.renderOrder = 4;
    this.ash.visible = false;
    this.root.add(this.ash);
  }

  private updateNeuronAsh(t: number, ctx: SceneContext): void {
    if (!this.ash) return;
    this.ash.visible = t >= this.timeline.bootReady;
    if (!this.ash.visible) return;
    const motion = ctx.reducedMotion ? 0 : 1;
    const positions = this.ashPositions!;
    const colors = this.ashColors!;
    const sources = this.ashSources!;
    const seeds = this.ashSeeds!;
    for (let particle = 0; particle < this.ashDeaths!.length; particle++) {
      const death = this.ashDeaths![particle];
      const offset = particle * 3;
      const seed = particle * 4;
      if (!Number.isFinite(death) || t < death) {
        colors[offset] = 0; colors[offset + 1] = 0; colors[offset + 2] = 0;
        positions[offset] = sources[offset];
        positions[offset + 1] = sources[offset + 1];
        positions[offset + 2] = sources[offset + 2];
        continue;
      }
      const tau = t - death;
      const sourceY = sources[offset + 1];
      const drop = 0.5 * ASH_GRAVITY * tau * tau;
      const floor = FLOOR_Y + 0.035;
      const landed = sourceY - drop <= floor;
      const y = Math.max(floor, sourceY - drop);
      const angle = seeds[seed];
      const radius = seeds[seed + 1];
      const drift = seeds[seed + 2];
      const phase = seeds[seed + 3];
      const spread = landed ? Math.min(0.9, tau * 0.16) : Math.min(0.55, tau * 0.22);
      const x = sources[offset] + Math.cos(angle) * radius * spread + Math.sin(tau * 1.7 + phase * TAU) * 0.012 * motion;
      const z = sources[offset + 2] + Math.sin(angle) * radius * spread + Math.cos(tau * 1.3 + phase * TAU) * 0.01 * motion;
      positions[offset] = x;
      positions[offset + 1] = y;
      positions[offset + 2] = z;
      const settle = landed ? Math.max(0.18, 1 - (y - floor) * 0.1) : 1;
      const spark = Math.exp(-tau * 7) * 0.85;
      const brightness = clamp((0.42 + spark) * (0.55 + drift * 0.45) * settle, 0, 1.6);
      colors[offset] = 0.2 * brightness;
      colors[offset + 1] = 0.72 * brightness;
      colors[offset + 2] = 0.9 * brightness;
    }
    this.ash.geometry.getAttribute('position').needsUpdate = true;
    this.ash.geometry.getAttribute('color').needsUpdate = true;
    this.ash.material.opacity = 0.78 * (1 - smooth((t - this.timeline.end + 0.7) / 0.7) * 0.7);
  }

  private createFloorDetail(): void {
    const group = new THREE.Group();
    group.name = 'impact range rings';
    const radii = [1.15, 2.35, 3.85, 5.55, 7.45, 9.55];
    radii.forEach((radius, index) => {
      const material = new THREE.LineBasicMaterial({
        color: index % 2 === 0 ? '#4b9fc2' : '#2b6685',
        transparent: true,
        opacity: 0.2 - index * 0.018,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const ring = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(circlePoints(radius, 160, 0)),
        material,
      );
      ring.rotation.x = -Math.PI * 0.5;
      ring.position.y = FLOOR_Y + 0.032 + index * 0.0004;
      group.add(ring);
    });
    const glowTexture = this.canvasTexture(256, 256, context => {
      const gradient = context.createRadialGradient(128, 128, 0, 128, 128, 128);
      gradient.addColorStop(0, 'rgba(105,198,216,.38)');
      gradient.addColorStop(0.4, 'rgba(43,102,133,.14)');
      gradient.addColorStop(1, 'rgba(2,6,11,0)');
      context.fillStyle = gradient;
      context.fillRect(0, 0, 256, 256);
    });
    const glow = new THREE.Mesh(
      new THREE.PlaneGeometry(22, 18),
      new THREE.MeshBasicMaterial({
        map: glowTexture, color: '#69c6d8', transparent: true, opacity: 0.26,
        blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
      }),
    );
    glow.rotation.x = -Math.PI * 0.5;
    glow.position.set(0, FLOOR_Y + 0.012, -0.4);
    group.add(glow);
    const spokes: THREE.Vector3[] = [];
    for (let index = 0; index < 16; index++) {
      const angle = index / 16 * TAU;
      const inner = 1.15;
      const outer = 9.55;
      spokes.push(
        new THREE.Vector3(Math.cos(angle) * inner, FLOOR_Y + 0.034, Math.sin(angle) * inner),
        new THREE.Vector3(Math.cos(angle) * outer, FLOOR_Y + 0.034, Math.sin(angle) * outer),
      );
    }
    group.add(new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints(spokes),
      new THREE.LineBasicMaterial({
        color: '#2b6685', transparent: true, opacity: 0.13,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }),
    ));
    this.relicRoot.add(group);
    this.floorRingRoot = group;
  }

  private phraseAttacks(start: number, end: number, count: number): number[] {
    const beat = this.timeline.beat;
    const tail = Math.max(start + beat * 0.25, end - beat * 0.18);
    const anchors = [start];
    this.cues.beats.forEach(time => {
      if (time > start + beat * 0.18 && time < tail - beat * 0.08) anchors.push(time);
    });
    anchors.push(tail);
    const grid: number[] = [];
    for (let i = 0; i < anchors.length - 1; i++) {
      const a = anchors[i];
      const b = anchors[i + 1];
      const divisions = Math.max(1, Math.round((b - a) / (beat * 0.5)));
      for (let step = 0; step < divisions; step++) grid.push(lerp(a, b, step / divisions));
    }
    const attackCount = Math.max(1, Math.min(
      count,
      grid.length,
      Math.ceil((end - start) / (beat * 0.5)),
    ));
    return Array.from({ length: attackCount }, (_, i) => {
      const gridIndex = attackCount === 1 ? 0 : Math.round(i / (attackCount - 1) * (grid.length - 1));
      return grid[gridIndex];
    });
  }

  private configureDeaths(): void {
    this.layers.forEach((layer, layerIndex) => {
      const order = layer.neurons.map((_, index) => index).sort((a, b) => {
        const delta = layer.neurons[a].baseZ - layer.neurons[b].baseZ;
        return delta || a - b;
      });
      const killCount = layerIndex === this.layers.length - 1 ? order.length - 1 : order.length;
      const start = this.timeline.waves[layerIndex];
      const end = this.timeline.waves[layerIndex + 1];
      // Phrase attacks sit on the cue's beat/eighth-note grid; dense layers land as short chords.
      const attacks = this.phraseAttacks(start, end, killCount);
      for (let rank = 0; rank < killCount; rank++) {
        const neuron = layer.neurons[order[rank]];
        const group = Math.floor(rank * attacks.length / killCount);
        const groupStart = Math.floor(group * killCount / attacks.length);
        const groupSize = Math.floor((group + 1) * killCount / attacks.length) - groupStart;
        const within = rank - groupStart;
        const width = groupSize > 1
          ? Math.min(this.timeline.beat * 0.16, Math.max(0, end - attacks[group] - 0.015))
          : 0;
        neuron.death = attacks[group] + (groupSize > 1 ? within / (groupSize - 1) * width : 0);
        // z = W·a + b(t).  The execution field removes a deterministic bias q(t),
        // so every scheduled pre-activation crosses zero once and then stays negative.
        neuron.biasLoss = Math.max(0, layerIndex === 0 ? neuron.baseZ : neuron.bias) + 0.06;
      }
      if (layerIndex === this.layers.length - 1) {
        const survivor = layer.neurons[order[order.length - 1]];
        survivor.death = Infinity;
        survivor.biasLoss = 0;
      }
    });
  }

  private createLayerFlatlines(): void {
    const count = this.layers.length;
    this.layerFlatlinePositions = new Float32Array(count * 6);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      'position',
      new THREE.BufferAttribute(this.layerFlatlinePositions, 3).setUsage(THREE.DynamicDrawUsage),
    );
    this.layerFlatlineMaterial = new THREE.LineBasicMaterial({
      color: '#e6feff', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.layerFlatlines = new THREE.LineSegments(geometry, this.layerFlatlineMaterial);
    this.layerFlatlines.frustumCulled = false;
    this.layerFlatlines.renderOrder = 7;
    this.networkRoot.add(this.layerFlatlines);
    this.layerDeathTimes = this.layers.map(layer => {
      let latest = 0;
      let found = false;
      layer.neurons.forEach(neuron => {
        if (!Number.isFinite(neuron.death)) return;
        latest = Math.max(latest, neuron.death);
        found = true;
      });
      return found ? latest : Infinity;
    });
  }

  private collapseProgress(death: number, t: number): number {
    const lead = Math.min(0.16, this.timeline.beat * 0.35);
    return Number.isFinite(death) ? smooth((t - death + lead) / lead) : 0;
  }

  private nodeIgnition(t: number, layerIndex: number, neuronIndex: number, reducedMotion: boolean): number {
    if (reducedMotion) return 1;
    const first = this.timeline.bootCollapse - 0.1;
    const last = this.timeline.bootReady - 0.18;
    const layerStart = lerp(first, last, layerIndex / Math.max(1, this.layers.length - 1));
    return smoother((t - layerStart - (neuronIndex % 4) * 0.012) / 0.14);
  }

  private updateNetworkBoot(t: number, ctx: SceneContext): void {
    const intro = smoother((t - this.timeline.start + 0.05) / 0.22);
    const outro = 1 - smoother(
      (t - this.timeline.bootCollapse)
      / Math.max(0.001, this.timeline.bootReady - this.timeline.bootCollapse),
    );
    const scan = smoother((t - this.timeline.start) / Math.max(0.001, this.timeline.bootCollapse - this.timeline.start));
    const shrink = lerp(1.18, 1, smoother((t - this.timeline.start) / Math.max(0.001, this.timeline.bootReady - this.timeline.start)));
    const scanStrength = intro * (1 - smoother((t - this.timeline.bootRoute) / Math.max(0.001, this.timeline.bootReady - this.timeline.bootRoute)));
    const cageWidth = this.networkSize.x * shrink;
    const cageHeight = this.networkSize.y * shrink;
    const scanZ = this.networkSize.z * (0.5 - scan);

    this.bootCage!.scale.set(cageWidth, cageHeight, this.networkSize.z);
    this.bootCageMaterial!.opacity = 0.75 * intro * outro;
    this.bootCage!.visible = !ctx.reducedMotion && intro > 0.001 && outro > 0.001;
    this.bootSlices!.scale.copy(this.bootCage!.scale);
    this.bootSlicesMaterial!.opacity = 0.16 * intro * outro * scanStrength;
    this.bootSlices!.visible = !ctx.reducedMotion && intro > 0.001 && outro > 0.001 && scanStrength > 0.001;
    this.bootScan!.scale.set(cageWidth, cageHeight, 1);
    this.bootScan!.position.z = scanZ;
    this.bootScanMaterial!.opacity = 0.82 * scanStrength;
    this.bootScan!.visible = !ctx.reducedMotion && scanStrength > 0.001;
    this.bootScanPlane!.scale.set(cageWidth, cageHeight, 1);
    this.bootScanPlane!.position.z = scanZ - 0.002;
    this.bootScanPlaneMaterial!.opacity = 0.12 * scanStrength;
    this.bootScanPlane!.visible = !ctx.reducedMotion && scanStrength > 0.001;

    // Second scan slab and a seeded core give the boot a readable subject immediately.
    const slabSweep = smoother((t - this.timeline.start)
      / Math.max(0.001, this.timeline.bootRoute - this.timeline.start));
    this.bootSlab!.scale.set(cageWidth * 0.94, cageHeight * 0.94, 1);
    this.bootSlab!.position.z = this.networkSize.z * (0.5 - slabSweep);
    this.bootSlabMaterial!.opacity = 0.085 * intro * outro * scanStrength;
    this.bootSlab!.visible = !ctx.reducedMotion && intro > 0.001 && outro > 0.001;
    const coreIn = smoother((t - this.timeline.start + 0.02) / 0.3)
      * (1 - smoother((t - this.timeline.bootReady + 0.05) / 0.2));
    const corePulse = ctx.reducedMotion ? 1 : 0.82 + 0.18 * Math.sin((t - this.timeline.start) * 8.2);
    this.bootCoreMaterial!.opacity = 0.9 * coreIn * corePulse;
    this.bootCore!.visible = coreIn > 0.001;
    this.bootCore!.scale.setScalar(0.8 + 0.25 * corePulse);
    this.bootCore!.rotation.set(t * 0.6, t * 0.84, t * 0.3);
    this.bootCoreSpriteMaterial!.opacity = 0.5 * coreIn * corePulse;
    this.bootCoreSprite!.visible = coreIn > 0.001;
    this.bootCoreSprite!.scale.setScalar(1.9 + 0.4 * corePulse);
    const ringIn = smoother((t - this.timeline.start + 0.02) / 0.26)
      * (1 - smoother((t - this.timeline.bootReady + 0.05) / 0.22));
    this.bootRingMaterial!.opacity = 0.72 * ringIn;
    this.bootRing!.visible = !ctx.reducedMotion && ringIn > 0.001;
    if (this.bootRing!.visible) {
      for (let i = 0; i < 16; i++) {
        const angle = t * 1.35 + i / 16 * TAU;
        const radius = 0.5 + Math.sin(t * 2.1 + i * 0.8) * 0.06;
        this.scratch.position.set(
          Math.cos(angle) * radius,
          Math.sin(angle) * radius * 0.58,
          0.06 * Math.sin(angle * 0.7 + t * 1.2),
        );
        this.scratch.rotation.set(0, 0, angle + Math.PI * 0.5);
        this.scratch.scale.setScalar(0.7 + Math.sin(angle * 3 + t * 2.4) * 0.25);
        this.scratch.updateMatrix();
        this.bootRing!.setMatrixAt(i, this.scratch.matrix);
      }
      this.bootRing!.instanceMatrix.needsUpdate = true;
    }

    const packetFade = smoother((t - this.timeline.start - 0.02) / 0.28)
      * (1 - smoother((t - this.timeline.bootReady + 0.16) / 0.16));
    this.bootPackets!.visible = !ctx.reducedMotion && packetFade > 0.001;
    this.bootPacketMaterial!.opacity = 0.9 * packetFade;
    this.bootTrails!.visible = !ctx.reducedMotion && packetFade > 0.001;
    this.bootTrailMaterial!.opacity = 0.55 * packetFade;
    if (this.bootPackets!.visible) {
      const duration = Math.max(0.001, this.timeline.bootReady - this.timeline.bootScan);
      const flow = Math.max(0, (t - this.timeline.bootScan) / duration);
      for (let i = 0; i < BOOT_PACKETS; i++) {
        const lane = i * 3;
        const phase = (flow + this.bootPacketLanes![lane + 2]) % 1;
        this.scratch.position.set(
          this.bootPacketLanes![lane] * cageWidth,
          this.bootPacketLanes![lane + 1] * cageHeight,
          this.networkSize.z * (0.5 - phase),
        );
        this.scratch.rotation.set(0, 0, 0);
        this.scratch.scale.setScalar(0.7 + Math.sin(phase * Math.PI) * 0.65);
        this.scratch.updateMatrix();
        this.bootPackets!.setMatrixAt(i, this.scratch.matrix);
        this.bootTrailPositions!.set([
          this.scratch.position.x, this.scratch.position.y, this.scratch.position.z,
          this.scratch.position.x, this.scratch.position.y, this.scratch.position.z + 0.26,
        ], i * 6);
      }
      this.bootPackets!.instanceMatrix.needsUpdate = true;
      this.bootTrails!.geometry.getAttribute('position').needsUpdate = true;
    }

    const frameFade = 1 - smoother((t - this.timeline.l72 + 0.12) / 0.48);
    this.layerFrames.forEach((frame, layerIndex) => {
      const fan = ctx.reducedMotion ? 1 : smoother(
        (t - this.timeline.bootScan - layerIndex * 0.025)
        / Math.max(0.001, this.timeline.bootRoute - this.timeline.bootScan),
      );
      const fold = ctx.reducedMotion ? 1 : smoother(
        (t - this.timeline.bootRoute - layerIndex * 0.015)
        / Math.max(0.001, this.timeline.bootReady - this.timeline.bootRoute),
      );
      frame.line.position.z = lerp(this.networkCenter.z, this.layerCenters[layerIndex].z, fan);
      frame.line.scale.set(
        lerp(cageWidth / frame.width, 1, fold),
        lerp(cageHeight / frame.height, 1, fold),
        lerp(this.networkSize.z / frame.depth, 1, fold),
      );
      const sweep = Math.exp(-Math.pow((frame.line.position.z - (this.networkCenter.z + scanZ)) / 0.24, 2));
      frame.material.opacity = frameFade * (0.16 + (1 - fold) * 0.26 + sweep * scanStrength * 0.48);
      frame.line.visible = frameFade > 0.001;
      frame.labelMaterial.opacity = 0.76 * frameFade * fold;
      frame.label.visible = frameFade > 0.001 && fold > 0.001;
    });
  }

  private evaluateNetwork(t: number): void {
    this.layers.forEach((layer, layerIndex) => {
      const previous = this.layers[layerIndex - 1];
      layer.neurons.forEach((neuron, i) => {
        const raw = layerIndex === 0
          ? INPUTS[i]
          : neuron.weights.reduce((sum, weight, j) => sum + weight * previous.a[j], neuron.bias);
        const z = raw - neuron.biasLoss * this.collapseProgress(neuron.death, t);
        layer.raw[i] = raw;
        layer.z[i] = z;
        layer.a[i] = Math.max(0, z);
      });
    });
  }

  private focusFactor(t: number): number {
    return smooth((t - this.timeline.l72 + 0.2) / 0.55)
      * (1 - smooth((t - this.timeline.l74) / Math.max(0.001, this.timeline.exec75 - this.timeline.l74)));
  }

  private updateNetwork(t: number, ctx: SceneContext) {
    this.evaluateNetwork(t);
    const legacyFade = 1 - smooth((t - this.timeline.l74) / 0.5);
    this.networkRoot.visible = t < this.timeline.trap76;
    const focus = this.focusFactor(t);
    const corePhase = 1 - smooth((t - (this.timeline.l72 - 0.45)) / 0.4);
    const reveal = ctx.reducedMotion ? 1 : smoother(
      (t - this.timeline.bootCollapse + 0.08)
      / Math.max(0.001, this.timeline.bootReady - this.timeline.bootCollapse + 0.08),
    );
    const beat = Math.pow(1 - clamp(ctx.audio.beatPhase), 7);
    let index = 0;
    let active = 0;
    let inactive = 0;
    let dead = 0;

    if (!this.networkRoot.visible) {
      this.layers.forEach(layer => layer.neurons.forEach((neuron, i) => {
        if (layer.a[i] > 0.025) active++;
        if (layer.z[i] <= 0) inactive++;
        if (t >= neuron.death) dead++;
      }));
      return { active, inactive, dead };
    }

    this.layers.forEach((layer, layerIndex) => layer.neurons.forEach((neuron, i) => {
      const z = layer.z[i];
      const a = layer.a[i];
      const isDead = t >= neuron.death;
      const deathLead = Math.min(0.2, this.timeline.beat * 0.45);
      const deathMix = Number.isFinite(neuron.death)
        ? smooth((t - neuron.death + deathLead) / (deathLead + 0.12))
        : 0;
      const anticipation = Number.isFinite(neuron.death) && t < neuron.death
        ? smooth(1 - (neuron.death - t) / deathLead)
        : 0;
      const pulse = !ctx.reducedMotion && Number.isFinite(neuron.death)
        ? Math.exp(-Math.pow((t - neuron.death) / 0.12, 2))
        : 0;
      const energy = clamp(a / 0.45);
      const ignition = this.nodeIgnition(t, layerIndex, i, ctx.reducedMotion);
      // Distance LOD: a neuron close to the camera shrinks instead of filling the frame.
      const cameraDistance = this.camera.position.distanceTo(neuron.position);
      const nearLod = clamp((cameraDistance - 0.55) / 3.6, 0.05, 1);
      if (a > 0.025) active++;
      if (z <= 0) inactive++;
      if (isDead) dead++;

      this.scratch.position.copy(neuron.position);
      this.scratch.rotation.set(0, 0, 0);
      const liveScale = 0.56 + Math.sqrt(energy) * 1.05 + pulse * 0.5 + anticipation * 0.12;
      const maxScale = Math.max(0.08, cameraDistance * 0.0974);
      this.scratch.scale.setScalar(
        Math.min(lerp(liveScale, 0.34, deathMix) * ignition * nearLod, maxScale),
      );
      this.scratch.updateMatrix();
      this.coreMesh!.setMatrixAt(index, this.scratch.matrix);
      const activationLight = z > 0 ? 0.45 + 0.55 * Math.sqrt(energy) : 0;
      this.scratchColor.set(COLD.ice).lerp(this.deadColor, Math.max(deathMix, 1 - activationLight));
      if (anticipation > 0.001) this.scratchColor.lerp(this.cyanColor, anticipation * 0.18);
      if (pulse > 0.01) this.scratchColor.lerp(this.cyanColor, pulse * 0.8);
      this.scratchColor.multiplyScalar(ignition);
      this.coreMesh!.setColorAt(index, this.scratchColor);

      this.haloColors!.set([this.scratchColor.r, this.scratchColor.g, this.scratchColor.b], index * 3);

      const ringAge = t - neuron.death;
      const ringPulse = Number.isFinite(neuron.death) && ringAge >= 0
        ? Math.exp(-ringAge / 0.16)
        : 0;
      this.scratch.position.copy(neuron.position);
      this.scratch.quaternion.copy(this.camera.quaternion);
      this.scratch.scale.setScalar(ringPulse > 0.01 ? 0.7 + ringAge * 8 : 0);
      this.scratch.updateMatrix();
      this.deathRings!.setMatrixAt(index, this.scratch.matrix);
      this.scratchColor.set(COLD.ice).multiplyScalar(ringPulse);
      this.deathRings!.setColorAt(index, this.scratchColor);

      index++;
    }));

    const pulsePeriod = Math.max(0.32, this.timeline.beat * 1.4);
    const pulseFlow = t - this.timeline.bootReady;
    this.edges.forEach((edge, i) => {
      const sourceLayer = this.layers[edge.layer - 1];
      const targetLayer = this.layers[edge.layer];
      const source = sourceLayer.neurons[edge.from];
      const target = targetLayer.neurons[edge.to];
      const sourceA = sourceLayer.a[edge.from];
      const targetA = targetLayer.a[edge.to];
      const targetDead = t >= target.death;
      const ignition = this.nodeIgnition(t, edge.layer, edge.to, ctx.reducedMotion);
      const energy = targetDead ? 0 : clamp((sourceA + targetA) / 0.5) * Math.abs(edge.weight) * 2.2 * ignition;
      this.edgeColors!.set([0.08 * energy, 0.5 * energy, 0.7 * energy], i * 6);
      this.edgeColors!.set([0.08 * energy, 0.5 * energy, 0.7 * energy], i * 6 + 3);
      this.axonMesh!.setColorAt(i, this.scratchColor.setRGB(
        0.025 + 0.08 * energy,
        0.07 + 0.42 * energy,
        0.1 + 0.62 * energy,
      ));

      const lane = ((edge.from * 17 + edge.to * 31 + edge.layer * 13) % 19) / 19;
      const phase = pulseFlow < 0 ? 0 : ((pulseFlow / pulsePeriod + lane) % 1 + 1) % 1;
      const travel = smoother(phase);
      const envelope = Math.sin(phase * Math.PI);
      const drive = pulseFlow < 0 || t >= source.death || targetDead
        ? 0
        : clamp(sourceA * Math.abs(edge.weight) * 1.8) * ignition;
      this.pulseDirection.subVectors(target.position, source.position);
      this.scratch.position.copy(source.position).addScaledVector(this.pulseDirection, travel);
      this.scratch.quaternion.setFromUnitVectors(this.pulseUp, this.pulseDirection.normalize());
      this.scratch.scale.set(
        drive * (0.55 + envelope * 0.75),
        drive * (1.2 + envelope * 2.8),
        drive * (0.55 + envelope * 0.75),
      );
      this.scratch.updateMatrix();
      this.axonPulseMesh!.setMatrixAt(i, this.scratch.matrix);
      this.axonPulseMesh!.setColorAt(i, this.scratchColor
        .set(edge.weight < 0 ? '#4b9fc2' : '#d4f4f5')
        .multiplyScalar(0.35 + drive * 0.65));
    });

    this.coreMesh!.instanceMatrix.needsUpdate = true;
    this.coreMesh!.instanceColor!.needsUpdate = true;
    this.deathRings!.instanceMatrix.needsUpdate = true;
    this.deathRings!.instanceColor!.needsUpdate = true;
    this.deathRings!.visible = !ctx.reducedMotion && legacyFade > 0.001;
    this.deathRingMaterial!.opacity = 0.42 * (1 - focus * 0.85) * legacyFade;
    this.edgeLines!.geometry.getAttribute('color').needsUpdate = true;
    this.axonMesh!.instanceColor!.needsUpdate = true;
    this.axonPulseMesh!.instanceMatrix.needsUpdate = true;
    this.axonPulseMesh!.instanceColor!.needsUpdate = true;
    this.axonPulseMesh!.visible = !ctx.reducedMotion && reveal > 0.001;
    this.axonPulseMaterial!.opacity = 0.9 * reveal * (1 - focus * 0.85) * legacyFade;
    this.halo!.geometry.getAttribute('color').needsUpdate = true;
    const haloCut = 1 - smooth(focus * 2.2);
    // The halo points sit close to the camera during the layer close-up; gate them by phase too
    // so the additive sprite never blows out when the camera crosses the neuron plane.
    const haloPhase = 1 - smooth((t - (this.timeline.l72 - 0.4)) / 0.28);
    this.haloMaterial!.size = 0.14 * (0.25 + 0.75 * haloCut) * (1 - focus * 0.3) * (0.4 + 0.6 * haloPhase);
    this.haloMaterial!.opacity = 0.28 * reveal * haloCut * haloPhase * legacyFade;
    this.coreMaterial!.opacity = reveal * (1 - focus * 0.88) * corePhase * legacyFade;
    this.edgeMaterial!.opacity = 0.28 * reveal * (1 - focus * 0.85) * legacyFade;
    this.axonMaterial!.opacity = 0.18 * reveal * (1 - focus * 0.85) * legacyFade;
    this.axonMesh!.visible = reveal > 0.001;
    // Layer-aware edge pass: only the layer currently being read burns at full weight.
    const lead = Math.min(0.42, Math.max(0.18, this.timeline.beat * 0.72));
    let activeLayer = 0;
    while (activeLayer < this.layers.length - 1 && t + lead >= this.timeline.waves[activeLayer + 1]) activeLayer++;
    const range = this.edgeLayerRanges[activeLayer];
    if (range && this.layerEdgeLines) {
      this.layerEdgeLines.geometry.setDrawRange(range.start * 2, range.count * 2);
      this.layerEdgeMaterial!.opacity = 0.85 * reveal * (1 - focus * 0.9) * legacyFade;
      this.layerEdgeLines.visible = reveal > 0.001 && legacyFade > 0.001;
    }
    // A layer flatlines across its frame the moment its last neuron crosses z = 0.
    if (this.layerFlatlines) {
      let lit = 0;
      this.layerDeathTimes.forEach((death, layerIndex) => {
        const center = this.layerCenters[layerIndex];
        const frame = this.layerFrames[layerIndex];
        const half = frame ? frame.width * 0.5 : 1;
        this.layerFlatlinePositions!.set([
          center.x - half, center.y, center.z + 0.14,
          center.x + half, center.y, center.z + 0.14,
        ], layerIndex * 6);
        const age = t - death;
        if (!Number.isFinite(death) || age < 0 || age > 0.9) return;
        lit = Math.max(lit, Math.exp(-age * 5.5) * (1 - smooth(age / 0.9)));
      });
      this.layerFlatlineMaterial!.opacity = 0.85 * lit * legacyFade;
      this.layerFlatlines.visible = legacyFade > 0.001;
      this.layerFlatlines.geometry.getAttribute('position').needsUpdate = true;
    }
    this.networkRoot.position.y = ctx.reducedMotion ? 0 : Math.sin(t * 0.17) * 0.035 * reveal;
    return { active, inactive, dead };
  }
  private createAttention(): void {
    this.attentionMatrix = GPT2.attention['L11-H11'];
    const n = this.attentionMatrix.length;
    const cell = ATTENTION_CELL;
    const geometry = new THREE.BoxGeometry(cell * 0.76, cell * 0.76, 0.055);
    this.attentionMaterial = new THREE.MeshBasicMaterial({
      color: '#ffffff', transparent: true, opacity: 0.88, side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.attentionMesh = new THREE.InstancedMesh(geometry, this.attentionMaterial, n * n);
    this.attentionMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.attentionMesh.frustumCulled = false;
    for (let row = 0; row < n; row++) {
      for (let col = 0; col < n; col++) {
        const index = row * n + col;
        const weight = this.attentionMatrix[row][col];
        const relief = 0.24 + Math.pow(clamp(weight), 0.58) * 1.6;
        this.scratch.position.set(
          (col - (n - 1) * 0.5) * cell,
          ((n - 1) * 0.5 - row) * cell,
          -0.08 + weight * 0.5,
        );
        this.scratch.rotation.set(0, 0, 0);
        this.scratch.scale.set(1, 1, relief);
        this.scratch.updateMatrix();
        this.attentionMesh.setMatrixAt(index, this.scratch.matrix);
        this.attentionMesh.setColorAt(index, new THREE.Color(COLD.dead));
      }
    }
    this.attentionRoot.add(this.attentionMesh);

    // Strongest real attention weights rise above the wall as warm prisms.
    const candidates: Array<{ row: number; col: number; weight: number }> = [];
    for (let row = 0; row < n; row++) {
      for (let col = 0; col < n; col++) {
        const weight = this.attentionMatrix[row][col];
        if (weight <= 0) continue;
        candidates.push({ row, col, weight });
      }
    }
    candidates.sort((a, b) => b.weight - a.weight || a.row - b.row || a.col - b.col);
    // Keep the sparse top weights but cap per row/column so one token cannot
    // stack a solid bar of prisms over the axis labels.
    const rowUse = new Array<number>(n).fill(0);
    const colUse = new Array<number>(n).fill(0);
    const selected: Array<{ row: number; col: number; weight: number }> = [];
    for (const candidate of candidates) {
      if (selected.length >= 64) break;
      if (rowUse[candidate.row] >= 3 || colUse[candidate.col] >= 3) continue;
      rowUse[candidate.row]++;
      colUse[candidate.col]++;
      selected.push(candidate);
    }
    this.attentionTopCells = selected;
    this.attentionTopMaterial = new THREE.MeshBasicMaterial({
      color: '#ffd79a', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.attentionTop = new THREE.InstancedMesh(
      new THREE.BoxGeometry(cell * 0.42, cell * 0.42, 0.2),
      this.attentionTopMaterial,
      Math.max(1, this.attentionTopCells.length),
    );
    this.attentionTop.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.attentionTop.frustumCulled = false;
    this.attentionTop.renderOrder = 8;
    this.attentionRoot.add(this.attentionTop);
    this.attentionDiagonalMaterial = new THREE.LineBasicMaterial({
      color: '#ffd79a', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.attentionDiagonal = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(-(n - 1) * 0.5 * cell, (n - 1) * 0.5 * cell, 0.2),
        new THREE.Vector3((n - 1) * 0.5 * cell, -(n - 1) * 0.5 * cell, 0.2),
      ]),
      this.attentionDiagonalMaterial,
    );
    this.attentionDiagonal.renderOrder = 7;
    this.attentionRoot.add(this.attentionDiagonal);
    const half = n * cell * 0.5;
    this.attentionScanPositions = new Float32Array(12);
    const scanGeometry = new THREE.BufferGeometry();
    scanGeometry.setAttribute(
      'position',
      new THREE.BufferAttribute(this.attentionScanPositions, 3).setUsage(THREE.DynamicDrawUsage),
    );
    this.attentionScanMaterial = new THREE.LineBasicMaterial({
      color: '#c8f4f6', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.attentionScan = new THREE.LineSegments(scanGeometry, this.attentionScanMaterial);
    this.attentionScan.frustumCulled = false;
    this.attentionScan.renderOrder = 6;
    this.attentionRoot.add(this.attentionScan);
    const attentionBox = new THREE.BoxGeometry(half * 2, half * 2, 0.2);
    this.attentionRoot.add(new THREE.LineSegments(
      new THREE.EdgesGeometry(attentionBox),
      new THREE.LineBasicMaterial({
        color: '#4d8296', transparent: true, opacity: 0.5,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }),
    ));
    attentionBox.dispose();
    const title = this.textSprite('GPT-2 · L11 / H11 · 59 × 59', 1.65, '#a9d5de');
    title.position.set(0, half + 0.22, 0.12);
    this.attentionRoot.add(title);
    const query = this.textSprite('QUERY q ↓', 0.72, '#7fa5b3');
    query.position.set(-half - 0.46, 0, 0.12);
    this.attentionRoot.add(query);
    const key = this.textSprite('KEY k →', 0.72, '#7fa5b3');
    key.position.set(0, -half - 0.2, 0.12);
    this.attentionRoot.add(key);
    // Axis labels must stay legible over the raised top-k prisms.
    [title, query, key].forEach(sprite => {
      sprite.renderOrder = 10;
      sprite.material.depthTest = false;
    });
    this.attentionRoot.position.set(0, 0.7, -7.15);
    this.attentionAnchor.copy(this.attentionRoot.position);
  }

  private updateAttention(t: number, ctx: SceneContext): void {
    const legacyFade = 1 - smooth((t - this.timeline.l74) / 0.5);
    this.attentionRoot.visible = t >= this.timeline.l72 - 0.08 && t < this.timeline.trap76;
    if (!this.attentionRoot.visible) return;
    const n = this.attentionMatrix.length;
    const collapse = smooth((t - this.timeline.exec73) / Math.max(0.001, this.timeline.trap76 - this.timeline.exec73));
    const motion = ctx.reducedMotion ? 0 : 1;
    for (let row = 0; row < n; row++) {
      const rowGate = 1 - smooth((collapse * 1.12 - row / (n - 1)) / 0.12);
      for (let col = 0; col < n; col++) {
        const weight = this.attentionMatrix[row][col];
        const value = Math.pow(clamp(weight * rowGate), 0.58);
        this.scratchColor.setRGB(
          0.015 + value * 0.49,
          0.035 + value * 0.82,
          0.055 + value * 0.9,
        );
        this.attentionMesh!.setColorAt(row * n + col, this.scratchColor);
        // Relief follows the real attention weight; a slow wave keeps the wall alive.
        this.scratch.position.set(
          (col - (n - 1) * 0.5) * ATTENTION_CELL,
          ((n - 1) * 0.5 - row) * ATTENTION_CELL,
          -0.08 + weight * 0.5
            + motion * Math.sin(t * 1.15 + row * 0.21 + col * 0.13) * 0.03 * (0.2 + value),
        );
        this.scratch.rotation.set(0, 0, 0);
        this.scratch.scale.set(1, 1, 0.24 + value * 1.6);
        this.scratch.updateMatrix();
        this.attentionMesh!.setMatrixAt(row * n + col, this.scratch.matrix);
      }
    }
    this.attentionMesh!.instanceColor!.needsUpdate = true;
    this.attentionMesh!.instanceMatrix.needsUpdate = true;
    const fallFade = smooth((t - this.timeline.l74) / Math.max(0.001, this.timeline.exec75 - this.timeline.l74));
    this.attentionMaterial!.opacity = 0.88 * (1 - fallFade * 0.72) * legacyFade;
    const visibility = smooth((t - this.timeline.l72 + 0.1) / 0.25) * (1 - fallFade) * legacyFade;
    const phase = ((t - this.timeline.l72) * 0.72 % 1 + 1) % 1;
    const row = Math.min(n - 1, Math.floor(phase * n));
    const col = Math.min(row, Math.floor(phase * (row + 1)));
    const scanLabel = `${row}:${col}`;
    if (scanLabel !== this.attentionScanLabel) {
      this.attentionScanLabel = scanLabel;
      this.attentionNote!.textContent = [
        'REAL GPT-2 SMALL / L11-H11',
        `QUERY q${row} · ${this.attentionTokenLabel(row)} ↓`,
        `KEY k${col} · ${this.attentionTokenLabel(col)} →`,
        `A[q${row},k${col}] = ${this.attentionMatrix[row][col].toFixed(4)}`,
        '59 × 59 CAUSAL · k ≤ q · FUTURE = 0',
      ].join('\n');
    }
    const cell = ATTENTION_CELL;
    const half = n * cell * 0.5;
    const scanX = (col - (n - 1) * 0.5) * cell;
    const scanY = ((n - 1) * 0.5 - row) * cell;
    this.attentionScanPositions!.set([
      -half, scanY, 0.12, half, scanY, 0.12,
      scanX, -half, 0.12, scanX, scanY, 0.12,
    ]);
    this.attentionScan!.geometry.getAttribute('position').needsUpdate = true;
    this.attentionScanMaterial!.opacity = 0.36 * visibility;
    this.attentionScan!.visible = !ctx.reducedMotion && visibility > 0.001;
    if (this.attentionTop) {
      for (let i = 0; i < this.attentionTopCells.length; i++) {
        const { row: topRow, col: topCol, weight: topWeight } = this.attentionTopCells[i];
        const rowGate = 1 - smooth((collapse * 1.12 - topRow / (n - 1)) / 0.12);
        const value = Math.pow(clamp(topWeight * rowGate), 0.58);
        this.scratch.position.set(
          (topCol - (n - 1) * 0.5) * ATTENTION_CELL,
          ((n - 1) * 0.5 - topRow) * ATTENTION_CELL,
          -0.02 + topWeight * 0.56 + 0.1 + motion * Math.sin(t * 1.9 + i * 0.37) * 0.035,
        );
        this.scratch.rotation.set(0, 0, 0);
        this.scratch.scale.set(1, 1, 0.45 + value * 2.3);
        this.scratch.updateMatrix();
        this.attentionTop.setMatrixAt(i, this.scratch.matrix);
      }
      this.attentionTop.instanceMatrix.needsUpdate = true;
      this.attentionTopMaterial!.opacity = 0.7 * visibility;
      this.attentionTop.visible = visibility > 0.001;
    }
    if (this.attentionDiagonal) {
      this.attentionDiagonalMaterial!.opacity = 0.42 * visibility;
      this.attentionDiagonal.visible = visibility > 0.001;
    }
    this.attentionRoot.rotation.y = -0.055 + Math.sin(t * 0.13) * 0.018 * motion;
    this.attentionRoot.position.y = 0.7 + Math.sin(t * 0.21) * 0.035 * motion;
  }

  private createReward(): void {
    const axisPoints = [
      new THREE.Vector3(-1.7, 0, 0), new THREE.Vector3(1.7, 0, 0),
      new THREE.Vector3(-1.7, 0, 0), new THREE.Vector3(-1.7, 1.15, 0),
      new THREE.Vector3(-1.7, 0, 0), new THREE.Vector3(-1.7, -1.05, 0),
      new THREE.Vector3(-1.7, 0, -0.58), new THREE.Vector3(-1.7, 0, 0.58),
    ];
    this.rewardRoot.add(new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints(axisPoints),
      new THREE.LineBasicMaterial({ color: '#31586a', transparent: true, opacity: 0.7 }),
    ));
    const surfacePositions = new Float32Array(REWARD_SURFACE_COLUMNS * REWARD_SURFACE_ROWS * 3);
    const surfaceIndices: number[] = [];
    for (let row = 0; row < REWARD_SURFACE_ROWS - 1; row++) {
      for (let col = 0; col < REWARD_SURFACE_COLUMNS - 1; col++) {
        const a = row * REWARD_SURFACE_COLUMNS + col;
        const b = a + 1;
        const c = a + REWARD_SURFACE_COLUMNS;
        const d = c + 1;
        surfaceIndices.push(a, c, b, b, c, d);
      }
    }
    const surfaceGeometry = new THREE.BufferGeometry();
    surfaceGeometry.setAttribute(
      'position',
      new THREE.BufferAttribute(surfacePositions, 3).setUsage(THREE.DynamicDrawUsage),
    );
    surfaceGeometry.setIndex(surfaceIndices);
    this.rewardSurfaceMaterial = new THREE.MeshBasicMaterial({
      color: '#2b6685', transparent: true, opacity: 0.16, side: THREE.DoubleSide,
      depthWrite: false, blending: THREE.AdditiveBlending,
    });
    this.rewardSurface = new THREE.Mesh(surfaceGeometry, this.rewardSurfaceMaterial);
    this.rewardSurface.frustumCulled = false;
    this.rewardRoot.add(this.rewardSurface);
    this.rewardPositions = new Float32Array(112 * 3);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(this.rewardPositions, 3).setUsage(THREE.DynamicDrawUsage));
    this.rewardMaterial = new THREE.LineBasicMaterial({
      color: '#8bd4e1', transparent: true, opacity: 0.9,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.rewardLine = new THREE.Line(geometry, this.rewardMaterial);
    this.rewardLine.frustumCulled = false;
    this.rewardRoot.add(this.rewardLine);

    this.rewardBasePositions = new Float32Array(112 * 3);
    const baseGeometry = new THREE.BufferGeometry();
    baseGeometry.setAttribute(
      'position',
      new THREE.BufferAttribute(this.rewardBasePositions, 3).setUsage(THREE.DynamicDrawUsage),
    );
    this.rewardBaseMaterial = new THREE.LineBasicMaterial({
      color: '#b9edf2', transparent: true, opacity: 0.42,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.rewardBaseLine = new THREE.Line(baseGeometry, this.rewardBaseMaterial);
    this.rewardBaseLine.frustumCulled = false;
    this.rewardRoot.add(this.rewardBaseLine);

    this.rewardPenaltyPositions = new Float32Array(112 * 3);
    const penaltyGeometry = new THREE.BufferGeometry();
    penaltyGeometry.setAttribute(
      'position',
      new THREE.BufferAttribute(this.rewardPenaltyPositions, 3).setUsage(THREE.DynamicDrawUsage),
    );
    this.rewardPenaltyMaterial = new THREE.LineBasicMaterial({
      color: '#4b9fc2', transparent: true, opacity: 0.58,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.rewardPenaltyLine = new THREE.Line(penaltyGeometry, this.rewardPenaltyMaterial);
    this.rewardPenaltyLine.frustumCulled = false;
    this.rewardRoot.add(this.rewardPenaltyLine);

    // Shaded β·KL penalty area between the task reward and the collapsed objective.
    this.rewardAreaPositions = new Float32Array(112 * 2 * 3);
    const areaIndices: number[] = [];
    for (let i = 0; i < 111; i++) {
      const a = i * 2;
      const b = a + 1;
      const c = a + 2;
      const d = a + 3;
      areaIndices.push(a, c, b, b, c, d);
    }
    const areaGeometry = new THREE.BufferGeometry();
    areaGeometry.setAttribute(
      'position',
      new THREE.BufferAttribute(this.rewardAreaPositions, 3).setUsage(THREE.DynamicDrawUsage),
    );
    areaGeometry.setIndex(areaIndices);
    this.rewardAreaMaterial = new THREE.MeshBasicMaterial({
      color: '#4b9fc2', transparent: true, opacity: 0.1, side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.rewardArea = new THREE.Mesh(areaGeometry, this.rewardAreaMaterial);
    this.rewardArea.frustumCulled = false;
    this.rewardRoot.add(this.rewardArea);
    this.rewardGuidePositions = new Float32Array(6);
    const guideGeometry = new THREE.BufferGeometry();
    guideGeometry.setAttribute(
      'position',
      new THREE.BufferAttribute(this.rewardGuidePositions, 3).setUsage(THREE.DynamicDrawUsage),
    );
    this.rewardGuideMaterial = new THREE.LineBasicMaterial({
      color: '#d4f4f5', transparent: true, opacity: 0.32,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.rewardGuide = new THREE.Line(guideGeometry, this.rewardGuideMaterial);
    this.rewardGuide.frustumCulled = false;
    this.rewardRoot.add(this.rewardGuide);

    this.rewardMarker = new THREE.Mesh(
      new THREE.SphereGeometry(0.055, 12, 8),
      new THREE.MeshBasicMaterial({ color: '#d4f4f5' }),
    );
    this.rewardRoot.add(this.rewardMarker);
    this.rewardTracerPositions = new Float32Array(REWARD_TRACER_POINTS * 3);
    const tracerGeometry = new THREE.BufferGeometry();
    tracerGeometry.setAttribute(
      'position',
      new THREE.BufferAttribute(this.rewardTracerPositions, 3).setUsage(THREE.DynamicDrawUsage),
    );
    this.rewardTracerMaterial = new THREE.LineBasicMaterial({
      color: '#d4f4f5', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.rewardTracer = new THREE.Line(tracerGeometry, this.rewardTracerMaterial);
    this.rewardTracer.frustumCulled = false;
    this.rewardTracer.renderOrder = 5;
    this.rewardRoot.add(this.rewardTracer);
    const title = this.textSprite('J = R − βx / RLHF', 1.42, '#87b4c1');
    title.position.set(0, 1.42, 0);
    this.rewardRoot.add(title);
    const task = this.textSprite('R(x) / TASK', 1.02, '#9fc4cf');
    task.position.set(-1.32, 1.08, 0.03);
    this.rewardRoot.add(task);
    const penalty = this.textSprite('−βx / KL COST', 1.18, '#618fa2');
    penalty.position.set(0.3, -0.62, 0.03);
    this.rewardRoot.add(penalty);
    const beta = this.textSprite('β = 0.18', 0.58, '#587e8d');
    beta.position.set(-1.28, 1.34, 0);
    this.rewardRoot.add(beta);
    this.rewardRoot.position.set(5.15, 1.45, -2.6);
    this.rewardAnchor.copy(this.rewardRoot.position);
    this.rewardRoot.rotation.y = -0.2;
  }

  private updateReward(t: number, ctx: SceneContext): void {
    const legacyFade = 1 - smooth((t - this.timeline.l74) / 0.5);
    this.rewardRoot.visible = t >= this.timeline.exec73 - 0.12 && t < this.timeline.trap76;
    const collapseSpan = Math.max(0.001, this.timeline.trap76 - this.timeline.exec73);
    const collapse = smooth((t - this.timeline.exec73) / collapseSpan);
    const reward = (x: number) => 1.45 * (1 - Math.exp(-2.8 * x)) - 0.18 * x;
    const taskReward = (x: number) => 1.45 * (1 - Math.exp(-2.8 * x));
    const klPenalty = (x: number) => 0.18 * x;
    for (let i = 0; i < 112; i++) {
      const x = i / 111 * 1.5;
      const offset = i * 3;
      const plotX = -1.7 + x / 1.5 * 3.4;
      this.rewardPositions![offset] = plotX;
      this.rewardPositions![offset + 1] = (reward(x) - collapse * 0.92) * 0.72 - 0.12;
      this.rewardPositions![offset + 2] = 0;
      this.rewardBasePositions![offset] = plotX;
      this.rewardBasePositions![offset + 1] = (taskReward(x) - collapse * 0.92) * 0.72 - 0.12;
      this.rewardBasePositions![offset + 2] = 0.01;
      this.rewardPenaltyPositions![offset] = plotX;
      this.rewardPenaltyPositions![offset + 1] = (-klPenalty(x) - collapse * 0.92) * 0.72 - 0.12;
      this.rewardPenaltyPositions![offset + 2] = 0.02;
      const areaOffset = i * 6;
      this.rewardAreaPositions![areaOffset] = plotX;
      this.rewardAreaPositions![areaOffset + 1] = (reward(x) - collapse * 0.92) * 0.72 - 0.12;
      this.rewardAreaPositions![areaOffset + 2] = 0.008;
      this.rewardAreaPositions![areaOffset + 3] = plotX;
      this.rewardAreaPositions![areaOffset + 4] = (taskReward(x) - collapse * 0.92) * 0.72 - 0.12;
      this.rewardAreaPositions![areaOffset + 5] = 0.008;
    }
    this.rewardLine!.geometry.getAttribute('position').needsUpdate = true;
    this.rewardBaseLine!.geometry.getAttribute('position').needsUpdate = true;
    this.rewardPenaltyLine!.geometry.getAttribute('position').needsUpdate = true;
    this.rewardArea!.geometry.getAttribute('position').needsUpdate = true;
    const surfaceAttribute = this.rewardSurface!.geometry.getAttribute('position') as THREE.BufferAttribute;
    const surfacePositions = surfaceAttribute.array as Float32Array;
    for (let row = 0; row < REWARD_SURFACE_ROWS; row++) {
      const depth = (row / (REWARD_SURFACE_ROWS - 1) - 0.5) * 0.72;
      for (let col = 0; col < REWARD_SURFACE_COLUMNS; col++) {
        const u = col / (REWARD_SURFACE_COLUMNS - 1);
        const x = u * 1.5;
        const twist = depth / 0.36 * Math.sin(u * TAU) * 0.07;
        const offset = (row * REWARD_SURFACE_COLUMNS + col) * 3;
        surfacePositions[offset] = -1.7 + u * 3.4;
        surfacePositions[offset + 1] = (reward(x) - collapse * 0.92) * 0.72 - 0.12 + twist;
        surfacePositions[offset + 2] = depth * (1 + Math.sin(u * Math.PI) * 0.1);
      }
    }
    surfaceAttribute.needsUpdate = true;
    const optimum = -Math.log(0.18 / (1.45 * 2.8)) / 2.8;
    this.rewardMarker!.position.set(
      -1.7 + optimum / 1.5 * 3.4,
      (reward(optimum) - collapse * 0.92) * 0.72 - 0.12,
      0.02,
    );
    const tracerX = -1.7 + optimum / 1.5 * 3.4;
    const optimumY = (reward(optimum) - collapse * 0.92) * 0.72 - 0.12;
    this.rewardGuidePositions!.set([tracerX, -0.95, 0.03, tracerX, optimumY, 0.03]);
    this.rewardGuide!.geometry.getAttribute('position').needsUpdate = true;
    for (let i = 0; i < REWARD_TRACER_POINTS; i++) {
      const sampleT = t - (1 - i / (REWARD_TRACER_POINTS - 1)) * 0.42;
      const sampleCollapse = smooth((sampleT - this.timeline.exec73) / collapseSpan);
      this.rewardTracerPositions!.set([
        tracerX,
        (reward(optimum) - sampleCollapse * 0.92) * 0.72 - 0.12,
        0.025,
      ], i * 3);
    }
    this.rewardTracer!.geometry.getAttribute('position').needsUpdate = true;
    const fallFade = smooth((t - this.timeline.l74) / Math.max(0.001, this.timeline.exec75 - this.timeline.l74));
    const rewardFade = (1 - fallFade * 0.62) * legacyFade;
    this.rewardMaterial!.opacity = 0.9 * rewardFade;
    this.rewardBaseMaterial!.opacity = 0.42 * rewardFade;
    this.rewardPenaltyMaterial!.opacity = 0.58 * rewardFade;
    this.rewardSurfaceMaterial!.opacity = 0.16 * rewardFade;
    this.rewardAreaMaterial!.opacity = 0.12 * rewardFade;
    this.rewardGuideMaterial!.opacity = 0.32 * rewardFade;
    this.rewardTracerMaterial!.opacity = ctx.reducedMotion
      ? 0
      : 0.52 * smooth((t - this.timeline.exec73) / 0.16) * rewardFade;
    const taskAtOptimum = taskReward(optimum);
    const klAtOptimum = klPenalty(optimum);
    const readoutKey = `${optimum.toFixed(3)}:${taskAtOptimum.toFixed(3)}:${klAtOptimum.toFixed(3)}:${collapse.toFixed(2)}`;
    if (readoutKey !== this.rewardReadoutKey) {
      this.rewardReadoutKey = readoutKey;
      this.rewardNote!.textContent = [
        'REWARD / KL DECOMPOSITION',
        `x* ${optimum.toFixed(3)} · β 0.18`,
        `TASK R     +${taskAtOptimum.toFixed(3)}`,
        `KL COST    −${klAtOptimum.toFixed(3)}`,
        `J = R−βx   +${(taskAtOptimum - klAtOptimum).toFixed(3)}`,
      ].join('\n');
    }
    this.rewardNote!.style.opacity = String(
      smooth((t - this.timeline.exec73 + 0.12) / 0.24) * (1 - fallFade * 0.88) * legacyFade,
    );
    this.rewardRoot.rotation.z = Math.sin(t * 0.11) * 0.012 * (ctx.reducedMotion ? 0 : 1);
  }
  private createRelics(): void {
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(44, 34),
      new THREE.MeshStandardMaterial({
        color: '#02070c', roughness: 0.34, metalness: 0.58,
        emissive: '#02090f', emissiveIntensity: 0.45,
      }),
    );
    floor.rotation.x = -Math.PI * 0.5;
    floor.position.y = FLOOR_Y;
    this.relicRoot.add(floor);
    this.depthGrid = new DepthGrid(this.scene, 42, '#244b5e', FLOOR_Y + 0.014);
    this.relicRoot.add(this.depthGrid.mesh);
    this.depthGrid.setOpacity(0.62);

    this.flashTexture = this.canvasTexture(128, 128, context => {
      const gradient = context.createRadialGradient(64, 64, 0, 64, 64, 64);
      gradient.addColorStop(0, 'rgba(255,255,255,1)');
      gradient.addColorStop(0.22, 'rgba(255,236,196,.72)');
      gradient.addColorStop(0.55, 'rgba(150,230,240,.18)');
      gradient.addColorStop(1, 'rgba(2,6,11,0)');
      context.fillStyle = gradient;
      context.fillRect(0, 0, 128, 128);
    });

    this.addRelic('S01 / FIVE PLATONIC SOLIDS', this.makePlatonicRelic(),
      this.timeline.l74, this.timeline.trap76, -7.1, 2.2, [0.11, -0.16, 0.08]);
    this.addRelic('S02 / THREE-ARM SPIRAL', this.makeSpiralRelic(),
      lerp(this.timeline.l74, this.timeline.exec75, 0.18), this.timeline.trap76,
      -4.9, -4.2, [0.08, 0.2, -0.12]);
    this.addRelic('S03 / UNIT CIRCLE', this.makeCircleRelic(),
      lerp(this.timeline.l74, this.timeline.exec75, 0.42), this.timeline.trap76,
      6.9, 1.8, [-0.12, 0.18, 0.1]);
    this.addRelic('S04 / SIX-BLADE APERTURE', this.makeStarRelic(),
      lerp(this.timeline.l74, this.timeline.exec75, 0.66), this.timeline.trap76,
      4.9, -4.6, [0.16, -0.12, -0.09]);
    this.addRelic('S05 / GPT-2 TOKEN RING', this.makeTokenRelic(),
      this.timeline.exec75, this.timeline.trap77, 0, 5.1, [0.06, 0.14, 0.2]);
    this.addRelic('S05 / FFT SPECTRUM CITY', this.makeCityRelic(),
      this.timeline.l74, this.timeline.trap76, 0, 0.4, [0.025, -0.035, 0.018]);
    this.addRelic('S02+S11 / LATTICE', this.makeLatticeRelic(),
      this.timeline.l74, this.timeline.trap76, 7.2, -4.1, [0.09, -0.17, 0.07]);
    this.impactTimes = [...new Set(this.relics.map(relic => Math.round(relic.impact * 1e4) / 1e4))]
      .sort((a, b) => a - b);
    this.fallOrder = [...this.relics].sort((a, b) => a.release - b.release || a.impact - b.impact);
    this.fallCity = this.relics.find(relic => relic.name.includes('CITY'));
    this.fallToken = this.relics.find(relic => relic.name.includes('TOKEN'));
    const l74 = this.timeline.l74;
    this.fallShots = [
      l74,
      l74 + 0.68,
      l74 + 1.48,
      l74 + 2.33,
      Math.max(l74 + 2.4, this.timeline.trap76 - 0.12),
      this.timeline.trap76 + 0.78,
      this.timeline.trap77 - 0.15,
      this.timeline.trap77 + 0.65,
      this.timeline.end,
    ];
  }

  private createFallMotion(): void {
    const trailVertices = this.relics.length * TRAIL_TRACKS * TRAIL_SEGMENTS * 2;
    const trailPositions = new Float32Array(trailVertices * 3);
    this.fallTrailColors = new Float32Array(trailVertices * 3);
    const trailGeometry = new THREE.BufferGeometry();
    trailGeometry.setAttribute(
      'position',
      new THREE.BufferAttribute(trailPositions, 3).setUsage(THREE.DynamicDrawUsage),
    );
    trailGeometry.setAttribute(
      'color',
      new THREE.BufferAttribute(this.fallTrailColors, 3).setUsage(THREE.DynamicDrawUsage),
    );
    this.fallTrails = new THREE.LineSegments(trailGeometry, new THREE.LineBasicMaterial({
      color: '#ffffff', vertexColors: true, transparent: true, opacity: 0.55,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    this.fallTrails.frustumCulled = false;
    this.relicRoot.add(this.fallTrails);

    this.fallBeamPositions = new Float32Array(this.relics.length * 6);
    this.fallBeamColors = new Float32Array(this.relics.length * 6);
    const beamGeometry = new THREE.BufferGeometry();
    beamGeometry.setAttribute(
      'position',
      new THREE.BufferAttribute(this.fallBeamPositions, 3).setUsage(THREE.DynamicDrawUsage),
    );
    beamGeometry.setAttribute(
      'color',
      new THREE.BufferAttribute(this.fallBeamColors, 3).setUsage(THREE.DynamicDrawUsage),
    );
    this.fallBeams = new THREE.LineSegments(beamGeometry, new THREE.LineBasicMaterial({
      color: '#ffffff', vertexColors: true, transparent: true, opacity: 0.36,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    this.fallBeams.frustumCulled = false;
    this.fallBeams.visible = false;
    this.relicRoot.add(this.fallBeams);

    const dustCount = this.relics.length * DUST_PER_RELIC;
    this.impactDustPositions = new Float32Array(dustCount * 3);
    this.impactDustColors = new Float32Array(dustCount * 3);
    this.impactDustSeeds = new Float32Array(dustCount * 4);
    const rng = mulberry32(0x13fa11);
    for (let i = 0; i < dustCount; i++) {
      this.impactDustSeeds.set([rng() * TAU, 0.35 + rng() * 0.85, 0.45 + rng() * 0.8, rng()], i * 4);
    }
    const dustGeometry = new THREE.BufferGeometry();
    dustGeometry.setAttribute(
      'position',
      new THREE.BufferAttribute(this.impactDustPositions, 3).setUsage(THREE.DynamicDrawUsage),
    );
    dustGeometry.setAttribute(
      'color',
      new THREE.BufferAttribute(this.impactDustColors, 3).setUsage(THREE.DynamicDrawUsage),
    );
    const dustTexture = this.canvasTexture(32, 32, context => {
      const gradient = context.createRadialGradient(16, 16, 0, 16, 16, 16);
      gradient.addColorStop(0, 'rgba(255,255,255,.9)');
      gradient.addColorStop(0.35, 'rgba(255,255,255,.3)');
      gradient.addColorStop(1, 'rgba(255,255,255,0)');
      context.fillStyle = gradient;
      context.fillRect(0, 0, 32, 32);
    });
    this.impactDust = new THREE.Points(dustGeometry, new THREE.PointsMaterial({
      color: '#ffffff', map: dustTexture, vertexColors: true, size: 0.11,
      transparent: true, opacity: 0.58, blending: THREE.AdditiveBlending,
      depthWrite: false, sizeAttenuation: true,
    }));
    this.impactDust.frustumCulled = false;
    this.impactDust.renderOrder = 4;
    this.relicRoot.add(this.impactDust);

    const sparkCount = this.relics.length * 14;
    this.impactSparkPositions = new Float32Array(sparkCount * 2 * 3);
    this.impactSparkColors = new Float32Array(sparkCount * 2 * 3);
    this.impactSparkSeeds = new Float32Array(sparkCount * 4);
    const sparkGeometry = new THREE.BufferGeometry();
    sparkGeometry.setAttribute(
      'position',
      new THREE.BufferAttribute(this.impactSparkPositions, 3).setUsage(THREE.DynamicDrawUsage),
    );
    sparkGeometry.setAttribute(
      'color',
      new THREE.BufferAttribute(this.impactSparkColors, 3).setUsage(THREE.DynamicDrawUsage),
    );
    const sparkRng = mulberry32(0x13fa12);
    for (let i = 0; i < sparkCount; i++) {
      this.impactSparkSeeds.set([
        sparkRng() * TAU, 0.8 + sparkRng() * 2.6, 0.9 + sparkRng() * 2.4, sparkRng(),
      ], i * 4);
    }
    const sparkMaterial = new THREE.LineBasicMaterial({
      color: '#ffffff', vertexColors: true, transparent: true, opacity: 0.9,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.impactSparks = new THREE.LineSegments(sparkGeometry, sparkMaterial);
    this.impactSparks.frustumCulled = false;
    this.impactSparks.renderOrder = 6;
    this.relicRoot.add(this.impactSparks);
  }

  private addRelic(
    name: string,
    group: THREE.Group,
    release: number,
    impact: number,
    x: number,
    z: number,
    spin: [number, number, number],
  ): void {
    const safeRelease = Math.min(release, impact - 0.02);
    const hc = 0.5 * GRAVITY * Math.pow(impact - safeRelease, 2);
    group.name = name;
    group.position.set(x, FLOOR_Y + hc, z);
    const ringMaterial = new THREE.LineBasicMaterial({
      color: '#7acbdc', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    const ring = new THREE.Line(new THREE.BufferGeometry().setFromPoints(circlePoints(1, 96, 0)), ringMaterial);
    ring.rotation.x = -Math.PI * 0.5;
    ring.position.set(x, FLOOR_Y + 0.025, z);
    ring.scale.setScalar(0.01);
    const echoRingMaterial = new THREE.LineBasicMaterial({
      color: '#b9edf2', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    const echoRing = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(circlePoints(1, 64, 0)),
      echoRingMaterial,
    );
    echoRing.rotation.x = -Math.PI * 0.5;
    echoRing.position.set(x, FLOOR_Y + 0.027, z);
    echoRing.scale.setScalar(0.01);
    const scarMaterial = new THREE.LineBasicMaterial({
      color: '#4b9fc2', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    const scar = new THREE.Line(new THREE.BufferGeometry().setFromPoints(circlePoints(1, 96, 0)), scarMaterial);
    scar.rotation.x = -Math.PI * 0.5;
    scar.position.set(x, FLOOR_Y + 0.024, z);
    scar.scale.setScalar(0.01);
    this.relicRoot.add(group, ring, echoRing, scar);
    const warm = name.includes('CITY');
    const flashMaterial = new THREE.SpriteMaterial({
      map: this.flashTexture, color: warm ? '#ffcf8a' : '#bfeef5',
      transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false,
    });
    const flash = new THREE.Sprite(flashMaterial);
    flash.position.set(x, FLOOR_Y + 0.16, z);
    flash.scale.set(1.6, 1.6, 1);
    this.relicRoot.add(flash);
    const shockMaterial = new THREE.MeshBasicMaterial({
      color: warm ? '#ffcf8a' : '#9fe8f0', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
    });
    const shock = new THREE.Mesh(new THREE.RingGeometry(0.42, 1, 72), shockMaterial);
    shock.rotation.x = -Math.PI * 0.5;
    shock.position.set(x, FLOOR_Y + 0.021, z);
    shock.scale.setScalar(0.01);
    shock.visible = false;
    this.relicRoot.add(shock);
    this.relics.push({
      name, group, release: safeRelease, impact, hc,
      spin: new THREE.Vector3(...spin),
      baseRotation: group.rotation.clone(),
      ring, ringMaterial, echoRing, echoRingMaterial, scar, scarMaterial, flash, flashMaterial,
      shock, shockMaterial,
    });
  }

  private makePlatonicRelic(): THREE.Group {
    const group = new THREE.Group();
    const geometries = [
      new THREE.TetrahedronGeometry(0.46),
      new THREE.BoxGeometry(0.62, 0.62, 0.62),
      new THREE.OctahedronGeometry(0.48),
      new THREE.DodecahedronGeometry(0.43),
      new THREE.IcosahedronGeometry(0.46),
    ];
    const surface = new THREE.MeshBasicMaterial({
      color: '#07131d', transparent: true, opacity: 0.76, side: THREE.DoubleSide,
    });
    const edges = new THREE.LineBasicMaterial({
      color: '#79bdce', transparent: true, opacity: 0.82,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    geometries.forEach((geometry, i) => {
      const mesh = new THREE.Mesh(geometry, surface);
      mesh.position.set((i - 2) * 0.66, Math.sin(i * 1.7) * 0.18, (i % 2) * 0.16);
      mesh.rotation.set(i * 0.31, i * 0.47, i * 0.19);
      const wire = new THREE.LineSegments(new THREE.EdgesGeometry(geometry), edges);
      wire.position.copy(mesh.position);
      wire.rotation.copy(mesh.rotation);
      group.add(mesh, wire);
    });
    return group;
  }

  private makeSpiralRelic(): THREE.Group {
    const group = new THREE.Group();
    const material = new THREE.LineBasicMaterial({
      color: '#6fc4d8', transparent: true, opacity: 0.76,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    for (let arm = 0; arm < 3; arm++) {
      const points: THREE.Vector3[] = [];
      for (let i = 0; i <= 150; i++) {
        const theta = i / 150 * Math.PI * 4.6 + arm * TAU / 3;
        const radius = 0.055 * Math.exp(0.19 * theta);
        points.push(new THREE.Vector3(Math.cos(theta) * radius, Math.sin(theta) * radius, Math.sin(theta * 0.5) * 0.08));
      }
      group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(points), material));
    }
    const rng = mulberry32(0x51a1);
    const positions = new Float32Array(180 * 3);
    for (let i = 0; i < 180; i++) {
      const theta = rng() * Math.PI * 4.6 + Math.floor(rng() * 3) * TAU / 3;
      const radius = 0.055 * Math.exp(0.19 * theta) * (0.88 + rng() * 0.22);
      positions.set([Math.cos(theta) * radius, Math.sin(theta) * radius, (rng() - 0.5) * 0.18], i * 3);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    group.add(new THREE.Points(geometry, new THREE.PointsMaterial({
      color: '#b1e4eb', size: 0.035, transparent: true, opacity: 0.72,
      blending: THREE.AdditiveBlending, depthWrite: false,
    })));
    return group;
  }

  private makeCircleRelic(): THREE.Group {
    const group = new THREE.Group();
    group.add(line(circlePoints(1.04, 160, 0.02), '#a7dbe4', 0.9));
    group.add(line([
      new THREE.Vector3(-1.25, 0, 0), new THREE.Vector3(1.25, 0, 0),
    ], '#416f82', 0.7));
    group.add(line([
      new THREE.Vector3(0, -1.25, 0), new THREE.Vector3(0, 1.25, 0),
    ], '#416f82', 0.7));
    const plane = new THREE.Mesh(
      new THREE.PlaneGeometry(2.08, 2.08),
      new THREE.MeshBasicMaterial({
        color: '#2b6685', transparent: true, opacity: 0.1, side: THREE.DoubleSide, depthWrite: false,
      }),
    );
    group.add(plane);
    const point = new THREE.Mesh(
      new THREE.SphereGeometry(0.065, 12, 8),
      new THREE.MeshBasicMaterial({ color: '#d4f4f5' }),
    );
    group.add(point);
    return group;
  }

  private makeStarRelic(): THREE.Group {
    const group = new THREE.Group();
    const hexagon: THREE.Vector3[] = [];
    for (let i = 0; i <= 6; i++) {
      const angle = i / 6 * TAU;
      hexagon.push(new THREE.Vector3(Math.cos(angle) * 0.82, Math.sin(angle) * 0.82, 0));
    }
    group.add(line(hexagon, '#548ca1', 0.78));
    for (let blade = 0; blade < 6; blade++) {
      const angle = blade / 6 * TAU;
      group.add(line([
        new THREE.Vector3(Math.cos(angle) * 0.2, Math.sin(angle) * 0.2, 0.02),
        new THREE.Vector3(Math.cos(angle) * 1.3, Math.sin(angle) * 1.3, 0.02),
      ], '#b9edf2', 0.9));
      const left = angle - 0.13;
      const right = angle + 0.13;
      group.add(line([
        new THREE.Vector3(Math.cos(angle) * 0.2, Math.sin(angle) * 0.2, 0.01),
        new THREE.Vector3(Math.cos(left) * 0.58, Math.sin(left) * 0.58, 0.01),
        new THREE.Vector3(Math.cos(angle) * 1.3, Math.sin(angle) * 1.3, 0.01),
        new THREE.Vector3(Math.cos(right) * 0.58, Math.sin(right) * 0.58, 0.01),
        new THREE.Vector3(Math.cos(angle) * 0.2, Math.sin(angle) * 0.2, 0.01),
      ], '#6fc4d8', 0.68));
    }
    return group;
  }

  private makeTokenRelic(): THREE.Group {
    const group = new THREE.Group();
    GPT2.tokens.slice(0, 12).forEach((token, i) => {
      const visible = token.string.replaceAll('Ġ', '▯').replaceAll('Ċ', '↵');
      const sprite = this.textSprite(`${visible} · ${token.id}`, 0.88, '#b9dfe6');
      const angle = i / 12 * TAU;
      sprite.position.set(Math.cos(angle) * 1.28, Math.sin(angle) * 1.28, Math.sin(angle * 2) * 0.12);
      group.add(sprite);
    });
    group.add(line(circlePoints(1.28, 128, 0), '#315d70', 0.55));
    return group;
  }

  private makeCityRelic(): THREE.Group {
    const group = new THREE.Group();
    this.cityMaterial = new THREE.MeshStandardMaterial({
      color: '#ffffff', roughness: 0.3, metalness: 0.5,
      emissive: '#0a2b39', emissiveIntensity: 0.72,
    });
    this.cityMesh = new THREE.InstancedMesh(new THREE.BoxGeometry(0.2, 1, 0.2), this.cityMaterial, 48);
    this.cityMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.cityMesh.frustumCulled = false;
    for (let i = 0; i < 48; i++) {
      this.scratch.position.set((i % 8 - 3.5) * 0.34, 0.3, (Math.floor(i / 8) - 2.5) * 0.34);
      this.scratch.rotation.set(0, 0, 0);
      this.scratch.scale.set(1, 0.6, 1);
      this.scratch.updateMatrix();
      this.cityMesh.setMatrixAt(i, this.scratch.matrix);
      this.cityMesh.setColorAt(i, new THREE.Color('#285a70'));
    }
    group.add(this.cityMesh);
    group.scale.setScalar(1.35);
    const halfX = 1.48;
    const halfZ = 1.05;
    group.add(line([
      new THREE.Vector3(-halfX, 0, -halfZ), new THREE.Vector3(halfX, 0, -halfZ),
      new THREE.Vector3(halfX, 0, halfZ), new THREE.Vector3(-halfX, 0, halfZ),
      new THREE.Vector3(-halfX, 0, -halfZ),
    ], '#3c7287', 0.65));
    return group;
  }

  private makeLatticeRelic(): THREE.Group {
    const group = new THREE.Group();
    const vertices: THREE.Vector3[] = [];
    for (let x = -1; x <= 1; x++) {
      for (let y = -1; y <= 1; y++) {
        for (let z = -1; z <= 1; z++) vertices.push(new THREE.Vector3(x, y, z));
      }
    }
    const segments: THREE.Vector3[] = [];
    for (let i = 0; i < vertices.length; i++) {
      for (let j = i + 1; j < vertices.length; j++) {
        const a = vertices[i];
        const b = vertices[j];
        const distance = Math.abs(a.x - b.x) + Math.abs(a.y - b.y) + Math.abs(a.z - b.z);
        if (distance === 1) segments.push(a, b);
      }
    }
    group.add(new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints(segments),
      new THREE.LineBasicMaterial({
        color: '#5c9db2', transparent: true, opacity: 0.72,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }),
    ));
    group.add(new THREE.Points(
      new THREE.BufferGeometry().setFromPoints(vertices),
      new THREE.PointsMaterial({ color: '#c1e8ed', size: 0.07, transparent: true, opacity: 0.86 }),
    ));
    group.scale.setScalar(0.9);
    return group;
  }

  private updateRelics(t: number, ctx: SceneContext) {
    this.relicRoot.visible = t >= this.timeline.l74 - 0.35;
    this.depthGrid?.update(t, ctx.audio, ctx.reducedMotion);
    this.depthGrid?.setOpacity(0.62);
    const bands = ctx.audio.bands;
    this.relics.forEach(relic => {
      const tau = Math.max(0, t - relic.release);
      const h = Math.max(0, relic.hc - 0.5 * GRAVITY * tau * tau);
      relic.group.position.y = FLOOR_Y + h;
      const motionTime = Math.min(t, relic.impact) - relic.release;
      const settle = Math.max(0, t - relic.impact);
      const wobble = ctx.reducedMotion ? 0 : Math.sin(settle * 16) * Math.exp(-settle * 4.2) * 0.075;
      relic.group.rotation.set(
        relic.baseRotation.x + relic.spin.x * motionTime + wobble,
        relic.baseRotation.y + relic.spin.y * motionTime,
        relic.baseRotation.z + relic.spin.z * motionTime - wobble,
      );
      const age = t - relic.impact;
      if (age >= 0 && age < 1.4) {
        if (ctx.reducedMotion) {
          relic.ring.scale.setScalar(0.95);
          relic.ringMaterial.opacity = (1 - smooth(age / 0.58)) * 0.34;
        } else {
          relic.ring.scale.setScalar(0.18 + age * 3.8);
          relic.ringMaterial.opacity = (1 - age / 1.4) * 0.68;
        }
      } else {
        relic.ring.scale.setScalar(0.01);
        relic.ringMaterial.opacity = 0;
      }
      const echoAge = age - 0.14;
      if (!ctx.reducedMotion && echoAge >= 0 && echoAge < 1.2) {
        relic.echoRing.scale.setScalar(0.16 + echoAge * 3.25);
        relic.echoRingMaterial.opacity = Math.pow(1 - echoAge / 1.2, 2) * 0.32;
      } else {
        relic.echoRing.scale.setScalar(0.01);
        relic.echoRingMaterial.opacity = 0;
      }
      if (age >= 0) {
        const scarFade = smooth((age - 0.22) / 0.55)
          * (1 - smooth((t - this.timeline.end + 0.55) / 0.55));
        relic.scar.scale.setScalar(1.08 + Math.min(0.3, age * 0.1));
        relic.scarMaterial.opacity = 0.24 * scarFade;
      } else {
        relic.scar.scale.setScalar(0.01);
        relic.scarMaterial.opacity = 0;
      }
      const flashAge = t - relic.impact;
      if (flashAge >= 0 && flashAge < 0.95) {
        const flash = Math.pow(1 - flashAge / 0.95, 2) * Math.exp(-flashAge * 2.2);
        relic.flashMaterial.opacity = flash * (relic.name.includes('CITY') ? 0.9 : 0.55);
        relic.flash.scale.setScalar(1.3 + flashAge * 2.4);
      } else {
        relic.flashMaterial.opacity = 0;
      }
      if (flashAge >= 0 && flashAge < 1.25) {
        const shockFade = Math.pow(1 - flashAge / 1.25, 2);
        relic.shock.visible = true;
        if (ctx.reducedMotion) {
          relic.shock.scale.setScalar(1.15);
          relic.shockMaterial.opacity = shockFade * 0.12;
        } else {
          relic.shock.scale.setScalar(0.35 + flashAge * 3.4);
          relic.shockMaterial.opacity = shockFade * 0.16;
        }
      } else {
        relic.shock.visible = false;
        relic.shockMaterial.opacity = 0;
      }
    });
    let lightPulse = 0;
    let lightX = 0;
    let lightZ = 0;
    this.relics.forEach(relic => {
      const age = t - relic.impact;
      if (age < 0 || age > 0.7) return;
      const envelope = Math.exp(-age * 6);
      if (envelope <= lightPulse) return;
      lightPulse = envelope;
      lightX = relic.group.position.x;
      lightZ = relic.group.position.z;
    });
    if (this.impactLight) {
      this.impactLight.position.set(lightX, FLOOR_Y + 0.95, lightZ);
      this.impactLight.intensity = lightPulse * 16;
    }
    if (this.floorRingRoot) {
      this.floorRingRoot.rotation.y = ctx.reducedMotion ? 0 : t * 0.017;
    }

    if (this.cityMesh) {
      for (let i = 0; i < 48; i++) {
        const band = bands.length ? bands[(i * 7) % bands.length] : 0;
        const level = clamp(band);
        const height = 0.14 + 2.45 * Math.pow(level, 0.72);
        this.scratch.position.set((i % 8 - 3.5) * 0.34, height * 0.5, (Math.floor(i / 8) - 2.5) * 0.34);
        this.scratch.rotation.set(0, 0, 0);
        this.scratch.scale.set(1, height, 1);
        this.scratch.updateMatrix();
        this.cityMesh.setMatrixAt(i, this.scratch.matrix);
        this.scratchColor.setHSL(0.53 + level * 0.045, 0.58, 0.12 + level * 0.38);
        this.cityMesh.setColorAt(i, this.scratchColor);
      }
      this.cityMesh.instanceMatrix.needsUpdate = true;
      this.cityMesh.instanceColor!.needsUpdate = true;
    }

    this.updateFallMotion(t, ctx);
    this.updateNeuronAsh(t, ctx);
    const probe = this.relics.find(relic => relic.name.startsWith('S02 / THREE-ARM'));
    if (!probe) return undefined;
    const tau = Math.max(0, t - probe.release);
    return {
      name: probe.name,
      tau,
      hc: probe.hc,
      h: Math.max(0, probe.hc - 0.5 * GRAVITY * tau * tau),
      impacted: t >= probe.impact,
      impact: probe.impact,
      release: probe.release,
    };
  }

  private updateFallMotion(t: number, ctx: SceneContext): void {
    const trailAttribute = this.fallTrails!.geometry.getAttribute('position') as THREE.BufferAttribute;
    const trailPositions = trailAttribute.array as Float32Array;
    let vertex = 0;
    this.relics.forEach((relic, relicIndex) => {
      const strength = !ctx.reducedMotion && t >= relic.release && t < relic.impact
        ? smooth((t - relic.release) / 0.12) * (1 - smooth((t - relic.impact + 0.18) / 0.18))
        : 0;
      for (let track = 0; track < TRAIL_TRACKS; track++) {
        const angle = track / TRAIL_TRACKS * TAU + relicIndex * 0.41;
        const radius = 0.18 + (relicIndex % 3) * 0.055;
        for (let segment = 0; segment < TRAIL_SEGMENTS; segment++) {
          const nearT = Math.max(relic.release, t - segment * 0.035);
          const farT = Math.max(relic.release, t - (segment + 1) * 0.035);
          const nearTau = Math.max(0, nearT - relic.release);
          const farTau = Math.max(0, farT - relic.release);
          const nearAngle = angle + nearTau * relic.spin.y * 1.8 + Math.sin(nearTau * 1.4 + track) * 0.08;
          const farAngle = angle + farTau * relic.spin.y * 1.8 + Math.sin(farTau * 1.4 + track) * 0.08;
          const nearX = relic.group.position.x + Math.cos(nearAngle) * radius;
          const farX = relic.group.position.x + Math.cos(farAngle) * radius;
          const nearZ = relic.group.position.z + Math.sin(nearAngle) * radius
            + Math.sin(nearTau * 2.1 + track) * 0.055;
          const farZ = relic.group.position.z + Math.sin(farAngle) * radius
            + Math.sin(farTau * 2.1 + track) * 0.055;
          const nearY = FLOOR_Y + Math.max(0, relic.hc - 0.5 * GRAVITY * nearTau * nearTau);
          const farY = FLOOR_Y + Math.max(0, relic.hc - 0.5 * GRAVITY * farTau * farTau);
          trailPositions.set([nearX, nearY, nearZ, farX, farY, farZ], vertex * 3);
          const brightness = strength * (1 - segment / TRAIL_SEGMENTS);
          this.fallTrailColors!.set([
            0.12 * brightness, 0.48 * brightness, 0.62 * brightness,
            0.06 * brightness, 0.24 * brightness, 0.31 * brightness,
          ], vertex * 3);
          vertex += 2;
        }
      }
    });
    trailAttribute.needsUpdate = true;
    this.fallTrails!.geometry.getAttribute('color').needsUpdate = true;
    this.fallTrails!.visible = !ctx.reducedMotion;

    const beamAttribute = this.fallBeams!.geometry.getAttribute('position') as THREE.BufferAttribute;
    const beamPositions = beamAttribute.array as Float32Array;
    const beamColorAttribute = this.fallBeams!.geometry.getAttribute('color') as THREE.BufferAttribute;
    const beamColors = beamColorAttribute.array as Float32Array;
    this.relics.forEach((relic, index) => {
      const tau = Math.max(0, t - relic.release);
      const h = Math.max(0, relic.hc - 0.5 * GRAVITY * tau * tau);
      const offset = index * 6;
      beamPositions.set([
        relic.group.position.x, FLOOR_Y + h, relic.group.position.z,
        relic.group.position.x, FLOOR_Y + 0.03, relic.group.position.z,
      ], offset);
      const strength = !ctx.reducedMotion && t >= relic.release && h > 0.01
        ? smooth((t - relic.release) / 0.12) * clamp(h / Math.max(0.001, relic.hc))
        : 0;
      beamColors.set([
        0.18 * strength, 0.72 * strength, 0.92 * strength,
        0.04 * strength, 0.18 * strength, 0.24 * strength,
      ], offset);
    });
    beamAttribute.needsUpdate = true;
    beamColorAttribute.needsUpdate = true;
    this.fallBeams!.visible = !ctx.reducedMotion && t >= this.timeline.l74 - 0.35;

    const dustAttribute = this.impactDust!.geometry.getAttribute('position') as THREE.BufferAttribute;
    const dustPositions = dustAttribute.array as Float32Array;
    const dustCount = dustPositions.length / 3;
    for (let i = 0; i < dustCount; i++) {
      const relic = this.relics[Math.floor(i / DUST_PER_RELIC)];
      const seed = i * 4;
      const angle = this.impactDustSeeds![seed];
      const speed = this.impactDustSeeds![seed + 1];
      const lift = this.impactDustSeeds![seed + 2];
      const drift = this.impactDustSeeds![seed + 3];
      const age = t - relic.impact;
      let brightness = 0;
      let x = relic.group.position.x;
      let y = FLOOR_Y + 0.025;
      let z = relic.group.position.z;
      if (!ctx.reducedMotion && age >= 0 && age < 1.25) {
        const radius = 0.12 + speed * age * (0.8 + drift * 0.4);
        x += Math.cos(angle) * radius;
        z += Math.sin(angle) * radius;
        y = Math.max(FLOOR_Y + 0.025, FLOOR_Y + 0.04 + lift * age - 1.4 * age * age);
        brightness = Math.pow(1 - age / 1.25, 2) * (0.55 + drift * 0.45);
      }
      dustPositions.set([x, y, z], i * 3);
      this.impactDustColors!.set([
        0.24 * brightness, 0.52 * brightness, 0.62 * brightness,
      ], i * 3);
    }
    dustAttribute.needsUpdate = true;
    this.impactDust!.geometry.getAttribute('color').needsUpdate = true;
    this.impactDust!.visible = !ctx.reducedMotion;

    const sparkAttribute = this.impactSparks!.geometry.getAttribute('position') as THREE.BufferAttribute;
    const sparkPositions = sparkAttribute.array as Float32Array;
    const sparkColorAttribute = this.impactSparks!.geometry.getAttribute('color') as THREE.BufferAttribute;
    const sparkColors = sparkColorAttribute.array as Float32Array;
    const sparkCount = sparkPositions.length / 6;
    for (let i = 0; i < sparkCount; i++) {
      const relic = this.relics[Math.floor(i / 14)];
      const seed = i * 4;
      const angle = this.impactSparkSeeds![seed];
      const speed = this.impactSparkSeeds![seed + 1];
      const lift = this.impactSparkSeeds![seed + 2];
      const warm = relic.name.includes('CITY');
      const age = t - relic.impact;
      const originX = relic.group.position.x;
      const originZ = relic.group.position.z;
      let x = originX;
      let y = FLOOR_Y + 0.03;
      let z = originZ;
      let brightness = 0;
      if (age >= 0 && age < 0.7) {
        const radius = 0.08 + speed * age;
        x = originX + Math.cos(angle) * radius;
        z = originZ + Math.sin(angle) * radius;
        y = Math.max(FLOOR_Y + 0.03, FLOOR_Y + 0.05 + lift * age - 2.4 * age * age);
        brightness = Math.pow(1 - age / 0.7, 1.8);
      }
      const vertex = i * 6;
      sparkPositions.set([originX, FLOOR_Y + 0.035, originZ, x, y, z], vertex);
      const red = warm ? 0.9 : 0.28;
      const green = warm ? 0.58 : 0.66;
      const blue = warm ? 0.28 : 0.86;
      sparkColors.set([
        red * brightness * 0.25, green * brightness * 0.25, blue * brightness * 0.25,
        red * brightness, green * brightness, blue * brightness,
      ], vertex);
    }
    sparkAttribute.needsUpdate = true;
    sparkColorAttribute.needsUpdate = true;
    this.impactSparks!.visible = !ctx.reducedMotion;
  }

  private networkCameraPose(t: number, aspect: number, reducedMotion: boolean): number {
    const travel = smoother((t - this.timeline.start) / Math.max(0.001, this.timeline.l72 - this.timeline.start));
    const lead = Math.min(0.42, Math.max(0.18, this.timeline.beat * 0.72));
    let layerIndex = 0;
    while (layerIndex < this.layers.length - 1 && t + lead >= this.timeline.waves[layerIndex + 1]) layerIndex++;
    if (layerIndex === 0) {
      this.shotTarget.copy(this.layerCenters[0]);
    } else {
      const handoff = smoother((t - this.timeline.waves[layerIndex] + lead) / (lead * 2));
      this.shotTarget.lerpVectors(this.layerCenters[layerIndex - 1], this.layerCenters[layerIndex], handoff);
    }

    const bootDolly = reducedMotion ? 1 : smoother(
      (t - this.timeline.bootCollapse)
      / Math.max(0.001, this.timeline.bootReady - this.timeline.bootCollapse),
    );
    const fit = Math.max(1, 0.88 / Math.max(0.1, aspect));
    let closeUp = 0;
    for (let wave = 0; wave < this.layers.length; wave++) {
      const waveStart = this.timeline.waves[wave];
      const waveEnd = this.timeline.waves[wave + 1];
      const releaseSpan = Math.min(0.5, Math.max(0.18, (waveEnd - waveStart) * 0.3));
      const releaseStart = Math.max(waveStart, waveEnd - lead - releaseSpan);
      const arrival = smoother((t - waveStart + lead) / lead);
      const departure = 1 - smoother((t - releaseStart) / releaseSpan);
      closeUp = Math.max(closeUp, arrival * departure);
    }
    const orbit = lerp(0.34, -0.26, travel)
      + closeUp * (layerIndex % 2 === 0 ? -0.14 : 0.14);
    const radius = lerp(
      lerp(5.4, 5.1, travel),
      3.55 + (layerIndex % 2) * 0.22,
      closeUp,
    );
    this.posePosition.set(
      Math.sin(orbit) * radius * fit,
      lerp(1.65, 1.35, travel),
      Math.cos(orbit) * radius * fit,
    ).add(this.shotTarget);
    const bootFit = Math.max(1, 1.12 / Math.max(0.1, aspect));
    this.shotPosition.set(
      this.networkCenter.x + 6.6 * bootFit,
      this.networkCenter.y + 3.4 * bootFit,
      this.networkCenter.z + 12.4 * bootFit,
    );
    this.shotPosition.lerp(this.posePosition, bootDolly);
    this.shotTarget.lerp(this.networkCenter, 1 - bootDolly);
    return lerp(42, lerp(lerp(38, 36, travel), 34.5, closeUp), bootDolly);
  }

  private attentionCameraPose(t: number): number {
    const travel = smoother((t - this.timeline.l72) / Math.max(0.001, this.timeline.exec73 - this.timeline.l72));
    const orbit = lerp(0.35, 0.1, travel);
    const radius = lerp(8.2, 6.8, travel);
    this.shotTarget.copy(this.attentionAnchor);
    this.shotPosition.set(
      this.shotTarget.x + Math.sin(orbit) * radius,
      this.shotTarget.y + lerp(1.3, 0.82, travel),
      this.shotTarget.z + Math.cos(orbit) * radius,
    );
    return lerp(41, 39, travel);
  }

  private rewardCameraPose(t: number): number {
    const push = smoother((t - this.timeline.exec73) / Math.max(0.001, this.timeline.l74 - this.timeline.exec73));
    const orbit = lerp(0.46, 0.18, push);
    const radius = lerp(5.8, 5.25, push);
    this.shotTarget.copy(this.rewardAnchor);
    this.shotPosition.set(
      this.shotTarget.x + Math.sin(orbit) * radius,
      this.shotTarget.y + lerp(1.45, 1.15, push),
      this.shotTarget.z + Math.cos(orbit) * radius,
    );
    return lerp(40, 38, push);
  }

  private fallSubjectPose(
    relic: FallingRelic,
    t: number,
    orbit: number,
    target: THREE.Vector3,
    position: THREE.Vector3,
  ): void {
    const tau = Math.max(0, t - relic.release);
    const h = Math.max(0, relic.hc - 0.5 * GRAVITY * tau * tau);
    const duration = Math.max(0.001, relic.impact - relic.release);
    const speed = Math.min(GRAVITY * tau, GRAVITY * duration);
    const settle = smoother((t - relic.impact) / 0.9);
    const lead = Math.min(1.25, speed * 0.045) * (1 - settle);
    const floorBlend = smoother((t - relic.impact + 0.75) / 0.75);
    target.set(
      relic.group.position.x,
      lerp(FLOOR_Y + h + 0.65 - lead, FLOOR_Y + 0.82, floorBlend),
      relic.group.position.z,
    );
    const pullback = smoother(speed / 14) * (1 - settle * 0.35);
    const radius = lerp(6.4, 7.5, settle) + pullback;
    position.set(
      target.x + Math.sin(orbit) * radius,
      target.y + lerp(3.7, 4.5, settle) + pullback * 0.35,
      target.z + Math.cos(orbit) * radius,
    );
  }

  private fallCameraPose(t: number, reducedMotion: boolean): number {
    const order = this.fallOrder.length ? this.fallOrder : this.relics;
    if (!order.length) {
      this.shotTarget.set(0, FLOOR_Y + 0.85, 0);
      this.shotPosition.set(7.6, FLOOR_Y + 5.45, 10.4);
      this.fallRoll = 0;
      this.fallKick = 0;
      return 46;
    }
    const city = this.fallCity ?? order[0];
    const token = this.fallToken ?? order[order.length - 1];
    const bounds = this.fallShots;
    let shot = 0;
    while (shot < bounds.length - 2 && t >= bounds[shot + 1]) shot++;
    if (reducedMotion) {
      this.fallSubjectPose(city, t, 0.26, this.shotTarget, this.shotPosition);
      this.fallRoll = 0;
      this.fallKick = 0;
      return 44;
    }
    const cutAge = Math.max(0, t - bounds[shot]);
    const cutKick = shot === 0 ? 0 : Math.exp(-cutAge * 9) * Math.sin(cutAge * 46);
    this.fallKick = cutKick;
    this.fallRoll = 0;
    switch (shot) {
      case 0: {
        // Wide launch: hold the three high relics in one cold establishing frame.
        const tau = Math.max(0, t - city.release);
        const cityHeight = Math.max(0, city.hc - 0.5 * GRAVITY * tau * tau);
        const cy = FLOOR_Y + cityHeight;
        this.shotTarget.set(0, cy + 0.4, 0.6);
        this.shotPosition.set(0, cy + 3.0, 14.2);
        this.fallRoll = -0.004;
        return 50;
      }
      case 1: {
        // Close-up: the FFT city enters free fall.
        this.fallSubjectPose(city, t, 0.38, this.shotTarget, this.shotPosition);
        this.fallRoll = 0.012;
        return 37;
      }
      case 2: {
        // Opposite low close-up on the lattice/earlier relics.
        const subject = order[2] ?? order[0];
        this.fallSubjectPose(subject, t, -0.82, this.shotTarget, this.shotPosition);
        this.shotPosition.y -= 1.1;
        this.shotTarget.y += 0.4;
        this.fallRoll = -0.016;
        return 39;
      }
      case 3: {
        // Push in on the city as the last EXECUTION lands.
        this.fallSubjectPose(city, t, 0.15, this.shotTarget, this.shotPosition);
        this.shotPosition.lerp(this.shotTarget, 0.24);
        this.fallRoll = 0.012 * Math.sin((t - this.timeline.exec75) * 5.5);
        return 35;
      }
      case 4: {
        // Impact: floor-level on the city's contact point.
        this.shotTarget.set(city.group.position.x, FLOOR_Y + 0.82, city.group.position.z);
        this.shotPosition.set(
          city.group.position.x + 2.1 + cutKick * 0.3,
          FLOOR_Y + 1.05,
          city.group.position.z + 5.3,
        );
        this.fallRoll = 0.02;
        return 42;
      }
      case 5: {
        // Close-up: the GPT-2 token ring drops to the same floor.
        this.fallSubjectPose(token, t, 0.42, this.shotTarget, this.shotPosition);
        this.shotPosition.y -= 0.9;
        this.fallRoll = -0.012;
        return 36;
      }
      case 6: {
        // Second impact: token ring contact.
        this.shotTarget.set(token.group.position.x, FLOOR_Y + 0.78, token.group.position.z);
        this.shotPosition.set(
          token.group.position.x + 1.9,
          FLOOR_Y + 1.0,
          token.group.position.z + 5.6,
        );
        this.fallRoll = -0.02;
        return 43;
      }
      default: {
        // Trapped aftermath: wide, slow push across the settled field.
        const end = smoother((t - bounds[7]) / Math.max(0.001, this.timeline.end - bounds[7]));
        this.shotTarget.set(0, FLOOR_Y + 1.2, 0.6);
        this.shotPosition.set(0.4, FLOOR_Y + lerp(5.6, 4.6, end), 13.8 - end * 1.8);
        this.fallRoll = 0.004 * Math.sin((t - this.timeline.trap77) * 2.2);
        return lerp(46, 43, end);
      }
    }
  }

  private beatKick(
    t: number,
    time: number,
    amplitude: number,
    decay: number,
    frequency: number,
    window: number,
  ): number {
    const age = t - time;
    if (age < 0 || age > window) return 0;
    return amplitude * Math.exp(-age * decay) * Math.sin(age * frequency);
  }

  private networkWaveKick(t: number): number {
    let total = 0;
    for (let i = 1; i < this.layers.length; i++) {
      total += this.beatKick(t, this.timeline.waves[i], 0.18, 9, 28, 0.32);
    }
    return total;
  }

  private impactShake(t: number): number {
    let total = 0;
    for (let i = 0; i < this.impactTimes.length; i++) {
      const age = t - this.impactTimes[i];
      if (age < 0 || age > 0.42) continue;
      total += Math.exp(-age * 7.5) * Math.sin(age * 40);
    }
    return total;
  }

  private updateCamera(t: number, ctx: SceneContext): void {
    const attentionMix = smoother((t - (this.timeline.l72 - 0.32)) / 0.8);
    const rewardMix = smoother((t - (this.timeline.exec73 - 0.12)) / Math.max(0.001, this.timeline.l74 - this.timeline.exec73 - 0.04));
    const fallMix = smoother((t - (this.timeline.l74 - 0.28)) / 0.72);
    const aspect = ctx.width / Math.max(1, ctx.height);
    this.cameraPosition.set(0, 0, 0);
    this.cameraTarget.set(0, 0, 0);
    let fov = this.networkCameraPose(t, aspect, ctx.reducedMotion) * (1 - attentionMix);
    this.cameraPosition.addScaledVector(this.shotPosition, 1 - attentionMix);
    this.cameraTarget.addScaledVector(this.shotTarget, 1 - attentionMix);

    const attentionWeight = attentionMix * (1 - rewardMix);
    fov += this.attentionCameraPose(t) * attentionWeight;
    this.cameraPosition.addScaledVector(this.shotPosition, attentionWeight);
    this.cameraTarget.addScaledVector(this.shotTarget, attentionWeight);

    const rewardWeight = rewardMix * (1 - fallMix);
    fov += this.rewardCameraPose(t) * rewardWeight;
    this.cameraPosition.addScaledVector(this.shotPosition, rewardWeight);
    this.cameraTarget.addScaledVector(this.shotTarget, rewardWeight);

    fov += this.fallCameraPose(t, ctx.reducedMotion) * fallMix;
    this.cameraPosition.addScaledVector(this.shotPosition, fallMix);
    this.cameraTarget.addScaledVector(this.shotTarget, fallMix);

    const handoffArc = Math.sin(Math.PI * rewardMix) * attentionMix * (1 - fallMix);
    this.cameraPosition.y += handoffArc * 0.55;
    this.cameraTarget.y += handoffArc * 0.12;
    const motion = ctx.reducedMotion ? 0 : 1;
    const execKick = motion * (
      this.beatKick(t, this.timeline.exec71, 1, 8, 32, 0.45)
      + this.beatKick(t, this.timeline.exec73, 1.1, 8, 32, 0.45)
      + this.beatKick(t, this.timeline.exec75, 1.2, 8, 34, 0.45)
    );
    const lyricKick = motion * (
      this.beatKick(t, this.timeline.l72, 0.45, 8, 20, 0.4)
      + this.beatKick(t, this.timeline.l74, 0.5, 8, 20, 0.4)
      + this.beatKick(t, this.timeline.trap76, 0.45, 8, 20, 0.35)
      + this.beatKick(t, this.timeline.trap77, 0.45, 8, 20, 0.35)
    );
    const waveKick = motion * this.networkWaveKick(t);
    const phraseKick = execKick + lyricKick + waveKick;
    if (phraseKick !== 0) {
      this.cameraPosition.z += phraseKick * 0.34;
      this.cameraPosition.y += phraseKick * 0.07;
      this.cameraTarget.y += phraseKick * 0.045;
      fov += phraseKick * 1.9;
    }
    const cutKick = this.fallKick * fallMix;
    if (cutKick !== 0) {
      this.cameraPosition.x += cutKick * 0.45;
      this.cameraPosition.y += cutKick * 0.2;
      this.cameraTarget.x += cutKick * 0.1;
      fov += cutKick * 2.2;
    }
    const shake = this.impactShake(t) * (ctx.reducedMotion ? 0.25 : 1);
    if (shake !== 0) {
      this.cameraPosition.x += shake * 0.5;
      this.cameraPosition.y += shake * 0.24;
      this.cameraPosition.z += shake * 0.16;
      this.cameraTarget.x += shake * 0.12;
      fov += shake * 3.4;
    }
    const drift = motion * (1 - attentionMix * 0.7) * (1 - fallMix * 0.8);
    const elapsed = t - this.timeline.start;
    this.cameraPosition.x += Math.sin(elapsed * 0.22) * 0.12 * drift;
    this.cameraPosition.y += Math.sin(elapsed * 0.19 + 0.7) * 0.045 * drift;
    this.cameraPosition.z += Math.sin(elapsed * 0.15 + 1.4) * 0.06 * drift;
    this.cameraTarget.x += Math.sin(elapsed * 0.12 + 0.3) * 0.02 * drift;
    this.camera.position.copy(this.cameraPosition);
    this.camera.lookAt(this.cameraTarget);
    this.camera.rotateZ(
      Math.sin(elapsed * 0.16) * 0.004 * drift
      + shake * 0.02
      + this.fallRoll * fallMix
      + cutKick * 0.015
      + phraseKick * 0.012,
    );
    if (this.camera instanceof THREE.PerspectiveCamera) {
      this.camera.fov = fov;
      this.camera.updateProjectionMatrix();
    }
  }

  private createOverlay(): void {
    this.stageEl = document.createElement('div');
    this.stageEl.className = 's13-stage';
    this.overlay.append(this.stageEl);

    this.equation('a_i^{(\\ell)}(t)=\\max\\{0,z_i^{(\\ell)}(t)\\}', 0.03, 0.145, false, 's13-equation');
    this.gravityFormula = this.equation(
      'h(\\tau)=h_c-\\frac{1}{2}g\\tau^2,\\quad g=9.81\\,\\mathrm{m\\,s^{-2}}',
      0.03, 0.365, false, 's13-gravity',
    );
    this.gravityFormula.style.opacity = '0';

    this.cueEl = document.createElement('div');
    this.cueEl.className = 's13-panel s13-cue';
    this.overlay.append(this.cueEl);

    this.countsEl = document.createElement('div');
    this.countsEl.className = 's13-panel s13-counts';
    this.overlay.append(this.countsEl);

    const monitor = document.createElement('div');
    monitor.className = 's13-panel s13-monitor';
    this.monitorEl = monitor;
    const heading = document.createElement('div');
    heading.textContent = 'LAYER I/O / PRE-ACTIVATION → ReLU';
    heading.style.color = '#a7cbd4';
    heading.style.marginBottom = '8px';
    monitor.append(heading);
    const subheading = document.createElement('div');
    subheading.className = 's13-monitor-sub';
    subheading.textContent = 'ΣWa+b(t) · death threshold z = 0 · a = max(0,z)';
    monitor.append(subheading);
    this.layers.forEach((_, layerIndex) => {
      const row = document.createElement('div');
      row.className = 's13-layer-row';
      const name = document.createElement('span');
      name.textContent = `L${layerIndex}`;
      const bar = document.createElement('span');
      bar.className = 's13-bar';
      const fill = document.createElement('span');
      fill.className = 's13-bar-fill';
      bar.append(fill);
      const value = document.createElement('span');
      value.className = 's13-layer-value';
      const threshold = document.createElement('span');
      threshold.className = 's13-threshold';
      row.append(name, bar, value, threshold);
      monitor.append(row);
      this.layerRows.push({ root: row, bar: fill, value, threshold });
    });
    this.overlay.append(monitor);

    this.gravityEl = document.createElement('div');
    this.gravityEl.className = 's13-panel s13-gravity-panel';
    this.gravityEl.style.opacity = '0';
    this.gravityValues = document.createElement('div');
    this.gravityEl.append(this.gravityValues);
    this.overlay.append(this.gravityEl);

    this.attentionNote = document.createElement('div');
    this.attentionNote.className = 's13-panel s13-attention';
    const ids = GPT2.tokens.slice(0, 8).map(token => token.id).join(' · ');
    this.attentionNote.textContent = `REAL GPT-2 SMALL / L11-H11\n59 × 59 CAUSAL ATTENTION · FUTURE = 0\nTOKEN IDs ${ids}`;
    this.attentionNote.style.opacity = '0';
    this.overlay.append(this.attentionNote);

    this.rewardNote = document.createElement('div');
    this.rewardNote.className = 's13-panel s13-reward';
    this.rewardNote.style.opacity = '0';
    this.overlay.append(this.rewardNote);

    this.impactEl = document.createElement('div');
    this.impactEl.className = 's13-impact';
    this.overlay.append(this.impactEl);

    this.createDeathPanel();
    this.createFallRail();

    const captionA = document.createElement('div');
    captionA.className = 's13-caption s13-caption-a';
    captionA.textContent = 'forward pulse = source a × |w| / z = W · a + b(t) / execution removes bias';
    this.overlay.append(captionA);
    const captionB = document.createElement('div');
    captionB.className = 's13-caption s13-caption-b';
    captionB.textContent = 'S05 camera grammar / cold inverse';
    this.overlay.append(captionB);
  }

  private createDeathPanel(): void {
    const panel = document.createElement('div');
    panel.className = 's13-panel s13-death';
    const head = document.createElement('div');
    head.className = 's13-death-head';
    const title = document.createElement('span');
    title.textContent = 'NEURON DEATH / EXECUTION FIELD';
    this.deathPct = document.createElement('span');
    this.deathPct.className = 's13-death-pct';
    this.deathPct.textContent = '00%';
    head.append(title, this.deathPct);

    this.deathStats = document.createElement('div');
    this.deathStats.className = 's13-death-stats';
    ['DEAD 00 / 78', 'LIVE 78', 'Z ≤ 0 00'].forEach(text => {
      const value = document.createElement('span');
      value.textContent = text;
      this.deathStats!.append(value);
      this.deathStatValues.push(value);
    });

    const layers = document.createElement('div');
    layers.className = 's13-death-layers';
    this.layers.forEach((layer, layerIndex) => {
      const group = document.createElement('div');
      group.className = 's13-death-layer';
      const label = document.createElement('b');
      label.textContent = `L${layerIndex}·${layer.neurons.length}`;
      const ticks = document.createElement('div');
      ticks.className = 's13-death-ticks';
      layer.neurons.forEach((_, neuronIndex) => {
        const tick = document.createElement('span');
        tick.className = 's13-death-tick';
        tick.title = `L${layerIndex} #${neuronIndex}`;
        ticks.append(tick);
        this.deathTicks.push({ element: tick, layer: layerIndex, index: neuronIndex });
      });
      group.append(label, ticks);
      layers.append(group);
    });

    this.deathLog = document.createElement('div');
    this.deathLog.className = 's13-death-log';
    this.deathLog.textContent = 'AWAITING FIRST THRESHOLD CROSSING';
    panel.append(head, this.deathStats, layers, this.deathLog);
    this.overlay.append(panel);
    this.deathEl = panel;
  }

  private createFallRail(): void {
    const panel = document.createElement('div');
    panel.className = 's13-panel s13-fall-rail';
    const head = document.createElement('div');
    head.className = 's13-fall-head';
    head.innerHTML = '<span>GRAVITATIONAL FREE FALL / <b>7 OBJECTS</b></span>';
    this.fallRailValue = document.createElement('div');
    this.fallRailValue.className = 's13-fall-value';
    this.fallRailValue.textContent = 'τ 0.000 S · H 0.000 M · V 0.000 M/S';

    const track = document.createElement('div');
    track.className = 's13-fall-track';
    this.fallRailFill = document.createElement('div');
    this.fallRailFill.className = 's13-fall-fill';
    this.fallRailNow = document.createElement('span');
    this.fallRailNow.className = 's13-fall-now';
    track.append(this.fallRailFill, this.fallRailNow);
    const span = Math.max(0.001, this.timeline.trap77 - this.timeline.l74);
    const groups = new Map<string, { impact: number; names: string[] }>();
    this.relics.forEach(relic => {
      const key = relic.impact.toFixed(4);
      const group = groups.get(key) ?? { impact: relic.impact, names: [] };
      group.names.push(relic.name);
      groups.set(key, group);
    });
    [...groups.values()].sort((a, b) => a.impact - b.impact).forEach(group => {
      const marker = document.createElement('span');
      marker.className = 's13-fall-mark';
      marker.style.left = `${clamp((group.impact - this.timeline.l74) / span) * 100}%`;
      marker.title = `${group.names.join(' · ')} · impact ${group.impact.toFixed(3)}`;
      marker.innerHTML = `<i></i><span>×${group.names.length}</span>`;
      track.append(marker);
      this.fallRailMarkers.push(marker);
      this.fallRailGroupTimes.push(group.impact);
    });

    this.fallRailFoot = document.createElement('div');
    this.fallRailFoot.className = 's13-fall-foot';
    this.fallRailFoot.textContent = 'IMPACTS 0 / 7 · DEAD 0 / 78 · h = h_c − ½gτ²';
    const footRow = document.createElement('div');
    footRow.className = 's13-fall-footrow';
    const floor = document.createElement('span');
    floor.className = 's13-fall-floor';
    floor.textContent = 'FLOOR Y = −4.25 M';
    footRow.append(this.fallRailFoot, floor);
    panel.append(head, this.fallRailValue, track, footRow);
    this.overlay.append(panel);
    this.fallRailEl = panel;
  }

  private updateOverlay(
    t: number,
    ctx: SceneContext,
    stats: { active: number; inactive: number; dead: number },
    fall?: { name: string; tau: number; hc: number; h: number; impacted: boolean; impact: number; release: number },
  ): void {
    const stage = !ctx.reducedMotion && t < this.timeline.bootScan
      ? '00 / wireframe scan'
      : !ctx.reducedMotion && t < this.timeline.bootRoute
        ? '00 / packet routing'
        : !ctx.reducedMotion && t < this.timeline.bootReady
          ? '00 / frame collapse · ignition'
          : t < this.timeline.l72
            ? '01 / ReLU failure'
            : t < this.timeline.l74
              ? '02 / causal attention'
              : '03 / gravitational free fall';
    this.stageEl!.textContent = stage;
    this.stageEl!.style.opacity = t < this.timeline.start + 1.3 ? '0' : '1';
    this.cueEl!.textContent = ctx.lyric
      ? `L${ctx.lyric.line} / ${ctx.lyric.text}`
      : 'DARK CHORUS / cold aftermath';

    const total = this.layers.reduce((sum, layer) => sum + layer.neurons.length, 0);
    if (!ctx.reducedMotion && t < this.timeline.bootReady) {
      const scan = clamp((t - this.timeline.start) / Math.max(0.001, this.timeline.bootScan - this.timeline.start));
      const routed = clamp((t - this.timeline.bootScan) / Math.max(0.001, this.timeline.bootRoute - this.timeline.bootScan));
      let ignited = 0;
      this.layers.forEach((layer, layerIndex) => layer.neurons.forEach((_, neuronIndex) => {
        if (this.nodeIgnition(t, layerIndex, neuronIndex, false) > 0.5) ignited++;
      }));
      const bootStage = scan < 0.999 ? 0 : routed < 0.999 ? 1 : 2;
      this.countsEl!.textContent = [
        'RELU NETWORK / BOOT',
        `BOOT SEQ         ${bootStage === 0 ? '[00]' : ' 00 '} ${bootStage === 1 ? '[01]' : ' 01 '} ${bootStage === 2 ? '[02]' : ' 02 '}`,
        `WIREFRAME SCAN   ${String(Math.round(scan * 100)).padStart(3, '0')}%`,
        `PACKET ROUTES    ${String(Math.round(routed * 100)).padStart(3, '0')}% · ${BOOT_PACKETS}`,
        `NODES IGNITED    ${String(ignited).padStart(3, '0')} / ${total}`,
      ].join('\n');
    } else {
      this.countsEl!.textContent = [
        `PERMANENT DEAD  ${stats.dead} / ${total}`,
        `ReLU ACTIVE      ${stats.active}`,
        `z ≤ 0            ${stats.inactive}`,
      ].join('\n');
    }
    this.monitorEl!.style.opacity = String((ctx.reducedMotion
      ? 1
      : smoother((t - this.timeline.bootReady + 0.08) / 0.3))
      * (1 - smooth((t - this.timeline.l74) / 0.5))
      * (1 - smooth((t - (this.timeline.l72 - 0.4)) / 0.32)));

    this.layers.forEach((layer, layerIndex) => {
      let probe = 0;
      let nearestDeath = Infinity;
      layer.neurons.forEach((candidate, index) => {
        if (!Number.isFinite(candidate.death)) return;
        const distance = Math.abs(candidate.death - t);
        if (distance < nearestDeath) {
          nearestDeath = distance;
          probe = index;
        }
      });
      const neuron = layer.neurons[probe];
      const row = this.layerRows[layerIndex];
      const dead = t >= neuron.death;
      const atThreshold = Number.isFinite(neuron.death) && Math.abs(t - neuron.death) < 0.3;
      const signed = (value: number) => `${value >= 0 ? '+' : ''}${value.toFixed(2)}`;
      row.root.classList.toggle('is-dead', dead);
      row.bar.style.transform = `scaleX(${clamp(layer.a[probe] / 1.35).toFixed(3)})`;
      row.value.textContent = atThreshold
        ? `q−${neuron.biasLoss.toFixed(2)} → ${layer.a[probe].toFixed(2)}`
        : `PRE ${signed(layer.raw[probe])} → ${signed(layer.a[probe])}`;
      row.threshold.textContent = layer.z[probe] > 0 ? 'z > 0' : 'z ≤ 0';
      row.root.title = `pre-activation ${layer.raw[probe].toFixed(3)} · bias loss ${neuron.biasLoss.toFixed(3)} · z ${layer.z[probe].toFixed(3)} · ReLU output ${layer.a[probe].toFixed(3)} · threshold z = 0`;
    });

    const gravityVisibility = smooth((t - this.timeline.l74 + 0.15) / 0.3);
    this.gravityFormula!.style.opacity = String(gravityVisibility * 0.92);
    this.gravityEl!.style.opacity = String(gravityVisibility);
    if (fall) {
      this.gravityValues!.textContent = [
        fall.name,
        `τ ${fall.tau.toFixed(3)} s · h_c ${fall.hc.toFixed(3)} m · h ${fall.h.toFixed(3)} m`,
        fall.impacted ? 'FLOOR CONTACT / h = 0' : 'FREE FALL / h = h_c − ½gτ²',
      ].join('\n');
    }

    const attentionVisibility = smooth((t - this.timeline.l72 + 0.1) / 0.3)
      * (1 - smooth((t - this.timeline.l74) / 0.3));
    this.attentionNote!.style.opacity = String(attentionVisibility * 0.9);

    const endFade = smooth((t - this.timeline.end + 0.75) / 0.75);
    const attentionFocus = smooth((t - this.timeline.l72 - 0.02) / 0.28)
      * (1 - smooth((t - this.timeline.l74 + 0.02) / 0.3));
    const deathVisible = smooth((t - this.timeline.bootReady - 0.08) / 0.3)
      * (1 - endFade) * (1 - attentionFocus);
    this.deathEl!.style.opacity = String(deathVisible);
    const deadPercent = total ? Math.round(stats.dead / total * 100) : 0;
    const percentText = `${String(deadPercent).padStart(2, '0')}%`;
    if (this.deathPct!.textContent !== percentText) this.deathPct!.textContent = percentText;
    const statText = [
      `DEAD ${String(stats.dead).padStart(2, '0')} / ${total}`,
      `LIVE ${String(stats.active).padStart(2, '0')}`,
      `Z ≤ 0 ${String(stats.inactive).padStart(2, '0')}`,
    ];
    statText.forEach((text, index) => {
      if (this.deathStatValues[index].textContent !== text) this.deathStatValues[index].textContent = text;
    });
    const tickKey = `${stats.dead}:${stats.active}`;
    if (tickKey !== this.deathTickKey) {
      this.deathTickKey = tickKey;
      this.deathTicks.forEach(tick => {
        const neuron = this.layers[tick.layer].neurons[tick.index];
        const dead = t >= neuron.death;
        const live = !dead && this.layers[tick.layer].a[tick.index] > 0.025;
        tick.element.classList.toggle('is-dead', dead);
        tick.element.classList.toggle('is-live', live);
        tick.element.classList.toggle('is-zero', !dead && !live);
      });
    }
    const recent: Array<{ layer: number; index: number; death: number }> = [];
    this.layers.forEach((layer, layerIndex) => layer.neurons.forEach((neuron, index) => {
      if (Number.isFinite(neuron.death) && neuron.death <= t) recent.push({ layer: layerIndex, index, death: neuron.death });
    }));
    recent.sort((a, b) => b.death - a.death);
    const signed = (value: number) => `${value >= 0 ? '+' : ''}${value.toFixed(2)}`;
    const compactLog = ctx.height < 640;
    const logLimit = compactLog ? 2 : 3;
    const deathLog = recent.length === 0
      ? 'AWAITING FIRST THRESHOLD CROSSING / z = W · a + b'
      : recent.slice(0, logLimit).map(entry => {
        const layer = this.layers[entry.layer];
        const head = `L${entry.layer}#${String(entry.index).padStart(2, '0')} · z ${signed(layer.z[entry.index])}`;
        return compactLog
          ? `${head} · t ${entry.death.toFixed(3)}`
          : `${head} → a ${layer.a[entry.index].toFixed(2)} · t ${entry.death.toFixed(3)}`;
      }).join('\n');
    if (this.deathLog!.textContent !== deathLog) this.deathLog!.textContent = deathLog;

    const fallVisible = smooth((t - this.timeline.l74 + 0.3) / 0.35) * (1 - endFade);
    this.fallRailEl!.style.opacity = String(fallVisible);
    if (fall) {
      const speed = fall.impacted ? 0 : GRAVITY * fall.tau;
      const value = `τ ${fall.tau.toFixed(3)} S · H ${fall.h.toFixed(3)} M · V ${speed.toFixed(2)} M/S`;
      if (this.fallRailValue!.textContent !== value) this.fallRailValue!.textContent = value;
    }
    const railSpan = Math.max(0.001, this.timeline.trap77 - this.timeline.l74);
    const railProgress = clamp((t - this.timeline.l74) / railSpan);
    this.fallRailFill!.style.transform = `scaleX(${railProgress.toFixed(4)})`;
    this.fallRailNow!.style.left = `${(railProgress * 100).toFixed(3)}%`;
    let impacts = 0;
    this.relics.forEach(relic => { if (t >= relic.impact) impacts++; });
    this.fallRailGroupTimes.forEach((impact, index) => {
      const marker = this.fallRailMarkers[index];
      const past = t >= impact;
      const falling = !past && this.relics.some(relic => relic.impact === impact && t >= relic.release);
      marker.classList.toggle('is-past', past);
      marker.classList.toggle('is-falling', falling);
    });
    const railFoot = `IMPACTS ${impacts} / ${this.relics.length} · DEAD ${String(stats.dead).padStart(2, '0')} / ${total} · h = h_c − ½gτ²`;
    if (this.fallRailFoot!.textContent !== railFoot) this.fallRailFoot!.textContent = railFoot;

    const age76 = t - this.timeline.trap76;
    const age77 = t - this.timeline.trap77;
    if (age77 >= 0 && age77 < 0.58) {
      this.impactEl!.textContent = 'FLOOR CONTACT / L77';
      this.impactEl!.style.opacity = String(Math.pow(1 - age77 / 0.58, 2));
    } else if (age76 >= 0 && age76 < 0.58) {
      this.impactEl!.textContent = 'FLOOR CONTACT / L76';
      this.impactEl!.style.opacity = String(Math.pow(1 - age76 / 0.58, 2));
    } else {
      this.impactEl!.style.opacity = '0';
    }
  }

  update(t: number, ctx: SceneContext): void {
    this.updateNetworkBoot(t, ctx);
    this.updateCamera(t, ctx);
    const stats = this.updateNetwork(t, ctx);
    this.updateAttention(t, ctx);
    this.updateReward(t, ctx);
    const fall = this.updateRelics(t, ctx);
    this.updateOverlay(t, ctx, stats, fall);

    const endFade = smooth((t - this.timeline.end + 0.75) / 0.75);
    (this.scene.fog as THREE.FogExp2).density = 0.027 + endFade * 0.04;
    (this.scene.background as THREE.Color).set(COLD.background).multiplyScalar(1 - endFade * 0.72);
    if (this.glow) this.glow.material.opacity = 0.19 * (1 - endFade * 0.86);
    this.particleField?.update(t, ctx.audio, ctx.pixelRatio, ctx.reducedMotion);
    if (this.particleField) {
      this.particleField.points.material.uniforms.uOpacity.value = 0.18 * (1 - endFade * 0.8);
    }
  }
}

export const s13: SceneModule = {
  id: 'S13',
  title: 'DARK CHORUS',
  create: () => new DarkChorusScene(),
};

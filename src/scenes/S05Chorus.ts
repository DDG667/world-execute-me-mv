import * as THREE from 'three';
import { BaseScene } from './BaseScene';
import type { SceneContext, SceneModule } from '../core/types';
import type { LyricCue, SectionCue } from '../timeline/types';
import { clamp, fract, lerp, mulberry32, sectionProgress, smooth } from '../core/math';
import { equation } from '../core/overlay';
import gpt2Json from '../data/gpt2-attention.json';
import { MotionHud, ParticleField } from './MotionKit';

interface GPTToken {
  index: number;
  id: number;
  string: string;
  decoded: string;
  line: number;
  charStart: number;
  charEnd: number;
}

interface GPT2Dataset {
  metadata: {
    n_ctx: number;
    n_layer: number;
    n_head: number;
    n_embd: number;
    modelSizeLabel: string;
    tokenizerKind: string;
    attentionImplementation: string;
    selectedLayers: number[];
    selectedHeads: number[];
    headLabels: Record<string, string>;
    attentionKeysInOrder: string[];
    attentionShape: number[];
  };
  tokens: GPTToken[];
  attention: Record<string, number[][]>;
}

interface AttentionArcPath {
  start: THREE.Vector3;
  controlA: THREE.Vector3;
  controlB: THREE.Vector3;
  end: THREE.Vector3;
  weight: number;
  phase: number;
  keyIndex: number;
  rank: number;
  visibility: number;
}

interface AttentionRank {
  key: number;
  weight: number;
}

interface AttentionStats {
  entropy: number;
  topWeight: number;
  topKey: number;
  mass: number;
}

interface ProcessLane {
  label: HTMLElement;
  value: HTMLElement;
  detail: HTMLElement;
  bar: HTMLElement;
}

interface TokenStreamSeed {
  angle: number;
  radius: number;
  depth: number;
  phase: number;
}

interface TunnelSpeedSeed {
  angle: number;
  radius: number;
  phase: number;
  length: number;
}

const GPT2 = gpt2Json as unknown as GPT2Dataset;
const TAU = Math.PI * 2;
const PALETTE = ['#db493b', '#e6b52e', '#316ac4', '#eee7d5', '#db493b', '#e6b52e', '#316ac4', '#eee7d5'];
const ATTENTION_TEXTURE_SIZE = 768;
const ATTENTION_TEXTURE_MARGIN = 54;
const ATTENTION_PLANE_SIZE = 6.25;
const ATTENTION_MATRIX_SIZE = ATTENTION_PLANE_SIZE * (ATTENTION_TEXTURE_SIZE - ATTENTION_TEXTURE_MARGIN * 2) / ATTENTION_TEXTURE_SIZE;
const ATTENTION_CELL_SIZE = ATTENTION_MATRIX_SIZE / GPT2.tokens.length;
const TOKEN_STREAM_LANES = 5;
const pad2 = (n: number) => String(n).padStart(2, '0');
const setText = (element: Element, text: string) => {
  if (element.textContent !== text) element.textContent = text;
};
const rewardModel = (u: number) => 1 - Math.exp(-3 * u);
const klPenalty = (u: number) => 0.2 * u * u;
const netReward = (u: number) => rewardModel(u) - klPenalty(u);
const netRewardGradient = (u: number) => 3 * Math.exp(-3 * u) - 0.4 * u;
/** Exponential punch from the most recent timestamp; pure function of t. */
function recentHit(times: number[], t: number, decay: number, strength = 1): number {
  let low = 0;
  let high = times.length - 1;
  let found = -1;
  while (low <= high) {
    const mid = (low + high) >> 1;
    if (times[mid] <= t) {
      found = times[mid];
      low = mid + 1;
    } else {
      high = mid - 1;
    }
  }
  return found < 0 ? 0 : Math.exp(-(t - found) * decay) * strength;
}

class ChorusScene extends BaseScene {
  readonly id = 'S05';
  readonly title = 'CHORUS 1';

  private section!: SectionCue;
  private lines = new Map<number, LyricCue>();
  private lineTokens = new Map<number, GPTToken[]>();
  private lineNumbers: number[] = [];
  private tokenElements: HTMLElement[] = [];
  private tokenRows: HTMLElement[] = [];
  private headCells = new Map<string, HTMLElement>();
  private headBars = new Map<string, HTMLElement>();
  private headLayerLabels = new Map<number, HTMLElement>();
  private headStats = new Map<string, AttentionStats>();
  private headSweep!: HTMLDivElement;
  private headComparison!: HTMLElement;
  private matrixInfo!: HTMLElement;
  private weightReadout: HTMLElement[] = [];
  private weightHost!: HTMLElement;
  private detailInset!: HTMLElement;
  private detailHeadTag!: HTMLElement;
  private detailDims!: HTMLElement;
  private detailCells: HTMLElement[] = [];
  private detailColumnHeads: HTMLElement[] = [];
  private detailRowLabels: HTMLElement[] = [];
  private detailLive!: HTMLElement;
  private detailLiveCell!: HTMLElement;
  private detailLiveRow!: HTMLElement;
  private detailLanes: { label: HTMLElement; values: HTMLElement[]; bars: HTMLElement[] }[] = [];
  private detailBlockStart = 0;
  private qkvLabelSprites: THREE.Sprite[] = [];
  private openingPanel!: HTMLElement;
  private processStep!: HTMLElement;
  private processTitle!: HTMLElement;
  private processNote!: HTMLElement;
  private processLanes: ProcessLane[] = [];
  private processRail: HTMLElement[] = [];
  private rankedKeys: AttentionRank[] = [];
  private stageTitle!: HTMLElement;
  private stageSubtitle!: HTMLElement;
  private tokenDeck!: HTMLElement;
  private deckStatus!: HTMLElement;
  private deckLegend!: HTMLElement;
  private headDeck!: HTMLElement;
  private attentionCaption!: HTMLElement;
  private attentionLegend!: HTMLElement;
  private cityReadout!: HTMLElement;
  private executionPanel!: HTMLElement;
  private executionCode!: HTMLElement;
  private executionTyped!: HTMLElement;
  private executionCursor!: HTMLElement;
  private executionStatus!: HTMLElement;
  private executionEchoLine!: HTMLElement;
  private particleField!: ParticleField;
  private motionHud!: MotionHud;
  private rewardEquation!: HTMLElement;
  private rewardDefinition!: HTMLElement;
  private rewardAdvantageBar!: HTMLElement;
  private rewardAdvantageValue!: HTMLElement;
  private rewardPanel!: HTMLElement;
  private rewardClip!: SVGRectElement;
  private rewardMarkerLine!: SVGLineElement;
  private rewardMarkerDot!: SVGCircleElement;
  private rewardTracer!: SVGCircleElement;
  private rewardTracerTail!: SVGPathElement;
  private rewardPeakDot!: SVGCircleElement;
  private rewardPeakHalo!: SVGCircleElement;
  private rewardValues!: HTMLElement;
  private rewardRawBar!: HTMLElement;
  private rewardKlBar!: HTMLElement;
  private rewardNetBar!: HTMLElement;
  private rewardRawValue!: HTMLElement;
  private rewardKlValue!: HTMLElement;
  private rewardNetValue!: HTMLElement;
  private rewardDerivative!: HTMLElement;
  private rewardRegime!: SVGTextElement;
  private rewardGradientLine!: SVGLineElement;
  private rewardStepDots: SVGCircleElement[] = [];
  private rewardSurface = new THREE.Group();
  private rewardSurfaceFadeMaterials: { material: THREE.Material; base: number }[] = [];
  private rewardGraphTracer!: THREE.Mesh;
  private rewardPeakMarker!: THREE.Mesh;
  private layoutScale = 1;
  private rewardUStar = 0;
  private rewardUMax = 0;
  private stimulationStart = 0;
  private selectorStart = 0;
  private rewardX = (u: number) => 58 + (u / this.rewardUMax) * 526;
  private rewardY = (value: number) => 220 - ((value + 0.08) / 1.13) * 178;

  private transformer = new THREE.Group();
  private tokenRing = new THREE.Group();
  private openingRig = new THREE.Group();
  private openingHalo!: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  private openingCore!: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private openingRings: THREE.Mesh[] = [];
  private openingTicks!: THREE.LineSegments;
  private spatialLayers = new THREE.Group();
  private layerNodes!: THREE.InstancedMesh;
  private layerConnections!: THREE.LineSegments;
  private layerNodePositions: THREE.Vector3[] = [];
  private layerAnchors: THREE.Vector3[][] = [];
  private layerPackets!: THREE.InstancedMesh;
  private layerFrames: THREE.LineLoop[] = [];
  private tokenNodes!: THREE.InstancedMesh;
  private tokenPositions: THREE.Vector3[] = [];
  private queryMarker!: THREE.Mesh;
  private attentionTexture!: THREE.CanvasTexture;
  private attentionPlane!: THREE.Mesh;
  private attentionGlow!: THREE.Mesh;
  private attentionScan!: THREE.Mesh;
  private attentionKeyScan!: THREE.Mesh;
  private attentionFutureBoundary!: THREE.Mesh;
  private attentionArcs!: THREE.LineSegments;
  private attentionArcEcho!: THREE.LineSegments;
  private arcPositions!: THREE.Float32BufferAttribute;
  private arcColors!: THREE.Float32BufferAttribute;
  private attentionPaths: AttentionArcPath[] = [];
  private ringLine!: THREE.Line;
  private outerRing!: THREE.Mesh;
  private frameEdges!: THREE.LineSegments;
  private queryRings: THREE.Mesh[] = [];
  private qkvRings: THREE.Mesh[] = [];
  private qkvTriad = new THREE.Group();
  private qkvArrows: THREE.Group[] = [];
  private qkvArrowParts: { shaft: THREE.Mesh; tip: THREE.Mesh; material: THREE.MeshBasicMaterial }[] = [];
  private headFan!: THREE.LineSegments;
  private headFanPositions!: THREE.Float32BufferAttribute;
  private headFanColors!: THREE.Float32BufferAttribute;
  private headFanDial!: THREE.Mesh;
  private detailPlate!: THREE.Mesh;
  private detailAxis = new THREE.Vector3();
  private detailUp = new THREE.Vector3(0, 1, 0);
  private detailFanColor = new THREE.Color();
  private tokenStreams!: THREE.InstancedMesh;
  private tokenStreamSeeds: TokenStreamSeed[] = [];
  private tokenPackets!: THREE.InstancedMesh;
  private querySweep!: THREE.Mesh;
  private querySweepTrails: THREE.Mesh[] = [];
  private handoffFlash!: HTMLElement;
  private executionFlash!: HTMLElement;
  private cityTraffic!: THREE.InstancedMesh;
  private cityTrafficSeeds: { x: number; phase: number; speed: number; length: number; lane: number }[] = [];
  private citySigns!: THREE.InstancedMesh;
  private packetPoint = new THREE.Vector3();
  private packetAhead = new THREE.Vector3();
  private packetTangent = new THREE.Vector3();
  private packetAxis = new THREE.Vector3(0, 0, 1);
  private packetColor = new THREE.Color();
  private packetHighlight = new THREE.Color('#fff0b3');
  private streamOrigin = new THREE.Vector3();
  private streamDirection = new THREE.Vector3();
  private lastHead = '';
  private lastQuery = -1;
  private readonly selectedLayerSet = new Set(GPT2.metadata.selectedLayers);
  private readonly lineIndexByNumber = new Map<number, number>();
  private rigFadeMaterials: { material: THREE.Material; base: number }[] = [];

  private city = new THREE.Group();
  private buildings!: THREE.InstancedMesh;
  private cityCrowns!: THREE.InstancedMesh;
  private cityTiers!: THREE.InstancedMesh;
  private cityTiers2!: THREE.InstancedMesh;
  private cityBeacons!: THREE.InstancedMesh;
  private cityDust!: THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial>;
  private citySky!: THREE.Mesh<THREE.SphereGeometry, THREE.ShaderMaterial>;
  private cityDustBase = new Float32Array(0);
  private cityDustPhases = new Float32Array(0);
  private portalRings: THREE.Mesh[] = [];
  private portalGlow!: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private buildingMaterial!: THREE.ShaderMaterial;
  private buildingSpecs: { x: number; z: number; width: number; depth: number; band: number; crown: number; yaw: number }[] = [];
  private cityEnergy!: THREE.InstancedBufferAttribute;
  private cityFadeMaterials: { material: THREE.Material; base: number }[] = [];
  private portalMaterial!: THREE.LineBasicMaterial;
  private cityStart = 0;
  private satisfactionStart = 0;
  private executionStart = 0;
  private simulationStart = 0;
  private trappedStart = 0;
  private dummy = new THREE.Object3D();

  private tokenTunnel = new THREE.Group();
  private simulationShell = new THREE.Group();
  private simulationShellLayers: THREE.Group[] = [];
  private tunnelNodes!: THREE.InstancedMesh;
  private tunnelConnection!: THREE.Line;
  private tunnelTitle!: THREE.Mesh;
  private tunnelExit!: THREE.Mesh;
  private tunnelExitHalo!: THREE.Mesh;
  private tunnelPositions: THREE.Vector3[] = [];
  private tunnelSpeedSeeds: TunnelSpeedSeed[] = [];
  private tunnelSpeedPositions!: THREE.Float32BufferAttribute;
  private tunnelFadeMaterials: { material: THREE.Material; base: number }[] = [];
  private shellFadeMaterials: { material: THREE.Material; base: number }[] = [];
  private tunnelTarget = new THREE.Vector3();
  private tunnelFocus = new THREE.Vector3(0, 1.65, -205);
  private executionRing!: THREE.Mesh;
  private executionEcho!: THREE.Mesh;
  private forward = new THREE.Vector3();
  private lookTarget = new THREE.Vector3();
  private preLookTarget = new THREE.Vector3();
  private cityLookTarget = new THREE.Vector3();
  private flightPoint = new THREE.Vector3();
  private flightAhead = new THREE.Vector3();
  private cameraFlightCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 17.5, 14.4),
    new THREE.Vector3(0.7, 19.5, -18),
    new THREE.Vector3(-0.9, 11.5, -52),
    new THREE.Vector3(0.8, 5.2, -88),
    new THREE.Vector3(-0.55, 3.3, -124),
    new THREE.Vector3(0.15, 2.6, -158),
    new THREE.Vector3(0, 2.2, -190),
  ], false, 'catmullrom', 0.35);

  constructor() {
    super(true, 42);
  }

  init(ctx: SceneContext): void {
    super.init(ctx);
    this.section = ctx.cues.sections.find(s => s.id === this.id) ?? (() => { throw new Error('S05 section cue is missing'); })();
    for (let line = this.section.lineStart; line <= this.section.lineEnd; line++) {
      const cue = ctx.cues.lyrics.find(c => c.line === line);
      if (!cue) throw new Error(`S05 lyric cue L${line} is missing`);
      this.lines.set(line, cue);
      this.lineTokens.set(line, GPT2.tokens.filter(token => token.line === line));
    }
    this.lineNumbers = [...this.lines.keys()];
    this.lineNumbers.forEach((line, index) => this.lineIndexByNumber.set(line, index));
    const [, stimulationLine, selectorLine, satisfactionLine, cityLine, executionLine, trappedLine, simulationLine] = this.lineNumbers;
    this.stimulationStart = this.keyword(stimulationLine, 'STIMULATIONS').start;
    this.selectorStart = this.cue(selectorLine).start;
    this.satisfactionStart = this.keyword(satisfactionLine, 'SATISFACTION').start;
    this.cityStart = this.lines.get(cityLine)!.start;
    this.executionStart = this.keyword(executionLine, 'EXECUTION').start;
    this.trappedStart = this.lines.get(trappedLine)!.start;
    this.simulationStart = this.lines.get(simulationLine)!.start;
    this.rewardUStar = this.solveRewardPeak();
    this.rewardUMax = this.rewardUStar * 1.7;
    this.validateDataset();
    this.buildStyle();
    this.buildOverlay();
    this.buildReward();
    this.buildRewardSurface();
    this.buildTransformer();
    this.buildCity();
    this.buildMotion();
    this.update(this.section.start, ctx);
  }

  private buildMotion(): void {
    this.particleField = new ParticleField(this.scene, {
      count: 320,
      color: '#8fb7c8',
      size: 0.062,
      bounds: new THREE.Vector3(7.4, 3.7, 2.8),
      speed: 0.2,
      opacity: 0.26,
      seed: 0x05c105,
    });
    this.particleField.points.position.set(-2.35, -0.25, 0);
    this.motionHud = new MotionHud(this.overlay, {
      label: 'GPT-2 / CAUSAL ATTENTION',
      code: 'PACKETS / A[q,k]',
      accent: '#e6b52e',
    });
    this.addDisposer(() => this.particleField.dispose());
    this.addDisposer(() => this.motionHud.dispose());
  }

  private validateDataset(): void {
    const { metadata, tokens, attention } = GPT2;
    const n = metadata.attentionShape[0];
    if (metadata.n_ctx !== 1024 || !tokens.length || metadata.attentionShape[1] !== tokens.length) {
      throw new Error('GPT-2 dataset metadata does not match the stored passage');
    }
    for (const token of tokens) {
      if (!Number.isInteger(token.id) || typeof token.string !== 'string' || typeof token.decoded !== 'string') {
        throw new Error('GPT-2 dataset contains an invalid token');
      }
    }
    for (const key of metadata.attentionKeysInOrder) {
      const matrix = attention[key];
      if (!matrix || matrix.length !== n) throw new Error(`Missing GPT-2 attention matrix ${key}`);
      for (let q = 0; q < n; q++) {
        if (matrix[q].length !== n) throw new Error(`Invalid GPT-2 attention row ${key}[${q}]`);
        for (let k = 0; k < n; k++) {
          const weight = matrix[q][k];
          if (!Number.isFinite(weight) || weight < 0 || weight > 1 || (k > q && weight !== 0)) {
            throw new Error(`Invalid causal attention weight ${key}[${q}][${k}]`);
          }
        }
      }
    }
  }

  private cue(line: number): LyricCue {
    return this.lines.get(line)!;
  }

  private keyword(line: number, text: string) {
    const hit = this.cue(line).keywords.find(k => k.text.toUpperCase() === text);
    if (!hit) throw new Error(`Missing ${text} keyword cue on L${line}`);
    return hit;
  }

  private activeLine(t: number): number {
    let line = this.lineNumbers[0];
    for (const candidate of this.lineNumbers) {
      if (t >= this.cue(candidate).start) line = candidate;
      else break;
    }
    return line;
  }

  private solveRewardPeak(): number {
    let lo = 0;
    let hi = 2;
    for (let i = 0; i < 80; i++) {
      const u = (lo + hi) / 2;
      if (3 * Math.exp(-3 * u) - 0.4 * u > 0) lo = u;
      else hi = u;
    }
    return (lo + hi) / 2;
  }

  private buildStyle(): void {
    const style = document.createElement('style');
    style.textContent = `
      .scene-S05 .s05-token-deck{position:absolute;left:4%;top:11.5%;width:min(780px,66%);z-index:3;padding:6px 10px 7px;background:linear-gradient(90deg,#05070ac9,#07111bb4 62%,#05070a8e);border-top:1px solid #eee7d538;border-bottom:1px solid #eee7d538;font:400 clamp(9px,.48vw,12px)/1.35 'IBM Plex Mono',monospace;font-variant-numeric:tabular-nums;color:#c9d8d4;letter-spacing:.02em}
      .scene-S05 .s05-deck-head{display:flex;justify-content:space-between;gap:10px;align-items:baseline;margin-bottom:3px;color:#eee7d5;letter-spacing:.16em;text-transform:uppercase}
      .scene-S05 .s05-deck-head strong{font-weight:500;color:#e6b52e}
      .scene-S05 .s05-deck-status{display:flex;justify-content:space-between;gap:10px;align-items:baseline;min-width:0;margin-bottom:3px}
      .scene-S05 .s05-deck-caption{flex:0 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#e6b52e;letter-spacing:.04em}
      .scene-S05 .s05-deck-matrix{flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;text-align:right;color:#c9d8d4;letter-spacing:.03em}
      .scene-S05 .s05-token-row{display:flex;align-items:center;gap:3px;min-height:16px;padding:0;border-left:2px solid transparent;opacity:.46;white-space:nowrap;overflow:hidden;will-change:transform,opacity}
      .scene-S05 .s05-token-deck.is-opening .s05-token-row.is-future{display:none}
      .scene-S05 .s05-token-deck.is-opening .s05-token-row:not(.is-active-line){display:none}
      .scene-S05 .s05-token-row.is-active-line{opacity:1;border-left-color:var(--line-color)}
      .scene-S05 .s05-line-id{flex:0 0 34px;color:var(--line-color);letter-spacing:.1em}
      .scene-S05 .s05-token{display:inline-block;padding:0 4px;border:1px solid #a8c5d322;background:#09131d88;white-space:pre;color:#b7c9c7;transform-origin:left center}
      .scene-S05 .s05-token.is-current{color:#fff;border-color:#e6b52e;background:#e6b52e1c;box-shadow:0 0 12px #e6b52e33;transform:scale(var(--query-pulse,1))}
      .scene-S05 .s05-deck-legend{display:flex;gap:8px;margin-top:3px;color:#718897;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;letter-spacing:.02em}
      .scene-S05 .s05-deck-legend .s05-attention-legend{flex:0 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#718897;font:inherit;letter-spacing:inherit}
      .scene-S05 .s05-stage-title{position:absolute;left:4%;top:7.6%;z-index:3;font:500 clamp(10px,.72vw,15px)/1.4 'IBM Plex Mono',monospace;letter-spacing:.2em;color:#eee7d5;text-transform:uppercase}
      .scene-S05 .s05-stage-subtitle{position:absolute;left:4%;top:9.4%;z-index:3;font:400 clamp(9px,.48vw,12px)/1.4 'IBM Plex Mono',monospace;letter-spacing:.08em;color:#8fa7b5}
      .scene-S05 .s05-opening-panel{position:absolute;left:4%;top:24.5%;width:19%;z-index:3;padding:5px 8px 6px;background:linear-gradient(110deg,#05070ac4,#07111ba8);border:1px solid #316ac447;border-left:2px solid #e6b52e;font:400 clamp(8.5px,.44vw,11px)/1.3 'IBM Plex Mono',monospace;font-variant-numeric:tabular-nums;color:#c9d8d4;pointer-events:none;will-change:transform,opacity}
      .scene-S05 .s05-opening-panel[data-mode="mask"]{border-left-color:#316ac4}
      .scene-S05 .s05-opening-panel[data-mode="compare"]{border-left-color:#db493b}
      .scene-S05 .s05-process-head{display:flex;align-items:baseline;gap:9px;margin-bottom:5px;letter-spacing:.12em;text-transform:uppercase}
      .scene-S05 .s05-process-step{color:#e6b52e;white-space:nowrap}
      .scene-S05 .s05-process-title{color:#eee7d5;font-weight:500}
      .scene-S05 .s05-process-rail{display:grid;grid-template-columns:repeat(4,1fr);gap:3px;height:2px;margin-bottom:6px}
      .scene-S05 .s05-process-rail i{background:#316ac433}
      .scene-S05 .s05-process-rail i.is-done{background:#316ac4aa}
      .scene-S05 .s05-process-rail i.is-active{background:#e6b52e;box-shadow:0 0 8px #e6b52e77}
      .scene-S05 .s05-process-lanes{display:grid;gap:3px}
      .scene-S05 .s05-process-lane{display:grid;grid-template-columns:42px minmax(0,1fr) 92px;gap:6px;align-items:center;min-width:0}
      .scene-S05 .s05-process-label{color:#718897;letter-spacing:.08em}
      .scene-S05 .s05-process-value{color:#eee7d5;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
      .scene-S05 .s05-process-detail{color:#8fa7b5;text-align:right;white-space:nowrap}
      .scene-S05 .s05-process-meter{grid-column:2/-1;height:2px;margin-top:-2px;background:#8fb7c817;overflow:hidden}
      .scene-S05 .s05-process-meter b{display:block;width:calc(var(--process-fill,0)*100%);height:100%;background:linear-gradient(90deg,#316ac4,#e6b52e);transform-origin:left center;will-change:transform}
      .scene-S05 .s05-opening-panel[data-mode="mask"] .s05-process-meter b{background:linear-gradient(90deg,#316ac4,#db493b)}
      .scene-S05 .s05-opening-panel[data-mode="compare"] .s05-process-meter b{background:linear-gradient(90deg,#db493b,#e6b52e)}
      .scene-S05 .s05-process-note{margin-top:6px;color:#8fa7b5;white-space:normal;line-height:1.25;letter-spacing:.02em}
      .scene-S05 .s05-head-deck{position:absolute;right:2.5%;top:32%;z-index:3;display:grid;gap:3px;padding:6px 8px;background:#05070ae6;border:1px solid #316ac447;font:400 clamp(8.5px,.44vw,11px)/1.25 'IBM Plex Mono',monospace;font-variant-numeric:tabular-nums;box-shadow:0 0 24px #04060bcc}
      .scene-S05 .s05-head-row{position:relative;display:grid;grid-template-columns:clamp(30px,2.1vw,42px) repeat(5,clamp(28px,2.3vw,46px));gap:3px;align-items:center}
      .scene-S05 .s05-head-sweep{position:absolute;top:0;left:0;width:3px;height:clamp(16px,1.5vw,24px);z-index:2;pointer-events:none;border-radius:2px;background:linear-gradient(transparent,#eee7d5 12%,#e6b52e 50%,#eee7d5 88%,transparent);box-shadow:0 0 8px #e6b52e,0 0 22px #e6b52e88;transform-origin:center;will-change:left,top,transform}
      .scene-S05 .s05-layer{color:#8fa7b5;letter-spacing:.1em}
      .scene-S05 .s05-layer.is-active-layer{color:#e6b52e}
      .scene-S05 .s05-head{display:grid;gap:2px;text-align:center;padding:3px 4px;color:#8196a5;border:1px solid #8196a522}
      .scene-S05 .s05-head-meter{height:2px;background:#8196a522;overflow:hidden}
      .scene-S05 .s05-head-meter b{display:block;width:calc(var(--head-weight,0)*100%);height:100%;background:#8fb7c8;transform-origin:left center}
      .scene-S05 .s05-head.is-active{color:#05070a;background:#e6b52e;border-color:#e6b52e;box-shadow:0 0 14px #e6b52e44}
      .scene-S05 .s05-head.is-active .s05-head-meter{background:#05070a33}
      .scene-S05 .s05-head.is-active .s05-head-meter b{background:#05070a}
      .scene-S05 .s05-head-compare{grid-column:1/-1;padding-top:3px;border-top:1px solid #316ac433;color:#8fa7b5;letter-spacing:.03em;white-space:nowrap}
      .scene-S05 .s05-weight-readout{position:absolute;right:2.5%;top:56%;width:20%;z-index:3;display:grid;gap:1px;padding:5px 7px;background:#05070ae0;border:1px solid #316ac433;font:400 clamp(8.5px,.44vw,11px)/1.2 'IBM Plex Mono',monospace;font-variant-numeric:tabular-nums;color:#c9d8d4}
      .scene-S05 .s05-reward-equation{position:absolute;left:4%;top:36.7%;max-width:44%;z-index:4;padding:6px 10px 5px;background:linear-gradient(100deg,#05070af2,#07111bf0);border-left:2px solid #e6b52e;font-size:clamp(11px,.9vw,20px)!important;color:#eee7d5;will-change:transform,opacity}
      .scene-S05 .s05-reward-definition{position:absolute;left:4%;top:39.8%;max-width:44%;z-index:4;padding:3px 10px 4px;background:#05070ae6;border-left:2px solid #316ac4;font-size:clamp(9px,.62vw,14px)!important;color:#c9d8d4;will-change:transform,opacity}
      .scene-S05 .s05-reward-panel{position:absolute;left:4%;top:42.5%;width:43%;z-index:3;padding:10px 12px 8px;background:linear-gradient(135deg,#05070ae8,#07111bba);border:1px solid #eee7d52b;font:400 clamp(9px,.48vw,12px)/1.4 'IBM Plex Mono',monospace;font-variant-numeric:tabular-nums;transform-origin:left center;will-change:transform,box-shadow}
      .scene-S05 .s05-reward-panel.is-building{border-color:#e6b52e80;box-shadow:0 0 42px #e6b52e1f,inset 0 0 24px #e6b52e0a}
      .scene-S05 .s05-reward-head{display:flex;justify-content:space-between;color:#e6b52e;letter-spacing:.14em;text-transform:uppercase}
      .scene-S05 .s05-reward-panel svg{display:block;width:100%;height:auto;max-height:310px;margin-top:4px;overflow:visible}
      .scene-S05 .s05-reward-legend{display:flex;gap:18px;color:#9fb1ba;letter-spacing:.05em}
      .scene-S05 .s05-reward-legend i{display:inline-block;width:14px;height:2px;margin-right:6px;vertical-align:middle}
      .scene-S05 .s05-reward-values{display:flex;justify-content:space-between;margin-top:5px;color:#d7ded8}
      .scene-S05 .s05-reward-decomposition{display:grid;gap:3px;margin-top:7px;padding-top:6px;border-top:1px solid #eee7d51c}
      .scene-S05 .s05-reward-decomposition>div{display:grid;grid-template-columns:38px minmax(0,1fr) 58px;gap:7px;align-items:center}
      .scene-S05 .s05-reward-decomposition span{color:#8fa7b5}
      .scene-S05 .s05-reward-decomposition i{height:3px;background:#eee7d512;overflow:hidden}
      .scene-S05 .s05-reward-decomposition b{display:block;width:100%;height:100%;transform-origin:left center;will-change:transform}
      .scene-S05 .s05-reward-decomposition strong{color:#d7ded8;font-weight:400;text-align:right}
      .scene-S05 .s05-advantage{display:grid;grid-template-columns:96px minmax(0,1fr) 58px;gap:7px;align-items:center;margin-top:5px;color:#8fa7b5;letter-spacing:.04em}
      .scene-S05 .s05-advantage>i{position:relative;height:6px;background:#eee7d512;overflow:hidden}
      .scene-S05 .s05-advantage>i::after{content:'';position:absolute;left:50%;top:0;bottom:0;width:1px;background:#eee7d566}
      .scene-S05 .s05-advantage b{position:absolute;top:0;bottom:0;left:50%;width:0;background:#db493b;transform-origin:left center;will-change:width,transform}
      .scene-S05 .s05-advantage strong{color:#d7ded8;font-weight:400;text-align:right;font-variant-numeric:tabular-nums}
      .scene-S05 .s05-reward-gradient{display:flex;justify-content:space-between;margin-top:6px;color:#8fa7b5;letter-spacing:.04em}
      .scene-S05 .s05-reward-gradient strong{color:#e6b52e;font-weight:400}
      .scene-S05 .s05-city-readout{position:absolute;left:4%;top:79.5%;z-index:3;font:400 clamp(8.5px,.46vw,11px)/1.6 'IBM Plex Mono',monospace;font-variant-numeric:tabular-nums;letter-spacing:.06em;color:#b9cbd2}
      .scene-S05 .s05-execution-panel{position:absolute;left:50%;top:39%;z-index:5;width:min(560px,54vw);padding:18px 22px;transform:translateX(-50%);background:#07090ce8;border:1px solid #db493b99;box-shadow:0 0 60px #db493b26;font:400 clamp(9px,.62vw,14px)/1.6 'IBM Plex Mono',monospace;color:#e7eee6}
      .scene-S05 .s05-execution-kicker{color:#db493b;letter-spacing:.22em;font-size:.78em;margin-bottom:10px}
      .scene-S05 .s05-execution-code{color:#fff;white-space:pre;font-size:1.25em}
      .scene-S05 .s05-execution-prompt{color:#e6b52e}
      .scene-S05 .s05-execution-cursor{display:inline-block;width:.56em;height:1.04em;margin-left:3px;vertical-align:-.13em;background:#e6b52e;box-shadow:0 0 12px #e6b52e99;transform-origin:center}
      .scene-S05 .s05-execution-status{margin-top:10px;color:#e6b52e;letter-spacing:.08em}
      .scene-S05 .s05-execution-echo{min-height:1.4em;margin-top:5px;color:#8fa7b5;font-size:.72em;letter-spacing:.06em;white-space:pre}
      .scene-S05 .s05-detail-inset{position:absolute;right:2%;top:65.8%;width:23.5%;max-width:452px;z-index:3;padding:5px 7px 5px;background:linear-gradient(158deg,#05070af5,#07111bf0 72%,#05070aef);border:1px solid #316ac452;border-top:1px solid #e6b52e5c;font:400 clamp(7.5px,.44vw,10.5px)/1.2 'IBM Plex Mono',monospace;font-variant-numeric:tabular-nums;color:#c9d8d4;box-shadow:0 0 26px #04060bd9,inset 0 0 30px #316ac40a;will-change:opacity,transform;overflow:hidden}
      .scene-S05 .s05-detail-head{display:flex;align-items:baseline;justify-content:space-between;gap:8px;margin-bottom:2px;color:#eee7d5;letter-spacing:.1em;text-transform:uppercase;white-space:nowrap}
      .scene-S05 .s05-detail-head strong{color:#e6b52e;font-weight:500;letter-spacing:.03em;text-transform:none;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
      .scene-S05 .s05-detail-dims{color:#8fa7b5;letter-spacing:.02em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
      .scene-S05 .s05-detail-grid{display:grid;grid-template-columns:clamp(16px,1.15vw,22px) repeat(8,minmax(0,1fr));gap:1px;margin-top:3px}
      .scene-S05 .s05-detail-grid span{display:flex;align-items:center;justify-content:center;min-width:0;overflow:hidden;white-space:nowrap;color:#718897}
      .scene-S05 .s05-detail-grid span.is-corner{color:#4d616e;font-size:.9em;letter-spacing:-.03em}
      .scene-S05 .s05-detail-grid span.is-head{height:clamp(9px,.85vh,12px);background:#0b1622a8;color:#8fa7b5;font-size:.9em}
      .scene-S05 .s05-detail-grid span.is-row{height:clamp(9px,.85vh,12px);justify-content:flex-end;padding-right:2px;background:#0b1622a8;color:#8fa7b5}
      .scene-S05 .s05-detail-grid span.is-row.is-query{color:#e6b52e}
      .scene-S05 .s05-detail-grid span.is-cell{height:clamp(13px,1.6vh,18px);background:#ffffff;color:#05070a;font-weight:500;font-size:clamp(7.5px,.46vw,10px);letter-spacing:-.01em}
      .scene-S05 .s05-detail-grid span.is-cell.is-query{outline:1px solid #e6b52e;outline-offset:-1px}
      .scene-S05 .s05-detail-grid span.is-cell.is-zero{background:#ffffff05;color:#465b68;font-weight:400}
      .scene-S05 .s05-detail-live{display:flex;justify-content:space-between;gap:8px;margin-top:3px;color:#a9bdc5;white-space:nowrap;overflow:hidden}
      .scene-S05 .s05-detail-live strong{color:#e6b52e;font-weight:400}
      .scene-S05 .s05-detail-lanes{display:grid;gap:2px;margin-top:3px;padding-top:3px;border-top:1px solid #eee7d51a}
      .scene-S05 .s05-detail-lane{display:grid;grid-template-columns:clamp(34px,2.5vw,46px) minmax(0,1fr);gap:4px;align-items:center}
      .scene-S05 .s05-detail-lane>span{color:#8fa7b5;white-space:nowrap;overflow:hidden;letter-spacing:.02em}
      .scene-S05 .s05-detail-cols{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:1px}
      .scene-S05 .s05-detail-comp{position:relative;min-width:0;padding:0 1px;text-align:center;background:#ffffff05;overflow:hidden}
      .scene-S05 .s05-detail-comp b{display:block;font-weight:400;font-size:clamp(7px,.42vw,9px);line-height:1.15;color:#d7ded8;white-space:nowrap;overflow:hidden}
      .scene-S05 .s05-detail-comp i{display:block;height:2px;margin:1px 0;background:#8fb7c81c;overflow:hidden}
      .scene-S05 .s05-detail-comp i em{display:block;height:100%;width:calc(var(--v,0)*100%);background:#8fb7c8;transform-origin:left center}
      .scene-S05 .s05-detail-lane[data-lane="Q"] i em{background:#e6b52e}
      .scene-S05 .s05-detail-lane[data-lane="K"] i em{background:#5b8fd6}
      .scene-S05 .s05-detail-lane[data-lane="V"] i em{background:#db493b}
      .scene-S05 .s05-detail-mathline{display:flex;align-items:center;justify-content:space-between;gap:6px;margin-top:2px;padding-top:2px;border-top:1px solid #eee7d51a;color:#eee7d5;white-space:nowrap;overflow:hidden}
      .scene-S05 .s05-detail-mathline .equation{font-size:clamp(9px,.7vw,16px);line-height:1.1;color:#eee7d5;white-space:nowrap;text-shadow:none}
      .scene-S05 .s05-detail-mathline .katex-display{margin:0}
      .scene-S05 .s05-detail-mathline strong{color:#e6b52e;font-weight:400;white-space:nowrap}
      .scene-S05 .s05-detail-note{margin-top:1px;color:#74909d;font-size:1em;letter-spacing:.005em;white-space:nowrap;overflow:hidden}
      .scene-S05 .s05-detail-grid span.is-cell.is-scan{box-shadow:inset 0 0 0 1px #8fb7c8}
      .scene-S05 .s05-detail-comp.is-scan{background:#8fb7c81f;outline:1px solid #8fb7c855}
      @media (max-height:820px){.scene-S05 .s05-reward-panel svg{max-height:190px}.scene-S05 .s05-detail-inset{top:68.6%;width:20%;padding:4px 6px;font-size:7px;line-height:1.12}.scene-S05 .s05-detail-grid{margin-top:2px}.scene-S05 .s05-detail-grid span.is-cell{height:9px;font-size:6.2px}.scene-S05 .s05-detail-grid span.is-head,.scene-S05 .s05-detail-grid span.is-row{height:8px;font-size:6.3px}.scene-S05 .s05-detail-dims{font-size:6.2px}.scene-S05 .s05-detail-live{margin-top:2px;font-size:6.5px}.scene-S05 .s05-detail-lanes{gap:1px;margin-top:2px;padding-top:2px}.scene-S05 .s05-detail-lane{grid-template-columns:30px minmax(0,1fr);gap:3px}.scene-S05 .s05-detail-mathline .equation{font-size:7.5px}.scene-S05 .s05-detail-comp b{font-size:6.2px}.scene-S05 .s05-detail-note{display:none}}
      @media (max-width:1100px){.scene-S05 .s05-process-lane{grid-template-columns:30px minmax(0,1fr) 64px;gap:4px}.scene-S05 .s05-head-row{grid-template-columns:30px repeat(5,28px);gap:3px}.scene-S05 .s05-head-compare{white-space:normal;line-height:1.25}.scene-S05 .s05-weight-readout{width:20%}}
      @media (max-height:700px),(max-width:1100px){.scene-S05 .section-index{top:7%}.scene-S05 .s05-stage-title{top:6.5%}.scene-S05 .s05-stage-subtitle{top:10.2%}.scene-S05 .s05-token-deck{top:12.5%;padding:4px 8px 5px}.scene-S05 .s05-deck-head{margin-bottom:2px}.scene-S05 .s05-deck-status{margin-bottom:2px}.scene-S05 .s05-token-row{min-height:15px}.scene-S05 .s05-deck-legend{margin-top:2px}.scene-S05 .s05-opening-panel{top:24.5%;padding:4px 6px 5px}.scene-S05 .s05-process-head{margin-bottom:3px}.scene-S05 .s05-process-rail{display:none}.scene-S05 .s05-process-lanes{gap:2px}.scene-S05 .s05-process-note{display:none}.scene-S05 .s05-reward-equation{top:37%;font-size:9px!important}.scene-S05 .s05-reward-definition{top:41.5%;font-size:7.5px!important}.scene-S05 .s05-reward-panel{top:45.3%;width:39%;padding:5px 8px 4px}.scene-S05 .s05-reward-panel svg{max-height:104px;margin-top:2px}.scene-S05 .s05-reward-head{font-size:6.5px}.scene-S05 .s05-reward-legend{gap:10px;margin-top:2px}.scene-S05 .s05-reward-values{margin-top:2px}.scene-S05 .s05-reward-decomposition{gap:2px;margin-top:4px;padding-top:4px}.scene-S05 .s05-reward-decomposition>div{grid-template-columns:30px minmax(0,1fr) 48px;gap:5px}.scene-S05 .s05-advantage{grid-template-columns:78px minmax(0,1fr) 48px;gap:5px;margin-top:3px}.scene-S05 .s05-reward-gradient{margin-top:3px}}
      @media (min-width:1101px) and (max-height:700px){.scene-S05 .s05-reward-panel svg{max-height:62px}}
      @media (max-width:1100px){.scene-S05 .s05-detail-inset{width:20%;top:66.6%;padding:4px 6px;font-size:6.8px;line-height:1.12}.scene-S05 .s05-detail-grid span.is-cell{height:9px;font-size:5.8px}.scene-S05 .s05-detail-grid span.is-head,.scene-S05 .s05-detail-grid span.is-row{height:8px;font-size:5.8px}.scene-S05 .s05-detail-dims{font-size:5.7px}.scene-S05 .s05-detail-live{margin-top:2px;font-size:6px}.scene-S05 .s05-detail-lanes{gap:1px;margin-top:2px;padding-top:2px}.scene-S05 .s05-detail-lane{grid-template-columns:26px minmax(0,1fr);gap:2px}.scene-S05 .s05-detail-mathline .equation{font-size:6.8px}.scene-S05 .s05-detail-comp b{font-size:5.6px}.scene-S05 .s05-detail-note{display:none}}
    `;
    this.overlay.append(style);
  }

  private buildOverlay(): void {
    this.stageTitle = document.createElement('div');
    this.stageTitle.className = 's05-stage-title';
    this.stageSubtitle = document.createElement('div');
    this.stageSubtitle.className = 's05-stage-subtitle';
    this.overlay.append(this.stageTitle, this.stageSubtitle);

    this.tokenDeck = document.createElement('div');
    this.tokenDeck.className = 's05-token-deck';
    const deckHead = document.createElement('div');
    deckHead.className = 's05-deck-head';
    const deckTitle = document.createElement('span');
    deckTitle.textContent = `${GPT2.metadata.modelSizeLabel} / ${GPT2.metadata.tokenizerKind} / real forward pass`;
    const deckCount = document.createElement('strong');
    deckCount.textContent = `${pad2(GPT2.tokens.length)} tokens / n_ctx ${GPT2.metadata.n_ctx}`;
    deckHead.append(deckTitle, deckCount);
    this.tokenDeck.append(deckHead);
    this.deckStatus = document.createElement('div');
    this.deckStatus.className = 's05-deck-status';
    this.tokenDeck.append(this.deckStatus);
    for (const [lineIndex, line] of this.lineNumbers.entries()) {
      const row = document.createElement('div');
      row.className = `s05-token-row${lineIndex > 3 ? ' is-future' : ''}`;
      row.style.setProperty('--line-color', PALETTE[line - this.lineNumbers[0]]);
      const lineId = document.createElement('span');
      lineId.className = 's05-line-id';
      lineId.textContent = `L${line}`;
      row.append(lineId);
      for (const token of this.lineTokens.get(line)!) {
        const chip = document.createElement('span');
        chip.className = 's05-token';
        chip.textContent = `${token.id} ${token.string}`;
        row.append(chip);
        this.tokenElements[token.index] = chip;
      }
      this.tokenRows.push(row);
      this.tokenDeck.append(row);
    }
    const deckLegend = document.createElement('div');
    deckLegend.className = 's05-deck-legend';
    deckLegend.textContent = 'Ġ space · Ċ newline · exact/unmodified BPE IDs';
    this.deckLegend = deckLegend;
    this.tokenDeck.append(deckLegend);
    this.overlay.append(this.tokenDeck);

    this.headDeck = document.createElement('div');
    this.headDeck.className = 's05-head-deck';
    for (const layer of GPT2.metadata.selectedLayers) {
      const row = document.createElement('div');
      row.className = 's05-head-row';
      const layerLabel = document.createElement('span');
      layerLabel.className = 's05-layer';
      layerLabel.textContent = `L${pad2(layer)}`;
      this.headLayerLabels.set(layer, layerLabel);
      row.append(layerLabel);
      for (const head of GPT2.metadata.selectedHeads) {
        const key = this.headKey(layer, head);
        const cell = document.createElement('span');
        cell.className = 's05-head';
        cell.innerHTML = `<span>H${pad2(head)}</span><i class="s05-head-meter" aria-hidden="true"><b></b></i>`;
        const bar = cell.querySelector<HTMLElement>('.s05-head-meter b')!;
        this.headCells.set(key, cell);
        this.headBars.set(key, bar);
        row.append(cell);
      }
      this.headDeck.append(row);
    }
    this.headComparison = document.createElement('div');
    this.headComparison.className = 's05-head-compare';
    this.headDeck.append(this.headComparison);
    this.headSweep = document.createElement('div');
    this.headSweep.className = 's05-head-sweep';
    this.headSweep.setAttribute('aria-hidden', 'true');
    this.headDeck.append(this.headSweep);
    this.overlay.append(this.headDeck);

    this.attentionCaption = document.createElement('div');
    this.attentionCaption.className = 's05-deck-caption';
    this.matrixInfo = document.createElement('div');
    this.matrixInfo.className = 's05-deck-matrix';
    this.deckStatus.append(this.attentionCaption, this.matrixInfo);
    this.attentionLegend = document.createElement('div');
    this.attentionLegend.className = 's05-attention-legend';
    this.attentionLegend.textContent = 'q↓/k→ · k>q = 0 · lum A[q,k]^0.35 · top 14 arcs, no renorm';
    this.deckLegend.append(document.createTextNode(' · '), this.attentionLegend);
    const weightTitle = document.createElement('div');
    weightTitle.textContent = 'TOP KEYS FOR THE CURRENT QUERY / exact stored probabilities';
    weightTitle.style.color = '#718897';
    this.weightReadout = Array.from({ length: 5 }, () => document.createElement('div'));
    this.weightHost = document.createElement('div');
    this.weightHost.className = 's05-weight-readout';
    this.weightHost.append(weightTitle, ...this.weightReadout);
    this.overlay.append(this.weightHost);
    this.buildAttentionDetailHud();
    this.overlay.append(this.detailInset);

    this.cityReadout = document.createElement('div');
    this.cityReadout.className = 's05-city-readout';
    this.overlay.append(this.cityReadout);

    this.executionPanel = document.createElement('div');
    this.executionPanel.className = 's05-execution-panel';
    const kicker = document.createElement('div');
    kicker.className = 's05-execution-kicker';
    kicker.textContent = 'FIRST EXECUTE CALL / 001';
    this.executionCode = document.createElement('div');
    this.executionCode.className = 's05-execution-code';
    this.executionCode.innerHTML = '<span class="s05-execution-prompt">&gt; </span><span class="s05-execution-typed"></span><span class="s05-execution-cursor" aria-hidden="true"></span>';
    this.executionTyped = this.executionCode.querySelector<HTMLElement>('.s05-execution-typed')!;
    this.executionCursor = this.executionCode.querySelector<HTMLElement>('.s05-execution-cursor')!;
    this.executionStatus = document.createElement('div');
    this.executionStatus.className = 's05-execution-status';
    this.executionEchoLine = document.createElement('div');
    this.executionEchoLine.className = 's05-execution-echo';
    this.executionEchoLine.setAttribute('aria-hidden', 'true');
    this.executionPanel.append(kicker, this.executionCode, this.executionStatus, this.executionEchoLine);
    this.overlay.append(this.executionPanel);
    this.executionPanel.style.opacity = '0';
    this.cityReadout.style.opacity = '0';

    this.executionFlash = document.createElement('div');
    this.executionFlash.style.cssText = 'position:absolute;inset:0;z-index:8;pointer-events:none;opacity:0;mix-blend-mode:screen;background:radial-gradient(circle at 50% 52%,rgba(255,236,190,.34),rgba(230,181,46,.16) 24%,rgba(219,73,59,.08) 48%,transparent 72%)';
    this.handoffFlash = document.createElement('div');
    this.handoffFlash.style.cssText = 'position:absolute;inset:0;z-index:9;pointer-events:none;opacity:0;mix-blend-mode:screen;background:radial-gradient(circle at 50% 50%,rgba(255,250,232,.9),rgba(230,181,46,.45) 32%,rgba(119,217,232,.18) 58%,transparent 78%)';
    this.overlay.append(this.executionFlash, this.handoffFlash);

    this.buildOpeningPanel();
    this.stageSubtitle.textContent = `${GPT2.metadata.modelSizeLabel} · ${GPT2.metadata.n_layer} layers · ${GPT2.metadata.n_head} heads · ${GPT2.metadata.attentionImplementation} attention`;
  }

  private buildOpeningPanel(): void {
    this.openingPanel = document.createElement('div');
    this.openingPanel.className = 's05-opening-panel';
    this.openingPanel.dataset.mode = 'embedding';
    this.openingPanel.innerHTML = `
      <div class="s05-process-head"><span class="s05-process-step"></span><strong class="s05-process-title"></strong></div>
      <div class="s05-process-rail" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
      <div class="s05-process-lanes"></div>
      <div class="s05-process-note"></div>
    `;
    this.processStep = this.openingPanel.querySelector<HTMLElement>('.s05-process-step')!;
    this.processTitle = this.openingPanel.querySelector<HTMLElement>('.s05-process-title')!;
    this.processNote = this.openingPanel.querySelector<HTMLElement>('.s05-process-note')!;
    this.processRail = Array.from(this.openingPanel.querySelectorAll<HTMLElement>('.s05-process-rail i'));
    const laneHost = this.openingPanel.querySelector<HTMLElement>('.s05-process-lanes')!;
    this.processLanes = Array.from({ length: 3 }, () => {
      const lane = document.createElement('div');
      lane.className = 's05-process-lane';
      const label = document.createElement('span');
      label.className = 's05-process-label';
      const value = document.createElement('strong');
      value.className = 's05-process-value';
      const detail = document.createElement('span');
      detail.className = 's05-process-detail';
      const meter = document.createElement('i');
      meter.className = 's05-process-meter';
      const bar = document.createElement('b');
      meter.append(bar);
      lane.append(label, value, detail, meter);
      laneHost.append(lane);
      return { label, value, detail, bar };
    });
    this.overlay.append(this.openingPanel);
    this.openingPanel.style.opacity = '0';
  }

  private buildAttentionDetailHud(): void {
    const blockSize = 8;
    this.detailInset = document.createElement('div');
    this.detailInset.className = 's05-detail-inset';
    const head = document.createElement('div');
    head.className = 's05-detail-head';
    const title = document.createElement('span');
    title.textContent = 'ATTENTION DETAIL / 8×8 BLOCK';
    this.detailHeadTag = document.createElement('strong');
    head.append(title, this.detailHeadTag);
    this.detailDims = document.createElement('div');
    this.detailDims.className = 's05-detail-dims';
    const dims = GPT2.metadata;
    this.detailDims.textContent = `${dims.n_head} heads · d_model ${dims.n_embd} · d_head ${dims.n_embd}/${dims.n_head} = ${dims.n_embd / dims.n_head} · n_ctx ${dims.n_ctx} · causal`;
    const grid = document.createElement('div');
    grid.className = 's05-detail-grid';
    const corner = document.createElement('span');
    corner.className = 'is-corner';
    corner.textContent = 'q\\k';
    grid.append(corner);
    this.detailColumnHeads = Array.from({ length: blockSize }, () => {
      const item = document.createElement('span');
      item.className = 'is-head';
      grid.append(item);
      return item;
    });
    this.detailCells = [];
    this.detailRowLabels = [];
    for (let row = 0; row < blockSize; row++) {
      const label = document.createElement('span');
      label.className = 'is-row';
      grid.append(label);
      this.detailRowLabels.push(label);
      for (let column = 0; column < blockSize; column++) {
        const cell = document.createElement('span');
        cell.className = 'is-cell';
        grid.append(cell);
        this.detailCells.push(cell);
      }
    }
    this.detailLive = document.createElement('div');
    this.detailLive.className = 's05-detail-live';
    this.detailLiveCell = document.createElement('span');
    this.detailLiveRow = document.createElement('span');
    this.detailLive.append(this.detailLiveCell, this.detailLiveRow);
    const lanes = document.createElement('div');
    lanes.className = 's05-detail-lanes';
    this.detailLanes = [];
    ([['Q', 'Q·K/8'], ['K', 'K·col'], ['V', 'V·α']] as const).forEach(([lane, laneLabel]) => {
      const row = document.createElement('div');
      row.className = 's05-detail-lane';
      row.dataset.lane = lane;
      const label = document.createElement('span');
      label.textContent = laneLabel;
      const columns = document.createElement('div');
      columns.className = 's05-detail-cols';
      const values: HTMLElement[] = [];
      const bars: HTMLElement[] = [];
      for (let index = 0; index < blockSize; index++) {
        const comp = document.createElement('div');
        comp.className = 's05-detail-comp';
        const value = document.createElement('b');
        const track = document.createElement('i');
        const bar = document.createElement('em');
        track.append(bar);
        comp.append(value, track);
        columns.append(comp);
        values.push(value);
        bars.push(bar);
      }
      row.append(label, columns);
      lanes.append(row);
      this.detailLanes.push({ label, values, bars });
    });
    const formula = document.createElement('div');
    formula.className = 's05-detail-mathline';
    equation(formula, 'A=\\mathrm{softmax}\\!\\left(\\frac{QK^{\\top}}{\\sqrt{d_k}}+M\\right)', { className: 's05-detail-tex' });
    const scale = document.createElement('strong');
    scale.textContent = '√d_k = √64 = 8';
    formula.append(scale);
    const note = document.createElement('div');
    note.className = 's05-detail-note';
    note.textContent = 'Q·K/√d_k Δlogit (top 0) · K col mass Σ_q A · V mix α = A[q,k]';
    this.detailInset.append(head, this.detailDims, grid, this.detailLive, lanes, formula, note);
    this.detailInset.style.opacity = '0';
  }

  private headKey(layer: number, head: number): string {
    return `L${pad2(layer)}-H${pad2(head)}`;
  }

  private headFor(line: number, progress: number): string {
    const [a, b, c, d, e, f, g, h] = this.lineNumbers;
    const layer0 = GPT2.metadata.selectedLayers[0];
    const layer5 = GPT2.metadata.selectedLayers[1];
    const layer11 = GPT2.metadata.selectedLayers[2];
    const heads = GPT2.metadata.selectedHeads;
    if (line === a) return this.headKey(layer0, heads[progress < 0.5 ? 0 : 1]);
    if (line === b) return this.headKey(layer0, heads[Math.min(heads.length - 1, 2 + Math.floor(progress * 3))]);
    if (line === c) return this.headKey(layer5, heads[Math.min(heads.length - 2, Math.floor(progress * 4))]);
    if (line === d) return this.headKey(layer5, heads[3]);
    if (line === e) return this.headKey(layer11, heads[4]);
    if (line === f) return this.headKey(layer11, heads[1]);
    if (line === g) return this.headKey(layer11, heads[2]);
    if (line === h) return this.headKey(layer11, heads[4]);
    return GPT2.metadata.attentionKeysInOrder[0];
  }

  private buildReward(): void {
    this.rewardEquation = this.equation(
      'J_\\theta=\\mathbb{E}_{y\\sim\\pi_\\theta}[r_\\phi(x,y)]-\\beta D_{\\mathrm{KL}}(\\pi_\\theta\\|\\pi_{\\mathrm{ref}})',
      0.04,
      0.367,
      false,
      's05-reward-equation',
    );
    this.rewardDefinition = this.equation(
      'r(u)=1-e^{-3u},\\qquad \\beta D_{\\mathrm{KL}}(\\pi_\\theta\\|\\pi_{\\mathrm{ref}})=0.20u^2',
      0.04,
      0.398,
      false,
      's05-reward-definition',
    );
    // Let the responsive stylesheet own the vertical handoff between these bands.
    this.rewardEquation.style.top = '';
    this.rewardDefinition.style.top = '';
    this.rewardPanel = document.createElement('div');
    this.rewardPanel.className = 's05-reward-panel';
    this.rewardPanel.innerHTML = `
      <div class="s05-reward-head"><span>RLHF / KL-constrained objective</span><span>analytic curve</span></div>
      <svg viewBox="0 0 620 268" role="img" aria-label="Reward model, KL penalty, and net reward curves">
        <defs>
          <clipPath id="s05-reward-clip"><rect x="58" y="24" width="0" height="204"/></clipPath>
          <filter id="s05-reward-glow" x="-200%" y="-200%" width="500%" height="500%"><feGaussianBlur stdDeviation="3" result="blur"/><feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
          <marker id="s05-reward-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L8 4L0 8Z" fill="#e6b52e"/></marker>
          <marker id="s05-reward-arrow-red" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L8 4L0 8Z" fill="#db493b"/></marker>
        </defs>
        <g fill="none" stroke="#eee7d5" stroke-opacity=".16">
          <path d="M58 30H584M58 85H584M58 140H584M58 195H584M58 220H584"/>
          <path d="M58 30V220M584 30V220"/>
        </g>
        <g fill="#8196a5" font-family="IBM Plex Mono, monospace" font-size="11">
          <text x="18" y="224">0</text><text x="8" y="54">1</text><text x="42" y="238">0</text>
          <text id="s05-ustar-tick" x="0" y="238" text-anchor="middle" fill="#e6b52e">u*</text>
          <text x="321" y="260" text-anchor="middle">policy displacement u →</text><text x="8" y="22">J</text>
          <text id="s05-reward-regime" x="584" y="18" text-anchor="end" fill="#e6b52e">REWARD-LED ASCENT</text>
          <text id="s05-peak-label" x="0" y="18" text-anchor="middle" fill="#e6b52e">SATISFACTION u*</text>
        </g>
        <path id="s05-peak-line" fill="none" stroke="#e6b52e" stroke-opacity=".45" stroke-dasharray="4 5"/>
        <g id="s05-reward-full" fill="none" stroke-width="2" opacity=".2">
          <path id="s05-raw-full" stroke="#316ac4"/><path id="s05-kl-full" stroke="#db493b"/><path id="s05-net-full" stroke="#e6b52e"/>
        </g>
        <g clip-path="url(#s05-reward-clip)" fill="none" stroke-width="2.4">
          <path id="s05-raw-curve" stroke="#316ac4"/><path id="s05-kl-curve" stroke="#db493b"/><path id="s05-net-curve" stroke="#e6b52e"/>
          <path id="s05-reward-tracer-tail" stroke="#fff0b3" stroke-width="4" stroke-linecap="round" opacity=".58"/>
        </g>
        <g id="s05-reward-steps" fill="#05070a" stroke="#e6b52e" stroke-width="1.2"></g>
        <line id="s05-reward-marker-line" y1="30" y2="220" stroke="#eee7d5" stroke-opacity=".55"/>
        <circle id="s05-reward-marker-dot" r="4" fill="#eee7d5"/>
        <circle id="s05-reward-tracer" r="2.6" fill="#fff8dc" filter="url(#s05-reward-glow)"/>
        <line id="s05-reward-gradient-line" y1="0" y2="0" stroke="#e6b52e" stroke-width="1.6" marker-end="url(#s05-reward-arrow)" opacity=".8"/>
        <circle id="s05-reward-peak-halo" r="12" fill="none" stroke="#e6b52e" stroke-width="1.2" stroke-opacity=".3"/>
        <circle id="s05-reward-peak-dot" r="5" fill="#e6b52e"/>
      </svg>
      <div class="s05-reward-legend">
        <span><i style="background:#316ac4"></i>reward model r</span>
        <span><i style="background:#db493b"></i>KL penalty</span>
        <span><i style="background:#e6b52e"></i>net J</span>
      </div>
      <div class="s05-reward-values"><span id="s05-u-value"></span><span id="s05-j-value"></span><span id="s05-peak-value"></span></div>
      <div class="s05-reward-decomposition">
        <div><span>r(u)</span><i><b id="s05-raw-bar" style="background:#316ac4"></b></i><strong id="s05-raw-value"></strong></div>
        <div><span>−βKL</span><i><b id="s05-kl-bar" style="background:#db493b"></b></i><strong id="s05-kl-value"></strong></div>
        <div><span>= J</span><i><b id="s05-net-bar" style="background:#e6b52e"></b></i><strong id="s05-net-value"></strong></div>
      </div>
      <div class="s05-advantage"><span>A(u) = J(u) − J*</span><i><b id="s05-advantage-bar"></b></i><strong id="s05-advantage-value"></strong></div>
      <div class="s05-reward-gradient"><span>analytic samples / dJ/du = 3e^-3u − 0.40u</span><strong id="s05-reward-derivative"></strong></div>
    `;
    this.overlay.append(this.rewardPanel);
    this.rewardPanel.style.opacity = '0';
    this.rewardEquation.style.opacity = '0';
    this.rewardDefinition.style.opacity = '0';

    this.rewardClip = this.rewardPanel.querySelector<SVGRectElement>('#s05-reward-clip rect')!;
    this.rewardMarkerLine = this.rewardPanel.querySelector<SVGLineElement>('#s05-reward-marker-line')!;
    this.rewardMarkerDot = this.rewardPanel.querySelector<SVGCircleElement>('#s05-reward-marker-dot')!;
    this.rewardTracer = this.rewardPanel.querySelector<SVGCircleElement>('#s05-reward-tracer')!;
    this.rewardTracerTail = this.rewardPanel.querySelector<SVGPathElement>('#s05-reward-tracer-tail')!;
    this.rewardPeakDot = this.rewardPanel.querySelector<SVGCircleElement>('#s05-reward-peak-dot')!;
    this.rewardPeakHalo = this.rewardPanel.querySelector<SVGCircleElement>('#s05-reward-peak-halo')!;
    this.rewardGradientLine = this.rewardPanel.querySelector<SVGLineElement>('#s05-reward-gradient-line')!;
    this.rewardRegime = this.rewardPanel.querySelector<SVGTextElement>('#s05-reward-regime')!;
    this.rewardValues = this.rewardPanel.querySelector<HTMLElement>('.s05-reward-values')!;
    this.rewardRawBar = this.rewardPanel.querySelector<HTMLElement>('#s05-raw-bar')!;
    this.rewardKlBar = this.rewardPanel.querySelector<HTMLElement>('#s05-kl-bar')!;
    this.rewardNetBar = this.rewardPanel.querySelector<HTMLElement>('#s05-net-bar')!;
    this.rewardRawValue = this.rewardPanel.querySelector<HTMLElement>('#s05-raw-value')!;
    this.rewardKlValue = this.rewardPanel.querySelector<HTMLElement>('#s05-kl-value')!;
    this.rewardNetValue = this.rewardPanel.querySelector<HTMLElement>('#s05-net-value')!;
    this.rewardDerivative = this.rewardPanel.querySelector<HTMLElement>('#s05-reward-derivative')!;
    this.rewardAdvantageBar = this.rewardPanel.querySelector<HTMLElement>('#s05-advantage-bar')!;
    this.rewardAdvantageValue = this.rewardPanel.querySelector<HTMLElement>('#s05-advantage-value')!;
    const stepHost = this.rewardPanel.querySelector<SVGGElement>('#s05-reward-steps')!;
    this.rewardStepDots = Array.from({ length: 11 }, (_, index) => {
      const u = (index / 10) * this.rewardUMax;
      const dot = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      dot.setAttribute('cx', String(this.rewardX(u)));
      dot.setAttribute('cy', String(this.rewardY(netReward(u))));
      dot.setAttribute('r', '2.4');
      dot.setAttribute('opacity', '0');
      stepHost.append(dot);
      return dot;
    });
    const addCurve = (id: string, fn: (u: number) => number) => {
      const points = Array.from({ length: 181 }, (_, i) => {
        const u = (i / 180) * this.rewardUMax;
        return `${i ? 'L' : 'M'}${this.rewardX(u).toFixed(2)},${this.rewardY(fn(u)).toFixed(2)}`;
      }).join(' ');
      this.rewardPanel.querySelector<SVGPathElement>(`#${id}-full`)!.setAttribute('d', points);
      this.rewardPanel.querySelector<SVGPathElement>(`#${id}-curve`)!.setAttribute('d', points);
    };
    addCurve('s05-raw', rewardModel);
    addCurve('s05-kl', klPenalty);
    addCurve('s05-net', netReward);
    const peakX = this.rewardX(this.rewardUStar);
    const peakY = this.rewardY(netReward(this.rewardUStar));
    const peakLine = this.rewardPanel.querySelector<SVGPathElement>('#s05-peak-line')!;
    peakLine.setAttribute('d', `M${peakX} 30V220`);
    this.rewardPeakDot.setAttribute('cx', String(peakX));
    this.rewardPeakDot.setAttribute('cy', String(peakY));
    this.rewardPeakHalo.setAttribute('cx', String(peakX));
    this.rewardPeakHalo.setAttribute('cy', String(peakY));
    const peakLabel = this.rewardPanel.querySelector<SVGTextElement>('#s05-peak-label')!;
    peakLabel.setAttribute('x', String(peakX));
    const peakTick = this.rewardPanel.querySelector<SVGTextElement>('#s05-ustar-tick')!;
    peakTick.setAttribute('x', String(peakX));
  }

  private buildRewardSurface(): void {
    const columns = 120;
    const rows = 5;
    const positions: number[] = [];
    const colors: number[] = [];
    const indices: number[] = [];
    const low = new THREE.Color('#316ac4');
    const high = new THREE.Color('#e6b52e');
    const peak = Math.max(0.001, netReward(this.rewardUStar));
    const point = new THREE.Vector3();
    const color = new THREE.Color();
    for (let i = 0; i <= columns; i++) {
      const u = (i / columns) * this.rewardUMax;
      const value = netReward(u);
      color.copy(low).lerp(high, clamp(value / peak));
      for (let j = 0; j < rows; j++) {
        this.rewardGraphPoint(u, value, j / (rows - 1), point);
        positions.push(point.x, point.y, point.z);
        colors.push(color.r, color.g, color.b);
        if (i < columns && j < rows - 1) {
          const a = i * rows + j;
          const b = a + rows;
          indices.push(a, b, a + 1, b, b + 1, a + 1);
        }
      }
    }
    const surfaceGeometry = new THREE.BufferGeometry();
    surfaceGeometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    surfaceGeometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    surfaceGeometry.setIndex(indices);
    surfaceGeometry.computeVertexNormals();
    const surface = new THREE.Mesh(
      surfaceGeometry,
      new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    surface.renderOrder = 1;
    this.rewardSurface.add(surface);

    const gridPositions: number[] = [];
    const a = new THREE.Vector3();
    const b = new THREE.Vector3();
    for (let i = 0; i <= columns; i += 10) {
      const u = (i / columns) * this.rewardUMax;
      for (let j = 0; j < rows - 1; j++) {
        this.rewardGraphPoint(u, netReward(u), j / (rows - 1), a);
        this.rewardGraphPoint(u, netReward(u), (j + 1) / (rows - 1), b);
        gridPositions.push(a.x, a.y, a.z, b.x, b.y, b.z);
      }
    }
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < columns; i += 4) {
        const u0 = (i / columns) * this.rewardUMax;
        const u1 = (Math.min(columns, i + 4) / columns) * this.rewardUMax;
        this.rewardGraphPoint(u0, netReward(u0), j / (rows - 1), a);
        this.rewardGraphPoint(u1, netReward(u1), j / (rows - 1), b);
        gridPositions.push(a.x, a.y, a.z, b.x, b.y, b.z);
      }
    }
    const gridGeometry = new THREE.BufferGeometry();
    gridGeometry.setAttribute('position', new THREE.Float32BufferAttribute(gridPositions, 3));
    this.rewardSurface.add(new THREE.LineSegments(
      gridGeometry,
      new THREE.LineBasicMaterial({ color: '#8fb7c8', transparent: true, opacity: 0.2, depthWrite: false, blending: THREE.AdditiveBlending }),
    ));

    const addGraph = (fn: (u: number) => number, graphColor: string, radius: number, z: number) => {
      const points = Array.from({ length: 181 }, (_, i) => {
        const u = (i / 180) * this.rewardUMax;
        this.rewardGraphPoint(u, fn(u), 0.5, point);
        point.z = z;
        return point.clone();
      });
      const curve = new THREE.CatmullRomCurve3(points, false, 'centripetal');
      const graph = new THREE.Mesh(
        new THREE.TubeGeometry(curve, 180, radius, 5, false),
        new THREE.MeshBasicMaterial({ color: graphColor, transparent: true, opacity: 0.82, depthWrite: false, blending: THREE.AdditiveBlending }),
      );
      graph.renderOrder = 3;
      this.rewardSurface.add(graph);
    };
    addGraph(rewardModel, '#316ac4', 0.012, 0.36);
    addGraph(klPenalty, '#db493b', 0.012, 0.48);
    addGraph(netReward, '#e6b52e', 0.021, 0.62);

    const baseline = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-2.8, -0.04, 0.62),
      new THREE.Vector3(2.8, -0.04, 0.62),
      new THREE.Vector3(-2.8, -0.04, 0.62),
      new THREE.Vector3(-2.8, 0.7, 0.62),
    ]);
    this.rewardSurface.add(new THREE.LineSegments(
      baseline,
      new THREE.LineBasicMaterial({ color: '#eee7d5', transparent: true, opacity: 0.28, depthWrite: false }),
    ));
    this.rewardGraphPoint(this.rewardUStar, netReward(this.rewardUStar), 0.5, point);
    point.z = 0.62;
    this.rewardPeakMarker = new THREE.Mesh(
      new THREE.SphereGeometry(0.065, 12, 8),
      new THREE.MeshBasicMaterial({ color: '#fff0b3', transparent: true, opacity: 0.95, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.rewardPeakMarker.position.copy(point);
    this.rewardPeakMarker.renderOrder = 4;
    this.rewardGraphTracer = new THREE.Mesh(
      new THREE.SphereGeometry(0.045, 12, 8),
      new THREE.MeshBasicMaterial({ color: '#eee7d5', transparent: true, opacity: 0.9, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.rewardGraphTracer.renderOrder = 5;
    this.rewardSurface.add(this.rewardPeakMarker, this.rewardGraphTracer);
    this.rewardSurface.position.set(2.25 * this.layoutScale, -4.68, 0.9);
    this.rewardSurface.rotation.set(0.03, -0.08, 0);
    this.rewardSurface.visible = false;
    this.root.add(this.rewardSurface);
    this.registerFade(this.rewardSurface, this.rewardSurfaceFadeMaterials);
  }

  private rewardGraphPoint(u: number, value: number, lateral: number, target: THREE.Vector3): void {
    target.set(
      (u / this.rewardUMax - 0.5) * 5.6,
      value * 0.9,
      (lateral - 0.5) * 1.1 + Math.sin(u * 5.2) * 0.035,
    );
  }

  private trackInstanceMesh(mesh: THREE.InstancedMesh): void {
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.addDisposer(() => mesh.dispose());
  }

  private registerFade(group: THREE.Group, collection: { material: THREE.Material; base: number }[]): void {
    const seen = new Set<THREE.Material>();
    group.traverse(object => {
      const renderable = object as THREE.Mesh;
      if (!renderable.material) return;
      const materials = Array.isArray(renderable.material) ? renderable.material : [renderable.material];
      for (const material of materials) {
        if (seen.has(material)) continue;
        seen.add(material);
        material.transparent = true;
        collection.push({ material, base: material.opacity });
      }
    });
  }

  private buildTransformer(): void {
    this.attentionTexture = this.canvasTexture(768, 768, context => {
      context.fillStyle = '#05090f';
      context.fillRect(0, 0, 768, 768);
    });
    this.attentionTexture.magFilter = THREE.NearestFilter;
    this.attentionTexture.minFilter = THREE.LinearFilter;
    this.attentionTexture.generateMipmaps = false;

    const frame = new THREE.Mesh(
      new THREE.BoxGeometry(6.58, 6.58, 0.09),
      new THREE.MeshBasicMaterial({ color: '#09131f' }),
    );
    frame.position.set(2.25, -0.65, -0.09);
    this.frameEdges = new THREE.LineSegments(
      new THREE.EdgesGeometry(frame.geometry),
      new THREE.LineBasicMaterial({ color: '#316ac4', opacity: 0.7 }),
    );
    this.frameEdges.position.copy(frame.position);
    this.attentionPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(6.25, 6.25),
      new THREE.MeshBasicMaterial({ map: this.attentionTexture, transparent: true, depthWrite: false }),
    );
    this.attentionPlane.position.set(2.25, -0.65, 0);
    this.attentionPlane.renderOrder = 2;
    this.attentionGlow = new THREE.Mesh(
      new THREE.PlaneGeometry(6.34, 6.34),
      new THREE.MeshBasicMaterial({ map: this.attentionTexture, transparent: true, opacity: 0.11, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.attentionGlow.position.set(2.25, -0.65, -0.01);
    this.attentionGlow.renderOrder = 1;
    this.attentionScan = new THREE.Mesh(
      new THREE.PlaneGeometry(ATTENTION_MATRIX_SIZE, 0.018),
      new THREE.MeshBasicMaterial({ color: '#e6b52e', transparent: true, opacity: 0.42, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.attentionScan.position.set(2.25, -0.65, 0.025);
    this.attentionScan.renderOrder = 4;
    this.attentionKeyScan = new THREE.Mesh(
      new THREE.PlaneGeometry(0.014, ATTENTION_MATRIX_SIZE),
      new THREE.MeshBasicMaterial({ color: '#8fb7c8', transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.attentionKeyScan.position.set(2.25, -0.65, 0.03);
    this.attentionKeyScan.renderOrder = 4;
    this.attentionFutureBoundary = new THREE.Mesh(
      new THREE.PlaneGeometry(0.022, ATTENTION_MATRIX_SIZE),
      new THREE.MeshBasicMaterial({ color: '#db493b', transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.attentionFutureBoundary.position.set(2.25, -0.65, 0.028);
    this.attentionFutureBoundary.renderOrder = 4;
    this.transformer.add(frame, this.frameEdges, this.attentionGlow, this.attentionPlane, this.attentionScan, this.attentionKeyScan, this.attentionFutureBoundary);

    this.tokenRing.position.set(-3.7, -0.65, 0);
    for (const token of GPT2.tokens) {
      const angle = (token.index / GPT2.tokens.length) * TAU - Math.PI / 2;
      const radius = 2.28 + 0.12 * Math.sin(token.index * 0.71);
      const depth = 0.12 + 0.52 * Math.sin(angle * 2) + 0.22 * Math.cos(angle * 5);
      this.tokenPositions.push(new THREE.Vector3(Math.cos(angle) * radius, Math.sin(angle) * radius, depth));
    }
    this.ringLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([...this.tokenPositions, this.tokenPositions[0].clone()]),
      new THREE.LineBasicMaterial({ color: '#316ac4', transparent: true, opacity: 0.42 }),
    );
    this.ringLine.geometry.setDrawRange(0, 0);
    this.outerRing = new THREE.Mesh(
      new THREE.TorusGeometry(2.66, 0.009, 4, 160),
      new THREE.MeshBasicMaterial({ color: '#eee7d5', transparent: true, opacity: 0.2 }),
    );
    this.outerRing.rotation.set(0.14, -0.1, 0);
    this.tokenNodes = new THREE.InstancedMesh(
      new THREE.BoxGeometry(0.72, 1.25, 1.65),
      new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true }),
      GPT2.tokens.length,
    );
    GPT2.tokens.forEach((token, index) => {
      this.tokenNodes.setColorAt(index, new THREE.Color(PALETTE[token.line - this.lineNumbers[0]]));
    });
    this.tokenNodes.instanceColor!.needsUpdate = true;
    this.trackInstanceMesh(this.tokenNodes);
    this.queryMarker = new THREE.Mesh(
      new THREE.SphereGeometry(0.14, 16, 12),
      new THREE.MeshBasicMaterial({ color: '#e6b52e', transparent: true }),
    );
    this.queryMarker.renderOrder = 5;
    this.querySweep = new THREE.Mesh(
      new THREE.TorusGeometry(2.79, 0.016, 4, 64, Math.PI * 0.52),
      new THREE.MeshBasicMaterial({ color: '#e6b52e', transparent: true, opacity: 0.5, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.querySweep.position.z = 0.38;
    this.querySweep.renderOrder = 4;
    this.querySweepTrails = [
      new THREE.Mesh(
        new THREE.TorusGeometry(2.81, 0.01, 4, 64, Math.PI * 0.52),
        new THREE.MeshBasicMaterial({ color: '#77d9e8', transparent: true, opacity: 0.18, depthWrite: false, blending: THREE.AdditiveBlending }),
      ),
      new THREE.Mesh(
        new THREE.TorusGeometry(2.86, 0.008, 4, 64, Math.PI * 0.52),
        new THREE.MeshBasicMaterial({ color: '#eee7d5', transparent: true, opacity: 0.1, depthWrite: false, blending: THREE.AdditiveBlending }),
      ),
    ];
    this.querySweepTrails.forEach((trail, index) => {
      trail.position.z = 0.35 - index * 0.012;
      trail.renderOrder = 3;
    });
    this.queryRings = Array.from({ length: 3 }, (_, index) => {
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(0.24 + index * 0.035, 0.01 - index * 0.0015, 4, 64),
        new THREE.MeshBasicMaterial({
          color: index === 2 ? '#eee7d5' : '#e6b52e',
          transparent: true,
          opacity: 0.42 - index * 0.08,
          depthWrite: false,
          blending: THREE.AdditiveBlending,
        }),
      );
      ring.position.z = 0.52 + index * 0.025;
      ring.renderOrder = 5;
      return ring;
    });
    this.qkvRings = ['#e6b52e', '#316ac4', '#db493b'].map((color, index) => {
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(0.31 + index * 0.09, 0.013, 4, 48),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
      );
      ring.renderOrder = 6;
      return ring;
    });
    this.tokenPackets = new THREE.InstancedMesh(
      new THREE.OctahedronGeometry(0.075, 0),
      new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.95, depthWrite: false, blending: THREE.AdditiveBlending }),
      GPT2.tokens.length,
    );
    this.tokenPackets.count = 0;
    this.tokenPackets.frustumCulled = false;
    this.tokenPackets.renderOrder = 6;
    this.trackInstanceMesh(this.tokenPackets);

    this.tokenStreams = new THREE.InstancedMesh(
      new THREE.BoxGeometry(0.042, 0.042, 0.72),
      new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.9, depthWrite: false, blending: THREE.AdditiveBlending }),
      GPT2.tokens.length * TOKEN_STREAM_LANES,
    );
    this.tokenStreams.frustumCulled = false;
    this.tokenStreams.renderOrder = 6;
    GPT2.tokens.forEach((token, index) => {
      for (let lane = 0; lane < TOKEN_STREAM_LANES; lane++) {
        const streamIndex = index * TOKEN_STREAM_LANES + lane;
        const spread = lane - (TOKEN_STREAM_LANES - 1) / 2;
        this.tokenStreamSeeds.push({
          angle: (index / GPT2.tokens.length) * TAU - Math.PI / 2 + spread * 0.15,
          radius: 3.55 + Math.abs(spread) * 0.5 + 0.18 * Math.sin(index * 0.71),
          depth: -4.2 - Math.abs(spread) * 1.9 - lane * 0.24,
          phase: (index * 0.61803398875 + lane * 0.237) % 1,
        });
        this.packetColor.set(PALETTE[token.line - this.lineNumbers[0]]).lerp(this.packetHighlight, 0.16 + lane * 0.08);
        this.tokenStreams.setColorAt(streamIndex, this.packetColor);
      }
    });
    this.tokenStreams.instanceColor!.needsUpdate = true;
    this.trackInstanceMesh(this.tokenStreams);

    const arcGeometry = new THREE.BufferGeometry();
    this.arcPositions = new THREE.Float32BufferAttribute(new Float32Array(GPT2.tokens.length * 14 * 2 * 3), 3);
    this.arcColors = new THREE.Float32BufferAttribute(new Float32Array(GPT2.tokens.length * 14 * 2 * 3), 3);
    this.arcPositions.setUsage(THREE.DynamicDrawUsage);
    this.arcColors.setUsage(THREE.DynamicDrawUsage);
    arcGeometry.setAttribute('position', this.arcPositions);
    arcGeometry.setAttribute('color', this.arcColors);
    arcGeometry.setDrawRange(0, 0);
    this.attentionArcs = new THREE.LineSegments(
      arcGeometry,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.78, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.attentionArcs.frustumCulled = false;
    this.attentionArcs.renderOrder = 3;
    this.attentionArcEcho = new THREE.LineSegments(
      arcGeometry,
      new THREE.LineBasicMaterial({ color: '#77d9e8', transparent: true, opacity: 0.16, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.attentionArcEcho.frustumCulled = false;
    this.attentionArcEcho.renderOrder = 2;
    this.tokenRing.add(
      this.ringLine,
      this.outerRing,
      this.tokenNodes,
      this.attentionArcs,
      this.attentionArcEcho,
      this.querySweep,
      ...this.querySweepTrails,
      ...this.queryRings,
      ...this.qkvRings,
      this.tokenPackets,
      this.tokenStreams,
      this.queryMarker,
    );
    this.transformer.add(this.tokenRing);
    this.buildOpeningEstablishing();

    const grid = new THREE.GridHelper(18, 36, '#316ac4', '#17324d');
    grid.position.set(0, -3.9, -0.5);
    this.transformer.add(grid);
    this.root.add(this.transformer);
    this.buildSpatialTransformer();
    this.registerFade(this.transformer, this.rigFadeMaterials);
    this.buildAttentionDetail3D();
    this.updateTokenNodeScales(0, this.section.start);
    this.updateTokenStreams(this.section.start, false);
    this.updateSpatialTransformer(0, this.section.start, true);
  }

  private buildAttentionDetail3D(): void {
    const arrows = ['#e6b52e', '#316ac4', '#db493b'];
    this.qkvTriad = new THREE.Group();
    this.qkvTriad.position.set(0, 0, 0.55);
    this.qkvArrows = [];
    this.qkvArrowParts = [];
    this.detailPlate = new THREE.Mesh(
      new THREE.CircleGeometry(1.62, 64),
      new THREE.MeshBasicMaterial({ color: '#04070b', transparent: true, opacity: 0, depthWrite: false }),
    );
    this.detailPlate.renderOrder = 4;
    this.qkvTriad.add(this.detailPlate);
    for (const color of arrows) {
      const material = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending });
      const group = new THREE.Group();
      group.position.z = 0.12;
      const shaftGeometry = new THREE.CylinderGeometry(0.019, 0.019, 1, 6, 1, true);
      shaftGeometry.translate(0, 0.5, 0);
      const shaft = new THREE.Mesh(shaftGeometry, material);
      shaft.renderOrder = 7;
      const tipGeometry = new THREE.ConeGeometry(0.085, 0.3, 6);
      tipGeometry.translate(0, 0.15, 0);
      const tip = new THREE.Mesh(tipGeometry, material);
      tip.renderOrder = 7;
      group.add(shaft, tip);
      this.qkvTriad.add(group);
      this.qkvArrows.push(group);
      this.qkvArrowParts.push({ shaft, tip, material });
    }
    ([['Q', '#ffd166'], ['K', '#7aa7e6'], ['V', '#ff6b5a']] as const).forEach(([letter, color]) => {
      const texture = this.canvasTexture(128, 128, context => {
        context.clearRect(0, 0, 128, 128);
        context.font = 'bold 92px "IBM Plex Mono", monospace';
        context.textAlign = 'center';
        context.textBaseline = 'middle';
        context.shadowColor = color;
        context.shadowBlur = 22;
        context.fillStyle = color;
        context.fillText(letter, 64, 68);
      });
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, transparent: true, opacity: 0, depthWrite: false, depthTest: false }));
      sprite.scale.setScalar(0.27);
      sprite.renderOrder = 9;
      this.qkvTriad.add(sprite);
      this.qkvLabelSprites.push(sprite);
    });
    this.headFanPositions = new THREE.Float32BufferAttribute(new Float32Array(12 * 2 * 3), 3);
    this.headFanColors = new THREE.Float32BufferAttribute(new Float32Array(12 * 2 * 3), 3);
    this.headFanPositions.setUsage(THREE.DynamicDrawUsage);
    this.headFanColors.setUsage(THREE.DynamicDrawUsage);
    const fanGeometry = new THREE.BufferGeometry();
    fanGeometry.setAttribute('position', this.headFanPositions);
    fanGeometry.setAttribute('color', this.headFanColors);
    this.headFan = new THREE.LineSegments(
      fanGeometry,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.headFan.frustumCulled = false;
    this.headFan.renderOrder = 7;
    this.headFanDial = new THREE.Mesh(
      new THREE.TorusGeometry(1.62, 0.012, 4, 96),
      new THREE.MeshBasicMaterial({ color: '#8fb7c8', transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.headFanDial.position.z = 0.02;
    this.headFanDial.renderOrder = 6;
    this.qkvTriad.add(this.headFan, this.headFanDial);
    this.qkvTriad.visible = false;
    this.tokenRing.add(this.qkvTriad);
  }

  private buildOpeningEstablishing(): void {
    this.openingRig.position.set(-3.7, -0.65, -0.72);
    this.openingHalo = new THREE.Mesh(new THREE.PlaneGeometry(9.4, 9.4), new THREE.ShaderMaterial({
      uniforms: { uTime: { value: 0 }, uAlpha: { value: 0 }, uReveal: { value: 0 } },
      vertexShader: `varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader: `
        uniform float uTime;uniform float uAlpha;uniform float uReveal;varying vec2 vUv;
        void main(){
          vec2 p=(vUv-.5)*2.;float r=length(p);float a=atan(p.y,p.x);
          float rings=0.;
          rings+=exp(-pow((r-.30)/.008,2.));
          rings+=exp(-pow((r-.45)/.006,2.))*.8;
          rings+=exp(-pow((r-.60)/.005,2.))*.6;
          rings+=exp(-pow((r-.72)/.004,2.))*.36;
          float halo=exp(-r*3.4)*.52;
          float spokes=pow(abs(cos(a*12.+uTime*.05)),34.)*smoothstep(.18,.86,r)*(1.-smoothstep(.86,1.,r))*.32;
          float arcs=pow(.5+.5*sin(a*3.-uTime*.19+r*7.),26.)*smoothstep(.2,.9,r)*.18;
          float vign=1.-smoothstep(.62,1.,r);
          vec3 col=mix(vec3(.07,.22,.55),vec3(1.,.73,.26),smoothstep(.18,.82,r)*.75);
          float alpha=(halo+rings+spokes+arcs)*vign*uAlpha;
          gl_FragColor=vec4(col*alpha*2.2,alpha);
        }`,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    }));
    this.openingHalo.renderOrder = -2;
    this.openingRig.add(this.openingHalo);

    const coreTexture = this.canvasTexture(128, 128, context => {
      const gradient = context.createRadialGradient(64, 64, 0, 64, 64, 64);
      gradient.addColorStop(0, '#fff6db');
      gradient.addColorStop(0.18, '#f0c86ad9');
      gradient.addColorStop(0.48, '#316ac466');
      gradient.addColorStop(1, '#05070a00');
      context.fillStyle = gradient;
      context.fillRect(0, 0, 128, 128);
    });
    this.openingCore = new THREE.Mesh(new THREE.PlaneGeometry(3.1, 3.1), new THREE.MeshBasicMaterial({
      map: coreTexture, color: '#ffe3a0', transparent: true, opacity: 0.4,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    this.openingCore.renderOrder = -1;
    this.openingRig.add(this.openingCore);

    [2.78, 3.16, 3.54].forEach((radius, index) => {
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(radius, 0.007 - index * 0.001, 4, 192),
        new THREE.MeshBasicMaterial({
          color: index === 1 ? '#e6b52e' : index === 2 ? '#8fb7c8' : '#316ac4',
          transparent: true, opacity: 0.24 - index * 0.05,
          blending: THREE.AdditiveBlending, depthWrite: false,
        }),
      );
      ring.rotation.set(0.18 + index * 0.035, -0.12 + index * 0.03, 0);
      this.openingRig.add(ring);
      this.openingRings.push(ring);
    });

    const tickPositions: number[] = [];
    for (let i = 0; i < 72; i++) {
      const angle = i / 72 * TAU;
      const inner = 3.6;
      const outer = i % 6 === 0 ? 3.84 : 3.7;
      tickPositions.push(Math.cos(angle) * inner, Math.sin(angle) * inner, 0.02);
      tickPositions.push(Math.cos(angle) * outer, Math.sin(angle) * outer, 0.02);
    }
    const tickGeometry = new THREE.BufferGeometry();
    tickGeometry.setAttribute('position', new THREE.Float32BufferAttribute(tickPositions, 3));
    this.openingTicks = new THREE.LineSegments(tickGeometry, new THREE.LineBasicMaterial({
      color: '#dce8f2', transparent: true, opacity: 0.14,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    this.openingRig.add(this.openingTicks);
    this.transformer.add(this.openingRig);
  }

  private buildSpatialTransformer(): void {
    const tokenCount = GPT2.tokens.length;
    const layerCount = GPT2.metadata.n_layer;
    const selected = this.selectedLayerSet;
    this.layerAnchors = Array.from({ length: tokenCount }, () => [] as THREE.Vector3[]);
    this.layerNodes = new THREE.InstancedMesh(
      new THREE.BoxGeometry(0.5, 0.78, 1.1),
      new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.34, depthWrite: false }),
      tokenCount * layerCount,
    );
    this.layerNodes.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.layerNodes.frustumCulled = false;
    this.layerNodes.renderOrder = 1;
    const connectionPositions: number[] = [];
    const connectionColors: number[] = [];
    const selectedPositions = new Map<string, THREE.Vector3>();
    for (let layer = 0; layer < layerCount; layer++) {
      const radius = 2.16 + layer * 0.026;
      const radiusY = radius * 0.84;
      const z = 0.42 - layer * 0.31;
      const points: THREE.Vector3[] = [];
      for (let i = 0; i < 96; i++) {
        const angle = (i / 96) * TAU + layer * 0.035;
        points.push(new THREE.Vector3(Math.cos(angle) * radius, Math.sin(angle) * radiusY, z + 0.08 * Math.sin(angle * 3)));
      }
      const frame = new THREE.LineLoop(
        new THREE.BufferGeometry().setFromPoints(points),
        new THREE.LineBasicMaterial({
          color: selected.has(layer) ? '#e6b52e' : '#316ac4',
          transparent: true,
          opacity: selected.has(layer) ? 0.24 : 0.085,
          depthWrite: false,
          blending: THREE.AdditiveBlending,
        }),
      );
      this.layerFrames.push(frame);
      this.spatialLayers.add(frame);
      GPT2.tokens.forEach(token => {
        const angle = (token.index / tokenCount) * TAU - Math.PI / 2 + layer * 0.035;
        const position = new THREE.Vector3(
          Math.cos(angle) * radius,
          Math.sin(angle) * radiusY,
          z + 0.1 * Math.sin(token.index * 0.47 + layer * 0.31),
        );
        this.layerNodePositions.push(position);
        const nodeIndex = layer * tokenCount + token.index;
        this.dummy.position.copy(position);
        this.dummy.rotation.set(layer * 0.07, token.index * 0.11, layer * 0.04);
        this.dummy.scale.setScalar(0.001);
        this.dummy.updateMatrix();
        this.layerNodes.setMatrixAt(nodeIndex, this.dummy.matrix);
        const nodeColor = new THREE.Color(PALETTE[token.line - this.lineNumbers[0]]).lerp(new THREE.Color('#8fb7c8'), 0.28);
        this.layerNodes.setColorAt(nodeIndex, nodeColor);
        if (selected.has(layer)) {
          selectedPositions.set(`${token.index}:${layer}`, position);
          this.layerAnchors[token.index].push(position);
        }
      });
    }
    this.layerNodes.instanceColor!.needsUpdate = true;
    this.trackInstanceMesh(this.layerNodes);
    this.spatialLayers.add(this.layerNodes);
    const segmentCount = Math.max(0, GPT2.metadata.selectedLayers.length - 1);
    this.layerPackets = new THREE.InstancedMesh(
      new THREE.OctahedronGeometry(0.085, 0),
      new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.9, depthWrite: false, blending: THREE.AdditiveBlending }),
      tokenCount * segmentCount,
    );
    this.layerPackets.frustumCulled = false;
    this.layerPackets.renderOrder = 5;
    GPT2.tokens.forEach(token => {
      for (let segment = 0; segment < segmentCount; segment++) {
        const color = new THREE.Color(PALETTE[token.line - this.lineNumbers[0]]).lerp(new THREE.Color('#fff0b3'), 0.34 + segment * 0.1);
        this.layerPackets.setColorAt(token.index * segmentCount + segment, color);
      }
    });
    this.layerPackets.instanceColor!.needsUpdate = true;
    this.trackInstanceMesh(this.layerPackets);
    this.spatialLayers.add(this.layerPackets);
    for (const token of GPT2.tokens) {
      let previous: THREE.Vector3 | undefined;
      for (const layer of GPT2.metadata.selectedLayers) {
        const position = selectedPositions.get(`${token.index}:${layer}`);
        if (!position) continue;
        if (previous) {
          connectionPositions.push(previous.x, previous.y, previous.z, position.x, position.y, position.z);
          const color = new THREE.Color(PALETTE[token.line - this.lineNumbers[0]]).multiplyScalar(0.5);
          connectionColors.push(color.r, color.g, color.b, color.r, color.g, color.b);
        }
        previous = position;
      }
    }
    const connectionGeometry = new THREE.BufferGeometry();
    connectionGeometry.setAttribute('position', new THREE.Float32BufferAttribute(connectionPositions, 3));
    connectionGeometry.setAttribute('color', new THREE.Float32BufferAttribute(connectionColors, 3));
    const connections = new THREE.LineSegments(
      connectionGeometry,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.2, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    connections.frustumCulled = false;
    this.layerConnections = connections;
    this.spatialLayers.add(connections);
    this.tokenRing.add(this.spatialLayers);
  }

  private updateSpatialTransformer(query: number, t: number, reducedMotion: boolean): void {
    const tokenCount = GPT2.tokens.length;
    const selected = this.selectedLayerSet;
    const motion = reducedMotion ? 0.16 : 1;
    this.spatialLayers.rotation.set(
      Math.sin(t * 0.13) * 0.028 * motion,
      Math.sin(t * 0.11) * 0.045 * motion,
      Math.sin(t * 0.07) * 0.012 * motion,
    );
    for (let i = 0; i < this.layerNodePositions.length; i++) {
      const tokenIndex = i % tokenCount;
      const layer = Math.floor(i / tokenCount);
      const token = GPT2.tokens[tokenIndex];
      const entry = this.tokenEntry(token, t);
      const position = this.layerNodePositions[i];
      this.dummy.position.copy(position);
      if (!reducedMotion && entry < 1) {
        this.dummy.position.z -= (1 - entry) * (1.4 + layer * 0.08);
        this.dummy.position.x += Math.sin(tokenIndex * 0.71 + layer) * (1 - entry) * 0.35;
      }
      this.dummy.rotation.set(
        (reducedMotion ? 0 : t * 0.035) + layer * 0.07,
        (reducedMotion ? 0 : t * 0.022) + tokenIndex * 0.11,
        layer * 0.04,
      );
      const activeLayer = selected.has(layer);
      const queryPulse = tokenIndex === query ? 1.65 : 1;
      const scale = (activeLayer ? 0.072 : 0.043) * entry * queryPulse;
      this.dummy.scale.setScalar(scale);
      this.dummy.updateMatrix();
      this.layerNodes.setMatrixAt(i, this.dummy.matrix);
    }
    this.layerNodes.instanceMatrix.needsUpdate = true;
    let assembledTokens = 0;
    for (const token of GPT2.tokens) if (this.tokenEntry(token, t) > 0.02) assembledTokens++;
    const verticesPerToken = Math.max(0, GPT2.metadata.selectedLayers.length - 1) * 2;
    this.layerConnections.geometry.setDrawRange(0, assembledTokens * verticesPerToken);
    this.layerFrames.forEach((frame, index) => {
      const selectedLayer = selected.has(index);
      frame.scale.setScalar(1 + (selectedLayer ? 0.012 : 0.004) * Math.sin(t * 0.8 + index) * motion);
    });
  }

  private updateLayerPackets(query: number, t: number, reducedMotion: boolean): void {
    const segmentCount = Math.max(0, GPT2.metadata.selectedLayers.length - 1);
    if (!segmentCount) {
      this.layerPackets.count = 0;
      return;
    }
    const flowAlpha = smooth((t - this.section.start) / 0.38) * (1 - smooth((t - this.cityStart) / 0.45));
    if (flowAlpha <= 0.001) {
      this.layerPackets.count = 0;
      return;
    }
    this.layerPackets.count = GPT2.tokens.length * segmentCount;
    GPT2.tokens.forEach(token => {
      const lineIndex = this.lineIndexByNumber.get(token.line) ?? -1;
      const row = this.lineTokens.get(token.line)!;
      const localIndex = token.index - row[0].index;
      const age = t - this.cue(token.line).start - localIndex * 0.032 - 0.16;
      const entry = this.tokenEntry(token, t);
      const phase = reducedMotion
        ? ((token.index * 0.61803398875) % 1 + 1) % 1
        : ((age * 0.44 + token.index * 0.61803398875) % 1 + 1) % 1;
      const travel = phase * segmentCount;
      const segment = Math.min(segmentCount - 1, Math.floor(travel));
      const local = travel - segment;
      const anchors = this.layerAnchors[token.index];
      const active = lineIndex >= 0 && lineIndex <= 3 && age >= 0 && anchors.length === segmentCount + 1;
      for (let slot = 0; slot < segmentCount; slot++) {
        const index = token.index * segmentCount + slot;
        if (!active || slot !== segment || flowAlpha <= 0.001) {
          this.dummy.scale.setScalar(0.001);
          this.dummy.updateMatrix();
          this.layerPackets.setMatrixAt(index, this.dummy.matrix);
          continue;
        }
        this.dummy.position.lerpVectors(anchors[slot], anchors[slot + 1], local);
        if (!reducedMotion) {
          const arc = Math.sin(local * Math.PI);
          this.dummy.position.x += Math.cos(token.index * 0.71 + slot) * arc * 0.12;
          this.dummy.position.y += Math.sin(token.index * 0.47 + slot) * arc * 0.12;
          this.dummy.position.z += arc * 0.16;
        }
        this.dummy.rotation.set(
          reducedMotion ? slot * 0.3 : t * 0.7 + token.index * 0.13,
          reducedMotion ? token.index * 0.2 : t * 0.5 + slot * 0.4,
          reducedMotion ? 0 : t * 0.9,
        );
        const envelope = 0.45 + Math.sin(local * Math.PI) * 0.55;
        const scale = (token.index === query ? 0.12 : 0.078) * entry * flowAlpha * envelope;
        this.dummy.scale.setScalar(scale);
        this.dummy.updateMatrix();
        this.layerPackets.setMatrixAt(index, this.dummy.matrix);
      }
    });
    this.layerPackets.instanceMatrix.needsUpdate = true;
  }

  private drawAttention(query: number, key: string): void {
    const context = this.attentionTexture.image.getContext('2d') as CanvasRenderingContext2D;
    const matrix = GPT2.attention[key];
    const n = matrix.length;
    const size = ATTENTION_TEXTURE_SIZE;
    const margin = ATTENTION_TEXTURE_MARGIN;
    const cell = (size - margin * 2) / n;
    context.fillStyle = '#05090f';
    context.fillRect(0, 0, size, size);
    for (let q = 0; q < n; q++) {
      for (let k = 0; k < n; k++) {
        const weight = matrix[q][k];
        const intensity = Math.pow(weight, 0.35);
        const r = Math.round(5 + 246 * intensity);
        const g = Math.round(10 + 224 * intensity);
        const b = Math.round(18 + 198 * intensity);
        context.fillStyle = `rgb(${r},${g},${b})`;
        context.fillRect(margin + k * cell, margin + q * cell, Math.ceil(cell), Math.ceil(cell));
      }
    }
    context.save();
    context.beginPath();
    context.moveTo(margin, margin);
    context.lineTo(size - margin, margin);
    context.lineTo(size - margin, size - margin);
    context.closePath();
    context.clip();
    context.fillStyle = 'rgba(49,106,196,.09)';
    context.fillRect(margin, margin, size - margin * 2, size - margin * 2);
    context.strokeStyle = 'rgba(143,183,200,.13)';
    context.lineWidth = 1;
    for (let offset = -size; offset < size * 2; offset += 15) {
      context.beginPath();
      context.moveTo(margin + offset, margin);
      context.lineTo(margin + offset + size, size - margin);
      context.stroke();
    }
    context.restore();
    context.save();
    context.lineWidth = 1;
    for (const line of this.lineNumbers) {
      const tokens = this.lineTokens.get(line)!;
      const start = tokens[0].index;
      const x = margin + start * cell;
      const y = margin + start * cell;
      context.strokeStyle = PALETTE[line - this.lineNumbers[0]];
      context.globalAlpha = 0.7;
      context.beginPath();
      context.moveTo(x, margin);
      context.lineTo(x, size - margin);
      context.moveTo(margin, y);
      context.lineTo(size - margin, y);
      context.stroke();
      context.globalAlpha = 0.9;
      context.fillStyle = PALETTE[line - this.lineNumbers[0]];
      context.font = '11px IBM Plex Mono, monospace';
      context.fillText(`L${line}`, x + 3, margin - 25);
    }
    context.globalAlpha = 0.9;
    context.strokeStyle = '#e6b52e';
    context.lineWidth = 2;
    context.strokeRect(margin - 1, margin + query * cell - 1, n * cell + 2, cell + 2);
    context.strokeStyle = '#316ac4';
    context.strokeRect(margin + query * cell - 1, margin - 1, cell + 2, n * cell + 2);
    context.globalAlpha = 0.28;
    context.strokeStyle = '#eee7d5';
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(margin, margin);
    context.lineTo(margin + n * cell, margin + n * cell);
    context.stroke();
    if (query < n - 1) {
      const futureX = margin + (query + 1) * cell;
      context.globalAlpha = 0.72;
      context.strokeStyle = '#db493b';
      context.setLineDash([4, 4]);
      context.beginPath();
      context.moveTo(futureX, margin);
      context.lineTo(futureX, margin + query * cell);
      context.stroke();
      context.setLineDash([]);
      context.globalAlpha = 1;
      context.fillStyle = '#91a6b2';
      context.textAlign = 'right';
      context.font = '11px IBM Plex Mono, monospace';
      context.fillText('FUTURE k > q / EXACT ZERO', size - margin - 8, margin + 18);
      context.textAlign = 'left';
    }
    context.globalAlpha = 1;
    context.fillStyle = '#91a6b2';
    context.font = '12px IBM Plex Mono, monospace';
    for (let i = 0; i < n; i += 4) {
      context.fillText(String(i), margin + i * cell - 2, margin - 9);
      context.fillText(String(i), margin - 23, margin + i * cell + 10);
    }
    context.fillText(String(n - 1), margin + (n - 1) * cell - 12, margin - 9);
    context.fillText('KEY k →', size - 116, 22);
    context.save();
    context.translate(17, size - 116);
    context.rotate(-Math.PI / 2);
    context.fillText('QUERY q ↓', 0, 0);
    context.restore();
    context.fillStyle = '#e6b52e';
    context.fillText(`q${query}`, size - margin + 7, margin + query * cell + 11);
    context.restore();
    this.attentionTexture.needsUpdate = true;
  }

  private attentionStats(key: string, query: number): AttentionStats {
    let entropy = 0;
    let mass = 0;
    let topWeight = 0;
    let topKey = 0;
    const row = GPT2.attention[key][query];
    for (let k = 0; k <= query; k++) {
      const weight = row[k];
      if (weight <= 0) continue;
      mass += weight;
      entropy -= weight * Math.log2(weight);
      if (weight > topWeight) {
        topWeight = weight;
        topKey = k;
      }
    }
    return { entropy, topWeight, topKey, mass };
  }

  private updateAttentionUI(query: number, key: string): void {
    setText(this.attentionCaption, GPT2.metadata.headLabels[key]);
    const token = GPT2.tokens[query];
    const n = GPT2.tokens.length;
    setText(this.matrixInfo, `A[${query},k] · ${n}×${n} · query ${token.id} ${token.string} · layer/head indices are zero-based`);
    for (const [cellKey, cell] of this.headCells) cell.classList.toggle('is-active', cellKey === key);
    this.headStats.clear();
    for (const cellKey of GPT2.metadata.attentionKeysInOrder) {
      const stats = this.attentionStats(cellKey, query);
      this.headStats.set(cellKey, stats);
      const bar = this.headBars.get(cellKey);
      if (bar) bar.style.setProperty('--head-weight', String(stats.topWeight));
      const cell = this.headCells.get(cellKey);
      if (cell) {
        cell.title = `${cellKey} · q${query} · entropy ${stats.entropy.toFixed(5)} bits · top-1 ${stats.topWeight.toPrecision(7)} at k${stats.topKey} · ΣA ${stats.mass.toFixed(7)}`;
      }
    }
    for (const layer of GPT2.metadata.selectedLayers) {
      const label = this.headLayerLabels.get(layer);
      if (!label) continue;
      const layerStats = GPT2.metadata.selectedHeads.map(head => this.headStats.get(this.headKey(layer, head))!);
      const meanEntropy = layerStats.reduce((sum, stats) => sum + stats.entropy, 0) / layerStats.length;
      label.title = `layer ${layer} · selected-head mean entropy ${meanEntropy.toFixed(5)} bits at q${query}`;
      label.classList.toggle('is-active-layer', key.startsWith(`L${pad2(layer)}-`));
    }
    const ranked = GPT2.attention[key][query]
      .map((weight, keyIndex) => ({ weight, key: keyIndex }))
      .filter(entry => entry.key <= query && entry.weight > 0)
      .sort((a, b) => b.weight - a.weight || a.key - b.key);
    this.rankedKeys = ranked;
    this.weightReadout.forEach((row, index) => {
      const entry = ranked[index];
      if (!entry) {
        setText(row, '—');
        return;
      }
      const keyToken = GPT2.tokens[entry.key];
      setText(row, `${pad2(index + 1)}  k${pad2(entry.key)}  ${keyToken.id} ${keyToken.string}  ${entry.weight.toPrecision(7)}`);
      row.style.color = index === 0 ? '#e6b52e' : '#a9bdc5';
    });
  }

  private formatCellWeight(value: number): string {
    if (!(value > 0)) return '0';
    if (value >= 0.01) return value.toFixed(4);
    if (value >= 0.0001) return value.toFixed(5);
    return value.toExponential(1);
  }

  private detailColumnMass(key: string, column: number): number {
    const matrix = GPT2.attention[key];
    let mass = 0;
    for (let query = 0; query < matrix.length; query++) mass += matrix[query][column];
    return mass;
  }

  private syncAttentionDetail(query: number, head: string): void {
    const matrix = GPT2.attention[head];
    const row = matrix[query];
    const n = matrix.length;
    const blockSize = 8;
    const blockStart = Math.min(Math.max(0, query - (blockSize - 1)), n - blockSize);
    const stats = this.headStats.get(head) ?? this.attentionStats(head, query);
    this.detailBlockStart = blockStart;
    setText(this.detailHeadTag, `${head} · q${pad2(query)} ${GPT2.tokens[query].id} ${GPT2.tokens[query].string}`);
    for (let column = 0; column < blockSize; column++) setText(this.detailColumnHeads[column], pad2(blockStart + column));
    for (let rowIndex = 0; rowIndex < blockSize; rowIndex++) {
      const rowQuery = blockStart + rowIndex;
      setText(this.detailRowLabels[rowIndex], `q${pad2(rowQuery)}`);
      this.detailRowLabels[rowIndex].classList.toggle('is-query', rowQuery === query);
      for (let column = 0; column < blockSize; column++) {
        const columnKey = blockStart + column;
        const value = columnKey <= rowQuery ? matrix[rowQuery][columnKey] : 0;
        const cell = this.detailCells[rowIndex * blockSize + column];
        const intensity = Math.pow(value, 0.35);
        cell.style.background = value > 0
          ? `rgb(${Math.round(5 + 246 * intensity)},${Math.round(10 + 224 * intensity)},${Math.round(18 + 198 * intensity)})`
          : '';
        cell.classList.toggle('is-zero', value <= 0);
        cell.classList.toggle('is-query', rowQuery === query);
        setText(cell, this.formatCellWeight(value));
      }
    }
    setText(this.detailLiveCell, `A[q${pad2(query)},k${pad2(stats.topKey)}] ${stats.topWeight.toPrecision(6)}`);
    setText(this.detailLiveRow, `ΣA ${stats.mass.toFixed(6)} · H ${stats.entropy.toFixed(3)}b`);
    const logits: number[] = [];
    const columns: number[] = [];
    const weights: number[] = [];
    for (let column = 0; column < blockSize; column++) {
      const columnKey = blockStart + column;
      const weight = row[columnKey];
      weights.push(weight);
      columns.push(this.detailColumnMass(head, columnKey));
      logits.push(weight > 0 && stats.topWeight > 0 ? Math.log(weight) - Math.log(stats.topWeight) : 0);
    }
    const logitMax = Math.max(1e-6, ...logits.map(value => Math.abs(value)));
    const columnMax = Math.max(1e-6, ...columns);
    const weightMax = Math.max(1e-6, ...weights);
    this.detailLanes.forEach((lane, laneIndex) => {
      for (let column = 0; column < blockSize; column++) {
        const columnKey = blockStart + column;
        const value = laneIndex === 0 ? logits[column] : laneIndex === 1 ? columns[column] : weights[column];
        const normalized = laneIndex === 0
          ? Math.abs(value) / logitMax
          : laneIndex === 1 ? value / columnMax : value / weightMax;
        const missing = laneIndex === 0 && (!(weights[column] > 0) || columnKey > query);
        setText(lane.values[column], missing ? '—' : laneIndex === 0 ? value.toFixed(2) : laneIndex === 1 ? value.toFixed(4) : this.formatCellWeight(value));
        lane.bars[column].style.setProperty('--v', clamp(normalized).toFixed(4));
      }
    });
  }

  private updateAttentionDetailFrame(t: number, rigAlpha: number, scannedKey: number): void {
    const alpha = this.attentionDetailBeat(t) * rigAlpha;
    this.detailInset.style.opacity = String(alpha);
    this.detailInset.style.transform = `translateY(${((1 - alpha) * 6).toFixed(2)}px)`;
    if (alpha <= 0.001) return;
    const scanColumn = scannedKey - this.detailBlockStart;
    const inBlock = scanColumn >= 0 && scanColumn < 8;
    for (let index = 0; index < this.detailCells.length; index++) {
      this.detailCells[index].classList.toggle('is-scan', inBlock && index % 8 === scanColumn);
    }
    for (const lane of this.detailLanes) {
      lane.values.forEach((value, column) => value.parentElement?.classList.toggle('is-scan', inBlock && column === scanColumn));
    }
  }

  private attentionDetailBeat(t: number): number {
    if (t < 60.85 || t >= this.cityStart) return 0;
    return smooth((t - 60.85) / 0.5) * (1 - smooth((t - 63.95) / 0.5));
  }

  private updateHeadComparison(line: number, progress: number, query: number, key: string): void {
    const activeLayerIndex = GPT2.metadata.selectedLayers.findIndex(layer => key.startsWith(`L${pad2(layer)}-`));
    if (activeLayerIndex < 0) return;
    const head = GPT2.metadata.selectedHeads.find(candidate => key.endsWith(`-H${pad2(candidate)}`));
    if (head === undefined) return;
    const offset = line === this.lineNumbers[3] ? (progress < 0.52 ? 1 : 2) : 1;
    const compareLayer = GPT2.metadata.selectedLayers[(activeLayerIndex + offset) % GPT2.metadata.selectedLayers.length];
    const compareKey = this.headKey(compareLayer, head);
    const activeStats = this.headStats.get(key);
    const compareStats = this.headStats.get(compareKey);
    if (!activeStats || !compareStats) return;
    const delta = compareStats.entropy - activeStats.entropy;
    setText(
      this.headComparison,
      `q${query} · ${key} ${activeStats.entropy.toFixed(2)} ↔ ${compareKey} ${compareStats.entropy.toFixed(2)} · ΔH ${delta >= 0 ? '+' : ''}${delta.toFixed(2)}`,
    );
  }

  private updateAttentionArcs(query: number, key: string): void {
    const weights = GPT2.attention[key][query];
    const start = this.tokenPositions[query];
    this.attentionPaths.length = 0;
    for (let k = 0; k <= query; k++) {
      const weight = weights[k];
      if (weight <= 0) continue;
      const end = this.tokenPositions[k];
      const dx = end.x - start.x;
      const dy = end.y - start.y;
      const dz = end.z - start.z;
      const length = Math.max(0.001, Math.hypot(dx, dy, dz));
      const lift = 0.85 + Math.pow(weight, 0.25) * 2.15 + length * 0.08;
      const depthBend = 1.15 + weight * 2.4 + length * 0.16;
      const sideX = -dy / length;
      const sideY = dx / length;
      const controlA = start.clone().lerp(end, 0.26).add(new THREE.Vector3(
        sideX * lift * 0.58,
        sideY * lift * 0.58,
        depthBend,
      ));
      const controlB = start.clone().lerp(end, 0.74).add(new THREE.Vector3(
        -sideX * lift * 0.32,
        -sideY * lift * 0.32,
        depthBend * (0.82 + weight * 0.28),
      ));
      this.attentionPaths.push({
        start,
        controlA,
        controlB,
        end,
        weight,
        phase: (k * 0.61803398875 + query * 0.07) % 1,
        keyIndex: k,
        rank: 0,
        visibility: 0,
      });
    }
    this.attentionPaths.sort((a, b) => b.weight - a.weight || a.keyIndex - b.keyIndex);
    this.attentionPaths.length = Math.min(this.attentionPaths.length, 18);
    this.attentionPaths.forEach((path, index) => { path.rank = index; });
    this.attentionArcs.geometry.setDrawRange(0, 0);
    this.queryMarker.position.copy(start);
    this.queryMarker.position.z += 0.24;
  }

  private queryRowTiming(query: number, cue: LyricCue): { start: number; duration: number } {
    const tokens = this.lineTokens.get(cue.line)!;
    const first = tokens[0].index;
    const span = Math.max(1, tokens[tokens.length - 1].index - first);
    const lineDuration = Math.max(0.001, cue.end - cue.start);
    return {
      start: cue.start + (Math.max(0, query - first - 0.5) / span) * lineDuration,
      duration: lineDuration / span,
    };
  }

  private attentionColumnX(key: number): number {
    return 2.25 - ATTENTION_MATRIX_SIZE / 2 + (key + 0.5) * ATTENTION_CELL_SIZE;
  }

  private attentionRowY(query: number): number {
    return -0.65 + ATTENTION_MATRIX_SIZE / 2 - (query + 0.5) * ATTENTION_CELL_SIZE;
  }

  private attentionBoundaryX(keyCount: number): number {
    return 2.25 - ATTENTION_MATRIX_SIZE / 2 + keyCount * ATTENTION_CELL_SIZE;
  }

  private scannedKey(query: number, cue: LyricCue, t: number, reducedMotion: boolean): number {
    if (reducedMotion) return this.rankedKeys[0]?.key ?? query;
    const timing = this.queryRowTiming(query, cue);
    const phase = clamp((t - timing.start) / Math.max(0.001, timing.duration));
    return Math.min(query, Math.floor(phase * (query + 1)));
  }

  private updateAttentionScans(queryPosition: number, query: number, cue: LyricCue, t: number, alpha: number, reducedMotion: boolean): void {
    const key = this.scannedKey(query, cue, t, reducedMotion);
    const motion = reducedMotion ? 0.16 : 1;
    const maskFocus = cue.line === this.lineNumbers[2] ? 1 : 0.28;
    const qkvFocus = cue.line === this.lineNumbers[1] ? 1 : 0.22;
    this.attentionScan.position.y = this.attentionRowY(queryPosition);
    const scanPulse = reducedMotion ? 0 : Math.pow(Math.sin(t * 6.2), 2) * 0.08;
    (this.attentionScan.material as THREE.MeshBasicMaterial).opacity = alpha * (0.24 + qkvFocus * 0.24 + scanPulse);
    this.attentionKeyScan.position.x = this.attentionColumnX(key);
    (this.attentionKeyScan.material as THREE.MeshBasicMaterial).opacity = alpha * qkvFocus * (reducedMotion ? 0.42 : 0.56 + 0.16 * Math.sin(t * 8) * motion);
    const hasFuture = query < GPT2.tokens.length - 1;
    this.attentionFutureBoundary.visible = hasFuture && alpha > 0.001;
    this.attentionFutureBoundary.position.x = this.attentionBoundaryX(query + 1);
    (this.attentionFutureBoundary.material as THREE.MeshBasicMaterial).opacity = alpha * maskFocus * (reducedMotion ? 0.48 : 0.62 + 0.18 * Math.sin(t * 5.5) * motion);
  }

  private updateQkvRings(query: number, key: number, head: string, line: number, t: number, alpha: number, reducedMotion: boolean): void {
    const cue = this.cue(this.lineNumbers[1]);
    const age = t - cue.start;
    const visibility = line === this.lineNumbers[1]
      ? smooth(age / 0.2) * (1 - smooth((age - (cue.end - cue.start - 0.18)) / 0.18))
      : 0;
    const weight = GPT2.attention[head][query][key];
    const queryPosition = this.tokenPositions[query];
    const keyPosition = this.tokenPositions[key];
    const ringAlpha = alpha * visibility;
    this.qkvRings.forEach((ring, index) => {
      ring.visible = ringAlpha > 0.001;
      if (index === 1) ring.position.copy(keyPosition);
      else ring.position.copy(queryPosition);
      ring.position.z += 0.46 + index * 0.08;
      ring.rotation.set(
        reducedMotion ? index * 0.22 : age * (0.7 + index * 0.23),
        reducedMotion ? index * -0.18 : age * (index % 2 ? -0.9 : 0.8),
        reducedMotion ? index * 0.3 : age * (index % 2 ? -1.4 : 1.1),
      );
      const pulse = reducedMotion ? 1 : 1 + 0.08 * Math.sin(age * 7 + index);
      const scale = (index === 0 ? 0.92 : index === 1 ? 0.82 + weight * 0.72 : 0.76 + weight * 1.05) * pulse;
      ring.scale.setScalar(scale);
      (ring.material as THREE.MeshBasicMaterial).opacity = ringAlpha * (index === 2 ? 0.48 : 0.72);
    });
  }

  private updateAttentionDetail3D(query: number, scannedKey: number, head: string, t: number, alpha: number, reducedMotion: boolean): void {
    const active = alpha > 0.001;
    this.qkvTriad.visible = active;
    if (!active) return;
    const stats = this.headStats.get(head) ?? this.attentionStats(head, query);
    const weight = GPT2.attention[head][query][scannedKey] ?? 0;
    const focus = clamp(1 - stats.entropy / Math.max(1e-6, Math.log2(query + 1)));
    const lengths = [0.9 + 0.5 * stats.topWeight, 0.82 + 0.6 * Math.sqrt(weight), 0.86 + 0.46 * focus];
    const directions: [number, number, number][] = [
      [0.9, 0.34, 0.5],
      [-0.82, 0.52, 0.42],
      [0.34, -0.52, 0.78],
    ];
    this.qkvArrowParts.forEach((part, index) => {
      const length = lengths[index];
      this.detailAxis.set(directions[index][0], directions[index][1], directions[index][2]).normalize();
      this.qkvArrows[index].quaternion.setFromUnitVectors(this.detailUp, this.detailAxis);
      part.shaft.scale.set(1, Math.max(0.04, length - 0.3), 1);
      part.tip.position.y = Math.max(0.06, length - 0.3);
      part.material.opacity = alpha * (index === 2 ? 0.9 : 0.8);
      const sprite = this.qkvLabelSprites[index];
      if (sprite) {
        sprite.position.copy(this.detailAxis).multiplyScalar(length + 0.17);
        sprite.position.z += 0.12;
        (sprite.material as THREE.SpriteMaterial).opacity = alpha;
      }
    });
    const layer = GPT2.metadata.selectedLayers.find(candidate => head.startsWith(`L${pad2(candidate)}-`)) ?? GPT2.metadata.selectedLayers[0];
    const layerColor = ['#e6b52e', '#316ac4', '#8fb7c8'][Math.max(0, GPT2.metadata.selectedLayers.indexOf(layer))];
    const spin = reducedMotion ? 0 : t * 0.07;
    for (let index = 0; index < 12; index++) {
      const cell = this.headKey(layer, index);
      const cellStats = this.headStats.get(cell);
      const magnitude = cellStats ? 0.12 + 0.4 * cellStats.topWeight : 0.1;
      const tickAngle = index / 12 * TAU + spin;
      const baseX = Math.cos(tickAngle) * 1.36;
      const baseY = Math.sin(tickAngle) * 1.36;
      this.headFanPositions.setXYZ(index * 2, baseX, baseY, 0.03);
      this.headFanPositions.setXYZ(index * 2 + 1, Math.cos(tickAngle) * (1.36 + magnitude), Math.sin(tickAngle) * (1.36 + magnitude), 0.03);
      const activeHead = cell === head;
      this.detailFanColor.set(activeHead ? '#fff0b3' : layerColor).multiplyScalar(activeHead ? 1 : cellStats ? 0.7 : 0.22);
      this.headFanColors.setXYZ(index * 2, this.detailFanColor.r, this.detailFanColor.g, this.detailFanColor.b);
      this.headFanColors.setXYZ(index * 2 + 1, this.detailFanColor.r, this.detailFanColor.g, this.detailFanColor.b);
    }
    this.headFanPositions.needsUpdate = true;
    this.headFanColors.needsUpdate = true;
    (this.detailPlate.material as THREE.MeshBasicMaterial).opacity = alpha * 0.82;
    (this.headFanDial.material as THREE.MeshBasicMaterial).opacity = alpha * 0.5;
    (this.headFan.material as THREE.LineBasicMaterial).opacity = alpha * 0.95;
  }

  private setProcessLane(index: number, label: string, value: string, detail: string, fill: number): void {
    const lane = this.processLanes[index];
    setText(lane.label, label);
    setText(lane.value, value);
    setText(lane.detail, detail);
    lane.bar.style.setProperty('--process-fill', clamp(fill).toFixed(4));
  }

  private updateOpeningPanel(t: number, line: number, query: number, progress: number, head: string, alpha: number, reducedMotion: boolean): void {
    if (alpha <= 0.001) {
      if (this.openingPanel.style.opacity !== '0') this.openingPanel.style.opacity = '0';
      return;
    }
    const lineIndex = clamp(this.lineIndexByNumber.get(line) ?? 0, 0, 3);
    const cue = this.cue(this.lineNumbers[lineIndex]);
    const mode = ['embedding', 'qkv', 'mask', 'compare'][lineIndex];
    if (this.openingPanel.dataset.mode !== mode) this.openingPanel.dataset.mode = mode;
    const titles = ['TOKEN → EMBEDDING → LAYERS', 'QUERY / KEY / VALUE SCAN', 'CAUSAL MASK / FUTURE ZERO', 'HEAD + LAYER COMPARISON'];
    setText(this.processStep, `${pad2(lineIndex + 1)} / 04`);
    setText(this.processTitle, titles[lineIndex]);
    this.processRail.forEach((segment, index) => {
      segment.classList.toggle('is-done', index < lineIndex);
      segment.classList.toggle('is-active', index === lineIndex);
    });
    const token = GPT2.tokens[query];
    const n = GPT2.tokens.length;
    if (lineIndex === 0) {
      const flow = ((t - cue.start) * 0.44 + query * 0.61803398875) % 1;
      this.setProcessLane(0, 'TOKEN ID', `${token.id} ${token.string}`, `index ${query}/${n - 1}`, query / Math.max(1, n - 1));
      this.setProcessLane(1, 'EMBED', `${GPT2.metadata.n_embd}-d`, 'token + position', this.tokenEntry(token, t));
      this.setProcessLane(2, 'LAYERS', GPT2.metadata.selectedLayers.map(layer => pad2(layer)).join(' → '), `flow ${(flow * 100).toFixed(0)}%`, flow);
      setText(this.processNote, 'Exact IDs enter 768-dimensional states; packets traverse the stored layer order 00 → 05 → 11.');
    } else if (lineIndex === 1) {
      const key = this.scannedKey(query, cue, t, reducedMotion);
      const keyToken = GPT2.tokens[key];
      const weight = GPT2.attention[head][query][key];
      const stats = this.headStats.get(head)!;
      this.setProcessLane(0, 'Q', `${token.id} ${token.string}`, `q${query}`, query / Math.max(1, n - 1));
      this.setProcessLane(1, 'K', `${keyToken.id} ${keyToken.string}`, `A ${weight.toPrecision(7)}`, weight);
      this.setProcessLane(2, 'V', 'Σ A[q,k] · v[k]', `ΣA ${stats.mass.toFixed(7)}`, weight);
      setText(this.processNote, t >= this.stimulationStart
        ? 'Stored eager attention weights the value states while reward r(u) begins to climb against 0.20u².'
        : 'Q selects the current token; K scans only visible keys; V is their probability-weighted value state.');
    } else if (lineIndex === 2) {
      const visible = query + 1;
      const future = n - query;
      this.setProcessLane(0, 'QUERY', `q${query}`, `${token.id} ${token.string}`, visible / n);
      this.setProcessLane(1, 'VISIBLE', `k = 0…${query}`, `${visible}/${n} keys`, visible / n);
      this.setProcessLane(2, 'FUTURE', `k = ${query + 1}…${n - 1}`, `${future} exact zeros`, future / n);
      setText(this.processNote, 'Future cells are exactly zero—not merely small—and cannot contribute to the current causal row.');
    } else {
      const activeStats = this.headStats.get(head)!;
      const activeLayerIndex = GPT2.metadata.selectedLayers.findIndex(layer => head.startsWith(`L${pad2(layer)}-`));
      const selectedHead = GPT2.metadata.selectedHeads.find(candidate => head.endsWith(`-H${pad2(candidate)}`)) ?? GPT2.metadata.selectedHeads[0];
      const offset = progress < 0.52 ? 1 : 2;
      const compareLayer = GPT2.metadata.selectedLayers[(activeLayerIndex + offset) % GPT2.metadata.selectedLayers.length];
      const compareKey = this.headKey(compareLayer, selectedHead);
      const compareStats = this.headStats.get(compareKey)!;
      const entropyRange = Math.max(1, Math.log2(query + 1));
      this.setProcessLane(0, 'ACTIVE', head, `q${query}`, activeStats.topWeight);
      this.setProcessLane(1, 'ENTROPY', `${activeStats.entropy.toFixed(4)} bits`, `top1 ${activeStats.topWeight.toPrecision(6)}`, activeStats.entropy / entropyRange);
      this.setProcessLane(2, 'COMPARE', compareKey, `ΔH ${(compareStats.entropy - activeStats.entropy >= 0 ? '+' : '')}${(compareStats.entropy - activeStats.entropy).toFixed(3)}`, compareStats.entropy / entropyRange);
      setText(this.processNote, t >= this.satisfactionStart
        ? 'At u*, dJ/du = 0; farther displacement gives more KL penalty back than additional reward.'
        : 'The same query is compared across real heads and layers; entropy and top-1 come from stored probabilities.');
    }
    const duration = Math.max(0.2, cue.end - cue.start);
    const enter = smooth((t - cue.start) / 0.16);
    const leave = 1 - smooth((t - (cue.start + duration - 0.18)) / 0.18);
    const envelope = enter * leave;
    const drift = reducedMotion ? 0 : Math.sin((t - cue.start) * 2.2) * 1.5;
    this.openingPanel.style.opacity = String(alpha * envelope);
    this.openingPanel.style.transform = `translateY(${(1 - enter) * 5 - (1 - leave) * 4 + drift}px)`;
  }

  private updateAttentionArcCascade(queryPosition: number, cue: LyricCue, t: number, reducedMotion: boolean): void {
    const query = Math.round(queryPosition);
    const timing = this.queryRowTiming(query, cue);
    const age = t - timing.start;
    const cascade = reducedMotion ? 1 : 1 - smooth((t - (this.cityStart - 0.25)) / 0.25);
    const revealDuration = Math.min(0.26, timing.duration * 0.9);
    const rankSpan = Math.max(1, this.attentionPaths.length - 1);
    const stagedFade = reducedMotion ? 1 : 0.2 + 0.8 * (1 - smooth((age - timing.duration * 0.58) / Math.max(0.01, timing.duration * 0.42)));
    const rowFade = lerp(stagedFade, 1, 1 - cascade);
    const color = this.packetColor;
    const point = this.packetPoint;
    const previous = this.packetAhead;
    let vertex = 0;
    for (const path of this.attentionPaths) {
      const delay = (path.rank / rankSpan) * revealDuration * 0.42;
      const stagedReveal = reducedMotion ? 1 : smooth((age - delay) / Math.max(0.01, revealDuration * 0.58));
      const reveal = lerp(stagedReveal, 1, 1 - cascade);
      path.visibility = reveal * rowFade;
      if (path.visibility <= 0.002) continue;
      color.set('#e6b52e').multiplyScalar((0.08 + 0.92 * Math.pow(path.weight, 0.22)) * path.visibility);
      previous.copy(path.start);
      const segments = Math.ceil(14 * reveal);
      for (let segment = 1; segment <= segments; segment++) {
        const s = Math.min(segment / 14, reveal);
        this.attentionPoint(path, s, point);
        this.arcPositions.setXYZ(vertex, previous.x, previous.y, previous.z);
        this.arcColors.setXYZ(vertex, color.r, color.g, color.b);
        vertex++;
        this.arcPositions.setXYZ(vertex, point.x, point.y, point.z);
        this.arcColors.setXYZ(vertex, color.r, color.g, color.b);
        vertex++;
        previous.copy(point);
      }
    }
    this.arcPositions.needsUpdate = true;
    this.arcColors.needsUpdate = true;
    this.attentionArcs.geometry.setDrawRange(0, vertex);
  }

  private attentionPoint(path: AttentionArcPath, s: number, target: THREE.Vector3): void {
    const inv = 1 - s;
    const a = inv * inv * inv;
    const b = 3 * inv * inv * s;
    const c = 3 * inv * s * s;
    const d = s * s * s;
    target.set(
      a * path.start.x + b * path.controlA.x + c * path.controlB.x + d * path.end.x,
      a * path.start.y + b * path.controlA.y + c * path.controlB.y + d * path.end.y,
      a * path.start.z + b * path.controlA.z + c * path.controlB.z + d * path.end.z,
    );
  }

  private updateAttentionPackets(t: number, reducedMotion: boolean): void {
    this.tokenPackets.count = this.attentionPaths.length;
    this.attentionPaths.forEach((path, index) => {
      const speed = 0.26 + Math.sqrt(path.weight) * 0.52;
      const phase = reducedMotion ? 0.1 + path.phase * 0.75 : ((t * speed + path.phase) % 1 + 1) % 1;
      const travel = Math.min(phase, 0.985);
      this.attentionPoint(path, travel, this.packetPoint);
      this.attentionPoint(path, Math.min(1, travel + 0.025), this.packetAhead);
      this.packetTangent.subVectors(this.packetAhead, this.packetPoint).normalize();
      this.dummy.position.copy(this.packetPoint);
      this.dummy.quaternion.setFromUnitVectors(this.packetAxis, this.packetTangent);
      this.dummy.rotateZ(path.phase * TAU);
      const pulse = reducedMotion ? 1 : 1 + 0.18 * Math.sin((t + path.phase) * TAU);
      const scale = (0.58 + Math.pow(path.weight, 0.25) * 0.92) * pulse * path.visibility;
      this.dummy.scale.set(scale, scale, scale * (1.5 + path.weight * 1.8));
      this.dummy.updateMatrix();
      this.tokenPackets.setMatrixAt(index, this.dummy.matrix);
      const token = GPT2.tokens[path.keyIndex];
      this.packetColor.set(PALETTE[token.line - this.lineNumbers[0]]).lerp(this.packetHighlight, 0.22 + Math.sqrt(path.weight) * 0.58);
      this.tokenPackets.setColorAt(index, this.packetColor);
    });
    this.tokenPackets.instanceMatrix.needsUpdate = true;
    if (this.tokenPackets.instanceColor) this.tokenPackets.instanceColor.needsUpdate = true;
  }

  private updateQuerySweep(queryPosition: number, count: number, t: number, alpha: number, reducedMotion: boolean): void {
    const angle = (queryPosition / Math.max(1, count)) * TAU - Math.PI / 2;
    this.querySweep.rotation.z = angle - Math.PI * 0.26;
    (this.querySweep.material as THREE.MeshBasicMaterial).opacity = alpha * (reducedMotion ? 0.24 : 0.36 + 0.12 * Math.sin(t * 2.4));
    this.querySweepTrails.forEach((trail, index) => {
      trail.rotation.z = angle - Math.PI * 0.26 - (index + 1) * 0.16;
      (trail.material as THREE.MeshBasicMaterial).opacity = alpha * (reducedMotion ? 0.08 : 0.09 + 0.05 * Math.sin(t * 3.1 + index * 1.7));
    });
  }

  private headSelectorTarget(line: number, progress: number): { layer: number; head: number } {
    const [a, b, c, d, e, f, g, h] = this.lineNumbers;
    const layer0 = GPT2.metadata.selectedLayers[0];
    const layer5 = GPT2.metadata.selectedLayers[1];
    const layer11 = GPT2.metadata.selectedLayers[2];
    if (line === a) return { layer: layer0, head: smooth((progress - 0.32) / 0.36) };
    if (line === b) return { layer: layer0, head: 2 + smooth(progress) };
    if (line === c) return { layer: layer5, head: progress * 3 };
    if (line === d) return { layer: layer5, head: 3 };
    if (line === e) return { layer: layer11, head: 4 };
    if (line === f) return { layer: layer11, head: 1 };
    if (line === g) return { layer: layer11, head: 2 };
    if (line === h) return { layer: layer11, head: 4 };
    return { layer: layer0, head: 0 };
  }

  private headSweepPoint(layer: number, head: number): { x: number; y: number } | null {
    const heads = GPT2.metadata.selectedHeads;
    const layerIndex = GPT2.metadata.selectedLayers.indexOf(layer);
    const lower = Math.floor(clamp(head, 0, heads.length - 1));
    const upper = Math.min(heads.length - 1, lower + 1);
    const row = this.headDeck.children[layerIndex] as HTMLElement | undefined;
    const from = this.headCells.get(this.headKey(layer, heads[lower]));
    const to = this.headCells.get(this.headKey(layer, heads[upper]));
    if (!row || !from || !to) return null;
    const blend = clamp(head - lower);
    return {
      x: row.offsetLeft + lerp(from.offsetLeft + from.offsetWidth / 2, to.offsetLeft + to.offsetWidth / 2, blend),
      y: row.offsetTop + lerp(from.offsetTop + from.offsetHeight / 2, to.offsetTop + to.offsetHeight / 2, blend),
    };
  }

  private updateHeadSweep(line: number, progress: number, t: number, alpha: number, reducedMotion: boolean): void {
    const target = this.headSelectorTarget(line, progress);
    const point = this.headSweepPoint(target.layer, target.head);
    if (!point) return;
    const lineIndex = this.lineNumbers.indexOf(line);
    const handoff = reducedMotion || lineIndex > 3 ? 1 : smooth((t - this.cue(line).start) / 0.34);
    if (lineIndex > 0 && handoff < 1) {
      const previous = this.headSelectorTarget(this.lineNumbers[lineIndex - 1], 1);
      const from = this.headSweepPoint(previous.layer, previous.head);
      if (from) {
        point.x = lerp(from.x, point.x, handoff);
        point.y = lerp(from.y, point.y, handoff);
      }
    }
    const openingAlpha = 1 - smooth((t - this.cityStart) / 0.65);
    const scan = reducedMotion ? 0 : Math.sin(progress * TAU * 2.5) * 9 * openingAlpha;
    this.headSweep.style.left = `${point.x + scan}px`;
    this.headSweep.style.top = `${point.y}px`;
    this.headSweep.style.opacity = String(alpha * (0.72 + 0.28 * Math.sin(progress * Math.PI)));
    this.headSweep.style.transform = `translate(-50%,-50%) scaleY(${reducedMotion ? 0.82 : 1.05 + 0.24 * Math.sin(progress * TAU * 3)})`;
    this.headSweep.style.boxShadow = `0 0 ${8 + openingAlpha * 12}px #e6b52e,0 0 ${18 + openingAlpha * 20}px #e6b52e88`;
  }

  private tokenEntry(token: GPTToken, t: number): number {
    const lineIndex = this.lineIndexByNumber.get(token.line) ?? -1;
    if (lineIndex >= 0 && lineIndex <= 3) {
      const row = this.lineTokens.get(token.line)!;
      const localIndex = token.index - row[0].index;
      return smooth((t - this.cue(token.line).start - localIndex * 0.032) / 0.42);
    }
    return smooth((t - (this.cityStart - 0.45)) / 0.45);
  }

  private updateTokenNodeScales(query: number, t: number, reducedMotion = false): void {
    let assembled = 0;
    for (let i = 0; i < this.tokenPositions.length; i++) {
      const token = GPT2.tokens[i];
      const entry = this.tokenEntry(token, t);
      if (entry > 0.02) assembled++;
      const base = this.tokenPositions[i];
      this.dummy.position.copy(base);
      if (!reducedMotion && entry < 1) {
        const travel = 1 - entry;
        const angle = Math.atan2(base.y, base.x) + travel * 0.22 * Math.sin(token.index * 0.71);
        const radius = Math.hypot(base.x, base.y) + travel * 1.45;
        this.dummy.position.set(Math.cos(angle) * radius, Math.sin(angle) * radius, base.z - travel * 3.2);
      }
      this.dummy.rotation.set(0, 0, (reducedMotion ? 0 : t * 0.04) + i * 0.13 + (1 - entry) * 0.8);
      const arrival = 1 + Math.sin(entry * Math.PI) * 0.2;
      const scale = (i === query ? 0.23 : 0.12) * entry * arrival;
      this.dummy.scale.setScalar(scale);
      this.dummy.updateMatrix();
      this.tokenNodes.setMatrixAt(i, this.dummy.matrix);
    }
    this.tokenNodes.instanceMatrix.needsUpdate = true;
    this.ringLine.geometry.setDrawRange(0, assembled > 0 ? assembled + 1 : 0);
  }

  private updateTokenStreams(t: number, reducedMotion: boolean): void {
    GPT2.tokens.forEach((token, index) => {
      const lineIndex = this.lineIndexByNumber.get(token.line) ?? -1;
      const row = this.lineTokens.get(token.line)!;
      const localIndex = token.index - row[0].index;
      for (let lane = 0; lane < TOKEN_STREAM_LANES; lane++) {
        const streamIndex = index * TOKEN_STREAM_LANES + lane;
        const seed = this.tokenStreamSeeds[streamIndex];
        const active = lineIndex >= 0 && lineIndex <= 3;
        const travel = active ? clamp((t - this.cue(token.line).start - localIndex * 0.032 - lane * 0.055) / 0.68) : 1;
        const visibility = active ? Math.sin(travel * Math.PI) : 0;
        const eased = 1 - Math.pow(1 - travel, 3);
        this.streamOrigin.set(Math.cos(seed.angle) * seed.radius, Math.sin(seed.angle) * seed.radius * 0.82, seed.depth);
        this.dummy.position.copy(this.streamOrigin).lerp(this.tokenPositions[index], reducedMotion ? travel : eased);
        if (!reducedMotion) {
          const swirl = Math.sin(travel * Math.PI) * (0.28 + lane * 0.1);
          this.dummy.position.x += Math.cos(seed.phase * TAU) * swirl;
          this.dummy.position.y += Math.sin(seed.phase * TAU) * swirl;
          this.dummy.position.z += Math.sin(travel * Math.PI) * 0.7;
        }
        this.streamDirection.subVectors(this.tokenPositions[index], this.dummy.position);
        if (this.streamDirection.lengthSq() < 0.0001) this.streamDirection.set(0, 0, 1);
        else this.streamDirection.normalize();
        this.dummy.quaternion.setFromUnitVectors(this.packetAxis, this.streamDirection);
        const scale = visibility * (reducedMotion ? 0.32 : 0.62 + lane * 0.16);
        this.dummy.scale.set(scale, scale, scale * (1.3 + (1 - travel) * 1.8));
        this.dummy.updateMatrix();
        this.tokenStreams.setMatrixAt(streamIndex, this.dummy.matrix);
      }
    });
    this.tokenStreams.instanceMatrix.needsUpdate = true;
  }

  private updateOpeningNetwork(t: number, cue: LyricCue, query: number, rigAlpha: number, reducedMotion: boolean, openingAlpha: number, onset: number): void {
    const assembly = reducedMotion ? 1 : smooth((t - this.section.start + 0.42) / 0.85);
    const cuePulse = (start: number, decay: number, strength: number) => t >= start ? Math.exp(-(t - start) * decay) * strength : 0;
    const pulse = (
      Math.max(
        cuePulse(this.section.start, 5.5, 0.75),
        cuePulse(this.stimulationStart, 6.5, 1),
        cuePulse(this.satisfactionStart, 4.2, 1.35),
        ...this.lineNumbers.slice(0, 4).map(line => cuePulse(this.cue(line).start, 5.8, 0.72)),
      ) + clamp(onset) * 0.24
    ) * openingAlpha * (reducedMotion ? 0.25 : 1);
    this.tokenRing.scale.setScalar(0.96 + assembly * 0.04 + pulse * 0.018);
    this.outerRing.scale.setScalar(1 + pulse * 0.075);
    (this.outerRing.material as THREE.MeshBasicMaterial).opacity = rigAlpha * (0.2 + openingAlpha * (0.07 + pulse * 0.32));
    (this.ringLine.material as THREE.LineBasicMaterial).opacity = rigAlpha * (0.42 + openingAlpha * pulse * 0.24);
    (this.frameEdges.material as THREE.LineBasicMaterial).color.set('#316ac4').lerp(this.packetHighlight, pulse * 0.55);
    (this.frameEdges.material as THREE.LineBasicMaterial).opacity = rigAlpha * (0.7 + openingAlpha * pulse * 0.3);
    (this.attentionGlow.material as THREE.MeshBasicMaterial).opacity = rigAlpha * (0.11 + openingAlpha * (assembly * 0.05 + pulse * 0.18));
    this.attentionPlane.scale.y = lerp(0.08, 1, assembly);
    this.attentionGlow.scale.y = this.attentionPlane.scale.y;

    const timing = this.queryRowTiming(query, cue);
    const age = t - timing.start;
    this.queryRings.forEach((ring, index) => {
      const phase = reducedMotion ? 0.28 + index * 0.2 : ((age / (timing.duration * (1 + index * 0.45)) + index * 0.31) % 1 + 1) % 1;
      const expansion = reducedMotion ? 1 + index * 0.35 : 0.55 + phase * (3.1 + index * 0.45);
      ring.position.copy(this.queryMarker.position);
      ring.position.z += index * 0.035;
      ring.rotation.set(
        reducedMotion ? index * 0.12 : age * (index % 2 ? 1.1 : -0.8) + index * 0.22,
        reducedMotion ? -index * 0.16 : age * (index % 2 ? -0.7 : 0.9) - index * 0.18,
        reducedMotion ? index * 0.2 : age * (index % 2 ? -2.4 : 2.4) + index * 0.7,
      );
      ring.scale.setScalar(expansion);
      const envelope = reducedMotion ? 0.2 : Math.pow(1 - phase, 1.6);
      (ring.material as THREE.MeshBasicMaterial).opacity = rigAlpha * openingAlpha * (0.1 + envelope * 0.52);
      ring.visible = openingAlpha > 0.001 && age >= -timing.duration * 0.25;
    });

    const opening = openingAlpha * rigAlpha;
    this.openingRig.visible = opening > 0.001;
    if (this.openingRig.visible) {
      this.openingHalo.material.uniforms.uTime.value = reducedMotion ? 0 : t;
      this.openingHalo.material.uniforms.uReveal.value = assembly;
      this.openingHalo.material.uniforms.uAlpha.value = opening * (0.5 + 0.2 * assembly + pulse * 0.22);
      this.openingCore.scale.setScalar(reducedMotion ? 1 : 1 + 0.12 * Math.sin(t * 1.7) + pulse * 0.16);
      this.openingCore.material.opacity = opening * (0.42 + 0.16 * pulse);
      if (!reducedMotion) this.openingRig.rotation.z = t * 0.022;
      else this.openingRig.rotation.z = 0;
      this.openingRings.forEach((ring, index) => {
        if (!reducedMotion) ring.rotation.z = t * (0.018 + index * 0.006) * (index % 2 ? -1 : 1);
        else ring.rotation.z = 0;
        (ring.material as THREE.MeshBasicMaterial).opacity = opening * (0.22 - index * 0.05 + pulse * 0.08);
      });
      (this.openingTicks.material as THREE.LineBasicMaterial).opacity = opening * (0.11 + pulse * 0.12);
    }
  }

  private buildCity(): void {
    const random = mulberry32(0x05c104);
    for (let row = 0; row < 48; row++) {
      for (let sideIndex = 0; sideIndex < 2; sideIndex++) {
        const side = sideIndex === 0 ? -1 : 1;
        for (let lane = 0; lane < 9; lane++) {
          const specIndex = this.buildingSpecs.length;
          this.buildingSpecs.push({
            x: side * (12.5 + lane * 5.1 + (random() - 0.5) * 1.3),
            z: 8 - row * 5.0 + (random() - 0.5) * 1.8,
            width: 2.6 + random() * 1.25,
            depth: 3.1 + random() * 1.1,
            band: lane + row * 3 + sideIndex * 7,
            crown: 0.5 + 0.5 * Math.sin(specIndex * 12.9898 + 4.14),
            yaw: (random() - 0.5) * 0.1,
          });
        }
      }
    }
    // A distant cross-street skyline closes the canyon vanish point behind the portal.
    for (let i = 0; i < 22; i++) {
      this.buildingSpecs.push({
        x: (random() - 0.5) * 92,
        z: -228 - random() * 44,
        width: 4.2 + random() * 4.8,
        depth: 4.0 + random() * 4.5,
        band: i * 7 + 5,
        crown: random(),
        yaw: (random() - 0.5) * 0.2,
      });
    }
    this.buildingMaterial = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: true,
      uniforms: {
        uOpacity: { value: 1 },
        uPulse: { value: 0 },
        uTime: { value: 0 },
        uMotion: { value: 1 },
      },
      vertexShader: `
        varying vec3 vLocal;
        varying vec3 vNormal;
        varying vec3 vColor;
        varying float vHeight;
        varying float vDepth;
        varying vec3 vViewPos;
        varying float vEnergy;
        varying float vPhase;
        attribute float aEnergy;
        attribute float aPhase;
        void main() {
          vec4 world = modelMatrix * instanceMatrix * vec4(position, 1.0);
          vec4 view = viewMatrix * world;
          vLocal = position;
          vNormal = normalize(normalMatrix * mat3(instanceMatrix) * normal);
          vColor = instanceColor;
          vHeight = length(instanceMatrix[1].xyz);
          vDepth = -view.z;
          vViewPos = view.xyz;
          vEnergy = clamp(aEnergy, 0.0, 1.0);
          vPhase = aPhase;
          gl_Position = projectionMatrix * view;
        }
      `,
      fragmentShader: `
        uniform float uOpacity;
        uniform float uPulse;
        uniform float uTime;
        uniform float uMotion;
        varying vec3 vLocal;
        varying vec3 vNormal;
        varying vec3 vColor;
        varying float vHeight;
        varying float vDepth;
        varying vec3 vViewPos;
        varying float vEnergy;
        varying float vPhase;
        float hash21(vec2 p) {
          return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
        }
        void main() {
          float face = 1.0 - step(0.55, abs(vNormal.y));
          float sideCoord = abs(vNormal.x) > 0.55 ? vLocal.z : vLocal.x;
          float u = sideCoord + 0.5;
          float v = vLocal.y + 0.5;
          float floors = max(8.0, vHeight * 1.45);
          vec2 grid = vec2(u * 14.0, v * floors);
          vec2 cell = fract(grid);
          vec2 id = floor(grid) + floor(vPhase * 137.0);
          float pane = step(0.24, cell.x) * step(cell.x, 0.68) * step(0.28, cell.y) * step(cell.y, 0.68);
          pane *= face;
          vec2 micro = fract(grid * 2.0);
          float microPane = step(0.43, micro.x) * step(micro.x, 0.56) * step(0.34, micro.y) * step(micro.y, 0.64) * face;
          float windowSeed = hash21(id + 0.37);
          float lit = smoothstep(0.40, 0.62, windowSeed);
          float flicker = 0.84 + 0.16 * sin(uTime * uMotion * (0.8 + vEnergy * 3.2) + windowSeed * 37.0);
          vec3 warm = vec3(0.62, 0.32, 0.08);
          vec3 cool = vec3(0.11, 0.30, 0.45);
          float warmPick = step(0.60, hash21(id + 7.1));
          vec3 windowColor = mix(cool, warm, warmPick);
          vec3 N = normalize(vNormal);
          float diffuse = 0.35 + 0.65 * max(dot(N, normalize(vec3(-0.45, 0.72, 0.52))), 0.0);
          vec3 steel = mix(vec3(0.004, 0.006, 0.010), vColor * 0.08, 0.58);
          steel *= 0.68 + 0.5 * diffuse;
          vec3 V = normalize(-vViewPos);
          float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.4);
          vec3 sky = mix(vec3(0.006, 0.012, 0.022), vec3(0.026, 0.055, 0.10), clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
          vec3 color = steel + sky * fresnel * 0.72;
          color += vec3(0.012, 0.022, 0.038) * smoothstep(0.15, 1.0, v) * (0.35 + 0.65 * fresnel);
          float windowGain = (0.16 + 0.6 * lit) * flicker * (0.62 + 0.5 * vEnergy);
          color += windowColor * pane * windowGain;
          color += windowColor * microPane * 0.055 * lit * (0.5 + 0.6 * vEnergy);
          float spandrel = smoothstep(0.82, 0.9, cell.y) * (1.0 - smoothstep(0.92, 0.98, cell.y));
          color += vec3(0.022, 0.038, 0.058) * spandrel * face * 0.8;
          float corner = smoothstep(0.455, 0.498, abs(sideCoord)) * face;
          vec3 neon = mix(vec3(0.03, 0.095, 0.15), vec3(0.22, 0.10, 0.035), warmPick);
          color += neon * corner * (0.24 + 0.55 * vEnergy);
          float roofEdge = smoothstep(0.44, 0.49, abs(vLocal.y)) * step(0.55, abs(vNormal.y));
          color += neon * roofEdge * 0.22 * (0.4 + vEnergy);
          color += uPulse * vec3(0.42, 0.045, 0.02) * (0.10 + corner * 0.42);
          float fog = 1.0 - exp(-pow(max(vDepth - 5.0, 0.0) / 58.0, 1.55));
          vec3 fogColor = mix(vec3(0.008, 0.014, 0.026), vec3(0.024, 0.048, 0.088), smoothstep(20.0, 190.0, vDepth));
          color = mix(color, fogColor, clamp(fog, 0.0, 0.97));
          gl_FragColor = vec4(color, uOpacity);
        }
      `,
    });
    const footprint = new THREE.Shape();
    footprint.moveTo(-0.5, -0.5);
    footprint.lineTo(0.5, -0.5);
    footprint.lineTo(0.5, 0.5);
    footprint.lineTo(-0.5, 0.5);
    footprint.closePath();
    const buildingGeometry = new THREE.ExtrudeGeometry(footprint, {
      depth: 0.84,
      steps: 1,
      bevelEnabled: true,
      bevelSegments: 1,
      bevelSize: 0.045,
      bevelThickness: 0.08,
      curveSegments: 1,
    });
    buildingGeometry.translate(0, 0, -0.42);
    this.cityEnergy = new THREE.InstancedBufferAttribute(new Float32Array(this.buildingSpecs.length), 1);
    this.cityEnergy.setUsage(THREE.DynamicDrawUsage);
    const phases = new Float32Array(this.buildingSpecs.length);
    this.buildingSpecs.forEach((_, index) => { phases[index] = (index * 0.61803398875) % 1; });
    buildingGeometry.setAttribute('aEnergy', this.cityEnergy);
    buildingGeometry.setAttribute('aPhase', new THREE.InstancedBufferAttribute(phases, 1));
    this.buildings = new THREE.InstancedMesh(buildingGeometry, this.buildingMaterial, this.buildingSpecs.length);
    this.buildings.frustumCulled = false;
    this.cityTiers = new THREE.InstancedMesh(buildingGeometry, this.buildingMaterial, this.buildingSpecs.length);
    this.cityTiers.frustumCulled = false;
    this.cityTiers2 = new THREE.InstancedMesh(buildingGeometry, this.buildingMaterial, this.buildingSpecs.length);
    this.cityTiers2.frustumCulled = false;
    this.cityCrowns = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(0.022, 0.036, 1, 5),
      new THREE.MeshBasicMaterial({
        color: '#ffffff', transparent: true, opacity: 0.46, depthWrite: false, blending: THREE.AdditiveBlending,
      }),
      this.buildingSpecs.length,
    );
    this.cityCrowns.frustumCulled = false;
    this.cityBeacons = new THREE.InstancedMesh(
      new THREE.SphereGeometry(0.07, 8, 6),
      new THREE.MeshBasicMaterial({
        color: '#ffffff', transparent: true, opacity: 0.78, depthWrite: false, blending: THREE.AdditiveBlending,
      }),
      this.buildingSpecs.length,
    );
    this.cityBeacons.frustumCulled = false;
    const palette = ['#3b556b', '#2b3b49', '#7d613f', '#533a50'];
    const antennaTints = ['#6f93ad', '#b08a5a', '#7a5568', '#8aa2b2'];
    const beaconTints = ['#78a9c4', '#d8a45a', '#b06a52', '#9fc0cf'];
    this.buildingSpecs.forEach((spec, index) => {
      const choice = random();
      const color = palette[choice < 0.52 ? 0 : choice < 0.76 ? 1 : choice < 0.92 ? 2 : 3];
      this.buildings.setColorAt(index, new THREE.Color(color));
      this.cityTiers.setColorAt(index, new THREE.Color(color).multiplyScalar(0.92));
      this.cityTiers2.setColorAt(index, new THREE.Color(color).multiplyScalar(0.84));
      const accent = choice < 0.5 ? 0 : choice < 0.82 ? 1 : choice < 0.94 ? 2 : 3;
      this.cityCrowns.setColorAt(index, new THREE.Color(antennaTints[accent]));
      this.cityBeacons.setColorAt(index, new THREE.Color(beaconTints[accent]));
      this.placeTower(index, spec, 2.2 + 13.5 * spec.crown * 0.4);
    });
    this.buildings.instanceColor!.needsUpdate = true;
    this.cityTiers.instanceColor!.needsUpdate = true;
    this.cityTiers2.instanceColor!.needsUpdate = true;
    this.cityCrowns.instanceColor!.needsUpdate = true;
    this.cityBeacons.instanceColor!.needsUpdate = true;
    this.trackInstanceMesh(this.buildings);
    this.trackInstanceMesh(this.cityTiers);
    this.trackInstanceMesh(this.cityTiers2);
    this.trackInstanceMesh(this.cityCrowns);
    this.trackInstanceMesh(this.cityBeacons);
    this.city.add(this.buildings, this.cityTiers, this.cityTiers2, this.cityBeacons);

    const decor = new THREE.Group();
    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(300, 360),
      new THREE.MeshStandardMaterial({ color: '#04070d', metalness: 0.5, roughness: 0.4, transparent: true }),
    );
    ground.rotation.x = -Math.PI / 2;
    ground.position.set(0, -6.03, -150);
    const grid = new THREE.GridHelper(360, 90, '#173d63', '#0a1624');
    grid.position.set(0, -5.99, -150);
    const road = new THREE.Mesh(
      new THREE.PlaneGeometry(18.5, 360),
      new THREE.MeshBasicMaterial({ color: '#2b5c80', transparent: true, opacity: 0.26, depthWrite: false }),
    );
    road.rotation.x = -Math.PI / 2;
    road.position.set(0, -5.97, -150);
    for (const x of [-8.5, 8.5]) {
      const lane = new THREE.Mesh(
        new THREE.BoxGeometry(0.03, 0.018, 360),
        new THREE.MeshBasicMaterial({ color: '#8a6a3f', transparent: true, opacity: 0.45 }),
      );
      lane.position.set(x, -5.94, -150);
      decor.add(lane);
    }
    for (const x of [-9.4, 9.4]) {
      const curb = new THREE.Mesh(
        new THREE.BoxGeometry(0.05, 0.02, 360),
        new THREE.MeshBasicMaterial({
          color: x < 0 ? '#3f6a86' : '#8a6a45', transparent: true, opacity: 0.22,
          blending: THREE.AdditiveBlending, depthWrite: false,
        }),
      );
      curb.position.set(x, -5.9, -150);
      decor.add(curb);
    }

    const portalPositions: number[] = [];
    const portalColors: number[] = [];
    for (let row = 0; row < 24; row++) {
      const z = 2 - row * 12;
      const left = -10.2;
      const right = 10.2;
      const bottom = -5.85;
      const top = 9.0;
      const corners = [
        [left, bottom, z, left, top, z],
        [left, top, z, right, top, z],
        [right, top, z, right, bottom, z],
        [right, bottom, z, left, bottom, z],
      ];
      const color = new THREE.Color(PALETTE[row % 4]).lerp(new THREE.Color('#8fa7b5'), 0.55).multiplyScalar(0.42);
      for (const segment of corners) {
        portalPositions.push(...segment);
        portalColors.push(color.r, color.g, color.b, color.r, color.g, color.b);
      }
    }
    const portalGeometry = new THREE.BufferGeometry();
    portalGeometry.setAttribute('position', new THREE.Float32BufferAttribute(portalPositions, 3));
    portalGeometry.setAttribute('color', new THREE.Float32BufferAttribute(portalColors, 3));
    this.portalMaterial = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.28, depthWrite: false, blending: THREE.AdditiveBlending });
    decor.add(new THREE.LineSegments(portalGeometry, this.portalMaterial));

    const starPositions = new Float32Array(900 * 3);
    for (let i = 0; i < 900; i++) {
      starPositions[i * 3] = (random() - 0.5) * 190;
      starPositions[i * 3 + 1] = -4 + random() * 70;
      starPositions[i * 3 + 2] = 10 - random() * 300;
    }
    const starGeometry = new THREE.BufferGeometry();
    starGeometry.setAttribute('position', new THREE.BufferAttribute(starPositions, 3));
    decor.add(new THREE.Points(starGeometry, new THREE.PointsMaterial({ color: '#8ea8b8', size: 0.08, transparent: true, opacity: 0.32, depthWrite: false })));

    // Vertical light shafts: soft additive cards that turn the fog into volume.
    const shaftTexture = this.canvasTexture(64, 256, context => {
      const image = context.createImageData(64, 256);
      for (let y = 0; y < 256; y++) {
        const v = y / 255;
        const vertical = Math.pow(Math.sin(Math.PI * v), 0.7);
        for (let x = 0; x < 64; x++) {
          const u = (x / 63 - 0.5) * 2;
          const alpha = Math.exp(-u * u * 3.6) * vertical;
          const index = (y * 64 + x) * 4;
          image.data[index] = 255;
          image.data[index + 1] = 255;
          image.data[index + 2] = 255;
          image.data[index + 3] = Math.round(clamp(alpha) * 255);
        }
      }
      context.putImageData(image, 0, 0);
    });
    const shaftPlacements = [
      { z: -12, x: -7.8, w: 5.5, hue: '#4d738c' },
      { z: -38, x: 9.4, w: 7.5, hue: '#9a774c' },
      { z: -70, x: -11.5, w: 6.5, hue: '#4d738c' },
      { z: -104, x: 8.2, w: 8.5, hue: '#9a774c' },
      { z: -138, x: -10.4, w: 6.0, hue: '#4d738c' },
      { z: -168, x: 11.8, w: 9.0, hue: '#8a6a45' },
      { z: -194, x: -8.6, w: 7.0, hue: '#3f6a86' },
    ];
    shaftPlacements.forEach((shaft, index) => {
      const mesh = new THREE.Mesh(
        new THREE.PlaneGeometry(shaft.w, 44),
        new THREE.MeshBasicMaterial({
          map: shaftTexture, color: shaft.hue, transparent: true, opacity: 0.055,
          blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
        }),
      );
      mesh.position.set(shaft.x, 16, shaft.z);
      mesh.rotation.z = (index % 2 ? -1 : 1) * 0.025;
      mesh.renderOrder = 1;
      decor.add(mesh);
    });

    const dustCount = 460;
    const dustPositions = new Float32Array(dustCount * 3);
    this.cityDustPhases = new Float32Array(dustCount);
    for (let i = 0; i < dustCount; i++) {
      dustPositions[i * 3] = (random() - 0.5) * 84;
      dustPositions[i * 3 + 1] = -2 + random() * 26;
      dustPositions[i * 3 + 2] = 8 - random() * 232;
      this.cityDustPhases[i] = random() * TAU;
    }
    this.cityDustBase = dustPositions.slice();
    const dustGeometry = new THREE.BufferGeometry();
    dustGeometry.setAttribute('position', new THREE.BufferAttribute(dustPositions, 3).setUsage(THREE.DynamicDrawUsage));
    const dustTexture = this.canvasTexture(32, 32, context => {
      const gradient = context.createRadialGradient(16, 16, 0, 16, 16, 16);
      gradient.addColorStop(0, '#ffffff');
      gradient.addColorStop(0.4, '#cfe2eecc');
      gradient.addColorStop(1, '#00000000');
      context.fillStyle = gradient;
      context.fillRect(0, 0, 32, 32);
    });
    this.cityDust = new THREE.Points(dustGeometry, new THREE.PointsMaterial({
      map: dustTexture, color: '#8fb0c4', size: 0.13, transparent: true, opacity: 0.36,
      blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: true,
    }));
    this.cityDust.frustumCulled = false;
    decor.add(this.cityDust);

    const skyGeometry = new THREE.SphereGeometry(820, 32, 18);
    this.citySky = new THREE.Mesh(skyGeometry, new THREE.ShaderMaterial({
      uniforms: { uAlpha: { value: 0 }, uTime: { value: 0 } },
      vertexShader: `
        varying vec3 vDir;
        void main() {
          vDir = normalize(position);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }`,
      fragmentShader: `
        uniform float uAlpha;
        uniform float uTime;
        varying vec3 vDir;
        void main() {
          float h = clamp(vDir.y * 1.35 + 0.14, 0.0, 1.0);
          vec3 horizonGlow = vec3(0.024, 0.052, 0.086);
          vec3 zenith = vec3(0.0015, 0.003, 0.006);
          vec3 color = mix(horizonGlow, zenith, smoothstep(0.12, 0.82, h));
          float band = exp(-pow((vDir.y - 0.02) / 0.09, 2.0));
          color += vec3(0.035, 0.07, 0.11) * band * 0.55;
          vec3 moonDir = normalize(vec3(0.42, 0.34, -0.84));
          float moon = pow(max(dot(vDir, moonDir), 0.0), 220.0);
          color += vec3(0.55, 0.68, 0.78) * moon * 0.9;
          color += vec3(0.08, 0.14, 0.22) * pow(max(dot(vDir, moonDir), 0.0), 12.0) * 0.18;
          gl_FragColor = vec4(color, uAlpha);
        }`,
      transparent: true,
      side: THREE.BackSide,
      depthWrite: false,
      depthTest: false,
    }));
    this.citySky.renderOrder = -12;
    this.city.add(this.citySky);

    const streetCount = 54;
    const streetPositions = new Float32Array(streetCount * 3);
    const streetColors = new Float32Array(streetCount * 3);
    const coolLamp = new THREE.Color('#5f8ca6');
    const warmLamp = new THREE.Color('#a87d4c');
    for (let i = 0; i < streetCount; i++) {
      const lane = i % 2;
      const z = 4 - Math.floor(i / 2) * 9.5;
      streetPositions[i * 3] = lane ? 9.0 : -9.0;
      streetPositions[i * 3 + 1] = -5.45;
      streetPositions[i * 3 + 2] = z;
      const lamp = lane ? warmLamp : coolLamp;
      streetColors[i * 3] = lamp.r;
      streetColors[i * 3 + 1] = lamp.g;
      streetColors[i * 3 + 2] = lamp.b;
    }
    const streetGeometry = new THREE.BufferGeometry();
    streetGeometry.setAttribute('position', new THREE.BufferAttribute(streetPositions, 3));
    streetGeometry.setAttribute('color', new THREE.BufferAttribute(streetColors, 3));
    const streetLights = new THREE.Points(streetGeometry, new THREE.PointsMaterial({
      map: dustTexture, vertexColors: true, size: 0.9, transparent: true, opacity: 0.74,
      blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: true,
    }));
    streetLights.frustumCulled = false;
    decor.add(streetLights);

    const signGeometry = new THREE.BoxGeometry(0.06, 1.5, 2.8);
    this.citySigns = new THREE.InstancedMesh(signGeometry, new THREE.MeshBasicMaterial({
      color: '#ffffff', transparent: true, opacity: 0.62,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }), 48);
    this.citySigns.frustumCulled = false;
    const signCool = new THREE.Color('#6f9db4');
    const signWarm = new THREE.Color('#b08a5a');
    for (let i = 0; i < 48; i++) {
      const side = i % 2 ? 1 : -1;
      this.dummy.position.set(side * 10.35, -4.4 + (i % 3) * 0.65, 4 - Math.floor(i / 2) * 11.5);
      this.dummy.rotation.set(0, 0, 0);
      this.dummy.scale.set(1, 0.8 + (i % 4) * 0.12, 0.8 + (i % 3) * 0.18);
      this.dummy.updateMatrix();
      this.citySigns.setMatrixAt(i, this.dummy.matrix);
      this.citySigns.setColorAt(i, i % 3 === 0 ? signWarm : signCool);
    }
    this.citySigns.instanceColor!.needsUpdate = true;
    this.citySigns.instanceMatrix.needsUpdate = true;
    this.trackInstanceMesh(this.citySigns);
    decor.add(this.citySigns);

    this.cityTraffic = new THREE.InstancedMesh(
      new THREE.BoxGeometry(0.1, 0.012, 1),
      new THREE.MeshBasicMaterial({
        color: '#ffffff', transparent: true, opacity: 0.72,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }),
      40,
    );
    this.cityTraffic.frustumCulled = false;
    const trafficRandom = mulberry32(0x05c107);
    const laneX = [-6.4, -3.4, 3.4, 6.4];
    const trafficWarm = new THREE.Color('#c49a62');
    const trafficCool = new THREE.Color('#78a9c4');
    for (let i = 0; i < 40; i++) {
      const lane = i % 4;
      const x = laneX[lane];
      this.cityTrafficSeeds.push({
        x,
        lane,
        phase: trafficRandom(),
        speed: 0.11 + trafficRandom() * 0.16,
        length: 2.2 + trafficRandom() * 3.6,
      });
      this.cityTraffic.setColorAt(i, lane < 2 ? trafficWarm : trafficCool);
    }
    this.cityTraffic.instanceColor!.needsUpdate = true;
    this.trackInstanceMesh(this.cityTraffic);
    decor.add(this.cityTraffic);

    const poolGeometry = new THREE.PlaneGeometry(1, 1);
    const poolMaterial = new THREE.MeshBasicMaterial({
      map: dustTexture, transparent: true, opacity: 0.3,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    const streetPools = new THREE.InstancedMesh(poolGeometry, poolMaterial, streetCount);
    streetPools.frustumCulled = false;
    for (let i = 0; i < streetCount; i++) {
      const lane = i % 2;
      const z = 4 - Math.floor(i / 2) * 9.5;
      this.dummy.position.set(lane ? 9.0 : -9.0, -5.955, z);
      this.dummy.rotation.set(-Math.PI / 2, 0, 0);
      this.dummy.scale.set(6.2, 6.2, 1);
      this.dummy.updateMatrix();
      streetPools.setMatrixAt(i, this.dummy.matrix);
      streetPools.setColorAt(i, lane ? warmLamp : coolLamp);
    }
    streetPools.instanceColor!.needsUpdate = true;
    streetPools.instanceMatrix.needsUpdate = true;
    this.trackInstanceMesh(streetPools);
    decor.add(streetPools);

    const centerPoints: THREE.Vector3[] = [];
    for (let z = 6; z >= -250; z -= 2) centerPoints.push(new THREE.Vector3(0, -5.93, z));
    const centerLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(centerPoints),
      new THREE.LineDashedMaterial({
        color: '#9a7a4a', dashSize: 2.2, gapSize: 3.6, transparent: true, opacity: 0.32,
        blending: THREE.AdditiveBlending, depthWrite: false,
      }),
    );
    centerLine.computeLineDistances();
    decor.add(centerLine);

    decor.add(ground, grid, road, this.cityCrowns);
    this.city.add(decor);
    this.root.add(this.city);
    this.city.visible = false;
    this.registerFade(decor, this.cityFadeMaterials);
    this.cityFadeMaterials.push({ material: this.cityBeacons.material as THREE.Material, base: 0.78 });

    this.scene.add(new THREE.AmbientLight('#8ea4c8', 0.42));
    const keyLight = new THREE.DirectionalLight('#f4e7c3', 1.25);
    keyLight.position.set(-12, 24, 10);
    this.scene.add(keyLight);
    // Atmosphere and neon spill: the facades are shader-lit, while the ground,
    // road and grid pick up actual point-light falloff down the canyon.
    this.scene.fog = new THREE.FogExp2('#050a12', 0.0062);
    const neonLeft = new THREE.PointLight('#2d68c4', 16, 90, 2);
    neonLeft.position.set(-13, -1, -38);
    const neonRight = new THREE.PointLight('#e6b52e', 9, 70, 2);
    neonRight.position.set(11, -2.2, -112);
    const neonFar = new THREE.PointLight('#db493b', 12, 80, 2);
    neonFar.position.set(-6, 0, -176);
    this.scene.add(neonLeft, neonRight, neonFar);
    this.buildTokenTunnel();
    this.buildExecutionRing();
  }

  private buildTokenTunnel(): void {
    for (const token of GPT2.tokens) {
      const angle = token.index * 0.31;
      const radius = 5.4 + 0.85 * Math.sin(token.index * 0.19);
      this.tunnelPositions.push(new THREE.Vector3(
        Math.cos(angle) * radius,
        1.2 + Math.sin(angle) * radius * 0.68,
        -132 - token.index * 1.66,
      ));
    }
    const connection = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(this.tunnelPositions),
      new THREE.LineBasicMaterial({ color: '#eee7d5', transparent: true, opacity: 0.48, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.tunnelNodes = new THREE.InstancedMesh(
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true }),
      GPT2.tokens.length,
    );
    GPT2.tokens.forEach((token, index) => this.tunnelNodes.setColorAt(index, new THREE.Color(PALETTE[token.line - this.lineNumbers[0]])));
    this.tunnelNodes.instanceColor!.needsUpdate = true;
    this.trackInstanceMesh(this.tunnelNodes);
    this.tunnelConnection = connection;
    this.tokenTunnel.add(connection, this.tunnelNodes);
    for (const line of this.lineNumbers) {
      const first = this.lineTokens.get(line)![0];
      const points = Array.from({ length: 97 }, (_, i) => {
        const angle = (i / 96) * TAU;
        return new THREE.Vector3(Math.cos(angle) * 6.5, 1.2 + Math.sin(angle) * 4.5, this.tunnelPositions[first.index].z);
      });
      const ring = new THREE.LineLoop(
        new THREE.BufferGeometry().setFromPoints(points),
        new THREE.LineBasicMaterial({ color: PALETTE[line - this.lineNumbers[0]], transparent: true, opacity: 0.28, depthWrite: false }),
      );
      this.tokenTunnel.add(ring);
    }
    const speedRandom = mulberry32(0x05c106);
    const speedColors: number[] = [];
    for (let i = 0; i < 104; i++) {
      this.tunnelSpeedSeeds.push({
        angle: speedRandom() * TAU,
        radius: 3.6 + speedRandom() * 6.8,
        phase: speedRandom(),
        length: 0.7 + speedRandom() * 3.8,
      });
      const color = new THREE.Color(PALETTE[i % 4]).multiplyScalar(0.45 + speedRandom() * 0.45);
      speedColors.push(color.r, color.g, color.b, color.r * 0.12, color.g * 0.12, color.b * 0.12);
    }
    const speedGeometry = new THREE.BufferGeometry();
    this.tunnelSpeedPositions = new THREE.Float32BufferAttribute(new Float32Array(this.tunnelSpeedSeeds.length * 6), 3);
    this.tunnelSpeedPositions.setUsage(THREE.DynamicDrawUsage);
    speedGeometry.setAttribute('position', this.tunnelSpeedPositions);
    speedGeometry.setAttribute('color', new THREE.Float32BufferAttribute(speedColors, 3));
    const speedLines = new THREE.LineSegments(
      speedGeometry,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.58, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    speedLines.frustumCulled = false;
    speedLines.renderOrder = 3;
    this.tokenTunnel.add(speedLines);

    const titleTexture = this.canvasTexture(1024, 256, context => {
      context.clearRect(0, 0, 1024, 256);
      context.strokeStyle = '#316ac4';
      context.lineWidth = 2;
      context.strokeRect(8, 8, 1008, 240);
      context.fillStyle = '#05070a';
      context.fillRect(10, 10, 1004, 236);
      context.textAlign = 'center';
      context.fillStyle = '#eee7d5';
      context.font = '500 76px IBM Plex Mono, monospace';
      context.fillText('SIMULATION', 512, 118);
      context.fillStyle = '#8fa7b5';
      context.font = '28px IBM Plex Mono, monospace';
      context.fillText(`${GPT2.tokens.length} REAL TOKENS / n_ctx ${GPT2.metadata.n_ctx} / RECURSIVE SHELL`, 512, 184);
    });
    const title = new THREE.Mesh(
      new THREE.PlaneGeometry(11, 2.75),
      new THREE.MeshBasicMaterial({ map: titleTexture, transparent: true, opacity: 0.9, depthWrite: false }),
    );
    title.position.set(0, 5.1, -225);
    this.tunnelTitle = title;
    this.tunnelExit = new THREE.Mesh(
      new THREE.SphereGeometry(0.16, 16, 12),
      new THREE.MeshBasicMaterial({ color: '#fff0b3', transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.tunnelExitHalo = new THREE.Mesh(
      new THREE.TorusGeometry(2.2, 0.05, 8, 96),
      new THREE.MeshBasicMaterial({ color: '#e6b52e', transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.tunnelExit.position.copy(this.tunnelFocus);
    this.tunnelExitHalo.position.copy(this.tunnelFocus);
    const portalGlowTexture = this.canvasTexture(128, 128, context => {
      const gradient = context.createRadialGradient(64, 64, 0, 64, 64, 64);
      gradient.addColorStop(0, '#dff4ff');
      gradient.addColorStop(0.16, '#7fb7ccdd');
      gradient.addColorStop(0.48, '#356f8f66');
      gradient.addColorStop(1, '#05070a00');
      context.fillStyle = gradient;
      context.fillRect(0, 0, 128, 128);
    });
    this.portalGlow = new THREE.Mesh(new THREE.PlaneGeometry(11, 11), new THREE.MeshBasicMaterial({
      map: portalGlowTexture, color: '#a9cfdf', transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    this.portalGlow.position.copy(this.tunnelFocus);
    this.portalRings.push(this.portalGlow);
    const portalSpecs = [
      { radius: 5.3, z: -205, color: '#7fb7cc', tube: 0.075 },
      { radius: 7.6, z: -211, color: '#b08a5a', tube: 0.05 },
      { radius: 10.2, z: -218, color: '#4d738c', tube: 0.035 },
    ];
    portalSpecs.forEach(spec => {
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(spec.radius, spec.tube, 8, 120),
        new THREE.MeshBasicMaterial({
          color: spec.color, transparent: true, opacity: 0,
          blending: THREE.AdditiveBlending, depthWrite: false,
        }),
      );
      ring.position.set(0, this.tunnelFocus.y, spec.z);
      this.tokenTunnel.add(ring);
      this.portalRings.push(ring);
    });
    this.tokenTunnel.add(title, this.tunnelExit, this.tunnelExitHalo, this.portalGlow);
    this.root.add(this.tokenTunnel);
    this.tokenTunnel.visible = false;
    this.registerFade(this.tokenTunnel, this.tunnelFadeMaterials);
    this.buildSimulationShell();
    this.updateTunnelNodeScales(0, 0);
  }

  private buildSimulationShell(): void {
    const rows = 24;
    const segments = 48;
    const spacing = 10;
    const front = 12;
    for (let depth = 0; depth < 3; depth++) {
      const layer = new THREE.Group();
      const radius = 6.5 * (1 - depth * 0.18);
      const radiusY = 4.5 * (1 - depth * 0.14);
      const twist = depth * 0.085;
      const positions: number[] = [];
      const colors: number[] = [];
      const point = (angle: number, z: number) => {
        const spiral = angle + z * twist * 0.012;
        return [Math.cos(spiral) * radius, Math.sin(spiral) * radiusY, z] as const;
      };
      const segment = (a: readonly number[], b: readonly number[], color: THREE.Color) => {
        positions.push(...a, ...b);
        colors.push(color.r, color.g, color.b, color.r, color.g, color.b);
      };
      for (let row = 0; row < rows; row++) {
        const z = front - row * spacing;
        const color = new THREE.Color(PALETTE[(row + depth) % 4]).multiplyScalar(row % 4 === 3 ? 0.7 : 0.45);
        for (let i = 0; i < segments; i++) {
          segment(point((i / segments) * TAU, z), point(((i + 1) / segments) * TAU, z), color);
        }
      }
      const railColor = new THREE.Color('#316ac4').multiplyScalar(0.55 - depth * 0.08);
      for (let spoke = 0; spoke < segments; spoke += 6) {
        const angle = (spoke / segments) * TAU;
        for (let row = 0; row < rows - 1; row++) {
          segment(point(angle, front - row * spacing), point(angle, front - (row + 1) * spacing), railColor);
        }
      }
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
      const shell = new THREE.LineSegments(
        geometry,
        new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.24 - depth * 0.035, depthWrite: false, blending: THREE.AdditiveBlending }),
      );
      shell.frustumCulled = false;
      layer.add(shell);
      const membrane = new THREE.Mesh(
        new THREE.CylinderGeometry(radius, radius, (rows - 1) * spacing, segments, 1, true),
        new THREE.MeshBasicMaterial({ color: depth === 0 ? '#316ac4' : '#8fb7c8', transparent: true, opacity: 0.018 - depth * 0.003, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending }),
      );
      membrane.rotation.x = Math.PI / 2;
      membrane.scale.z = radiusY / radius;
      membrane.position.z = front - ((rows - 1) * spacing) / 2;
      layer.add(membrane);
      this.simulationShellLayers.push(layer);
      this.simulationShell.add(layer);
    }
    this.simulationShell.position.y = 1.2;
    this.root.add(this.simulationShell);
    this.simulationShell.visible = false;
    this.registerFade(this.simulationShell, this.shellFadeMaterials);
  }

  private buildExecutionRing(): void {
    this.executionRing = new THREE.Mesh(
      new THREE.TorusGeometry(2.15, 0.032, 8, 160),
      new THREE.MeshBasicMaterial({ color: '#db493b', transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.executionEcho = new THREE.Mesh(
      new THREE.TorusGeometry(2.75, 0.014, 6, 160),
      new THREE.MeshBasicMaterial({ color: '#e6b52e', transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.executionRing.visible = false;
    this.executionEcho.visible = false;
    this.root.add(this.executionRing, this.executionEcho);
  }

  private placeTower(index: number, spec: { x: number; z: number; width: number; depth: number; crown: number; yaw: number }, height: number): void {
    const base = -6;
    const bodyHeight = Math.max(0.5, height * 0.62);
    const tier1Height = Math.max(0.35, height * 0.23);
    const tier2Height = Math.max(0.25, height * 0.15);
    const hasAntenna = spec.crown > 0.6;
    const antennaHeight = hasAntenna ? 0.55 + spec.crown * 1.5 : 0.001;
    this.dummy.position.set(spec.x, base + bodyHeight / 2, spec.z);
    this.dummy.rotation.set(0, spec.yaw, 0);
    this.dummy.scale.set(spec.width, bodyHeight, spec.depth);
    this.dummy.updateMatrix();
    this.buildings.setMatrixAt(index, this.dummy.matrix);
    this.dummy.position.set(spec.x, base + bodyHeight + tier1Height / 2, spec.z);
    this.dummy.rotation.set(0, spec.yaw + 0.035, 0);
    this.dummy.scale.set(spec.width * 0.78, tier1Height, spec.depth * 0.78);
    this.dummy.updateMatrix();
    this.cityTiers.setMatrixAt(index, this.dummy.matrix);
    this.dummy.position.set(spec.x, base + bodyHeight + tier1Height + tier2Height / 2, spec.z);
    this.dummy.rotation.set(0, spec.yaw + 0.07, 0);
    this.dummy.scale.set(spec.width * 0.55, tier2Height, spec.depth * 0.55);
    this.dummy.updateMatrix();
    this.cityTiers2.setMatrixAt(index, this.dummy.matrix);
    this.dummy.position.set(spec.x, base + height + antennaHeight / 2, spec.z);
    this.dummy.rotation.set(0, 0, 0);
    this.dummy.scale.set(hasAntenna ? 1 : 0.001, antennaHeight, hasAntenna ? 1 : 0.001);
    this.dummy.updateMatrix();
    this.cityCrowns.setMatrixAt(index, this.dummy.matrix);
    this.dummy.position.set(spec.x, base + height + antennaHeight, spec.z);
    this.dummy.scale.set(hasAntenna ? 1 : 0.001, hasAntenna ? 1 : 0.001, hasAntenna ? 1 : 0.001);
    this.dummy.updateMatrix();
    this.cityBeacons.setMatrixAt(index, this.dummy.matrix);
  }

  private updateCityTraffic(t: number, reducedMotion: boolean): void {
    const speedScale = reducedMotion ? 0.25 : 1;
    this.cityTrafficSeeds.forEach((seed, index) => {
      const travel = fract(seed.phase + t * seed.speed * speedScale);
      const toward = seed.lane < 2;
      const z = toward ? -246 + travel * 254 : 8 - travel * 254;
      this.dummy.position.set(seed.x, -5.94, z);
      this.dummy.rotation.set(0, 0, 0);
      this.dummy.scale.set(1, 1, seed.length * (0.75 + 0.25 * Math.sin(t * 2.1 + index)));
      this.dummy.updateMatrix();
      this.cityTraffic.setMatrixAt(index, this.dummy.matrix);
    });
    this.cityTraffic.instanceMatrix.needsUpdate = true;
  }

  private updateCityBands(bands: number[], t: number, reducedMotion: boolean): void {
    this.buildingSpecs.forEach((spec, index) => {
      const raw = bands.length ? bands[spec.band % bands.length] : 0;
      const magnitude = Number.isFinite(raw) ? Math.max(0, raw) : 0;
      this.cityEnergy.setX(index, magnitude);
      const height = 1.6 + 16 * Math.sqrt(magnitude);
      this.placeTower(index, spec, height);
    });
    this.cityEnergy.needsUpdate = true;
    this.buildings.instanceMatrix.needsUpdate = true;
    this.cityTiers.instanceMatrix.needsUpdate = true;
    this.cityTiers2.instanceMatrix.needsUpdate = true;
    this.cityCrowns.instanceMatrix.needsUpdate = true;
    this.cityBeacons.instanceMatrix.needsUpdate = true;
    if (this.cityDust) {
      const positions = this.cityDust.geometry.getAttribute('position') as THREE.BufferAttribute;
      const motion = reducedMotion ? 0.2 : 1;
      for (let i = 0; i < this.cityDustPhases.length; i++) {
        const phase = this.cityDustPhases[i];
        positions.setX(i, this.cityDustBase[i * 3] + Math.sin(t * 0.07 + phase) * 1.7 * motion);
        positions.setY(i, this.cityDustBase[i * 3 + 1] + Math.sin(t * 0.11 + phase * 1.7) * 0.85 * motion);
      }
      positions.needsUpdate = true;
    }
    this.buildingMaterial.uniforms.uTime.value = t;
    this.buildingMaterial.uniforms.uMotion.value = reducedMotion ? 0 : 1;
  }

  private updateTunnelSpeedLines(t: number, ctx: SceneContext): void {
    const motion = ctx.reducedMotion ? 0.12 : 1;
    const age = Math.max(0, t - this.simulationStart);
    const travel = (age * 64 + age * age * 18) * motion;
    const span = 220;
    const onset = clamp(ctx.audio.onset);
    this.tunnelSpeedSeeds.forEach((seed, index) => {
      const z = this.camera.position.z + 4 - ((seed.phase * span + travel) % span);
      const x = Math.cos(seed.angle) * seed.radius;
      const y = 1.2 + Math.sin(seed.angle) * seed.radius * 0.72;
      const length = seed.length * (1.2 + onset * 2.2) * (ctx.reducedMotion ? 0.55 : 1);
      const vertex = index * 2;
      this.tunnelSpeedPositions.setXYZ(vertex, x, y, z);
      this.tunnelSpeedPositions.setXYZ(vertex + 1, x, y, z - length);
    });
    this.tunnelSpeedPositions.needsUpdate = true;
  }

  private updateSimulationShell(t: number, ctx: SceneContext, alpha: number, recursion: number, resolve: number): void {
    const age = Math.max(0, t - this.trappedStart);
    const motion = ctx.reducedMotion ? 0.18 : 1;
    const travel = age * (ctx.reducedMotion ? 5 : 46);
    this.simulationShell.position.set(0, 1.2, travel % 10);
    this.simulationShell.rotation.set(
      ctx.reducedMotion ? 0 : Math.sin(age * 0.17) * 0.018,
      ctx.reducedMotion ? 0 : Math.cos(age * 0.13) * 0.022,
      ctx.reducedMotion ? 0 : Math.sin(age * 0.23) * 0.04,
    );
    this.simulationShellLayers.forEach((layer, index) => {
      const recursive = clamp(recursion * 1.35 - index * 0.14);
      const collapse = 1 - resolve * 0.94;
      const scale = collapse * (1 - index * 0.1) * (1 - recursive * 0.06);
      layer.scale.set(scale, scale, 1 - resolve * index * 0.12);
      layer.rotation.z = (index % 2 ? -1 : 1) * (age * (0.012 + index * 0.006) * motion + recursive * 0.16);
      layer.position.z = -index * 2.5 - ((age * (6 + index * 2) * motion) % 10);
      layer.visible = resolve < 0.999 || index === 0;
    });
    this.setFade(this.shellFadeMaterials, alpha * (1 - resolve * 0.72));
  }

  private updateTunnelNodeScales(query: number, t: number, reducedMotion = false, recursion = 0, resolve = 0): void {
    for (let i = 0; i < this.tunnelPositions.length; i++) {
      const lane = i % 8;
      const pass = Math.floor(i / 8);
      const angle = (lane / 8) * TAU + pass * 0.055;
      const radius = 5.4 + (pass % 2) * 0.28;
      this.tunnelTarget.set(Math.cos(angle) * radius, 1.2 + Math.sin(angle) * radius * 0.68, this.tunnelPositions[i].z);
      this.dummy.position.copy(this.tunnelPositions[i]).lerp(this.tunnelTarget, recursion).lerp(this.tunnelFocus, resolve);
      this.dummy.rotation.set((reducedMotion ? 0 : t * 0.08) + i * 0.17, reducedMotion ? 0 : t * 0.05, i * 0.11);
      const echo = reducedMotion ? 1 : 1 + recursion * 0.22 * Math.sin((t * 3.4 - pass * 0.5) * TAU);
      const proximity = 0.4 + 0.6 * clamp((Math.abs(this.tunnelPositions[i].z - this.camera.position.z) - 3) / 18);
      const scale = (i === query ? 0.3 : 0.18) * echo * proximity * (1 - resolve * 0.55);
      this.dummy.scale.setScalar(scale);
      this.dummy.updateMatrix();
      this.tunnelNodes.setMatrixAt(i, this.dummy.matrix);
    }
    this.tunnelNodes.instanceMatrix.needsUpdate = true;
  }

  enter(t: number): void {
    if (this.ctx) this.update(t, this.ctx);
  }

  resize(width: number, height: number): void {
    super.resize(width, height);
    const layout = Math.min(1, (width / Math.max(1, height)) / 1.6);
    this.layoutScale = layout;
    this.transformer.scale.setScalar(layout);
    this.rewardSurface.scale.setScalar(layout);
    this.rewardSurface.position.x = 2.25 * layout;
  }

  update(t: number, ctx: SceneContext): void {
    this.ctx = ctx;
    const line = this.activeLine(t);
    const cue = this.cue(line);
    const progress = sectionProgress(t, cue.start, cue.end);
    const tokens = this.lineTokens.get(line)!;
    const queryPosition = lerp(tokens[0].index, tokens[tokens.length - 1].index, progress);
    const query = Math.round(queryPosition);
    const head = this.headFor(line, progress);
    if (head !== this.lastHead || query !== this.lastQuery) {
      this.drawAttention(query, head);
      this.updateAttentionUI(query, head);
      this.updateAttentionArcs(query, head);
      this.syncAttentionDetail(query, head);
      this.lastHead = head;
      this.lastQuery = query;
    }
    this.tokenRows.forEach((row, index) => {
      const rowLine = this.lineNumbers[index];
      const active = rowLine === line;
      const entry = this.tokenEntry(this.lineTokens.get(rowLine)![0], t);
      row.classList.toggle('is-active-line', active);
      row.style.opacity = String((active ? 1 : 0.46) * entry);
      row.style.transform = `translateX(${(1 - entry) * -14}px)`;
    });
    this.tokenElements.forEach((element, index) => element.classList.toggle('is-current', index === query));
    this.tokenDeck.classList.toggle('is-opening', t < this.cityStart);
    this.tokenDeck.style.setProperty('--query-pulse', String(1 + clamp(ctx.audio.onset) * 0.16));
    const rigAlpha = 1 - smooth((t - this.cityStart) / 0.35);
    this.transformer.visible = rigAlpha > 0.001;
    if (this.transformer.visible) {
      this.updateTokenNodeScales(query, t, ctx.reducedMotion);
      this.updateTokenStreams(t, ctx.reducedMotion);
      this.updateSpatialTransformer(query, t, ctx.reducedMotion);
      this.updateLayerPackets(query, t, ctx.reducedMotion);
    }

    const visualTime = Math.min(t + 0.2, this.section.end);
    const trappedProgress = sectionProgress(visualTime, this.trappedStart, this.simulationStart);
    const simulationProgress = sectionProgress(visualTime, this.simulationStart, this.section.end);
    const recursion = smooth((simulationProgress - 0.12) / 0.5);
    const resolve = smooth((simulationProgress - 0.74) / 0.26);
    const shellAlpha = smooth((visualTime - this.trappedStart) / 0.75);
    const openingAlpha = 1 - smooth((t - this.cityStart) / 0.55);
    const rewardFade = 1 - smooth((t - (this.cityStart - 0.12)) / 0.5);
    const rewardAlpha = smooth((t - this.stimulationStart) / 0.42) * rewardFade;
    const rewardEquationAlpha = smooth((t - this.selectorStart) / 0.35) * rewardFade;
    const cityAlpha = smooth((t - this.cityStart) / 0.45) * (1 - simulationProgress * 0.5) * (1 - shellAlpha * 0.28);
    const tunnelAlpha = smooth((visualTime - this.simulationStart) / 0.8);
    const deckAlpha = (1 - smooth((t - this.cityStart) / 0.45) * 0.78) * (1 - tunnelAlpha * 0.55);
    const bands = ctx.audio.bands;

    if (this.transformer.visible) {
      this.setFade(this.rigFadeMaterials, rigAlpha);
      this.updateAttentionArcCascade(queryPosition, cue, t, ctx.reducedMotion);
      this.updateAttentionPackets(t, ctx.reducedMotion);
      this.updateOpeningNetwork(t, cue, query, rigAlpha, ctx.reducedMotion, openingAlpha, ctx.audio.onset);
      this.tokenRing.rotation.z = ctx.reducedMotion ? 0 : t * 0.025;
      this.transformer.rotation.y = ctx.reducedMotion ? 0 : Math.sin(t * 0.17) * 0.025;
      this.queryMarker.scale.setScalar(1 + clamp(ctx.audio.onset) * 0.45);
      this.updateQuerySweep(ctx.reducedMotion ? query : queryPosition, GPT2.tokens.length, t, rigAlpha, ctx.reducedMotion);
      (this.attentionArcEcho.material as THREE.LineBasicMaterial).opacity = rigAlpha * (0.1 + clamp(ctx.audio.onset) * 0.12 + recentHit(ctx.cues.downbeats, t, 9) * 0.08);
      this.updateAttentionScans(ctx.reducedMotion ? query : queryPosition, query, cue, t, rigAlpha, ctx.reducedMotion);
    }
    const scannedKey = this.scannedKey(query, cue, t, ctx.reducedMotion);
    this.updateQkvRings(query, scannedKey, head, line, t, rigAlpha, ctx.reducedMotion);
    const detailBeat = this.attentionDetailBeat(t);
    this.updateAttentionDetailFrame(t, rigAlpha, scannedKey);
    this.updateAttentionDetail3D(query, scannedKey, head, t, rigAlpha * detailBeat, ctx.reducedMotion);

    this.tokenDeck.style.opacity = String(deckAlpha);
    const attentionUIAlpha = rigAlpha * (1 - rewardAlpha * 0.18);
    this.headDeck.style.opacity = String(attentionUIAlpha);
    this.attentionCaption.style.opacity = String(attentionUIAlpha);
    this.matrixInfo.style.opacity = String(attentionUIAlpha);
    this.attentionLegend.style.opacity = String(attentionUIAlpha);
    this.weightHost.style.opacity = String(attentionUIAlpha);
    this.updateHeadComparison(line, progress, query, head);
    this.updateHeadSweep(line, progress, t, attentionUIAlpha, ctx.reducedMotion);
    this.updateOpeningPanel(t, line, query, progress, head, smooth((t - this.section.start) / 0.28) * openingAlpha, ctx.reducedMotion);

    this.updateCamera(t, ctx);
    this.updateReward(t, rewardAlpha, rewardEquationAlpha, ctx.reducedMotion);
    this.updateMotionField(t, ctx, Math.max(rigAlpha, cityAlpha, tunnelAlpha), smooth((t - this.cityStart) / 0.75));
    this.motionHud.update(t, ctx.audio, ctx.reducedMotion);
    this.city.visible = t >= this.cityStart - 0.05 && cityAlpha > 0.001;
    if (this.city.visible) {
      this.updateCityBands(bands, t, ctx.reducedMotion);
      this.updateCityTraffic(t, ctx.reducedMotion);
      this.buildingMaterial.uniforms.uOpacity.value = cityAlpha;
      this.citySky.material.uniforms.uAlpha.value = cityAlpha;
      this.citySky.material.uniforms.uTime.value = ctx.reducedMotion ? 0 : t;
      this.setFade(this.cityFadeMaterials, cityAlpha);
      this.portalMaterial.opacity = 0.34 * cityAlpha * (0.72 + trappedProgress * 0.85);
    }
    this.simulationShell.visible = visualTime >= this.trappedStart - 0.05 && shellAlpha > 0.001;
    if (this.simulationShell.visible) this.updateSimulationShell(visualTime, ctx, shellAlpha, recursion, resolve);
    this.tokenTunnel.visible = tunnelAlpha > 0.001;
    if (this.tokenTunnel.visible) {
      this.updateTunnelNodeScales(query, visualTime, ctx.reducedMotion, recursion, resolve);
      this.updateTunnelSpeedLines(visualTime, ctx);
      this.setFade(this.tunnelFadeMaterials, tunnelAlpha);
      const shellScale = 1 - resolve * 0.94;
      this.tokenTunnel.scale.set(shellScale, shellScale, 1);
      this.tokenTunnel.position.y = 1.2 * resolve * 0.94;
      this.tunnelConnection.visible = resolve < 0.999;
      this.tunnelNodes.visible = resolve < 0.999;
      this.tunnelTitle.visible = simulationProgress > 0.08 && resolve < 0.999;
      (this.tunnelTitle.material as THREE.MeshBasicMaterial).opacity = tunnelAlpha * 0.9 * smooth((simulationProgress - 0.08) / 0.16) * (1 - resolve);
      const portalApproach = smooth((visualTime - (this.simulationStart + 0.05)) / 1.9);
      const exitAlpha = tunnelAlpha * (0.2 + 0.8 * portalApproach);
      this.tunnelExit.visible = tunnelAlpha > 0.01;
      this.tunnelExitHalo.visible = tunnelAlpha > 0.01;
      (this.tunnelExit.material as THREE.MeshBasicMaterial).opacity = exitAlpha;
      (this.tunnelExitHalo.material as THREE.MeshBasicMaterial).opacity = exitAlpha * 0.72;
      const exitPulse = ctx.reducedMotion ? 1 : 1 + 0.14 * Math.sin(t * 7.5);
      this.tunnelExit.scale.setScalar(exitPulse);
      this.tunnelExitHalo.scale.setScalar(exitPulse);
      this.portalRings.forEach((ring, index) => {
        ring.visible = tunnelAlpha > 0.01;
        const material = ring.material as THREE.MeshBasicMaterial;
        if (index === 0) {
          material.opacity = tunnelAlpha * (0.08 + 0.28 * portalApproach);
          ring.scale.setScalar(0.76 + 0.3 * portalApproach + resolve * 0.08);
        } else {
          material.opacity = tunnelAlpha * (0.16 + 0.42 * portalApproach) * (index === 1 ? 1 : index === 2 ? 0.7 : 0.45);
          ring.scale.setScalar(1 + (ctx.reducedMotion ? 0 : 0.035 * Math.sin(t * 1.7 + index)));
          ring.rotation.z = ctx.reducedMotion ? 0 : t * (index % 2 ? -0.055 : 0.07);
        }
      });
    }
    this.updateExecution(t, ctx.reducedMotion);
    this.updateStageText(line, bands.length, t);
    const handoff = smooth((t - (this.section.end - 0.18)) / 0.18);
    this.handoffFlash.style.opacity = String(Math.pow(handoff, 1.25) * (ctx.reducedMotion ? 0.18 : 0.55));

    this.cityReadout.style.opacity = String(cityAlpha * (1 - smooth((t - this.simulationStart) / 0.65)));
    this.cityReadout.textContent = `LIVE FFT · ${bands.length} bins · RMS ${ctx.audio.rms.toFixed(4)} · BASS ${ctx.audio.bass.toFixed(3)} · MID ${ctx.audio.mid.toFixed(3)} · TREBLE ${ctx.audio.treble.toFixed(3)} · CAM z ${this.camera.position.z.toFixed(1)}`;
  }

  private updateMotionField(t: number, ctx: SceneContext, alpha: number, cityBlend: number): void {
    this.particleField.update(t, ctx.audio, ctx.pixelRatio, ctx.reducedMotion);
    this.particleField.points.visible = alpha > 0.001;
    this.particleField.points.position.set(
      lerp(-2.35, 0, cityBlend),
      lerp(-0.25, 1.4, cityBlend),
      lerp(0, this.camera.position.z + 36, cityBlend),
    );
    this.particleField.points.material.uniforms.uOpacity.value = 0.26 * alpha;
    this.particleField.points.material.uniforms.uSpeed.value = ctx.reducedMotion ? 0.06 : 0.2 + smooth((t - this.simulationStart) / 0.8) * 0.46;
  }

  private setFade(collection: { material: THREE.Material; base: number }[], alpha: number): void {
    for (const entry of collection) entry.material.opacity = entry.base * alpha;
  }

  private updateCamera(t: number, ctx: SceneContext): void {
    const visualTime = Math.min(t + 0.2, this.section.end);
    const entryProgress = sectionProgress(t, this.section.start, this.cityStart);
    const flightRaw = sectionProgress(visualTime, this.cityStart, this.section.end);
    const flight = Math.pow(flightRaw, 0.86);
    const openingCalm = t < this.cityStart ? 0.2 : 1;
    const cityAggro = t >= this.cityStart ? 1.55 : 1;
    const cityBlend = smooth((t - this.cityStart) / 0.75);
    const trapped = sectionProgress(visualTime, this.trappedStart, this.simulationStart);
    const simulation = sectionProgress(visualTime, this.simulationStart, this.section.end);
    const resolve = smooth((simulation - 0.74) / 0.26);
    const rush = Math.sin(simulation * Math.PI);
    const motion = ctx.reducedMotion ? 0.22 : 1;
    const beatKick = Math.pow(1 - ctx.audio.beatPhase, 9) * motion;
    const drumKick = clamp(ctx.audio.onset) * motion;
    const downHit = recentHit(ctx.cues.downbeats, t, 9) * motion;
    const beatHit = recentHit(ctx.cues.beats, t, 14, 0.8) * motion;
    const hitAt = (start: number, decay: number, strength: number) => {
      const age = t - start;
      return age >= 0 ? Math.exp(-age * decay) * strength : 0;
    };
    let linePunch = 0;
    let lineDirection = 1;
    this.lineNumbers.forEach((line, index) => {
      const age = t - this.cue(line).start;
      if (age < 0) return;
      const hit = Math.exp(-age * 6.4);
      if (hit > linePunch) {
        linePunch = hit;
        lineDirection = index % 2 ? 1 : -1;
      }
    });
    linePunch *= motion;
    const keywordPunch = (
      hitAt(this.stimulationStart, 8, 1)
      + hitAt(this.selectorStart, 9, 0.8)
      + hitAt(this.satisfactionStart, 6.5, 1.2)
      + hitAt(this.cityStart, 7, 1.2)
      + hitAt(this.executionStart, 8, 1.4)
      + hitAt(this.executionStart + 0.29, 10, 1.3)
      + hitAt(this.trappedStart, 7, 1)
      + hitAt(this.simulationStart, 7, 1.2)
    ) * motion;
    const punch = clamp(downHit * 0.9 + beatHit * 0.45 + linePunch * 0.8 + keywordPunch * 0.8 + drumKick * 0.3);
    const rhythm = Math.max(beatKick, drumKick * 0.55, punch * 0.85);
    const endSnap = smooth((t - (this.section.end - 0.2)) / 0.2) * motion;
    const approach = smooth(entryProgress);
    const establish = smooth((t - this.section.start) / 1.9);
    const settle = smooth((entryProgress - 0.82) / 0.18);
    const qkvShot = smooth((t - this.cue(this.lineNumbers[1]).start) / 0.42) * (1 - smooth((t - this.cue(this.lineNumbers[2]).start) / 0.38));
    const maskShot = smooth((t - this.cue(this.lineNumbers[2]).start) / 0.32) * (1 - smooth((t - this.cue(this.lineNumbers[3]).start) / 0.42));
    const compareShot = smooth((t - this.cue(this.lineNumbers[3]).start) / 0.5) * (1 - settle);
    const dollyPulse = (start: number, strength: number) => {
      const age = t - start;
      return age >= 0 ? smooth(age / 0.09) * Math.exp(-age * 3.8) * strength : 0;
    };
    const dolly = Math.max(
      dollyPulse(this.cue(this.lineNumbers[1]).start, 1.1),
      dollyPulse(this.stimulationStart, 1.35),
      dollyPulse(this.cue(this.lineNumbers[3]).start, 1.2),
      dollyPulse(this.satisfactionStart, 1.8),
    ) * (1 - settle) * (t < this.cityStart ? 0.4 : 1);
    const openingZ = lerp(22.4, 12.9, approach) - establish * 1.25 * (1 - approach) + settle * 1.5 - dolly + (-qkvShot * 0.55 - maskShot * 0.82 + compareShot * 0.58) * motion - (linePunch * 1.25 + keywordPunch * 0.55 + punch * 0.45) * openingCalm;
    const openingX = (lerp(-3.4, 0, approach) + Math.sin(entryProgress * TAU) * 0.86 - establish * 0.3 + qkvShot * 0.42 + maskShot * 0.68 - compareShot * 0.48) * motion + (lineDirection * linePunch * 0.55 + keywordPunch * 0.18 * Math.sin(t * 13.7)) * openingCalm;
    const openingY = 0.1 + (lerp(2.9, 0.1, approach) - 0.1) * motion + Math.sin(entryProgress * TAU * 1.5) * 0.26 * motion + (qkvShot * 0.14 + maskShot * 0.1 - compareShot * 0.12) * motion + settle * 8 * motion + linePunch * 0.14 * lineDirection * openingCalm;
    this.cameraFlightCurve.getPoint(flight, this.flightPoint);
    this.cameraFlightCurve.getPoint(Math.min(1, flight + 0.04), this.flightAhead);
    const z = t < this.cityStart ? lerp(14.4, openingZ, motion) : this.flightPoint.z;
    const x = (t < this.cityStart
      ? openingX
      : this.flightPoint.x * motion) * (1 - resolve);
    const flightY = lerp(2.2, this.flightPoint.y, motion);
    const y = t < this.cityStart ? openingY : lerp(lerp(8.1, flightY, cityBlend), 1.2, resolve);
    const executionAge = t - this.executionStart;
    const shake = executionAge >= 0 && executionAge < 1.2 ? Math.exp(-executionAge * 9) * Math.sin(executionAge * 95) * 0.09 * motion : 0;
    const flightCalm = smooth((t - 67.0) / 0.7) * (1 - smooth((t - 72.7) / 0.8));
    const calmDamp = 1 - 0.86 * flightCalm;
    const detailShot = this.attentionDetailBeat(t) * motion;
    const cameraRhythm = (t < this.cityStart ? rhythm * openingCalm : rhythm * cityAggro) * (t >= this.cityStart ? calmDamp : 1);
    const cityPunch = t >= this.cityStart ? (punch * 1.8 + keywordPunch * 0.9) * (1 - 0.82 * flightCalm) : 0;
    this.camera.position.set(
      x + (shake + Math.sin(t * 61) * cameraRhythm * 0.008 + lineDirection * linePunch * 0.14 * (t < this.cityStart ? openingCalm : 1.6)) * (t >= this.cityStart ? calmDamp : 1) + detailShot * 0.7,
      y + (shake * 0.55 + Math.cos(t * 73) * cameraRhythm * 0.007) * (t >= this.cityStart ? calmDamp : 1),
      z - cameraRhythm * (t < this.cityStart ? 0.28 : 0.42) - cityPunch - endSnap * 1.8 - detailShot * 3.1,
    );
    if (t < this.cityStart) {
      this.preLookTarget.set(
        (lerp(-1.15, 0, approach) + Math.sin(entryProgress * TAU) * 0.2 + qkvShot * 0.2 + maskShot * 0.62 - compareShot * 0.24) * motion,
        lerp(-0.1, -0.55, approach) + (maskShot * 0.1 - compareShot * 0.08) * motion,
        lerp(-1.4, 0, approach),
      );
    } else {
      this.preLookTarget.set(0, -0.55, 0);
    }
    const tunnelPull = smooth((visualTime - (this.simulationStart - 1.4)) / 1.7);
    const viewBlend = t < this.cityStart ? 0 : smooth((t - this.cityStart) / 0.4);
    const lookY = lerp(0.1, this.flightAhead.y - 6, viewBlend);
    this.cityLookTarget.set(
      lerp(lerp(this.flightAhead.x * motion, 0, resolve), 0, tunnelPull * 0.85),
      lerp(lerp(lookY, 1.2, resolve), this.tunnelFocus.y, tunnelPull),
      lerp(lerp(z - 26, this.tunnelFocus.z, resolve), this.tunnelFocus.z, tunnelPull),
    );
    this.lookTarget.lerpVectors(this.preLookTarget, this.cityLookTarget, viewBlend);
    this.camera.lookAt(this.lookTarget);
    if (t < this.cityStart) {
      this.camera.rotateZ((Math.sin(entryProgress * TAU) * 0.035 - (1 - approach) * 0.025 + qkvShot * 0.012 - maskShot * 0.014 + compareShot * 0.008) * motion + (rhythm * 0.006 + lineDirection * linePunch * 0.008 + downHit * 0.004) * openingCalm);
    } else if (cityBlend > 0) {
      const bank = Math.sin(flight * TAU * 1.25) * 0.035 + (this.flightAhead.x - this.flightPoint.x) * 0.35 + (rhythm * cityAggro * 0.045 + lineDirection * linePunch * 0.05 + downHit * 0.025) * calmDamp;
      this.camera.rotateZ(bank * motion * cityBlend * (1 - resolve));
    }
    if (this.camera instanceof THREE.PerspectiveCamera) {
      const openingFov = 42 + (lerp(50, 42, approach) + Math.sin(entryProgress * Math.PI) * 3 - 42) * motion - dolly * 0.75 * motion + (-qkvShot * 1.4 + maskShot * 1.2 + compareShot * 2.4) * motion - (rhythm * 0.9 + punch * 2.6 + linePunch * 1.8) * openingCalm;
      const baseFov = t < this.cityStart ? openingFov : 42 + cityBlend * 8 - (punch * 2.2 + linePunch * 1.2) * calmDamp;
      this.camera.fov = baseFov - detailShot * 3.6 - trapped * 11 + rush * (ctx.reducedMotion ? 8 : 17) - resolve * (ctx.reducedMotion ? 5 : 12) - cameraRhythm * 1.35 - cityPunch * 0.45 - endSnap * 7;
    }
    this.camera.updateProjectionMatrix();
  }

  private rewardDisplacement(t: number): number {
    if (t <= this.stimulationStart) {
      return this.rewardUStar * 0.42 * sectionProgress(t, this.section.start, this.stimulationStart);
    }
    if (t <= this.selectorStart) {
      return this.rewardUStar * lerp(0.42, 0.68, sectionProgress(t, this.stimulationStart, this.selectorStart));
    }
    if (t <= this.satisfactionStart) {
      const climb = sectionProgress(t, this.selectorStart, this.satisfactionStart);
      return this.rewardUStar * lerp(0.68, 1, Math.pow(climb, 1.35));
    }
    return lerp(this.rewardUStar, this.rewardUMax, sectionProgress(t, this.satisfactionStart, this.cityStart));
  }

  private updateReward(t: number, alpha: number, equationAlpha: number, reducedMotion: boolean): void {
    const u = this.rewardDisplacement(t);
    const x = this.rewardX(u);
    const y = this.rewardY(netReward(u));
    const rewardBeat = Math.pow(1 - this.ctx.audio.beatPhase, 8) * (reducedMotion ? 0.18 : 1);
    const stimHit = t >= this.stimulationStart ? Math.exp(-(t - this.stimulationStart) * 9) : 0;
    const satHit = t >= this.satisfactionStart ? Math.exp(-(t - this.satisfactionStart) * 7) : 0;
    const rewardEnergy = clamp(rewardBeat * 0.55 + stimHit * 0.9 + satHit + clamp(this.ctx.audio.onset) * 0.25);
    const surfaceReveal = reducedMotion ? 1 : smooth((t - this.stimulationStart) / 0.62);
    this.rewardSurface.visible = alpha > 0.001;
    this.rewardSurface.scale.set(this.layoutScale, this.layoutScale * lerp(0.06, 1, surfaceReveal) * (1 + rewardEnergy * 0.04), this.layoutScale);
    this.rewardSurface.rotation.y = -0.08 + (reducedMotion ? 0 : Math.sin(t * 0.23) * 0.025 + rewardEnergy * 0.035);
    this.setFade(this.rewardSurfaceFadeMaterials, alpha);
    this.rewardGraphPoint(u, netReward(u), 0.5, this.packetPoint);
    this.packetPoint.z = 0.62;
    this.rewardGraphTracer.position.copy(this.packetPoint);
    this.rewardGraphTracer.scale.setScalar(reducedMotion ? 1 : 1 + Math.sin(t * 4.2) * 0.045 + rewardEnergy * 0.32);
    this.rewardClip.setAttribute('width', String(Math.max(0, x - 58)));
    this.rewardMarkerLine.setAttribute('x1', String(x));
    this.rewardMarkerLine.setAttribute('x2', String(x));
    this.rewardMarkerDot.setAttribute('cx', String(x));
    this.rewardMarkerDot.setAttribute('cy', String(y));
    this.rewardTracer.setAttribute('cx', String(x));
    this.rewardTracer.setAttribute('cy', String(y));
    const tailStart = Math.max(0, u - this.rewardUMax * (reducedMotion ? 0.025 : 0.09));
    const tail = Array.from({ length: 10 }, (_, index) => {
      const tailU = lerp(tailStart, u, index / 9);
      return `${index ? 'L' : 'M'}${this.rewardX(tailU).toFixed(2)},${this.rewardY(netReward(tailU)).toFixed(2)}`;
    }).join(' ');
    this.rewardTracerTail.setAttribute('d', tail);
    const peakPulse = !reducedMotion && t >= this.satisfactionStart ? Math.exp(-(t - this.satisfactionStart) * 4.5) : 0;
    const build = t >= this.stimulationStart && t < this.satisfactionStart
      ? Math.sin(sectionProgress(t, this.stimulationStart, this.satisfactionStart) * Math.PI)
      : 0;
    this.rewardPeakMarker.scale.setScalar(1 + peakPulse * 1.4 + rewardEnergy * 0.75);
    this.rewardGraphTracer.scale.multiplyScalar(1 + build * 0.55 + peakPulse * 0.8);
    this.rewardPeakDot.setAttribute('r', String(5 + peakPulse * 8 + rewardEnergy * 3));
    this.rewardPeakHalo.setAttribute('r', String(11 + peakPulse * 13 + rewardEnergy * 7));
    this.rewardPeakHalo.setAttribute('stroke-opacity', String(0.28 + peakPulse * 0.64 + rewardEnergy * 0.18));
    this.rewardTracer.setAttribute('r', String(2.6 + build * 1.5 + peakPulse * 2.5 + rewardEnergy * 1.6));
    this.rewardTracerTail.setAttribute('opacity', String(0.58 + build * 0.32 + rewardEnergy * 0.08));
    const raw = rewardModel(u);
    const penalty = klPenalty(u);
    const net = netReward(u);
    const gradient = netRewardGradient(u);
    this.rewardStepDots.forEach((dot, index) => {
      const sampleU = (index / Math.max(1, this.rewardStepDots.length - 1)) * this.rewardUMax;
      const revealed = sampleU <= u + this.rewardUMax * 0.001;
      const nearTracer = Math.abs(sampleU - u) < this.rewardUMax * 0.045;
      dot.setAttribute('opacity', revealed ? (nearTracer ? '0.9' : '0.3') : '0');
      dot.setAttribute('r', nearTracer && revealed ? String(3.2 + build * 1.2 + rewardEnergy) : '2.4');
    });
    const gradientDirection = Math.abs(gradient) < 0.002 ? 0 : Math.sign(gradient);
    const gradientTargetU = clamp(u + gradientDirection * this.rewardUMax * 0.042, 0, this.rewardUMax);
    this.rewardGradientLine.setAttribute('x1', String(x));
    this.rewardGradientLine.setAttribute('y1', String(y));
    this.rewardGradientLine.setAttribute('x2', String(this.rewardX(gradientTargetU)));
    this.rewardGradientLine.setAttribute('y2', String(this.rewardY(netReward(gradientTargetU))));
    this.rewardGradientLine.setAttribute('stroke', gradient < -0.002 ? '#db493b' : '#e6b52e');
    this.rewardGradientLine.setAttribute('marker-end', gradient < -0.002 ? 'url(#s05-reward-arrow-red)' : 'url(#s05-reward-arrow)');
    this.rewardGradientLine.setAttribute('opacity', gradientDirection === 0 ? '0.18' : String(0.62 + build * 0.25 + rewardEnergy * 0.1));
    setText(this.rewardDerivative, `${gradient >= 0 ? '+' : ''}${gradient.toFixed(5)}`);
    this.rewardDerivative.style.color = gradient < -0.002 ? '#db493b' : '#e6b52e';
    setText(this.rewardRegime, gradient > 0.12 ? 'REWARD-LED ASCENT' : gradient < -0.12 ? 'OVERSHOOT / KL-LED' : 'OPTIMUM / KL BRAKE');
    this.rewardRegime.setAttribute('fill', gradient < -0.12 ? '#db493b' : '#e6b52e');
    this.rewardRawBar.style.transform = `scaleX(${clamp(raw).toFixed(5)})`;
    this.rewardKlBar.style.transform = `scaleX(${clamp(penalty).toFixed(5)})`;
    this.rewardNetBar.style.transform = `scaleX(${clamp(net).toFixed(5)})`;
    setText(this.rewardRawValue, raw.toFixed(4));
    setText(this.rewardKlValue, penalty.toFixed(4));
    setText(this.rewardNetValue, net.toFixed(4));
    const peakNet = netReward(this.rewardUStar);
    const advantage = net - peakNet;
    const advantageSpan = Math.max(
      Math.abs(netReward(0) - peakNet),
      Math.abs(netReward(this.rewardUMax) - peakNet),
      1e-6,
    );
    const advantageWidth = clamp(Math.abs(advantage) / advantageSpan) * 50;
    this.rewardAdvantageBar.style.width = `${advantageWidth.toFixed(3)}%`;
    this.rewardAdvantageBar.style.transform = advantage >= 0 ? 'translateX(0)' : 'translateX(-100%)';
    this.rewardAdvantageBar.style.background = advantage >= 0 ? '#e6b52e' : '#db493b';
    setText(this.rewardAdvantageValue, `${advantage >= 0 ? '+' : ''}${advantage.toFixed(4)}`);
    const values = this.rewardValues.children;
    setText(values[0], `u ${u.toFixed(4)} · r ${raw.toFixed(4)}`);
    setText(values[1], `βKL ${penalty.toFixed(4)} · J ${net.toFixed(4)}`);
    setText(values[2], `peak u* ${this.rewardUStar.toFixed(6)} · J ${netReward(this.rewardUStar).toFixed(6)}`);
    this.rewardPanel.classList.toggle('is-building', alpha > 0.01 && t < this.satisfactionStart);
    this.rewardPanel.style.opacity = String(alpha);
    this.rewardEquation.style.opacity = String(equationAlpha);
    this.rewardDefinition.style.opacity = String(equationAlpha);
    this.rewardPanel.style.transform = `translateY(${(1 - alpha) * 12}px) scale(${1 + build * 0.006 + peakPulse * 0.014 + rewardEnergy * 0.01})`;
    this.rewardPanel.style.boxShadow = `0 0 ${34 + build * 30 + peakPulse * 46 + rewardEnergy * 30}px rgba(230,181,46,${alpha * (0.08 + build * 0.14 + peakPulse * 0.2 + rewardEnergy * 0.08)})`;
    this.rewardEquation.style.transform = `translateY(${(1 - equationAlpha) * 8}px)`;
    this.rewardDefinition.style.transform = `translateY(${(1 - equationAlpha) * 8}px)`;
  }

  private updateExecution(t: number, reducedMotion: boolean): void {
    const age = t - this.executionStart;
    const secondAge = age - 0.29;
    const pulse = age >= 0 ? Math.exp(-age * 7) : 0;
    const secondPulse = secondAge >= 0 ? Math.exp(-secondAge * 8) : 0;
    const hitFlash = Math.max(pulse, secondPulse);
    this.executionFlash.style.opacity = String(hitFlash * (reducedMotion ? 0.14 : 0.55));
    const beatPulse = Math.pow(1 - this.ctx.audio.beatPhase, 8) * (reducedMotion ? 0.2 : 1);
    const onsetPulse = clamp(this.ctx.audio.onset) * 0.45 * (reducedMotion ? 0.2 : 1);
    this.buildingMaterial.uniforms.uPulse.value = Math.max(pulse, secondPulse * 0.8, beatPulse * 0.22, onsetPulse * 0.16);
    const visible = age >= 0 && age < 2.4;
    this.executionRing.visible = visible;
    this.executionEcho.visible = visible;
    if (visible) {
      this.forward.set(0, 0, -1).applyQuaternion(this.camera.quaternion);
      const fade = (1 - age / 2.4) * smooth(age / 0.025);
      this.executionRing.position.copy(this.camera.position).addScaledVector(this.forward, 16 + age * 8);
      this.executionEcho.position.copy(this.camera.position).addScaledVector(this.forward, 19 + age * 10);
      this.executionRing.quaternion.copy(this.camera.quaternion);
      this.executionEcho.quaternion.copy(this.camera.quaternion);
      this.executionRing.scale.setScalar(1 + age * 3.8 + secondPulse * 0.4);
      this.executionEcho.scale.setScalar(1 + age * 5.1 + secondPulse * 0.7);
      const echoPulse = reducedMotion ? 1 : 0.78 + 0.22 * Math.sin(age * 18);
      (this.executionRing.material as THREE.MeshBasicMaterial).opacity = fade * 0.9 * echoPulse + secondPulse * 0.24;
      (this.executionEcho.material as THREE.MeshBasicMaterial).opacity = fade * 0.42 * echoPulse + secondPulse * 0.2;
    }
    const panelAlpha = age >= 0 && age < 2.7 ? smooth(age / 0.08) * (1 - smooth((age - 2.05) / 0.65)) : 0;
    this.executionPanel.style.opacity = String(panelAlpha);
    this.executionPanel.style.transform = `translateX(-50%) translateY(${(1 - panelAlpha) * 10}px)`;
    this.executionPanel.style.boxShadow = `0 0 ${60 + pulse * 40 + secondPulse * 26}px rgba(219,73,59,${0.16 + pulse * 0.24 + secondPulse * 0.16})`;
    if (panelAlpha > 0) {
      const code = 'world.execute(me);';
      const count = clamp(Math.floor(age * 26), 0, code.length);
      this.executionTyped.textContent = code.slice(0, count);
      this.executionCursor.style.opacity = reducedMotion ? '0.9' : Math.floor(age * 8) % 2 ? '1' : '0.18';
      this.executionCursor.style.background = age > 0.7 ? '#e6b52e' : '#db493b';
      this.executionStatus.textContent = age > 0.7 ? 'CALL 001 · ACCEPTED · return world;' : 'invoking first execute call…';
      const echo = '↳ echo 001 · world.execute(me); → return world;';
      const echoCount = clamp(Math.floor((age - 0.72) * 30), 0, echo.length);
      this.executionEchoLine.textContent = echoCount > 0 ? echo.slice(0, echoCount) : '';
      this.executionEchoLine.style.color = age > 0.7 ? '#e6b52e' : '#8fa7b5';
    }
  }

  private updateStageText(line: number, bins: number, t: number): void {
    const [, stimLine, selectorLine, satisfactionLine, cityLine, executionLine, trappedLine, simulationLine] = this.lineNumbers;
    if (line === simulationLine) {
      const simulation = sectionProgress(t, this.simulationStart, this.section.end);
      const resolve = smooth((simulation - 0.74) / 0.26);
      setText(this.stageTitle, resolve > 0.02 ? 'SIMULATION / RESOLVING TO ONE POINT' : 'TOKEN TOPOLOGY / SIMULATION');
      setText(this.stageSubtitle, resolve > 0.02
        ? 'recursive token lattice contracts → S06 / EVERYTHING IS A POINT'
        : simulation > 0.28
          ? `${GPT2.tokens.length} real GPT-2 tokens · 8-lane recursive shell · wrapping causal grid`
          : `${GPT2.tokens.length} real GPT-2 tokens · n_ctx ${GPT2.metadata.n_ctx} · causal order preserved`);
    } else if (line >= cityLine) {
      setText(this.stageTitle, line === executionLine ? 'FIRST EXECUTE CALL / SPECTRUM CITY' : line === trappedLine ? 'SPECTRUM CITY / ENCLOSED' : 'SPECTRUM CITY / LIVE FFT');
      setText(this.stageSubtitle, `${bins} analyser bins drive building heights · camera position is a pure function of audio time`);
    } else if (line === satisfactionLine) {
      setText(this.stageTitle, t >= this.satisfactionStart ? 'RLHF / SATISFACTION PEAK' : 'ATTENTION / HEAD + LAYER COMPARISON');
      setText(this.stageSubtitle, t >= this.satisfactionStart
        ? 'dJ/du = 3e^-3u − 0.40u crosses zero · continued displacement is returned as KL penalty'
        : 'same real query across layers 00 / 05 / 11 · entropy and top-1 are computed from stored attention');
    } else if (line === selectorLine) {
      setText(this.stageTitle, 'CAUSAL MASK / KL-CONSTRAINED REWARD');
      setText(this.stageSubtitle, 'k > q is exactly zero · J = E[r] − βD_KL with βD_KL = 0.20u²');
    } else if (line === stimLine) {
      setText(this.stageTitle, t >= this.stimulationStart ? 'RLHF / REWARD VERSUS KL' : 'TRANSFORMER / QUERY-KEY-VALUE SCAN');
      setText(this.stageSubtitle, t >= this.stimulationStart
        ? 'r(u) = 1 − e^-3u rises; the quadratic KL cost begins subtracting from net J'
        : `Q selects · K scans visible tokens · V sums A[q,k]v[k] · ${GPT2.metadata.attentionImplementation} attention`);
    } else {
      setText(this.stageTitle, 'GPT-2 / TOKEN EMBEDDING FLOW');
      setText(this.stageSubtitle, `${GPT2.tokens.length} exact byte-level BPE IDs · ${GPT2.metadata.n_embd}-d embeddings · layers 00 → 05 → 11`);
    }
    this.stageTitle.style.color = line === executionLine ? '#db493b' : line === satisfactionLine ? '#e6b52e' : '#eee7d5';
  }
}

export const s05: SceneModule = {
  id: 'S05',
  title: 'CHORUS 1',
  create: () => new ChorusScene(),
};

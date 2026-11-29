import * as THREE from 'three';
import type { SceneContext, SceneModule } from '../core/types';
import type { AudioFrame } from '../timeline/types';
import { equation } from '../core/overlay';
import gpt2Data from '../data/gpt2-attention.json';
import { BaseScene } from './BaseScene';
import { DepthGrid, HoloFrame, OrbitalRig } from './DepthKit';

type GptToken = (typeof gpt2Data.tokens)[number];

interface CaughtException {
  name: string;
  message: string;
  stack: string;
  at: number;
}

interface ExceptionProbe {
  expression: string;
  detail: string;
  run: () => void;
}

interface S10Timing {
  start: number;
  end: number;
  keywordStart: number;
  keywordEnd: number;
  errors: number[];
  precision: number;
  overflow: number;
  nan: number;
  context: number;
}

interface IEEEResults {
  sum: number;
  delta: number;
  sumHex: string;
  maxHex: string;
  overflow: number;
  overflowHex: string;
  nan: number;
  nanHex: string;
  nanHigh: number;
  nanLow: number;
}

interface Float64Fields {
  sign: string;
  exponent: string;
  fraction: string;
  ulp: string;
}

interface SpatialConsole {
  group: THREE.Group;
  frame: HoloFrame;
  panel: HTMLElement;
  phase: number;
}

const TOKENS: readonly GptToken[] = gpt2Data.tokens;
const N_CTX = gpt2Data.metadata.n_ctx;
const CONTEXT_COLUMNS = 64;
const CONTEXT_ROWS = N_CTX / CONTEXT_COLUMNS;
const CONTEXT_BASE = N_CTX - Math.min(128, TOKENS.length * 2);
const CONTEXT_MAX = N_CTX + TOKENS.length;
const FRAGMENTS_PER_CORE = 12;
const CONTEXT_GHOSTS = 4;
const CAMERA_Z = 8;
const STACK_FRAME_SLICES = 18;
const TOKEN_CASCADE_COUNT = 24;
const PALETTE = ['#e8eadf', '#db493b', '#e6b52e', '#316ac4'] as const;
const CONSOLE_SPECS = [
  { x: 0.22, y: 0.251, width: 0.36, height: 0.23, z: -1.35, tilt: -0.035 },
  { x: 0.22, y: 0.528, width: 0.36, height: 0.32, z: -1.1, tilt: 0.025 },
  { x: 0.805, y: 0.351, width: 0.31, height: 0.43, z: -1.25, tilt: 0.04 },
  { x: 0.805, y: 0.706, width: 0.31, height: 0.264, z: -0.95, tilt: -0.025 },
] as const;

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function smooth01(value: number): number {
  const x = clamp01(value);
  return x * x * (3 - 2 * x);
}

function fract(value: number): number {
  return value - Math.floor(value);
}

function hash11(value: number): number {
  return fract(Math.sin(value * 127.1 + 311.7) * 43758.5453123);
}

function finiteUniform(value: number, fallback: number): number {
  return Number.isFinite(value) ? value : fallback;
}

function float64Hex(value: number): string {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, value, false);
  return `0x${view.getBigUint64(0, false).toString(16).toUpperCase().padStart(16, '0')}`;
}

function float64Bits(value: number): string {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, value, false);
  return view.getBigUint64(0, false).toString(2).padStart(64, '0');
}

/** Decode the live binary64 value into sign, biased exponent, fraction, and ULP. */
function float64Fields(value: number): Float64Fields {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, value, false);
  const high = view.getUint32(0, false);
  const low = view.getUint32(4, false);
  const sign = high >>> 31;
  const rawExponent = (high >>> 20) & 0x7ff;
  const fraction = (BigInt(high & 0xfffff) << 32n) | BigInt(low);
  const fractionHex = fraction.toString(16).toUpperCase().padStart(13, '0');
  const nan = rawExponent === 0x7ff && fraction !== 0n;
  const infinity = rawExponent === 0x7ff && fraction === 0n;
  const zero = rawExponent === 0 && fraction === 0n;
  const quiet = nan && (fraction & (1n << 51n)) !== 0n;
  let exponent: string;
  if (nan) {
    exponent = `0x7FF / ${quiet ? 'quiet NaN' : 'signaling NaN'}`;
  } else if (infinity) {
    exponent = `0x7FF / ${sign ? '−∞' : '+∞'}`;
  } else if (rawExponent === 0) {
    exponent = `0x000 / ${zero ? (sign ? '−0' : '+0') : 'subnormal'}`;
  } else {
    exponent = `0x${rawExponent.toString(16).toUpperCase().padStart(3, '0')} / ${rawExponent - 1023 >= 0 ? '+' : ''}${rawExponent - 1023}`;
  }
  const ulp = nan || infinity
    ? 'ULP n/a'
    : rawExponent === 0
      ? 'ULP 2^-1074'
      : `ULP 2^${rawExponent - 1023 - 52}`;
  return { sign: String(sign), exponent, fraction: `0x${fractionHex}`, ulp };
}

function recurseUntilOverflow(depth: number): number {
  return 1 + recurseUntilOverflow(depth + 1);
}

const PROBES: readonly ExceptionProbe[] = [
  {
    expression: 'new Array(-1)',
    detail: 'array length must be a non-negative integer',
    run: () => { new Array(-1); },
  },
  {
    expression: 'null.x',
    detail: 'property read from the null value',
    run: () => { (null as unknown as { x: number }).x; },
  },
  {
    expression: 'BigInt(1.5)',
    detail: 'integer conversion of a non-integral Number',
    run: () => { BigInt(1.5); },
  },
  {
    expression: "JSON.parse('{')",
    detail: 'incomplete JSON source',
    run: () => { JSON.parse('{'); },
  },
  {
    expression: 'recurse(depth + 1)',
    detail: 'unbounded JavaScript call stack',
    run: () => { recurseUntilOverflow(0); },
  },
];

function captureException(probe: ExceptionProbe, at: number): CaughtException {
  try {
    probe.run();
  } catch (error) {
    if (error instanceof Error) {
      return { name: error.name, message: error.message, stack: error.stack ?? '', at };
    }
    throw error;
  }
  throw new Error(`S10 probe did not throw: ${probe.expression}`);
}

function nearestBeat(target: number, beats: readonly number[], minimum: number, maximum: number): number {
  const allowed = beats.filter(beat => beat >= minimum && beat <= maximum);
  if (!allowed.length) return Math.max(minimum, Math.min(maximum, target));
  return allowed.reduce((best, beat) => Math.abs(beat - target) < Math.abs(best - target) ? beat : best);
}

function timecode(t: number): string {
  const frames = Math.max(0, Math.floor(t * 60));
  const seconds = Math.floor(frames / 60);
  const minutes = Math.floor(seconds / 60);
  return `${String(minutes).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}:${String(frames % 60).padStart(2, '0')}`;
}

function visibleToken(token: string): string {
  return token.replace(/Ġ/g, '·').replace(/Ċ/g, '↵').replace(/\n/g, '↵');
}

class IllegalArgumentsScene extends BaseScene {
  readonly id = 'S10';
  readonly title = 'ILLEGAL ARGUMENTS';

  private timing: S10Timing | null = null;
  private ieee: IEEEResults | null = null;
  private caught: CaughtException[] = [];
  private backgroundMaterial!: THREE.ShaderMaterial;
  private tokenCanvas!: HTMLCanvasElement;
  private tokenTexture!: THREE.CanvasTexture;
  private tokenPlane!: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private tokenBackplate!: THREE.Mesh<THREE.BoxGeometry, THREE.MeshStandardMaterial>;
  private tokenTapeGroup = new THREE.Group();
  private tokenStream!: THREE.InstancedMesh<THREE.BoxGeometry, THREE.MeshStandardMaterial>;
  private tokenCascade!: THREE.InstancedMesh<THREE.BoxGeometry, THREE.MeshStandardMaterial>;
  private exceptionCores: THREE.Mesh<THREE.IcosahedronGeometry, THREE.MeshBasicMaterial>[] = [];
  private exceptionHalos: THREE.Sprite[] = [];
  private exceptionHaloTexture!: THREE.CanvasTexture;
  private exceptionFragments: THREE.InstancedMesh<THREE.TetrahedronGeometry, THREE.MeshBasicMaterial>[] = [];
  private fragmentDummy = new THREE.Object3D();
  private spatialConsoles: SpatialConsole[] = [];
  private terminalPanels: HTMLElement[] = [];
  private depthGrid!: DepthGrid;
  private busOrbit!: OrbitalRig;
  private stackDepthGroup = new THREE.Group();
  private stackFrames!: THREE.InstancedMesh<THREE.BoxGeometry, THREE.MeshStandardMaterial>;
  private stackFrameEdges!: THREE.InstancedMesh<THREE.BoxGeometry, THREE.MeshBasicMaterial>;
  private bitRailGroup = new THREE.Group();
  private bitBlocks!: THREE.InstancedMesh<THREE.BoxGeometry, THREE.MeshStandardMaterial>;
  private bitPattern = float64Bits(0.1);
  private cameraTarget = new THREE.Vector3();
  private consoleForward = new THREE.Vector3(0, 0, -1);
  private consoleRight = new THREE.Vector3(1, 0, 0);
  private consoleUp = new THREE.Vector3(0, 1, 0);
  private consoleWorldUp = new THREE.Vector3(0, 1, 0);
  private consolePosition = new THREE.Vector3();
  private spatialColor = new THREE.Color();
  private errorRows: HTMLDivElement[] = [];
  private errorNameEls: HTMLDivElement[] = [];
  private errorMessageEls: HTMLDivElement[] = [];
  private ieeeRows: HTMLDivElement[] = [];
  private bitCells: HTMLSpanElement[] = [];
  private bitEnergies: number[] = new Array(64).fill(-1);
  private nibbleCells: HTMLSpanElement[] = [];
  private contextGhostLayer!: HTMLDivElement;
  private contextScan!: HTMLDivElement;
  private contextGhosts: HTMLDivElement[] = [];
  private contextGhostSignatures: string[] = [];
  private stackScanner!: HTMLDivElement;
  private stackLines: HTMLSpanElement[] = [];
  private stackLineOffsets: number[] = [];
  private stackDisplayLength = 0;
  private tokenBaseY = 0;
  private lastTokenCount = -1;
  private lastTokenPhase = -1;
  private lastActiveError = -1;
  private lastStage = '';
  private lastUpdateTime = Number.NEGATIVE_INFINITY;
  private ui!: HTMLDivElement;
  private stageIndex!: HTMLDivElement;
  private stageTitle!: HTMLDivElement;
  private stageDetail!: HTMLDivElement;
  private timecodeLabel!: HTMLDivElement;
  private caughtLabel!: HTMLSpanElement;
  private stackPanel!: HTMLDivElement;
  private stackSource!: HTMLDivElement;
  private stackHeading!: HTMLDivElement;
  private stackMeta!: HTMLDivElement;
  private stackText!: HTMLPreElement;
  private bitValue!: HTMLSpanElement;
  private fieldSign!: HTMLSpanElement;
  private fieldExponent!: HTMLSpanElement;
  private fieldFraction!: HTMLSpanElement;
  private fieldUlp!: HTMLSpanElement;
  private guardLabel!: HTMLDivElement;
  private contextCount!: HTMLDivElement;
  private contextStatus!: HTMLDivElement;
  private contextDrop!: HTMLDivElement;
  private contextLog!: HTMLPreElement;
  private progressBar!: HTMLDivElement;

  constructor() {
    super(true, 48);
  }

  init(ctx: SceneContext): void {
    super.init(ctx);
    this.configureTiming(ctx);
    this.ieee = this.calculateIEEE();
    this.buildBackground();
    this.buildExceptionCores();
    this.buildTokenTape();
    this.buildOverlay();
    this.buildSpatialStage();
    this.resize(ctx.width, ctx.height);
  }

  enter(t: number): void {
    this.update(t, this.ctx);
  }

  update(t: number, ctx: SceneContext): void {
    this.backgroundMaterial.uniforms.uTime.value = finiteUniform(ctx.reducedMotion ? 0 : t, 0);
    this.backgroundMaterial.uniforms.uAspect.value = ctx.width / Math.max(1, ctx.height);
    this.backgroundMaterial.uniforms.uReduced.value = ctx.reducedMotion ? 1 : 0;
    if (!this.timing || !this.ieee) return;

    if (t < this.lastUpdateTime) this.resetForBackwardSeek();
    this.lastUpdateTime = t;
    this.triggerThrough(t);
    const stage = this.stageAt(t);
    const pulse = this.eventPulse(t);
    const corrupting = t >= this.timing.nan;
    const motion = ctx.reducedMotion ? 0 : 1;

    // The CPU uniform arithmetic genuinely becomes NaN. Only a finite,
    // deterministic corruption field and an explicit NaN flag reach WebGL.
    const rawCorruption = corrupting ? this.ieee.nan + pulse : pulse;
    const corruptionFallback = corrupting
      ? (0.16 + pulse * 0.52 + 0.06 * Math.sin(t * 19.0)) * motion
      : pulse * motion;
    this.backgroundMaterial.uniforms.uCorruption.value = finiteUniform(rawCorruption, corruptionFallback);
    this.backgroundMaterial.uniforms.uNaN.value = corrupting ? 1 : 0;
    this.backgroundMaterial.uniforms.uPulse.value = finiteUniform(pulse * motion, 0);
    this.backgroundMaterial.uniforms.uOverflow.value = finiteUniform(t >= this.timing.overflow ? this.ieee.overflow : 0, 1);
    this.backgroundMaterial.uniforms.uNaNBits.value.set(
      this.ieee.nanHigh / 0xffffffff,
      this.ieee.nanLow / 0xffffffff,
    );

    this.updateCamera(t, stage, motion);
    this.updateExceptionCores(t, stage, pulse, motion, ctx.audio);
    this.updateTokenTape(t, motion, ctx.audio);
    this.updateOverlay(t, stage, motion);
    this.updateSpatialStage(t, stage, pulse, motion, ctx.audio);
  }

  resize(width: number, height: number): void {
    super.resize(width, height);
    if (this.backgroundMaterial) this.backgroundMaterial.uniforms.uAspect.value = width / Math.max(1, height);
    this.layoutTokenTape();
    this.layoutSpatialStage();
  }

  private configureTiming(ctx: SceneContext): void {
    const section = ctx.cues.sections.find(cue => cue.id === this.id);
    const lyric = ctx.cues.lyrics.find(cue => cue.line === 64);
    if (!section || !lyric) {
      this.timing = null;
      return;
    }

    const start = Math.max(section.start, lyric.start);
    const end = Math.max(start + 0.01, section.end);
    const keyword = lyric.keywords.find(cue => cue.text.includes('ILLEGAL ARGUMENTS'))
      ?? lyric.keywords[0];
    const keywordStart = Math.max(start, Math.min(end - 0.01, keyword?.start ?? lyric.start + (lyric.end - lyric.start) * 0.38));
    const keywordEnd = Math.max(keywordStart, Math.min(end, keyword?.end ?? lyric.end));
    const errorEnd = Math.max(start + 0.2, Math.min(keywordStart, start + (end - start) * 0.55));
    const beats = ctx.cues.beats.filter(beat => beat > start + 0.02 && beat <= errorEnd);
    const errors = beats.length >= PROBES.length - 1
      ? [
          start,
          ...Array.from({ length: PROBES.length - 1 }, (_, index) =>
            beats[Math.round(index * (beats.length - 1) / (PROBES.length - 2))]),
        ]
      : PROBES.map((_, index) => start + (errorEnd - start) * (0.04 + index * 0.18));

    const remaining = Math.max(0.35, end - keywordStart);
    const ieeeSpan = remaining * 0.56;
    const precision = keywordStart;
    const overflowTarget = precision + ieeeSpan * 0.38;
    const nanTarget = precision + ieeeSpan * 0.72;
    const contextTarget = precision + ieeeSpan * 0.88;
    const overflow = nearestBeat(overflowTarget, ctx.cues.beats, precision + 0.06, nanTarget - 0.04);
    const nan = nearestBeat(nanTarget, ctx.cues.beats, overflow + 0.06, contextTarget - 0.04);
    const context = nearestBeat(contextTarget, ctx.cues.beats, nan + 0.06, end - 0.001);

    this.timing = { start, end, keywordStart, keywordEnd, errors, precision, overflow, nan, context };
  }

  private resetForBackwardSeek(): void {
    this.caught = [];
    this.lastTokenCount = -1;
    this.lastTokenPhase = -1;
    this.lastActiveError = -1;
    this.lastStage = '';
    if (this.stackText) {
      this.stackText.replaceChildren();
      this.stackText.style.setProperty('--stack-cut', '0%');
    }
    if (this.stackHeading) {
      this.stackHeading.textContent = 'NO ACTIVE EXCEPTION';
      this.stackHeading.style.setProperty('--heading-cut', '100%');
    }
    if (this.stackMeta) this.stackMeta.textContent = 'native stack appears on capture';
    if (this.stackSource) {
      this.stackSource.textContent = 'awaiting illegal argument';
      this.stackSource.style.setProperty('--source-cut', '100%');
    }
    if (this.stackPanel) this.stackPanel.classList.remove('is-visible', 'is-scanning');
    if (this.stackScanner) {
      this.stackScanner.style.setProperty('--scan-top', '0%');
      this.stackScanner.style.setProperty('--scan-energy', '0');
    }
    this.stackLines.length = 0;
    this.stackLineOffsets.length = 0;
    this.stackDisplayLength = 0;
    this.stackDepthGroup.visible = false;
    this.bitPattern = float64Bits(this.ieee?.sum ?? 0.1);
    this.bitEnergies.fill(-1);
    this.errorRows.forEach((row, index) => {
      row.dataset.captured = '';
      row.classList.remove('is-caught', 'is-active');
      this.errorNameEls[index].textContent = 'queued';
      this.errorMessageEls[index].textContent = PROBES[index].detail;
    });
    if (this.contextLog) this.contextLog.dataset.signature = '';
    if (this.contextGhostLayer) this.contextGhostLayer.style.opacity = '0';
    if (this.contextScan) {
      this.contextScan.style.opacity = '0';
      this.contextScan.style.setProperty('--scan-top', '0%');
    }
    this.contextGhosts.forEach((ghost, index) => {
      ghost.replaceChildren();
      this.contextGhostSignatures[index] = '';
    });
    this.bitCells.forEach(cell => {
      cell.style.setProperty('--bit-energy', '0');
      cell.style.setProperty('--bit-shift', '0px');
    });
  }

  private triggerThrough(t: number): void {
    const timing = this.timing;
    if (!timing) return;
    PROBES.forEach((probe, index) => {
      if (this.caught.length <= index && t >= timing.errors[index]) {
        this.caught.push(captureException(probe, timing.errors[index]));
      }
    });
  }

  private stageAt(t: number): string {
    if (!this.timing) return 'IDLE';
    if (t >= this.timing.context) return 'CONTEXT';
    if (t >= this.timing.nan) return 'NAN';
    if (t >= this.timing.overflow) return 'OVERFLOW';
    if (t >= this.timing.precision) return 'PRECISION';
    let active = 0;
    this.timing.errors.forEach((start, index) => { if (t >= start) active = index + 1; });
    return active ? `ARG${String(active).padStart(2, '0')}` : 'ARMED';
  }

  private eventPulse(t: number): number {
    if (!this.timing) return 0;
    const hits = [...this.timing.errors, this.timing.precision, this.timing.overflow, this.timing.nan, this.timing.context];
    return Math.min(1, hits.reduce((sum, hit) => {
      const age = t - hit;
      return sum + (age >= 0 && age < 0.5 ? Math.exp(-age * 17) : 0);
    }, 0));
  }

  private eventBurst(t: number): number {
    if (!this.timing) return 0;
    const hits = [...this.timing.errors, this.timing.precision, this.timing.overflow, this.timing.nan, this.timing.context];
    return hits.reduce((strongest, hit) => {
      const age = t - hit;
      const burst = age >= 0 && age < 0.18 ? Math.sin(Math.PI * age / 0.18) : 0;
      return Math.max(strongest, burst);
    }, 0);
  }

  private contextState(t: number): { count: number; progress: number; active: boolean } {
    if (!this.timing) return { count: TOKENS.length, progress: 0, active: false };
    const fillStart = Math.max(this.timing.start, this.timing.precision - 0.55);
    const fillEnd = this.timing.context;
    const overflowDuration = Math.max(0.001, (this.timing.end - fillEnd) * 0.78);
    let count = TOKENS.length;
    let progress = 0;
    let active = false;
    if (t >= fillStart) {
      active = true;
      if (t < fillEnd) {
        // Pre-fill 59 -> 906 across the IEEE stages so the counter never jumps.
        const fill = smooth01((t - fillStart) / Math.max(0.001, fillEnd - fillStart));
        count = TOKENS.length + Math.round((CONTEXT_BASE - TOKENS.length) * fill);
        progress = (count - TOKENS.length) / (CONTEXT_MAX - TOKENS.length);
      } else {
        // Overflow 906 -> 1083 across the context stage.
        const fill = clamp01((t - fillEnd) / overflowDuration);
        count = CONTEXT_BASE + Math.round((CONTEXT_MAX - CONTEXT_BASE) * fill);
        progress = (count - TOKENS.length) / (CONTEXT_MAX - TOKENS.length);
      }
    }
    return { count, progress: clamp01(progress), active };
  }

  private buildOverlay(): void {
    const section = this.ctx.cues.sections.find(cue => cue.id === this.id);
    const lineSpan = section ? `L${section.lineStart}–L${section.lineEnd}` : 'L63–L64';
    this.overlay.insertAdjacentHTML('beforeend', `
      <style>${this.overlayStyles()}</style>
      <div class="s10-frame" data-s10-ui>
        <header class="s10-header">
          <div class="s10-brand"><i></i>world.execute(me); / runtime</div>
          <div class="s10-time" data-timecode>TC 00:00:00:00</div>
          <div class="s10-chapter">S10 / ${lineSpan} / illegal arguments</div>
        </header>
        <div class="s10-stage">
          <div class="s10-stage-index" data-stage-index>S10 / ARMED</div>
          <div class="s10-stage-title" data-stage-title>ARGUMENT BUS</div>
          <div class="s10-stage-detail" data-stage-detail>five native throws / caught in-process</div>
        </div>
        <section class="s10-panel s10-errors">
          <div class="s10-panel-head"><strong>Exception journal</strong><span data-caught>00 / 05 caught</span></div>
          <div class="s10-error-list" data-error-list></div>
        </section>
        <section class="s10-panel s10-stack" data-stack-panel>
          <div class="s10-stack-top">
            <div class="s10-stack-source" data-stack-source>awaiting illegal argument</div>
            <div class="s10-stack-meta" data-stack-meta>native stack appears on capture</div>
          </div>
          <div class="s10-stack-heading" data-stack-heading>NO ACTIVE EXCEPTION</div>
          <pre class="s10-stack-text" data-stack-text></pre>
          <div class="s10-stack-scanner" data-stack-scanner aria-hidden="true"></div>
        </section>
        <section class="s10-panel s10-ieee">
          <div class="s10-panel-head"><strong>IEEE-754 / binary64</strong><span>round-to-nearest</span></div>
          <div class="s10-ieee-rows" data-ieee-rows></div>
          <div class="s10-bits-head"><span>LIVE VALUE / sign · exponent · fraction</span><span data-bit-value></span></div>
          <div class="s10-bit-rail" data-bit-rail aria-hidden="true"></div>
          <div class="s10-nibbles" data-nibbles aria-label="binary64 hex nibbles"></div>
          <div class="s10-fields" data-fields>
            <span class="s10-field s10-field--sign" data-field-sign>SIGN 0</span>
            <span class="s10-field s10-field--exp" data-field-exponent>EXP 0x000 / +0</span>
            <span class="s10-field s10-field--frac" data-field-fraction>FRAC 0x0000000000000</span>
            <span class="s10-field" data-field-ulp>ULP 2^-1074</span>
          </div>
          <div class="s10-guard" data-guard>GPU UNIFORM GUARD / finite uploads only</div>
        </section>
        <section class="s10-panel s10-context">
          <div class="s10-panel-head"><strong>GPT-2 context window</strong><span data-context-count>0000 / ${N_CTX}</span></div>
          <div class="s10-context-meta">
            <div class="s10-context-equation" data-context-equation></div>
            <div class="s10-context-drop" data-context-drop>TRUNCATED 000</div>
          </div>
          <div class="s10-context-status" data-context-status>real L25–L32 BPE tape / armed</div>
          <pre class="s10-context-log" data-context-log></pre>
          <div class="s10-context-ghosts" data-context-ghosts aria-hidden="true"></div>
          <div class="s10-context-scan" data-context-scan aria-hidden="true"></div>
        </section>
        <div class="s10-progress"><div class="s10-progress-bar" data-progress></div></div>
      </div>
    `);

    const query = <T extends Element = HTMLElement>(selector: string): T => this.overlay.querySelector<T>(selector)!;
    this.ui = query('[data-s10-ui]');
    this.terminalPanels = Array.from(this.overlay.querySelectorAll<HTMLElement>('.s10-panel'));
    this.stageIndex = query('[data-stage-index]');
    this.stageTitle = query('[data-stage-title]');
    this.stageDetail = query('[data-stage-detail]');
    this.timecodeLabel = query('[data-timecode]');
    this.caughtLabel = query('[data-caught]');
    this.stackPanel = query('[data-stack-panel]');
    this.stackSource = query('[data-stack-source]');
    this.stackHeading = query('[data-stack-heading]');
    this.stackMeta = query('[data-stack-meta]');
    this.stackText = query('[data-stack-text]');
    this.stackScanner = query('[data-stack-scanner]');
    this.bitValue = query('[data-bit-value]');
    this.fieldSign = query('[data-field-sign]');
    this.fieldExponent = query('[data-field-exponent]');
    this.fieldFraction = query('[data-field-fraction]');
    this.fieldUlp = query('[data-field-ulp]');
    this.guardLabel = query('[data-guard]');
    this.contextCount = query('[data-context-count]');
    this.contextStatus = query('[data-context-status]');
    this.contextDrop = query('[data-context-drop]');
    this.contextLog = query('[data-context-log]');
    this.contextGhostLayer = query('[data-context-ghosts]');
    this.contextScan = query('[data-context-scan]');
    this.progressBar = query('[data-progress]');
    equation(query('[data-context-equation]'), `n_{\\mathrm{ctx}} = ${N_CTX}`);
    this.buildErrorRows();
    this.buildIEEERows();
    this.buildContextGhosts();
    this.updateContextInterface(this.contextState(this.timing?.start ?? 0), this.timing?.start ?? 0, this.ctx.reducedMotion ? 0 : 1);
  }

  private buildContextGhosts(): void {
    for (let index = 0; index < CONTEXT_GHOSTS; index++) {
      const ghost = document.createElement('div');
      ghost.className = 's10-token-ghost';
      this.contextGhostLayer.append(ghost);
      this.contextGhosts.push(ghost);
      this.contextGhostSignatures.push('');
    }
  }

  private buildErrorRows(): void {
    const list = this.overlay.querySelector<HTMLDivElement>('[data-error-list]')!;
    PROBES.forEach((probe, index) => {
      const row = document.createElement('div');
      row.className = 's10-error-row';
      row.innerHTML = `
        <div class="s10-error-number">${String(index + 1).padStart(2, '0')}</div>
        <div class="s10-error-copy">
          <div class="s10-expression">${probe.expression}</div>
          <div class="s10-message" data-message>${probe.detail}</div>
        </div>
        <div class="s10-error-name" data-name>queued</div>
      `;
      list.append(row);
      this.errorRows.push(row);
      this.errorNameEls.push(row.querySelector<HTMLDivElement>('[data-name]')!);
      this.errorMessageEls.push(row.querySelector<HTMLDivElement>('[data-message]')!);
    });
  }

  private buildIEEERows(): void {
    const results = this.ieee!;
    const list = this.overlay.querySelector<HTMLDivElement>('[data-ieee-rows]')!;
    const specifications = [
      {
        stage: 'PRECISION',
        label: 'PRECISION',
        tex: '0.1 + 0.2 \\ne 0.3',
        value: `${results.sum} · Δ ${results.delta} · strict equality ${results.sum === 0.3}`,
      },
      {
        stage: 'OVERFLOW',
        label: 'OVERFLOW',
        tex: '\\mathrm{MAX\\_VALUE} \\times 2 \\rightarrow +\\infty',
        value: `${results.maxHex} × 2 → ${results.overflow} · ${results.overflowHex}`,
      },
      {
        stage: 'NAN',
        label: 'INDETERMINATE',
        tex: '+\\infty - (+\\infty) \\rightarrow \\mathrm{NaN}',
        value: `${results.nan} · Number.isNaN ${Number.isNaN(results.nan)} · ${results.nanHex}`,
      },
    ];
    specifications.forEach(specification => {
      const row = document.createElement('div');
      row.className = 's10-ieee-row';
      row.dataset.stage = specification.stage;
      const label = document.createElement('div');
      label.className = 's10-ieee-label';
      label.textContent = specification.label;
      const copy = document.createElement('div');
      equation(copy, specification.tex, { className: 's10-equation' });
      const value = document.createElement('div');
      value.className = 's10-ieee-value';
      value.textContent = specification.value;
      copy.append(value);
      row.append(label, copy);
      list.append(row);
      this.ieeeRows.push(row);
    });

    const rail = this.overlay.querySelector<HTMLDivElement>('[data-bit-rail]')!;
    for (let index = 0; index < 64; index++) {
      const bit = document.createElement('span');
      bit.className = 's10-bit';
      bit.dataset.group = index === 0 ? 'sign' : index < 12 ? 'exponent' : 'fraction';
      rail.append(bit);
      this.bitCells.push(bit);
    }
    const nibbles = this.overlay.querySelector<HTMLDivElement>('[data-nibbles]')!;
    for (let index = 0; index < 16; index++) {
      const nibble = document.createElement('span');
      nibbles.append(nibble);
      this.nibbleCells.push(nibble);
    }
    this.updateBitRail(results.sum, results.sumHex);
  }

  private updateBitRail(value: number, hex: string): void {
    const bits = float64Bits(value);
    const fields = float64Fields(value);
    this.bitPattern = bits;
    this.bitCells.forEach((cell, index) => {
      cell.classList.toggle('is-one', bits[index] === '1');
    });
    const hexDigits = hex.replace(/^0x/i, '');
    this.nibbleCells.forEach((cell, index) => {
      const digit = hexDigits[index] ?? '0';
      if (cell.textContent !== digit) cell.textContent = digit;
    });
    this.bitValue.textContent = hex;
    this.fieldSign.textContent = `SIGN ${fields.sign}`;
    this.fieldExponent.textContent = `EXP ${fields.exponent}`;
    this.fieldFraction.textContent = `FRAC ${fields.fraction}`;
    this.fieldUlp.textContent = fields.ulp;
  }

  private updateOverlay(t: number, stage: string, motion: number): void {
    const timing = this.timing!;
    const results = this.ieee!;
    const pulse = this.eventPulse(t);
    this.ui.dataset.stage = stage;
    this.timecodeLabel.textContent = `TC ${timecode(t)}`;
    this.stageIndex.textContent = `S10 / ${stage}`;
    this.progressBar.style.transform = `scaleX(${clamp01((t - timing.start) / (timing.end - timing.start))})`;

    if (stage === 'ARMED') {
      this.stageTitle.textContent = 'ARGUMENT BUS';
      this.stageDetail.textContent = `native throw queue / ${timing.start.toFixed(3)}–${timing.end.toFixed(3)}s`;
    } else if (stage.startsWith('ARG')) {
      const index = Number(stage.slice(3)) - 1;
      this.stageTitle.textContent = `ILLEGAL ARGUMENT ${String(index + 1).padStart(2, '0')}`;
      this.stageDetail.textContent = `${PROBES[index].expression} / throw @ ${timing.errors[index].toFixed(3)}s`;
    } else if (stage === 'PRECISION') {
      this.stageTitle.textContent = 'PRECISION LOSS';
      this.stageDetail.textContent = `0.1 + 0.2 / keyword hit @ ${timing.keywordStart.toFixed(3)}s`;
    } else if (stage === 'OVERFLOW') {
      this.stageTitle.textContent = 'EXPONENT OVERFLOW';
      this.stageDetail.textContent = `Number.MAX_VALUE * 2 / ${results.overflow} @ ${timing.overflow.toFixed(3)}s`;
    } else if (stage === 'NAN') {
      this.stageTitle.textContent = 'INDETERMINATE';
      this.stageDetail.textContent = `Infinity - Infinity / NaN @ ${timing.nan.toFixed(3)}s`;
    } else {
      this.stageTitle.textContent = 'CONTEXT OVERFLOW';
      this.stageDetail.textContent = `n_ctx ${N_CTX} / oldest tokens truncated`;
    }

    const hits: Record<string, number> = {
      PRECISION: timing.precision,
      OVERFLOW: timing.overflow,
      NAN: timing.nan,
    };
    this.ieeeRows.forEach(row => {
      const rowStage = row.dataset.stage!;
      const complete = t >= hits[rowStage];
      const active = stage === rowStage || (stage === 'CONTEXT' && rowStage === 'NAN');
      row.classList.toggle('is-complete', complete);
      row.classList.toggle('is-active', active);
    });

    if (stage !== this.lastStage) {
      const value = stage === 'OVERFLOW'
        ? results.overflow
        : stage === 'NAN' || stage === 'CONTEXT'
          ? results.nan
          : stage === 'PRECISION'
            ? results.sum
            : 0.1;
      this.updateBitRail(value, float64Hex(value));
      this.lastStage = stage;
    }
    const corrupting = t >= timing.nan;
    this.guardLabel.classList.toggle('is-corrupt', corrupting);
    this.guardLabel.textContent = corrupting
      ? 'NaN INTERCEPTED / finite corruption field + explicit NaN flag'
      : 'GPU UNIFORM GUARD / finite uploads only';
    this.animateBitRail(t, stage, pulse, motion);
    this.animateReadouts(t, stage, pulse, motion);
    this.updateErrorInterface(t, stage, motion);
    this.updateContextInterface(this.contextState(t), t, motion);
  }

  private animateBitRail(t: number, stage: string, pulse: number, motion: number): void {
    const timing = this.timing!;
    const hit = stage === 'PRECISION'
      ? timing.precision
      : stage === 'OVERFLOW'
        ? timing.overflow
        : stage === 'CONTEXT'
          ? timing.context
          : timing.nan;
    const age = Math.max(0, t - hit);
    const reached = t >= hit;
    const corrupting = t >= timing.nan;
    const head = motion > 0 ? (age * 24 + (corrupting ? t * 4 : 0)) % 80 - 8 : 32;
    const envelope = reached ? Math.exp(-age * 1.7) : 0;
    this.bitCells.forEach((cell, index) => {
      const distance = Math.abs(index - head);
      const travelling = motion > 0 ? Math.exp(-distance * distance * 0.055) * envelope : 0;
      const poison = corrupting && motion > 0
        ? (0.5 + 0.5 * Math.sin(t * 18 + index * 2.17)) * 0.16
        : 0;
      const boundary = reached && (index === 0 || index === 1 || index === 12) ? 0.08 : 0;
      const energy = clamp01(travelling * (0.45 + pulse * 0.55) + poison + boundary);
      const quantized = Math.round(energy * 100);
      if (quantized === this.bitEnergies[index]) return;
      this.bitEnergies[index] = quantized;
      cell.style.setProperty('--bit-energy', energy.toFixed(3));
      cell.style.setProperty('--bit-shift', `${(-energy * 2).toFixed(2)}px`);
    });
  }

  private animateReadouts(t: number, stage: string, pulse: number, motion: number): void {
    const timing = this.timing!;
    const burst = this.eventBurst(t);
    const glitch = motion > 0 ? burst * (0.72 + 0.28 * Math.sin(t * 113)) : 0;
    const corrupting = t >= timing.nan;
    const corruption = motion > 0 && corrupting ? 0.5 + 0.5 * Math.sin(t * 13.7) : 0;
    const contextEnergy = stage === 'CONTEXT' ? (motion > 0 ? 0.12 + 0.08 * Math.sin(t * 5.2) : 0.16) : 0;
    const contextShift = motion > 0 ? Math.sin(t * 29) * contextEnergy * 1.4 : 0;
    const logShift = motion > 0 ? Math.sin(t * 7.3) * contextEnergy * 0.8 : 0;
    const timeShift = motion > 0 ? Math.sin(t * 127) * glitch * 2.2 : 0;
    const titleShift = motion > 0 ? Math.sin(t * 79) * glitch * 1.5 : 0;
    const readoutShift = motion > 0 ? Math.sin(t * 37) * pulse * 1.1 : 0;

    this.ui.style.setProperty('--glitch-opacity', (glitch * 0.22 + corruption * 0.025).toFixed(3));
    this.ui.style.setProperty('--glitch-x', `${(Math.sin(t * 93) * glitch * 7 + Math.sin(t * 17) * corruption * 2).toFixed(2)}px`);
    this.ui.style.setProperty('--glitch-skew', `${(Math.sin(t * 71) * glitch * 1.4).toFixed(2)}deg`);
    this.timecodeLabel.style.setProperty('--readout-shift', `${timeShift.toFixed(2)}px`);
    this.timecodeLabel.style.setProperty('--readout-energy', glitch.toFixed(3));
    this.stageTitle.style.setProperty('--title-shift', `${titleShift.toFixed(2)}px`);
    this.stageTitle.style.setProperty('--title-energy', (motion > 0 ? pulse : 0.2).toFixed(3));
    this.bitValue.style.setProperty('--readout-shift', `${readoutShift.toFixed(2)}px`);
    this.bitValue.style.setProperty('--readout-energy', (motion > 0 ? pulse : 0.15).toFixed(3));
    this.contextCount.style.setProperty('--readout-shift', `${contextShift.toFixed(2)}px`);
    this.contextCount.style.setProperty('--readout-energy', contextEnergy.toFixed(3));
    this.contextLog.style.setProperty('--log-shift', `${logShift.toFixed(2)}px`);
    this.guardLabel.style.setProperty('--readout-shift', `${(motion > 0 ? Math.sin(t * 101) * glitch : 0).toFixed(2)}px`);
    const corruptionState = corrupting ? 'nan' : 'clear';
    if (this.ui.dataset.corrupt !== corruptionState) this.ui.dataset.corrupt = corruptionState;
  }

  private setStackText(stack: string): void {
    this.stackText.replaceChildren();
    this.stackLines.length = 0;
    this.stackLineOffsets.length = 0;
    const lines = stack.split('\n');
    const head = 8;
    const tail = 4;
    const display = lines.length > 13
      ? [...lines.slice(0, head), `… ${lines.length - head - tail} frames elided …`, ...lines.slice(-tail)]
      : lines;
    let offset = 0;
    display.forEach((line, index) => {
      const span = document.createElement('span');
      span.className = 's10-stack-line';
      span.textContent = line;
      this.stackText.append(span);
      this.stackLines.push(span);
      this.stackLineOffsets.push(offset);
      offset += line.length;
      if (index < display.length - 1) {
        this.stackText.append(document.createTextNode('\n'));
        offset += 1;
      }
    });
    this.stackDisplayLength = offset;
  }

  private updateErrorInterface(t: number, stage: string, motion: number): void {
    const activeError = stage.startsWith('ARG') ? Number(stage.slice(3)) - 1 : -1;
    this.caughtLabel.textContent = `${String(this.caught.length).padStart(2, '0')} / ${String(PROBES.length).padStart(2, '0')} caught`;
    this.errorRows.forEach((row, index) => {
      const record = this.caught[index];
      row.classList.toggle('is-caught', !!record);
      row.classList.toggle('is-active', index === activeError);
      const name = this.errorNameEls[index];
      const message = this.errorMessageEls[index];
      if (record) {
        if (name.textContent !== record.name) name.textContent = record.name;
        if (message.textContent !== record.message) message.textContent = record.message;
        if (row.dataset.captured !== record.stack) row.dataset.captured = record.stack;
      } else {
        if (name.textContent !== 'queued') name.textContent = 'queued';
        if (message.textContent !== PROBES[index].detail) message.textContent = PROBES[index].detail;
      }
    });

    const shown = activeError >= 0 ? this.caught[activeError] : this.caught[this.caught.length - 1];
    if (!shown) {
      this.stackPanel.classList.remove('is-visible', 'is-scanning');
      this.stackScanner.style.setProperty('--scan-energy', '0');
      return;
    }
    if (this.lastActiveError !== activeError || !this.stackText.textContent) {
      this.stackSource.textContent = `${PROBES[activeError >= 0 ? activeError : this.caught.length - 1].expression} / caught @ ${shown.at.toFixed(3)}s`;
      this.stackHeading.textContent = `${shown.name}: ${shown.message}`;
      this.setStackText(shown.stack);
      const frames = shown.stack ? shown.stack.split('\n').length - 1 : 0;
      this.stackMeta.textContent = `${frames} stack frames / verbatim`;
      this.lastActiveError = activeError;
    }
    const scanDuration = motion > 0 ? Math.min(1.1, 0.45 + this.stackDisplayLength / 900) : 0;
    const reveal = scanDuration > 0 ? clamp01((t - shown.at) / scanDuration) : 1;
    const headingReveal = motion > 0 ? clamp01((t - shown.at) / 0.42) : 1;
    const sourceReveal = motion > 0 ? clamp01((t - shown.at) / 0.32) : 1;
    const typedCharacters = reveal * this.stackDisplayLength;
    this.stackText.style.setProperty('--stack-cut', '0%');
    this.stackLines.forEach((line, index) => {
      const start = this.stackLineOffsets[index];
      const end = index + 1 < this.stackLineOffsets.length ? this.stackLineOffsets[index + 1] - 1 : this.stackDisplayLength;
      const lineReveal = clamp01((typedCharacters - start) / Math.max(1, end - start));
      line.style.setProperty('--line-cut', `${((1 - lineReveal) * 100).toFixed(2)}%`);
      line.classList.toggle('is-typing', typedCharacters >= start && typedCharacters < end);
    });
    this.stackHeading.style.setProperty('--heading-cut', `${((1 - headingReveal) * 100).toFixed(2)}%`);
    this.stackSource.style.setProperty('--source-cut', `${((1 - sourceReveal) * 100).toFixed(2)}%`);
    this.stackScanner.style.setProperty('--scan-top', `${(reveal * 100).toFixed(2)}%`);
    this.stackScanner.style.setProperty('--scan-energy', (reveal < 1 ? Math.sin(Math.PI * reveal) : 0).toFixed(3));
    this.stackPanel.classList.toggle('is-scanning', reveal < 1);
    this.stackPanel.classList.add('is-visible');
  }

  private updateContextInterface(state: { count: number; progress: number; active: boolean }, t: number, motion: number): void {
    const dropped = Math.max(0, state.count - N_CTX);
    const retained = Math.min(state.count, N_CTX);
    const first = Math.max(0, state.count - retained);
    this.contextCount.textContent = `${String(state.count).padStart(4, '0')} / ${N_CTX}`;
    this.contextDrop.textContent = `TRUNCATED ${String(dropped).padStart(3, '0')}`;
    if (!state.active) {
      this.contextStatus.textContent = `looped real L25–L32 BPE tape / ${TOKENS.length} tokens / armed`;
    } else if (state.count < N_CTX) {
      this.contextStatus.textContent = `FILLING / ${state.count} of ${N_CTX} positions retained`;
    } else if (state.count === N_CTX) {
      this.contextStatus.textContent = `CONTEXT FULL / next token evicts position 0`;
    } else {
      this.contextStatus.textContent = `OVERFLOW / counter ${state.count} > ${N_CTX} / sliding truncation`;
    }

    const cascadeEnergy = state.progress >= 1 ? 0 : 1;
    this.contextGhostLayer.style.opacity = dropped > 0 ? (motion > 0 ? '0.82' : '0.46') : '0';
    this.contextGhosts.forEach((ghost, index) => {
      const visible = index < dropped;
      const position = Math.max(0, dropped - 1 - index);
      const token = TOKENS[position % TOKENS.length];
      const signature = `${position}:${token.id}`;
      if (this.contextGhostSignatures[index] !== signature) {
        this.contextGhostSignatures[index] = signature;
        ghost.textContent = `${String(position).padStart(4, '0')} · ${visibleToken(token.string)}`;
        ghost.style.setProperty('--ghost-color', PALETTE[token.id % PALETTE.length]);
      }
      const phase = motion > 0 ? fract(state.progress * 9 + index * 0.21) : 0.32 + index * 0.1;
      ghost.style.setProperty('--ghost-x', `${(8 + phase * 74 + index * 2).toFixed(2)}%`);
      ghost.style.setProperty('--ghost-y', `${(12 + (index % 2) * 22 + Math.sin(phase * Math.PI) * 14).toFixed(2)}px`);
      ghost.style.setProperty('--ghost-alpha', (visible ? Math.sin(Math.PI * phase) * (motion > 0 ? 0.72 : 0.42) * cascadeEnergy : 0).toFixed(3));
      ghost.style.setProperty('--ghost-scale', (0.82 + Math.sin(phase * Math.PI) * 0.24).toFixed(3));
      ghost.style.setProperty('--ghost-rotation', `${((index % 2 ? 1 : -1) * phase * 5).toFixed(2)}deg`);
    });
    const scanProgress = state.active ? (motion > 0 ? fract(t * 0.19) : 0.5) : 0;
    this.contextScan.style.setProperty('--scan-top', `${(scanProgress * 100).toFixed(2)}%`);
    this.contextScan.style.opacity = state.active ? (motion > 0 ? '0.16' : '0.08') : '0';

    const signature = `${state.active}:${state.count}`;
    if (this.contextLog.dataset.signature === signature) return;
    this.contextLog.dataset.signature = signature;
    const lines = [`BPE Ġ=space Ċ=newline / window ${first}–${first + retained - 1} / stream ${state.count}`];
    const tokenAt = (position: number): GptToken => TOKENS[position % TOKENS.length];
    const format = (position: number): string => {
      const token = tokenAt(position);
      return `${String(position).padStart(4, '0')} │ id ${String(token.id).padStart(5, '0')} │ ${visibleToken(token.string)}`;
    };
    if (dropped > 0) lines.push(`DROP oldest ${format(first)}`);
    const latestStart = Math.max(0, state.count - (dropped > 0 ? 3 : 4));
    for (let position = latestStart; position < state.count; position++) lines.push(format(position));
    this.contextLog.textContent = lines.join('\n');
  }

  private updateCamera(t: number, stage: string, motion: number): void {
    const timing = this.timing!;
    const reduced = motion === 0;
    const ramp = (hit: number, duration: number): number =>
      reduced ? (t >= hit ? 1 : 0) : smooth01((t - hit) / duration);
    const armedStart = timing.start - 3.2;
    const armed = reduced ? 1 : smooth01((t - armedStart) / Math.max(0.2, timing.precision - armedStart));
    const precision = ramp(timing.precision, 0.7);
    const overflow = ramp(timing.overflow, 0.5);
    const nan = ramp(timing.nan, 0.55);
    const context = ramp(timing.context, 0.7);
    const activeError = stage.startsWith('ARG') ? Number(stage.slice(3)) - 1 : -1;
    const errorKick = activeError >= 0
      ? Math.exp(-Math.max(0, t - timing.errors[activeError]) * 3.4) * motion
      : 0;

    // Per-stage z keys: 7.2 precision, 6.9 overflow, 7.6 NaN, 7.1 context.
    let z = 8.25 - 0.42 * clamp01(armed);
    z += (7.2 - z) * precision;
    z += (6.9 - z) * overflow;
    z += (7.6 - z) * nan;
    z += (7.1 - z) * context;
    z -= errorKick * 0.2;

    const orbitX = Math.sin(t * 0.62 + 0.4) * 0.26 * motion;
    const orbitY = Math.cos(t * 0.47) * 0.15 * motion;
    const kickX = activeError >= 0 ? errorKick * (activeError - 2) * 0.022 * motion : 0;
    const camera = this.camera as THREE.PerspectiveCamera;
    camera.position.set(orbitX + kickX, orbitY + Math.sin(t * 0.57) * 0.022 * motion, z);
    this.cameraTarget.set(
      0.05 + Math.sin(t * 0.19) * 0.05 * motion,
      -0.06 - context * 0.12,
      -1.5,
    );
    camera.lookAt(this.cameraTarget);
    const roll = reduced
      ? 0.026
      : 0.032 + 0.006 * Math.sin(t * 0.21) + 0.004 * Math.sin(t * 0.53);
    camera.rotateZ(roll + errorKick * 0.02 * Math.sin(t * 44 + activeError) * motion);
  }

  private buildSpatialStage(): void {
    this.root.add(new THREE.HemisphereLight('#b7d8cc', '#071018', 1.5));
    const key = new THREE.DirectionalLight('#e8eee5', 2.2);
    key.position.set(-3, 5, 7);
    this.root.add(key);

    this.depthGrid = new DepthGrid(this.scene, 26, '#315a50', -3.4);
    this.depthGrid.mesh.position.z = -1.5;
    this.root.add(this.depthGrid.mesh);
    this.depthGrid.setOpacity(0.24);
    this.addDisposer(() => this.depthGrid.dispose());

    this.busOrbit = new OrbitalRig(this.scene, { radius: 0.72, color: '#db493b', packets: 18 });
    this.root.add(this.busOrbit.group);
    this.busOrbit.setOpacity(0.12);
    this.addDisposer(() => this.busOrbit.dispose());

    const shellMaterial = new THREE.MeshStandardMaterial({
      color: '#071014', metalness: 0.42, roughness: 0.58, transparent: true, opacity: 0.2, depthWrite: false,
    });
    const railMaterial = new THREE.MeshStandardMaterial({
      color: '#41675c', metalness: 0.72, roughness: 0.34, transparent: true, opacity: 0.22, depthWrite: false,
    });
    CONSOLE_SPECS.forEach((_spec, index) => {
      const group = new THREE.Group();
      const back = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 0.1), shellMaterial);
      back.position.z = -0.08;
      group.add(back);
      const inner = new THREE.Mesh(new THREE.BoxGeometry(0.97, 0.97, 0.08), shellMaterial);
      inner.position.z = -0.2;
      group.add(inner);
      for (const side of [-1, 1]) {
        const sideRail = new THREE.Mesh(new THREE.BoxGeometry(0.018, 1, 0.3), railMaterial);
        sideRail.position.set(side * 0.5, 0, -0.08);
        group.add(sideRail);
        const edgeRail = new THREE.Mesh(new THREE.BoxGeometry(1, 0.012, 0.26), railMaterial);
        edgeRail.position.set(0, side * 0.5, -0.08);
        group.add(edgeRail);
      }
      const frame = new HoloFrame(this.scene, 1, 1, index < 2 ? '#6f9f91' : '#316ac4');
      group.add(frame.group);
      frame.group.position.z = 0.035;
      frame.setOpacity(0.42);
      this.addDisposer(() => frame.dispose());
      this.root.add(group);
      this.spatialConsoles.push({ group, frame, panel: this.terminalPanels[index], phase: index * 1.7 });
    });

    const stackMaterial = new THREE.MeshStandardMaterial({
      color: '#9fc7b5', metalness: 0.25, roughness: 0.5, transparent: true, opacity: 0.13, depthWrite: false,
    });
    this.stackFrames = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), stackMaterial, STACK_FRAME_SLICES);
    this.stackFrameEdges = new THREE.InstancedMesh(
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshBasicMaterial({ color: '#e6b52e', wireframe: true, transparent: true, opacity: 0, depthWrite: false }),
      STACK_FRAME_SLICES,
    );
    for (const mesh of [this.stackFrames, this.stackFrameEdges]) {
      mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      mesh.frustumCulled = false;
      this.fragmentDummy.scale.setScalar(0);
      this.fragmentDummy.updateMatrix();
      for (let index = 0; index < STACK_FRAME_SLICES; index++) mesh.setMatrixAt(index, this.fragmentDummy.matrix);
      mesh.instanceMatrix.needsUpdate = true;
      this.stackDepthGroup.add(mesh);
    }
    this.stackDepthGroup.position.z = -0.04;
    this.spatialConsoles[1].group.add(this.stackDepthGroup);

    const railMaterial3D = new THREE.MeshBasicMaterial({ color: '#316ac4', transparent: true, opacity: 0.42, depthWrite: false });
    for (const y of [-0.405, -0.315]) {
      const rail = new THREE.Mesh(new THREE.BoxGeometry(0.94, 0.006, 0.018), railMaterial3D);
      rail.position.set(0, y, 0.04);
      this.bitRailGroup.add(rail);
    }
    this.bitBlocks = new THREE.InstancedMesh(
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshStandardMaterial({ color: '#ffffff', metalness: 0.3, roughness: 0.38, transparent: true, opacity: 0.82, depthWrite: false }),
      64,
    );
    this.bitBlocks.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.bitBlocks.frustumCulled = false;
    this.fragmentDummy.scale.setScalar(0);
    this.fragmentDummy.updateMatrix();
    for (let index = 0; index < 64; index++) this.bitBlocks.setMatrixAt(index, this.fragmentDummy.matrix);
    this.bitBlocks.instanceMatrix.needsUpdate = true;
    this.bitRailGroup.add(this.bitBlocks);
    this.spatialConsoles[2].group.add(this.bitRailGroup);

    this.tokenStream = new THREE.InstancedMesh(
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshStandardMaterial({ color: '#ffffff', metalness: 0.18, roughness: 0.44, transparent: true, opacity: 0.68, depthWrite: false }),
      TOKENS.length,
    );
    this.tokenCascade = new THREE.InstancedMesh(
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshStandardMaterial({ color: '#ffffff', metalness: 0.18, roughness: 0.44, transparent: true, opacity: 0.62, depthWrite: false }),
      TOKEN_CASCADE_COUNT,
    );
    TOKENS.forEach((token, index) => this.tokenStream.setColorAt(index, new THREE.Color(PALETTE[token.id % PALETTE.length])));
    if (this.tokenStream.instanceColor) this.tokenStream.instanceColor.needsUpdate = true;
    for (const mesh of [this.tokenStream, this.tokenCascade]) {
      mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      mesh.frustumCulled = false;
      this.fragmentDummy.scale.setScalar(0);
      this.fragmentDummy.updateMatrix();
      for (let index = 0; index < mesh.count; index++) mesh.setMatrixAt(index, this.fragmentDummy.matrix);
      mesh.instanceMatrix.needsUpdate = true;
      this.root.add(mesh);
    }
    this.layoutSpatialStage();
  }

  private layoutSpatialStage(): void {
    if (!this.spatialConsoles.length) return;
    const camera = this.camera as THREE.PerspectiveCamera;
    const cameraZ = camera.position.z;
    camera.getWorldDirection(this.consoleForward);
    this.consoleRight.crossVectors(this.consoleForward, this.consoleWorldUp).normalize();
    this.consoleUp.crossVectors(this.consoleRight, this.consoleForward).normalize();
    this.spatialConsoles.forEach((console, index) => {
      const spec = CONSOLE_SPECS[index];
      const distance = Math.max(0.5, cameraZ - spec.z);
      const halfHeight = Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5)) * distance;
      const halfWidth = halfHeight * camera.aspect;
      this.consolePosition.copy(camera.position)
        .addScaledVector(this.consoleForward, distance)
        .addScaledVector(this.consoleRight, (spec.x - 0.5) * 2 * halfWidth)
        .addScaledVector(this.consoleUp, (0.5 - spec.y) * 2 * halfHeight);
      console.group.position.copy(this.consolePosition);
      console.group.lookAt(camera.position);
      console.group.rotateY(spec.tilt);
      console.group.scale.set(2 * halfWidth * spec.width, 2 * halfHeight * spec.height, 1);
    });
    this.busOrbit.group.position.set(0, this.viewportWorld(Math.max(0.5, cameraZ)).height * 0.19, -2.6);
  }

  private overlayStyles(): string {
    return `
      .s10-frame{position:absolute;inset:0;overflow:hidden;color:#dfe9e2;font-family:'IBM Plex Mono',monospace;background:radial-gradient(ellipse at 50% 44%,transparent 0%,rgba(2,5,8,.18) 58%,rgba(2,4,7,.62) 100%)}
      .s10-frame *{box-sizing:border-box}
      .s10-frame::before{content:'';position:absolute;inset:0;z-index:29;pointer-events:none;opacity:var(--glitch-opacity,0);background:repeating-linear-gradient(0deg,transparent 0,rgba(255,64,111,.5) 2px,transparent 5px,transparent 17px,rgba(49,106,196,.42) 19px,transparent 22px);transform:translateX(var(--glitch-x,0)) skewX(var(--glitch-skew,0deg));mix-blend-mode:screen}
      .s10-frame::after{content:'';position:absolute;inset:0;z-index:30;pointer-events:none;opacity:.19;background:repeating-linear-gradient(0deg,rgba(255,255,255,.045) 0,rgba(255,255,255,.045) 1px,transparent 1px,transparent 4px);mix-blend-mode:screen}
      .s10-header{position:absolute;z-index:3;left:4%;right:4%;top:3.6%;display:grid;grid-template-columns:1fr auto 1fr;align-items:center;padding-bottom:10px;border-bottom:1px solid rgba(174,213,199,.2);font-size:clamp(11px,.72vw,13px);letter-spacing:.13em;text-transform:uppercase}
      .s10-brand{color:#e8eee7;white-space:nowrap}.s10-brand i{display:inline-block;width:7px;height:7px;margin-right:10px;background:#db493b;box-shadow:0 0 16px #db493b}
      .s10-time{display:inline-block;color:#87b7a6;font-variant-numeric:tabular-nums;transform:translateX(var(--readout-shift,0));text-shadow:calc(var(--readout-energy,0)*2px) 0 rgba(255,64,111,.5)}.s10-chapter{justify-self:end;color:#8d9b96;letter-spacing:.2em}
      .s10-stage{position:absolute;z-index:4;left:50%;top:9.2%;transform:translateX(-50%);width:26%;text-align:center;text-transform:uppercase}
      .s10-stage-index{color:#db493b;font-size:clamp(10px,.66vw,12px);letter-spacing:.24em}.s10-stage-title{display:inline-block;margin-top:5px;color:#edf5ed;font-size:clamp(16px,1.25vw,23px);font-weight:500;letter-spacing:.13em;transform:translateX(var(--title-shift,0));text-shadow:0 0 calc(18px + var(--title-energy,0)*16px) rgba(170,255,211,calc(.12 + var(--title-energy,0)*.3)),calc(var(--title-energy,0)*-3px) 0 rgba(255,64,111,.55)}
      .s10-stage-detail{margin-top:5px;color:#7f9b91;font-size:clamp(11px,.62vw,12px);letter-spacing:.1em}
      .s10-panel{position:absolute;z-index:3;border:1px solid rgba(153,190,177,.19);background:linear-gradient(135deg,rgba(7,13,16,.78),rgba(4,9,12,.71));box-shadow:0 18px 70px rgba(0,0,0,.26),inset 0 1px rgba(255,255,255,.025);transform:perspective(1200px) rotateX(var(--panel-x,0deg)) rotateY(var(--panel-y,0deg));transform-origin:50% 50%;backface-visibility:hidden}
      .s10-panel::before,.s10-panel::after{content:'';position:absolute;width:18px;height:18px;pointer-events:none}.s10-panel::before{left:-1px;top:-1px;border-left:2px solid #5f8d7c;border-top:2px solid #5f8d7c}.s10-panel::after{right:-1px;bottom:-1px;border-right:2px solid #5f8d7c;border-bottom:2px solid #5f8d7c}
      .s10-errors{left:4%;top:13.6%;width:36%;height:23%;padding:12px 14px 10px}.s10-stack{left:4%;top:36.8%;width:36%;height:32%;padding:12px 14px;opacity:0}.s10-stack.is-visible{opacity:1}
      .s10-ieee{right:4%;top:13.6%;width:31%;height:43%;padding:13px 15px}.s10-context{right:4%;top:57.4%;width:31%;height:26.4%;padding:12px 15px;background:linear-gradient(180deg,rgba(5,11,14,.82) 0%,rgba(5,11,14,.8) 38%,rgba(5,11,14,.6) 58%,rgba(5,11,14,.8))}
      .s10-panel-head{display:flex;justify-content:space-between;align-items:center;gap:12px;color:#a9c0b5;font-size:clamp(12px,.7vw,13px);letter-spacing:.14em;text-transform:uppercase}.s10-panel-head strong{color:#e4eee6;font-weight:500}.s10-panel-head span{color:#db493b;font-variant-numeric:tabular-nums}
      .s10-error-list{display:grid;gap:4px;margin-top:8px}.s10-error-row{display:grid;grid-template-columns:24px minmax(0,1fr) auto;align-items:center;gap:8px;min-height:33px;padding:3px 7px;border-left:2px solid transparent;background:rgba(135,175,160,.035);opacity:.48}
      .s10-error-row.is-caught{opacity:.76}.s10-error-row.is-active{opacity:1;border-left-color:#db493b;background:linear-gradient(90deg,rgba(219,73,59,.15),rgba(135,175,160,.03))}
      .s10-error-number{color:#6b8b7f;font-size:11px}.s10-error-copy{min-width:0}.s10-expression{color:#e0ece4;font-size:clamp(11px,.68vw,13px);white-space:nowrap}.s10-message{color:#8ba69b;font-size:clamp(11px,.6vw,12px);line-height:1.32;white-space:normal}.s10-error-name{max-width:132px;overflow:hidden;color:#e6b52e;font-size:clamp(11px,.6vw,12px);letter-spacing:.06em;text-overflow:ellipsis;white-space:nowrap}
      .s10-stack-top{display:grid;grid-template-columns:1fr auto;gap:12px;align-items:start}.s10-stack-source{display:inline-block;color:#9dbcb0;font-size:clamp(11px,.66vw,13px);clip-path:inset(0 var(--source-cut,100%) 0 0)}.s10-stack-meta{color:#76958a;font-size:clamp(11px,.56vw,12px);text-align:right}.s10-stack-heading{margin:10px 0 8px;color:#e6b52e;font-size:clamp(13px,.85vw,16px);line-height:1.35;overflow-wrap:anywhere;clip-path:inset(0 var(--heading-cut,100%) 0 0)}
      .s10-stack-text{position:relative;z-index:1;height:calc(100% - 74px);margin:0;overflow:hidden;color:#b6d2c3;font:400 clamp(11px,.58vw,12px)/1.4 'IBM Plex Mono',monospace;white-space:pre-wrap;overflow-wrap:anywhere;text-shadow:0 0 12px rgba(120,255,181,.09);clip-path:inset(0 0 var(--stack-cut,0%) 0)}
      .s10-stack-line{clip-path:inset(0 var(--line-cut,100%) 0 0)}.s10-stack-line.is-typing{background:rgba(230,181,46,.1);text-shadow:0 0 10px rgba(230,181,46,.5)}
      .s10-stack-scanner{position:absolute;z-index:4;left:14px;right:14px;top:74px;bottom:12px;overflow:hidden;pointer-events:none;opacity:var(--scan-energy,0)}.s10-stack-scanner::before{content:'';position:absolute;left:0;right:0;top:var(--scan-top,0%);height:1px;background:#e6b52e;box-shadow:0 0 12px #e6b52e}.s10-stack-scanner::after{content:'';position:absolute;left:0;right:0;top:calc(var(--scan-top,0%) - 20px);height:34px;background:linear-gradient(180deg,transparent,rgba(230,181,46,.12),transparent)}
      .s10-ieee-rows{display:grid;gap:6px;margin-top:10px}.s10-ieee-row{display:grid;grid-template-columns:70px 1fr;gap:9px;align-items:center;min-height:60px;padding:6px 8px;border:1px solid rgba(135,175,160,.08);opacity:.4}.s10-ieee-row.is-complete{opacity:.72}.s10-ieee-row.is-active{opacity:1;border-color:rgba(230,181,46,.34);background:rgba(230,181,46,.035)}
      .s10-ieee-label{color:#82a294;font-size:clamp(11px,.58vw,12px);letter-spacing:.11em}.s10-equation{color:#e8eee5;font-family:'IBM Plex Serif',serif;font-size:clamp(15px,.95vw,19px);line-height:1.1}.s10-ieee-value{margin-top:5px;color:#9dbdad;font-size:clamp(11px,.58vw,12px);line-height:1.35;overflow-wrap:anywhere}
      .s10-bits-head{display:flex;justify-content:space-between;gap:10px;margin-top:11px;color:#7d9c8e;font-size:clamp(11px,.56vw,12px);letter-spacing:.06em}.s10-bits-head span{display:inline-block;color:#c6ddd0;letter-spacing:0;overflow-wrap:anywhere;transform:translateX(var(--readout-shift,0));text-shadow:0 0 calc(var(--readout-energy,0)*12px) rgba(230,181,46,calc(var(--readout-energy,0)*.65))}.s10-bit-rail{display:grid;grid-template-columns:repeat(64,1fr);gap:1px;margin-top:6px}.s10-bit{display:block;height:16px;background:#14251f;transform:translateY(var(--bit-shift,0)) scaleY(calc(1 + var(--bit-energy,0)*.3));transform-origin:bottom;box-shadow:0 0 calc(var(--bit-energy,0)*9px) rgba(230,181,46,calc(var(--bit-energy,0)*.6))}.s10-bit[data-group='sign']{background:#3d1716}.s10-bit[data-group='exponent']{background:#393017}.s10-bit[data-group='fraction']{background:#112a3c}.s10-bit.is-one{background:#e9f3ea}.s10-bit[data-group='sign'].is-one{background:#f08b79}.s10-bit[data-group='exponent'].is-one{background:#f0cf74}.s10-bit[data-group='fraction'].is-one{background:#8bc4f2}
      .s10-nibbles{display:flex;justify-content:space-between;gap:0;margin-top:6px;color:#bcd6c8;font:400 clamp(11px,.6vw,12px)/1 'IBM Plex Mono',monospace;letter-spacing:.02em;font-variant-numeric:tabular-nums}.s10-nibbles span{opacity:.85}.s10-nibbles span:nth-child(2n){color:#8fb3a3}
      .s10-guard{display:inline-block;margin-top:6px;color:#8fac9f;font-size:clamp(11px,.56vw,12px);letter-spacing:.06em;transform:translateX(var(--readout-shift,0))}.s10-guard.is-corrupt{color:#ff668d}
      .s10-fields{display:flex;flex-wrap:wrap;gap:4px 12px;margin-top:6px;color:#9dbdad;font:400 clamp(11px,.56vw,12px)/1.3 'IBM Plex Mono',monospace;letter-spacing:.02em;font-variant-numeric:tabular-nums}.s10-field--sign{color:#e98475}.s10-field--exp{color:#e6c66c}.s10-field--frac{color:#76a8d6}
      .s10-context-meta{display:flex;align-items:baseline;justify-content:space-between;gap:12px;margin-top:6px;white-space:nowrap}.s10-context-equation{flex:0 0 auto;color:#e8eee5;font-size:clamp(14px,.86vw,17px);line-height:1.15}.s10-context-equation .equation{font-size:inherit;line-height:inherit}.s10-context-status{margin-top:6px;color:#8fb2a2;font-size:clamp(11px,.56vw,12px);letter-spacing:.06em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;text-shadow:0 1px 8px #000}.s10-context-drop{flex:0 0 auto;color:#db493b;font-size:clamp(11px,.56vw,12px);letter-spacing:.05em;text-shadow:0 1px 8px #000}.s10-context .s10-panel-head span{display:inline-block;transform:translateX(var(--readout-shift,0));text-shadow:0 0 calc(var(--readout-energy,0)*10px) rgba(219,73,59,calc(var(--readout-energy,0)*.5))}
      .s10-context-log{position:absolute;z-index:2;left:15px;right:15px;bottom:12px;margin:0;padding:6px 8px;border-left:2px solid #316ac4;background:rgba(3,8,11,.86);color:#b4cec1;font:400 clamp(11px,.56vw,12px)/1.45 'IBM Plex Mono',monospace;white-space:pre-wrap;transform:translateY(var(--log-shift,0))}
      .s10-context-ghosts{position:absolute;z-index:4;inset:74px 15px 112px;overflow:hidden;pointer-events:none;opacity:0}.s10-token-ghost{position:absolute;left:var(--ghost-x,0);top:var(--ghost-y,0);padding:2px 5px;border:1px solid var(--ghost-color,#e6b52e);background:rgba(4,9,12,.88);color:var(--ghost-color,#e6b52e);font:400 clamp(10px,.55vw,11px)/1 'IBM Plex Mono',monospace;white-space:nowrap;opacity:var(--ghost-alpha,0);transform:rotate(var(--ghost-rotation,0deg)) scale(var(--ghost-scale,1));box-shadow:0 0 12px color-mix(in srgb,var(--ghost-color,#e6b52e) 35%,transparent)}
      .s10-context-scan{position:absolute;z-index:3;left:15px;right:15px;top:74px;bottom:112px;overflow:hidden;pointer-events:none;opacity:0}.s10-context-scan::before{content:'';position:absolute;left:0;right:0;top:var(--scan-top,0%);height:1px;background:#67d5ff;box-shadow:0 0 10px #316ac4}.s10-context-scan::after{content:'';position:absolute;left:0;right:0;top:calc(var(--scan-top,0%) - 12px);height:22px;background:linear-gradient(180deg,transparent,rgba(49,106,196,.16),transparent)}
      .s10-progress{position:absolute;z-index:5;left:0;bottom:0;width:100%;height:2px;background:rgba(115,160,143,.1)}.s10-progress-bar{width:100%;height:100%;transform:scaleX(0);transform-origin:left;background:linear-gradient(90deg,#316ac4,#e6b52e 58%,#db493b);box-shadow:0 0 14px rgba(219,73,59,.4)}
      @media(max-width:900px){.s10-stage{top:9%;width:30%}.s10-stage-title{font-size:14px}.s10-errors,.s10-stack{width:40%}.s10-ieee,.s10-context{width:34%}.s10-error-name{display:none}.s10-ieee-row{grid-template-columns:56px 1fr}.s10-header{font-size:10px}.s10-error-list{gap:2px}.s10-message{font-size:10px}}
      @media(max-height:680px){.s10-ieee-row{min-height:40px;padding:3px 7px}.s10-ieee-rows{gap:4px;margin-top:6px}.s10-ieee-value{display:none}.s10-bits-head{margin-top:7px}.s10-bit-rail{margin-top:4px}.s10-bit{height:12px}.s10-nibbles{margin-top:4px;font-size:10px}.s10-fields{margin-top:4px;gap:2px 8px;font-size:10px}.s10-guard{margin-top:4px}.s10-context-log{font-size:10px;line-height:1.35;padding:4px 6px}.s10-context-ghosts,.s10-context-scan{display:none}}
    `;
  }

  private buildBackground(): void {
    this.backgroundMaterial = new THREE.ShaderMaterial({
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
      uniforms: {
        uTime: { value: 0 },
        uAspect: { value: 16 / 9 },
        uCorruption: { value: 0 },
        uNaN: { value: 0 },
        uPulse: { value: 0 },
        uOverflow: { value: 0 },
        uReduced: { value: 0 },
        uNaNBits: { value: new THREE.Vector2() },
      },
      vertexShader: `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = vec4(position.xy, 0.0, 1.0);
        }
      `,
      fragmentShader: `
        precision highp float;
        varying vec2 vUv;
        uniform float uTime;
        uniform float uAspect;
        uniform float uCorruption;
        uniform float uNaN;
        uniform float uPulse;
        uniform float uOverflow;
        uniform float uReduced;
        uniform vec2 uNaNBits;

        float hash21(vec2 p) {
          p = fract(p * vec2(123.34, 456.21));
          p += dot(p, p + 45.32);
          return fract(p.x * p.y);
        }

        float gridLine(vec2 uv) {
          vec2 cell = abs(fract(uv * vec2(64.0, 36.0)) - 0.5);
          return 1.0 - smoothstep(0.472, 0.5, max(cell.x, cell.y));
        }

        float busSignal(vec2 uv) {
          float wave = 0.5 + 0.115 * sin(uv.x * 19.0 + uTime * 0.72)
            + 0.035 * sin(uv.x * 53.0 - uTime * 1.31);
          float trace = exp(-abs(uv.y - wave) * 210.0);
          float echo = exp(-abs(uv.y - (0.5 - 0.19 * sin(uv.x * 11.0))) * 320.0) * 0.25;
          return trace + echo;
        }

        void main() {
          float clock = mix(uTime, floor(uTime * 6.0) / 6.0, uReduced);
          vec2 uv = vUv;
          float row = floor(uv.y * 54.0);
          float gate = step(0.77, hash21(vec2(row, floor(clock * 13.0) + uNaNBits.x * 31.0)));
          uv.x += (hash21(vec2(row + 9.0, floor(clock * 13.0))) - 0.5) * 0.17 * uCorruption * gate;
          uv = clamp(uv, 0.001, 0.999);

          vec2 centered = uv - 0.5;
          centered.x *= uAspect;
          float vignette = 1.0 - smoothstep(0.28, 0.94, length(centered));
          vec3 color = mix(vec3(0.006, 0.010, 0.014), vec3(0.012, 0.024, 0.027), vignette);
          float grid = gridLine(uv + vec2(clock * 0.0015, 0.0));
          color += grid * vec3(0.018, 0.043, 0.046) * (0.45 + 0.55 * vignette);

          float horizon = 0.435;
          float floorMask = 1.0 - smoothstep(horizon - 0.01, horizon + 0.01, uv.y);
          float depth = max(0.035, horizon - uv.y);
          vec2 floorGrid = vec2((uv.x - 0.5) * 9.0 / depth, 2.4 / depth);
          vec2 floorCell = abs(fract(floorGrid) - 0.5);
          float floorLines = 1.0 - smoothstep(0.47, 0.5, max(floorCell.x, floorCell.y));
          color += floorLines * floorMask * vec3(0.015, 0.052, 0.055) * smoothstep(0.0, 0.25, depth);
          color += exp(-abs(uv.y - horizon) * 150.0) * vec3(0.025, 0.090, 0.082);

          float split = 0.0015 + uCorruption * 0.009;
          float red = busSignal(uv + vec2(split, 0.0));
          float green = busSignal(uv);
          float blue = busSignal(uv - vec2(split, 0.0));
          color += vec3(red * 0.34, green * 0.72, blue * 0.30) * (0.24 + 0.2 * vignette);

          float scan = 0.5 + 0.5 * sin(uv.y * 1500.0 + clock * 3.0);
          color *= 0.93 + 0.07 * scan;
          float overflowBand = exp(-abs(uv.y - (0.53 + 0.08 * sin(clock * 2.0))) * 90.0);
          color += overflowBand * uOverflow * vec3(0.12, 0.075, 0.005);

          vec2 block = floor(uv * vec2(72.0, 40.0));
          float poison = step(0.66, hash21(block + floor(clock * 15.0) + uNaNBits * 47.0));
          float tear = step(0.91, hash21(vec2(row, floor(clock * 19.0) + 4.0)));
          vec3 poisonColor = mix(vec3(0.002, 0.0, 0.004), vec3(0.30, 0.005, 0.16), tear);
          color = mix(color, poisonColor, poison * uNaN * 0.82);
          color += poison * uNaN * vec3(0.06, 0.0, 0.085) * tear;

          float edgePulse = exp(-abs(uv.y - 0.5) * 7.0) * uPulse;
          color += edgePulse * vec3(0.12, 0.018, 0.01);
          float grain = hash21(gl_FragCoord.xy + floor(clock * 60.0)) - 0.5;
          color += grain * 0.012;
          color *= 0.58 + 0.42 * vignette;
          gl_FragColor = vec4(max(color, vec3(0.0)), 1.0);
        }
      `,
    });
    const screen = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.backgroundMaterial);
    screen.frustumCulled = false;
    screen.renderOrder = -100;
    this.root.add(screen);
  }

  private buildExceptionCores(): void {
    const colors = ['#db493b', '#e6b52e', '#316ac4', '#e8eadf', '#db493b'];
    const haloCanvas = document.createElement('canvas');
    haloCanvas.width = 128;
    haloCanvas.height = 128;
    const haloContext = haloCanvas.getContext('2d')!;
    const haloGradient = haloContext.createRadialGradient(64, 64, 0, 64, 64, 64);
    haloGradient.addColorStop(0, 'rgba(255,255,255,0.95)');
    haloGradient.addColorStop(0.32, 'rgba(255,255,255,0.4)');
    haloGradient.addColorStop(1, 'rgba(255,255,255,0)');
    haloContext.fillStyle = haloGradient;
    haloContext.fillRect(0, 0, 128, 128);
    this.exceptionHaloTexture = new THREE.CanvasTexture(haloCanvas);
    this.exceptionHaloTexture.colorSpace = THREE.SRGBColorSpace;
    this.addDisposer(() => this.exceptionHaloTexture.dispose());

    colors.forEach((color, index) => {
      const core = new THREE.Mesh(
        new THREE.IcosahedronGeometry(0.14, 1),
        new THREE.MeshBasicMaterial({ color, wireframe: true, transparent: true, opacity: 0.08, depthWrite: false }),
      );
      core.renderOrder = 0;
      this.exceptionCores.push(core);
      this.root.add(core);

      const halo = new THREE.Sprite(new THREE.SpriteMaterial({
        map: this.exceptionHaloTexture,
        color,
        transparent: true,
        opacity: 0,
        depthWrite: false,
        depthTest: false,
        blending: THREE.AdditiveBlending,
        toneMapped: false,
      }));
      halo.renderOrder = 2;
      this.exceptionHalos.push(halo);
      this.root.add(halo);

      const fragments = new THREE.InstancedMesh(
        new THREE.TetrahedronGeometry(0.045, 0),
        new THREE.MeshBasicMaterial({ color: '#ffffff', wireframe: true, transparent: true, opacity: 0, depthWrite: false }),
        FRAGMENTS_PER_CORE,
      );
      fragments.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      fragments.frustumCulled = false;
      fragments.renderOrder = 1;
      for (let fragment = 0; fragment < FRAGMENTS_PER_CORE; fragment++) {
        this.fragmentDummy.scale.setScalar(0);
        this.fragmentDummy.updateMatrix();
        fragments.setMatrixAt(fragment, this.fragmentDummy.matrix);
        fragments.setColorAt(fragment, new THREE.Color(color).offsetHSL(0, 0, (hash11(index * 19 + fragment) - 0.5) * 0.18));
      }
      if (fragments.instanceColor) fragments.instanceColor.needsUpdate = true;
      this.exceptionFragments.push(fragments);
      this.root.add(fragments);
    });
  }

  private buildTokenTape(): void {
    this.tokenCanvas = document.createElement('canvas');
    this.tokenCanvas.width = CONTEXT_COLUMNS * 16;
    this.tokenCanvas.height = CONTEXT_ROWS * 16;
    this.tokenTexture = new THREE.CanvasTexture(this.tokenCanvas);
    this.tokenTexture.colorSpace = THREE.SRGBColorSpace;
    this.tokenTexture.minFilter = THREE.LinearFilter;
    this.tokenTexture.magFilter = THREE.NearestFilter;
    this.tokenTexture.generateMipmaps = false;
    this.tokenBackplate = new THREE.Mesh(
      new THREE.BoxGeometry(1, 1, 0.08),
      new THREE.MeshStandardMaterial({ color: '#071014', metalness: 0.45, roughness: 0.52, transparent: true, opacity: 0.58 }),
    );
    this.tokenBackplate.position.z = -0.04;
    this.tokenPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(1, 1),
      new THREE.MeshBasicMaterial({ map: this.tokenTexture, transparent: true, toneMapped: false, depthTest: false, depthWrite: false }),
    );
    this.tokenPlane.position.z = 0.012;
    this.tokenPlane.renderOrder = 10;
    this.tokenTapeGroup.add(this.tokenBackplate, this.tokenPlane);
    this.root.add(this.tokenTapeGroup);
    this.layoutTokenTape();
    this.drawTokenTape(TOKENS.length, 0, 0, false);
  }

  private viewportWorld(distance = (this.camera as THREE.PerspectiveCamera).position.z): { width: number; height: number } {
    const camera = this.camera as THREE.PerspectiveCamera;
    const height = 2 * distance * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5));
    return { width: height * camera.aspect, height };
  }

  /** Map normalized screen fractions (0..1) to world coordinates on a plane at `z`. */
  private screenWorld(xFrac: number, yFrac: number, z: number): { x: number; y: number } {
    const camera = this.camera as THREE.PerspectiveCamera;
    const distance = Math.max(0.5, CAMERA_Z - z);
    const halfHeight = Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5)) * distance;
    const halfWidth = halfHeight * camera.aspect;
    return { x: (xFrac - 0.5) * 2 * halfWidth, y: (0.5 - yFrac) * 2 * halfHeight };
  }

  private layoutTokenTape(): void {
    if (!this.tokenPlane) return;
    const view = this.viewportWorld(CAMERA_Z);
    const width = view.width * 0.22;
    this.tokenBaseY = -view.height * 0.3;
    this.tokenBackplate.scale.set(width, width / 4, 1);
    this.tokenPlane.scale.set(width, width / 4, 1);
    this.tokenTapeGroup.position.set(view.width * 0.05, this.tokenBaseY, 0.1);
  }

  private updateExceptionCores(t: number, stage: string, pulse: number, motion: number, audio: AudioFrame): void {
    const timing = this.timing!;
    const activeError = stage.startsWith('ARG') ? Number(stage.slice(3)) - 1 : -1;
    const corrupting = t >= timing.nan;
    const restY = 0.285;
    this.exceptionCores.forEach((core, index) => {
      const captured = index < this.caught.length;
      const active = index === activeError;
      const age = t - timing.errors[index];
      const impact = age >= 0 && age < 0.72;
      const burst = impact && motion > 0 ? Math.sin(Math.PI * age / 0.72) : 0;
      const poison = corrupting && motion > 0 ? 0.5 + 0.5 * Math.sin(t * 9.3 + index * 1.7) : 0;
      const tremor = (burst + poison * 0.18) * motion;
      const startAt = timing.errors[index];
      const endAt = index + 1 < timing.errors.length ? timing.errors[index + 1] : timing.precision;
      const focusIn = motion > 0 ? smooth01((t - startAt) / 0.12) : (t >= startAt ? 1 : 0);
      const focusOut = activeError >= 0 && index !== activeError
        ? 0
        : motion > 0 ? smooth01((endAt + 0.24 - t) / 0.24) : (t < endAt ? 1 : 0);
      const armedFocus = stage === 'ARMED' && index === this.caught.length
        ? 0.8 + 0.08 * Math.sin(t * 1.6) * motion
        : 0;
      const focus = clamp01(Math.max(focusIn * focusOut, armedFocus));
      const orbitAngle = t * (0.38 + index * 0.035) + index * 1.71;
      const orbitRadius = (focus * 0.12 + (captured ? 0.03 : 0.012)) * motion;
      const slot = this.screenWorld(0.525 + (index - 2) * 0.036, restY, -2.4);
      const target = this.screenWorld(0.525, 0.355, -2.2);
      const x = slot.x + (target.x - slot.x) * focus + Math.cos(orbitAngle) * orbitRadius + Math.sin(t * 83 + index) * tremor * 0.012;
      const y = slot.y + (target.y - slot.y) * focus + Math.sin(orbitAngle * 1.31) * orbitRadius * 0.62 + Math.cos(t * 71 + index) * tremor * 0.008;
      core.position.set(x, y, -2.4 + focus * 0.2 + Math.sin(orbitAngle * 0.93) * orbitRadius * 2.4);
      const scale = (captured ? 0.82 : 0.5) + focus * 1.75 + pulse * 0.2 * motion + audio.bass * 0.22;
      core.scale.set(
        scale * (1 + tremor * 0.16),
        scale * (1 - tremor * 0.12),
        scale,
      );
      core.rotation.set(
        (motion > 0 ? t * 0.17 : 0) + index + tremor * 0.7,
        (motion > 0 ? t * 0.23 : 0) + index * 0.3,
        index * 0.7 + tremor * 0.5,
      );
      core.material.opacity = active
        ? 0.85
        : focus > 0 ? 0.5
          : captured ? (corrupting ? 0.14 : 0.2) : 0.09;

      const halo = this.exceptionHalos[index];
      halo.position.copy(core.position);
      const haloScale = 0.55 + scale * 0.9;
      halo.scale.set(haloScale, haloScale, 1);
      halo.material.opacity = clamp01(
        (active ? 0.36 : captured ? 0.09 : 0.05) + focus * 0.22 + pulse * 0.12 * motion + audio.onset * 0.08,
      );

      const fragments = this.exceptionFragments[index];
      fragments.material.opacity = captured ? (active ? 0.55 : corrupting ? 0.1 : 0.17) : 0;
      for (let fragment = 0; fragment < FRAGMENTS_PER_CORE; fragment++) {
        const seed = hash11(index * 31 + fragment * 7);
        const angle = fragment * 2.399963 + index * 0.71 + (motion > 0 ? t * 0.24 : 0);
        const inclination = Math.acos(2 * hash11(index * 47 + fragment * 11) - 1);
        const orbit = motion > 0 ? Math.sin(t * 0.7 + fragment * 1.9 + index) * 0.045 : 0;
        const radius = 0.1 + focus * 0.12 + (motion > 0 ? burst * (0.3 + seed * 0.36) : impact ? 0.22 : 0) + orbit + poison * 0.08;
        const shell = Math.sin(inclination) * radius;
        this.fragmentDummy.position.set(
          core.position.x + Math.cos(angle) * shell,
          core.position.y + Math.cos(inclination) * radius + (seed - 0.5) * 0.05,
          core.position.z + Math.sin(angle) * shell * 1.35,
        );
        const shardScale = captured ? (active ? 1.05 : 0.42) * (0.8 + seed * 0.5) : 0;
        this.fragmentDummy.scale.set(shardScale, shardScale * (0.7 + seed * 0.6), shardScale);
        this.fragmentDummy.rotation.set(
          angle + (motion > 0 ? t * (0.7 + seed) : 0),
          angle * 0.6 + (motion > 0 ? t * 0.9 : 0),
          fragment + (motion > 0 ? t * 0.4 : 0),
        );
        this.fragmentDummy.updateMatrix();
        fragments.setMatrixAt(fragment, this.fragmentDummy.matrix);
      }
      fragments.instanceMatrix.needsUpdate = true;
    });
  }

  private updateSpatialStage(t: number, stage: string, pulse: number, motion: number, audio: AudioFrame): void {
    const reducedMotion = this.ctx.reducedMotion;
    this.layoutSpatialStage();
    this.depthGrid.update(t, audio, reducedMotion);
    this.depthGrid.setOpacity(0.2 + pulse * 0.06 + audio.rms * 0.1);
    this.busOrbit.update(t, audio, reducedMotion);
    this.busOrbit.setOpacity(0.09 + pulse * 0.08 + audio.rms * 0.08);
    const activeConsole = stage.startsWith('ARG') ? (stage === 'ARG05' ? 1 : 0)
      : stage === 'CONTEXT' ? 3
        : stage === 'ARMED' ? -1
          : 2;
    this.spatialConsoles.forEach((console, index) => {
      const hoverX = Math.cos(t * 0.19 + console.phase) * 0.003 * motion;
      const parallax = Math.sin(t * 0.23 + console.phase) * 0.006 * motion;
      console.group.rotateX(hoverX);
      console.group.rotateY(parallax);
      console.frame.update(t, audio, reducedMotion);
      console.frame.setOpacity(index === activeConsole ? 0.62 : 0.3);
      console.panel.style.setProperty('--panel-x', `${(hoverX * 12).toFixed(3)}deg`);
      console.panel.style.setProperty('--panel-y', `${(parallax * 9).toFixed(3)}deg`);
    });
    this.updateStackDepth(t, stage, motion);
    this.updateBitDepth(t, stage, pulse, motion, audio);
    this.updateTokenFlow(t, motion, audio);
  }

  private updateStackDepth(t: number, stage: string, motion: number): void {
    const activeError = stage.startsWith('ARG') ? Number(stage.slice(3)) - 1 : -1;
    const shown = activeError >= 0 ? this.caught[activeError] : this.caught[this.caught.length - 1];
    if (!shown?.stack) {
      this.stackDepthGroup.visible = false;
      return;
    }
    this.stackDepthGroup.visible = true;
    const lines = shown.stack.split('\n').slice(1);
    const count = Math.min(STACK_FRAME_SLICES, lines.length);
    const reveal = motion > 0 ? smooth01((t - shown.at) / 1.4) : 1;
    this.stackFrames.material.opacity = activeError >= 0 ? 0.2 : 0.12;
    this.stackFrameEdges.material.opacity = activeError >= 0 ? 0.34 : 0.16;
    for (let index = 0; index < STACK_FRAME_SLICES; index++) {
      const sourceIndex = count > 1 ? Math.round(index * (lines.length - 1) / (count - 1)) : 0;
      const visible = index < count && reveal * lines.length > sourceIndex;
      const depth = count > 1 ? index / (count - 1) : 0;
      this.fragmentDummy.position.set(
        Math.sin(index * 1.73) * 0.012,
        0.34 - (index + 0.5) * 0.68 / Math.max(1, count),
        -0.08 - depth * 0.62,
      );
      this.fragmentDummy.rotation.set(0, (index % 2 ? 1 : -1) * 0.028, 0);
      this.fragmentDummy.scale.set(
        visible ? 0.94 : 0,
        visible ? 0.68 / Math.max(1, count) * 0.78 : 0,
        visible ? 0.055 + (1 - depth) * 0.025 : 0,
      );
      this.fragmentDummy.updateMatrix();
      this.stackFrames.setMatrixAt(index, this.fragmentDummy.matrix);
      this.stackFrameEdges.setMatrixAt(index, this.fragmentDummy.matrix);
      this.spatialColor.set(index % 3 === 0 ? '#e6b52e' : index % 3 === 1 ? '#6f9f91' : '#316ac4');
      this.stackFrames.setColorAt(index, this.spatialColor);
    }
    this.stackFrames.instanceMatrix.needsUpdate = true;
    this.stackFrameEdges.instanceMatrix.needsUpdate = true;
    if (this.stackFrames.instanceColor) this.stackFrames.instanceColor.needsUpdate = true;
  }

  private updateBitDepth(t: number, stage: string, pulse: number, motion: number, audio: AudioFrame): void {
    const timing = this.timing!;
    const hit = stage === 'PRECISION' ? timing.precision
      : stage === 'OVERFLOW' ? timing.overflow
        : stage === 'CONTEXT' ? timing.context
          : timing.nan;
    const age = Math.max(0, t - hit);
    const envelope = t >= hit ? Math.exp(-age * 1.7) : 0;
    const head = motion > 0 ? (age * 24 + (t >= timing.nan ? t * 4 : 0)) % 80 - 8 : 32;
    for (let index = 0; index < 64; index++) {
      const one = this.bitPattern[index] === '1';
      const travelling = motion > 0 ? Math.exp(-Math.pow(index - head, 2) * 0.055) * envelope : 0;
      const poison = t >= timing.nan && motion > 0
        ? (0.5 + 0.5 * Math.sin(t * 18 + index * 2.17)) * 0.16
        : 0;
      const energy = clamp01(travelling * (0.45 + pulse * 0.55) + poison + audio.treble * 0.12);
      this.fragmentDummy.position.set(-0.455 + index * 0.91 / 63, -0.36 + Math.sin(index * 0.7) * 0.002, 0.055 + energy * 0.04);
      this.fragmentDummy.rotation.set(0, 0, 0);
      this.fragmentDummy.scale.set(0.011, 0.024 + energy * 0.025, 0.022 + (one ? 0.07 : 0));
      this.fragmentDummy.updateMatrix();
      this.bitBlocks.setMatrixAt(index, this.fragmentDummy.matrix);
      this.spatialColor.set(index === 0 ? '#db493b' : index < 12 ? '#e6b52e' : '#316ac4');
      if (one) this.spatialColor.offsetHSL(0, 0, 0.18);
      this.bitBlocks.setColorAt(index, this.spatialColor);
    }
    this.bitBlocks.instanceMatrix.needsUpdate = true;
    if (this.bitBlocks.instanceColor) this.bitBlocks.instanceColor.needsUpdate = true;
  }

  private updateTokenFlow(t: number, motion: number, audio: AudioFrame): void {
    const state = this.contextState(t);
    const view = this.viewportWorld(CAMERA_Z);
    const dropped = Math.max(0, state.count - N_CTX);
    const speed = 1 + audio.mid * 0.9 + audio.onset * 0.6;
    for (let index = 0; index < TOKENS.length; index++) {
      const streamPosition = state.count - 1 - index;
      const visible = state.active && state.progress < 1 && streamPosition >= 0;
      const phase = motion > 0 ? fract(state.progress * 6 * speed + index / TOKENS.length) : 0.5;
      const arc = Math.sin(Math.PI * phase);
      const size = visible ? view.width * (0.0032 + audio.rms * 0.0012) * (0.55 + arc * 0.65) : 0;
      const lateral = (index / TOKENS.length - 0.5) * 0.28;
      this.fragmentDummy.position.set(
        view.width * (0.05 + lateral * (0.45 + phase * 0.55)) + Math.sin(t * 1.3 + index) * 0.02,
        this.tokenBaseY + view.height * 0.02 + arc * (0.05 + (index % 5) * 0.014) + phase * view.height * 0.05,
        0.55 - phase * 2.7 + Math.sin(index * 2.3) * 0.08,
      );
      this.fragmentDummy.rotation.set(t * 0.7 + index, t * 0.9 + index * 0.3, index * 0.4);
      this.fragmentDummy.scale.set(size, size * (0.75 + (index % 3) * 0.18), size);
      this.fragmentDummy.updateMatrix();
      this.tokenStream.setMatrixAt(index, this.fragmentDummy.matrix);
      const token = TOKENS[((streamPosition % TOKENS.length) + TOKENS.length) % TOKENS.length];
      this.tokenStream.setColorAt(index, this.spatialColor.set(PALETTE[token.id % PALETTE.length]));
    }
    for (let index = 0; index < TOKEN_CASCADE_COUNT; index++) {
      const visible = dropped > 0 && state.progress < 1;
      const position = Math.max(0, dropped - 1 - index);
      const phase = motion > 0 ? fract(state.progress * 8 + index * 0.137) : 0.18 + (index % 4) * 0.14;
      const size = visible ? view.width * 0.0035 * (1 - phase * 0.55) : 0;
      this.fragmentDummy.position.set(
        view.width * 0.035 - phase * view.width * 0.09,
        this.tokenBaseY + view.height * 0.05 - phase * view.height * 0.23,
        0.2 + Math.sin(Math.PI * phase) * 1.25,
      );
      this.fragmentDummy.rotation.set(phase * 5 + index, t * 1.1 + index, phase * 4);
      this.fragmentDummy.scale.set(size, size * 0.82, size * 1.15);
      this.fragmentDummy.updateMatrix();
      this.tokenCascade.setMatrixAt(index, this.fragmentDummy.matrix);
      const token = TOKENS[position % TOKENS.length];
      this.tokenCascade.setColorAt(index, this.spatialColor.set(PALETTE[token.id % PALETTE.length]));
    }
    this.tokenStream.instanceMatrix.needsUpdate = true;
    this.tokenCascade.instanceMatrix.needsUpdate = true;
    if (this.tokenStream.instanceColor) this.tokenStream.instanceColor.needsUpdate = true;
    if (this.tokenCascade.instanceColor) this.tokenCascade.instanceColor.needsUpdate = true;
  }

  private updateTokenTape(t: number, motion: number, audio: AudioFrame): void {
    if (!this.timing) return;
    const state = this.contextState(t);
    const exactFeed = state.progress * 10 * (1 + audio.treble * 0.7);
    const phase = fract(exactFeed);
    const sampledPhase = motion > 0 ? Math.floor(phase * 90) / 90 : phase;
    const drift = state.active && motion > 0 ? Math.sin(t * 2.1) * 0.006 : 0;
    this.tokenTapeGroup.position.y = this.tokenBaseY + drift;
    this.tokenTapeGroup.rotation.set(
      state.active ? Math.sin(t * 1.7) * 0.012 * motion : 0,
      state.active ? Math.sin(t * 1.3) * 0.035 * motion : 0,
      0,
    );
    this.tokenPlane.material.opacity = state.active ? (motion > 0 ? 0.76 + phase * 0.16 : 0.76) : 0.68;
    if (state.count === this.lastTokenCount && (!state.active || motion === 0 || sampledPhase === this.lastTokenPhase)) return;
    this.lastTokenCount = state.count;
    this.lastTokenPhase = sampledPhase;
    this.drawTokenTape(state.count, sampledPhase, motion, state.active && state.progress < 1);
  }

  private drawTokenTape(count: number, phase: number, motion: number, active: boolean): void {
    const context = this.tokenCanvas.getContext('2d');
    if (!context) return;
    const cell = 16;
    context.clearRect(0, 0, this.tokenCanvas.width, this.tokenCanvas.height);
    const firstStreamPosition = Math.max(0, count - N_CTX);
    const visibleCount = Math.min(count, N_CTX);

    for (let slot = 0; slot < N_CTX; slot++) {
      const column = slot % CONTEXT_COLUMNS;
      const row = Math.floor(slot / CONTEXT_COLUMNS);
      const x = column * cell;
      const y = row * cell;
      if (slot < visibleCount) {
        const token = TOKENS[(firstStreamPosition + slot) % TOKENS.length];
        const arriving = active && slot === visibleCount - 1 && motion > 0;
        const arrivalScale = arriving ? 0.58 + (1 - phase) * 0.42 : 1;
        const inset = (cell - (cell - 4) * arrivalScale) * 0.5;
        context.fillStyle = PALETTE[token.id % PALETTE.length];
        context.globalAlpha = arriving ? 0.5 + (1 - phase) * 0.38 : 0.88;
        context.fillRect(x + inset, y + inset, cell - 4 - inset * 2, cell - 4 - inset * 2);
        context.globalAlpha = 1;
        if (slot === visibleCount - 1) {
          context.strokeStyle = '#e3ffe9';
          context.lineWidth = 2;
          context.strokeRect(x + 1, y + 1, cell - 2, cell - 2);
        }
        if (count > N_CTX && slot === 0) {
          context.fillStyle = '#ff315b';
          context.fillRect(x + 2, y + 2, cell - 4, 3);
        }
      } else {
        context.strokeStyle = '#173038';
        context.lineWidth = 1;
        context.strokeRect(x + 2.5, y + 2.5, cell - 5, cell - 5);
      }
    }

    if (count > N_CTX && motion > 0) {
      for (let ghost = 0; ghost < 3; ghost++) {
        const ghostPhase = clamp01(phase + ghost * 0.18);
        const position = Math.max(0, count - N_CTX - 1 - ghost);
        const token = TOKENS[position % TOKENS.length];
        const size = cell * (0.9 - ghostPhase * 0.25);
        const x = cell * 1.5 - ghostPhase * cell * (2.4 + ghost * 0.3);
        const y = cell * 1.5 - ghostPhase * cell * (0.8 + ghost * 0.2);
        context.globalAlpha = (1 - ghostPhase) * (1 - ghostPhase) * 0.62;
        context.fillStyle = PALETTE[token.id % PALETTE.length];
        context.fillRect(x - size * 0.5, y - size * 0.5, size, size);
        context.globalAlpha = (1 - ghostPhase) * 0.8;
        context.strokeStyle = '#ff668d';
        context.lineWidth = 1;
        context.strokeRect(x - size * 0.5, y - size * 0.5, size, size);
      }
    }
    context.globalAlpha = 1;
    this.tokenTexture.needsUpdate = true;
  }

  override dispose(): void {
    this.exceptionFragments.forEach(fragments => fragments.dispose());
    this.exceptionFragments.length = 0;
    this.exceptionCores.length = 0;
    this.exceptionHalos.length = 0;
    this.spatialConsoles.length = 0;
    this.terminalPanels.length = 0;
    this.errorRows.length = 0;
    this.errorNameEls.length = 0;
    this.errorMessageEls.length = 0;
    this.ieeeRows.length = 0;
    this.contextGhosts.length = 0;
    this.contextGhostSignatures.length = 0;
    this.stackLines.length = 0;
    this.stackLineOffsets.length = 0;
    this.bitCells.length = 0;
    this.nibbleCells.length = 0;
    this.caught = [];
    super.dispose();
  }

  private calculateIEEE(): IEEEResults {
    const sum = 0.1 + 0.2;
    const overflow = Number.MAX_VALUE * 2;
    const nan = overflow - overflow;
    const view = new DataView(new ArrayBuffer(8));
    view.setFloat64(0, nan, false);
    return {
      sum,
      delta: sum - 0.3,
      sumHex: float64Hex(sum),
      maxHex: float64Hex(Number.MAX_VALUE),
      overflow,
      overflowHex: float64Hex(overflow),
      nan,
      nanHex: float64Hex(nan),
      nanHigh: view.getUint32(0, false),
      nanLow: view.getUint32(4, false),
    };
  }
}

export const s10: SceneModule = {
  id: 'S10',
  title: 'ILLEGAL ARGUMENTS',
  create: () => new IllegalArgumentsScene(),
};

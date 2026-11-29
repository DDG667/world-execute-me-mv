import * as THREE from 'three';
import { BaseScene, circlePoints, line } from './BaseScene';
import type { SceneContext, SceneModule } from '../core/types';
import type { Cues, LyricCue } from '../timeline/types';
import eggplantData from '../data/eggplant-nutrients.json';
import lycopeneData from '../data/lycopene-spectrum.json';
import { clamp, easeOut, mulberry32, pulse, smooth } from '../core/math';
import { ParticleField } from './MotionKit';
import { DepthGrid, HoloFrame, OrbitalRig } from './DepthKit';

const TAU = Math.PI * 2;
const INK = '#070910';
const PAPER = '#f1e8d3';
const MUTED = '#9ca9b7';
const RED = '#e45142';
const GOLD = '#edc76a';
const CYAN = '#71d7e8';
const VIOLET = '#8f68d8';
const SHOT_LINES = [33, 35, 37, 39] as const;
const setText = (element: Element, text: string) => {
  if (element.textContent !== text) element.textContent = text;
};
type ShotLine = typeof SHOT_LINES[number];
type KeywordLine = 34 | 36 | 38 | 40;

interface CueWindow { start: number; end: number }
interface Timing {
  section: CueWindow;
  lines: Record<ShotLine | KeywordLine, CueWindow>;
  keywords: Record<KeywordLine, CueWindow>;
}

interface WorldLabel {
  el: HTMLElement;
  shot?: ShotLine;
  x: number;
  y: number;
  z?: number;
  object?: THREE.Object3D;
  local?: THREE.Vector3;
  screen?: { x: number; y: number };
  anchor: 'left' | 'center' | 'right';
  gate?: (t: number, timing: Timing) => number;
}

interface RevealStrip {
  mesh: THREE.Mesh;
  edges: THREE.Line[];
  curve: THREE.CubicBezierCurve3;
  width: number;
  color: THREE.ColorRepresentation;
  segments: number;
  delay: number;
  duration: number;
  start: number;
  opacity: number;
}

interface FlowBranch {
  curve: THREE.CatmullRomCurve3;
  line: THREE.Line;
  head: THREE.Mesh;
  start: number;
  phase: number;
}

interface ProofArc {
  line: THREE.Line;
  curve: THREE.CatmullRomCurve3;
  head: THREE.Mesh;
  segments: number;
  delay: number;
  uniqueness: boolean;
}

interface MicroTransport {
  curve: THREE.CatmullRomCurve3;
  rail: THREE.Line;
  carrier: THREE.Mesh;
  gate: THREE.Line;
  target: THREE.Mesh;
  start: number;
  period: number;
  phase: number;
}

interface LycopeneBond {
  carbonA: THREE.Mesh;
  carbonB: THREE.Mesh;
  rails: THREE.Line[];
  electron: THREE.Mesh;
  index: number;
}

interface CatAmplitudePacket {
  curve: THREE.CubicBezierCurve3;
  rail: THREE.Line;
  packet: THREE.Mesh;
  start: number;
  period: number;
  phase: number;
}

interface ProofScopePulse {
  halo: THREE.Line;
  start: number;
}

interface PeakMarker {
  dot: THREE.Mesh;
  ring: THREE.Line;
  guide: THREE.Line;
  arrival: number;
  wavelength: number;
}

interface MolecularPhoton {
  curve: THREE.CubicBezierCurve3;
  rail: THREE.Line;
  photon: THREE.Mesh;
  flash: THREE.Mesh;
  site: THREE.Object3D;
  start: number;
  period: number;
  phase: number;
}

interface ProofRail {
  curve: THREE.CatmullRomCurve3;
  line: THREE.Line;
  packet: THREE.Mesh;
  head: THREE.Mesh;
  start: number;
  duration: number;
}

interface FadeMaterial {
  material: THREE.Material & { opacity: number; transparent: boolean; depthWrite: boolean };
  opacity: number;
  transparent: boolean;
  depthWrite: boolean;
  gate?: (t: number) => number;
}

interface RevealStage {
  object: THREE.Object3D;
  start: number;
  duration: number;
  scaleFrom: number;
  rotationFrom: number;
  lift: number;
  baseScale: number;
  baseY: number;
  baseRotationZ: number;
  fade: boolean;
}

const FLOW_COLORS: Record<number, string> = {
  1051: '#65b9dc',
  1003: RED,
  1004: GOLD,
  1007: '#9aa4ad',
  1005: VIOLET,
};
const PROOF_PLANE = new THREE.Euler(0.28, -0.24, 0);
const LYCOPENE_BOND_OFFSET = new THREE.Vector3(0, 0.009, 0.002);

function cueFor(cues: Cues, lineNumber: number): LyricCue {
  const cue = cues.lyrics.find(c => c.line === lineNumber);
  if (!cue) throw new Error(`S06 requires lyric cue L${lineNumber}.`);
  return cue;
}

function keywordFor(cue: LyricCue, keyword: string): CueWindow {
  const hit = cue.keywords.find(k => k.text.toLocaleUpperCase() === keyword.toLocaleUpperCase());
  if (!hit) throw new Error(`S06 requires the ${keyword} keyword on L${cue.line}.`);
  return { start: hit.start, end: hit.end };
}

function resolveTiming(cues: Cues): Timing {
  const section = cues.sections.find(s => s.id === 'S06');
  if (!section) throw new Error('S06 requires an S06 section cue.');
  const lines = {} as Timing['lines'];
  for (const n of [33, 34, 35, 36, 37, 38, 39, 40] as const) {
    const cue = cueFor(cues, n);
    lines[n] = { start: cue.start, end: cue.end };
  }
  return {
    section: { start: section.start, end: section.end },
    lines,
    keywords: {
      34: keywordFor(cueFor(cues, 34), 'NUTRIENTS'),
      36: keywordFor(cueFor(cues, 36), 'ANTIOXIDANTS'),
      38: keywordFor(cueFor(cues, 38), 'ENJOYMENT'),
      40: keywordFor(cueFor(cues, 40), 'EXISTENCE'),
    },
  };
}

function asymmetricGaussian(wavelength: number, center: number, left: number, right: number) {
  const sigma = wavelength < center ? left : right;
  return Math.exp(-0.5 * Math.pow((wavelength - center) / sigma, 2));
}

/** Wyman–Sloan–Shirley analytic fits to the CIE 1931 2° color-matching functions. */
function cieXYZ(wavelength: number): [number, number, number] {
  const x = 1.056 * asymmetricGaussian(wavelength, 599.8, 37.9, 31.0)
    + 0.362 * asymmetricGaussian(wavelength, 442.0, 16.0, 26.7)
    - 0.065 * asymmetricGaussian(wavelength, 501.1, 20.4, 26.2);
  const y = 0.821 * asymmetricGaussian(wavelength, 568.8, 46.9, 40.5)
    + 0.286 * asymmetricGaussian(wavelength, 530.9, 16.3, 31.1);
  const z = 1.217 * asymmetricGaussian(wavelength, 437.0, 11.8, 36.0)
    + 0.681 * asymmetricGaussian(wavelength, 459.0, 26.0, 13.8);
  return [x, y, z];
}

function wavelengthColor(wavelength: number): THREE.Color {
  const [x, y, z] = cieXYZ(wavelength);
  let r = 3.2406 * x - 1.5372 * y - 0.4986 * z;
  let g = -0.9689 * x + 1.8758 * y + 0.0415 * z;
  let b = 0.0557 * x - 0.2040 * y + 1.0570 * z;
  const peak = Math.max(r, g, b, 0.0001);
  r = Math.max(0, r / peak);
  g = Math.max(0, g / peak);
  b = Math.max(0, b / peak);
  const floor = 0.16;
  r = floor + (1 - floor) * r;
  g = floor + (1 - floor) * g;
  b = floor + (1 - floor) * b;
  return new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace);
}

function cubicPoint(a: THREE.Vector3, b: THREE.Vector3, c: THREE.Vector3, d: THREE.Vector3, u: number) {
  const v = 1 - u;
  return new THREE.Vector3(
    v * v * v * a.x + 3 * v * v * u * b.x + 3 * v * u * u * c.x + u * u * u * d.x,
    v * v * v * a.y + 3 * v * v * u * b.y + 3 * v * u * u * c.y + u * u * u * d.y,
    v * v * v * a.z + 3 * v * v * u * b.z + 3 * v * u * u * c.z + u * u * u * d.z,
  );
}

function modulo01(value: number) {
  return ((value % 1) + 1) % 1;
}

/** A deterministic pulse that repeats on a fixed period without accumulating state. */
function cyclicPulse(t: number, start: number, period: number, offset: number, width: number) {
  if (t < start) return 0;
  const phase = modulo01((t - start) / period) * period;
  const distance = Math.abs(phase - offset);
  const wrapped = Math.min(distance, period - distance);
  return Math.exp(-Math.pow(wrapped / width, 2));
}

function styleCallout(
  el: HTMLElement,
  color: string = PAPER,
  size = 'clamp(8px, 0.64vw, 13px)',
  maxWidth = '30%',
) {
  el.style.color = color;
  el.style.fontSize = size;
  el.style.letterSpacing = '0.045em';
  el.style.lineHeight = '1.42';
  el.style.maxWidth = maxWidth;
  el.style.textTransform = 'none';
  el.style.padding = '0.16em 0.34em';
  el.style.background = 'rgba(7, 9, 16, 0.62)';
  el.style.borderRadius = '2px';
  el.style.textShadow = '0 1px 8px #000';
  return el;
}

function shotMotionEnvelope(t: number, start: number) {
  // Keep the shot alive through the handoff instead of parking the camera for the final half second.
  return smooth((t - start) / 0.52);
}

function absorbanceAt(wavelength: number) {
  const points = lycopeneData.points;
  if (wavelength <= points[0].wavelength) return points[0].absorbance;
  for (let i = 1; i < points.length; i++) {
    const right = points[i];
    if (wavelength <= right.wavelength) {
      const left = points[i - 1];
      const u = (wavelength - left.wavelength) / (right.wavelength - left.wavelength);
      return left.absorbance + (right.absorbance - left.absorbance) * u;
    }
  }
  return points[points.length - 1].absorbance;
}

function arcPoints(radius: number, start: number, span: number, segments = 64, orientation?: THREE.Euler) {
  return Array.from({ length: segments + 1 }, (_, i) => {
    const angle = start + span * i / segments;
    const point = new THREE.Vector3(Math.cos(angle) * radius, Math.sin(angle) * radius, 0.025);
    return orientation ? point.applyEuler(orientation) : point;
  });
}

function makeOrganicBumpTexture(seed: number) {
  const size = 128;
  const pixels = new Uint8Array(size * size * 4);
  const random = mulberry32(seed);
  for (let i = 0; i < size * size; i++) {
    const pore = random();
    const value = pore > 0.94 ? 132 + random() * 28 : 204 + random() * 34;
    pixels[i * 4] = value;
    pixels[i * 4 + 1] = value;
    pixels[i * 4 + 2] = value;
    pixels[i * 4 + 3] = 255;
  }
  const texture = new THREE.DataTexture(pixels, size, size, THREE.RGBAFormat);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(3, 2);
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.needsUpdate = true;
  return texture;
}

function makeGlowMaterial(opacity = 0.85) {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uOpacity: { value: opacity },
      uPixelRatio: { value: 1 },
    },
    vertexShader: `
      attribute vec3 aColor;
      attribute float aAlpha;
      attribute float aSize;
      uniform float uPixelRatio;
      varying vec3 vColor;
      varying float vAlpha;
      void main() {
        vColor = aColor;
        vAlpha = aAlpha;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mv;
        gl_PointSize = clamp(aSize * uPixelRatio * (10.0 / max(2.0, -mv.z)), 1.5, 9.0);
      }
    `,
    fragmentShader: `
      uniform float uOpacity;
      varying vec3 vColor;
      varying float vAlpha;
      void main() {
        float d = length(gl_PointCoord - 0.5) * 2.0;
        if (d > 1.0) discard;
        float glow = pow(max(0.0, 1.0 - d), 1.8);
        vec3 color = mix(vColor, vec3(1.0), pow(max(0.0, 1.0 - d), 8.0) * 0.55);
        gl_FragColor = vec4(color, glow * vAlpha * uOpacity);
      }
    `,
  });
}

function makeRibbon(
  source: THREE.Vector3,
  target: THREE.Vector3,
  width: number,
  color: THREE.ColorRepresentation,
  segments = 96,
  depth = 0.12,
  opacity = 0.62,
) {
  const distance = target.x - source.x;
  const a = source.clone();
  const b = source.clone().add(new THREE.Vector3(distance * 0.46, 0, depth * 0.55));
  const c = target.clone().add(new THREE.Vector3(-distance * 0.46, 0, depth * 0.55));
  const d = target.clone();
  const curve = new THREE.CubicBezierCurve3(a, b, c, d);
  const positions: number[] = [];
  const indices: number[] = [];
  const upper: THREE.Vector3[] = [];
  const lower: THREE.Vector3[] = [];
  for (let i = 0; i <= segments; i++) {
    const u = i / segments;
    const p = cubicPoint(a, b, c, d, u);
    const ahead = cubicPoint(a, b, c, d, Math.min(1, u + 0.001));
    const behind = cubicPoint(a, b, c, d, Math.max(0, u - 0.001));
    const tangent = ahead.sub(behind).normalize();
    const normal = new THREE.Vector3(-tangent.y, tangent.x, 0).normalize();
    normal.applyAxisAngle(tangent, Math.sin(u * Math.PI) * 0.16).multiplyScalar(width / 2);
    const top = p.clone().add(normal);
    const bottom = p.clone().sub(normal);
    upper.push(top);
    lower.push(bottom);
    positions.push(top.x, top.y, top.z, bottom.x, bottom.y, bottom.z);
    if (i < segments) {
      const k = i * 2;
      indices.push(k, k + 1, k + 2, k + 1, k + 3, k + 2);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
    color, transparent: true, opacity, side: THREE.DoubleSide, depthWrite: false,
  }));
  const edges = [
    new THREE.Line(new THREE.BufferGeometry().setFromPoints(upper), new THREE.LineBasicMaterial({ color, transparent: true, opacity: Math.min(0.9, opacity * 1.0 + 0.10) })),
    new THREE.Line(new THREE.BufferGeometry().setFromPoints(lower), new THREE.LineBasicMaterial({ color, transparent: true, opacity: opacity * 0.55 })),
  ];
  return { mesh, edges, curve };
}

const FLOW_PARTICLES_PER_RIBBON = 20;

class RibbonParticleField {
  readonly points: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private readonly geometry = new THREE.BufferGeometry();
  private readonly material = makeGlowMaterial(0.92);
  private readonly positions: Float32Array;
  private readonly alphas: Float32Array;
  private readonly phases: Float32Array;
  private readonly lanes: Float32Array;
  private readonly speeds: Float32Array;
  private readonly ribbons: RevealStrip[];
  private readonly point = new THREE.Vector3();
  private readonly tangent = new THREE.Vector3();
  private readonly normal = new THREE.Vector3();
  private readonly binormal = new THREE.Vector3();

  constructor(group: THREE.Group, ribbons: RevealStrip[]) {
    this.ribbons = [...ribbons];
    const count = this.ribbons.length * FLOW_PARTICLES_PER_RIBBON;
    this.positions = new Float32Array(count * 3);
    this.alphas = new Float32Array(count);
    this.phases = new Float32Array(count);
    this.lanes = new Float32Array(count);
    this.speeds = new Float32Array(count);
    const colors = new Float32Array(count * 3);
    const sizes = new Float32Array(count);
    const random = mulberry32(0x560617);
    this.ribbons.forEach((ribbon, ribbonIndex) => {
      const color = new THREE.Color(ribbon.color);
      for (let i = 0; i < FLOW_PARTICLES_PER_RIBBON; i++) {
        const index = ribbonIndex * FLOW_PARTICLES_PER_RIBBON + i;
        this.phases[index] = random();
        this.lanes[index] = random() * 2 - 1;
        this.speeds[index] = 0.11 + random() * 0.08;
        sizes[index] = 3.4 + random() * 2.6;
        colors[index * 3] = color.r;
        colors[index * 3 + 1] = color.g;
        colors[index * 3 + 2] = color.b;
      }
    });
    this.geometry.setAttribute('position', new THREE.BufferAttribute(this.positions, 3).setUsage(THREE.DynamicDrawUsage));
    this.geometry.setAttribute('aAlpha', new THREE.BufferAttribute(this.alphas, 1).setUsage(THREE.DynamicDrawUsage));
    this.geometry.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
    this.geometry.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));
    this.points = new THREE.Points(this.geometry, this.material);
    this.points.frustumCulled = false;
    group.add(this.points);
  }

  update(t: number, reducedMotion: boolean, pixelRatio: number, shotAlpha: number) {
    this.material.uniforms.uPixelRatio.value = pixelRatio;
    this.ribbons.forEach((ribbon, ribbonIndex) => {
      const local = Math.max(0, t - ribbon.start - ribbon.delay);
      const reveal = smooth(local / ribbon.duration);
      for (let i = 0; i < FLOW_PARTICLES_PER_RIBBON; i++) {
        const index = ribbonIndex * FLOW_PARTICLES_PER_RIBBON + i;
        const travel = reducedMotion ? 0 : local * this.speeds[index];
        const u = modulo01(this.phases[index] + travel);
        ribbon.curve.getPoint(u, this.point);
        ribbon.curve.getTangent(u, this.tangent);
        this.normal.set(-this.tangent.y, this.tangent.x, 0).normalize();
        this.binormal.crossVectors(this.tangent, this.normal).normalize();
        const lane = this.lanes[index] * ribbon.width * 0.34;
        const depthLane = this.lanes[index] * ribbon.width * 0.22;
        const drift = reducedMotion ? 0 : Math.sin(local * 1.7 + this.phases[index] * TAU) * 0.012;
        this.positions[index * 3] = this.point.x + this.normal.x * lane + this.binormal.x * (depthLane + drift);
        this.positions[index * 3 + 1] = this.point.y + this.normal.y * lane + this.binormal.y * (depthLane + drift);
        this.positions[index * 3 + 2] = this.point.z + this.normal.z * lane + this.binormal.z * (depthLane + drift) + 0.035;
        const revealed = clamp((reveal - u) * 11, 0, 1);
        this.alphas[index] = shotAlpha * revealed * smooth(reveal * 8) * (0.58 + 0.42 * Math.sin(Math.PI * u));
      }
    });
    (this.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    (this.geometry.getAttribute('aAlpha') as THREE.BufferAttribute).needsUpdate = true;
  }

  dispose() {
    this.points.removeFromParent();
    this.geometry.dispose();
    this.material.dispose();
  }
}

function setDrawRange(object: THREE.Object3D, count: number) {
  const drawable = object as THREE.Mesh;
  if (drawable.geometry?.index) drawable.geometry.setDrawRange(0, count);
  else drawable.geometry?.setDrawRange(0, count);
}

function leafGeometry(length = 0.34, width = 0.11) {
  const shape = new THREE.Shape();
  shape.moveTo(0, 0);
  shape.bezierCurveTo(width * 0.9, length * 0.22, width, length * 0.72, 0, length);
  shape.bezierCurveTo(-width, length * 0.72, -width * 0.9, length * 0.22, 0, 0);
  return new THREE.ShapeGeometry(shape, 16);
}

function addCalyx(group: THREE.Group, y: number, scale = 1) {
  const calyx = new THREE.Group();
  const material = new THREE.MeshStandardMaterial({ color: '#52764b', roughness: 0.82, side: THREE.DoubleSide });
  for (let i = 0; i < 5; i++) {
    const leaf = new THREE.Mesh(leafGeometry(0.34 * scale, 0.105 * scale), material);
    leaf.rotation.z = i * TAU / 5 + Math.PI / 5;
    leaf.rotation.x = -0.18;
    leaf.position.z = 0.015;
    leaf.add(line([
      new THREE.Vector3(0, 0.01, 0.004),
      new THREE.Vector3(0.008, 0.34 * scale * 0.48, 0.004),
      new THREE.Vector3(0, 0.34 * scale * 0.90, 0.004),
    ], '#86a375', 0.42));
    calyx.add(leaf);
  }
  calyx.position.y = y;
  group.add(calyx);
  return calyx;
}

function addStem(group: THREE.Group, start: THREE.Vector3, color = '#52764b') {
  const curve = new THREE.CatmullRomCurve3([
    start,
    start.clone().add(new THREE.Vector3(0.025, 0.16, 0.01)),
    start.clone().add(new THREE.Vector3(0.11, 0.28, 0.02)),
  ]);
  const stem = new THREE.Mesh(
    new THREE.TubeGeometry(curve, 24, 0.035, 10, false),
    new THREE.MeshPhysicalMaterial({ color, roughness: 0.72, clearcoat: 0.12, clearcoatRoughness: 0.6 }),
  );
  group.add(stem);
}

class S06PointsScene extends BaseScene {
  id = 'S06';
  title = 'EVERYTHING IS A POINT';

  private timing!: Timing;
  private aspect = 16 / 9;
  private viewHalfWidth = 2.38;
  private viewHalfHeight = 1;
  private shots = new Map<ShotLine, THREE.Group>();
  private fadeMaterials = new Map<ShotLine, FadeMaterial[]>();
  private revealStages: RevealStage[] = [];
  private revealGates = new WeakMap<THREE.Object3D, (t: number) => number>();
  private worldLabels: WorldLabel[] = [];
  private ribbons: RevealStrip[] = [];
  private ambientParticles!: ParticleField;
  private deepDust!: ParticleField;
  private depthRings!: THREE.Group;
  private sankeyStage!: THREE.Group;
  private sankeyStart = 0;
  private nutrientFlow!: RibbonParticleField;
  private nutrientBranches: FlowBranch[] = [];
  private depthGrid!: DepthGrid;
  private spectrumFrame!: HoloFrame;
  private proofOrbits!: OrbitalRig;
  private cameraDrift = new THREE.Vector2();
  private cameraZoom = 1;
  private readonly labelAnchor = new THREE.Vector3();
  private readonly projectionAnchor = new THREE.Vector3();
  private heading!: HTMLElement;
  private deck!: HTMLElement;
  private folio!: HTMLElement;
  private headingEcho!: HTMLElement;
  private deckEcho!: HTMLElement;
  private folioEcho!: HTMLElement;
  private transitionSweep!: HTMLElement;
  private eggplant!: THREE.Group;
  private eggplantMaterial!: THREE.MeshPhysicalMaterial;
  private eggplantBump!: THREE.DataTexture;
  private eggplantGlints!: THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial>;
  private eggplantMicro!: THREE.Group;
  private microNodes: { object: THREE.Object3D; phase: number; baseScale: number }[] = [];
  private microTransports: MicroTransport[] = [];
  private microTransportEnergy = new Float32Array(0);
  private microCalloutLeaders: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>[] = [];
  private microFadeMaterials: { material: FadeMaterial['material']; opacity: number; transparent: boolean; depthWrite: boolean }[] = [];
  private microCells: { group: THREE.Group; wall: THREE.LineLoop; vacuole: THREE.Mesh; phase: number }[] = [];
  private nutrientSourceFill!: THREE.Mesh;
  private massLedger!: HTMLElement;
  private massLedgerValues: HTMLElement[] = [];
  private massLedgerTotal!: HTMLElement;
  private massLedgerFlows: { value: number; start: number; color: string }[] = [];
  private tomato!: THREE.Group;
  private tomatoMaterial!: THREE.MeshPhysicalMaterial;
  private tomatoBump!: THREE.DataTexture;
  private spectrumObjects: THREE.Object3D[] = [];
  private spectrumBands: THREE.Mesh<THREE.BoxGeometry, THREE.MeshBasicMaterial>[] = [];
  private spectrumSegments = 0;
  private spectrumPrism!: THREE.Group;
  private spectrumRays!: THREE.LineSegments;
  private spectrumRayCount = 0;
  private spectrumRayPulses!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private spectrumRayPulsePositions!: Float32Array;
  private spectrumScan!: THREE.Line;
  private spectrumScanDot!: THREE.Mesh;
  private spectrumTrail!: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private spectrumTrailPositions!: Float32Array;
  private spectrumTrailColors!: Float32Array;
  private spectrumReadout!: HTMLElement;
  private spectrumReadoutKey = '';
  private peakMarkers: PeakMarker[] = [];
  private lycopeneChain!: THREE.Group;
  private lycopenePhotons: MolecularPhoton[] = [];
  private lycopeneImpacts = new Float32Array(0);
  private lycopeneBonds: LycopeneBond[] = [];
  private lycopeneCarbons: THREE.Mesh[] = [];
  private lycopeneCarbonBase: THREE.Vector3[] = [];
  private catAlive!: THREE.Group;
  private catDead!: THREE.Group;
  private catAliveMaterial!: THREE.MeshPhysicalMaterial;
  private catDeadMaterial!: THREE.MeshBasicMaterial;
  private catAliveOutlineMaterial!: THREE.LineBasicMaterial;
  private catDeadOutlineMaterial!: THREE.LineBasicMaterial;
  private catTailAlive!: THREE.Group;
  private catTailDead!: THREE.Group;
  private catEars: THREE.Group[] = [];
  private catBell!: THREE.Mesh;
  private catHead!: THREE.Group;
  private catEyes: THREE.Group[] = [];
  private catPupils: THREE.Mesh[] = [];
  private catEyelids: THREE.Mesh[] = [];
  private catWhiskers!: THREE.Group;
  private catPaws: THREE.Group[] = [];
  private catBreathHalo!: THREE.LineLoop;
  private catChamberShell!: THREE.Group;
  private catChamberFrames: THREE.LineSegments[] = [];
  private catChamberRings!: THREE.Group;
  private catChamberScan!: THREE.LineLoop;
  private catChamberScanGlow!: THREE.Mesh;
  private catInterference!: THREE.ShaderMaterial;
  private catInterferenceMesh!: THREE.Mesh;
  private catWave!: THREE.Line;
  private catWavePositions!: Float32Array;
  private catTracers!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private catTracerPositions!: Float32Array;
  private catProbability!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private catProbabilityBase!: Float32Array;
  private catProbabilityPositions!: Float32Array;
  private catProbabilityAlphas!: Float32Array;
  private catProbabilityWeights!: Float32Array;
  private catProbabilityPhases!: Float32Array;
  private catProbabilityRadii!: Float32Array;
  private catProbabilityShells: THREE.Mesh[] = [];
  private catPhaseWaves: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>[] = [];
  private catPhasePositions: Float32Array[] = [];
  private catAmplitudePackets: CatAmplitudePacket[] = [];
  private catBlochGrid!: THREE.Group;
  private catBlochPhaseRing!: THREE.Group;
  private catBlochPhaseBead!: THREE.Mesh;
  private catBlochTip!: THREE.Mesh;
  private catPhaseLabel!: HTMLElement;
  private catPhaseReadoutKey = '';
  private blochVector!: THREE.Group;
  private probabilityFills: THREE.Mesh[] = [];
  private proofFrame!: THREE.Group;
  private proofBoard!: THREE.Group;
  private proofRails: ProofRail[] = [];
  private proofCandidateNodes: THREE.Mesh[] = [];
  private proofQedLine!: THREE.Line;
  private proofQedNode!: THREE.Mesh;
  private proofWitness!: THREE.Group;
  private proofArcs: ProofArc[] = [];
  private proofScope!: THREE.Line;
  private proofScopeCurve!: THREE.CatmullRomCurve3;
  private proofScopeHead!: THREE.Mesh;
  private proofScopePulses: ProofScopePulse[] = [];
  private proofQedHalo!: THREE.Line;
  private proofConstruction!: THREE.Line;
  private proofConstructionNode!: THREE.Mesh;
  private proofCandidate!: THREE.Mesh;
  private proofCandidatePath!: THREE.QuadraticBezierCurve3;
  private proofCandidateLabel!: HTMLElement;
  private proofEvidence!: THREE.Line;
  private proofEvidenceCurve!: THREE.QuadraticBezierCurve3;
  private proofEvidenceDot!: THREE.Mesh;
  private qed!: HTMLElement;
  private proofConclusion!: HTMLElement;

  constructor() {
    super(false);
  }

  init(ctx: SceneContext): void {
    super.init(ctx);
    this.timing = resolveTiming(ctx.cues);
    const line34 = ctx.cues.lyrics.find(line => line.line === 34);
    if (line34) {
      const giveIndex = Math.max(0, line34.text.toLowerCase().indexOf('give'));
      const giveEnd = (giveIndex + 4) / Math.max(1, line34.text.length);
      this.sankeyStart = line34.start + giveEnd * (line34.end - line34.start) + 0.02;
    } else {
      this.sankeyStart = this.timing.lines[34].start + 0.45;
    }
    this.scene.background = new THREE.Color(INK);
    if (this.camera instanceof THREE.OrthographicCamera) {
      this.camera.position.set(0, 0, 10);
      this.camera.lookAt(0, 0, 0);
    }
    this.buildChrome();
    this.buildBackdrop();
    this.ambientParticles = new ParticleField(this.scene, {
      count: 160,
      color: '#8298bd',
      size: 0.038,
      bounds: new THREE.Vector3(4.6, 2.5, 2.2),
      speed: 0.12,
      opacity: 0.18,
      seed: 0x560606,
    });
    for (const shot of SHOT_LINES) {
      const group = new THREE.Group();
      group.name = `S06-L${shot}`;
      this.shots.set(shot, group);
      this.root.add(group);
    }
    this.buildEggplantSankey();
    this.buildLycopene();
    this.buildQuantumCat();
    this.buildExistenceProof();
    this.collectFadeMaterials();
    this.resize(ctx.width, ctx.height);
  }

  private buildChrome() {
    const style = document.createElement('style');
    style.textContent = `
      .scene-S06 .equation{position:absolute;width:max-content;max-width:92%;line-height:1.12}
      .scene-S06 .equation .katex-display{margin:0}
      .scene-S06 .equation .katex{font-size:1em}
      .scene-S06 .s6-balance{font-size:clamp(18px,1.55vw,30px)}
      .scene-S06 .s6-superposition{font-size:clamp(18px,1.75vw,34px);max-width:44%}
      .scene-S06 .s6-phase-equation{font-size:clamp(13px,1.05vw,20px)}
      .scene-S06 .s6-theorem{font-size:clamp(18px,1.55vw,30px);max-width:44%}
      .scene-S06 .s6-proof-step{font-size:clamp(14px,1.25vw,24px)}
      .scene-S06 .s6-axiom{font-size:clamp(13px,1.1vw,21px);max-width:42%}
      .scene-S06 .s6-conclusion{font-size:clamp(20px,1.75vw,34px)}
      .scene-S06 .s6-mass-ledger{position:absolute;left:50%;top:80.4%;width:44%;transform:translateX(-50%);z-index:3;display:flex;align-items:center;justify-content:space-between;gap:7px;padding:4px 9px;background:linear-gradient(90deg,#05070ad9,#0b1420e6 50%,#05070ad9);border-top:1px solid #eee7d522;border-bottom:1px solid #eee7d522;font:400 clamp(6px,.38vw,9px)/1.2 'IBM Plex Mono',monospace;font-variant-numeric:tabular-nums;letter-spacing:.03em;color:#aebdc9;opacity:0;will-change:opacity}
      .scene-S06 .s6-mass-ledger-head{color:#718897;letter-spacing:.14em;white-space:nowrap}
      .scene-S06 .s6-mass-ledger-cell{display:flex;align-items:center;gap:4px;white-space:nowrap}
      .scene-S06 .s6-mass-ledger-cell i{width:5px;height:5px;border-radius:50%;background:var(--ledger-color,#eee7d5);box-shadow:0 0 5px var(--ledger-color,#eee7d5)}
      .scene-S06 .s6-mass-ledger-cell b{font-weight:400;color:#e7eee6}
      .scene-S06 .s6-mass-ledger-total{color:#e6b52e;white-space:nowrap;letter-spacing:.04em}
      @media (max-width:1200px){
        .scene-S06 .s6-data-note,.scene-S06 .s6-micro-callout,.scene-S06 .s6-micro-note{display:none}
      }
    `;
    this.overlay.append(style);
    const title = this.label('EVERYTHING IS A POINT', 0.06, 0.115, 's06-chrome-title');
    title.style.fontFamily = "'IBM Plex Serif', serif";
    title.style.fontSize = 'clamp(18px, 2vw, 38px)';
    title.style.fontWeight = '600';
    title.style.letterSpacing = '0.015em';
    title.style.color = PAPER;
    title.style.textTransform = 'none';
    this.heading = this.label('', 0.06, 0.172, 's06-shot-heading');
    this.heading.style.color = GOLD;
    this.deck = this.label('', 0.06, 0.205, 's06-shot-deck');
    this.deck.style.maxWidth = '43%';
    this.deck.style.color = MUTED;
    this.deck.style.letterSpacing = '0.055em';
    this.deck.style.textTransform = 'none';
    this.folio = this.label('FIELD NOTES / 06', 0.94, 0.172, 's06-folio');
    this.folio.style.textAlign = 'right';
    this.folio.style.color = '#788593';
    this.headingEcho = this.label('', 0.06, 0.172, 's6-shot-heading');
    this.headingEcho.style.color = GOLD;
    this.deckEcho = this.label('', 0.06, 0.205, 's6-shot-deck');
    this.deckEcho.style.maxWidth = '43%';
    this.deckEcho.style.color = MUTED;
    this.deckEcho.style.letterSpacing = '0.055em';
    this.deckEcho.style.textTransform = 'none';
    this.folioEcho = this.label('', 0.94, 0.172, 's6-folio');
    this.folioEcho.style.textAlign = 'right';
    this.folioEcho.style.color = '#788593';
    for (const el of [this.heading, this.deck, this.folio, this.headingEcho, this.deckEcho, this.folioEcho]) {
      el.style.transformOrigin = 'left center';
    }
    this.folio.style.transformOrigin = 'right center';
    this.folioEcho.style.transformOrigin = 'right center';
    this.transitionSweep = document.createElement('div');
    this.transitionSweep.className = 's6-handoff-sweep';
    Object.assign(this.transitionSweep.style, {
      position: 'absolute',
      inset: '0',
      pointerEvents: 'none',
      opacity: '0',
      visibility: 'hidden',
      mixBlendMode: 'screen',
      background: 'linear-gradient(105deg, transparent 32%, rgba(113, 215, 232, 0.05) 45%, rgba(241, 232, 211, 0.18) 50%, rgba(143, 104, 216, 0.06) 55%, transparent 68%)',
      willChange: 'transform, opacity',
    });
    this.overlay.appendChild(this.transitionSweep);
  }

  private buildBackdrop() {
    const ambient = new THREE.HemisphereLight('#b9ccff', '#24152f', 1.55);
    const key = new THREE.DirectionalLight('#ffe3b0', 2.95);
    key.position.set(-3, 4, 6);
    const rim = new THREE.DirectionalLight('#6f8dff', 2.25);
    rim.position.set(4, -1, 3);
    const backRim = new THREE.DirectionalLight('#b48cff', 1.45);
    backRim.position.set(-2.6, 1.6, -4.2);
    this.scene.add(ambient, key, rim, backRim);

    const backdrop = new THREE.Mesh(
      new THREE.PlaneGeometry(24, 14),
      new THREE.ShaderMaterial({
        depthWrite: false,
        uniforms: {
          uInk: { value: new THREE.Color('#05070d') },
          uHalo: { value: new THREE.Color('#17182b') },
        },
        vertexShader: `
          varying vec2 vUv;
          void main() {
            vUv = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          }
        `,
        fragmentShader: `
          varying vec2 vUv;
          uniform vec3 uInk;
          uniform vec3 uHalo;
          void main() {
            vec2 p = (vUv - 0.5) * vec2(1.0, 1.35);
            float halo = exp(-dot(p, p) * 5.0);
            float horizon = exp(-pow((vUv.y - 0.47) * 18.0, 2.0)) * 0.025;
            vec2 cornerP = (vUv - vec2(0.80, 0.72)) * vec2(1.0, 1.35);
            float corner = exp(-dot(cornerP, cornerP) * 7.0);
            vec3 color = mix(uInk, uHalo, halo * 0.72) + horizon
              + vec3(0.026, 0.036, 0.062) * corner;
            gl_FragColor = vec4(color, 1.0);
          }
        `,
      }),
    );
    backdrop.position.z = -4;
    this.scene.add(backdrop);

    const random = mulberry32(0x5606);
    const positions: number[] = [];
    for (let ix = -16; ix <= 16; ix++) {
      for (let iy = -9; iy <= 9; iy++) {
        positions.push(ix * 0.28 + (random() - 0.5) * 0.025, iy * 0.28 + (random() - 0.5) * 0.025, -2.8);
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    const lattice = new THREE.Points(geometry, new THREE.PointsMaterial({
      color: '#8090aa', size: 0.012, transparent: true, opacity: 0.22, depthWrite: false,
    }));
    this.scene.add(lattice);
    this.depthGrid = new DepthGrid(this.scene, 14, '#40536f', -1.18);
    this.depthGrid.mesh.rotation.z = -0.08;
    this.depthGrid.setOpacity(0.11);
    this.scene.add(line(circlePoints(2.22, 256, -2.5), '#6d7892', 0.075));
    this.scene.add(line([
      new THREE.Vector3(-3.4, 0, -2.5), new THREE.Vector3(3.4, 0, -2.5),
    ], '#6d7892', 0.04));

    // A second, deeper dust bed sits behind everything. The tiny camera yaw
    // turns its z scatter into parallax, which keeps the upper corners alive
    // without adding detail that competes with the diagram.
    this.deepDust = new ParticleField(this.scene, {
      count: 130,
      color: '#6a80ad',
      size: 0.046,
      bounds: new THREE.Vector3(6.4, 3.3, 3.8),
      speed: 0.052,
      opacity: 0.11,
      seed: 0x560607,
    });

    // Restrained orbital scaffold in the otherwise empty upper right. It reads
    // as a depth cue and as the scene's "point" motif, not as another chart.
    this.depthRings = new THREE.Group();
    this.depthRings.position.set(1.62, 0.60, -1.72);
    this.depthRings.rotation.set(0.72, 0.28, 0.18);
    const ringSpecs = [
      { radius: 0.30, stretch: 1.30, color: '#66779e', opacity: 0.20, z: 0 },
      { radius: 0.46, stretch: 1.22, color: '#5b6d94', opacity: 0.14, z: -0.03 },
      { radius: 0.64, stretch: 1.16, color: '#4d5f87', opacity: 0.10, z: -0.06 },
    ];
    for (const spec of ringSpecs) {
      const ring = line(
        circlePoints(spec.radius, 128, 0).map(point => new THREE.Vector3(point.x * spec.stretch, point.y, 0)),
        spec.color,
        spec.opacity,
      );
      ring.position.z = spec.z;
      this.depthRings.add(ring);
    }
    this.depthRings.add(new THREE.Mesh(
      new THREE.SphereGeometry(0.018, 12, 8),
      new THREE.MeshBasicMaterial({ color: '#a9c1ea', transparent: true, opacity: 0.55, depthWrite: false }),
    ));
    this.scene.add(this.depthRings);
  }

  private addReveal(
    object: THREE.Object3D,
    start: number,
    duration: number,
    options: { scaleFrom?: number; rotationFrom?: number; lift?: number; fade?: boolean } = {},
  ) {
    const stage: RevealStage = {
      object,
      start,
      duration,
      scaleFrom: options.scaleFrom ?? 1,
      rotationFrom: options.rotationFrom ?? 0,
      lift: options.lift ?? 0,
      baseScale: object.scale.x,
      baseY: object.position.y,
      baseRotationZ: object.rotation.z,
      fade: options.fade ?? true,
    };
    this.revealStages.push(stage);
    if (stage.fade) {
      this.revealGates.set(object, t => smooth((t - start) / (duration * 0.58)));
    }
    return object;
  }

  private updateRevealStages(t: number, reducedMotion: boolean) {
    for (const stage of this.revealStages) {
      const local = t - stage.start;
      const scaleProgress = smooth((local - stage.duration * 0.04) / (stage.duration * 0.72));
      const turnProgress = reducedMotion ? 1 : smooth((local - stage.duration * 0.12) / (stage.duration * 0.86));
      const settle = reducedMotion ? 0 : pulse(t, stage.start + stage.duration * 0.72, stage.duration * 0.18) * 0.018;
      const scale = stage.scaleFrom + (1 - stage.scaleFrom) * scaleProgress + settle;
      stage.object.scale.setScalar(stage.baseScale * scale);
      stage.object.position.y = stage.baseY - (reducedMotion ? 0 : stage.lift) * (1 - scaleProgress);
      stage.object.rotation.z = stage.baseRotationZ + stage.rotationFrom * (1 - turnProgress);
    }
  }

  private addWorldLabel(
    shot: ShotLine,
    text: string,
    x: number,
    y: number,
    className = '',
    anchor: WorldLabel['anchor'] = 'left',
    gate?: WorldLabel['gate'],
  ) {
    const el = this.label(text, x, y, className);
    el.style.whiteSpace = 'pre-line';
    const reveal = gate ?? (t => smooth((t - this.timing.lines[shot].start - 0.02) / 0.34));
    this.worldLabels.push({ el, shot, x, y, anchor, gate: reveal });
    return el;
  }

  private addWorldAnnotation(
    shot: ShotLine,
    text: string,
    object: THREE.Object3D,
    local: THREE.Vector3,
    className = '',
    anchor: WorldLabel['anchor'] = 'left',
    gate?: WorldLabel['gate'],
  ) {
    const el = this.label(text, 0, 0, className);
    el.style.whiteSpace = 'pre-line';
    const reveal = gate ?? (t => smooth((t - this.timing.lines[shot].start - 0.02) / 0.34));
    this.worldLabels.push({ el, shot, x: 0, y: 0, object, local: local.clone(), anchor, gate: reveal });
    return el;
  }

  private projectToScreen(point: THREE.Vector3) {
    this.projectionAnchor.copy(point).project(this.camera);
    return {
      x: (this.projectionAnchor.x * 0.5 + 0.5) * 100,
      y: (-this.projectionAnchor.y * 0.5 + 0.5) * 100,
      visible: this.projectionAnchor.z > -1 && this.projectionAnchor.z < 1,
    };
  }

  private addWorldEquation(
    shot: ShotLine,
    tex: string,
    x: number,
    y: number,
    display = false,
    className = '',
    gate?: WorldLabel['gate'],
  ) {
    const el = this.equation(tex, x, y, display, className);
    const reveal = gate ?? (t => smooth((t - this.timing.lines[shot].start - 0.02) / 0.34));
    this.worldLabels.push({ el, shot, x, y, anchor: 'left', gate: reveal });
    return el;
  }

  private addScreenLabel(shot: ShotLine, text: string, x: number, y: number, gate?: WorldLabel['gate']) {
    const el = this.label(text, x, y, 's6-source');
    el.style.whiteSpace = 'pre-line';
    el.style.maxWidth = '88%';
    const reveal = gate ?? (t => smooth((t - this.timing.lines[shot].start - 0.02) / 0.34));
    this.worldLabels.push({ el, shot, x: 0, y: 0, screen: { x, y }, anchor: 'left', gate: reveal });
    return el;
  }

  private addScreenEquation(
    shot: ShotLine,
    tex: string,
    x: number,
    y: number,
    display = true,
    className = '',
    gate?: WorldLabel['gate'],
  ) {
    const el = this.equation(tex, x, y, display, className);
    const reveal = gate ?? (t => smooth((t - this.timing.lines[shot].start - 0.02) / 0.34));
    this.worldLabels.push({ el, shot, x: 0, y: 0, screen: { x, y }, anchor: 'left', gate: reveal });
    return el;
  }

  private buildEggplantSankey() {
    const group = this.shots.get(33)!;
    const baseRadius = (u: number) =>
      0.50 * Math.pow(Math.max(0, Math.sin(Math.PI * u)), 0.62) * (1.05 - 0.45 * u) + 0.032 * (1 - u);
    const fruitRadius = (u: number, angle: number) => {
      const shoulder = Math.sin(Math.PI * u);
      return baseRadius(u) * (1
        + 0.038 * Math.cos(angle - 0.65) * shoulder * shoulder
        + 0.012 * Math.sin(angle * 3 + u * 5) * shoulder);
    };
    const profile: THREE.Vector2[] = [];
    for (let i = 0; i <= 64; i++) {
      const u = i / 64;
      profile.push(new THREE.Vector2(baseRadius(u), -0.72 + 1.30 * u));
    }
    const fruitGeometry = new THREE.LatheGeometry(profile, 96);
    const fruitPositions = fruitGeometry.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i < fruitPositions.count; i++) {
      const x = fruitPositions.getX(i);
      const y = fruitPositions.getY(i);
      const z = fruitPositions.getZ(i);
      const u = clamp((y + 0.72) / 1.30);
      const angle = Math.atan2(z, x);
      const radius = Math.max(0.0001, Math.hypot(x, z));
      const ratio = fruitRadius(u, angle) / radius;
      fruitPositions.setXYZ(i,
        x * ratio + 0.026 * Math.pow(Math.sin(Math.PI * u), 2),
        y,
        z * ratio);
    }
    fruitGeometry.computeVertexNormals();
    this.eggplantBump = makeOrganicBumpTexture(0x169228);
    this.eggplantMaterial = new THREE.MeshPhysicalMaterial({
      color: '#3c2267', roughness: 0.32, metalness: 0.02, clearcoat: 0.54,
      clearcoatRoughness: 0.31, sheen: 0.78, sheenRoughness: 0.48,
      sheenColor: new THREE.Color('#a784d8'), bumpMap: this.eggplantBump, bumpScale: 0.012,
    });
    const fruit = new THREE.Mesh(fruitGeometry, this.eggplantMaterial);
    const specimen = new THREE.Group();
    specimen.add(fruit);
    const crown = new THREE.Group();
    crown.position.y = 0.565;
    addCalyx(crown, 0, 0.92);
    addStem(crown, new THREE.Vector3(0.015, 0.025, 0));
    specimen.add(crown);
    const random = mulberry32(0x169229);
    const glints: number[] = [];
    for (let i = 0; i < 110; i++) {
      const u = 0.04 + random() * 0.91;
      const angle = random() * TAU;
      const radius = fruitRadius(u, angle) + 0.004;
      glints.push(
        Math.cos(angle) * radius + 0.026 * Math.pow(Math.sin(Math.PI * u), 2),
        -0.72 + 1.30 * u,
        Math.sin(angle) * radius,
      );
    }
    const glintGeometry = new THREE.BufferGeometry();
    glintGeometry.setAttribute('position', new THREE.Float32BufferAttribute(glints, 3));
    this.eggplantGlints = new THREE.Points(glintGeometry, new THREE.PointsMaterial({
      color: '#d6bcff', size: 0.012, transparent: true, opacity: 0.30, depthWrite: false,
    }));
    specimen.add(this.eggplantGlints);
    specimen.rotation.z = 0.14;
    specimen.scale.setScalar(0.72);
    const specimenStage = new THREE.Group();
    specimenStage.position.set(-1.74, -0.055, 0);
    specimenStage.add(specimen);
    group.add(specimenStage);
    this.addReveal(specimenStage, this.timing.lines[33].start, 0.92, { scaleFrom: 0.78, rotationFrom: -0.16, lift: 0.08 });
    this.addReveal(crown, this.timing.lines[33].start + 0.34, 0.62, { scaleFrom: 0.72, rotationFrom: 0.22, lift: 0.025 });
    this.eggplant = specimen;

    const sankey = eggplantData.sankey;
    const sourceLinks = sankey.links.filter(link => link.source === sankey.sourceNode.id);
    const linkedTotal = sourceLinks.reduce((sum, link) => sum + link.value, 0);
    if (!sankey.balanceExact || Math.abs(linkedTotal - sankey.sourceTotal) > 1e-9 || Math.abs(sankey.targetTotal - sankey.sourceTotal) > 1e-9) {
      throw new Error('USDA eggplant Sankey is not mass-balanced.');
    }

    const sourceX = -0.96;
    const targetX = 0.78;
    const sourceCenter = 0.02;
    const massHeight = 0.90;
    const sourceTop = sourceCenter + massHeight / 2;
    const targetTop = 0.40;
    // A shallow oblique plate gives the flow diagram front/back separation
    // without sacrificing the axis-aligned label ledger below it.
    const sankeyStage = new THREE.Group();
    sankeyStage.position.set(0.015, 0, 0);
    sankeyStage.rotation.set(0.06, -0.235, -0.006);
    group.add(sankeyStage);
    this.sankeyStage = sankeyStage;

    const sourceFrame = new THREE.Group();
    sourceFrame.position.set(sourceX, sourceCenter, 0);
    const sourcePort = new THREE.Mesh(
      new THREE.BoxGeometry(0.034, massHeight, 0.07),
      new THREE.MeshBasicMaterial({ color: PAPER, transparent: true, opacity: 0.88 }),
    );
    sourcePort.position.z = 0.03;
    sourceFrame.add(sourcePort);
    const sourceFillGeometry = new THREE.BoxGeometry(0.026, massHeight, 0.045);
    sourceFillGeometry.translate(0, massHeight / 2, 0);
    this.nutrientSourceFill = new THREE.Mesh(
      sourceFillGeometry,
      new THREE.MeshBasicMaterial({ color: CYAN, transparent: true, opacity: 0.34, depthWrite: false }),
    );
    this.nutrientSourceFill.position.set(0, -massHeight / 2, 0.018);
    this.nutrientSourceFill.scale.y = 0.001;
    sourceFrame.add(this.nutrientSourceFill);
    sourceFrame.add(line([
      new THREE.Vector3(0, massHeight / 2 + 0.035, 0.02),
      new THREE.Vector3(0, -massHeight / 2 - 0.035, 0.02),
    ], PAPER, 0.24));
    sankeyStage.add(sourceFrame);
    const flowStart = this.sankeyStart;
    this.addReveal(sourceFrame, flowStart, 0.30, { scaleFrom: 0.90, rotationFrom: -0.04, lift: 0.025 });

    const labelY = [0.435, 0.220, 0.015, -0.190, -0.345];
    let sourceCursor = sourceTop;
    let targetCursor = targetTop;
    const visibleFlows = sankey.flows.filter(flow => flow.value > 0);
    visibleFlows.forEach((flow, index) => {
      const link = sourceLinks.find(item => item.target === flow.id);
      if (!link) throw new Error(`USDA Sankey flow ${flow.id} has no source link.`);
      const width = link.value / sankey.sourceTotal * massHeight;
      const sourceY = sourceCursor - width / 2;
      const targetY = targetCursor - width / 2;
      const color = FLOW_COLORS[flow.nutrientId ?? -1] ?? PAPER;
      const flowDepth = 0.04 + (index - (visibleFlows.length - 1) / 2) * 0.115;
      // The 92.30 g water flow is 92.3% of the source height. One quad that
      // tall reads as an opaque slab, so it is subdivided into parallel
      // strands whose widths sum to the exact mass height. Gaps expose the
      // grid and each strand keeps its own edge/flow line.
      const isWater = flow.nutrientId === 1051;
      const strandCount = isWater ? 8 : 1;
      const gap = strandCount > 1 ? width * 0.022 : 0;
      const strandWidth = strandCount > 1 ? (width - gap * (strandCount - 1)) / strandCount : width;
      const strandOffsets = Array.from({ length: strandCount }, (_, strand) => (strand - (strandCount - 1) / 2) * (strandWidth + gap));
      const strandDepths = Array.from({ length: strandCount }, (_, strand) => (strandCount > 1 ? (strand - (strandCount - 1) / 2) * 0.016 : 0));
      for (let strand = 0; strand < strandCount; strand++) {
        const offset = strandOffsets[strand];
        const depthOffset = strandDepths[strand];
        const strandColor = new THREE.Color(color);
        if (strandCount > 1) {
          // Value-preserving shading only; the mass and hue stay those of water.
          strandColor.offsetHSL(0, -0.02, -0.045 + 0.085 * (strand / (strandCount - 1)));
        }
        const ribbon = makeRibbon(
          new THREE.Vector3(sourceX + 0.024, sourceY + offset, 0.072 + depthOffset * 0.35),
          new THREE.Vector3(targetX, targetY + offset, flowDepth + depthOffset),
          strandWidth,
          strandColor,
          96,
          0.14 + Math.abs(flowDepth) * 0.35 + Math.abs(depthOffset) * 0.6,
          strandCount > 1 ? 0.24 : 0.62,
        );
        sankeyStage.add(ribbon.mesh, ...ribbon.edges);
        this.ribbons.push({
          mesh: ribbon.mesh,
          edges: ribbon.edges,
          curve: ribbon.curve,
          width: strandWidth,
          color: strandColor,
          segments: 96,
          delay: 0,
          duration: 0.30,
          start: flowStart,
          opacity: strandCount > 1 ? 0.24 : 0.62,
        });
      }
      const calloutY = labelY[index] ?? targetY;
      const flowDetail = new THREE.Group();
      flowDetail.position.set(targetX, targetY, flowDepth);
      for (let strand = 0; strand < strandCount; strand++) {
        const port = new THREE.Mesh(
          new THREE.BoxGeometry(0.026, strandCount > 1 ? strandWidth * 0.92 : width, 0.05),
          new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.95 }),
        );
        port.position.set(0, strandCount > 1 ? strandOffsets[strand] : 0, 0.025 + strandDepths[strand]);
        flowDetail.add(port);
      }
      if (strandCount > 1) {
        // Bracket preserves the total stream height as one measured quantity.
        const half = width / 2;
        flowDetail.add(line([
          new THREE.Vector3(0.050, half, 0.018),
          new THREE.Vector3(0.076, half, 0.018),
          new THREE.Vector3(0.076, -half, 0.018),
          new THREE.Vector3(0.050, -half, 0.018),
        ], color, 0.28));
      }
      flowDetail.add(line([
        new THREE.Vector3(0.02, 0, 0.01),
        new THREE.Vector3(0.12, 0, 0.01),
        new THREE.Vector3(0.12, calloutY - targetY, 0.01),
        new THREE.Vector3(0.205, calloutY - targetY, 0.01),
      ], color, 0.42));
      sankeyStage.add(flowDetail);
      this.addReveal(flowDetail, flowStart + index * 0.006 + 0.14, 0.16, {
        scaleFrom: 0.90, rotationFrom: index % 2 === 0 ? -0.025 : 0.025, lift: 0.018,
      });
      const branchCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(targetX, targetY, flowDepth + 0.075),
        new THREE.Vector3(targetX + 0.09, targetY, flowDepth + 0.095),
        new THREE.Vector3(targetX + 0.13, targetY + (calloutY - targetY) * 0.58, flowDepth + 0.11),
        new THREE.Vector3(targetX + 0.205, calloutY, flowDepth + 0.075),
      ]);
      const branchLine = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(branchCurve.getPoints(32)),
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0, depthWrite: false }),
      );
      branchLine.geometry.setDrawRange(0, 0);
      const branchHead = new THREE.Mesh(
        new THREE.SphereGeometry(0.018, 12, 8),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
      );
      sankeyStage.add(branchLine, branchHead);
      this.nutrientBranches.push({
        curve: branchCurve,
        line: branchLine,
        head: branchHead,
        start: flowStart + index * 0.008 + 0.15,
        phase: index * 0.173,
      });
      const text = this.addWorldAnnotation(
        33,
        `${flow.label}\n${link.value.toFixed(2)} g`,
        flowDetail,
        new THREE.Vector3(0.23, calloutY - targetY + 0.025, 0.045),
        's6-flow-label',
        'left',
        t => smooth((t - flowStart - index * 0.006 - 0.16) / 0.12),
      );
      text.style.maxWidth = '22%';
      text.style.color = color;
      sourceCursor -= width;
      targetCursor -= width;
    });
    this.nutrientFlow = new RibbonParticleField(sankeyStage, this.ribbons);

    this.massLedger = document.createElement('div');
    this.massLedger.className = 's6-mass-ledger';
    const ledgerHead = document.createElement('span');
    ledgerHead.className = 's6-mass-ledger-head';
    ledgerHead.textContent = 'MASS LEDGER / CUMULATIVE';
    this.massLedger.append(ledgerHead);
    const shortLabels = ['WATER', 'PROT', 'LIPID', 'ASH', 'CARB'];
    this.massLedgerFlows = visibleFlows.map((flow, index) => ({
      value: flow.value,
      start: flowStart + index * 0.006 + 0.16,
      color: FLOW_COLORS[flow.nutrientId ?? -1] ?? PAPER,
    }));
    this.massLedgerFlows.forEach((flow, index) => {
      const cell = document.createElement('span');
      cell.className = 's6-mass-ledger-cell';
      cell.style.setProperty('--ledger-color', flow.color);
      const swatch = document.createElement('i');
      const label = document.createElement('span');
      label.textContent = shortLabels[index] ?? '';
      const value = document.createElement('b');
      value.textContent = '0.00';
      cell.append(swatch, label, value);
      this.massLedger.append(cell);
      this.massLedgerValues.push(value);
    });
    this.massLedgerTotal = document.createElement('strong');
    this.massLedgerTotal.className = 's6-mass-ledger-total';
    this.massLedgerTotal.textContent = `0.00 / ${sankey.sourceTotal.toFixed(2)} g`;
    this.massLedger.append(this.massLedgerTotal);
    this.overlay.append(this.massLedger);

    const remainder = sankey.flows.find(flow => flow.kind === 'remainder');
    if (remainder) {
      this.addWorldLabel(
        33,
        `RECONCILIATION REMAINDER / ${remainder.value.toFixed(2)} g\nNO RESIDUAL MASS`,
        0.955,
        -0.625,
        's6-flow-label',
        'left',
        t => smooth((t - flowStart - 0.16) / 0.14),
      );
    }

    this.addWorldAnnotation(
      33, sankey.sourceNode.label, sourceFrame, new THREE.Vector3(-0.06, 0.575, 0.05), 's6-source-node', 'left',
      t => smooth((t - flowStart - 0.04) / 0.16),
    );
    this.addWorldAnnotation(
      33, `${sankey.sourceTotal.toFixed(2)} g`, sourceFrame, new THREE.Vector3(-0.06, 0.505, 0.05), 's6-source-value', 'left',
      t => smooth((t - flowStart - 0.10) / 0.16),
    );
    this.addScreenEquation(
      33,
      String.raw`\sum_i m_i = ${sankey.sourceTotal.toFixed(2)}\ \mathrm{g}`,
      0.455,
      0.185,
      true,
      's6-balance',
      t => smooth((t - flowStart - 0.16) / 0.18),
    );

    const water = eggplantData.nutrients.find(n => n.nutrientId === 1051)!;
    const dryMatter = sankey.sourceTotal - water.amount;
    this.addWorldLabel(
      33,
      `DRY MATTER / ${dryMatter.toFixed(2)} g`,
      0.03,
      -0.585,
      's6-dry-matter',
      'center',
      t => smooth((t - flowStart - 0.18) / 0.14),
    );

    const fiber = eggplantData.nutrients.find(n => n.nutrientId === 1079)!;
    const sugars = eggplantData.nutrients.find(n => n.nutrientId === 2000)!;
    const energy = eggplantData.nutrients.find(n => n.nutrientId === 1008)!;
    const note = this.addWorldLabel(
      33,
      `ENERGY / ${energy.amount.toFixed(0)} ${energy.unit} · not a mass flow\nWITHIN CARBOHYDRATE / fiber ${fiber.amount.toFixed(2)} g · sugars ${sugars.amount.toFixed(2)} g\nSubsets are not added again.`,
      0.84,
      0.60,
      's6-data-note',
      'left',
      t => smooth((t - flowStart - 0.22) / 0.16),
    );
    note.style.maxWidth = '28%';
    note.style.color = '#b8c1cc';
    note.style.letterSpacing = '0.035em';
    this.buildEggplantMicrostructure();
    this.addScreenLabel(
      33,
      `USDA FoodData Central · FDC ${eggplantData.fdcId} · ${eggplantData.food.description} · ${eggplantData.food.basis.replaceAll('_', ' ')}`,
      0.06,
      0.838,
    );
  }

  private buildEggplantMicrostructure() {
    const group = this.shots.get(33)!;
    const start = this.timing.lines[33].start;
    const micro = new THREE.Group();
    micro.position.set(-1.50, -0.34, 0.42);
    micro.rotation.set(-0.06, 0.18, -0.035);
    group.add(micro);
    this.eggplantMicro = micro;

    const lensRadius = 0.235;
    const lens = new THREE.Mesh(
      new THREE.CircleGeometry(lensRadius, 64),
      new THREE.MeshBasicMaterial({ color: '#111a27', transparent: true, opacity: 0.82, side: THREE.DoubleSide, depthWrite: false }),
    );
    lens.position.z = -0.025;
    micro.add(lens, line(circlePoints(lensRadius, 96, 0), CYAN, 0.62));
    micro.add(line(circlePoints(lensRadius + 0.028, 96, -0.012), VIOLET, 0.18));

    const random = mulberry32(0x16922a);
    const cellCenters = [
      new THREE.Vector3(-0.115, 0.085, 0),
      new THREE.Vector3(0.005, 0.125, 0),
      new THREE.Vector3(0.125, 0.075, 0),
      new THREE.Vector3(-0.135, -0.065, 0),
      new THREE.Vector3(-0.005, -0.105, 0),
      new THREE.Vector3(0.135, -0.070, 0),
      new THREE.Vector3(0.005, 0.005, 0),
    ];
    const wallMaterial = new THREE.LineBasicMaterial({ color: '#a6b6c7', transparent: true, opacity: 0.42 });
    const vacuoleMaterial = new THREE.MeshBasicMaterial({ color: CYAN, transparent: true, opacity: 0.16, depthWrite: false });
    const nucleusMaterial = new THREE.MeshBasicMaterial({ color: VIOLET, transparent: true, opacity: 0.72 });
    cellCenters.forEach((center, index) => {
      const cell = new THREE.Group();
      cell.position.copy(center);
      cell.rotation.z = (random() - 0.5) * 0.45;
      const radius = 0.071 + random() * 0.009;
      const wallPoints = Array.from({ length: 7 }, (_, vertex) => {
        const angle = vertex / 7 * TAU;
        const r = radius * (0.91 + random() * 0.16);
        return new THREE.Vector3(Math.cos(angle) * r, Math.sin(angle) * r, 0.008);
      });
      const fill = new THREE.Mesh(
        new THREE.CircleGeometry(radius * 0.94, 7),
        new THREE.MeshBasicMaterial({ color: index % 2 ? '#76528f' : '#5f477d', transparent: true, opacity: 0.11, depthWrite: false }),
      );
      const wall = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(wallPoints), wallMaterial);
      const vacuole = new THREE.Mesh(new THREE.CircleGeometry(radius * 0.57, 24), vacuoleMaterial);
      vacuole.position.set((random() - 0.5) * 0.012, (random() - 0.5) * 0.012, 0.012);
      const nucleus = new THREE.Mesh(new THREE.SphereGeometry(0.010, 10, 8), nucleusMaterial);
      nucleus.position.set(-radius * 0.64, radius * 0.28, 0.020);
      cell.add(fill, wall, vacuole, nucleus);
      for (let organelle = 0; organelle < 3; organelle++) {
        const angle = random() * TAU;
        const distance = radius * (0.62 + random() * 0.20);
        const speck = new THREE.Mesh(
          new THREE.SphereGeometry(0.0045, 7, 5),
          new THREE.MeshBasicMaterial({ color: organelle === 0 ? GOLD : '#c2a2dc', transparent: true, opacity: 0.66 }),
        );
        speck.scale.set(1.8, 0.72, 0.65);
        speck.rotation.z = angle;
        speck.position.set(Math.cos(angle) * distance, Math.sin(angle) * distance, 0.022);
        cell.add(speck);
      }
      micro.add(cell);
      this.microCells.push({ group: cell, wall, vacuole, phase: index * 0.91 + random() * 0.35 });
    });
    for (const [a, b] of [[0, 1], [1, 2], [0, 3], [1, 6], [2, 5], [3, 4], [4, 5], [6, 4]] as const) {
      micro.add(line([
        cellCenters[a].clone().add(new THREE.Vector3(0, 0, -0.006)),
        cellCenters[b].clone().add(new THREE.Vector3(0, 0, -0.006)),
      ], '#8196a5', 0.16));
    }

    const nutrient = (id: number) => {
      const found = eggplantData.nutrients.find(item => item.nutrientId === id);
      if (!found) throw new Error(`Eggplant microstructure requires nutrient ${id}.`);
      return found;
    };
    const water = nutrient(1051);
    const protein = nutrient(1003);
    const lipid = nutrient(1004);
    const carbohydrate = nutrient(1005);
    const fiber = nutrient(1079);
    const sugars = nutrient(2000);
    const ash = nutrient(1007);
    const potassium = nutrient(1092);
    const calcium = nutrient(1087);
    const magnesium = nutrient(1090);
    const iron = nutrient(1089);

    const addMolecule = (
      text: string,
      position: THREE.Vector3,
      labelPosition: THREE.Vector3,
      color: string,
      index: number,
      anchor: WorldLabel['anchor'],
    ) => {
      const node = new THREE.Group();
      node.position.copy(position);
      node.add(
        new THREE.Mesh(new THREE.SphereGeometry(0.013, 12, 8), new THREE.MeshBasicMaterial({ color })),
        line(circlePoints(0.024, 32, 0.002), color, 0.68),
      );
      micro.add(node);
      const leader = line([
        position.clone().add(new THREE.Vector3(0, 0, 0.026)),
        labelPosition.clone().add(new THREE.Vector3(0, 0, 0.026)),
      ], color, 0.30);
      micro.add(leader);
      this.microCalloutLeaders.push(leader);
      const label = this.addWorldAnnotation(
        33,
        text,
        micro,
        labelPosition,
        's6-micro-callout',
        anchor,
        t => smooth((t - start - 0.76 - index * 0.085) / 0.26)
          * (1 - smooth((t - this.sankeyStart + 0.16) / 0.14)),
      );
      styleCallout(label, color, 'clamp(7px, 0.56vw, 11px)', '24%');
      this.microNodes.push({ object: node, phase: index * 1.37, baseScale: 1 });
    };

    addMolecule(
      `WATER / ${water.amount.toFixed(2)} g\ncentral vacuole + cytoplasm`,
      new THREE.Vector3(-0.095, 0.075, 0.035),
      new THREE.Vector3(0.44, 0.290, 0.045),
      CYAN, 0, 'left',
    );
    addMolecule(
      `PROTEIN / ${protein.amount.toFixed(2)} g\nenzymes + membranes`,
      new THREE.Vector3(0.025, 0.095, 0.038),
      new THREE.Vector3(0.44, 0.190, 0.045),
      RED, 1, 'left',
    );
    addMolecule(
      `LIPID / ${lipid.amount.toFixed(2)} g\nmembrane bilayers`,
      new THREE.Vector3(0.105, -0.015, 0.040),
      new THREE.Vector3(0.44, 0.040, 0.045),
      GOLD, 2, 'left',
    );
    addMolecule(
      `CARBOHYDRATE / ${carbohydrate.amount.toFixed(2)} g\nfiber ${fiber.amount.toFixed(2)} g · sugars ${sugars.amount.toFixed(2)} g`,
      new THREE.Vector3(-0.015, -0.105, 0.042),
      new THREE.Vector3(0.44, -0.070, 0.045),
      VIOLET, 3, 'left',
    );
    addMolecule(
      `ASH / ${ash.amount.toFixed(2)} g\nminerals (mg): K ${potassium.amount.toFixed(0)} · Ca ${calcium.amount.toFixed(0)} · Mg ${magnesium.amount.toFixed(0)} · Fe ${iron.amount.toFixed(2)}`,
      new THREE.Vector3(-0.120, -0.060, 0.044),
      new THREE.Vector3(0.44, -0.235, 0.045),
      '#b9c8d8', 4, 'left',
    );

    const transportSpecs = [
      { source: new THREE.Vector3(-0.095, 0.075, 0.060), cell: 6, color: CYAN },
      { source: new THREE.Vector3(0.025, 0.095, 0.062), cell: 1, color: RED },
      { source: new THREE.Vector3(0.105, -0.015, 0.064), cell: 5, color: GOLD },
      { source: new THREE.Vector3(-0.015, -0.105, 0.066), cell: 4, color: VIOLET },
      { source: new THREE.Vector3(-0.120, -0.060, 0.068), cell: 3, color: '#b9c8d8' },
    ];
    transportSpecs.forEach((spec, index) => {
      const targetCell = this.microCells[spec.cell];
      const target = targetCell.group.position.clone().add(targetCell.vacuole.position).add(new THREE.Vector3(0, 0, 0.030));
      const direction = target.clone().sub(spec.source);
      const bow = new THREE.Vector3(-direction.y, direction.x, 0).normalize().multiplyScalar((index % 2 ? 1 : -1) * 0.032);
      const curve = new THREE.CatmullRomCurve3([
        spec.source,
        spec.source.clone().addScaledVector(direction, 0.28).add(bow).add(new THREE.Vector3(0, 0, 0.020)),
        spec.source.clone().addScaledVector(direction, 0.70).addScaledVector(bow, -0.45).add(new THREE.Vector3(0, 0, 0.026)),
        target,
      ]);
      const rail = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(curve.getPoints(40)),
        new THREE.LineBasicMaterial({ color: spec.color, transparent: true, opacity: 0, depthWrite: false }),
      );
      rail.geometry.setDrawRange(0, 0);
      const carrier = new THREE.Mesh(
        new THREE.TorusGeometry(0.018, 0.0045, 6, 20),
        new THREE.MeshBasicMaterial({ color: spec.color, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
      );
      carrier.scale.setScalar(0.001);
      const gate = line(circlePoints(0.034, 32, 0), spec.color, 0);
      gate.position.copy(curve.getPoint(0.54)).add(new THREE.Vector3(0, 0, 0.012));
      gate.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), curve.getTangent(0.54).normalize());
      micro.add(rail, carrier, gate);
      this.microTransports.push({
        curve, rail, carrier, gate, target: targetCell.vacuole,
        start: start + 0.58 + index * 0.10,
        period: 0.82 + index * 0.045,
        phase: index * 0.173,
      });
    });
    const scaleNote = this.addWorldAnnotation(
      33,
      'PARENCHYMA SCHEMATIC · NOT TO SCALE',
      micro,
      new THREE.Vector3(0.44, -0.330, 0.04),
      's6-micro-note',
      'left',
      t => smooth((t - start - 1.04) / 0.28)
        * (1 - smooth((t - this.sankeyStart + 0.16) / 0.14)),
    );
    styleCallout(scaleNote, MUTED, 'clamp(7px, 0.52vw, 10px)', '20%');
    const leaderMaterials = new Set(this.microCalloutLeaders.map(leader => leader.material));
    const seenMaterials = new Set<THREE.Material>();
    micro.traverse(object => {
      const mesh = object as THREE.Mesh;
      const materials = Array.isArray(mesh.material) ? mesh.material : mesh.material ? [mesh.material] : [];
      for (const material of materials) {
        if (seenMaterials.has(material) || leaderMaterials.has(material as THREE.LineBasicMaterial)) continue;
        seenMaterials.add(material);
        const faded = material as FadeMaterial['material'];
        this.microFadeMaterials.push({
          material: faded,
          opacity: faded.opacity,
          transparent: faded.transparent,
          depthWrite: faded.depthWrite,
        });
      }
    });
    this.addReveal(micro, start + 0.46, 0.66, { scaleFrom: 0.78, rotationFrom: -0.12, lift: 0.04 });
  }

  private buildLycopene() {
    const group = this.shots.get(35)!;
    const tomato = new THREE.Group();
    const geometry = new THREE.SphereGeometry(0.58, 72, 48);
    const positions = geometry.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i < positions.count; i++) {
      const x = positions.getX(i);
      const y = positions.getY(i);
      const z = positions.getZ(i);
      const angle = Math.atan2(z, x);
      const lobe = 1 + 0.038 * Math.cos(5 * angle) * Math.max(0, 1 - Math.pow(y / 0.58, 2));
      const top = clamp((y / 0.58 - 0.62) / 0.38);
      const stemWell = Math.exp(-(x * x + z * z) / 0.008) * top * 0.045;
      positions.setXYZ(i, x * lobe, y * 0.82 - stemWell, z * lobe);
    }
    geometry.computeVertexNormals();
    this.tomatoBump = makeOrganicBumpTexture(0x703522);
    this.tomatoMaterial = new THREE.MeshPhysicalMaterial({
      color: '#d83e2f', roughness: 0.34, clearcoat: 0.46, clearcoatRoughness: 0.30,
      sheen: 0.24, sheenColor: new THREE.Color('#ff9b62'), bumpMap: this.tomatoBump, bumpScale: 0.008,
    });
    tomato.add(new THREE.Mesh(geometry, this.tomatoMaterial));
    const crown = new THREE.Group();
    crown.position.y = 0.455;
    addCalyx(crown, 0, 0.88);
    addStem(crown, new THREE.Vector3(0.01, 0.025, 0));
    tomato.add(crown);
    const interior = new THREE.Group();
    const pulpMaterial = new THREE.MeshPhysicalMaterial({ color: '#f2944e', roughness: 0.54, clearcoat: 0.24, clearcoatRoughness: 0.38 });
    const seedMaterial = new THREE.MeshPhysicalMaterial({ color: '#f4d48a', roughness: 0.46, clearcoat: 0.18 });
    const membraneMaterial = new THREE.MeshStandardMaterial({ color: '#b9322b', roughness: 0.68 });
    const cutFace = new THREE.Mesh(
      new THREE.CircleGeometry(0.39, 64),
      new THREE.MeshStandardMaterial({ color: '#c94735', roughness: 0.60, side: THREE.DoubleSide }),
    );
    cutFace.scale.y = 0.78;
    cutFace.position.set(0, -0.035, 0.586);
    interior.add(cutFace);
    const cutRim = new THREE.Mesh(
      new THREE.TorusGeometry(0.39, 0.008, 6, 64),
      new THREE.MeshStandardMaterial({ color: '#a92d28', roughness: 0.62 }),
    );
    cutRim.scale.y = 0.78;
    cutRim.position.set(0, -0.035, 0.590);
    interior.add(cutRim);
    for (let locule = 0; locule < 5; locule++) {
      const angle = locule * TAU / 5 + Math.PI / 2;
      const cx = Math.cos(angle) * 0.17;
      const cy = Math.sin(angle) * 0.13 - 0.045;
      const pulp = new THREE.Mesh(new THREE.SphereGeometry(0.092, 20, 14), pulpMaterial);
      pulp.scale.set(0.82, 1.15, 0.16);
      pulp.position.set(cx, cy, 0.592);
      interior.add(pulp);
      for (let seed = 0; seed < 4; seed++) {
        const a = seed * TAU / 4 + locule * 0.7;
        const kernel = new THREE.Mesh(new THREE.SphereGeometry(0.016, 10, 8), seedMaterial);
        kernel.scale.set(1.5, 0.72, 0.55);
        kernel.rotation.z = a;
        kernel.position.set(cx + Math.cos(a) * 0.046, cy + Math.sin(a) * 0.052, 0.612);
        interior.add(kernel);
      }
      const dividerAngle = angle + Math.PI / 5;
      const divider = new THREE.CubicBezierCurve3(
        new THREE.Vector3(0, -0.04, 0.602),
        new THREE.Vector3(Math.cos(dividerAngle) * 0.16, Math.sin(dividerAngle) * 0.12 - 0.04, 0.610),
        new THREE.Vector3(Math.cos(dividerAngle) * 0.31, Math.sin(dividerAngle) * 0.24 - 0.04, 0.594),
        new THREE.Vector3(Math.cos(dividerAngle) * 0.38, Math.sin(dividerAngle) * 0.29 - 0.04, 0.584),
      );
      interior.add(new THREE.Mesh(new THREE.TubeGeometry(divider, 16, 0.005, 5, false), membraneMaterial));
    }
    tomato.add(interior);
    tomato.rotation.z = -0.08;
    tomato.scale.setScalar(0.72);
    const tomatoStage = new THREE.Group();
    tomatoStage.position.set(-1.80, -0.055, 0);
    tomatoStage.add(tomato);
    group.add(tomatoStage);
    this.addReveal(tomatoStage, this.timing.lines[35].start, 0.84, { scaleFrom: 0.80, rotationFrom: 0.15, lift: 0.075 });
    this.addReveal(crown, this.timing.lines[35].start + 0.30, 0.58, { scaleFrom: 0.74, rotationFrom: -0.20, lift: 0.022 });
    this.addReveal(interior, this.timing.lines[35].start + 0.40, 0.54, { scaleFrom: 0.88, rotationFrom: -0.08, lift: 0.012 });
    this.tomato = tomato;

    const xMin = -1.18;
    const xMax = 1.72;
    const baseline = -0.43;
    const amplitude = 0.82;
    const plotX = (wavelength: number) => xMin + (wavelength - 350) / 300 * (xMax - xMin);
    const plotY = (absorbance: number) => baseline + absorbance * amplitude;
    const shotStart = this.timing.lines[35].start;
    const gridColor = '#69768b';
    const plotVolume = new THREE.Group();
    const plotBacking = new THREE.Mesh(
      new THREE.BoxGeometry(3.08, 1.04, 0.065),
      new THREE.MeshBasicMaterial({ color: '#101727', transparent: true, opacity: 0.34, depthWrite: false }),
    );
    plotBacking.position.set(0.27, -0.02, -0.13);
    plotVolume.add(plotBacking);
    plotVolume.add(new THREE.LineSegments(
      new THREE.EdgesGeometry(plotBacking.geometry),
      new THREE.LineBasicMaterial({ color: '#53627a', transparent: true, opacity: 0.20, depthWrite: false }),
    ));
    plotVolume.children[1].position.copy(plotBacking.position);
    group.add(plotVolume);
    this.addReveal(plotVolume, shotStart + 0.06, 0.62, { scaleFrom: 0.975, rotationFrom: -0.012, lift: 0.025 });
    this.spectrumFrame = new HoloFrame(this.scene, 3.34, 1.30, CYAN);
    group.add(this.spectrumFrame.group);
    this.spectrumFrame.group.position.set(0.24, -0.005, -0.20);
    this.spectrumFrame.group.rotation.set(0.025, -0.10, 0);
    this.addReveal(this.spectrumFrame.group, shotStart + 0.10, 0.68, { scaleFrom: 0.98, rotationFrom: 0.012, lift: 0.02, fade: false });
    const grid = new THREE.Group();
    group.add(grid);
    for (let wavelength = 350; wavelength <= 650; wavelength += 50) {
      const x = plotX(wavelength);
      grid.add(line([
        new THREE.Vector3(x, baseline, -0.02), new THREE.Vector3(x, baseline + amplitude, -0.02),
      ], gridColor, wavelength === 350 || wavelength === 650 ? 0.24 : 0.12));
      grid.add(line([
        new THREE.Vector3(x, baseline, -0.02), new THREE.Vector3(x, baseline, -0.16),
      ], gridColor, 0.08));
      this.addWorldLabel(35, wavelength === 650 ? '650 nm' : String(wavelength), x, -0.565, 's6-axis-tick', 'center');
    }
    for (const absorbance of [0, 0.25, 0.5, 0.75, 1]) {
      const y = plotY(absorbance);
      grid.add(line([
        new THREE.Vector3(xMin, y, -0.02), new THREE.Vector3(xMax, y, -0.02),
      ], gridColor, absorbance === 0 ? 0.3 : 0.12));
      this.addWorldLabel(35, absorbance.toFixed(2), xMin - 0.07, y, 's6-axis-tick', 'right');
    }
    grid.add(line([
      new THREE.Vector3(xMin, baseline + amplitude + 0.025, -0.01),
      new THREE.Vector3(xMin, baseline - 0.025, -0.01),
      new THREE.Vector3(xMax + 0.025, baseline - 0.025, -0.01),
    ], PAPER, 0.48));
    this.addReveal(grid, shotStart + 0.06, 0.62, { scaleFrom: 0.975, rotationFrom: -0.012, lift: 0.025 });
    const chartHeader = this.addScreenLabel(
      35,
      'LYCOPENE / C₄₀H₅₆ · 11 CONJUGATED C=C',
      0.252,
      0.244,
      t => smooth((t - shotStart - 0.30) / 0.30),
    );
    chartHeader.style.maxWidth = '21%';
    chartHeader.style.color = GOLD;
    chartHeader.style.fontSize = 'clamp(8px, 0.64vw, 13px)';
    chartHeader.style.letterSpacing = '0.055em';
    const axisNote = this.addScreenLabel(
      35,
      'A / NORMALIZED ABSORBANCE',
      0.60,
      0.205,
      t => smooth((t - shotStart - 0.34) / 0.30),
    );
    axisNote.style.maxWidth = '14%';
    axisNote.style.color = MUTED;
    axisNote.style.fontSize = 'clamp(8px, 0.58vw, 12px)';
    axisNote.style.letterSpacing = '0.06em';

    const spectrumColors = 72;
    const spectrumBandGroup = new THREE.Group();
    group.add(spectrumBandGroup);
    for (let i = 0; i < spectrumColors; i++) {
      const wavelength = 350 + (i + 0.5) / spectrumColors * 300;
      const segment = new THREE.Mesh(
        new THREE.BoxGeometry((xMax - xMin) / spectrumColors + 0.001, 0.034, 0.032),
        new THREE.MeshBasicMaterial({ color: wavelengthColor(wavelength), transparent: true, opacity: 0.94 }),
      );
      segment.position.set(plotX(wavelength), -0.505, 0.015);
      spectrumBandGroup.add(segment);
      this.spectrumBands.push(segment);
    }
    this.addReveal(spectrumBandGroup, shotStart + 0.22, 0.50, { scaleFrom: 0.992, lift: 0.018, fade: false });

    const prism = new THREE.Group();
    const prismShape = new THREE.Shape();
    prismShape.moveTo(-0.115, 0.040);
    prismShape.lineTo(0.110, 0.150);
    prismShape.lineTo(0.015, -0.150);
    prismShape.closePath();
    const prismGeometry = new THREE.ExtrudeGeometry(prismShape, {
      depth: 0.18, steps: 1, bevelEnabled: true, bevelSegments: 2, bevelSize: 0.006, bevelThickness: 0.006,
    });
    prismGeometry.translate(0, 0, -0.09);
    prism.add(new THREE.Mesh(prismGeometry, new THREE.MeshPhysicalMaterial({
      color: CYAN, transparent: true, opacity: 0.10, roughness: 0.16, metalness: 0.04,
      clearcoat: 0.62, clearcoatRoughness: 0.18, side: THREE.DoubleSide, depthWrite: false,
    })));
    prism.add(new THREE.LineSegments(
      new THREE.EdgesGeometry(prismGeometry, 24),
      new THREE.LineBasicMaterial({ color: PAPER, transparent: true, opacity: 0.52 }),
    ));
    prism.add(line([
      new THREE.Vector3(-0.215, 0.040, 0.105), new THREE.Vector3(-0.010, 0.040, 0.105),
    ], PAPER, 0.32));
    const prismStage = new THREE.Group();
    prismStage.position.set(-1.315, 0.115, 0);
    prismStage.add(prism);
    group.add(prismStage);
    this.addReveal(prismStage, shotStart + 0.40, 0.56, { scaleFrom: 0.76, rotationFrom: -0.16, lift: 0.03 });
    this.spectrumPrism = prism;

    const rayPositions: number[] = [];
    const rayColors: number[] = [];
    this.spectrumRayCount = 18;
    for (let i = 0; i < this.spectrumRayCount; i++) {
      const wavelength = 350 + i / (this.spectrumRayCount - 1) * 300;
      const color = wavelengthColor(wavelength);
      rayPositions.push(
        -1.275, 0.155, 0.04,
        -1.205, 0.155, 0.12,
        -1.205, 0.155, 0.12,
        plotX(wavelength), -0.505, 0.045,
      );
      rayColors.push(color.r, color.g, color.b, color.r, color.g, color.b, color.r, color.g, color.b, color.r, color.g, color.b);
    }
    const rayGeometry = new THREE.BufferGeometry();
    rayGeometry.setAttribute('position', new THREE.Float32BufferAttribute(rayPositions, 3));
    rayGeometry.setAttribute('color', new THREE.Float32BufferAttribute(rayColors, 3));
    this.spectrumRays = new THREE.LineSegments(rayGeometry, new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity: 0.11, depthWrite: false,
    }));
    this.spectrumRays.geometry.setDrawRange(0, 0);
    group.add(this.spectrumRays);
    this.addReveal(this.spectrumRays, shotStart + 0.48, 0.50);

    this.spectrumRayPulsePositions = new Float32Array(this.spectrumRayCount * 3);
    const rayPulseColors = new Float32Array(this.spectrumRayCount * 3);
    const rayPulseSizes = new Float32Array(this.spectrumRayCount);
    for (let i = 0; i < this.spectrumRayCount; i++) {
      const color = wavelengthColor(350 + i / (this.spectrumRayCount - 1) * 300);
      rayPulseColors.set([color.r, color.g, color.b], i * 3);
      rayPulseSizes[i] = 3.2 + (i % 4) * 0.45;
    }
    const rayPulseGeometry = new THREE.BufferGeometry();
    rayPulseGeometry.setAttribute('position', new THREE.BufferAttribute(this.spectrumRayPulsePositions, 3).setUsage(THREE.DynamicDrawUsage));
    rayPulseGeometry.setAttribute('aColor', new THREE.BufferAttribute(rayPulseColors, 3));
    rayPulseGeometry.setAttribute('aAlpha', new THREE.BufferAttribute(new Float32Array(this.spectrumRayCount).fill(1), 1));
    rayPulseGeometry.setAttribute('aSize', new THREE.BufferAttribute(rayPulseSizes, 1));
    this.spectrumRayPulses = new THREE.Points(rayPulseGeometry, makeGlowMaterial(0));
    this.spectrumRayPulses.frustumCulled = false;
    group.add(this.spectrumRayPulses);

    this.spectrumScan = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, baseline, 0.07),
        new THREE.Vector3(0, baseline + amplitude + 0.055, 0.07),
      ]),
      new THREE.LineBasicMaterial({ color: PAPER, transparent: true, opacity: 0, depthWrite: false }),
    );
    this.spectrumScanDot = new THREE.Mesh(
      new THREE.SphereGeometry(0.024, 16, 12),
      new THREE.MeshBasicMaterial({ color: PAPER, transparent: true, opacity: 0, depthWrite: false }),
    );
    group.add(this.spectrumScan, this.spectrumScanDot);

    const trailSegments = 56;
    this.spectrumTrailPositions = new Float32Array(trailSegments * 3);
    this.spectrumTrailColors = new Float32Array(trailSegments * 3);
    const trailGeometry = new THREE.BufferGeometry();
    trailGeometry.setAttribute('position', new THREE.BufferAttribute(this.spectrumTrailPositions, 3).setUsage(THREE.DynamicDrawUsage));
    trailGeometry.setAttribute('color', new THREE.BufferAttribute(this.spectrumTrailColors, 3).setUsage(THREE.DynamicDrawUsage));
    this.spectrumTrail = new THREE.Line(trailGeometry, new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    this.spectrumTrail.frustumCulled = false;
    this.spectrumTrail.geometry.setDrawRange(0, 0);
    group.add(this.spectrumTrail);

    const points = lycopeneData.points;
    if (points.length !== lycopeneData.wavelength_nm.length || points.length !== lycopeneData.absorbance.length) {
      throw new Error('Lycopene spectrum arrays are inconsistent.');
    }
    const segments = points.length - 1;
    const stripPositions: number[] = [];
    const stripColors: number[] = [];
    const fillPositions: number[] = [];
    const fillColors: number[] = [];
    const linePoints: THREE.Vector3[] = [];
    const lineColors: number[] = [];
    const indices: number[] = [];
    const fillIndices: number[] = [];
    points.forEach((point, index) => {
      const x = plotX(point.wavelength);
      const y = plotY(point.absorbance);
      const color = wavelengthColor(point.wavelength);
      const before = points[Math.max(0, index - 1)];
      const after = points[Math.min(points.length - 1, index + 1)];
      const dx = plotX(after.wavelength) - plotX(before.wavelength);
      const dy = plotY(after.absorbance) - plotY(before.absorbance);
      const normal = new THREE.Vector2(-dy, dx).normalize().multiplyScalar(0.009);
      const depth = 0.018 + point.absorbance * 0.025;
      stripPositions.push(x + normal.x, y + normal.y, depth + 0.012, x - normal.x, y - normal.y, depth - 0.012);
      stripColors.push(color.r, color.g, color.b, color.r, color.g, color.b);
      fillPositions.push(x, y, 0.005, x, baseline, 0.005);
      fillColors.push(color.r, color.g, color.b, color.r * 0.16, color.g * 0.16, color.b * 0.16);
      linePoints.push(new THREE.Vector3(x, y, 0.055 + point.absorbance * 0.035));
      lineColors.push(color.r, color.g, color.b);
      if (index < segments) {
        const k = index * 2;
        indices.push(k, k + 1, k + 2, k + 1, k + 3, k + 2);
        fillIndices.push(k, k + 1, k + 2, k + 1, k + 3, k + 2);
      }
    });
    const stripGeometry = new THREE.BufferGeometry();
    stripGeometry.setAttribute('position', new THREE.Float32BufferAttribute(stripPositions, 3));
    stripGeometry.setAttribute('color', new THREE.Float32BufferAttribute(stripColors, 3));
    stripGeometry.setIndex(indices);
    const strip = new THREE.Mesh(stripGeometry, new THREE.MeshBasicMaterial({
      vertexColors: true, transparent: true, opacity: 0.96, side: THREE.DoubleSide, depthWrite: false,
    }));
    const fillGeometry = new THREE.BufferGeometry();
    fillGeometry.setAttribute('position', new THREE.Float32BufferAttribute(fillPositions, 3));
    fillGeometry.setAttribute('color', new THREE.Float32BufferAttribute(fillColors, 3));
    fillGeometry.setIndex(fillIndices);
    const fill = new THREE.Mesh(fillGeometry, new THREE.MeshBasicMaterial({
      vertexColors: true, transparent: true, opacity: 0.24, side: THREE.DoubleSide, depthWrite: false,
    }));
    const curveGeometry = new THREE.BufferGeometry().setFromPoints(linePoints);
    curveGeometry.setAttribute('color', new THREE.Float32BufferAttribute(lineColors, 3));
    const curve = new THREE.Line(curveGeometry, new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity: 0.9,
    }));
    group.add(fill, strip, curve);
    this.spectrumObjects = [fill, strip, curve];
    this.spectrumSegments = segments;
    this.spectrumObjects.forEach(object => setDrawRange(object, 0));

    const hit = this.timing.keywords[36];
    const curveStart = shotStart + 0.30;
    const curveDuration = 0.62;
    const initialScanKey = `472:${absorbanceAt(472).toFixed(3)}`;
    this.spectrumReadoutKey = initialScanKey;
    this.spectrumReadout = this.addWorldLabel(
      35,
      `λ SCAN / 472 nm · A = ${absorbanceAt(472).toFixed(3)}`,
      1.73,
      0.275,
      's6-spectrum-readout',
      'right',
      t => smooth((t - hit.start - 0.02) / 0.28) * (0.88 + 0.12 * pulse(t, hit.start + 0.20, 0.24)),
    );
    this.spectrumReadout.style.color = PAPER;
    this.spectrumReadout.style.whiteSpace = 'nowrap';
    lycopeneData.peaks.forEach(peak => {
      const x = plotX(peak.wavelengthNm);
      const y = plotY(peak.absorbance);
      const color = wavelengthColor(peak.wavelengthNm);
      const dot = new THREE.Mesh(
        new THREE.SphereGeometry(peak.wavelengthNm === 472 ? 0.034 : 0.025, 16, 12),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0 }),
      );
      const peakDepth = 0.055 + peak.absorbance * 0.035;
      dot.position.set(x, y, peakDepth + 0.018);
      const ring = line(circlePoints(peak.wavelengthNm === 472 ? 0.085 : 0.06, 64, 0), color, 0.82);
      ring.position.set(x, y, peakDepth + 0.012);
      ring.rotation.set(-0.10, 0.16 * (peak.wavelengthNm - 472) / 128, 0);
      const guide = line([
        new THREE.Vector3(x, baseline, 0.01), new THREE.Vector3(x, y, peakDepth - 0.012),
      ], color, 0.18);
      guide.geometry.setDrawRange(0, 0);
      group.add(dot, ring, guide);
      const arrival = curveStart + curveDuration * clamp((peak.wavelengthNm - 350) / 300) - 0.04;
      this.peakMarkers.push({ dot, ring, guide, arrival, wavelength: peak.wavelengthNm });
      const peakLabel = this.addWorldAnnotation(
        35,
        peak.wavelengthNm === 472
          ? `472 nm · λmax\nA = ${peak.absorbance.toFixed(3)}`
          : `${peak.wavelengthNm} nm\nA = ${peak.absorbance.toFixed(3)}`,
        dot,
        new THREE.Vector3(0, 0.155, 0.01),
        peak.wavelengthNm === 472 ? 's6-peak-label s6-peak-strongest' : 's6-peak-label',
        'center',
        t => smooth((t - arrival - 0.04) / 0.22),
      );
      peakLabel.style.color = `#${color.clone().lerp(new THREE.Color(PAPER), 0.38).getHexString()}`;
      peakLabel.style.background = 'rgba(6, 9, 16, 0.66)';
      peakLabel.style.padding = '0.12em 0.30em';
      peakLabel.style.borderRadius = '2px';
    });

    const specimenName = this.addScreenLabel(
      35, 'SOLANUM LYCOPERSICUM', 0.06, 0.805,
      t => smooth((t - shotStart - 0.24) / 0.30),
    );
    specimenName.style.fontSize = 'clamp(8px, 0.58vw, 12px)';
    specimenName.style.color = MUTED;
    specimenName.style.letterSpacing = '0.06em';
    const peakSummary = this.addScreenLabel(
      35,
      '444 / 472 / 503 nm\n472 nm is the strongest maximum.',
      0.81,
      0.772,
      t => smooth((t - hit.start - 0.38) / 0.28),
    );
    peakSummary.style.maxWidth = '14%';
    peakSummary.style.color = MUTED;
    peakSummary.style.fontSize = 'clamp(8px, 0.56vw, 11px)';
    peakSummary.style.letterSpacing = '0.045em';
    this.buildLycopenePhotons(interior);
    this.addScreenLabel(
      35,
      `LITERATURE-CONSTRAINED RECONSTRUCTION · NOT MEASURED DATA · ${lycopeneData.citations[0].id} / ${lycopeneData.citations[1].id} · CIE 1931 2° → sRGB`,
      0.06,
      0.838,
    );
  }

  private buildLycopenePhotons(interior: THREE.Group) {
    const shotStart = this.timing.lines[35].start;
    const antioxidantHit = this.timing.keywords[36];
    const chain = new THREE.Group();
    chain.position.set(0, 0.015, 0.635);
    chain.rotation.z = -0.06;
    interior.add(chain);
    this.lycopeneChain = chain;

    const carbonMaterial = new THREE.MeshBasicMaterial({ color: '#ffd991', transparent: true, opacity: 0.92 });
    const carbons: THREE.Vector3[] = [];
    for (let i = 0; i < 22; i++) {
      const u = i / 21;
      const point = new THREE.Vector3(-0.31 + u * 0.62, (i % 2 ? 0.022 : -0.022) + Math.sin(i * 0.73) * 0.006, 0);
      carbons.push(point);
      const carbon = new THREE.Mesh(new THREE.SphereGeometry(0.0105, 10, 8), carbonMaterial);
      carbon.position.copy(point);
      chain.add(carbon);
      this.lycopeneCarbons.push(carbon);
      this.lycopeneCarbonBase.push(point.clone());
      if (i > 0) {
        if (i % 2 === 1) {
          const offset = new THREE.Vector3(0, 0.009, 0.002);
          const upper = line([carbons[i - 1].clone().add(offset), point.clone().add(offset)], RED, 0.88);
          const lower = line([carbons[i - 1].clone().sub(offset), point.clone().sub(offset)], RED, 0.88);
          chain.add(upper, lower);
          const electron = new THREE.Mesh(
            new THREE.TorusGeometry(0.017, 0.0022, 5, 24),
            new THREE.MeshBasicMaterial({ color: CYAN, transparent: true, opacity: 0.24, depthWrite: false, blending: THREE.AdditiveBlending }),
          );
          electron.position.copy(carbons[i - 1]).lerp(point, 0.5).add(new THREE.Vector3(0, 0, 0.014));
          electron.scale.set(1.45, 0.62, 1);
          chain.add(electron);
          this.lycopeneBonds.push({
            carbonA: carbon, carbonB: this.lycopeneCarbons[i - 1], rails: [upper, lower], electron,
            index: (i - 1) / 2,
          });
        } else {
          chain.add(line([carbons[i - 1], point], PAPER, 0.48));
        }
      }
    }
    for (const end of [0, 21]) {
      const point = carbons[end];
      const direction = end === 0 ? -1 : 1;
      chain.add(line([
        point,
        point.clone().add(new THREE.Vector3(direction * 0.032, 0.030, 0)),
      ], GOLD, 0.62));
    }

    const title = this.addScreenLabel(
      35,
      'π CHAIN / 11 CONJUGATED C=C\nΔE = hc/λ · π → π*',
      0.84,
      0.265,
      t => smooth((t - shotStart - 0.70) / 0.30),
    );
    title.style.maxWidth = '12%';
    title.style.color = GOLD;
    title.style.fontSize = 'clamp(7px, 0.58vw, 12px)';
    title.style.letterSpacing = '0.045em';
    styleCallout(title, GOLD, 'clamp(7px, 0.58vw, 12px)', '12%');

    const siteIndices = [4, 11, 18];
    if (lycopeneData.peaks.length !== siteIndices.length) {
      throw new Error('Lycopene photon visualization requires the 444, 472, and 503 nm peaks.');
    }
    lycopeneData.peaks.forEach((peak, index) => {
      const site = new THREE.Group();
      site.position.copy(carbons[siteIndices[index]]).add(new THREE.Vector3(0, 0, 0.018));
      const color = wavelengthColor(peak.wavelengthNm);
      site.add(
        new THREE.Mesh(new THREE.SphereGeometry(0.016, 12, 8), new THREE.MeshBasicMaterial({ color })),
        line(circlePoints(0.034, 40, 0.002), color, 0.78),
      );
      chain.add(site);
      const source = new THREE.Vector3(-0.56, 0.31 + index * 0.060, -0.40);
      const target = site.position.clone().add(new THREE.Vector3(0, 0, 0.035));
      const curve = new THREE.CubicBezierCurve3(
        source,
        source.clone().add(new THREE.Vector3(0.18, -0.02 + index * 0.02, 0.08)),
        target.clone().add(new THREE.Vector3(-0.16, 0.10 + index * 0.015, -0.06)),
        target,
      );
      const rail = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(curve.getPoints(48)),
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0, depthWrite: false }),
      );
      rail.geometry.setDrawRange(0, 0);
      const photon = new THREE.Mesh(
        new THREE.SphereGeometry(0.015 + peak.absorbance * 0.006, 12, 8),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
      );
      const flash = new THREE.Mesh(
        new THREE.TorusGeometry(0.032, 0.004, 6, 32),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
      );
      flash.position.copy(site.position).add(new THREE.Vector3(0, 0, 0.045));
      chain.add(rail, photon, flash);
      this.lycopenePhotons.push({
        curve, rail, photon, flash, site,
        start: antioxidantHit.start + 0.10 + index * 0.14,
        period: 1.18 + index * 0.08,
        phase: index * 0.19,
      });
    });
    const sites = this.addScreenLabel(
      35,
      'ABSORPTION SITES\n444 · 472 · 503 nm\n11 C=C · π → π*',
      0.145,
      0.542,
      t => smooth((t - shotStart - 0.86) / 0.26),
    );
    sites.style.maxWidth = '8.5%';
    sites.style.color = GOLD;
    sites.style.fontSize = 'clamp(7px, 0.50vw, 10px)';
    sites.style.letterSpacing = '0.03em';
    styleCallout(sites, GOLD, 'clamp(7px, 0.50vw, 10px)', '8.5%');
    const relaxation = this.addScreenLabel(
      35,
      'ABSORBED PHOTON\nelectronic excitation\n→ relaxation',
      0.145,
      0.650,
      t => smooth((t - antioxidantHit.start - 0.36) / 0.28),
    );
    relaxation.style.maxWidth = '8.5%';
    relaxation.style.color = '#e8b98c';
    relaxation.style.fontSize = 'clamp(7px, 0.50vw, 10px)';
    relaxation.style.letterSpacing = '0.03em';
    styleCallout(relaxation, '#e8b98c', 'clamp(7px, 0.50vw, 10px)', '8.5%');
    this.addReveal(chain, shotStart + 0.62, 0.58, { scaleFrom: 0.82, rotationFrom: 0.10, lift: 0.02 });
  }

  private catShape() {
    const shape = new THREE.Shape();
    shape.moveTo(-0.32, -0.64);
    shape.bezierCurveTo(-0.49, -0.49, -0.53, -0.18, -0.43, 0.14);
    shape.bezierCurveTo(-0.40, 0.25, -0.40, 0.34, -0.37, 0.40);
    shape.lineTo(-0.47, 0.69);
    shape.lineTo(-0.19, 0.50);
    shape.bezierCurveTo(-0.10, 0.54, -0.04, 0.54, 0, 0.535);
    shape.bezierCurveTo(0.04, 0.54, 0.10, 0.54, 0.19, 0.50);
    shape.lineTo(0.47, 0.69);
    shape.lineTo(0.37, 0.40);
    shape.bezierCurveTo(0.41, 0.30, 0.43, 0.20, 0.45, 0.10);
    shape.bezierCurveTo(0.53, -0.15, 0.50, -0.42, 0.37, -0.57);
    shape.closePath();
    return shape;
  }

  private catTexture(dead: boolean) {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 640;
    const context = canvas.getContext('2d')!;
    const minX = -0.55;
    const maxX = 0.76;
    const minY = -0.70;
    const maxY = 0.73;
    const px = (x: number) => (x - minX) / (maxX - minX) * canvas.width;
    const py = (y: number) => (1 - (y - minY) / (maxY - minY)) * canvas.height;
    const gradient = context.createLinearGradient(0, 0, 0, canvas.height);
    if (dead) {
      gradient.addColorStop(0, '#d6e7ff');
      gradient.addColorStop(1, '#789ac8');
    } else {
      gradient.addColorStop(0, '#d99a54');
      gradient.addColorStop(0.55, '#b9783f');
      gradient.addColorStop(1, '#8b552f');
    }
    context.fillStyle = gradient;
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.strokeStyle = dead ? '#47648e' : '#513424';
    context.fillStyle = dead ? '#47648e' : '#513424';
    context.lineCap = 'round';
    context.lineJoin = 'round';
    const stripe = (points: [number, number][], width: number) => {
      context.lineWidth = width;
      context.beginPath();
      points.forEach(([x, y], index) => index ? context.lineTo(px(x), py(y)) : context.moveTo(px(x), py(y)));
      context.stroke();
    };
    stripe([[-0.13, 0.49], [-0.12, 0.38], [-0.08, 0.32]], 13);
    stripe([[0, 0.515], [0, 0.38], [0, 0.31]], 15);
    stripe([[0.13, 0.49], [0.12, 0.38], [0.08, 0.32]], 13);
    stripe([[-0.36, 0.29], [-0.27, 0.24], [-0.21, 0.20]], 10);
    stripe([[0.36, 0.29], [0.27, 0.24], [0.21, 0.20]], 10);
    stripe([[-0.43, 0.05], [-0.32, -0.01], [-0.24, -0.04]], 12);
    stripe([[0.45, 0.04], [0.34, -0.02], [0.26, -0.05]], 12);
    stripe([[-0.47, -0.18], [-0.35, -0.22], [-0.27, -0.25]], 13);
    stripe([[0.48, -0.18], [0.36, -0.22], [0.28, -0.25]], 13);
    stripe([[-0.44, -0.38], [-0.32, -0.40], [-0.24, -0.43]], 12);
    stripe([[0.45, -0.38], [0.33, -0.40], [0.25, -0.43]], 12);
    stripe([[0.61, -0.48], [0.65, -0.40]], 10);
    stripe([[0.67, -0.57], [0.67, -0.48]], 10);

    context.strokeStyle = dead ? '#d6e7ff' : '#e9d9aa';
    context.fillStyle = dead ? '#d6e7ff' : '#e9d9aa';
    context.lineWidth = 5;
    for (const side of [-1, 1]) {
      const x = side * 0.155;
      if (dead) {
        context.beginPath();
        context.moveTo(px(x - 0.065), py(0.285));
        context.quadraticCurveTo(px(x), py(0.255), px(x + 0.065), py(0.285));
        context.stroke();
      } else {
        context.beginPath();
        context.ellipse(px(x), py(0.285), 27, 19, 0, 0, TAU);
        context.fill();
        context.fillStyle = '#26352a';
        context.beginPath();
        context.ellipse(px(x), py(0.285), 6, 15, 0, 0, TAU);
        context.fill();
        context.fillStyle = '#e9d9aa';
      }
    }
    context.fillStyle = dead ? '#9db9df' : '#c87871';
    context.beginPath();
    context.moveTo(px(-0.045), py(0.18));
    context.lineTo(px(0.045), py(0.18));
    context.lineTo(px(0), py(0.125));
    context.closePath();
    context.fill();
    context.strokeStyle = dead ? '#d6e7ff' : '#e9d9aa';
    context.lineWidth = 3;
    for (const side of [-1, 1]) {
      for (let i = 0; i < 3; i++) {
        context.beginPath();
        context.moveTo(px(side * 0.10), py(0.13 - i * 0.015));
        context.quadraticCurveTo(px(side * 0.28), py(0.16 - i * 0.035), px(side * 0.43), py(0.19 - i * 0.06));
        context.stroke();
      }
    }
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = 4;
    return texture;
  }

  private catMaskTexture() {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 640;
    const context = canvas.getContext('2d')!;
    const minX = -0.55;
    const maxX = 0.76;
    const minY = -0.70;
    const maxY = 0.73;
    const px = (x: number) => (x - minX) / (maxX - minX) * canvas.width;
    const py = (y: number) => (1 - (y - minY) / (maxY - minY)) * canvas.height;
    context.fillStyle = '#ffffff';
    context.beginPath();
    context.moveTo(px(-0.32), py(-0.64));
    context.bezierCurveTo(px(-0.49), py(-0.49), px(-0.53), py(-0.18), px(-0.43), py(0.14));
    context.bezierCurveTo(px(-0.40), py(0.25), px(-0.40), py(0.34), px(-0.37), py(0.40));
    context.lineTo(px(-0.47), py(0.69));
    context.lineTo(px(-0.19), py(0.50));
    context.bezierCurveTo(px(-0.10), py(0.54), px(-0.04), py(0.54), px(0), py(0.535));
    context.bezierCurveTo(px(0.04), py(0.54), px(0.10), py(0.54), px(0.19), py(0.50));
    context.lineTo(px(0.47), py(0.69));
    context.lineTo(px(0.37), py(0.40));
    context.bezierCurveTo(px(0.41), py(0.30), px(0.43), py(0.20), px(0.45), py(0.10));
    context.bezierCurveTo(px(0.53), py(-0.15), px(0.50), py(-0.42), px(0.37), py(-0.57));
    context.closePath();
    context.fill();
    const texture = new THREE.CanvasTexture(canvas);
    texture.minFilter = THREE.LinearFilter;
    texture.magFilter = THREE.LinearFilter;
    texture.generateMipmaps = false;
    texture.needsUpdate = true;
    return texture;
  }

  private buildQuantumCat() {
    const group = this.shots.get(37)!;
    const catStart = this.timing.lines[37].start;
    const enjoyment = this.timing.keywords[38];
    const alive = new THREE.Group();
    const dead = new THREE.Group();
    const shapeGeometry = new THREE.ExtrudeGeometry(this.catShape(), {
      depth: 0.22, bevelEnabled: true, bevelSegments: 5, steps: 1, bevelSize: 0.026, bevelThickness: 0.060, curveSegments: 24,
    });
    shapeGeometry.translate(0, 0, -0.11);
    const shapePositions = shapeGeometry.getAttribute('position') as THREE.BufferAttribute;
    const shapeUV = shapeGeometry.getAttribute('uv') as THREE.BufferAttribute;
    for (let i = 0; i < shapePositions.count; i++) {
      shapeUV.setXY(i, (shapePositions.getX(i) + 0.55) / 1.31, (shapePositions.getY(i) + 0.70) / 1.43);
    }
    shapeUV.needsUpdate = true;
    const aliveTexture = this.catTexture(false);
    const deadTexture = this.catTexture(true);
    const catMask = this.catMaskTexture();
    this.catAliveMaterial = new THREE.MeshPhysicalMaterial({
      map: aliveTexture, roughness: 0.62, metalness: 0, clearcoat: 0.18, clearcoatRoughness: 0.46,
      sheen: 0.46, sheenColor: new THREE.Color('#ffd49a'), emissive: '#4a210c', emissiveIntensity: 0.28,
      transparent: true, opacity: Math.SQRT1_2, depthWrite: false,
    });
    this.catDeadMaterial = new THREE.MeshBasicMaterial({
      map: deadTexture, color: '#79bfff', transparent: true, opacity: Math.SQRT1_2,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    const aliveMesh = new THREE.Mesh(shapeGeometry, this.catAliveMaterial);
    const deadMesh = new THREE.Mesh(shapeGeometry, this.catDeadMaterial);
    this.catAliveOutlineMaterial = new THREE.LineBasicMaterial({ color: '#ffd18b', transparent: true, opacity: 0.58 });
    this.catDeadOutlineMaterial = new THREE.LineBasicMaterial({ color: CYAN, transparent: true, opacity: 0.44 });
    const aliveOutline = new THREE.LineSegments(
      new THREE.EdgesGeometry(shapeGeometry, 28),
      this.catAliveOutlineMaterial,
    );
    const deadOutline = new THREE.LineSegments(
      new THREE.EdgesGeometry(shapeGeometry, 28),
      this.catDeadOutlineMaterial,
    );
    alive.add(aliveMesh, aliveOutline);
    dead.add(deadMesh, deadOutline);

    const tailShape = new THREE.Shape();
    tailShape.moveTo(0, 0.04);
    tailShape.bezierCurveTo(0.20, -0.04, 0.43, 0.05, 0.40, 0.22);
    tailShape.bezierCurveTo(0.37, 0.36, 0.22, 0.34, 0.25, 0.20);
    tailShape.bezierCurveTo(0.28, 0.07, 0.16, -0.05, 0, -0.06);
    tailShape.closePath();
    const tailGeometry = new THREE.ExtrudeGeometry(tailShape, {
      depth: 0.10, bevelEnabled: true, bevelSegments: 3, steps: 1, bevelSize: 0.018, bevelThickness: 0.024, curveSegments: 18,
    });
    tailGeometry.translate(0, 0, -0.05);
    const tailPositions = tailGeometry.getAttribute('position') as THREE.BufferAttribute;
    const tailUV = tailGeometry.getAttribute('uv') as THREE.BufferAttribute;
    for (let i = 0; i < tailPositions.count; i++) {
      tailUV.setXY(i, (tailPositions.getX(i) + 0.84) / 1.31, (tailPositions.getY(i) + 0.15) / 1.43);
    }
    tailUV.needsUpdate = true;
    const tailAlive = new THREE.Group();
    const tailDead = new THREE.Group();
    for (const tail of [tailAlive, tailDead]) tail.position.set(0.29, -0.55, -0.015);
    tailAlive.add(
      new THREE.Mesh(tailGeometry, aliveMesh.material),
      new THREE.LineSegments(new THREE.EdgesGeometry(tailGeometry, 28), aliveOutline.material),
    );
    tailDead.add(
      new THREE.Mesh(tailGeometry, deadMesh.material),
      new THREE.LineSegments(new THREE.EdgesGeometry(tailGeometry, 28), deadOutline.material),
    );
    alive.add(tailAlive);
    dead.add(tailDead);
    this.catTailAlive = tailAlive;
    this.catTailDead = tailDead;

    const catDetails = new THREE.Group();
    catDetails.position.z = 0.075;
    const earShape = new THREE.Shape();
    earShape.moveTo(-0.37, 0.20);
    earShape.lineTo(-0.47, 0.49);
    earShape.lineTo(-0.19, 0.30);
    earShape.closePath();
    const earGeometry = new THREE.ShapeGeometry(earShape, 8);
    const earMaterial = new THREE.MeshStandardMaterial({ color: '#a9683e', roughness: 0.72, side: THREE.DoubleSide });
    const innerEarShape = new THREE.Shape();
    innerEarShape.moveTo(-0.345, 0.255);
    innerEarShape.lineTo(-0.435, 0.445);
    innerEarShape.lineTo(-0.235, 0.325);
    innerEarShape.closePath();
    const innerEarGeometry = new THREE.ShapeGeometry(innerEarShape, 8);
    const innerEarMaterial = new THREE.MeshStandardMaterial({ color: '#bd776d', roughness: 0.66, side: THREE.DoubleSide });
    const head = new THREE.Group();
    head.position.y = 0.20;
    catDetails.add(head);
    this.catHead = head;
    const eyeMaterial = new THREE.MeshBasicMaterial({ color: '#f6e6b5', side: THREE.DoubleSide });
    const pupilMaterial = new THREE.MeshBasicMaterial({ color: '#18231c', side: THREE.DoubleSide });
    const glintMaterial = new THREE.MeshBasicMaterial({ color: PAPER, side: THREE.DoubleSide });
    for (const side of [-1, 1]) {
      const ear = new THREE.Group();
      ear.position.z = 0.105;
      const outer = new THREE.Mesh(earGeometry, earMaterial);
      outer.scale.x = side;
      const inner = new THREE.Mesh(innerEarGeometry, innerEarMaterial);
      inner.scale.x = side;
      inner.position.z = 0.004;
      ear.add(outer, inner);
      head.add(ear);
      this.catEars.push(ear);

      const eye = new THREE.Group();
      eye.position.set(side * 0.155, 0.085, 0.108);
      const iris = new THREE.Mesh(new THREE.CircleGeometry(1, 32), eyeMaterial);
      iris.scale.set(0.066, 0.045, 1);
      const pupil = new THREE.Mesh(new THREE.CircleGeometry(1, 24), pupilMaterial);
      pupil.position.z = 0.003;
      pupil.scale.set(0.018, 0.030, 1);
      const glint = new THREE.Mesh(new THREE.CircleGeometry(0.006, 12), glintMaterial);
      glint.position.set(-0.006, 0.012, 0.005);
      eye.add(iris, pupil, glint);
      head.add(eye);
      this.catEyes.push(eye);
      this.catPupils.push(pupil);
    }
    const noseShape = new THREE.Shape();
    noseShape.moveTo(-0.035, 0);
    noseShape.lineTo(0.035, 0);
    noseShape.lineTo(0, -0.032);
    noseShape.closePath();
    const nose = new THREE.Mesh(
      new THREE.ShapeGeometry(noseShape),
      new THREE.MeshBasicMaterial({ color: '#c87871', side: THREE.DoubleSide }),
    );
    nose.position.set(0, -0.014, 0.119);
    head.add(nose);
    head.add(line([
      new THREE.Vector3(0, -0.046, 0.120), new THREE.Vector3(0, -0.066, 0.120),
      new THREE.Vector3(-0.048, -0.078, 0.120),
    ], '#68402e', 0.62));
    head.add(line([
      new THREE.Vector3(0, -0.066, 0.120), new THREE.Vector3(0.048, -0.078, 0.120),
    ], '#68402e', 0.62));
    const whiskers = new THREE.Group();
    whiskers.position.set(0, -0.045, 0.122);
    const whiskerMaterial = new THREE.LineBasicMaterial({ color: '#ead9b3', transparent: true, opacity: 0.68 });
    for (const side of [-1, 1]) {
      for (let i = 0; i < 3; i++) {
        const y = (i - 1) * 0.024;
        whiskers.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(side * 0.070, y * 0.35, 0),
          new THREE.Vector3(side * 0.24, y + 0.012, 0.006),
          new THREE.Vector3(side * 0.41, y * 1.55 + 0.020, 0.002),
        ]), whiskerMaterial));
      }
    }
    head.add(whiskers);
    this.catWhiskers = whiskers;
    const eyelidMaterial = new THREE.MeshBasicMaterial({ color: '#b9783f', transparent: true, opacity: 0.96, side: THREE.DoubleSide, depthWrite: false });
    for (const side of [-1, 1]) {
      const eyelid = new THREE.Mesh(new THREE.CircleGeometry(0.068, 24), eyelidMaterial);
      eyelid.position.set(side * 0.155, 0.085, 0.116);
      eyelid.scale.set(1.02, 0.035, 1);
      head.add(eyelid);
      this.catEyelids.push(eyelid);
    }
    const collarCurve = new THREE.CubicBezierCurve3(
      new THREE.Vector3(-0.29, -0.20, 0.104),
      new THREE.Vector3(-0.12, -0.27, 0.132),
      new THREE.Vector3(0.12, -0.27, 0.132),
      new THREE.Vector3(0.29, -0.20, 0.104),
    );
    catDetails.add(new THREE.Mesh(
      new THREE.TubeGeometry(collarCurve, 24, 0.016, 8, false),
      new THREE.MeshStandardMaterial({ color: '#6e3f2b', roughness: 0.58 }),
    ));
    const bell = new THREE.Mesh(
      new THREE.SphereGeometry(0.043, 20, 14),
      new THREE.MeshPhysicalMaterial({ color: GOLD, metalness: 0.62, roughness: 0.28, clearcoat: 0.32 }),
    );
    bell.scale.y = 0.92;
    bell.position.set(0, -0.267, 0.145);
    catDetails.add(bell);
    this.catBell = bell;
    catDetails.add(line([
      new THREE.Vector3(-0.018, -0.276, 0.186), new THREE.Vector3(0.018, -0.276, 0.186),
    ], '#6b5125', 0.72));
    const pawMaterial = new THREE.MeshStandardMaterial({ color: '#b9783f', roughness: 0.72 });
    for (const side of [-1, 1]) {
      const paw = new THREE.Group();
      paw.position.set(side * 0.17, -0.55, 0.115);
      paw.userData.baseY = paw.position.y;
      const pad = new THREE.Mesh(new THREE.SphereGeometry(0.074, 18, 12), pawMaterial);
      pad.scale.set(1.18, 0.54, 0.44);
      paw.add(pad);
      for (let toe = -1; toe <= 1; toe++) {
        paw.add(line([
          new THREE.Vector3(toe * 0.026 - 0.010, -0.012, 0.031),
          new THREE.Vector3(toe * 0.026, -0.031, 0.034),
        ], '#6f432b', 0.52));
      }
      catDetails.add(paw);
      this.catPaws.push(paw);
    }
    alive.add(catDetails);
    const breathPoints = Array.from({ length: 65 }, (_, i) => {
      const angle = i / 64 * TAU;
      return new THREE.Vector3(Math.cos(angle) * 0.27, Math.sin(angle) * 0.32 - 0.12, 0.17);
    });
    this.catBreathHalo = new THREE.LineLoop(
      new THREE.BufferGeometry().setFromPoints(breathPoints),
      new THREE.LineBasicMaterial({ color: GOLD, transparent: true, opacity: 0.16, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    alive.add(this.catBreathHalo);
    alive.scale.setScalar(0.68);
    dead.scale.setScalar(0.68);
    const aliveStage = new THREE.Group();
    aliveStage.position.set(-1.24, -0.015, 0);
    aliveStage.add(alive);
    group.add(aliveStage);
    const deadStage = new THREE.Group();
    deadStage.position.set(-1.24, -0.015, 0);
    deadStage.add(dead);
    group.add(deadStage);
    this.addReveal(aliveStage, catStart + 0.02, 0.54, { scaleFrom: 0.82, rotationFrom: -0.12, lift: 0.06 });
    this.addReveal(deadStage, catStart + 0.10, 0.56, { scaleFrom: 0.82, rotationFrom: 0.12, lift: 0.06 });
    this.addReveal(aliveOutline, catStart + 0.18, 0.38, { scaleFrom: 1.04, rotationFrom: 0.06 });
    this.addReveal(deadOutline, catStart + 0.26, 0.38, { scaleFrom: 1.04, rotationFrom: -0.06 });
    this.addReveal(catDetails, catStart + 0.26, 0.40, { scaleFrom: 0.86, rotationFrom: -0.08, lift: 0.018 });
    this.catAlive = alive;
    this.catDead = dead;
    const aliveState = this.addWorldAnnotation(
      37, 'ALIVE / a = 1/√2', alive, new THREE.Vector3(-0.36, 0.40, 0.19), 's6-cat-state', 'right',
      t => smooth((t - catStart - 0.20) / 0.24),
    );
    const deadState = this.addWorldAnnotation(
      37, 'DEAD / a = 1/√2', dead, new THREE.Vector3(-0.36, -0.34, 0.19), 's6-cat-state', 'right',
      t => smooth((t - catStart - 0.30) / 0.24),
    );
    styleCallout(aliveState, GOLD, 'clamp(7px, 0.52vw, 10px)', '18%');
    styleCallout(deadState, CYAN, 'clamp(7px, 0.52vw, 10px)', '18%');

    const chamber = new THREE.Group();
    chamber.position.set(-1.24, -0.015, 0);
    const shell = new THREE.Group();
    chamber.add(shell);
    this.catChamberShell = shell;
    const box = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(1.30, 1.27, 0.68)),
      new THREE.LineBasicMaterial({ color: '#9aa9bf', transparent: true, opacity: 0.36 }),
    );
    box.position.z = -0.03;
    shell.add(box);
    this.catChamberFrames.push(box);
    const innerFrame = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(1.16, 1.13, 0.58)),
      new THREE.LineBasicMaterial({ color: VIOLET, transparent: true, opacity: 0.16, depthWrite: false }),
    );
    innerFrame.position.z = -0.05;
    shell.add(innerFrame);
    this.catChamberFrames.push(innerFrame);
    const rings = new THREE.Group();
    for (let i = 0; i < 3; i++) {
      const arc = line(
        arcPoints(0.67, i * TAU / 3, TAU * 0.27, 48),
        i === 1 ? CYAN : VIOLET,
        i === 1 ? 0.25 : 0.18,
      );
      arc.position.z = -0.13;
      arc.rotation.x = 0.12 + i * 0.11;
      arc.rotation.y = -0.16 + i * 0.15;
      rings.add(arc);
    }
    shell.add(rings);
    this.catChamberRings = rings;
    this.catChamberScan = new THREE.LineLoop(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(-0.65, 0, -0.35), new THREE.Vector3(0.65, 0, -0.35),
        new THREE.Vector3(0.65, 0, 0.32), new THREE.Vector3(-0.65, 0, 0.32),
      ]),
      new THREE.LineBasicMaterial({ color: CYAN, transparent: true, opacity: 0.28, depthWrite: false }),
    );
    this.catChamberScanGlow = new THREE.Mesh(
      new THREE.PlaneGeometry(1.30, 0.022),
      new THREE.MeshBasicMaterial({ color: CYAN, transparent: true, opacity: 0.07, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    this.catChamberScanGlow.position.z = 0.325;
    shell.add(this.catChamberScan, this.catChamberScanGlow);
    group.add(chamber);
    this.addReveal(chamber, catStart + 0.02, 0.54, { scaleFrom: 0.90, rotationFrom: 0.035, lift: 0.035 });
    this.buildCatProbabilityField(chamber);

    this.catInterference = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: {
        uMaskA: { value: catMask },
        uMaskB: { value: catMask },
        uSeparation: { value: 0.07 },
        uPurr: { value: 0 },
        uPhase: { value: 0 },
        uStrength: { value: 0 },
      },
      vertexShader: `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        varying vec2 vUv;
        uniform sampler2D uMaskA;
        uniform sampler2D uMaskB;
        uniform float uSeparation;
        uniform float uPurr;
        uniform float uPhase;
        uniform float uStrength;
        void main() {
          vec2 shift = vec2(uSeparation * 0.75 + uPurr * 0.05, 0.0);
          float a = texture2D(uMaskA, vUv - shift).a;
          float b = texture2D(uMaskB, vUv + shift).a;
          float overlap = a * b;
          float mask = a + b - overlap;
          float intensity = 0.5 + 0.5 * cos(vUv.x * 58.0 - uPhase + uSeparation * 18.0);
          float bands = smoothstep(0.08, 0.94, intensity);
          vec3 color = mix(vec3(0.28, 0.72, 0.95), vec3(1.0, 0.72, 0.30), intensity);
          float alpha = mask * (0.045 + 0.25 * bands) + overlap * (0.08 + 0.16 * intensity);
          gl_FragColor = vec4(color, alpha * uStrength);
        }
      `,
    });
    const interference = new THREE.Mesh(new THREE.PlaneGeometry(1.31, 1.43), this.catInterference);
    interference.position.set(-1.24, 0.015, 0.225);
    interference.scale.setScalar(0.68);
    group.add(interference);
    this.catInterferenceMesh = interference;

    const wavePositions = new Float32Array(321 * 3);
    const waveGeometry = new THREE.BufferGeometry();
    waveGeometry.setAttribute('position', new THREE.BufferAttribute(wavePositions, 3));
    this.catWave = new THREE.Line(waveGeometry, new THREE.LineBasicMaterial({
      color: GOLD, transparent: true, opacity: 0.88,
    }));
    this.catWavePositions = wavePositions;
    group.add(this.catWave);

    const tracerCount = 12;
    this.catTracerPositions = new Float32Array(tracerCount * 3);
    const tracerColors = new Float32Array(tracerCount * 3);
    const tracerAlphas = new Float32Array(tracerCount).fill(1);
    const tracerSizes = new Float32Array(tracerCount);
    for (let i = 0; i < tracerCount; i++) {
      const color = new THREE.Color(i < tracerCount / 2 ? GOLD : CYAN);
      tracerColors.set([color.r, color.g, color.b], i * 3);
      tracerSizes[i] = 4.2 + (i % 3) * 0.7;
    }
    const tracerGeometry = new THREE.BufferGeometry();
    tracerGeometry.setAttribute('position', new THREE.BufferAttribute(this.catTracerPositions, 3).setUsage(THREE.DynamicDrawUsage));
    tracerGeometry.setAttribute('aColor', new THREE.BufferAttribute(tracerColors, 3));
    tracerGeometry.setAttribute('aAlpha', new THREE.BufferAttribute(tracerAlphas, 1));
    tracerGeometry.setAttribute('aSize', new THREE.BufferAttribute(tracerSizes, 1));
    this.catTracers = new THREE.Points(tracerGeometry, makeGlowMaterial(0));
    this.catTracers.frustumCulled = false;
    group.add(this.catTracers);
    const purrStart = this.timing.lines[38].start + 0.12;
    const amplitudeSpecs = [
      {
        color: GOLD,
        curve: new THREE.CubicBezierCurve3(
          new THREE.Vector3(-1.385, 0.20, 0.18),
          new THREE.Vector3(-1.31, 0.49, 0.20),
          new THREE.Vector3(-1.17, 0.49, 0.20),
          new THREE.Vector3(-1.095, 0.20, 0.18),
        ),
      },
      {
        color: CYAN,
        curve: new THREE.CubicBezierCurve3(
          new THREE.Vector3(-1.095, -0.24, -0.10),
          new THREE.Vector3(-1.17, -0.47, -0.08),
          new THREE.Vector3(-1.31, -0.47, -0.08),
          new THREE.Vector3(-1.385, -0.24, -0.10),
        ),
      },
    ];
    amplitudeSpecs.forEach((spec, index) => {
      const rail = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(spec.curve.getPoints(64)),
        new THREE.LineBasicMaterial({ color: spec.color, transparent: true, opacity: 0, depthWrite: false }),
      );
      rail.geometry.setDrawRange(0, 0);
      const packetMaterial = new THREE.MeshBasicMaterial({
        color: spec.color, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending,
      });
      const packet = new THREE.Mesh(new THREE.TorusGeometry(0.032, 0.006, 7, 28), packetMaterial);
      const trailGeometry = new THREE.TorusGeometry(0.024, 0.0035, 5, 20);
      for (let trail = 1; trail <= 4; trail++) {
        const echo = new THREE.Mesh(trailGeometry, packetMaterial);
        echo.position.z = -trail * 0.016;
        echo.scale.setScalar(1 - trail * 0.13);
        packet.add(echo);
      }
      packet.scale.setScalar(0.001);
      group.add(rail, packet);
      const start = catStart + 0.42 + index * 0.06;
      const period = 0.86 + index * 0.10;
      this.catAmplitudePackets.push({
        curve: spec.curve, rail, packet,
        start,
        period,
        phase: 0.5 - modulo01((enjoyment.start - start) / period),
      });
    });
    const purrRail = new THREE.Group();
    purrRail.add(line([
      new THREE.Vector3(-1.82, -0.47, 0.02), new THREE.Vector3(-0.66, -0.47, 0.02),
    ], '#7c8797', 0.22));
    group.add(purrRail);
    this.addReveal(purrRail, purrStart - 0.04, 0.42, { scaleFrom: 0.96, lift: 0.018 });
    this.addWorldLabel(
      37, 'TABBY / CLOSED BOX', -1.88, 0.49, 's6-cat-title', 'left',
      t => smooth((t - catStart - 0.06) / 0.26) * (1 - 0.18 * smooth((t - purrStart) / 0.42)),
    );
    const noObservation = this.addScreenLabel(
      37, 'NO OBSERVATION', 0.06, 0.805,
      t => smooth((t - catStart - 0.24) / 0.24),
    );
    noObservation.style.maxWidth = '12%';
    noObservation.style.fontSize = 'clamp(8px, 0.56vw, 11px)';
    noObservation.style.color = MUTED;
    const purrNote = this.addScreenLabel(
      37,
      '26 Hz FUNDAMENTAL + 52 Hz HARMONIC',
      0.06,
      0.775,
      t => smooth((t - purrStart + 0.04) / 0.24) * (0.92 + 0.08 * pulse(t, enjoyment.start, 0.18)),
    );
    purrNote.style.maxWidth = '22%';
    purrNote.style.fontSize = 'clamp(8px, 0.56vw, 11px)';
    purrNote.style.color = MUTED;
    styleCallout(purrNote, MUTED, 'clamp(8px, 0.56vw, 11px)', '22%');

    const bloch = new THREE.Group();
    bloch.position.set(1.07, 0.105, 0);
    bloch.rotation.set(0.24, -0.30, 0);
    const radius = 0.36;
    const sphereMaterial = new THREE.LineBasicMaterial({ color: '#91a0b6', transparent: true, opacity: 0.34 });
    const grid = new THREE.Group();
    grid.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(circlePoints(radius, 96).slice(0, -1)), sphereMaterial));
    const xz = Array.from({ length: 97 }, (_, i) => {
      const a = i / 96 * TAU;
      return new THREE.Vector3(Math.cos(a) * radius, 0, Math.sin(a) * radius);
    });
    const yz = Array.from({ length: 97 }, (_, i) => {
      const a = i / 96 * TAU;
      return new THREE.Vector3(0, Math.cos(a) * radius, Math.sin(a) * radius);
    });
    grid.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(xz), sphereMaterial));
    grid.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(yz), sphereMaterial));
    bloch.add(grid);
    this.catBlochGrid = grid;
    bloch.add(line([new THREE.Vector3(0, 0, -0.46), new THREE.Vector3(0, 0, 0.46)], PAPER, 0.36));
    const phaseRing = new THREE.Group();
    phaseRing.position.x = radius;
    const phaseCircle = circlePoints(0.078, 48).slice(0, -1).map(point => new THREE.Vector3(0, point.x, point.y));
    phaseRing.add(new THREE.LineLoop(
      new THREE.BufferGeometry().setFromPoints(phaseCircle),
      new THREE.LineBasicMaterial({ color: VIOLET, transparent: true, opacity: 0.72, depthWrite: false }),
    ));
    const phaseBead = new THREE.Mesh(
      new THREE.SphereGeometry(0.018, 14, 10),
      new THREE.MeshBasicMaterial({ color: GOLD, transparent: true, opacity: 0.92, blending: THREE.AdditiveBlending, depthWrite: false }),
    );
    phaseBead.position.y = 0.078;
    phaseRing.add(phaseBead);
    bloch.add(phaseRing);
    this.catBlochPhaseRing = phaseRing;
    this.catBlochPhaseBead = phaseBead;
    // Keep the Bloch vector fixed at +x; only the phase collar and reference grid evolve.
    const vector = new THREE.Group();
    vector.add(line([new THREE.Vector3(), new THREE.Vector3(radius, 0, 0)], GOLD, 0.95));
    const arrow = new THREE.Mesh(
      new THREE.ConeGeometry(0.035, 0.10, 16),
      new THREE.MeshBasicMaterial({ color: GOLD }),
    );
    arrow.rotation.z = -Math.PI / 2;
    arrow.position.x = radius;
    vector.add(arrow);
    bloch.add(vector);
    const tip = new THREE.Mesh(
      new THREE.TorusGeometry(0.056, 0.006, 6, 28),
      new THREE.MeshBasicMaterial({ color: GOLD, transparent: true, opacity: 0.68, blending: THREE.AdditiveBlending, depthWrite: false }),
    );
    tip.rotation.y = Math.PI / 2;
    tip.position.x = radius;
    bloch.add(tip);
    this.catBlochTip = tip;
    group.add(bloch);
    this.addReveal(bloch, catStart + 0.28, 0.52, { scaleFrom: 0.86, rotationFrom: -0.10, lift: 0.035 });
    this.blochVector = vector;

    this.addWorldEquation(
      37,
      String.raw`|\psi\rangle=\frac{|\mathrm{alive}\rangle+|\mathrm{dead}\rangle}{\sqrt{2}}`,
      0.41,
      0.51,
      true,
      's6-superposition',
      t => smooth((t - catStart - 0.18) / 0.30),
    );
    this.addWorldAnnotation(
      37, '|0⟩ = ALIVE', bloch, new THREE.Vector3(0, radius + 0.14, 0), 's6-bloch-label', 'center',
      t => smooth((t - catStart - 0.34) / 0.24),
    );
    this.addWorldAnnotation(
      37, '|1⟩ = DEAD', bloch, new THREE.Vector3(-radius - 0.13, -radius + 0.06, 0), 's6-bloch-label', 'right',
      t => smooth((t - catStart - 0.42) / 0.24),
    );
    this.addWorldAnnotation(
      37, '|+⟩', bloch, new THREE.Vector3(radius + 0.11, 0, 0), 's6-bloch-state', 'center',
      t => smooth((t - catStart - 0.48) / 0.22),
    );
    this.addWorldLabel(
      37, 'BLOCH VECTOR / (1, 0, 0)', 0.64, -0.30, 's6-bloch-note', 'right',
      t => smooth((t - catStart - 0.50) / 0.24),
    );

    const barBaseline = -0.55;
    const barHeight = 0.20;
    const probabilityFrame = new THREE.Group();
    group.add(probabilityFrame);
    this.addReveal(probabilityFrame, catStart + 0.30, 0.46, { scaleFrom: 0.96, lift: 0.022 });
    for (let i = 0; i < 2; i++) {
      const x = 0.77 + i * 0.60;
      const color = i === 0 ? GOLD : CYAN;
      probabilityFrame.add(line([
        new THREE.Vector3(x - 0.15, barBaseline, 0),
        new THREE.Vector3(x - 0.15, barBaseline + barHeight * 2, 0),
        new THREE.Vector3(x + 0.15, barBaseline + barHeight * 2, 0),
        new THREE.Vector3(x + 0.15, barBaseline, 0),
        new THREE.Vector3(x - 0.15, barBaseline, 0),
      ], color, 0.35));
      const fillGeometry = new THREE.PlaneGeometry(0.27, barHeight);
      fillGeometry.translate(0, barHeight / 2, 0);
      const fill = new THREE.Mesh(
        fillGeometry,
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.72 }),
      );
      fill.position.set(x, barBaseline, 0.015);
      group.add(fill);
      this.probabilityFills.push(fill);
      this.addWorldLabel(
        37,
        i === 0 ? 'P(ALIVE) = ½' : 'P(DEAD) = ½',
        i === 0 ? x - 0.20 : x + 0.19,
        barBaseline + barHeight / 2,
        's6-probability',
        i === 0 ? 'right' : 'left',
        t => smooth((t - catStart - 0.38 - i * 0.08) / 0.24),
      );
    }
    this.addScreenLabel(
      37,
      'Equal amplitudes: |1/√2|² = 1/2 · interference intensity ∝ 1 + cos Δφ · purr shown at its physical 26 Hz rate',
      0.06,
      0.838,
    );
  }

  private buildCatProbabilityField(chamber: THREE.Group) {
    const group = this.shots.get(37)!;
    const catStart = this.timing.lines[37].start;
    const field = new THREE.Group();
    chamber.add(field);
    const count = 360;
    this.catProbabilityBase = new Float32Array(count * 3);
    this.catProbabilityPositions = new Float32Array(count * 3);
    this.catProbabilityAlphas = new Float32Array(count);
    this.catProbabilityWeights = new Float32Array(count);
    this.catProbabilityPhases = new Float32Array(count);
    this.catProbabilityRadii = new Float32Array(count);
    const colors = new Float32Array(count * 3);
    const sizes = new Float32Array(count);
    const random = mulberry32(0x371337);
    const gold = new THREE.Color(GOLD);
    const cyan = new THREE.Color(CYAN);
    for (let i = 0; i < count; i++) {
      const lobe = i % 2;
      const angle = random() * TAU;
      const radius = Math.sqrt(random());
      const color = lobe === 0 ? gold : cyan;
      const x = (lobe === 0 ? -0.145 : 0.145) + Math.cos(angle) * radius * 0.27;
      const y = Math.sin(angle) * radius * 0.43 + 0.015;
      const z = (random() - 0.5) * (0.20 + radius * 0.30);
      this.catProbabilityBase.set([x, y, z], i * 3);
      this.catProbabilityPositions.set([x, y, z], i * 3);
      this.catProbabilityWeights[i] = 0.30 + 0.70 * (1 - radius * 0.72);
      this.catProbabilityPhases[i] = random() * TAU;
      this.catProbabilityRadii[i] = radius;
      colors.set([color.r, color.g, color.b], i * 3);
      sizes[i] = 2.8 + random() * 2.8;
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(this.catProbabilityPositions, 3).setUsage(THREE.DynamicDrawUsage));
    geometry.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
    geometry.setAttribute('aAlpha', new THREE.BufferAttribute(this.catProbabilityAlphas, 1).setUsage(THREE.DynamicDrawUsage));
    geometry.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));
    this.catProbability = new THREE.Points(geometry, makeGlowMaterial(0));
    this.catProbability.frustumCulled = false;
    field.add(this.catProbability);
    for (const side of [-1, 1]) {
      const shell = new THREE.Mesh(
        new THREE.SphereGeometry(0.36, 18, 12),
        new THREE.MeshBasicMaterial({ color: side < 0 ? GOLD : CYAN, wireframe: true, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
      );
      shell.scale.set(0.78, 1.18, 0.62);
      shell.position.set(side * 0.145, 0.015, -0.02);
      field.add(shell);
      this.catProbabilityShells.push(shell);
    }
    this.addReveal(field, catStart + 0.24, 0.46, { scaleFrom: 0.84, rotationFrom: -0.08, lift: 0.025 });

    for (let wave = 0; wave < 2; wave++) {
      const positions = new Float32Array(129 * 3);
      const phaseGeometry = new THREE.BufferGeometry();
      phaseGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3).setUsage(THREE.DynamicDrawUsage));
      const phaseWave = new THREE.Line(
        phaseGeometry,
        new THREE.LineBasicMaterial({ color: wave === 0 ? GOLD : CYAN, transparent: true, opacity: 0, depthWrite: false }),
      );
      phaseWave.geometry.setDrawRange(0, 0);
      group.add(phaseWave);
      this.catPhaseWaves.push(phaseWave);
      this.catPhasePositions.push(positions);
    }
    const fieldLabel = this.addWorldAnnotation(
      37,
      'PROBABILITY FIELD / |ψ|²\nclosed box · no outcome selected',
      chamber,
      new THREE.Vector3(0.57, -0.28, 0.14),
      's6-probability-field',
      'left',
      t => smooth((t - catStart - 0.38) / 0.26),
    );
    styleCallout(fieldLabel, '#c5d3e3', 'clamp(7px, 0.56vw, 11px)', '25%');
    const phaseLabel = this.addWorldLabel(
      37, 'RELATIVE PHASE / Δφ', -0.04, 0.205, 's6-phase-label', 'center',
      t => smooth((t - catStart - 0.34) / 0.24),
    );
    styleCallout(phaseLabel, PAPER, 'clamp(7px, 0.55vw, 11px)', '22%');
    this.catPhaseLabel = phaseLabel;
    this.addWorldEquation(
      37,
      String.raw`I\propto 1+\cos\Delta\phi`,
      -0.30,
      0.02,
      false,
      's6-phase-equation',
      t => smooth((t - catStart - 0.42) / 0.26),
    );
    const normalization = this.addWorldLabel(
      37, 'P(ALIVE) + P(DEAD) = 1', -0.04, -0.47, 's6-probability-normalization', 'center',
      t => smooth((t - catStart - 0.48) / 0.26),
    );
    styleCallout(normalization, '#c5d3e3', 'clamp(7px, 0.55vw, 11px)', '24%');
  }

  private buildExistenceProof() {
    const group = this.shots.get(39)!;
    const center = new THREE.Vector3(-1.27, -0.055, 0.02);
    const radius = 0.57;
    const proofStart = this.timing.lines[39].start;
    const uniquenessStart = this.timing.lines[40].start;
    const existence = this.timing.keywords[40];
    const frame = new THREE.Group();
    frame.position.copy(center);
    frame.add(line(circlePoints(radius, 128, 0), '#9ba8ba', 0.48));
    frame.add(line(circlePoints(radius + 0.085, 128, -0.03), VIOLET, 0.12));
    frame.add(line([
      new THREE.Vector3(-radius - 0.14, 0, -0.02),
      new THREE.Vector3(radius + 0.14, 0, -0.02),
    ], '#77859a', 0.12));
    frame.add(line([
      new THREE.Vector3(0, -radius - 0.14, -0.02),
      new THREE.Vector3(0, radius + 0.14, -0.02),
    ], '#77859a', 0.12));
    frame.add(line([
      new THREE.Vector3(0, 0, -radius - 0.14),
      new THREE.Vector3(0, 0, radius + 0.14),
    ], '#77859a', 0.12));
    const domainXZ = circlePoints(radius, 128, 0).slice(0, -1).map(point => new THREE.Vector3(point.x, 0, point.y));
    const domainYZ = circlePoints(radius, 128, 0).slice(0, -1).map(point => new THREE.Vector3(0, point.x, point.y));
    frame.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(domainXZ), new THREE.LineBasicMaterial({ color: '#77859a', transparent: true, opacity: 0.10 })));
    frame.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(domainYZ), new THREE.LineBasicMaterial({ color: '#77859a', transparent: true, opacity: 0.10 })));
    this.proofFrame = frame;
    this.proofConstruction = line(arcPoints(radius + 0.13, -Math.PI / 2, TAU, 96, PROOF_PLANE), GOLD, 0.58);
    this.proofConstruction.geometry.setDrawRange(0, 0);
    this.proofConstructionNode = new THREE.Mesh(
      new THREE.SphereGeometry(0.027, 14, 10),
      new THREE.MeshBasicMaterial({ color: GOLD, transparent: true, opacity: 0, depthWrite: false }),
    );
    this.proofConstructionNode.scale.setScalar(0.001);
    frame.add(this.proofConstruction, this.proofConstructionNode);
    group.add(frame);
    this.addReveal(frame, proofStart, 0.72, { scaleFrom: 0.90, rotationFrom: 0.08, lift: 0.04 });
    this.buildProofBoard(group, center);

    const witness = new THREE.Group();
    const witnessDot = new THREE.Mesh(
      new THREE.SphereGeometry(0.052, 20, 16),
      new THREE.MeshBasicMaterial({ color: GOLD }),
    );
    const witnessRing = line(circlePoints(0.115, 64, 0), GOLD, 0.72);
    witness.add(witnessDot, witnessRing);
    const witnessArcPoints = arcPoints(0.165, -2.5, 4.15, 64, new THREE.Euler(0.34, -0.18, 0));
    const uniquenessArcPoints = arcPoints(0.225, 0.72, 3.85, 64, new THREE.Euler(-0.42, 0.30, 0));
    const witnessArc = line(witnessArcPoints, GOLD, 0.76);
    const uniquenessArc = line(uniquenessArcPoints, CYAN, 0.68);
    const witnessArcHead = new THREE.Mesh(
      new THREE.SphereGeometry(0.018, 12, 8),
      new THREE.MeshBasicMaterial({ color: GOLD, transparent: true, opacity: 0, depthWrite: false }),
    );
    const uniquenessArcHead = new THREE.Mesh(
      new THREE.SphereGeometry(0.018, 12, 8),
      new THREE.MeshBasicMaterial({ color: CYAN, transparent: true, opacity: 0, depthWrite: false }),
    );
    witnessArcHead.scale.setScalar(0.001);
    uniquenessArcHead.scale.setScalar(0.001);
    witness.add(witnessArc, uniquenessArc, witnessArcHead, uniquenessArcHead);
    witnessArc.geometry.setDrawRange(0, 0);
    uniquenessArc.geometry.setDrawRange(0, 0);
    this.proofArcs.push(
      { line: witnessArc, curve: new THREE.CatmullRomCurve3(witnessArcPoints), head: witnessArcHead, segments: 64, delay: 0.24, uniqueness: false },
      { line: uniquenessArc, curve: new THREE.CatmullRomCurve3(uniquenessArcPoints), head: uniquenessArcHead, segments: 64, delay: 0.06, uniqueness: true },
    );
    const witnessStage = new THREE.Group();
    witnessStage.position.copy(center);
    witnessStage.add(witness);
    this.proofOrbits = new OrbitalRig(this.scene, { radius: 0.82, color: GOLD, packets: 18 });
    this.proofOrbits.group.position.set(0, -0.09, -0.02);
    witnessStage.add(this.proofOrbits.group);
    group.add(witnessStage);
    this.addReveal(witnessStage, proofStart + 0.18, 0.62, { scaleFrom: 0.74, rotationFrom: -0.14, lift: 0.045 });
    this.proofWitness = witness;

    const candidateStart = center.clone().add(new THREE.Vector3(0.49, 0.27, 0.24));
    const candidateControl = center.clone().add(new THREE.Vector3(0.39, 0.50, 0.38));
    this.proofCandidatePath = new THREE.QuadraticBezierCurve3(candidateStart, candidateControl, center.clone());
    const path = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(this.proofCandidatePath.getPoints(80)),
      new THREE.LineDashedMaterial({ color: CYAN, transparent: true, opacity: 0.30, dashSize: 0.035, gapSize: 0.025 }),
    );
    path.computeLineDistances();
    group.add(path);
    this.addReveal(path, uniquenessStart, 0.34, { scaleFrom: 0.98, rotationFrom: -0.025, lift: 0.018 });
    this.proofCandidate = new THREE.Mesh(
      new THREE.SphereGeometry(0.038, 16, 12),
      new THREE.MeshBasicMaterial({ color: CYAN, transparent: true, opacity: 0.9 }),
    );
    this.proofCandidate.position.copy(candidateStart);
    this.proofCandidate.scale.setScalar(0.001);
    group.add(this.proofCandidate);
    this.proofCandidateLabel = this.label('y', 0, 0, 's6-proof-candidate');
    this.proofCandidateLabel.style.opacity = '0';
    this.proofCandidateLabel.style.visibility = 'hidden';

    const evidenceStart = new THREE.Vector3(-2.04, -0.49, -0.12);
    const evidenceCurve = new THREE.QuadraticBezierCurve3(
      evidenceStart,
      new THREE.Vector3(-1.83, -0.20, 0.24),
      center.clone(),
    );
    this.proofEvidenceCurve = evidenceCurve;
    this.proofEvidence = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(evidenceCurve.getPoints(64)),
      new THREE.LineBasicMaterial({ color: RED, transparent: true, opacity: 0 }),
    );
    this.proofEvidence.geometry.setDrawRange(0, 0);
    group.add(this.proofEvidence);
    const evidenceDot = new THREE.Mesh(
      new THREE.SphereGeometry(0.035, 16, 12),
      new THREE.MeshBasicMaterial({ color: RED }),
    );
    evidenceDot.position.copy(evidenceStart);
    evidenceDot.scale.setScalar(0.001);
    group.add(evidenceDot);
    this.proofEvidenceDot = evidenceDot;

    this.addWorldAnnotation(
      39, 'DOMAIN 𝒟 / GODS OF WORLD W', frame, new THREE.Vector3(-0.67, 0.50, 0.03), 's6-proof-title', 'left',
      t => smooth((t - proofStart - 0.08) / 0.34),
    );
    this.addWorldAnnotation(
      39, 'x₀', witnessStage, new THREE.Vector3(0.085, 0.085, 0.13), 's6-witness-label', 'left',
      t => smooth((t - proofStart - 0.44) / 0.26),
    );
    const evidenceLabel = this.addWorldAnnotation(
      39, 'YOU / EVIDENCE', group, evidenceStart.clone().add(new THREE.Vector3(-0.02, -0.02, 0.04)), 's6-evidence-label', 'left',
      t => smooth((t - proofStart - 0.58) / 0.28),
    );
    styleCallout(evidenceLabel, '#d6a09a', 'clamp(7px, 0.52vw, 10px)', '12%');

    const line39 = this.timing.lines[39];
    const line40 = this.timing.lines[40];
    this.addScreenEquation(
      39,
      String.raw`\exists x\,\bigl(P(x)\land\forall y\,(P(y)\rightarrow y=x)\bigr)`,
      0.53,
      0.27,
      true,
      's6-theorem',
    );
    const definition = this.addScreenLabel(
      39,
      'P(x) ≡ “x is the god of world W”',
      0.53,
      0.335,
      t => smooth((t - line39.start - 0.12) / 0.34),
    );
    definition.style.color = PAPER;
    definition.style.fontFamily = "'IBM Plex Serif', serif";
    definition.style.fontSize = 'clamp(13px, 1.25vw, 24px)';
    definition.style.textTransform = 'none';

    const existenceHeader = this.addScreenLabel(
      39,
      '01 / EXISTENCE — CONSTRUCT A WITNESS',
      0.53,
      0.405,
      t => smooth((t - line39.start - 0.28) / 0.30),
    );
    existenceHeader.style.color = GOLD;
    this.addScreenEquation(
      39,
      String.raw`x_0=\mathrm{me},\qquad P(x_0)`,
      0.53,
      0.45,
      false,
      's6-proof-step',
      t => smooth((t - line39.start - 0.46) / 0.32),
    );
    const evidence = this.addScreenLabel(
      39,
      'P(x₀): W₀ is my world · you ∈ W₀.',
      0.53,
      0.505,
      t => smooth((t - line39.start - 0.70) / 0.32),
    );
    evidence.style.color = '#d6a09a';

    const uniquenessHeader = this.addScreenLabel(
      39,
      '02 / UNIQUENESS — TAKE AN ARBITRARY y',
      0.53,
      0.575,
      t => smooth((t - line40.start - 0.04) / 0.28),
    );
    uniquenessHeader.style.color = CYAN;
    this.addScreenEquation(
      39,
      String.raw`P(y)\ \Longrightarrow\ y=x_0`,
      0.53,
      0.62,
      false,
      's6-proof-step',
      t => smooth((t - line40.start - 0.18) / 0.30),
    );
    const premise = this.addScreenLabel(
      39,
      'PREMISE A / ONE AUTHOR PER WORLD',
      0.53,
      0.675,
      t => smooth((t - line40.start - 0.42) / 0.28),
    );
    premise.style.color = MUTED;
    this.addScreenEquation(
      39,
      String.raw`\forall u\,\forall v\,\bigl(P(u)\land P(v)\rightarrow u=v\bigr)`,
      0.53,
      0.715,
      false,
      's6-axiom',
      t => smooth((t - line40.start - 0.62) / 0.30),
    );

    this.proofConclusion = this.addScreenEquation(
      39,
      String.raw`\therefore\ \exists!x\,P(x)`,
      0.55,
      0.79,
      true,
      's6-conclusion',
      t => smooth((t - existence.start) / 0.24),
    );
    this.qed = this.label('QED', 0.86, 0.79, 's6-qed');
    this.qed.style.padding = '0.18em 0.42em';
    this.qed.style.border = `2px solid ${GOLD}`;
    this.qed.style.color = GOLD;
    this.qed.style.fontFamily = "'IBM Plex Serif', serif";
    this.qed.style.fontSize = 'clamp(20px, 2.4vw, 46px)';
    this.qed.style.fontWeight = '600';
    this.qed.style.letterSpacing = '0.12em';
    this.qed.style.textTransform = 'none';
    this.qed.style.transformOrigin = 'center';
    this.worldLabels.push({
      el: this.qed,
      shot: 39,
      x: 0,
      y: 0,
      screen: { x: 0.86, y: 0.79 },
      anchor: 'center',
      gate: t => smooth((t - existence.start) / 0.22),
    });
    this.addScreenLabel(
      39,
      'PROOF FORMAT / ∃! UNIQUENESS · EXISTENCE FIRST, THEN UNIQUENESS · QED ON “EXISTENCE”',
      0.06,
      0.838,
    );
  }

  private buildProofBoard(group: THREE.Group, center: THREE.Vector3) {
    const proofStart = this.timing.lines[39].start;
    const uniquenessStart = this.timing.lines[40].start;
    const existence = this.timing.keywords[40];
    const board = new THREE.Group();
    board.position.set(center.x, center.y + 0.02, -0.28);
    board.rotation.copy(PROOF_PLANE);
    group.add(board);
    board.scale.setScalar(0.84);
    this.proofBoard = board;

    const backing = new THREE.Mesh(
      new THREE.PlaneGeometry(2.38, 1.38),
      new THREE.MeshBasicMaterial({ color: '#0d1522', transparent: true, opacity: 0.38, side: THREE.DoubleSide, depthWrite: false }),
    );
    board.add(backing);
    board.add(line([
      new THREE.Vector3(-1.19, -0.69, 0.005), new THREE.Vector3(1.19, -0.69, 0.005),
      new THREE.Vector3(1.19, 0.69, 0.005), new THREE.Vector3(-1.19, 0.69, 0.005),
      new THREE.Vector3(-1.19, -0.69, 0.005),
    ], '#66778e', 0.34));
    for (let x = -1.05; x <= 1.051; x += 0.21) {
      board.add(line([new THREE.Vector3(x, -0.66, -0.004), new THREE.Vector3(x, 0.66, -0.004)], '#53657d', 0.085));
    }
    for (let y = -0.63; y <= 0.631; y += 0.21) {
      board.add(line([new THREE.Vector3(-1.16, y, -0.004), new THREE.Vector3(1.16, y, -0.004)], '#53657d', 0.085));
    }

    const candidatePositions = [
      new THREE.Vector3(-0.88, 0.23, 0.025),
      new THREE.Vector3(-0.86, -0.20, 0.025),
      new THREE.Vector3(0.76, 0.27, 0.025),
      new THREE.Vector3(0.93, -0.02, 0.025),
      new THREE.Vector3(0.73, -0.27, 0.025),
    ];
    const candidateNames = ['z₁', 'z₂', 'y', 'z₃', 'z₄'];
    candidatePositions.forEach((position, index) => {
      const candidate = new THREE.Mesh(
        new THREE.OctahedronGeometry(index === 2 ? 0.034 : 0.026, 0),
        new THREE.MeshBasicMaterial({ color: index === 2 ? CYAN : '#8797aa', transparent: true, opacity: index === 2 ? 0.78 : 0.42 }),
      );
      candidate.position.copy(position);
      board.add(candidate);
      this.proofCandidateNodes.push(candidate);
      const halo = line(circlePoints(index === 2 ? 0.078 : 0.058, 32, 0), index === 2 ? CYAN : '#8797aa', 0);
      halo.position.copy(position);
      halo.position.z += 0.020;
      halo.geometry.setDrawRange(0, 0);
      board.add(halo);
      this.proofScopePulses.push({ halo, start: uniquenessStart + 0.10 + index * 0.115 });
      if (index < 3) {
        const label = this.addWorldAnnotation(
          39, candidateNames[index], candidate, new THREE.Vector3(0, 0.065, 0.01), 's6-proof-domain-node', 'center',
          t => smooth((t - (index === 2 ? uniquenessStart + 0.04 : proofStart + 0.42 + index * 0.07)) / 0.24),
        );
        styleCallout(label, index === 2 ? CYAN : MUTED, 'clamp(7px, 0.52vw, 10px)', '8%');
      }
    });

    this.proofScopeCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-1.04, -0.36, 0.060),
      new THREE.Vector3(-1.04, 0.40, 0.060),
      new THREE.Vector3(1.08, 0.40, 0.060),
      new THREE.Vector3(1.08, -0.36, 0.060),
    ], true, 'centripetal');
    this.proofScope = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(this.proofScopeCurve.getPoints(80)),
      new THREE.LineBasicMaterial({ color: CYAN, transparent: true, opacity: 0, depthWrite: false }),
    );
    this.proofScope.geometry.setDrawRange(0, 0);
    this.proofScopeHead = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.026, 0),
      new THREE.MeshBasicMaterial({ color: CYAN, transparent: true, opacity: 0, depthWrite: false }),
    );
    this.proofScopeHead.scale.setScalar(0.001);
    board.add(this.proofScope, this.proofScopeHead);

    const addRail = (
      points: THREE.Vector3[],
      color: string,
      start: number,
      duration: number,
    ) => {
      const curve = new THREE.CatmullRomCurve3(points);
      const rail = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(curve.getPoints(64)),
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0, depthWrite: false }),
      );
      rail.geometry.setDrawRange(0, 0);
      const packet = new THREE.Mesh(
        new THREE.SphereGeometry(0.024, 12, 8),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }),
      );
      const head = new THREE.Mesh(
        new THREE.ConeGeometry(0.030, 0.085, 10),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0, depthWrite: false }),
      );
      head.position.copy(points[points.length - 1]);
      head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), curve.getTangent(1).normalize());
      board.add(rail, packet, head);
      this.proofRails.push({ curve, line: rail, packet, head, start, duration });
    };
    addRail([
      new THREE.Vector3(-0.96, -0.36, 0.035),
      new THREE.Vector3(-0.64, -0.24, 0.075),
      new THREE.Vector3(-0.31, 0.10, 0.11),
      new THREE.Vector3(0, 0, 0.13),
    ], GOLD, proofStart + 0.24, 0.72);
    addRail([
      new THREE.Vector3(0.86, 0.28, 0.035),
      new THREE.Vector3(0.66, 0.04, 0.075),
      new THREE.Vector3(0.35, -0.20, 0.11),
      new THREE.Vector3(0, 0, 0.13),
    ], CYAN, uniquenessStart + 0.08, Math.max(0.48, existence.start - uniquenessStart - 0.24));

    const existenceLabel = this.addWorldAnnotation(
      39, '∃ x₀ ∈ 𝒟 · P(x₀)', board, new THREE.Vector3(-0.61, 0.45, 0.06), 's6-quantifier-rail', 'right',
      t => smooth((t - proofStart - 0.34) / 0.28),
    );
    styleCallout(existenceLabel, GOLD, 'clamp(7px, 0.55vw, 11px)', '25%');
    const uniquenessLabel = this.addWorldAnnotation(
      39, '∀ y ∈ 𝒟 · P(y) ⇒ y=x₀', board, new THREE.Vector3(0.61, 0.45, 0.06), 's6-quantifier-rail', 'left',
      t => smooth((t - uniquenessStart - 0.14) / 0.28),
    );
    styleCallout(uniquenessLabel, CYAN, 'clamp(7px, 0.55vw, 11px)', '28%');
    const boardTitle = this.addWorldAnnotation(
      39, 'SPATIAL PROOF BOARD / WORLD W', board, new THREE.Vector3(0.52, 0.60, 0.05), 's6-proof-board-title', 'center',
      t => smooth((t - proofStart - 0.12) / 0.28),
    );
    styleCallout(boardTitle, PAPER, 'clamp(7px, 0.55vw, 11px)', '34%');

    const axiom = new THREE.Mesh(
      new THREE.PlaneGeometry(0.54, 0.20),
      new THREE.MeshBasicMaterial({ color: '#182234', transparent: true, opacity: 0.72, side: THREE.DoubleSide, depthWrite: false }),
    );
    axiom.position.set(0.60, -0.49, 0.045);
    board.add(axiom);
    this.addReveal(axiom, uniquenessStart + 0.26, 0.34, { scaleFrom: 0.88, rotationFrom: 0.04, lift: 0.012 });
    const axiomLabel = this.addWorldAnnotation(
      39, 'AXIOM A\none author / world', axiom, new THREE.Vector3(0, 0, 0.015), 's6-proof-axiom-card', 'center',
      t => smooth((t - uniquenessStart - 0.34) / 0.28),
    );
    styleCallout(axiomLabel, MUTED, 'clamp(7px, 0.50vw, 9px)', '20%');

    this.proofQedLine = line([
      new THREE.Vector3(0.47, 0.38, 0.15),
      new THREE.Vector3(1.01, 0.38, 0.15),
      new THREE.Vector3(1.01, -0.38, 0.15),
      new THREE.Vector3(0.47, -0.38, 0.15),
    ], GOLD, 0);
    this.proofQedLine.geometry.setDrawRange(0, 0);
    this.proofQedNode = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.060, 0),
      new THREE.MeshBasicMaterial({ color: GOLD, transparent: true, opacity: 0, depthWrite: false }),
    );
    this.proofQedNode.position.set(0.74, 0, 0.17);
    this.proofQedNode.scale.setScalar(0.001);
    this.proofQedHalo = line(circlePoints(0.115, 64, 0), GOLD, 0);
    this.proofQedHalo.position.copy(this.proofQedNode.position);
    this.proofQedHalo.position.z += 0.012;
    board.add(this.proofQedLine, this.proofQedNode, this.proofQedHalo);
    const qedNodeLabel = this.addWorldAnnotation(
      39, '∃!x P(x)', this.proofQedNode, new THREE.Vector3(0, 0.12, 0.02), 's6-proof-qed-node', 'center',
      t => smooth((t - existence.start - 0.08) / 0.24),
    );
    styleCallout(qedNodeLabel, GOLD, 'clamp(8px, 0.62vw, 12px)', '18%');
    this.addReveal(board, proofStart + 0.04, 0.58, { scaleFrom: 0.94, rotationFrom: -0.035, lift: 0.025 });
  }

  private collectFadeMaterials() {
    for (const [shot, group] of this.shots) {
      const seen = new Set<THREE.Material>();
      const entries: FadeMaterial[] = [];
      group.traverse(object => {
        const mesh = object as THREE.Mesh;
        const materials = Array.isArray(mesh.material) ? mesh.material : mesh.material ? [mesh.material] : [];
        for (const material of materials) {
          if (seen.has(material)) continue;
          seen.add(material);
          const fadeMaterial = material as FadeMaterial['material'];
          let gate: ((t: number) => number) | undefined;
          let node: THREE.Object3D | null = object;
          while (node && node !== group) {
            gate = this.revealGates.get(node);
            if (gate) break;
            node = node.parent;
          }
          entries.push({
            material: fadeMaterial,
            opacity: fadeMaterial.opacity,
            transparent: fadeMaterial.transparent,
            depthWrite: fadeMaterial.depthWrite,
            gate,
          });
        }
      });
      this.fadeMaterials.set(shot, entries);
    }
  }

  private shotAt(t: number): ShotLine {
    let active: ShotLine = 33;
    for (const shot of SHOT_LINES) {
      if (t >= this.timing.lines[shot].start) active = shot;
    }
    return active;
  }

  private shotAlphas(t: number) {
    const active = this.shotAt(t);
    const alphas = new Map<ShotLine, number>(SHOT_LINES.map(shot => [shot, 0]));
    const index = SHOT_LINES.indexOf(active);
    const local = t - this.timing.lines[active].start;
    const transition = 0.40;
    const labelAlphas = new Map(alphas);
    if (index === 1 && local < 0.30) {
      // Sankey -> lycopene is a diagram handoff, not a dissolve: the old flows
      // must be gone before the spectrum curve starts filling in.
      const outgoing = 1 - smooth(local / 0.12);
      const incoming = smooth((local - 0.08) / 0.18);
      alphas.set(active, incoming);
      alphas.set(SHOT_LINES[0], outgoing);
      labelAlphas.set(active, incoming);
      labelAlphas.set(SHOT_LINES[0], 0);
      return { active, alphas, labelAlphas };
    }
    if (index > 0 && local < transition) {
      const incoming = smooth(local / transition);
      alphas.set(active, incoming);
      alphas.set(SHOT_LINES[index - 1], 1 - incoming);
      // Text clears at the cut; the 3D stage keeps its crossfade. This prevents
      // outgoing headings, footnotes and callouts from printing through the next shot.
      labelAlphas.set(active, incoming);
      labelAlphas.set(SHOT_LINES[index - 1], 0);
    } else {
      alphas.set(active, 1);
      labelAlphas.set(active, 1);
    }
    return { active, alphas, labelAlphas };
  }

  private applyShotAlpha(shot: ShotLine, alpha: number, incoming: boolean, t: number) {
    const group = this.shots.get(shot)!;
    const fade = 1 - alpha;
    const direction = SHOT_LINES.indexOf(shot) % 2 === 0 ? 1 : -1;
    group.visible = alpha > 0.001;
    group.position.set(
      (incoming ? -0.052 : 0.072) * direction * fade,
      (incoming ? -0.020 : 0.016) * fade,
      (incoming ? 0.085 : -0.085) * fade,
    );
    group.scale.setScalar(1 - (incoming ? 0.040 : 0.020) * fade);
    group.rotation.z = (incoming ? -0.016 : 0.012) * direction * fade;
    group.rotation.x = (incoming ? 0.012 : -0.008) * fade;
    for (const entry of this.fadeMaterials.get(shot) ?? []) {
      const staged = entry.gate?.(t) ?? 1;
      entry.material.opacity = entry.opacity * alpha * staged;
      entry.material.transparent = entry.transparent || entry.opacity < 1 || alpha < 0.999 || staged < 0.999;
      entry.material.depthWrite = entry.depthWrite && alpha > 0.98 && staged > 0.98;
    }
  }

  private positionLabels(t: number, alphas: Map<ShotLine, number>, active: ShotLine, reducedMotion: boolean) {
    this.scene.updateMatrixWorld(true);
    this.worldLabels.forEach((record, index) => {
      const shotAlpha = record.shot ? alphas.get(record.shot) ?? 0 : 1;
      const alpha = shotAlpha * (record.gate?.(t, this.timing) ?? 1);
      let screenX: number;
      let screenY: number;
      let inView = true;
      if (record.screen) {
        screenX = record.screen.x * 100;
        screenY = record.screen.y * 100;
      } else {
        if (record.object) {
          this.labelAnchor.copy(record.local ?? new THREE.Vector3()).applyMatrix4(record.object.matrixWorld);
        } else {
          this.labelAnchor.set(record.x, record.y, record.z ?? 0);
        }
        const projected = this.projectToScreen(this.labelAnchor);
        screenX = projected.x;
        screenY = projected.y;
        inView = projected.visible;
        if (inView) {
          // Keep right-anchored callouts from growing off the left edge and
          // left-anchored callouts from growing off the right edge.
          if (record.anchor === 'right') screenX = Math.max(screenX, 26);
          else if (record.anchor === 'left') screenX = Math.min(screenX, 74);
          else screenX = clamp(screenX, 2, 98);
        }
      }
      record.el.style.opacity = String(clamp(alpha));
      record.el.style.visibility = alpha > 0.001 && inView ? 'visible' : 'hidden';
      if (record.el !== this.qed) {
        const direction = record.shot === active ? -1 : 1;
        const offset = (1 - shotAlpha) * direction;
        const float = reducedMotion ? 0 : Math.sin(t * 0.72 + index * 0.91 + (record.shot ?? 0) * 0.37) * 1.35 * shotAlpha;
        const anchorShift = record.anchor === 'right' ? ' translateX(-100%)' : record.anchor === 'center' ? ' translateX(-50%)' : '';
        record.el.style.transform = `translate3d(${(offset * 8).toFixed(2)}px, ${((1 - shotAlpha) * 4 + float).toFixed(2)}px, 0) scale(${(0.985 + shotAlpha * 0.015).toFixed(4)})${anchorShift}`;
      }
      record.el.style.left = `${screenX}%`;
      record.el.style.top = `${screenY}%`;
      record.el.style.textAlign = record.anchor;
    });
  }

  private updateEggplantMicrostructure(t: number, shotAlpha: number, reducedMotion: boolean) {
    const time = Math.max(0, t - this.timing.lines[33].start);
    const calloutFade = 1 - smooth((t - this.sankeyStart + 0.18) / 0.16);
    const microReveal = smooth((t - this.timing.lines[33].start - 0.46) / 0.383);
    this.eggplantMicro.visible = calloutFade > 0.002;
    const microVisibility = microReveal * calloutFade;
    for (const entry of this.microFadeMaterials) {
      entry.material.opacity = entry.opacity * microVisibility * shotAlpha;
      entry.material.transparent = entry.transparent || microVisibility < 0.999;
      entry.material.depthWrite = entry.depthWrite && microVisibility > 0.98;
    }
    for (const leader of this.microCalloutLeaders) leader.material.opacity = 0.30 * microReveal * calloutFade * shotAlpha;
    const nutrientPulse = reducedMotion ? 0 : pulse(t, this.timing.keywords[34].start, 0.18);
    this.eggplantMicro.rotation.x = -0.06 + (reducedMotion ? 0 : Math.sin(time * 0.37) * 0.018);
    this.eggplantMicro.rotation.y = 0.18 + (reducedMotion ? 0 : Math.sin(time * 0.55) * 0.045);
    this.eggplantMicro.rotation.z = -0.035 + (reducedMotion ? 0 : Math.sin(time * 0.46) * 0.012 + nutrientPulse * 0.022);
    this.microCells.forEach((cell, index) => {
      const breathe = reducedMotion ? 1 : 1 + Math.sin(time * 1.35 + cell.phase) * 0.024;
      cell.group.scale.setScalar(breathe);
      cell.group.rotation.z = (reducedMotion ? 0 : Math.sin(time * 0.68 + cell.phase) * 0.035) + (index % 2 ? 0.02 : -0.02);
      cell.wall.rotation.z = reducedMotion ? 0 : Math.sin(time * 0.91 + cell.phase) * 0.045;
      cell.vacuole.scale.setScalar(reducedMotion ? 1 : 1 + Math.sin(time * 1.05 + cell.phase) * 0.045);
    });
    if (this.microTransportEnergy.length !== this.microNodes.length) this.microTransportEnergy = new Float32Array(this.microNodes.length);
    this.microTransportEnergy.fill(0);
    this.microTransports.forEach((transport, index) => {
      const local = t - transport.start;
      const reveal = smooth(local / 0.24);
      const travel = reducedMotion ? 0.58 : modulo01(local / transport.period + transport.phase);
      transport.curve.getPoint(travel, transport.carrier.position);
      transport.curve.getTangent(travel, this.projectionAnchor);
      transport.carrier.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), this.projectionAnchor.normalize());
      const gatePulse = reducedMotion ? 0.24 : Math.exp(-Math.pow((travel - 0.54) / 0.085, 2));
      transport.carrier.scale.setScalar(Math.max(0.001, reveal * (0.88 + 0.20 * Math.sin(Math.PI * travel))));
      (transport.carrier.material as THREE.MeshBasicMaterial).opacity = reveal * shotAlpha * calloutFade * 0.92;
      transport.gate.scale.setScalar(1 + gatePulse * 0.58);
      (transport.gate.material as THREE.LineBasicMaterial).opacity = reveal * shotAlpha * calloutFade * (0.16 + gatePulse * 0.68);
      transport.target.scale.setScalar(1 + gatePulse * 0.16);
      setDrawRange(transport.rail, Math.floor(reveal * 41));
      (transport.rail.material as THREE.LineBasicMaterial).opacity = reveal * shotAlpha * calloutFade * 0.24;
      if (index < this.microTransportEnergy.length) this.microTransportEnergy[index] = gatePulse;
    });
    this.microNodes.forEach((node, index) => {
      const energy = this.microTransportEnergy[index] ?? 0;
      const pulseScale = reducedMotion ? 1 : 0.94 + 0.06 * Math.sin(time * 2.1 + node.phase) + energy * 0.09;
      node.object.scale.setScalar(node.baseScale * pulseScale);
      node.object.rotation.z = reducedMotion ? 0 : time * 0.18 + index * 0.4 + energy * 0.12;
    });
  }

  private updateLycopenePhotons(t: number, spectrumAlpha: number, reducedMotion: boolean) {
    const time = Math.max(0, t - this.timing.lines[35].start);
    if (this.lycopeneImpacts.length !== this.lycopenePhotons.length) this.lycopeneImpacts = new Float32Array(this.lycopenePhotons.length);
    let totalImpact = 0;
    this.lycopenePhotons.forEach((photon, index) => {
      const arrival = modulo01(0.965 - photon.phase) * photon.period;
      const impact = reducedMotion ? 0 : cyclicPulse(t, photon.start, photon.period, arrival, 0.115) * smooth((t - photon.start) / 0.20);
      this.lycopeneImpacts[index] = impact;
      totalImpact += impact;
    });
    const chainLocal = time - 0.62;
    const chainScaleProgress = smooth((chainLocal - 0.58 * 0.04) / (0.58 * 0.72));
    const chainTurnProgress = reducedMotion ? 1 : smooth((chainLocal - 0.58 * 0.12) / (0.58 * 0.86));
    const chainSettle = reducedMotion ? 0 : pulse(t, this.timing.lines[35].start + 0.62 + 0.58 * 0.72, 0.58 * 0.18) * 0.018;
    const chainBaseScale = 0.82 + 0.18 * chainScaleProgress + chainSettle;
    this.lycopeneChain.rotation.z = -0.06 + 0.10 * (1 - chainTurnProgress)
      + (reducedMotion ? 0 : Math.sin(time * 0.66) * 0.018 + totalImpact * 0.022);
    this.lycopeneChain.scale.setScalar(chainBaseScale * (1 + (reducedMotion ? 0 : totalImpact * 0.016)));

    this.lycopeneCarbons.forEach((carbon, index) => {
      const u = index / (this.lycopeneCarbons.length - 1);
      const thermal = reducedMotion ? 0 : Math.sin(time * 2.35 - index * 0.52) * 0.0030 * Math.sin(Math.PI * u);
      carbon.position.copy(this.lycopeneCarbonBase[index]);
      carbon.position.y += thermal;
      carbon.position.z += thermal * 0.65;
    });
    const siteBonds = [2, 5, 8];
    this.lycopeneBonds.forEach((bond, index) => {
      let excitation = 0;
      let propagation = 0;
      if (!reducedMotion) {
        this.lycopenePhotons.forEach((photon, photonIndex) => {
          const arrival = modulo01(0.965 - photon.phase) * photon.period;
          const phaseTime = modulo01((t - photon.start) / photon.period) * photon.period;
          const age = phaseTime >= arrival ? phaseTime - arrival : phaseTime + photon.period - arrival;
          const center = siteBonds[photonIndex] ?? index;
          excitation += this.lycopeneImpacts[photonIndex] * Math.exp(-Math.pow((index - center) / 1.75, 2));
          propagation += this.lycopeneImpacts[photonIndex] * Math.exp(-Math.pow((index - (center + age * 5.5)) / 1.30, 2));
        });
      }
      const cloud = reducedMotion ? 0.5 : 0.5 + 0.5 * Math.sin(time * 2.15 - index * 0.58);
      bond.electron.position.copy(bond.carbonA.position).lerp(bond.carbonB.position, 0.5);
      bond.electron.position.z += 0.014;
      bond.electron.rotation.z = reducedMotion ? index * 0.12 : time * 0.72 + index * 0.23;
      bond.electron.scale.set(1.45 + cloud * 0.10 + excitation * 0.46, 0.62 + cloud * 0.06 + excitation * 0.20, 1);
      (bond.electron.material as THREE.MeshBasicMaterial).opacity = spectrumAlpha * (0.15 + cloud * 0.15 + excitation * 0.46 + propagation * 0.30);
      bond.rails.forEach((rail, railIndex) => {
        const sign = railIndex === 0 ? 1 : -1;
        const positions = rail.geometry.getAttribute('position') as THREE.BufferAttribute;
        positions.setXYZ(0,
          bond.carbonB.position.x,
          bond.carbonB.position.y + sign * LYCOPENE_BOND_OFFSET.y,
          bond.carbonB.position.z + sign * LYCOPENE_BOND_OFFSET.z,
        );
        positions.setXYZ(1,
          bond.carbonA.position.x,
          bond.carbonA.position.y + sign * LYCOPENE_BOND_OFFSET.y,
          bond.carbonA.position.z + sign * LYCOPENE_BOND_OFFSET.z,
        );
        positions.needsUpdate = true;
      });
    });
    this.lycopenePhotons.forEach((photon, index) => {
      const local = t - photon.start;
      const reveal = smooth(local / 0.20);
      const travel = reducedMotion ? 0.96 : modulo01(local / photon.period + photon.phase);
      photon.curve.getPoint(travel, photon.photon.position);
      const fadeAtSite = 1 - smooth((travel - 0.80) / 0.20);
      photon.photon.scale.setScalar(Math.max(0.001, reveal * (0.82 + 0.24 * Math.sin(Math.PI * travel))));
      (photon.photon.material as THREE.MeshBasicMaterial).opacity = reveal * fadeAtSite * spectrumAlpha * 0.92;
      const flashStrength = reducedMotion ? 0.32 : Math.exp(-Math.pow((travel - 0.965) / 0.052, 2));
      photon.flash.rotation.z = reducedMotion ? 0 : time * 0.85 + index * 0.7;
      photon.flash.scale.setScalar(Math.max(0.001, reveal * (0.72 + flashStrength * 1.65)));
      (photon.flash.material as THREE.MeshBasicMaterial).opacity = reveal * flashStrength * spectrumAlpha * 0.88;
      photon.site.scale.setScalar(1 + flashStrength * 0.30);
      setDrawRange(photon.rail, Math.floor(reveal * 49));
      (photon.rail.material as THREE.LineBasicMaterial).opacity = reveal * spectrumAlpha * 0.16;
    });
  }

  private updateCatProbability(
    t: number,
    catStart: number,
    purrStart: number,
    relativePhase: number,
    purr: number,
    enjoymentPulse: number,
    catAlpha: number,
    pixelRatio: number,
    reducedMotion: boolean,
  ) {
    const time = reducedMotion ? 0 : Math.max(0, t - catStart);
    const fieldReveal = smooth((t - catStart - 0.20) / 0.42);
    const coherent = 0.5 + 0.5 * Math.cos(relativePhase);
    for (let i = 0; i < this.catProbabilityWeights.length; i++) {
      const phase = this.catProbabilityPhases[i];
      const lobe = i % 2;
      const lobeSign = lobe === 0 ? -1 : 1;
      const radius = this.catProbabilityRadii[i];
      const orbit = time * (0.72 + lobe * 0.16) + phase + relativePhase * 0.12;
      const radialWave = reducedMotion
        ? 0.5
        : 0.5 + 0.5 * Math.sin(relativePhase * 0.92 - radius * TAU * 1.25 + phase * 0.16);
      const displacement = (radialWave - 0.5) * (0.040 + this.catProbabilityWeights[i] * 0.026);
      const baseX = this.catProbabilityBase[i * 3];
      const baseY = this.catProbabilityBase[i * 3 + 1];
      const baseZ = this.catProbabilityBase[i * 3 + 2];
      this.catProbabilityPositions[i * 3] = baseX
        + (reducedMotion ? 0 : Math.cos(orbit) * displacement + lobeSign * (radialWave - 0.5) * 0.030);
      this.catProbabilityPositions[i * 3 + 1] = baseY
        + (reducedMotion ? 0 : Math.sin(orbit * 0.91) * displacement * 1.18);
      this.catProbabilityPositions[i * 3 + 2] = baseZ
        + (reducedMotion ? 0 : Math.sin(relativePhase * 0.66 + phase) * 0.045);
      const fringe = 0.5 + 0.5 * Math.cos(relativePhase + baseY * 11 - baseX * 7 + phase * 0.12);
      this.catProbabilityAlphas[i] = fieldReveal * catAlpha * this.catProbabilityWeights[i]
        * (0.30 + 0.70 * coherent) * (0.72 + 0.28 * fringe);
    }
    (this.catProbability.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    (this.catProbability.geometry.getAttribute('aAlpha') as THREE.BufferAttribute).needsUpdate = true;
    this.catProbability.material.uniforms.uPixelRatio.value = pixelRatio;
    this.catProbability.material.uniforms.uOpacity.value = 0.88;
    this.catProbabilityShells.forEach((shell, index) => {
      const side = index === 0 ? -1 : 1;
      const breathe = reducedMotion ? 1 : 1 + (coherent - 0.5) * 0.075;
      shell.position.x = side * (0.145 + (reducedMotion ? 0 : Math.cos(relativePhase) * 0.018));
      shell.scale.set(0.78 * breathe, 1.18 * breathe, 0.62 * breathe);
      shell.rotation.y = reducedMotion ? 0 : time * (index === 0 ? 0.31 : -0.26) + relativePhase * 0.08;
      shell.rotation.z = reducedMotion ? 0 : Math.sin(time * 0.67 + index) * 0.16;
      (shell.material as THREE.MeshBasicMaterial).opacity = fieldReveal * catAlpha
        * (0.10 + coherent * 0.065 + enjoymentPulse * 0.045);
    });

    const phaseReveal = smooth((t - catStart - 0.26) / 0.34);
    const purrTime = reducedMotion ? 0 : Math.max(0, t - purrStart);
    this.catPhaseWaves.forEach((wave, index) => {
      const positions = this.catPhasePositions[index];
      for (let i = 0; i <= 128; i++) {
        const u = i / 128;
        const phase = TAU * (u * 2.35 - time * 0.88 - purrTime * 1.42 + index * 0.50);
        positions[i * 3] = -0.50 + u * 0.92;
        positions[i * 3 + 1] = 0.14 - index * 0.085
          + Math.sin(phase) * (0.032 + purr * 0.022) * phaseReveal;
        positions[i * 3 + 2] = 0.035 + index * 0.006;
      }
      wave.geometry.setDrawRange(0, Math.floor(phaseReveal * 129));
      (wave.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
      wave.material.opacity = phaseReveal * catAlpha * (0.58 + coherent * 0.18);
    });
    const enjoyment = this.timing.keywords[38];
    const arrivalPulse = reducedMotion ? 0 : pulse(t, enjoyment.start, 0.14);
    this.catAmplitudePackets.forEach((amplitude, index) => {
      const local = t - amplitude.start;
      const reveal = smooth(local / 0.20);
      const travel = reducedMotion ? 0.5 : modulo01(local / amplitude.period + amplitude.phase);
      amplitude.curve.getPoint(travel, amplitude.packet.position);
      amplitude.curve.getTangent(travel, this.projectionAnchor);
      amplitude.packet.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), this.projectionAnchor.normalize());
      amplitude.packet.scale.setScalar(Math.max(0.001, reveal
        * (0.96 + 0.20 * Math.sin(Math.PI * travel) + arrivalPulse * 0.34)));
      (amplitude.packet.material as THREE.MeshBasicMaterial).opacity = reveal * catAlpha
        * (index === 0 ? 0.88 : 0.78) * (0.78 + coherent * 0.22);
      setDrawRange(amplitude.rail, Math.floor(reveal * 65));
      (amplitude.rail.material as THREE.LineBasicMaterial).opacity = reveal * catAlpha * (0.24 + coherent * 0.14);
    });

    const blink = reducedMotion ? 0 : Math.max(
      Math.exp(-Math.pow((t - catStart - 0.82) / 0.070, 2)),
      Math.exp(-Math.pow((t - catStart - 1.54) / 0.080, 2)),
      Math.exp(-Math.pow((t - catStart - 2.24) / 0.090, 2)),
      Math.exp(-Math.pow((t - enjoyment.start + 0.02) / 0.065, 2)),
      Math.exp(-Math.pow((t - enjoyment.start - 0.16) / 0.060, 2)),
    );
    this.catEyelids.forEach(eyelid => { eyelid.scale.y = 0.035 + blink * 0.965; });
    this.catEyes.forEach((eye, index) => {
      eye.scale.y = 1 - blink * 0.06;
      eye.rotation.z = reducedMotion ? 0 : Math.sin(time * 0.57 + index * 0.8) * 0.012;
    });
    const headTurn = smooth((time - 0.10) / 0.48);
    this.catHead.rotation.z = reducedMotion ? 0
      : headTurn * (Math.sin(time * 0.82) * 0.065 + enjoymentPulse * 0.13);
    this.catHead.rotation.y = reducedMotion ? 0
      : headTurn * (Math.sin(time * 0.61) * 0.12 - enjoymentPulse * 0.10);
    this.catHead.rotation.x = reducedMotion ? 0
      : headTurn * (Math.sin(time * 0.47) * 0.035 + enjoymentPulse * 0.045);
    const gaze = reducedMotion ? 0 : Math.sin(time * 0.73) * 0.012 + enjoymentPulse * 0.008;
    this.catPupils.forEach((pupil, index) => {
      pupil.position.x = gaze * (index === 0 ? 1 : 0.86);
      pupil.position.y = reducedMotion ? 0 : Math.cos(time * 0.57) * 0.005 - enjoymentPulse * 0.004;
    });
    this.catWhiskers.rotation.z = reducedMotion ? 0
      : Math.sin(time * 1.10) * 0.018 * purr + enjoymentPulse * 0.035;
    this.catWhiskers.scale.x = 1 + purr * 0.04 + enjoymentPulse * 0.08;
    this.catPaws.forEach((paw, index) => {
      const knead = reducedMotion ? 0 : Math.sin(time * TAU * 1.15 + index * Math.PI) * 0.028 * purr;
      paw.position.y = Number(paw.userData.baseY) + knead + (index === 1 ? enjoymentPulse * 0.090 : 0);
      paw.rotation.z = reducedMotion ? 0
        : Math.sin(time * 0.83 + index) * 0.052 + (index === 1 ? enjoymentPulse * 0.13 : 0);
      paw.rotation.x = reducedMotion ? 0 : Math.sin(time * 1.15 + index * Math.PI) * 0.08 * purr;
    });
    const phaseReadout = reducedMotion ? '0.00' : relativePhase.toFixed(2);
    if (phaseReadout !== this.catPhaseReadoutKey) {
      this.catPhaseReadoutKey = phaseReadout;
      this.catPhaseLabel.textContent = `RELATIVE PHASE / Δφ ${phaseReadout} rad`;
    }
  }

  private updateProofBoard(t: number, proofAlpha: number, reducedMotion: boolean) {
    const proofStart = this.timing.lines[39].start;
    const uniquenessStart = this.timing.lines[40].start;
    const existenceHit = this.timing.keywords[40];
    const time = Math.max(0, t - proofStart);
    const boardReveal = smooth((t - proofStart - 0.04) / 0.58);
    this.proofBoard.rotation.x = PROOF_PLANE.x + (reducedMotion ? 0 : Math.sin(time * 0.23) * 0.012);
    this.proofBoard.rotation.y = PROOF_PLANE.y + (reducedMotion ? 0 : Math.cos(time * 0.19) * 0.016);
    for (const rail of this.proofRails) {
      const local = t - rail.start;
      const construction = smooth(local / rail.duration);
      const reveal = smooth(local / 0.18);
      const travel = reducedMotion
        ? 1
        : local < rail.duration
          ? construction
          : modulo01((local - rail.duration) / Math.max(0.72, rail.duration * 0.72));
      rail.curve.getPoint(travel, rail.packet.position);
      rail.packet.scale.setScalar(Math.max(0.001, reveal * (0.88 + 0.12 * Math.sin(Math.PI * travel))));
      (rail.packet.material as THREE.MeshBasicMaterial).opacity = reveal * proofAlpha * 0.88;
      (rail.head.material as THREE.MeshBasicMaterial).opacity = smooth((construction - 0.76) / 0.24) * proofAlpha * 0.78;
      rail.head.scale.setScalar(1 + (reducedMotion ? 0 : pulse(t, rail.start + rail.duration, 0.16) * 0.24));
      setDrawRange(rail.line, Math.floor(construction * 65));
      (rail.line.material as THREE.LineBasicMaterial).opacity = construction * proofAlpha * 0.56;
    }
    this.proofCandidateNodes.forEach((candidate, index) => {
      const scope = this.proofScopePulses[index];
      const scopeAge = t - scope.start;
      const scopePulse = reducedMotion ? 0 : Math.exp(-Math.pow((scopeAge - 0.14) / 0.13, 2)) * smooth(scopeAge / 0.08);
      candidate.rotation.y = reducedMotion ? 0 : time * (0.24 + index * 0.035);
      candidate.rotation.z = reducedMotion ? 0 : Math.sin(time * 0.41 + index) * 0.18;
      candidate.scale.setScalar(1 + scopePulse * 0.20);
      const base = index === 2 ? 0.78 : 0.42;
      (candidate.material as THREE.MeshBasicMaterial).opacity = proofAlpha * boardReveal * base
        * (0.88 + (reducedMotion ? 0 : 0.12 * Math.sin(time * 1.2 + index)) + scopePulse * 0.46);
      const haloReveal = smooth(scopeAge / 0.20);
      setDrawRange(scope.halo, Math.floor(haloReveal * 33));
      scope.halo.scale.setScalar(1 + scopePulse * 0.42);
      (scope.halo.material as THREE.LineBasicMaterial).opacity = haloReveal * proofAlpha * (0.20 + scopePulse * 0.62);
    });
    const scopeReveal = smooth((t - uniquenessStart - 0.04) / 0.92);
    const scopeTravel = reducedMotion
      ? 1
      : scopeReveal < 1
        ? scopeReveal
        : modulo01((t - uniquenessStart - 0.96) / 2.15);
    setDrawRange(this.proofScope, Math.floor(scopeReveal * 81));
    (this.proofScope.material as THREE.LineBasicMaterial).opacity = scopeReveal * proofAlpha * 0.40;
    this.proofScopeCurve.getPoint(scopeTravel, this.proofScopeHead.position);
    this.proofScopeHead.scale.setScalar(Math.max(0.001, scopeReveal * (0.88 + 0.18 * Math.sin(Math.PI * scopeTravel))));
    (this.proofScopeHead.material as THREE.MeshBasicMaterial).opacity = scopeReveal * proofAlpha * 0.84;
    const qedReveal = smooth((t - existenceHit.start) / 0.55);
    setDrawRange(this.proofQedLine, Math.floor(qedReveal * 4));
    (this.proofQedLine.material as THREE.LineBasicMaterial).opacity = qedReveal * proofAlpha * 0.82;
    this.proofQedNode.scale.setScalar(Math.max(0.001, qedReveal * (1 + (reducedMotion ? 0 : 0.08 * Math.sin(time * 2.2)))));
    this.proofQedNode.rotation.y = reducedMotion ? 0 : time * 0.52;
    (this.proofQedNode.material as THREE.MeshBasicMaterial).opacity = qedReveal * proofAlpha * 0.94;
    const haloPhase = reducedMotion ? 0 : modulo01(Math.max(0, t - existenceHit.start - 0.12) / 1.35);
    this.proofQedHalo.scale.setScalar(1 + haloPhase * 1.85);
    (this.proofQedHalo.material as THREE.LineBasicMaterial).opacity = qedReveal * proofAlpha * (reducedMotion ? 0.26 : (1 - haloPhase) * 0.52);
  }

  private updateCamera(t: number, active: ShotLine, reducedMotion: boolean) {
    const driftTime = Math.max(0, t - this.timing.section.start);
    const driftEnvelope = smooth(driftTime / 1.2) * smooth((this.timing.section.end - t) / 0.8);
    const baseX = reducedMotion ? 0 : Math.sin(driftTime * 0.11) * 0.026 * driftEnvelope;
    const baseY = reducedMotion ? 0 : Math.cos(driftTime * 0.09) * 0.017 * driftEnvelope;
    const shotIndex = SHOT_LINES.indexOf(active);
    const shotStart = this.timing.lines[active].start;
    const envelope = shotMotionEnvelope(t, shotStart);
    const local = Math.max(0, t - shotStart);
    const cuePush = (at: number, width = 0.22) => reducedMotion ? 0 : pulse(t, at, width);
    let panX = 0;
    let panY = 0;
    let zoom = 0;
    let yawKick = 0;
    let yawBase = 0;
    if (!reducedMotion) {
      panX += Math.sin(local * 0.57) * 0.012;
      panY += Math.cos(local * 0.49) * 0.008;
      if (active === 33) {
        const establish = smooth(local / 1.45);
        const micro = smooth((local - 0.28) / 0.58) * (1 - smooth((t - this.timing.lines[34].start + 0.02) / 0.58));
        const flow = smooth((t - this.timing.keywords[34].start - 0.04) / 0.62);
        const hit = cuePush(this.timing.keywords[34].start);
        // Establishing push: start wide on the specimen, then travel right
        // onto the Sankey as NUTRIENTS lands.
        panX += 0.090 * establish - 0.020 * micro + 0.070 * flow + hit * 0.020;
        panY += 0.030 * establish - 0.018 * micro + 0.018 * flow;
        zoom += 0.020 * establish + 0.012 * micro + 0.050 * flow + hit * 0.014;
        yawBase = -0.090 * establish;
        yawKick -= hit * 0.018;
      } else if (active === 35) {
        const prism = smooth((local - 0.22) / 0.58);
        const molecule = smooth((local - 0.42) / 0.58)
          * (1 - smooth((t - this.timing.keywords[36].start - 0.04) / 0.58));
        const scan = smooth((t - this.timing.keywords[36].start - 0.06) / 0.52);
        const hit = cuePush(this.timing.keywords[36].start, 0.26);
        // Lateral move from the tomato/prism toward the spectrum body.
        panX += -0.075 + 0.125 * smooth(local / 1.25) - 0.020 * prism - 0.015 * molecule + 0.012 * scan + hit * 0.014;
        panY += 0.018 * smooth(local / 1.10) - 0.012 * prism + 0.008 * molecule - 0.012 * scan;
        zoom += 0.016 * smooth(local / 1.20) + 0.010 * prism + 0.008 * molecule + 0.012 * scan + hit * 0.012;
        yawBase = 0.100 * smooth(local / 1.10);
        yawKick += hit * 0.024;
      } else if (active === 37) {
        const catFocus = smooth(local / 0.48);
        const phase = smooth((local - 0.24) / 0.46)
          * (1 - smooth((t - this.timing.lines[38].start - 0.02) / 0.40));
        const purr = smooth((t - this.timing.lines[38].start - 0.02) / 0.42);
        const enjoyment = smooth((t - this.timing.keywords[38].start - 0.02) / 0.34);
        const lineHit = cuePush(this.timing.lines[37].start, 0.24);
        const purrHit = cuePush(this.timing.lines[38].start, 0.22);
        const hit = cuePush(this.timing.keywords[38].start, 0.22);
        panX += -0.160 * catFocus + 0.070 * phase - 0.120 * purr - 0.020 * enjoyment
          + lineHit * 0.018 - purrHit * 0.014 - hit * 0.014;
        panY += 0.018 * catFocus - 0.012 * phase + 0.026 * purr + 0.012 * enjoyment;
        zoom += 0.045 * catFocus + 0.025 * phase + 0.060 * purr + 0.020 * enjoyment
          + lineHit * 0.012 + purrHit * 0.016 + hit * 0.018;
        yawKick += lineHit * 0.016 + purrHit * 0.028 - hit * 0.034;
      } else {
        const board = smooth((local - 0.08) / 0.62)
          * (1 - smooth((t - this.timing.lines[40].start) / 0.66));
        const witness = smooth((local - 0.14) / 0.76);
        const uniqueness = smooth((t - this.timing.lines[40].start) / 0.74);
        const qed = smooth((t - this.timing.keywords[40].start) / 0.54);
        const hit = cuePush(this.timing.keywords[40].start, 0.20);
        panX += -0.060 * board - 0.235 * witness + 0.18 * uniqueness - 0.035 * qed + hit * 0.022;
        panY += 0.010 * board + 0.014 * witness - 0.010 * uniqueness + qed * 0.006;
        // Slow proof push; the QED step gets the final increment.
        zoom += 0.028 * board + 0.066 * witness + 0.032 * uniqueness + 0.034 * qed + 0.022 * smooth(local / 2.2) + hit * 0.018;
        yawBase = -0.045 * smooth(local / 1.8);
        yawKick += hit * 0.026;
      }
    }
    this.cameraDrift.set(baseX + panX * envelope, baseY + panY * envelope);
    this.cameraZoom = 1 + zoom * envelope;
    if (this.camera instanceof THREE.OrthographicCamera) {
      const orbitDirection = shotIndex % 2 === 0 ? 1 : -1;
      const orbitAmplitude = active === 37 ? 0.21 : 0.12;
      const yaw = reducedMotion ? 0
        : orbitDirection * Math.sin(local * 0.34 + shotIndex * 0.65) * orbitAmplitude * envelope
          + (yawBase + yawKick) * envelope;
      const pitch = 0.035 + (reducedMotion ? 0 : (0.012 + Math.cos(local * 0.25 + shotIndex * 0.41) * 0.020) * envelope);
      const distance = 10;
      this.camera.position.set(
        this.cameraDrift.x + Math.sin(yaw) * Math.cos(pitch) * distance,
        this.cameraDrift.y + Math.sin(pitch) * distance,
        Math.cos(yaw) * Math.cos(pitch) * distance,
      );
      this.camera.zoom = this.cameraZoom;
      this.camera.lookAt(this.cameraDrift.x, this.cameraDrift.y, 0);
      this.camera.updateProjectionMatrix();
      this.camera.updateMatrixWorld();
    }
  }

  resize(width: number, height: number) {
    super.resize(width, height);
    this.aspect = width / Math.max(1, height);
    this.viewHalfWidth = Math.max(2.38, this.aspect);
    // Keep world units square: the frustum height must follow the pixel
    // aspect instead of being pinned to 2 world units.
    this.viewHalfHeight = this.viewHalfWidth / this.aspect;
    if (this.camera instanceof THREE.OrthographicCamera) {
      this.camera.left = -this.viewHalfWidth;
      this.camera.right = this.viewHalfWidth;
      this.camera.top = this.viewHalfHeight;
      this.camera.bottom = -this.viewHalfHeight;
      this.camera.updateProjectionMatrix();
    }
  }

  enter(t: number) {
    this.update(t, this.ctx);
  }

  update(t: number, ctx: SceneContext) {
    this.ctx = ctx;
    const { active, alphas, labelAlphas } = this.shotAlphas(t);
    this.updateCamera(t, active, ctx.reducedMotion);
    this.ambientParticles.update(t, ctx.audio, ctx.pixelRatio, ctx.reducedMotion);
    this.deepDust.update(t, ctx.audio, ctx.pixelRatio, ctx.reducedMotion);
    this.depthRings.rotation.y = 0.28 + (ctx.reducedMotion ? 0 : Math.sin(t * 0.09) * 0.05);
    this.depthRings.rotation.z = 0.18 + (ctx.reducedMotion ? 0 : t * 0.030);
    const sankeyTime = Math.max(0, t - this.timing.lines[33].start);
    this.sankeyStage.rotation.y = -0.235 + (ctx.reducedMotion ? 0 : Math.sin(sankeyTime * 0.30) * 0.030);
    this.sankeyStage.rotation.x = 0.06 + (ctx.reducedMotion ? 0 : Math.sin(sankeyTime * 0.22) * 0.012);
    this.depthGrid.update(t, ctx.audio, ctx.reducedMotion);
    this.depthGrid.setOpacity(0.075 + Math.max(...alphas.values()) * 0.035);
    this.updateRevealStages(t, ctx.reducedMotion);
    for (const shot of SHOT_LINES) {
      this.applyShotAlpha(shot, alphas.get(shot) ?? 0, shot === active, t);
    }

    const copy: Record<ShotLine, [string, string]> = {
      33: ['01 / MASS CONSERVATION — RAW EGGPLANT', 'A hundred grams, partitioned without double-counting.'],
      35: ['02 / ABSORPTION — TOMATO & LYCOPENE', 'Three visible maxima on physically colored wavelengths.'],
      37: ['03 / SUPERPOSITION — TABBY CAT', 'Two amplitudes interfere; neither outcome is observed.'],
      39: ['04 / UNIQUE EXISTENCE — GOD', 'A witness first. Then an arbitrary y. Then QED.'],
    };
    const readoutCues: Record<ShotLine, number[]> = {
      33: [this.timing.lines[33].start, this.timing.keywords[34].start],
      35: [this.timing.lines[35].start, this.timing.keywords[36].start],
      37: [this.timing.lines[37].start, this.timing.keywords[38].start],
      39: [this.timing.lines[39].start, this.timing.lines[40].start, this.timing.keywords[40].start],
    };
    const shotIndex = SHOT_LINES.indexOf(active);
    const shotLocal = t - this.timing.lines[active].start;
    const handoff = shotIndex > 0 && shotLocal < 0.52;
    const textHandoff = shotIndex > 0 && shotLocal < 0.36;
    const previous = SHOT_LINES[Math.max(0, shotIndex - 1)];
    const incomingAlpha = alphas.get(active) ?? 0;
    const outgoingAlpha = labelAlphas.get(previous) ?? 0;
    const readoutPulse = Math.max(...readoutCues[active].map(at => pulse(t, at, 0.24)));
    const echoPulse = Math.max(...readoutCues[previous].map(at => pulse(t, at, 0.24)));
    this.heading.textContent = copy[active][0];
    this.deck.textContent = copy[active][1];
    this.folio.textContent = `FIELD NOTES / 0${shotIndex + 1}`;
    this.headingEcho.textContent = copy[previous][0];
    this.deckEcho.textContent = copy[previous][1];
    this.folioEcho.textContent = `FIELD NOTES / 0${Math.max(1, shotIndex)}`;
    this.heading.style.opacity = String(incomingAlpha * (0.88 + 0.12 * readoutPulse));
    this.deck.style.opacity = String(incomingAlpha * (0.74 + 0.26 * readoutPulse));
    this.folio.style.opacity = String(incomingAlpha * (0.64 + 0.36 * readoutPulse));
    this.headingEcho.style.opacity = String(textHandoff ? outgoingAlpha * (0.88 + 0.12 * echoPulse) : 0);
    this.deckEcho.style.opacity = String(textHandoff ? outgoingAlpha * (0.74 + 0.26 * echoPulse) : 0);
    this.folioEcho.style.opacity = String(textHandoff ? outgoingAlpha * (0.64 + 0.36 * echoPulse) : 0);
    this.heading.style.transform = `translateY(${((1 - incomingAlpha) * 6).toFixed(2)}px)`;
    this.deck.style.transform = `translateY(${((1 - incomingAlpha) * 8).toFixed(2)}px)`;
    this.folio.style.transform = `translate(-100%, ${((1 - incomingAlpha) * 4).toFixed(2)}px)`;
    this.headingEcho.style.transform = `translateY(${(-(1 - outgoingAlpha) * 4).toFixed(2)}px)`;
    this.deckEcho.style.transform = `translateY(${(-(1 - outgoingAlpha) * 6).toFixed(2)}px)`;
    this.folioEcho.style.transform = `translate(-100%, ${(-(1 - outgoingAlpha) * 3).toFixed(2)}px)`;
    if (handoff) {
      const progress = clamp(shotLocal / 0.52);
      this.transitionSweep.style.visibility = 'visible';
      this.transitionSweep.style.opacity = String(ctx.reducedMotion ? 0 : Math.sin(progress * Math.PI) * 0.24);
      this.transitionSweep.style.transform = `translate3d(${(-118 + easeOut(progress) * 236).toFixed(2)}%, 0, 0) skewX(-8deg)`;
    } else {
      this.transitionSweep.style.visibility = 'hidden';
      this.transitionSweep.style.opacity = '0';
    }

    const nutrientHit = this.timing.keywords[34];
    const nutrientAlpha = alphas.get(33) ?? 0;
    const flowStart = this.sankeyStart;
    const sourceFillProgress = smooth((t - flowStart) / 0.34);
    this.nutrientSourceFill.scale.y = Math.max(0.001, sourceFillProgress);
    (this.nutrientSourceFill.material as THREE.MeshBasicMaterial).opacity = 0.34 * sourceFillProgress * nutrientAlpha;
    for (const ribbon of this.ribbons) {
      const local = t - ribbon.start - ribbon.delay;
      const progress = Math.pow(clamp(local / ribbon.duration), 0.8);
      const meshSegments = Math.floor(progress * ribbon.segments);
      const ribbonFade = smooth(local / 0.07);
      setDrawRange(ribbon.mesh, meshSegments * 6);
      (ribbon.mesh.material as THREE.MeshBasicMaterial).opacity = ribbon.opacity * ribbonFade * nutrientAlpha;
      ribbon.edges.forEach((edge, index) => {
        setDrawRange(edge, Math.floor(progress * (ribbon.segments + 1)));
        (edge.material as THREE.LineBasicMaterial).opacity = ribbon.opacity * (index === 0 ? 1.0 : 0.55) * ribbonFade * nutrientAlpha;
      });
    }
    for (const branch of this.nutrientBranches) {
      const reveal = smooth((t - branch.start) / 0.16);
      const travel = ctx.reducedMotion ? 0.52 : modulo01((t - branch.start) * 0.27 + branch.phase);
      branch.curve.getPoint(travel, branch.head.position);
      branch.head.scale.setScalar(Math.max(0.001, reveal * (0.78 + 0.30 * Math.sin(Math.PI * travel))));
      setDrawRange(branch.line, Math.floor(reveal * 33));
      const branchShimmer = ctx.reducedMotion ? 0 : Math.sin(t * 1.7 + branch.phase * TAU);
      (branch.line.material as THREE.LineBasicMaterial).opacity = reveal * (0.14 + 0.05 * branchShimmer) * nutrientAlpha;
      (branch.head.material as THREE.MeshBasicMaterial).opacity = reveal * (0.52 + 0.30 * Math.sin(Math.PI * travel)) * nutrientAlpha;
    }
    this.nutrientFlow.update(t, ctx.reducedMotion, ctx.pixelRatio, nutrientAlpha);
    let ledgerMass = 0;
    this.massLedgerFlows.forEach((flow, index) => {
      const reveal = smooth((t - flow.start) / 0.16);
      const shown = flow.value * reveal;
      ledgerMass += shown;
      setText(this.massLedgerValues[index], shown.toFixed(2));
    });
    const ledgerTotal = this.massLedgerFlows.reduce((sum, flow) => sum + flow.value, 0);
    setText(this.massLedgerTotal, `${ledgerMass.toFixed(2)} / ${ledgerTotal.toFixed(2)} g`);
    this.massLedger.style.opacity = String((labelAlphas.get(33) ?? 0) * smooth((t - flowStart - 0.18) / 0.16));
    this.updateEggplantMicrostructure(t, nutrientAlpha, ctx.reducedMotion);
    const eggplantTime = t - this.timing.lines[33].start;
    const eggplantIntro = smooth(eggplantTime / 0.90);
    const eggplantMotion = shotMotionEnvelope(t, this.timing.lines[33].start);
    const eggplantTurn = smooth((eggplantTime - 0.42) / 1.10);
    this.eggplant.scale.setScalar(0.72 * (0.97 + 0.03 * eggplantIntro));
    this.eggplant.rotation.y = ctx.reducedMotion ? 0 : eggplantTime * 0.17 * eggplantTurn + Math.sin(eggplantTime * 0.70) * 0.045 * eggplantTurn;
    this.eggplant.rotation.x = ctx.reducedMotion ? 0 : Math.sin(eggplantTime * 0.38) * 0.018 * eggplantMotion;
    this.eggplant.rotation.z = 0.14 + (ctx.reducedMotion ? 0 : Math.sin(eggplantTime * 0.42) * 0.018 * eggplantMotion);
    const shimmer = ctx.reducedMotion ? 0 : Math.sin(eggplantTime * 1.27);
    this.eggplantMaterial.clearcoat = 0.54 + shimmer * 0.055;
    this.eggplantMaterial.clearcoatRoughness = 0.31 - shimmer * 0.025;
    this.eggplantMaterial.sheen = 0.78 + shimmer * 0.06;
    this.eggplantBump.offset.set(ctx.reducedMotion ? 0 : modulo01(eggplantTime * 0.012), ctx.reducedMotion ? 0 : modulo01(eggplantTime * 0.007));
    (this.eggplantGlints.material as THREE.PointsMaterial).opacity = nutrientAlpha * smooth((eggplantTime - 0.12) / 0.48) * (0.24 + 0.09 * (0.5 + 0.5 * shimmer));
    const nutrientPulse = pulse(t, nutrientHit.start, 0.16);
    this.eggplant.position.y = nutrientPulse * 0.018 + (ctx.reducedMotion ? 0 : Math.sin(eggplantTime * 0.82) * 0.006 * eggplantMotion);

    const antioxidantHit = this.timing.keywords[36];
    const spectrumAlpha = alphas.get(35) ?? 0;
    const spectrumShotStart = this.timing.lines[35].start;
    this.spectrumFrame.update(t, ctx.audio, ctx.reducedMotion);
    this.spectrumFrame.setOpacity(spectrumAlpha * smooth((t - spectrumShotStart - 0.10) / 0.68) * 0.72);
    this.spectrumBands.forEach((segment, index) => {
      const reveal = smooth((t - spectrumShotStart - 0.22 - index * 0.006) / 0.18);
      segment.scale.x = Math.max(0.001, easeOut(reveal));
      segment.scale.y = 1;
      segment.material.opacity = 0.94 * reveal * spectrumAlpha;
    });
    const curveStart = spectrumShotStart + 0.30;
    const curveDuration = 0.62;
    const fillProgress = smooth((t - curveStart) / 0.74);
    const stripProgress = smooth((t - curveStart - 0.06) / 0.68);
    const curveProgress = smooth((t - curveStart) / curveDuration);
    setDrawRange(this.spectrumObjects[0], Math.floor(fillProgress * this.spectrumSegments) * 6);
    setDrawRange(this.spectrumObjects[1], Math.floor(stripProgress * this.spectrumSegments) * 6);
    setDrawRange(this.spectrumObjects[2], Math.floor(curveProgress * (this.spectrumSegments + 1)));
    const scanReveal = smooth((t - antioxidantHit.start - 0.06) / 0.20);
    const scanAge = Math.max(0, t - antioxidantHit.start - 0.10);
    const initialScanDuration = 0.46;
    const sweepDuration = 1.08;
    const peakProgress = (472 - 350) / 300;
    const sweepPhase = modulo01(Math.max(0, scanAge - initialScanDuration) / sweepDuration);
    const sweepProgress = sweepPhase < 0.5
      ? peakProgress + (1 - peakProgress) * smooth(sweepPhase * 2)
      : 1 - (1 - peakProgress) * smooth((sweepPhase - 0.5) * 2);
    const scanProgress = ctx.reducedMotion
      ? peakProgress
      : scanAge < initialScanDuration
        ? peakProgress * smooth(scanAge / initialScanDuration)
        : sweepProgress;
    const scanDirection = ctx.reducedMotion || scanAge < initialScanDuration || sweepPhase < 0.5 ? 1 : -1;
    const scanWavelength = 350 + scanProgress * 300;
    const scanAbsorbance = absorbanceAt(scanWavelength);
    const scanX = -1.18 + scanProgress * 2.90;
    const scanY = -0.43 + scanAbsorbance * 0.82;
    const scanColor = wavelengthColor(scanWavelength);
    this.spectrumBands.forEach((segment, index) => {
      const wavelength = 350 + (index + 0.5) / this.spectrumBands.length * 300;
      const proximity = ctx.reducedMotion ? 0 : Math.exp(-Math.pow((scanWavelength - wavelength) / 13, 2)) * scanReveal;
      segment.scale.y = 1 + proximity * 0.72;
      segment.material.opacity = 0.94 * smooth((t - spectrumShotStart - 0.22 - index * 0.006) / 0.18)
        * spectrumAlpha * (0.78 + proximity * 0.22);
    });
    const peakReturnStart = antioxidantHit.start + 0.10 + initialScanDuration;
    const scanPulse = ctx.reducedMotion ? 0 : Math.max(
      pulse(t, antioxidantHit.start + 0.12, 0.20),
      cyclicPulse(t, peakReturnStart, sweepDuration, 0, 0.065),
    );
    const scanShimmer = ctx.reducedMotion ? 0 : 0.5 + 0.5 * Math.sin(t * 2.1);
    this.spectrumPrism.scale.setScalar(1 + scanPulse * 0.035 + scanShimmer * 0.008);
    this.spectrumPrism.rotation.z = ctx.reducedMotion ? 0 : Math.sin(t * 0.62) * 0.045 + Math.max(0, t - spectrumShotStart - 0.4) * 0.012;
    this.spectrumPrism.rotation.y = ctx.reducedMotion ? 0 : Math.sin(t * 0.48) * 0.16;
    let visibleRays = 0;
    for (let i = 0; i < this.spectrumRayCount; i++) {
      if (smooth((t - spectrumShotStart - 0.48 - i * 0.025) / 0.18) > 0.01) visibleRays++;
    }
    this.spectrumRays.geometry.setDrawRange(0, visibleRays * 4);
    (this.spectrumRays.material as THREE.LineBasicMaterial).opacity = (0.085 + scanShimmer * 0.040) * spectrumAlpha;
    for (let i = 0; i < visibleRays; i++) {
      const u = ctx.reducedMotion ? 0.5 : modulo01((t - spectrumShotStart - 0.50) * 0.21 + i * 0.073);
      const wavelength = 350 + i / (this.spectrumRayCount - 1) * 300;
      const rayEndX = -1.18 + (wavelength - 350) / 300 * 2.90;
      const bend = 0.16;
      if (u < bend) {
        const v = u / bend;
        this.spectrumRayPulsePositions[i * 3] = THREE.MathUtils.lerp(-1.275, -1.205, v);
        this.spectrumRayPulsePositions[i * 3 + 1] = 0.155;
        this.spectrumRayPulsePositions[i * 3 + 2] = THREE.MathUtils.lerp(0.04, 0.12, v);
      } else {
        const v = (u - bend) / (1 - bend);
        this.spectrumRayPulsePositions[i * 3] = THREE.MathUtils.lerp(-1.205, rayEndX, v);
        this.spectrumRayPulsePositions[i * 3 + 1] = THREE.MathUtils.lerp(0.155, -0.505, v) + Math.sin(Math.PI * v) * 0.028;
        this.spectrumRayPulsePositions[i * 3 + 2] = THREE.MathUtils.lerp(0.12, 0.045, v) + Math.sin(Math.PI * v) * 0.018;
      }
    }
    this.spectrumRayPulses.geometry.setDrawRange(0, visibleRays);
    (this.spectrumRayPulses.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    this.spectrumRayPulses.material.uniforms.uPixelRatio.value = ctx.pixelRatio;
    this.spectrumRayPulses.material.uniforms.uOpacity.value = smooth((t - spectrumShotStart - 0.54) / 0.34) * (0.42 + scanShimmer * 0.24) * spectrumAlpha;
    this.spectrumScan.position.x = scanX;
    (this.spectrumScan.material as THREE.LineBasicMaterial).color.copy(scanColor);
    (this.spectrumScan.material as THREE.LineBasicMaterial).opacity = scanReveal * (0.28 + scanPulse * 0.18 + scanShimmer * 0.06) * spectrumAlpha;
    this.spectrumScanDot.position.set(scanX, scanY, 0.080 + scanAbsorbance * 0.035);
    this.spectrumScanDot.scale.setScalar(Math.max(0.001, scanReveal * (1 + scanPulse * 0.30 + scanShimmer * 0.08)));
    (this.spectrumScanDot.material as THREE.MeshBasicMaterial).color.copy(scanColor);
    (this.spectrumScanDot.material as THREE.MeshBasicMaterial).opacity = scanReveal * spectrumAlpha;
    const trailSegments = this.spectrumTrailPositions.length / 3;
    for (let i = 0; i < trailSegments; i++) {
      const u = i / (trailSegments - 1);
      const wavelength = clamp(scanWavelength - scanDirection * u * 48, 350, 650);
      const x = -1.18 + (wavelength - 350) / 300 * 2.90;
      const absorbance = absorbanceAt(wavelength);
      const y = -0.43 + absorbance * 0.82;
      const color = wavelengthColor(wavelength).multiplyScalar(0.08 + 0.92 * Math.pow(1 - u, 1.35));
      this.spectrumTrailPositions.set([x, y, 0.073 + absorbance * 0.035], i * 3);
      this.spectrumTrailColors.set([color.r, color.g, color.b], i * 3);
    }
    this.spectrumTrail.geometry.setDrawRange(0, scanReveal > 0.001 ? trailSegments : 0);
    (this.spectrumTrail.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    (this.spectrumTrail.geometry.getAttribute('color') as THREE.BufferAttribute).needsUpdate = true;
    this.spectrumTrail.material.opacity = scanReveal * (0.52 + scanShimmer * 0.20) * spectrumAlpha;
    const scanKey = `${Math.round(scanWavelength)}:${absorbanceAt(scanWavelength).toFixed(3)}`;
    if (scanReveal > 0.001 && scanKey !== this.spectrumReadoutKey) {
      this.spectrumReadoutKey = scanKey;
      const [wavelength, absorbance] = scanKey.split(':');
      this.spectrumReadout.textContent = `λ SCAN / ${wavelength} nm · A = ${absorbance}`;
    }
    this.spectrumReadout.style.color = `#${scanColor.clone().lerp(new THREE.Color(PAPER), 0.55).getHexString()}`;
    this.updateLycopenePhotons(t, spectrumAlpha, ctx.reducedMotion);
    for (const marker of this.peakMarkers) {
      const reveal = smooth((t - marker.arrival) / 0.22);
      const hitPulse = ctx.reducedMotion ? 0 : pulse(t, marker.arrival, 0.14);
      const scanHit = ctx.reducedMotion ? 0 : Math.exp(-Math.pow((scanWavelength - marker.wavelength) / 6, 2)) * scanReveal;
      marker.dot.scale.setScalar(Math.max(0.001, reveal * (1 + hitPulse * 0.34 + scanHit * 0.24)));
      marker.ring.scale.setScalar(Math.max(0.001, reveal * (1 + hitPulse * 0.48 + scanHit * 0.26)));
      marker.ring.rotation.z = ctx.reducedMotion ? 0 : Math.sin(t * 0.72 + marker.wavelength) * 0.045;
      (marker.dot.material as THREE.MeshBasicMaterial).opacity = reveal * spectrumAlpha;
      (marker.ring.material as THREE.LineBasicMaterial).opacity = 0.82 * reveal * spectrumAlpha + scanHit * 0.12 * spectrumAlpha;
      (marker.guide.material as THREE.LineBasicMaterial).opacity = (0.18 + scanHit * 0.24) * reveal * spectrumAlpha;
      setDrawRange(marker.guide, Math.floor(reveal * 2));
    }
    const tomatoTime = t - spectrumShotStart;
    const tomatoMotion = shotMotionEnvelope(t, spectrumShotStart);
    const tomatoTurn = smooth((tomatoTime - 0.36) / 1.05);
    this.tomato.rotation.y = ctx.reducedMotion ? 0 : tomatoTime * 0.035 * tomatoTurn + Math.sin(tomatoTime * 0.48) * 0.20 * tomatoTurn;
    this.tomato.rotation.x = ctx.reducedMotion ? 0 : Math.sin(tomatoTime * 0.31) * 0.022 * tomatoMotion;
    this.tomato.rotation.z = -0.08 + (ctx.reducedMotion ? 0 : Math.sin(tomatoTime * 0.36) * 0.018 * tomatoMotion);
    const tomatoShimmer = ctx.reducedMotion ? 0 : Math.sin(tomatoTime * 1.41);
    this.tomatoMaterial.clearcoat = 0.46 + tomatoShimmer * 0.050;
    this.tomatoMaterial.clearcoatRoughness = 0.30 - tomatoShimmer * 0.022;
    this.tomatoMaterial.sheen = 0.24 + tomatoShimmer * 0.035;
    this.tomatoBump.offset.set(ctx.reducedMotion ? 0 : modulo01(tomatoTime * 0.010), ctx.reducedMotion ? 0 : modulo01(tomatoTime * 0.014));
    this.tomato.position.y = pulse(t, antioxidantHit.start, 0.15) * 0.016 + (ctx.reducedMotion ? 0 : Math.sin(tomatoTime * 0.74) * 0.007 * tomatoMotion);

    const catStart = this.timing.lines[37].start;
    const enjoyment = this.timing.keywords[38];
    const purrStart = this.timing.lines[38].start + 0.12;
    const catAlpha = alphas.get(37) ?? 0;
    const catIntro = smooth((t - catStart - 0.02) / 0.46);
    const catTime = Math.max(0, t - catStart);
    const purr = smooth((t - purrStart + 0.04) / 0.46);
    const enjoymentPulse = ctx.reducedMotion ? 0 : pulse(t, enjoyment.start, 0.18);
    const arrivalPulse = ctx.reducedMotion ? 0 : pulse(t, enjoyment.start, 0.22);
    // Equal amplitudes stay at 1/√2; choreography changes only their relative phase.
    const relativePhase = ctx.reducedMotion ? 0
      : catTime * 2.05 + Math.max(0, t - purrStart) * 3.35;
    const coherent = 0.5 + 0.5 * Math.cos(relativePhase);
    this.updateCatProbability(
      t, catStart, purrStart, relativePhase, purr, enjoymentPulse,
      catAlpha, ctx.pixelRatio, ctx.reducedMotion,
    );
    const vibration = ctx.reducedMotion ? 0
      : Math.sin(TAU * 26 * t) * 0.014 * purr * (0.86 + 0.14 * enjoymentPulse);
    const breath = ctx.reducedMotion ? 0
      : Math.sin(TAU * 0.42 * catTime - 0.4) * catIntro;
    const breathLift = breath * 0.014 * (0.50 + 0.50 * purr);
    const bodyScaleX = 0.68 * (1 - breath * 0.018 * (0.55 + 0.45 * purr));
    const bodyScaleY = 0.68 * (1 + breath * 0.045 * (0.55 + 0.45 * purr));
    const separation = 0.070 * catIntro + 0.024 * purr
      + (ctx.reducedMotion ? 0 : Math.sin(relativePhase) * 0.016 * catIntro);
    this.catAlive.position.set(separation, vibration + breathLift, 0);
    this.catDead.position.set(-separation, -vibration * 0.35, 0);
    this.catAlive.scale.set(bodyScaleX, bodyScaleY, 0.68);
    this.catDead.scale.setScalar(0.68);
    const catTurn = smooth((catTime - 0.08) / 0.72);
    const catYaw = ctx.reducedMotion ? 0
      : catTurn * (Math.sin(catTime * 0.68) * 0.34 + catTime * 0.10 + enjoymentPulse * 0.08);
    const catRoll = ctx.reducedMotion ? 0
      : catTurn * (Math.sin(catTime * 0.37) * 0.028 + enjoymentPulse * 0.025);
    this.catAlive.rotation.set(
      breath * 0.012 + (ctx.reducedMotion ? 0 : Math.sin(catTime * 0.45) * 0.035 * catTurn),
      catYaw,
      catRoll,
    );
    this.catDead.rotation.set(
      ctx.reducedMotion ? 0 : -Math.sin(catTime * 0.31) * 0.012 * catTurn,
      -catYaw * 0.65,
      -catRoll * 0.45,
    );
    this.catInterferenceMesh.rotation.set(
      this.catAlive.rotation.x * 0.35,
      catYaw * 0.35,
      ctx.reducedMotion ? 0 : Math.sin(relativePhase) * 0.012,
    );
    this.catInterferenceMesh.position.y = 0.015 + breathLift * 0.40;
    this.catInterferenceMesh.scale.set(bodyScaleX, bodyScaleY, 1);
    const tailSway = ctx.reducedMotion ? 0
      : Math.sin(catTime * 1.55) * 0.24 + Math.sin(catTime * 0.63) * 0.08
        + enjoymentPulse * 0.32 + vibration * 0.45;
    this.catTailAlive.rotation.z = tailSway;
    this.catTailAlive.rotation.y = ctx.reducedMotion ? 0
      : Math.sin(catTime * 0.92) * 0.34 + enjoymentPulse * 0.12;
    this.catTailAlive.scale.y = ctx.reducedMotion ? 1 : 1 + Math.sin(catTime * 1.55 + 0.8) * 0.045;
    this.catTailDead.rotation.z = 0.20 + vibration * 0.12;
    this.catTailDead.rotation.y = ctx.reducedMotion ? 0.08 : 0.08 + Math.sin(catTime * 0.31) * 0.025;
    this.catTailDead.scale.y = 0.94;
    const earTwitch = ctx.reducedMotion ? 0 : Math.max(
      Math.exp(-Math.pow((t - catStart - 0.58) / 0.10, 2)),
      Math.exp(-Math.pow((t - catStart - 1.72) / 0.11, 2)),
      Math.exp(-Math.pow((t - enjoyment.start - 0.16) / 0.12, 2)),
    );
    this.catEars.forEach((ear, index) => {
      const side = index === 0 ? -1 : 1;
      ear.rotation.z = side * ((ctx.reducedMotion ? 0
        : Math.sin(catTime * 1.30 + index * 1.7) * 0.048 + earTwitch * 0.18)
        - enjoymentPulse * 0.055);
    });
    this.catBell.rotation.z = ctx.reducedMotion ? 0
      : vibration * 4.2 + Math.sin(t * 7.4) * 0.032 * purr;
    this.catBell.scale.set(
      1 + purr * 0.035,
      0.92 * (1 + purr * 0.055 + arrivalPulse * 0.035),
      1 + purr * 0.035,
    );
    this.catAliveMaterial.emissiveIntensity = 0.26 + (breath * 0.5 + 0.5) * 0.07 + enjoymentPulse * 0.14;
    this.catAliveMaterial.clearcoat = 0.18 + coherent * 0.04;
    this.catDeadMaterial.color.set('#79bfff').multiplyScalar(0.90 + coherent * 0.10);
    this.catBreathHalo.scale.setScalar(1 + breath * 0.065);
    (this.catBreathHalo.material as THREE.LineBasicMaterial).opacity = catIntro * catAlpha
      * (0.10 + (breath * 0.5 + 0.5) * 0.08 + enjoymentPulse * 0.05);

    const chamberReveal = smooth((catTime - 0.02) / 0.46);
    const scanPhase = ctx.reducedMotion ? 0.5 : modulo01(catTime / 1.42);
    const scanTravel = scanPhase < 0.5
      ? smooth(scanPhase * 2)
      : 1 - smooth((scanPhase - 0.5) * 2);
    const catScanY = ctx.reducedMotion ? 0 : -0.56 + scanTravel * 1.12;
    this.catChamberScan.position.y = catScanY;
    this.catChamberScanGlow.position.y = catScanY;
    (this.catChamberScan.material as THREE.LineBasicMaterial).opacity = chamberReveal * catAlpha
      * (0.16 + coherent * 0.14 + arrivalPulse * 0.10);
    (this.catChamberScanGlow.material as THREE.MeshBasicMaterial).opacity = chamberReveal * catAlpha
      * (0.035 + coherent * 0.035 + arrivalPulse * 0.045);
    this.catChamberRings.rotation.z = ctx.reducedMotion ? 0 : catTime * 0.24 + relativePhase * 0.035;
    this.catChamberRings.rotation.y = ctx.reducedMotion ? 0 : Math.sin(catTime * 0.45) * 0.14;
    this.catChamberShell.rotation.y = ctx.reducedMotion ? 0 : Math.sin(catTime * 0.38) * 0.025;
    this.catChamberShell.scale.set(
      1 + (ctx.reducedMotion ? 0 : breath * 0.006),
      1 + (ctx.reducedMotion ? 0 : breath * 0.010),
      1,
    );
    this.catChamberFrames.forEach((frame, index) => {
      (frame.material as THREE.LineBasicMaterial).opacity = chamberReveal * catAlpha
        * (index === 0 ? 0.32 + coherent * 0.08 : 0.12 + coherent * 0.05);
    });

    this.catInterference.uniforms.uSeparation.value = separation;
    this.catInterference.uniforms.uPurr.value = vibration * 0.65;
    this.catInterference.uniforms.uPhase.value = relativePhase;
    this.catInterference.uniforms.uStrength.value = catIntro * catAlpha
      * (0.62 + purr * 0.30 + arrivalPulse * 0.24);
    const waveReveal = smooth((t - purrStart + 0.04) / 0.32);
    const waveTime = ctx.reducedMotion ? purrStart : t;
    for (let i = 0; i <= 320; i++) {
      const u = i / 320;
      const x = -1.82 + u * 1.16;
      const local = waveTime - u;
      const waveform = Math.sin(TAU * 26 * local) + 0.35 * Math.sin(TAU * 52 * local);
      this.catWavePositions[i * 3] = x;
      this.catWavePositions[i * 3 + 1] = -0.47 + waveform * 0.048 * purr;
      this.catWavePositions[i * 3 + 2] = 0.025;
    }
    this.catWave.geometry.setDrawRange(0, Math.floor(waveReveal * 321));
    (this.catWave.material as THREE.LineBasicMaterial).opacity = waveReveal * catAlpha
      * (0.82 + arrivalPulse * 0.16);
    (this.catWave.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    const tracerTravel = ctx.reducedMotion ? 0 : Math.max(0, waveTime - purrStart);
    for (let i = 0; i < 12; i++) {
      const branch = i < 6 ? 0 : 1;
      const direction = branch === 0 ? 1 : -1;
      const u = modulo01((i % 6) / 6 + direction * tracerTravel * 0.32);
      const local = waveTime - u + branch * 0.5 / 26;
      const waveform = Math.sin(TAU * 26 * local) + 0.35 * Math.sin(TAU * 52 * local);
      this.catTracerPositions[i * 3] = -1.82 + u * 1.16;
      this.catTracerPositions[i * 3 + 1] = -0.47 + waveform * 0.048 * purr;
      this.catTracerPositions[i * 3 + 2] = 0.045 + branch * 0.012;
    }
    (this.catTracers.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    this.catTracers.material.uniforms.uPixelRatio.value = ctx.pixelRatio;
    this.catTracers.material.uniforms.uOpacity.value = purr * waveReveal * catAlpha
      * (0.86 + arrivalPulse * 0.14);

    const blochReveal = smooth((t - catStart - 0.28) / 0.38);
    this.blochVector.scale.setScalar(Math.max(0.001, smooth((t - catStart - 0.34) / 0.32)));
    this.catBlochGrid.rotation.z = ctx.reducedMotion ? 0 : Math.sin(catTime * 0.42) * 0.08;
    this.catBlochGrid.rotation.x = ctx.reducedMotion ? 0 : Math.cos(catTime * 0.31) * 0.05;
    this.catBlochGrid.scale.setScalar(1 + (ctx.reducedMotion ? 0 : Math.sin(catTime * 0.74) * 0.015));
    this.catBlochPhaseRing.rotation.x = relativePhase;
    this.catBlochPhaseRing.scale.setScalar(Math.max(0.001, blochReveal));
    this.catBlochPhaseBead.scale.setScalar(1 + coherent * 0.12 + arrivalPulse * 0.48);
    (this.catBlochPhaseBead.material as THREE.MeshBasicMaterial).opacity = blochReveal * catAlpha
      * (0.76 + coherent * 0.20);
    this.catBlochTip.scale.setScalar(Math.max(0.001, blochReveal
      * (1 + (ctx.reducedMotion ? 0 : Math.sin(catTime * 1.18) * 0.06) + arrivalPulse * 0.20)));
    (this.catBlochTip.material as THREE.MeshBasicMaterial).opacity = blochReveal * catAlpha
      * (0.54 + coherent * 0.20);
    // Both bars settle at exactly half height; shared glow never implies a selected outcome.
    this.probabilityFills.forEach((fill, index) => {
      const probabilityReveal = smooth((t - catStart - 0.34 - index * 0.08) / 0.30);
      fill.scale.y = Math.max(0.001, probabilityReveal);
      fill.scale.x = 1 + (ctx.reducedMotion ? 0 : coherent * 0.035 + arrivalPulse * 0.04);
      const material = fill.material as THREE.MeshBasicMaterial;
      material.opacity = (0.42 + purr * 0.22 + coherent * 0.06 + arrivalPulse * 0.12)
        * probabilityReveal * catAlpha;
    });

    const proofStart = this.timing.lines[39].start;
    const uniquenessStart = this.timing.lines[40].start;
    const existenceHit = this.timing.keywords[40];
    const proofAlpha = alphas.get(39) ?? 0;
    const proofTime = Math.max(0, t - proofStart);
    this.updateProofBoard(t, proofAlpha, ctx.reducedMotion);
    this.proofFrame.rotation.x = ctx.reducedMotion ? 0 : Math.sin(proofTime * 0.23) * 0.035;
    this.proofFrame.rotation.y = ctx.reducedMotion ? 0 : Math.sin(proofTime * 0.19) * 0.055;
    const witnessReveal = smooth((t - proofStart - 0.18) / 0.62);
    const evidenceReveal = smooth((t - proofStart - 0.22) / 0.64);
    const uniquenessDuration = Math.max(0.12, existenceHit.start - uniquenessStart - 0.18);
    const uniqueness = smooth((t - uniquenessStart) / uniquenessDuration);
    const witnessPulse = ctx.reducedMotion ? 0 : pulse(t, proofStart + 0.55, 0.18);
    this.proofWitness.scale.setScalar(Math.max(0.001, witnessReveal * (1 + witnessPulse * 0.12)));
    this.proofWitness.rotation.z = ctx.reducedMotion ? 0 : Math.sin(proofTime * 0.48) * 0.055 * witnessReveal;
    this.proofWitness.rotation.y = ctx.reducedMotion ? 0 : Math.sin(proofTime * 0.37) * 0.08 * witnessReveal;
    this.proofWitness.rotation.x = ctx.reducedMotion ? 0 : Math.sin(proofTime * 0.29) * 0.045 * witnessReveal;
    this.proofOrbits.update(t, ctx.audio, ctx.reducedMotion);
    this.proofOrbits.setOpacity(proofAlpha * witnessReveal * 0.46);
    const constructionReveal = smooth((t - proofStart - 0.24) / 1.08);
    const constructionTravel = ctx.reducedMotion
      ? constructionReveal
      : constructionReveal < 1
        ? constructionReveal
        : modulo01((t - proofStart - 1.32) / 2.60);
    const constructionAngle = -Math.PI / 2 + constructionTravel * TAU;
    setDrawRange(this.proofConstruction, Math.floor(constructionReveal * 97));
    this.proofConstructionNode.position.set(Math.cos(constructionAngle) * 0.70, Math.sin(constructionAngle) * 0.70, 0.035).applyEuler(PROOF_PLANE);
    const constructionPulse = ctx.reducedMotion ? 0 : Math.sin(t * 2.2);
    this.proofConstructionNode.scale.setScalar(Math.max(0.001, constructionReveal * (0.82 + 0.18 * constructionPulse)));
    (this.proofConstructionNode.material as THREE.MeshBasicMaterial).opacity = constructionReveal * (0.44 + 0.40 * Math.sin(Math.PI * constructionReveal)) * proofAlpha;
    this.proofEvidence.geometry.setDrawRange(0, Math.floor(evidenceReveal * 65));
    const evidenceTravel = ctx.reducedMotion
      ? evidenceReveal
      : evidenceReveal < 1
        ? evidenceReveal
        : modulo01((t - proofStart - 0.86) / 1.45);
    const evidenceArrival = ctx.reducedMotion ? 0 : cyclicPulse(t, proofStart + 0.86, 1.45, 0, 0.10);
    this.proofEvidenceCurve.getPoint(evidenceTravel, this.proofEvidenceDot.position);
    this.proofEvidenceDot.scale.setScalar(Math.max(0.001, evidenceReveal * (0.82 + witnessPulse * 0.18 + evidenceArrival * 0.16)));
    for (const arc of this.proofArcs) {
      const arcStart = (arc.uniqueness ? uniquenessStart : proofStart) + arc.delay;
      const duration = arc.uniqueness ? 0.72 : 0.58;
      const arcReveal = smooth((t - arcStart) / duration);
      const travel = ctx.reducedMotion ? 1 : arcReveal < 1 ? arcReveal : modulo01((t - arcStart - duration) / 2.35);
      setDrawRange(arc.line, Math.floor(arcReveal * (arc.segments + 1)));
      arc.curve.getPoint(travel, arc.head.position);
      arc.head.scale.setScalar(Math.max(0.001, arcReveal * (0.86 + 0.20 * Math.sin(Math.PI * travel))));
      (arc.head.material as THREE.MeshBasicMaterial).opacity = arcReveal * proofAlpha * 0.88;
    }
    const candidateReveal = smooth((t - uniquenessStart) / 0.28);
    this.proofCandidatePath.getPoint(uniqueness, this.proofCandidate.position);
    this.proofCandidate.scale.setScalar(Math.max(0.001, candidateReveal * (1 - uniqueness * 0.55)));
    this.proofCandidate.visible = candidateReveal > 0.001 && uniqueness < 0.995;
    const candidateAlpha = candidateReveal * (1 - uniqueness) * proofAlpha;
    (this.proofCandidate.material as THREE.MeshBasicMaterial).opacity = candidateAlpha * 0.9;
    const candidatePosition = this.proofCandidate.position;
    const candidateFloat = ctx.reducedMotion ? 0 : Math.sin(t * 1.1) * 1.2 * candidateAlpha;
    this.labelAnchor.set(candidatePosition.x + 0.06, candidatePosition.y + 0.055, candidatePosition.z + 0.02);
    this.shots.get(39)!.localToWorld(this.labelAnchor);
    const candidateScreen = this.projectToScreen(this.labelAnchor);
    this.proofCandidateLabel.style.left = `${candidateScreen.x}%`;
    this.proofCandidateLabel.style.top = `${candidateScreen.y}%`;
    this.proofCandidateLabel.style.transform = `translateY(${candidateFloat.toFixed(2)}px)`;
    this.proofCandidateLabel.style.opacity = String(candidateAlpha);
    this.proofCandidateLabel.style.visibility = candidateAlpha > 0.001 ? 'visible' : 'hidden';
    (this.proofEvidence.material as THREE.LineBasicMaterial).opacity = evidenceReveal * (0.62 + (ctx.reducedMotion ? 0 : 0.12 * Math.sin(t * 1.8))) * proofAlpha;
    const qedAge = Math.max(0, t - existenceHit.start);
    const qedReveal = smooth(qedAge / 0.22);
    const qedImpact = Math.exp(-qedAge * 5.5);
    const qedBreath = qedReveal * (ctx.reducedMotion ? 0.65 : Math.exp(-qedAge * 1.7));
    this.qed.style.transform = `scale(${qedReveal * (1 + qedImpact * 0.20)}) rotate(${qedReveal * -1.5}deg)`;
    this.qed.style.boxShadow = `0 0 ${(7 + qedImpact * 24 + qedBreath * 8).toFixed(2)}px rgba(237, 199, 106, ${(0.10 + qedImpact * 0.20 + qedBreath * 0.26).toFixed(3)})`;
    this.qed.style.backgroundColor = `rgba(237, 199, 106, ${(qedBreath * 0.055).toFixed(3)})`;
    this.proofConclusion.style.textShadow = `0 0 ${(4 + qedImpact * 15 + qedBreath * 5).toFixed(2)}px rgba(237, 199, 106, ${(qedReveal * (0.12 + qedImpact * 0.24 + qedBreath * 0.16)).toFixed(3)})`;

    this.positionLabels(t, labelAlphas, active, ctx.reducedMotion);
  }

  exit(_t: number) {}

  dispose() {
    this.depthGrid.dispose();
    this.spectrumFrame.dispose();
    this.proofOrbits.dispose();
    this.ambientParticles.dispose();
    this.nutrientFlow.dispose();
    this.worldLabels.length = 0;
    this.revealStages.length = 0;
    this.revealGates = new WeakMap();
    this.ribbons.length = 0;
    this.nutrientBranches.length = 0;
    this.microNodes.length = 0;
    this.microTransports.length = 0;
    this.microTransportEnergy = new Float32Array(0);
    this.microCells.length = 0;
    this.massLedgerValues.length = 0;
    this.massLedgerFlows.length = 0;
    this.lycopenePhotons.length = 0;
    this.lycopeneImpacts = new Float32Array(0);
    this.lycopeneBonds.length = 0;
    this.lycopeneCarbons.length = 0;
    this.lycopeneCarbonBase.length = 0;
    this.catAmplitudePackets.length = 0;
    this.catEars.length = 0;
    this.catEyes.length = 0;
    this.catPupils.length = 0;
    this.catEyelids.length = 0;
    this.catPaws.length = 0;
    this.catChamberFrames.length = 0;
    this.catProbabilityShells.length = 0;
    this.catProbabilityRadii = new Float32Array(0);
    this.catPhaseWaves.length = 0;
    this.catPhasePositions.length = 0;
    this.catPhaseReadoutKey = '';
    this.spectrumObjects.length = 0;
    this.spectrumBands.length = 0;
    this.peakMarkers.length = 0;
    this.proofArcs.length = 0;
    this.proofScopePulses.length = 0;
    this.proofRails.length = 0;
    this.proofCandidateNodes.length = 0;
    this.probabilityFills.length = 0;
    super.dispose();
  }
}

export const s06: SceneModule = {
  id: 'S06',
  title: 'EVERYTHING IS A POINT',
  create: () => new S06PointsScene(),
};

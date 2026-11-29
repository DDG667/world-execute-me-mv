import * as THREE from 'three';
import type { SceneContext, SceneModule } from '../core/types';
import { BaseScene } from './BaseScene';
import { TAU, clamp, mulberry32, smooth } from '../core/math';

interface Point2 { x: number; y: number }
interface Segment2 { a: Point2; b: Point2 }
interface FourierCoefficient { k: number; re: number; im: number; amp: number }
interface HeartbeatRing {
  mesh: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
  color: THREE.Color;
}
interface InteriorFragment {
  line: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>
    | THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  baseOpacity: number;
  phase: number;
  center: THREE.Vector3;
}
interface ExamAnswer {
  root: THREE.Group;
  curveRoot: THREE.Group;
  curve: THREE.Line | THREE.LineSegments;
  afterimage: THREE.Line | THREE.LineSegments;
  plate: THREE.Mesh<THREE.ExtrudeGeometry, THREE.MeshPhysicalMaterial>;
  halo: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  accessionPlate: THREE.Mesh<THREE.ExtrudeGeometry, THREE.MeshPhysicalMaterial>;
  accessionEdge: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  relief: THREE.InstancedMesh<THREE.CylinderGeometry, THREE.MeshStandardMaterial>;
  reliefSegments: number;
  annotation: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  equation: HTMLElement;
  number: HTMLElement;
  note: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  notePin: THREE.Mesh<THREE.CircleGeometry, THREE.MeshBasicMaterial>;
  check: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  plaque: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  plaqueLeader: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  equationAnchor: THREE.Vector3;
  numberAnchor: THREE.Vector3;
  basePosition: THREE.Vector3;
  baseRotation: THREE.Euler;
  name: string;
  family: string;
  fact: string;
  revealAt: number;
  baseOpacity: number;
  vertices: number;
  equationColumns: number;
  equationLines: number;
  numberColumns: number;
}

const INK = '#07090e';
const SLATE = '#111821';
const IVORY = '#eee8da';
const MUTED_TEXT = '#9aa5b5';
const RED = '#b96768';
const GOLD = '#b89a61';
const BLUE = '#627fa3';
const CARD_COLORS = [BLUE, RED, GOLD, RED, BLUE, GOLD, RED, BLUE, RED];
const FOURIER_TRAIL_SEGMENTS = 36;
const ESCAPE_TRAIL_POINTS = 81;
const DFT_SAMPLE_COUNT = 256;
const DFT_ZERO_TOLERANCE = 1e-10;
const FOURIER_PLANE_Z = .10;
const GALLERY_MOVE_DURATION = .44;
// The inspection key light lands on the incoming exhibit over this window.
// It is intentionally shorter than a gallery move so the light transfer reads
// as a deliberate raking pass rather than a second camera move.
const INSPECTION_GLIDE = .32;
// Begin inscribing a card just before the camera reaches it so a focused panel
// is never an empty black rectangle during the approach.
const CARD_DRAW_LEAD = .42;
const S14_END = 198.04;
// Leave a two-second final tableau for the escaped point, the nine answers and the exact field.
const ESCAPE_COMPLETE = 195.72;
const ESCAPE_START_Z = .88;
const ENTRY_MASK_BLACK = .08;
const ENTRY_MASK_DISSOLVE = .10;
const EXTERIOR_ANCHOR = new THREE.Vector3(.018, 0, 1.6);
// Sit far enough behind the forward cusp to read one chamber rather than a wall.
// The hidden entry cut may move the rig freely; every visible interior frame is anchored here.
const INTERIOR_ANCHOR = new THREE.Vector3(0, 0, .24);
const INTERIOR_LOOK_AT = new THREE.Vector3(0, 0, .84);
const EXTERIOR_SIGNED_MARGIN = .14;
const INTERIOR_SIGNED_MARGIN = .12;
const RAY_START_CLEARANCE = .045;
const CHAMBER_GUIDE_MARGIN = INTERIOR_SIGNED_MARGIN + .025;
const CHAMBER_GUIDE_Z0 = .38;
const CHAMBER_GUIDE_Z1 = .68;
const CHAMBER_GUIDE_STEPS = 44;
const CHAMBER_GUIDE_ANGLES = [-2.62, -1.62, -.86, .86, 1.62, 2.62] as const;
const CHAMBER_RING_Z = [.42, .475, .53, .585, .64, .70] as const;
const CHAMBER_RING_STEPS = 72;
const HEART_WIRE_LATITUDES = 12;
const HEART_WIRE_LONGITUDES = 20;
const FIELD_CONTOUR_Z = .56;
const FIELD_CONTOUR_TARGETS = [-.14, -.18, -.20] as const;
const FIELD_CONTOUR_STEPS = 96;
const GALLERY_INDEX_TOP = .775;
const HEARTBEAT_PERIOD = 1.16;
const HEARTBEAT_RING_COUNT = 4;
const INTERIOR_FRAGMENT_MIN_STEP = INTERIOR_SIGNED_MARGIN + .008;

function parametricHeart(t: number): Point2 {
  return {
    x: 16 * Math.sin(t) ** 3,
    y: 13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t),
  };
}

interface FourierSynthesis {
  coefficients: FourierCoefficient[];
  cx: number;
  cy: number;
  scale: number;
  error: number;
  partialErrors: number[];
  binCount: number;
}

function evaluateFourier(coefficients: FourierCoefficient[], tau: number, count = coefficients.length): Point2 {
  let x = 0, y = 0;
  for (let i = 0; i < count; i++) {
    const c = coefficients[i];
    const angle = c.k * tau;
    const cosine = Math.cos(angle), sine = Math.sin(angle);
    x += c.re * cosine - c.im * sine;
    y += c.re * sine + c.im * cosine;
  }
  return { x, y };
}

function computeHeartDft(sampleCount = DFT_SAMPLE_COUNT): FourierSynthesis {
  const samples = Array.from({ length: sampleCount }, (_, j) => parametricHeart(TAU * j / sampleCount));
  const cosine = new Float64Array(sampleCount);
  const sine = new Float64Array(sampleCount);
  for (let j = 0; j < sampleCount; j++) {
    cosine[j] = Math.cos(-TAU * j / sampleCount);
    sine[j] = Math.sin(-TAU * j / sampleCount);
  }

  // Evaluate every bin of the real 256-sample DFT, then fold bins above Nyquist
  // to signed harmonics. Round-off-only bins are zeroed before retaining support.
  const raw: FourierCoefficient[] = [];
  for (let k = 0; k < sampleCount; k++) {
    let re = 0, im = 0;
    for (let j = 0; j < sampleCount; j++) {
      const twiddle = (k * j) % sampleCount;
      const c = cosine[twiddle], s = sine[twiddle];
      re += samples[j].x * c - samples[j].y * s;
      im += samples[j].x * s + samples[j].y * c;
    }
    re /= sampleCount; im /= sampleCount;
    raw.push({ k: k <= sampleCount / 2 ? k : k - sampleCount, re, im, amp: Math.hypot(re, im) });
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of samples) {
    minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
  }
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
  const scale = Math.min(2.7 / (maxX - minX), 1.52 / (maxY - minY));
  const coefficients = raw.map(c => ({
    k: c.k,
    re: c.re * scale,
    im: c.im * scale,
    amp: c.amp * scale,
  })).filter(c => c.amp > DFT_ZERO_TOLERANCE)
    .sort((a, b) => b.amp - a.amp || a.k - b.k);

  let error = 0;
  for (let j = 0; j < samples.length; j++) {
    const p = evaluateFourier(coefficients, TAU * j / sampleCount);
    error = Math.max(error, Math.hypot(p.x - samples[j].x * scale, p.y - samples[j].y * scale));
  }
  const partialErrors = coefficients.map((_, n) => {
    let partialError = 0;
    for (let j = 0; j < samples.length; j++) {
      const p = evaluateFourier(coefficients, TAU * j / sampleCount, n + 1);
      partialError = Math.max(partialError, Math.hypot(p.x - samples[j].x * scale, p.y - samples[j].y * scale));
    }
    return partialError;
  });
  return { coefficients, cx, cy, scale, error, partialErrors, binCount: raw.length };
}

function fitPoints(points: Point2[], width: number, height: number): Point2[] {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of points) {
    minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
  }
  const scale = Math.min(width / Math.max(1e-9, maxX - minX), height / Math.max(1e-9, maxY - minY));
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
  return points.map(p => ({ x: (p.x - cx) * scale, y: (p.y - cy) * scale }));
}

function fitSegments(segments: Segment2[], width: number, height: number): Segment2[] {
  const points = segments.flatMap(s => [s.a, s.b]);
  const lookup = new Map<Point2, Point2>();
  for (const p of points) lookup.set(p, { x: 0, y: 0 });
  const fitted = fitPoints([...lookup.keys()], width, height);
  [...lookup.keys()].forEach((p, i) => Object.assign(lookup.get(p)!, fitted[i]));
  return segments.map(s => ({ a: lookup.get(s.a)!, b: lookup.get(s.b)! }));
}

function marchingSquares(
  f: (x: number, y: number) => number,
  x0: number, x1: number, y0: number, y1: number,
  resolution: number,
): Segment2[] {
  const values = new Float64Array((resolution + 1) ** 2);
  const dx = (x1 - x0) / resolution, dy = (y1 - y0) / resolution;
  const value = (i: number, j: number) => values[j * (resolution + 1) + i];
  for (let j = 0; j <= resolution; j++) {
    for (let i = 0; i <= resolution; i++) values[j * (resolution + 1) + i] = f(x0 + i * dx, y0 + j * dy);
  }
  const segments: Segment2[] = [];
  const crossing = (a: Point2, b: Point2, fa: number, fb: number): Point2 | null => {
    if (fa === 0) return a;
    if (fb === 0) return b;
    if ((fa < 0) === (fb < 0)) return null;
    const u = fa / (fa - fb);
    return { x: a.x + (b.x - a.x) * u, y: a.y + (b.y - a.y) * u };
  };
  for (let j = 0; j < resolution; j++) {
    for (let i = 0; i < resolution; i++) {
      const corners = [
        { x: x0 + i * dx, y: y0 + j * dy },
        { x: x0 + (i + 1) * dx, y: y0 + j * dy },
        { x: x0 + (i + 1) * dx, y: y0 + (j + 1) * dy },
        { x: x0 + i * dx, y: y0 + (j + 1) * dy },
      ];
      const v = [value(i, j), value(i + 1, j), value(i + 1, j + 1), value(i, j + 1)];
      const hits: Point2[] = [];
      for (let e = 0; e < 4; e++) {
        const p = crossing(corners[e], corners[(e + 1) % 4], v[e], v[(e + 1) % 4]);
        if (p) hits.push(p);
      }
      if (hits.length === 2) {
        if (hits[0].x !== hits[1].x || hits[0].y !== hits[1].y) segments.push({ a: hits[0], b: hits[1] });
      } else if (hits.length === 4) {
        const center = f(x0 + (i + .5) * dx, y0 + (j + .5) * dy);
        if ((center < 0) === (v[0] < 0)) {
          segments.push({ a: hits[0], b: hits[1] }, { a: hits[2], b: hits[3] });
        } else {
          segments.push({ a: hits[0], b: hits[3] }, { a: hits[1], b: hits[2] });
        }
      }
    }
  }
  return segments;
}

function sampledCurve(fn: (t: number) => Point2, count = 640, from = 0, to = TAU): Point2[] {
  return Array.from({ length: count + 1 }, (_, i) => fn(from + (to - from) * i / count));
}

function curveGeometry(points: Point2[], z = .025): THREE.BufferGeometry {
  return new THREE.BufferGeometry().setFromPoints(points.map(p => new THREE.Vector3(p.x, p.y, z)));
}

function segmentGeometry(segments: Segment2[], z = .025): THREE.BufferGeometry {
  const positions = new Float32Array(segments.length * 6);
  segments.forEach((s, i) => {
    positions.set([s.a.x, s.a.y, z, s.b.x, s.b.y, z], i * 6);
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  return geometry;
}

function makeCurve(points: Point2[], color = RED, opacity = .94) {
  const material = new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthWrite: false });
  const curve = new THREE.Line(curveGeometry(points), material);
  curve.renderOrder = 4;
  return curve;
}

function makeSegmentCurve(segments: Segment2[], color = RED, opacity = .94) {
  const material = new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthWrite: false });
  const curve = new THREE.LineSegments(segmentGeometry(segments), material);
  curve.renderOrder = 4;
  return curve;
}

function smoother(x: number): number {
  const q = clamp(x);
  return q * q * q * (q * (q * 6 - 15) + 10);
}

function cardGeometry(width: number, height: number, depth: number): THREE.ExtrudeGeometry {
  const x = width / 2, y = height / 2, r = .055;
  const shape = new THREE.Shape();
  shape.moveTo(-x + r, -y);
  shape.lineTo(x - r, -y);
  shape.quadraticCurveTo(x, -y, x, -y + r);
  shape.lineTo(x, y - r);
  shape.quadraticCurveTo(x, y, x - r, y);
  shape.lineTo(-x + r, y);
  shape.quadraticCurveTo(-x, y, -x, y - r);
  shape.lineTo(-x, -y + r);
  shape.quadraticCurveTo(-x, -y, -x + r, -y);
  const geometry = new THREE.ExtrudeGeometry(shape, {
    depth, steps: 1, bevelEnabled: true, bevelThickness: .012,
    bevelSize: .014, bevelSegments: 2, curveSegments: 5,
  });
  geometry.translate(0, 0, -depth / 2);
  geometry.computeVertexNormals();
  return geometry;
}

function makeRelief(segments: Segment2[], color: THREE.ColorRepresentation): THREE.InstancedMesh<THREE.CylinderGeometry, THREE.MeshStandardMaterial> {
  const geometry = new THREE.CylinderGeometry(.010, .010, 1, 7, 1, false);
  const material = new THREE.MeshStandardMaterial({
    color, emissive: new THREE.Color(color).multiplyScalar(.22),
    metalness: .58, roughness: .24, transparent: true, opacity: .94,
  });
  const mesh = new THREE.InstancedMesh(geometry, material, Math.max(1, segments.length));
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  mesh.frustumCulled = false;
  mesh.renderOrder = 3;
  const dummy = new THREE.Object3D();
  const up = new THREE.Vector3(0, 1, 0);
  const direction = new THREE.Vector3();
  segments.forEach((segment, i) => {
    direction.set(segment.b.x - segment.a.x, segment.b.y - segment.a.y, 0);
    const length = direction.length();
    dummy.position.set((segment.a.x + segment.b.x) / 2, (segment.a.y + segment.b.y) / 2, .047);
    dummy.quaternion.setFromUnitVectors(up, length > 1e-8 ? direction.multiplyScalar(1 / length) : up);
    dummy.scale.set(1, length, 1);
    dummy.updateMatrix();
    mesh.setMatrixAt(i, dummy.matrix);
  });
  mesh.instanceMatrix.needsUpdate = true;
  mesh.count = 0;
  return mesh;
}

class DepthDust {
  readonly points: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;

  constructor(count: number, bounds: THREE.Vector3, color: THREE.ColorRepresentation, size: number, seed: number, drift = .05, sourcePositions?: Float32Array) {
    const rng = mulberry32(seed);
    const positions = sourcePositions?.slice() ?? new Float32Array(count * 3);
    const phases = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      if (!sourcePositions) {
        positions.set([
          (rng() * 2 - 1) * bounds.x,
          (rng() * 2 - 1) * bounds.y,
          (rng() * 2 - 1) * bounds.z,
        ], i * 3);
      }
      phases[i] = rng() * TAU;
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('aPhase', new THREE.BufferAttribute(phases, 1));
    geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 100);
    const material = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      uniforms: {
        uTime: { value: 0 }, uMotion: { value: 1 }, uPixelRatio: { value: 1 },
        uColor: { value: new THREE.Color(color) }, uSize: { value: size },
        uOpacity: { value: .3 }, uDrift: { value: drift },
      },
      vertexShader: `
        attribute float aPhase;
        uniform float uTime,uMotion,uPixelRatio,uSize,uDrift;
        varying float vAlpha;
        void main(){
          float t=uTime*uMotion;
          vec3 p=position;
          p.x+=sin(t*.17+aPhase)*uDrift;
          p.y+=cos(t*.13+aPhase*1.7)*uDrift*.7;
          p.z+=sin(t*.11+aPhase*.73)*uDrift;
          vec4 mv=modelViewMatrix*vec4(p,1.);
          gl_Position=projectionMatrix*mv;
          gl_PointSize=clamp(uSize*uPixelRatio*(3.5/max(.12,-mv.z)),1.,24.);
          vAlpha=.38+.62*pow(.5+.5*sin(aPhase*2.7+uTime*.8*uMotion),2.);
        }`,
      fragmentShader: `
        uniform vec3 uColor;uniform float uOpacity;varying float vAlpha;
        void main(){
          float d=length(gl_PointCoord-.5)*2.;
          if(d>1.)discard;
          float core=1.-smoothstep(0.,.24,d);
          float halo=exp(-d*d*5.)*.55;
          gl_FragColor=vec4(uColor*(core+halo),(core+halo)*uOpacity*vAlpha);
        }`,
    });
    this.points = new THREE.Points(geometry, material);
    this.points.frustumCulled = false;
    this.points.renderOrder = 6;
  }

  update(t: number, pixelRatio: number, reducedMotion: boolean, opacity: number): void {
    const uniforms = this.points.material.uniforms;
    uniforms.uTime.value = reducedMotion ? 0 : t;
    uniforms.uMotion.value = reducedMotion ? 0 : 1;
    uniforms.uPixelRatio.value = pixelRatio;
    uniforms.uOpacity.value = opacity;
  }
}

function taubinField(x: number, y: number, z: number): number {
  const x2 = x * x, y2 = y * y, z2 = z * z;
  const q = x2 + 2.25 * y2 + z2 - 1;
  return q ** 3 - x2 * z ** 3 - .1125 * y2 * z ** 3;
}

function taubinSignedStepAt(x: number, y: number, z: number): number {
  const q = x * x + 2.25 * y * y + z * z - 1;
  const q2 = q * q, z2 = z * z, z3 = z2 * z;
  const gx = 6 * x * q2 - 2 * x * z3;
  const gy = 13.5 * y * q2 - .225 * y * z3;
  const gz = 6 * z * q2 - 3 * x * x * z2 - .3375 * y * y * z2;
  return taubinField(x, y, z) / (Math.hypot(gx, gy, gz) + .0001);
}

function taubin(p: THREE.Vector3): number {
  return taubinField(p.x, p.y, p.z);
}

function taubinSignedStep(p: THREE.Vector3): number {
  return taubinSignedStepAt(p.x, p.y, p.z);
}

function taubinSurfaceProbes(): THREE.Vector3[] {
  const directions: Array<[number, number, number]> = [
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
    [0, 0, 1], [0, 0, -1], [.58, .52, .62], [-.58, -.52, .62],
  ];
  return directions.map(direction => {
    const d = new THREE.Vector3(...direction).normalize();
    let lo = 0, hi = 2;
    for (let i = 0; i < 34; i++) {
      const mid = (lo + hi) / 2;
      if (taubinField(d.x * mid, d.y * mid, d.z * mid) < 0) lo = mid;
      else hi = mid;
    }
    return d.multiplyScalar((lo + hi) / 2);
  });
}

interface ChamberGuideBuild {
  positions: Float32Array;
  orders: Float32Array;
  segmentCount: number;
  minSignedStep: number;
  ringCount: number;
}

function chamberGuideRadius(z: number, angle: number): number {
  if (taubinSignedStepAt(0, 0, z) > -CHAMBER_GUIDE_MARGIN) return 0;
  const dx = Math.cos(angle), dy = .72 * Math.sin(angle);
  let safe = 0, outside = 1.25;
  for (let i = 0; i < 22; i++) {
    const radius = .5 * (safe + outside);
    if (taubinSignedStepAt(dx * radius, dy * radius, z) <= -CHAMBER_GUIDE_MARGIN) safe = radius;
    else outside = radius;
  }
  // A small inset keeps the complete segment, not just its endpoints, in the safe volume.
  return safe * .975;
}

function buildChamberGuides(): ChamberGuideBuild {
  const positions: number[] = [];
  const orders: number[] = [];
  let minSignedStep = Infinity;
  const segmentSafe = (a: THREE.Vector3, b: THREE.Vector3, samples: number): boolean => {
    let safe = true;
    for (let sample = 0; sample <= samples; sample++) {
      const u = sample / samples;
      const d = taubinSignedStepAt(
        THREE.MathUtils.lerp(a.x, b.x, u),
        THREE.MathUtils.lerp(a.y, b.y, u),
        THREE.MathUtils.lerp(a.z, b.z, u),
      );
      minSignedStep = Math.min(minSignedStep, d);
      if (d > -INTERIOR_SIGNED_MARGIN) { safe = false; break; }
    }
    return safe;
  };
  CHAMBER_GUIDE_ANGLES.forEach(angle => {
    let previous: THREE.Vector3 | null = null;
    for (let i = 0; i <= CHAMBER_GUIDE_STEPS; i++) {
      const q = i / CHAMBER_GUIDE_STEPS;
      const z = THREE.MathUtils.lerp(CHAMBER_GUIDE_Z0, CHAMBER_GUIDE_Z1, q);
      const radius = chamberGuideRadius(z, angle);
      const current = new THREE.Vector3(Math.cos(angle) * radius, .72 * Math.sin(angle) * radius, z);
      if (previous) {
        if (previous.distanceToSquared(current) > 1e-10 && segmentSafe(previous, current, 5)) {
          positions.push(previous.x, previous.y, previous.z, current.x, current.y, current.z);
          orders.push((i - 1) / CHAMBER_GUIDE_STEPS, q);
        }
      }
      previous = current;
    }
  });
  // Transverse ribs turn the four meridians into a chamber cage. Each ring is
  // inset from the exact surface and its complete segments are field-checked.
  let ringCount = 0;
  CHAMBER_RING_Z.forEach(z => {
    const order = clamp((z - CHAMBER_GUIDE_Z0) / (CHAMBER_GUIDE_Z1 - CHAMBER_GUIDE_Z0));
    const points: THREE.Vector3[] = [];
    for (let i = 0; i < CHAMBER_RING_STEPS; i++) {
      const angle = TAU * i / CHAMBER_RING_STEPS;
      const radius = chamberGuideRadius(z, angle);
      points.push(new THREE.Vector3(Math.cos(angle) * radius, .72 * Math.sin(angle) * radius, z));
    }
    let ringSegments = 0;
    for (let i = 0; i < points.length; i++) {
      const a = points[i], b = points[(i + 1) % points.length];
      if (a.distanceToSquared(b) <= 1e-10 || !segmentSafe(a, b, 4)) continue;
      positions.push(a.x, a.y, a.z, b.x, b.y, b.z);
      orders.push(order, order);
      ringSegments++;
    }
    if (ringSegments > 0) ringCount++;
  });
  return {
    positions: new Float32Array(positions), orders: new Float32Array(orders),
    segmentCount: positions.length / 6, minSignedStep, ringCount,
  };
}

function taubinSurfaceRadius(direction: THREE.Vector3): number {
  let lo = 0, hi = 2.4;
  for (let i = 0; i < 8 && taubinField(direction.x * hi, direction.y * hi, direction.z * hi) < 0; i++) hi *= 1.35;
  for (let i = 0; i < 40; i++) {
    const mid = .5 * (lo + hi);
    if (taubinField(direction.x * mid, direction.y * mid, direction.z * mid) < 0) lo = mid;
    else hi = mid;
  }
  return .5 * (lo + hi);
}

function taubinInsetRadius(direction: THREE.Vector3, margin: number): number {
  const surface = taubinSurfaceRadius(direction);
  if (taubinSignedStepAt(direction.x * surface, direction.y * surface, direction.z * surface) <= -margin) return surface;
  let lo = 0, hi = surface;
  for (let i = 0; i < 28; i++) {
    const mid = .5 * (lo + hi);
    if (taubinSignedStepAt(direction.x * mid, direction.y * mid, direction.z * mid) <= -margin) lo = mid;
    else hi = mid;
  }
  return lo;
}

interface HeartWireBuild {
  positions: Float32Array;
  colors: Float32Array;
  segmentCount: number;
  minSignedStep: number;
}

function buildHeartWireframe(): HeartWireBuild {
  const positions: number[] = [];
  const colors: number[] = [];
  let minSignedStep = Infinity;
  const lowColor = new THREE.Color('#6f8fb8');
  const highColor = new THREE.Color('#c7a36a');
  const colorA = new THREE.Color();
  const colorB = new THREE.Color();
  const margin = INTERIOR_SIGNED_MARGIN + .008;
  const grid: THREE.Vector3[][] = [];
  for (let lat = 0; lat <= HEART_WIRE_LATITUDES; lat++) {
    const theta = Math.PI * lat / HEART_WIRE_LATITUDES;
    const sinTheta = Math.sin(theta);
    const row: THREE.Vector3[] = [];
    for (let lon = 0; lon < HEART_WIRE_LONGITUDES; lon++) {
      const phi = TAU * lon / HEART_WIRE_LONGITUDES;
      const direction = new THREE.Vector3(
        sinTheta * Math.cos(phi),
        sinTheta * Math.sin(phi),
        Math.cos(theta),
      ).normalize();
      const radius = taubinInsetRadius(direction, margin);
      row.push(direction.multiplyScalar(radius));
    }
    grid.push(row);
  }
  const pointColor = (point: THREE.Vector3, target: THREE.Color) => target.copy(lowColor)
    .lerp(highColor, clamp((point.y + 1.25) / 2.5));
  const addSegment = (a: THREE.Vector3, b: THREE.Vector3) => {
    if (a.distanceToSquared(b) <= 1e-10) return;
    for (let sample = 0; sample <= 4; sample++) {
      const u = sample / 4;
      const d = taubinSignedStepAt(
        THREE.MathUtils.lerp(a.x, b.x, u),
        THREE.MathUtils.lerp(a.y, b.y, u),
        THREE.MathUtils.lerp(a.z, b.z, u),
      );
      minSignedStep = Math.min(minSignedStep, d);
      if (d > -INTERIOR_SIGNED_MARGIN) return;
    }
    const ca = pointColor(a, colorA), cb = pointColor(b, colorB);
    positions.push(a.x, a.y, a.z, b.x, b.y, b.z);
    colors.push(ca.r, ca.g, ca.b, cb.r, cb.g, cb.b);
  };
  for (let lat = 0; lat < HEART_WIRE_LATITUDES; lat++) {
    for (let lon = 0; lon < HEART_WIRE_LONGITUDES; lon++) {
      addSegment(grid[lat][lon], grid[lat + 1][lon]);
    }
  }
  for (let lat = 1; lat < HEART_WIRE_LATITUDES; lat++) {
    for (let lon = 0; lon < HEART_WIRE_LONGITUDES; lon++) {
      addSegment(grid[lat][lon], grid[lat][(lon + 1) % HEART_WIRE_LONGITUDES]);
    }
  }
  return {
    positions: new Float32Array(positions), colors: new Float32Array(colors),
    segmentCount: positions.length / 6, minSignedStep,
  };
}

interface FieldContourBuild {
  positions: Float32Array;
  segmentCount: number;
  distance: number;
  minSignedStep: number;
}

function buildFieldContours(): FieldContourBuild[] {
  const contours: FieldContourBuild[] = [];
  const z = FIELD_CONTOUR_Z;
  const centerStep = taubinSignedStepAt(0, 0, z);
  FIELD_CONTOUR_TARGETS.forEach(target => {
    if (centerStep > target) return;
    const radiusAt = (angle: number): number => {
      const dx = Math.cos(angle), dy = Math.sin(angle);
      let safe = 0, outside = 1.25;
      for (let i = 0; i < 9 && taubinSignedStepAt(dx * outside, dy * outside, z) <= target; i++) outside *= 1.18;
      for (let i = 0; i < 26; i++) {
        const radius = .5 * (safe + outside);
        if (taubinSignedStepAt(dx * radius, dy * radius, z) <= target) safe = radius;
        else outside = radius;
      }
      return safe;
    };
    const points: THREE.Vector3[] = [];
    for (let i = 0; i < FIELD_CONTOUR_STEPS; i++) {
      const angle = TAU * i / FIELD_CONTOUR_STEPS;
      const radius = radiusAt(angle);
      points.push(new THREE.Vector3(Math.cos(angle) * radius, Math.sin(angle) * radius, z));
    }
    const positions: number[] = [];
    let minSignedStep = Infinity;
    let segmentCount = 0;
    for (let i = 0; i < points.length; i++) {
      const a = points[i], b = points[(i + 1) % points.length];
      if (a.distanceToSquared(b) <= 1e-10) continue;
      let safe = true;
      for (let sample = 0; sample <= 3; sample++) {
        const u = sample / 3;
        const d = taubinSignedStepAt(
          THREE.MathUtils.lerp(a.x, b.x, u),
          THREE.MathUtils.lerp(a.y, b.y, u),
          z,
        );
        minSignedStep = Math.min(minSignedStep, d);
        if (d > -INTERIOR_SIGNED_MARGIN) { safe = false; break; }
      }
      if (!safe) continue;
      positions.push(a.x, a.y, a.z, b.x, b.y, b.z);
      segmentCount++;
    }
    if (segmentCount > 0) {
      contours.push({
        positions: new Float32Array(positions), segmentCount, distance: target, minSignedStep,
      });
    }
  });
  return contours;
}

function escapePointAt(progress: number, target: THREE.Vector3): THREE.Vector3 {
  const q = clamp(progress);
  const lateral = Math.sin(Math.PI * q);
  // Linger in the chamber, then make one quiet, monotonic outward journey.
  // The restrained drift also keeps the complete path inside a portrait frustum.
  const travel = .18 * q + .82 * smoother(q);
  return target.set(
    .16 * lateral + .025 * Math.sin(TAU * q) * lateral,
    .045 * Math.sin(TAU * q) * lateral,
    ESCAPE_START_Z + 1.74 * travel,
  );
}

const sdfVertex = `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const sdfFragment = `
  precision highp float;
  varying vec2 vUv;
  uniform vec3 uRo, uRight, uUp, uForward;
  uniform float uTanFov, uAspect, uTime, uInside, uXray, uBlackout, uAftermath, uHandoff;

  float heart(vec3 p) {
    float q = p.x*p.x + 2.25*p.y*p.y + p.z*p.z - 1.0;
    return q*q*q - p.x*p.x*p.z*p.z*p.z - 0.1125*p.y*p.y*p.z*p.z*p.z;
  }
  vec3 gradient(vec3 p) {
    float q = p.x*p.x + 2.25*p.y*p.y + p.z*p.z - 1.0;
    float q2 = q*q;
    return vec3(
      6.0*p.x*q2 - 2.0*p.x*p.z*p.z*p.z,
      13.5*p.y*q2 - 0.225*p.y*p.z*p.z*p.z,
      6.0*p.z*q2 - 3.0*p.x*p.x*p.z*p.z - 0.3375*p.y*p.y*p.z*p.z
    );
  }
  float trace(vec3 ro, vec3 rd, out vec3 hit) {
    float radius = 1.55;
    float b = dot(ro, rd);
    float c = dot(ro, ro) - radius*radius;
    float h = b*b - c;
    if (h < 0.0) return -1.0;
    h = sqrt(h);
    float nearT = max(0.0, -b-h);
    float farT = -b+h;
    bool inside = heart(ro) < 0.0;
    // Start beyond the near plane: a surface inside the clearance is not a hit.
    float startT = max(inside ? 0.018 : nearT + 0.003, ${RAY_START_CLEARANCE.toFixed(3)});
    float t = startT;
    float previousT = t;
    float previousF = heart(ro + rd*t);
    for (int i = 0; i < 88; i++) {
      if (t > farT) break;
      vec3 p = ro + rd*t;
      float f = heart(p);
      vec3 g = gradient(p);
      bool crossed = f == 0.0 || ((f < 0.0) != (previousF < 0.0));
      if (crossed) {
        if (f == 0.0) { hit = p; return t; }
        // Refine the entry/exit bracket instead of accepting a near-zero field.
        float lo = previousT;
        float hi = t;
        float flo = previousF;
        for (int j = 0; j < 10; j++) {
          float mid = 0.5*(lo+hi);
          float fm = heart(ro + rd*mid);
          if ((fm < 0.0) == (flo < 0.0)) {
            lo = mid;
            flo = fm;
          } else {
            hi = mid;
          }
        }
        float refinedT = 0.5*(lo+hi);
        hit = ro + rd*refinedT;
        return refinedT;
      }
      float d = f / (length(g) + 0.0001);
      // Tangential exterior rays may approach without changing sign.
      if (!inside && abs(d) < 0.00045) {
        float denominator = dot(g, rd);
        if (abs(denominator) > 0.0001) {
          float refinedT = t - f/denominator;
          if (refinedT > startT && abs(refinedT-t) < 0.004) {
            hit = ro + rd*refinedT;
            return refinedT;
          }
        }
      }
      float stepLength = clamp(abs(d) * (inside ? 0.58 : 0.72), 0.003, inside ? 0.12 : 0.22);
      previousT = t;
      previousF = f;
      t += stepLength;
    }
    return -1.0;
  }
  float occlusion(vec3 p, vec3 n) {
    float occ = 0.0;
    float weight = 1.0;
    for (int i = 1; i <= 4; i++) {
      float h = 0.035 * float(i);
      float d = heart(p + n*h) / (length(gradient(p + n*h)) + 0.0001);
      occ += (h-d)*weight;
      weight *= 0.58;
    }
    return clamp(1.0-occ*2.2, 0.28, 1.0);
  }
  float shadow(vec3 p, vec3 lightDir) {
    float res = 1.0;
    float t = 0.025;
    for (int i = 0; i < 24; i++) {
      float d = heart(p + lightDir*t);
      res = min(res, 10.0*d/t);
      t += clamp(d, 0.018, 0.16);
      if (d < 0.001 || t > 2.4) break;
    }
    return clamp(res, 0.18, 1.0);
  }
  vec3 chamberSurface(vec3 hit, vec3 n, vec3 rd, vec3 bg) {
    vec3 viewDir=-rd;
    float facing=clamp(dot(n,viewDir),0.0,1.0);
    float rim=pow(1.0-facing,2.4);
    float distanceShade=smoothstep(0.12,1.15,length(hit-uRo));
    float key=max(dot(n,normalize(vec3(-0.45,0.62,1.0))),0.0);
    vec3 col=mix(vec3(0.020,0.012,0.017),vec3(0.085,0.027,0.038),0.34+0.66*distanceShade);
    col*=0.64+0.36*key;
    col+=vec3(0.10,0.12,0.18)*rim*0.20;

    // Heart-wall strata: slow temperature bands plus fixed chamber ribbing.
    float strata = 0.5+0.5*sin(hit.z*23.0 - uTime*0.18 + hit.y*4.2);
    col += vec3(0.050,0.020,0.024)*strata*(0.24+0.62*rim);
    float ribbing = pow(0.5+0.5*sin(atan(hit.y,hit.x)*11.0 + hit.z*7.0), 7.0);
    col += vec3(0.055,0.026,0.028)*ribbing*0.28;

    // A thin, field-consistent contour follows the chamber wall outward.
    float wallRadius=length(hit.xy);
    float wallContour=1.0-smoothstep(0.0,0.028,abs(fract(wallRadius*8.5 - uTime*0.055)-0.5));
    col += vec3(0.12,0.055,0.050)*wallContour*(0.16+0.84*rim)*0.28;
    float strata2 = 0.5+0.5*sin(hit.z*46.0 - uTime*0.34 + atan(hit.y,hit.x)*2.2);
    col += vec3(0.030,0.012,0.016)*strata2*(0.2+0.8*rim);
    float groove = pow(0.5+0.5*sin(hit.z*84.0 + atan(hit.y,hit.x)*7.0 + uTime*0.12), 12.0);
    col += vec3(0.038,0.016,0.018)*groove*0.22;

    // One forward aperture, not stacked transparent sections. The shell remains
    // exact F = 0 geometry; only its presentation becomes a staged ghost cutaway.
    float portalRadius=length(hit.xy/vec2(0.48,0.34));
    float portalFront=smoothstep(0.30,0.64,hit.z);
    float aperture=(1.0-smoothstep(0.74,1.10,portalRadius))*portalFront;
    float portalRim=exp(-pow((portalRadius-1.0)*16.0,2.0))*portalFront;
    col+=vec3(0.32,0.23,0.15)*portalRim*uXray*0.10;
    // Inner glow just inside the aperture keeps the tunnel from going black.
    float innerGlow=(1.0-smoothstep(0.60,1.02,portalRadius))*portalFront;
    col+=vec3(0.10,0.034,0.042)*innerGlow*uXray*0.22;
    col=mix(col,bg,aperture*uXray*0.90);
    return col;
  }
  vec3 environment(vec3 d) {
    float warm = pow(max(dot(d, normalize(vec3(-0.45, -0.25, 1.0))), 0.0), 20.0);
    float cool = pow(max(dot(d, normalize(vec3(0.8, -0.35, 0.25))), 0.0), 12.0);
    float strip = pow(max(0.0, 1.0-abs(d.x*0.72+d.z*0.38-0.18)*3.2), 10.0);
    return vec3(0.014,0.018,0.030) + vec3(0.72,0.38,0.25)*warm
      + vec3(0.12,0.24,0.55)*cool + vec3(0.58,0.53,0.44)*strip*0.24;
  }
  vec3 background(vec2 uv) {
    vec2 p = (uv-0.5)*vec2(uAspect,1.0);
    float radius = length(p);
    float glow = exp(-2.8*length(p-vec2(0.08,0.04)));
    float halo = exp(-8.0*abs(radius-0.31));
    vec3 col = mix(vec3(0.006,0.008,0.018), vec3(0.055,0.006,0.019), glow);
    col += vec3(0.09,0.012,0.025)*halo;
    float contour = 1.0-smoothstep(0.0,0.035,abs(fract(radius*13.0-uTime*0.16)-0.5));
    float pulse = 0.68+0.32*sin(radius*19.0-uTime*0.72);
    vec3 contourColor = mix(vec3(0.012,0.025,0.052),vec3(0.034,0.012,0.046),0.5+0.5*sin(radius*8.0+uTime*0.24));
    col += contourColor*contour*pulse*(1.0-uInside);
    col *= 1.0-uInside*0.22;
    return col;
  }
  vec3 present(vec3 col) {
    return mix(col,vec3(0.0),clamp(uBlackout,0.0,1.0));
  }
  void main() {
    vec2 ndc = vUv*2.0-1.0;
    vec3 rd = normalize(uForward + ndc.x*uAspect*uTanFov*uRight + ndc.y*uTanFov*uUp);
    vec3 bg = background(vUv);
    vec3 hit;
    float t = trace(uRo, rd, hit);
    if (t < 0.0) { gl_FragColor = vec4(present(bg),1.0); return; }
    vec3 n = normalize(gradient(hit));
    if (dot(n,rd) > 0.0) n = -n;
    if(uInside>.5){
      vec3 chamber=chamberSurface(hit,n,rd,bg);
      float chamberFog=1.0-exp(-t*0.012);
      vec3 inner=mix(chamber,bg,chamberFog);
      vec2 ip=(vUv-0.5)*vec2(uAspect,1.0);
      float ir=length(ip);
      float ia=atan(ip.y,ip.x);
      // Slow volumetric fan, drifting strata and a warm haze behind the point.
      float beams=pow(max(0.0,cos(ia*9.0+uTime*0.10)),18.0)*exp(-ir*1.9)*smoothstep(0.02,0.26,ir);
      inner+=vec3(0.10,0.045,0.038)*beams*0.030;
      float beams2=pow(max(0.0,cos(ia*17.0+uTime*0.07+ir*2.0)),28.0)*exp(-ir*1.5);
      inner+=vec3(0.055,0.022,0.020)*beams2*0.017;
      float aurora=0.5+0.5*sin(ir*7.0 + ia*3.0 - uTime*0.24);
      inner+=vec3(0.022,0.010,0.015)*aurora*0.022*smoothstep(0.05,0.55,ir);
      float bands=0.5+0.5*sin(ir*30.0-uTime*0.55+sin(ia*3.0)*0.7);
      inner+=vec3(0.030,0.012,0.015)*bands*0.04*(0.22+0.78*smoothstep(0.0,0.45,ir));
      float shaft=exp(-ir*ir*7.0)*(0.62+0.38*sin(uTime*0.30));
      inner+=vec3(0.055,0.020,0.024)*shaft*0.030;
      inner+=vec3(0.060,0.018,0.024)*uAftermath*exp(-ir*3.0);
      gl_FragColor=vec4(present(inner),1.0);
      return;
    }
    vec3 key = normalize(vec3(-2.6,3.4,2.6));
    vec3 fill = normalize(vec3(3.2,2.2,-1.4));
    vec3 viewDir = -rd;
    vec3 halfDir = normalize(key+viewDir);
    float diffuse = max(dot(n,key),0.0);
    float fillLight = max(dot(n,fill),0.0);
    float ao = occlusion(hit,n);
    float shade = shadow(hit+n*0.018,key);
    float fresnel = pow(1.0-max(dot(n,viewDir),0.0),3.0);
    float specular = pow(max(dot(n,halfDir),0.0),108.0);
    float clearcoat = pow(max(dot(n,normalize(fill+viewDir)),0.0),170.0);
    float broad = pow(max(dot(n,halfDir),0.0),18.0);
    vec3 base = mix(vec3(0.125,0.028,0.042),vec3(0.46,0.082,0.104),smoothstep(-0.78,0.72,hit.z));
    vec3 col = base*(0.18 + diffuse*0.92*shade);
    col += base*vec3(0.10,0.20,0.52)*fillLight*0.55;
    // Rolled-off highlights: a soft implicit-surface sheen, never a plastic pool.
    col += vec3(0.68,0.55,0.48)*specular*shade*0.16;
    col += vec3(0.18,0.28,0.52)*clearcoat*shade*0.12;
    col += vec3(0.25,0.055,0.072)*broad*0.42;
    col += environment(reflect(rd,n))*(0.24+0.60*fresnel)*0.44;
    col += vec3(0.10,0.16,0.36)*fresnel*0.24;
    col += base*pow(clamp(dot(n,viewDir),0.0,1.0),1.6)*0.14;
    col *= mix(0.46,1.0,ao);
    float facing = clamp(dot(n,viewDir),0.0,1.0);
    float spectralPhase = 7.0*(1.0-facing)+hit.z*3.5+hit.x*1.5+uTime*0.55;
    vec3 spectrum = 0.55+0.45*cos(6.2831853*(spectralPhase+vec3(0.0,0.33,0.67)));
    float iridescentRim = pow(1.0-facing,3.2);
    col += spectrum*iridescentRim*0.30;
    float thinRim = pow(1.0-facing,7.0);
    col += vec3(0.62,0.46,0.86)*thinRim*0.34;
    float microRim = pow(1.0-facing,13.0);
    col += spectrum*microRim*0.30;
    float heartbeat = 0.5+0.5*sin(uTime*5.416);
    col += vec3(0.20,0.040,0.065)*heartbeat*pow(facing,2.2)*0.08;
    col += vec3(0.14,0.030,0.045)*pow(1.0-facing,1.4)*0.10;
    vec3 refl = reflect(rd,n);
    float stripRefl = pow(max(dot(refl, normalize(vec3(0.25,0.10,0.94))),0.0),30.0);
    col += vec3(0.30,0.38,0.58)*stripRefl*0.12;
    float vein = 1.0-smoothstep(0.0,0.018,abs(fract((hit.x*4.7+hit.y*3.1+hit.z*2.3)*5.5 - uTime*0.06)-0.5));
    col += vec3(0.14,0.045,0.080)*vein*0.075;
    float fineVein = 1.0-smoothstep(0.0,0.010,abs(fract((hit.x*7.3-hit.z*5.1+hit.y*2.7)*8.0 - uTime*0.03)-0.5));
    col += vec3(0.09,0.030,0.055)*fineVein*0.030;
    float energyPhase = dot(hit,normalize(vec3(0.65,-0.35,1.0)))*9.0-uTime*0.85;
    float energyContour = 1.0-smoothstep(0.018,0.078,abs(fract(energyPhase)-0.5));
    vec3 energyColor = mix(vec3(0.08,0.24,0.52),vec3(0.58,0.12,0.30),0.5+0.5*sin(spectralPhase*1.7));
    col += energyColor*energyContour*(0.014+0.052*iridescentRim);
    float handoffModes=0.0;
    for(int m=1;m<=4;m++){
      float fm=float(m);
      handoffModes+=sin(hit.x*fm*8.0+hit.y*fm*5.0+hit.z*fm*7.0-uTime*.7)/fm;
    }
    col+=vec3(.12,.24,.46)*pow(max(handoffModes*.25+.5,0.0),9.0)*uHandoff*.20;
    col+=vec3(.30,.025,.050)*uAftermath*(.45+.55*fresnel);
    float distanceFog = 1.0-exp(-t*0.028);
    col = mix(col,bg,distanceFog);
    gl_FragColor = vec4(present(col),1.0);
  }
`;

const chamberGuideVertex = `
  attribute float aOrder;
  varying float vOrder;
  varying float vEdge;
  void main() {
    vec4 clip = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    gl_Position = clip;
    vec2 ndc = clip.xy / max(0.0001, clip.w);
    vEdge = 1.0 - smoothstep(0.80, 0.98, max(abs(ndc.x), abs(ndc.y)));
    vOrder = aOrder;
  }
`;

const chamberGuideFragment = `
  uniform vec3 uColor;
  uniform float uOpacity;
  uniform float uReveal;
  varying float vOrder;
  varying float vEdge;
  void main() {
    if (vOrder > uReveal || vEdge < 0.002) discard;
    float head = smoothstep(0.0, 0.035, uReveal - vOrder);
    gl_FragColor = vec4(uColor, uOpacity * vEdge * head);
  }
`;

const pointVertex = `
  uniform float uSize;
  void main() {
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0);
    gl_PointSize = uSize;
  }
`;

const pointFragment = `
  uniform vec3 uColor;
  uniform float uOpacity;
  void main() {
    float d = length(gl_PointCoord-0.5)*2.0;
    if (d > 1.0) discard;
    float core = 1.0-smoothstep(0.0,0.22,d);
    float halo = exp(-d*d*5.5)*0.7;
    float ring = exp(-pow((d-0.52)*15.0,2.0))*0.22;
    float alpha = clamp(core+halo+ring,0.0,1.0)*uOpacity;
    gl_FragColor = vec4(uColor*(core+halo+ring),alpha);
  }
`;

class S14LoveScene extends BaseScene {
  readonly id = 'S14';
  readonly title = 'LOVE';

  private exam = new THREE.Group();
  private fourier = new THREE.Group();
  private sdf = new THREE.Group();
  private answers: ExamAnswer[] = [];
  private examOverlay: HTMLElement[] = [];
  private fourierOverlay: HTMLElement[] = [];
  private sdfOverlay: HTMLElement[] = [];
  private sectionStart = 0;
  private sectionEnd = 1;
  private t79 = 0;
  private t81 = 0;
  private t82 = 0;
  private t83 = 0;
  private t84 = 0;
  private t85 = 0;
  private entryTime = 0;
  private entryStart = 0;
  private entryEnd = 0;
  private entryCrossingTime = 0;
  private entryCrossingProgress = .5;
  private escapeTime = 0;
  private escapeEnd = ESCAPE_COMPLETE;
  private fourierHit = 0;
  private fourierDuration = 1;
  private answered = -1;

  private epicycleGeometry!: THREE.BufferGeometry;
  private epicyclePositions!: Float32Array;
  private connectorGeometry!: THREE.BufferGeometry;
  private connectorPositions!: Float32Array;
  private traceGeometry!: THREE.BufferGeometry;
  private traceCount = 0;
  private coefficients: FourierCoefficient[] = [];
  private tracePoints: THREE.Vector3[] = [];
  private epicyclePoint!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private fourierAfterglow!: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private fourierAfterglowColor = new THREE.Color(RED);
  private fourierRings!: THREE.InstancedMesh<THREE.TorusGeometry, THREE.MeshBasicMaterial>;
  private fourierTrailTubes!: THREE.InstancedMesh<THREE.CylinderGeometry, THREE.MeshBasicMaterial>;
  private fourierPalette = [new THREE.Color(BLUE), new THREE.Color(GOLD), new THREE.Color(RED)];
  private fourierIvory = new THREE.Color(IVORY);
  private fourierBasePosition = new THREE.Vector3();
  private fourierDust!: DepthDust;
  private hitRing!: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
  private fourierReadout!: HTMLElement;
  private fourierLedgerRows: HTMLElement[] = [];
  private fourierLedgerColors: string[] = [];
  private fourierBars!: THREE.InstancedMesh<THREE.BoxGeometry, THREE.MeshBasicMaterial>;
  private fourierPartial!: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private fourierPartialCount = -1;
  private fourierPartialGhost!: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private fourierPartialGhostCount = -1;
  private fourierJoints!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private fourierAfterglowEcho!: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private fourierRosetteMeter!: HTMLElement;
  private fourierPartialErrors: number[] = [];
  private fourierHandoffLabel!: HTMLElement;
  private fourierRosette!: HTMLElement;
  private fourierRosetteDials: HTMLElement[] = [];
  private fourierRosetteNeedles: HTMLElement[] = [];
  private fourierRosetteLabels: HTMLElement[] = [];
  private fourierRosetteReadout!: HTMLElement;
  private handoffOrigins: THREE.Vector3[] = [];
  private taubinProbes: THREE.Vector3[] = [];
  private handoffPackets!: THREE.InstancedMesh<THREE.OctahedronGeometry, THREE.MeshBasicMaterial>;
  private handoffRays!: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private fourierError = 0;
  private dftBinCount = 0;
  private instanceDummy = new THREE.Object3D();
  private instanceDirection = new THREE.Vector3();
  private instanceColor = new THREE.Color();
  private instanceUp = new THREE.Vector3(0, 1, 0);

  private galleryDust!: DepthDust;
  private galleryGoldDust!: DepthDust;
  private inspectionLight!: THREE.PointLight;
  private inspectionRake!: THREE.PointLight;
  private inspectionFrom = new THREE.Vector3();
  private inspectionTo = new THREE.Vector3();
  private inspectionKey = new THREE.Vector3();
  private inspectionRakeLocal = new THREE.Vector3();
  private galleryStops: Array<{ at: number; answer: number }> = [];
  private galleryRevealTimes: number[] = [];
  private galleryIndex!: HTMLElement;
  private galleryIndexActive!: HTMLElement;
  private galleryIndexItems: HTMLElement[] = [];
  private galleryIndexNumbers: HTMLElement[] = [];
  private galleryIndexNames: HTMLElement[] = [];
  private galleryIndexBars: HTMLElement[] = [];
  private checkStart = 0;
  private inspectedAnswer = -2;
  private inspectionReadout!: HTMLElement;
  private examChromeOverlay: HTMLElement[] = [];
  private galleryHeaderOverlay: HTMLElement[] = [];
  private examFadeMaterials: Array<{ material: THREE.Material; opacity: number }> = [];
  private fourierFadeMaterials: Array<{ material: THREE.Material; opacity: number }> = [];
  private examPencil!: THREE.Group;
  private examTraceTip!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private examTracePosition = new THREE.Vector3();
  private examTracePrevious = new THREE.Vector3();

  private sdfMaterial!: THREE.ShaderMaterial;
  private blackoutVeil!: HTMLElement;
  private escapePoint!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private escapeTrail!: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private escapeTrailStartColor = new THREE.Color(BLUE);
  private escapeTrailEndColor = new THREE.Color(GOLD);
  private escapeTrailColor = new THREE.Color();
  private chamberGuides!: THREE.LineSegments<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private chamberGuideMinStep = Infinity;
  private chamberGuideSegments = 0;
  private chamberGuideRings = 0;
  private heartWireframe!: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private heartWireframeSegments = 0;
  private heartWireframeMinStep = Infinity;
  private fieldContours: Array<{
    line: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
    baseOpacity: number;
    phase: number;
    distance: number;
  }> = [];
  private interiorDust!: DepthDust;
  private interiorEmberDust!: DepthDust;
  private interiorForegroundDust!: DepthDust;
  private constellation!: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private constellationStars!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private qedLabel!: HTMLElement;
  private interiorEchoes: Array<{
    line: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
    baseOpacity: number;
    phase: number;
    spin: number;
  }> = [];
  private interiorFragments: InteriorFragment[] = [];
  private heartbeatRings: HeartbeatRing[] = [];
  private fieldLegend!: HTMLElement;
  private sdfKicker!: HTMLElement;
  private sdfEquation!: HTMLElement;
  private sdfTechnique!: HTMLElement;
  private aftermathLabel!: HTMLElement;
  private aftermathSubtitle!: HTMLElement;
  private aftermathProof!: HTMLElement;
  private escapeCaption!: HTMLElement;
  private escapeTrack!: HTMLElement;
  private escapeFill!: HTMLElement;
  private escapePosition = new THREE.Vector3();
  private escapeSample = new THREE.Vector3();
  private escapeSegmentStart = new THREE.Vector3();
  private escapeSegmentEnd = new THREE.Vector3();
  private escapeProjection = new THREE.Vector3();
  private sdfReadout!: HTMLElement;
  private sdfStatus!: HTMLElement;
  private cameraPosition = new THREE.Vector3();
  private cameraTarget = new THREE.Vector3();
  // The Taubin surface uses z as its vertical axis; these anchors look along y
  // so the cleft and the point read as a heart instead of a balloon.
  private heartHeroPosition = new THREE.Vector3(0, 3.70, .62);
  private heartNearPosition = new THREE.Vector3(0, 2.90, .44);
  private heartHeroTarget = new THREE.Vector3(.24, 0, .05);
  private heartNearTarget = new THREE.Vector3(.24, 0, .05);
  private galleryFromPosition = new THREE.Vector3();
  private galleryToPosition = new THREE.Vector3();
  private galleryFromTarget = new THREE.Vector3();
  private galleryToTarget = new THREE.Vector3();
  private projectionTemp = new THREE.Vector3();
  private layoutMin = new THREE.Vector3();
  private layoutMax = new THREE.Vector3();
  private fieldScratch = new THREE.Vector3();
  private fieldCandidate = new THREE.Vector3();
  private overlayAspect = 0;
  private fov = 42;

  constructor() {
    super(true, 42);
    if (this.camera instanceof THREE.PerspectiveCamera) {
      this.camera.near = RAY_START_CLEARANCE;
      this.camera.updateProjectionMatrix();
    }
    this.scene.background = new THREE.Color('#05070b');
    this.scene.add(new THREE.HemisphereLight('#aab8d8', '#08070b', .72));
    const key = new THREE.DirectionalLight('#f0d7c0', 2.25);
    key.position.set(-3.5, 4.5, 5.5);
    this.scene.add(key);
    const rim = new THREE.PointLight('#627fa3', 22, 18, 2);
    rim.position.set(3.4, 1.4, -3.2);
    this.scene.add(rim);
    const ember = new THREE.PointLight('#b96768', 16, 14, 2);
    ember.position.set(-2.8, -.8, 1.4);
    this.scene.add(ember);
    this.inspectionLight = new THREE.PointLight('#f0d7c0', 0, 7, 2);
    this.scene.add(this.inspectionLight);
    // A low, short-range pass that catches the incoming card's relief and edge
    // bevel. It stays dark except during the key-light transfer.
    this.inspectionRake = new THREE.PointLight('#e6c79a', 0, 2.4, 2);
    this.scene.add(this.inspectionRake);
    this.root.add(this.exam, this.fourier, this.sdf);
    this.exam.visible = false;
    this.fourier.visible = false;
    this.sdf.visible = false;
  }

  init(ctx: SceneContext): void {
    super.init(ctx);
    const section = ctx.cues.sections.find(s => s.id === this.id);
    this.sectionStart = section?.start ?? 177.71;
    this.sectionEnd = S14_END;
    this.t79 = this.lineTime(79);
    this.t81 = this.lineTime(81);
    this.t82 = this.lineTime(82);
    this.t83 = this.lineTime(83);
    this.t84 = this.lineTime(84);
    this.t85 = this.lineTime(85);
    const trapped = this.line(84)?.keywords.find(k => /trapped/i.test(k.text));
    this.entryTime = clamp(trapped?.start ?? this.line(84)?.start ?? this.t84, this.t83 + .45, this.t85 - .28);
    const love = this.line(82)?.keywords[0];
    this.fourierHit = love?.start ?? this.t82 + (this.t83 - this.t82) * .68;
    // Finish the synthesis on LOVE, then hold the completed heart into SDF.
    this.fourierDuration = Math.max(.55, Math.min(this.fourierHit, this.t83 - .16) - this.t82);
    const escapeCue = this.line(85)?.keywords.find(k => /love|lo-o-ove/i.test(k.text));
    this.escapeTime = clamp(escapeCue?.start ?? this.t85 + .385, this.entryTime + .55, ESCAPE_COMPLETE - .45);
    const entryDuration = clamp((this.escapeTime - this.entryTime) * .62, .58, .72);
    this.entryStart = Math.max(this.t83 + .35, this.entryTime - entryDuration * .44);
    this.entryStart = Math.min(this.entryStart, this.escapeTime - entryDuration - .32);
    this.entryEnd = this.entryStart + entryDuration;
    // The vocal cue ends at 191.65 s; the escape deliberately continues through the outro.
    this.escapeEnd = ESCAPE_COMPLETE;
    this.entryCrossingTime = this.findEntryCrossingTime();

    // One focused arrival per equation. The completed atlas then holds through
    // L81's answer cadence and returns wide before the algebraic-expression cue.
    const firstReveal = Math.max(this.sectionStart + .62, this.t79 + .10);
    const lastReveal = Math.min(this.t81 + .02, this.t82 - 1.30);
    const revealSpan = Math.max(.10, lastReveal - firstReveal);
    this.galleryRevealTimes = Array.from({ length: 9 }, (_, i) => firstReveal + revealSpan * i / 8);
    this.checkStart = Math.max(this.t81 + .30, lastReveal + .40);

    this.buildExam(ctx);
    this.buildFourier();
    this.buildSdf(ctx);
    this.updateOverlayLayout();
  }

  enter(t: number): void {
    this.update(t, this.ctx);
  }

  resize(width: number, height: number): void {
    super.resize(width, height);
    this.updateOverlayLayout();
    if (this.escapePoint) {
      (this.escapePoint.material as THREE.ShaderMaterial).uniforms.uSize.value = 34 * this.ctx.pixelRatio;
      (this.epicyclePoint.material as THREE.ShaderMaterial).uniforms.uSize.value = 30 * this.ctx.pixelRatio;
      this.examTraceTip.material.uniforms.uSize.value = 18 * this.ctx.pixelRatio;
      if (this.fourierJoints) this.fourierJoints.material.uniforms.uSize.value = 11 * this.ctx.pixelRatio;
      if (this.constellationStars) this.constellationStars.material.uniforms.uSize.value = 18 * this.ctx.pixelRatio;
    }
  }

  private line(n: number) {
    return this.ctx.cues.lyrics.find(c => c.line === n);
  }

  private lineTime(n: number): number {
    const cue = this.line(n);
    if (cue) return cue.start;
    return this.sectionStart + (this.sectionEnd - this.sectionStart) * (n - 78) / 8;
  }

  private galleryMoveDuration(span: number): number {
    return Math.min(GALLERY_MOVE_DURATION, Math.max(.12, span * .84));
  }

  private buildExam(ctx: SceneContext): void {
    const grid = new THREE.GridHelper(11, 28, BLUE, SLATE);
    grid.position.set(0, -1.52, -1.4);
    grid.rotation.y = .08;
    const gridMaterials = Array.isArray(grid.material) ? grid.material : [grid.material];
    gridMaterials.forEach(material => {
      material.transparent = true; material.opacity = .16; material.depthWrite = false;
    });
    grid.renderOrder = -8;
    this.exam.add(grid);

    for (let i = 0; i < 3; i++) {
      const halo = new THREE.Mesh(
        new THREE.TorusGeometry(2.45 + i * .42, .006, 4, 160),
        new THREE.MeshBasicMaterial({ color: i === 1 ? RED : BLUE, transparent: true, opacity: .13 - i * .025, depthWrite: false, blending: THREE.AdditiveBlending }),
      );
      halo.position.set(.15 * i, .05 * i, -2.25 - i * .18);
      halo.rotation.set(.06 * i, -.08 * i, .12 * i);
      halo.renderOrder = -7;
      this.exam.add(halo);
    }
    for (const [x, color] of [[-3.05, RED], [3.05, BLUE]] as const) {
      const bar = new THREE.Mesh(
        new THREE.BoxGeometry(.018, 3.25, .025),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: .42, depthWrite: false, blending: THREE.AdditiveBlending }),
      );
      bar.position.set(x, -.05, -1.85);
      bar.renderOrder = -6;
      this.exam.add(bar);
    }
    this.galleryDust = new DepthDust(190, new THREE.Vector3(4.4, 2.4, 2.4), '#8192ad', 8, 0x514c4f56, .07);
    this.galleryDust.points.position.z = -.8;
    this.galleryDust.points.renderOrder = -3;
    this.exam.add(this.galleryDust.points);
    this.galleryGoldDust = new DepthDust(130, new THREE.Vector3(3.6, 2.1, 2.0), '#d9b878', 5, 0x514c4f57, .04);
    this.galleryGoldDust.points.position.z = -.35;
    this.galleryGoldDust.points.renderOrder = -2;
    this.exam.add(this.galleryGoldDust.points);

    const header = this.label('QUESTION 01  /  NINE EXACT ANSWERS', .055, .122, 's14-exam-kicker');
    header.style.color = RED;
    const title = this.label('How many ways can a heart be written?', .055, .145, 's14-exam-title');
    title.style.cssText += `;font-family:"IBM Plex Serif",serif;text-transform:none;letter-spacing:0;font-size:clamp(18px,1.65vw,34px);color:${IVORY}`;
    const byline = this.label('NINE EXACT LOCI · SPATIAL EQUATION ATLAS · DRAW THE HEART', .055, .19);
    byline.style.color = MUTED_TEXT;
    this.inspectionReadout = this.terminal(['GALLERY / establishing view'], .945, .79, 's14-inspection-readout');
    this.inspectionReadout.style.cssText += ';text-align:right;width:min(34vw,420px);transform:translateX(-100%);font-size:clamp(8px,.62vw,12px);color:#b9c2cf;border-right:1px solid #b9676855;padding-right:10px;line-height:1.45';
    const examRule = document.createElement('div');
    examRule.style.cssText = `position:absolute;left:5.5%;top:21.4%;width:54px;height:1px;background:linear-gradient(90deg,${GOLD}cc,${GOLD}00);opacity:.8`;
    this.overlay.append(examRule);
    this.galleryHeaderOverlay.push(header, title, byline, examRule);
    this.examChromeOverlay.push(this.inspectionReadout);
    this.examOverlay.push(header, title, byline, this.inspectionReadout, examRule);

    const traceTipGeometry = new THREE.BufferGeometry();
    traceTipGeometry.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, .13], 3).setUsage(THREE.DynamicDrawUsage));
    this.examTraceTip = new THREE.Points(traceTipGeometry, new THREE.ShaderMaterial({
      vertexShader: pointVertex, fragmentShader: pointFragment,
      uniforms: {
        uSize: { value: 18 * ctx.pixelRatio },
        uColor: { value: new THREE.Color(RED) },
        uOpacity: { value: 1 },
      },
      transparent: true, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending,
    }));
    this.examTraceTip.frustumCulled = false;
    this.examTraceTip.renderOrder = 11;
    this.examTraceTip.visible = false;
    this.exam.add(this.examTraceTip);

    this.examPencil = new THREE.Group();
    const pencilMaterials = {
      graphite: new THREE.MeshStandardMaterial({ color: INK, metalness: .25, roughness: .38, transparent: true }),
      wood: new THREE.MeshStandardMaterial({ color: '#9a815e', metalness: .05, roughness: .62, transparent: true }),
      body: new THREE.MeshStandardMaterial({ color: GOLD, metalness: .72, roughness: .24, transparent: true }),
      ferrule: new THREE.MeshStandardMaterial({ color: '#7f8894', metalness: .86, roughness: .20, transparent: true }),
      eraser: new THREE.MeshStandardMaterial({ color: RED, metalness: .08, roughness: .48, transparent: true }),
    };
    const pencilPart = (geometry: THREE.BufferGeometry, material: THREE.MeshStandardMaterial, x = 0) => {
      const part = new THREE.Mesh(geometry, material);
      part.rotation.z = -Math.PI / 2;
      part.position.x = x;
      part.renderOrder = 12;
      this.examPencil.add(part);
    };
    pencilPart(new THREE.ConeGeometry(.011, .055, 9), pencilMaterials.graphite, -.0275);
    pencilPart(new THREE.CylinderGeometry(.012, .021, .075, 9), pencilMaterials.wood, .0375);
    pencilPart(new THREE.CylinderGeometry(.023, .023, .225, 12), pencilMaterials.body, .1875);
    pencilPart(new THREE.CylinderGeometry(.025, .025, .038, 12), pencilMaterials.ferrule, .082);
    pencilPart(new THREE.CylinderGeometry(.023, .023, .030, 12), pencilMaterials.eraser, .315);
    this.examPencil.visible = false;
    this.exam.add(this.examPencil);

    const definitions: Array<{ tex: string; kind: string; name: string; family: string; fact: string; columns: number; lines: number; make: () => THREE.Line | THREE.LineSegments }> = [
      {
        tex: String.raw`r=1-\sin\theta`, kind: 'POLAR / CARDIOID', name: 'CARDIOID', family: 'POLAR LOCUS', fact: 'ONE CUSP · r = 1 − sin θ', columns: 7, lines: 1,
        make: () => makeCurve(fitPoints(sampledCurve(t => {
          const r = 1 - Math.sin(t); return { x: r * Math.cos(t), y: r * Math.sin(t) };
        }, 720), 1.47, .31)),
      },
      {
        tex: String.raw`(x^2+y^2-1)^3-x^2y^3=0`, kind: 'IMPLICIT / SEXTIC', name: 'SEXTIC HEART', family: 'IMPLICIT F = 0', fact: 'DEGREE 6 · ONE LOOP', columns: 16, lines: 1,
        make: () => makeSegmentCurve(fitSegments(marchingSquares(
          (x, y) => (x*x + y*y - 1) ** 3 - x*x*y**3, -1.31, 1.31, -1.27, 1.27, 240,
        ), 1.47, .31)),
      },
      {
        tex: String.raw`\begin{gathered}x=16\sin^3t\\y=13\cos t-5\cos2t-2\cos3t-\cos4t\end{gathered}`,
        kind: 'PARAMETRIC / FOURIER', name: 'FOURIER HEART', family: 'TRIG SERIES', fact: '8 MODES ±1…±4 · DC = 0', columns: 22, lines: 2,
        make: () => makeCurve(fitPoints(sampledCurve(parametricHeart, 720), 1.47, .31)),
      },
      {
        tex: String.raw`x^2+\left[y-(x^2)^{1/3}\right]^2=1`, kind: 'IMPLICIT / SCHROEDER', name: 'SCHROEDER', family: 'RADICAL IMPLICIT', fact: 'CUBIC-ROOT SHIFT', columns: 16, lines: 1,
        make: () => makeSegmentCurve(fitSegments(marchingSquares(
          (x, y) => x*x + (y - Math.cbrt(x*x)) ** 2 - 1, -1.21, 1.21, -1.21, 2.21, 250,
        ), 1.47, .31)),
      },
      {
        tex: String.raw`x^2+\left[y-\frac{2(x^2+|x|-6)}{3(x^2+|x|+2)}\right]^2=36`, kind: 'IMPLICIT / KURISCAK', name: 'KURISCAK', family: 'RATIONAL SHIFT', fact: '|x| SYMMETRY · R = 6', columns: 23, lines: 1,
        make: () => makeSegmentCurve(fitSegments(marchingSquares(
          (x, y) => {
            const u = x*x + Math.abs(x);
            const shift = 2 * (u - 6) / (3 * (u + 2));
            return x*x + (y - shift) ** 2 - 36;
          }, -6.15, 6.15, -8.25, 6.85, 300,
        ), 1.47, .31)),
      },
      {
        tex: String.raw`\begin{gathered}x=-\sqrt2\sin^3t\\y=2\cos t-\cos^2t-\cos^3t\end{gathered}`, kind: 'PARAMETRIC / CUBIC HEART', name: 'CUBIC HEART', family: 'CUBIC PARAMETRIC', fact: 'cos t POWERS 1 · 2 · 3', columns: 20, lines: 2,
        make: () => makeCurve(fitPoints(sampledCurve(t => ({
          x: -Math.SQRT2 * Math.sin(t) ** 3,
          y: 2 * Math.cos(t) - Math.cos(t) ** 2 - Math.cos(t) ** 3,
        }), 640), 1.47, .31)),
      },
      {
        tex: String.raw`\begin{gathered}x=\sin t\cos t\ln|t|\\y=|t|^{3/10}\sqrt{\cos t}\end{gathered}\quad(-1\le t\le1)`,
        kind: 'PARAMETRIC / DASCANIO', name: 'DASCANIO', family: 'LOG / POWER LAW', fact: 't ∈ [−1,1] · x(0) = 0 BY LIMIT', columns: 34, lines: 2,
        make: () => makeCurve(fitPoints(sampledCurve(t => ({
          x: t === 0 ? 0 : Math.sin(t) * Math.cos(t) * Math.log(Math.abs(t)),
          y: Math.abs(t) ** .3 * Math.sqrt(Math.cos(t)),
        }), 720, -1, 1), 1.47, .31)),
      },
      {
        tex: String.raw`r=2-2\sin\theta+\frac{\sin\theta\sqrt{|\cos\theta|}}{\sin\theta+7/5}`, kind: 'POLAR / ALGEBRAIC', name: 'ALGEBRAIC', family: 'RADICAL POLAR', fact: 'DENOMINATOR sin θ + 7/5', columns: 27, lines: 1,
        make: () => makeCurve(fitPoints(sampledCurve(t => {
          const r = 2 - 2 * Math.sin(t) + Math.sin(t) * Math.sqrt(Math.abs(Math.cos(t))) / (Math.sin(t) + 1.4);
          return { x: r * Math.cos(t), y: r * Math.sin(t) };
        }, 720), 1.47, .31)),
      },
      {
        tex: String.raw`r=\frac{1}{\sqrt{1-|\cos\theta|\sin\theta}}`, kind: 'POLAR / WU', name: 'WU HEART', family: 'RADICAL POLAR', fact: 'POSITIVE RADICAL · ONE LOOP', columns: 22, lines: 1,
        make: () => makeCurve(fitPoints(sampledCurve(t => {
          const r = 1 / Math.sqrt(1 - Math.abs(Math.cos(t)) * Math.sin(t));
          return { x: r * Math.cos(t), y: r * Math.sin(t) };
        }, 720), 1.47, .31)),
      },
    ];

    const positions = [
      new THREE.Vector3(-2.22, 1.04, .18), new THREE.Vector3(-.02, 1.08, -.18), new THREE.Vector3(2.18, 1.02, .22),
      new THREE.Vector3(-2.26, .06, -.22), new THREE.Vector3(-.02, .04, .20), new THREE.Vector3(2.20, .06, -.20),
      new THREE.Vector3(-2.18, -.88, .14), new THREE.Vector3(0, -.90, -.22), new THREE.Vector3(2.22, -.86, .12),
    ];
    const rotations = [
      new THREE.Euler(.06, -.14, -.025), new THREE.Euler(-.08, .12, .018), new THREE.Euler(.12, -.10, -.012),
      new THREE.Euler(-.12, .16, .020), new THREE.Euler(.04, -.08, -.018), new THREE.Euler(-.06, .14, .024),
      new THREE.Euler(.08, -.12, -.016), new THREE.Euler(-.10, .10, .012), new THREE.Euler(.05, -.16, -.020),
    ];
    const plateGeometry = cardGeometry(1.68, .78, .055);
    const plateEdges = new THREE.EdgesGeometry(plateGeometry, 28);
    const panelGeometry = new THREE.PlaneGeometry(1.52, .32);
    const panelBorder = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-.76, -.16, 0), new THREE.Vector3(.76, -.16, 0),
      new THREE.Vector3(.76, .16, 0), new THREE.Vector3(-.76, .16, 0),
      new THREE.Vector3(-.76, -.16, 0),
    ]);
    const accessionPlateGeometry = cardGeometry(.35, .58, .028);
    const accessionEdges = new THREE.EdgesGeometry(accessionPlateGeometry, 28);
    const makeAccessionTexture = (i: number, definition: (typeof definitions)[number], segments: number) => this.canvasTexture(384, 640, c => {
      const accent = `#${new THREE.Color(CARD_COLORS[i]).getHexString()}`;
      c.clearRect(0, 0, 384, 640);
      c.fillStyle = '#05080d';
      c.fillRect(0, 0, 384, 640);
      c.fillStyle = accent;
      c.fillRect(24, 26, 336, 4);
      c.font = '600 28px monospace';
      c.fillStyle = '#c4cbd5';
      c.fillText(`ACCESSION ${String(i + 1).padStart(2, '0')} / 09`, 26, 88);
      const name = definition.name;
      let nameSize = 62;
      c.font = `700 ${nameSize}px monospace`;
      while (c.measureText(name).width > 330 && nameSize > 38) {
        nameSize -= 4;
        c.font = `700 ${nameSize}px monospace`;
      }
      c.fillStyle = '#f4efe2';
      c.fillText(name, 26, 172);
      c.font = '600 30px monospace';
      c.fillStyle = accent;
      c.fillText(definition.family, 26, 226);
      c.strokeStyle = `${accent}88`;
      c.lineWidth = 2;
      c.beginPath(); c.moveTo(26, 254); c.lineTo(358, 254); c.stroke();
      c.font = '500 30px monospace';
      c.fillStyle = '#dfe5ec';
      const words = definition.fact.split(' ');
      let line = '', y = 308;
      for (const word of words) {
        const candidate = line ? `${line} ${word}` : word;
        if (c.measureText(candidate).width > 332 && line) {
          c.fillText(line, 26, y); y += 42; line = word;
        } else line = candidate;
      }
      if (line) c.fillText(line, 26, y);
      c.font = '500 26px monospace';
      c.fillStyle = '#9aa5b5';
      c.fillText('LOCUS / EXACT', 26, 452);
      c.fillText(`RELIEF / ${segments} SEG`, 26, 492);
      c.fillText('TOPOLOGY / 1 LOOP', 26, 532);
      c.fillStyle = accent;
      c.fillRect(26, 588, 12, 12);
      c.fillStyle = '#aab5c2';
      c.fillText('RELIEF / SAMPLED', 52, 600);
    });
    const makeNoteTexture = (i: number, definition: (typeof definitions)[number], segments: number) => this.canvasTexture(320, 176, c => {
      const accent = `#${new THREE.Color(CARD_COLORS[i]).getHexString()}`;
      c.fillStyle = '#bfb296';
      c.fillRect(0, 0, 320, 176);
      c.strokeStyle = 'rgba(82,70,52,0.10)';
      c.lineWidth = 1;
      for (let x = 16; x < 320; x += 16) {
        c.beginPath(); c.moveTo(x, 0); c.lineTo(x, 176); c.stroke();
      }
      for (let y = 16; y < 176; y += 16) {
        c.beginPath(); c.moveTo(0, y); c.lineTo(320, y); c.stroke();
      }
      c.strokeStyle = 'rgba(58,48,36,0.38)';
      c.strokeRect(.5, .5, 319, 175);
      c.fillStyle = '#2b261e';
      c.font = '700 25px monospace';
      c.fillText(`NOTE ${String(i + 1).padStart(2, '0')}`, 16, 34);
      c.fillStyle = accent;
      c.font = '600 16px monospace';
      c.fillText(definition.family, 16, 60);
      c.fillStyle = '#4c4436';
      c.font = '500 14px monospace';
      c.fillText(`EXACT / ${definition.columns} TOKENS`, 16, 88);
      c.fillText(`RELIEF / ${segments} SEG`, 16, 106);
      c.fillText(`FIELD / ${definition.name}`, 16, 124);
      c.fillText('INSPECTED / RAKING LIGHT', 16, 142);
      c.save();
      c.translate(262, 102);
      c.strokeStyle = accent;
      c.lineWidth = 3.4;
      c.beginPath();
      c.moveTo(0, 20);
      c.bezierCurveTo(-30, -2, -20, -27, 0, -10);
      c.bezierCurveTo(20, -27, 30, -2, 0, 20);
      c.stroke();
      c.restore();
      c.fillStyle = accent;
      c.beginPath(); c.arc(300, 16, 4, 0, TAU); c.fill();
    });
    // A soft accession-chamber backdrop keeps the gaps between plates from
    // falling to pure black while the camera tracks from card to card.
    const backdropTexture = this.canvasTexture(1024, 576, c => {
      const vertical = c.createLinearGradient(0, 0, 0, 576);
      vertical.addColorStop(0, '#070b14');
      vertical.addColorStop(.52, '#0a101a');
      vertical.addColorStop(1, '#05070b');
      c.fillStyle = vertical;
      c.fillRect(0, 0, 1024, 576);
      const warm = c.createRadialGradient(300, 410, 20, 300, 410, 430);
      warm.addColorStop(0, 'rgba(113,44,48,0.34)');
      warm.addColorStop(.55, 'rgba(78,30,36,0.12)');
      warm.addColorStop(1, 'rgba(20,10,16,0)');
      c.fillStyle = warm;
      c.fillRect(0, 0, 1024, 576);
      const cool = c.createRadialGradient(790, 140, 20, 790, 140, 400);
      cool.addColorStop(0, 'rgba(52,74,110,0.30)');
      cool.addColorStop(.6, 'rgba(38,52,78,0.10)');
      cool.addColorStop(1, 'rgba(10,14,24,0)');
      c.fillStyle = cool;
      c.fillRect(0, 0, 1024, 576);
      c.strokeStyle = 'rgba(115,131,158,0.10)';
      c.lineWidth = 1;
      for (let x = 64; x < 1024; x += 96) {
        c.beginPath(); c.moveTo(x, 30); c.lineTo(x, 546); c.stroke();
      }
      for (let y = 56; y < 576; y += 72) {
        c.beginPath(); c.moveTo(20, y); c.lineTo(1004, y); c.stroke();
      }
      c.fillStyle = 'rgba(238,232,218,0.16)';
      c.fillRect(470, 286, 84, 1);
    });
    const backdrop = new THREE.Mesh(
      new THREE.PlaneGeometry(19, 10.7),
      new THREE.MeshBasicMaterial({ map: backdropTexture, transparent: true, opacity: .92, depthWrite: false }),
    );
    backdrop.position.set(0, .12, -3.1);
    backdrop.renderOrder = -10;
    this.exam.add(backdrop);
    const haloTexture = this.canvasTexture(256, 256, c => {
      const glow = c.createRadialGradient(128, 128, 8, 128, 128, 128);
      glow.addColorStop(0, 'rgba(255,255,255,0.9)');
      glow.addColorStop(.32, 'rgba(255,255,255,0.34)');
      glow.addColorStop(.68, 'rgba(255,255,255,0.08)');
      glow.addColorStop(1, 'rgba(255,255,255,0)');
      c.fillStyle = glow;
      c.fillRect(0, 0, 256, 256);
    });
    const haloGeometry = new THREE.PlaneGeometry(2.7, 1.65);
    definitions.forEach((definition, i) => {
      const basePosition = positions[i];
      const baseRotation = rotations[i];
      const root = new THREE.Group();
      root.position.copy(basePosition);
      root.rotation.copy(baseRotation);
      root.visible = false;

      const halo = new THREE.Mesh(haloGeometry, new THREE.MeshBasicMaterial({
        map: haloTexture, color: CARD_COLORS[i], transparent: true, opacity: .30,
        depthWrite: false, blending: THREE.AdditiveBlending,
      }));
      halo.position.set(0, .02, -.085);
      halo.renderOrder = -6;
      root.add(halo);

      const card = new THREE.Mesh(plateGeometry, new THREE.MeshPhysicalMaterial({
        color: i % 2 ? '#1a2230' : '#151c28', metalness: .15, roughness: .52,
        emissive: new THREE.Color('#1d2b3c'), emissiveIntensity: .82,
        clearcoat: .10, clearcoatRoughness: .55, transparent: true, opacity: .97,
      }));
      card.renderOrder = -4;
      root.add(card);
      const border = new THREE.LineSegments(plateEdges, new THREE.LineBasicMaterial({
        color: CARD_COLORS[i], transparent: true, opacity: .34, depthWrite: false,
      }));
      border.renderOrder = -2;
      root.add(border);
      const panel = new THREE.Mesh(panelGeometry, new THREE.MeshBasicMaterial({
        color: '#05080e', transparent: true, opacity: .90, depthWrite: false,
      }));
      panel.position.set(0, -.225, .052);
      panel.renderOrder = 0;
      root.add(panel);
      const panelEdge = new THREE.Line(panelBorder, new THREE.LineBasicMaterial({
        color: CARD_COLORS[i], transparent: true, opacity: .46, depthWrite: false,
      }));
      panelEdge.position.set(0, -.225, .056);
      panelEdge.renderOrder = 1;
      root.add(panelEdge);
      for (const sx of [-1, 1]) {
        const standoff = new THREE.Mesh(
          new THREE.CylinderGeometry(.022, .022, .14, 8),
          new THREE.MeshStandardMaterial({ color: '#39424f', metalness: .78, roughness: .28, transparent: true, opacity: .8 }),
        );
        standoff.rotation.x = Math.PI / 2;
        standoff.position.set(sx * .69, .29, -.085);
        root.add(standoff);
      }

      const curveRoot = new THREE.Group();
      curveRoot.position.set(0, .085, .018);
      const curve = definition.make();
      (curve.material as THREE.LineBasicMaterial).color.set(CARD_COLORS[i]);
      (curve.material as THREE.LineBasicMaterial).userData.dynamicOpacity = true;
      curveRoot.add(curve);
      const curvePositions = curve.geometry.getAttribute('position');
      const curveSegments: Segment2[] = [];
      if (curve instanceof THREE.LineSegments) {
        for (let v = 0; v + 1 < curvePositions.count; v += 2) {
          curveSegments.push({
            a: { x: curvePositions.getX(v), y: curvePositions.getY(v) },
            b: { x: curvePositions.getX(v + 1), y: curvePositions.getY(v + 1) },
          });
        }
      } else {
        for (let v = 0; v + 1 < curvePositions.count; v++) {
          curveSegments.push({
            a: { x: curvePositions.getX(v), y: curvePositions.getY(v) },
            b: { x: curvePositions.getX(v + 1), y: curvePositions.getY(v + 1) },
          });
        }
      }
      const relief = makeRelief(curveSegments, CARD_COLORS[i]);
      relief.material.userData.dynamicOpacity = true;
      curveRoot.add(relief);
      root.add(curveRoot);
      const afterimageMaterial = new THREE.LineBasicMaterial({
        color: GOLD, transparent: true, opacity: 0, depthWrite: false,
        blending: THREE.AdditiveBlending,
      });
      afterimageMaterial.userData.dynamicOpacity = true;
      const afterimage = curve instanceof THREE.LineSegments
        ? new THREE.LineSegments(curve.geometry, afterimageMaterial)
        : new THREE.Line(curve.geometry, afterimageMaterial);
      afterimage.position.z = .024;
      afterimage.scale.setScalar(1.035);
      afterimage.renderOrder = 2;
      curveRoot.add(afterimage);

      const accessionPlate = new THREE.Mesh(accessionPlateGeometry, new THREE.MeshPhysicalMaterial({
        color: '#101823', metalness: .35, roughness: .46, clearcoat: .10,
        clearcoatRoughness: .55, transparent: true, opacity: .96,
      }));
      accessionPlate.position.set(1.005, .015, .058);
      accessionPlate.renderOrder = 1;
      root.add(accessionPlate);
      const accessionEdge = new THREE.LineSegments(accessionEdges, new THREE.LineBasicMaterial({
        color: CARD_COLORS[i], transparent: true, opacity: .58, depthWrite: false,
      }));
      accessionEdge.position.copy(accessionPlate.position);
      accessionEdge.renderOrder = 2;
      root.add(accessionEdge);
      const accessionLeader = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(.81, .23, .060), new THREE.Vector3(.855, .23, .060),
        new THREE.Vector3(.81, -.19, .060), new THREE.Vector3(.855, -.19, .060),
      ]), new THREE.LineBasicMaterial({
        color: CARD_COLORS[i], transparent: true, opacity: 0, depthWrite: false,
      }));
      accessionLeader.material.userData.dynamicOpacity = true;
      accessionLeader.renderOrder = 6;
      root.add(accessionLeader);
      const plaque = new THREE.Mesh(new THREE.PlaneGeometry(.305, .515), new THREE.MeshBasicMaterial({
        map: makeAccessionTexture(i, definition, curveSegments.length),
        transparent: true, opacity: 0, depthWrite: false,
      }));
      plaque.position.set(1.005, .015, .091);
      plaque.material.userData.dynamicOpacity = true;
      plaque.renderOrder = 7;
      root.add(plaque);

      const note = new THREE.Mesh(new THREE.PlaneGeometry(.39, .21), new THREE.MeshBasicMaterial({
        map: makeNoteTexture(i, definition, curveSegments.length),
        transparent: true, opacity: 0, depthWrite: false,
      }));
      note.position.set(.44, .355, .052);
      note.rotation.set(-.01, -.035, .035);
      note.material.userData.dynamicOpacity = true;
      note.renderOrder = 4;
      root.add(note);
      const notePin = new THREE.Mesh(
        new THREE.CircleGeometry(.011, 12),
        new THREE.MeshBasicMaterial({ color: GOLD, transparent: true, opacity: .7, depthWrite: false }),
      );
      notePin.position.set(.25, .455, .058);
      notePin.material.userData.dynamicOpacity = true;
      notePin.renderOrder = 5;
      root.add(notePin);
      const shelfGlow = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(-.72, -.372, .058), new THREE.Vector3(.72, -.372, .058),
        ]),
        new THREE.LineBasicMaterial({
          color: GOLD, transparent: true, opacity: .24, depthWrite: false,
          blending: THREE.AdditiveBlending,
        }),
      );
      shelfGlow.renderOrder = 3;
      root.add(shelfGlow);

      const checkGeometry = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(.665, .235, .065), new THREE.Vector3(.705, .195, .065),
        new THREE.Vector3(.705, .195, .065), new THREE.Vector3(.785, .280, .065),
      ]);
      const check = new THREE.LineSegments(checkGeometry, new THREE.LineBasicMaterial({
        color: GOLD, transparent: true, opacity: 0, depthWrite: false,
      }));
      check.material.userData.dynamicOpacity = true;
      check.renderOrder = 8;
      root.add(check);
      const annotation = new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(-.77, .20, .065), new THREE.Vector3(-.69, .15, .065),
          new THREE.Vector3(-.69, .15, .065), new THREE.Vector3(-.63, .105, .065),
          new THREE.Vector3(-.63, .105, .065), new THREE.Vector3(-.68, .115, .065),
          new THREE.Vector3(-.63, .105, .065), new THREE.Vector3(-.65, .135, .065),
          new THREE.Vector3(.55, .205, .065), new THREE.Vector3(.61, .23, .065),
          new THREE.Vector3(.61, .23, .065), new THREE.Vector3(.66, .205, .065),
        ]),
        new THREE.LineBasicMaterial({ color: i % 2 ? RED : BLUE, transparent: true, opacity: 0, depthWrite: false }),
      );
      annotation.material.userData.dynamicOpacity = true;
      annotation.renderOrder = 7;
      annotation.visible = false;
      root.add(annotation);
      this.exam.add(root);

      const equation = this.equation(definition.tex, .5, .5, false, 's14-card-equation');
      equation.style.position = 'absolute';
      equation.style.cssText += `;color:#fff8ec;font-size:18px;line-height:1.08;text-shadow:0 1px 3px #000,0 0 14px #000;white-space:nowrap`;
      const numberText = `${String(i + 1).padStart(2, '0')}  ${definition.kind}`;
      const number = this.label(numberText, .5, .5, 's14-card-number');
      number.style.cssText += `;color:#d3dbe6;font-size:11px;letter-spacing:.10em;white-space:nowrap;text-shadow:0 1px 3px #000`;
      const revealAt = this.galleryRevealTimes[i];
      this.answers.push({
        root, curveRoot, curve, afterimage, plate: card, halo, accessionPlate, accessionEdge,
        relief, reliefSegments: curveSegments.length,
        annotation, equation, number, note, notePin, check, plaque, plaqueLeader: accessionLeader,
        equationAnchor: new THREE.Vector3(0, -.225, .075),
        numberAnchor: new THREE.Vector3(-.76, .285, .075),
        basePosition: basePosition.clone(), baseRotation: baseRotation.clone(),
        name: definition.name, family: definition.family, fact: definition.fact,
        revealAt,
        baseOpacity: (curve.material as THREE.LineBasicMaterial).opacity,
        vertices: curve.geometry.getAttribute('position').count,
        equationColumns: definition.columns, equationLines: definition.lines,
        numberColumns: numberText.length,
      });
      this.examOverlay.push(equation, number);
    });
    this.buildGalleryIndex();
    this.galleryStops = this.answers.map((answer, i) => ({ at: answer.revealAt, answer: i }));
    this.galleryStops.push({ at: Math.min(this.t82 - .48, this.checkStart + .58), answer: -1 });
    this.cacheFadeMaterials(this.exam, this.examFadeMaterials);
    this.addDisposer(() => this.answers.forEach(answer => answer.relief.dispose()));
  }

  private buildGalleryIndex(): void {
    const container = document.createElement('div');
    container.className = 's14-gallery-index';
    container.style.cssText = `position:absolute;left:5.5%;top:${GALLERY_INDEX_TOP * 100}%;width:min(54vw,1000px);display:flex;flex-direction:column;gap:5px;pointer-events:none;opacity:0;visibility:hidden;background:linear-gradient(90deg,#05070b88 0%,#05070b44 72%,#05070b00 100%);padding:6px 14px 7px 0`;
    const captionRow = document.createElement('div');
    captionRow.style.cssText = 'display:flex;justify-content:space-between;align-items:baseline;gap:14px;white-space:nowrap;overflow:hidden';
    const caption = document.createElement('span');
    caption.textContent = 'NINE-HEART INDEX / EXACT LOCI';
    caption.style.cssText = `font-size:clamp(7px,.54vw,10px);letter-spacing:.14em;color:${MUTED_TEXT}`;
    const score = document.createElement('span');
    score.textContent = 'RESOLVED  0 / 9';
    score.style.cssText = `font-size:clamp(7px,.54vw,10px);letter-spacing:.12em;color:${IVORY};white-space:nowrap`;
    this.answeredElement = score;
    const active = document.createElement('span');
    active.textContent = 'GALLERY / ESTABLISHING VIEW';
    active.style.cssText = `font-size:clamp(7px,.54vw,10px);letter-spacing:.12em;color:${IVORY};text-align:right;overflow:hidden;text-overflow:ellipsis`;
    captionRow.append(caption, score, active);
    const rail = document.createElement('div');
    rail.style.cssText = 'display:flex;align-items:flex-end;gap:4px;width:100%';
    this.answers.forEach((answer, i) => {
      const item = document.createElement('div');
      item.style.cssText = 'flex:1 1 0;min-width:0;display:flex;flex-direction:column;gap:3px;opacity:.78';
      const head = document.createElement('div');
      head.style.cssText = 'display:flex;align-items:baseline;gap:4px;white-space:nowrap;overflow:hidden';
      const number = document.createElement('span');
      number.textContent = String(i + 1).padStart(2, '0');
      number.style.cssText = `flex:0 0 auto;font-size:clamp(7px,.54vw,9.5px);letter-spacing:.10em;color:#8b98a9`;
      const name = document.createElement('span');
      name.textContent = answer.name;
      name.style.cssText = `font-size:clamp(7px,.52vw,10px);letter-spacing:.06em;color:#aeb9c7;overflow:hidden;text-overflow:ellipsis`;
      head.append(number, name);
      const bar = document.createElement('div');
      bar.style.cssText = 'height:2px;width:100%;background:#2a3444';
      item.append(head, bar);
      rail.append(item);
      this.galleryIndexItems.push(item);
      this.galleryIndexNumbers.push(number);
      this.galleryIndexNames.push(name);
      this.galleryIndexBars.push(bar);
    });
    container.append(captionRow, rail);
    this.overlay.append(container);
    this.galleryIndex = container;
    this.galleryIndexActive = active;
    this.examOverlay.push(container);
  }

  private answeredElement!: HTMLElement;

  private buildFourier(): void {
    const synthesis = computeHeartDft();
    const { cx, cy, scale } = synthesis;
    this.coefficients = synthesis.coefficients;
    this.fourierError = synthesis.error;
    this.fourierPartialErrors = synthesis.partialErrors;
    this.dftBinCount = synthesis.binCount;

    this.traceCount = 721;
    this.tracePoints = Array.from({ length: this.traceCount }, (_, i) => {
      const p = evaluateFourier(this.coefficients, TAU * i / (this.traceCount - 1));
      return new THREE.Vector3(p.x, p.y, FOURIER_PLANE_Z);
    });
    this.traceGeometry = new THREE.BufferGeometry().setFromPoints(this.tracePoints);
    this.traceGeometry.setDrawRange(0, 2);
    const trace = new THREE.Line(this.traceGeometry, new THREE.LineBasicMaterial({
      color: RED, transparent: true, opacity: .92, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    trace.renderOrder = 8;
    this.fourier.add(trace);

    const ghost = new THREE.Line(this.traceGeometry.clone(), new THREE.LineBasicMaterial({
      color: '#774955', transparent: true, opacity: .12, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    ghost.geometry.setDrawRange(0, this.traceCount);
    ghost.renderOrder = 2;
    this.fourier.add(ghost);

    const partialGeometry = new THREE.BufferGeometry().setFromPoints(
      Array.from({ length: 361 }, () => new THREE.Vector3(0, 0, FOURIER_PLANE_Z)),
    );
    partialGeometry.setDrawRange(0, 0);
    this.fourierPartial = new THREE.Line(partialGeometry, new THREE.LineBasicMaterial({
      color: BLUE, transparent: true, opacity: .58, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    this.fourierPartial.frustumCulled = false;
    this.fourierPartial.renderOrder = 5;
    this.fourier.add(this.fourierPartial);

    const ghostPartialGeometry = new THREE.BufferGeometry();
    ghostPartialGeometry.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array(361 * 3), 3).setUsage(THREE.DynamicDrawUsage),
    );
    ghostPartialGeometry.setDrawRange(0, 0);
    this.fourierPartialGhost = new THREE.Line(ghostPartialGeometry, new THREE.LineBasicMaterial({
      color: GOLD, transparent: true, opacity: .24, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    this.fourierPartialGhost.frustumCulled = false;
    this.fourierPartialGhost.position.z = -.006;
    this.fourierPartialGhost.renderOrder = 4;
    this.fourier.add(this.fourierPartialGhost);

    const afterglowPositions = new Float32Array(FOURIER_TRAIL_SEGMENTS * 6);
    const afterglowColors = new Float32Array(FOURIER_TRAIL_SEGMENTS * 6);
    const afterglowGeometry = new THREE.BufferGeometry();
    afterglowGeometry.setAttribute('position', new THREE.BufferAttribute(afterglowPositions, 3).setUsage(THREE.DynamicDrawUsage));
    afterglowGeometry.setAttribute('color', new THREE.BufferAttribute(afterglowColors, 3).setUsage(THREE.DynamicDrawUsage));
    afterglowGeometry.setDrawRange(0, 0);
    this.fourierAfterglow = new THREE.LineSegments(afterglowGeometry, new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity: .82, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    this.fourierAfterglow.frustumCulled = false;
    this.fourierAfterglow.renderOrder = 7;
    this.fourier.add(this.fourierAfterglow);
    this.fourierAfterglowEcho = new THREE.LineSegments(afterglowGeometry, new THREE.LineBasicMaterial({
      color: GOLD, transparent: true, opacity: .26, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    this.fourierAfterglowEcho.frustumCulled = false;
    this.fourierAfterglowEcho.position.z = -.005;
    this.fourierAfterglowEcho.renderOrder = 6;
    this.fourierAfterglowEcho.visible = false;
    this.fourier.add(this.fourierAfterglowEcho);

    this.fourierTrailTubes = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(.011, .011, 1, 6, 1, false),
      new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: .78, depthWrite: false, blending: THREE.AdditiveBlending }),
      FOURIER_TRAIL_SEGMENTS,
    );
    this.fourierTrailTubes.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.fourierTrailTubes.frustumCulled = false;
    this.fourierTrailTubes.renderOrder = 7;
    this.fourierTrailTubes.count = 0;
    const trailPalette = [new THREE.Color(BLUE), new THREE.Color(RED), new THREE.Color(GOLD)];
    for (let i = 0; i < FOURIER_TRAIL_SEGMENTS; i++) {
      const q = i / (FOURIER_TRAIL_SEGMENTS - 1);
      const color = trailPalette[i % trailPalette.length].clone().lerp(new THREE.Color(GOLD), q * .65);
      this.fourierTrailTubes.setColorAt(i, color.multiplyScalar(.45 + q * .75));
    }
    this.fourier.add(this.fourierTrailTubes);

    const circleSegments = 96;
    this.epicyclePositions = new Float32Array(this.coefficients.length * circleSegments * 6);
    const circleColors = new Float32Array(this.epicyclePositions.length);
    const palette = this.fourierPalette;
    this.coefficients.forEach((c, i) => {
      const color = palette[i % palette.length];
      const brightness = .35 + .65 * Math.sqrt(c.amp / this.coefficients[0].amp);
      for (let v = 0; v < circleSegments * 2; v++) {
        circleColors[(i * circleSegments * 2 + v) * 3] = color.r * brightness;
        circleColors[(i * circleSegments * 2 + v) * 3 + 1] = color.g * brightness;
        circleColors[(i * circleSegments * 2 + v) * 3 + 2] = color.b * brightness;
      }
    });
    this.epicycleGeometry = new THREE.BufferGeometry();
    this.epicycleGeometry.setAttribute('position', new THREE.BufferAttribute(this.epicyclePositions, 3).setUsage(THREE.DynamicDrawUsage));
    this.epicycleGeometry.setAttribute('color', new THREE.BufferAttribute(circleColors, 3));
    const circles = new THREE.LineSegments(this.epicycleGeometry, new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity: .78, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    circles.frustumCulled = false; circles.renderOrder = 4;
    this.fourier.add(circles);

    this.fourierRings = new THREE.InstancedMesh(
      new THREE.TorusGeometry(1, .009, 6, 72),
      new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: .72, depthWrite: false, blending: THREE.AdditiveBlending }),
      this.coefficients.length,
    );
    this.fourierRings.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.fourierRings.frustumCulled = false;
    this.fourierRings.renderOrder = 5;
    this.coefficients.forEach((c, i) => {
      const brightness = .42 + .58 * Math.sqrt(c.amp / this.coefficients[0].amp);
      this.instanceColor.copy(palette[i % palette.length]).multiplyScalar(brightness);
      this.fourierRings.setColorAt(i, this.instanceColor);
    });
    this.fourier.add(this.fourierRings);

    this.fourierBars = new THREE.InstancedMesh(
      new THREE.BoxGeometry(.115, 1, .075),
      new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: .82, depthWrite: false }),
      this.coefficients.length,
    );
    this.fourierBars.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.fourierBars.frustumCulled = false;
    this.fourierBars.renderOrder = 3;
    const maxAmplitude = this.coefficients[0].amp;
    this.coefficients.forEach((c, i) => {
      const height = .15 + .34 * Math.sqrt(c.amp / maxAmplitude);
      this.instanceDummy.position.set(-.98 + i * .28, -1.31 + height / 2, -.08 - i * .006);
      this.instanceDummy.quaternion.identity();
      this.instanceDummy.scale.set(1, height, 1);
      this.instanceDummy.updateMatrix();
      this.fourierBars.setMatrixAt(i, this.instanceDummy.matrix);
      this.fourierBars.setColorAt(i, palette[i % palette.length]);
    });
    this.fourier.add(this.fourierBars);
    const spectrumBase = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-1.08, -1.31, -.08), new THREE.Vector3(1.08, -1.31, -.08),
      ...this.coefficients.flatMap((_, i) => [
        new THREE.Vector3(-.98 + i * .28, -1.31, -.08),
        new THREE.Vector3(-.98 + i * .28, -1.265, -.08),
      ]),
    ]), new THREE.LineBasicMaterial({
      color: MUTED_TEXT, transparent: true, opacity: .28, depthWrite: false,
    }));
    spectrumBase.renderOrder = 2;
    this.fourier.add(spectrumBase);

    this.connectorPositions = new Float32Array(this.coefficients.length * 6);
    this.connectorGeometry = new THREE.BufferGeometry();
    this.connectorGeometry.setAttribute('position', new THREE.BufferAttribute(this.connectorPositions, 3).setUsage(THREE.DynamicDrawUsage));
    const connectors = new THREE.LineSegments(this.connectorGeometry, new THREE.LineBasicMaterial({
      color: IVORY, transparent: true, opacity: .52, depthWrite: false,
    }));
    connectors.frustumCulled = false; connectors.renderOrder = 6;
    this.fourier.add(connectors);

    const pointGeometry = new THREE.BufferGeometry();
    pointGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, 0, FOURIER_PLANE_Z]), 3).setUsage(THREE.DynamicDrawUsage));
    this.epicyclePoint = new THREE.Points(pointGeometry, new THREE.ShaderMaterial({
      vertexShader: pointVertex, fragmentShader: pointFragment,
      uniforms: {
        uSize: { value: 30 * this.ctx.pixelRatio },
        uColor: { value: new THREE.Color(GOLD).multiplyScalar(1.55) },
        uOpacity: { value: 1 },
      },
      transparent: true, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending,
    }));
    this.epicyclePoint.frustumCulled = false; this.epicyclePoint.renderOrder = 10;
    this.fourier.add(this.epicyclePoint);

    const jointGeometry = new THREE.BufferGeometry();
    jointGeometry.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array(this.coefficients.length * 3), 3).setUsage(THREE.DynamicDrawUsage),
    );
    this.fourierJoints = new THREE.Points(jointGeometry, new THREE.ShaderMaterial({
      vertexShader: pointVertex, fragmentShader: pointFragment,
      uniforms: {
        uSize: { value: 11 * this.ctx.pixelRatio },
        uColor: { value: new THREE.Color(GOLD).multiplyScalar(1.3) },
        uOpacity: { value: 0 },
      },
      transparent: true, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending,
    }));
    this.fourierJoints.frustumCulled = false;
    this.fourierJoints.renderOrder = 9;
    this.fourier.add(this.fourierJoints);

    this.hitRing = new THREE.Mesh(new THREE.RingGeometry(.94, 1, 72), new THREE.MeshBasicMaterial({
      color: GOLD, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    this.hitRing.renderOrder = 7;
    this.hitRing.material.userData.dynamicOpacity = true;
    this.fourier.add(this.hitRing);

    // These are eight new implicit-field samples, not transformed DFT modes.
    this.taubinProbes = taubinSurfaceProbes();
    this.handoffOrigins = this.taubinProbes.map(probe => probe.clone().multiplyScalar(.16));
    this.handoffPackets = new THREE.InstancedMesh(
      new THREE.OctahedronGeometry(.038, 0),
      new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: .92, depthWrite: false, blending: THREE.AdditiveBlending }),
      this.taubinProbes.length,
    );
    this.handoffPackets.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.handoffPackets.frustumCulled = false;
    this.handoffPackets.renderOrder = 9;
    this.handoffPackets.count = 0;
    this.taubinProbes.forEach((_, i) => {
      this.instanceColor.copy(palette[i % palette.length]).lerp(palette[1], .25);
      this.handoffPackets.setColorAt(i, this.instanceColor);
    });
    this.fourier.add(this.handoffPackets);
    const handoffPositions = new Float32Array(this.taubinProbes.length * 6);
    this.taubinProbes.forEach((probe, i) => {
      handoffPositions.set([
        probe.x * .16, probe.y * .16, probe.z * .16,
        probe.x * 1.015, probe.y * 1.015, probe.z * 1.015,
      ], i * 6);
    });
    this.handoffRays = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute(
      'position', new THREE.BufferAttribute(handoffPositions, 3),
    ), new THREE.LineBasicMaterial({
      color: GOLD, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    this.handoffRays.material.userData.dynamicOpacity = true;
    this.handoffRays.frustumCulled = false;
    this.handoffRays.renderOrder = 4;
    this.fourier.add(this.handoffRays);

    this.fourierDust = new DepthDust(150, new THREE.Vector3(3.8, 2.3, 1.8), '#7287a8', 7, 0x464f5554, .06);
    this.fourierDust.points.position.z = -.6;
    this.fourier.add(this.fourierDust.points);

    const kicker = this.label('L82  /  DISCRETE FOURIER SYNTHESIS · 256 BINS', .045, .105, 's14-fourier-kicker');
    kicker.style.color = RED;
    const dft = this.equation(String.raw`\hat{\mathbf p}_k=\frac1{256}\sum_{j=0}^{255}\mathbf p_j e^{-2\pi ikj/256}`, .045, .15);
    dft.style.position = 'absolute';
    dft.style.cssText += `;font-size:clamp(12px,1.35vw,28px);color:${IVORY};text-shadow:0 1px 3px #000,0 0 14px #000c`;
    const synthesisEquation = this.equation(String.raw`\mathbf p(\tau)=\sum_{\substack{-4\le k\le4\\k\ne0}}\hat{\mathbf p}_k e^{ik\tau}`, .045, .225);
    synthesisEquation.style.position = 'absolute';
    synthesisEquation.style.cssText += `;font-size:clamp(11px,1.2vw,25px);color:#a9c0df;text-shadow:0 1px 3px #000,0 0 12px #000c`;
    const source = this.equation(String.raw`\mathbf p_j=\left(16\sin^3t_j,\;13\cos t_j-5\cos2t_j-2\cos3t_j-\cos4t_j\right)`, .955, .14);
    source.style.position = 'absolute';
    source.style.cssText += `;font-size:clamp(8.5px,.82vw,20px);color:${IVORY};text-align:right;width:max-content;transform:translateX(-100%);text-shadow:0 1px 3px #000,0 0 12px #000c`;
    const note = this.label('256-SAMPLE DFT · 8 NONZERO MODES · DC = 0 · |k| > 4 = 0', .955, .205, 's14-fourier-note');
    note.style.cssText += `;text-align:right;color:${MUTED_TEXT};width:min(48vw,620px);transform:translateX(-100%)`;
    const traceKey = this.label('RED = FULL TRACE · BLUE = PARTIAL SUM · GOLD = ACTIVE HARMONIC', .955, .238, 's14-fourier-trace-key');
    traceKey.style.cssText += `;text-align:right;color:#8fa3bd;width:min(48vw,620px);transform:translateX(-100%);font-size:clamp(7px,.54vw,11px);letter-spacing:.08em`;
    const ledgerHeader = this.label('AMPLITUDE-RANKED LEDGER / |c| · PHASE · MAX PARTIAL ERROR', .045, .372, 's14-fourier-ledger-header');
    ledgerHeader.style.color = MUTED_TEXT;
    ledgerHeader.style.fontSize = 'clamp(7px,.54vw,11px)';
    ledgerHeader.style.letterSpacing = '.12em';
    const ledgerRule = document.createElement('div');
    ledgerRule.style.cssText = `position:absolute;left:4.5%;top:36%;width:min(30vw,340px);height:1px;background:linear-gradient(90deg,${BLUE}66,${BLUE}00)`;
    this.overlay.append(ledgerRule);
    this.fourierOverlay.push(ledgerHeader, ledgerRule);
    this.coefficients.forEach((c, i) => {
      const phase = Math.atan2(c.im, c.re);
      const row = this.label(
        `${c.k >= 0 ? '+' : '−'}${Math.abs(c.k)}   |c| ${c.amp.toFixed(4)}   φ ${phase.toFixed(3)}   εmax ${this.fourierPartialErrors[i].toFixed(4)}`,
        .045, .412 + i * .039, 's14-fourier-ledger-row',
      );
      row.style.fontSize = 'clamp(7px,.56vw,11px)';
      row.style.fontVariantNumeric = 'tabular-nums';
      row.style.letterSpacing = '.03em';
      const ledgerColor = `#${palette[i % palette.length].clone().lerp(this.fourierIvory, .32).getHexString()}`;
      row.style.color = ledgerColor;
      this.fourierLedgerColors.push(ledgerColor);
      this.fourierLedgerRows.push(row);
      this.fourierOverlay.push(row);
    });
    this.buildFourierRosette();
    this.fourierHandoffLabel = this.label('VISUAL HANDOFF / 8 NEW FIELD PROBES VERIFY F = 0 · NO MODE-TO-POINT MAPPING', .5, .058, 's14-fourier-handoff');
    this.fourierHandoffLabel.style.cssText += ';width:min(90vw,1000px);transform:translateX(-50%);text-align:center;color:#b89a61;font-size:clamp(8px,.66vw,13px);opacity:0;visibility:hidden';
    this.fourierOverlay.push(this.fourierHandoffLabel);
    this.fourierReadout = this.terminal(['DFT / 8 rotating harmonics'], .955, .77, 's14-fourier-readout');
    this.fourierReadout.style.cssText += ';text-align:right;width:min(38vw,460px);transform:translateX(-100%);font-size:clamp(9px,.72vw,14px);color:#b9c2cf;border-right:1px solid #627fa355;padding-right:10px;line-height:1.45';
    this.fourierOverlay.push(kicker, dft, synthesisEquation, source, note, traceKey, this.fourierReadout);
    this.fourierBasePosition.set(.48 - cx * scale, -.015 - cy * scale, 0);
    this.fourier.position.copy(this.fourierBasePosition);
    this.cacheFadeMaterials(this.fourier, this.fourierFadeMaterials);
    this.addDisposer(() => {
      this.fourierRings.dispose();
      this.fourierTrailTubes.dispose();
      this.fourierBars.dispose();
      this.handoffPackets.dispose();
    });
  }

  private buildFourierRosette(): void {
    const container = document.createElement('div');
    container.className = 's14-fourier-rosette';
    container.style.cssText = 'position:absolute;left:95.5%;top:39.5%;width:min(27vw,300px);transform:translateX(-100%);display:flex;flex-direction:column;align-items:flex-end;gap:4px;pointer-events:none;opacity:0;visibility:hidden;background:linear-gradient(270deg,#05070bdd 0%,#05070b88 62%,#05070b00 100%);padding:8px 6px 8px 22px;border-right:1px solid #b89a6144';
    const caption = document.createElement('div');
    caption.textContent = 'PHASE / AMPLITUDE ARRAY';
    caption.style.cssText = `width:100%;text-align:right;font-size:clamp(6.5px,.5vw,9px);letter-spacing:.14em;color:${MUTED_TEXT}`;
    const grid = document.createElement('div');
    grid.style.cssText = 'display:grid;grid-template-columns:repeat(4,40px);grid-auto-rows:48px;gap:6px 8px;justify-content:end;margin-top:2px';
    const maxAmplitude = this.coefficients[0].amp;
    this.coefficients.forEach((c, i) => {
      const phase = Math.atan2(c.im, c.re);
      const length = 6 + 11 * Math.sqrt(c.amp / maxAmplitude);
      const color = `#${this.fourierPalette[i % this.fourierPalette.length].getHexString()}`;
      const cell = document.createElement('div');
      cell.style.cssText = 'display:flex;flex-direction:column;align-items:center;gap:2px';
      const dial = document.createElement('div');
      dial.style.cssText = 'position:relative;width:34px;height:34px;border:1px solid #627fa366;border-radius:50%;box-sizing:border-box;opacity:.75;background:radial-gradient(circle at 50% 50%,#0d131caa 0%,#0d131c22 70%,transparent 100%)';
      const center = document.createElement('div');
      center.style.cssText = `position:absolute;left:50%;top:50%;width:2px;height:2px;transform:translate(-50%,-50%);border-radius:50%;background:${color}`;
      const needle = document.createElement('div');
      needle.style.cssText = `position:absolute;left:50%;top:50%;width:${length.toFixed(2)}px;height:1px;background:${color};color:${color};transform-origin:0 50%;transform:translateY(-.5px) rotate(${(-phase).toFixed(5)}rad);box-shadow:0 0 4px currentColor`;
      const tip = document.createElement('span');
      tip.style.cssText = 'position:absolute;right:-1.5px;top:-1.5px;width:3px;height:3px;border-radius:50%;background:currentColor';
      needle.append(tip);
      dial.append(center, needle);
      const label = document.createElement('span');
      label.textContent = `k${c.k >= 0 ? '+' : ''}${c.k}`;
      label.style.cssText = `font-size:clamp(6px,.46vw,8px);letter-spacing:.04em;color:${MUTED_TEXT};white-space:nowrap`;
      cell.append(dial, label);
      grid.append(cell);
      this.fourierRosetteDials.push(dial);
      this.fourierRosetteNeedles.push(needle);
      this.fourierRosetteLabels.push(label);
    });
    const readout = document.createElement('div');
    readout.style.cssText = 'width:100%;text-align:right;font-size:clamp(6px,.46vw,8.5px);letter-spacing:.06em;color:#b9c2cf;white-space:nowrap';
    const legend = document.createElement('div');
    legend.textContent = 'needle angle = φ · length ∝ |c| · ACTIVE = IVORY';
    legend.style.cssText = 'width:100%;text-align:right;font-size:clamp(5.5px,.42vw,8px);letter-spacing:.06em;color:#727e8f;white-space:nowrap';
    const meterTrack = document.createElement('div');
    meterTrack.style.cssText = 'width:100%;height:2px;background:#2a3444;margin-top:2px;overflow:hidden';
    const meter = document.createElement('div');
    meter.style.cssText = 'height:100%;width:0%;background:linear-gradient(90deg,#627fa3,#b89a61);box-shadow:0 0 8px #b89a6166';
    meterTrack.append(meter);
    container.append(caption, grid, readout, meterTrack, legend);
    this.overlay.append(container);
    this.fourierRosette = container;
    this.fourierRosetteReadout = readout;
    this.fourierRosetteMeter = meter;
    this.fourierOverlay.push(container);
  }

  private buildSdf(ctx: SceneContext): void {
    this.blackoutVeil = document.createElement('div');
    this.blackoutVeil.className = 's14-blackout-veil';
    this.blackoutVeil.style.cssText = 'position:absolute;inset:0;background:#000;opacity:0;visibility:hidden;pointer-events:none;z-index:80';
    this.overlay.append(this.blackoutVeil);
    this.sdfMaterial = new THREE.ShaderMaterial({
      vertexShader: sdfVertex, fragmentShader: sdfFragment,
      uniforms: {
        uRo: { value: new THREE.Vector3() },
        uRight: { value: new THREE.Vector3(1, 0, 0) },
        uUp: { value: new THREE.Vector3(0, 1, 0) },
        uForward: { value: new THREE.Vector3(0, 0, -1) },
        uTanFov: { value: Math.tan(THREE.MathUtils.degToRad(42) / 2) },
        uAspect: { value: ctx.width / ctx.height },
        uTime: { value: 0 }, uInside: { value: 0 }, uXray: { value: 0 },
        uBlackout: { value: 0 }, uAftermath: { value: 0 }, uHandoff: { value: 0 },
      },
      transparent: true, depthWrite: false, depthTest: false,
    });
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.sdfMaterial);
    quad.frustumCulled = false; quad.renderOrder = -100;
    this.sdf.add(quad);

    const pointGeometry = new THREE.BufferGeometry();
    pointGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, 0, .42]), 3).setUsage(THREE.DynamicDrawUsage));
    this.escapePoint = new THREE.Points(pointGeometry, new THREE.ShaderMaterial({
      vertexShader: pointVertex, fragmentShader: pointFragment,
      uniforms: {
        uSize: { value: 34 * ctx.pixelRatio },
        uColor: { value: new THREE.Color(GOLD).multiplyScalar(1.55) },
        uOpacity: { value: 1 },
      },
      transparent: true, depthWrite: false, depthTest: true, blending: THREE.AdditiveBlending,
    }));
    this.escapePoint.frustumCulled = false; this.escapePoint.renderOrder = 20;
    this.escapePoint.visible = false;
    this.sdf.add(this.escapePoint);

    const trailPositions = new Float32Array((ESCAPE_TRAIL_POINTS - 1) * 6);
    const trailColors = new Float32Array((ESCAPE_TRAIL_POINTS - 1) * 6);
    for (let i = 0; i < ESCAPE_TRAIL_POINTS - 1; i++) {
      const q0 = i / (ESCAPE_TRAIL_POINTS - 1), q1 = (i + 1) / (ESCAPE_TRAIL_POINTS - 1);
      const c0 = this.escapeTrailStartColor.clone().lerp(this.escapeTrailEndColor, q0);
      const c1 = this.escapeTrailStartColor.clone().lerp(this.escapeTrailEndColor, q1);
      trailColors.set([c0.r, c0.g, c0.b, c1.r, c1.g, c1.b], i * 6);
    }
    const trailGeometry = new THREE.BufferGeometry();
    trailGeometry.setAttribute('position', new THREE.BufferAttribute(trailPositions, 3).setUsage(THREE.DynamicDrawUsage));
    trailGeometry.setAttribute('color', new THREE.BufferAttribute(trailColors, 3));
    trailGeometry.setDrawRange(0, 0);
    this.escapeTrail = new THREE.LineSegments(trailGeometry, new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity: .58, depthWrite: false, depthTest: true, blending: THREE.AdditiveBlending,
    }));
    this.escapeTrail.frustumCulled = false;
    this.escapeTrail.renderOrder = 19;
    this.escapeTrail.visible = false;
    this.sdf.add(this.escapeTrail);

    // Four sparse meridians replace the six-slice/four-level strata, scan plane,
    // additive dust and volumetric line soup. Every segment is CPU-inset from F = 0.
    const guides = buildChamberGuides();
    this.chamberGuideSegments = guides.segmentCount;
    this.chamberGuideMinStep = guides.minSignedStep;
    this.chamberGuideRings = guides.ringCount;
    const guideGeometry = new THREE.BufferGeometry();
    guideGeometry.setAttribute('position', new THREE.BufferAttribute(guides.positions, 3));
    guideGeometry.setAttribute('aOrder', new THREE.BufferAttribute(guides.orders, 1));
    guideGeometry.computeBoundingSphere();
    this.chamberGuides = new THREE.LineSegments(guideGeometry, new THREE.ShaderMaterial({
      vertexShader: chamberGuideVertex, fragmentShader: chamberGuideFragment,
      uniforms: {
        uColor: { value: new THREE.Color('#8998ac') },
        uOpacity: { value: 0 }, uReveal: { value: 0 },
      },
      transparent: true, depthWrite: false, depthTest: true,
      blending: THREE.AdditiveBlending,
    }));
    this.chamberGuides.renderOrder = 12;
    this.chamberGuides.visible = false;
    this.sdf.add(this.chamberGuides);

    // A field-verified wireframe of the chamber surface, inset until every
    // latitude/longitude segment clears the interior margin.
    const wire = buildHeartWireframe();
    this.heartWireframeSegments = wire.segmentCount;
    this.heartWireframeMinStep = wire.minSignedStep;
    const wireGeometry = new THREE.BufferGeometry();
    wireGeometry.setAttribute('position', new THREE.BufferAttribute(wire.positions, 3));
    wireGeometry.setAttribute('color', new THREE.BufferAttribute(wire.colors, 3));
    wireGeometry.computeBoundingSphere();
    this.heartWireframe = new THREE.LineSegments(wireGeometry, new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity: 0, depthWrite: false,
      blending: THREE.AdditiveBlending,
    }));
    this.heartWireframe.renderOrder = 11;
    this.heartWireframe.visible = false;
    this.sdf.add(this.heartWireframe);

    // Nested signed-field iso-contours in one forward slice. They are computed
    // from F/|∇F| and only retained when the complete chord is inside the margin.
    const contours = buildFieldContours();
    contours.forEach((contour, index) => {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(contour.positions, 3));
      geometry.computeBoundingSphere();
      const material = new THREE.LineBasicMaterial({
        color: new THREE.Color(BLUE).lerp(new THREE.Color(GOLD), index / Math.max(1, contours.length - 1)),
        transparent: true, opacity: 0, depthWrite: false,
        blending: THREE.AdditiveBlending,
      });
      const line = new THREE.LineSegments(geometry, material);
      line.renderOrder = 10;
      line.visible = false;
      this.sdf.add(line);
      this.fieldContours.push({
        line, baseOpacity: .20 - index * .028, phase: index * 1.7, distance: contour.distance,
      });
    });

    // A restrained interior mote field, sampled only where the signed step is
    // safely inside the chamber. Depth-tested so the escaped point stays on top.
    const motePositions: number[] = [];
    const moteRng = mulberry32(0x51e14d05);
    let moteAttempts = 0;
    while (motePositions.length < 440 * 3 && moteAttempts < 44000) {
      moteAttempts++;
      const x = (moteRng() * 2 - 1) * .64;
      const y = (moteRng() * 2 - 1) * .44;
      const z = .40 + moteRng() * .58;
      if (taubinSignedStepAt(x, y, z) <= -INTERIOR_SIGNED_MARGIN) motePositions.push(x, y, z);
    }
    this.interiorDust = new DepthDust(
      motePositions.length / 3, new THREE.Vector3(), '#d6ae86', 2.6, 0x51e14d06, .035,
      new Float32Array(motePositions),
    );
    this.interiorDust.points.renderOrder = 9;
    this.interiorDust.points.visible = false;
    this.sdf.add(this.interiorDust.points);

    // A second, cooler-gold mote population hugs the field-checked chamber wall.
    // It is sampled from the same exact signed step, never from screen space.
    const emberPositions: number[] = [];
    const emberRng = mulberry32(0x51e14d07);
    let emberAttempts = 0;
    while (emberPositions.length < 240 * 3 && emberAttempts < 34000) {
      emberAttempts++;
      const angle = emberRng() * TAU;
      const z = .62 + emberRng() * .30;
      const guide = chamberGuideRadius(z, angle);
      if (guide < .08) continue;
      const radius = guide * (.45 + .45 * emberRng());
      const x = Math.cos(angle) * radius;
      const y = .72 * Math.sin(angle) * radius;
      if (taubinSignedStepAt(x, y, z) <= -INTERIOR_SIGNED_MARGIN) emberPositions.push(x, y, z);
    }
    this.interiorEmberDust = new DepthDust(
      emberPositions.length / 3, new THREE.Vector3(), '#d9b184', 3.2, 0x51e14d08, .028,
      new Float32Array(emberPositions),
    );
    this.interiorEmberDust.points.renderOrder = 9;
    this.interiorEmberDust.points.visible = false;
    this.sdf.add(this.interiorEmberDust.points);

    // A thin foreground layer of large, slow bokeh motes gives the chamber
    // parallax without obscuring the aperture or the escaping point.
    const foregroundPositions: number[] = [];
    const foregroundRng = mulberry32(0x51e14d09);
    let foregroundAttempts = 0;
    while (foregroundPositions.length < 64 * 3 && foregroundAttempts < 14000) {
      foregroundAttempts++;
      const x = (foregroundRng() * 2 - 1) * .34;
      const y = (foregroundRng() * 2 - 1) * .28;
      const z = .30 + foregroundRng() * .22;
      if (taubinSignedStepAt(x, y, z) <= -INTERIOR_SIGNED_MARGIN) foregroundPositions.push(x, y, z);
    }
    this.interiorForegroundDust = new DepthDust(
      foregroundPositions.length / 3, new THREE.Vector3(), '#e8c79a', 7.5, 0x51e14d09, .045,
      new Float32Array(foregroundPositions),
    );
    this.interiorForegroundDust.points.renderOrder = 9;
    this.interiorForegroundDust.points.visible = false;
    this.sdf.add(this.interiorForegroundDust.points);

    // Three small Fourier echoes carry the nine-heart synthesis into the chamber:
    // two off-axis ghosts and one centered behind the escaping point.
    const echoSpecs = [
      { x: -.34, y: .20, z: .72, scale: .12, color: BLUE, phase: .0, base: .20, spin: .05 },
      { x: .33, y: -.18, z: .78, scale: .09, color: GOLD, phase: 2.1, base: .18, spin: -.04 },
      { x: 0, y: 0, z: .92, scale: .13, color: RED, phase: 4.2, base: .32, spin: .03 },
    ];
    echoSpecs.forEach(spec => {
      const points = this.tracePoints.map(p => new THREE.Vector3(p.x * spec.scale, p.y * spec.scale, 0));
      const geometry = new THREE.BufferGeometry().setFromPoints(points);
      const material = new THREE.LineBasicMaterial({
        color: spec.color, transparent: true, opacity: 0, depthWrite: false,
        blending: THREE.AdditiveBlending,
      });
      const line = new THREE.Line(geometry, material);
      line.position.set(spec.x, spec.y, spec.z);
      line.rotation.z = spec.phase;
      line.renderOrder = 10;
      line.visible = false;
      this.sdf.add(line);
      this.interiorEchoes.push({ line, baseOpacity: spec.base, phase: spec.phase, spin: spec.spin });
    });

    this.buildInteriorFragments();
    this.buildConstellation();
    this.buildHeartbeatRings();
    this.buildFieldLegend();

    const sdfScrim = document.createElement('div');
    sdfScrim.className = 's14-sdf-scrim';
    sdfScrim.style.cssText = 'position:absolute;left:0;top:0;width:min(44vw,820px);height:46vh;background:radial-gradient(ellipse 100% 100% at 0% 0%,rgba(5,7,11,.93) 0%,rgba(5,7,11,.70) 42%,rgba(5,7,11,.20) 70%,rgba(5,7,11,0) 88%);opacity:0;visibility:hidden;pointer-events:none';
    this.overlay.append(sdfScrim);
    this.sdfOverlay.push(sdfScrim);
    this.sdfKicker = this.label('L83–85  /  TAUBIN HEART · EXACT IMPLICIT FIELD', .045, .105, 's14-sdf-kicker');
    this.sdfKicker.style.color = RED;
    this.sdfEquation = this.equation(String.raw`F(x,y,z)=\left(x^2+\frac94y^2+z^2-1\right)^3-x^2z^3-\frac9{80}y^2z^3=0`, .045, .155, true, 's14-sdf-equation');
    this.sdfEquation.style.position = 'absolute';
    this.sdfEquation.style.cssText += `;font-size:clamp(10px,1.22vw,25px);color:${IVORY};text-shadow:0 1px 3px #000,0 0 16px #000c`;
    this.sdfTechnique = this.label('EXACT F · 88 STEPS · STAGED GHOST CUTAWAY', .045, .235);
    this.sdfTechnique.style.color = MUTED_TEXT;
    this.sdfTechnique.style.letterSpacing = '.08em';
    this.sdfReadout = this.terminal(['camera / implicit-field probe'], .045, .72, 's14-sdf-readout');
    this.sdfReadout.style.cssText += ';width:min(46vw,500px);font-size:clamp(9px,.7vw,14px);color:#b9c2cf;border-left:1px solid #627fa355;padding-left:10px;line-height:1.45';
    this.sdfStatus = this.label('EXTERIOR / YOU ARE FREE', .955, .72, 's14-sdf-status');
    this.sdfStatus.style.cssText += `;text-align:right;width:min(48vw,520px);transform:translateX(-100%);color:${IVORY};letter-spacing:.08em`;
    this.aftermathLabel = this.label('NINE EQUATIONS. ONE LOVE.', .5, .275, 's14-aftermath');
    this.aftermathLabel.style.cssText += `;width:max-content;text-align:center;transform:translate(-50%,-50%);font-family:"IBM Plex Serif",serif;text-transform:none;letter-spacing:.04em;font-size:clamp(16px,1.7vw,34px);color:${IVORY};text-shadow:0 1px 5px #000,0 0 22px #000;opacity:0;visibility:hidden`;
    this.aftermathSubtitle = this.label('NINE EXACT HEARTS. A CURVE AND A FIELD — DISTINCT REPRESENTATIONS, ONE LOVE.', .5, .322, 's14-aftermath-subtitle');
    this.aftermathSubtitle.style.cssText += `;width:min(90vw,1000px);transform:translateX(-50%);text-align:center;color:#c9d0da;text-shadow:0 1px 4px #000,0 0 16px #000;font-size:clamp(8px,.68vw,14px);letter-spacing:.08em;opacity:0;visibility:hidden`;
    this.aftermathProof = this.terminal([
      '9 / 9 EXACT LOCI   ·   8 / 8 DFT MODES   ·   F = 0',
      'INTERIOR CAMERA F/|∇F| ≤ −0.120   ·   ONE POINT FREE',
    ], .5, .765, 's14-aftermath-proof');
    this.aftermathProof.style.cssText += `;width:min(86vw,760px);transform:translateX(-50%);text-align:center;color:${GOLD};text-shadow:0 1px 4px #000,0 0 16px #000;font-size:clamp(8px,.66vw,13px);background:rgba(5,7,11,.62);border:1px solid #b89a6133;padding:5px 16px;opacity:0;visibility:hidden`;
    this.qedLabel = this.label('Q.E.D.', .5, .705, 's14-qed');
    this.qedLabel.style.cssText += `;width:max-content;transform:translateX(-50%);text-align:center;font-family:"IBM Plex Serif",serif;text-transform:none;font-size:clamp(11px,.92vw,18px);letter-spacing:.34em;color:${GOLD};text-shadow:0 1px 5px #000,0 0 18px #000;opacity:0;visibility:hidden`;
    this.escapeCaption = this.label('ONE POINT / INSIDE F < 0', .5, .805, 's14-escape-caption');
    this.escapeCaption.style.cssText += `;width:max-content;max-width:min(80vw,700px);transform:translateX(-50%);text-align:center;color:${GOLD};font-size:clamp(8.5px,.68vw,13.5px);letter-spacing:.10em;opacity:0;visibility:hidden;text-shadow:0 1px 3px #000,0 0 12px #000;background:#05070bbb;border:1px solid #b89a6144;border-radius:999px;padding:3px 14px`;
    this.escapeTrack = document.createElement('div');
    this.escapeTrack.className = 's14-escape-track';
    this.escapeTrack.style.cssText = 'position:absolute;left:27%;top:84.5%;width:46%;height:2px;background:#627fa333;opacity:0;visibility:hidden;pointer-events:none';
    this.escapeFill = document.createElement('div');
    this.escapeFill.style.cssText = 'position:absolute;inset:0;background:linear-gradient(90deg,#627fa3,#b89a61);transform:scaleX(0);transform-origin:left center';
    this.escapeTrack.append(this.escapeFill);
    this.overlay.append(this.escapeTrack);
    this.sdfOverlay.push(this.sdfKicker, this.sdfEquation, this.sdfTechnique, this.sdfReadout, this.sdfStatus, this.aftermathSubtitle, this.aftermathProof, this.qedLabel, this.escapeCaption);
  }

  private buildInteriorFragments(): void {
    this.answers.forEach((answer, i) => {
      const geometry = answer.curve.geometry.clone();
      const attribute = geometry.getAttribute('position');
      geometry.setDrawRange(0, attribute.count);
      const localZ = attribute.count > 0 ? attribute.getZ(0) : 0;
      if (Math.abs(localZ) > 1e-6) geometry.translate(0, 0, -localZ);
      const scale = .052 + .008 * (i % 3);
      const angle = TAU * i / this.answers.length + .22;
      const z = .56 + (i % 3) * .035;
      const guide = chamberGuideRadius(z, angle);
      if (guide < .06) return;
      const radius = Math.min(.07, guide * .22);
      const baseRotation = (i % 3 - 1) * .07 + .02 * Math.sin(i * 1.7);
      const cosRotation = Math.cos(baseRotation), sinRotation = Math.sin(baseRotation);
      let center: THREE.Vector3 | null = null;
      for (let attempt = 0; attempt < 8; attempt++) {
        const r = radius * (1 - attempt * .09);
        const cx = Math.cos(angle) * r;
        const cy = .72 * Math.sin(angle) * r;
        let safe = true;
        for (let v = 0; v < attribute.count; v++) {
          const vx = attribute.getX(v) * scale, vy = attribute.getY(v) * scale;
          const x = cx + vx * cosRotation - vy * sinRotation;
          const y = cy + vx * sinRotation + vy * cosRotation;
          if (taubinSignedStepAt(x, y, z) > -INTERIOR_FRAGMENT_MIN_STEP) {
            safe = false;
            break;
          }
        }
        if (safe) {
          center = new THREE.Vector3(cx, cy, z);
          break;
        }
      }
      if (!center) return;
      const material = new THREE.LineBasicMaterial({
        color: CARD_COLORS[i], transparent: true, opacity: 0, depthWrite: false,
        blending: THREE.AdditiveBlending,
      });
      const line = answer.curve instanceof THREE.LineSegments
        ? new THREE.LineSegments(geometry, material)
        : new THREE.Line(geometry, material);
      line.position.copy(center);
      line.rotation.z = baseRotation;
      line.scale.setScalar(scale);
      line.renderOrder = 10;
      line.visible = false;
      this.sdf.add(line);
      this.interiorFragments.push({
        line, baseOpacity: .33 + .03 * (i % 3),
        phase: i * .83,
        center: center.clone(),
      });
    });
  }

  private buildConstellation(): void {
    const centers = this.interiorFragments.map(fragment => fragment.center);
    const loop = centers.length > 1 ? [...centers, centers[0]] : [new THREE.Vector3()];
    const geometry = new THREE.BufferGeometry().setFromPoints(loop);
    this.constellation = new THREE.Line(geometry, new THREE.LineBasicMaterial({
      color: GOLD, transparent: true, opacity: 0, depthWrite: false,
      blending: THREE.AdditiveBlending,
    }));
    this.constellation.renderOrder = 10;
    this.constellation.visible = false;
    this.sdf.add(this.constellation);
    const starGeometry = new THREE.BufferGeometry().setFromPoints(centers);
    this.constellationStars = new THREE.Points(starGeometry, new THREE.ShaderMaterial({
      vertexShader: pointVertex, fragmentShader: pointFragment,
      uniforms: {
        uSize: { value: 18 * this.ctx.pixelRatio },
        uColor: { value: new THREE.Color(GOLD).multiplyScalar(1.35) },
        uOpacity: { value: 0 },
      },
      transparent: true, depthWrite: false, depthTest: true, blending: THREE.AdditiveBlending,
    }));
    this.constellationStars.frustumCulled = false;
    this.constellationStars.renderOrder = 10;
    this.constellationStars.visible = false;
    this.sdf.add(this.constellationStars);
  }

  private buildHeartbeatRings(): void {
    const colors = ['#e8c78a', '#d98a8c', '#8fb0d8', '#efd9a8'];
    for (let i = 0; i < HEARTBEAT_RING_COUNT; i++) {
      const color = colors[i % colors.length];
      const material = new THREE.MeshBasicMaterial({
        color, transparent: true, opacity: 0, depthWrite: false, depthTest: true,
        blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
      });
      const mesh = new THREE.Mesh(new THREE.RingGeometry(.985, 1, 128), material);
      mesh.position.set(0, 0, ESCAPE_START_Z);
      mesh.rotation.set(.06 * (i - 1), .04 * (1 - i), 0);
      mesh.renderOrder = 13;
      mesh.visible = false;
      this.sdf.add(mesh);
      this.heartbeatRings.push({ mesh, color: new THREE.Color(color) });
    }
  }

  private buildFieldLegend(): void {
    const container = document.createElement('div');
    container.className = 's14-field-legend';
    container.style.cssText = 'position:absolute;left:4.5%;top:32.5%;width:min(34vw,380px);display:flex;flex-direction:column;gap:4px;pointer-events:none;opacity:0;visibility:hidden;background:linear-gradient(90deg,#05070bbb 0%,#05070b77 68%,#05070b00 100%);padding:8px 14px 8px 0;border-left:1px solid #b89a6155';
    const header = document.createElement('div');
    header.style.cssText = 'display:flex;justify-content:space-between;align-items:baseline;gap:10px;white-space:nowrap';
    const title = document.createElement('span');
    title.textContent = 'SIGNED FIELD / ISO-CONTOURS';
    title.style.cssText = `font-size:clamp(6.5px,.52vw,9.5px);letter-spacing:.14em;color:${GOLD}`;
    const slice = document.createElement('span');
    slice.textContent = `F/|∇F| · z = ${FIELD_CONTOUR_Z.toFixed(3)}`;
    slice.style.cssText = `font-size:clamp(6px,.46vw,8.5px);letter-spacing:.08em;color:${MUTED_TEXT}`;
    header.append(title, slice);
    const rule = document.createElement('div');
    rule.style.cssText = `height:1px;width:100%;background:linear-gradient(90deg,${GOLD}77,${GOLD}11);margin:1px 0 2px`;
    container.append(header, rule);
    const addRow = (swatch: string, text: string, color = MUTED_TEXT) => {
      const row = document.createElement('div');
      row.style.cssText = 'display:flex;align-items:center;gap:8px;white-space:nowrap';
      const chip = document.createElement('span');
      chip.style.cssText = `flex:0 0 20px;height:2px;background:${swatch}`;
      const label = document.createElement('span');
      label.textContent = text;
      label.style.cssText = `font-size:clamp(6.5px,.52vw,9.5px);letter-spacing:.06em;color:${color}`;
      row.append(chip, label);
      container.append(row);
    };
    const isoColors = FIELD_CONTOUR_TARGETS.map((_, i) => new THREE.Color(BLUE)
      .lerp(new THREE.Color(GOLD), i / Math.max(1, FIELD_CONTOUR_TARGETS.length - 1))
      .getStyle());
    FIELD_CONTOUR_TARGETS.forEach((distance, i) => {
      const tier = i === 0 ? 'OUTER ISO' : i === 1 ? 'MID ISO' : 'INNER ISO';
      addRow(`linear-gradient(90deg,${isoColors[i]},${isoColors[i]}44)`, `d = −${Math.abs(distance).toFixed(3)}   ${tier}`);
    });
    addRow('linear-gradient(90deg,#8998ac,#8998ac44)', `CHAMBER / ${this.chamberGuideRings} RINGS + 4 RIBS · ${this.chamberGuideSegments} SEG`);
    addRow('linear-gradient(90deg,#6f8fb8,#6f8fb844)', `HEART LATTICE / ${this.heartWireframeSegments} SEG · dmin ${this.heartWireframeMinStep.toFixed(3)}`);
    this.overlay.append(container);
    this.fieldLegend = container;
    this.sdfOverlay.push(container);
  }

  update(t: number, ctx: SceneContext): void {
    this.ctx = ctx;
    this.sdfMaterial.uniforms.uTime.value = ctx.reducedMotion ? 0 : t;
    this.updateCamera(t, ctx);
    this.updateExam(t, ctx);
    this.updateFourier(t, ctx);
    this.updateSdf(t, ctx);
    this.updateOverlayLayout();
  }

  private setFov(value: number): void {
    if (Math.abs(value - this.fov) < .001) return;
    this.fov = value;
    (this.camera as THREE.PerspectiveCamera).fov = value;
    this.camera.updateProjectionMatrix();
  }

  private fourierCameraPose(t: number, position: THREE.Vector3, target: THREE.Vector3, reducedMotion: boolean): void {
    const q = smoother((t - this.t82) / Math.max(.001, this.t83 - this.t82));
    if (reducedMotion) {
      position.set(0, 0, 4.8);
      target.set(0, 0, 0);
      return;
    }
    const angle = .0622 + .238 * q;
    const radius = 4.83 - .23 * q;
    position.set(
      Math.sin(angle) * radius,
      THREE.MathUtils.lerp(-.10, .02, q) + .055 * Math.sin(Math.PI * q),
      Math.cos(angle) * radius,
    );
    target.set(.055 * Math.sin(Math.PI * q), .015 * Math.sin(Math.PI * q), 0);
  }

  private galleryCameraPose(t: number, ctx: SceneContext): void {
    if (ctx.reducedMotion || !this.galleryStops.length) {
      this.cameraPosition.set(0, 0, 5.25);
      this.cameraTarget.set(0, 0, 0);
      this.setFov(43);
      return;
    }
    const aspect = ctx.width / ctx.height;
    const scale = Math.min(1, aspect / 1.45);
    const widePosition = (target: THREE.Vector3, output: THREE.Vector3, fov: number) => {
      output.set(-.06 + .16 * fov, .08 - .04 * fov, 7.00 - .40 * fov);
      target.set(.02 * fov, 0, .02 * fov);
    };
    const focusPose = (index: number, position: THREE.Vector3, target: THREE.Vector3, time: number) => {
      const answer = this.answers[index];
      target.copy(answer.basePosition).multiplyScalar(scale);
      target.x += .11 * scale;
      target.y += .025 * scale;
      const tanHalfFov = Math.tan(THREE.MathUtils.degToRad(40.8) / 2);
      const halfWidth = 1.02 * scale, halfHeight = .40 * scale;
      const distance = Math.max(
        3.35 * Math.max(.72, Math.sqrt(scale)),
        halfWidth / (tanHalfFov * aspect * .82),
        halfHeight / (tanHalfFov * .82),
      ) + .06 * Math.sin(index * 1.71);
      const side = (index % 2 ? .22 : -.22) * Math.max(.6, scale);
      const lift = .12 * Math.max(.65, scale) + .024 * Math.cos(index * 1.13);
      const drift = .016 * Math.sin(time * .37 + index * 1.3);
      position.set(target.x + side + drift * .7, target.y + lift + drift * .35, target.z + distance);
      target.x += drift * .12;
      target.y += drift * .08;
    };
    widePosition(this.galleryFromTarget, this.galleryFromPosition, 0);
    let fromFov = 43;
    let toFov = 43;
    if (t >= this.galleryStops[this.galleryStops.length - 1].at) {
      widePosition(this.galleryToTarget, this.galleryToPosition, 1);
      this.galleryToPosition.x += .024 * Math.sin(t * .23);
      this.galleryToPosition.y += .012 * Math.sin(t * .19 + 1.1);
      this.cameraPosition.copy(this.galleryToPosition);
      this.cameraTarget.copy(this.galleryToTarget);
      this.setFov(44);
      return;
    }
    let previousAt = this.sectionStart;
    for (const stop of this.galleryStops) {
      if (t <= stop.at) {
        if (stop.answer >= 0) focusPose(stop.answer, this.galleryToPosition, this.galleryToTarget, t);
        else widePosition(this.galleryToTarget, this.galleryToPosition, 1);
        toFov = stop.answer >= 0 ? 40.8 : 44;
        const span = Math.max(.001, stop.at - previousAt);
        const move = this.galleryMoveDuration(span);
        const q = smoother((t - (stop.at - move)) / move);
        this.cameraPosition.lerpVectors(this.galleryFromPosition, this.galleryToPosition, q);
        this.cameraTarget.lerpVectors(this.galleryFromTarget, this.galleryToTarget, q);
        const arc = Math.sin(Math.PI * q) * .035 * Math.min(1, span * 1.5);
        this.cameraPosition.y += arc;
        this.cameraTarget.y += arc * .25;
        this.setFov(THREE.MathUtils.lerp(fromFov, toFov, q));
        return;
      }
      previousAt = stop.at;
      if (stop.answer >= 0) focusPose(stop.answer, this.galleryFromPosition, this.galleryFromTarget, t);
      else widePosition(this.galleryFromTarget, this.galleryFromPosition, 1);
      fromFov = stop.answer >= 0 ? 40.8 : 44;
    }
  }

  private updateCamera(t: number, ctx: SceneContext): void {
    if (t < this.t82) {
      this.camera.up.set(0, 1, 0);
      this.galleryCameraPose(t, ctx);
      this.camera.position.copy(this.cameraPosition);
    } else if (t < this.t83) {
      this.camera.up.set(0, 1, 0);
      const handoff = smoother((t - this.t82) / .42);
      if (!ctx.reducedMotion && handoff < 1) {
        // Blend the completed nine-heart tableau into the first Fourier orbit instead of snapping.
        this.galleryCameraPose(this.t82 - .001, ctx);
        this.galleryFromPosition.copy(this.cameraPosition);
        this.galleryFromTarget.copy(this.cameraTarget);
        const fromFov = this.fov;
        this.fourierCameraPose(t, this.cameraPosition, this.cameraTarget, false);
        this.fieldCandidate.copy(this.cameraPosition);
        this.fieldScratch.copy(this.cameraTarget);
        this.cameraPosition.lerpVectors(this.galleryFromPosition, this.fieldCandidate, handoff);
        this.cameraTarget.lerpVectors(this.galleryFromTarget, this.fieldScratch, handoff);
        const lift = Math.sin(Math.PI * handoff);
        this.cameraPosition.y += lift * .10;
        this.cameraTarget.y += lift * .03;
        this.setFov(THREE.MathUtils.lerp(fromFov, 42, handoff));
      } else {
        this.fourierCameraPose(t, this.cameraPosition, this.cameraTarget, ctx.reducedMotion);
        this.setFov(42);
      }
      this.camera.position.copy(this.cameraPosition);
    } else {
      this.updateSdfCamera(t, ctx);
    }
    this.camera.lookAt(this.cameraTarget);
    this.camera.updateMatrixWorld();
  }

  private setInspectionLightTarget(answerIndex: number, lightScale: number, out: THREE.Vector3): number {
    if (answerIndex < 0) {
      out.set(-1.4, 2.4, 3.2);
      return 2.6;
    }
    const answer = this.answers[answerIndex];
    this.inspectionKey.copy(answer.basePosition).multiplyScalar(lightScale);
    this.inspectionKey.x += .35;
    this.inspectionKey.y += .65;
    this.inspectionKey.z += 1.25;
    // A camera-anchored fill avoids a hot spot on the adjacent card while the
    // rig travels between exhibits; 12% toward the target keeps frontal form.
    out.copy(this.camera.position).lerp(this.inspectionKey, .12);
    return 20;
  }

  private updateInspectionLight(t: number, opacity: number, lightScale: number, ctx: SceneContext): void {
    const stops = this.galleryStops;
    let settled = -1;
    let incoming = -1;
    for (let i = 0; i < stops.length; i++) {
      if (t < stops[i].at) {
        incoming = i;
        break;
      }
      settled = i;
    }
    // The key light settles exactly on each arrival, so its transfer occupies
    // the last moments of the approach instead of switching with the readout.
    const q = incoming >= 0
      ? (ctx.reducedMotion ? 0 : smoother(clamp((t - (stops[incoming].at - INSPECTION_GLIDE)) / INSPECTION_GLIDE)))
      : 1;
    const fromAnswer = settled >= 0 ? stops[settled].answer : -1;
    const toAnswer = incoming >= 0 ? stops[incoming].answer : fromAnswer;
    const fromIntensity = this.setInspectionLightTarget(fromAnswer, lightScale, this.inspectionFrom);
    const toIntensity = this.setInspectionLightTarget(toAnswer, lightScale, this.inspectionTo);
    this.inspectionLight.position.lerpVectors(this.inspectionFrom, this.inspectionTo, q);
    const transfer = q > 0 && q < 1 ? Math.sin(Math.PI * q) : 0;
    // The brief key lift carries the eye across the cut; it decays to the
    // settled exhibit intensity before the frame is held for reading.
    this.inspectionLight.intensity = opacity * (THREE.MathUtils.lerp(fromIntensity, toIntensity, q) + 2.2 * transfer);

    this.inspectionRake.intensity = 0;
    if (!ctx.reducedMotion && incoming >= 0 && toAnswer >= 0 && transfer > .001) {
      const answer = this.answers[toAnswer];
      // Sweep just in front of the incoming plate, from one edge to the other,
      // so the relief and bevel catch a short raking highlight as it lands.
      const edge = THREE.MathUtils.lerp(-.86, .86, q);
      this.inspectionRakeLocal.set(edge * lightScale, .46 * lightScale, .46 * lightScale);
      this.inspectionRakeLocal.applyEuler(answer.baseRotation);
      this.inspectionRake.position.copy(answer.basePosition).multiplyScalar(lightScale).add(this.inspectionRakeLocal);
      this.inspectionRake.intensity = opacity * .8 * transfer;
    }
  }

  private updateExam(t: number, ctx: SceneContext): void {
    const active = t < this.t83;
    const opacity = active ? smooth((t - this.sectionStart) / .38) * (1 - smooth((t - (this.t82 - .02)) / .12)) : 0;
    this.exam.visible = opacity > .001;
    if (!this.exam.visible) {
      this.setOverlayOpacity(this.examOverlay, 0);
      this.applyFade(this.examFadeMaterials, 0);
      this.inspectionLight.intensity = 0;
      this.inspectionRake.intensity = 0;
      this.inspectedAnswer = -2;
      this.answered = -1;
      this.answeredElement.textContent = 'RESOLVED  0 / 9';
      this.answers.forEach(answer => {
        answer.root.visible = false;
        (answer.curve.material as THREE.LineBasicMaterial).opacity = 0;
        answer.relief.count = 0;
        answer.relief.material.opacity = 0;
        answer.annotation.material.opacity = 0;
        (answer.afterimage.material as THREE.LineBasicMaterial).opacity = 0;
        answer.note.material.opacity = 0;
        answer.notePin.material.opacity = 0;
        answer.plaque.material.opacity = 0;
        answer.plaqueLeader.material.opacity = 0;
        answer.check.material.opacity = 0;
      });
      if (this.examPencil.parent !== this.exam) this.exam.add(this.examPencil);
      if (this.examTraceTip.parent !== this.exam) this.exam.add(this.examTraceTip);
      this.examPencil.visible = false;
      this.examTraceTip.visible = false;
      this.galleryDust.update(t, ctx.pixelRatio, ctx.reducedMotion, 0);
      this.galleryGoldDust.update(t, ctx.pixelRatio, ctx.reducedMotion, 0);
      return;
    }
    const motion = ctx.reducedMotion ? 0 : 1;
    this.inspectedAnswer = -2;
    let previousAt = this.sectionStart;
    let previousAnswer = -2;
    for (const stop of this.galleryStops) {
      if (t < stop.at) {
        const move = this.galleryMoveDuration(stop.at - previousAt);
        // Switch the readout only once the camera is closer to the incoming
        // exhibit than to the one it is leaving.
        this.inspectedAnswer = t >= stop.at - move * .45 ? stop.answer : previousAnswer;
        break;
      }
      previousAt = stop.at;
      previousAnswer = stop.answer;
      this.inspectedAnswer = stop.answer;
    }
    const departure = smooth((t - this.t82) / .34);
    this.exam.position.z = -.72 * departure;
    this.exam.rotation.y = -.065 * departure;
    this.exam.rotation.x = .025 * departure;
    this.exam.scale.setScalar(Math.min(1, ctx.width / ctx.height / 1.45));
    this.exam.updateMatrix();
    this.applyFade(this.examFadeMaterials, opacity);
    this.galleryDust.update(t, ctx.pixelRatio, ctx.reducedMotion, opacity * .34);
    this.galleryGoldDust.update(t, ctx.pixelRatio, ctx.reducedMotion, opacity * .22);
    this.examTraceTip.material.uniforms.uOpacity.value = opacity;

    let answered = 0;
    let pencilIndex = -1;
    let pencilColor = RED;
    this.answers.forEach((answer, i) => {
      const local = clamp((t - answer.revealAt) / .34);
      const drawLocal = clamp((t - (answer.revealAt - CARD_DRAW_LEAD)) / .34);
      const draw = smooth(drawLocal);
      const started = t >= answer.revealAt - CARD_DRAW_LEAD;
      const arrival = started ? smooth(drawLocal / .20) : 0;
      answer.root.visible = started && arrival > .001;
      answer.root.position.copy(answer.basePosition);
      answer.root.position.y += .022 * Math.sin(t * .43 + i * 1.7) * motion;
      answer.root.position.z += .018 * Math.cos(t * .31 + i * 1.3) * motion;
      answer.root.rotation.set(
        answer.baseRotation.x + .012 * Math.sin(t * .27 + i) * motion,
        answer.baseRotation.y + .016 * Math.cos(t * .23 + i * .7) * motion,
        answer.baseRotation.z + .008 * Math.sin(t * .19 + i * 1.1) * motion,
      );
      const drawn = answer.curve instanceof THREE.LineSegments
        ? Math.floor(answer.vertices * draw / 2) * 2
        : Math.floor(answer.vertices * draw);
      const cardFocused = this.inspectedAnswer < 0 || this.inspectedAnswer === i;
      answer.plate.material.color.set(cardFocused ? (i % 2 ? '#1a2230' : '#151c28') : '#05070c');
      answer.plate.material.emissiveIntensity = cardFocused ? .82 : .04;
      answer.plate.material.roughness = cardFocused ? .52 : .92;
      answer.plate.material.metalness = cardFocused ? .15 : .02;
      answer.plate.material.clearcoat = cardFocused ? .10 : 0;
      answer.halo.material.opacity = opacity * (cardFocused ? .30 : .04);
      answer.accessionPlate.visible = cardFocused;
      answer.accessionEdge.visible = cardFocused;
      answer.curve.geometry.setDrawRange(0, Math.max(0, drawn));
      (answer.curve.material as THREE.LineBasicMaterial).opacity = answer.baseOpacity * opacity * draw * (cardFocused ? 1 : .20);
      answer.relief.count = Math.min(answer.reliefSegments, Math.floor(answer.reliefSegments * draw));
      answer.relief.material.opacity = .94 * opacity * smooth(drawLocal * 2.4) * (cardFocused ? 1 : .26);
      const accent = smooth((drawLocal - .12) / .22) * (1 - .55 * smooth((drawLocal - .72) / .28));
      answer.annotation.visible = drawLocal > .12;
      answer.annotation.material.opacity = opacity * .52 * accent * (cardFocused ? 1 : .20);
      const plaqueReveal = smooth((drawLocal - .34) / .30);
      answer.plaque.visible = plaqueReveal > .001;
      answer.plaque.material.opacity = opacity * plaqueReveal * (cardFocused ? 1 : 0);
      // A focused accession tag must survive a nearer neighboring card; only the
      // active tag floats above geometry, so inactive plaques cannot mask it.
      answer.plaque.material.depthTest = this.inspectedAnswer !== i;
      answer.plaqueLeader.visible = plaqueReveal > .001;
      answer.plaqueLeader.material.opacity = opacity * plaqueReveal * (cardFocused ? .60 : 0);
      const labelVisible = cardFocused;
      const textOpacity = opacity * smooth(drawLocal * 2.5) * (labelVisible ? 1 : .14);
      const numberOpacity = textOpacity * (this.inspectedAnswer < 0 ? .72 : labelVisible ? 1 : .35);
      const noteReveal = smooth((drawLocal - .40) / .26);
      const noteVisible = this.inspectedAnswer < 0 ? .55 : this.inspectedAnswer === i ? .82 : 0;
      answer.note.material.opacity = opacity * noteReveal * noteVisible;
      answer.notePin.material.opacity = opacity * noteReveal * noteVisible * .9;
      (answer.afterimage.material as THREE.LineBasicMaterial).opacity = opacity * smooth(drawLocal * 2.2) * (labelVisible ? .22 : .05);
      answer.equation.style.opacity = String(textOpacity);
      answer.number.style.opacity = String(numberOpacity);
      answer.equation.style.visibility = textOpacity > .001 ? 'visible' : 'hidden';
      answer.number.style.visibility = numberOpacity > .001 ? 'visible' : 'hidden';
      const checkAt = this.checkStart + i * .065;
      const checked = t >= checkAt;
      const mark = checked ? (ctx.reducedMotion ? 1 : .78 + .22 * Math.exp(-(t - checkAt) * 5)) : 0;
      answer.check.material.opacity = opacity * mark * (cardFocused ? 1 : .35);
      const activePulse = !ctx.reducedMotion && t >= answer.revealAt - CARD_DRAW_LEAD && t < answer.revealAt + .34
        ? 1 + .018 * Math.sin(draw * Math.PI)
        : 1;
      answer.root.scale.setScalar((.96 + .04 * arrival) * activePulse);
      if (drawLocal > 0 && drawLocal < 1 && drawn > 0 && (pencilIndex < 0 || answer.revealAt >= this.answers[pencilIndex].revealAt)) {
        const curvePositions = answer.curve.geometry.getAttribute('position');
        const head = Math.min(curvePositions.count - 1, drawn - 1);
        this.examTracePosition.fromBufferAttribute(curvePositions, head);
        this.examTracePrevious.fromBufferAttribute(curvePositions, Math.max(0, head - 1));
        this.examTracePrevious.sub(this.examTracePosition);
        pencilIndex = i;
        pencilColor = CARD_COLORS[i];
      }
      if (local >= .98) answered++;
    });
    const pencilAnswer = pencilIndex >= 0 ? this.answers[pencilIndex] : null;
    const pencilVisible = pencilAnswer !== null && !ctx.reducedMotion;
    this.examPencil.visible = pencilVisible;
    this.examTraceTip.visible = pencilVisible;
    if (pencilVisible && pencilAnswer) {
      if (this.examPencil.parent !== pencilAnswer.curveRoot) pencilAnswer.curveRoot.add(this.examPencil);
      if (this.examTraceTip.parent !== pencilAnswer.curveRoot) pencilAnswer.curveRoot.add(this.examTraceTip);
      const tangentLength = this.examTracePrevious.length();
      this.examPencil.position.set(this.examTracePosition.x, this.examTracePosition.y, .060);
      this.examPencil.rotation.set(0, .12, tangentLength > 1e-6
        ? Math.atan2(this.examTracePrevious.y, this.examTracePrevious.x)
        : 0);
      const tipPositions = this.examTraceTip.geometry.getAttribute('position') as THREE.BufferAttribute;
      tipPositions.setXYZ(0, this.examTracePosition.x, this.examTracePosition.y, .075);
      tipPositions.needsUpdate = true;
      this.examTraceTip.material.uniforms.uColor.value.set(pencilColor).multiplyScalar(1.35);
    }
    const inspected = this.inspectedAnswer;
    this.galleryIndex.style.opacity = String(opacity * .96);
    this.galleryIndex.style.visibility = opacity > .001 ? 'visible' : 'hidden';
    this.galleryIndexActive.textContent = inspected >= 0
      ? `EXHIBIT ${String(inspected + 1).padStart(2, '0')} / 09 · ${this.answers[inspected].name}`
      : inspected === -1 ? 'ATLAS COMPLETE · 09 / 09' : 'GALLERY / ESTABLISHING VIEW';
    this.galleryIndexActive.style.color = inspected >= 0
      ? CARD_COLORS[inspected] : inspected === -1 ? GOLD : MUTED_TEXT;
    this.answers.forEach((_, i) => {
      const isActive = i === inspected;
      const isChecked = t >= this.checkStart + i * .065;
      const isDrawn = i < answered;
      const accent = CARD_COLORS[i];
      this.galleryIndexNumbers[i].textContent = isChecked ? '✓' : String(i + 1).padStart(2, '0');
      this.galleryIndexNumbers[i].style.color = isActive ? accent : isChecked ? GOLD : isDrawn ? '#c9c1ae' : '#8b98a9';
      this.galleryIndexNames[i].style.color = isActive ? IVORY : isChecked ? '#d8cfb8' : isDrawn ? '#c9c1ae' : '#aeb9c7';
      this.galleryIndexBars[i].style.background = isActive ? accent : isChecked ? `${GOLD}cc` : isDrawn ? `${GOLD}66` : '#2a3444';
      this.galleryIndexItems[i].style.opacity = isActive ? '1' : isDrawn ? '.9' : '.78';
    });
    if (inspected >= 0) {
      const answer = this.answers[inspected];
      this.inspectionReadout.textContent = [
        `EXHIBIT ${String(inspected + 1).padStart(2, '0')} / ${answer.name}`,
        answer.family,
        answer.fact,
        `${answer.reliefSegments} RELIEF SEGMENTS · ${answer.vertices} VERTICES`,
      ].join('\n');
    } else {
      this.inspectionReadout.textContent = inspected === -1
        ? 'ATLAS COMPLETE / NINE EXACT LOCI\nCAMERA RETURN / FOURIER SYNTHESIS'
        : 'GALLERY / NINE-HEART ATLAS\nRELIEF under raking light';
    }
    const lightScale = Math.min(1, ctx.width / ctx.height / 1.45);
    this.updateInspectionLight(t, opacity, lightScale, ctx);
    if (answered !== this.answered) {
      this.answered = answered;
      this.answeredElement.textContent = `RESOLVED  ${answered} / 9`;
      this.answeredElement.style.color = answered >= 9 ? GOLD : IVORY;
    }
    this.examChromeOverlay.forEach(el => {
      el.style.opacity = String(opacity);
      el.style.visibility = opacity > .001 ? 'visible' : 'hidden';
    });
    // The close-up camera and the atlas both put plates where the header sits.
    // Retire the header once the first card starts inscribing; the gallery index
    // and exhibit readout carry the context for the rest of the sequence.
    const headerHide = smooth((t - (this.galleryRevealTimes[0] - .14)) / .22);
    const headerOpacity = opacity * (1 - headerHide);
    this.galleryHeaderOverlay.forEach(el => {
      el.style.opacity = String(headerOpacity);
      el.style.visibility = headerOpacity > .001 ? 'visible' : 'hidden';
    });
  }

  private updateFourier(t: number, ctx: SceneContext): void {
    const fadeIn = smooth((t - this.t82) / .24);
    // The Fourier synthesis fades just before the Taubin cut so the heart's
    // first frame is clean; only the label set swaps at the boundary.
    const overlayFadeOut = 1 - smooth((t - (this.t83 - .18)) / .18);
    const opacity = fadeIn * (1 - smooth((t - (this.t83 - .14)) / .14));
    const overlayOpacity = fadeIn * overlayFadeOut;
    this.fourier.visible = opacity > .001;
    this.setOverlayOpacity(this.fourierOverlay, overlayOpacity);
    if (!this.fourier.visible) {
      this.applyFade(this.fourierFadeMaterials, 0);
      this.fourierPartialCount = -1;
      this.fourierPartialGhostCount = -1;
      this.fourierPartial.geometry.setDrawRange(0, 0);
      this.fourierPartialGhost.geometry.setDrawRange(0, 0);
      this.traceGeometry.setDrawRange(0, 0);
      this.fourierAfterglow.visible = false;
      this.fourierAfterglow.geometry.setDrawRange(0, 0);
      this.fourierAfterglowEcho.visible = false;
      this.fourierTrailTubes.count = 0;
      this.handoffPackets.count = 0;
      this.handoffRays.material.opacity = 0;
      this.hitRing.visible = false;
      this.hitRing.material.opacity = 0;
      this.epicyclePoint.material.uniforms.uOpacity.value = 0;
      this.fourierJoints.material.uniforms.uOpacity.value = 0;
      this.fourier.position.copy(this.fourierBasePosition);
      this.fourier.rotation.set(0, 0, 0);
      this.fourier.scale.setScalar(1);
      this.fourierDust.update(t, ctx.pixelRatio, ctx.reducedMotion, 0);
      return;
    }

    const progress = ctx.reducedMotion ? 1 : smooth((t - this.t82) / this.fourierDuration);
    const tau = progress * TAU;
    const activeHarmonic = ctx.reducedMotion
      ? this.coefficients.length - 1
      : Math.min(this.coefficients.length - 1, Math.floor(progress * this.coefficients.length));
    if (activeHarmonic !== this.fourierPartialCount) {
      this.fourierPartialCount = activeHarmonic;
      const attribute = this.fourierPartial.geometry.getAttribute('position') as THREE.BufferAttribute;
      for (let i = 0; i < attribute.count; i++) {
        const p = evaluateFourier(this.coefficients, TAU * i / (attribute.count - 1), activeHarmonic + 1);
        attribute.setXYZ(i, p.x, p.y, FOURIER_PLANE_Z);
      }
      attribute.needsUpdate = true;
      this.fourierPartial.geometry.setDrawRange(0, attribute.count);
    }
    const ghostModes = Math.max(0, activeHarmonic);
    if (ghostModes !== this.fourierPartialGhostCount) {
      this.fourierPartialGhostCount = ghostModes;
      const ghostAttribute = this.fourierPartialGhost.geometry.getAttribute('position') as THREE.BufferAttribute;
      for (let i = 0; i < ghostAttribute.count; i++) {
        const p = evaluateFourier(this.coefficients, TAU * i / (ghostAttribute.count - 1), ghostModes);
        ghostAttribute.setXYZ(i, p.x, p.y, FOURIER_PLANE_Z);
      }
      ghostAttribute.needsUpdate = true;
      this.fourierPartialGhost.geometry.setDrawRange(0, ghostModes > 0 ? ghostAttribute.count : 0);
    }
    const circleSegments = 96;
    let centerX = 0, centerY = 0;
    const jointPositions = this.fourierJoints.geometry.getAttribute('position') as THREE.BufferAttribute;
    this.coefficients.forEach((c, i) => {
      const angle = c.k * tau;
      const endX = centerX + c.re * Math.cos(angle) - c.im * Math.sin(angle);
      const endY = centerY + c.re * Math.sin(angle) + c.im * Math.cos(angle);
      jointPositions.setXYZ(i, centerX, centerY, FOURIER_PLANE_Z);
      const circleOffset = i * circleSegments * 6;
      for (let s = 0; s < circleSegments; s++) {
        const a0 = TAU * s / circleSegments, a1 = TAU * (s + 1) / circleSegments;
        this.epicyclePositions[circleOffset + s * 6] = centerX + c.amp * Math.cos(a0);
        this.epicyclePositions[circleOffset + s * 6 + 1] = centerY + c.amp * Math.sin(a0);
        this.epicyclePositions[circleOffset + s * 6 + 2] = FOURIER_PLANE_Z;
        this.epicyclePositions[circleOffset + s * 6 + 3] = centerX + c.amp * Math.cos(a1);
        this.epicyclePositions[circleOffset + s * 6 + 4] = centerY + c.amp * Math.sin(a1);
        this.epicyclePositions[circleOffset + s * 6 + 5] = FOURIER_PLANE_Z;
      }
      this.connectorPositions.set([centerX, centerY, FOURIER_PLANE_Z, endX, endY, FOURIER_PLANE_Z], i * 6);
      this.instanceDummy.position.set(centerX, centerY, FOURIER_PLANE_Z);
      this.instanceDummy.rotation.set(0, 0, 0);
      this.instanceDummy.scale.setScalar(Math.max(.001, c.amp));
      this.instanceDummy.updateMatrix();
      this.fourierRings.setMatrixAt(i, this.instanceDummy.matrix);
      const ringBrightness = i === activeHarmonic ? 1.35 : .38 + .40 * Math.sqrt(c.amp / this.coefficients[0].amp);
      this.instanceColor.copy(this.fourierPalette[i % this.fourierPalette.length]).multiplyScalar(ringBrightness);
      this.fourierRings.setColorAt(i, this.instanceColor);
      centerX = endX; centerY = endY;
    });
    this.epicycleGeometry.attributes.position.needsUpdate = true;
    this.connectorGeometry.attributes.position.needsUpdate = true;
    jointPositions.needsUpdate = true;
    this.fourierJoints.material.uniforms.uOpacity.value = opacity * .78;
    this.fourierRings.instanceMatrix.needsUpdate = true;
    if (this.fourierRings.instanceColor) this.fourierRings.instanceColor.needsUpdate = true;
    this.coefficients.forEach((c, i) => {
      const barBrightness = i === activeHarmonic ? 1.45 : .52 + .30 * Math.sqrt(c.amp / this.coefficients[0].amp);
      this.instanceColor.copy(this.fourierPalette[i % this.fourierPalette.length]).multiplyScalar(barBrightness);
      this.fourierBars.setColorAt(i, this.instanceColor);
    });
    if (this.fourierBars.instanceColor) this.fourierBars.instanceColor.needsUpdate = true;
    this.fourierLedgerRows.forEach((row, i) => {
      row.style.color = i === activeHarmonic ? IVORY : this.fourierLedgerColors[i];
      row.style.textShadow = i === activeHarmonic
        ? `0 0 ${(9 + 4 * Math.sin(t * 5.2)).toFixed(1)}px rgba(184,154,97,.55)`
        : 'none';
    });
    const traceHead = Math.floor(progress * (this.traceCount - 1));
    this.traceGeometry.setDrawRange(0, Math.max(2, traceHead + 1));
    const afterglowSegments = ctx.reducedMotion ? 0 : Math.min(FOURIER_TRAIL_SEGMENTS, traceHead);
    this.fourierAfterglow.visible = afterglowSegments > 0;
    this.fourierAfterglow.geometry.setDrawRange(0, afterglowSegments * 2);
    this.fourierAfterglowEcho.visible = afterglowSegments > 0;
    this.fourierAfterglowEcho.material.opacity = .26 * opacity;
    if (afterglowSegments > 0) {
      const positions = this.fourierAfterglow.geometry.getAttribute('position') as THREE.BufferAttribute;
      const colors = this.fourierAfterglow.geometry.getAttribute('color') as THREE.BufferAttribute;
      this.fourierTrailTubes.count = afterglowSegments;
      for (let s = 0; s < afterglowSegments; s++) {
        const a = this.tracePoints[traceHead - afterglowSegments + s];
        const b = this.tracePoints[traceHead - afterglowSegments + s + 1];
        const brightness = Math.pow((s + 1) / afterglowSegments, 1.8);
        positions.setXYZ(s * 2, a.x, a.y, a.z + .018);
        positions.setXYZ(s * 2 + 1, b.x, b.y, b.z + .018);
        colors.setXYZ(s * 2, this.fourierAfterglowColor.r * brightness, this.fourierAfterglowColor.g * brightness, this.fourierAfterglowColor.b * brightness);
        colors.setXYZ(s * 2 + 1, this.fourierAfterglowColor.r * brightness, this.fourierAfterglowColor.g * brightness, this.fourierAfterglowColor.b * brightness);
        this.instanceDirection.set(b.x - a.x, b.y - a.y, b.z - a.z);
        const length = this.instanceDirection.length();
        this.instanceDummy.position.set((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2 + .018);
        this.instanceDummy.quaternion.setFromUnitVectors(this.instanceUp, length > 1e-8 ? this.instanceDirection.multiplyScalar(1 / length) : this.instanceUp);
        this.instanceDummy.scale.set(1, length, 1);
        this.instanceDummy.updateMatrix();
        this.fourierTrailTubes.setMatrixAt(s, this.instanceDummy.matrix);
      }
      positions.needsUpdate = true;
      colors.needsUpdate = true;
      this.fourierTrailTubes.instanceMatrix.needsUpdate = true;
    } else {
      this.fourierTrailTubes.count = 0;
    }
    const pointPositions = this.epicyclePoint.geometry.getAttribute('position') as THREE.BufferAttribute;
    pointPositions.setXYZ(0, centerX, centerY, FOURIER_PLANE_Z); pointPositions.needsUpdate = true;

    const handoff = smoother((t - (this.t83 - .14)) / .14);
    const packetVisible = !ctx.reducedMotion && t >= this.t83 - .14 && t < this.t83;
    this.handoffPackets.count = packetVisible ? this.taubinProbes.length : 0;
    if (packetVisible) {
      this.taubinProbes.forEach((probe, i) => {
        const origin = this.handoffOrigins[i];
        this.instanceDummy.position.lerpVectors(origin, probe, handoff);
        this.instanceDummy.position.z += .16 * Math.sin(Math.PI * handoff) + i * .006;
        this.instanceDummy.rotation.set(handoff * 4 + i, handoff * 3 - i, handoff * 2);
        this.instanceDummy.scale.setScalar(.65 + .55 * Math.sin(Math.PI * handoff));
        this.instanceDummy.updateMatrix();
        this.handoffPackets.setMatrixAt(i, this.instanceDummy.matrix);
      });
      this.handoffPackets.instanceMatrix.needsUpdate = true;
    }
    this.handoffRays.material.opacity = ctx.reducedMotion ? 0 : opacity * handoff * .42;
    this.fourierHandoffLabel.style.opacity = String(overlayOpacity);
    this.fourierHandoffLabel.style.visibility = overlayOpacity > .001 ? 'visible' : 'hidden';

    const hitAge = t - this.fourierHit;
    const ringStrength = hitAge < 0 ? 0 : ctx.reducedMotion ? .55 : Math.exp(-hitAge * 2.7);
    this.hitRing.visible = ringStrength > .008;
    this.hitRing.position.set(centerX, centerY, FOURIER_PLANE_Z + .055);
    this.hitRing.rotation.set(ctx.reducedMotion ? 0 : .08 * Math.sin(tau), ctx.reducedMotion ? 0 : -.10 * Math.cos(tau), 0);
    this.hitRing.scale.setScalar(ctx.reducedMotion ? .16 : .08 + .22 * (1 - ringStrength));
    this.hitRing.material.opacity = opacity * ringStrength * .8;
    const handoffScale = 1 - .38 * handoff;
    this.fourier.scale.setScalar((.95 + .05 * opacity) * Math.min(1, ctx.width / ctx.height / 1.25) * handoffScale);
    this.fourier.position.copy(this.fourierBasePosition).multiplyScalar(1 - handoff);
    this.fourier.position.z = .18 * handoff;
    this.fourier.rotation.set(
      ctx.reducedMotion ? 0 : (.025 * Math.cos((t - this.t82) * .37)) * (1 - handoff),
      ctx.reducedMotion ? 0 : (.035 * Math.sin((t - this.t82) * .29)) * (1 - handoff),
      ctx.reducedMotion ? 0 : (.012 * Math.sin((t - this.t82) * .45)) * (1 - handoff),
    );
    this.applyFade(this.fourierFadeMaterials, opacity);
    this.fourierDust.update(t, ctx.pixelRatio, ctx.reducedMotion, opacity * .30);
    this.epicyclePoint.material.uniforms.uOpacity.value = opacity;

    const activeCoefficient = this.coefficients[activeHarmonic];
    this.fourierRosetteDials.forEach((dial, i) => {
      const isActive = i === activeHarmonic;
      const color = isActive ? IVORY : `#${this.fourierPalette[i % this.fourierPalette.length].getHexString()}`;
      const needle = this.fourierRosetteNeedles[i];
      const pulse = ctx.reducedMotion ? .6 : .5 + .5 * Math.sin(t * 5.2 + i * .7);
      dial.style.borderColor = isActive ? IVORY : '#627fa366';
      dial.style.opacity = isActive ? '1' : '.75';
      dial.style.boxShadow = isActive ? `0 0 ${(9 + 6 * pulse).toFixed(1)}px rgba(184,154,97,${(.28 + .28 * pulse).toFixed(2)})` : 'none';
      needle.style.background = color;
      needle.style.color = color;
      needle.style.height = isActive ? '2px' : '1px';
      this.fourierRosetteLabels[i].style.color = isActive ? IVORY : MUTED_TEXT;
    });
    const amplitudeRatio = Math.sqrt(activeCoefficient.amp / this.coefficients[0].amp);
    this.fourierRosetteMeter.style.width = `${(amplitudeRatio * 100).toFixed(1)}%`;
    this.fourierRosetteMeter.style.opacity = String(.72 + .28 * (ctx.reducedMotion ? .5 : .5 + .5 * Math.sin(t * 5.2)));
    this.fourierRosetteReadout.textContent = `k ${activeCoefficient.k >= 0 ? '+' : ''}${activeCoefficient.k} · |c| ${activeCoefficient.amp.toFixed(4)} · φ ${Math.atan2(activeCoefficient.im, activeCoefficient.re).toFixed(3)}`;
    this.fourierReadout.textContent = [
      `N = 256   bins = ${this.dftBinCount}   nonzero = ${this.coefficients.length}   k = ±1…±4`,
      `τ = ${tau.toFixed(4)} rad   inspect k = ${activeCoefficient.k >= 0 ? '+' : ''}${activeCoefficient.k}`,
      `p_xy(τ) = (${centerX.toFixed(4)}, ${centerY.toFixed(4)})   plane z = ${FOURIER_PLANE_Z.toFixed(3)}`,
      `amplitude-ranked partial ${activeHarmonic + 1}/8 εmax = ${this.fourierPartialErrors[activeHarmonic].toExponential(2)}`,
      `full reconstruction εmax = ${this.fourierError.toExponential(2)}`,
    ].join('\n');
  }

  private entryPointAt(progress: number, target: THREE.Vector3): THREE.Vector3 {
    const q = smooth(progress);
    return target.set(
      EXTERIOR_ANCHOR.x * (1 - q) + .018 * Math.sin(Math.PI * q),
      0,
      THREE.MathUtils.lerp(EXTERIOR_ANCHOR.z, INTERIOR_ANCHOR.z, q),
    );
  }

  private findEntryCrossingTime(): number {
    let lo = 0, hi = 1;
    for (let i = 0; i < 28; i++) {
      const mid = .5 * (lo + hi);
      this.entryPointAt(mid, this.fieldScratch);
      if (taubin(this.fieldScratch) < 0) hi = mid;
      else lo = mid;
    }
    this.entryCrossingProgress = .5 * (lo + hi);
    return this.entryStart + this.entryCrossingProgress * (this.entryEnd - this.entryStart);
  }

  private enforceExteriorMargin(position: THREE.Vector3): void {
    if (taubinSignedStep(position) >= EXTERIOR_SIGNED_MARGIN) return;
    this.fieldCandidate.copy(position);
    let lo = 0, hi = 1;
    for (let i = 0; i < 16; i++) {
      const mid = .5 * (lo + hi);
      this.fieldScratch.copy(EXTERIOR_ANCHOR).lerp(this.fieldCandidate, mid);
      if (taubinSignedStep(this.fieldScratch) >= EXTERIOR_SIGNED_MARGIN) lo = mid;
      else hi = mid;
    }
    position.copy(EXTERIOR_ANCHOR).lerp(this.fieldCandidate, lo);
  }

  private enforceInteriorMargin(position: THREE.Vector3): void {
    if (taubinSignedStep(position) <= -INTERIOR_SIGNED_MARGIN) return;
    this.fieldCandidate.copy(position);
    let lo = 0, hi = 1;
    for (let i = 0; i < 16; i++) {
      const mid = .5 * (lo + hi);
      this.fieldScratch.copy(INTERIOR_ANCHOR).lerp(this.fieldCandidate, mid);
      if (taubinSignedStep(this.fieldScratch) <= -INTERIOR_SIGNED_MARGIN) lo = mid;
      else hi = mid;
    }
    position.copy(INTERIOR_ANCHOR).lerp(this.fieldCandidate, lo);
  }

  private updateSdfCamera(t: number, ctx: SceneContext): void {
    const motion = ctx.reducedMotion ? 0 : 1;
    const fullBlackAt = this.entryCrossingTime - ENTRY_MASK_BLACK;
    const revealAt = this.entryCrossingTime + ENTRY_MASK_BLACK;
    this.camera.up.set(0, 1, 0);
    // z is the Taubin heart's vertical axis: viewing along +y, with z up,
    // exposes both lobes and the point instead of the cleft head-on.
    const heroX = this.heartHeroPosition.x + .030 * Math.sin(t * .21) * motion
      + .018 * Math.sin(t * .61 + .2) * motion;
    const heroY = this.heartHeroPosition.y + .018 * Math.sin(t * .17 + 1.1) * motion
      + .026 * Math.sin(t * .86) * motion;
    const heroZ = this.heartHeroPosition.z + .022 * Math.cos(t * .19 + .4) * motion
      + .016 * Math.cos(t * .73 + .9) * motion;

    if (t < this.entryStart) {
      // The phase boundary is a deliberate cut from the Fourier plane to the
      // hero view; the heart is already legible on its first frame.
      this.cameraPosition.set(heroX, heroY, heroZ);
      this.enforceExteriorMargin(this.cameraPosition);
      this.cameraTarget.copy(this.heartHeroTarget);
      this.camera.up.set(0, 0, 1);
      this.setFov(40.5 + .35 * Math.sin(t * 1.15) * motion);
    } else if (t < fullBlackAt) {
      // Every visible exterior frame is held outside d = +0.14 while the rig
      // closes in on the shell.
      const q = smoother((t - this.entryStart) / Math.max(.001, fullBlackAt - this.entryStart));
      this.fieldCandidate.set(heroX, heroY + .02 * Math.sin(t * .31 + 1.7) * motion, heroZ);
      this.cameraPosition.lerpVectors(this.fieldCandidate, this.heartNearPosition, q);
      this.enforceExteriorMargin(this.cameraPosition);
      this.cameraTarget.lerpVectors(this.heartHeroTarget, this.heartNearTarget, q);
      this.camera.up.set(0, 0, 1);
      this.setFov(THREE.MathUtils.lerp(40.5, 42, q));
    } else if (t < this.entryCrossingTime) {
      // Full black: hold the verified exterior margin, then cut to the interior
      // rig at the crossing. No visible or sampled frame enters the safety band.
      this.cameraPosition.copy(this.heartNearPosition);
      this.enforceExteriorMargin(this.cameraPosition);
      this.cameraTarget.copy(this.heartNearTarget);
      this.camera.up.set(0, 0, 1);
      this.setFov(42);
    } else if (t < revealAt) {
      // Snap to the interior rig at the crossing while uBlackout is exactly one.
      const q = smoother((t - this.entryCrossingTime) / ENTRY_MASK_BLACK);
      this.cameraPosition.copy(INTERIOR_ANCHOR);
      this.cameraPosition.x += .004 * q * motion;
      this.cameraPosition.z += .003 * q * motion;
      this.enforceInteriorMargin(this.cameraPosition);
      this.cameraTarget.copy(INTERIOR_LOOK_AT);
      this.camera.up.set(0, 1, 0);
      this.setFov(46);
    } else {
      // A slow anchored breath on all three axes plus a gentle focal-length
      // swell. The forward aperture and escape path stay fixed in world space.
      const voyage = Math.max(0, t - this.entryEnd);
      const breathFade = 1 - .35 * smoother((t - (this.sectionEnd - .55)) / .55);
      this.cameraPosition.set(
        INTERIOR_ANCHOR.x + (.040 * Math.sin(voyage * .31) + .012 * Math.sin(voyage * .83 + .7)) * motion * breathFade,
        INTERIOR_ANCHOR.y + (.026 * Math.sin(voyage * .47 + .4) + .008 * Math.cos(voyage * .19)) * motion * breathFade,
        INTERIOR_ANCHOR.z + .010 * Math.cos(voyage * .37) * motion * breathFade,
      );
      this.enforceInteriorMargin(this.cameraPosition);
      this.cameraTarget.set(
        .014 * Math.sin(voyage * .29) * motion,
        .009 * Math.cos(voyage * .41 + .3) * motion,
        INTERIOR_LOOK_AT.z + .006 * Math.sin(voyage * .21) * motion,
      );
      this.camera.up.set(
        .005 * Math.sin(voyage * .21) * motion * breathFade,
        1,
        .006 * Math.cos(voyage * .17 + .4) * motion * breathFade,
      ).normalize();
      this.setFov(46 + 1.6 * Math.sin(voyage * .23) * motion * breathFade);
    }
    this.camera.position.copy(this.cameraPosition);
  }

  private updateSdf(t: number, ctx: SceneContext): void {
    const active = t >= this.t83 && t < this.sectionEnd;
    this.sdf.visible = active;
    if (!active) {
      this.setOverlayOpacity(this.sdfOverlay, 0);
      this.sdfMaterial.uniforms.uInside.value = 0;
      this.sdfMaterial.uniforms.uXray.value = 0;
      this.sdfMaterial.uniforms.uBlackout.value = 0;
      this.sdfMaterial.uniforms.uAftermath.value = 0;
      this.sdfMaterial.uniforms.uHandoff.value = 0;
      this.blackoutVeil.style.opacity = '0';
      this.blackoutVeil.style.visibility = 'hidden';
      this.aftermathLabel.style.opacity = '0';
      this.aftermathLabel.style.visibility = 'hidden';
      this.aftermathSubtitle.style.opacity = '0';
      this.aftermathSubtitle.style.visibility = 'hidden';
      this.aftermathProof.style.opacity = '0';
      this.aftermathProof.style.visibility = 'hidden';
      this.escapeCaption.style.opacity = '0';
      this.escapeCaption.style.visibility = 'hidden';
      this.escapeTrack.style.opacity = '0';
      this.escapeTrack.style.visibility = 'hidden';
      this.escapeFill.style.transform = 'scaleX(0)';
      this.escapePoint.visible = false;
      this.escapePoint.material.uniforms.uOpacity.value = 0;
      escapePointAt(0, this.escapePosition);
      const attribute = this.escapePoint.geometry.getAttribute('position') as THREE.BufferAttribute;
      attribute.setXYZ(0, this.escapePosition.x, this.escapePosition.y, this.escapePosition.z);
      attribute.needsUpdate = true;
      this.escapeTrail.visible = false;
      this.escapeTrail.geometry.setDrawRange(0, 0);
      this.chamberGuides.visible = false;
      this.chamberGuides.material.uniforms.uOpacity.value = 0;
      this.chamberGuides.material.uniforms.uReveal.value = 0;
      this.heartWireframe.visible = false;
      this.heartWireframe.material.opacity = 0;
      this.fieldContours.forEach(contour => {
        contour.line.visible = false;
        contour.line.material.opacity = 0;
      });
      this.interiorDust.points.visible = false;
      this.interiorDust.update(t, ctx.pixelRatio, ctx.reducedMotion, 0);
      this.interiorEmberDust.points.visible = false;
      this.interiorEmberDust.update(t, ctx.pixelRatio, ctx.reducedMotion, 0);
      this.interiorForegroundDust.points.visible = false;
      this.interiorForegroundDust.update(t, ctx.pixelRatio, ctx.reducedMotion, 0);
      this.constellation.visible = false;
      this.constellation.material.opacity = 0;
      this.constellationStars.visible = false;
      this.constellationStars.material.uniforms.uOpacity.value = 0;
      this.qedLabel.style.opacity = '0';
      this.qedLabel.style.visibility = 'hidden';
      this.interiorFragments.forEach(fragment => {
        fragment.line.visible = false;
        fragment.line.material.opacity = 0;
      });
      this.heartbeatRings.forEach(ring => {
        ring.mesh.visible = false;
        ring.mesh.material.opacity = 0;
      });
      this.fieldLegend.style.opacity = '0';
      this.fieldLegend.style.visibility = 'hidden';
      this.interiorEchoes.forEach(echo => {
        echo.line.visible = false;
        echo.line.material.opacity = 0;
      });
      return;
    }

    const escape = smoother((t - this.escapeTime) / Math.max(.001, this.escapeEnd - this.escapeTime));
    const crossingAge = t - this.entryCrossingTime;
    const maskIn = smoother((crossingAge + ENTRY_MASK_BLACK + ENTRY_MASK_DISSOLVE) / ENTRY_MASK_DISSOLVE);
    const maskOut = 1 - smoother((crossingAge - ENTRY_MASK_BLACK) / ENTRY_MASK_DISSOLVE);
    const entryBlackout = maskIn * maskOut;
    const endBlackout = smoother((t - (this.sectionEnd - .16)) / .16);
    const blackout = Math.max(entryBlackout, endBlackout);
    const overlayOpacity = (t >= this.t83 ? 1 : 0) * (1 - smoother((t - (this.sectionEnd - .20)) / .20));
    const chromeOpacity = overlayOpacity * (1 - blackout);
    this.blackoutVeil.style.opacity = String(blackout);
    this.blackoutVeil.style.visibility = blackout > .001 ? 'visible' : 'hidden';
    this.setOverlayOpacity(this.sdfOverlay, chromeOpacity);
    const chamberChrome = smoother((t - this.entryEnd) / .45);
    this.sdfEquation.style.opacity = String(chromeOpacity * (1 - .58 * chamberChrome));
    this.sdfTechnique.style.opacity = String(chromeOpacity * (1 - .92 * chamberChrome));

    this.camera.updateMatrixWorld();
    const right = this.sdfMaterial.uniforms.uRight.value as THREE.Vector3;
    const up = this.sdfMaterial.uniforms.uUp.value as THREE.Vector3;
    const forward = this.sdfMaterial.uniforms.uForward.value as THREE.Vector3;
    right.setFromMatrixColumn(this.camera.matrixWorld, 0);
    up.setFromMatrixColumn(this.camera.matrixWorld, 1);
    forward.setFromMatrixColumn(this.camera.matrixWorld, 2).negate();
    (this.sdfMaterial.uniforms.uRo.value as THREE.Vector3).copy(this.camera.position);
    this.sdfMaterial.uniforms.uTanFov.value = Math.tan(THREE.MathUtils.degToRad((this.camera as THREE.PerspectiveCamera).fov) / 2);
    this.sdfMaterial.uniforms.uAspect.value = ctx.width / ctx.height;
    const inside = taubin(this.camera.position) < 0;
    this.sdfMaterial.uniforms.uInside.value = inside ? 1 : 0;

    const chamberReveal = ctx.reducedMotion ? 1 : smoother((t - this.entryCrossingTime) / .35);
    const interiorCutaway = ctx.reducedMotion ? .88 : .78 * smoother((t - this.entryEnd) / .42);
    const escapeCutaway = ctx.reducedMotion ? .88 : .90 * smoother((t - this.escapeTime) / .70);
    // The cutaway only opens. Closing it after escape would hide the point behind
    // the exact shell and turn the finale back into an opaque wall.
    const xray = inside ? Math.max(interiorCutaway, escapeCutaway) : 0;
    const aftermath = smoother((t - this.escapeEnd) / .28) * (1 - smoother((t - (this.sectionEnd - .20)) / .20));
    const handoff = ctx.reducedMotion ? 0 : smoother((t - this.t83) / .34) * (1 - smoother((t - (this.t83 + .04)) / .26));
    this.sdfMaterial.uniforms.uXray.value = xray;
    this.sdfMaterial.uniforms.uBlackout.value = blackout;
    this.sdfMaterial.uniforms.uAftermath.value = aftermath;
    this.sdfMaterial.uniforms.uHandoff.value = handoff;

    escapePointAt(escape, this.escapePosition);
    const attribute = this.escapePoint.geometry.getAttribute('position') as THREE.BufferAttribute;
    attribute.setXYZ(0, this.escapePosition.x, this.escapePosition.y, this.escapePosition.z);
    attribute.needsUpdate = true;
    this.escapeProjection.copy(this.escapePosition).project(this.camera);
    const pointInFrame = Math.abs(this.escapeProjection.x) <= .94 && Math.abs(this.escapeProjection.y) <= .94
      && this.escapeProjection.z >= -1 && this.escapeProjection.z <= 1;
    const pointReadyAt = this.entryEnd + .30;
    const pointPresence = smoother((t - pointReadyAt) / .28);
    const launchPresence = smoother((t - this.escapeTime) / .22);
    this.escapePoint.visible = t >= pointReadyAt && blackout < .999 && pointInFrame;
    this.escapeTrail.visible = false;
    this.escapeTrail.geometry.setDrawRange(0, 0);
    this.escapePoint.material.uniforms.uOpacity.value = pointPresence * (.46 + .54 * launchPresence) * (1 - blackout);
    this.escapeTrail.material.opacity = .58 * smoother(escape / .16) * (1 - blackout)
      * (1 - .84 * smoother((t - this.escapeEnd) / .70));
    if (t >= this.escapeTime && escape > 0 && blackout < .999) {
      const trailPositions = this.escapeTrail.geometry.getAttribute('position') as THREE.BufferAttribute;
      const trailColors = this.escapeTrail.geometry.getAttribute('color') as THREE.BufferAttribute;
      let safeSegments = 0;
      for (let i = 0; i < ESCAPE_TRAIL_POINTS - 1; i++) {
        const q0 = escape * i / (ESCAPE_TRAIL_POINTS - 1);
        const q1 = escape * (i + 1) / (ESCAPE_TRAIL_POINTS - 1);
        escapePointAt(q0, this.escapeSegmentStart);
        escapePointAt(q1, this.escapeSegmentEnd);
        this.escapeProjection.copy(this.escapeSegmentStart).project(this.camera);
        const startVisible = Math.abs(this.escapeProjection.x) <= .94 && Math.abs(this.escapeProjection.y) <= .94
          && this.escapeProjection.z >= -1 && this.escapeProjection.z <= 1;
        this.escapeProjection.copy(this.escapeSegmentEnd).project(this.camera);
        const endVisible = Math.abs(this.escapeProjection.x) <= .94 && Math.abs(this.escapeProjection.y) <= .94
          && this.escapeProjection.z >= -1 && this.escapeProjection.z <= 1;
        this.escapeSample.copy(this.escapeSegmentStart).lerp(this.escapeSegmentEnd, .5);
        this.escapeProjection.copy(this.escapeSample).project(this.camera);
        const midVisible = Math.abs(this.escapeProjection.x) <= .94 && Math.abs(this.escapeProjection.y) <= .94
          && this.escapeProjection.z >= -1 && this.escapeProjection.z <= 1;
        if (!startVisible || !endVisible || !midVisible) continue;
        const startField = taubinField(this.escapeSegmentStart.x, this.escapeSegmentStart.y, this.escapeSegmentStart.z);
        const endField = taubinField(this.escapeSegmentEnd.x, this.escapeSegmentEnd.y, this.escapeSegmentEnd.z);
        // Never draw a trail segment through the shell. Once outside, it is
        // visible only through the single forward ghost aperture.
        if ((startField < 0) !== (endField < 0)) continue;
        const midField = taubinField(this.escapeSample.x, this.escapeSample.y, this.escapeSample.z);
        const throughAperture = xray > .35 && this.escapeSample.z > .55
          && Math.abs(this.escapeSample.x) < .40 && Math.abs(this.escapeSample.y) < .28;
        if (inside && midField >= 0 && !throughAperture) continue;
        trailPositions.setXYZ(safeSegments * 2, this.escapeSegmentStart.x, this.escapeSegmentStart.y, this.escapeSegmentStart.z);
        trailPositions.setXYZ(safeSegments * 2 + 1, this.escapeSegmentEnd.x, this.escapeSegmentEnd.y, this.escapeSegmentEnd.z);
        const travel0 = (this.escapeSegmentStart.z - ESCAPE_START_Z) / 1.74;
        const travel1 = (this.escapeSegmentEnd.z - ESCAPE_START_Z) / 1.74;
        const pulse0 = ctx.reducedMotion ? 1 : .82 + .18 * Math.sin(TAU * (q0 * 1.5 - (t - this.escapeTime) * .65));
        const pulse1 = ctx.reducedMotion ? 1 : .82 + .18 * Math.sin(TAU * (q1 * 1.5 - (t - this.escapeTime) * .65));
        const c0 = this.escapeTrailColor.copy(this.escapeTrailStartColor).lerp(this.escapeTrailEndColor, travel0).multiplyScalar(pulse0);
        trailColors.setXYZ(safeSegments * 2, c0.r, c0.g, c0.b);
        const c1 = this.escapeTrailColor.copy(this.escapeTrailStartColor).lerp(this.escapeTrailEndColor, travel1).multiplyScalar(pulse1);
        trailColors.setXYZ(safeSegments * 2 + 1, c1.r, c1.g, c1.b);
        safeSegments++;
      }
      trailPositions.needsUpdate = true;
      trailColors.needsUpdate = true;
      this.escapeTrail.geometry.setDrawRange(0, safeSegments * 2);
      this.escapeTrail.visible = safeSegments > 0;
    }
    const guideOpacity = (inside ? 1 : 0) * (1 - blackout);
    const guideUniforms = this.chamberGuides.material.uniforms;
    guideUniforms.uReveal.value = chamberReveal;
    guideUniforms.uOpacity.value = guideOpacity * (.26 - .08 * smoother((t - this.escapeTime) / .60));
    this.chamberGuides.visible = inside && blackout < .999 && chamberReveal > .002;

    const interiorFade = (inside ? 1 : 0) * (1 - blackout) * chamberReveal;
    this.heartWireframe.visible = interiorFade > .002;
    this.heartWireframe.material.opacity = .10 * interiorFade;
    this.fieldContours.forEach((contour, index) => {
      const pulse = ctx.reducedMotion ? 1 : .84 + .16 * Math.sin(t * .52 + contour.phase);
      contour.line.visible = interiorFade > .002;
      contour.line.material.opacity = contour.baseOpacity * interiorFade * pulse;
      if (!ctx.reducedMotion) {
        contour.line.rotation.z = .006 * Math.sin(t * .18 + index * 1.4);
      }
    });
    this.interiorDust.points.visible = interiorFade > .002;
    this.interiorDust.update(t, ctx.pixelRatio, ctx.reducedMotion, .52 * interiorFade);
    this.interiorEmberDust.points.visible = interiorFade > .002;
    this.interiorEmberDust.update(t, ctx.pixelRatio, ctx.reducedMotion, .44 * interiorFade);
    this.interiorForegroundDust.points.visible = interiorFade > .002;
    this.interiorForegroundDust.update(t, ctx.pixelRatio, ctx.reducedMotion, .11 * interiorFade);
    const fragmentFade = interiorFade * (1 - .22 * smoother((t - this.escapeEnd) / .8));
    this.interiorFragments.forEach(fragment => {
      const pulse = ctx.reducedMotion ? 1 : .82 + .18 * Math.sin(t * .41 + fragment.phase);
      fragment.line.visible = fragmentFade > .002;
      fragment.line.material.opacity = fragment.baseOpacity * fragmentFade * pulse;
    });
    const heartbeatFade = interiorFade * (1 - .98 * smoother((t - this.escapeEnd) / .55));
    this.heartbeatRings.forEach((ring, i) => {
      const activeRing = t >= pointReadyAt && heartbeatFade > .002 && blackout < .999;
      ring.mesh.visible = activeRing;
      if (!activeRing) {
        ring.mesh.material.opacity = 0;
        return;
      }
      const cycle = ctx.reducedMotion
        ? .42
        : ((t - pointReadyAt) / HEARTBEAT_PERIOD + i / HEARTBEAT_RING_COUNT) % 1;
      const beat = ctx.reducedMotion
        ? .55
        : Math.exp(-cycle * 7) + .55 * Math.exp(-(((cycle - .17) / .055) ** 2));
      const scale = ctx.reducedMotion ? .12 + i * .04 : .07 + .11 * smoother(Math.min(1, cycle * 1.8));
      ring.mesh.scale.setScalar(scale);
      ring.mesh.material.color.copy(ring.color).multiplyScalar(.90 + .10 * Math.min(1, beat));
      ring.mesh.material.opacity = Math.min(.09, beat * .085) * heartbeatFade;
    });
    const tableau = smoother((t - (this.escapeEnd + .14)) / .55)
      * (1 - smoother((t - (this.sectionEnd - .22)) / .20)) * (1 - blackout);
    const constellationPulse = ctx.reducedMotion ? 1 : .88 + .12 * Math.sin(t * .55);
    this.constellation.visible = tableau > .002;
    this.constellation.material.opacity = .47 * tableau * constellationPulse;
    this.constellationStars.visible = tableau > .002;
    this.constellationStars.material.uniforms.uOpacity.value = tableau
      * (ctx.reducedMotion ? .75 : .55 + .35 * Math.sin(t * .8));
    const qedOpacity = smoother((t - (this.escapeEnd + .34)) / .24) * overlayOpacity * (1 - blackout);
    this.qedLabel.style.opacity = String(qedOpacity);
    this.qedLabel.style.visibility = qedOpacity > .001 ? 'visible' : 'hidden';
    const legendOpacity = chromeOpacity * smoother((t - this.entryEnd) / .5)
      * (1 - .55 * smoother((t - this.escapeEnd) / .8));
    this.fieldLegend.style.opacity = String(legendOpacity);
    this.fieldLegend.style.visibility = legendOpacity > .001 ? 'visible' : 'hidden';
    const echoFade = interiorFade * (1 - .35 * smoother((t - this.escapeEnd) / .70));
    this.interiorEchoes.forEach((echo, index) => {
      const pulse = ctx.reducedMotion ? 1 : 1 + .022 * Math.sin(t * .47 + echo.phase);
      echo.line.visible = echoFade > .002;
      echo.line.material.opacity = echo.baseOpacity * echoFade * (.86 + .14 * (ctx.reducedMotion ? 1 : Math.sin(t * .31 + index)));
      echo.line.scale.setScalar(pulse);
      if (!ctx.reducedMotion) echo.line.rotation.z = echo.phase + echo.spin * (t - this.entryEnd);
    });

    const escapeField = taubin(this.escapePosition);
    const escapeOverlayOpacity = smoother((t - this.escapeTime) / .20)
      * (1 - smoother((t - this.escapeEnd) / .34)) * overlayOpacity * (1 - blackout);
    this.escapeCaption.style.opacity = String(escapeOverlayOpacity);
    this.escapeCaption.style.visibility = escapeOverlayOpacity > .001 ? 'visible' : 'hidden';
    this.escapeTrack.style.opacity = String(escapeOverlayOpacity * .82);
    this.escapeTrack.style.visibility = escapeOverlayOpacity > .001 ? 'visible' : 'hidden';
    this.escapeFill.style.transform = `scaleX(${Math.max(.001, escape).toFixed(4)})`;
    this.escapeCaption.textContent = escapeField < 0
      ? `ONE POINT / INSIDE F < 0   ·   ESCAPE ${(escape * 100).toFixed(1)}%`
      : `ONE POINT / F ≥ 0   ·   FREE ${(escape * 100).toFixed(1)}%`;
    const cameraField = taubin(this.camera.position);
    const cameraSignedStep = taubinSignedStep(this.camera.position);
    const readout = [
      `ray origin  (${this.camera.position.x.toFixed(3)}, ${this.camera.position.y.toFixed(3)}, ${this.camera.position.z.toFixed(3)})`,
      `F(camera) = ${cameraField.toExponential(3)}   d = ${cameraSignedStep.toFixed(3)}   ${inside ? 'INTERIOR' : 'EXTERIOR'}`,
      `surface    F = 0   signed step = F / |∇F|`,
    ];
    if (inside) {
      readout.splice(2, 0,
        `chamber  ${this.chamberGuideRings} rings + 4 ribs · ${this.chamberGuideSegments} seg · dmin ${this.chamberGuideMinStep.toFixed(3)}`,
        `lattice  ${this.heartWireframeSegments} seg · dmin ${this.heartWireframeMinStep.toFixed(3)} · iso d ${FIELD_CONTOUR_TARGETS.map(value => value.toFixed(2)).join(' / ')}`,
      );
    }
    if (t >= pointReadyAt) {
      const pointState = t < this.escapeTime ? 'WAITING' : escapeField < 0 ? 'INSIDE' : 'ESCAPED';
      readout.splice(2, 0, `F(point)  = ${escapeField.toExponential(3)}   ${pointState}   ${(escape * 100).toFixed(1)}%`);
    }
    this.sdfReadout.textContent = readout.join('\n');
    if (t >= this.escapeEnd) {
      this.sdfStatus.textContent = 'LOVE / AFTERMATH — ONE POINT FREE';
      this.sdfStatus.style.color = IVORY;
    } else if (!inside) {
      this.sdfStatus.textContent = 'EXTERIOR / THOUGH YOU ARE FREE';
      this.sdfStatus.style.color = IVORY;
    } else if (t < this.entryEnd) {
      this.sdfStatus.textContent = 'INTERIOR / ONE CHAMBER — I AM TRAPPED';
      this.sdfStatus.style.color = RED;
    } else if (t < this.escapeTime) {
      this.sdfStatus.textContent = 'GHOST CUTAWAY / I AM TRAPPED';
      this.sdfStatus.style.color = RED;
    } else {
      this.sdfStatus.textContent = escapeField < 0 ? 'ONE POINT / INSIDE F < 0' : 'ONE POINT ESCAPED / CAMERA STILL INSIDE';
      this.sdfStatus.style.color = GOLD;
    }
    const aftermathOpacity = aftermath * overlayOpacity * (1 - blackout);
    const subtitleOpacity = smoother((t - this.escapeEnd - .18) / .30) * overlayOpacity * (1 - blackout);
    const proofOpacity = smoother((t - this.escapeEnd - .30) / .26) * overlayOpacity * (1 - blackout);
    this.aftermathLabel.style.opacity = String(aftermathOpacity);
    this.aftermathLabel.style.visibility = aftermathOpacity > .001 ? 'visible' : 'hidden';
    this.aftermathSubtitle.style.opacity = String(subtitleOpacity);
    this.aftermathSubtitle.style.visibility = subtitleOpacity > .001 ? 'visible' : 'hidden';
    this.aftermathProof.style.opacity = String(proofOpacity);
    this.aftermathProof.style.visibility = proofOpacity > .001 ? 'visible' : 'hidden';
  }

  private updateOverlayLayout(): void {
    if (!this.camera || !this.answers.length) return;
    const aspect = this.ctx.width / Math.max(1, this.ctx.height);
    if (Math.abs(aspect - this.overlayAspect) > .001) {
      this.overlayAspect = aspect;
      const portrait = aspect < .9;
      this.sdfReadout.style.top = portrait ? '65%' : '68.5%';
      this.sdfStatus.style.top = portrait ? '61%' : '72%';
      this.aftermathProof.style.top = portrait ? '84.5%' : '76.5%';
      if (this.galleryIndex) {
        this.galleryIndex.style.display = portrait ? 'none' : 'flex';
        this.galleryIndex.style.top = `${GALLERY_INDEX_TOP * 100}%`;
        this.galleryIndex.style.width = 'min(54vw,1000px)';
      }
      if (this.fourierRosette) this.fourierRosette.style.display = portrait ? 'none' : 'flex';
      if (this.fieldLegend) {
        this.fieldLegend.style.top = portrait ? '30%' : '32.5%';
        this.fieldLegend.style.width = portrait ? 'min(80vw,380px)' : 'min(34vw,380px)';
      }
    }
    if (!this.exam.visible) return;
    this.camera.updateMatrixWorld();
    this.exam.updateMatrixWorld(true);
    this.answers.forEach(answer => {
      const matrix = answer.root.matrixWorld;
      this.layoutMin.set(-.745, .11, 0).applyMatrix4(matrix).project(this.camera);
      this.layoutMax.set(.745, -.11, 0).applyMatrix4(matrix).project(this.camera);
      const panelWidth = Math.abs(this.layoutMax.x - this.layoutMin.x) * this.ctx.width * .5 * .97;
      const panelHeight = Math.abs(this.layoutMin.y - this.layoutMax.y) * this.ctx.height * .5 * .90;
      const maxEquationFont = this.inspectedAnswer >= 0 ? 34 : 18;
      const equationFont = Math.max(8.5, Math.min(
        maxEquationFont,
        panelWidth / (answer.equationColumns * .78),
        panelHeight / (answer.equationLines * 1.15),
      ));
      const numberFont = Math.max(6.8, Math.min(this.inspectedAnswer >= 0 ? 14 : 10, panelWidth * 1.08 / (answer.numberColumns * .72)));
      answer.equation.style.fontSize = `${equationFont.toFixed(2)}px`;
      answer.number.style.fontSize = `${numberFont.toFixed(2)}px`;
      this.project(
        answer.equation, answer.equationAnchor, true, matrix,
        equationFont * answer.equationColumns * .31,
        equationFont * answer.equationLines * .55,
      );
      this.project(
        answer.number, answer.numberAnchor, false, matrix,
        numberFont * answer.numberColumns * .34,
        numberFont * .60,
      );
    });
  }

  private project(
    el: HTMLElement, anchor: THREE.Vector3, centered: boolean, matrix: THREE.Matrix4,
    halfWidthPx = 0, halfHeightPx = 0,
  ): void {
    this.projectionTemp.copy(anchor).applyMatrix4(matrix).project(this.camera);
    const x = this.projectionTemp.x * .5 + .5;
    const y = -this.projectionTemp.y * .5 + .5;
    const halfWidth = halfWidthPx / Math.max(1, this.ctx.width);
    const halfHeight = halfHeightPx / Math.max(1, this.ctx.height);
    // Right-side card numbers should grow leftward, not off the viewport.
    const alignRight = !centered && x > .72;
    const leftMargin = .012 + (centered || alignRight ? halfWidth : 0);
    const rightMargin = .012 + (centered || !alignRight ? halfWidth : 0);
    const verticalMargin = .012 + halfHeight;
    const inFrame = this.projectionTemp.z >= -1 && this.projectionTemp.z <= 1
      && x >= leftMargin && x <= 1 - rightMargin
      && y >= verticalMargin && y <= 1 - verticalMargin;
    const opacity = Number(el.style.opacity) || 0;
    el.style.left = `${x * 100}%`;
    el.style.top = `${y * 100}%`;
    el.style.transform = centered ? 'translate(-50%,-50%)' : alignRight ? 'translate(-100%,-50%)' : 'translateY(-50%)';
    el.style.visibility = inFrame && opacity > .001 ? 'visible' : 'hidden';
  }

  private setOverlayOpacity(elements: HTMLElement[], opacity: number): void {
    elements.forEach(el => {
      el.style.opacity = String(opacity);
      el.style.visibility = opacity > .001 ? 'visible' : 'hidden';
    });
  }

  private cacheFadeMaterials(group: THREE.Group, target: Array<{ material: THREE.Material; opacity: number }>): void {
    target.length = 0;
    group.traverse(obj => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.material) return;
      const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      materials.forEach(material => {
        if (material instanceof THREE.ShaderMaterial || material.userData.dynamicOpacity) return;
        material.transparent = true;
        target.push({ material, opacity: material.opacity });
      });
    });
  }

  private applyFade(materials: Array<{ material: THREE.Material; opacity: number }>, opacity: number): void {
    materials.forEach(({ material, opacity: baseOpacity }) => {
      material.opacity = baseOpacity * opacity;
    });
  }

  override dispose(): void {
    this.blackoutVeil?.remove();
    super.dispose();
    this.answers.length = 0;
    this.examOverlay.length = 0;
    this.examChromeOverlay.length = 0;
    this.galleryHeaderOverlay.length = 0;
    this.examFadeMaterials.length = 0;
    this.fourierOverlay.length = 0;
    this.fourierFadeMaterials.length = 0;
    this.sdfOverlay.length = 0;
    this.coefficients.length = 0;
    this.tracePoints.length = 0;
    this.fourierLedgerRows.length = 0;
    this.fourierLedgerColors.length = 0;
    this.fourierPartialErrors.length = 0;
    this.handoffOrigins.length = 0;
    this.taubinProbes.length = 0;
    this.galleryStops.length = 0;
    this.galleryRevealTimes.length = 0;
    this.chamberGuideMinStep = Infinity;
    this.chamberGuideSegments = 0;
    this.chamberGuideRings = 0;
    this.heartWireframeSegments = 0;
    this.heartWireframeMinStep = Infinity;
    this.fieldContours.length = 0;
    this.interiorEchoes.length = 0;
    this.interiorFragments.length = 0;
    this.heartbeatRings.length = 0;
    this.galleryIndexItems.length = 0;
    this.galleryIndexNumbers.length = 0;
    this.galleryIndexNames.length = 0;
    this.galleryIndexBars.length = 0;
    this.fourierRosetteDials.length = 0;
    this.fourierRosetteNeedles.length = 0;
    this.fourierRosetteLabels.length = 0;
  }
}

export const s14: SceneModule = {
  id: 'S14',
  title: 'LOVE',
  create: () => new S14LoveScene(),
};

import * as THREE from 'three';
import type { LyricCue, SectionCue } from '../timeline/types';
import type { SceneContext, SceneModule } from '../core/types';
import { BaseScene } from './BaseScene';

const PAPER = '#11161b';
const RED = '#a65348';
const YELLOW = '#c19a4b';
const BLUE = '#527b92';
const INK = '#e7decc';
const CHARCOAL = '#0b0f13';
const TAU = Math.PI * 2;
const TWO_53 = 2 ** 53;
const FLOAT_EXPRESSION = '2**53 + 1 === 2**53';
const REFERENCE_ASPECT = 16 / 9;
const CAMERA_FOV = 22;
const CAMERA_DISTANCE = 1 / Math.tan(THREE.MathUtils.degToRad(CAMERA_FOV * 0.5));
const TANGENT_COUNT = 81;
const CIRCLE_CX = -1.05;
const CIRCLE_CY = 0.105;
const CIRCLE_RADIUS = 0.48;
const CIRCLE_UNROLL_LENGTH = TAU * CIRCLE_RADIUS;
const CIRCLE_RING_TUBE = 0.022;
// The unrolled circumference is the horizontal tangent at the circle's bottom
// vertex. It coincides exactly with the torus tube's outer edge, so the rule
// meets the ring at one point and the strip below it never crosses the circle.
const CIRCLE_TANGENT_X = CIRCLE_CX;
const CIRCLE_TANGENT_Y = CIRCLE_CY - CIRCLE_RADIUS - CIRCLE_RING_TUBE;
const CIRCLE_LABEL_POINT = new THREE.Vector3();
const DIMENSION_STATIONS = [-1.25, -0.43, 0.43, 1.28] as const;
const LIMIT_STREAM_COUNT = 14;
const LIMIT_EPSILONS = [1 / 4, 1 / 8, 1 / 16, 1 / 32, 1 / 64] as const;
const LIMIT_STAGE_TIMES = [0, 0.14, 0.34, 0.55, 0.76, 1] as const;
const SINE_TRAIL_POINTS = 65;
const ENVELOPE_POINTS = 25;
const LIMIT_X_MIN = -1.35;
const LIMIT_X_MAX = 0.72;
const LIMIT_Y_MIN = 0.42;
const LIMIT_Y_MAX = 1.58;
const LIMIT_BOTTOM = -0.39;
const LIMIT_TOP = 0.49;
const limitY = (value: number) => LIMIT_BOTTOM + (value - LIMIT_Y_MIN) / (LIMIT_Y_MAX - LIMIT_Y_MIN) * (LIMIT_TOP - LIMIT_BOTTOM);
const limitX = (n: number) => LIMIT_X_MIN + (n - 1) / 63 * (LIMIT_X_MAX - LIMIT_X_MIN);
const sineZ = (theta: number) => Math.sin(theta * 2) * 0.085;
const sineZDot = (theta: number) => Math.cos(theta * 2) * 0.17;
const storedFloat64 = (offset: number) => TWO_53 + offset - TWO_53;
const ROD_DELTA = new THREE.Vector3();
const ROD_UP = new THREE.Vector3(0, 1, 0);
const ARROW_DIRECTION = new THREE.Vector3();
const ARROW_SHAFT_END = new THREE.Vector3();
const BEAM_DELTA = new THREE.Vector3();
const BEAM_RIGHT = new THREE.Vector3(1, 0, 0);
const SEGMENT_DELTA = new THREE.Vector3();
const SEGMENT_RIGHT = new THREE.Vector3(1, 0, 0);
const TANGENT_CLIP = new THREE.Vector4();
const RADIUS_LABEL_POINT = new THREE.Vector3(-0.81, 0.105, 0.09);
const POINT_LABEL_POINT = new THREE.Vector3();
const TANGENT_A = new THREE.Vector3();
const TANGENT_B = new THREE.Vector3();
const NORMAL_A = new THREE.Vector3();
const NORMAL_B = new THREE.Vector3();
const NORMAL_DIRECTION = new THREE.Vector3();
const WORLD_Z = new THREE.Vector3(0, 0, 1);
const PLANE_TANGENT = new THREE.Vector3();
const PLANE_NORMAL = new THREE.Vector3();
const PLANE_BITANGENT = new THREE.Vector3();
const PLANE_BASIS = new THREE.Matrix4();
const CUBE_OFFSET = new THREE.Vector3();
const DIMENSION_LABEL_POINT = new THREE.Vector3();
const CIRCLE_HINGE = new THREE.Vector3();
const CIRCLE_PIVOT = new THREE.Vector3(-1.05, 0.105, 0.055);
const CIRCLE_TIP = new THREE.Vector3();

const clamp01 = (value: number) => Math.min(1, Math.max(0, value));
const smooth = (value: number) => {
  const p = clamp01(value);
  return p * p * (3 - 2 * p);
};
const easeOut = (value: number) => 1 - (1 - clamp01(value)) ** 3;
const progress = (t: number, start: number, end: number) => clamp01((t - start) / Math.max(0.0001, end - start));
const stageProgress = (t: number, start: number, end: number, from: number, to: number) =>
  smooth((progress(t, start, end) - from) / (to - from));

function material(color: THREE.ColorRepresentation, opacity = 1) {
  return new THREE.MeshBasicMaterial({
    color,
    transparent: opacity < 1,
    opacity,
    side: THREE.DoubleSide,
    depthWrite: false,
    toneMapped: false,
  });
}

function extrudedPolygon(points: THREE.Vector3[], depth: number, color: THREE.ColorRepresentation, edgeColor: THREE.ColorRepresentation = CHARCOAL, opacity = 1) {
  const shape = new THREE.Shape();
  shape.moveTo(points[0].x, points[0].y);
  for (let i = 1; i < points.length; i++) shape.lineTo(points[i].x, points[i].y);
  shape.closePath();
  const geometry = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false, steps: 1, curveSegments: 1 });
  geometry.translate(0, 0, -depth * 0.5);
  const face = material(color, opacity);
  const edge = material(edgeColor, opacity);
  face.depthWrite = opacity >= 1;
  edge.depthWrite = opacity >= 1;
  const mesh = new THREE.Mesh(geometry, [face, edge]);
  mesh.renderOrder = 2;
  const group = new THREE.Group();
  const outline = [...points, points[0]].map(point => new THREE.Vector3(point.x, point.y, depth * 0.5 + 0.002));
  group.add(mesh, lineObject(outline, INK, 0.68));
  return group;
}

function torusRibbon(radius: number, tube: number, segments = 192, sides = 8) {
  const positions: number[] = [];
  const indices: number[] = [];
  for (let i = 0; i <= segments; i++) {
    const theta = i / segments * TAU;
    for (let j = 0; j <= sides; j++) {
      const phi = j / sides * TAU;
      const radial = radius + Math.cos(phi) * tube;
      positions.push(Math.cos(theta) * radial, Math.sin(theta) * radial, Math.sin(phi) * tube);
    }
  }
  for (let i = 0; i < segments; i++) {
    for (let j = 0; j < sides; j++) {
      const a = i * (sides + 1) + j;
      const b = a + sides + 1;
      indices.push(a, b, a + 1, b, b + 1, a + 1);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  geometry.computeBoundingSphere();
  const mesh = new THREE.Mesh(geometry, material(YELLOW));
  mesh.renderOrder = 3;
  return mesh;
}

function spatialRod(color: THREE.ColorRepresentation, opacity = 1) {
  const mesh = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 12), material(color, opacity));
  mesh.renderOrder = 4;
  return mesh;
}

function placeRod(mesh: THREE.Mesh, a: THREE.Vector3, b: THREE.Vector3, radius: number) {
  const delta = ROD_DELTA.subVectors(b, a);
  const length = delta.length();
  mesh.position.copy(a).add(b).multiplyScalar(0.5);
  if (length < 0.000001) {
    mesh.scale.setScalar(0.0001);
    return;
  }
  mesh.quaternion.setFromUnitVectors(ROD_UP, delta.multiplyScalar(1 / length));
  mesh.scale.set(radius, length, radius);
}

function spatialBeam(color: THREE.ColorRepresentation, opacity = 1) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), material(color, opacity));
  mesh.renderOrder = 2;
  return mesh;
}

function placeBeam(mesh: THREE.Mesh, a: THREE.Vector3, b: THREE.Vector3, width: number, depth: number) {
  const delta = BEAM_DELTA.subVectors(b, a);
  const length = delta.length();
  mesh.position.copy(a).add(b).multiplyScalar(0.5);
  if (length < 0.000001) {
    mesh.scale.setScalar(0.0001);
    return;
  }
  mesh.quaternion.setFromUnitVectors(BEAM_RIGHT, delta.multiplyScalar(1 / length));
  mesh.scale.set(length, width, depth);
}

function bead(x: number, y: number, radius: number, color: THREE.ColorRepresentation, z = 0.1) {
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(radius, 16, 12), material(color));
  mesh.position.set(x, y, z);
  mesh.renderOrder = 6;
  return mesh;
}

function planePatch(width: number, height: number, color: THREE.ColorRepresentation) {
  const group = new THREE.Group();
  const plane = new THREE.Mesh(new THREE.PlaneGeometry(width, height), material(color, 0.1));
  plane.renderOrder = 2;
  const outline = lineObject([
    new THREE.Vector3(-width * 0.5, -height * 0.5),
    new THREE.Vector3(width * 0.5, -height * 0.5),
    new THREE.Vector3(width * 0.5, height * 0.5),
    new THREE.Vector3(-width * 0.5, height * 0.5),
    new THREE.Vector3(-width * 0.5, -height * 0.5),
  ], color, 0.58);
  group.add(plane, outline);
  return group;
}

function lineObject(points: THREE.Vector3[], color: THREE.ColorRepresentation = INK, opacity = 1, z?: number) {
  const geometry = new THREE.BufferGeometry().setFromPoints(points.map(p => new THREE.Vector3(p.x, p.y, z ?? p.z)));
  const line = new THREE.Line(geometry, new THREE.LineBasicMaterial({
    color,
    transparent: opacity < 1,
    opacity,
    depthWrite: false,
    toneMapped: false,
  }));
  line.renderOrder = 4;
  return line;
}

function segmentObject(points: THREE.Vector3[], color: THREE.ColorRepresentation = INK, opacity = 1, z?: number) {
  const geometry = new THREE.BufferGeometry().setFromPoints(points.map(p => new THREE.Vector3(p.x, p.y, z ?? p.z)));
  const segments = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({
    color,
    transparent: opacity < 1,
    opacity,
    depthWrite: false,
    toneMapped: false,
  }));
  segments.renderOrder = 4;
  return segments;
}

function dashedLine(a: THREE.Vector3, b: THREE.Vector3, color: THREE.ColorRepresentation, opacity = 1, dash = 0.045, gap = 0.03, z?: number) {
  const delta = new THREE.Vector3().subVectors(b, a);
  const length = delta.length();
  const direction = delta.clone().normalize();
  const points: THREE.Vector3[] = [];
  for (let distance = 0; distance < length; distance += dash + gap) {
    const end = Math.min(length, distance + dash);
    points.push(a.clone().addScaledVector(direction, distance), a.clone().addScaledVector(direction, end));
  }
  return segmentObject(points, color, opacity, z);
}

function stroke(points: THREE.Vector3[], width: number, color: THREE.ColorRepresentation, opacity = 1, z?: number) {
  const closed = points.length > 2 && points[0].distanceTo(points[points.length - 1]) < 0.000001;
  const count = closed ? points.length - 1 : points.length;
  const positions: number[] = [];
  const indices: number[] = [];
  for (let i = 0; i < count; i++) {
    const previous = points[closed ? (i - 1 + count) % count : Math.max(0, i - 1)];
    const next = points[closed ? (i + 1) % count : Math.min(count - 1, i + 1)];
    const tx = next.x - previous.x;
    const ty = next.y - previous.y;
    const length = Math.hypot(tx, ty);
    const nx = length > 0.000001 ? -ty / length : 1;
    const ny = length > 0.000001 ? tx / length : 0;
    const pointZ = z ?? points[i].z;
    positions.push(points[i].x + nx * width * 0.5, points[i].y + ny * width * 0.5, pointZ);
    positions.push(points[i].x - nx * width * 0.5, points[i].y - ny * width * 0.5, pointZ);
  }
  const segments = closed ? count : count - 1;
  for (let i = 0; i < segments; i++) {
    const j = (i + 1) % count;
    indices.push(i * 2, j * 2, i * 2 + 1, j * 2, j * 2 + 1, i * 2 + 1);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  geometry.computeBoundingSphere();
  const mesh = new THREE.Mesh(geometry, material(color, opacity));
  mesh.renderOrder = 3;
  return mesh;
}

function setStrokeProgress(mesh: THREE.Mesh, value: number) {
  const count = mesh.geometry.index?.count ?? 0;
  mesh.geometry.setDrawRange(0, Math.floor(count * clamp01(value) / 6) * 6);
}

function polygon(points: THREE.Vector3[], color: THREE.ColorRepresentation, opacity = 1, z?: number) {
  const contour = points.map(p => new THREE.Vector2(p.x, p.y));
  const faces = THREE.ShapeUtils.triangulateShape(contour, []);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(points.flatMap(p => [p.x, p.y, z ?? p.z]), 3));
  geometry.setIndex(faces.flat());
  geometry.computeBoundingSphere();
  const mesh = new THREE.Mesh(geometry, material(color, opacity));
  mesh.renderOrder = 1;
  return mesh;
}

function sector(cx: number, cy: number, radius: number, from: number, to: number, color: THREE.ColorRepresentation, z = 0) {
  const points = [new THREE.Vector3(cx, cy, z)];
  const steps = 72;
  for (let i = 0; i <= steps; i++) {
    const angle = from + (to - from) * i / steps;
    points.push(new THREE.Vector3(cx + Math.cos(angle) * radius, cy + Math.sin(angle) * radius, z));
  }
  const indices: number[] = [];
  for (let i = 1; i <= steps; i++) indices.push(0, i, i + 1);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(points.flatMap(p => [p.x, p.y, p.z]), 3));
  geometry.setIndex(indices);
  geometry.computeBoundingSphere();
  const mesh = new THREE.Mesh(geometry, material(color));
  mesh.renderOrder = 1;
  return mesh;
}

function dot(x: number, y: number, radius: number, color: THREE.ColorRepresentation, z = 0.1) {
  const mesh = new THREE.Mesh(new THREE.CircleGeometry(radius, 24), material(color));
  mesh.position.set(x, y, z);
  mesh.renderOrder = 6;
  return mesh;
}

function unitSegment(color: THREE.ColorRepresentation, width: number, opacity = 1, z = 0.2) {
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), material(color, opacity));
  mesh.scale.set(0.001, width, 1);
  mesh.renderOrder = 5;
  mesh.position.z = z;
  return mesh;
}

function placeSegment(mesh: THREE.Mesh, ax: number, ay: number, bx: number, by: number, width: number) {
  const dx = bx - ax;
  const dy = by - ay;
  const length = Math.hypot(dx, dy);
  mesh.position.set((ax + bx) * 0.5, (ay + by) * 0.5, mesh.position.z);
  mesh.rotation.z = Math.atan2(dy, dx);
  mesh.scale.set(Math.max(0.0001, length), width, 1);
}

function placeSpatialSegment(mesh: THREE.Mesh, a: THREE.Vector3, b: THREE.Vector3, width: number) {
  const delta = SEGMENT_DELTA.subVectors(b, a);
  const length = delta.length();
  mesh.position.copy(a).add(b).multiplyScalar(0.5);
  if (length < 0.000001) {
    mesh.scale.setScalar(0.0001);
    return;
  }
  mesh.quaternion.setFromUnitVectors(SEGMENT_RIGHT, delta.multiplyScalar(1 / length));
  mesh.scale.set(length, width, 1);
}

interface VectorArrowRig {
  group: THREE.Group;
  shaft: THREE.Mesh;
  head: THREE.Mesh;
}

function vectorArrow(color: THREE.ColorRepresentation): VectorArrowRig {
  const group = new THREE.Group();
  const shaft = spatialRod(color, 0.9);
  const head = new THREE.Mesh(new THREE.ConeGeometry(0.018, 0.055, 10), material(color, 0.94));
  head.renderOrder = 5;
  group.add(shaft, head);
  return { group, shaft, head };
}

function placeVectorArrow(arrow: VectorArrowRig, a: THREE.Vector3, b: THREE.Vector3, amount: number) {
  const visible = amount > 0.001;
  arrow.group.visible = visible;
  if (!visible) return;
  const direction = ARROW_DIRECTION.subVectors(b, a);
  const fullLength = direction.length();
  if (fullLength < 0.000001) return;
  direction.multiplyScalar(1 / fullLength);
  const length = fullLength * clamp01(amount);
  const headLength = Math.min(0.055 * amount, length * 0.32);
  const shaftEnd = ARROW_SHAFT_END.copy(a).addScaledVector(direction, Math.max(0.0001, length - headLength));
  placeRod(arrow.shaft, a, shaftEnd, 0.0065);
  arrow.head.position.copy(a).addScaledVector(direction, length - headLength * 0.5);
  arrow.head.quaternion.setFromUnitVectors(ROD_UP, direction);
  arrow.head.scale.set(1, headLength / 0.055, 1);
}

function setSegmentEndpoints(line: THREE.Line, ax: number, ay: number, bx: number, by: number, z: number, az = z, bz = z) {
  const positions = line.geometry.getAttribute('position') as THREE.BufferAttribute;
  positions.setXYZ(0, ax, ay, az);
  positions.setXYZ(1, bx, by, bz);
  positions.needsUpdate = true;
}

function ring(x: number, y: number, radius: number, width: number, color: THREE.ColorRepresentation, opacity = 1, z = 0.1) {
  const points = Array.from({ length: 49 }, (_, i) => {
    const angle = i / 48 * TAU;
    return new THREE.Vector3(x + Math.cos(angle) * radius, y + Math.sin(angle) * radius);
  });
  return stroke(points, width, color, opacity, z);
}

function paperRandom(seed: number) {
  let state = seed >>> 0;
  return () => {
    state += 0x6D2B79F5;
    let value = state;
    value = Math.imul(value ^ value >>> 15, value | 1);
    value ^= value + Math.imul(value ^ value >>> 7, value | 61);
    return ((value ^ value >>> 14) >>> 0) / 4294967296;
  };
}

const wrap01 = (value: number) => ((value % 1) + 1) % 1;

function arrow(a: THREE.Vector3, b: THREE.Vector3, color: THREE.ColorRepresentation = INK, opacity = 0.65) {
  const group = new THREE.Group();
  const direction = new THREE.Vector3().subVectors(b, a).normalize();
  const normal = new THREE.Vector3(-direction.y, direction.x, 0);
  const tip = b.clone();
  const base = b.clone().addScaledVector(direction, -0.055);
  group.add(lineObject([a, base], color, opacity, 0.05));
  group.add(polygon([tip, base.clone().addScaledVector(normal, 0.025), base.clone().addScaledVector(normal, -0.025)], color, opacity, 0.06));
  return group;
}

function clippedTangent(theta: number, xMin: number, xMax: number, yMin: number, yMax: number, target = TANGENT_CLIP) {
  const slope = Math.cos(theta);
  const intercept = Math.sin(theta) - slope * theta;
  let enter = xMin;
  let leave = xMax;
  if (Math.abs(slope) < 1e-12) {
    if (intercept < yMin || intercept > yMax) return false;
  } else {
    const yLower = (yMin - intercept) / slope;
    const yUpper = (yMax - intercept) / slope;
    enter = Math.max(enter, Math.min(yLower, yUpper));
    leave = Math.min(leave, Math.max(yLower, yUpper));
  }
  if (enter > leave) return false;
  target.set(enter, slope * enter + intercept, leave, slope * leave + intercept);
  return true;
}

type Anchor = 'left' | 'center' | 'right';
interface Plate {
  key: 'dimension' | 'circle' | 'sine' | 'limit' | 'float';
  group: THREE.Group;
  overlay: HTMLDivElement;
  materials?: THREE.Material[];
}
interface PaperRig {
  fibers: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  grain: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  edge: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  glow: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  dust: THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial>;
  dustSeeds: Float32Array;
}
interface CameraShots {
  dimensionPan: number;
  dimensionPoint: number;
  circleTheta: number;
  circleUnroll: number;
  sineTheta: number;
  limitPush: number;
  floatPush: number;
  bridge: number;
}
interface ConstructionCompass {
  needle: THREE.Mesh;
  pencil: THREE.Mesh;
  hinge: THREE.Mesh;
  tip: THREE.Mesh;
}
interface DimensionRig {
  dots: THREE.Mesh[];
  center: THREE.Mesh;
  pointStage: THREE.Group;
  line: THREE.Group;
  lineStock: THREE.Mesh;
  lineStrokes: THREE.Mesh[];
  lineEndpoints: THREE.Mesh[];
  lineHead: THREE.Mesh;
  plane: THREE.Group;
  planeSlab: THREE.Group;
  planeBasis: VectorArrowRig[];
  cube: THREE.Group;
  solidBasis: VectorArrowRig[];
  basisLabels: HTMLElement[];
  labels: HTMLElement[];
  arrows: THREE.Group[];
  rule: HTMLElement;
  construction: THREE.Group;
  compass: THREE.Group;
  compassNeedle: THREE.Mesh;
  compassPencil: THREE.Mesh;
  compassHinge: THREE.Mesh;
  scan: THREE.Mesh;
  scanHead: THREE.Mesh;
  lineTraveler: THREE.Mesh;
  planeScan: THREE.Mesh;
  solidScan: THREE.Mesh;
  inkTrail: THREE.Mesh[];
  planeGhosts: THREE.Line[];
  cubeGhosts: THREE.Line[];
  morphArc: THREE.Line;
  morphRider: THREE.Mesh;
  morphHalo: THREE.Mesh;
}
interface CircleRig {
  arc: THREE.Mesh;
  unroll: THREE.Group;
  endpoint: THREE.Mesh;
  unrollHalo: THREE.Mesh;
  movingPoint: THREE.Mesh;
  radius: THREE.Line;
  projectionX: THREE.Line;
  projectionY: THREE.Line;
  compass: ConstructionCompass;
  construction: THREE.Group;
  compassArc: THREE.Mesh;
  unrollGuide: THREE.Line;
  unrollTracer: THREE.Mesh;
  chord: THREE.Line;
  orbitHalo: THREE.Mesh;
  shadowArc: THREE.Mesh;
  sweepTrails: THREE.Line[];
  unrollTicks: THREE.Line[];
  unrollLabels: HTMLElement[];
  title: HTMLElement;
  radiusLabel: HTMLElement;
  pointLabel: HTMLElement;
  angleLabel: HTMLElement;
  xLabel: HTMLElement;
  yLabel: HTMLElement;
  rollout: HTMLElement;
}
interface SineRig {
  underlay: THREE.Mesh;
  curve: THREE.Mesh;
  curveHead: THREE.Mesh;
  tangents: THREE.LineSegments;
  tangentPlanes: THREE.InstancedMesh;
  tangentPlate: THREE.Group;
  highlight: THREE.Mesh;
  envelope: THREE.Mesh;
  envelopeCore: THREE.Mesh;
  envelopeTrail: THREE.Line;
  contactRing: THREE.Mesh;
  point: THREE.Mesh;
  count: HTMLElement;
  waveTrail: THREE.Line;
  contactGuide: THREE.Line;
  contactDepth: THREE.Line;
  normalGuide: THREE.Line;
  tangentLabel: HTMLElement;
  normalLabel: HTMLElement;
  echoes: THREE.Mesh[];
  axisTicks: THREE.LineSegments;
  curveHalo: THREE.Mesh;
  sparks: THREE.Mesh[];
}
interface LimitRig {
  band: THREE.Mesh;
  bandEdges: THREE.LineSegments;
  upper: THREE.Line;
  lower: THREE.Line;
  threshold: THREE.Line;
  terms: THREE.Mesh[];
  counters: HTMLElement[];
  errorLabel: HTMLElement;
  nLabel: HTMLElement;
  streams: THREE.LineSegments;
  scan: THREE.Mesh;
  scanHead: THREE.Mesh;
  scanBracket: THREE.Mesh;
  thresholdHalo: THREE.Mesh;
  witness: THREE.Mesh;
  witnessHalo: THREE.Mesh;
  residual: THREE.Line;
  tailBracket: THREE.LineSegments;
  rejected: THREE.Mesh;
  ghostBands: THREE.Line[];
  epsilonBracket: THREE.LineSegments;
  epsilonTag: HTMLElement;
  axisTicks: THREE.LineSegments;
}
interface FloatRig {
  staircase: THREE.Mesh;
  staircasePath: THREE.Vector3[];
  staircaseBlocks: THREE.Mesh[];
  rungs: THREE.Mesh[];
  missing: THREE.Mesh[];
  missingGuides: THREE.LineSegments[];
  threshold: THREE.Mesh;
  glint: THREE.Mesh;
  glintHalo: THREE.Mesh;
  terminal: HTMLElement;
  result: HTMLElement;
  probe: HTMLElement;
  probeTitle: HTMLElement;
  cascade: Array<{ requested: THREE.Mesh; tether: THREE.Line; label: HTMLElement }>;
  numberPulses: THREE.Mesh[];
  numberTraveler: THREE.Mesh;
  numberTrail: THREE.Line;
  numberRail: THREE.Group;
  boundaryGlow: THREE.Mesh;
}

interface PlateRail {
  track: THREE.Line;
  ticks: THREE.Line[];
  head: THREE.Mesh;
  halo: THREE.Mesh;
}

class DefinitionsScene extends BaseScene {
  readonly id = 'S03';
  readonly title = 'DEFINITIONS';
  readonly postOverride = { grain: 0.018, vignette: 0.14, scanline: 0, aberration: 0, exposure: 0.92, threshold: 0.82 };

  private art = new THREE.Group();
  private plates: Plate[] = [];
  private platesByKey = new Map<Plate['key'], Plate>();
  private placed: Array<{ el: HTMLElement; x: number; y: number; anchor: Anchor }> = [];
  private placedByElement = new Map<HTMLElement, { el: HTMLElement; x: number; y: number; anchor: Anchor }>();
  private cueSource: LyricCue[] | null = null;
  private cuesByLine = new Map<number, LyricCue>();
  private sectionSource: SectionCue[] | null = null;
  private section?: SectionCue;
  private annotationPoint = new THREE.Vector3();
  private cameraShots: CameraShots = { dimensionPan: 0, dimensionPoint: 0, circleTheta: 0, circleUnroll: 0, sineTheta: 0, limitPush: 0, floatPush: 0, bridge: 0 };
  private aspect = REFERENCE_ASPECT;
  private fit = 1;
  private lastWidth = -1;
  private lastHeight = -1;
  private paper!: PaperRig;
  private wipe!: HTMLDivElement;
  private wipeGhost!: HTMLDivElement;
  private glintColor = new THREE.Color(YELLOW);
  private rail!: PlateRail;
  private dimension!: DimensionRig;
  private circle!: CircleRig;
  private sine!: SineRig;
  private limit!: LimitRig;
  private float!: FloatRig;

  constructor() {
    super(true, CAMERA_FOV);
    (this.camera as THREE.PerspectiveCamera).position.set(0, 0, CAMERA_DISTANCE);
    this.camera.lookAt(0, 0, 0);
    this.scene.background = new THREE.Color(PAPER);
    this.root.add(this.art);
  }

  init(ctx: SceneContext): void {
    super.init(ctx);
    this.buildPaper();
    this.buildWipe();
    this.buildFrame();
    this.buildRail();
    this.buildDimension();
    this.buildCircle();
    this.buildSine();
    this.buildLimit();
    this.buildFloat();
    const sectionIndex = this.overlay.querySelector<HTMLElement>('.section-index');
    if (sectionIndex) {
      sectionIndex.style.color = INK;
      sectionIndex.style.opacity = '0.58';
      sectionIndex.style.zIndex = '4';
    }
    const topRule = this.overlay.querySelector<HTMLElement>('.top-rule');
    if (topRule) topRule.style.background = `linear-gradient(90deg,transparent,${INK}33,transparent)`;
    const lyricSlot = this.overlay.querySelector<HTMLElement>('.lyric-slot');
    if (lyricSlot) lyricSlot.style.zIndex = '5';
    this.layoutOverlay();
  }

  enter(t: number): void {
    this.update(t, this.ctx);
  }

  resize(width: number, height: number): void {
    super.resize(width, height);
    if (width === this.lastWidth && height === this.lastHeight) return;
    this.lastWidth = width;
    this.lastHeight = height;
    this.aspect = Math.max(0.1, width / Math.max(1, height));
    this.fit = Math.min(1, this.aspect / REFERENCE_ASPECT);
    this.art.scale.setScalar(this.fit);
    this.layoutOverlay();
  }

  private makePlate(key: Plate['key']): Plate {
    const group = new THREE.Group();
    group.visible = false;
    this.art.add(group);
    const overlay = document.createElement('div');
    overlay.className = `byrne-plate byrne-${key}`;
    overlay.style.cssText = `position:absolute;inset:0;pointer-events:none;display:none;color:${INK};z-index:1`;
    this.overlay.append(overlay);
    const plate = { key, group, overlay };
    this.plates.push(plate);
    this.platesByKey.set(key, plate);
    return plate;
  }

  private register(el: HTMLElement, x: number, y: number, anchor: Anchor = 'left') {
    const item = { el, x, y, anchor };
    this.placed.push(item);
    this.placedByElement.set(el, item);
    this.placeOverlay(el, x, y, anchor);
    return el;
  }

  private placeOverlay(el: HTMLElement, x: number, y: number, anchor: Anchor) {
    el.style.left = `${50 + x * this.fit / (2 * this.aspect) * 100}%`;
    el.style.top = `${50 - y * this.fit * 50}%`;
    el.style.textAlign = anchor === 'center' ? 'center' : anchor === 'right' ? 'right' : 'left';
    el.style.transform = anchor === 'center' ? 'translate(-50%,-50%)' : anchor === 'right' ? 'translate(-100%,-50%)' : 'translate(0,-50%)';
  }

  private layoutOverlay() {
    for (const item of this.placed) this.placeOverlay(item.el, item.x, item.y, item.anchor);
  }

  private moveOverlay(el: HTMLElement, x: number, y: number) {
    const item = this.placedByElement.get(el);
    if (item) {
      item.x = x;
      item.y = y;
    }
    this.placeOverlay(el, x, y, item?.anchor ?? 'left');
  }

  private projectAnnotation(el: HTMLElement, parent: THREE.Object3D, local: THREE.Vector3, offsetX = 0, offsetY = 0) {
    this.annotationPoint.copy(local);
    parent.localToWorld(this.annotationPoint);
    this.annotationPoint.project(this.camera);
    const x = this.annotationPoint.x * this.aspect / Math.max(0.0001, this.fit) + offsetX;
    const y = this.annotationPoint.y / Math.max(0.0001, this.fit) + offsetY;
    this.moveOverlay(el, x, y);
    el.style.visibility = this.annotationPoint.z > -1 && this.annotationPoint.z < 1 ? 'visible' : 'hidden';
  }

  private updatePaper(t: number, reducedMotion: boolean) {
    const motion = reducedMotion ? 0 : 1;
    const fiberMap = this.paper.fibers.material.map;
    if (fiberMap) {
      fiberMap.center.set(0.5, 0.5);
      fiberMap.offset.set(wrap01(t * 0.0026 * motion), wrap01(t * 0.0017 * motion));
      fiberMap.rotation = Math.sin(t * 0.045 * motion) * 0.003;
    }
    const grainMap = this.paper.grain.material.map;
    if (grainMap) grainMap.offset.set(wrap01(-t * 0.0041 * motion), wrap01(t * 0.0032 * motion));
    this.paper.grain.material.opacity = 0.24 + (reducedMotion ? 0 : Math.sin(t * 0.7) * 0.012);
    const fibers = this.paper.fibers;
    const grain = this.paper.grain;
    fibers.position.set(Math.sin(t * 0.071) * 0.011 * motion, Math.cos(t * 0.053) * 0.007 * motion, -0.32);
    fibers.rotation.z = Math.sin(t * 0.037) * 0.0019 * motion;
    grain.position.set(Math.sin(t * 0.063 + 1.1) * 0.009 * motion, Math.cos(t * 0.049 + 0.6) * 0.006 * motion, -0.31);
    grain.rotation.z = Math.cos(t * 0.031 + 0.4) * 0.0014 * motion;
    const edge = this.paper.edge;
    edge.position.set(Math.sin(t * 0.052 + 0.8) * 0.014 * motion, Math.cos(t * 0.043 + 0.3) * 0.01 * motion, -0.275);
    this.paper.edge.material.opacity = 0.28 + (0.5 + 0.5 * Math.sin(t * 0.11)) * 0.06 * motion;
    this.paper.edge.material.map?.offset.set(wrap01(t * 0.0009 * motion), 0);

    const dustPositions = this.paper.dust.geometry.getAttribute('position') as THREE.BufferAttribute;
    const seeds = this.paper.dustSeeds;
    for (let i = 0; i < seeds.length / 4; i++) {
      const sx = seeds[i * 4];
      const sy = seeds[i * 4 + 1];
      const sz = seeds[i * 4 + 2];
      const phase = seeds[i * 4 + 3];
      dustPositions.setXYZ(
        i,
        (sx - 0.5) * 3.3 + Math.sin(t * (0.035 + phase * 0.022) + sy * 11.7) * 0.04 * motion,
        (sy - 0.5) * 1.9 + Math.cos(t * (0.028 + phase * 0.019) + sx * 9.3) * 0.03 * motion,
        -0.215 + sz * 0.15,
      );
    }
    dustPositions.needsUpdate = true;
    this.paper.dust.material.opacity = 0.3 + (0.5 + 0.5 * Math.sin(t * 0.29)) * 0.12 * motion;
  }

  private updateWipe(t: number, reducedMotion: boolean, boundaries: Array<number | undefined>) {
    if (reducedMotion) {
      this.wipe.style.display = 'none';
      this.wipeGhost.style.display = 'none';
      return;
    }
    const duration = 0.48;
    for (const boundary of boundaries) {
      if (boundary === undefined) continue;
      const phase = (t - boundary + duration * 0.5) / duration;
      if (phase <= 0 || phase >= 1) continue;
      const travel = smooth(phase);
      this.wipe.style.display = 'block';
      this.wipe.style.transform = `translate3d(${-110 + travel * 276}%,0,0)`;
      this.wipeGhost.style.display = 'block';
      this.wipeGhost.style.opacity = String(0.58 * Math.sin(phase * Math.PI));
      this.wipeGhost.style.transform = `translate3d(${-104 + travel * 280}%,0,0)`;
      return;
    }
    this.wipe.style.display = 'none';
    this.wipeGhost.style.display = 'none';
  }

  private eq(parent: HTMLElement, tex: string, x: number, y: number, display = false, anchor: Anchor = 'left', className = '') {
    const el = this.equation(tex, x, y, display, className);
    parent.append(el);
    el.style.position = 'absolute';
    el.style.width = 'max-content';
    el.style.maxWidth = '92vw';
    el.style.color = INK;
    el.style.textShadow = 'none';
    el.style.whiteSpace = 'nowrap';
    el.style.zIndex = '2';
    return this.register(el, x, y, anchor);
  }

  private text(parent: HTMLElement, value: string, x: number, y: number, anchor: Anchor = 'left', className = '') {
    const el = this.label(value, x, y, className);
    parent.append(el);
    el.style.position = 'absolute';
    el.style.width = 'max-content';
    el.style.maxWidth = '36vw';
    el.style.color = INK;
    el.style.textShadow = 'none';
    el.style.whiteSpace = 'nowrap';
    el.style.zIndex = '2';
    return this.register(el, x, y, anchor);
  }

  private plateTitle(parent: HTMLElement, tex: string, color = INK, x = -1.57, y = 0.555, anchor: Anchor = 'left') {
    const el = this.eq(parent, tex, x, y, true, anchor, 'byrne-title');
    el.style.color = color;
    return el;
  }

  private code(parent: HTMLElement, lines: string[], x: number, y: number, width: number) {
    const el = this.terminal(lines, x, y, 'byrne-code');
    parent.append(el);
    el.style.position = 'absolute';
    el.style.color = INK;
    el.style.background = `${CHARCOAL}d9`;
    el.style.border = `1px solid ${INK}3d`;
    el.style.padding = '0.7em 0.85em';
    el.style.textShadow = 'none';
    el.style.whiteSpace = 'pre';
    el.style.width = `${width}px`;
    el.style.zIndex = '2';
    return this.register(el, x, y, 'left');
  }

  private keywordRule(parent: HTMLElement, x: number, y: number, width: number) {
    const rule = document.createElement('div');
    rule.style.cssText = `position:absolute;left:0;top:0;height:3px;width:${width}px;background:${RED};transform-origin:left center;z-index:2`;
    parent.append(rule);
    return this.register(rule, x, y, 'left');
  }

  private buildPaper() {
    const fiberTexture = this.canvasTexture(768, 432, context => {
      const random = paperRandom(0xB3A7);
      context.lineCap = 'round';
      for (let i = 0; i < 420; i++) {
        const x = random() * 768;
        const y = random() * 432;
        const length = 4 + random() * 28;
        const bend = (random() - 0.5) * 5;
        context.strokeStyle = i % 19 === 0
          ? 'rgba(82,123,146,0.07)'
          : i % 23 === 0
            ? 'rgba(166,83,72,0.06)'
            : 'rgba(231,222,204,0.042)';
        context.lineWidth = 0.35 + random() * 0.55;
        context.beginPath();
        context.moveTo(x, y);
        context.quadraticCurveTo(x + length * 0.5, y + bend, x + length, y + bend * 0.35);
        context.stroke();
      }
    });
    fiberTexture.wrapS = fiberTexture.wrapT = THREE.RepeatWrapping;
    fiberTexture.repeat.set(2.7, 2.5);

    const grainTexture = this.canvasTexture(256, 256, context => {
      const random = paperRandom(0x64F1);
      for (let i = 0; i < 2200; i++) {
        const alpha = 0.018 + random() * 0.052;
        context.fillStyle = i % 17 === 0
          ? `rgba(166,83,72,${alpha * 1.4})`
          : `rgba(231,222,204,${alpha})`;
        const size = random() > 0.92 ? 1.2 : 0.6;
        context.fillRect(random() * 256, random() * 256, size, size);
      }
    });
    grainTexture.wrapS = grainTexture.wrapT = THREE.RepeatWrapping;
    grainTexture.repeat.set(2.6, 2.4);

    const fibers = new THREE.Mesh(
      new THREE.PlaneGeometry(10, 5.6),
      new THREE.MeshBasicMaterial({ map: fiberTexture, transparent: true, opacity: 0.34, depthWrite: false, toneMapped: false }),
    );
    fibers.position.z = -0.32;
    fibers.renderOrder = -5;
    const grain = new THREE.Mesh(
      new THREE.PlaneGeometry(10, 5.6),
      new THREE.MeshBasicMaterial({ map: grainTexture, transparent: true, opacity: 0.34, depthWrite: false, toneMapped: false }),
    );
    grain.position.z = -0.31;
    grain.renderOrder = -4;
    const edgeTexture = this.canvasTexture(512, 288, context => {
      context.clearRect(0, 0, 512, 288);
      const warm = context.createRadialGradient(72, 34, 6, 72, 34, 360);
      warm.addColorStop(0, 'rgba(255,214,164,0.24)');
      warm.addColorStop(0.42, 'rgba(232,186,132,0.075)');
      warm.addColorStop(1, 'rgba(232,186,132,0)');
      context.fillStyle = warm;
      context.fillRect(0, 0, 512, 288);
      const cool = context.createRadialGradient(456, 262, 8, 456, 262, 320);
      cool.addColorStop(0, 'rgba(105,156,186,0.15)');
      cool.addColorStop(0.5, 'rgba(82,123,146,0.045)');
      cool.addColorStop(1, 'rgba(82,123,146,0)');
      context.fillStyle = cool;
      context.fillRect(0, 0, 512, 288);
      const bloom = context.createRadialGradient(268, 130, 20, 268, 130, 210);
      bloom.addColorStop(0, 'rgba(231,222,204,0.042)');
      bloom.addColorStop(1, 'rgba(231,222,204,0)');
      context.fillStyle = bloom;
      context.fillRect(0, 0, 512, 288);
      const edgeShade = context.createLinearGradient(0, 0, 512, 0);
      edgeShade.addColorStop(0, 'rgba(5,7,10,0.20)');
      edgeShade.addColorStop(0.09, 'rgba(5,7,10,0)');
      edgeShade.addColorStop(0.91, 'rgba(5,7,10,0)');
      edgeShade.addColorStop(1, 'rgba(5,7,10,0.20)');
      context.fillStyle = edgeShade;
      context.fillRect(0, 0, 512, 288);
    });
    const edge = new THREE.Mesh(
      new THREE.PlaneGeometry(10, 5.6),
      new THREE.MeshBasicMaterial({
        map: edgeTexture, transparent: true, opacity: 0.34, depthWrite: false,
        blending: THREE.AdditiveBlending, toneMapped: false,
      }),
    );
    edge.position.z = -0.275;
    edge.renderOrder = -6;

    const glowTexture = this.canvasTexture(256, 256, context => {
      const glow = context.createRadialGradient(128, 128, 2, 128, 128, 126);
      glow.addColorStop(0, 'rgba(255,234,196,0.20)');
      glow.addColorStop(0.35, 'rgba(231,190,128,0.075)');
      glow.addColorStop(1, 'rgba(231,190,128,0)');
      context.fillStyle = glow;
      context.fillRect(0, 0, 256, 256);
    });
    const glow = new THREE.Mesh(
      new THREE.PlaneGeometry(2.35, 1.28),
      new THREE.MeshBasicMaterial({
        map: glowTexture, transparent: true, opacity: 0.06, depthWrite: false,
        blending: THREE.AdditiveBlending, toneMapped: false,
      }),
    );
    glow.position.set(0, 0.02, -0.265);
    glow.renderOrder = -5.5;

    const dustRandom = paperRandom(0xD057);
    const dustCount = 110;
    const dustPositions = new Float32Array(dustCount * 3);
    const dustColors = new Float32Array(dustCount * 3);
    const dustSeeds = new Float32Array(dustCount * 4);
    const dustPalette = [new THREE.Color(INK), new THREE.Color(BLUE), new THREE.Color(RED), new THREE.Color(YELLOW)];
    for (let i = 0; i < dustCount; i++) {
      dustSeeds[i * 4] = dustRandom();
      dustSeeds[i * 4 + 1] = dustRandom();
      dustSeeds[i * 4 + 2] = dustRandom();
      dustSeeds[i * 4 + 3] = dustRandom();
      const color = dustPalette[i % 7 === 0 ? 1 + (i % 3) : 0].clone().multiplyScalar(0.45 + dustRandom() * 0.5);
      dustColors[i * 3] = color.r;
      dustColors[i * 3 + 1] = color.g;
      dustColors[i * 3 + 2] = color.b;
    }
    const dustGeometry = new THREE.BufferGeometry();
    dustGeometry.setAttribute('position', new THREE.BufferAttribute(dustPositions, 3));
    dustGeometry.setAttribute('color', new THREE.BufferAttribute(dustColors, 3));
    const dust = new THREE.Points(dustGeometry, new THREE.PointsMaterial({
      size: 0.014, vertexColors: true, transparent: true, opacity: 0.42,
      depthWrite: false, sizeAttenuation: true, toneMapped: false,
    }));
    dust.frustumCulled = false;
    dust.renderOrder = -1;

    const vignette = document.createElement('div');
    vignette.style.cssText = 'position:absolute;inset:0;pointer-events:none;z-index:0;background:radial-gradient(ellipse at 50% 46%,transparent 38%,rgba(5,7,10,.16) 66%,rgba(5,7,10,.44) 100%)';
    this.overlay.prepend(vignette);

    this.art.add(fibers, grain, edge, glow, dust);
    this.paper = { fibers, grain, edge, glow, dust, dustSeeds };
  }

  private buildWipe() {
    const ghost = document.createElement('div');
    ghost.style.cssText = `position:absolute;top:-9%;bottom:-9%;left:0;width:76%;display:none;pointer-events:none;z-index:2;background:linear-gradient(90deg,transparent 0%,rgba(17,22,27,0) 52%,rgba(17,22,27,.5) 82%,rgba(82,123,146,.2) 95%,transparent 100%);filter:blur(16px);will-change:transform`;
    this.overlay.append(ghost);
    this.wipeGhost = ghost;
    const wipe = document.createElement('div');
    wipe.style.cssText = `position:absolute;top:-6%;bottom:-6%;left:0;width:64%;display:none;pointer-events:none;z-index:3;overflow:visible;background:linear-gradient(90deg,rgba(11,15,19,0),rgba(11,15,19,.9) 22%,rgba(17,22,27,.94) 78%,rgba(17,22,27,0));will-change:transform`;
    const edge = document.createElement('div');
    edge.style.cssText = `position:absolute;top:0;right:0;bottom:0;width:8px;opacity:0.78;background:linear-gradient(90deg,${RED} 0 3px,${YELLOW} 3px 6px,${BLUE} 6px 8px)`;
    const pen = document.createElement('div');
    pen.style.cssText = `position:absolute;top:50%;right:-26px;width:52px;height:52px;transform:translateY(-50%);border-radius:50%;background:radial-gradient(circle,rgba(231,222,204,.72),rgba(166,83,72,.3) 34%,transparent 68%);filter:blur(1px)`;
    wipe.append(edge, pen);
    this.overlay.append(wipe);
    this.wipe = wipe;
  }

  private buildRail() {
    const group = new THREE.Group();
    group.position.z = 0.118;
    const track = lineObject([new THREE.Vector3(-1.52, -0.648, 0), new THREE.Vector3(1.52, -0.648, 0)], INK, 0.16, 0);
    const ticks: THREE.Line[] = [];
    for (let i = 0; i < 5; i++) {
      const x = -1.5 + i * 0.75;
      const tick = lineObject([
        new THREE.Vector3(x, -0.66, 0.001),
        new THREE.Vector3(x, -0.636, 0.001),
      ], INK, 0.34, 0.002);
      ticks.push(tick);
      group.add(tick);
    }
    const head = bead(-1.5, -0.648, 0.015, YELLOW, 0.012);
    const halo = ring(0, 0, 0.034, 0.006, YELLOW, 0.7, 0.01);
    halo.position.set(-1.5, -0.648, 0.008);
    group.add(track, head, halo);
    this.art.add(group);
    this.rail = { track, ticks, head, halo };
  }

  private buildFrame() {
    for (const sx of [-1, 1]) {
      for (const sy of [-1, 1]) {
        const x = sx * 1.62;
        const y = sy * 0.665;
        this.art.add(segmentObject([
          new THREE.Vector3(x, y - sy * 0.095, -0.2),
          new THREE.Vector3(x, y, -0.2),
          new THREE.Vector3(x - sx * 0.095, y, -0.2),
        ], INK, 0.2));
      }
    }
    [RED, YELLOW, BLUE].forEach((color, i) => {
      const x = -1.655 + i * 0.035;
      this.art.add(polygon([
        new THREE.Vector3(x, 0.805),
        new THREE.Vector3(x + 0.024, 0.805),
        new THREE.Vector3(x + 0.024, 0.829),
        new THREE.Vector3(x, 0.829),
      ], color, 1, -0.1));
    });
    const header = this.text(this.overlay, 'OLIVER BYRNE · EUCLID · 1847', -1.57, 0.817);
    header.style.fontSize = 'clamp(9px,0.62vw,13px)';
    header.style.letterSpacing = '0.17em';
    header.style.fontWeight = '500';
  }

  private buildDimension() {
    const plate = this.makePlate('dimension');
    const { group, overlay } = plate;
    this.plateTitle(overlay, '\\mathrm{DIMENSION}', RED);
    const rule = this.keywordRule(overlay, -1.57, 0.492, 146);
    this.eq(overlay, '0D\\ \\longrightarrow\\ 1D\\ \\longrightarrow\\ 2D\\ \\longrightarrow\\ 3D', 0, -0.475, true, 'center');
    this.text(overlay, 'A SET OF POINTS ACQUIRES EXTENT', 0, -0.595, 'center', 'byrne-caption');

    const stationX = DIMENSION_STATIONS;
    const names = ['POINT', 'LINE', 'PLANE', 'SOLID'];
    const dimensions = ['\\mathbb{R}^0', '\\mathbb{R}^1', '\\mathbb{R}^2', '\\mathbb{R}^3'];
    const labels: HTMLElement[] = [];
    stationX.forEach((x, i) => {
      labels.push(this.eq(overlay, dimensions[i], x, 0.36, false, 'center', 'byrne-dimension'));
      const name = this.text(overlay, names[i], x, -0.205, 'center', 'byrne-station');
      name.style.fontWeight = '500';
      labels.push(name);
    });

    const pointStage = new THREE.Group();
    pointStage.position.set(stationX[0], 0.035, 0);
    group.add(pointStage);
    const center = bead(0, 0, 0.072, RED, 0.12);
    const pointRing = Array.from({ length: 65 }, (_, i) => {
      const angle = i / 64 * TAU;
      return new THREE.Vector3(Math.cos(angle) * 0.115, Math.sin(angle) * 0.115);
    });
    pointStage.add(center, stroke(pointRing, 0.009, INK, 1, 0.1));
    const offsets = [
      [-0.44, 0.16], [0.52, 0.2], [-0.3, -0.36], [0.38, -0.32], [0.02, 0.54], [-0.55, -0.1],
      [0.58, -0.04], [0.14, -0.54], [-0.15, 0.4], [0.26, 0.42],
    ];
    const colors = [YELLOW, BLUE, BLUE, RED, YELLOW, RED, BLUE, YELLOW, RED, BLUE];
    const dots = offsets.map(([x, y], i) => {
      const point = bead(x, y, 0.026, colors[i], 0.11);
      (point.material as THREE.MeshBasicMaterial).transparent = true;
      point.userData.offset = new THREE.Vector3(x, y, 0);
      pointStage.add(point);
      return point;
    });

    const lineGroup = new THREE.Group();
    lineGroup.position.set(stationX[1], 0.035, 0);
    const lineStock = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.048, 0.052), material(YELLOW));
    lineStock.position.z = 0.012;
    lineStock.scale.x = 0.001;
    lineStock.material.depthWrite = true;
    lineStock.renderOrder = 2;
    lineGroup.add(lineStock);
    const lineStrokes = [
      stroke([new THREE.Vector3(-0.28, 0), new THREE.Vector3(0.28, 0)], 0.048, YELLOW, 1, 0.04),
      stroke([new THREE.Vector3(-0.28, 0), new THREE.Vector3(0.28, 0)], 0.011, INK, 1, 0.052),
    ];
    const lineEndpoints = [dot(-0.28, 0, 0.026, BLUE, 0.08), dot(0.28, 0, 0.026, RED, 0.08)];
    lineGroup.add(...lineStrokes, ...lineEndpoints);
    const lineHead = dot(stationX[1] - 0.28, 0.035, 0.021, BLUE, 0.16);
    const inkTrail = [0, 1, 2].map(i => {
      const mark = bead(stationX[1] - 0.28, 0.035, 0.014, [BLUE, YELLOW, RED][i], 0.06);
      mark.visible = false;
      group.add(mark);
      return mark;
    });
    group.add(lineGroup, lineHead);

    const planeGroup = new THREE.Group();
    planeGroup.position.set(stationX[2], 0.035, 0);
    const planePoints = [
      new THREE.Vector3(-0.27, 0.18),
      new THREE.Vector3(0.18, 0.18),
      new THREE.Vector3(0.31, -0.17),
      new THREE.Vector3(-0.14, -0.17),
    ];
    const planeSlab = extrudedPolygon(planePoints, 0.055, BLUE, CHARCOAL);
    planeGroup.add(planeSlab);
    const planeFaceA = polygon([planePoints[0], planePoints[1], planePoints[2]], YELLOW, 1, 0.032);
    const planeFaceB = polygon([planePoints[0], planePoints[2], planePoints[3]], RED, 1, 0.033);
    planeFaceA.renderOrder = 3;
    planeFaceB.renderOrder = 3;
    planeGroup.add(planeFaceA, planeFaceB);
    planeGroup.add(stroke([...planePoints, planePoints[0]], 0.011, INK, 1, 0.05));
    planeGroup.add(lineObject([planePoints[0], planePoints[2]], INK, 0.9, 0.06));
    const planeBasis = [vectorArrow(YELLOW), vectorArrow(RED)];
    const planeBasisVectors = [
      [new THREE.Vector3(-0.22, -0.135, 0.085), new THREE.Vector3(0.21, -0.135, 0.085)],
      [new THREE.Vector3(-0.22, -0.135, 0.085), new THREE.Vector3(-0.22, 0.145, 0.085)],
    ] as const;
    planeBasis.forEach((item, i) => {
      item.group.userData.from = planeBasisVectors[i][0];
      item.group.userData.to = planeBasisVectors[i][1];
      planeGroup.add(item.group);
    });
    const planeGhosts = [1.22, 1.46].map((scale, i) => {
      const points = planePoints.map(point => new THREE.Vector3(point.x * scale, point.y * scale, 0.072));
      const ghost = lineObject([...points, points[0]], i === 0 ? BLUE : RED, 0.1, 0.072);
      ghost.visible = false;
      planeGroup.add(ghost);
      return ghost;
    });
    group.add(planeGroup);

    const cubeGroup = new THREE.Group();
    cubeGroup.position.set(stationX[3], 0.035, 0);
    cubeGroup.userData.basePosition = cubeGroup.position.clone();
    cubeGroup.rotation.set(-0.42, 0.59, 0.02);
    const cubeMaterials = [RED, RED, YELLOW, YELLOW, BLUE, BLUE].map(color => {
      const face = material(color);
      face.side = THREE.FrontSide;
      face.depthWrite = true;
      return face;
    });
    const cube = new THREE.Mesh(new THREE.BoxGeometry(0.39, 0.39, 0.39), cubeMaterials);
    cube.renderOrder = 2;
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(cube.geometry), new THREE.LineBasicMaterial({
      color: INK,
      depthWrite: false,
      toneMapped: false,
    }));
    edges.renderOrder = 5;
    cubeGroup.add(cube, edges);
    const cubeGhosts = [1.2, 1.42].map((scale, i) => {
      const ghost = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(0.39, 0.39, 0.39)),
        new THREE.LineBasicMaterial({
          color: i === 0 ? BLUE : YELLOW, transparent: true, opacity: 0.12, depthWrite: false, toneMapped: false,
        }),
      );
      ghost.scale.setScalar(scale);
      ghost.rotation.set(i * 0.12, i === 0 ? 0.14 : -0.16, -i * 0.08);
      ghost.renderOrder = 4;
      ghost.visible = false;
      cubeGroup.add(ghost);
      return ghost;
    });
    const solidBasis = [vectorArrow(BLUE), vectorArrow(YELLOW), vectorArrow(RED)];
    const solidBasisVectors = [
      [new THREE.Vector3(-0.195, -0.195, 0.205), new THREE.Vector3(0.16, -0.195, 0.205)],
      [new THREE.Vector3(-0.195, -0.195, 0.205), new THREE.Vector3(-0.195, 0.16, 0.205)],
      [new THREE.Vector3(-0.195, -0.195, 0.205), new THREE.Vector3(-0.195, -0.195, -0.17)],
    ] as const;
    solidBasis.forEach((item, i) => {
      item.group.userData.from = solidBasisVectors[i][0];
      item.group.userData.to = solidBasisVectors[i][1];
      cubeGroup.add(item.group);
    });
    group.add(cubeGroup);
    const basisLabels = [
      this.eq(overlay, 'e_1', 0.25, -0.12, false, 'center', 'byrne-basis'),
      this.eq(overlay, 'e_2', -0.28, 0.16, false, 'center', 'byrne-basis'),
      this.eq(overlay, 'e_1', 1.08, -0.15, false, 'center', 'byrne-basis'),
      this.eq(overlay, 'e_2', 0.95, 0.18, false, 'center', 'byrne-basis'),
      this.eq(overlay, 'e_3', 1.0, -0.18, false, 'center', 'byrne-basis'),
    ];
    [YELLOW, RED, BLUE, YELLOW, RED].forEach((color, i) => {
      basisLabels[i].style.color = color;
      basisLabels[i].style.fontSize = 'clamp(10px,0.85vw,15px)';
    });

    const arrows = [
      arrow(new THREE.Vector3(-1.05, 0.035, 0), new THREE.Vector3(-0.79, 0.035, 0)),
      arrow(new THREE.Vector3(-0.1, 0.035, 0), new THREE.Vector3(0.08, 0.035, 0)),
      arrow(new THREE.Vector3(0.83, 0.035, 0), new THREE.Vector3(1.02, 0.035, 0)),
    ];
    arrows.forEach(item => group.add(item));

    const construction = new THREE.Group();
    construction.add(dashedLine(new THREE.Vector3(-1.46, 0.035), new THREE.Vector3(1.46, 0.035), INK, 0.18, 0.035, 0.045, 0));
    stationX.forEach(x => construction.add(dashedLine(
      new THREE.Vector3(x, -0.285), new THREE.Vector3(x, 0.29), INK, 0.16, 0.025, 0.04, 0,
    )));
    const compass = new THREE.Group();
    compass.position.set(0, 0, 0);
    const compassArc = Array.from({ length: 97 }, (_, i) => {
      const angle = -0.42 + i / 96 * TAU * 1.38;
      return new THREE.Vector3(Math.cos(angle) * 0.15, Math.sin(angle) * 0.15);
    });
    const compassTicks: THREE.Vector3[] = [];
    for (let i = 0; i < 24; i++) {
      const angle = i / 24 * TAU;
      compassTicks.push(
        new THREE.Vector3(Math.cos(angle) * 0.137, Math.sin(angle) * 0.137),
        new THREE.Vector3(Math.cos(angle) * 0.154, Math.sin(angle) * 0.154),
      );
    }
    compass.add(
      ring(0, 0, 0.103, 0.005, INK, 0.3, 0.02),
      stroke(compassArc, 0.008, YELLOW, 0.82, 0.05),
      segmentObject(compassTicks, BLUE, 0.5, 0.04),
    );
    const compassNeedle = spatialRod(INK, 0.88);
    const compassPencil = spatialRod(BLUE, 0.92);
    const compassHinge = bead(0, 0, 0.026, YELLOW, 0.18);
    placeRod(compassNeedle, new THREE.Vector3(0, 0, 0.18), new THREE.Vector3(-0.075, 0.02, -0.08), 0.008);
    placeRod(compassPencil, new THREE.Vector3(0, 0, 0.18), new THREE.Vector3(0.12, 0.035, 0.06), 0.007);
    compass.add(compassNeedle, compassPencil, compassHinge);
    const scan = unitSegment(BLUE, 0.007, 0.42, 0.06);
    const scanHead = dot(0, 0.305, 0.014, YELLOW, 0.12);
    const lineTraveler = dot(stationX[1] - 0.28, 0.035, 0.019, BLUE, 0.17);

    const planeGridPoints: THREE.Vector3[] = [];
    for (let i = 1; i < 4; i++) {
      const f = i / 4;
      const top = new THREE.Vector3().lerpVectors(planePoints[0], planePoints[1], f);
      const bottom = new THREE.Vector3().lerpVectors(planePoints[3], planePoints[2], f);
      const left = new THREE.Vector3().lerpVectors(planePoints[0], planePoints[3], f);
      const right = new THREE.Vector3().lerpVectors(planePoints[1], planePoints[2], f);
      planeGridPoints.push(top, bottom, left, right);
    }
    const planeGrid = segmentObject(planeGridPoints, INK, 0.38, 0.065);
    const planeScan = unitSegment(YELLOW, 0.009, 0.72, 0.14);
    planeGroup.add(planeGrid, planeScan);

    const solidScan = unitSegment(YELLOW, 0.009, 0.72, 0.2);
    cubeGroup.add(solidScan);
    const morphPoints = Array.from({ length: 73 }, (_, i) => {
      const u = i / 72;
      return new THREE.Vector3(-1.45 + 2.9 * u, -0.27 - Math.sin(Math.PI * u) * 0.03, 0.055);
    });
    const morphArc = lineObject(morphPoints, YELLOW, 0.16, 0.055);
    const morphTicks = segmentObject(
      stationX.flatMap(x => [
        new THREE.Vector3(x, -0.292, 0.056),
        new THREE.Vector3(x, -0.252, 0.056),
      ]),
      INK, 0.3, 0.056,
    );
    const morphRider = bead(-1.45, -0.27, 0.014, YELLOW, 0.068);
    const morphHalo = ring(0, 0, 0.024, 0.005, YELLOW, 0.7, 0.064);
    morphHalo.position.copy(morphRider.position);
    group.add(morphArc, morphTicks, morphRider, morphHalo);
    pointStage.add(compass);
    group.add(construction, scan, scanHead, lineTraveler);
    this.dimension = {
      dots, center, pointStage, line: lineGroup, lineStock, lineStrokes, lineEndpoints, lineHead, plane: planeGroup, planeSlab, planeBasis,
      cube: cubeGroup, solidBasis, basisLabels, labels, arrows, rule,
      construction, compass, compassNeedle, compassPencil, compassHinge, scan, scanHead, lineTraveler, planeScan, solidScan,
      inkTrail, planeGhosts, cubeGhosts, morphArc, morphRider, morphHalo,
    };
  }

  private buildCircle() {
    const plate = this.makePlate('circle');
    const { group, overlay } = plate;
    // Keep the headline clear of the circle, its tick ring and the orbiting point label.
    const title = this.plateTitle(overlay, '\\mathrm{CIRCUMFERENCE}', RED, 0.08, 0.555);
    this.keywordRule(overlay, 0.08, 0.492, 190);
    this.eq(overlay, 'x^2+y^2=1', 1.57, 0.555, true, 'right');
    this.text(overlay, 'UNIT CIRCLE · r = 1', -1.57, -0.595, 'left', 'byrne-caption');

    const cx = CIRCLE_CX;
    const cy = CIRCLE_CY;
    const radius = CIRCLE_RADIUS;
    group.add(
      sector(cx, cy, radius, 0, Math.PI / 2, RED),
      sector(cx, cy, radius, Math.PI / 2, Math.PI, YELLOW),
      sector(cx, cy, radius, Math.PI, Math.PI * 1.5, BLUE),
      sector(cx, cy, radius, Math.PI * 1.5, TAU, YELLOW),
    );
    group.add(lineObject([new THREE.Vector3(cx - radius - 0.11, cy), new THREE.Vector3(cx + radius + 0.12, cy)], INK, 0.72, 0.04));
    group.add(lineObject([new THREE.Vector3(cx, cy - radius - 0.1), new THREE.Vector3(cx, cy + radius + 0.12)], INK, 0.72, 0.04));
    const circlePath = Array.from({ length: 257 }, (_, i) => {
      const angle = i / 256 * TAU;
      return new THREE.Vector3(cx + Math.cos(angle) * radius, cy + Math.sin(angle) * radius);
    });
    const arc = torusRibbon(radius, CIRCLE_RING_TUBE, 192, 10);
    arc.position.set(cx, cy, 0.064);
    (arc.material as THREE.MeshBasicMaterial).transparent = true;
    const shadowArc = torusRibbon(radius + 0.013, 0.009, 192, 8);
    shadowArc.position.set(cx + 0.005, cy, 0.063);
    (shadowArc.material as THREE.MeshBasicMaterial).transparent = true;
    (shadowArc.material as THREE.MeshBasicMaterial).color.set(INK);
    const circleCore = stroke(circlePath, 0.012, INK, 1, 0.07);
    (circleCore.material as THREE.MeshBasicMaterial).transparent = true;
    circleCore.renderOrder = 4;
    group.add(shadowArc, arc, circleCore);
    const xLabel = this.eq(overlay, 'x', cx + radius + 0.16, cy + 0.105, false, 'center');
    const yLabel = this.eq(overlay, 'y', cx - 0.005, cy + radius + 0.13, false, 'center');
    const radiusLabel = this.eq(overlay, 'r=1', cx + radius * 0.5, cy - 0.045, false, 'center', 'byrne-annotation');
    const pointLabel = this.eq(overlay, '(\\cos\\theta,\\sin\\theta)', cx + radius, cy + 0.075, false, 'center', 'byrne-annotation');
    const angleLabel = this.text(overlay, 'θ=0.00π', 1.57, 0.435, 'right', 'byrne-angle');
    for (const label of [radiusLabel, pointLabel, angleLabel]) {
      label.style.fontSize = 'clamp(10px,0.9vw,16px)';
      label.style.color = BLUE;
    }
    pointLabel.style.textShadow = '0 1px 6px #000, 0 0 12px #000';
    const rolloutTitle = this.text(overlay, 'CURRENT ARC · r = 1', 1.57, 0.335, 'right', 'byrne-caption');
    rolloutTitle.style.color = BLUE;
    const rollout = this.text(overlay, '', 1.57, 0.235, 'right', 'byrne-rollout');
    rollout.style.whiteSpace = 'pre';
    rollout.style.fontFamily = "'IBM Plex Mono',monospace";
    rollout.style.fontSize = 'clamp(10px,0.78vw,14px)';
    rollout.style.lineHeight = '1.5';
    rollout.style.letterSpacing = '0.03em';
    rollout.style.textTransform = 'none';
    rollout.style.color = INK;

    const radiusLine = lineObject([new THREE.Vector3(cx, cy), new THREE.Vector3(cx + radius, cy)], INK, 0.95, 0.09);
    const projectionX = lineObject([new THREE.Vector3(cx + radius, cy), new THREE.Vector3(cx + radius, cy)], BLUE, 0.8, 0.08);
    const projectionY = lineObject([new THREE.Vector3(cx, cy), new THREE.Vector3(cx + radius, cy)], RED, 0.8, 0.08);
    const chord = lineObject([new THREE.Vector3(cx + radius, cy), new THREE.Vector3(cx + radius, cy)], YELLOW, 0.42, 0.085);
    chord.visible = false;
    // Chord and live s=rθ readout share the same wrapped angle as the orbiting point.
    const movingPoint = bead(cx + radius, cy, 0.035, RED, 0.13);
    const compassNeedle = spatialRod(INK, 0.84);
    const compassPencil = spatialRod(BLUE, 0.92);
    const compassHinge = bead(cx, cy + 0.235, 0.027, YELLOW, 0.22);
    const compassTip = bead(cx + radius, cy, 0.021, BLUE, 0.14);
    placeRod(compassNeedle, compassHinge.position, new THREE.Vector3(cx, cy, 0.055), 0.008);
    placeRod(compassPencil, compassHinge.position, compassTip.position, 0.007);
    group.add(radiusLine, projectionX, projectionY, chord, movingPoint, compassNeedle, compassPencil, compassHinge, compassTip);

    const lineX = CIRCLE_TANGENT_X;
    const lineY = CIRCLE_TANGENT_Y;
    const length = CIRCLE_UNROLL_LENGTH;
    const endX = lineX + length;
    // The tangent begins at the circle's bottom vertex and runs horizontally to
    // the right; the strip hangs below it, so no part enters the disc. The rule
    // sits in front of the ring so it reads as touching the vertex itself.
    group.add(lineObject([new THREE.Vector3(lineX, lineY, 0.063), new THREE.Vector3(endX, lineY, 0.063)], INK, 0.35, 0.063));
    const unroll = extrudedPolygon([
      new THREE.Vector3(0, 0),
      new THREE.Vector3(length, 0),
      new THREE.Vector3(length, -0.046),
      new THREE.Vector3(0, -0.046),
    ], 0.018, YELLOW, YELLOW);
    unroll.position.set(lineX, lineY, 0.062);
    unroll.scale.set(0.001, 1, 1);
    if (unroll.children[1]) unroll.children[1].visible = false;
    const endpoint = dot(endX - 0.023, lineY - 0.023, 0.033, RED, 0.11);
    const unrollHalo = ring(0, 0, 0.052, 0.008, YELLOW, 0.8, 0.12);
    unrollHalo.position.set(endX - 0.023, lineY - 0.023, 0);
    group.add(unroll, endpoint, unrollHalo);
    const unrollLabels = [0, Math.PI, TAU].map((_value, i) => {
      const x = lineX + length * i * 0.5;
      return this.eq(overlay, i === 0 ? '0' : i === 1 ? '\\pi' : '2\\pi', x, lineY - 0.175, false, 'center');
    });
    const unrollTicks: THREE.Line[] = [];
    for (let i = 0; i <= 16; i++) {
      const x = lineX + length * i / 16;
      const major = i % 4 === 0;
      const tick = lineObject([
        new THREE.Vector3(x, lineY - 0.052, 0.062),
        new THREE.Vector3(x, lineY - (major ? 0.095 : 0.075), 0.062),
      ], i % 4 === 0 ? YELLOW : INK, 0.1, 0.05);
      unrollTicks.push(tick);
      group.add(tick);
    }
    const sweepTrails = [0, 1, 2].map(i => {
      const trail = lineObject(
        [new THREE.Vector3(cx, cy, 0.075), new THREE.Vector3(cx + radius, cy, 0.075)],
        [BLUE, YELLOW, RED][i], 0.2 - i * 0.05, 0.075,
      );
      group.add(trail);
      return trail;
    });
    this.eq(overlay, 'C=2\\pi r=2\\pi', 1.52, -0.645, true, 'right');

    const construction = new THREE.Group();
    construction.position.set(cx, cy, 0);
    const constructionTicks: THREE.Vector3[] = [];
    for (let i = 0; i < 36; i++) {
      const angle = i / 36 * TAU;
      const inner = i % 3 === 0 ? 0.535 : 0.55;
      constructionTicks.push(
        new THREE.Vector3(Math.cos(angle) * inner, Math.sin(angle) * inner),
        new THREE.Vector3(Math.cos(angle) * 0.575, Math.sin(angle) * 0.575),
      );
    }
    const compassArcPoints = Array.from({ length: 129 }, (_, i) => {
      const angle = 0.5 + i / 128 * (3.85 - 0.5);
      return new THREE.Vector3(Math.cos(angle) * 0.615, Math.sin(angle) * 0.615);
    });
    const compassArc = stroke(compassArcPoints, 0.012, YELLOW, 0.78, 0.075);
    const outerRingPoints = Array.from({ length: 97 }, (_, i) => {
      const angle = 0.5 + i / 96 * (TAU - 1.0);
      return new THREE.Vector3(Math.cos(angle) * 0.615, Math.sin(angle) * 0.615);
    });
    const outerRing = stroke(outerRingPoints, 0.004, BLUE, 0.25, 0.015);
    construction.add(
      ring(0, 0, 0.535, 0.005, INK, 0.24, 0.01),
      outerRing,
      segmentObject(constructionTicks, INK, 0.36, 0.025),
      compassArc,
    );
    const unrollGuide = lineObject([new THREE.Vector3(lineX, lineY), new THREE.Vector3(endX, lineY)], BLUE, 0.34, 0.062);
    const unrollTracer = dot(lineX, lineY - 0.023, 0.02, YELLOW, 0.16);
    const orbitHalo = ring(0, 0, 0.061, 0.007, INK, 0.52, 0.14);
    group.add(construction, unrollGuide, unrollTracer, orbitHalo);
    this.circle = {
      arc, unroll, endpoint, unrollHalo, movingPoint, radius: radiusLine, projectionX, projectionY,
      compass: { needle: compassNeedle, pencil: compassPencil, hinge: compassHinge, tip: compassTip },
      construction, compassArc, unrollGuide, unrollTracer, chord, orbitHalo, radiusLabel, pointLabel, angleLabel, xLabel, yLabel, rollout,
      shadowArc, sweepTrails, unrollTicks, unrollLabels, title,
    };
  }

  private buildSine() {
    const plate = this.makePlate('sine');
    const { group, overlay } = plate;
    this.plateTitle(overlay, '\\mathrm{TANGENTS}', RED);
    this.keywordRule(overlay, -1.57, 0.492, 150);
    this.eq(overlay, 'y=\\sin\\theta', 1.57, 0.555, true, 'right');
    this.text(overlay, '81 TANGENTS · ONE ENVELOPE', 1.57, 0.425, 'right', 'byrne-caption');
    const count = this.text(overlay, 'DRAWN 00 / 81', 1.57, 0.335, 'right', 'byrne-count');
    count.style.fontVariantNumeric = 'tabular-nums';
    this.text(overlay, 'TANGENT FAMILY → SINE ENVELOPE', -1.57, 0.425, 'left', 'byrne-caption');

    const cy = 0.015;
    const xExtent = 1.35;
    const yScale = 0.445;
    group.add(lineObject([new THREE.Vector3(-1.49, cy), new THREE.Vector3(1.49, cy)], INK, 0.78, 0.04));
    group.add(lineObject([new THREE.Vector3(0, -0.53), new THREE.Vector3(0, 0.54)], INK, 0.78, 0.04));
    group.add(dashedLine(new THREE.Vector3(-xExtent, cy + yScale), new THREE.Vector3(xExtent, cy + yScale), INK, 0.14, 0.035, 0.045, 0.01));
    group.add(dashedLine(new THREE.Vector3(-xExtent, cy - yScale), new THREE.Vector3(xExtent, cy - yScale), INK, 0.14, 0.035, 0.045, 0.01));

    const sinePoints = Array.from({ length: 321 }, (_, i) => {
      const theta = -Math.PI + i / 320 * TAU;
      return new THREE.Vector3(theta / Math.PI * xExtent, cy + Math.sin(theta) * yScale, sineZ(theta));
    });
    const underlay = stroke(sinePoints, 0.042, YELLOW, 0.95);
    const curve = new THREE.Mesh(
      new THREE.TubeGeometry(new THREE.CatmullRomCurve3(sinePoints), 320, 0.012, 6, false),
      material(INK),
    );
    (curve.material as THREE.MeshBasicMaterial).transparent = true;
    curve.renderOrder = 4;
    group.add(underlay, curve);

    const tangentPositions: number[] = [];
    const tangentColors: number[] = [];
    const palette = [new THREE.Color(BLUE), new THREE.Color(RED), new THREE.Color(YELLOW)];
    for (let i = 0; i < TANGENT_COUNT; i++) {
      const theta = -Math.PI + i / (TANGENT_COUNT - 1) * TAU;
      if (!clippedTangent(theta, -Math.PI, Math.PI, -1.08, 1.08)) continue;
      const clipped = TANGENT_CLIP;
      const color = palette[i % 3];
      const tangentZ = sineZDot(theta);
      for (const [x, y] of [[clipped.x, clipped.y], [clipped.z, clipped.w]]) {
        tangentPositions.push(x / Math.PI * xExtent, cy + y * yScale, sineZ(theta) + tangentZ * (x - theta) + 0.025);
        tangentColors.push(color.r, color.g, color.b);
      }
    }
    const tangentGeometry = new THREE.BufferGeometry();
    tangentGeometry.setAttribute('position', new THREE.Float32BufferAttribute(tangentPositions, 3));
    tangentGeometry.setAttribute('color', new THREE.Float32BufferAttribute(tangentColors, 3));
    const tangents = new THREE.LineSegments(tangentGeometry, new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.4,
      depthWrite: false,
      toneMapped: false,
    }));
    tangents.renderOrder = 2;
    group.add(tangents);
    const tangentPlaneCount = Math.ceil(TANGENT_COUNT / 4);
    const tangentPlanes = new THREE.InstancedMesh(new THREE.PlaneGeometry(0.26, 0.15), material(BLUE, 0.035), tangentPlaneCount);
    const planeDummy = new THREE.Object3D();
    const dx = xExtent / Math.PI;
    for (let planeIndex = 0; planeIndex < tangentPlaneCount; planeIndex++) {
      const theta = -Math.PI + planeIndex * 4 / (TANGENT_COUNT - 1) * TAU;
      const tangent = new THREE.Vector3(dx, Math.cos(theta) * yScale, sineZDot(theta)).normalize();
      const normal = new THREE.Vector3().crossVectors(WORLD_Z, tangent).normalize();
      const bitangent = new THREE.Vector3().crossVectors(normal, tangent).normalize();
      const basis = new THREE.Matrix4().makeBasis(tangent, bitangent, normal);
      planeDummy.position.set(theta / Math.PI * xExtent, cy + Math.sin(theta) * yScale, sineZ(theta));
      planeDummy.quaternion.setFromRotationMatrix(basis);
      planeDummy.updateMatrix();
      tangentPlanes.setMatrixAt(planeIndex, planeDummy.matrix);
    }
    tangentPlanes.count = 0;
    tangentPlanes.instanceMatrix.needsUpdate = true;
    tangentPlanes.frustumCulled = false;
    tangentPlanes.renderOrder = 1;
    group.add(tangentPlanes);

    const ticks: Array<[number, string]> = [
      [-Math.PI, '-\\pi'], [-Math.PI / 2, '-\\frac{\\pi}{2}'], [0, '0'],
      [Math.PI / 2, '\\frac{\\pi}{2}'], [Math.PI, '\\pi'],
    ];
    for (const [theta, tex] of ticks) {
      const x = theta / Math.PI * xExtent;
      group.add(lineObject([new THREE.Vector3(x, cy - 0.025), new THREE.Vector3(x, cy + 0.025)], INK, 0.7, 0.05));
      this.eq(overlay, tex, x, -0.535, false, 'center');
    }
    this.eq(overlay, '1', 0.075, cy + yScale, false, 'left');
    this.eq(overlay, '-1', 0.075, cy - yScale, false, 'left');
    this.eq(overlay, 'y=\\sin\\theta_0+\\cos\\theta_0(\\theta-\\theta_0)', -1.57, -0.61, false, 'left');

    const highlight = unitSegment(RED, 0.014, 0.95, 0.16);
    const axisPoints: THREE.Vector3[] = [];
    for (let i = 0; i <= 24; i++) {
      const x = -xExtent + i / 24 * xExtent * 2;
      axisPoints.push(
        new THREE.Vector3(x, cy - 0.011, 0.045),
        new THREE.Vector3(x, cy + 0.011, 0.045),
      );
    }
    for (let i = 0; i <= 8; i++) {
      const y = cy - yScale + i / 8 * yScale * 2;
      axisPoints.push(
        new THREE.Vector3(-0.012, y, 0.045),
        new THREE.Vector3(0.012, y, 0.045),
      );
    }
    const axisTicks = segmentObject(axisPoints, INK, 0.16, 0.045);
    const curveHalo = ring(0, 0, 0.045, 0.006, BLUE, 0.72, 0.175);
    curveHalo.visible = false;
    const sparks = [RED, YELLOW].map(color => {
      const spark = bead(0, cy, 0.016, color, 0.165);
      spark.visible = false;
      return spark;
    });
    const envelope = unitSegment(YELLOW, 0.052, 0.78, 0.13);
    const envelopeCore = unitSegment(INK, 0.009, 0.92, 0.14);
    const tangentPlate = planePatch(0.5, 0.28, BLUE);
    const contactRing = ring(0, 0, 0.052, 0.009, YELLOW, 0.86, 0.15);
    const point = bead(0, cy, 0.034, RED, 0.18);
    const curveHead = bead(-1.35, cy, 0.023, BLUE, 0.17);
    const waveTrail = segmentObject(
      Array.from({ length: (SINE_TRAIL_POINTS - 1) * 2 }, () => new THREE.Vector3(0, cy)),
      YELLOW, 0.74,
    );
    waveTrail.frustumCulled = false;
    const contactGuide = lineObject([new THREE.Vector3(0, cy), new THREE.Vector3(0, cy)], BLUE, 0.42, 0.075);
    const contactDepth = lineObject([new THREE.Vector3(0, cy, 0.1), new THREE.Vector3(0, cy, -0.06)], BLUE, 0.38);
    const normalGuide = lineObject([new THREE.Vector3(0, cy), new THREE.Vector3(0, cy)], RED, 0.48, 0.1);
    const envelopeTrail = lineObject(
      Array.from({ length: ENVELOPE_POINTS }, () => new THREE.Vector3(0, cy, 0.145)),
      YELLOW, 0.9,
    );
    envelopeTrail.frustumCulled = false;
    const tangentLabel = this.text(overlay, 'm=cos θ₀', 0, 0, 'center', 'byrne-annotation');
    const normalLabel = this.text(overlay, '⊥', 0, 0, 'center', 'byrne-annotation');
    tangentLabel.style.color = RED;
    normalLabel.style.color = BLUE;
    const echoes = [BLUE, YELLOW, RED].map((color, i) => unitSegment(color, 0.009, 0.34 - i * 0.08, 0.12 + i * 0.006));
    group.add(tangentPlate, envelope, envelopeCore, envelopeTrail, highlight, contactRing, point, curveHead, waveTrail, contactGuide, contactDepth, normalGuide, ...echoes, axisTicks, curveHalo, ...sparks);
    this.sine = {
      underlay, curve, curveHead, tangents, tangentPlanes, tangentPlate, highlight, envelope, envelopeCore, envelopeTrail, contactRing, point, count,
      waveTrail, contactGuide, contactDepth, normalGuide, tangentLabel, normalLabel, echoes,
      axisTicks, curveHalo, sparks,
    };
  }

  private buildLimit() {
    const plate = this.makePlate('limit');
    const { group, overlay } = plate;
    this.plateTitle(overlay, '\\varepsilon\\text{--}N\\ \\mathrm{LIMIT}', RED);
    this.keywordRule(overlay, -1.57, 0.492, 184);
    this.eq(overlay, 'a_n=1+\\frac{(-1)^n}{2n}\\longrightarrow L=1', 1.57, 0.555, false, 'right');
    this.text(overlay, 'ε SHRINKS · N GROWS', 1.57, 0.425, 'right', 'byrne-caption');

    const centerY = limitY(1);
    const bandGeometry = new THREE.BoxGeometry(1, 1, 1);
    const band = new THREE.Mesh(bandGeometry, material(YELLOW, 0.16));
    band.position.set((LIMIT_X_MIN + LIMIT_X_MAX) * 0.5, centerY, 0.015);
    band.renderOrder = 0;
    const bandEdges = new THREE.LineSegments(new THREE.EdgesGeometry(bandGeometry), new THREE.LineBasicMaterial({
      color: YELLOW,
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
      toneMapped: false,
    }));
    bandEdges.position.copy(band.position);
    bandEdges.renderOrder = 4;
    group.add(band, bandEdges);
    const upper = lineObject([new THREE.Vector3(LIMIT_X_MIN, centerY), new THREE.Vector3(LIMIT_X_MAX, centerY)], RED, 0.85, 0.035);
    const lower = lineObject([new THREE.Vector3(LIMIT_X_MIN, centerY), new THREE.Vector3(LIMIT_X_MAX, centerY)], RED, 0.85, 0.035);
    const threshold = lineObject([new THREE.Vector3(limitX(2), LIMIT_BOTTOM), new THREE.Vector3(limitX(2), LIMIT_TOP)], BLUE, 0.72, 0.05);
    group.add(upper, lower, threshold);
    group.add(dashedLine(new THREE.Vector3(LIMIT_X_MIN, centerY), new THREE.Vector3(LIMIT_X_MAX, centerY), INK, 0.8, 0.05, 0.028, 0.06));
    this.eq(overlay, 'L=1', LIMIT_X_MAX + 0.08, centerY, false, 'left');

    const values = Array.from({ length: 64 }, (_, i) => {
      const n = i + 1;
      return 1 + (-1) ** n / (2 * n);
    });
    const path = values.map((value, i) => new THREE.Vector3(limitX(i + 1), limitY(value)));
    group.add(lineObject(path, INK, 0.16, 0.02));
    const terms = values.map((value, i) => {
      const point = bead(limitX(i + 1), limitY(value), 0.0115, INK, 0.1);
      (point.material as THREE.MeshBasicMaterial).transparent = true;
      group.add(point);
      return point;
    });

    for (const value of [0.5, 0.75, 1, 1.25, 1.5]) {
      const y = limitY(value);
      group.add(lineObject([new THREE.Vector3(LIMIT_X_MIN - 0.025, y), new THREE.Vector3(LIMIT_X_MIN, y)], INK, 0.45, 0.04));
      this.eq(overlay, String(value), LIMIT_X_MIN - 0.075, y, false, 'right');
    }
    for (const n of [1, 16, 32, 48, 64]) {
      const x = limitX(n);
      group.add(lineObject([new THREE.Vector3(x, LIMIT_BOTTOM), new THREE.Vector3(x, LIMIT_BOTTOM - 0.025)], INK, 0.45, 0.04));
      this.eq(overlay, String(n), x, -0.475, false, 'center');
    }
    this.eq(overlay, 'n', LIMIT_X_MAX + 0.08, -0.475, false, 'center');

    const counters: HTMLElement[] = [];
    for (let stage = 0; stage < LIMIT_EPSILONS.length; stage++) {
      const epsilon = LIMIT_EPSILONS[stage];
      const denominator = 2 ** (stage + 2);
      const n = Math.ceil(1 / (2 * epsilon));
      const counter = this.eq(overlay, `\\varepsilon=\\frac{1}{${denominator}},\\quad N=${n}`, 1.57, 0.285 - stage * 0.105, false, 'right', 'byrne-counter');
      counter.style.display = 'none';
      counter.style.fontSize = 'clamp(13px,1.3vw,24px)';
      counters.push(counter);
    }
    const errorLabel = this.text(overlay, '|a_N-L|=0.250000=ε', 1.57, -0.245, 'right', 'byrne-error');
    errorLabel.style.color = YELLOW;
    errorLabel.style.fontSize = 'clamp(11px,1vw,18px)';
    const nLabel = this.text(overlay, 'N=2', limitX(2), 0.435, 'center', 'byrne-n');
    nLabel.style.color = BLUE;
    const ghostBands = LIMIT_EPSILONS.map((epsilon) => {
      const height = 2 * epsilon / (LIMIT_Y_MAX - LIMIT_Y_MIN) * (LIMIT_TOP - LIMIT_BOTTOM);
      const top = centerY + height * 0.5;
      const bottom = centerY - height * 0.5;
      const ghost = lineObject([
        new THREE.Vector3(LIMIT_X_MIN, bottom, 0.012),
        new THREE.Vector3(LIMIT_X_MAX, bottom, 0.012),
        new THREE.Vector3(LIMIT_X_MAX, top, 0.012),
        new THREE.Vector3(LIMIT_X_MIN, top, 0.012),
        new THREE.Vector3(LIMIT_X_MIN, bottom, 0.012),
      ], YELLOW, 0.06, 0.012);
      ghost.visible = false;
      group.add(ghost);
      return ghost;
    });
    const epsilonBracket = segmentObject(
      Array.from({ length: 6 }, () => new THREE.Vector3(0, 0, 0.07)),
      YELLOW, 0.5, 0.07,
    );
    epsilonBracket.frustumCulled = false;
    const epsilonTag = this.eq(overlay, '\\pm\\varepsilon', LIMIT_X_MAX + 0.085, centerY, false, 'left', 'byrne-annotation');
    epsilonTag.style.color = YELLOW;
    epsilonTag.style.fontSize = 'clamp(10px,0.85vw,15px)';
    const axisTickPoints: THREE.Vector3[] = [];
    for (let n = 4; n < 64; n += 4) {
      if (n % 16 === 0) continue;
      const x = limitX(n);
      axisTickPoints.push(
        new THREE.Vector3(x, LIMIT_BOTTOM - 0.012, 0.038),
        new THREE.Vector3(x, LIMIT_BOTTOM, 0.038),
      );
    }
    for (let i = 0; i <= 8; i++) {
      const y = limitY(0.5 + i / 8);
      if (i % 2 === 0) continue;
      axisTickPoints.push(
        new THREE.Vector3(LIMIT_X_MIN - 0.013, y, 0.038),
        new THREE.Vector3(LIMIT_X_MIN, y, 0.038),
      );
    }
    const axisTicks = segmentObject(axisTickPoints, INK, 0.26, 0.038);
    group.add(epsilonBracket, axisTicks);
    this.eq(overlay, '\\forall n\\ge N:\\ |a_n-L|\\le\\varepsilon', -1.57, -0.595, false, 'left');
    this.eq(overlay, 'N=\\left\\lceil\\frac{1}{2\\varepsilon}\\right\\rceil', 1.57, -0.595, false, 'right');

    const streamPositions = new Float32Array(LIMIT_STREAM_COUNT * 6);
    const streamColors = new Float32Array(LIMIT_STREAM_COUNT * 6);
    const streamPalette = [new THREE.Color(BLUE), new THREE.Color(YELLOW), new THREE.Color(RED)];
    for (let i = 0; i < LIMIT_STREAM_COUNT; i++) {
      const color = streamPalette[i % streamPalette.length];
      for (let vertex = 0; vertex < 2; vertex++) {
        const offset = i * 6 + vertex * 3;
        streamColors[offset] = color.r;
        streamColors[offset + 1] = color.g;
        streamColors[offset + 2] = color.b;
      }
    }
    const streamGeometry = new THREE.BufferGeometry();
    streamGeometry.setAttribute('position', new THREE.BufferAttribute(streamPositions, 3));
    streamGeometry.setAttribute('color', new THREE.BufferAttribute(streamColors, 3));
    const streams = new THREE.LineSegments(streamGeometry, new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.32,
      depthWrite: false,
      toneMapped: false,
    }));
    streams.frustumCulled = false;
    streams.renderOrder = 3;
    const scan = unitSegment(YELLOW, 0.008, 0.56, 0.075);
    const scanHead = dot(LIMIT_X_MIN, centerY, 0.017, YELLOW, 0.13);
    const scanBracket = unitSegment(YELLOW, 0.009, 0.66, 0.12);
    const thresholdHalo = ring(0, 0, 0.043, 0.007, BLUE, 0.72, 0.11);
    thresholdHalo.position.set(limitX(2), centerY, 0);
    const witness = bead(limitX(2), limitY(0.75), 0.023, YELLOW, 0.18);
    const witnessHalo = ring(0, 0, 0.047, 0.007, YELLOW, 0.72, 0.15);
    const residual = lineObject([new THREE.Vector3(limitX(2), centerY), new THREE.Vector3(limitX(2), limitY(0.75))], YELLOW, 0.86, 0.14);
    const tailBracket = segmentObject(Array.from({ length: 6 }, () => new THREE.Vector3()), YELLOW, 0.72, 0.12);
    tailBracket.frustumCulled = false;
    const rejected = bead(limitX(1), limitY(0.5), 0.018, RED, 0.17);
    group.add(streams, scan, scanHead, scanBracket, thresholdHalo, witness, witnessHalo, residual, tailBracket, rejected);
    this.limit = {
      band, bandEdges, upper, lower, threshold, terms, counters, errorLabel, nLabel, streams, scan, scanHead, scanBracket, thresholdHalo,
      witness, witnessHalo, residual, tailBracket, rejected,
      ghostBands, epsilonBracket, epsilonTag, axisTicks,
    };
  }

  private buildFloat() {
    const plate = this.makePlate('float');
    const { group, overlay } = plate;
    const title = this.plateTitle(overlay, '\\mathrm{LIMITATIONS}', RED);
    this.moveOverlay(title, -1.57, 0.585);
    title.style.fontSize = 'clamp(26px,2.7vw,50px)';
    title.style.fontWeight = '700';
    title.style.letterSpacing = '0.035em';
    this.keywordRule(overlay, -1.57, 0.492, 178);
    this.eq(overlay, '\\text{IEEE--}754\\ \\text{binary64}', 1.57, 0.555, false, 'right');

    const floatX = (offset: number) => -1.42 + (offset + 8) / 18 * 1.86;
    const floatY = (stored: number) => -0.4 + (stored + 8) / 18 * 0.8;
    const floatZ = (offset: number) => 0.1 + (offset + 8) / 18 * 0.12;
    const lowerLeft = new THREE.Vector3(floatX(-8), floatY(-8), floatZ(-8));
    const upperRight = new THREE.Vector3(floatX(10), floatY(10), floatZ(10));
    group.add(lineObject([new THREE.Vector3(floatX(-8), floatY(-8)), new THREE.Vector3(floatX(10), floatY(-8))], INK, 0.48, 0.03));
    group.add(lineObject([new THREE.Vector3(floatX(-8), floatY(-8)), new THREE.Vector3(floatX(-8), floatY(10))], INK, 0.48, 0.03));
    group.add(dashedLine(lowerLeft, upperRight, INK, 0.32, 0.04, 0.028, 0.02));
    group.add(lineObject([new THREE.Vector3(floatX(0), floatY(-8)), new THREE.Vector3(floatX(0), floatY(10))], RED, 0.78, 0.04));

    const staircasePoints: THREE.Vector3[] = [lowerLeft.clone()];
    const rungs: THREE.Mesh[] = [];
    let previousStored = -8;
    for (let offset = -7; offset <= 10; offset++) {
      const stored = storedFloat64(offset);
      staircasePoints.push(new THREE.Vector3(floatX(offset), floatY(previousStored), floatZ(offset)));
      if (stored !== previousStored) staircasePoints.push(new THREE.Vector3(floatX(offset), floatY(stored), floatZ(offset)));
      previousStored = stored;
      const rung = bead(floatX(offset), floatY(stored), 0.016, BLUE, floatZ(offset) + 0.025);
      (rung.material as THREE.MeshBasicMaterial).transparent = true;
      rungs.push(rung);
      group.add(rung);
    }
    const staircase = stroke(staircasePoints, 0.032, BLUE, 1);
    setStrokeProgress(staircase, 0);
    const staircaseBlocks = staircasePoints.slice(1).map((end, i) => {
      const start = staircasePoints[i];
      const block = spatialBeam(BLUE, 0.24);
      placeBeam(block, start.clone().add(new THREE.Vector3(0, 0, -0.025)), end.clone().add(new THREE.Vector3(0, 0, -0.025)), 0.032, 0.085);
      block.userData.baseScale = block.scale.clone();
      block.visible = false;
      group.add(block);
      return block;
    });
    group.add(staircase);
    const missingMarks: THREE.Mesh[] = [];
    const missingGuides: THREE.LineSegments[] = [];
    for (const missing of [1, 3, 5, 7, 9]) {
      const x = floatX(missing);
      const y = floatY(missing);
      const stored = storedFloat64(missing);
      const mark = ring(0, 0, 0.03, 0.012, RED, 0.95, 0.12);
      mark.position.set(x, y, 0);
      mark.scale.setScalar(1);
      missingMarks.push(mark);
      const guide = dashedLine(
        new THREE.Vector3(x, y - 0.032),
        new THREE.Vector3(x, floatY(stored) + 0.032),
        RED, 0.58, 0.009, 0.007, 0.1,
      );
      missingGuides.push(guide);
      group.add(mark, guide);
    }
    const cascade: FloatRig['cascade'] = [];
    for (const missing of [1, 3, 5, 7, 9]) {
      const x = floatX(missing);
      const stored = storedFloat64(missing);
      const requested = bead(x, floatY(missing), 0.02, YELLOW, 0.22);
      (requested.material as THREE.MeshBasicMaterial).transparent = true;
      const tether = dashedLine(
        new THREE.Vector3(x, floatY(missing)),
        new THREE.Vector3(x, floatY(stored)),
        YELLOW, 0.48, 0.012, 0.009, 0.1,
      );
      const label = this.eq(overlay, `+${missing}`, x, floatY(missing) + 0.06, false, 'center', 'byrne-annotation');
      label.style.color = RED;
      label.style.fontSize = 'clamp(9px,0.72vw,13px)';
      cascade.push({ requested, tether, label });
      group.add(requested, tether);
    }
    const quantizationLanes = new THREE.Group();
    for (const stored of [0, 2, 4, 6, 8, 10]) {
      quantizationLanes.add(dashedLine(
        new THREE.Vector3(floatX(0) - 0.025, floatY(stored)),
        new THREE.Vector3(floatX(10) + 0.025, floatY(stored)),
        BLUE, 0.16, 0.035, 0.03, 0.015,
      ));
    }
    group.add(quantizationLanes);
    const threshold = torusRibbon(0.078, 0.009, 96, 8);
    (threshold.material as THREE.MeshBasicMaterial).transparent = true;
    threshold.position.set(floatX(0), floatY(0), 0.15);
    group.add(threshold);
    const boundaryGlow = new THREE.Mesh(
      new THREE.PlaneGeometry(0.15, 0.98),
      new THREE.MeshBasicMaterial({
        color: RED, transparent: true, opacity: 0.05, depthWrite: false,
        blending: THREE.AdditiveBlending, toneMapped: false,
      }),
    );
    boundaryGlow.position.set(floatX(0), 0, -0.005);
    group.add(boundaryGlow);
    const glint = bead(lowerLeft.x, lowerLeft.y, 0.024, YELLOW, 0.2);
    const glintHalo = ring(0, 0, 0.05, 0.008, YELLOW, 0.78, 0.18);
    glintHalo.position.set(lowerLeft.x, lowerLeft.y, 0);
    group.add(glint, glintHalo);

    const numberY = floatY(-8) - 0.055;
    const numberLength = floatX(10) - floatX(-8);
    const numberRail = extrudedPolygon([
      new THREE.Vector3(0, -0.009),
      new THREE.Vector3(numberLength, -0.009),
      new THREE.Vector3(numberLength, 0.009),
      new THREE.Vector3(0, 0.009),
    ], 0.035, BLUE, CHARCOAL, 0.72);
    numberRail.position.set(floatX(-8), numberY, 0.14);
    group.add(numberRail, lineObject([new THREE.Vector3(floatX(-8), numberY), new THREE.Vector3(floatX(10), numberY)], INK, 0.34, 0.165));
    const numberPulses = [-6, -4, -2, 0, 2, 4, 6, 8, 10].map(offset => {
      const pulse = bead(floatX(offset), numberY, 0.013, BLUE, 0.19);
      (pulse.material as THREE.MeshBasicMaterial).transparent = true;
      group.add(pulse);
      return pulse;
    });
    const numberTraveler = bead(floatX(-8), numberY, 0.021, YELLOW, 0.22);
    const numberTrail = lineObject([new THREE.Vector3(floatX(-8), numberY), new THREE.Vector3(floatX(-8), numberY)], YELLOW, 0.58, 0.18);
    group.add(numberTraveler, numberTrail);
    this.text(overlay, 'STORED FLOAT64', floatX(-8), 0.425, 'left', 'byrne-caption');
    this.text(overlay, 'REQUESTED INTEGER  n', floatX(10), -0.49, 'right', 'byrne-caption');
    const thresholdLabel = this.eq(overlay, '2^{53}', floatX(0), -0.49, false, 'center');
    thresholdLabel.style.color = RED;
    thresholdLabel.style.fontWeight = '700';
    this.eq(overlay, 'y=n', floatX(8), floatY(8) + 0.04, false, 'center');

    this.eq(overlay, '2^{53}=9\\,007\\,199\\,254\\,740\\,992', 1.57, 0.375, false, 'right');
    this.eq(overlay, '\\Delta_+=2', 1.57, 0.245, true, 'right');
    const collision = TWO_53 + 1 === TWO_53;
    const terminal = this.code(overlay, [`> ${FLOAT_EXPRESSION}`, `< ${String(collision)}`], 0.60, 0.055, 350);
    terminal.style.width = 'min(25vw,350px)';
    terminal.style.border = `2px solid ${RED}88`;
    terminal.style.background = `${YELLOW}14`;
    terminal.style.boxShadow = `4px 4px 0 ${CHARCOAL}cc`;
    const result = document.createElement('span');
    result.style.cssText = `display:inline-block;margin-left:.18em;padding:.06em .34em;border:1px solid ${RED};background:${YELLOW}33;color:${INK};font-weight:700;line-height:1.25`;
    terminal.append(result);
    const live = this.text(overlay, 'LIVE FLOAT64 CHECK', 0.60, -0.155, 'left', 'byrne-caption');
    live.style.color = RED;
    const probe = this.code(overlay, [
      '> requested = 2**53 + 1',
      `< stored   = ${String(TWO_53 + 1)}`,
      '< lost     = (stored - 2**53) - 1 = -1',
    ], 0.60, -0.285, 350);
    probe.style.width = 'min(25vw,350px)';
    probe.style.padding = '0.55em 0.7em';
    probe.style.fontSize = 'clamp(9px,0.72vw,13px)';
    probe.style.borderColor = `${BLUE}88`;
    const probeTitle = this.text(overlay, 'PROBE · ODD REQUEST', 1.57, -0.155, 'right', 'byrne-caption');
    probeTitle.style.color = BLUE;
    const note = this.text(overlay, 'Above 2⁵³ the spacing is 2: odd requests snap to the nearest representable even value (ties to even).', -1.57, -0.60, 'left', 'byrne-note');
    note.style.whiteSpace = 'normal';
    note.style.width = 'min(25vw,350px)';
    note.style.maxWidth = '350px';
    note.style.textTransform = 'none';
    note.style.letterSpacing = '0.02em';
    note.style.lineHeight = '1.32';
    note.style.fontSize = 'clamp(8px,0.66vw,12px)';
    this.eq(overlay, '2^{53}+1=2^{53}', 1.52, -0.555, true, 'right');
    this.float = {
      staircase, staircasePath: staircasePoints, staircaseBlocks, rungs, missing: missingMarks, missingGuides, threshold, glint, glintHalo,
      terminal, result, probe, probeTitle, cascade, numberPulses, numberTraveler, numberTrail, numberRail, boundaryGlow,
    };
  }

  private cue(ctx: SceneContext, line: number) {
    if (this.cueSource !== ctx.cues.lyrics) {
      this.cueSource = ctx.cues.lyrics;
      this.cuesByLine.clear();
      for (const cue of ctx.cues.lyrics) {
        if (cue.section === this.id) this.cuesByLine.set(cue.line, cue);
      }
    }
    return this.cuesByLine.get(line);
  }

  private keyword(cue: LyricCue, word: string) {
    return cue.keywords.find(item => item.text === word) ?? { start: cue.start, end: cue.end };
  }

  private phrasePresence(
    t: number,
    first: LyricCue | undefined,
    last: LyricCue | undefined,
    lead: number,
    tail: number,
    fadeIn: number,
    fadeOut: number,
  ) {
    if (!first || !last) return 0;
    const enter = smooth(progress(t, first.start - lead, first.start - lead + fadeIn));
    const fadeStart = last.end + Math.max(0, tail - fadeOut);
    const leave = 1 - smooth(progress(t, fadeStart, last.end + tail));
    return enter * leave;
  }

  private plateMaterials(plate: Plate) {
    if (!plate.materials) {
      const materials = new Set<THREE.Material>();
      plate.group.traverse(object => {
        const value = (object as THREE.Mesh).material;
        if (Array.isArray(value)) value.forEach(item => materials.add(item));
        else if (value) materials.add(value);
      });
      plate.materials = [...materials];
    }
    return plate.materials;
  }

  private resetPlateMaterials(plate: Plate) {
    for (const item of this.plateMaterials(plate)) {
      if (item.userData.byrneOpacity === undefined) {
        item.userData.byrneOpacity = item.opacity;
        item.userData.byrneTransparent = item.transparent;
        item.userData.byrneDepthWrite = item.depthWrite;
      }
      item.opacity = item.userData.byrneOpacity as number;
      item.transparent = item.userData.byrneTransparent as boolean;
      item.depthWrite = item.userData.byrneDepthWrite as boolean;
    }
  }

  private showPlate(key: Plate['key'], presence: number, readable = presence) {
    const plate = this.platesByKey.get(key);
    if (!plate) return;
    const amount = smooth(clamp01(presence));
    const readableAmount = smooth(clamp01(readable));
    const visible = amount > 0.001;
    const motion = this.ctx.reducedMotion ? 0 : 1;
    const scale = motion === 0 ? 1 : plate.key === 'float' ? 0.94 + amount * 0.085 : 0.985 + amount * 0.015;
    const enterX = { dimension: -0.035, circle: 0.045, sine: -0.03, limit: 0.035, float: 0.055 }[key];
    plate.group.visible = visible;
    plate.overlay.style.display = visible ? 'block' : 'none';
    if (!visible) {
      plate.overlay.style.opacity = '0';
      return;
    }
    plate.group.scale.setScalar(scale);
    plate.group.position.x = motion * (1 - amount) * enterX;
    plate.group.position.y = motion * (1 - amount) * -0.028;
    const depth = { dimension: 0.02, circle: 0.055, sine: 0.035, limit: 0.045, float: 0.08 }[key];
    plate.group.position.z = depth + motion * (1 - amount) * -0.035;
    plate.overlay.style.opacity = String(readableAmount);
    plate.overlay.style.transform = motion === 0 ? 'none' : `scale(${0.988 + amount * 0.012})`;
  }

  private fadePlateMaterials(plate: Plate, presence: number) {
    const amount = smooth(clamp01(presence));
    if (amount <= 0.001) return;
    for (const item of this.plateMaterials(plate)) {
      const baseTransparent = item.userData.byrneTransparent as boolean;
      const baseDepthWrite = item.userData.byrneDepthWrite as boolean;
      item.opacity *= amount;
      item.transparent = baseTransparent || item.transparent || item.opacity < 0.999;
      item.depthWrite = baseDepthWrite && item.depthWrite && item.opacity >= 0.999;
    }
  }

  private updateRail(t: number, presence: number[], plateStarts: Array<number | undefined>, inSection: boolean, beat: number) {
    const rail = this.rail;
    const ticksX = [-1.5, -0.75, 0, 0.75, 1.5];
    let active = 0;
    for (let i = 1; i < presence.length; i++) if (presence[i] > presence[active]) active = i;
    const amount = inSection ? Math.min(1, Math.max(...presence)) : 0;
    let headX = ticksX[active];
    let transition = 0;
    for (let j = 1; j < plateStarts.length; j++) {
      const boundary = plateStarts[j];
      if (boundary === undefined) continue;
      const phase = (t - boundary + 0.24) / 0.48;
      if (phase > 0 && phase < 1) {
        const travel = smooth(phase);
        headX = ticksX[j - 1] + (ticksX[j] - ticksX[j - 1]) * travel;
        transition = Math.max(transition, Math.sin(phase * Math.PI));
      }
    }
    (rail.track.material as THREE.LineBasicMaterial).opacity = 0.12 + amount * 0.24;
    const palette = [RED, YELLOW, BLUE, RED, YELLOW];
    rail.ticks.forEach((tick, i) => {
      const material = tick.material as THREE.LineBasicMaterial;
      const near = i === active ? 1 : 0;
      material.opacity = 0.1 + amount * (0.08 + near * 0.42);
      material.color.set(i === active ? palette[i] : INK);
      tick.scale.y = 1 + near * 0.35 + transition * (i === active || i === active + 1 ? 0.25 : 0);
    });
    rail.head.visible = amount > 0.01;
    rail.head.position.x = headX;
    rail.head.scale.setScalar(0.75 + transition * 0.9 + beat * 0.18);
    (rail.head.material as THREE.MeshBasicMaterial).opacity = 0.28 + amount * 0.62;
    rail.halo.visible = rail.head.visible;
    rail.halo.position.x = headX;
    rail.halo.scale.setScalar(0.8 + transition * 1.1 + beat * 0.25);
    (rail.halo.material as THREE.MeshBasicMaterial).opacity = (0.08 + transition * 0.5) * amount;
  }

  private updateCamera(t: number, ctx: SceneContext, presence: number[]) {
    const camera = this.camera as THREE.PerspectiveCamera;
    const motion = ctx.reducedMotion ? 0 : 1;
    const [dimension, circle, sine, limit, float] = presence;
    const shots = this.cameraShots;
    const pointFocus = dimension * shots.dimensionPoint * (ctx.reducedMotion ? 0.75 : 1);
    const focusX = motion * (
      dimension * (-0.11 + shots.dimensionPan * 0.29)
      + circle * -0.075 * Math.cos(shots.circleTheta)
      + sine * 0.075 * Math.sin(shots.sineTheta)
      + limit * (0.02 + shots.limitPush * 0.045)
      + float * (0.08 + shots.floatPush * 0.055)
      + 0.034 * Math.sin(t * 0.27) + 0.018 * Math.sin(t * 0.41 + 0.9)
    ) - pointFocus * 1.15;
    const focusY = motion * (
      circle * 0.04 * Math.sin(shots.circleTheta)
      + sine * 0.018 * Math.cos(shots.sineTheta)
      + float * shots.floatPush * 0.03
      + dimension * 0.025 * Math.sin(shots.dimensionPan * Math.PI)
      + 0.014 * Math.sin(t * 0.33 + 0.4)
    ) + pointFocus * 0.015;
    const push = limit * (0.035 + shots.limitPush * 0.05) + float * (0.04 + shots.floatPush * 0.09)
      + circle * 0.026 + sine * 0.03
      + dimension * (0.028 * Math.sin(shots.dimensionPan * Math.PI) + 0.045 * shots.dimensionPan)
      + shots.bridge * 0.032
      + pointFocus * 0.52 + motion * 0.02 * Math.sin(t * 0.21 + 0.6);
    const baseZ = CAMERA_DISTANCE - motion * push;
    // The unrolled circumference is the horizontal tangent at the circle's
    // bottom vertex. Frame the circle plus the revealed strip and its labels,
    // fitting both width and height against the live camera aspect so 16:9 and
    // 4:3 both keep the 0/pi/2pi labels inside the frame.
    const unrollShot = ctx.reducedMotion ? 1 : shots.circleUnroll;
    const stripEndX = CIRCLE_TANGENT_X + CIRCLE_UNROLL_LENGTH;
    // The art group is scaled by fit on narrow viewports, so frame the scaled
    // bounds rather than the raw scene coordinates.
    const frameFit = this.fit;
    const contentLeft = (CIRCLE_CX - CIRCLE_RADIUS - 0.16) * frameFit;
    const contentRight = (stripEndX + 0.18) * frameFit;
    const contentTop = (CIRCLE_CY + CIRCLE_RADIUS + 0.14) * frameFit;
    const contentBottom = (CIRCLE_TANGENT_Y - 0.30) * frameFit;
    const contentCenterX = (contentLeft + contentRight) * 0.5;
    const contentCenterY = (contentTop + contentBottom) * 0.5;
    const tanHalfFov = Math.tan(THREE.MathUtils.degToRad(CAMERA_FOV * 0.5));
    const frameAspect = Math.max(0.35, camera.aspect);
    const frameMargin = 1.16;
    const widthFit = (contentRight - contentLeft) * 0.5 * frameMargin / (tanHalfFov * frameAspect);
    const heightFit = (contentTop - contentBottom) * 0.5 * frameMargin / tanHalfFov;
    const circleFit = Math.max(widthFit, heightFit);
    const shotZ = Math.max(baseZ, circleFit);
    const cameraZ = baseZ + (shotZ - baseZ) * circle;
    const baseLookX = focusX * 0.22 - 0.95 * pointFocus;
    const circleLookX = baseLookX + (focusX - baseLookX) * circle;
    const baseLookY = focusY * 0.25;
    // Pan from the circle-only composition to the strip's centre as the unroll
    // advances, so the title never sits on top of the circle at the chapter start.
    const framePan = circle * smooth(unrollShot);
    const lookX = circleLookX + (contentCenterX - circleLookX) * framePan;
    const lookY = baseLookY + (contentCenterY - baseLookY) * framePan;
    const cameraX = focusX + (contentCenterX - focusX) * framePan;
    const cameraY = focusY + (contentCenterY - focusY) * framePan;
    camera.position.set(cameraX, cameraY, cameraZ);
    camera.lookAt(lookX, lookY, 0);
    camera.rotation.z += motion * (
      dimension * (shots.dimensionPan - 0.5) * 0.012
      + sine * Math.sin(shots.sineTheta) * 0.008
      + float * shots.floatPush * 0.006
      + shots.bridge * 0.011
      + 0.003 * Math.sin(t * 0.31 + 0.2)
    );
    camera.updateMatrixWorld();
    const active = Math.max(dimension, circle, sine, limit, float);
    this.paper.glow.position.set(
      Math.min(1.2, Math.max(-1.2, focusX * 1.2)),
      Math.min(0.4, Math.max(-0.4, focusY + 0.04)),
      -0.265,
    );
    this.paper.glow.material.opacity = (0.014 + active * 0.042) * (ctx.reducedMotion ? 0.85 : 1);
    this.paper.glow.scale.setScalar(0.9 + active * 0.2);
  }

  private updateDimension(t: number, points: LyricCue, dimension: LyricCue) {
    const scatter = easeOut(progress(t, points.start, points.end));
    const extend = progress(t, dimension.start, dimension.end);
    const dimensionHit = this.keyword(dimension, 'DIMENSION');
    const motion = this.ctx.reducedMotion ? 0 : 1;
    const keywordPulse = motion * Math.sin(progress(t, dimensionHit.start, dimensionHit.end) * Math.PI);
    const rig = this.dimension;
    const buildStart = dimension.start - 0.12;
    const retract = smooth(progress(t, buildStart - 0.14, buildStart + 0.3));
    rig.pointStage.scale.setScalar(1 + 0.55 * scatter * (1 - retract * 0.5));
    rig.pointStage.rotation.z = motion * (t - points.start) * 0.055 * (1 - retract);
    rig.construction.visible = scatter > 0.02;
    rig.compass.visible = scatter > 0.02;
    rig.compass.rotation.set(t * 0.11 * motion, t * 0.16 * motion, t * 0.19 * motion);
    rig.compass.scale.setScalar(1 + Math.sin(t * 1.3) * 0.045 * motion);
    const scanPhase = motion * wrap01((t - points.start) * 0.21);
    const scanX = -1.46 + scanPhase * 2.92;
    rig.scan.visible = extend > 0.88;
    rig.scanHead.visible = rig.scan.visible;
    placeSegment(rig.scan, scanX, -0.285, scanX, 0.29, 0.007);
    rig.scanHead.position.x = scanX;
    const spread = (1 + scatter * 0.18) * (1 - retract * 0.8);
    rig.dots.forEach((point, i) => {
      const offset = point.userData.offset as THREE.Vector3;
      const wander = motion * (t - points.start) * 0.26 + i * 1.7;
      point.position.set(
        offset.x * spread * 1.2 + Math.sin(wander) * 0.018 * scatter,
        offset.y * spread * 0.36 + Math.cos(wander * 0.8) * 0.018 * scatter,
        0.11,
      );
      point.scale.setScalar((0.55 + scatter * 0.4) * (1 - retract * 0.6));
      (point.material as THREE.MeshBasicMaterial).opacity = (1 - retract) * (0.8 + 0.2 * Math.sin(t * 2.1 + i));
    });
    rig.center.scale.setScalar(0.9 + scatter * 0.14 + keywordPulse * 0.1);

    const lineAmount = easeOut(clamp01((t - buildStart) / 0.5));
    rig.line.visible = lineAmount > 0.001;
    rig.lineStock.scale.x = Math.max(0.001, lineAmount);
    rig.lineStock.position.x = -0.28 + lineAmount * 0.28;
    rig.lineStrokes.forEach(mesh => setStrokeProgress(mesh, lineAmount));
    rig.lineEndpoints.forEach(endpoint => { endpoint.visible = lineAmount > 0.985; });
    rig.lineHead.visible = lineAmount > 0.001 && lineAmount < 0.999;
    rig.lineHead.position.x = rig.line.position.x - 0.28 + lineAmount * 0.56;
    rig.lineHead.scale.setScalar(1 + Math.sin(t * TAU * 5) * 0.16 * motion);
    const linePhase = motion * wrap01((t - buildStart) * 0.46);
    rig.lineTraveler.visible = lineAmount > 0.9;
    rig.lineTraveler.position.x = rig.line.position.x - 0.28 + linePhase * 0.56;
    rig.lineTraveler.scale.setScalar(0.82 + Math.sin(t * TAU * 1.8) * 0.18 * motion);
    const planeAmount = easeOut(clamp01((t - buildStart - 0.42) / 0.58));
    rig.plane.visible = planeAmount > 0.001;
    rig.plane.scale.set(1, Math.max(0.001, planeAmount), 0.35 + planeAmount * 0.65);
    rig.plane.rotation.set(-0.12 * planeAmount * motion, 0.16 * planeAmount * motion, 0);
    rig.planeBasis.forEach((arrow, i) => {
      const amount = easeOut(stageProgress(t, dimension.start, dimension.end, 0.4 + i * 0.07, 0.7 + i * 0.06));
      placeVectorArrow(arrow, arrow.group.userData.from as THREE.Vector3, arrow.group.userData.to as THREE.Vector3, amount);
      rig.basisLabels[i].style.opacity = String(smooth(amount));
    });
    const planePhase = motion * wrap01((t - buildStart) * 0.31);
    rig.planeScan.visible = planeAmount > 0.9;
    const planeScanX = -0.25 + planePhase * 0.53;
    placeSegment(rig.planeScan, planeScanX, -0.17, planeScanX, 0.18, 0.009);
    const solidAmount = easeOut(clamp01((t - buildStart - 0.78) / 0.6));
    rig.cube.visible = solidAmount > 0.001;
    rig.cube.scale.set(0.96 + solidAmount * 0.04, 0.96 + solidAmount * 0.04, Math.max(0.001, solidAmount));
    rig.cube.rotation.y = 0.59 + smooth(extend) * 0.1 + keywordPulse * 0.045 + Math.sin(t * 0.48) * 0.035 * solidAmount * motion;
    const cubeBase = rig.cube.userData.basePosition as THREE.Vector3;
    CUBE_OFFSET.set(0, 0, 0.195 * (1 - solidAmount)).applyQuaternion(rig.cube.quaternion);
    rig.cube.position.copy(cubeBase).add(CUBE_OFFSET);
    rig.solidBasis.forEach((arrow, i) => {
      const amount = easeOut(stageProgress(t, dimension.start, dimension.end, 0.66 + i * 0.055, 0.9 + i * 0.025));
      placeVectorArrow(arrow, arrow.group.userData.from as THREE.Vector3, arrow.group.userData.to as THREE.Vector3, amount);
      rig.basisLabels[i + 2].style.opacity = String(smooth(amount));
    });
    const solidPhase = motion * wrap01((t - buildStart) * 0.27);
    rig.solidScan.visible = solidAmount > 0.9;
    const solidScanY = -0.195 + solidPhase * 0.39;
    placeSegment(rig.solidScan, -0.195, solidScanY, 0.195, solidScanY, 0.009);
    rig.inkTrail.forEach((mark, i) => {
      const visible = lineAmount > 0.02 && lineAmount < 0.995;
      mark.visible = visible;
      if (!visible) return;
      const x = DIMENSION_STATIONS[1] - 0.28 + lineAmount * 0.56 - (i + 1) * 0.026;
      mark.position.set(x, 0.035, 0.06);
      mark.scale.setScalar(Math.max(0.001, (0.85 - i * 0.2) * (1 + Math.sin(t * 3.4 - i) * 0.08 * motion)));
      (mark.material as THREE.MeshBasicMaterial).opacity = (0.52 - i * 0.14) * (0.6 + 0.4 * Math.sin(t * 2.2 + i));
    });
    rig.planeGhosts.forEach((ghost, i) => {
      ghost.visible = planeAmount > 0.03;
      (ghost.material as THREE.LineBasicMaterial).opacity = planeAmount * (i === 0 ? 0.2 : 0.1)
        * (0.72 + 0.28 * Math.sin(t * 1.35 + i * 1.7) * motion);
    });
    rig.cubeGhosts.forEach((ghost, i) => {
      ghost.visible = solidAmount > 0.03;
      (ghost.material as THREE.LineBasicMaterial).opacity = solidAmount * (i === 0 ? 0.2 : 0.11)
        * (0.7 + 0.3 * Math.sin(t * 1.6 + i * 2.1) * motion);
    });
    const buildT = clamp01((t - buildStart) / 1.55);
    const riderT = easeOut(buildT);
    const riderX = -1.45 + 2.9 * riderT;
    const riderY = -0.27 - Math.sin(Math.PI * riderT) * 0.03;
    rig.morphRider.position.set(riderX, riderY, 0.068);
    rig.morphHalo.position.set(riderX, riderY, 0.064);
    const riderColor = riderT < 0.34 ? YELLOW : riderT < 0.67 ? BLUE : RED;
    (rig.morphRider.material as THREE.MeshBasicMaterial).color.set(riderColor);
    (rig.morphHalo.material as THREE.MeshBasicMaterial).color.set(riderColor);
    rig.morphRider.scale.setScalar(0.7 + 0.3 * Math.sin(Math.PI * buildT) + keywordPulse * 0.3);
    rig.morphHalo.scale.setScalar(0.7 + 0.4 * Math.sin(Math.PI * buildT) + keywordPulse * 0.4);
    (rig.morphHalo.material as THREE.MeshBasicMaterial).opacity = 0.2 + 0.3 * Math.sin(Math.PI * buildT);
    (rig.morphArc.material as THREE.LineBasicMaterial).opacity = 0.08 + 0.06 * (0.5 + 0.5 * Math.sin(t * 0.9))
      + 0.06 * Math.sin(Math.PI * buildT);
    this.projectAnnotation(rig.basisLabels[0], rig.plane, rig.planeBasis[0].group.userData.to as THREE.Vector3, 0.025, -0.025);
    this.projectAnnotation(rig.basisLabels[1], rig.plane, rig.planeBasis[1].group.userData.to as THREE.Vector3, -0.02, 0.035);
    for (let i = 0; i < rig.solidBasis.length; i++) {
      this.projectAnnotation(rig.basisLabels[i + 2], rig.cube, rig.solidBasis[i].group.userData.to as THREE.Vector3, i === 2 ? -0.03 : 0.025, i === 2 ? -0.035 : 0.025);
    }

    const plate = this.platesByKey.get('dimension');
    if (plate) {
      for (let station = 0; station < 4; station++) {
        DIMENSION_LABEL_POINT.set(DIMENSION_STATIONS[station], 0.36, 0.08);
        this.projectAnnotation(rig.labels[station * 2], plate.group, DIMENSION_LABEL_POINT);
        DIMENSION_LABEL_POINT.set(DIMENSION_STATIONS[station], -0.205, 0.08);
        this.projectAnnotation(rig.labels[station * 2 + 1], plate.group, DIMENSION_LABEL_POINT);
      }
    }

    const stationVisible = [true, lineAmount > 0.02, planeAmount > 0.02, solidAmount > 0.02];
    for (let station = 0; station < 4; station++) {
      rig.labels[station * 2].style.opacity = stationVisible[station] ? '1' : '0';
      rig.labels[station * 2 + 1].style.opacity = stationVisible[station] ? '1' : '0';
    }
    const arrowVisible = [lineAmount > 0.55, planeAmount > 0.24, solidAmount > 0.24];
    rig.arrows.forEach((item, i) => { item.visible = arrowVisible[i]; });
    rig.rule.style.transform = `translate(0,-50%) scaleX(${easeOut(extend)})`;
  }

  private updateCircle(t: number, circle: LyricCue, circumference: LyricCue) {
    const rig = this.circle;
    const cx = CIRCLE_CX;
    const cy = CIRCLE_CY;
    const radius = CIRCLE_RADIUS;
    const lineX = CIRCLE_TANGENT_X;
    const lineY = CIRCLE_TANGENT_Y;
    const endX = lineX + CIRCLE_UNROLL_LENGTH;
    const turn = progress(t, circle.start, circle.end);
    const motion = this.ctx.reducedMotion ? 0 : 1;
    const ambientTurn = motion * smooth(progress(t, circumference.start - 0.12, circumference.start + 0.18)) * Math.max(0, t - circumference.start + 0.12) * 0.58;
    const theta = turn * TAU + ambientTurn;
    const px = cx + Math.cos(theta) * radius;
    const py = cy + Math.sin(theta) * radius;
    rig.construction.rotation.z = -t * 0.055 * motion;
    setStrokeProgress(rig.compassArc, motion === 0 ? 1 : wrap01(t * 0.16));
    rig.orbitHalo.visible = turn > 0.01;
    rig.orbitHalo.position.set(px, py, 0);
    rig.orbitHalo.scale.setScalar(1 + Math.sin(t * TAU * 1.7) * 0.12 * motion);
    rig.movingPoint.position.set(px, py, 0.13);
    setSegmentEndpoints(rig.radius, cx, cy, px, py, 0.09);
    setSegmentEndpoints(rig.projectionX, px, cy, px, py, 0.08);
    setSegmentEndpoints(rig.projectionY, cx, py, px, py, 0.08);
    setSegmentEndpoints(rig.chord, cx + radius, cy, px, py, 0.085);
    rig.chord.visible = turn > 0.015;
    (rig.chord.material as THREE.LineBasicMaterial).opacity = 0.2 + 0.26 * smooth(turn);
    setStrokeProgress(rig.arc, turn);
    (rig.shadowArc.material as THREE.MeshBasicMaterial).opacity = 0.1 + 0.14 * smooth(turn);
    rig.sweepTrails.forEach((trail, i) => {
      const lag = theta - (i + 1) * 0.16;
      setSegmentEndpoints(
        trail, cx, cy,
        cx + Math.cos(lag) * radius, cy + Math.sin(lag) * radius,
        0.075,
      );
      (trail.material as THREE.LineBasicMaterial).opacity = (0.2 - i * 0.05)
        * (0.5 + 0.5 * Math.sin(t * 2.3 + i * 1.3) * motion);
    });

    const hingeX = cx + Math.sin(theta * 0.5) * 0.026 * motion;
    const hingeY = cy + 0.235 + Math.cos(theta * 0.7) * 0.006 * motion;
    const hinge = CIRCLE_HINGE.set(hingeX, hingeY, 0.22 + Math.sin(theta * 0.5) * 0.018 * motion);
    const tip = CIRCLE_TIP.set(px, py, 0.14);
    placeRod(rig.compass.needle, hinge, CIRCLE_PIVOT, 0.008);
    placeRod(rig.compass.pencil, hinge, tip, 0.007);
    rig.compass.hinge.position.copy(hinge);
    rig.compass.tip.position.copy(tip);
    rig.compass.tip.scale.setScalar(1 + Math.sin(t * TAU * 3) * 0.12 * motion);
    const compassVisible = turn > 0.015 && turn < 0.985;
    rig.compass.needle.visible = compassVisible;
    rig.compass.pencil.visible = compassVisible;
    rig.compass.hinge.visible = compassVisible;
    rig.compass.tip.visible = compassVisible;

    const unrollAmount = easeOut(stageProgress(t, circumference.start, circumference.end, 0.08, 0.9));
    const revealedLength = CIRCLE_UNROLL_LENGTH * unrollAmount;
    rig.unrollTicks.forEach((tick, i) => {
      const tickDistance = CIRCLE_UNROLL_LENGTH * i / 16;
      const reached = clamp01((revealedLength - tickDistance) / 0.07);
      const material = tick.material as THREE.LineBasicMaterial;
      material.color.set(i % 4 === 0 ? YELLOW : INK);
      material.opacity = 0.05 + reached * (i % 4 === 0 ? 0.62 : 0.26);
    });
    const circlePlate = this.platesByKey.get('circle');
    if (circlePlate) {
      const fractions = [0, 0.5, 1];
      rig.unrollLabels.forEach((label, i) => {
        // Each multiple is revealed as the unroll reaches its position, so the
        // 2π label never floats beyond the drawn strip.
        if (unrollAmount < fractions[i] - 0.02) {
          label.style.visibility = 'hidden';
          label.style.opacity = '0';
          return;
        }
        CIRCLE_LABEL_POINT.set(
          lineX + CIRCLE_UNROLL_LENGTH * fractions[i],
          lineY - 0.175,
          0.07,
        );
        this.projectAnnotation(label, circlePlate.group, CIRCLE_LABEL_POINT);
        label.style.opacity = '1';
      });
      CIRCLE_LABEL_POINT.set(cx + radius + 0.16, cy + 0.105, 0.06);
      this.projectAnnotation(rig.xLabel, circlePlate.group, CIRCLE_LABEL_POINT);
      CIRCLE_LABEL_POINT.set(cx - 0.005, cy + radius + 0.13, 0.06);
      this.projectAnnotation(rig.yLabel, circlePlate.group, CIRCLE_LABEL_POINT);
    }
    const hit = this.keyword(circumference, 'CIRCUMFERENCE');
    const keywordPulse = motion * Math.sin(progress(t, hit.start, hit.end) * Math.PI);
    rig.unroll.visible = unrollAmount > 0.001;
    rig.unroll.scale.set(Math.max(0.001, unrollAmount), 1, 1);
    (rig.arc.material as THREE.MeshBasicMaterial).opacity = 1 - smooth((unrollAmount - 0.2) / 0.8) * 0.82;
    rig.endpoint.visible = unrollAmount > 0.988;
    rig.endpoint.position.set(endX - 0.023, lineY - 0.023, 0.11);
    rig.endpoint.scale.setScalar(0.7 + unrollAmount * 0.3);
    const tracerAmount = unrollAmount < 0.999
      ? unrollAmount
      : motion === 0 ? 1 : wrap01(Math.max(0, t - circumference.end) * 0.3);
    const tracerX = lineX + CIRCLE_UNROLL_LENGTH * tracerAmount;
    rig.unrollTracer.visible = unrollAmount > 0.001;
    rig.unrollTracer.position.set(tracerX, lineY - 0.023, 0.16);
    rig.unrollTracer.scale.setScalar(0.82 + Math.sin(t * TAU * 2.1) * 0.18 * motion);
    rig.unrollGuide.visible = unrollAmount > 0.001 && unrollAmount < 0.999;
    setSegmentEndpoints(rig.unrollGuide, lineX, lineY, tracerX, lineY, 0.055);
    rig.unrollHalo.visible = unrollAmount > 0.18;
    rig.unrollHalo.position.set(unrollAmount < 0.999 ? tracerX : endX - 0.023, lineY - 0.023, 0);
    rig.unrollHalo.scale.setScalar(1 + Math.sin(t * TAU * 2.4) * 0.1 * motion + keywordPulse * 0.3);
    const angleText = `θ=${(wrap01(theta / TAU) * 2).toFixed(2)}π`;
    if (rig.angleLabel.textContent !== angleText) rig.angleLabel.textContent = angleText;
    const arcTheta = wrap01(theta / TAU) * TAU;
    const arcFraction = arcTheta / TAU;
    const chordLength = 2 * Math.sin(arcTheta * 0.5);
    const rolloutText = `s = rθ = ${arcTheta.toFixed(3)}\ns / 2π = ${(arcFraction * 100).toFixed(2)} %\nchord = ${chordLength.toFixed(3)}`;
    if (rig.rollout.textContent !== rolloutText) rig.rollout.textContent = rolloutText;
    RADIUS_LABEL_POINT.set(cx + Math.cos(theta) * radius * 0.5, cy + Math.sin(theta) * radius * 0.5, 0.09);
    this.projectAnnotation(rig.radiusLabel, rig.arc.parent!, RADIUS_LABEL_POINT, 0, -0.04);
    POINT_LABEL_POINT.set(px + Math.cos(theta) * 0.085, py + Math.sin(theta) * 0.085, 0.12);
    this.projectAnnotation(rig.pointLabel, rig.arc.parent!, POINT_LABEL_POINT);
    // The orbiting label passes close to the fixed axis letters at 0 and π/2;
    // suppress the letter only while the annotation is in its way.
    const xClear = Math.hypot(px - (cx + radius + 0.16), py - (cy + 0.105));
    const yClear = Math.hypot(px - cx, py - (cy + radius + 0.13));
    rig.xLabel.style.opacity = xClear < 0.17 ? '0' : '1';
    rig.yLabel.style.opacity = yClear < 0.17 ? '0' : '1';
  }

  private updateSine(t: number, sine: LyricCue, tangents: LyricCue) {
    const rig = this.sine;
    const draw = easeOut(progress(t, sine.start, sine.end));
    setStrokeProgress(rig.underlay, draw);
    setStrokeProgress(rig.curve, draw);
    const headTheta = -Math.PI + TAU * draw;
    rig.curveHead.visible = draw > 0.001 && draw < 0.999;
    rig.curveHead.position.set(headTheta / Math.PI * 1.35, 0.015 + Math.sin(headTheta) * 0.445, sineZ(headTheta) + 0.03);
    rig.curveHalo.visible = rig.curveHead.visible;
    rig.curveHalo.position.set(rig.curveHead.position.x, rig.curveHead.position.y, 0.18);
    rig.curveHalo.scale.setScalar(0.9 + 0.35 * Math.sin(draw * Math.PI) + 0.08 * Math.sin(t * 3.7) * (this.ctx.reducedMotion ? 0 : 1));
    (rig.curveHalo.material as THREE.MeshBasicMaterial).opacity = 0.55 * (0.7 + 0.3 * Math.sin(t * 2.6));
    (rig.axisTicks.material as THREE.LineBasicMaterial).opacity = 0.14 + 0.04 * Math.sin(t * 1.3) * (this.ctx.reducedMotion ? 0 : 1);
    const density = progress(t, tangents.start, tangents.end);
    const hit = this.keyword(tangents, 'TANGENTS');
    const motion = this.ctx.reducedMotion ? 0 : 1;
    const keywordPulse = motion * Math.sin(progress(t, hit.start, hit.end) * Math.PI);
    const drawn = Math.round(TANGENT_COUNT * easeOut(density));
    rig.tangents.geometry.setDrawRange(0, drawn * 2);
    rig.tangentPlanes.count = Math.min(Math.ceil(TANGENT_COUNT / 4), Math.ceil(drawn / 4));
    (rig.tangents.material as THREE.LineBasicMaterial).opacity = 0.18 + smooth(density) * 0.24 + keywordPulse * 0.1
      + motion * (0.5 + 0.5 * Math.sin(t * 1.7)) * 0.035;
    const countText = `DRAWN ${String(drawn).padStart(2, '0')} / ${TANGENT_COUNT}`;
    if (rig.count.textContent !== countText) rig.count.textContent = countText;

    const duration = Math.max(0.0001, tangents.end - tangents.start);
    const waveElapsed = Math.max(0, t - tangents.start - duration * 0.52);
    const wavePhase = motion === 0 ? 0.5 : wrap01(smooth(density) + waveElapsed * 0.62);
    const theta = -Math.PI + TAU * wavePhase;
    const hasTangent = clippedTangent(theta, -Math.PI, Math.PI, -1.08, 1.08);
    const contactVisible = drawn > 0;
    rig.highlight.visible = contactVisible && hasTangent;
    rig.tangentPlate.visible = contactVisible;
    rig.envelope.visible = contactVisible;
    rig.envelopeCore.visible = contactVisible;
    rig.envelopeTrail.visible = contactVisible;
    rig.contactRing.visible = contactVisible;
    rig.point.visible = contactVisible;
    rig.waveTrail.visible = contactVisible;
    rig.contactGuide.visible = contactVisible;
    rig.contactDepth.visible = contactVisible;
    rig.normalGuide.visible = contactVisible;
    rig.tangentLabel.style.visibility = contactVisible ? 'visible' : 'hidden';
    rig.normalLabel.style.visibility = contactVisible ? 'visible' : 'hidden';
    const tangentDx = 1.35 / Math.PI;
    const contactX = theta / Math.PI * 1.35;
    const contactY = 0.015 + Math.sin(theta) * 0.445;
    const contactZ = sineZ(theta);
    const slope = Math.cos(theta);
    if (hasTangent) {
      const clipped = TANGENT_CLIP;
      TANGENT_A.set(clipped.x / Math.PI * 1.35, 0.015 + clipped.y * 0.445, sineZ(theta) + sineZDot(theta) * (clipped.x - theta) + 0.03);
      TANGENT_B.set(clipped.z / Math.PI * 1.35, 0.015 + clipped.w * 0.445, sineZ(theta) + sineZDot(theta) * (clipped.z - theta) + 0.03);
      placeSpatialSegment(rig.highlight, TANGENT_A, TANGENT_B, 0.014);
      rig.sparks.forEach((spark, i) => {
        spark.visible = true;
        spark.position.copy(i === 0 ? TANGENT_A : TANGENT_B);
        spark.scale.setScalar(0.8 + 0.35 * Math.sin(t * 2.9 + i * 1.4) * motion);
        (spark.material as THREE.MeshBasicMaterial).opacity = 0.5 + 0.2 * Math.sin(t * 2.2 + i) * motion;
      });
    } else {
      rig.sparks.forEach(spark => { spark.visible = false; });
    }
    const envelopeFrom = Math.max(-Math.PI, theta - 0.32);
    const envelopeTo = Math.min(Math.PI, theta + 0.32);
    TANGENT_A.set(envelopeFrom / Math.PI * 1.35, 0.015 + Math.sin(envelopeFrom) * 0.445, sineZ(envelopeFrom) + 0.02);
    TANGENT_B.set(envelopeTo / Math.PI * 1.35, 0.015 + Math.sin(envelopeTo) * 0.445, sineZ(envelopeTo) + 0.02);
    placeSpatialSegment(rig.envelope, TANGENT_A, TANGENT_B, 0.052);
    placeSpatialSegment(rig.envelopeCore, TANGENT_A, TANGENT_B, 0.009);
    const envelopePositions = rig.envelopeTrail.geometry.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i < ENVELOPE_POINTS; i++) {
      const sample = envelopeFrom + (envelopeTo - envelopeFrom) * i / (ENVELOPE_POINTS - 1);
      envelopePositions.setXYZ(i, sample / Math.PI * 1.35, 0.015 + Math.sin(sample) * 0.445, sineZ(sample) + 0.032);
    }
    envelopePositions.needsUpdate = true;
    const pulse = 1 + Math.sin(t * TAU * 2.2) * 0.12 * motion;
    PLANE_TANGENT.set(tangentDx, slope * 0.445, sineZDot(theta)).normalize();
    PLANE_NORMAL.crossVectors(WORLD_Z, PLANE_TANGENT).normalize();
    PLANE_BITANGENT.crossVectors(PLANE_NORMAL, PLANE_TANGENT).normalize();
    PLANE_BASIS.makeBasis(PLANE_TANGENT, PLANE_BITANGENT, PLANE_NORMAL);
    NORMAL_DIRECTION.copy(PLANE_NORMAL);
    rig.tangentPlate.position.set(contactX, contactY, contactZ);
    rig.tangentPlate.quaternion.setFromRotationMatrix(PLANE_BASIS);
    rig.tangentPlate.scale.setScalar(1 + keywordPulse * 0.16);
    rig.contactRing.position.set(contactX, contactY, contactZ);
    rig.contactRing.scale.setScalar(pulse * (1 + keywordPulse * 0.24));
    rig.point.position.set(contactX, contactY, contactZ + 0.04);
    rig.point.scale.setScalar(1 + (pulse - 1) * 0.45);
    setSegmentEndpoints(rig.contactGuide, contactX, contactY, contactX, 0.015, 0.075);
    setSegmentEndpoints(rig.contactDepth, contactX, contactY, contactX, contactY, contactZ + 0.02, -0.06);
    NORMAL_A.set(contactX, contactY, contactZ).addScaledVector(NORMAL_DIRECTION, -0.14);
    NORMAL_B.set(contactX, contactY, contactZ).addScaledVector(NORMAL_DIRECTION, 0.14);
    setSegmentEndpoints(rig.normalGuide, NORMAL_A.x, NORMAL_A.y, NORMAL_B.x, NORMAL_B.y, contactZ + 0.025, NORMAL_A.z, NORMAL_B.z);
    const slopeText = `m=${slope.toFixed(2)}`;
    if (rig.tangentLabel.textContent !== slopeText) rig.tangentLabel.textContent = slopeText;
    if (contactVisible) {
      TANGENT_A.set(contactX, contactY, contactZ).addScaledVector(PLANE_TANGENT, 0.12);
      TANGENT_A.z += 0.04;
      this.projectAnnotation(rig.tangentLabel, rig.curve.parent!, TANGENT_A, 0.035, 0.025);
      this.projectAnnotation(rig.normalLabel, rig.curve.parent!, NORMAL_B, 0.02, 0.025);
    }

    const trailPositions = rig.waveTrail.geometry.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i < SINE_TRAIL_POINTS - 1; i++) {
      for (let endpoint = 0; endpoint < 2; endpoint++) {
        const sample = theta - 0.62 + (i + endpoint) / (SINE_TRAIL_POINTS - 1) * 1.24;
        const wrapped = -Math.PI + TAU * wrap01(sample / TAU + 0.5);
        const x = wrapped / Math.PI * 1.35;
        const y = 0.015 + Math.sin(wrapped) * 0.445;
        const z = sineZ(wrapped) + 0.02;
        if (endpoint === 1) {
          const previousSample = theta - 0.62 + i / (SINE_TRAIL_POINTS - 1) * 1.24;
          const previousWrapped = -Math.PI + TAU * wrap01(previousSample / TAU + 0.5);
          if (Math.abs(x - previousWrapped / Math.PI * 1.35) > 1.35) trailPositions.setXYZ(i * 2 + 1, previousWrapped / Math.PI * 1.35, 0.015 + Math.sin(previousWrapped) * 0.445, sineZ(previousWrapped) + 0.02);
          else trailPositions.setXYZ(i * 2 + 1, x, y, z);
        } else trailPositions.setXYZ(i * 2, x, y, z);
      }
    }
    trailPositions.needsUpdate = true;
    rig.echoes.forEach((echo, i) => {
      const echoTheta = -Math.PI + TAU * wrap01((theta - (i + 1) * 0.13) / TAU + 0.5);
      const echoClipped = clippedTangent(echoTheta, -Math.PI, Math.PI, -1.08, 1.08);
      echo.visible = contactVisible && echoClipped;
      if (echoClipped) {
        const clipped = TANGENT_CLIP;
        const echoZSlope = sineZDot(echoTheta);
        TANGENT_A.set(clipped.x / Math.PI * 1.35, 0.015 + clipped.y * 0.445, sineZ(echoTheta) + echoZSlope * (clipped.x - echoTheta) + 0.025);
        TANGENT_B.set(clipped.z / Math.PI * 1.35, 0.015 + clipped.w * 0.445, sineZ(echoTheta) + echoZSlope * (clipped.z - echoTheta) + 0.025);
        placeSpatialSegment(echo, TANGENT_A, TANGENT_B, 0.009);
      }
      (echo.material as THREE.MeshBasicMaterial).opacity = (0.34 - i * 0.08) * (0.78 + Math.sin(t * 2.4 - i * 0.7) * 0.22 * motion);
    });
  }

  private updateLimit(t: number, limit: LyricCue) {
    const rig = this.limit;
    const motion = this.ctx.reducedMotion ? 0 : 1;
    const centerY = limitY(1);
    const cueProgress = progress(t, limit.start, limit.end);
    let stage = 0;
    while (stage < LIMIT_EPSILONS.length - 1 && cueProgress >= LIMIT_STAGE_TIMES[stage + 1]) stage++;
    const stageSpan = LIMIT_STAGE_TIMES[stage + 1] - LIMIT_STAGE_TIMES[stage];
    const local = clamp01((cueProgress - LIMIT_STAGE_TIMES[stage]) / stageSpan);
    const targetEpsilon = LIMIT_EPSILONS[stage];
    const previousEpsilon = stage === 0 ? targetEpsilon : LIMIT_EPSILONS[stage - 1];
    const settle = smooth(local / 0.38);
    const breathingEpsilon = stage === 0
      ? targetEpsilon
      : Math.exp(Math.log(previousEpsilon) + (Math.log(targetEpsilon) - Math.log(previousEpsilon)) * settle);
    const breath = this.ctx.reducedMotion ? 0 : Math.sin(local * TAU) * Math.exp(-local * 3.2) * 0.022;
    const epsilon = breathingEpsilon * (1 + breath);
    const n = Math.max(1, Math.ceil(1 / (2 * targetEpsilon)));
    const previousN = stage === 0 ? n : Math.ceil(1 / (2 * previousEpsilon));
    const thresholdN = previousN + (n - previousN) * settle;
    const thresholdX = limitX(thresholdN);
    const witnessValue = 1 + (n % 2 === 0 ? 1 : -1) / (2 * n);
    const witnessY = limitY(witnessValue);
    const witnessAmount = smooth(progress(local, 0.3, 0.66));
    const bandHeight = 2 * epsilon / (LIMIT_Y_MAX - LIMIT_Y_MIN) * (LIMIT_TOP - LIMIT_BOTTOM);
    const bandDepth = 0.26;
    rig.band.scale.set(LIMIT_X_MAX - LIMIT_X_MIN, bandHeight, bandDepth);
    rig.bandEdges.scale.copy(rig.band.scale);
    rig.bandEdges.position.copy(rig.band.position);
    (rig.band.material as THREE.MeshBasicMaterial).opacity = 0.14 + (1 - stage / 4) * 0.03;
    (rig.bandEdges.material as THREE.LineBasicMaterial).opacity = 0.2 + (1 - stage / 4) * 0.08;
    rig.ghostBands.forEach((ghost, i) => {
      ghost.visible = i < stage;
      (ghost.material as THREE.LineBasicMaterial).opacity = i < stage ? 0.03 + 0.016 * (stage - i) : 0;
    });
    const bracketX = LIMIT_X_MAX + 0.04;
    const bracketTop = limitY(1 + epsilon);
    const bracketBottom = limitY(1 - epsilon);
    const epsilonBracketPositions = rig.epsilonBracket.geometry.getAttribute('position') as THREE.BufferAttribute;
    epsilonBracketPositions.setXYZ(0, bracketX, bracketBottom, 0.07);
    epsilonBracketPositions.setXYZ(1, bracketX, bracketTop, 0.07);
    epsilonBracketPositions.setXYZ(2, bracketX, bracketBottom, 0.07);
    epsilonBracketPositions.setXYZ(3, bracketX + 0.035, bracketBottom, 0.07);
    epsilonBracketPositions.setXYZ(4, bracketX, bracketTop, 0.07);
    epsilonBracketPositions.setXYZ(5, bracketX + 0.035, bracketTop, 0.07);
    epsilonBracketPositions.needsUpdate = true;
    (rig.epsilonBracket.material as THREE.LineBasicMaterial).opacity = 0.36 + 0.24 * smooth(local);
    this.moveOverlay(rig.epsilonTag, LIMIT_X_MIN + 0.02, bracketTop + 0.035);
    rig.epsilonTag.style.opacity = String(0.35 + 0.5 * smooth(local));
    (rig.axisTicks.material as THREE.LineBasicMaterial).opacity = 0.2 + 0.05 * Math.sin(t * 1.4) * motion;
    setSegmentEndpoints(rig.upper, LIMIT_X_MIN, limitY(1 + epsilon), LIMIT_X_MAX, limitY(1 + epsilon), 0.16);
    setSegmentEndpoints(rig.lower, LIMIT_X_MIN, limitY(1 - epsilon), LIMIT_X_MAX, limitY(1 - epsilon), 0.16);
    setSegmentEndpoints(rig.threshold, thresholdX, LIMIT_BOTTOM, thresholdX, LIMIT_TOP, 0.17);
    rig.witness.position.set(limitX(n), witnessY, 0.18);
    rig.witness.scale.setScalar(Math.max(0.001, witnessAmount * (1 + (this.ctx.reducedMotion ? 0 : Math.sin(t * 3.1) * 0.12))));
    rig.witness.visible = witnessAmount > 0.001;
    rig.witnessHalo.position.set(limitX(n), witnessY, 0);
    rig.witnessHalo.scale.setScalar(Math.max(0.001, witnessAmount * (1 + Math.sin(t * 3.1) * 0.1 * motion)));
    rig.witnessHalo.visible = rig.witness.visible;
    setSegmentEndpoints(rig.residual, limitX(n), centerY, limitX(n), witnessY, 0.14);
    rig.residual.visible = rig.witness.visible;
    const bracketY = LIMIT_BOTTOM - 0.125;
    const bracketPositions = rig.tailBracket.geometry.getAttribute('position') as THREE.BufferAttribute;
    bracketPositions.setXYZ(0, thresholdX, bracketY + 0.018, 0.12);
    bracketPositions.setXYZ(1, thresholdX, bracketY - 0.018, 0.12);
    bracketPositions.setXYZ(2, thresholdX, bracketY, 0.12);
    bracketPositions.setXYZ(3, LIMIT_X_MAX, bracketY, 0.12);
    bracketPositions.setXYZ(4, LIMIT_X_MAX, bracketY + 0.018, 0.12);
    bracketPositions.setXYZ(5, LIMIT_X_MAX, bracketY - 0.018, 0.12);
    bracketPositions.needsUpdate = true;
    const rejectedIndex = Math.max(1, n - 1);
    const rejectedValue = 1 + (rejectedIndex % 2 === 0 ? 1 : -1) / (2 * rejectedIndex);
    rig.rejected.position.set(limitX(rejectedIndex), limitY(rejectedValue), 0.17);
    rig.rejected.visible = witnessAmount > 0.001 && Math.abs(rejectedValue - 1) > epsilon + 1e-12;
    const error = Math.abs(witnessValue - 1);
    const errorText = `|a_N-L|=${error.toFixed(6)}=ε`;
    if (rig.errorLabel.textContent !== errorText) rig.errorLabel.textContent = errorText;
    rig.errorLabel.style.opacity = String(witnessAmount);

    const duration = Math.max(0.0001, limit.end - limit.start);
    const scanPhase = motion === 0 ? 0.5 : wrap01(Math.max(0, t - limit.start) * 0.23);
    const scanX = LIMIT_X_MIN + (LIMIT_X_MAX - LIMIT_X_MIN) * scanPhase;
    const scanY = limitY(1 + epsilon);
    placeSegment(rig.scan, scanX, LIMIT_BOTTOM, scanX, LIMIT_TOP, 0.008);
    placeSegment(rig.scanBracket, scanX - 0.04, scanY, scanX + 0.04, scanY, 0.009);
    rig.scanHead.position.set(scanX, scanY, 0.13);
    rig.scanHead.scale.setScalar(0.9 + Math.sin(t * TAU * 2.5) * 0.1 * motion);
    rig.thresholdHalo.position.set(thresholdX, centerY, 0);
    rig.thresholdHalo.scale.setScalar(1 + Math.sin(t * 2.8) * 0.12 * motion);

    const streamPositions = rig.streams.geometry.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i < LIMIT_STREAM_COUNT; i++) {
      const tailLength = Math.max(1, rig.terms.length - n + 1);
      const index = Math.min(rig.terms.length, n + (i * 7) % tailLength);
      const value = 1 + (index % 2 === 0 ? 1 : -1) / (2 * index);
      const targetX = limitX(index);
      const targetY = limitY(value);
      const sourceX = LIMIT_X_MIN - 0.08 - (i % 3) * 0.018;
      const sourceY = LIMIT_BOTTOM - 0.08 + (i % 4) * 0.025;
      const phase = motion === 0 ? 0.82 : wrap01((t - limit.start) * 0.38 + i / LIMIT_STREAM_COUNT);
      const head = easeOut(phase);
      const tail = Math.max(0, head - 0.24);
      for (let endpoint = 0; endpoint < 2; endpoint++) {
        const p = endpoint === 0 ? tail : head;
        const travel = easeOut(p);
        const x = sourceX + (targetX - sourceX) * travel;
        const y = sourceY + (targetY - sourceY) * travel + Math.sin(travel * Math.PI) * (0.045 + (i % 3) * 0.008);
        streamPositions.setXYZ(i * 2 + endpoint, x, y, 0.055);
      }
    }
    streamPositions.needsUpdate = true;
    rig.streams.visible = t >= limit.start;
    (rig.streams.material as THREE.LineBasicMaterial).opacity = 0.2 + (1 - stage / 4) * 0.08
      + motion * (0.5 + 0.5 * Math.sin(t * 1.9)) * 0.045;

    rig.terms.forEach((point, i) => {
      const index = i + 1;
      const value = 1 + (index % 2 === 0 ? 1 : -1) / (2 * index);
      const arrivalStart = limit.start + duration * (i / (rig.terms.length - 1)) * 0.7;
      const arrivalRaw = progress(t, arrivalStart, arrivalStart + duration * 0.14);
      const arrival = easeOut(arrivalRaw);
      const scanPulse = motion * Math.exp(-((limitX(index) - scanX) ** 2) / 0.0025);
      point.visible = arrival > 0.001;
      point.position.y = limitY(value) - (1 - arrival) * 0.028;
      point.scale.setScalar(Math.max(0.001, arrival * (1 + Math.sin(arrivalRaw * Math.PI) * 0.16 * motion + scanPulse * 0.72)));
      const pointMaterial = point.material as THREE.MeshBasicMaterial;
      pointMaterial.opacity = arrival * (0.82 + scanPulse * 0.18);
      // Follow the shrinking breathing band, not the next stage's target, so terms
      // between the old and new epsilon turn red exactly when the band passes them.
      const color = index >= n ? BLUE : Math.abs(value - 1) <= breathingEpsilon + 1e-12 ? INK : RED;
      pointMaterial.color.set(color);
    });
    rig.counters.forEach((counter, i) => {
      const display = i <= stage ? 'block' : 'none';
      if (counter.style.display !== display) counter.style.display = display;
      counter.style.opacity = i === stage ? '1' : '0.52';
      counter.style.color = i === stage ? BLUE : INK;
      counter.style.fontWeight = i === stage ? '700' : '500';
    });
    const nText = `N=${n}`;
    if (rig.nLabel.textContent !== nText) {
      rig.nLabel.textContent = nText;
      this.moveOverlay(rig.nLabel, limitX(n), 0.435);
    }
  }

  private updateFloat(t: number, limitations: LyricCue) {
    const rig = this.float;
    const hit = this.keyword(limitations, 'LIMITATIONS');
    const amount = easeOut(stageProgress(t, limitations.start, limitations.end, 0.02, 0.9));
    setStrokeProgress(rig.staircase, amount);
    rig.staircaseBlocks.forEach((block, i) => {
      const local = clamp01(amount * rig.staircaseBlocks.length - i);
      const baseScale = block.userData.baseScale as THREE.Vector3;
      block.visible = local > 0.001;
      block.scale.set(baseScale.x * Math.max(0.001, local), baseScale.y * Math.max(0.001, local), baseScale.z);
    });
    const pathPosition = amount * (rig.staircasePath.length - 1);
    const pathIndex = Math.min(rig.staircasePath.length - 2, Math.floor(pathPosition));
    const pathMix = pathPosition - pathIndex;
    rig.glint.position.lerpVectors(rig.staircasePath[pathIndex], rig.staircasePath[pathIndex + 1], pathMix);
    rig.glint.position.z += 0.06;
    rig.glint.visible = amount > 0.001 && amount < 0.999;
    rig.glintHalo.position.set(rig.glint.position.x, rig.glint.position.y, 0);
    rig.glintHalo.visible = rig.glint.visible;
    const motion = this.ctx.reducedMotion ? 0 : 1;
    rig.glintHalo.scale.setScalar(1 + Math.sin(t * TAU * 4) * 0.12 * motion);

    const duration = Math.max(0.0001, limitations.end - limitations.start);
    const quantization = progress(t, limitations.start + duration * 0.38, limitations.start + duration * 0.9);
    const hitProgress = progress(t, hit.start, hit.end);
    const ambientThreshold = motion * (0.5 + 0.5 * Math.sin(t * 2.6)) * 0.12;
    const thresholdPulse = Math.max(motion * Math.sin(hitProgress * Math.PI), ambientThreshold);
    rig.threshold.scale.setScalar(1 + thresholdPulse * 0.24);
    (rig.threshold.material as THREE.MeshBasicMaterial).opacity = 0.78 + thresholdPulse * 0.22;
    rig.boundaryGlow.scale.set(1 + thresholdPulse * 0.16, 1 + thresholdPulse * 0.06, 1);
    (rig.boundaryGlow.material as THREE.MeshBasicMaterial).opacity = 0.035 + thresholdPulse * 0.085;
    rig.rungs.forEach((rung, i) => {
      const offset = i - 7;
      const reveal = smooth(progress(amount, i / (rig.rungs.length - 1) * 0.82, i / (rig.rungs.length - 1) * 0.82 + 0.14));
      const pulseIndex = (offset + 6) / 2;
      const cascadePulse = offset % 2 === 0
        ? motion * Math.exp(-((quantization * 8 - pulseIndex) ** 2) / 0.12)
        : 0;
      const ambientPulse = offset % 2 === 0 ? motion * (0.5 + 0.5 * Math.sin(t * 2.1 + i * 0.55)) * 0.09 : 0;
      const pulse = cascadePulse + ambientPulse;
      rung.visible = reveal > 0.001;
      rung.scale.setScalar(Math.max(0.001, reveal * (1 + pulse * 0.78)));
      const rungMaterial = rung.material as THREE.MeshBasicMaterial;
      rungMaterial.opacity = reveal * Math.min(1, 0.78 + pulse * 0.22);
      rungMaterial.color.set(BLUE).lerp(this.glintColor, Math.min(0.9, pulse * 0.85));
    });
    rig.missing.forEach((mark, i) => {
      const reveal = smooth(progress(quantization, i * 0.12, i * 0.12 + 0.16));
      const cascadePulse = motion * Math.exp(-((quantization * 4 - i) ** 2) / 0.12);
      const ambientPulse = motion * (0.5 + 0.5 * Math.sin(t * 2.4 + i * 0.8)) * 0.06;
      const pulse = cascadePulse + ambientPulse;
      mark.visible = reveal > 0.001;
      mark.scale.setScalar(Math.max(0.001, reveal * (1 + pulse * 0.28)));
      const markMaterial = mark.material as THREE.MeshBasicMaterial;
      markMaterial.opacity = reveal * Math.min(1, 0.72 + pulse * 0.28);
      markMaterial.color.set(RED).lerp(this.glintColor, Math.min(0.8, pulse * 0.7));
      const guide = rig.missingGuides[i];
      guide.visible = mark.visible;
      (guide.material as THREE.LineBasicMaterial).opacity = reveal * (0.36 + pulse * 0.3);
    });

    rig.cascade.forEach((item, i) => {
      const missing = i * 2 + 1;
      const x = -1.42 + (missing + 8) / 18 * 1.86;
      const requestedY = -0.4 + (missing + 8) / 18 * 0.8;
      const storedY = -0.4 + (storedFloat64(missing) + 8) / 18 * 0.8;
      const snapRaw = progress(t, limitations.start + duration * (0.42 + i * 0.065), limitations.start + duration * (0.58 + i * 0.065));
      const snap = motion === 0 ? 1 : smooth(snapRaw);
      const visible = amount > 0.15 && snapRaw > 0.001;
      item.requested.visible = visible;
      item.tether.visible = visible;
      item.requested.position.set(x, requestedY + (storedY - requestedY) * snap, 0.22);
      item.requested.scale.setScalar(1 + Math.sin(snapRaw * Math.PI) * 0.45 * motion);
      const requestedMaterial = item.requested.material as THREE.MeshBasicMaterial;
      requestedMaterial.opacity = 0.52 + snap * 0.48;
      requestedMaterial.color.set(BLUE).lerp(this.glintColor, (1 - snap) * 0.42);
      (item.tether.material as THREE.LineBasicMaterial).opacity = 0.26 + snap * 0.24;
      item.label.style.visibility = visible ? 'visible' : 'hidden';
      if (visible) {
        TANGENT_A.set(x, requestedY + 0.06, 0.22);
        this.projectAnnotation(item.label, rig.staircase.parent!, TANGENT_A);
      }
    });

    const numberY = -0.455;
    const travelerOffset = motion === 0 ? 1 : -8 + wrap01((t - limitations.start) * 0.28) * 18;
    const travelerX = -1.42 + (travelerOffset + 8) / 18 * 1.86;
    const trailX = -1.42 + (Math.max(-8, travelerOffset - 1.4) + 8) / 18 * 1.86;
    const numberVisible = amount > 0.2;
    rig.numberTraveler.visible = numberVisible;
    rig.numberTrail.visible = numberVisible;
    rig.numberTraveler.position.set(travelerX, numberY, 0.22);
    rig.numberTraveler.scale.setScalar(0.9 + Math.sin(t * TAU * 2.2) * 0.1 * motion);
    setSegmentEndpoints(rig.numberTrail, trailX, numberY, travelerX, numberY, 0.18);
    rig.numberPulses.forEach((pulse, i) => {
      const offset = i * 2 - 6;
      const x = -1.42 + (offset + 8) / 18 * 1.86;
      const strength = motion * Math.exp(-((offset - travelerOffset) ** 2) / 0.7);
      pulse.visible = numberVisible;
      pulse.position.x = x;
      pulse.scale.setScalar(0.72 + strength * 0.9);
      const pulseMaterial = pulse.material as THREE.MeshBasicMaterial;
      pulseMaterial.opacity = 0.32 + strength * 0.68;
      pulseMaterial.color.set(BLUE).lerp(this.glintColor, strength * 0.9);
    });

    const probeIndex = Math.min(rig.cascade.length - 1, Math.floor(quantization * rig.cascade.length));
    const probeOffset = probeIndex * 2 + 1;
    const storedOffset = storedFloat64(probeOffset);
    const probeEqual = storedOffset === probeOffset;
    const lost = storedOffset - probeOffset;
    const probeText = `> probe k = ${probeOffset}\n< stored - 2**53 = ${storedOffset}\n< offset === k : ${String(probeEqual)}\n< lost = ${lost}`;
    if (rig.probe.textContent !== probeText) rig.probe.textContent = probeText;
    const probeTitle = `PROBE · +${probeOffset} REQUEST`;
    if (rig.probeTitle.textContent !== probeTitle) rig.probeTitle.textContent = probeTitle;

    const collision = TWO_53 + 1 === TWO_53;
    const prefix = `> ${FLOAT_EXPRESSION}\n< `;
    if (rig.terminal.firstChild?.nodeValue !== prefix) {
      rig.terminal.replaceChildren(document.createTextNode(prefix), rig.result);
    }
    const resultText = String(collision);
    if (rig.result.textContent !== resultText) rig.result.textContent = resultText;
    const resultEmphasis = smooth(progress(t, hit.start, limitations.end));
    const resultGlow = resultEmphasis * (motion === 0 ? 0.25 : 1);
    rig.result.style.backgroundColor = `rgba(193,154,75,${0.12 + resultGlow * 0.28})`;
    rig.result.style.boxShadow = `0 0 ${resultGlow * 12}px rgba(193,154,75,0.42)`;
    rig.result.style.transform = `scale(${1 + thresholdPulse * 0.08})`;
  }

  update(t: number, ctx: SceneContext): void {
    this.ctx = ctx;
    if (this.sectionSource !== ctx.cues.sections) {
      this.sectionSource = ctx.cues.sections;
      this.section = ctx.cues.sections.find(item => item.id === this.id);
    }
    const section = this.section;
    const l9 = this.cue(ctx, 9);
    const l10 = this.cue(ctx, 10);
    const l11 = this.cue(ctx, 11);
    const l12 = this.cue(ctx, 12);
    const l13 = this.cue(ctx, 13);
    const l14 = this.cue(ctx, 14);
    const l15 = this.cue(ctx, 15);
    const l16 = this.cue(ctx, 16);
    this.updatePaper(t, ctx.reducedMotion);
    this.plates.forEach(plate => this.resetPlateMaterials(plate));
    const inSection = !!section && t >= section.start && t < section.end;
    const dimensionPresence = inSection ? this.phrasePresence(t, l9, l10, 0, 0.22, 0.34, 0.22) : 0;
    const circlePresence = inSection ? this.phrasePresence(t, l11, l12, 0.22, 0.22, 0.3, 0.22) : 0;
    const sinePresence = inSection ? this.phrasePresence(t, l13, l14, 0.22, 0.22, 0.3, 0.22) : 0;
    const limitPresence = inSection ? this.phrasePresence(t, l15, l15, 0.18, 0.4, 0.3, 0.34) : 0;
    const floatPresence = inSection ? this.phrasePresence(t, l16, l16, 0.46, 0.24, 0.42, 0.24) : 0;
    // Text handoff: the outgoing plate is opaque only until just before the next
    // plate's cue, and the incoming plate starts after the old text is gone.
    const plateStarts = [l9?.start, l11?.start, l13?.start, l15?.start, l16?.start];
    const readable = [dimensionPresence, circlePresence, sinePresence, limitPresence, floatPresence].map((value, i) => {
      const start = plateStarts[i] ?? (section?.start ?? t);
      const next = plateStarts[i + 1];
      const enter = smooth(progress(t, start - 0.02, start + 0.12));
      const exit = next === undefined ? 1 : 1 - smooth(progress(t, next - 0.18, next - 0.02));
      return value * enter * exit;
    });
    const fallbackStart = section?.start ?? t;
    const fallbackEnd = section?.end ?? t + 1;
    const tangentDuration = Math.max(0.0001, (l14?.end ?? fallbackEnd) - (l14?.start ?? fallbackStart));
    const tangentElapsed = Math.max(0, t - (l14?.start ?? fallbackStart) - tangentDuration * 0.52);
    const circleStart = l11?.start ?? fallbackStart;
    const circleEnd = l11?.end ?? fallbackEnd;
    const circumferenceStart = l12?.start ?? fallbackEnd;
    const circleTurn = progress(t, circleStart, circleEnd);
    const circleAmbient = ctx.reducedMotion ? 0 : smooth(progress(t, circumferenceStart - 0.12, circumferenceStart + 0.18))
      * Math.max(0, t - circumferenceStart + 0.12) * 0.58;
    this.cameraShots.dimensionPan = smooth(progress(t, l9?.start ?? fallbackStart, l10?.end ?? fallbackEnd));
    this.cameraShots.dimensionPoint = smooth(progress(t, (l9?.start ?? fallbackStart) - 0.02, (l9?.start ?? fallbackStart) + 0.45))
      * (1 - smooth(progress(t, (l10?.start ?? fallbackEnd) - 0.06, (l10?.start ?? fallbackEnd) + 0.55)));
    this.cameraShots.circleTheta = circleTurn * TAU + circleAmbient;
    this.cameraShots.circleUnroll = easeOut(stageProgress(
      t,
      l12?.start ?? fallbackEnd,
      l12?.end ?? fallbackEnd,
      0.08,
      0.9,
    ));
    const sinePhase = ctx.reducedMotion ? 0.5 : wrap01(
      smooth(progress(t, l14?.start ?? fallbackStart, l14?.end ?? fallbackEnd)) + tangentElapsed * 0.62,
    );
    this.cameraShots.sineTheta = -Math.PI + TAU * sinePhase;
    this.cameraShots.limitPush = smooth(progress(t, l15?.start ?? fallbackStart, l15?.end ?? fallbackEnd));
    const limitationsHit = l16 ? this.keyword(l16, 'LIMITATIONS') : { start: fallbackEnd, end: fallbackEnd };
    this.cameraShots.floatPush = smooth(progress(t, limitationsHit.start - 0.28, l16?.end ?? fallbackEnd));
    let bridge = 0;
    for (const boundary of [l11?.start, l13?.start, l15?.start, l16?.start]) {
      if (boundary === undefined) continue;
      const phase = (t - boundary + 0.24) / 0.48;
      if (phase > 0 && phase < 1) bridge = Math.max(bridge, Math.sin(phase * Math.PI));
    }
    this.cameraShots.bridge = ctx.reducedMotion ? 0 : bridge;
    this.updateCamera(t, ctx, [dimensionPresence, circlePresence, sinePresence, limitPresence, floatPresence]);
    this.showPlate('dimension', dimensionPresence, readable[0]);
    this.showPlate('circle', circlePresence, readable[1]);
    this.showPlate('sine', sinePresence, readable[2]);
    this.showPlate('limit', limitPresence, readable[3]);
    this.showPlate('float', floatPresence, readable[4]);
    this.updateWipe(t, ctx.reducedMotion, [l11?.start, l13?.start, l15?.start, l16?.start]);
    const beat = ctx.reducedMotion ? 0 : Math.exp(-ctx.audio.beatPhase * 9);
    this.updateRail(t, [dimensionPresence, circlePresence, sinePresence, limitPresence, floatPresence], plateStarts, inSection, beat);
    if (dimensionPresence > 0.001 && l9 && l10) this.updateDimension(t, l9, l10);
    if (circlePresence > 0.001 && l11 && l12) this.updateCircle(t, l11, l12);
    if (sinePresence > 0.001 && l13 && l14) this.updateSine(t, l13, l14);
    if (limitPresence > 0.001 && l15) this.updateLimit(t, l15);
    if (floatPresence > 0.001 && l16) this.updateFloat(t, l16);
    this.fadePlateMaterials(this.platesByKey.get('dimension')!, dimensionPresence);
    this.fadePlateMaterials(this.platesByKey.get('circle')!, circlePresence);
    this.fadePlateMaterials(this.platesByKey.get('sine')!, sinePresence);
    this.fadePlateMaterials(this.platesByKey.get('limit')!, limitPresence);
    this.fadePlateMaterials(this.platesByKey.get('float')!, floatPresence);
  }

  dispose(): void {
    this.cueSource = null;
    this.sectionSource = null;
    this.section = undefined;
    this.cuesByLine.clear();
    this.placed.length = 0;
    this.placedByElement.clear();
    this.plates.length = 0;
    this.platesByKey.clear();
    this.overlay.replaceChildren();
    super.dispose();
  }
}

export const s03: SceneModule = {
  id: 'S03',
  title: 'DEFINITIONS',
  create: () => new DefinitionsScene(),
};

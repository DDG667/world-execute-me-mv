import * as THREE from 'three';
import type { SceneContext, SceneModule } from '../core/types';
import type { Cues, LyricCue } from '../timeline/types';
import { clamp, lerp, mulberry32, smooth } from '../core/math';
import { BaseScene } from './BaseScene';

const FORK_BOMB = ':(){ :|:& };:' as const;
const GENERATIONS = 12;
const PROCESS_LIMIT = 2 ** GENERATIONS;
const BRANCH_SCALE = 2 ** (-1 / 3);
const FRAME_RATE = 60;
const TILE_CAP = 16;
const BRANCH_SEGMENTS = 4;
const AXIS_NAMES = ['X', 'Y', 'Z'] as const;
const AXIS_COLORS = ['#ef4b3d', '#efc34b', '#4384d7'] as const;
const PAPER = '#f1eee3';
const LINEAGE_GENERATIONS = 9;
const LENS_RADIUS = 0.205;
const COUNTDOWN_LEAD = 0.08;
const TRANSITION_SECONDS = 0.32;

type TimedKeyword = LyricCue['keywords'][number];

const fullscreenVertex = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const branchVertex = /* glsl */ `
  attribute vec3 aColor;
  attribute float aBirth;
  attribute float aDuration;
  attribute float aAlong;
  uniform float uTime;
  uniform float uMotion;
  uniform float uAudio;
  uniform float uDensity;
  varying vec3 vColor;
  varying float vEnergy;

  void main() {
    float age = max(0.0, uTime - aBirth);
    float travel = clamp(age / max(0.001, aDuration), 0.0, 1.0);
    float wave = exp(-pow((aAlong - travel) * 11.0, 2.0));
    float stream = pow(max(0.0, sin(age * 5.4 - aAlong * 8.0 + aBirth * 0.37)), 10.0);
    float hold = exp(-age * 1.2) * smoothstep(0.0, 0.15, aDuration - age);
    vColor = aColor;
    vEnergy = (0.56 + uMotion * (wave * 1.3 + stream * 0.34 + hold * 0.85) + uAudio * 0.16) * uDensity;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const branchFragment = /* glsl */ `
  varying vec3 vColor;
  varying float vEnergy;
  void main() {
    gl_FragColor = vec4(vColor * vEnergy, 0.86);
  }
`;

const branchVolumeVertex = /* glsl */ `
  attribute vec3 aStart;
  attribute vec3 aEnd;
  attribute vec3 aColor;
  attribute float aBirth;
  attribute float aDuration;
  attribute float aRadius;
  uniform float uTime;
  uniform float uMotion;
  uniform float uAudio;
  uniform float uDensity;
  varying vec3 vColor;
  varying vec3 vNormal;
  varying vec3 vView;
  varying float vEnergy;

  void main() {
    float age = max(0.0, uTime - aBirth);
    float travel = clamp(age / max(0.001, aDuration), 0.0, 1.0);
    float along = clamp(position.y + 0.5, 0.0, 1.0);
    float wave = exp(-pow((along - travel) * 10.0, 2.0));
    float hold = exp(-age * 1.2) * smoothstep(0.0, 0.15, aDuration - age);
    vec3 axis = normalize(aEnd - aStart);
    vec3 tangent = normalize(cross(axis, abs(axis.y) > 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0)));
    vec3 bitangent = normalize(cross(tangent, axis));
    float radius = aRadius * (1.0 + uMotion * (wave * 0.8 + hold * 0.45));
    vec3 center = mix(aStart, aEnd, along);
    vec3 worldPosition = center + (tangent * position.x + bitangent * position.z) * radius;
    vec4 mv = modelViewMatrix * vec4(worldPosition, 1.0);
    vNormal = normalize(normalMatrix * (tangent * normal.x + axis * normal.y + bitangent * normal.z));
    vView = -mv.xyz;
    vColor = aColor;
    vEnergy = (0.58 + uMotion * (wave * 1.45 + hold * 0.75) + uAudio * 0.16) * uDensity;
    gl_Position = projectionMatrix * mv;
  }
`;

const branchVolumeFragment = /* glsl */ `
  uniform float uDensity;
  varying vec3 vColor;
  varying vec3 vNormal;
  varying vec3 vView;
  varying float vEnergy;
  void main() {
    vec3 normal = normalize(vNormal);
    vec3 viewDirection = normalize(vView);
    float diffuse = max(0.0, dot(normal, normalize(vec3(-0.35, 0.7, 0.6))));
    float rim = pow(1.0 - abs(dot(normal, viewDirection)), 2.2);
    float alpha = clamp(0.1 + diffuse * 0.24 + rim * 0.34 + vEnergy * 0.08, 0.0, 0.58) * uDensity;
    gl_FragColor = vec4(vColor * (0.5 + diffuse * 0.8 + rim * 0.9) * vEnergy, alpha);
  }
`;

const processVertex = /* glsl */ `
  attribute vec3 aColor;
  attribute float aBirth;
  attribute float aDuration;
  attribute float aGeneration;
  uniform float uTime;
  uniform float uResolutionY;
  uniform float uMotion;
  uniform float uAudio;
  uniform float uDensity;
  varying vec3 vColor;
  varying float vEnergy;
  varying float vPulse;

  void main() {
    float age = max(0.0, uTime - aBirth);
    float hold = exp(-age * 1.2) * smoothstep(0.0, 0.15, aDuration - age) * uMotion;
    float root = 1.0 - step(0.5, aGeneration);
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    float size = (9.0 + root * 9.0 + hold * 14.0) * uResolutionY * uDensity;
    gl_PointSize = clamp(size / max(120.0, -mv.z * 300.0), 1.25, 18.0);
    vColor = aColor;
    vEnergy = (0.78 + hold * 1.15 + uAudio * 0.4) * uDensity;
    vPulse = hold;
    gl_Position = projectionMatrix * mv;
  }
`;

const processFragment = /* glsl */ `
  varying vec3 vColor;
  varying float vEnergy;
  varying float vPulse;
  void main() {
    vec2 q = gl_PointCoord - 0.5;
    float d = length(q);
    if (d > 0.5) discard;
    float core = 1.0 - smoothstep(0.06, 0.46, d);
    float halo = exp(-d * d * 18.0);
    float ring = exp(-pow((d - 0.34) * 24.0, 2.0)) * vPulse;
    float alpha = max(core, ring * 0.82);
    gl_FragColor = vec4(vColor * (vEnergy * (0.82 + halo * 0.55) + ring * 1.8), alpha);
  }
`;

const processVolumeVertex = /* glsl */ `
  attribute vec3 aOffset;
  attribute vec3 aColor;
  attribute float aScale;
  attribute float aBirth;
  attribute float aDuration;
  attribute float aGeneration;
  uniform float uTime;
  uniform float uMotion;
  uniform float uAudio;
  uniform float uDensity;
  varying vec3 vColor;
  varying vec3 vNormal;
  varying vec3 vView;
  varying float vEnergy;
  varying float vPulse;

  void main() {
    float age = max(0.0, uTime - aBirth);
    float hold = exp(-age * 1.2) * smoothstep(0.0, 0.15, aDuration - age) * uMotion;
    float pulse = 1.0 + hold * 0.7 + uMotion * 0.06 * sin(uTime * 3.0 + aGeneration * 1.7);
    float angle = uTime * 0.22 * uMotion + aGeneration * 0.41;
    mat2 spin = mat2(cos(angle), -sin(angle), sin(angle), cos(angle));
    vec3 local = position * aScale * pulse;
    local.xz = spin * local.xz;
    vec3 localNormal = normal;
    localNormal.xz = spin * localNormal.xz;
    vec4 mv = modelViewMatrix * vec4(aOffset + local, 1.0);
    vNormal = normalize(normalMatrix * localNormal);
    vView = -mv.xyz;
    vColor = aColor;
    vEnergy = (0.8 + hold * 1.05 + uAudio * 0.38) * uDensity;
    vPulse = hold;
    gl_Position = projectionMatrix * mv;
  }
`;

const processVolumeFragment = /* glsl */ `
  varying vec3 vColor;
  varying vec3 vNormal;
  varying vec3 vView;
  varying float vEnergy;
  varying float vPulse;
  void main() {
    vec3 normal = normalize(vNormal);
    vec3 viewDirection = normalize(vView);
    float diffuse = max(0.0, dot(normal, normalize(vec3(-0.4, 0.75, 0.55))));
    float rim = pow(1.0 - abs(dot(normal, viewDirection)), 2.0);
    float alpha = clamp(0.42 + diffuse * 0.3 + rim * 0.24 + vPulse * 0.12, 0.0, 0.94);
    gl_FragColor = vec4(vColor * (0.55 + diffuse * 0.95 + rim * 0.8) * vEnergy, alpha);
  }
`;

const tileFragment = /* glsl */ `
  uniform sampler2D uAtlas;
  uniform vec2 uGrid;
  uniform vec2 uCellSize;
  uniform float uViewTick;
  uniform float uTransition;
  uniform float uAudio;
  uniform vec2 uLensCenter;
  uniform float uLensRadius;
  uniform float uLensAspect;
  uniform float uLensZoom;
  uniform float uLensPulse;
  uniform float uLensGain;
  uniform float uLensView;
  varying vec2 vUv;

  float hash21(vec2 p) {
    vec3 q = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
  }

  float hairline(vec2 p, vec2 a, vec2 b, float halfWidth) {
    vec2 pa = p - a;
    vec2 ba = b - a;
    float h = clamp(dot(pa, ba) / max(1e-4, dot(ba, ba)), 0.0, 1.0);
    return 1.0 - smoothstep(halfWidth, halfWidth + 0.55, length(pa - ba * h));
  }

  float digitMask(float digit) {
    if (digit < 0.5) return 63.0;
    if (digit < 1.5) return 6.0;
    if (digit < 2.5) return 91.0;
    if (digit < 3.5) return 79.0;
    if (digit < 4.5) return 102.0;
    if (digit < 5.5) return 109.0;
    if (digit < 6.5) return 125.0;
    if (digit < 7.5) return 7.0;
    if (digit < 8.5) return 127.0;
    if (digit < 9.5) return 111.0;
    if (digit < 10.5) return 119.0;
    if (digit < 11.5) return 124.0;
    if (digit < 12.5) return 57.0;
    if (digit < 13.5) return 94.0;
    if (digit < 14.5) return 121.0;
    return 113.0;
  }

  float segmentOn(float maskValue, float bitIndex) {
    return mod(floor(maskValue / pow(2.0, bitIndex)), 2.0);
  }

  float sevenSegment(vec2 p, float digit) {
    float maskValue = digitMask(digit);
    float w = 0.4;
    float top = max(
      hairline(p, vec2(1.15, 8.3), vec2(4.15, 8.3), w) * segmentOn(maskValue, 0.0),
      max(
        hairline(p, vec2(0.45, 8.0), vec2(0.45, 5.05), w) * segmentOn(maskValue, 5.0),
        hairline(p, vec2(4.85, 8.0), vec2(4.85, 5.05), w) * segmentOn(maskValue, 1.0)
      )
    );
    float middle = hairline(p, vec2(1.15, 4.5), vec2(4.15, 4.5), w) * segmentOn(maskValue, 6.0);
    float bottom = max(
      hairline(p, vec2(1.15, 0.7), vec2(4.15, 0.7), w) * segmentOn(maskValue, 3.0),
      max(
        hairline(p, vec2(0.45, 4.0), vec2(0.45, 1.0), w) * segmentOn(maskValue, 4.0),
        hairline(p, vec2(4.85, 4.0), vec2(4.85, 1.0), w) * segmentOn(maskValue, 2.0)
      )
    );
    return max(max(top, middle), bottom);
  }

  float cellIndices(vec2 p, vec2 cell) {
    float maskValue = 0.0;
    if (p.x > -1.0 && p.y > -1.0 && p.x < 17.0 && p.y < 10.0) {
      float xDigit = sevenSegment(p, mod(cell.x, 16.0));
      float separator = max(
        1.0 - smoothstep(0.35, 1.0, length(p - vec2(6.35, 6.0))),
        1.0 - smoothstep(0.35, 1.0, length(p - vec2(6.35, 3.0)))
      );
      float yDigit = sevenSegment(p - vec2(8.0, 0.0), mod(cell.y, 16.0));
      maskValue = max(xDigit, max(separator * 0.55, yDigit));
    }
    return maskValue;
  }

  void main() {
    vec2 grid = max(uGrid, vec2(1.0));
    vec2 cell = floor(vUv * grid);
    vec2 local = fract(vUv * grid);
    float cellWidth = max(1.0, uCellSize.x);
    float cellHeight = max(1.0, uCellSize.y);
    vec2 cellPx = local * vec2(cellWidth, cellHeight);

    float radial = clamp(length((cell + 0.5) / grid - 0.5) / 0.7071, 0.0, 1.0);
    float cellDelay = radial * 0.42;
    float arrival = smoothstep(cellDelay, min(1.0, cellDelay + 0.5), uTransition);
    float arrivalArc = sin(3.14159265 * arrival);

    float view = uGrid.x < 1.5 ? 0.0 : mod(uViewTick, 4.0);
    vec2 inset = clamp((local - 0.5) * (1.0 + (1.0 - arrival) * 0.062) + 0.5, vec2(0.004), vec2(0.996));
    vec2 gUv = (cell + inset) / grid;
    vec2 uv = vec2((view + gUv.x) * 0.25, gUv.y);

    vec3 color = texture2D(uAtlas, uv).rgb;
    color *= 0.985 + hash21(cell) * 0.03;
    color *= 0.965 + 0.035 * clamp(0.55 - (local.y - 0.5) * 0.5 - (local.x - 0.5) * 0.18, 0.0, 1.0);

    float edge = min(min(local.x, 1.0 - local.x) * cellWidth, min(local.y, 1.0 - local.y) * cellHeight);
    float leftPx = local.x * cellWidth;
    float rightPx = (1.0 - local.x) * cellWidth;
    float bottomPx = local.y * cellHeight;
    float topPx = (1.0 - local.y) * cellHeight;
    float frame = smoothstep(0.6, 2.6, edge);
    color *= mix(0.14, 1.0, frame);
    color -= color * max(1.0 - smoothstep(0.0, 2.4, bottomPx), 1.0 - smoothstep(0.0, 2.4, rightPx)) * 0.2;
    color += vec3(0.07, 0.105, 0.11) * max(1.0 - smoothstep(0.0, 1.7, topPx), 1.0 - smoothstep(0.0, 1.7, leftPx));

    float detail = mix(0.4, 1.0, arrival);
    float borderLine = 1.0 - smoothstep(0.0, 1.05, abs(edge - 1.35));
    vec2 cornerPx = vec2(min(local.x, 1.0 - local.x) * cellWidth, min(local.y, 1.0 - local.y) * cellHeight);
    float cornerTick = max(
      (1.0 - smoothstep(0.0, 0.9, abs(cornerPx.x - 1.35))) * step(cornerPx.y, 7.0),
      (1.0 - smoothstep(0.0, 0.9, abs(cornerPx.y - 1.35))) * step(cornerPx.x, 7.0)
    );
    float edgeTrace = max(borderLine * 0.5, cornerTick * 0.9) * detail;
    color += vec3(0.055, 0.135, 0.145) * edgeTrace;

    float traceSeedA = hash21(cell * 1.37 + vec2(4.7, 9.3));
    float traceSeedB = hash21(cell * 1.91 + vec2(11.1, 2.9));
    float traceY = 2.35;
    float traceStartX = 10.0 + traceSeedA * 22.0;
    float traceEndX = min(cellWidth - 9.0, traceStartX + 15.0 + traceSeedA * 34.0);
    float traceRun = step(0.24, traceSeedA) * hairline(cellPx, vec2(traceStartX, traceY), vec2(traceEndX, traceY), 0.4);
    float viaH = 1.0 - smoothstep(0.85, 1.65, length(cellPx - vec2(traceEndX, traceY)));
    float traceX = cellWidth - 2.35;
    float traceStartY = 11.0 + traceSeedB * 16.0;
    float traceEndY = min(cellHeight - 9.0, traceStartY + 12.0 + traceSeedB * 22.0);
    float traceRunV = step(0.4, traceSeedB) * hairline(cellPx, vec2(traceX, traceStartY), vec2(traceX, traceEndY), 0.4);
    float viaV = 1.0 - smoothstep(0.85, 1.65, length(cellPx - vec2(traceX, traceEndY)));
    float viaHAmount = viaH * step(0.24, traceSeedA);
    float viaVAmount = viaV * step(0.4, traceSeedB);
    float traceAlpha = (traceRun + traceRunV) * 0.16 + (viaHAmount + viaVAmount) * 0.4;
    color += mix(vec3(0.12, 0.32, 0.34), vec3(0.5, 0.42, 0.2), clamp(viaHAmount + viaVAmount, 0.0, 1.0)) * traceAlpha * detail;

    float indices = cellIndices(cellPx - vec2(7.0, cellHeight - 17.0), cell);
    color += vec3(0.19, 0.32, 0.38) * indices * 0.55 * detail;

    float angle = atan(local.y - 0.5, local.x - 0.5);
    float headPhase = arrival * 6.2831853 + hash21(cell + 5.2) * 6.2831853;
    float angleDelta = abs(mod(angle - headPhase + 3.14159265, 6.2831853) - 3.14159265);
    float head = exp(-angleDelta * angleDelta * 9.0) * (1.0 - smoothstep(1.2, 3.4, edge)) * arrivalArc;
    color += vec3(0.62, 0.55, 0.28) * head * 0.4;
    color += vec3(0.45, 0.38, 0.16) * borderLine * arrivalArc * 0.24;

    color += vec3(0.016, 0.03, 0.034) * (1.0 - smoothstep(0.0, 0.86, length(vUv - 0.5)));

    vec2 lensP = vUv - uLensCenter;
    lensP.x *= uLensAspect;
    float lensD = length(lensP);
    if (lensD < uLensRadius) {
      vec2 lensUv = uLensCenter + vec2(lensP.x / uLensAspect, lensP.y) / uLensZoom;
      lensUv = clamp(lensUv, vec2(0.002), vec2(0.998));
      vec3 lensColor = texture2D(uAtlas, vec2((uLensView + lensUv.x) * 0.25, lensUv.y)).rgb;
      lensColor = lensColor / (vec3(1.0) + lensColor * 1.6) * 1.1 * uLensGain;
      float core = smoothstep(0.0, uLensRadius, lensD);
      lensColor *= 0.86 + (1.0 - core) * 0.22;
      float angle = atan(lensP.y, lensP.x);
      float ticks = pow(max(0.0, cos(angle * 4.0)), 90.0)
        * smoothstep(uLensRadius - 0.032, uLensRadius - 0.008, lensD);
      float rim = smoothstep(uLensRadius - 0.006, uLensRadius, lensD);
      vec3 gold = vec3(0.937, 0.765, 0.294);
      lensColor = mix(lensColor, gold, rim * 0.88);
      lensColor += gold * (ticks * 0.55 + uLensPulse * 0.08 + uAudio * 0.05);
      color = lensColor;
    }

    float vignette = 1.0 - smoothstep(0.34, 0.82, length(vUv - 0.5)) * 0.34;
    gl_FragColor = vec4(color * vignette, 1.0);
  }
`;

const shockVertex = /* glsl */ `
  varying vec3 vLocal;
  varying vec3 vNormal;
  varying vec3 vView;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vLocal = position;
    vNormal = normalize(normalMatrix * normal);
    vView = -mv.xyz;
    gl_Position = projectionMatrix * mv;
  }
`;

const shockFragment = /* glsl */ `
  uniform float uOpacity;
  varying vec3 vLocal;
  varying vec3 vNormal;
  varying vec3 vView;
  void main() {
    vec3 normal = normalize(vNormal);
    vec3 viewDirection = normalize(vView);
    float fresnel = pow(1.0 - abs(dot(normal, viewDirection)), 2.3);
    float longitude = atan(vLocal.z, vLocal.x);
    float latitude = asin(clamp(vLocal.y, -1.0, 1.0));
    float meridians = exp(-pow(sin(longitude * 18.0) * 36.0, 2.0));
    float parallels = exp(-pow(sin(latitude * 15.0) * 36.0, 2.0));
    float shell = max(meridians, parallels);
    float alpha = (fresnel * 0.82 + shell * 0.24) * uOpacity;
    gl_FragColor = vec4(vec3(1.0, 0.16, 0.08) * (1.1 + fresnel * 1.9 + shell * 0.5), alpha);
  }
`;

class ExecutionScene extends BaseScene {
  readonly id = 'S12';
  readonly title = 'EXECUTION';

  private readonly worldScene = new THREE.Scene();
  private readonly sourceCameras = Array.from({ length: 4 }, () => new THREE.PerspectiveCamera(42, 1, 0.01, 120));
  private readonly treeCenter = new THREE.Vector3(0.08, 0, 0);
  private readonly clearColor = new THREE.Color();
  private readonly savedViewport = new THREE.Vector4();
  private readonly savedScissor = new THREE.Vector4();

  private forkHits: TimedKeyword[] = [];
  private countdownHits: TimedKeyword[] = [];
  private killHit!: TimedKeyword;
  private sectionStart = 0;
  private typeStart = 0;
  private typeEnd = 0;
  private typeDuration = 1;
  private frontierStarts: number[] = [];

  private atlas!: THREE.WebGLRenderTarget;
  private sourceWidth = 0;
  private sourceHeight = 0;
  private displayMaterial!: THREE.ShaderMaterial;
  private displayQuad!: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  private branchLines!: THREE.LineSegments<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private processPoints!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private branchMaterial!: THREE.ShaderMaterial;
  private processMaterial!: THREE.ShaderMaterial;
  private branchVolume!: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial>;
  private branchVolumeMaterial!: THREE.ShaderMaterial;
  private processNodes!: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial>;
  private processNodeMaterial!: THREE.ShaderMaterial;
  private readonly countdownRingGroup = new THREE.Group();
  private readonly countdownRingMeshes: THREE.Mesh<THREE.TorusGeometry, THREE.MeshBasicMaterial>[] = [];
  private readonly countdownRingTilts = [
    new THREE.Euler(0.42, 0.18, 0),
    new THREE.Euler(1.12, -0.38, 0.5),
    new THREE.Euler(0.68, 1.22, -0.28),
  ];
  private readonly countdownColor = new THREE.Color();
  private pidTickerDisplay!: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private pidTickerEcho!: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private pidTickerTexture!: THREE.CanvasTexture;
  private shockSphere!: THREE.Mesh<THREE.SphereGeometry, THREE.ShaderMaterial>;
  private shockMaterial!: THREE.ShaderMaterial;
  private lensLabel!: HTMLDivElement;
  private wavefront!: HTMLDivElement;

  private lineagePanel!: HTMLDivElement;
  private lineageGroups: SVGGElement[] = [];
  private lineageNodes: SVGCircleElement[][] = [];
  private lineageEdges: SVGLineElement[][] = [];
  private lineageNodeBase: number[][] = [];
  private lineageEdgeBase: number[][] = [];
  private lineageFootLeft!: HTMLSpanElement;
  private lineageFootRight!: HTMLSpanElement;
  private lineageLastActive = -1;
  private lineageColorGeneration = -1;

  private schedulerPanel!: HTMLDivElement;
  private schedulerStatus!: HTMLSpanElement;
  private schedulerTimer!: HTMLDivElement;
  private schedulerSub!: HTMLDivElement;
  private schedulerBarFill!: HTMLDivElement;
  private schedulerTicks: HTMLSpanElement[] = [];
  private schedulerKillTick!: HTMLSpanElement;
  private schedulerRingProgress!: SVGCircleElement;
  private schedulerRingLabel!: HTMLDivElement;
  private schedulerRingLength = 0;
  private schedulerMeta!: HTMLDivElement;
  private schedulerTicker!: HTMLDivElement;

  private terminalPanel!: HTMLDivElement;
  private codeChars: HTMLSpanElement[] = [];
  private codeCursor!: HTMLSpanElement;
  private terminalStatus!: HTMLDivElement;
  private terminalOutput!: HTMLPreElement;
  private counterValue!: HTMLDivElement;
  private counterMeta!: HTMLDivElement;
  private counterDot!: HTMLSpanElement;
  private pidTickerTrack!: HTMLDivElement;
  private pidTickerCurrent!: HTMLDivElement;
  private pidTickerNext!: HTMLDivElement;
  private telemetry!: HTMLDivElement;
  private countdown!: HTMLDivElement;
  private countdownWord!: HTMLDivElement;
  private countdownStep!: HTMLDivElement;
  private countdownRing!: HTMLDivElement;
  private countdownTrails: HTMLDivElement[] = [];
  private killBanner!: HTMLDivElement;
  private killCount!: HTMLDivElement;
  private killShock!: HTMLDivElement;
  private flash!: HTMLDivElement;
  private blackout!: HTMLDivElement;
  private residue!: HTMLDivElement;
  private residuePids!: HTMLDivElement;
  private hostControls: HTMLElement | null = null;
  private hostProgress: HTMLElement | null = null;
  private savedControlsVisibility = '';
  private savedProgressOpacity = '';

  private lastGeneration = -1;
  private lastTyped = -1;
  private lastKilled: boolean | null = null;

  constructor() {
    super(true, 42);
    this.scene.background = new THREE.Color(0x000000);
    this.worldScene.background = new THREE.Color('#020507');
  }

  override init(ctx: SceneContext): void {
    super.init(ctx);
    const host = this.overlay.parentElement;
    this.hostControls = host?.querySelector<HTMLElement>('.controls') ?? null;
    this.hostProgress = host?.querySelector<HTMLElement>('.progress') ?? null;
    this.savedControlsVisibility = this.hostControls?.style.visibility ?? '';
    this.savedProgressOpacity = this.hostProgress?.style.opacity ?? '';
    this.bindTimeline(ctx.cues);
    this.buildInterface();
    this.buildStaticWorld();
    this.buildProcessTree();
    this.buildSpatialDisplays();
    this.buildSplitScreen();
    this.buildKillShock();
    this.resize(ctx.width, ctx.height);
  }

  override enter(t: number): void {
    this.update(t, this.ctx);
  }

  private bindTimeline(cues: Cues): void {
    const section = cues.sections.find(cue => cue.id === this.id);
    const line65 = cues.lyrics.find(cue => cue.line === 65);
    const line68 = cues.lyrics.find(cue => cue.line === 68);
    const line69 = cues.lyrics.find(cue => cue.line === 69);
    this.sectionStart = section?.start ?? line65?.start ?? 0;
    this.forkHits = [65, 66, 67]
      .flatMap(line => cues.lyrics.find(cue => cue.line === line)?.keywords ?? [])
      .filter(hit => hit.text.toUpperCase() === 'EXECUTION')
      .sort((a, b) => a.start - b.start);
    this.countdownHits = [...(line68?.keywords ?? [])]
      .sort((a, b) => a.start - b.start)
      .slice(0, 6);
    this.killHit = line69!.keywords.find(hit => hit.text.toUpperCase() === 'EXECUTION')!;
    this.typeStart = this.sectionStart;
    this.typeEnd = this.sectionStart + 0.18;
    this.typeDuration = Math.max(0.001, this.typeEnd - this.typeStart);
  }

  private buildInterface(): void {
    const style = document.createElement('style');
    style.textContent = `
      .s12-terminal{position:absolute;left:3.1%;top:13%;width:min(31vw,470px);padding:16px 18px 14px;background:linear-gradient(135deg,#03090ce8,#050b0fc9);border:1px solid #9ec8b72e;border-left:2px solid #efc34b;box-shadow:0 24px 80px #0008;z-index:4;transform-style:preserve-3d;transform-origin:left center;perspective:900px;will-change:transform,opacity}
      .s12-terminal:before{content:'';position:absolute;inset:0;background:#010405;border:1px solid #9ec8b71c;transform:translateZ(-18px);pointer-events:none}
      .s12-terminal:after{content:'';position:absolute;top:0;right:-18px;width:18px;height:100%;background:linear-gradient(90deg,#020608,#091014);border-right:1px solid #9ec8b71c;transform:rotateY(90deg);transform-origin:left center;pointer-events:none}
      .s12-terminal>*{position:relative;z-index:1;transform:translateZ(3px)}
      .s12-terminal-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;padding-bottom:10px;border-bottom:1px solid #b8d4c51c;font:500 10px/1.2 'IBM Plex Mono',monospace;letter-spacing:.13em;color:#91a99d;text-transform:uppercase}
      .s12-terminal-head strong{color:#e7eee5;font-weight:500}
      .s12-terminal-head span{color:#efc34b}
      .s12-code-row{display:flex;align-items:center;gap:10px;min-height:34px;font:500 clamp(15px,1.45vw,25px)/1.2 'IBM Plex Mono',monospace;letter-spacing:.02em;white-space:nowrap}
      .s12-prompt{color:#ef4b3d}
      .s12-code{color:#e9f1e8;text-shadow:0 0 16px #c9ffe055}
      .s12-char{display:inline-block;min-width:.62em;border-radius:2px;will-change:transform,text-shadow}
      .s12-syntax-a{color:#ef4b3d}.s12-syntax-b{color:#efc34b}.s12-syntax-c{color:#69a4ef}
      .s12-cursor{display:inline-block;width:.52em;height:1.05em;background:#e8f5e9;box-shadow:0 0 12px #b7ffca88;transform:translateY(.12em)}
      .s12-terminal-output{margin:14px 0 10px;color:#9db2a7;font:400 clamp(9px,.69vw,12px)/1.65 'IBM Plex Mono',monospace;white-space:pre-wrap}
      .s12-equation{position:static!important;margin:8px 0 10px;padding:9px 0;border-top:1px solid #b8d4c51c;border-bottom:1px solid #b8d4c51c;font-size:clamp(13px,1.1vw,20px)!important;color:#dfe8df!important;text-align:left!important}
      .s12-terminal-foot{display:flex;justify-content:space-between;gap:12px;font:500 9px/1.4 'IBM Plex Mono',monospace;letter-spacing:.1em;text-transform:uppercase;color:#6f8579}
      .s12-terminal-foot b{color:#efc34b;font-weight:500}
      .s12-counter{position:absolute;right:3.1%;top:13%;min-width:min(29vw,390px);padding:14px 17px 15px;background:#03090cd9;border:1px solid #9ec8b72b;border-top:2px solid #4384d7;box-shadow:0 20px 70px #0007;backdrop-filter:blur(12px);z-index:4}
      .s12-counter-label{display:flex;align-items:center;gap:8px;margin-bottom:5px;font:500 10px/1.2 'IBM Plex Mono',monospace;letter-spacing:.19em;color:#a8bab0;text-transform:uppercase}
      .s12-counter-dot{width:6px;height:6px;border-radius:50%;background:#8dffb1;box-shadow:0 0 12px #8dffb1}
      .s12-counter-value{font:500 clamp(30px,3.7vw,66px)/1 'IBM Plex Mono',monospace;letter-spacing:.055em;color:#eef5eb;font-variant-numeric:tabular-nums;text-shadow:0 0 25px #b7ffca25}
      .s12-counter-meta{margin-top:9px;font:400 clamp(9px,.67vw,12px)/1.5 'IBM Plex Mono',monospace;letter-spacing:.1em;color:#8ca196;text-transform:uppercase}
      .s12-pid-ticker{height:16px;margin-top:8px;overflow:hidden;border-top:1px solid #b8d4c51c;font:500 9px/16px 'IBM Plex Mono',monospace;letter-spacing:.14em;color:#efc34b;text-transform:uppercase;perspective:360px}
      .s12-pid-ticker-track{position:relative;will-change:transform;transform-style:preserve-3d}
      .s12-pid-ticker-row{position:relative;height:16px;white-space:nowrap;transform-style:preserve-3d;backface-visibility:hidden}
      .s12-pid-ticker-row:before{content:'';position:absolute;inset:0;background:linear-gradient(90deg,#efc34b0c,transparent);border-right:1px solid #efc34b33;transform:translateZ(-12px)}
      .s12-pid-ticker-row:first-child{transform:rotateX(7deg) translateZ(4px)}
      .s12-pid-ticker-row:last-child{color:#69a4ef;transform:rotateX(-7deg) translateZ(-6px)}
      .s12-telemetry{position:absolute;left:3.1%;right:3.1%;bottom:3.2%;display:flex;justify-content:space-between;gap:20px;padding-top:9px;border-top:1px solid #b8d4c526;font:400 clamp(8px,.58vw,11px)/1.4 'IBM Plex Mono',monospace;letter-spacing:.13em;color:#9aaca2;text-transform:uppercase;z-index:4;text-shadow:0 1px 8px #000}
      .s12-telemetry b{color:#e7eee5;font-weight:400}
      .s12-countdown{position:absolute;left:50%;top:48%;width:min(72vw,720px);height:min(58vh,540px);transform:translate(-50%,-50%);display:grid;place-items:center;opacity:0;z-index:6;text-align:center;background:radial-gradient(circle,#020507b8 0,#02050766 42%,transparent 70%);perspective:900px;transform-style:preserve-3d}
      .s12-countdown-ring{position:absolute;z-index:1;width:min(37vw,410px);aspect-ratio:1;border:2px solid #efc34b66;border-radius:50%;box-shadow:0 0 70px #efc34b12,inset 0 0 70px #efc34b0a;transform-style:preserve-3d;will-change:transform}
      .s12-countdown-ring:before,.s12-countdown-ring:after{content:'';position:absolute;left:50%;top:50%;background:#efc34b55;transform:translate(-50%,-50%)}
      .s12-countdown-ring:before{width:1px;height:112%}.s12-countdown-ring:after{height:1px;width:112%}
      .s12-countdown-trail{position:absolute;width:min(37vw,410px);aspect-ratio:1;border:1px solid #efc34b;border-radius:50%;opacity:0;box-shadow:0 0 28px #efc34b14;pointer-events:none;transform-style:preserve-3d;will-change:transform}
      .s12-countdown-copy{position:relative;z-index:2;display:flex;flex-direction:column;align-items:center;gap:10px;transform:translateZ(54px);transform-style:preserve-3d}
      .s12-countdown-step{font:500 clamp(9px,.75vw,14px)/1 'IBM Plex Mono',monospace;letter-spacing:.32em;color:#b7c6bd;text-transform:uppercase;transform:translateY(-32px)}
      .s12-countdown-word{font:500 clamp(64px,10vw,170px)/.9 'IBM Plex Mono',monospace;letter-spacing:.06em;color:#f4f1e7;text-shadow:0 0 50px #efc34b33,0 4px 30px #000}
      .s12-kill{position:absolute;left:50%;top:50%;width:min(86vw,900px);transform:translate(-50%,-50%);text-align:center;opacity:0;z-index:44;color:#f5f2e8;text-shadow:0 0 40px #ef4b3d66,0 4px 24px #000}
      .s12-kill-signal{font:500 clamp(10px,.9vw,17px)/1 'IBM Plex Mono',monospace;letter-spacing:.42em;color:#ef4b3d;text-transform:uppercase}
      .s12-kill-title{margin:9px 0 4px;font:500 clamp(54px,8.4vw,145px)/.92 'IBM Plex Mono',monospace;letter-spacing:.08em}
      .s12-kill-count{font:400 clamp(11px,1vw,19px)/1.4 'IBM Plex Mono',monospace;letter-spacing:.24em;color:#c8d1c9;text-transform:uppercase}
      .s12-kill-shock{position:absolute;left:50%;top:50%;width:min(36vw,400px);aspect-ratio:1;border:2px solid #ef4b3d;border-radius:50%;opacity:0;box-shadow:0 0 55px #ef4b3d66,inset 0 0 55px #ef4b3d26;z-index:47;pointer-events:none;transform:translate(-50%,-50%) scale(.12)}
      .s12-flash{position:absolute;inset:0;opacity:0;background:radial-gradient(circle at 50% 48%,#f1eee3 0,#ef4b3d99 38%,#ef4b3d 100%);mix-blend-mode:screen;z-index:46;pointer-events:none}
      .s12-blackout{position:absolute;inset:0;opacity:0;background:#000;z-index:40;pointer-events:none}
      .s12-residue{position:absolute;inset:0;opacity:0;z-index:43;pointer-events:none;mix-blend-mode:screen;background-image:repeating-linear-gradient(0deg,#ef4b3d66 0 1px,transparent 1px 72px),repeating-linear-gradient(90deg,#ef4b3d66 0 1px,transparent 1px 72px)}
      .s12-residue-pids{position:absolute;left:0;top:0;width:100%;font:500 10px/2 'IBM Plex Mono',monospace;letter-spacing:.2em;color:#ef4b3d;white-space:pre;opacity:.62;text-shadow:0 0 10px #ef4b3d66;will-change:transform}
      .s12-lineage{position:absolute;left:3.1%;bottom:15.5%;width:min(27vw,390px);padding:9px 12px 7px;background:linear-gradient(135deg,#03090cf7,#050b0fea);border:1px solid #9ec8b72b;border-left:1px solid #4384d780;box-shadow:0 18px 60px #0009;z-index:4;pointer-events:none}
      .s12-lineage-head{display:flex;justify-content:space-between;align-items:center;font:500 9px/1.2 'IBM Plex Mono',monospace;letter-spacing:.16em;color:#91a99d;text-transform:uppercase}
      .s12-axis-legend{display:flex;gap:7px;font-weight:500}
      .s12-axis-x{color:#ef4b3d}.s12-axis-y{color:#efc34b}.s12-axis-z{color:#4384d7}
      .s12-lineage-svg{display:block;width:100%;height:auto;margin:4px 0 2px;overflow:visible}
      .s12-lineage-foot{display:flex;justify-content:space-between;gap:8px;padding-top:5px;border-top:1px solid #b8d4c51a;font:500 8px/1.3 'IBM Plex Mono',monospace;letter-spacing:.08em;color:#7f968a;text-transform:uppercase}
      .s12-lineage-foot b{color:#e7eee5;font-weight:500}
      .s12-scheduler{position:absolute;right:3.1%;bottom:15.5%;width:min(25vw,360px);padding:9px 12px 8px;background:linear-gradient(135deg,#03090ce6,#050b0fbf);border:1px solid #9ec8b726;border-top:1px solid #ef4b3d55;box-shadow:0 18px 60px #0007;z-index:4;pointer-events:none}
      .s12-scheduler-head{display:flex;justify-content:space-between;gap:10px;font:500 9px/1.2 'IBM Plex Mono',monospace;letter-spacing:.14em;color:#91a99d;text-transform:uppercase}
      .s12-scheduler-status{color:#8dffb1}
      .s12-scheduler-main{display:flex;align-items:center;justify-content:space-between;gap:10px;margin:3px 0 4px}
      .s12-scheduler-timer{font:500 clamp(20px,2.2vw,38px)/1 'IBM Plex Mono',monospace;letter-spacing:.03em;color:#f1eee3;font-variant-numeric:tabular-nums;text-shadow:0 0 20px #ef4b3d22}
      .s12-scheduler-sub{margin-top:4px;font:400 8px/1.3 'IBM Plex Mono',monospace;letter-spacing:.08em;color:#7f968a;text-transform:uppercase}
      .s12-scheduler-ring{position:relative;width:clamp(48px,4.2vw,62px);aspect-ratio:1;flex:0 0 auto}
      .s12-scheduler-ring svg{position:absolute;inset:0;width:100%;height:100%}
      .s12-scheduler-ring-label{position:absolute;inset:0;display:grid;place-items:center;font:500 9px/1 'IBM Plex Mono',monospace;letter-spacing:.04em;color:#e7eee5}
      .s12-scheduler-bar{position:relative;height:12px;margin:6px 0 5px;border-top:1px solid #b8d4c51c;border-bottom:1px solid #b8d4c51c}
      .s12-scheduler-fill{position:absolute;left:0;top:0;bottom:0;width:100%;background:linear-gradient(90deg,#4384d74d,#efc34b66);transform:scaleX(0);transform-origin:left;will-change:transform}
      .s12-scheduler-tick{position:absolute;top:2px;width:1px;height:6px;background:#69a4ef3d}
      .s12-scheduler-tick.is-past{background:#efc34b;box-shadow:0 0 5px #efc34b88}
      .s12-scheduler-tick.is-current{top:1px;height:8px;background:#ef4b3d;box-shadow:0 0 8px #ef4b3d}
      .s12-scheduler-tick.is-kill{top:0;width:2px;height:10px;background:#ef4b3d}
      .s12-scheduler-meta{margin-top:2px;font:400 8px/1.35 'IBM Plex Mono',monospace;letter-spacing:.07em;color:#8ca196;text-transform:uppercase}
      .s12-scheduler-ticker{margin-top:3px;padding-top:3px;border-top:1px solid #b8d4c51a;font:500 8px/1.35 'IBM Plex Mono',monospace;letter-spacing:.08em;color:#efc34b;text-transform:uppercase;white-space:pre-line}
      .s12-wavefront{position:absolute;inset:-28%;z-index:3;pointer-events:none;background:linear-gradient(103deg,transparent 44%,#69a4ef0d 48%,#b9edf21c 50%,#69a4ef0d 52%,transparent 56%);mix-blend-mode:screen;opacity:0;will-change:transform,opacity}
      .s12-lens-label{position:absolute;left:50%;top:23.3%;transform:translateX(-50%);font:500 clamp(8px,.6vw,11px)/1 'IBM Plex Mono',monospace;letter-spacing:.24em;color:#b7d0c3;text-transform:uppercase;z-index:5;text-shadow:0 1px 10px #000;opacity:0;white-space:nowrap}
      .scene-S12 .lyric-slot{z-index:42}
      @media(max-width:900px){.s12-terminal{width:40vw;padding:12px}.s12-counter{min-width:34vw;padding:11px}.s12-counter-value{font-size:clamp(24px,5vw,48px)}.s12-code-row{font-size:clamp(13px,2.3vw,20px)}.s12-telemetry{font-size:8px;letter-spacing:.08em}.s12-lineage{width:34vw;padding:7px 9px}.s12-scheduler{width:32vw;padding:7px 9px}.s12-lineage-foot,.s12-scheduler-meta,.s12-scheduler-ticker{font-size:7px}.s12-scheduler-timer{font-size:20px}}
    `;
    this.overlay.append(style);

    const makeDiv = (className: string, text = '') => {
      const element = document.createElement('div');
      element.className = className;
      element.textContent = text;
      return element;
    };

    this.terminalPanel = makeDiv('s12-terminal');
    const head = makeDiv('s12-terminal-head');
    const title = document.createElement('strong');
    title.textContent = 'root@world:~$';
    const shell = document.createElement('span');
    shell.textContent = '/bin/bash · tty0';
    head.append(title, shell);

    const codeRow = makeDiv('s12-code-row');
    codeRow.append(makeDiv('s12-prompt', '$'));
    const code = makeDiv('s12-code');
    for (let index = 0; index < FORK_BOMB.length; index++) {
      const char = document.createElement('span');
      char.className = `s12-char ${index < 4 ? 's12-syntax-a' : index >= 5 && index <= 8 ? 's12-syntax-b' : index >= 10 ? 's12-syntax-c' : ''}`;
      char.textContent = FORK_BOMB[index];
      char.style.opacity = '0.14';
      code.append(char);
      this.codeChars.push(char);
    }
    this.codeCursor = document.createElement('span');
    this.codeCursor.className = 's12-cursor';
    code.append(this.codeCursor);
    codeRow.append(code);

    this.terminalOutput = document.createElement('pre');
    this.terminalOutput.className = 's12-terminal-output';
    const math = this.equation('N_g=2^g,\\quad \\ell_g=2^{-g/3}', 0, 0, false, 's12-equation');
    math.style.position = 'static';
    math.style.left = 'auto';
    math.style.top = 'auto';
    math.style.textAlign = 'left';
    const foot = makeDiv('s12-terminal-foot');
    foot.innerHTML = '<span>AXIS <b>X → Y → Z</b></span><span>SCALE <b>2<sup>−1/3</sup></b></span>';
    this.terminalStatus = makeDiv('s12-terminal-status');
    this.terminalStatus.style.cssText = 'margin-top:8px;font:500 9px/1.4 "IBM Plex Mono",monospace;letter-spacing:.12em;color:#8dffb1;text-transform:uppercase;';
    this.terminalPanel.append(head, codeRow, this.terminalOutput, math, foot, this.terminalStatus);

    this.counterValue = makeDiv('s12-counter-value', '000000000001');
    this.counterMeta = makeDiv('s12-counter-meta', 'GEN 00 · TOP PID 000001 · N = 1');
    this.counterDot = document.createElement('span');
    this.counterDot.className = 's12-counter-dot';
    const counterLabel = makeDiv('s12-counter-label', 'LIVE PROCESS FRONTIER');
    counterLabel.prepend(this.counterDot);
    const pidTicker = makeDiv('s12-pid-ticker');
    this.pidTickerTrack = makeDiv('s12-pid-ticker-track');
    this.pidTickerCurrent = makeDiv('s12-pid-ticker-row', 'TOP PID 000001 / ROOT');
    this.pidTickerNext = makeDiv('s12-pid-ticker-row', 'NEXT PID 000002 / QUEUED');
    this.pidTickerTrack.append(this.pidTickerCurrent, this.pidTickerNext);
    pidTicker.append(this.pidTickerTrack);
    const counter = makeDiv('s12-counter');
    counter.append(counterLabel, this.counterValue, this.counterMeta, pidTicker);

    this.telemetry = makeDiv('s12-telemetry');
    this.telemetry.innerHTML = '<span>H-TREE / <b>3D ALTERNATING AXES</b></span><span>CUT <b>1 HZ</b> · TILES <b>1×1</b> · FRAME CAP <b>60 HZ</b></span>';

    this.countdown = makeDiv('s12-countdown');
    this.countdownTrails = Array.from({ length: 3 }, () => makeDiv('s12-countdown-trail'));
    this.countdownRing = makeDiv('s12-countdown-ring');
    const countdownCopy = makeDiv('s12-countdown-copy');
    this.countdownStep = makeDiv('s12-countdown-step', 'VOCAL BEAT 06 / 06');
    this.countdownWord = makeDiv('s12-countdown-word', 'LIU');
    countdownCopy.append(this.countdownStep, this.countdownWord);
    this.countdown.append(...this.countdownTrails, this.countdownRing, countdownCopy);

    this.killCount = makeDiv('s12-kill-count', `${PROCESS_LIMIT} → 000000000000`);
    this.killBanner = makeDiv('s12-kill');
    this.killBanner.innerHTML = '<div class="s12-kill-signal">SIGNAL 9 / ALL PROCESSES</div><div class="s12-kill-title">SIGKILL</div>';
    this.killBanner.append(this.killCount);
    this.killShock = makeDiv('s12-kill-shock');

    this.flash = makeDiv('s12-flash');
    this.blackout = makeDiv('s12-blackout');
    this.residue = makeDiv('s12-residue');
    this.residuePids = makeDiv('s12-residue-pids');
    this.residuePids.textContent = Array.from({ length: 18 }, (_, index) =>
      `PID ${String(PROCESS_LIMIT - index).padStart(6, '0')} TERMINATED`).join('\n');
    this.residue.append(this.residuePids);
    this.overlay.append(this.terminalPanel, counter, this.telemetry, this.countdown, this.killBanner, this.killShock, this.flash, this.blackout, this.residue);

    this.wavefront = makeDiv('s12-wavefront');
    this.lensLabel = makeDiv('s12-lens-label', 'FRONTIER LENS / 4× SOURCE');
    this.overlay.append(this.wavefront, this.lensLabel);
    this.buildLineagePanel();
    this.buildSchedulerPanel();
  }

  private buildLineagePanel(): void {
    const panel = document.createElement('div');
    panel.className = 's12-lineage';
    const head = document.createElement('div');
    head.className = 's12-lineage-head';
    head.innerHTML = '<span>FORK LINEAGE</span><span class="s12-axis-legend"><span class="s12-axis-x">X</span><span class="s12-axis-y">Y</span><span class="s12-axis-z">Z</span></span>';

    const namespace = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(namespace, 'svg') as SVGSVGElement;
    svg.setAttribute('class', 's12-lineage-svg');
    svg.setAttribute('viewBox', '0 0 300 210');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', 'Fork lineage tree, generations zero through eight');

    interface Point { x: number; y: number }
    const directions: ReadonlyArray<readonly [number, number]> = [[1, 0], [0, -1], [0.72, 0.72]];
    const points: Point[][] = [[{ x: 0, y: 0 }]];
    const generationEdges: Array<Array<{ from: Point; to: Point }>> = [];
    const baseLength = 34;
    for (let generation = 1; generation < LINEAGE_GENERATIONS; generation++) {
      const axis = (generation - 1) % 3;
      const [dx, dy] = directions[axis];
      const length = baseLength * Math.pow(2, -generation / 3);
      const next: Point[] = [];
      const edges: Array<{ from: Point; to: Point }> = [];
      for (const parent of points[generation - 1]) {
        for (const sign of [-1, 1]) {
          const child = { x: parent.x + dx * sign * length, y: parent.y + dy * sign * length };
          next.push(child);
          edges.push({ from: parent, to: child });
        }
      }
      points.push(next);
      generationEdges.push(edges);
    }

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    points.forEach(generation => generation.forEach(point => {
      minX = Math.min(minX, point.x); minY = Math.min(minY, point.y);
      maxX = Math.max(maxX, point.x); maxY = Math.max(maxY, point.y);
    }));
    const spanX = Math.max(1, maxX - minX);
    const spanY = Math.max(1, maxY - minY);
    const margin = 16;
    const scale = Math.min((300 - margin * 2) / spanX, (210 - margin * 2) / spanY);
    const offsetX = (300 - spanX * scale) * 0.5 - minX * scale;
    const offsetY = (210 - spanY * scale) * 0.5 - minY * scale;
    const project = (point: Point): Point => ({ x: point.x * scale + offsetX, y: point.y * scale + offsetY });
    const guides = document.createElementNS(namespace, 'g') as SVGGElement;
    guides.setAttribute('class', 's12-lineage-grid');
    for (let index = 1; index < 6; index++) {
      const vertical = document.createElementNS(namespace, 'line') as SVGLineElement;
      vertical.setAttribute('x1', (index * 50).toFixed(3));
      vertical.setAttribute('x2', (index * 50).toFixed(3));
      vertical.setAttribute('y1', '6');
      vertical.setAttribute('y2', '204');
      vertical.setAttribute('stroke', '#8fb3a4');
      vertical.setAttribute('stroke-width', '0.35');
      vertical.setAttribute('stroke-opacity', '0.07');
      vertical.setAttribute('stroke-dasharray', '1 9');
      const horizontal = document.createElementNS(namespace, 'line') as SVGLineElement;
      horizontal.setAttribute('x1', '4');
      horizontal.setAttribute('x2', '296');
      horizontal.setAttribute('y1', (index * 35).toFixed(3));
      horizontal.setAttribute('y2', (index * 35).toFixed(3));
      horizontal.setAttribute('stroke', '#8fb3a4');
      horizontal.setAttribute('stroke-width', '0.35');
      horizontal.setAttribute('stroke-opacity', '0.06');
      horizontal.setAttribute('stroke-dasharray', '1 11');
      guides.append(vertical, horizontal);
    }
    svg.append(guides);
    const nodeRadii = [3.0, 2.4, 2.0, 1.75, 1.5, 1.3, 1.12, 0.96, 0.82];
    const edgeWidths = [1.8, 1.55, 1.3, 1.12, 0.98, 0.86, 0.75, 0.65];

    for (let generation = 0; generation < LINEAGE_GENERATIONS; generation++) {
      const group = document.createElementNS(namespace, 'g') as SVGGElement;
      group.setAttribute('class', 's12-lineage-gen');
      const color = generation === 0 ? PAPER : AXIS_COLORS[(generation - 1) % 3];
      const edges: SVGLineElement[] = [];
      const nodes: SVGCircleElement[] = [];
      const nodeBase: number[] = [];
      const edgeBase: number[] = [];
      if (generation > 0) {
        const width = edgeWidths[generation - 1];
        generationEdges[generation - 1].forEach(edge => {
          const from = project(edge.from);
          const to = project(edge.to);
          const underlay = document.createElementNS(namespace, 'line') as SVGLineElement;
          underlay.setAttribute('x1', from.x.toFixed(3));
          underlay.setAttribute('y1', from.y.toFixed(3));
          underlay.setAttribute('x2', to.x.toFixed(3));
          underlay.setAttribute('y2', to.y.toFixed(3));
          underlay.setAttribute('stroke', color);
          underlay.setAttribute('stroke-width', (width * 2.25).toFixed(3));
          underlay.setAttribute('stroke-linecap', 'round');
          underlay.setAttribute('stroke-opacity', generation <= 5 ? '0.12' : '0.07');
          group.append(underlay);
          const line = document.createElementNS(namespace, 'line') as SVGLineElement;
          line.setAttribute('x1', from.x.toFixed(3));
          line.setAttribute('y1', from.y.toFixed(3));
          line.setAttribute('x2', to.x.toFixed(3));
          line.setAttribute('y2', to.y.toFixed(3));
          line.setAttribute('stroke', color);
          line.setAttribute('stroke-width', width.toFixed(3));
          line.setAttribute('stroke-linecap', 'round');
          line.setAttribute('stroke-dasharray', '3 4');
          group.append(line);
          edges.push(line);
          edgeBase.push(width);
          if (generation <= 5) {
            const via = document.createElementNS(namespace, 'circle') as SVGCircleElement;
            via.setAttribute('cx', ((from.x + to.x) * 0.5).toFixed(3));
            via.setAttribute('cy', ((from.y + to.y) * 0.5).toFixed(3));
            via.setAttribute('r', (width * 0.55 + 0.22).toFixed(3));
            via.setAttribute('fill', 'none');
            via.setAttribute('stroke', color);
            via.setAttribute('stroke-width', '0.34');
            via.setAttribute('stroke-opacity', '0.55');
            group.append(via);
          }
        });
      }
      const radius = nodeRadii[generation];
      points[generation].forEach(point => {
        const projected = project(point);
        if (generation <= 5) {
          const halo = document.createElementNS(namespace, 'circle') as SVGCircleElement;
          halo.setAttribute('cx', projected.x.toFixed(3));
          halo.setAttribute('cy', projected.y.toFixed(3));
          halo.setAttribute('r', (radius + (generation === 0 ? 2.8 : 1.05 + 1.6 / (generation + 2))).toFixed(3));
          halo.setAttribute('fill', 'none');
          halo.setAttribute('stroke', color);
          halo.setAttribute('stroke-width', generation === 0 ? '0.9' : '0.4');
          halo.setAttribute('stroke-opacity', generation === 0 ? '0.9' : '0.34');
          group.append(halo);
        }
        if (generation === 0) {
          const reach = radius + 3.2;
          const outer = radius + 5.6;
          [[reach, 0, outer, 0], [-reach, 0, -outer, 0], [0, reach, 0, outer], [0, -reach, 0, -outer]]
            .forEach(([x1, y1, x2, y2]) => {
              const tick = document.createElementNS(namespace, 'line') as SVGLineElement;
              tick.setAttribute('x1', (projected.x + x1).toFixed(3));
              tick.setAttribute('y1', (projected.y + y1).toFixed(3));
              tick.setAttribute('x2', (projected.x + x2).toFixed(3));
              tick.setAttribute('y2', (projected.y + y2).toFixed(3));
              tick.setAttribute('stroke', color);
              tick.setAttribute('stroke-width', '0.7');
              tick.setAttribute('stroke-opacity', '0.8');
              group.append(tick);
            });
        }
        const node = document.createElementNS(namespace, 'circle') as SVGCircleElement;
        node.setAttribute('cx', projected.x.toFixed(3));
        node.setAttribute('cy', projected.y.toFixed(3));
        node.setAttribute('r', radius.toFixed(3));
        node.setAttribute('fill', color);
        node.setAttribute('opacity', generation === 0 ? '1' : '0.9');
        group.append(node);
        nodes.push(node);
        nodeBase.push(radius);
      });
      svg.append(group);
      this.lineageGroups.push(group);
      this.lineageNodes.push(nodes);
      this.lineageEdges.push(edges);
      this.lineageNodeBase.push(nodeBase);
      this.lineageEdgeBase.push(edgeBase);
    }

    const foot = document.createElement('div');
    foot.className = 's12-lineage-foot';
    this.lineageFootLeft = document.createElement('span');
    this.lineageFootLeft.innerHTML = 'GEN <b>00</b> · 2<sup>0</sup> = <b>1</b> LIVE';
    this.lineageFootRight = document.createElement('span');
    this.lineageFootRight.textContent = 'DISPLAY 00–08 / SCHEMATIC';
    foot.append(this.lineageFootLeft, this.lineageFootRight);
    panel.append(head, svg, foot);
    this.overlay.append(panel);
    this.lineagePanel = panel;
  }

  private buildSchedulerPanel(): void {
    const panel = document.createElement('div');
    panel.className = 's12-scheduler';
    const head = document.createElement('div');
    head.className = 's12-scheduler-head';
    const title = document.createElement('span');
    title.textContent = 'SIGKILL CLOCK';
    this.schedulerStatus = document.createElement('span');
    this.schedulerStatus.className = 's12-scheduler-status';
    this.schedulerStatus.textContent = 'AWAITING EXECUTION';
    head.append(title, this.schedulerStatus);

    const main = document.createElement('div');
    main.className = 's12-scheduler-main';
    const clock = document.createElement('div');
    this.schedulerTimer = document.createElement('div');
    this.schedulerTimer.className = 's12-scheduler-timer';
    this.schedulerTimer.textContent = 'T− 00:00.000';
    this.schedulerSub = document.createElement('div');
    this.schedulerSub.className = 's12-scheduler-sub';
    this.schedulerSub.textContent = 'T+ 00:00.000 · SIGKILL ARMED';
    clock.append(this.schedulerTimer, this.schedulerSub);

    const ring = document.createElement('div');
    ring.className = 's12-scheduler-ring';
    const namespace = 'http://www.w3.org/2000/svg';
    const ringSvg = document.createElementNS(namespace, 'svg') as SVGSVGElement;
    ringSvg.setAttribute('viewBox', '0 0 64 64');
    const track = document.createElementNS(namespace, 'circle') as SVGCircleElement;
    track.setAttribute('cx', '32');
    track.setAttribute('cy', '32');
    track.setAttribute('r', '27');
    track.setAttribute('fill', 'none');
    track.setAttribute('stroke', '#16303c');
    track.setAttribute('stroke-width', '3');
    this.schedulerRingProgress = document.createElementNS(namespace, 'circle') as SVGCircleElement;
    this.schedulerRingProgress.setAttribute('cx', '32');
    this.schedulerRingProgress.setAttribute('cy', '32');
    this.schedulerRingProgress.setAttribute('r', '27');
    this.schedulerRingProgress.setAttribute('fill', 'none');
    this.schedulerRingProgress.setAttribute('stroke', PAPER);
    this.schedulerRingProgress.setAttribute('stroke-width', '3');
    this.schedulerRingProgress.setAttribute('stroke-linecap', 'round');
    this.schedulerRingProgress.setAttribute('transform', 'rotate(-90 32 32)');
    this.schedulerRingLength = Math.PI * 2 * 27;
    this.schedulerRingProgress.setAttribute('stroke-dasharray', this.schedulerRingLength.toFixed(3));
    this.schedulerRingProgress.setAttribute('stroke-dashoffset', this.schedulerRingLength.toFixed(3));
    ringSvg.append(track, this.schedulerRingProgress);
    this.schedulerRingLabel = document.createElement('div');
    this.schedulerRingLabel.className = 's12-scheduler-ring-label';
    this.schedulerRingLabel.textContent = '00/12';
    ring.append(ringSvg, this.schedulerRingLabel);
    main.append(clock, ring);

    const bar = document.createElement('div');
    bar.className = 's12-scheduler-bar';
    this.schedulerBarFill = document.createElement('div');
    this.schedulerBarFill.className = 's12-scheduler-fill';
    bar.append(this.schedulerBarFill);
    const span = Math.max(0.001, this.killHit.start - this.sectionStart);
    this.forkHits.forEach(hit => {
      const tick = document.createElement('span');
      tick.className = 's12-scheduler-tick';
      tick.style.left = `${clamp((hit.start - this.sectionStart) / span) * 100}%`;
      bar.append(tick);
      this.schedulerTicks.push(tick);
    });
    this.schedulerKillTick = document.createElement('span');
    this.schedulerKillTick.className = 's12-scheduler-tick is-kill';
    this.schedulerKillTick.style.left = '100%';
    bar.append(this.schedulerKillTick);

    this.schedulerMeta = document.createElement('div');
    this.schedulerMeta.className = 's12-scheduler-meta';
    this.schedulerMeta.textContent = 'NEXT FORK 2^1 = 2 · CUT 1 HZ · TILES 1×1';
    this.schedulerTicker = document.createElement('div');
    this.schedulerTicker.className = 's12-scheduler-ticker';
    this.schedulerTicker.textContent = 'ROOT PID 000001 · BIRTH 000001 · DEATH 000000';
    panel.append(head, main, bar, this.schedulerMeta, this.schedulerTicker);
    this.overlay.append(panel);
    this.schedulerPanel = panel;
  }

  private buildStaticWorld(): void {
    const positions: number[] = [];
    const colors: number[] = [];
    const pushSegment = (
      ax: number, ay: number, az: number,
      bx: number, by: number, bz: number,
      color: THREE.ColorRepresentation,
      intensity: number,
    ) => {
      positions.push(ax, ay, az, bx, by, bz);
      const value = new THREE.Color(color).multiplyScalar(intensity);
      colors.push(value.r, value.g, value.b, value.r, value.g, value.b);
    };

    const cage = new THREE.EdgesGeometry(new THREE.BoxGeometry(3.44, 2.84, 2.36));
    const cagePositions = cage.getAttribute('position');
    for (let index = 0; index < cagePositions.count; index += 2) {
      pushSegment(
        cagePositions.getX(index), cagePositions.getY(index), cagePositions.getZ(index),
        cagePositions.getX(index + 1), cagePositions.getY(index + 1), cagePositions.getZ(index + 1),
        '#65808d', 0.24,
      );
    }
    cage.dispose();

    const extents = [1.62, 1.32, 1.08];
    for (let axis = 0; axis < 3; axis++) {
      const a = [0, 0, 0];
      const b = [0, 0, 0];
      a[axis] = -extents[axis];
      b[axis] = extents[axis];
      pushSegment(a[0], a[1], a[2], b[0], b[1], b[2], AXIS_COLORS[axis], 0.52);
      for (const tick of [-1, -0.5, 0.5, 1]) {
        const center = [0, 0, 0];
        center[axis] = tick * extents[axis] * 0.72;
        for (let other = 0; other < 3; other++) {
          if (other === axis) continue;
          const t0 = [...center];
          const t1 = [...center];
          t0[other] -= 0.026;
          t1[other] += 0.026;
          pushSegment(t0[0], t0[1], t0[2], t1[0], t1[1], t1[2], AXIS_COLORS[axis], 0.34);
        }
      }
    }

    for (let plane = 0; plane < 3; plane++) {
      const radius = 0.105;
      const segments = 40;
      for (let index = 0; index < segments; index++) {
        const a0 = index / segments * Math.PI * 2;
        const a1 = (index + 1) / segments * Math.PI * 2;
        const p0 = [0, 0, 0];
        const p1 = [0, 0, 0];
        p0[(plane + 1) % 3] = Math.cos(a0) * radius;
        p0[(plane + 2) % 3] = Math.sin(a0) * radius;
        p1[(plane + 1) % 3] = Math.cos(a1) * radius;
        p1[(plane + 2) % 3] = Math.sin(a1) * radius;
        pushSegment(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], PAPER, 0.42);
      }
    }

    const scaffoldGeometry = new THREE.BufferGeometry();
    scaffoldGeometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    scaffoldGeometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    const scaffold = new THREE.LineSegments(scaffoldGeometry, new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.72,
      depthWrite: false,
    }));
    scaffold.frustumCulled = false;
    this.worldScene.add(scaffold);

    const rng = mulberry32(0x512e);
    const dustPositions: number[] = [];
    for (let index = 0; index < 420; index++) {
      const radius = 6 + rng() * 11;
      const theta = rng() * Math.PI * 2;
      const z = rng() * 2 - 1;
      const radial = Math.sqrt(1 - z * z);
      dustPositions.push(
        Math.cos(theta) * radial * radius,
        z * radius,
        Math.sin(theta) * radial * radius,
      );
    }
    const dustGeometry = new THREE.BufferGeometry();
    dustGeometry.setAttribute('position', new THREE.Float32BufferAttribute(dustPositions, 3));
    const dust = new THREE.Points(dustGeometry, new THREE.PointsMaterial({
      color: '#7793a4',
      size: 0.022,
      sizeAttenuation: true,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
    }));
    dust.frustumCulled = false;
    this.worldScene.add(dust);

    this.addDisposer(() => {
      const geometries = new Set<THREE.BufferGeometry>();
      const materials = new Set<THREE.Material>();
      this.worldScene.traverse(object => {
        const renderable = object as THREE.Mesh;
        if (renderable.geometry) geometries.add(renderable.geometry);
        if (renderable.material) {
          const list = Array.isArray(renderable.material) ? renderable.material : [renderable.material];
          list.forEach(material => materials.add(material));
        }
      });
      geometries.forEach(geometry => geometry.dispose());
      materials.forEach(material => material.dispose());
    });
  }

  private buildProcessTree(): void {
    const leafPositions: number[] = [];
    const leafColors: number[] = [];
    const leafBirths: number[] = [];
    const leafDurations: number[] = [];
    const leafGenerations: number[] = [];
    const leafScales: number[] = [];
    const edgePositions: number[] = [];
    const edgeColors: number[] = [];
    const edgeBirths: number[] = [];
    const edgeDurations: number[] = [];
    const edgeAlong: number[] = [];
    const volumeStarts: number[] = [];
    const volumeEnds: number[] = [];
    const volumeColors: number[] = [];
    const volumeBirths: number[] = [];
    const volumeDurations: number[] = [];
    const volumeRadii: number[] = [];

    const root = new THREE.Vector3();
    const rootColor = new THREE.Color(PAPER);
    leafPositions.push(root.x, root.y, root.z);
    leafColors.push(rootColor.r, rootColor.g, rootColor.b);
    leafBirths.push(this.sectionStart);
    leafDurations.push(Math.max(0.001, (this.forkHits[0]?.start ?? this.sectionStart + 0.1) - this.sectionStart));
    leafGenerations.push(0);
    leafScales.push(0.052);
    this.frontierStarts = [0];

    let frontier = [root];
    for (let generation = 1; generation <= GENERATIONS; generation++) {
      const hit = this.forkHits[generation - 1];
      const nextTime = this.forkHits[generation]?.start
        ?? this.countdownHits[0]?.start
        ?? this.killHit.start;
      const duration = Math.max(0.001, nextTime - hit.start);
      const axis = (generation - 1) % 3;
      const length = BRANCH_SCALE ** generation;
      const color = new THREE.Color(AXIS_COLORS[axis]);
      const nextFrontier: THREE.Vector3[] = [];
      this.frontierStarts.push(leafPositions.length / 3);

      for (const parent of frontier) {
        for (const sign of [-1, 1]) {
          const child = parent.clone();
          child.setComponent(axis, child.getComponent(axis) + sign * length);
          volumeStarts.push(parent.x, parent.y, parent.z);
          volumeEnds.push(child.x, child.y, child.z);
          volumeColors.push(color.r, color.g, color.b);
          volumeBirths.push(hit.start);
          volumeDurations.push(duration);
          volumeRadii.push(0.0055 + length * 0.12);
          for (let segment = 0; segment < BRANCH_SEGMENTS; segment++) {
            const along0 = segment / BRANCH_SEGMENTS;
            const along1 = (segment + 1) / BRANCH_SEGMENTS;
            const start = parent.clone().lerp(child, along0);
            const end = parent.clone().lerp(child, along1);
            edgePositions.push(
              start.x, start.y, start.z,
              end.x, end.y, end.z,
            );
            edgeColors.push(
              color.r, color.g, color.b,
              color.r, color.g, color.b,
            );
            edgeBirths.push(hit.start, hit.start);
            edgeDurations.push(duration, duration);
            edgeAlong.push(along0, along1);
          }
          leafPositions.push(child.x, child.y, child.z);
          leafColors.push(color.r, color.g, color.b);
          leafBirths.push(hit.start);
          leafDurations.push(duration);
          leafGenerations.push(generation);
          leafScales.push(0.014 + length * 0.055);
          nextFrontier.push(child);
        }
      }
      frontier = nextFrontier;
    }

    this.branchMaterial = new THREE.ShaderMaterial({
      vertexShader: branchVertex,
      fragmentShader: branchFragment,
      uniforms: {
        uTime: { value: 0 },
        uMotion: { value: 1 },
        uAudio: { value: 0 },
        uDensity: { value: 1 },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const branchGeometry = new THREE.BufferGeometry();
    branchGeometry.setAttribute('position', new THREE.Float32BufferAttribute(edgePositions, 3));
    branchGeometry.setAttribute('aColor', new THREE.Float32BufferAttribute(edgeColors, 3));
    branchGeometry.setAttribute('aBirth', new THREE.Float32BufferAttribute(edgeBirths, 1));
    branchGeometry.setAttribute('aDuration', new THREE.Float32BufferAttribute(edgeDurations, 1));
    branchGeometry.setAttribute('aAlong', new THREE.Float32BufferAttribute(edgeAlong, 1));
    branchGeometry.setDrawRange(0, 0);
    this.branchLines = new THREE.LineSegments(branchGeometry, this.branchMaterial);
    this.branchLines.frustumCulled = false;
    this.worldScene.add(this.branchLines);

    this.branchVolumeMaterial = new THREE.ShaderMaterial({
      vertexShader: branchVolumeVertex,
      fragmentShader: branchVolumeFragment,
      uniforms: {
        uTime: { value: 0 },
        uMotion: { value: 1 },
        uAudio: { value: 0 },
        uDensity: { value: 1 },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const cylinder = new THREE.CylinderGeometry(1, 1, 1, 6, 1, false);
    const volumeGeometry = new THREE.InstancedBufferGeometry();
    volumeGeometry.index = cylinder.index;
    volumeGeometry.setAttribute('position', cylinder.getAttribute('position'));
    volumeGeometry.setAttribute('normal', cylinder.getAttribute('normal'));
    volumeGeometry.setAttribute('aStart', new THREE.InstancedBufferAttribute(new Float32Array(volumeStarts), 3));
    volumeGeometry.setAttribute('aEnd', new THREE.InstancedBufferAttribute(new Float32Array(volumeEnds), 3));
    volumeGeometry.setAttribute('aColor', new THREE.InstancedBufferAttribute(new Float32Array(volumeColors), 3));
    volumeGeometry.setAttribute('aBirth', new THREE.InstancedBufferAttribute(new Float32Array(volumeBirths), 1));
    volumeGeometry.setAttribute('aDuration', new THREE.InstancedBufferAttribute(new Float32Array(volumeDurations), 1));
    volumeGeometry.setAttribute('aRadius', new THREE.InstancedBufferAttribute(new Float32Array(volumeRadii), 1));
    volumeGeometry.instanceCount = 0;
    cylinder.dispose();
    this.branchVolume = new THREE.Mesh(volumeGeometry, this.branchVolumeMaterial);
    this.branchVolume.frustumCulled = false;
    this.worldScene.add(this.branchVolume);

    this.processMaterial = new THREE.ShaderMaterial({
      vertexShader: processVertex,
      fragmentShader: processFragment,
      uniforms: {
        uTime: { value: 0 },
        uResolutionY: { value: 540 },
        uMotion: { value: 1 },
        uAudio: { value: 0 },
        uDensity: { value: 1 },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const processGeometry = new THREE.BufferGeometry();
    processGeometry.setAttribute('position', new THREE.Float32BufferAttribute(leafPositions, 3));
    processGeometry.setAttribute('aColor', new THREE.Float32BufferAttribute(leafColors, 3));
    processGeometry.setAttribute('aBirth', new THREE.Float32BufferAttribute(leafBirths, 1));
    processGeometry.setAttribute('aDuration', new THREE.Float32BufferAttribute(leafDurations, 1));
    processGeometry.setAttribute('aGeneration', new THREE.Float32BufferAttribute(leafGenerations, 1));
    processGeometry.setDrawRange(0, 1);
    this.processPoints = new THREE.Points(processGeometry, this.processMaterial);
    this.processPoints.frustumCulled = false;
    this.worldScene.add(this.processPoints);

    this.processNodeMaterial = new THREE.ShaderMaterial({
      vertexShader: processVolumeVertex,
      fragmentShader: processVolumeFragment,
      uniforms: {
        uTime: { value: 0 },
        uMotion: { value: 1 },
        uAudio: { value: 0 },
        uDensity: { value: 1 },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const nodeBase = new THREE.IcosahedronGeometry(1, 0);
    const nodeGeometry = new THREE.InstancedBufferGeometry();
    nodeGeometry.index = nodeBase.index;
    nodeGeometry.setAttribute('position', nodeBase.getAttribute('position'));
    nodeGeometry.setAttribute('normal', nodeBase.getAttribute('normal'));
    nodeGeometry.setAttribute('aOffset', new THREE.InstancedBufferAttribute(new Float32Array(leafPositions), 3));
    nodeGeometry.setAttribute('aColor', new THREE.InstancedBufferAttribute(new Float32Array(leafColors), 3));
    nodeGeometry.setAttribute('aScale', new THREE.InstancedBufferAttribute(new Float32Array(leafScales), 1));
    nodeGeometry.setAttribute('aBirth', new THREE.InstancedBufferAttribute(new Float32Array(leafBirths), 1));
    nodeGeometry.setAttribute('aDuration', new THREE.InstancedBufferAttribute(new Float32Array(leafDurations), 1));
    nodeGeometry.setAttribute('aGeneration', new THREE.InstancedBufferAttribute(new Float32Array(leafGenerations), 1));
    nodeGeometry.instanceCount = 1;
    nodeBase.dispose();
    this.processNodes = new THREE.Mesh(nodeGeometry, this.processNodeMaterial);
    this.processNodes.frustumCulled = false;
    this.worldScene.add(this.processNodes);
  }

  private buildSpatialDisplays(): void {
    this.countdownRingGroup.position.copy(this.treeCenter);
    this.worldScene.add(this.countdownRingGroup);
    const radii = [1.34, 1.58, 1.82];
    radii.forEach((radius, index) => {
      const material = new THREE.MeshBasicMaterial({
        color: AXIS_COLORS[index],
        transparent: true,
        opacity: 0,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      });
      const ring = new THREE.Mesh(new THREE.TorusGeometry(radius, 0.008 - index * 0.0015, 5, 96), material);
      ring.rotation.copy(this.countdownRingTilts[index]);
      ring.visible = false;
      this.countdownRingMeshes.push(ring);
      this.countdownRingGroup.add(ring);
    });

    const canvas = document.createElement('canvas');
    canvas.width = 768;
    canvas.height = 192;
    this.pidTickerTexture = new THREE.CanvasTexture(canvas);
    this.pidTickerTexture.colorSpace = THREE.SRGBColorSpace;
    this.pidTickerTexture.minFilter = THREE.LinearFilter;
    this.pidTickerTexture.magFilter = THREE.LinearFilter;
    this.pidTickerTexture.generateMipmaps = false;
    const tickerMaterial = new THREE.MeshBasicMaterial({
      map: this.pidTickerTexture,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    });
    this.pidTickerDisplay = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), tickerMaterial);
    this.pidTickerDisplay.scale.set(2.75, 0.69, 1);
    this.pidTickerDisplay.position.set(0, -2.12, 0.55);
    this.pidTickerEcho = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), tickerMaterial.clone());
    this.pidTickerEcho.scale.set(2.82, 0.71, 1);
    this.pidTickerEcho.position.set(0, -2.2, 0.37);
    this.pidTickerEcho.material.opacity = 0.16;
    this.worldScene.add(this.pidTickerEcho, this.pidTickerDisplay);

    const railPoints = [
      new THREE.Vector3(-1.46, -2.52, 0.28), new THREE.Vector3(-1.46, -1.76, 0.28),
      new THREE.Vector3(-1.46, -1.76, 0.28), new THREE.Vector3(-1.28, -1.76, 0.28),
      new THREE.Vector3(1.46, -2.52, 0.28), new THREE.Vector3(1.46, -1.76, 0.28),
      new THREE.Vector3(1.46, -1.76, 0.28), new THREE.Vector3(1.28, -1.76, 0.28),
      new THREE.Vector3(-1.46, -2.52, 0.28), new THREE.Vector3(-1.46, -2.52, 0.08),
      new THREE.Vector3(1.46, -2.52, 0.28), new THREE.Vector3(1.46, -2.52, 0.08),
    ];
    const railGeometry = new THREE.BufferGeometry().setFromPoints(railPoints);
    const rail = new THREE.LineSegments(railGeometry, new THREE.LineBasicMaterial({
      color: '#efc34b',
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    }));
    rail.frustumCulled = false;
    this.worldScene.add(rail);
    this.drawPidTicker('TOP PID 000001 / ROOT', 'NEXT PID 000002 / QUEUED', PAPER);
    this.addDisposer(() => this.pidTickerTexture.dispose());
  }

  private buildSplitScreen(): void {
    this.atlas = new THREE.WebGLRenderTarget(4, 4, {
      type: THREE.HalfFloatType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: true,
      stencilBuffer: false,
    });
    this.atlas.texture.generateMipmaps = false;
    this.displayMaterial = new THREE.ShaderMaterial({
      vertexShader: fullscreenVertex,
      fragmentShader: tileFragment,
      uniforms: {
        uAtlas: { value: this.atlas.texture },
        uGrid: { value: new THREE.Vector2(1, 1) },
        uCellSize: { value: new THREE.Vector2(1, 1) },
        uViewTick: { value: 0 },
        uTransition: { value: 1 },
        uAudio: { value: 0 },
        uLensCenter: { value: new THREE.Vector2(0.5, 0.455) },
        uLensRadius: { value: LENS_RADIUS },
        uLensAspect: { value: 1 },
        uLensZoom: { value: 1.45 },
        uLensPulse: { value: 0 },
        uLensGain: { value: 1 },
        uLensView: { value: 3 },
      },
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
    });
    this.displayQuad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.displayMaterial);
    this.displayQuad.frustumCulled = false;
    this.displayQuad.renderOrder = 10;
    this.scene.add(this.displayQuad);

    this.addDisposer(() => {
      this.displayMaterial.uniforms.uAtlas.value = null;
      this.atlas.dispose();
    });
  }

  private buildKillShock(): void {
    this.shockMaterial = new THREE.ShaderMaterial({
      vertexShader: shockVertex,
      fragmentShader: shockFragment,
      uniforms: {
        uOpacity: { value: 0 },
      },
      transparent: true,
      depthWrite: false,
      depthTest: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    });
    this.shockSphere = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 24), this.shockMaterial);
    this.shockSphere.position.copy(this.treeCenter);
    this.shockSphere.renderOrder = 20;
    this.shockSphere.frustumCulled = false;
    this.shockSphere.visible = false;
    this.scene.add(this.shockSphere);
  }

  override update(t: number, ctx: SceneContext): void {
    this.ctx = ctx;
    const killed = t >= this.killHit.start;
    const generation = this.generationAt(t);
    const count = killed ? 0 : 2 ** generation;
    const cutRate = Math.min(2 ** generation, FRAME_RATE);
    const tiles = Math.min(2 ** generation, TILE_CAP);
    const edgeCount = generation === 0 ? 0 : 2 ** (generation + 1) - 2;
    const expansionStart = generation === 0
      ? this.sectionStart
      : this.forkHits[generation - 1]?.start ?? this.sectionStart;
    const expansionEase = generation === 0
      ? 1
      : smooth(clamp((t - expansionStart) / TRANSITION_SECONDS));

    const motion = ctx.reducedMotion ? 0 : 1;
    const audio = ctx.reducedMotion ? 0 : clamp(ctx.audio.rms * 1.5 + ctx.audio.bass * 0.35, 0, 1);
    const branchDensity = lerp(1, 0.36, smooth(generation / 12));
    this.branchMaterial.uniforms.uTime.value = t;
    this.branchMaterial.uniforms.uMotion.value = motion;
    this.branchMaterial.uniforms.uAudio.value = audio;
    this.branchMaterial.uniforms.uDensity.value = branchDensity;
    this.branchVolumeMaterial.uniforms.uTime.value = t;
    this.branchVolumeMaterial.uniforms.uMotion.value = motion;
    this.branchVolumeMaterial.uniforms.uAudio.value = audio;
    this.branchVolumeMaterial.uniforms.uDensity.value = branchDensity;
    this.processMaterial.uniforms.uTime.value = t;
    this.processMaterial.uniforms.uMotion.value = motion;
    this.processMaterial.uniforms.uAudio.value = audio;
    this.processMaterial.uniforms.uDensity.value = lerp(1, 0.44, smooth(generation / 12));
    this.processNodeMaterial.uniforms.uTime.value = t;
    this.processNodeMaterial.uniforms.uMotion.value = motion;
    this.processNodeMaterial.uniforms.uAudio.value = audio;
    this.processNodeMaterial.uniforms.uDensity.value = this.processMaterial.uniforms.uDensity.value;
    this.displayMaterial.uniforms.uLensPulse.value = this.eventPulse(t) * motion * expansionEase + audio * 0.5;
    this.displayMaterial.uniforms.uAudio.value = audio;
    this.displayMaterial.uniforms.uLensView.value = generation % 4;
    this.displayMaterial.uniforms.uLensZoom.value = generation <= 2
      ? 0.85
      : generation <= 5
        ? 0.82
        : generation <= 8
          ? 0.78
          : 0.85;
    this.displayMaterial.uniforms.uLensGain.value = generation <= 8
      ? 1
      : Math.max(0.75, 1 - (generation - 8) * 0.08);
    this.branchLines.visible = !killed;
    this.branchVolume.visible = !killed;
    this.processPoints.visible = !killed;
    this.processNodes.visible = !killed;
    this.worldScene.visible = !killed;
    this.branchLines.geometry.setDrawRange(0, killed ? 0 : edgeCount * BRANCH_SEGMENTS * 2);
    this.branchVolume.geometry.instanceCount = killed ? 0 : edgeCount;
    this.processPoints.geometry.setDrawRange(killed ? 0 : this.frontierStarts[generation], count);
    this.processNodes.geometry.instanceCount = killed ? 0 : this.frontierStarts[generation] + count;
    this.updateSpatialCountdown(t, killed, ctx.reducedMotion);
    this.updateCamera(t, ctx, generation, cutRate);
    this.updateShockSphere(t, killed, ctx.reducedMotion);

    if (killed) {
      this.displayQuad.visible = false;
    } else {
      this.renderAtlas(t, ctx, generation, tiles);
      this.displayQuad.visible = true;
    }
    this.updateInterface(t, ctx, generation, count, cutRate, tiles, killed);
  }

  private generationAt(t: number): number {
    let generation = 0;
    for (const hit of this.forkHits) {
      if (t < hit.start) break;
      generation++;
    }
    return generation;
  }

  private eventPulse(t: number): number {
    let latest = this.sectionStart;
    for (const hit of this.forkHits) {
      if (hit.start <= t) latest = Math.max(latest, hit.start);
    }
    for (const hit of this.countdownHits) {
      if (hit.start <= t + COUNTDOWN_LEAD) latest = Math.max(latest, hit.start);
    }
    return Math.exp(-Math.max(0, t - latest) * 11);
  }

  private countdownIndexAt(t: number): number {
    const visualTime = t + COUNTDOWN_LEAD;
    let index = 0;
    for (let cursor = 0; cursor < this.countdownHits.length; cursor++) {
      if (visualTime + 1e-9 >= this.countdownHits[cursor].start) index = cursor;
    }
    return index;
  }

  private countdownProgressAt(t: number): number {
    const visualTime = t + COUNTDOWN_LEAD;
    if (this.countdownHits.length === 0 || visualTime < this.countdownHits[0].start || t >= this.killHit.start) return 0;
    const index = this.countdownIndexAt(t);
    const hit = this.countdownHits[index];
    const next = this.countdownHits[index + 1]?.start ?? this.killHit.start;
    return clamp((visualTime - hit.start) / Math.max(0.001, next - hit.start));
  }

  private updateSpatialCountdown(t: number, killed: boolean, reducedMotion: boolean): void {
    const active = !killed && this.countdownHits.length > 0 && t + COUNTDOWN_LEAD >= this.countdownHits[0].start;
    this.countdownRingGroup.visible = active;
    if (!active) return;
    const index = this.countdownIndexAt(t);
    const progress = this.countdownProgressAt(t);
    const poseProgress = reducedMotion ? 0 : progress;
    const spin = reducedMotion ? 0 : t * 0.14;
    this.countdownColor.set(AXIS_COLORS[index % AXIS_COLORS.length]);
    this.countdownRingGroup.scale.setScalar(0.94 + poseProgress * 0.1);
    this.countdownRingMeshes.forEach((ring, ringIndex) => {
      const tilt = this.countdownRingTilts[ringIndex];
      ring.rotation.set(
        tilt.x + poseProgress * (ringIndex + 1) * 0.22,
        tilt.y + spin * (ringIndex % 2 === 0 ? 1 : -1),
        tilt.z + index * 0.24 + poseProgress * 0.38,
      );
      ring.material.color.copy(this.countdownColor);
      ring.material.opacity = 0.12 + (1 - progress) * 0.14 - ringIndex * 0.018;
    });
  }

  private updateShockSphere(t: number, killed: boolean, reducedMotion: boolean): void {
    const killAge = t - this.killHit.start;
    this.shockSphere.visible = killed && killAge >= 0 && killAge < 0.55;
    if (!this.shockSphere.visible) return;
    const progress = clamp(killAge / 0.55);
    const amount = (1 - smooth(progress)) ** 2;
    const scale = reducedMotion ? 1.15 : lerp(0.08, 3.35, 1 - (1 - progress) ** 3);
    this.shockSphere.scale.setScalar(scale);
    this.shockSphere.rotation.set(killAge * 0.7, killAge * 1.1, 0);
    this.shockMaterial.uniforms.uOpacity.value = amount * 0.95;
  }

  private updateCamera(t: number, ctx: SceneContext, generation: number, cutRate: number): void {
    const reveal = smooth(generation / 10);
    const aspect = ctx.width / Math.max(1, ctx.height);
    const fit = Math.max(1, 0.94 / Math.max(0.1, aspect));
    const pulse = this.eventPulse(t);
    const motion = ctx.reducedMotion ? 0 : 1;
    const countdownFocus = this.countdownProgressAt(t) * motion;
    const cutPhase = t * cutRate - Math.floor(t * cutRate);
    const cutPulse = Math.exp(-cutPhase * 18) * motion;
    const killAge = t - this.killHit.start;
    const killKick = killAge >= 0 ? Math.exp(-killAge * 8) * motion : 0;
    const radius = (lerp(3.15, 7.3, reveal) - countdownFocus * 0.22 - pulse * 0.18 - cutPulse * 0.02) * fit;
    const drift = t - this.sectionStart;
    const azimuth = 0.64
      + Math.sin(drift * 0.17) * 0.35 * motion
      + Math.sin(drift * 0.061 + 1.3) * 0.12 * motion;
    const elevation = 0.4 + Math.cos(drift * 0.16) * 0.05 * motion;
    const shake = pulse * 0.026 * motion;
    const base = new THREE.Vector3(
      this.treeCenter.x + Math.cos(elevation) * Math.cos(azimuth) * radius,
      this.treeCenter.y + Math.sin(elevation) * radius,
      this.treeCenter.z + Math.cos(elevation) * Math.sin(azimuth) * radius,
    );
    base.x += Math.sin(t * 91.7) * shake;
    base.y += Math.cos(t * 77.3) * shake;
    base.addScaledVector(base.clone().sub(this.treeCenter).normalize(), killKick * 0.45);
    const focus = this.treeCenter.clone();
    focus.y += countdownFocus * 0.06;
    this.camera.position.copy(base);
    this.camera.lookAt(focus);
    this.camera.rotateZ(killKick * 0.065 + cutPulse * 0.0025);

    const offsets = [-0.34, -0.12, 0.12, 0.34];
    for (let index = 0; index < this.sourceCameras.length; index++) {
      const camera = this.sourceCameras[index];
      const angle = azimuth + offsets[index];
      const localRadius = radius * (1 + (index - 1.5) * 0.02);
      camera.position.set(
        this.treeCenter.x + Math.cos(elevation) * Math.cos(angle) * localRadius,
        this.treeCenter.y + Math.sin(elevation + (index - 1.5) * 0.055) * localRadius,
        this.treeCenter.z + Math.cos(elevation) * Math.sin(angle) * localRadius,
      );
      camera.position.x += Math.sin(t * 91.7 + index) * shake;
      camera.position.y += Math.cos(t * 77.3 + index) * shake;
      camera.lookAt(focus);
      camera.rotateZ(Math.sin(t * 0.31 + index * 1.7) * 0.018 * motion + killKick * 0.035);
    }
  }

  private renderAtlas(t: number, ctx: SceneContext, generation: number, tiles: number): void {
    const renderer = ctx.renderer;
    const previousTarget = renderer.getRenderTarget();
    const previousScissorTest = renderer.getScissorTest();
    const previousAlpha = renderer.getClearAlpha();
    renderer.getViewport(this.savedViewport);
    renderer.getScissor(this.savedScissor);
    renderer.getClearColor(this.clearColor);

    renderer.setScissorTest(true);
    renderer.setClearColor('#020507', 1);
    for (let index = 0; index < this.sourceCameras.length; index++) {
      renderer.setRenderTarget(this.atlas);
      renderer.setScissorTest(true);
      renderer.setViewport(index * this.sourceWidth, 0, this.sourceWidth, this.sourceHeight);
      renderer.setScissor(index * this.sourceWidth, 0, this.sourceWidth, this.sourceHeight);
      renderer.clear(true, true, true);
      renderer.render(this.worldScene, this.sourceCameras[index]);
    }

    renderer.setRenderTarget(previousTarget);
    renderer.setViewport(this.savedViewport);
    renderer.setScissor(this.savedScissor);
    renderer.setScissorTest(previousScissorTest);
    renderer.setClearColor(this.clearColor, previousAlpha);

    const uniforms = this.displayMaterial.uniforms;
    const generationStart = generation === 0
      ? this.sectionStart
      : this.forkHits[generation - 1]?.start ?? this.sectionStart;
    const generationAge = Math.max(0, t - generationStart);
    const transition = generation === 0 || ctx.reducedMotion
      ? 1
      : smooth(clamp(generationAge / TRANSITION_SECONDS));
    uniforms.uGrid.value.set(tiles, tiles);
    uniforms.uCellSize.value.set(
      ctx.width * ctx.pixelRatio / tiles,
      ctx.height * ctx.pixelRatio / tiles,
    );
    uniforms.uViewTick.value = generation;
    uniforms.uTransition.value = transition;
  }

  private updateInterface(
    t: number,
    ctx: SceneContext,
    generation: number,
    count: number,
    cutRate: number,
    tiles: number,
    killed: boolean,
  ): void {
    this.setHostBlackout(killed);
    const retreat = smooth(generation / 8);
    const motion = ctx.reducedMotion ? 0 : 1;
    const terminalYaw = clamp(this.camera.position.x / 8, -1, 1) * 2.4 * motion;
    const terminalPitch = clamp((this.camera.position.y - this.treeCenter.y) / 8, -1, 1) * -1.5 * motion;
    this.terminalPanel.style.opacity = killed ? '0' : lerp(1, 0.34, retreat).toFixed(3);
    this.terminalPanel.style.transform = `perspective(900px) translateX(${(-retreat * 1.4).toFixed(3)}%) translateZ(${(-retreat * 12).toFixed(3)}px) rotateX(${terminalPitch.toFixed(3)}deg) rotateY(${terminalYaw.toFixed(3)}deg)`;
    const counterPanel = this.counterValue.parentElement!;
    counterPanel.style.opacity = killed ? '0' : '1';
    this.telemetry.style.opacity = killed ? '0' : '1';

    this.updateTyping(t, killed, ctx.reducedMotion);
    if (generation !== this.lastGeneration || killed !== this.lastKilled) {
      this.lastGeneration = generation;
      this.lastKilled = killed;
      this.updateGenerationReadout(generation, count, cutRate, tiles, killed);
    }
    this.updatePidTicker(t, generation, killed, ctx.reducedMotion);
    this.updateLineage(t, generation, count, killed, ctx.reducedMotion);
    this.updateScheduler(t, generation, count, cutRate, tiles, killed, ctx.reducedMotion);
    this.updateWavefront(t, killed, ctx.reducedMotion);
    const lensText = killed
      ? ''
      : `FRONTIER LENS / GEN ${String(generation).padStart(2, '0')} · ${count} LIVE`;
    if (this.lensLabel.textContent !== lensText) this.lensLabel.textContent = lensText;
    this.lensLabel.style.opacity = killed ? '0' : '0.88';

    const countdownActive = !killed && this.countdownHits.length > 0 && t + COUNTDOWN_LEAD >= this.countdownHits[0].start;
    this.telemetry.style.opacity = killed ? '0' : countdownActive ? '0.58' : '1';
    this.updateCountdown(t, killed, ctx.reducedMotion);

    const killAge = t - this.killHit.start;
    const bannerAlpha = killed ? 1 - smooth((killAge - 0.68) / 0.3) : 0;
    this.killBanner.style.opacity = bannerAlpha.toFixed(3);
    const shockProgress = clamp(killAge / 0.55);
    const shockAmount = killed ? (1 - smooth(shockProgress)) ** 2 : 0;
    const shockScale = ctx.reducedMotion ? 1 : lerp(0.12, 2.9, 1 - (1 - shockProgress) ** 3);
    this.killShock.style.opacity = shockAmount.toFixed(3);
    this.killShock.style.transform = `translate(-50%,-50%) scale(${shockScale.toFixed(4)})`;
    this.blackout.style.opacity = killed ? (0.68 * smooth(killAge / 0.16)).toFixed(3) : '0';
    const residueAlpha = killed ? clamp((162.85 - t) / 0.55, 0, 1) * smooth(killAge / 0.14) * 0.7 : 0;
    this.residue.style.opacity = residueAlpha.toFixed(3);
    if (residueAlpha > 0.001) {
      this.residue.style.backgroundPosition = `0 ${(killAge * 74).toFixed(1)}px, ${(killAge * 74).toFixed(1)}px 0`;
      this.residuePids.style.transform = `translateY(${(killAge * 420 - 60).toFixed(1)}px)`;
    }
    const flashAmount = killed
      ? (killAge >= 0 && killAge < 1 / FRAME_RATE ? (ctx.reducedMotion ? 0.32 : 0.92) : 0)
      : this.eventPulse(t) * (ctx.reducedMotion ? 0.018 : 0.065);
    this.flash.style.opacity = flashAmount.toFixed(3);

    let status = 'TYPING / FORK BOMB';
    if (t >= this.typeEnd) status = generation === 0 ? 'ARMED / AWAITING EXECUTION' : `EXECUTION ${String(generation).padStart(2, '0')} / 12 · FORK ACCEPTED`;
    if (countdownActive) status = 'SIGNAL 9 / ARMED';
    if (killed) status = 'SIGKILL / 0 LIVE';
    if (this.terminalStatus.textContent !== status) this.terminalStatus.textContent = status;
  }

  private setHostBlackout(killed: boolean): void {
    if (this.hostControls) this.hostControls.style.visibility = killed ? 'hidden' : this.savedControlsVisibility;
    if (this.hostProgress) this.hostProgress.style.opacity = killed ? '0' : this.savedProgressOpacity;
  }

  private updateTyping(t: number, killed: boolean, reducedMotion: boolean): void {
    const progress = clamp((t - this.typeStart) / this.typeDuration);
    const typed = t >= this.typeEnd ? FORK_BOMB.length : Math.min(FORK_BOMB.length, Math.floor(progress * FORK_BOMB.length));
    if (typed !== this.lastTyped) {
      this.lastTyped = typed;
      this.codeChars.forEach((char, index) => {
        char.style.opacity = index < typed ? '1' : '0.14';
      });
    }
    const step = this.typeDuration / FORK_BOMB.length;
    this.codeChars.forEach((char, index) => {
      const age = Math.max(0, t - (this.typeStart + index * step));
      const strike = !killed && !reducedMotion && t >= this.typeStart + index * step
        ? Math.exp(-age * 15)
        : 0;
      char.style.transform = `translateY(${(-strike * 1.8).toFixed(3)}px) scale(${(1 + strike * 0.1).toFixed(4)})`;
      char.style.backgroundColor = `rgba(239,195,75,${(strike * 0.2).toFixed(3)})`;
      char.style.textShadow = strike > 0.002
        ? `0 0 ${(8 + strike * 24).toFixed(2)}px rgba(185,255,202,${(strike * 0.85).toFixed(3)})`
        : '0 0 16px #c9ffe055';
    });
    this.codeCursor.style.opacity = killed ? '0' : Math.floor(t * 2.4) % 2 === 0 ? '1' : '0.16';
  }

  private updatePidTicker(t: number, generation: number, killed: boolean, reducedMotion: boolean): void {
    const start = generation === 0
      ? this.sectionStart
      : this.forkHits[generation - 1]?.start ?? this.sectionStart;
    const end = this.forkHits[generation]?.start
      ?? this.countdownHits[0]?.start
      ?? this.killHit.start;
    const progress = clamp((t - start) / Math.max(0.001, end - start));
    const roll = killed || reducedMotion ? 0 : smooth(progress);
    const parallax = reducedMotion ? 0 : Math.sin(t * 0.43) * 0.06;
    this.pidTickerTrack.style.transform = `translateY(${(-roll * 16).toFixed(3)}px)`;
    this.pidTickerDisplay.position.set(parallax * 0.2, -2.12 + roll * 0.16, 0.55 + roll * 0.08 + parallax);
    this.pidTickerEcho.position.set(parallax * 0.2, -2.2 + roll * 0.16, 0.37 + roll * 0.08 + parallax);
    this.pidTickerDisplay.rotation.z = reducedMotion ? 0 : Math.sin(t * 0.7) * 0.018;
    this.pidTickerEcho.rotation.z = this.pidTickerDisplay.rotation.z;
    this.pidTickerDisplay.material.opacity = killed ? 0 : 1;
    this.pidTickerEcho.material.opacity = killed ? 0 : 0.16;
  }

  private updateLineage(
    t: number,
    generation: number,
    count: number,
    killed: boolean,
    reducedMotion: boolean,
  ): void {
    this.lineagePanel.style.opacity = killed ? '0' : '1';
    if (killed) return;
    const displayGeneration = Math.min(LINEAGE_GENERATIONS - 1, generation);
    const motion = reducedMotion ? 0 : 1;
    const pulse = this.eventPulse(t) * motion;
    if (displayGeneration !== this.lineageLastActive) {
      const previous = this.lineageGroups[this.lineageLastActive];
      if (previous) {
        this.lineageNodes[this.lineageLastActive].forEach((node, index) => {
          node.setAttribute('r', this.lineageNodeBase[this.lineageLastActive][index].toFixed(3));
        });
        this.lineageEdges[this.lineageLastActive].forEach((edge, index) => {
          edge.setAttribute('stroke-width', this.lineageEdgeBase[this.lineageLastActive][index].toFixed(3));
        });
        previous.style.filter = 'none';
        previous.style.strokeDashoffset = '0';
      }
      this.lineageLastActive = displayGeneration;
    }
    this.lineageGroups.forEach((group, index) => {
      group.style.opacity = index === displayGeneration ? '1' : index < displayGeneration ? '0.5' : '0.12';
    });
    const active = this.lineageGroups[displayGeneration];
    const nodeScale = 1 + pulse * 0.65;
    this.lineageNodes[displayGeneration].forEach((node, index) => {
      node.setAttribute('r', (this.lineageNodeBase[displayGeneration][index] * nodeScale).toFixed(3));
    });
    this.lineageEdges[displayGeneration].forEach((edge, index) => {
      edge.setAttribute('stroke-width', (this.lineageEdgeBase[displayGeneration][index] * (1 + pulse * 0.7)).toFixed(3));
    });
    const color = generation === 0 ? PAPER : AXIS_COLORS[(generation - 1) % 3];
    if (generation !== this.lineageColorGeneration) {
      this.lineageColorGeneration = generation;
      this.lineageNodes[displayGeneration].forEach(node => node.setAttribute('fill', color));
      this.lineageEdges[displayGeneration].forEach(edge => edge.setAttribute('stroke', color));
    }
    active.style.strokeDashoffset = String(motion ? ((-t * 14) % 7 + 7) % 7 : 0);
    active.style.filter = 'none';

    const foot = `GEN ${String(generation).padStart(2, '0')} · 2<sup>${generation}</sup> = <b>${count}</b> LIVE`;
    if (this.lineageFootLeft.innerHTML !== foot) this.lineageFootLeft.innerHTML = foot;
    const extra = generation - (LINEAGE_GENERATIONS - 1);
    const display = extra > 0
      ? `DISPLAY 00–08 · ×${2 ** extra}`
      : 'DISPLAY 00–08 / SCHEMATIC';
    if (this.lineageFootRight.textContent !== display) this.lineageFootRight.textContent = display;
  }

  private clockText(seconds: number): string {
    const milliseconds = Math.max(0, Math.round(seconds * 1000));
    const minutes = Math.floor(milliseconds / 60000);
    const whole = Math.floor(milliseconds / 1000) % 60;
    const fraction = milliseconds % 1000;
    return `${String(minutes).padStart(2, '0')}:${String(whole).padStart(2, '0')}.${String(fraction).padStart(3, '0')}`;
  }

  private updateScheduler(
    t: number,
    generation: number,
    count: number,
    cutRate: number,
    tiles: number,
    killed: boolean,
    reducedMotion: boolean,
  ): void {
    this.schedulerPanel.style.opacity = killed ? '0' : '1';
    if (killed) return;
    const span = Math.max(0.001, this.killHit.start - this.sectionStart);
    const elapsed = clamp(t - this.sectionStart, 0, span);
    const remaining = Math.max(0, this.killHit.start - t);
    const timer = `T− ${this.clockText(remaining)}`;
    if (this.schedulerTimer.textContent !== timer) this.schedulerTimer.textContent = timer;
    this.schedulerSub.textContent = `T+ ${this.clockText(elapsed)} · SIGKILL @ ${this.killHit.start.toFixed(3)}`;
    this.schedulerBarFill.style.transform = `scaleX(${clamp(elapsed / span).toFixed(4)})`;

    const frontier = clamp(Math.log2(Math.max(1, count)) / 12);
    this.schedulerRingProgress.setAttribute('stroke-dashoffset', (this.schedulerRingLength * (1 - frontier)).toFixed(3));
    const color = generation === 0 ? PAPER : AXIS_COLORS[(generation - 1) % 3];
    this.schedulerRingProgress.setAttribute('stroke', color);
    const ringLabel = `${String(generation).padStart(2, '0')}/12`;
    if (this.schedulerRingLabel.textContent !== ringLabel) this.schedulerRingLabel.textContent = ringLabel;

    const countdownActive = this.countdownHits.length > 0 && t + COUNTDOWN_LEAD >= this.countdownHits[0].start;
    this.schedulerTicks.forEach((tick, index) => {
      const hit = this.forkHits[index];
      const passed = hit ? t >= hit.start : false;
      tick.classList.toggle('is-past', passed);
      tick.classList.toggle('is-current', !!hit && !passed && index === generation);
    });
    this.schedulerKillTick.classList.toggle('is-current', countdownActive && !reducedMotion);
    const nextFork = this.forkHits[generation];
    const nextText = countdownActive
      ? `COUNTDOWN ${this.countdownHits.length} BEATS · NO FORK`
      : nextFork
        ? `NEXT FORK 2^${generation + 1} = ${2 ** (generation + 1)} @ ${nextFork.start.toFixed(3)}`
        : `FRONTIER FULL ${PROCESS_LIMIT} · SIGKILL ARMED`;
    const meta = `${nextText} · CUT ${cutRate} HZ · TILES ${tiles}×${tiles}`;
    if (this.schedulerMeta.textContent !== meta) this.schedulerMeta.textContent = meta;

    let lastFork = -1;
    for (let index = 0; index < this.forkHits.length; index++) {
      if (t >= this.forkHits[index].start) lastFork = index;
    }
    const births = Math.max(0, count - 1);
    const ticker = lastFork >= 0
      ? `FORK +${String(2 ** (lastFork + 1)).padStart(6, '0')} @ ${this.forkHits[lastFork].start.toFixed(3)} · PID ${String(count).padStart(6, '0')}\nBIRTH ${String(births).padStart(6, '0')} · DEATH 000000 · SIGKILL ARMED`
      : `ROOT PID 000001 @ ${this.sectionStart.toFixed(3)}\nBIRTH 000001 · DEATH 000000 · SIGKILL ARMED`;
    if (this.schedulerTicker.textContent !== ticker) this.schedulerTicker.textContent = ticker;

    const status = countdownActive
      ? 'SIGNAL 9 / ARMED'
      : generation === 0
        ? 'AWAITING EXECUTION'
        : `FORK ${String(generation).padStart(2, '0')} / RUN`;
    if (this.schedulerStatus.textContent !== status) this.schedulerStatus.textContent = status;
    const statusColor = countdownActive ? '#efc34b' : generation === 0 ? '#91a99d' : '#8dffb1';
    if (this.schedulerStatus.style.color !== statusColor) this.schedulerStatus.style.color = statusColor;
  }

  private updateWavefront(t: number, killed: boolean, reducedMotion: boolean): void {
    const phase = ((t * 0.42) % 1 + 1) % 1;
    this.wavefront.style.transform = `translate3d(${(-32 + phase * 64).toFixed(3)}%,0,0)`;
    this.wavefront.style.opacity = killed || reducedMotion
      ? '0'
      : (0.07 + this.eventPulse(t) * 0.06).toFixed(3);
  }

  private drawPidTicker(current: string, next: string, color: string): void {
    const canvas = this.pidTickerTexture.image as HTMLCanvasElement;
    const context = canvas.getContext('2d')!;
    context.clearRect(0, 0, canvas.width, canvas.height);
    const panel = context.createLinearGradient(0, 0, canvas.width, 0);
    panel.addColorStop(0, 'rgba(3,9,12,0.88)');
    panel.addColorStop(0.5, 'rgba(5,14,17,0.62)');
    panel.addColorStop(1, 'rgba(3,9,12,0.88)');
    context.fillStyle = panel;
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.strokeStyle = 'rgba(239,195,75,0.32)';
    context.lineWidth = 2;
    context.strokeRect(2, 2, canvas.width - 4, canvas.height - 4);
    context.font = '500 30px "IBM Plex Mono", monospace';
    context.textBaseline = 'middle';
    context.fillStyle = color;
    context.fillText(current, 34, 61);
    context.fillStyle = '#69a4ef';
    context.fillText(next, 34, 126);
    context.fillStyle = 'rgba(239,195,75,0.34)';
    context.fillRect(34, 94, canvas.width - 68, 2);
    this.pidTickerTexture.needsUpdate = true;
  }

  private updateGenerationReadout(generation: number, count: number, cutRate: number, tiles: number, killed: boolean): void {
    const countText = String(count).padStart(12, '0');
    if (this.counterValue.textContent !== countText) this.counterValue.textContent = countText;
    this.counterValue.style.color = killed ? '#ef4b3d' : generation === 0 ? PAPER : AXIS_COLORS[(generation - 1) % 3];
    this.counterDot.style.background = killed ? '#ef4b3d' : '#8dffb1';
    this.counterDot.style.boxShadow = killed ? '0 0 12px #ef4b3d' : '0 0 12px #8dffb1';

    const meta = killed
      ? `SIGKILL · 0 LIVE · ALL ${PROCESS_LIMIT} TERMINATED`
      : `GEN ${String(generation).padStart(2, '0')} · TOP PID ${String(count).padStart(6, '0')} · N = ${count}`;
    if (this.counterMeta.textContent !== meta) this.counterMeta.textContent = meta;
    const nextCount = killed ? 0 : Math.min(PROCESS_LIMIT, count * 2);
    const tickerCurrent = killed
      ? 'TOP PID 000000 / TERMINATED'
      : `TOP PID ${String(count).padStart(6, '0')} / ${generation === 0 ? 'ROOT' : 'RUN'}`;
    const tickerNext = killed
      ? 'NEXT PID 000000 / NONE'
      : `NEXT PID ${String(nextCount).padStart(6, '0')} / ${nextCount === count ? 'FRONTIER FULL' : 'QUEUED'}`;
    if (this.pidTickerCurrent.textContent !== tickerCurrent) this.pidTickerCurrent.textContent = tickerCurrent;
    if (this.pidTickerNext.textContent !== tickerNext) this.pidTickerNext.textContent = tickerNext;
    this.drawPidTicker(tickerCurrent, tickerNext, killed ? '#ef4b3d' : generation === 0 ? PAPER : AXIS_COLORS[(generation - 1) % 3]);

    const lines: string[] = [];
    if (generation === 0) {
      lines.push('[ready] fork bomb parsed', '[wait ] EXECUTION 01 → fork()', '[clock] absolute audio time / 60 Hz');
    } else {
      const parents = 2 ** (generation - 1);
      lines.push(
        `[fork ] generation ${String(generation).padStart(2, '0')} / 12`,
        `[live ] ${parents} → ${count} processes`,
        `[pid  ] 000001–${String(count).padStart(6, '0')}`,
        `[sched] cut ${cutRate} Hz · tiles ${tiles}×${tiles}`,
      );
      const firstSample = Math.max(1, count - 2);
      for (let pid = firstSample; pid <= count; pid++) {
        lines.push(`PID ${String(pid).padStart(6, '0')}  frontier  RUN`);
      }
    }
    const output = lines.join('\n');
    if (this.terminalOutput.textContent !== output) this.terminalOutput.textContent = output;

    const axis = generation === 0 ? 'ROOT' : AXIS_NAMES[(generation - 1) % 3];
    const phase = !killed && this.countdownHits.length > 0 && this.killHit.start > this.countdownHits[0].start
      ? ' · SIGNAL 9 ARMED'
      : '';
    this.telemetry.innerHTML = `<span>H-TREE / <b>${axis} AXIS${phase}</b></span><span>CUT <b>${cutRate} HZ</b> · TILES <b>${tiles}×${tiles}</b> · FRAME CAP <b>60 HZ</b></span>`;
  }

  private updateCountdown(t: number, killed: boolean, reducedMotion: boolean): void {
    const visualTime = t + COUNTDOWN_LEAD;
    if (killed || this.countdownHits.length === 0 || visualTime < this.countdownHits[0].start) {
      this.countdown.style.opacity = '0';
      this.countdownTrails.forEach(trail => { trail.style.opacity = '0'; });
      return;
    }
    const index = this.countdownIndexAt(t);
    const hit = this.countdownHits[index];
    const next = this.countdownHits[index + 1]?.start ?? this.killHit.start;
    const duration = Math.max(0.001, next - hit.start);
    const age = Math.max(0, visualTime - hit.start);
    const progress = clamp(age / duration);
    const color = AXIS_COLORS[index % AXIS_COLORS.length];
    const word = hit.text.toUpperCase();
    const step = `VOCAL BEAT ${String(6 - index).padStart(2, '0')} / 06`;
    if (this.countdownWord.textContent !== word) this.countdownWord.textContent = word;
    if (this.countdownStep.textContent !== step) this.countdownStep.textContent = step;
    this.countdown.style.opacity = '1';
    const wordScale = reducedMotion ? 1 : 1 + Math.exp(-age * 13) * 0.075;
    this.countdownWord.style.transform = `translateZ(18px) scale(${wordScale.toFixed(4)})`;
    this.countdownRing.style.borderColor = `${color}88`;
    this.countdownRing.style.boxShadow = `0 0 70px ${color}18,inset 0 0 70px ${color}0c`;
    const ringScale = reducedMotion ? 1 : 0.97 + progress * 0.06;
    const ringPitch = 58 + (reducedMotion ? 0 : progress * 8);
    const ringRoll = index * 15 + (reducedMotion ? 0 : progress * 20);
    this.countdownRing.style.transform = `scale(${ringScale.toFixed(4)}) rotateX(${ringPitch.toFixed(2)}deg) rotateY(${(-14 + index * 4).toFixed(2)}deg) rotateZ(${ringRoll.toFixed(2)}deg)`;
    const trailAxes = [[72, 16], [-48, 38], [18, 68]] as const;
    this.countdownTrails.forEach((trail, trailIndex) => {
      const delayedAge = Math.max(0, age - trailIndex * 0.075);
      const trailProgress = clamp(delayedAge / duration);
      const fade = Math.exp(-delayedAge * 4.2) * (1 - trailIndex * 0.18);
      const scale = 0.93 + trailProgress * 0.08 + trailIndex * 0.012;
      const [pitch, yaw] = trailAxes[trailIndex];
      trail.style.opacity = reducedMotion ? '0' : (fade * 0.26).toFixed(3);
      trail.style.borderColor = `${color}88`;
      trail.style.boxShadow = `0 0 28px ${color}18`;
      trail.style.transform = `scale(${scale.toFixed(4)}) rotateX(${pitch.toFixed(2)}deg) rotateY(${yaw.toFixed(2)}deg) rotateZ(${(index * 15 - trailIndex * 8).toFixed(2)}deg)`;
    });
  }

  override resize(width: number, height: number): void {
    super.resize(width, height);
    if (!this.atlas || !(width > 0 && height > 0)) return;
    const aspect = width / height;
    const scale = Math.min(0.5, 960 / width, 540 / height);
    const sourceWidth = Math.max(4, Math.round(width * scale));
    const sourceHeight = Math.max(4, Math.round(height * scale));
    if (sourceWidth !== this.sourceWidth || sourceHeight !== this.sourceHeight) {
      this.sourceWidth = sourceWidth;
      this.sourceHeight = sourceHeight;
      this.atlas.setSize(sourceWidth * 4, sourceHeight);
      this.processMaterial.uniforms.uResolutionY.value = sourceHeight;
    }
    for (const camera of this.sourceCameras) {
      camera.aspect = aspect;
      camera.updateProjectionMatrix();
    }
    if (this.displayMaterial) this.displayMaterial.uniforms.uLensAspect.value = aspect;
  }

  override dispose(): void {
    this.setHostBlackout(false);
    super.dispose();
  }
}

export const s12: SceneModule = {
  id: 'S12',
  title: 'EXECUTION',
  create: () => new ExecutionScene(),
};

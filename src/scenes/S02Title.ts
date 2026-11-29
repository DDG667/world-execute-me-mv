import * as THREE from 'three';
// @ts-ignore -- troika-three-text 0.53.1 ships declarations but omits the package types entry.
import { Text } from 'troika-three-text';
import { GPUComputationRenderer } from 'three/addons/misc/GPUComputationRenderer.js';
import type { Variable } from 'three/addons/misc/GPUComputationRenderer.js';
import monoFontUrl from '@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-500-normal.woff?url';
import { BaseScene } from './BaseScene';
import { ParticleField } from './MotionKit';
import { DepthGrid } from './DepthKit';
import type { SceneContext, SceneModule } from '../core/types';

const PARTICLE_COUNT = 262144;
const ARM_COUNT = 3;
const STAR_COUNT = 288;
const FOREGROUND_COUNT = 192;
const TAU = Math.PI * 2;
const TITLE = 'world.execute(me);';
const SPIRAL_PITCH = 0.24;
const SPIRAL_ORIGIN = 0.12;
const PATTERN_SPEED = 0.24;
const DIFFERENTIAL_SHEAR = 0.26;
const LATTICE_CELL = 3.2;
const LATTICE_BEAM = 0.052;
const LATTICE_NODE = 0.225;
const SATELLITE_COUNT = 18;
const ORBITAL_BANDS = [
  { radius: 2.65, tilt: 0.28, phase: 0.35, span: 5.1, speed: 0.42 },
  { radius: 4.15, tilt: -0.38, phase: 2.1, span: 4.65, speed: -0.28 },
  { radius: 5.75, tilt: 0.46, phase: 4.2, span: 5.45, speed: 0.19 },
  { radius: 6.75, tilt: -0.24, phase: 1.1, span: 3.8, speed: -0.14 },
] as const;

const clamp01 = (value: number) => Math.min(1, Math.max(0, value));
const smooth = (start: number, end: number, value: number) => {
  const x = clamp01((value - start) / Math.max(0.0001, end - start));
  return x * x * (3 - 2 * x);
};
const mix = (a: number, b: number, x: number) => a + (b - a) * x;

function mulberry32(seed: number) {
  return () => {
    let value = seed += 0x6D2B79F5;
    value = Math.imul(value ^ value >>> 15, value | 1);
    value ^= value + Math.imul(value ^ value >>> 7, value | 61);
    return ((value ^ value >>> 14) >>> 0) / 4294967296;
  };
}

const particlePositionCompute = /* glsl */`
  uniform float uTime;
  uniform float uAssembly;
  uniform sampler2D uOrbit;
  void main() {
    vec2 uv = gl_FragCoord.xy / resolution.xy;
    vec4 orbit = texture2D(uOrbit, uv);
    float radius = orbit.x;
    float omega = ${PATTERN_SPEED.toFixed(3)} + ${DIFFERENTIAL_SHEAR.toFixed(3)} / (1.0 + 0.72 * radius * radius);
    float theta = orbit.y + (omega - ${PATTERN_SPEED.toFixed(3)}) * uTime;
    float epicyclicFrequency = 0.72 + 1.8 * omega;
    float epicycle = (0.018 + 0.032 * exp(-radius * 0.28))
      * sin(epicyclicFrequency * uTime + orbit.w * 6.2831853);
    float orbitingRadius = radius + epicycle;
    float diskThickness = mix(1.7, 0.42, exp(-radius * 0.72));
    float vertical = (orbit.z + 0.045 * sin(theta * 1.7 + orbit.w * 9.0 + uTime * 0.22))
      * diskThickness + (orbit.w - 0.5) * 0.42 * exp(-radius * 1.3);
    float radialAssembly = mix(0.035, 1.0, smoothstep(0.0, 0.92, uAssembly));
    vec3 p = vec3(cos(theta) * orbitingRadius, vertical, sin(theta) * orbitingRadius);
    p.xz *= radialAssembly;
    p.y *= radialAssembly;
    gl_FragColor = vec4(p, 1.0);
  }
`;

const particleVertex = /* glsl */`
  attribute vec4 aOrbit;
  attribute vec3 aStyle;
  attribute vec2 reference;
  uniform sampler2D uPositions;
  uniform float uTime;
  uniform float uAssembly;
  uniform float uPixelRatio;
  uniform float uPointScale;
  uniform float uOpacity;
  uniform float uBeat;
  uniform float uWaveEnergy;
  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    float radius = aOrbit.x;
    vec3 particlePosition = texture2D(uPositions, reference).xyz;
    float appear = smoothstep(aStyle.z - 0.12, aStyle.z + 0.08, uAssembly);
    float omega = ${PATTERN_SPEED.toFixed(3)} + ${DIFFERENTIAL_SHEAR.toFixed(3)} / (1.0 + 0.72 * radius * radius);
    float particleAngle = aOrbit.y + (omega - ${PATTERN_SPEED.toFixed(3)}) * uTime;
    float spiralAngle = log(radius / ${SPIRAL_ORIGIN.toFixed(3)}) / ${Math.tan(SPIRAL_PITCH).toFixed(6)};
    float waveAngle = spiralAngle + ${PATTERN_SPEED.toFixed(3)} * uTime;
    float armOffset = (particleAngle - waveAngle) * ${(ARM_COUNT * 0.5).toFixed(1)};
    float armSine = sin(armOffset);
    float densityCrest = pow(0.5 + 0.5 * sin(radius * 2.35 - uTime * 2.05), 10.0);
    float densityWave = exp(-armSine * armSine * mix(54.0, 30.0, uWaveEnergy));
    densityWave *= 0.72 + 0.62 * densityCrest * uWaveEnergy;
    float tracerPhase = fract(radius * 0.24 - uTime * 0.68);
    float tracerDistance = (tracerPhase - 0.5) * 19.0;
    float echoPhase = fract(radius * 0.17 + uTime * 0.46 + aOrbit.w * 0.035);
    float echoDistance = (echoPhase - 0.5) * 25.0;
    float tracerStyle = smoothstep(0.43, 0.96, aStyle.y);
    float tracer = (
      exp(-tracerDistance * tracerDistance) + 0.56 * exp(-echoDistance * echoDistance)
    ) * tracerStyle * tracerStyle * (0.32 + 0.68 * densityWave);

    vec4 viewPosition = modelViewMatrix * vec4(particlePosition, 1.0);
    gl_Position = projectionMatrix * viewPosition;
    float beatSize = 1.0 + 0.30 * uBeat + 1.05 * tracer;
    gl_PointSize = clamp(
      aStyle.x * uPointScale * beatSize / max(0.2, -viewPosition.z),
      0.65 * uPixelRatio,
      8.0 * uPixelRatio
    );

    float radialColor = smoothstep(0.2, 5.6, radius);
    vec3 coreColor = vec3(1.0, 0.69, 0.31);
    vec3 armColor = vec3(0.30, 0.55, 1.0);
    float coreWeight = exp(-radius * 1.15);
    vColor = mix(coreColor, armColor, radialColor);
    vColor += coreColor * coreWeight * 0.22;
    vColor = mix(vColor, vec3(0.86, 0.94, 1.0), pow(aStyle.y, 3.0) * 0.62);
    vColor = mix(vColor, vec3(0.72, 0.90, 1.0), clamp(densityWave * 0.28 + tracer * 0.74, 0.0, 1.0));
    float shimmer = 0.86 + 0.14 * sin(uTime * (0.9 + aOrbit.w) + aOrbit.w * 31.0);
    vAlpha = aStyle.y * appear * uOpacity * shimmer
      * (1.0 + coreWeight * 0.28 + densityWave * 0.34 + densityCrest * uWaveEnergy * 0.16 + tracer * 1.15);
  }
`;

const particleFragment = /* glsl */`
  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    float radius = length(gl_PointCoord - 0.5) * 2.0;
    if (radius > 1.0) discard;
    float core = exp(-radius * radius * 7.0);
    float halo = pow(max(0.0, 1.0 - radius), 2.0);
    float alpha = vAlpha * (core * 0.86 + halo * 0.14);
    if (alpha < 0.002) discard;
    gl_FragColor = vec4(vColor * (0.72 + core * 0.78), alpha);
  }
`;

const haloVertex = /* glsl */`
  varying vec3 vWorldPosition;
  void main() {
    vec4 worldPosition = modelMatrix * vec4(position, 1.0);
    vWorldPosition = worldPosition.xyz;
    gl_Position = projectionMatrix * viewMatrix * worldPosition;
  }
`;

const haloFragment = /* glsl */`
  varying vec3 vWorldPosition;
  uniform float uTime;
  uniform float uAssembly;
  uniform float uOpacity;
  uniform float uWaveEnergy;

  float cloudNoise(vec3 p) {
    return 0.62
      + 0.23 * sin(p.x * 1.7 + p.z * 0.9 + uTime * 0.07) * sin(p.y * 2.1 - p.z * 1.3)
      + 0.15 * sin(p.x * 3.2 - p.y * 1.4 + p.z * 2.6 - uTime * 0.045);
  }

  void main() {
    const float RADIUS = 8.15;
    vec3 rayOrigin = cameraPosition;
    vec3 rayDirection = normalize(vWorldPosition - rayOrigin);
    float projection = dot(rayOrigin, rayDirection);
    float discriminant = projection * projection - dot(rayOrigin, rayOrigin) + RADIUS * RADIUS;
    if (discriminant < 0.0) discard;
    float root = sqrt(discriminant);
    float start = max(0.0, -projection - root);
    float finish = -projection + root;
    float span = finish - start;
    if (span <= 0.0) discard;

    float stepSize = span / 20.0;
    float jitter = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
    float transmittance = 1.0;
    vec3 scatter = vec3(0.0);
    for (int i = 0; i < 20; i++) {
      float travel = start + (float(i) + jitter) * stepSize;
      vec3 p = rayOrigin + rayDirection * travel;
      float radius = length(p.xz);
      float verticalWidth = 0.24 + 1.18 * exp(-radius * 0.58);
      float verticalDensity = exp(-p.y * p.y / (verticalWidth * verticalWidth) * 1.8);
      float radialDensity = (0.28 + 1.2 * exp(-radius * 0.34))
        * (1.0 - smoothstep(6.4, RADIUS, radius));
      float angle = atan(p.z, p.x);
      float spiralAngle = log(max(radius, ${SPIRAL_ORIGIN.toFixed(3)}) / ${SPIRAL_ORIGIN.toFixed(3)})
        / ${Math.tan(SPIRAL_PITCH).toFixed(6)} + ${PATTERN_SPEED.toFixed(3)} * uTime;
      float arms = pow(0.5 + 0.5 * cos(${ARM_COUNT.toFixed(1)} * (angle - spiralAngle)), 3.0);
      float density = radialDensity * verticalDensity
        * (0.32 + 0.68 * mix(1.0, arms, uWaveEnergy))
        * cloudNoise(p * 0.62) * smoothstep(0.0, 0.65, uAssembly);
      float sampleAlpha = 1.0 - exp(-density * stepSize * 0.28);
      vec3 haloColor = mix(
        vec3(1.0, 0.57, 0.24),
        vec3(0.16, 0.38, 0.78),
        smoothstep(0.2, 5.6, radius)
      );
      haloColor += vec3(0.08, 0.025, 0.14) * arms * 0.2;
      scatter += transmittance * sampleAlpha * haloColor;
      transmittance *= 1.0 - sampleAlpha;
    }
    float alpha = 1.0 - transmittance;
    if (alpha < 0.002) discard;
    gl_FragColor = vec4(scatter / max(alpha, 0.001), alpha * uOpacity * 0.7);
  }
`;

const orbitalConduitVertex = /* glsl */`
  attribute vec3 aColor;
  attribute float aPhase;
  varying vec2 vUv;
  varying vec3 vColor;
  varying float vPhase;
  void main() {
    vUv = uv;
    vColor = aColor;
    vPhase = aPhase;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const orbitalConduitFragment = /* glsl */`
  varying vec2 vUv;
  varying vec3 vColor;
  varying float vPhase;
  uniform float uTime;
  uniform float uOpacity;
  uniform float uSequence;
  uniform float uBeat;
  void main() {
    float head = fract(uTime * (0.075 + vPhase * 0.018) + vPhase);
    float distanceToHead = abs(vUv.x - head);
    float packet = exp(-distanceToHead * distanceToHead * 1500.0);
    float echoHead = fract(head + 0.37);
    float echo = exp(-pow((vUv.x - echoHead) * 48.0, 2.0)) * 0.45;
    float carrier = pow(0.5 + 0.5 * sin(vUv.x * 130.0 - uTime * 5.2 + vPhase * 19.0), 12.0);
    float energy = (packet + echo + carrier * 0.22) * (0.75 + uSequence * 0.45 + uBeat * 0.35);
    gl_FragColor = vec4(vColor * (0.62 + energy * 1.8), uOpacity * (0.22 + energy * 0.74));
  }
`;

const satelliteVertex = /* glsl */`
  attribute vec4 aOrbit;
  attribute vec2 aStyle;
  attribute vec3 aColor;
  uniform float uTime;
  uniform float uPixelRatio;
  uniform float uOpacity;
  uniform float uBeat;
  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    float angle = aOrbit.y + uTime * aOrbit.z;
    float tilt = aOrbit.w;
    vec3 orbitalPosition = vec3(
      cos(angle) * aOrbit.x,
      -sin(angle) * sin(tilt) * aOrbit.x,
      sin(angle) * cos(tilt) * aOrbit.x
    );
    float blink = pow(0.5 + 0.5 * sin(uTime * (2.1 + aStyle.y) + aOrbit.y * 3.0), 6.0);
    vec4 viewPosition = modelViewMatrix * vec4(orbitalPosition, 1.0);
    gl_Position = projectionMatrix * viewPosition;
    gl_PointSize = clamp(
      aStyle.x * uPixelRatio * (190.0 + 34.0 * uBeat) / max(2.0, -viewPosition.z),
      1.25 * uPixelRatio,
      5.0 * uPixelRatio
    );
    vColor = aColor;
    vAlpha = aStyle.y * (0.58 + 0.42 * blink) * uOpacity;
  }
`;

const satelliteFragment = /* glsl */`
  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    vec2 point = abs(gl_PointCoord - 0.5) * 2.0;
    float diamond = point.x + point.y;
    if (diamond > 1.0) discard;
    float core = 1.0 - smoothstep(0.0, 0.55, diamond);
    gl_FragColor = vec4(vColor * (0.75 + core * 0.65), vAlpha * (0.35 + core * 0.65));
  }
`;

const latticeVertex = /* glsl */`
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 1.0, 1.0);
  }
`;

const latticeFragment = /* glsl */`
  precision highp float;
  varying vec2 vUv;
  uniform vec3 uCameraPosition;
  uniform mat4 uCameraWorld;
  uniform mat4 uInverseProjection;
  uniform mat4 uViewProjection;
  uniform float uTime;
  uniform float uOpacity;
  uniform float uFogDensity;
  uniform float uSequence;

  const float CELL = ${LATTICE_CELL.toFixed(1)};
  const float BEAM = ${LATTICE_BEAM.toFixed(3)};
  const float NODE = ${LATTICE_NODE.toFixed(3)};

  float sdBox(vec3 p, vec3 bounds) {
    vec3 q = abs(p) - bounds;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
  }

  vec2 mapLattice(vec3 p) {
    vec3 q = mod(p + CELL * 0.5, CELL) - CELL * 0.5;
    float halfCell = CELL * 0.5;
    float beamX = sdBox(q, vec3(halfCell, BEAM, BEAM));
    float beamY = sdBox(q, vec3(BEAM, halfCell, BEAM));
    float beamZ = sdBox(q, vec3(BEAM, BEAM, halfCell));
    float beams = min(beamX, min(beamY, beamZ));
    float nodes = length(q) - NODE;
    float distanceToSurface = min(beams, nodes);
    return vec2(distanceToSurface, step(nodes, beams));
  }

  vec3 latticeNormal(vec3 p) {
    const vec2 e = vec2(1.0, -1.0) * 0.0025;
    return normalize(
      e.xyy * mapLattice(p + e.xyy).x +
      e.yyx * mapLattice(p + e.yyx).x +
      e.yxy * mapLattice(p + e.yxy).x +
      e.xxx * mapLattice(p + e.xxx).x
    );
  }

  float softShadow(vec3 origin, vec3 direction) {
    float result = 1.0;
    float travel = 0.06;
    for (int i = 0; i < 12; i++) {
      float distanceToSurface = mapLattice(origin + direction * travel).x;
      result = min(result, 9.0 * distanceToSurface / travel);
      travel += clamp(distanceToSurface, 0.055, 0.42);
      if (result < 0.004 || travel > 16.0) break;
    }
    return clamp(result, 0.0, 1.0);
  }

  void main() {
    vec2 ndc = vUv * 2.0 - 1.0;
    vec4 viewRay = uInverseProjection * vec4(ndc, -1.0, 1.0);
    vec3 rayDirection = normalize((uCameraWorld * vec4(viewRay.xyz / viewRay.w, 0.0)).xyz);
    vec3 rayOrigin = uCameraPosition;
    vec2 screen = vUv - 0.5;
    float radialGlow = exp(-dot(screen * vec2(0.82, 1.12), screen * vec2(0.82, 1.12)) * 2.7);
    vec3 background = vec3(0.0025, 0.0045, 0.009) + vec3(0.004, 0.011, 0.021) * radialGlow;

    float travel = 0.0;
    float hit = 0.0;
    vec2 surface = vec2(0.0);
    for (int i = 0; i < 88; i++) {
      vec3 position = rayOrigin + rayDirection * travel;
      surface = mapLattice(position);
      float epsilon = 0.0014 + travel * 0.00011;
      if (surface.x < epsilon) {
        hit = 1.0;
        break;
      }
      travel += max(surface.x * 0.78, 0.012);
      if (travel > 48.0) break;
    }

    vec3 color = background;
    if (hit > 0.5) {
      vec3 position = rayOrigin + rayDirection * travel;
      vec3 normal = latticeNormal(position);
      vec3 lightDirection = normalize(vec3(-0.46, 0.76, 0.42));
      vec3 viewDirection = normalize(rayOrigin - position);
      vec3 halfDirection = normalize(lightDirection + viewDirection);
      float diffuse = max(dot(normal, lightDirection), 0.0);
      float shadow = diffuse > 0.02 ? softShadow(position + normal * 0.018, lightDirection) : 1.0;
      float specular = pow(max(dot(normal, halfDirection), 0.0), 46.0);
      float rim = pow(1.0 - max(dot(normal, viewDirection), 0.0), 3.0);
      float node = surface.y;
      vec3 cellPosition = position + CELL * 0.5;
      vec3 q = mod(cellPosition, CELL) - CELL * 0.5;
      vec3 cell = floor(cellPosition / CELL);
      float nodeClock = uTime * 3.15 + dot(cell, vec3(1.37, 2.11, 0.83));
      float nodePulse = pow(0.5 + 0.5 * sin(nodeClock), 8.0);
      float nodeEcho = pow(0.5 + 0.5 * sin(nodeClock * 0.57 - 1.4), 14.0)
        * step(0.58, fract(dot(cell, vec3(0.37, 0.61, 0.23))));
      vec3 globeNormal = normalize(q + vec3(0.0001));
      float globeLatitude = acos(clamp(globeNormal.y, -1.0, 1.0));
      float globeLongitude = atan(globeNormal.z, globeNormal.x);
      float globeGrid = max(
        pow(0.5 + 0.5 * cos(globeLatitude * 10.0), 28.0),
        pow(0.5 + 0.5 * cos(globeLongitude * 6.0 + nodeClock * 0.18), 32.0)
      );
      float globeFacing = pow(max(dot(normal, viewDirection), 0.0), 4.0);
      float globeRim = pow(1.0 - max(dot(normal, viewDirection), 0.0), 2.0);
      float beamEdge = BEAM * BEAM;
      float maskX = 1.0 - smoothstep(beamEdge, beamEdge + 0.003, dot(q.yz, q.yz));
      float maskY = 1.0 - smoothstep(beamEdge, beamEdge + 0.003, dot(q.xz, q.xz));
      float maskZ = 1.0 - smoothstep(beamEdge, beamEdge + 0.003, dot(q.xy, q.xy));
      float beamMask = max(maskX, max(maskY, maskZ));
      float flowTime = uTime * (0.85 + 0.65 * uSequence);
      float packetX = pow(0.5 + 0.5 * sin(position.x * 1.75 - flowTime * 3.8), 18.0) * maskX;
      float packetY = pow(0.5 + 0.5 * sin(position.y * 1.75 - flowTime * 3.8), 18.0) * maskY;
      float packetZ = pow(0.5 + 0.5 * sin(position.z * 1.75 - flowTime * 3.8), 18.0) * maskZ;
      float packetEcho = pow(0.5 + 0.5 * sin((position.x + position.y + position.z) * 1.2 + flowTime * 2.65), 24.0);
      float packet = clamp(max(packetX, max(packetY, packetZ)) + packetEcho * 0.42, 0.0, 1.4)
        * beamMask * (1.0 - node);
      float conduitCarrier = pow(0.5 + 0.5 * sin((position.x + position.y + position.z) * 1.6 - flowTime * 4.1), 8.0)
        * beamMask * (1.0 - node);
      float cascade = pow(0.5 + 0.5 * sin(length(cell) * 1.8 - uSequence * 14.0), 12.0)
        * smoothstep(0.02, 0.16, uSequence) * (1.0 - smoothstep(0.78, 1.0, uSequence));
      vec3 beamColor = vec3(0.075, 0.17, 0.27);
      vec3 nodeColor = vec3(0.19, 0.40, 0.56);
      vec3 baseColor = mix(beamColor, nodeColor, node);
      vec3 lit = baseColor * (0.20 + diffuse * shadow * 0.95);
      lit += vec3(0.16, 0.58, 1.0) * packet * (0.72 + 0.48 * uSequence);
      lit += vec3(0.055, 0.24, 0.46) * conduitCarrier * (0.24 + uSequence * 0.42);
      lit += mix(vec3(0.22, 0.68, 1.0), vec3(0.72, 0.38, 1.0), 0.5 + 0.5 * sin(nodeClock))
        * (nodePulse + nodeEcho * 0.42) * node * 0.98;
      lit += vec3(0.15, 0.55, 0.85) * globeGrid * node * 0.46;
      lit += vec3(0.16, 0.48, 0.72) * (globeFacing * 0.42 + globeRim * 0.72) * node;
      lit += vec3(0.30, 0.82, 1.0) * cascade * (0.24 + node * 0.88);
      lit += vec3(0.78, 0.91, 1.0) * specular * shadow * 0.72;
      lit += vec3(0.06, 0.19, 0.32) * rim * 0.52;
      float fog = 1.0 - exp(-travel * uFogDensity);
      color = mix(background, mix(lit, background, fog), uOpacity);
      vec4 clipPosition = uViewProjection * vec4(position, 1.0);
      gl_FragDepth = clamp(clipPosition.z / clipPosition.w * 0.5 + 0.5, 0.0, 1.0);
    } else {
      gl_FragDepth = 1.0;
    }
    gl_FragColor = vec4(color, 1.0);
  }
`;

const foregroundVertex = /* glsl */`
  attribute vec4 aSeed;
  uniform float uTime;
  uniform float uPixelRatio;
  uniform float uOpacity;
  uniform float uDive;
  varying float vAlpha;
  varying float vWarm;
  void main() {
    float cycle = fract(aSeed.z + uTime * (0.022 + aSeed.w * 0.03) * (1.0 + uDive * 2.8));
    float depth = mix(0.42, 7.5, cycle);
    float halfHeight = depth * 0.42;
    vec3 p = vec3(
      (aSeed.x - 0.5) * halfHeight * 4.0,
      (aSeed.y - 0.5) * halfHeight * 2.2,
      -depth
    );
    p.x += sin(uTime * 0.17 + aSeed.w * 19.0) * 0.025;
    vec4 viewPosition = modelViewMatrix * vec4(p, 1.0);
    gl_Position = projectionMatrix * viewPosition;
    gl_PointSize = clamp(
      (0.028 + aSeed.w * 0.065) * uPixelRatio * (150.0 / depth) * (1.0 + uDive * 0.45),
      1.0 * uPixelRatio,
      14.0 * uPixelRatio
    );
    vAlpha = pow(1.0 - cycle, 1.8) * (0.25 + aSeed.w * 0.75) * uOpacity;
    vWarm = aSeed.w;
  }
`;

const foregroundFragment = /* glsl */`
  varying float vAlpha;
  varying float vWarm;
  void main() {
    vec2 point = abs(gl_PointCoord - 0.5) * 2.0;
    float core = exp(-dot(point, point) * 10.0);
    float streak = exp(-abs(point.y) * 34.0) * exp(-abs(point.x) * 3.5)
      + exp(-abs(point.x) * 42.0) * exp(-abs(point.y) * 4.5) * 0.45;
    float alpha = (core * 0.72 + streak * 0.28) * vAlpha;
    if (alpha < 0.002) discard;
    vec3 color = mix(vec3(0.34, 0.66, 1.0), vec3(1.0, 0.72, 0.42), vWarm * 0.7);
    gl_FragColor = vec4(color, alpha);
  }
`;

const backdropVertex = /* glsl */`
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const backdropFragment = /* glsl */`
  varying vec2 vUv;
  uniform float uOpacity;
  void main() {
    vec2 p = (vUv - 0.5) * vec2(1.0, 2.0);
    float mask = 1.0 - smoothstep(0.12, 0.58, length(p));
    gl_FragColor = vec4(vec3(0.0015, 0.003, 0.006), mask * uOpacity * 0.88);
  }
`;

class S02TitleScene extends BaseScene {
  readonly id = 'S02';
  readonly title = 'TITLE';

  private particleMaterial!: THREE.ShaderMaterial;
  private gpuCompute!: GPUComputationRenderer;
  private positionVariable!: Variable;
  private orbitTexture!: THREE.DataTexture;
  private orbitData!: Float32Array;
  private haloMaterial!: THREE.ShaderMaterial;
  private latticeMaterial!: THREE.ShaderMaterial;
  private depthGrid!: DepthGrid;
  private backdropMaterial!: THREE.ShaderMaterial;
  private foregroundMaterial!: THREE.ShaderMaterial;
  private coreMaterial!: THREE.SpriteMaterial;
  private coreGlow!: THREE.Sprite;
  private coreFlareMaterial!: THREE.SpriteMaterial;
  private coreFlare!: THREE.Sprite;
  private starField!: ParticleField;
  private guideMaterial!: THREE.LineBasicMaterial;
  private armGuides!: THREE.Group;
  private orbitalArcs!: THREE.Group;
  private orbitalMaterial!: THREE.LineDashedMaterial;
  private orbitalConduitMaterial!: THREE.ShaderMaterial;
  private satelliteMaterial!: THREE.ShaderMaterial;
  private satelliteBodies!: THREE.InstancedMesh<THREE.IcosahedronGeometry, THREE.MeshBasicMaterial>;
  private satelliteOrbits!: Float32Array;
  private satelliteStyles!: Float32Array;
  private satelliteDummy = new THREE.Object3D();
  private galaxy!: THREE.Points;
  private titleGroup = new THREE.Group();
  private titleMain!: Text;
  private titleGhostA!: Text;
  private titleGhostB!: Text;
  private transitionRing!: THREE.LineLoop;
  private transitionRingMaterial!: THREE.LineBasicMaterial;
  private cameraTarget = new THREE.Vector3();
  private titleRevealUniform = { value: 0 };
  private titleTimeUniform = { value: 0 };
  private titlePulseUniform = { value: 0 };
  private titleHoldUniform = { value: 0 };
  private titleEchoUniform = { value: 0 };
  private titleResolutionUniform = { value: new THREE.Vector2(1, 1) };
  private titleBaseMaterials: THREE.MeshBasicMaterial[] = [];
  private kicker?: HTMLElement;
  private particleCount?: HTMLElement;
  private spiralEquation?: HTMLElement;
  private latticeReadout?: HTMLElement;
  private latticeMetrics?: HTMLElement;
  private simulationStatus?: HTMLElement;
  private orbitalGauge?: HTMLElement;
  private orbitalGaugeGroups: SVGGElement[] = [];
  private orbitalGaugePhase?: HTMLElement;
  private lastGaugePhase = '';
  private isDisposed = false;

  constructor() {
    super(true, 43);
    this.scene.add(this.camera);
    this.buildGalaxy();
    this.buildHalo();
    this.buildOrbitals();
    this.buildLattice();
    this.depthGrid = new DepthGrid(this.scene, 36, '#397b9e', -2.65);
    this.depthGrid.mesh.renderOrder = -3;
    this.buildCoreGlow();
    this.buildTitle();
    this.buildTransitionRing();
    this.buildForeground();
    this.starField = new ParticleField(this.scene, {
      count: STAR_COUNT,
      color: '#86b6d8',
      size: 0.06,
      bounds: new THREE.Vector3(16, 9, 12),
      speed: 0.12,
      opacity: 0.24,
      seed: 0x57A2F,
    });
    this.starField.points.renderOrder = -5;
    this.addDisposer(() => {
      this.isDisposed = true;
      this.starField.dispose();
      this.depthGrid.dispose();
      this.titleMain.dispose();
      this.titleGhostA.dispose();
      this.titleGhostB.dispose();
    });
  }

  override async init(ctx: SceneContext): Promise<void> {
    super.init(ctx);
    this.initGpuCompute(ctx.renderer);
    await Promise.all([
      this.waitForText(this.titleMain),
      this.waitForText(this.titleGhostA),
      this.waitForText(this.titleGhostB),
    ]);
    this.kicker = this.label('LOGARITHMIC DENSITY WAVE / 03 ARMS', 0.045, 0.115, 's02-kicker');
    this.particleCount = this.label(`N = ${PARTICLE_COUNT.toLocaleString('en-US')} = 512²`, 0.045, 0.172, 's02-count');
    this.spiralEquation = this.equation(
      '\\theta(r,t)=\\frac{\\ln(r/r_0)}{\\tan\\alpha}+[\\Omega(r)-\\Omega_p]t',
      0.045,
      0.225,
      false,
      's02-equation',
    );
    this.latticeReadout = this.label('SDF LATTICE / BEAMS + NODES / ∞', 0.955, 0.115, 's02-lattice');
    this.latticeMetrics = this.label(
      `CELL ${LATTICE_CELL.toFixed(2)} / BEAM ${LATTICE_BEAM.toFixed(3)} / NODE ${LATTICE_NODE.toFixed(3)}`,
      0.955,
      0.158,
      's02-lattice-metrics',
    );
    this.simulationStatus = this.label('SIMULATION / RESOLVING', 0.5, 0.665, 's02-status');

    for (const element of [this.kicker, this.particleCount, this.latticeReadout, this.latticeMetrics, this.simulationStatus]) {
      if (!element) continue;
      element.style.font = "500 clamp(9px, 0.78vw, 14px)/1.5 'IBM Plex Mono', monospace";
      element.style.letterSpacing = '0.17em';
      element.style.whiteSpace = 'nowrap';
      element.style.textShadow = '0 1px 12px #02050a, 0 0 24px #63a9d51f';
    }
    if (this.kicker) {
      this.kicker.style.color = '#c8dcdf';
      this.kicker.style.padding = '.22em .5em';
      this.kicker.style.background = '#02070bd0';
      this.kicker.style.borderLeft = '1px solid #64c7ff66';
    }
    if (this.particleCount) {
      this.particleCount.style.color = '#a8c3d2';
      this.particleCount.style.padding = '.2em .5em';
      this.particleCount.style.background = '#02070bc4';
    }
    if (this.latticeReadout) {
      this.latticeReadout.style.color = '#cfe7f5';
      this.latticeReadout.style.left = 'auto';
      this.latticeReadout.style.right = '3%';
      this.latticeReadout.style.maxWidth = 'min(42vw, 560px)';
      this.latticeReadout.style.whiteSpace = 'normal';
      this.latticeReadout.style.textAlign = 'right';
      this.latticeReadout.style.lineHeight = '1.35';
      this.latticeReadout.style.padding = '.32em .58em';
      this.latticeReadout.style.background = 'linear-gradient(90deg,#02070b00,#02070bf0)';
      this.latticeReadout.style.borderRight = '1px solid #64c7ff88';
    }
    if (this.latticeMetrics) {
      this.latticeMetrics.style.color = '#a9c6d6';
      this.latticeMetrics.style.font = "400 clamp(8px, 0.62vw, 12px)/1.5 'IBM Plex Mono', monospace";
      this.latticeMetrics.style.letterSpacing = '0.13em';
      this.latticeMetrics.style.left = 'auto';
      this.latticeMetrics.style.right = '3%';
      this.latticeMetrics.style.maxWidth = 'min(42vw, 560px)';
      this.latticeMetrics.style.whiteSpace = 'nowrap';
      this.latticeMetrics.style.textAlign = 'right';
      this.latticeMetrics.style.padding = '.24em .58em';
      this.latticeMetrics.style.background = 'linear-gradient(90deg,#02070b00,#02070be0)';
      this.latticeMetrics.style.borderRight = '1px solid #64c7ff55';
    }
    if (this.simulationStatus) {
      this.simulationStatus.style.color = '#e7f3ff';
      this.simulationStatus.style.textAlign = 'center';
      this.simulationStatus.style.transform = 'translateX(-50%)';
      this.simulationStatus.style.letterSpacing = '0.28em';
      this.simulationStatus.style.padding = '.28em .7em';
      this.simulationStatus.style.background = '#02070bd9';
      this.simulationStatus.style.borderLeft = '1px solid #64c7ff66';
      this.simulationStatus.style.borderRight = '1px solid #64c7ff66';
    }
    if (this.spiralEquation) {
      this.spiralEquation.style.position = 'absolute';
      this.spiralEquation.style.width = 'min(38vw, 620px)';
      this.spiralEquation.style.maxWidth = 'min(38vw, 620px)';
      this.spiralEquation.style.whiteSpace = 'nowrap';
      this.spiralEquation.style.color = '#d8eef6';
      this.spiralEquation.style.opacity = '0';
      this.spiralEquation.style.padding = '.38em .62em';
      this.spiralEquation.style.background = 'linear-gradient(90deg,#02070bf2,#02070b88)';
      this.spiralEquation.style.borderLeft = '1px solid #64c7ffaa';
    }
    this.buildOrbitalGauge();
  }

  private buildOrbitalGauge(): void {
    const svgNs = 'http://www.w3.org/2000/svg';
    const wrapper = document.createElement('div');
    wrapper.className = 'data-label s02-orbital-gauge';
    wrapper.style.position = 'absolute';
    wrapper.style.left = 'auto';
    wrapper.style.right = '3.2%';
    wrapper.style.top = '55%';
    wrapper.style.width = 'clamp(130px, 12vw, 190px)';
    wrapper.style.padding = '.5em .62em .48em';
    wrapper.style.background = 'linear-gradient(160deg, #040b10f2, #040b10aa)';
    wrapper.style.borderLeft = '1px solid #64c7ff88';
    wrapper.style.borderTop = '1px solid #64c7ff44';
    wrapper.style.color = '#9fb7c6';
    wrapper.style.font = "400 clamp(7px, 0.52vw, 10px)/1.45 'IBM Plex Mono', monospace";
    wrapper.style.letterSpacing = '0.12em';
    wrapper.style.textTransform = 'uppercase';
    wrapper.style.textShadow = '0 1px 10px #02050a';
    wrapper.style.whiteSpace = 'nowrap';
    wrapper.style.opacity = '0';
    const title = document.createElement('div');
    title.textContent = 'ORBITAL BANDS / LIVE';
    title.style.color = '#c8dcdf';
    title.style.paddingBottom = '.22em';
    title.style.marginBottom = '.3em';
    title.style.borderBottom = '1px solid #64c7ff33';
    title.style.letterSpacing = '0.14em';
    const svg = document.createElementNS(svgNs, 'svg');
    svg.setAttribute('viewBox', '0 0 220 220');
    svg.setAttribute('width', '100%');
    svg.setAttribute('aria-hidden', 'true');
    svg.style.display = 'block';
    svg.style.overflow = 'visible';
    const cx = 104;
    const cy = 104;
    const radii = [24, 42, 60, 78];
    const colors = ['#64c7ff', '#7fb2ff', '#9a9dff', '#c08cff'];
    const polar = (radius: number, angle: number): [number, number] => [
      cx + Math.cos(angle) * radius,
      cy - Math.sin(angle) * radius,
    ];
    const arcPath = (radius: number, span: number) => {
      const [sx, sy] = polar(radius, 0);
      const [ex, ey] = polar(radius, span);
      return `M ${sx.toFixed(2)} ${sy.toFixed(2)} A ${radius} ${radius} 0 ${span > Math.PI ? 1 : 0} 0 ${ex.toFixed(2)} ${ey.toFixed(2)}`;
    };
    const outerRing = document.createElementNS(svgNs, 'circle');
    outerRing.setAttribute('cx', String(cx));
    outerRing.setAttribute('cy', String(cy));
    outerRing.setAttribute('r', '88');
    outerRing.setAttribute('fill', 'none');
    outerRing.setAttribute('stroke', '#64c7ff');
    outerRing.setAttribute('stroke-opacity', '0.14');
    outerRing.setAttribute('stroke-dasharray', '1 7');
    svg.append(outerRing);
    ORBITAL_BANDS.forEach((band, index) => {
      const radius = radii[index];
      const color = colors[index];
      const ring = document.createElementNS(svgNs, 'circle');
      ring.setAttribute('cx', String(cx));
      ring.setAttribute('cy', String(cy));
      ring.setAttribute('r', String(radius));
      ring.setAttribute('fill', 'none');
      ring.setAttribute('stroke', color);
      ring.setAttribute('stroke-opacity', '0.24');
      ring.setAttribute('stroke-width', '1');
      ring.setAttribute('stroke-dasharray', '2 6');
      svg.append(ring);
      const group = document.createElementNS(svgNs, 'g');
      const arc = document.createElementNS(svgNs, 'path');
      arc.setAttribute('d', arcPath(radius, band.span));
      arc.setAttribute('fill', 'none');
      arc.setAttribute('stroke', color);
      arc.setAttribute('stroke-opacity', '0.82');
      arc.setAttribute('stroke-width', '1.8');
      arc.setAttribute('stroke-linecap', 'round');
      const [markerX, markerY] = polar(radius, 0);
      const marker = document.createElementNS(svgNs, 'circle');
      marker.setAttribute('cx', markerX.toFixed(2));
      marker.setAttribute('cy', markerY.toFixed(2));
      marker.setAttribute('r', '2.4');
      marker.setAttribute('fill', color);
      const tick = document.createElementNS(svgNs, 'line');
      tick.setAttribute('x1', (cx + radius - 4).toFixed(2));
      tick.setAttribute('y1', String(cy));
      tick.setAttribute('x2', (cx + radius + 4).toFixed(2));
      tick.setAttribute('y2', String(cy));
      tick.setAttribute('stroke', color);
      tick.setAttribute('stroke-opacity', '0.6');
      group.append(arc, tick, marker);
      svg.append(group);
      this.orbitalGaugeGroups.push(group);
      const label = document.createElementNS(svgNs, 'text');
      label.setAttribute('x', (cx + radius + 5).toFixed(1));
      label.setAttribute('y', (cy + 3).toFixed(1));
      label.setAttribute('fill', color);
      label.setAttribute('fill-opacity', '0.7');
      label.setAttribute('font-family', "'IBM Plex Mono', monospace");
      label.setAttribute('font-size', '7.5');
      label.textContent = band.radius.toFixed(2);
      svg.append(label);
    });
    const crossX = document.createElementNS(svgNs, 'line');
    crossX.setAttribute('x1', String(cx - 4));
    crossX.setAttribute('y1', String(cy));
    crossX.setAttribute('x2', String(cx + 4));
    crossX.setAttribute('y2', String(cy));
    crossX.setAttribute('stroke', '#9fb7c6');
    crossX.setAttribute('stroke-opacity', '0.55');
    const crossY = document.createElementNS(svgNs, 'line');
    crossY.setAttribute('x1', String(cx));
    crossY.setAttribute('y1', String(cy - 4));
    crossY.setAttribute('x2', String(cx));
    crossY.setAttribute('y2', String(cy + 4));
    crossY.setAttribute('stroke', '#9fb7c6');
    crossY.setAttribute('stroke-opacity', '0.55');
    const core = document.createElementNS(svgNs, 'circle');
    core.setAttribute('cx', String(cx));
    core.setAttribute('cy', String(cy));
    core.setAttribute('r', '1.4');
    core.setAttribute('fill', '#c8dcdf');
    svg.append(crossX, crossY, core);
    const foot = document.createElement('div');
    foot.textContent = `BANDS ${String(ORBITAL_BANDS.length).padStart(2, '0')} · SAT ${String(SATELLITE_COUNT).padStart(2, '0')} · Ωp ${PATTERN_SPEED.toFixed(3)}`;
    foot.style.color = '#88a9bd';
    foot.style.marginTop = '.3em';
    foot.style.fontSize = 'clamp(6.5px, 0.46vw, 9px)';
    foot.style.letterSpacing = '0.04em';
    const phase = document.createElement('div');
    phase.textContent = 'φ 000° · 000° · 000° · 000°';
    phase.style.color = '#64c7ff';
    phase.style.fontSize = 'clamp(5px, 0.38vw, 7.5px)';
    phase.style.letterSpacing = '0.04em';
    wrapper.append(title, svg, foot, phase);
    this.overlay.append(wrapper);
    this.orbitalGauge = wrapper;
    this.orbitalGaugePhase = phase;
  }

  enter(t: number): void {
    this.update(t, this.ctx);
  }

  override resize(width: number, height: number): void {
    super.resize(width, height);
    const pixelRatio = this.ctx?.pixelRatio ?? 1;
    this.particleMaterial.uniforms.uPixelRatio.value = pixelRatio;
    this.particleMaterial.uniforms.uPointScale.value = height * pixelRatio * 0.5;
    this.satelliteMaterial.uniforms.uPixelRatio.value = pixelRatio;
    this.foregroundMaterial.uniforms.uPixelRatio.value = pixelRatio;
    this.titleResolutionUniform.value.set(width * pixelRatio, height * pixelRatio);
    const aspect = width / Math.max(1, height);
    this.titleGroup.scale.setScalar(Math.min(1, aspect / 1.78));
  }

  private async waitForText(text: Text): Promise<void> {
    await document.fonts.ready;
    if (this.isDisposed) return;
    text.sync();
    await new Promise<void>((resolve, reject) => {
      const started = performance.now();
      const check = () => {
        if (this.isDisposed) return resolve();
        if (((text.geometry as THREE.InstancedBufferGeometry | undefined)?.instanceCount ?? 0) > 0) return resolve();
        if (performance.now() - started > 10000) return reject(new Error('Troika SDF text geometry did not initialize'));
        requestAnimationFrame(check);
      };
      check();
    });
  }

  private setTextOpacity(text: Text, opacity: number): void {
    const materials = Array.isArray(text.material) ? text.material : [text.material];
    materials.forEach((material: THREE.Material) => { material.opacity = opacity; });
  }

  private initGpuCompute(renderer: THREE.WebGLRenderer): void {
    this.orbitTexture = new THREE.DataTexture(this.orbitData, 512, 512, THREE.RGBAFormat, THREE.FloatType);
    this.orbitTexture.minFilter = THREE.NearestFilter;
    this.orbitTexture.magFilter = THREE.NearestFilter;
    this.orbitTexture.generateMipmaps = false;
    this.orbitTexture.needsUpdate = true;
    this.addDisposer(() => this.orbitTexture.dispose());
    this.gpuCompute = new GPUComputationRenderer(512, 512, renderer);
    this.positionVariable = this.gpuCompute.addVariable('texturePosition', particlePositionCompute, this.orbitTexture);
    this.gpuCompute.setVariableDependencies(this.positionVariable, []);
    const error = this.gpuCompute.init();
    if (error) throw new Error(`S02 GPGPU initialization failed: ${error}`);
    this.positionVariable.material.uniforms.uOrbit = { value: this.orbitTexture };
    this.positionVariable.material.uniforms.uTime = { value: 0 };
    this.positionVariable.material.uniforms.uAssembly = { value: 0 };
    this.particleMaterial.uniforms.uPositions.value = this.gpuCompute.getCurrentRenderTarget(this.positionVariable).texture;
    this.addDisposer(() => this.gpuCompute.dispose());
  }

  private buildGalaxy(): void {
    const random = mulberry32(0x57A2E);
    const positions = new Float32Array(PARTICLE_COUNT * 3);
    const orbits = new Float32Array(PARTICLE_COUNT * 4);
    const styles = new Float32Array(PARTICLE_COUNT * 3);
    const references = new Float32Array(PARTICLE_COUNT * 2);
    const radialScale = 1.72;
    const maximumRadius = 7.25;
    const truncation = 1 - Math.exp(-(maximumRadius - SPIRAL_ORIGIN) / radialScale);

    for (let i = 0; i < PARTICLE_COUNT; i++) {
      const sample = random();
      const radius = SPIRAL_ORIGIN - radialScale * Math.log(1 - sample * truncation);
      const arm = i % ARM_COUNT;
      const scatter = (random() + random() + random() - 1.5) * 0.29;
      const spiralAngle = Math.log(radius / SPIRAL_ORIGIN) / Math.tan(SPIRAL_PITCH);
      const angle = spiralAngle + arm * TAU / ARM_COUNT + scatter;
      const verticalScale = 0.11 * (0.34 + 0.66 * Math.exp(-radius / 3.2));
      const vertical = (random() + random() + random() - 1.5) * verticalScale;
      const orbitIndex = i * 4;
      orbits[orbitIndex] = radius;
      orbits[orbitIndex + 1] = angle;
      orbits[orbitIndex + 2] = vertical;
      orbits[orbitIndex + 3] = random();

      const styleIndex = i * 3;
      styles[styleIndex] = 0.014 + Math.pow(random(), 5) * 0.052;
      styles[styleIndex + 1] = 0.10 + Math.pow(random(), 2.1) * 0.62;
      styles[styleIndex + 2] = random();
      references[i * 2] = (i % 512 + 0.5) / 512;
      references[i * 2 + 1] = (Math.floor(i / 512) + 0.5) / 512;
    }
    this.orbitData = orbits;

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('aOrbit', new THREE.BufferAttribute(orbits, 4));
    geometry.setAttribute('aStyle', new THREE.BufferAttribute(styles, 3));
    geometry.setAttribute('reference', new THREE.BufferAttribute(references, 2));
    geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 9);

    this.particleMaterial = new THREE.ShaderMaterial({
      vertexShader: particleVertex,
      fragmentShader: particleFragment,
      uniforms: {
        uTime: { value: 0 },
        uAssembly: { value: 0 },
        uPositions: { value: null },
        uPixelRatio: { value: 1 },
        uPointScale: { value: 540 },
        uOpacity: { value: 0 },
        uBeat: { value: 0 },
        uWaveEnergy: { value: 0 },
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.AdditiveBlending,
    });
    this.galaxy = new THREE.Points(geometry, this.particleMaterial);
    this.galaxy.frustumCulled = false;
    this.galaxy.renderOrder = 2;
    this.root.add(this.galaxy);

    this.guideMaterial = new THREE.LineBasicMaterial({
      color: '#719abb',
      transparent: true,
      opacity: 0,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.armGuides = new THREE.Group();
    for (let arm = 0; arm < ARM_COUNT; arm++) {
      const points: THREE.Vector3[] = [];
      for (let step = 0; step <= 320; step++) {
        const radius = mix(SPIRAL_ORIGIN, maximumRadius, step / 320);
        const angle = Math.log(radius / SPIRAL_ORIGIN) / Math.tan(SPIRAL_PITCH) + arm * TAU / ARM_COUNT;
        points.push(new THREE.Vector3(Math.cos(angle) * radius, 0.012, Math.sin(angle) * radius));
      }
      const guide = new THREE.Line(new THREE.BufferGeometry().setFromPoints(points), this.guideMaterial);
      guide.renderOrder = 1;
      this.armGuides.add(guide);
    }
    this.root.add(this.armGuides);
  }

  private buildHalo(): void {
    this.haloMaterial = new THREE.ShaderMaterial({
      vertexShader: haloVertex,
      fragmentShader: haloFragment,
      uniforms: {
        uTime: { value: 0 },
        uAssembly: { value: 0 },
        uOpacity: { value: 0 },
        uWaveEnergy: { value: 0 },
      },
      transparent: true,
      depthWrite: false,
      depthTest: false,
      side: THREE.BackSide,
      blending: THREE.AdditiveBlending,
    });
    const halo = new THREE.Mesh(new THREE.SphereGeometry(8.15, 48, 24), this.haloMaterial);
    halo.frustumCulled = false;
    halo.renderOrder = -1;
    this.root.add(halo);
  }

  private buildOrbitals(): void {
    const bands = ORBITAL_BANDS;
    this.orbitalArcs = new THREE.Group();
    this.orbitalMaterial = new THREE.LineDashedMaterial({
      color: '#ffffff',
      vertexColors: true,
      transparent: true,
      opacity: 0,
      dashSize: 0.16,
      gapSize: 0.11,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.orbitalConduitMaterial = new THREE.ShaderMaterial({
      vertexShader: orbitalConduitVertex,
      fragmentShader: orbitalConduitFragment,
      uniforms: {
        uTime: { value: 0 },
        uOpacity: { value: 0 },
        uSequence: { value: 0 },
        uBeat: { value: 0 },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const cyan = new THREE.Color('#64c7ff');
    const violet = new THREE.Color('#a889ff');
    bands.forEach((band, bandIndex) => {
      const segments = 112;
      const points: THREE.Vector3[] = [];
      const colors = new Float32Array((segments + 1) * 3);
      const color = new THREE.Color();
      for (let step = 0; step <= segments; step++) {
        const progress = step / segments;
        const angle = band.phase + progress * band.span;
        points.push(new THREE.Vector3(
          Math.cos(angle) * band.radius,
          -Math.sin(angle) * Math.sin(band.tilt) * band.radius,
          Math.sin(angle) * Math.cos(band.tilt) * band.radius,
        ));
        color.lerpColors(cyan, violet, clamp01(bandIndex / (bands.length - 1) + progress * 0.18));
        color.toArray(colors, step * 3);
      }
      const geometry = new THREE.BufferGeometry().setFromPoints(points);
      geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      const arc = new THREE.Line(geometry, this.orbitalMaterial);
      arc.computeLineDistances();
      arc.renderOrder = 0;
      this.orbitalArcs.add(arc);

      const curve = new THREE.CatmullRomCurve3(points);
      const tube = new THREE.TubeGeometry(curve, segments, 0.016 + bandIndex * 0.004, 5, false);
      const tubeColors = new Float32Array(tube.getAttribute('position').count * 3);
      const phases = new Float32Array(tube.getAttribute('position').count);
      for (let vertex = 0; vertex < phases.length; vertex++) {
        const progress = tube.getAttribute('uv').getX(vertex);
        color.lerpColors(cyan, violet, clamp01(bandIndex / (bands.length - 1) + progress * 0.18));
        color.toArray(tubeColors, vertex * 3);
        phases[vertex] = bandIndex * 0.173;
      }
      tube.setAttribute('aColor', new THREE.BufferAttribute(tubeColors, 3));
      tube.setAttribute('aPhase', new THREE.BufferAttribute(phases, 1));
      const conduit = new THREE.Mesh(tube, this.orbitalConduitMaterial);
      conduit.renderOrder = 1;
      this.orbitalArcs.add(conduit);
    });
    this.root.add(this.orbitalArcs);

    const orbits = new Float32Array(SATELLITE_COUNT * 4);
    const styles = new Float32Array(SATELLITE_COUNT * 2);
    const colors = new Float32Array(SATELLITE_COUNT * 3);
    const positions = new Float32Array(SATELLITE_COUNT * 3);
    const slotCount = Math.ceil(SATELLITE_COUNT / bands.length);
    for (let i = 0; i < SATELLITE_COUNT; i++) {
      const bandIndex = i % bands.length;
      const slot = Math.floor(i / bands.length);
      const band = bands[bandIndex];
      orbits[i * 4] = band.radius;
      orbits[i * 4 + 1] = band.phase + slot / slotCount * band.span;
      orbits[i * 4 + 2] = band.speed * (0.9 + slot * 0.06);
      orbits[i * 4 + 3] = band.tilt;
      styles[i * 2] = 0.085 + 0.018 * (0.5 + 0.5 * Math.sin(i * 12.9898));
      styles[i * 2 + 1] = 0.68 + 0.30 * (0.5 + 0.5 * Math.cos(i * 7.233));
      const color = new THREE.Color(i % 6 === 0 ? '#ffd39a' : bandIndex % 2 === 0 ? '#73cfff' : '#b88cff');
      color.toArray(colors, i * 3);
    }
    this.satelliteOrbits = orbits;
    this.satelliteStyles = styles;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('aOrbit', new THREE.BufferAttribute(orbits, 4));
    geometry.setAttribute('aStyle', new THREE.BufferAttribute(styles, 2));
    geometry.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
    geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 8);
    this.satelliteMaterial = new THREE.ShaderMaterial({
      vertexShader: satelliteVertex,
      fragmentShader: satelliteFragment,
      uniforms: {
        uTime: { value: 0 },
        uPixelRatio: { value: 1 },
        uOpacity: { value: 0 },
        uBeat: { value: 0 },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const satellites = new THREE.Points(geometry, this.satelliteMaterial);
    satellites.frustumCulled = false;
    satellites.renderOrder = 1;
    this.orbitalArcs.add(satellites);

    const bodyMaterial = new THREE.MeshBasicMaterial({
      color: '#ffffff',
      transparent: true,
      opacity: 0,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.satelliteBodies = new THREE.InstancedMesh(
      new THREE.IcosahedronGeometry(1, 0),
      bodyMaterial,
      SATELLITE_COUNT,
    );
    this.satelliteBodies.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.satelliteBodies.frustumCulled = false;
    this.satelliteBodies.renderOrder = 2;
    for (let i = 0; i < SATELLITE_COUNT; i++) {
      const color = new THREE.Color();
      color.fromArray(colors, i * 3);
      this.satelliteBodies.setColorAt(i, color);
    }
    this.satelliteBodies.instanceColor!.needsUpdate = true;
    this.orbitalArcs.add(this.satelliteBodies);
  }

  private buildLattice(): void {
    this.latticeMaterial = new THREE.ShaderMaterial({
      vertexShader: latticeVertex,
      fragmentShader: latticeFragment,
      uniforms: {
        uCameraPosition: { value: new THREE.Vector3() },
        uCameraWorld: { value: new THREE.Matrix4() },
        uInverseProjection: { value: new THREE.Matrix4() },
        uViewProjection: { value: new THREE.Matrix4() },
        uTime: { value: 0 },
        uOpacity: { value: 0 },
        uFogDensity: { value: 0.044 },
        uSequence: { value: 0 },
      },
      depthTest: true,
      depthWrite: true,
    });
    const lattice = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.latticeMaterial);
    lattice.frustumCulled = false;
    lattice.renderOrder = -10;
    this.root.add(lattice);
  }

  private buildCoreGlow(): void {
    const texture = this.canvasTexture(128, 128, context => {
      const gradient = context.createRadialGradient(64, 64, 0, 64, 64, 64);
      gradient.addColorStop(0, 'rgba(255,248,220,1)');
      gradient.addColorStop(0.08, 'rgba(255,221,158,.9)');
      gradient.addColorStop(0.28, 'rgba(122,176,255,.24)');
      gradient.addColorStop(1, 'rgba(40,90,180,0)');
      context.fillStyle = gradient;
      context.fillRect(0, 0, 128, 128);
    });
    this.coreMaterial = new THREE.SpriteMaterial({
      map: texture,
      color: '#fff3d6',
      transparent: true,
      opacity: 0,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.coreGlow = new THREE.Sprite(this.coreMaterial);
    this.coreGlow.scale.setScalar(2.4);
    this.coreGlow.renderOrder = 1;
    this.root.add(this.coreGlow);

    const flareTexture = this.canvasTexture(256, 256, context => {
      context.clearRect(0, 0, 256, 256);
      context.globalCompositeOperation = 'lighter';
      const streak = (angle: number, width: number, alpha: number) => {
        context.save();
        context.translate(128, 128);
        context.rotate(angle);
        const gradient = context.createLinearGradient(-128, 0, 128, 0);
        gradient.addColorStop(0, 'rgba(105,178,255,0)');
        gradient.addColorStop(0.42, `rgba(125,196,255,${alpha * 0.12})`);
        gradient.addColorStop(0.5, `rgba(238,249,255,${alpha})`);
        gradient.addColorStop(0.58, `rgba(125,196,255,${alpha * 0.12})`);
        gradient.addColorStop(1, 'rgba(105,178,255,0)');
        context.fillStyle = gradient;
        context.fillRect(-128, -width * 0.5, 256, width);
        context.restore();
      };
      streak(0, 2, 0.92);
      streak(Math.PI * 0.5, 1.5, 0.68);
      streak(Math.PI * 0.25, 1, 0.24);
      streak(-Math.PI * 0.25, 1, 0.24);
      const center = context.createRadialGradient(128, 128, 0, 128, 128, 22);
      center.addColorStop(0, 'rgba(255,252,235,1)');
      center.addColorStop(0.18, 'rgba(178,220,255,.72)');
      center.addColorStop(1, 'rgba(105,178,255,0)');
      context.fillStyle = center;
      context.fillRect(106, 106, 44, 44);
    });
    this.coreFlareMaterial = new THREE.SpriteMaterial({
      map: flareTexture,
      color: '#d7ebff',
      transparent: true,
      opacity: 0,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    });
    this.coreFlare = new THREE.Sprite(this.coreFlareMaterial);
    this.coreFlare.scale.setScalar(5.2);
    this.coreFlare.renderOrder = 1;
    this.root.add(this.coreFlare);
  }

  private buildTitle(): void {
    this.titleGroup.position.set(0, 0, -6);
    this.camera.add(this.titleGroup);

    this.backdropMaterial = new THREE.ShaderMaterial({
      vertexShader: backdropVertex,
      fragmentShader: backdropFragment,
      uniforms: { uOpacity: { value: 0 } },
      transparent: true,
      depthTest: false,
      depthWrite: false,
    });
    const backdrop = new THREE.Mesh(new THREE.PlaneGeometry(11, 4.8), this.backdropMaterial);
    backdrop.position.set(0, 0, -6.08);
    backdrop.renderOrder = 4;
    backdrop.frustumCulled = false;
    this.camera.add(backdrop);

    const mainMaterial = this.makeTitleMaterial('#edf6ff');
    const ghostMaterialA = this.makeTitleMaterial('#55c8ff');
    const ghostMaterialB = this.makeTitleMaterial('#b88cff');
    this.titleMain = this.makeTitleText(mainMaterial, 1, true);
    this.titleGhostA = this.makeTitleText(ghostMaterialA, 0.55, false);
    this.titleGhostB = this.makeTitleText(ghostMaterialB, 0.55, false);
    this.titleMain.colorRanges = { 6: 0x9bcfff, 13: 0xedf6ff };
    this.titleMain.sync();
    this.titleGhostA.position.z = -0.025;
    this.titleGhostB.position.z = -0.05;
    this.titleGroup.visible = false;
  }

  private makeTitleMaterial(color: string): THREE.MeshBasicMaterial {
    const material = new THREE.MeshBasicMaterial({
      color,
      transparent: true,
      opacity: 0,
      depthTest: false,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    });
    material.onBeforeCompile = shader => {
      shader.uniforms.uTitleReveal = this.titleRevealUniform;
      shader.uniforms.uTitleTime = this.titleTimeUniform;
      shader.uniforms.uTitlePulse = this.titlePulseUniform;
      shader.uniforms.uTitleHold = this.titleHoldUniform;
      shader.uniforms.uTitleEcho = this.titleEchoUniform;
      shader.uniforms.uTitleResolution = this.titleResolutionUniform;
      shader.fragmentShader = `
        uniform float uTitleReveal;
        uniform float uTitleTime;
        uniform float uTitlePulse;
        uniform float uTitleHold;
        uniform float uTitleEcho;
        uniform vec2 uTitleResolution;
      ` + shader.fragmentShader;
      const marker = '#include <dithering_fragment>';
      const reveal = `
        float titleScreenX = gl_FragCoord.x / uTitleResolution.x;
        float titleBand = sin(gl_FragCoord.y * 0.22 + uTitleTime * 13.0) * 0.008 * (1.0 - uTitleReveal);
        if (titleScreenX > uTitleReveal + titleBand) discard;
        float titleScan = exp(-abs(titleScreenX - uTitleReveal) * 95.0);
        float titleFringe = exp(-abs(titleScreenX - uTitleReveal - 0.006) * 120.0);
        float glintX = mix(-0.08, 1.08, smoothstep(0.58, 0.98, uTitleReveal));
        float glintEnvelope = smoothstep(0.55, 0.72, uTitleReveal) * (1.0 - smoothstep(0.94, 1.0, uTitleReveal));
        float titleGlint = exp(-abs(titleScreenX - glintX) * 115.0) * glintEnvelope;
        float titleChroma = exp(-abs(titleScreenX - glintX - 0.004) * 120.0) * glintEnvelope;
        float titleScanline = pow(0.5 + 0.5 * sin(gl_FragCoord.y * 1.7 - uTitleTime * 18.0), 18.0)
          * (1.0 - uTitleReveal) * 0.018;
        gl_FragColor.rgb += vec3(0.22, 0.58, 1.0) * titleScan * (1.0 - uTitleReveal) * 1.8;
        gl_FragColor.rgb += vec3(0.72, 0.24, 1.0) * titleFringe * (1.0 - uTitleReveal) * 1.1;
        gl_FragColor.rgb += vec3(0.82, 0.95, 1.0) * titleGlint * 1.25;
        gl_FragColor.rgb += vec3(0.18, 0.52, 1.0) * titleChroma * 0.7;
        gl_FragColor.rgb += vec3(0.35, 0.72, 1.0) * titleScanline;
        // Held-title evolution: a slow resolve sweep, chromatic echo and scan tears.
        float titleSettle = smoothstep(0.995, 1.0, uTitleReveal);
        float titleSweep = fract(uTitleHold * 0.115 + 0.18);
        float sweepBand = exp(-abs(titleScreenX - titleSweep) * 18.0);
        float sweepEcho = exp(-abs(titleScreenX - titleSweep + 0.014) * 40.0);
        float sweepRows = 0.78 + 0.22 * sin(gl_FragCoord.y * 0.31 + uTitleTime * 4.6);
        float resolveBand = exp(-abs(titleScreenX - titleSweep) * 12.0);
        gl_FragColor.rgb += vec3(0.22, 0.66, 1.0) * sweepBand * titleSettle * 0.34 * sweepRows;
        gl_FragColor.rgb += vec3(0.94, 0.26, 0.64) * sweepEcho * titleSettle * (0.12 + uTitleEcho * 0.6);
        gl_FragColor.rgb += vec3(0.16, 0.55, 1.0) * resolveBand * titleSettle * 0.09;
        gl_FragColor.rgb *= (1.0 + resolveBand * titleSettle * 0.12)
          * (0.87 + 0.13 * smoothstep(0.02, 0.34, abs(titleScreenX - titleSweep)) * titleSettle);
        float tearSlice = fract(gl_FragCoord.y * 0.021 + uTitleTime * 0.29);
        if (titleSettle > 0.5 && uTitleEcho > 0.03 && tearSlice > 0.5 - uTitleEcho * 0.22 && tearSlice < 0.5) discard;
        gl_FragColor.rgb *= 1.0 + uTitlePulse * 0.48;
        ${marker}
      `;
      shader.fragmentShader = shader.fragmentShader.includes(marker)
        ? shader.fragmentShader.replace(marker, reveal)
        : shader.fragmentShader + reveal;
    };
    material.customProgramCacheKey = () => 's02-title-sdf-reveal-v4';
    this.titleBaseMaterials.push(material);
    return material;
  }

  private makeTitleText(material: THREE.MeshBasicMaterial, fillOpacity: number, outlined: boolean): Text {
    const text = new Text();
    text.text = TITLE;
    text.font = monoFontUrl;
    text.fontSize = 0.72;
    text.fontWeight = '500';
    text.letterSpacing = 0.012;
    text.anchorX = 'center';
    text.anchorY = 'middle';
    text.direction = 'ltr';
    text.textAlign = 'center';
    text.whiteSpace = 'nowrap';
    text.overflowWrap = 'break-word';
    text.maxWidth = 8.4;
    text.sdfGlyphSize = 128;
    text.gpuAccelerateSDF = true;
    text.fillOpacity = fillOpacity;
    text.outlineWidth = outlined ? 0.009 : 0;
    text.outlineColor = 0x6ab6ff;
    text.outlineOpacity = outlined ? 0.5 : 0;
    text.outlineBlur = outlined ? 0.012 : 0;
    text.material = material;
    const mesh = text as unknown as THREE.Mesh;
    mesh.renderOrder = 10;
    mesh.frustumCulled = false;
    this.titleGroup.add(mesh);
    text.sync();
    return text;
  }

  private buildTransitionRing(): void {
    const points = Array.from({ length: 160 }, (_, index) => {
      const angle = index / 160 * TAU;
      return new THREE.Vector3(Math.cos(angle), Math.sin(angle), 0);
    });
    this.transitionRingMaterial = new THREE.LineBasicMaterial({
      color: '#e9f4ff',
      transparent: true,
      opacity: 0,
      depthTest: false,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.transitionRing = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(points), this.transitionRingMaterial);
    this.transitionRing.position.set(0, 0, -6.24);
    this.transitionRing.renderOrder = 12;
    this.transitionRing.visible = false;
    this.camera.add(this.transitionRing);
  }

  private buildForeground(): void {
    const random = mulberry32(0x57A31);
    const seeds = new Float32Array(FOREGROUND_COUNT * 4);
    for (let i = 0; i < FOREGROUND_COUNT; i++) {
      seeds[i * 4] = random();
      seeds[i * 4 + 1] = random();
      seeds[i * 4 + 2] = random();
      seeds[i * 4 + 3] = random();
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(FOREGROUND_COUNT * 3), 3));
    geometry.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 4));
    this.foregroundMaterial = new THREE.ShaderMaterial({
      vertexShader: foregroundVertex,
      fragmentShader: foregroundFragment,
      uniforms: {
        uTime: { value: 0 },
        uPixelRatio: { value: 1 },
        uOpacity: { value: 0 },
        uDive: { value: 0 },
      },
      transparent: true,
      depthWrite: false,
      depthTest: false,
      blending: THREE.AdditiveBlending,
    });
    const foreground = new THREE.Points(geometry, this.foregroundMaterial);
    foreground.frustumCulled = false;
    foreground.renderOrder = 6;
    this.camera.add(foreground);
  }

  override update(t: number, ctx: SceneContext): void {
    const section = ctx.cues.sections.find(cue => cue.id === this.id)!;
    const worldLine = ctx.cues.lyrics.find(cue => cue.line === 7)!;
    const simulationLine = ctx.cues.lyrics.find(cue => cue.line === 8)!;
    const simulation = simulationLine.keywords.find(keyword => keyword.text.toUpperCase() === 'SIMULATION')!;
    const simulationEnd = Math.max(simulation.start + 0.001, simulation.end);
    const localTime = Math.max(0, t - section.start);
    const assembly = smooth(section.start, worldLine.start + 0.48, t) * 1.16;
    const titleReveal = smooth(simulation.start, simulationEnd, t);
    const latticeReveal = 0.14 + 0.86 * smooth(worldLine.start, simulation.start, t);
    const outro = smooth(section.end - 0.72, section.end, t);
    const dive = smooth(worldLine.start, simulation.start, t);
    const drift = smooth(simulationEnd, section.end, t);
    const motion = ctx.reducedMotion ? 0.22 : 1;
    const pulseScale = ctx.reducedMotion ? 0.3 : 1;
    const motionTime = localTime * motion;
    const beat = Math.exp(-ctx.audio.beatPhase * 11) * pulseScale;
    const ignitionPulse = Math.exp(-Math.pow((t - worldLine.start - 0.28) / 0.26, 2)) * pulseScale;
    const lockPulse = Math.exp(-Math.pow((t - simulation.start - 0.06) / 0.24, 2)) * pulseScale;
    const eventPulse = Math.max(ignitionPulse, lockPulse);
    const waveEnergy = smooth(section.start, worldLine.start + 0.55, t) * (0.52 + 0.48 * dive);

    const diveTravel = ctx.reducedMotion ? 0.42 : 1;
    const holdTime = Math.max(0, t - simulationEnd);
    const holdMotion = smooth(simulationEnd - 0.2, simulationEnd + 1.4, t) * (1 - outro);
    const orbit = (localTime * 0.075 + dive * 0.46) * motion
      + Math.sin(holdTime * 0.17 + 0.25) * 0.16 * holdMotion * motion
      + holdTime * 0.013 * holdMotion * motion;
    const radius = 12.8 - (5.85 * dive + 1.05 * drift) * diveTravel
      - 0.08 * Math.sin(motionTime * 0.34)
      + (Math.sin(localTime * 0.21 + 0.6) * 0.44 + Math.sin(holdTime * 0.19 + 2.1) * 0.28) * holdMotion * motion
      - 0.8 * smooth(0, 13.5, holdTime) * holdMotion * motion;
    const height = 7.55 - 6.35 * dive * diveTravel + 0.1 * Math.sin(motionTime * 0.38)
      + (Math.sin(holdTime * 0.27 + 0.4) * 0.42 + Math.sin(holdTime * 0.115 + 0.6) * 0.2) * holdMotion * motion;
    const lateral = (0.42 * dive + 0.12 * drift) * Math.sin(orbit * 1.7 + 0.35) * diveTravel
      + (Math.sin(holdTime * 0.19 + 1.2) * 0.6 + holdTime * 0.01) * holdMotion * motion;
    this.camera.position.set(
      Math.sin(orbit) * radius + Math.cos(orbit) * lateral,
      height,
      Math.cos(orbit) * radius - Math.sin(orbit) * lateral,
    );
    this.cameraTarget.set(
      0.16 * dive * Math.sin(orbit * 1.3) + Math.sin(holdTime * 0.23 + 1.4) * 0.26 * holdMotion * motion,
      -0.04 - 0.18 * dive + 0.05 * drift + Math.cos(holdTime * 0.2 + 0.8) * 0.1 * holdMotion * motion,
      0,
    );
    this.camera.lookAt(this.cameraTarget);
    const cameraRoll = (
      0.022 * Math.sin(motionTime * 0.38)
      + dive * (0.1 + 0.055 * Math.sin(motionTime * 0.31))
      + eventPulse * 0.025
      + Math.sin(holdTime * 0.23 + 0.6) * 0.018 * holdMotion
      + Math.sin(holdTime * 0.13 + 0.9) * 0.01 * holdMotion
    ) * motion * (1 - outro);
    this.camera.rotateZ(cameraRoll);
    this.camera.updateMatrixWorld(true);

    const latticeUniforms = this.latticeMaterial.uniforms;
    latticeUniforms.uCameraPosition.value.copy(this.camera.position);
    latticeUniforms.uCameraWorld.value.copy(this.camera.matrixWorld);
    latticeUniforms.uInverseProjection.value.copy(this.camera.projectionMatrixInverse);
    latticeUniforms.uViewProjection.value.multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse);
    latticeUniforms.uTime.value = motionTime;
    latticeUniforms.uSequence.value = dive;
    latticeUniforms.uOpacity.value = latticeReveal * (1 - outro * 0.74) * (1 - titleReveal * 0.46);
    const haloPresence = Math.min(1, assembly) * (1 - titleReveal * 0.3) * (1 - outro);
    this.haloMaterial.uniforms.uTime.value = motionTime;
    this.haloMaterial.uniforms.uAssembly.value = assembly;
    this.haloMaterial.uniforms.uOpacity.value = haloPresence;
    this.haloMaterial.uniforms.uWaveEnergy.value = waveEnergy;
    this.depthGrid.update(motionTime, ctx.audio, ctx.reducedMotion);
    this.depthGrid.setOpacity(latticeReveal * (0.12 + dive * 0.18) * (1 - outro));
    this.foregroundMaterial.uniforms.uTime.value = motionTime;
    this.foregroundMaterial.uniforms.uDive.value = dive * diveTravel;
    this.foregroundMaterial.uniforms.uOpacity.value = smooth(0.1, 0.85, assembly)
      * (0.2 + dive * 0.5) * (1 - titleReveal * 0.55) * (1 - outro);

    this.positionVariable.material.uniforms.uTime.value = motionTime;
    this.positionVariable.material.uniforms.uAssembly.value = assembly;
    this.gpuCompute.compute();
    const particleUniforms = this.particleMaterial.uniforms;
    particleUniforms.uPositions.value = this.gpuCompute.getCurrentRenderTarget(this.positionVariable).texture;
    particleUniforms.uTime.value = motionTime;
    particleUniforms.uAssembly.value = assembly;
    particleUniforms.uOpacity.value = (0.92 - titleReveal * 0.46) * (1 - outro * 0.88);
    particleUniforms.uBeat.value = beat;
    particleUniforms.uWaveEnergy.value = waveEnergy;
    this.starField.update(localTime, ctx.audio, ctx.pixelRatio, ctx.reducedMotion);
    this.starField.points.material.uniforms.uOpacity.value = 0.24 * smooth(0, 0.65, assembly) * (1 - outro * 0.9);

    this.armGuides.rotation.y = PATTERN_SPEED * motionTime;
    this.guideMaterial.opacity = 0.14 * assembly * (1 - titleReveal * 0.7) * (1 - outro);
    const orbitalPresence = clamp01(assembly) * (1 - outro);
    this.orbitalArcs.rotation.y = motionTime * 0.13;
    this.orbitalArcs.rotation.x = 0.025 * Math.sin(motionTime * 0.23);
    this.orbitalMaterial.opacity = (0.05 + dive * 0.24 + drift * 0.08)
      * orbitalPresence * (1 - titleReveal * 0.48);
    this.satelliteMaterial.uniforms.uTime.value = motionTime;
    this.satelliteMaterial.uniforms.uOpacity.value = (0.26 + dive * 0.42 + drift * 0.16)
      * orbitalPresence * (1 - titleReveal * 0.42);
    this.satelliteMaterial.uniforms.uBeat.value = beat;
    const conduitUniforms = this.orbitalConduitMaterial.uniforms;
    conduitUniforms.uTime.value = motionTime;
    conduitUniforms.uOpacity.value = (0.38 + dive * 0.36) * orbitalPresence * (1 - titleReveal * 0.52);
    conduitUniforms.uSequence.value = dive;
    conduitUniforms.uBeat.value = beat;
    this.satelliteBodies.material.opacity = (0.24 + dive * 0.52)
      * orbitalPresence * (1 - titleReveal * 0.35);
    for (let i = 0; i < SATELLITE_COUNT; i++) {
      const orbitIndex = i * 4;
      const angle = this.satelliteOrbits[orbitIndex + 1] + motionTime * this.satelliteOrbits[orbitIndex + 2];
      const orbitalRadius = this.satelliteOrbits[orbitIndex];
      const tilt = this.satelliteOrbits[orbitIndex + 3];
      this.satelliteDummy.position.set(
        Math.cos(angle) * orbitalRadius,
        -Math.sin(angle) * Math.sin(tilt) * orbitalRadius,
        Math.sin(angle) * Math.cos(tilt) * orbitalRadius,
      );
      this.satelliteDummy.rotation.set(motionTime * 0.7 + i * 0.91, motionTime * 0.55 + i * 0.63, i * 0.37);
      this.satelliteDummy.scale.setScalar((0.055 + this.satelliteStyles[i * 2] * 0.12) * (1 + beat * 0.35));
      this.satelliteDummy.updateMatrix();
      this.satelliteBodies.setMatrixAt(i, this.satelliteDummy.matrix);
    }
    this.satelliteBodies.instanceMatrix.needsUpdate = true;

    const corePresence = assembly * (1 - titleReveal * 0.50) * (1 - outro);
    const flarePulse = Math.pow(Math.max(0, Math.sin(motionTime * 2.05)), 12);
    this.coreMaterial.opacity = Math.min(1, corePresence * (0.54 + beat * 0.24 + flarePulse * 0.18 + eventPulse * 0.3));
    this.coreGlow.scale.setScalar(2.05 + beat * 0.26 + flarePulse * 0.22 + eventPulse * 0.46 + Math.sin(motionTime * 0.7) * 0.04);
    this.coreFlareMaterial.opacity = Math.min(1, corePresence * (0.06 + beat * 0.32 + flarePulse * 0.36 + eventPulse * 0.44));
    this.coreFlare.scale.setScalar(4.9 + beat * 0.52 + flarePulse * 0.9 + eventPulse * 1.25);
    this.coreFlareMaterial.rotation = -0.32 + 0.09 * Math.sin(motionTime * 0.24);

    const instrumentalTime = Math.max(0, t - simulationEnd);
    const titlePulse = lockPulse * 0.95
      + Math.pow(Math.max(0, Math.sin(instrumentalTime * 3.4 * motion)), 10) * 0.24 * (1 - outro) * pulseScale;
    const titleEcho = ctx.reducedMotion ? 0
      : Math.pow(Math.max(0, Math.sin(instrumentalTime * 1.32 + 0.4)), 14) * (1 - outro);
    const echoBase = ctx.reducedMotion ? 0.05 : (0.07 + 0.07 * Math.sin(instrumentalTime * 0.9 + 0.3)) * (1 - outro);
    const titleDrift = instrumentalTime * motion * (1 - outro);
    this.titleRevealUniform.value = titleReveal;
    this.titleTimeUniform.value = t * motion;
    this.titlePulseUniform.value = titlePulse;
    this.titleHoldUniform.value = instrumentalTime * motion;
    this.titleEchoUniform.value = titleEcho;
    this.titleGroup.visible = t >= simulation.start && outro < 0.999;
    const titlePresence = smooth(0, 0.32, titleReveal) * (1 - outro);
    const ghostOpacity = Math.sin(Math.PI * titleReveal) * 0.56 * (1 - outro) + echoBase * 1.3 + titleEcho * 0.32;
    const chromaticSplit = (0.18 * (1 - titleReveal) + titlePulse * 0.035 + 0.012 + echoBase * 0.30 + titleEcho * 0.06) * motion;
    this.setTextOpacity(this.titleMain, titlePresence);
    this.setTextOpacity(this.titleGhostA, ghostOpacity);
    this.setTextOpacity(this.titleGhostB, ghostOpacity);
    this.titleMain.position.y = 0.025 + 0.016 * Math.sin(instrumentalTime * 0.78 * motion);
    this.titleMain.position.x = titleEcho * 0.025 * Math.sin(t * 37 * motion);
    this.titleMain.scale.setScalar(1 + titlePulse * 0.022 + titleEcho * 0.012 + Math.sin(titleDrift * 0.35 + 0.4) * 0.008);
    this.titleGhostA.position.set(
      -chromaticSplit,
      0.024 * Math.sin(t * 21 * motion) * (1 - titleReveal) + titleEcho * 0.022,
      -0.025,
    );
    this.titleGhostB.position.set(
      chromaticSplit,
      -0.02 * Math.sin(t * 18 * motion) * (1 - titleReveal) - titleEcho * 0.018,
      -0.05,
    );
    this.titleGhostA.scale.setScalar(1 - titlePulse * 0.008 + titleEcho * 0.006);
    this.titleGhostB.scale.setScalar(1 - titlePulse * 0.008 - titleEcho * 0.006);
    this.titleGroup.position.set(
      Math.sin(titleDrift * 0.31 + 0.6) * 0.035,
      Math.sin(titleDrift * 0.23 + 1.7) * 0.032,
      -6.62 - (0.5 + 0.5 * Math.sin(titleDrift * 0.27 + 0.3)) * 0.12,
    );
    this.titleGroup.rotation.z = 0.009 * Math.sin(motionTime * 0.58) * (1 - titleReveal)
      + Math.sin(titleDrift * 0.21 + 0.9) * 0.008;
    this.backdropMaterial.uniforms.uOpacity.value = smooth(simulation.start, simulationEnd + 0.18, t) * (1 - outro);

    this.transitionRing.visible = outro > 0.001;
    this.transitionRing.scale.setScalar(mix(1.35, 0.045, outro));
    this.transitionRingMaterial.opacity = 0.88 * smooth(0, 0.08, outro);

    if (this.kicker) this.kicker.style.opacity = String(0.82 * (1 - titleReveal * 0.55) * (1 - outro));
    if (this.particleCount) this.particleCount.style.opacity = String(0.62 * (1 - titleReveal * 0.62) * (1 - outro));
    if (this.spiralEquation) this.spiralEquation.style.opacity = String(0.72 * (1 - titleReveal * 0.68) * (1 - outro));
    if (this.latticeReadout) this.latticeReadout.style.opacity = String((0.28 + latticeReveal * 0.58) * (1 - outro * 0.82));
    if (this.latticeMetrics) this.latticeMetrics.style.opacity = String((0.2 + latticeReveal * 0.42) * (1 - outro * 0.82));
    if (this.orbitalGauge) {
      const gaugePresence = (0.4 + 0.6 * smooth(section.start, worldLine.start + 0.55, t))
        * (1 - titleReveal * 0.85) * (1 - outro);
      this.orbitalGauge.style.opacity = String(gaugePresence);
    }
    if (this.orbitalGaugeGroups.length === ORBITAL_BANDS.length) {
      const phaseLabels: string[] = [];
      ORBITAL_BANDS.forEach((band, index) => {
        const phaseAngle = band.phase + motionTime * band.speed;
        const degrees = ((phaseAngle * 180 / Math.PI) % 360 + 360) % 360;
        this.orbitalGaugeGroups[index].setAttribute('transform', `rotate(${(-degrees).toFixed(2)} 104 104)`);
        phaseLabels.push(`${String(Math.round(degrees) % 360).padStart(3, '0')}°`);
      });
      const phaseText = `φ ${phaseLabels.join(' · ')}`;
      if (this.orbitalGaugePhase && phaseText !== this.lastGaugePhase) {
        this.orbitalGaugePhase.textContent = phaseText;
        this.lastGaugePhase = phaseText;
      }
    }
    if (this.simulationStatus) {
      this.simulationStatus.style.opacity = String(smooth(simulation.start, simulation.start + 0.14, t) * (1 - outro));
      this.simulationStatus.textContent = titleReveal < 0.999 ? 'SIMULATION / RESOLVING' : 'SIMULATION / STABLE';
    }
  }
}

export const s02: SceneModule = {
  id: 'S02',
  title: 'TITLE',
  create: () => new S02TitleScene(),
};

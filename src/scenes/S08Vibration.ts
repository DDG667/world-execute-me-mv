import * as THREE from 'three';
import { BaseScene } from './BaseScene';
import type { SceneContext, SceneModule } from '../core/types';
import type { LyricCue } from '../timeline/types';
import { clamp, mulberry32, smooth } from '../core/math';
import { DepthGrid, HoloFrame, OrbitalRig } from './DepthKit';

const GRAIN_COUNT = 1_000_000;
const GPU_TARGET_SIZE = 1024;
const PLATE_HALF = 2.12;
const PLATE_X = -0.42;
const TAU = Math.PI * 2;
const J45 = 20.8269;

const CHLADNI_MODES = [
  [2, 3], [3, 4], [2, 5], [3, 5],
  [4, 5], [1, 4], [2, 4], [3, 6],
] as const;

const MODE_FIGURE_RADIUS = 0.34;

// Just-intonance intervals: unison, third, fourth, fifth, sixth, octave.
// One interval is sounded per musical beat, so the oscilloscope follows the phrase.
const MELODY_RATIOS = [
  [1, 1], [5, 4], [4, 3], [3, 2],
  [5, 3], [2, 1], [3, 2], [4, 3],
] as const;

const MELODY_NAMES = [
  'UNISON', 'MAJOR THIRD', 'PERFECT FOURTH', 'PERFECT FIFTH',
  'MAJOR SIXTH', 'OCTAVE', 'PERFECT FIFTH', 'PERFECT FOURTH',
] as const;

// Four eased camera shots span the plate phrase. Their targets keep the plate,
// nodal volume and oscilloscope in frame while the angle changes every phrase.
const CAMERA_SHOTS = [
  { radius: 8.15, height: 6.05, angle: -0.16, x: 0.04, z: 0.10, roll: -0.006 },
  { radius: 7.35, height: 5.10, angle: 0.14, x: -0.10, z: -0.08, roll: 0.004 },
  { radius: 7.65, height: 5.45, angle: -0.23, x: 0.08, z: 0.12, roll: -0.004 },
  { radius: 6.95, height: 4.70, angle: 0.09, x: -0.16, z: -0.04, roll: 0.005 },
] as const;

const grainVertex = /* glsl */`
precision highp float;
precision highp int;

uniform float uTime;
uniform float uClock;
uniform float uPixelRatio;
uniform float uOpacity;
uniform float uSettle;
uniform float uScatterDuration;
uniform float uIsolation;
uniform float uIsolationFocus;
uniform float uAudio;
uniform float uTreble;
uniform float uOnset;
uniform float uMotion;
uniform float uAspect;
uniform float uBeatPhase;
uniform float uHarmonic;
uniform float uStanding;
uniform float uDeparturePulse;
uniform float uContrast;
uniform float uGlint;
uniform float uCurveEra;
uniform sampler2D uSeedTexture;
uniform sampler2D uTargetA;
uniform sampler2D uTargetB;
uniform vec2 uModeA;
uniform vec2 uModeB;
uniform float uModeMix;
uniform float uActiveLimits[6];
uniform float uDepartureTimes[7];

out vec3 vColor;
out float vAlpha;
out float vTrail;
out float vTrailAngle;

uint hashU(uint x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

float rand01(uint x) {
  return float(hashU(x) & 0x00ffffffU) / 16777216.0;
}

vec2 hash2(uint x) {
  return vec2(rand01(x), rand01(x ^ 0x9e3779b9U));
}

vec2 rotate2(vec2 v, float angle) {
  float c = cos(angle);
  float s = sin(angle);
  return vec2(c * v.x - s * v.y, s * v.x + c * v.y);
}

void main() {
  int id = gl_InstanceID;
  uint uid = uint(id);
  vTrail = 0.0;
  vTrailAngle = 0.0;

  if (uIsolation > 0.5) {
    vec4 mv = modelViewMatrix * vec4(0.0, 0.075, 0.0, 1.0);
    gl_Position = projectionMatrix * mv;
    float focus = clamp(uIsolationFocus, 0.0, 1.0);
    float breath = sin(uClock * 0.9) * 0.07 * uMotion;
    gl_PointSize = clamp((6.8 + focus * 5.6 + breath * 6.5) * uPixelRatio, 4.5, 22.0);
    vColor = mix(vec3(1.18, 1.08, 0.88), vec3(1.26, 1.20, 1.12), focus * 0.65);
    vAlpha = uOpacity;
    return;
  }

  uvec2 texel = uvec2(uid % ${GPU_TARGET_SIZE}U, uid / ${GPU_TARGET_SIZE}U);
  vec2 targetUv = (vec2(texel) + 0.5) / ${GPU_TARGET_SIZE}.0;
  vec2 seed = texture(uSeedTexture, targetUv).rg;
  vec2 initial = mix(vec2(-0.94), vec2(0.94), seed);
  vec4 modalA = texture(uTargetA, targetUv);
  vec4 modalB = texture(uTargetB, targetUv);
  vec4 modal = mix(modalA, modalB, uModeMix);
  vec2 target = modal.rg;
  float modalField = modal.b;
  float modalSlope = clamp(modal.a * 0.035, 0.0, 1.0);

  float drift = 0.08 + 0.92 * uSettle;
  vec2 p = mix(initial, target, drift);
  // The baked gradient magnitude and signed field turn a linear texture blend
  // into a curved nodal hand-off without another per-grain Chladni evaluation.
  vec2 nodalNormal = normalize(target + vec2(0.0001));
  vec2 nodalTangent = vec2(-nodalNormal.y, nodalNormal.x);
  float morphArch = sin(uModeMix * 3.141592653589793) * uSettle;
  float morphHand = rand01(uid + 1877U) < 0.5 ? -1.0 : 1.0;
  p += (nodalNormal * modalField * 0.075 + nodalTangent * morphHand * 0.024)
    * morphArch * (0.78 + 0.34 * uContrast);

  float tremorPhase = rand01(uid + 313U) * 6.283185307179586;
  vec2 tremor = vec2(
    sin(uClock * 17.0 + tremorPhase),
    cos(uClock * 15.0 + tremorPhase)
  );
  p += tremor * mix(0.022, 0.0018, uSettle) * uMotion;

  float grainLayer = rand01(uid + 59U);
  float grainHeight = 0.047 + grainLayer * 0.028
    + (grainLayer - 0.5) * 0.018 * (0.35 + 0.65 * uMotion);
  vec3 local = vec3(p.x * 2.12, grainHeight, p.y * 2.12);
  float trail = 0.0;
  vec3 departureVelocity = vec3(0.0);

  int wave = 6;
  for (int i = 5; i >= 0; i--) {
    if (float(id) >= uActiveLimits[i]) {
      wave = i;
    }
  }
  float departure = uDepartureTimes[wave];
  float age = max(0.0, uTime - departure);
  float scatter = clamp(age / uScatterDuration, 0.0, 1.0);
  if (scatter > 0.0) {
    uint trajectorySeed = uid + uint(wave + 1) * 0x85ebca6bU;
    float secondary = step(0.76, rand01(trajectorySeed + 701U));
    float angle = atan(p.y, p.x)
      + (rand01(trajectorySeed + 17U) - 0.5) * mix(0.45, 3.6, rand01(trajectorySeed + 29U));
    vec2 radial = vec2(cos(angle), sin(angle));
    vec2 tangent = vec2(-radial.y, radial.x);

    float speedSeed = rand01(trajectorySeed + 131U);
    float radialSpeed = mix(0.35, 4.6, pow(speedSeed, 2.4));
    radialSpeed *= mix(1.0, mix(-0.55, 0.3, speedSeed), secondary);
    float tangentialSpeed = (rand01(trajectorySeed + 211U) - 0.5) * 5.2;
    float spinDirection = rand01(trajectorySeed + 269U) < 0.5 ? -1.0 : 1.0;
    float spin = spinDirection * mix(0.28, 2.25, pow(rand01(trajectorySeed + 283U), 0.75));
    float lift = mix(-2.2, 5.8, pow(rand01(trajectorySeed + 577U), 1.35));
    float gravity = mix(2.4, 6.0, rand01(trajectorySeed + 619U));

    vec2 radialVelocity = radial * radialSpeed;
    vec2 tangentialVelocity = tangent * tangentialSpeed;
    vec2 launchVelocity = radialVelocity + tangentialVelocity;
    float halfTurn = spin * age * 0.5;
    float vortexSinc = 1.0 - halfTurn * halfTurn / 6.0;
    if (abs(halfTurn) > 0.001) vortexSinc = sin(halfTurn) / halfTurn;
    vec2 vortexTravel = rotate2(launchVelocity, halfTurn) * (age * vortexSinc);
    vec2 curvedVelocity = rotate2(launchVelocity, spin * age);
    local.xz += vortexTravel;
    local.y += lift * age - 0.5 * gravity * age * age;
    departureVelocity = vec3(curvedVelocity.x, lift - gravity * age, curvedVelocity.y);

    float burstGlow = 0.0;
    if (secondary > 0.5) {
      float burstDelay = uScatterDuration * mix(0.22, 0.58, rand01(trajectorySeed + 733U));
      float burstAge = max(0.0, age - burstDelay);
      float burstRamp = burstAge * burstAge / (burstAge + 0.09);
      float burstVelocityBlend = burstAge * (burstAge + 0.18)
        / ((burstAge + 0.09) * (burstAge + 0.09));
      float burstAngle = angle + (rand01(trajectorySeed + 757U) - 0.5) * 3.4;
      vec2 burstRadial = vec2(cos(burstAngle), sin(burstAngle));
      vec2 burstTangent = vec2(-burstRadial.y, burstRadial.x);
      vec2 burstDirection = normalize(
        burstRadial * mix(0.15, 1.55, rand01(trajectorySeed + 769U))
        + burstTangent * mix(-1.8, 1.8, rand01(trajectorySeed + 787U))
      );
      float burstSpeed = mix(1.2, 4.8, pow(rand01(trajectorySeed + 809U), 1.7));
      float burstLift = mix(-2.0, 3.8, rand01(trajectorySeed + 823U));
      float burstGravity = mix(2.6, 5.4, rand01(trajectorySeed + 839U));
      local.xz += burstDirection * (burstSpeed * burstRamp);
      local.y += burstLift * burstRamp - 0.5 * burstGravity * burstAge * burstAge;
      departureVelocity.xz += burstDirection * (burstSpeed * burstVelocityBlend);
      departureVelocity.y += burstLift * burstVelocityBlend - burstGravity * burstAge;
      burstGlow = smoothstep(0.0, 0.08, burstAge)
        * (1.0 - smoothstep(0.08, 0.42, burstAge));
    }

    trail = sin(scatter * 3.141592653589793)
      * (1.0 - smoothstep(0.48, 0.94, scatter)) * uMotion
      * (0.78 + 0.35 * abs(spin) + secondary * 0.55 * burstGlow);
  }

  // A quiet standing-wave/plate coupling: nodes stay pinned while antinodes
  // breathe on the beat and its 2:3 harmonic echoes.
  float plateCoupling = uStanding * uMotion * (1.0 - smoothstep(0.0, 0.55, scatter));
  float modeCoordinate = dot(p, mix(uModeA, uModeB, uModeMix));
  float fundamental = sin(modeCoordinate * 3.141592653589793 - uBeatPhase * 6.283185307179586);
  float secondHarmonic = sin(modeCoordinate * 6.283185307179586 - uBeatPhase * 12.566370614359172);
  float thirdHarmonic = sin(modeCoordinate * 9.42477796076938 - uBeatPhase * 18.84955592153876);
  float plateHeight = modalField * 0.026 + fundamental * 0.006
    + (secondHarmonic * 0.004 + thirdHarmonic * 0.0025) * uHarmonic;
  local.y += plateHeight * plateCoupling * (0.45 + 0.55 * uSettle);
  local.xz += nodalNormal * uDeparturePulse * fundamental * 0.012 * uMotion * (1.0 - scatter);
  local.xz += nodalTangent * uDeparturePulse * secondHarmonic * 0.005 * uMotion * (1.0 - scatter);

  float turbulence = uMotion * (1.0 - smoothstep(0.0, 0.72, scatter))
    * mix(0.25, 1.0, uSettle) * (0.003 + uAudio * 0.009 + uOnset * 0.004);
  local.x += sin(uClock * 11.0 + tremorPhase * 1.7) * turbulence;
  local.z += cos(uClock * 9.0 + tremorPhase * 1.3) * turbulence;
  local.y += sin(uClock * 13.0 + tremorPhase) * turbulence * 0.55;

  vec4 mv = modelViewMatrix * vec4(local, 1.0);
  gl_Position = projectionMatrix * mv;
  float viewDepth = max(1.0, -mv.z);
  float foregroundFade = smoothstep(3.8, 7.8, viewDepth);
  float depthAttenuation = exp(-max(0.0, viewDepth - 7.0) * 0.07);
  vec2 screenPosition = gl_Position.xy / max(gl_Position.w, 0.0001);
  float centerClear = mix(0.28, 1.0, smoothstep(0.04, 0.58, length(screenPosition)));
  // Analytic plate occlusion keeps grains that fall through the surface from
  // glowing over it without adding a full-screen depth prepass.
  float plateExtent = max(abs(local.x), abs(local.z)) / 2.12;
  float belowPlate = 1.0 - smoothstep(-0.035, 0.012, local.y);
  float overPlate = 1.0 - smoothstep(0.985, 1.02, plateExtent);
  float plateOcclusion = belowPlate * overPlate;
  float depthVisibility = foregroundFade * depthAttenuation * centerClear
    * (1.0 - plateOcclusion * 0.94);

  if (trail > 0.001) {
    float departureSpeed = length(departureVelocity);
    float trailLength = clamp(0.16 + departureSpeed * 0.055, 0.2, 0.52);
    vec4 trailClip = projectionMatrix * modelViewMatrix
      * vec4(local - departureVelocity * (trailLength / max(departureSpeed, 0.001)), 1.0);
    vec2 delta = gl_Position.xy / max(gl_Position.w, 0.0001)
      - trailClip.xy / max(trailClip.w, 0.0001);
    vec2 screenDirection = normalize(vec2(delta.x * uAspect, -delta.y) + vec2(0.000001));
    vTrailAngle = atan(screenDirection.y, screenDirection.x);
  }
  vTrail = trail * (1.0 - smoothstep(0.58, 1.0, scatter))
    * depthVisibility * uOpacity;

  float shimmer = pow(max(0.0, sin(
    uClock * uMotion * (8.0 + uTreble * 7.0) + rand01(uid + 1423U) * 6.283185307179586
  )), 22.0);
  float shimmerAmount = shimmer * (0.35 + uMotion * 0.65) * (0.5 + uOnset * 0.5) * uGlint;
  // Grains that sit on a nodal line are slightly larger and more opaque, so
  // the modal figure is carried by accumulated sand rather than only by the
  // plate's own contour glow.
  float nodeMass = (1.0 - smoothstep(0.012, 0.22, abs(modalField)))
    * (0.38 + 0.62 * clamp(uSettle, 0.0, 1.0));
  float deposit = nodeMass * (0.45 + 0.35 * rand01(uid + 571U));
  float grainSize = mix(1.15, 1.95, rand01(uid + 131U))
    * (1.0 + deposit * 0.35) * (1.0 + shimmerAmount * 0.3);
  float depthSize = mix(0.78, 1.08, smoothstep(4.0, 8.0, viewDepth));
  float flightFade = mix(1.0, 0.40, clamp(uCurveEra, 0.0, 1.0) * smoothstep(0.02, 0.5, scatter));
  gl_PointSize = clamp(
    grainSize * (1.0 + trail * 2.4) * depthSize * uPixelRatio * (8.8 / viewDepth)
      * mix(1.0, 0.82, clamp(uCurveEra, 0.0, 1.0) * smoothstep(0.02, 0.5, scatter)),
    1.05 * uPixelRatio,
    4.8 + trail * 9.0
  );

  float palette = rand01(uid + 811U);
  vec3 color = vec3(0.52, 0.455, 0.34);
  color *= 0.72 + 0.55 * rand01(uid + 421U);
  if (palette > 0.968) color = vec3(0.60, 0.19, 0.07);
  else if (palette > 0.92) color = vec3(0.64, 0.50, 0.16);
  else if (palette > 0.86) color = vec3(0.11, 0.28, 0.34);
  float fieldTint = smoothstep(-0.32, 0.32, modalField) * (0.35 + 0.65 * modalSlope);
  color = mix(color, color * vec3(0.72, 1.05, 1.18), fieldTint * 0.30);
  color += deposit * vec3(0.075, 0.062, 0.036);
  color += modalSlope * vec3(0.020, 0.050, 0.052)
    * (0.4 + uHarmonic * 0.6) * uContrast;
  float nodalGlow = (1.0 - smoothstep(0.018, 0.20, abs(modalField)))
    * uStanding * (0.45 + 0.55 * uSettle);
  color += nodalGlow * vec3(0.030, 0.080, 0.086);
  color += uDeparturePulse * vec3(0.032, 0.020, 0.006) * (1.0 - scatter);
  color += shimmerAmount * vec3(0.10, 0.11, 0.08);

  float fade = 1.0 - smoothstep(0.58, 1.0, scatter);
  float grainAlpha = mix(0.013, 0.115, pow(rand01(uid + 97U), 2.0))
    * (0.72 + 0.55 * deposit) * mix(1.0, 0.52, scatter);
  vColor = color;
  vAlpha = uOpacity * grainAlpha * fade * flightFade * (0.94 + uAudio * 0.06) * depthVisibility;
}
`;

const grainFragment = /* glsl */`
precision highp float;
in vec3 vColor;
in float vAlpha;
in float vTrail;
in float vTrailAngle;
uniform float uGlint;
out vec4 fragColor;
void main() {
  vec2 q = gl_PointCoord - 0.5;
  float radius2 = dot(q, q);
  if (radius2 > 0.25 || vAlpha <= 0.001) discard;
  float core = 1.0 - smoothstep(0.015, 0.25, radius2);
  float alpha = vAlpha * (0.24 + core * 0.76);
  float streak = 0.0;

  if (vTrail > 0.001) {
    vec2 direction = vec2(cos(vTrailAngle), sin(vTrailAngle));
    float along = dot(q, direction);
    float across = dot(q, vec2(-direction.y, direction.x));
    float headMask = smoothstep(-0.48, -0.10, along) * (1.0 - smoothstep(0.08, 0.26, along));
    streak = exp(-across * across * 420.0) * headMask;
    float bloom = exp(-across * across * 45.0) * headMask;
    alpha = max(alpha, vTrail * (streak * 0.12 + bloom * 0.012));
  }

  vec3 color = vColor * (0.62 + core * 0.52)
    + vec3(0.78, 0.71, 0.55) * pow(core, 5.0) * 0.45 * uGlint
    + vColor * vTrail * streak * 0.16;
  fragColor = vec4(color, alpha);
}
`;

// One Newton step per ping-pong pass. Eight mode targets are baked once on the
// GPU, so one million grains only sample textures during playback.
const nodalComputeVertex = /* glsl */`
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const nodalComputeFragment = /* glsl */`
  precision highp float;
  uniform sampler2D uInput;
  uniform vec2 uMode;
  varying vec2 vUv;

  vec2 oscillation(float cosine, float sine, int multiple) {
    vec2 fundamental = vec2(cosine, sine);
    vec2 value = fundamental;
    for (int k = 1; k < multiple; k++) {
      value = vec2(
        value.x * fundamental.x - value.y * fundamental.y,
        value.y * fundamental.x + value.x * fundamental.y
      );
    }
    return value;
  }

  vec3 chladniAndGradient(vec2 p, vec2 mode) {
    float cx = cos(3.141592653589793 * p.x);
    float sx = sin(3.141592653589793 * p.x);
    float cy = cos(3.141592653589793 * p.y);
    float sy = sin(3.141592653589793 * p.y);
    vec2 mx = oscillation(cx, sx, int(mode.x + 0.5));
    vec2 ny = oscillation(cy, sy, int(mode.y + 0.5));
    vec2 nx = oscillation(cx, sx, int(mode.y + 0.5));
    vec2 my = oscillation(cy, sy, int(mode.x + 0.5));
    float field = mx.x * ny.x - nx.x * my.x;
    vec2 gradient = vec2(
      -mode.x * 3.141592653589793 * mx.y * ny.x
        + mode.y * 3.141592653589793 * nx.y * my.x,
      -mode.y * 3.141592653589793 * mx.x * ny.y
        + mode.x * 3.141592653589793 * nx.x * my.y
    );
    return vec3(field, gradient);
  }

  void main() {
    vec2 p = texture2D(uInput, vUv).rg;
    vec3 value = chladniAndGradient(p, uMode);
    float denominator = dot(value.yz, value.yz);
    if (denominator > 0.00001) p -= value.x * value.yz / denominator;
    p = clamp(p, vec2(-0.975), vec2(0.975));
    // RG = nodal position, B = signed field, A = local slope magnitude.
    // Playback therefore pays for two texture reads, not sixteen cosines.
    gl_FragColor = vec4(p, value.x, sqrt(denominator));
  }
`;

const plateVertex = /* glsl */`
varying vec2 vPlate;
void main() {
  vPlate = position.xz / 2.12;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const plateFragment = /* glsl */`
precision highp float;
uniform float uTime;
uniform float uOpacity;
uniform float uPulse;
uniform float uScan;
uniform float uAudio;
uniform float uMotion;
uniform float uBeatPhase;
uniform float uHarmonic;
uniform float uStanding;
uniform float uDeparturePulse;
uniform float uContrast;
uniform float uCurveEra;
uniform float uDrama;
uniform float uDepartureTimes[6];
uniform vec2 uModeA;
uniform vec2 uModeB;
uniform float uModeMix;
varying vec2 vPlate;

float chladni(vec2 p, vec2 mode) {
  float mx = mode.x * 3.141592653589793 * p.x;
  float ny = mode.y * 3.141592653589793 * p.y;
  float nx = mode.y * 3.141592653589793 * p.x;
  float my = mode.x * 3.141592653589793 * p.y;
  return cos(mx) * cos(ny) - cos(nx) * cos(my);
}

void main() {
  float fieldA = chladni(vPlate, uModeA);
  float fieldB = chladni(vPlate, uModeB);
  float field = mix(fieldA, fieldB, uModeMix);
  float nodalInner = mix(0.008, 0.006, uDrama);
  float nodalOuter = mix(0.052, 0.030, uDrama) + uCurveEra * 0.010;
  float nodalA = 1.0 - smoothstep(nodalInner, nodalOuter, abs(fieldA));
  float nodalB = 1.0 - smoothstep(nodalInner, nodalOuter, abs(fieldB));
  float handoff = sin(uModeMix * 3.141592653589793);
  // During a beat-locked hand-off both nodal systems remain legible, then the
  // blended field takes over. This avoids the blank midpoint of a linear mix.
  float nodal = max(
    mix(nodalA, nodalB, uModeMix),
    nodalA * (1.0 - uModeMix) + nodalB * uModeMix
  );
  float hairline = max(
    1.0 - smoothstep(0.001, 0.009 + uCurveEra * 0.008, abs(field)),
    (1.0 - smoothstep(0.001, 0.009 + uCurveEra * 0.008, abs(fieldA))) * (1.0 - uModeMix)
      + (1.0 - smoothstep(0.001, 0.009 + uCurveEra * 0.008, abs(fieldB))) * uModeMix
  );
  float morphContrast = uContrast;
  float intensity = exp(-abs(field) * mix(12.0, 24.0, uDrama));
  float heatNode = smoothstep(0.18, 0.72, intensity);
  float heatShoulder = smoothstep(0.03, 0.34, intensity) * (1.0 - heatNode);

  // Curve-era emphasis: a wider, brighter nodal band plus a cyan/amber split
  // keyed to the sign of the mode field. The plate stays dark lacquer; only
  // the zero set gains the luminance the curve section needs.
  float curveBoost = 1.0 + uCurveEra * 1.00;
  float curveCore = 1.0 - smoothstep(0.0006, 0.0042, abs(field));
  float curveGlow = 1.0 - smoothstep(0.003, 0.058, abs(field));
  vec3 curveTint = mix(
    vec3(0.10, 0.68, 0.80),
    vec3(1.00, 0.62, 0.14),
    smoothstep(-0.05, 0.05, field)
  );

  // Chromatic split of the zero set: cyan leads and amber trails the nodal
  // line, so every curve carries an iridescent caustic instead of a flat glow.
  vec3 nodalChroma = vec3(
    1.0 - smoothstep(0.0015, 0.0060, abs(field + 0.0040)),
    1.0 - smoothstep(0.0015, 0.0055, abs(field)),
    1.0 - smoothstep(0.0015, 0.0060, abs(field - 0.0040))
  ) * uDrama;

  vec2 gridUv = vPlate * 8.0;
  vec2 gridDistance = abs(fract(gridUv - 0.5) - 0.5) / max(fwidth(gridUv), vec2(0.0001));
  float grid = 1.0 - min(min(gridDistance.x, gridDistance.y), 1.0);

  float brushed = 0.5 + 0.5 * sin(vPlate.y * 1450.0 + sin(vPlate.x * 37.0) * 2.0);
  float sheen = pow(0.5 + 0.5 * sin(vPlate.y * 3.1 + vPlate.x * 2.35 + 0.7), 7.0);
  float vignette = 1.0 - smoothstep(0.45, 1.15, length(vPlate));
  vec3 base = mix(vec3(0.004, 0.009, 0.013), vec3(0.013, 0.027, 0.035), vignette);
  base += brushed * 0.0035;
  base += sheen * vec3(0.010, 0.017, 0.019);
  base += grid * vec3(0.004, 0.010, 0.012) * (1.0 - .55 * uCurveEra);
  float nodalEnergy = 0.94 + uMotion * (
    0.06 * cos(uBeatPhase * 6.283185307179586) + uHarmonic * 0.14
  );
  float curveKeep = 1.0 - 0.18 * uCurveEra;
  float ribbonMod = mix(1.0, 0.62 + 0.38 * sin(dot(vPlate, vec2(11.0, 7.0)) + uTime * 0.85), uDrama);
  vec3 nodalColor = mix(vec3(0.022, 0.100, 0.120), vec3(0.010, 0.042, 0.052), uDrama);
  vec3 causticColor = mix(vec3(0.13, 0.45, 0.48), vec3(0.09, 0.30, 0.34), uDrama);
  vec3 heatColor = mix(vec3(0.012, 0.070, 0.080), vec3(0.005, 0.022, 0.028), uDrama);
  vec3 shoulderColor = mix(vec3(0.075, 0.038, 0.008), vec3(0.040, 0.020, 0.004), uDrama);
  base += nodal * nodalColor * (0.7 + uAudio * 0.3) * nodalEnergy * curveKeep * curveBoost;
  base += nodalChroma * vec3(0.018, 0.090, 0.110) * (0.45 + uPulse * 0.70) * (1.0 + 0.95 * uCurveEra);
  base += hairline * causticColor * (0.50 + uPulse * 0.60) * ribbonMod * (1.0 + 0.80 * uCurveEra);
  base += curveGlow * curveTint * uCurveEra * 0.11 * (0.50 + 0.50 * uPulse);
  base += curveCore * curveTint * uCurveEra * 0.54 * (0.72 + 0.28 * uHarmonic);
  base += heatNode * heatColor * (0.72 + uAudio * 0.28) * (1.0 - .30 * uCurveEra);
  base += heatShoulder * shoulderColor * (0.70 + uPulse * 0.30 + uDeparturePulse * 0.35) * (1.0 - .40 * uCurveEra);
  base += nodal * mix(vec3(0.018, 0.082, 0.098), vec3(0.012, 0.055, 0.068), uDrama)
    * morphContrast * (0.35 + uHarmonic * 0.65) * curveKeep;
  base += handoff * (
    nodalA * (1.0 - uModeMix) * mix(vec3(0.012, 0.060, 0.072), vec3(0.010, 0.045, 0.055), uDrama)
    + nodalB * uModeMix * mix(vec3(0.075, 0.042, 0.010), vec3(0.060, 0.034, 0.008), uDrama)
  ) * mix(0.72, 0.45, uDrama);

  vec2 activeMode = mix(uModeA, uModeB, uModeMix);
  vec2 modeDirection = normalize(activeMode + vec2(0.0001));
  vec2 stressDirection = vec2(-modeDirection.y, modeDirection.x);
  float stressCoordinate = dot(vPlate, stressDirection);
  float stressLine = abs(fract(stressCoordinate * 10.0 + 0.5) - 0.5);
  float stressMask = 1.0 - smoothstep(0.0, 0.032, stressLine);
  float stressFine = 1.0 - smoothstep(0.0, 0.009, abs(fract(stressCoordinate * 27.0 + 0.5) - 0.5));
  float modalCoordinate = dot(vPlate, activeMode);
  float standing = sin(modalCoordinate * 6.283185307179586 - uBeatPhase * 6.283185307179586);
  float harmonicTwo = sin(modalCoordinate * 12.566370614359172 - uBeatPhase * 12.566370614359172);
  float harmonicThree = sin(modalCoordinate * 18.84955592153876 - uBeatPhase * 18.84955592153876);
  float antinode = 1.0 - nodal;
  float ridge = pow(0.5 + 0.5 * standing, 10.0);
  float ridgeFine = pow(0.5 + 0.5 * sin(modalCoordinate * 12.566370614359172 - uTime * 1.6), 22.0);
  vec3 phaseColor = mix(vec3(0.016, 0.068, 0.100), vec3(0.115, 0.050, 0.011), field * 0.5 + 0.5);
  base += antinode * phaseColor * uStanding
    * (mix(0.30, 0.10, uDrama) + mix(0.70, 0.42, uDrama) * abs(standing)
      + uHarmonic * (abs(harmonicTwo) * 0.22 + abs(harmonicThree) * 0.14))
    * (1.0 - .28 * uCurveEra);
  // Stress direction field: engraved lines run along the modal vector, are
  // lifted by the antinode pressure, and twin with the standing-wave ridge
  // highlights so the dark lacquer reads as a loaded plate, not a flat slab.
  base += stressMask * uDrama * vec3(0.095, 0.060, 0.012)
    * (0.30 + 0.55 * uStanding + 0.25 * abs(standing)) * (0.4 + 0.6 * morphContrast);
  base += stressFine * uDrama * vec3(0.050, 0.038, 0.010) * (0.20 + 0.50 * uStanding);
  base += (ridge * 0.060 + ridgeFine * 0.020) * uDrama
    * mix(vec3(0.085, 0.310, 0.355), vec3(0.580, 0.380, 0.085), 0.5 + 0.5 * field)
    * (0.5 + 0.5 * uHarmonic);

  // Each sung departure launches one primary ring and a delayed secondary echo.
  float plateRadius = length(vPlate);
  for (int i = 0; i < 6; i++) {
    float age = uTime - uDepartureTimes[i];
    if (age > 0.0 && age < 1.85) {
      float radius = age * (2.28 + float(i) * 0.035);
      float ring = exp(-pow((plateRadius - radius) * 58.0, 2.0));
      float echoAge = age - (0.34 + float(i) * 0.035);
      float echo = echoAge > 0.0
        ? exp(-pow((plateRadius - echoAge * 1.72) * 72.0, 2.0)) * (1.0 - smoothstep(0.2, 0.9, echoAge))
        : 0.0;
      float envelope = smoothstep(0.0, 0.055, age) * (1.0 - smoothstep(0.85, 1.85, age));
      vec3 waveColor = mix(vec3(0.06, 0.30, 0.36), vec3(0.34, 0.19, 0.055), float(i) / 5.0);
      base += (ring * 0.72 + echo * 0.34) * envelope * waveColor;
      base += ring * envelope * waveColor * uHarmonic * 0.24;
    }
  }

  float scanCoordinate = vPlate.x * 0.86 + vPlate.y * 0.51;
  float scanDistance = scanCoordinate - uScan;
  float scan = exp(-scanDistance * scanDistance * 2400.0);
  float scanHalo = exp(-scanDistance * scanDistance * 120.0);
  base += nodal * scan * vec3(0.10, 0.38, 0.42) * (0.7 + uAudio * 0.6);
  base += scanHalo * vec3(0.008, 0.030, 0.035);
  base += scan * vec3(0.028, 0.10, 0.12);

  float edgeCoordinate = max(abs(vPlate.x), abs(vPlate.y));
  float edgeBand = smoothstep(0.76, 0.960, edgeCoordinate)
    * (1.0 - smoothstep(0.985, 1.005, edgeCoordinate));
  float edgeAngle = atan(vPlate.y, vPlate.x);
  float causticPhase = cos(edgeAngle * 7.0 + vPlate.x * 6.0 - uTime * 0.55)
    * cos(edgeAngle * 5.0 - vPlate.y * 4.5 + uTime * 0.38)
    + 0.40 * sin(vPlate.y * 22.0 + uTime * 0.70);
  float caustic = pow(clamp(0.5 + 0.5 * causticPhase, 0.0, 1.0), 5.0) * edgeBand;
  vec3 causticTint = mix(
    vec3(0.22, 0.86, 0.96),
    vec3(1.00, 0.70, 0.20),
    0.5 + 0.5 * sin(edgeAngle * 3.0 + uTime * 0.25)
  );
  base += caustic * causticTint * uDrama * (0.20 + 0.22 * uPulse + 0.12 * uHarmonic) * (0.6 + 0.4 * uCurveEra);
  float border = smoothstep(0.955, 0.995, edgeCoordinate);
  base += border * mix(vec3(0.06, 0.10, 0.12), vec3(0.10, 0.22, 0.24), uDrama)
    * (1.0 + uDrama * (0.05 + 0.45 * uPulse + 0.20 * uCurveEra));
  float edge = 1.0 - smoothstep(0.995, 1.01, edgeCoordinate);
  gl_FragColor = vec4(base, uOpacity * edge);
}
`;

const nodalVolumeVertex = /* glsl */`
uniform float uLayer;
uniform float uBeatPhase;
uniform float uHarmonic;
uniform float uStanding;
uniform float uDeparturePulse;
uniform float uContrast;
uniform float uMotion;
uniform vec2 uModeA;
uniform vec2 uModeB;
uniform float uModeMix;
varying vec2 vPlate;
varying float vLayer;

float chladni(vec2 p, vec2 mode) {
  float mx = mode.x * 3.141592653589793 * p.x;
  float ny = mode.y * 3.141592653589793 * p.y;
  float nx = mode.y * 3.141592653589793 * p.x;
  float my = mode.x * 3.141592653589793 * p.y;
  return cos(mx) * cos(ny) - cos(nx) * cos(my);
}

void main() {
  vec3 displaced = position;
  vPlate = position.xz / 2.12;
  vLayer = uLayer;
  float field = mix(chladni(vPlate, uModeA), chladni(vPlate, uModeB), uModeMix);
  vec2 activeMode = mix(uModeA, uModeB, uModeMix);
  float coordinate = dot(vPlate, activeMode);
  float standing = sin(coordinate * 6.283185307179586 - uBeatPhase * 6.283185307179586);
  float harmonic = sin(coordinate * 12.566370614359172 - uBeatPhase * 12.566370614359172);
  float morphLift = sin(uModeMix * 3.141592653589793) * 0.016 * uContrast;
  displaced.y += field * 0.042 * (0.3 + 0.7 * uLayer) * (0.86 + 0.22 * uContrast)
    + uStanding * uMotion * (standing * 0.012 + harmonic * uHarmonic * 0.004) * (0.35 + 0.65 * uLayer)
    + uDeparturePulse * uMotion * standing * 0.012 * (0.25 + 0.75 * uLayer)
    + morphLift * (0.25 + 0.75 * uLayer);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(displaced, 1.0);
}
`;

const nodalVolumeFragment = /* glsl */`
precision highp float;
uniform float uTime;
uniform float uOpacity;
uniform float uScan;
uniform float uAudio;
uniform float uBeatPhase;
uniform float uHarmonic;
uniform float uStanding;
uniform float uDeparturePulse;
uniform float uContrast;
uniform float uMotion;
uniform float uDepartureTimes[6];
uniform vec2 uModeA;
uniform vec2 uModeB;
uniform float uModeMix;
varying vec2 vPlate;
varying float vLayer;

float chladni(vec2 p, vec2 mode) {
  float mx = mode.x * 3.141592653589793 * p.x;
  float ny = mode.y * 3.141592653589793 * p.y;
  float nx = mode.y * 3.141592653589793 * p.x;
  float my = mode.x * 3.141592653589793 * p.y;
  return cos(mx) * cos(ny) - cos(nx) * cos(my);
}

void main() {
  float fieldA = chladni(vPlate, uModeA);
  float fieldB = chladni(vPlate, uModeB);
  float field = mix(fieldA, fieldB, uModeMix);
  float nodalA = 1.0 - smoothstep(0.004, 0.020, abs(fieldA));
  float nodalB = 1.0 - smoothstep(0.004, 0.020, abs(fieldB));
  float nodal = max(
    mix(nodalA, nodalB, uModeMix),
    nodalA * (1.0 - uModeMix) + nodalB * uModeMix
  );
  float hairline = max(
    1.0 - smoothstep(0.001, 0.010, abs(field)),
    (1.0 - smoothstep(0.001, 0.010, abs(fieldA))) * (1.0 - uModeMix)
      + (1.0 - smoothstep(0.001, 0.010, abs(fieldB))) * uModeMix
  );
  float intensity = exp(-abs(field) * 22.0);
  float heatNode = smoothstep(0.18, 0.72, intensity);
  float heatShoulder = smoothstep(0.03, 0.34, intensity) * (1.0 - heatNode);
  vec2 gridUv = vPlate * 8.0;
  vec2 gridDistance = abs(fract(gridUv - 0.5) - 0.5) / max(fwidth(gridUv), vec2(0.0001));
  float grid = 1.0 - min(min(gridDistance.x, gridDistance.y), 1.0);
  float scanCoordinate = vPlate.x * 0.86 + vPlate.y * 0.51;
  float scanDistance = scanCoordinate - uScan;
  float scan = exp(-scanDistance * scanDistance * 2400.0);
  float sliceFade = 0.34 + 0.66 * smoothstep(0.0, 0.14, vLayer)
    * (1.0 - smoothstep(0.78, 1.0, vLayer));
  float edge = 1.0 - smoothstep(0.94, 1.0, max(abs(vPlate.x), abs(vPlate.y)));
  vec2 activeMode = mix(uModeA, uModeB, uModeMix);
  float coordinate = dot(vPlate, activeMode);
  float standing = sin(coordinate * 6.283185307179586 - uBeatPhase * 6.283185307179586);
  float harmonic = sin(coordinate * 12.566370614359172 - uBeatPhase * 12.566370614359172);
  float shockwave = 0.0;
  float plateRadius = length(vPlate);
  for (int i = 0; i < 6; i++) {
    float age = uTime - uDepartureTimes[i];
    if (age > 0.0 && age < 1.6) {
      float ring = exp(-pow((plateRadius - age * (2.28 + float(i) * 0.035)) * 46.0, 2.0));
      float echoAge = age - (0.34 + float(i) * 0.035);
      float echo = echoAge > 0.0
        ? exp(-pow((plateRadius - echoAge * 1.72) * 54.0, 2.0)) * (1.0 - smoothstep(0.2, 0.85, echoAge))
        : 0.0;
      shockwave += (ring + echo * 0.42) * (1.0 - smoothstep(0.7, 1.6, age));
    }
  }
  float morphContrast = uContrast;
  // The sliced volume is a wireframe of the nodal set: only the zero contour
  // is drawn through the layers, so a low camera sees vertical stress ribbons
  // rather than stacked luminous tubes.
  vec3 color = vec3(0.040, 0.18, 0.21) * nodal * morphContrast * 0.22
    + vec3(0.34, 0.80, 0.84) * hairline * (0.8 + uHarmonic * 0.6)
    + vec3(0.030, 0.10, 0.12) * heatNode
    + vec3(0.10, 0.050, 0.014) * heatShoulder
    + vec3(0.06, 0.16, 0.19) * scan
    + vec3(0.10, 0.38, 0.43) * shockwave
    + vec3(0.22, 0.115, 0.024) * shockwave * uDeparturePulse
    + vec3(0.025, 0.10, 0.13) * uStanding * uMotion * abs(standing + harmonic * uHarmonic * 0.4);
  float alpha = uOpacity * sliceFade * edge
    * (nodal * 0.020 * morphContrast + hairline * 0.22 + heatNode * 0.004 + heatShoulder * 0.003
      + grid * 0.010 + scan * (0.06 + uAudio * 0.05) + shockwave * 0.14);
  gl_FragColor = vec4(color, alpha);
}
`;

const lissajousVertex = /* glsl */`
uniform vec2 uRatioA;
uniform vec2 uRatioB;
uniform float uRatioMix;
uniform float uPhase;
uniform float uPhaseDelay;
uniform float uRadius;
uniform float uBeatPhase;
uniform float uHarmonic;
uniform float uMotion;
varying float vTrace;
varying float vEnergy;
varying vec3 vNormal;
varying vec3 vViewDirection;
void main() {
  vec2 ratio = mix(uRatioA, uRatioB, uRatioMix);
  float phase = uPhase - uPhaseDelay * 6.283185307179586;
  float parameter = uv.x * 6.283185307179586;
  float ring = uv.y * 6.283185307179586;
  vec2 q = vec2(
    sin(ratio.x * parameter + phase),
    sin(ratio.y * parameter)
  );
  float depth = 0.11 * sin(parameter * 2.0 + phase * 0.5)
    + 0.055 * sin(parameter * 3.0 - phase);
  float rhythmicRadius = uRadius * (1.0 + uHarmonic * 0.24 * uMotion);
  float harmonicBow = sin(parameter * 2.0 - uBeatPhase * 6.283185307179586)
    * uHarmonic * 0.012 * uMotion;
  vec3 center = vec3(q * (1.06 + harmonicBow), depth + harmonicBow * 0.35);
  vec3 tangent = vec3(
    ratio.x * cos(ratio.x * parameter + phase),
    ratio.y * cos(ratio.y * parameter),
    0.22 * cos(parameter * 2.0 + phase * 0.5)
      + 0.165 * cos(parameter * 3.0 - phase)
  );
  if (length(tangent) < 0.001) tangent = vec3(1.0, 0.0, 0.0);
  vec3 reference = length(tangent.xy) > 0.001 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
  vec3 side = normalize(cross(tangent, reference));
  vec3 up = normalize(cross(side, tangent));
  vec3 normal = normalize(side * cos(ring) + up * sin(ring));
  vec4 mv = modelViewMatrix * vec4(center + normal * rhythmicRadius, 1.0);
  vTrace = uv.x;
  vEnergy = 0.72 + 0.28 * sin(parameter * 2.0);
  vNormal = normalize(normalMatrix * normal);
  vViewDirection = normalize(-mv.xyz);
  gl_Position = projectionMatrix * mv;
}
`;

const lissajousFragment = /* glsl */`
precision highp float;
uniform float uOpacity;
uniform float uPulse;
uniform float uPhase;
uniform float uPhaseDelay;
uniform float uTime;
uniform float uAfterglow;
uniform float uBeatPhase;
uniform float uHarmonic;
uniform float uMotion;
varying float vTrace;
varying float vEnergy;
varying vec3 vNormal;
varying vec3 vViewDirection;
void main() {
  float phase = uPhase - uPhaseDelay * 6.283185307179586;
  float cycle = fract(vTrace - phase / 6.283185307179586);
  float phosphor = exp(-cycle * 8.0);
  float body = mix(0.45 + 0.55 * vEnergy, 0.08 + 0.92 * phosphor, uAfterglow);
  float flicker = 0.94 + 0.06 * sin(uTime * 11.0 + vTrace * 18.84955592153876) * uMotion;
  float rhythm = sin(vTrace * 12.566370614359172 - uBeatPhase * 6.283185307179586);
  float rhythmThree = sin(vTrace * 18.84955592153876 - uBeatPhase * 12.566370614359172);
  float accent = 0.88 + uHarmonic * uMotion * (0.12 + abs(rhythm) * 0.16 + abs(rhythmThree) * 0.08);
  float facing = abs(dot(normalize(vNormal), normalize(vViewDirection)));
  float rim = pow(1.0 - facing, 2.0);
  vec3 color = mix(vec3(0.20, 0.55, 0.76), vec3(0.92, 0.85, 0.58), uPulse * 0.55);
  color += phosphor * vec3(0.12, 0.18, 0.14) * (1.0 - uAfterglow * 0.4);
  color += rim * vec3(0.08, 0.24, 0.30);
  gl_FragColor = vec4(
    color * accent * (0.72 + vEnergy * 0.38 + rim * 0.30),
    uOpacity * body * flicker * accent * (0.78 + facing * 0.22)
  );
}
`;

const membraneVertex = /* glsl */`
precision highp float;
precision highp int;
uniform float uReveal;
uniform float uAmplitude;
uniform float uPulse;
uniform float uTime;
uniform float uWave;
uniform float uMotion;
out float vMode;
out float vRadius;
out float vAngle;
out vec3 vWorld;

float besselJ4(float x) {
  float quarterX = x * 0.5;
  float term = quarterX * quarterX * quarterX * quarterX / 24.0;
  float sum = term;
  for (int k = 1; k < 28; k++) {
    term *= -(quarterX * quarterX) / (float(k) * float(k + 4));
    sum += term;
  }
  return sum;
}

void main() {
  vec2 p = position.xz / 2.12;
  float radius = length(p);
  float angle = atan(p.y, p.x);
  float mode = besselJ4(${J45} * radius) * cos(4.0 * angle);
  float radialWave = sin(radius * 31.41592653589793 - uTime * 2.2)
    * sin(3.141592653589793 * radius);
  float height = mode * uAmplitude * uReveal * (1.0 + uPulse * 0.08)
    + radialWave * uWave * uMotion * 0.035 * uReveal;
  vec3 displaced = vec3(position.x, height, position.z);
  vMode = mode;
  vRadius = radius;
  vAngle = angle;
  vWorld = (modelMatrix * vec4(displaced, 1.0)).xyz;
  gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0);
}
`;

const membraneFragment = /* glsl */`
precision highp float;
uniform float uOpacity;
uniform float uPulse;
uniform float uTime;
uniform float uWave;
uniform float uMotion;
in float vMode;
in float vRadius;
in float vAngle;
in vec3 vWorld;
out vec4 fragColor;

void main() {
  if (vRadius > 1.0) discard;

  vec3 normal = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
  if (normal.y < 0.0) normal = -normal;
  vec3 lightDirection = normalize(vec3(-0.45, 0.82, 0.36));
  float diffuse = 0.34 + 0.66 * max(dot(normal, lightDirection), 0.0);
  float specular = pow(max(dot(reflect(-lightDirection, normal), normalize(cameraPosition - vWorld)), 0.0), 28.0);

  float positive = smoothstep(-0.08, 0.16, vMode);
  vec3 negativeColor = vec3(0.014, 0.038, 0.052);
  vec3 positiveColor = vec3(0.235, 0.180, 0.078);
  vec3 base = mix(negativeColor, positiveColor, positive);
  base *= 0.36 + 0.60 * abs(vMode);
  base += diffuse * mix(vec3(0.008, 0.040, 0.070), vec3(0.12, 0.080, 0.030), positive);
  base += specular * vec3(0.44, 0.62, 0.60) * 0.22;

  float nodal = 1.0 - smoothstep(0.006, 0.038, abs(vMode));
  float nodalR = 1.0 - smoothstep(0.004, 0.030, abs(vMode + 0.013));
  float nodalB = 1.0 - smoothstep(0.004, 0.030, abs(vMode - 0.013));
  base += nodal * mix(vec3(0.10, 0.55, 0.62), vec3(0.85, 0.62, 0.18), positive) * (0.52 + uPulse * 0.50);
  base += nodalR * vec3(0.10, 0.045, 0.008) * (0.5 + uPulse * 0.6);
  base += nodalB * vec3(0.008, 0.075, 0.105) * (0.5 + uPulse * 0.6);

  float contourDistance = abs(fract(vMode * 6.0 + 0.5) - 0.5)
    / max(fwidth(vMode) * 6.0, 0.001);
  float contour = 1.0 - smoothstep(0.55, 1.4, contourDistance);
  base += contour * mix(vec3(0.08, 0.30, 0.35), vec3(0.50, 0.36, 0.10), positive)
    * (0.65 + uPulse * 0.55);

  float ringPhase = vRadius * 5.0 - uTime * 0.16 * uMotion;
  float ringDistance = abs(fract(ringPhase + 0.5) - 0.5)
    / max(fwidth(vRadius) * 5.0, 0.001);
  float rings = 1.0 - smoothstep(0.55, 1.4, ringDistance);
  float ringEnvelope = (1.0 - smoothstep(0.72, 1.0, vRadius)) * (0.45 + 0.55 * uWave);
  base += rings * vec3(0.10, 0.32, 0.36) * ringEnvelope * (0.8 + uWave * 0.4);

  float rim = smoothstep(0.980, 0.999, vRadius);
  base += rim * vec3(0.28, 0.38, 0.36) * (0.60 + uPulse * 0.30);
  float rimCaustic = rim * pow(0.5 + 0.5 * cos(vAngle * 9.0 + uTime * 1.1), 4.0);
  base += rimCaustic * vec3(0.16, 0.28, 0.26) * (0.5 + uPulse * 0.5);
  float alpha = uOpacity * (1.0 - smoothstep(0.998, 1.002, vRadius));
  fragColor = vec4(base, alpha);
}
`;

const membraneContourVertex = /* glsl */`
precision highp float;
precision highp int;
uniform float uReveal;
uniform float uAmplitude;
uniform float uPulse;
uniform float uTime;
uniform float uWave;
uniform float uMotion;
out float vMode;
out float vRadius;
out float vAngle;
out vec3 vWorld;

float besselJ4(float x) {
  float quarterX = x * 0.5;
  float term = quarterX * quarterX * quarterX * quarterX / 24.0;
  float sum = term;
  for (int k = 1; k < 28; k++) {
    term *= -(quarterX * quarterX) / (float(k) * float(k + 4));
    sum += term;
  }
  return sum;
}

void main() {
  vec2 p = position.xz / 2.12;
  float radius = length(p);
  float angle = atan(p.y, p.x);
  float mode = besselJ4(${J45} * radius) * cos(4.0 * angle);
  float radialWave = sin(radius * 31.41592653589793 - uTime * 2.2)
    * sin(3.141592653589793 * radius);
  float height = mode * uAmplitude * uReveal * (1.0 + uPulse * 0.08)
    + radialWave * uWave * uMotion * 0.035 * uReveal + position.y;
  vec3 displaced = vec3(position.x, height, position.z);
  vMode = mode;
  vRadius = radius;
  vAngle = angle;
  vWorld = (modelMatrix * vec4(displaced, 1.0)).xyz;
  gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0);
}
`;

const membraneContourFragment = /* glsl */`
precision highp float;
uniform float uOpacity;
uniform float uPulse;
uniform float uTime;
uniform float uWave;
uniform float uMotion;
in float vMode;
in float vRadius;
in float vAngle;
in vec3 vWorld;
out vec4 fragColor;

void main() {
  float positive = smoothstep(-0.08, 0.16, vMode);
  vec3 color = mix(vec3(0.10, 0.42, 0.48), vec3(0.72, 0.54, 0.22), positive);
  float radialPhase = vRadius * 31.41592653589793 - uTime * 2.2;
  float waveGlow = 0.5 + 0.5 * sin(radialPhase);
  float rim = smoothstep(0.93, 0.995, vRadius);
  color += rim * vec3(0.32, 0.44, 0.40);
  color += vec3(0.06, 0.14, 0.16) * (0.5 + 0.5 * sin(vAngle * 8.0 + uTime * 0.7));
  float alpha = uOpacity * (0.34 + 0.62 * abs(vMode) + waveGlow * uWave * uMotion * 0.22)
    * (0.72 + uPulse * 0.38) * (1.0 - smoothstep(0.995, 1.0, vRadius));
  fragColor = vec4(color, alpha);
}
`;

const plateTensionVertex = /* glsl */`
varying vec2 vPlate;
void main() {
  vPlate = position.xz / 2.12;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const plateTensionFragment = /* glsl */`
precision highp float;
uniform float uTime;
uniform float uOpacity;
uniform float uBeatPhase;
uniform float uHarmonic;
uniform float uDeparturePulse;
uniform float uTension;
uniform float uMotion;
uniform float uCurveEra;
uniform vec2 uModeA;
uniform vec2 uModeB;
uniform float uModeMix;
varying vec2 vPlate;

float chladni(vec2 p, vec2 mode) {
  float mx = mode.x * 3.141592653589793 * p.x;
  float ny = mode.y * 3.141592653589793 * p.y;
  float nx = mode.y * 3.141592653589793 * p.x;
  float my = mode.x * 3.141592653589793 * p.y;
  return cos(mx) * cos(ny) - cos(nx) * cos(my);
}

void main() {
  float fieldA = chladni(vPlate, uModeA);
  float fieldB = chladni(vPlate, uModeB);
  float field = mix(fieldA, fieldB, uModeMix);
  vec2 activeMode = mix(uModeA, uModeB, uModeMix);
  float coordinate = dot(vPlate, activeMode);
  float standing = sin(coordinate * 6.283185307179586 - uBeatPhase * 6.283185307179586);
  float standingHigh = sin(coordinate * 12.566370614359172 - uBeatPhase * 12.566370614359172 + uTime * .7);
  float envelope = .5 + .5 * cos(coordinate * 6.283185307179586 - uBeatPhase * 6.283185307179586);
  float bandWidth = 1.0 + uCurveEra * 0.32;
  float band = 1.0 - smoothstep(.012, .050 * bandWidth, abs(fract(standing * 1.5 + .5) - .5));
  float bandFine = 1.0 - smoothstep(.005, .022 * bandWidth, abs(fract(standingHigh * 2.0 + .5) - .5));
  float nodal = 1.0 - smoothstep(.003, .018 + uCurveEra * 0.012, abs(field));
  float radius = length(vPlate);
  float angle = atan(vPlate.y, vPlate.x);
  float radial = 1.0 - smoothstep(.012, .050 * bandWidth, abs(fract(radius * 7.0 - uTime * .30 + uBeatPhase) - .5));
  float lobes = pow(.5 + .5 * cos(angle * 8.0 - uBeatPhase * 6.283185307179586), 10.0);
  vec3 nodalSplit = mix(vec3(.24, .82, .94), vec3(1.00, .68, .18), smoothstep(-.55, .55, field));
  float tension = uTension * (.70 + .30 * sin(uTime * .65 + uBeatPhase * 2.0));
  float fringeR = 1.0 - smoothstep(.010, .048, abs(fract(standing * 1.5 + .5) - .5));
  float fringeB = 1.0 - smoothstep(.010, .048, abs(fract(standingHigh * 1.8 + .55) - .5));
  float rimBand = smoothstep(.82, .975, max(abs(vPlate.x), abs(vPlate.y)))
    * (1.0 - smoothstep(.992, 1.0, max(abs(vPlate.x), abs(vPlate.y))));
  float rimCaustic = rimBand * pow(.5 + .5 * cos(angle * 10.0 - uTime * .8 + uBeatPhase * 6.283185307179586), 5.0);
  float lift = 1.0 + uCurveEra * 0.40;
  vec3 color = mix(vec3(.47, .85, .91), vec3(.95, .74, .18), envelope) * band * .38 * lift
    + vec3(.95, .93, .89) * bandFine * .10 * lift
    + vec3(.20, .46, .86) * lobes * .14 * lift
    + vec3(.47, .85, .91) * radial * .22 * lift
    + vec3(.95, .73, .18) * nodal * .30 * lift
    + nodalSplit * nodal * uCurveEra * .16
    + vec3(.10, .44, .58) * fringeR * .09
    + vec3(.62, .26, .06) * fringeB * .06
    + vec3(.58, .82, .84) * rimCaustic * .24;
  float alpha = (band * .36 + bandFine * .09 + lobes * .10 + radial * .19 + nodal * .24
      + fringeR * .05 + rimCaustic * .11)
    * uOpacity * tension;
  float edge = 1.0 - smoothstep(.96, 1.0, max(abs(vPlate.x), abs(vPlate.y)));
  gl_FragColor = vec4(color, alpha * edge);
}
`;

// The highlighted planar nodal curve is a real polyline extracted from the
// active Chladni zero set, drawn as an additive ribbon with a gold core and a
// cyan caustic rim so it separates cleanly from the amber/teal tension bands.
const nodalRibbonVertex = /* glsl */`
varying vec2 vCurve;
void main() {
  vCurve = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const nodalRibbonFragment = /* glsl */`
precision highp float;
uniform float uOpacity;
uniform float uTime;
uniform float uBeatPhase;
uniform float uHarmonic;
varying vec2 vCurve;
void main() {
  float edge = abs(vCurve.y * 2.0 - 1.0);
  float core = 1.0 - smoothstep(0.08, 0.34, edge);
  float body = 1.0 - smoothstep(0.46, 1.0, edge);
  float glow = pow(max(0.0, 1.0 - edge), 2.6);
  float travel = sin(vCurve.x * 17.0 - uTime * 1.25 + uBeatPhase * 6.283185307179586);
  float pulse = 0.72 + 0.28 * travel;
  vec3 gold = vec3(1.00, 0.84, 0.52);
  vec3 cyan = vec3(0.30, 0.86, 0.96);
  vec3 color = mix(cyan, gold, core) * (0.62 + 0.52 * core);
  color += vec3(1.0, 0.90, 0.70) * core * (0.08 + 0.16 * pulse);
  float alpha = uOpacity * (core * 0.56 + body * 0.20 + glow * 0.08)
    * (0.88 + 0.12 * pulse) * (1.0 + uHarmonic * 0.12);
  gl_FragColor = vec4(color * alpha * 1.22, alpha);
}
`;

// Floating 3D mode manifold: the same (m,n) Chladni field lifted into a
// wireframe relief. Zero-contours glow cyan/gold by sign, and fractional-level
// contours read as stacked curves whose height is the mode field.
// Floating 3D mode globe: a wireframe sphere whose radius is modulated by the
// same (m,n) Chladni field wrapped into longitude/latitude, so the zero set
// reads as glowing nodal curves running over the sphere. Cyan/gold split by
// field sign, rim-lit so the body reads as a solid globe rather than a net.
const modeFigureVertex = /* glsl */`
uniform float uReveal;
uniform float uAmp;
uniform float uPulse;
uniform float uHarmonic;
uniform float uBeatPhase;
uniform vec2 uModeA;
uniform vec2 uModeB;
uniform float uModeMix;
varying vec2 vUv;
varying vec2 vSphere;
varying float vField;
varying vec3 vWorld;
varying vec3 vNormal;

float chladni(vec2 p, vec2 mode) {
  float mx = mode.x * 3.141592653589793 * p.x;
  float ny = mode.y * 3.141592653589793 * p.y;
  float nx = mode.y * 3.141592653589793 * p.x;
  float my = mode.x * 3.141592653589793 * p.y;
  return cos(mx) * cos(ny) - cos(nx) * cos(my);
}

void main() {
  vUv = uv;
  vec3 direction = normalize(position);
  float theta = atan(direction.z, direction.x);
  float phi = asin(clamp(direction.y, -1.0, 1.0));
  vec2 domain = vec2(theta / 3.141592653589793, phi / 1.5707963267948966);
  float field = mix(chladni(domain, uModeA), chladni(domain, uModeB), uModeMix);
  float breathe = 1.0 + uPulse * 0.12
    + uHarmonic * 0.09 * sin(uBeatPhase * 6.283185307179586 - 1.2);
  float radius = uReveal * uAmp * breathe;
  vec3 displaced = position * (1.0 + field * radius);
  vSphere = domain;
  vField = field;
  vNormal = normalize(mat3(modelMatrix) * direction);
  vWorld = (modelMatrix * vec4(displaced, 1.0)).xyz;
  gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0);
}
`;

const modeFigureFragment = /* glsl */`
precision highp float;
uniform float uOpacity;
uniform float uTime;
uniform float uHarmonic;
uniform float uBeatPhase;
varying vec2 vUv;
varying vec2 vSphere;
varying float vField;
varying vec3 vWorld;
varying vec3 vNormal;

void main() {
  vec2 grid = vec2(vUv.x * 16.0, vUv.y * 9.0);
  vec2 distanceToLine = abs(fract(grid - 0.5) - 0.5) / max(fwidth(grid), vec2(0.0001));
  float wire = 1.0 - min(min(distanceToLine.x, distanceToLine.y), 1.0);
  vec3 normal = normalize(vNormal);
  vec3 viewDirection = normalize(cameraPosition - vWorld);
  float facing = clamp(dot(normal, viewDirection), -1.0, 1.0);
  float front = smoothstep(-0.32, 0.28, facing);
  float rim = pow(1.0 - abs(facing), 2.6);

  float zero = 1.0 - smoothstep(0.012, 0.080, abs(vField));
  float crest = smoothstep(0.22, 1.0, abs(vField));
  vec3 fieldTint = mix(
    vec3(0.24, 0.78, 0.94),
    vec3(1.00, 0.66, 0.20),
    smoothstep(-0.60, 0.60, vField)
  );
  float shimmer = 0.75 + 0.25 * sin(vUv.x * 22.0 + vUv.y * 13.0 - uTime * 0.9);
  vec3 color = fieldTint * wire * (0.24 + 0.62 * crest) * (0.50 + 0.50 * front)
    + fieldTint * zero * (0.82 + 0.18 * shimmer)
    + vec3(0.52, 0.88, 0.96) * rim * 0.62
    + vec3(0.95, 0.97, 1.0) * zero * crest * 0.18
    + fieldTint * crest * 0.05;
  float alpha = uOpacity * (
    wire * 0.26 * (0.30 + 0.70 * front)
    + zero * 0.78 * (0.35 + 0.65 * front)
    + rim * 0.26
  );
  gl_FragColor = vec4(color * 1.15, alpha);
}
`;

const stressRidgeVertex = /* glsl */`
precision highp float;
uniform float uTime;
uniform float uBeatPhase;
uniform float uHarmonic;
uniform float uStanding;
uniform float uDeparturePulse;
uniform float uContrast;
uniform float uRidge;
uniform vec2 uModeA;
uniform vec2 uModeB;
uniform float uModeMix;
varying vec2 vPlate;
varying float vField;
varying float vCoordinate;
varying float vPressure;
varying vec3 vWorld;

float chladni(vec2 p, vec2 mode) {
  float mx = mode.x * 3.141592653589793 * p.x;
  float ny = mode.y * 3.141592653589793 * p.y;
  float nx = mode.y * 3.141592653589793 * p.x;
  float my = mode.x * 3.141592653589793 * p.y;
  return cos(mx) * cos(ny) - cos(nx) * cos(my);
}

void main() {
  vec3 displaced = position;
  vPlate = position.xz / 2.12;
  float field = mix(chladni(vPlate, uModeA), chladni(vPlate, uModeB), uModeMix);
  vec2 direction = normalize(mix(uModeA, uModeB, uModeMix) + vec2(0.0001));
  float coordinate = dot(vPlate, direction);
  float standing = sin(coordinate * 6.283185307179586 - uBeatPhase * 6.283185307179586);
  float standingTwo = sin(coordinate * 12.566370614359172 - uBeatPhase * 12.566370614359172);
  float pressure = uStanding * 0.60 + uDeparturePulse * 0.50 + uHarmonic * 0.25;
  float height = field * (0.030 + 0.012 * uContrast)
    + standing * (0.008 + 0.018 * pressure) * uRidge
    + standingTwo * uHarmonic * 0.006 * uRidge;
  displaced.y += height;
  vField = field;
  vCoordinate = coordinate;
  vPressure = pressure;
  vWorld = (modelMatrix * vec4(displaced, 1.0)).xyz;
  gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0);
}
`;

const stressRidgeFragment = /* glsl */`
precision highp float;
uniform float uOpacity;
uniform float uTime;
uniform float uBeatPhase;
uniform float uRidge;
uniform vec2 uModeA;
uniform vec2 uModeB;
uniform float uModeMix;
varying vec2 vPlate;
varying float vField;
varying float vCoordinate;
varying float vPressure;
varying vec3 vWorld;

void main() {
  vec3 normal = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
  if (normal.y < 0.0) normal = -normal;
  vec3 lightDirection = normalize(vec3(-0.42, 0.86, 0.38));
  vec3 viewDirection = normalize(cameraPosition - vWorld);
  float diffuse = 0.30 + 0.70 * max(dot(normal, lightDirection), 0.0);
  float rim = pow(1.0 - clamp(abs(dot(normal, viewDirection)), 0.0, 1.0), 2.0);
  float nodal = 1.0 - smoothstep(0.003, 0.014, abs(vField));
  float chroma = 1.0 - smoothstep(0.002, 0.010, abs(vField + 0.005));
  float standing = sin(vCoordinate * 6.283185307179586 - uBeatPhase * 6.283185307179586);
  float ridge = pow(0.5 + 0.5 * standing, 8.0);
  float ridgeFine = pow(0.5 + 0.5 * sin(vCoordinate * 15.707963267948966 - uTime * 1.9), 24.0);
  vec3 cool = vec3(0.20, 0.82, 0.92);
  vec3 warm = vec3(1.00, 0.68, 0.18);
  vec3 tint = mix(cool, warm, 0.5 + 0.5 * sin(vCoordinate * 3.1 + uTime * 0.22));
  float edge = 1.0 - smoothstep(0.94, 1.0, max(abs(vPlate.x), abs(vPlate.y)));
  vec3 color = tint * (nodal * 0.13 + ridge * 0.20 + ridgeFine * 0.10) * (0.45 + 0.55 * diffuse)
    + vec3(1.0, 0.92, 0.76) * chroma * 0.05
    + cool * rim * (0.28 + vPressure * 0.22);
  float alpha = uOpacity * edge * (nodal * 0.05 + ridge * 0.050 + ridgeFine * 0.022 + rim * 0.05)
    * (0.55 + vPressure * 0.55);
  gl_FragColor = vec4(color * uRidge, alpha);
}
`;

const membraneTensionVertex = /* glsl */`
precision highp float;
precision highp int;
uniform float uReveal;
uniform float uAmplitude;
uniform float uPulse;
uniform float uTime;
uniform float uWave;
uniform float uMotion;
out float vMode;
out float vRadius;
out float vAngle;

float besselJ4(float x) {
  float quarterX = x * 0.5;
  float term = quarterX * quarterX * quarterX * quarterX / 24.0;
  float sum = term;
  for (int k = 1; k < 28; k++) {
    term *= -(quarterX * quarterX) / (float(k) * float(k + 4));
    sum += term;
  }
  return sum;
}

void main() {
  vec2 p = position.xz / 2.12;
  float radius = length(p);
  float angle = atan(p.y, p.x);
  float mode = besselJ4(20.8269 * radius) * cos(4.0 * angle);
  float radialWave = sin(radius * 31.41592653589793 - uTime * 2.2)
    * sin(3.141592653589793 * radius);
  float height = mode * uAmplitude * uReveal * (1.0 + uPulse * 0.10)
    + radialWave * uWave * uMotion * 0.035 * uReveal + 0.010;
  vec3 displaced = vec3(position.x, height, position.z);
  vMode = mode;
  vRadius = radius;
  vAngle = angle;
  gl_Position = projectionMatrix * viewMatrix * (modelMatrix * vec4(displaced, 1.0));
}
`;

const membraneTensionFragment = /* glsl */`
precision highp float;
uniform float uOpacity;
uniform float uPulse;
uniform float uTime;
uniform float uWave;
uniform float uMotion;
uniform float uTension;
in float vMode;
in float vRadius;
in float vAngle;
out vec4 fragColor;

void main() {
  if (vRadius > 1.0) discard;
  float positive = smoothstep(-.08, .16, vMode);
  float contour = 1.0 - smoothstep(.008, .035, abs(fract(vMode * 8.0 + .5) - .5));
  float fine = 1.0 - smoothstep(.004, .020, abs(fract(vMode * 16.0 + .5) - .5));
  float radial = 1.0 - smoothstep(.010, .042, abs(fract(vRadius * 9.0 - uTime * .20 + uPulse * .2) - .5));
  float lobes = pow(.5 + .5 * cos(vAngle * 8.0), 12.0);
  float rim = smoothstep(.90, 1.0, vRadius);
  float tension = uTension * (.62 + .38 * sin(uTime * 1.1 + uPulse * 3.0));
  float fringe = 1.0 - smoothstep(.004, .022, abs(fract(vMode * 9.0 + .52) - .5));
  vec3 color = mix(vec3(.47, .85, .91), vec3(.95, .74, .18), positive) * contour * .30
    + vec3(.62, .82, .86) * fine * .08
    + vec3(.20, .46, .86) * radial * .20
    + vec3(.95, .73, .18) * lobes * .12
    + vec3(.46, .68, .70) * rim * .18
    + vec3(.10, .44, .58) * fringe * .05;
  float alpha = (contour * .34 + fine * .14 + radial * .20 + lobes * .10 + rim * .16 + fringe * .04)
    * uOpacity * tension * (1.0 - smoothstep(.995, 1.0, vRadius));
  fragColor = vec4(color, alpha);
}
`;

const dustVertex = /* glsl */`
uniform float uClock;
uniform float uMotion;
uniform float uOpacity;
uniform float uPixelRatio;
attribute vec3 aSeed;
attribute float aScale;
varying float vAlpha;
void main() {
  vec3 p = position;
  float drift = uMotion;
  p.x += sin(uClock * .13 + aSeed.x * 6.283185) * .16 * drift;
  p.y += sin(uClock * .09 + aSeed.y * 6.283185) * .10 * drift
    + sin(uClock * .23 + aSeed.z * 6.283185) * .02 * drift;
  p.z += cos(uClock * .11 + aSeed.z * 6.283185) * .14 * drift;
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = aScale * uPixelRatio * (16.0 / max(1.0, -mv.z))
    * (1.0 + .22 * sin(uClock * .7 + aSeed.x * 30.0) * uMotion);
  vAlpha = uOpacity * (.32 + .68 * aSeed.y);
}
`;

const dustFragment = /* glsl */`
precision highp float;
varying float vAlpha;
void main() {
  vec2 q = gl_PointCoord - .5;
  float r2 = dot(q, q);
  if (r2 > .25) discard;
  float a = (1.0 - smoothstep(.02, .25, r2)) * vAlpha;
  gl_FragColor = vec4(vec3(.60, .72, .70), a);
}
`;

type CurveSample = { x: number; z: number };
type CurveNode = { x: number; z: number; segments: number[] };

function chladniAt(x: number, z: number, mode: readonly [number, number]) {
  const m = mode[0] * Math.PI;
  const n = mode[1] * Math.PI;
  return Math.cos(m * x) * Math.cos(n * z) - Math.cos(n * x) * Math.cos(m * z);
}

function smoothCurve(points: CurveSample[], iterations = 2): CurveSample[] {
  let current = points;
  for (let iteration = 0; iteration < iterations; iteration++) {
    if (current.length < 3) break;
    const next: CurveSample[] = [current[0]];
    for (let i = 1; i < current.length; i++) {
      const a = current[i - 1];
      const b = current[i];
      next.push({ x: a.x * 0.75 + b.x * 0.25, z: a.z * 0.75 + b.z * 0.25 });
      next.push({ x: a.x * 0.25 + b.x * 0.75, z: a.z * 0.25 + b.z * 0.75 });
    }
    next.push(current[current.length - 1]);
    current = next;
  }
  return current;
}

// Marching-squares extraction of the Chladni zero set, chained into polylines.
// The longest smooth component near the plate is chosen, with the pure nodal
// diagonal as fallback for modes whose curved components are only corner lobes.
function traceNodalCurve(mode: readonly [number, number]): CurveSample[] {
  const samples = 150;
  const step = 2 / samples;
  const gridSize = samples + 1;
  const values = new Float32Array(gridSize * gridSize);
  for (let j = 0; j < gridSize; j++) {
    for (let i = 0; i < gridSize; i++) {
      values[j * gridSize + i] = chladniAt(-1 + i * step, -1 + j * step, mode);
    }
  }
  const segments: number[] = [];
  const crossing = (
    x0: number, z0: number, v0: number,
    x1: number, z1: number, v1: number,
  ): [number, number] => {
    const t = v0 / (v0 - v1);
    return [x0 + (x1 - x0) * t, z0 + (z1 - z0) * t];
  };
  for (let j = 0; j < samples; j++) {
    for (let i = 0; i < samples; i++) {
      const x0 = -1 + i * step;
      const x1 = x0 + step;
      const z0 = -1 + j * step;
      const z1 = z0 + step;
      const v00 = values[j * gridSize + i];
      const v10 = values[j * gridSize + i + 1];
      const v11 = values[(j + 1) * gridSize + i + 1];
      const v01 = values[(j + 1) * gridSize + i];
      const points: [number, number][] = [];
      if ((v00 < 0) !== (v10 < 0)) points.push(crossing(x0, z0, v00, x1, z0, v10));
      if ((v10 < 0) !== (v11 < 0)) points.push(crossing(x1, z0, v10, x1, z1, v11));
      if ((v01 < 0) !== (v11 < 0)) points.push(crossing(x1, z1, v11, x0, z1, v01));
      if ((v00 < 0) !== (v01 < 0)) points.push(crossing(x0, z1, v01, x0, z0, v00));
      if (points.length === 2) {
        segments.push(points[0][0], points[0][1], points[1][0], points[1][1]);
      } else if (points.length === 4) {
        const center = chladniAt((x0 + x1) / 2, (z0 + z1) / 2, mode);
        const pairNeighbours = (center < 0) === (v00 < 0);
        const pairs = pairNeighbours
          ? [[0, 3], [1, 2]]
          : [[0, 1], [2, 3]];
        for (const [a, b] of pairs) {
          segments.push(points[a][0], points[a][1], points[b][0], points[b][1]);
        }
      }
    }
  }

  const nodes = new Map<string, CurveNode>();
  const nodeFor = (x: number, z: number) => {
    const key = `${Math.round(x * 1e4)}:${Math.round(z * 1e4)}`;
    let node = nodes.get(key);
    if (!node) {
      node = { x, z, segments: [] };
      nodes.set(key, node);
    }
    return node;
  };
  const edges: { a: CurveNode; b: CurveNode }[] = [];
  for (let i = 0; i < segments.length; i += 4) {
    const a = nodeFor(segments[i], segments[i + 1]);
    const b = nodeFor(segments[i + 2], segments[i + 3]);
    a.segments.push(edges.length);
    b.segments.push(edges.length);
    edges.push({ a, b });
  }
  const used = new Uint8Array(edges.length);
  const extend = (start: CurveNode, prevX: number, prevZ: number) => {
    const out: CurveSample[] = [];
    let current = start;
    let dx = start.x - prevX;
    let dz = start.z - prevZ;
    let dl = Math.hypot(dx, dz) || 1;
    dx /= dl;
    dz /= dl;
    for (let guard = 0; guard < edges.length; guard++) {
      let bestDot = -2;
      let bestEdge = -1;
      let bestNode: CurveNode | null = null;
      for (const edgeIndex of current.segments) {
        if (used[edgeIndex]) continue;
        const edge = edges[edgeIndex];
        const other = edge.a === current ? edge.b : edge.a;
        const ux = other.x - current.x;
        const uz = other.z - current.z;
        const ul = Math.hypot(ux, uz) || 1;
        const dot = (dx * ux + dz * uz) / ul;
        if (dot > bestDot) {
          bestDot = dot;
          bestEdge = edgeIndex;
          bestNode = other;
        }
      }
      if (bestEdge < 0 || !bestNode) break;
      used[bestEdge] = 1;
      out.push({ x: bestNode.x, z: bestNode.z });
      dx = bestNode.x - current.x;
      dz = bestNode.z - current.z;
      dl = Math.hypot(dx, dz) || 1;
      dx /= dl;
      dz /= dl;
      const closed = bestNode === start;
      current = bestNode;
      if (closed) break;
    }
    return out;
  };

  const polylines: CurveSample[][] = [];
  for (let index = 0; index < edges.length; index++) {
    if (used[index]) continue;
    used[index] = 1;
    const edge = edges[index];
    const forward = extend(edge.b, edge.a.x, edge.a.z);
    const backward = extend(edge.a, edge.b.x, edge.b.z).reverse();
    polylines.push([
      ...backward,
      { x: edge.a.x, z: edge.a.z },
      { x: edge.b.x, z: edge.b.z },
      ...forward,
    ]);
  }

  let best: CurveSample[] | null = null;
  let bestExtent = 0;
  let bestScore = -1;
  let diagonal: CurveSample[] | null = null;
  let diagonalLength = 0;
  for (const raw of polylines) {
    const points = smoothCurve(raw);
    let length = 0;
    let diagonalHits = 0;
    let radiusSum = 0;
    let minX = 2;
    let maxX = -2;
    let minZ = 2;
    let maxZ = -2;
    for (let i = 0; i < points.length; i++) {
      const point = points[i];
      if (i > 0) length += Math.hypot(point.x - points[i - 1].x, point.z - points[i - 1].z);
      if (Math.abs(point.x - point.z) < 0.035 || Math.abs(point.x + point.z) < 0.035) diagonalHits++;
      radiusSum += Math.hypot(point.x, point.z);
      minX = Math.min(minX, point.x);
      maxX = Math.max(maxX, point.x);
      minZ = Math.min(minZ, point.z);
      maxZ = Math.max(maxZ, point.z);
    }
    if (points.length === 0) continue;
    const diagonalFraction = diagonalHits / points.length;
    const radius = radiusSum / points.length;
    const extent = Math.hypot(maxX - minX, maxZ - minZ);
    const first = points[0];
    const last = points[points.length - 1];
    const closed = Math.hypot(first.x - last.x, first.z - last.z) < 0.03;
    if (diagonalFraction < 0.55) {
      const score = length * extent * (1 - radius * 0.25) * (closed ? 2.2 : 1);
      if (score > bestScore) {
        bestScore = score;
        best = points;
        bestExtent = extent;
      }
    }
    if (diagonalFraction > 0.85 && length > 2.4 && length < 3.5 && length > diagonalLength) {
      diagonalLength = length;
      diagonal = points;
    }
  }
  if (best && bestExtent >= 0.7) return best;
  if (diagonal) return diagonal;
  if (best) return best;
  return [{ x: -0.94, z: -0.94 }, { x: 0.94, z: 0.94 }];
}

function createCurveRibbon(points: CurveSample[], y: number, halfWidth: number) {
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const count = points.length;
  for (let i = 0; i < count; i++) {
    const previous = points[Math.max(0, i - 1)];
    const next = points[Math.min(count - 1, i + 1)];
    let tx = next.x - previous.x;
    let tz = next.z - previous.z;
    const length = Math.hypot(tx, tz) || 1;
    tx /= length;
    tz /= length;
    const nx = -tz;
    const nz = tx;
    const centerX = points[i].x * PLATE_HALF;
    const centerZ = points[i].z * PLATE_HALF;
    positions.push(centerX + nx * halfWidth, y, centerZ + nz * halfWidth);
    positions.push(centerX - nx * halfWidth, y, centerZ - nz * halfWidth);
    const u = count > 1 ? i / (count - 1) : 0;
    uvs.push(u, 1, u, 0);
    if (i < count - 1) {
      const base = i * 2;
      indices.push(base, base + 1, base + 2, base + 1, base + 3, base + 2);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  return geometry;
}

function upperBound(values: readonly number[], value: number) {
  let low = 0;
  let high = values.length;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if (values[middle] <= value) low = middle + 1;
    else high = middle;
  }
  return low;
}

function lyricAt(cues: SceneContext['cues'], line: number): LyricCue | undefined {
  return cues.lyrics.find(cue => cue.line === line);
}

function keywordStart(cue: LyricCue | undefined, keyword: string) {
  return cue?.keywords.find(hit => hit.text.toUpperCase() === keyword.toUpperCase())?.start;
}

function formatCount(value: number) {
  return value.toLocaleString('en-US');
}

const smoother = (value: number) => {
  const x = clamp(value);
  return x * x * x * (x * (x * 6 - 15) + 10);
};

class VibrationScene extends BaseScene {
  id = 'S08';
  title = 'VIBRATION / ISOLATION';

  private sectionStart = 0;
  private sectionEnd = 1;
  private musicBeats: number[] = [];
  private vibrationStart = 0;
  private membraneStart = Number.POSITIVE_INFINITY;
  private completionTime = Number.POSITIVE_INFINITY;
  private returnStart = Number.POSITIVE_INFINITY;
  private isolationTime = Number.POSITIVE_INFINITY;
  private departureTimes = new Float32Array(7);
  private activeLimits = new Float32Array(6);
  private targetModeA = -1;
  private targetModeB = -1;
  private timelinePreviousMode = -1;
  private timelineCurrentMode = -1;
  private ready = false;

  private plateGroup = new THREE.Group();
  private plateVisuals: THREE.Object3D[] = [];
  private plateBodyMaterial!: THREE.MeshStandardMaterial;
  private plateSurfaceMaterial!: THREE.ShaderMaterial;
  private plateTensionMaterial!: THREE.ShaderMaterial;
  private stressRidgeMaterial!: THREE.ShaderMaterial;
  private tensionRig!: THREE.Group;
  private tensionRingMaterials: THREE.LineBasicMaterial[] = [];
  private tensionTickMaterial!: THREE.LineBasicMaterial;
  private stressCompass!: THREE.Group;
  private stressCompassMaterials: THREE.LineBasicMaterial[] = [];
  private stressReadout!: HTMLElement;
  private membraneTensionMaterial!: THREE.ShaderMaterial;
  private isolationCurves!: THREE.Group;
  private isolationCurveMaterials: THREE.LineBasicMaterial[] = [];
  private nodalHighlightGroup!: THREE.Group;
  private nodalHighlightMaterials: THREE.ShaderMaterial[] = [];
  private modeFigureGroup = new THREE.Group();
  private modeFigureMaterial!: THREE.ShaderMaterial;
  private modeFigureEchoMaterial!: THREE.ShaderMaterial;
  private modeFigureEcho!: THREE.Mesh<THREE.SphereGeometry, THREE.ShaderMaterial>;
  private modeFigureFrameMaterial!: THREE.LineBasicMaterial;
  private modeFigureLabel!: HTMLElement;
  private plateEdgeMaterial!: THREE.LineBasicMaterial;
  private plateDetailMaterial!: THREE.LineBasicMaterial;
  private nodalVolumeMaterials: THREE.ShaderMaterial[] = [];
  private nodalVolumeEdgeMaterial!: THREE.LineBasicMaterial;

  private grainGeometry = new THREE.InstancedBufferGeometry();
  private grainMaterial!: THREE.ShaderMaterial;
  private grains!: THREE.Points;
  private seedTexture!: THREE.DataTexture;
  private modeTargets: THREE.WebGLRenderTarget[] = [];
  private computePingA!: THREE.WebGLRenderTarget;
  private computePingB!: THREE.WebGLRenderTarget;
  private computeMaterial!: THREE.ShaderMaterial;
  private computeQuad!: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  private computeScene = new THREE.Scene();
  private computeCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

  private lissajousGroup = new THREE.Group();
  private lissajousMaterial!: THREE.ShaderMaterial;
  private lissajousTrailMaterials: THREE.ShaderMaterial[] = [];
  private lissajousFrame!: HoloFrame;
  private lissajousPanelMaterial!: THREE.MeshBasicMaterial;
  private lissajousAxisMaterial!: THREE.LineBasicMaterial;
  private lissajousHead = new THREE.Group();
  private lissajousHeadDot!: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>;
  private lissajousHeadRing!: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
  private lissajousGuideX!: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private lissajousGuideY!: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private lissajousProjectionX!: THREE.Mesh<THREE.CircleGeometry, THREE.MeshBasicMaterial>;
  private lissajousProjectionY!: THREE.Mesh<THREE.CircleGeometry, THREE.MeshBasicMaterial>;
  private lissajousPhaseLabel!: HTMLElement;
  private lissajousHeadPoint = new THREE.Vector3();

  private membraneGroup = new THREE.Group();
  private membraneMaterial!: THREE.ShaderMaterial;
  private membraneDiskMaterial!: THREE.MeshBasicMaterial;
  private membraneRimMaterial!: THREE.LineBasicMaterial;
  private membraneTickMaterial!: THREE.LineBasicMaterial;
  private membraneContourMaterial!: THREE.ShaderMaterial;
  private depthGrid!: DepthGrid;
  private orbitalRig!: OrbitalRig;
  private dustMaterial!: THREE.ShaderMaterial;
  private dust!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private isolationHalo!: THREE.Sprite;
  private isolationHaloWide!: THREE.Sprite;

  private grainCountLabel!: HTMLElement;
  private chladniEquation!: HTMLElement;
  private modeLabel!: HTMLElement;
  private modeTimelineHeading!: HTMLElement;
  private modeTimeline!: HTMLElement;
  private modeTimelineItems: HTMLElement[] = [];
  private heatLegend!: HTMLElement;
  private crossSectionLabel!: HTMLElement;
  private departureLegend!: HTMLElement;
  private lissajousLabel!: HTMLElement;
  private lissajousRatioLabel!: HTMLElement;
  private lissajousHarmonicLabel!: HTMLElement;
  private membraneEquation!: HTMLElement;
  private membraneMetaLabel!: HTMLElement;
  private membraneZeroLabel!: HTMLElement;
  private cameraPhaseLabel!: HTMLElement;
  private topRule?: HTMLElement | null;
  private sectionIndex?: HTMLElement | null;

  constructor() {
    super(true, 39);
    this.scene.background = new THREE.Color('#04070a');
    this.buildGrains();
    this.buildPlate();
    this.buildLissajous();
    this.buildMembrane();
    this.buildDepthDecorations();
    this.addDisposer(() => {
      this.lissajousFrame.dispose();
      this.depthGrid.dispose();
      this.orbitalRig.dispose();
    });
  }

  private buildGpuTargets(renderer: THREE.WebGLRenderer): void {
    if (!renderer.extensions.has('EXT_color_buffer_float')) {
      throw new Error('S08 requires WebGL2 EXT_color_buffer_float for one-million-grain GPGPU targets');
    }
    const size = GPU_TARGET_SIZE;
    const random = mulberry32(0x08c11ad);
    const seeds = new Float32Array(size * size * 4);
    for (let i = 0; i < size * size; i++) {
      seeds[i * 4] = random();
      seeds[i * 4 + 1] = random();
      seeds[i * 4 + 2] = 0;
      seeds[i * 4 + 3] = 1;
    }
    this.seedTexture = new THREE.DataTexture(seeds, size, size, THREE.RGBAFormat, THREE.FloatType);
    this.seedTexture.minFilter = THREE.NearestFilter;
    this.seedTexture.magFilter = THREE.NearestFilter;
    this.seedTexture.generateMipmaps = false;
    this.seedTexture.needsUpdate = true;

    const options: THREE.RenderTargetOptions = {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: false,
      stencilBuffer: false,
    };
    this.computePingA = new THREE.WebGLRenderTarget(size, size, options);
    this.computePingB = new THREE.WebGLRenderTarget(size, size, options);
    this.modeTargets = CHLADNI_MODES.map(() => new THREE.WebGLRenderTarget(size, size, options));
    this.computeMaterial = new THREE.ShaderMaterial({
      vertexShader: nodalComputeVertex,
      fragmentShader: nodalComputeFragment,
      uniforms: { uInput: { value: null }, uMode: { value: new THREE.Vector2(2, 3) } },
      depthTest: false,
      depthWrite: false,
    });
    this.computeQuad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.computeMaterial);
    this.computeQuad.frustumCulled = false;
    this.computeScene.add(this.computeQuad);

    const previousTarget = renderer.getRenderTarget();
    for (let modeIndex = 0; modeIndex < CHLADNI_MODES.length; modeIndex++) {
      const mode = CHLADNI_MODES[modeIndex];
      this.computeMaterial.uniforms.uMode.value.set(mode[0], mode[1]);
      let input: THREE.Texture = this.seedTexture;
      for (let step = 0; step < 12; step++) {
        const output = step === 11
          ? this.modeTargets[modeIndex]
          : step % 2 === 0 ? this.computePingA : this.computePingB;
        this.computeMaterial.uniforms.uInput.value = input;
        renderer.setRenderTarget(output);
        renderer.render(this.computeScene, this.computeCamera);
        input = output.texture;
      }
    }
    renderer.setRenderTarget(previousTarget);
    this.computePingA.dispose();
    this.computePingB.dispose();
    this.computeQuad.geometry.dispose();
    this.computeMaterial.dispose();
    this.computeScene.clear();
    this.grainMaterial.uniforms.uSeedTexture.value = this.seedTexture;
    this.grainMaterial.uniforms.uTargetA.value = this.modeTargets[0].texture;
    this.grainMaterial.uniforms.uTargetB.value = this.modeTargets[0].texture;
    this.addDisposer(() => {
      this.seedTexture.dispose();
      this.modeTargets.forEach(target => target.dispose());
    });
  }

  private buildGrains() {
    this.grainGeometry.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0], 3));
    this.grainGeometry.instanceCount = GRAIN_COUNT;

    this.grainMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: grainVertex,
      fragmentShader: grainFragment,
      uniforms: {
        uTime: { value: 0 },
        uClock: { value: 0 },
        uPixelRatio: { value: 1 },
        uOpacity: { value: 1 },
        uSettle: { value: 0 },
        uScatterDuration: { value: 1.18 },
        uIsolation: { value: 0 },
        uIsolationFocus: { value: 0 },
        uAudio: { value: 0 },
        uTreble: { value: 0 },
        uOnset: { value: 0 },
        uMotion: { value: 1 },
        uAspect: { value: 1 },
        uBeatPhase: { value: 0 },
        uHarmonic: { value: 0 },
        uStanding: { value: 0 },
        uDeparturePulse: { value: 0 },
        uContrast: { value: 1 },
        uGlint: { value: 1 },
        uCurveEra: { value: 0 },
        uModeA: { value: new THREE.Vector2(2, 3) },
        uModeB: { value: new THREE.Vector2(2, 3) },
        uModeMix: { value: 1 },
        uSeedTexture: { value: null },
        uTargetA: { value: null },
        uTargetB: { value: null },
        uActiveLimits: { value: this.activeLimits },
        uDepartureTimes: { value: this.departureTimes },
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.NormalBlending,
    });

    this.grains = new THREE.Points(this.grainGeometry, this.grainMaterial);
    this.grains.frustumCulled = false;
    this.grains.renderOrder = 4;
    this.plateGroup.add(this.grains);
    this.root.add(this.plateGroup);
  }

  private buildPlate() {
    this.plateGroup.position.x = PLATE_X;

    const halfBody = PLATE_HALF + 0.05;
    const cornerRadius = 0.065;
    const bodyShape = new THREE.Shape();
    bodyShape.moveTo(-halfBody + cornerRadius, -halfBody);
    bodyShape.lineTo(halfBody - cornerRadius, -halfBody);
    bodyShape.quadraticCurveTo(halfBody, -halfBody, halfBody, -halfBody + cornerRadius);
    bodyShape.lineTo(halfBody, halfBody - cornerRadius);
    bodyShape.quadraticCurveTo(halfBody, halfBody, halfBody - cornerRadius, halfBody);
    bodyShape.lineTo(-halfBody + cornerRadius, halfBody);
    bodyShape.quadraticCurveTo(-halfBody, halfBody, -halfBody, halfBody - cornerRadius);
    bodyShape.lineTo(-halfBody, -halfBody + cornerRadius);
    bodyShape.quadraticCurveTo(-halfBody, -halfBody, -halfBody + cornerRadius, -halfBody);
    const bodyGeometry = new THREE.ExtrudeGeometry(bodyShape, {
      depth: 0.13,
      steps: 1,
      bevelEnabled: true,
      bevelSegments: 2,
      bevelSize: 0.016,
      bevelThickness: 0.018,
      curveSegments: 3,
    });
    bodyGeometry.rotateX(-Math.PI / 2);
    this.plateBodyMaterial = new THREE.MeshStandardMaterial({
      color: '#0a1218',
      metalness: 0.72,
      roughness: 0.43,
      transparent: true,
      opacity: 1,
      depthWrite: false,
    });
    const body = new THREE.Mesh(bodyGeometry, this.plateBodyMaterial);
    body.position.y = -0.165;
    body.renderOrder = 0;
    this.plateGroup.add(body);
    this.plateVisuals.push(body);

    const surfaceGeometry = new THREE.PlaneGeometry(PLATE_HALF * 2, PLATE_HALF * 2, 1, 1);
    surfaceGeometry.rotateX(-Math.PI / 2);
    this.plateSurfaceMaterial = new THREE.ShaderMaterial({
      vertexShader: plateVertex,
      fragmentShader: plateFragment,
      uniforms: {
        uTime: { value: 0 },
        uOpacity: { value: 1 },
        uPulse: { value: 0 },
        uScan: { value: 0 },
        uAudio: { value: 0 },
        uMotion: { value: 1 },
        uBeatPhase: { value: 0 },
        uHarmonic: { value: 0 },
        uStanding: { value: 0 },
        uDeparturePulse: { value: 0 },
        uContrast: { value: 1 },
        uCurveEra: { value: 0 },
        uDrama: { value: 0 },
        uDepartureTimes: { value: this.departureTimes },
        uModeA: { value: new THREE.Vector2(2, 3) },
        uModeB: { value: new THREE.Vector2(2, 3) },
        uModeMix: { value: 1 },
      },
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const surface = new THREE.Mesh(surfaceGeometry, this.plateSurfaceMaterial);
    surface.position.y = 0.008;
    surface.renderOrder = 1;
    this.plateGroup.add(surface);
    this.plateVisuals.push(surface);

    this.plateEdgeMaterial = new THREE.LineBasicMaterial({
      color: '#8ba7aa',
      transparent: true,
      opacity: 0.48,
      depthWrite: false,
    });
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(bodyGeometry), this.plateEdgeMaterial);
    edges.position.copy(body.position);
    edges.renderOrder = 2;
    this.plateGroup.add(edges);
    this.plateVisuals.push(edges);

    const bracket = 0.22;
    const inset = PLATE_HALF - 0.06;
    const y = 0.032;
    const bracketPositions = [
      -inset, y, -inset, -inset + bracket, y, -inset,
      -inset, y, -inset, -inset, y, -inset + bracket,
      inset, y, -inset, inset - bracket, y, -inset,
      inset, y, -inset, inset, y, -inset + bracket,
      -inset, y, inset, -inset + bracket, y, inset,
      -inset, y, inset, -inset, y, inset - bracket,
      inset, y, inset, inset - bracket, y, inset,
      inset, y, inset, inset, y, inset - bracket,
    ];
    const bracketGeometry = new THREE.BufferGeometry();
    bracketGeometry.setAttribute('position', new THREE.Float32BufferAttribute(bracketPositions, 3));
    this.plateDetailMaterial = new THREE.LineBasicMaterial({
      color: '#d9d1b8',
      transparent: true,
      opacity: 0.58,
      depthWrite: false,
    });
    const brackets = new THREE.LineSegments(bracketGeometry, this.plateDetailMaterial);
    brackets.renderOrder = 3;
    this.plateGroup.add(brackets);
    this.plateVisuals.push(brackets);

    this.root.add(new THREE.AmbientLight('#9db4c4', 0.72));
    const keyLight = new THREE.DirectionalLight('#fff0d2', 2.1);
    keyLight.position.set(-3, 6, 4);
    this.root.add(keyLight);
    this.buildNodalVolume();
    this.buildPlateTension();
    this.buildStressRidge();
    this.buildTensionRig();
    this.buildIsolationCurves();
    this.buildIsolationHalo();
    this.buildNodalHighlight();
    this.buildModeFigure();
  }

  private buildStressRidge() {
    const geometry = new THREE.PlaneGeometry(PLATE_HALF * 2, PLATE_HALF * 2, 128, 128);
    geometry.rotateX(-Math.PI / 2);
    this.stressRidgeMaterial = new THREE.ShaderMaterial({
      vertexShader: stressRidgeVertex,
      fragmentShader: stressRidgeFragment,
      uniforms: {
        uTime: this.plateSurfaceMaterial.uniforms.uTime,
        uOpacity: { value: 0 },
        uBeatPhase: this.plateSurfaceMaterial.uniforms.uBeatPhase,
        uHarmonic: this.plateSurfaceMaterial.uniforms.uHarmonic,
        uStanding: this.plateSurfaceMaterial.uniforms.uStanding,
        uDeparturePulse: this.plateSurfaceMaterial.uniforms.uDeparturePulse,
        uContrast: this.plateSurfaceMaterial.uniforms.uContrast,
        uRidge: { value: 1 },
        uModeA: this.plateSurfaceMaterial.uniforms.uModeA,
        uModeB: this.plateSurfaceMaterial.uniforms.uModeB,
        uModeMix: this.plateSurfaceMaterial.uniforms.uModeMix,
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
    });
    const mesh = new THREE.Mesh(geometry, this.stressRidgeMaterial);
    mesh.position.y = 0.006;
    mesh.renderOrder = 2;
    mesh.frustumCulled = false;
    this.plateGroup.add(mesh);
    this.plateVisuals.push(mesh);
  }

  private buildTensionRig() {
    this.tensionRig = new THREE.Group();
    this.tensionRig.position.y = 0.010;
    this.plateGroup.add(this.tensionRig);

    const addRing = (radius: number, color: string, opacity: number, segments: number) => {
      const points: THREE.Vector3[] = [];
      for (let i = 0; i < segments; i++) {
        const angle = i / segments * TAU;
        points.push(new THREE.Vector3(Math.cos(angle) * radius, 0, Math.sin(angle) * radius));
      }
      const material = new THREE.LineBasicMaterial({
        color, transparent: true, opacity, depthWrite: false, depthTest: false,
        blending: THREE.AdditiveBlending, toneMapped: false,
      });
      const loop = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(points), material);
      loop.frustumCulled = false;
      loop.renderOrder = 13;
      this.tensionRig.add(loop);
      this.tensionRingMaterials.push(material);
    };
    addRing(PLATE_HALF + 0.14, '#59d7e2', 0.34, 256);
    addRing(PLATE_HALF + 0.24, '#e6b52e', 0.20, 256);
    addRing(PLATE_HALF + 0.32, '#a8c2c0', 0.10, 256);

    const tickPositions: number[] = [];
    for (let i = 0; i < 64; i++) {
      const angle = i / 64 * TAU;
      const long = i % 8 === 0;
      const inner = PLATE_HALF + 0.13;
      const outer = inner + (long ? 0.15 : 0.075);
      tickPositions.push(
        Math.cos(angle) * inner, 0, Math.sin(angle) * inner,
        Math.cos(angle) * outer, 0, Math.sin(angle) * outer,
      );
    }
    const tickGeometry = new THREE.BufferGeometry();
    tickGeometry.setAttribute('position', new THREE.Float32BufferAttribute(tickPositions, 3));
    this.tensionTickMaterial = new THREE.LineBasicMaterial({
      color: '#cfe9e6', transparent: true, opacity: 0.16, depthWrite: false,
      depthTest: false, blending: THREE.AdditiveBlending, toneMapped: false,
    });
    const ticks = new THREE.LineSegments(tickGeometry, this.tensionTickMaterial);
    ticks.frustumCulled = false;
    ticks.renderOrder = 13;
    this.tensionRig.add(ticks);

    // Stress compass: paired arrows outside the rim point along the modal
    // vector (the principal stress direction for the driven plate).
    this.stressCompass = new THREE.Group();
    const compassMaterial = () => new THREE.LineBasicMaterial({
      color: '#e6b52e', transparent: true, opacity: 0, depthWrite: false,
      depthTest: false, blending: THREE.AdditiveBlending, toneMapped: false,
    });
    const compass = (direction: number) => {
      const material = compassMaterial();
      const start = (PLATE_HALF + 0.30) * direction;
      const end = (PLATE_HALF + 0.66) * direction;
      const points = [
        new THREE.Vector3(start, 0, 0), new THREE.Vector3(end, 0, 0),
        new THREE.Vector3(end - 0.11 * direction, 0, 0.075),
        new THREE.Vector3(end, 0, 0),
        new THREE.Vector3(end - 0.11 * direction, 0, -0.075),
      ];
      const geometry = new THREE.BufferGeometry().setFromPoints(points);
      const line = new THREE.LineSegments(geometry, material);
      line.frustumCulled = false;
      line.renderOrder = 13;
      this.stressCompass.add(line);
      this.stressCompassMaterials.push(material);
    };
    compass(1);
    compass(-1);
    this.tensionRig.add(this.stressCompass);
    this.tensionRig.visible = false;
  }

  private buildPlateTension() {
    const geometry = new THREE.PlaneGeometry(PLATE_HALF * 2, PLATE_HALF * 2);
    geometry.rotateX(-Math.PI / 2);
    this.plateTensionMaterial = new THREE.ShaderMaterial({
      vertexShader: plateTensionVertex,
      fragmentShader: plateTensionFragment,
      uniforms: {
        uTime: this.plateSurfaceMaterial.uniforms.uTime,
        uOpacity: { value: 0 },
        uBeatPhase: this.plateSurfaceMaterial.uniforms.uBeatPhase,
        uHarmonic: this.plateSurfaceMaterial.uniforms.uHarmonic,
        uDeparturePulse: this.plateSurfaceMaterial.uniforms.uDeparturePulse,
        uTension: { value: 0 },
        uMotion: this.plateSurfaceMaterial.uniforms.uMotion,
        uCurveEra: this.plateSurfaceMaterial.uniforms.uCurveEra,
        uModeA: this.plateSurfaceMaterial.uniforms.uModeA,
        uModeB: this.plateSurfaceMaterial.uniforms.uModeB,
        uModeMix: this.plateSurfaceMaterial.uniforms.uModeMix,
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
    });
    const mesh = new THREE.Mesh(geometry, this.plateTensionMaterial);
    mesh.position.y = 0.018;
    mesh.renderOrder = 2;
    this.plateGroup.add(mesh);
    this.plateVisuals.push(mesh);
  }

  private buildIsolationCurves() {
    this.isolationCurves = new THREE.Group();
    this.isolationCurves.renderOrder = 14;
    this.plateGroup.add(this.isolationCurves);
    const addCurve = (points: THREE.Vector3[], color: string, width: number) => {
      const material = new THREE.LineBasicMaterial({
        color, transparent: true, opacity: 0, depthWrite: false, depthTest: false,
        blending: THREE.AdditiveBlending, toneMapped: false,
      });
      const geometry = new THREE.BufferGeometry().setFromPoints(points);
      const curve = new THREE.Line(geometry, material);
      curve.frustumCulled = false;
      curve.renderOrder = 15 + this.isolationCurveMaterials.length;
      this.isolationCurves.add(curve);
      this.isolationCurveMaterials.push(material);
      material.linewidth = width;
      return curve;
    };
    const spine: THREE.Vector3[] = [];
    for (let i = 0; i <= 64; i++) {
      const x = -0.62 + i / 64 * 1.24;
      spine.push(new THREE.Vector3(x, 0.084, Math.sin(x * 7.4) * 0.055));
    }
    addCurve(spine, '#ffe9c2', 1);
    const arcPoints = (radius: number) => {
      const points: THREE.Vector3[] = [];
      for (let i = 0; i <= 96; i++) {
        const angle = i / 96 * TAU;
        points.push(new THREE.Vector3(Math.cos(angle) * radius, 0.086, Math.sin(angle) * radius));
      }
      return points;
    };
    addCurve(arcPoints(0.22), '#47d5e8', 1);
    addCurve(arcPoints(0.42), '#e6b52e', 1);
    this.isolationCurves.visible = false;
  }

  private buildNodalHighlight() {
    // One extracted nodal polyline per mode, crossfaded with the beat-locked
    // mode morph. The ribbon carries a gold core and a cyan caustic rim.
    this.nodalHighlightGroup = new THREE.Group();
    this.nodalHighlightGroup.visible = false;
    this.plateGroup.add(this.nodalHighlightGroup);
    for (const mode of CHLADNI_MODES) {
      const geometry = createCurveRibbon(traceNodalCurve(mode), 0.048, 0.052);
      const material = new THREE.ShaderMaterial({
        vertexShader: nodalRibbonVertex,
        fragmentShader: nodalRibbonFragment,
        uniforms: {
          uOpacity: { value: 0 },
          uTime: this.plateSurfaceMaterial.uniforms.uTime,
          uBeatPhase: this.plateSurfaceMaterial.uniforms.uBeatPhase,
          uHarmonic: this.plateSurfaceMaterial.uniforms.uHarmonic,
        },
        transparent: true,
        depthWrite: false,
        depthTest: false,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
        toneMapped: false,
      });
      const ribbon = new THREE.Mesh(geometry, material);
      ribbon.frustumCulled = false;
      ribbon.renderOrder = 17;
      this.nodalHighlightGroup.add(ribbon);
      this.nodalHighlightMaterials.push(material);
    }
  }

  private buildModeFigure() {
    // A floating wireframe globe of the same (m,n) field: the Chladni zero set
    // is wrapped into longitude/latitude, so its nodal curves travel over the
    // sphere. A dark inner shell hides the far-side wires for a solid read.
    this.modeFigureGroup.position.set(PLATE_X + 0.27, 1.04, -0.30);
    this.modeFigureGroup.rotation.set(0.32, 0.30, 0);
    this.modeFigureGroup.visible = false;

    const shell = new THREE.Mesh(
      new THREE.SphereGeometry(MODE_FIGURE_RADIUS * 0.92, 32, 20),
      new THREE.MeshBasicMaterial({
        color: '#06131a', transparent: true, opacity: 0.62,
        depthWrite: true, side: THREE.FrontSide, toneMapped: false,
      }),
    );
    shell.frustumCulled = false;
    shell.renderOrder = 6;
    this.modeFigureGroup.add(shell);

    const geometry = new THREE.SphereGeometry(MODE_FIGURE_RADIUS, 48, 32);
    this.modeFigureMaterial = new THREE.ShaderMaterial({
      vertexShader: modeFigureVertex,
      fragmentShader: modeFigureFragment,
      uniforms: {
        uReveal: { value: 0 },
        uOpacity: { value: 0 },
        uAmp: { value: 0.09 },
        uTime: this.plateSurfaceMaterial.uniforms.uTime,
        uBeatPhase: this.plateSurfaceMaterial.uniforms.uBeatPhase,
        uPulse: this.plateSurfaceMaterial.uniforms.uPulse,
        uHarmonic: this.plateSurfaceMaterial.uniforms.uHarmonic,
        uModeA: this.plateSurfaceMaterial.uniforms.uModeA,
        uModeB: this.plateSurfaceMaterial.uniforms.uModeB,
        uModeMix: this.plateSurfaceMaterial.uniforms.uModeMix,
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      toneMapped: false,
    });
    const surface = new THREE.Mesh(geometry, this.modeFigureMaterial);
    surface.frustumCulled = false;
    surface.renderOrder = 8;
    this.modeFigureGroup.add(surface);

    // One beat-locked afterimage shell: the same globe wireframe/curves, scaled
    // outward and faded within ~0.36 s of each mode transition.
    this.modeFigureEchoMaterial = new THREE.ShaderMaterial({
      vertexShader: modeFigureVertex,
      fragmentShader: modeFigureFragment,
      uniforms: {
        uReveal: { value: 1 },
        uOpacity: { value: 0 },
        uAmp: { value: 0.09 },
        uTime: this.plateSurfaceMaterial.uniforms.uTime,
        uBeatPhase: this.plateSurfaceMaterial.uniforms.uBeatPhase,
        uPulse: this.plateSurfaceMaterial.uniforms.uPulse,
        uHarmonic: this.plateSurfaceMaterial.uniforms.uHarmonic,
        uModeA: this.plateSurfaceMaterial.uniforms.uModeA,
        uModeB: this.plateSurfaceMaterial.uniforms.uModeB,
        uModeMix: this.plateSurfaceMaterial.uniforms.uModeMix,
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      toneMapped: false,
    });
    this.modeFigureEcho = new THREE.Mesh(geometry, this.modeFigureEchoMaterial);
    this.modeFigureEcho.frustumCulled = false;
    this.modeFigureEcho.renderOrder = 9;
    this.modeFigureEcho.visible = false;
    this.modeFigureGroup.add(this.modeFigureEcho);

    const radius = MODE_FIGURE_RADIUS * 1.04;
    const segments = 96;
    const frame: number[] = [];
    for (let i = 0; i < segments; i++) {
      const a0 = i / segments * TAU;
      const a1 = (i + 1) / segments * TAU;
      // Equator ring.
      frame.push(
        Math.cos(a0) * radius, 0, Math.sin(a0) * radius,
        Math.cos(a1) * radius, 0, Math.sin(a1) * radius,
      );
      // Meridian ring in the vertical plane.
      frame.push(
        Math.cos(a0) * radius, Math.sin(a0) * radius, 0,
        Math.cos(a1) * radius, Math.sin(a1) * radius, 0,
      );
    }
    const axis = radius * 1.16;
    frame.push(0, -axis, 0, 0, axis, 0);
    for (const y of [-radius, radius]) {
      frame.push(-0.055, y, 0, 0.055, y, 0);
      frame.push(0, y, -0.055, 0, y, 0.055);
    }
    const frameGeometry = new THREE.BufferGeometry();
    frameGeometry.setAttribute('position', new THREE.Float32BufferAttribute(frame, 3));
    this.modeFigureFrameMaterial = new THREE.LineBasicMaterial({
      color: '#6fd3df', transparent: true, opacity: 0, depthWrite: false,
      depthTest: true, blending: THREE.AdditiveBlending, toneMapped: false,
    });
    const frameLines = new THREE.LineSegments(frameGeometry, this.modeFigureFrameMaterial);
    frameLines.frustumCulled = false;
    frameLines.renderOrder = 8;
    this.modeFigureGroup.add(frameLines);
    this.root.add(this.modeFigureGroup);
  }

  private buildIsolationHalo() {
    // A soft, hollow afterimage ring: bright enough to read as one grain's
    // aura, with no core that could be mistaken for a second grain.
    const texture = this.canvasTexture(256, 256, c => {
      c.clearRect(0, 0, 256, 256);
      const gradient = c.createRadialGradient(128, 128, 8, 128, 128, 126);
      gradient.addColorStop(0, 'rgba(255,244,214,0)');
      gradient.addColorStop(.28, 'rgba(255,240,205,.02)');
      gradient.addColorStop(.45, 'rgba(255,232,188,.22)');
      gradient.addColorStop(.57, 'rgba(255,224,174,.16)');
      gradient.addColorStop(.74, 'rgba(120,210,224,.05)');
      gradient.addColorStop(1, 'rgba(120,210,224,0)');
      c.fillStyle = gradient;
      c.fillRect(0, 0, 256, 256);
    });
    const make = (scale: number, opacity: number, rotation: number) => {
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
        map: texture, color: '#ffe9c2', transparent: true, opacity: 0,
        depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending,
        toneMapped: false, rotation,
      }));
      sprite.scale.set(scale, scale, 1);
      sprite.position.set(0, 0.075, 0.02);
      sprite.renderOrder = 20;
      sprite.visible = false;
      this.plateGroup.add(sprite);
      return sprite;
    };
    this.isolationHalo = make(0.3, 0.34, 0.2);
    this.isolationHaloWide = make(0.52, 0.1, -0.35);
  }

  private buildNodalVolume() {
    const volume = new THREE.Group();
    const planeGeometry = new THREE.PlaneGeometry(PLATE_HALF * 1.86, PLATE_HALF * 1.86, 32, 32);
    planeGeometry.rotateX(-Math.PI / 2);
    const layers = 6;
    this.nodalVolumeMaterials = Array.from({ length: layers }, (_, layer) => {
      const material = new THREE.ShaderMaterial({
        vertexShader: nodalVolumeVertex,
        fragmentShader: nodalVolumeFragment,
        uniforms: {
          uTime: this.plateSurfaceMaterial.uniforms.uTime,
          uOpacity: { value: 0 },
          uScan: this.plateSurfaceMaterial.uniforms.uScan,
          uAudio: this.plateSurfaceMaterial.uniforms.uAudio,
          uMotion: this.plateSurfaceMaterial.uniforms.uMotion,
          uBeatPhase: this.plateSurfaceMaterial.uniforms.uBeatPhase,
          uHarmonic: this.plateSurfaceMaterial.uniforms.uHarmonic,
          uStanding: this.plateSurfaceMaterial.uniforms.uStanding,
          uDeparturePulse: this.plateSurfaceMaterial.uniforms.uDeparturePulse,
          uContrast: this.plateSurfaceMaterial.uniforms.uContrast,
          uDepartureTimes: this.plateSurfaceMaterial.uniforms.uDepartureTimes,
          uModeA: this.plateSurfaceMaterial.uniforms.uModeA,
          uModeB: this.plateSurfaceMaterial.uniforms.uModeB,
          uModeMix: this.plateSurfaceMaterial.uniforms.uModeMix,
          uLayer: { value: layer / (layers - 1) },
        },
        transparent: true,
        depthWrite: false,
        depthTest: true,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
      });
      const slice = new THREE.Mesh(planeGeometry, material);
      slice.position.y = 0.085 + layer * 0.088;
      slice.renderOrder = 2;
      volume.add(slice);
      return material;
    });

    const half = PLATE_HALF * 0.93;
    const bottom = 0.075;
    const top = 0.60;
    const cagePositions = [
      -half, bottom, -half, half, bottom, -half,
      half, bottom, -half, half, bottom, half,
      half, bottom, half, -half, bottom, half,
      -half, bottom, half, -half, bottom, -half,
      -half, top, -half, half, top, -half,
      half, top, -half, half, top, half,
      half, top, half, -half, top, half,
      -half, top, half, -half, top, -half,
      -half, bottom, -half, -half, top, -half,
      half, bottom, -half, half, top, -half,
      half, bottom, half, half, top, half,
      -half, bottom, half, -half, top, half,
    ];
    const cageGeometry = new THREE.BufferGeometry();
    cageGeometry.setAttribute('position', new THREE.Float32BufferAttribute(cagePositions, 3));
    this.nodalVolumeEdgeMaterial = new THREE.LineBasicMaterial({
      color: '#5d9ca3',
      transparent: true,
      opacity: 0,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const cage = new THREE.LineSegments(cageGeometry, this.nodalVolumeEdgeMaterial);
    cage.renderOrder = 2;
    volume.add(cage);
    this.plateGroup.add(volume);
    this.plateVisuals.push(volume);
  }

  private buildLissajous() {
    const segments = 768;
    const sides = 6;
    const vertexCount = (segments + 1) * (sides + 1);
    const positions = new Float32Array(vertexCount * 3);
    const uvs = new Float32Array(vertexCount * 2);
    const indices: number[] = [];
    for (let i = 0; i <= segments; i++) {
      for (let j = 0; j <= sides; j++) {
        const vertex = i * (sides + 1) + j;
        uvs[vertex * 2] = i / segments;
        uvs[vertex * 2 + 1] = j / sides;
        if (i < segments && j < sides) {
          const a = vertex;
          const b = vertex + sides + 1;
          indices.push(a, b, a + 1, b, b + 1, a + 1);
        }
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geometry.setIndex(indices);

    this.lissajousMaterial = new THREE.ShaderMaterial({
      vertexShader: lissajousVertex,
      fragmentShader: lissajousFragment,
      uniforms: {
        uRatioA: { value: new THREE.Vector2(1, 1) },
        uRatioB: { value: new THREE.Vector2(1, 1) },
        uRatioMix: { value: 1 },
        uPhase: { value: 0 },
        uPhaseDelay: { value: 0 },
        uTime: { value: 0 },
        uAfterglow: { value: 0 },
        uOpacity: { value: 1 },
        uPulse: { value: 0 },
        uRadius: { value: 0.009 },
        uBeatPhase: { value: 0 },
        uHarmonic: { value: 0 },
        uMotion: { value: 1 },
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.AdditiveBlending,
    });
    const trace = new THREE.Mesh(geometry, this.lissajousMaterial);
    trace.frustumCulled = false;
    trace.renderOrder = 7;
    this.lissajousGroup.add(trace);

    this.lissajousTrailMaterials = [0.18, 0.46].map(delay => {
      const material = this.lissajousMaterial.clone();
      material.uniforms.uRatioA = this.lissajousMaterial.uniforms.uRatioA;
      material.uniforms.uRatioB = this.lissajousMaterial.uniforms.uRatioB;
      material.uniforms.uRatioMix = this.lissajousMaterial.uniforms.uRatioMix;
      material.uniforms.uPhase = this.lissajousMaterial.uniforms.uPhase;
      material.uniforms.uTime = this.lissajousMaterial.uniforms.uTime;
      material.uniforms.uPulse = this.lissajousMaterial.uniforms.uPulse;
      material.uniforms.uBeatPhase = this.lissajousMaterial.uniforms.uBeatPhase;
      material.uniforms.uHarmonic = this.lissajousMaterial.uniforms.uHarmonic;
      material.uniforms.uMotion = this.lissajousMaterial.uniforms.uMotion;
      material.uniforms.uPhaseDelay.value = delay;
      material.uniforms.uAfterglow.value = 1;
      material.uniforms.uOpacity.value = 0;
      material.uniforms.uRadius.value = delay < 0.3 ? 0.022 : 0.040;
      const afterglow = new THREE.Mesh(geometry, material);
      afterglow.frustumCulled = false;
      afterglow.renderOrder = 6;
      this.lissajousGroup.add(afterglow);
      return material;
    });

    const panelGeometry = new THREE.PlaneGeometry(2.52, 2.52);
    this.lissajousPanelMaterial = new THREE.MeshBasicMaterial({
      color: '#071018',
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const panel = new THREE.Mesh(panelGeometry, this.lissajousPanelMaterial);
    panel.position.z = -0.035;
    panel.renderOrder = 5;
    this.lissajousGroup.add(panel);

    this.lissajousFrame = new HoloFrame(this.scene, 2.58, 2.58, '#6f9caa');
    this.lissajousGroup.add(this.lissajousFrame.group);
    this.lissajousFrame.group.position.z = -0.085;
    this.lissajousFrame.group.traverse(object => { object.renderOrder = 5; });

    const axisGeometry = new THREE.BufferGeometry();
    axisGeometry.setAttribute('position', new THREE.Float32BufferAttribute([
      -1.06, 0, 0, 1.06, 0, 0,
      0, -1.06, 0, 0, 1.06, 0,
    ], 3));
    this.lissajousAxisMaterial = new THREE.LineBasicMaterial({
      color: '#6f9caa',
      transparent: true,
      opacity: 0.22,
      depthWrite: false,
      depthTest: true,
    });
    const axes = new THREE.LineSegments(axisGeometry, this.lissajousAxisMaterial);
    axes.renderOrder = 6;
    this.lissajousGroup.add(axes);

    const guideMaterial = () => new THREE.LineBasicMaterial({
      color: '#6f9caa',
      transparent: true,
      opacity: 0,
      depthWrite: false,
      depthTest: false,
      blending: THREE.AdditiveBlending,
    });
    this.lissajousGuideX = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      guideMaterial(),
    );
    this.lissajousGuideY = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      guideMaterial(),
    );
    this.lissajousGuideX.renderOrder = 6;
    this.lissajousGuideY.renderOrder = 6;
    this.lissajousProjectionX = new THREE.Mesh(
      new THREE.CircleGeometry(0.018, 14),
      new THREE.MeshBasicMaterial({ color: '#77d9e8', transparent: true, opacity: 0, depthWrite: false, depthTest: false }),
    );
    this.lissajousProjectionY = new THREE.Mesh(
      new THREE.CircleGeometry(0.018, 14),
      new THREE.MeshBasicMaterial({ color: '#77d9e8', transparent: true, opacity: 0, depthWrite: false, depthTest: false }),
    );
    this.lissajousProjectionX.renderOrder = 7;
    this.lissajousProjectionY.renderOrder = 7;
    this.lissajousHeadDot = new THREE.Mesh(
      new THREE.SphereGeometry(0.032, 16, 10),
      new THREE.MeshBasicMaterial({ color: '#f2eee3', transparent: true, opacity: 0, depthWrite: false, depthTest: false }),
    );
    this.lissajousHeadRing = new THREE.Mesh(
      new THREE.RingGeometry(0.05, 0.062, 32),
      new THREE.MeshBasicMaterial({
        color: '#e6b52e', transparent: true, opacity: 0, depthWrite: false,
        depthTest: false, blending: THREE.AdditiveBlending,
      }),
    );
    this.lissajousHeadDot.renderOrder = 9;
    this.lissajousHeadRing.renderOrder = 8;
    this.lissajousHead.add(this.lissajousHeadRing, this.lissajousHeadDot);
    this.lissajousHead.visible = false;
    this.lissajousGroup.add(
      this.lissajousGuideX, this.lissajousGuideY,
      this.lissajousProjectionX, this.lissajousProjectionY,
      this.lissajousHead,
    );

    this.lissajousGroup.position.set(PLATE_X + 2.62, 1.28, -0.52);
    this.lissajousGroup.rotation.set(-0.04, -0.12, 0);
    this.root.add(this.lissajousGroup);
  }

  private buildMembrane() {
    this.membraneGroup.position.x = PLATE_X;

    const geometry = new THREE.PlaneGeometry(PLATE_HALF * 2, PLATE_HALF * 2, 144, 144);
    geometry.rotateX(-Math.PI / 2);
    this.membraneMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: membraneVertex,
      fragmentShader: membraneFragment,
      uniforms: {
        uReveal: { value: 0 },
        uAmplitude: { value: 1.08 },
        uPulse: { value: 0 },
        uTime: { value: 0 },
        uWave: { value: 0 },
        uMotion: { value: 1 },
        uOpacity: { value: 0 },
      },
      transparent: true,
      depthWrite: true,
      side: THREE.DoubleSide,
    });
    const membrane = new THREE.Mesh(geometry, this.membraneMaterial);
    membrane.renderOrder = 3;
    this.membraneGroup.add(membrane);

    this.membraneTensionMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: membraneTensionVertex,
      fragmentShader: membraneTensionFragment,
      uniforms: {
        uReveal: this.membraneMaterial.uniforms.uReveal,
        uAmplitude: this.membraneMaterial.uniforms.uAmplitude,
        uPulse: this.membraneMaterial.uniforms.uPulse,
        uTime: this.membraneMaterial.uniforms.uTime,
        uWave: this.membraneMaterial.uniforms.uWave,
        uMotion: this.membraneMaterial.uniforms.uMotion,
        uTension: { value: 0 },
        uOpacity: { value: 0 },
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
    });
    const tensionSurface = new THREE.Mesh(geometry, this.membraneTensionMaterial);
    tensionSurface.renderOrder = 4;
    this.membraneGroup.add(tensionSurface);

    const diskGeometry = new THREE.CircleGeometry(PLATE_HALF, 160);
    diskGeometry.rotateX(-Math.PI / 2);
    this.membraneDiskMaterial = new THREE.MeshBasicMaterial({
      color: '#03070b',
      transparent: true,
      opacity: 0,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const disk = new THREE.Mesh(diskGeometry, this.membraneDiskMaterial);
    disk.position.y = -0.055;
    disk.renderOrder = 1;
    this.membraneGroup.add(disk);

    const rimPoints: THREE.Vector3[] = [];
    for (let i = 0; i < 256; i++) {
      const angle = i / 256 * TAU;
      rimPoints.push(new THREE.Vector3(Math.cos(angle) * PLATE_HALF, 0.018, Math.sin(angle) * PLATE_HALF));
    }
    const rimGeometry = new THREE.BufferGeometry().setFromPoints(rimPoints);
    this.membraneRimMaterial = new THREE.LineBasicMaterial({
      color: '#d7d5c4',
      transparent: true,
      opacity: 0,
      depthWrite: false,
    });
    const rim = new THREE.LineLoop(rimGeometry, this.membraneRimMaterial);
    rim.renderOrder = 5;
    this.membraneGroup.add(rim);

    const tickPositions: number[] = [];
    for (let i = 0; i < 64; i++) {
      const angle = i / 64 * TAU;
      const inner = PLATE_HALF + 0.035;
      const outer = inner + (i % 8 === 0 ? 0.11 : 0.055);
      tickPositions.push(
        Math.cos(angle) * inner, 0.012, Math.sin(angle) * inner,
        Math.cos(angle) * outer, 0.012, Math.sin(angle) * outer,
      );
    }
    const tickGeometry = new THREE.BufferGeometry();
    tickGeometry.setAttribute('position', new THREE.Float32BufferAttribute(tickPositions, 3));
    this.membraneTickMaterial = new THREE.LineBasicMaterial({
      color: '#759398',
      transparent: true,
      opacity: 0,
      depthWrite: false,
    });
    const ticks = new THREE.LineSegments(tickGeometry, this.membraneTickMaterial);
    ticks.renderOrder = 5;
    this.membraneGroup.add(ticks);

    const contourPositions: number[] = [];
    const contourRadii = [0.14, 0.29, 0.44, 0.59, 0.74, 0.89];
    const contourSegments = 144;
    for (const radius of contourRadii) {
      for (let i = 0; i < contourSegments; i++) {
        const a = i / contourSegments * TAU;
        const b = (i + 1) / contourSegments * TAU;
        contourPositions.push(
          Math.cos(a) * radius * PLATE_HALF, 0.006, Math.sin(a) * radius * PLATE_HALF,
          Math.cos(b) * radius * PLATE_HALF, 0.006, Math.sin(b) * radius * PLATE_HALF,
        );
      }
    }
    for (let spoke = 0; spoke < 8; spoke++) {
      const angle = (spoke + 0.5) / 8 * TAU;
      for (let i = 0; i < 72; i++) {
        const inner = (0.04 + i / 72 * 0.92) * PLATE_HALF;
        const outer = (0.04 + (i + 1) / 72 * 0.92) * PLATE_HALF;
        contourPositions.push(
          Math.cos(angle) * inner, 0.008, Math.sin(angle) * inner,
          Math.cos(angle) * outer, 0.008, Math.sin(angle) * outer,
        );
      }
    }
    const contourGeometry = new THREE.BufferGeometry();
    contourGeometry.setAttribute('position', new THREE.Float32BufferAttribute(contourPositions, 3));
    this.membraneContourMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: membraneContourVertex,
      fragmentShader: membraneContourFragment,
      uniforms: {
        uReveal: this.membraneMaterial.uniforms.uReveal,
        uAmplitude: this.membraneMaterial.uniforms.uAmplitude,
        uPulse: this.membraneMaterial.uniforms.uPulse,
        uTime: this.membraneMaterial.uniforms.uTime,
        uWave: this.membraneMaterial.uniforms.uWave,
        uMotion: this.membraneMaterial.uniforms.uMotion,
        uOpacity: { value: 0 },
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.AdditiveBlending,
    });
    const contours = new THREE.LineSegments(contourGeometry, this.membraneContourMaterial);
    contours.frustumCulled = false;
    contours.renderOrder = 6;
    this.membraneGroup.add(contours);

    this.root.add(this.membraneGroup);
  }

  private buildDepthDecorations() {
    this.depthGrid = new DepthGrid(this.scene, 18, '#28515d', -0.27);
    this.depthGrid.mesh.position.x = PLATE_X;
    this.depthGrid.mesh.renderOrder = -4;
    this.orbitalRig = new OrbitalRig(this.scene, {
      radius: 2.58,
      color: '#4b8991',
      packets: 12,
    });
    this.orbitalRig.group.position.set(PLATE_X, 0.20, 0);
    this.orbitalRig.group.scale.set(1, 0.48, 1);
    this.orbitalRig.group.traverse(object => { object.renderOrder = -2; });

    // A thin deterministic air layer floats over the plate. It supplies the
    // depth cue the flat nodal surface lacks without becoming a particle show.
    const dustCount = 950;
    const dustRandom = mulberry32(0x08d057);
    const dustPositions = new Float32Array(dustCount * 3);
    const dustSeeds = new Float32Array(dustCount * 3);
    const dustScales = new Float32Array(dustCount);
    for (let i = 0; i < dustCount; i++) {
      const x = (dustRandom() - 0.5) * 4.9;
      const z = (dustRandom() - 0.5) * 4.5;
      const y = 0.12 + Math.pow(dustRandom(), 0.75) * 1.25;
      dustPositions[i * 3] = x;
      dustPositions[i * 3 + 1] = y;
      dustPositions[i * 3 + 2] = z;
      dustSeeds[i * 3] = dustRandom();
      dustSeeds[i * 3 + 1] = dustRandom();
      dustSeeds[i * 3 + 2] = dustRandom();
      dustScales[i] = 0.35 + Math.pow(dustRandom(), 2.0) * 0.95;
    }
    const dustGeometry = new THREE.BufferGeometry();
    dustGeometry.setAttribute('position', new THREE.BufferAttribute(dustPositions, 3));
    dustGeometry.setAttribute('aSeed', new THREE.BufferAttribute(dustSeeds, 3));
    dustGeometry.setAttribute('aScale', new THREE.BufferAttribute(dustScales, 1));
    this.dustMaterial = new THREE.ShaderMaterial({
      vertexShader: dustVertex,
      fragmentShader: dustFragment,
      uniforms: {
        uClock: { value: 0 },
        uMotion: { value: 1 },
        uOpacity: { value: 0 },
        uPixelRatio: { value: 1 },
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.AdditiveBlending,
    });
    this.dust = new THREE.Points(dustGeometry, this.dustMaterial);
    this.dust.frustumCulled = false;
    this.dust.renderOrder = 3;
    this.plateGroup.add(this.dust);
  }

  private buildOverlay() {
    const style = document.createElement('style');
    style.textContent = `
      .scene-S08 .s08-mode-heading,.scene-S08 .s08-panel-title{font-size:clamp(8px,.58vw,11px);letter-spacing:.16em;color:#8facaf}
      .scene-S08 .s08-mode-timeline{position:absolute;left:5.5%;top:36.5%;display:flex;flex-wrap:wrap;gap:5px;width:46%}
      .scene-S08 .s08-mode-step{padding:3px 6px;border:1px solid #6f9caa55;background:#071018cc;color:#8fa8ac;font:400 clamp(8px,.56vw,11px)/1.2 'IBM Plex Mono',monospace;letter-spacing:.08em}
      .scene-S08 .s08-mode-step.is-previous{border-color:#6f9caa99;color:#b6d8db}
      .scene-S08 .s08-mode-step.is-current{border-color:#e6b52eaa;background:#211b0dc8;color:#f0cf72;box-shadow:0 0 14px #e6b52e22}
      .scene-S08 .s08-heat-legend{display:flex;align-items:center;gap:8px;max-width:48%;font-size:clamp(8px,.58vw,11px);letter-spacing:.07em;padding:3px 10px 3px 0;background:linear-gradient(90deg,#04070acc,#04070a00 90%)}
      .scene-S08 .s08-heat-legend::before{content:"";flex:0 0 104px;height:4px;background:linear-gradient(90deg,#267782,#d7a541,#161b1d)}
      .scene-S08 .s08-cross-section,.scene-S08 .s08-harmonic-label,.scene-S08 .s08-membrane-zero{white-space:pre-line;font-size:clamp(8px,.60vw,12px);letter-spacing:.055em;line-height:1.65;text-transform:none}
      .scene-S08 .s08-cross-section,.scene-S08 .s08-membrane-zero{max-width:46%}
      .scene-S08 .s08-cross-section{padding:3px 10px 3px 0;background:linear-gradient(90deg,#04070acc,#04070a00 90%)}
      .scene-S08 .s08-harmonic-label{max-width:28%;line-height:1.75;padding:4px 0 4px 10px;border-left:1px solid #6f9caa44;background:linear-gradient(90deg,#04070a99,#04070a00 88%)}
      .scene-S08 .s08-ratio{font-size:clamp(9px,.72vw,14px);letter-spacing:.12em;padding-left:10px;border-left:1px solid #e6b52e55;background:linear-gradient(90deg,#04070aaa,#04070a00 88%);text-transform:none}
      .scene-S08 .s08-phase-readout{white-space:pre-line;font-size:clamp(8px,.60vw,12px);letter-spacing:.06em;line-height:1.7;color:#9bc8cc;max-width:28%;padding:4px 0 4px 10px;border-left:1px solid #6f9caa55;background:linear-gradient(90deg,#04070a99,#04070a00 88%);text-transform:none}
      .scene-S08 .s08-trajectory-key{font-size:clamp(8px,.62vw,12px);line-height:1.55;letter-spacing:.05em;max-width:47%;padding:6px 14px 6px 0;background:linear-gradient(90deg,#04070ae6,#04070a99 72%,#04070a00)}
      .scene-S08 .s08-camera-phase{font-size:clamp(8px,.60vw,12px);letter-spacing:.10em;color:#9bc8cc}
      .scene-S08 .s08-stress-readout{white-space:pre-line;font-size:clamp(8px,.56vw,11px);letter-spacing:.075em;line-height:1.55;color:#b9d6d6;max-width:24%;padding:5px 0 5px 11px;border-left:1px solid #6f9caa66;background:linear-gradient(90deg,#04070a99,#04070a00 92%);text-transform:none}
      .scene-S08 .s08-mode-figure{white-space:pre-line;text-align:center;font-size:clamp(8px,.55vw,11px);letter-spacing:.09em;line-height:1.5;color:#a9d7d6;padding:3px 12px;background:linear-gradient(90deg,#04070a00,#04070acc 16%,#04070acc 84%,#04070a00);text-transform:none}
      .scene-S08 .s08-equation{position:absolute;width:max-content;max-width:92vw;white-space:nowrap;margin:0}
      .scene-S08 .s08-equation .katex-display{margin:0}
    `;
    this.overlay.append(style);

    this.grainCountLabel = this.label('N = 1 000 000 · GPU SAND', 0.055, 0.125, 's08-readout');
    this.chladniEquation = this.equation(
      '\\cos(m\\pi x)\\cos(n\\pi y)-\\cos(n\\pi x)\\cos(m\\pi y)=0',
      0.055, 0.19, false, 's08-equation',
    );
    this.modeLabel = this.label('MODE 01 / 08 · (m,n) = (2,3)', 0.055, 0.285, 's08-readout');
    this.modeTimelineHeading = this.label(
      'MODE INDEX / 8 GPU TARGETS · BEAT-LOCKED',
      0.055, 0.335, 's08-mode-heading',
    );
    this.modeTimeline = document.createElement('div');
    this.modeTimeline.className = 's08-mode-timeline';
    for (let i = 0; i < CHLADNI_MODES.length; i++) {
      const mode = CHLADNI_MODES[i];
      const item = document.createElement('span');
      item.className = 's08-mode-step';
      item.textContent = `${String(i + 1).padStart(2, '0')}·(${mode[0]},${mode[1]})`;
      this.modeTimeline.append(item);
      this.modeTimelineItems.push(item);
    }
    this.overlay.append(this.modeTimeline);
    this.heatLegend = this.label(
      'HEAT I=e^(-12|F|) · NODE ≥.72 / SHOULDER .03–.34 / ANTINODE ≤.03',
      0.055, 0.415, 's08-heat-legend',
    );
    this.crossSectionLabel = this.label(
      'STANDING-WAVE CUT 01 / 06 · z=+0.085 · SCAN q=+0.000',
      0.055, 0.455, 's08-cross-section',
    );
    this.departureLegend = this.terminal([
      'TRAJECTORIES / 76% PRIMARY · RADIAL + TANGENTIAL',
      'VORTEX CW ↔ CCW · LIFT −2.2…+5.8 · g 2.4…6.0',
      '24% SECONDARY · BURST AT 0.22…0.58τ',
      'LAUNCH 00 / 06 · EACH WAVE REMOVES EXACTLY 1/5',
    ], 0.055, 0.61, 's08-trajectory-key');

    this.lissajousLabel = this.label('LISSAJOUS / MELODY INTERVAL', 0.735, 0.175, 's08-readout');
    this.lissajousRatioLabel = this.label('f_y : f_x = 1 : 1 · UNISON', 0.735, 0.235, 's08-ratio');
    this.lissajousHarmonicLabel = this.label(
      'x(τ)=sin(f_xτ+φ) · y(τ)=sin(f_yτ)\nz(τ)=0.11sin(2τ+φ/2)+0.055sin(3τ−φ)',
      0.735, 0.295, 's08-harmonic-label',
    );
    this.lissajousPhaseLabel = this.label(
      'PHASE HEAD / φ=0.00 RAD\nx=+0.00 · y=+0.00 · z=+0.000',
      0.735, 0.44, 's08-phase-readout',
    );

    this.membraneEquation = this.equation(
      'J_4(j_{4,5}r)\\cos(4\\theta)',
      0.055, 0.18, true, 's08-equation',
    );
    this.membraneMetaLabel = this.label(
      'j₄,₅ = 20.8269 · 5 RADIAL RINGS · 8 ANGULAR LOBES',
      0.055, 0.315, 's08-readout',
    );
    this.membraneZeroLabel = this.label(
      'ZERO CONTOURS / CENTER 01 · RADIAL 05 · DIAMETERS 04\nRING 01 / 05 · ANGULAR LOBES 08 · CLAMPED RIM',
      0.055, 0.365, 's08-membrane-zero',
    );
    this.cameraPhaseLabel = this.label('CAMERA / PLATE APPROACH', 0.735, 0.67, 's08-camera-phase');
    this.stressReadout = this.label(
      'MODE (m,n) = (2,3) · n/m = 1.50\nf_nm ∝ (m/a)²+(n/b)² = 13\nσ ∥ (m,n) · |F|=0 ON NODES',
      0.720, 0.095, 's08-stress-readout',
    );
    this.modeFigureLabel = this.label(
      '3D MODE GLOBE · (m,n) = (4,5)\nw(θ,φ)=cos(mπθ)cos(nπφ)−cos(nπθ)cos(mπφ)',
      0.54, 0.315, 's08-mode-figure',
    );
    this.modeFigureLabel.style.transform = 'translateX(-50%)';
    this.modeFigureLabel.style.textAlign = 'center';

    for (const element of [
      this.grainCountLabel, this.modeLabel, this.lissajousLabel,
      this.lissajousRatioLabel, this.membraneMetaLabel,
    ]) {
      element.style.color = '#c9d8ce';
      element.style.letterSpacing = '0.14em';
    }
    for (const element of [
      this.modeTimelineHeading, this.modeTimeline, this.heatLegend,
      this.crossSectionLabel, this.departureLegend, this.lissajousHarmonicLabel,
      this.lissajousPhaseLabel, this.membraneZeroLabel, this.cameraPhaseLabel,
      this.stressReadout, this.modeFigureLabel,
    ]) {
      element.style.opacity = '0';
    }
    this.lissajousRatioLabel.style.color = '#e6b52e';
    this.modeLabel.style.textTransform = 'none';
    this.heatLegend.style.textTransform = 'none';
    this.membraneMetaLabel.style.textTransform = 'none';
    this.grainCountLabel.style.transformOrigin = 'left center';
    this.topRule = this.overlay.querySelector('.top-rule');
    this.sectionIndex = this.overlay.querySelector('.section-index');
  }

  init(ctx: SceneContext) {
    super.init(ctx);
    this.buildGpuTargets(ctx.renderer);
    this.buildOverlay();
    this.readCues(ctx);
    this.ready = true;
  }

  private readCues(ctx: SceneContext) {
    const section = ctx.cues.sections.find(cue => cue.id === this.id);
    this.sectionStart = section?.start ?? 0;
    this.sectionEnd = section?.end ?? 1;
    this.musicBeats = ctx.cues.beats.filter(beat => beat >= this.sectionStart && beat < this.sectionEnd);
    if (this.musicBeats.length === 0) {
      this.musicBeats = ctx.cues.lyrics
        .filter(cue => cue.start >= this.sectionStart && cue.start < this.sectionEnd)
        .map(cue => cue.start);
    }

    const line49 = lyricAt(ctx.cues, 49);
    const line50 = lyricAt(ctx.cues, 50);
    const line51 = lyricAt(ctx.cues, 51);
    const line52 = lyricAt(ctx.cues, 52);
    const line58 = lyricAt(ctx.cues, 58);

    this.vibrationStart = keywordStart(line50, 'VIBRATIONS')
      ?? line50?.start ?? line49?.start ?? this.sectionStart;
    this.membraneStart = line51?.start ?? this.sectionEnd;
    this.completionTime = keywordStart(line52, 'COMPLETION') ?? line52?.start ?? this.sectionEnd;
    this.isolationTime = keywordStart(line58, 'ISOLATION') ?? line58?.end ?? this.sectionEnd;

    const missingTime = this.sectionEnd + 1000;
    this.departureTimes.fill(missingTime);
    for (let i = 0; i < 6; i++) {
      const cue = lyricAt(ctx.cues, 53 + i);
      const leftOnset = cue?.keywords.find(hit => hit.text.toUpperCase() === 'LEFT')?.start;
      this.departureTimes[i] = leftOnset ?? cue?.start ?? missingTime;
    }
    this.departureTimes[6] = this.isolationTime;
    this.returnStart = this.departureTimes[0] - 0.72;

    // Each sung departure removes exactly one fifth of the grains still on the plate.
    // 1,000,000 × (4/5)^6 = 262,144; the ISOLATION keyword then retains only grain 0.
    let remaining = GRAIN_COUNT;
    for (let i = 0; i < 6; i++) {
      remaining -= Math.floor(remaining / 5);
      this.activeLimits[i] = remaining;
    }
  }

  enter(t: number) {
    if (this.ready) this.update(t, this.ctx);
  }

  update(t: number, ctx: SceneContext) {
    if (!this.ready) return;

    const localTime = Math.max(0, t - this.sectionStart);
    const motion = ctx.reducedMotion ? 0 : 1;
    const animationTime = ctx.reducedMotion ? this.sectionStart : t;
    const audio = clamp(ctx.audio.rms * 0.7 + ctx.audio.bass * 0.35 + ctx.audio.mid * 0.2 + ctx.audio.onset * 0.15);
    const treble = clamp(ctx.audio.treble);
    const onset = clamp(ctx.audio.onset);
    const beatCursor = upperBound(this.musicBeats, t);
    const beatIndex = Math.max(0, beatCursor - 1);
    const currentBeat = beatCursor > 0 ? this.musicBeats[beatCursor - 1] : this.sectionStart;
    const previousBeat = beatIndex > 0 ? this.musicBeats[beatIndex - 1] : this.sectionStart;
    const beatInterval = Math.max(0.08, currentBeat - previousBeat);
    const beatPhase = clamp((t - currentBeat) / beatInterval);
    const shaderBeatPhase = ctx.reducedMotion ? 0 : beatPhase;
    const modeMix = beatIndex === 0
      ? 1
      : smooth((t - currentBeat) / Math.min(0.34, beatInterval * 0.28));
    const beatPulse = Math.exp(-Math.pow((t - currentBeat) / 0.105, 2))
      * (ctx.reducedMotion ? 0.22 : 1);
    const offbeatPulse = motion * Math.exp(-Math.pow((beatPhase - 0.5) / 0.12, 2));
    const harmonic = motion * clamp(beatPulse * 0.88 + offbeatPulse * 0.22 + onset * 0.08);
    const settle = smooth((t - this.vibrationStart) / 1.85);
    const standing = ctx.reducedMotion ? 0.72 : settle * (0.84 + 0.16 * Math.cos(beatPhase * TAU));
    const contrast = 1 + Math.sin(modeMix * Math.PI) * 0.32 + beatPulse * 0.22 + harmonic * 0.16;
    // The plate phrase is framed as one continuous tension pull: the camera and
    // the emissive stress field ramp across the membrane hand-off and hold until
    // the isolation push takes over.
    const tensionRamp = smooth((t - (this.membraneStart + 0.45)) / 0.9);

    const previousModeIndex = (beatIndex - 1 + CHLADNI_MODES.length) % CHLADNI_MODES.length;
    const currentModeIndex = beatIndex % CHLADNI_MODES.length;
    const previousMode = CHLADNI_MODES[previousModeIndex];
    const currentMode = CHLADNI_MODES[currentModeIndex];
    const previousRatio = MELODY_RATIOS[(beatIndex + 1) % MELODY_RATIOS.length];
    const currentRatio = MELODY_RATIOS[(beatIndex + 2) % MELODY_RATIOS.length];

    let departurePulse = 0;
    let departureKick = 0;
    for (let i = 0; i < 6; i++) {
      const departureAge = t - this.departureTimes[i];
      departurePulse = Math.max(
        departurePulse,
        Math.exp(-Math.pow(departureAge / 0.28, 2)) * (ctx.reducedMotion ? 0.25 : 1),
      );
      if (departureAge >= 0 && departureAge < 1.5) {
        departureKick = Math.max(
          departureKick,
          Math.sin(departureAge * 10.5) * Math.exp(-departureAge * 2.7) * motion,
        );
      }
    }
    const completionPulse = Math.exp(-Math.pow((t - this.completionTime) / 0.24, 2))
      * (ctx.reducedMotion ? 0.25 : 1);

    const plateUniforms = this.plateSurfaceMaterial.uniforms;
    plateUniforms.uTime.value = animationTime;
    plateUniforms.uModeMix.value = modeMix;
    plateUniforms.uPulse.value = beatPulse;
    plateUniforms.uScan.value = ctx.reducedMotion ? 0 : ((localTime * 0.17) % 1) * 2.5 - 1.25;
    plateUniforms.uAudio.value = audio;
    plateUniforms.uMotion.value = motion;
    plateUniforms.uBeatPhase.value = shaderBeatPhase;
    plateUniforms.uHarmonic.value = harmonic;
    plateUniforms.uStanding.value = standing;
    plateUniforms.uDeparturePulse.value = departurePulse;
    plateUniforms.uContrast.value = contrast;
    plateUniforms.uDrama.value = tensionRamp;

    const grainUniforms = this.grainMaterial.uniforms;
    grainUniforms.uTime.value = t;
    grainUniforms.uClock.value = animationTime;
    grainUniforms.uPixelRatio.value = ctx.pixelRatio;
    grainUniforms.uAudio.value = audio;
    grainUniforms.uTreble.value = treble;
    grainUniforms.uOnset.value = onset;
    grainUniforms.uMotion.value = motion;
    grainUniforms.uAspect.value = ctx.width / Math.max(1, ctx.height);
    grainUniforms.uSettle.value = settle;
    grainUniforms.uModeMix.value = modeMix;
    grainUniforms.uBeatPhase.value = shaderBeatPhase;
    grainUniforms.uHarmonic.value = harmonic;
    grainUniforms.uStanding.value = standing;
    grainUniforms.uDeparturePulse.value = departurePulse;
    grainUniforms.uContrast.value = contrast;
    if (this.targetModeA !== previousModeIndex || this.targetModeB !== currentModeIndex) {
      plateUniforms.uModeA.value.set(previousMode[0], previousMode[1]);
      plateUniforms.uModeB.value.set(currentMode[0], currentMode[1]);
      grainUniforms.uModeA.value.set(previousMode[0], previousMode[1]);
      grainUniforms.uModeB.value.set(currentMode[0], currentMode[1]);
      grainUniforms.uTargetA.value = this.modeTargets[previousModeIndex].texture;
      grainUniforms.uTargetB.value = this.modeTargets[currentModeIndex].texture;
      this.targetModeA = previousModeIndex;
      this.targetModeB = currentModeIndex;
    }

    const lissajousUniforms = this.lissajousMaterial.uniforms;
    lissajousUniforms.uRatioA.value.set(previousRatio[0], previousRatio[1]);
    lissajousUniforms.uRatioB.value.set(currentRatio[0], currentRatio[1]);
    lissajousUniforms.uRatioMix.value = modeMix;
    lissajousUniforms.uPhase.value = ctx.reducedMotion ? 0 : localTime * TAU * 0.42;
    lissajousUniforms.uTime.value = animationTime;
    lissajousUniforms.uPulse.value = clamp(beatPulse + departurePulse * 0.62);
    lissajousUniforms.uBeatPhase.value = shaderBeatPhase;
    lissajousUniforms.uHarmonic.value = harmonic;
    lissajousUniforms.uMotion.value = motion;

    const membraneIn = smooth((t - this.membraneStart) / 0.82);
    const membraneOut = 1 - smooth((t - this.returnStart) / 0.72);
    const membraneBlend = clamp(membraneIn * membraneOut);
    const isolated = t >= this.isolationTime;
    const curveEra = clamp(smooth((t - (this.completionTime - 0.6)) / 1.1));
    const isolationElapsed = isolated ? Math.max(0, t - this.isolationTime) : 0;
    this.plateSurfaceMaterial.uniforms.uCurveEra.value = isolated ? 0 : curveEra;
    const isoStart = this.isolationTime - 1.15;
    const isoPush = ctx.reducedMotion
      ? (isolated ? 1 : 0)
      : t >= isoStart ? smoother(clamp((t - isoStart) / 1.85)) : 0;
    const isoResidue = isolated ? 1 - smooth((isolationElapsed + 0.32) / 1.0) : 0;
    this.postOverride = isolated
      ? { grain: 0.006, vignette: 0.18, scanline: 0, aberration: 0, exposure: 1.02 }
      : tensionRamp > 0.01
        ? {
          grain: 0.024, vignette: 0.34 - membraneBlend * 0.04,
          scanline: 0.05, aberration: 0.26 - membraneBlend * 0.07,
          exposure: 1.05 + beatPulse * 0.030 - membraneBlend * 0.14,
          threshold: 0.64 + membraneBlend * 0.05,
          bloom: 0.46 + beatPulse * 0.040 - membraneBlend * 0.12, halation: 0.12,
          contrast: 1.16, saturation: 1.02, streak: 0.08,
          tint: [0.985, 1, 1.03],
        }
        : undefined;
    const plateOpacity = isolated ? 0 : 1 - membraneBlend * 0.42;
    const plateOverlayOpacity = isolated ? 0 : 1 - membraneBlend;
    // The million-grain sand belongs to VIBRATIONS. As the membrane / curve
    // section takes over, the whole Chladni grain field retires (not just the
    // dust and glints), leaving the tension curves to carry the rhythm and a
    // single grain for ISOLATION.
    const sandFade = smooth((t - (this.membraneStart - 0.2)) / 1.4);
    const grainOpacity = isolated ? smooth(isolationElapsed / 0.18) : plateOpacity * (1 - sandFade);
    const lissajousOpacity = isolated ? 0 : 1 - smooth((t - this.membraneStart) / 0.48);
    const membraneOpacity = isolated ? 0 : membraneBlend;
    const decorationOpacity = isolated ? 0 : Math.max(plateOpacity, membraneBlend);
    const tensionFade = isolated ? 0 : tensionRamp * (1 - isoPush * 0.94);

    this.plateBodyMaterial.opacity = isolated ? isoResidue * 0.26 : plateOpacity;
    this.plateSurfaceMaterial.uniforms.uOpacity.value = isolated ? isoResidue * 0.22 : plateOpacity;
    this.plateEdgeMaterial.opacity = isolated ? isoResidue * 0.40 : plateOpacity * (0.24 + tensionRamp * 0.24);
    this.plateDetailMaterial.opacity = isolated ? isoResidue * 0.38 : plateOpacity * (0.32 + tensionRamp * 0.20);
    const volumeFade = 1 - curveEra * 0.42;
    const volumeBoost = 1 + tensionRamp * 0.75;
    this.nodalVolumeEdgeMaterial.opacity = isolated
      ? isoResidue * 0.06
      : plateOpacity * (0.085 + harmonic * 0.045 + departurePulse * 0.04) * volumeFade * volumeBoost;
    for (let layer = 0; layer < this.nodalVolumeMaterials.length; layer++) {
      const sliceBreath = ctx.reducedMotion ? 0 : Math.sin(beatPhase * TAU - layer * 0.72);
      this.nodalVolumeMaterials[layer].uniforms.uOpacity.value = isolated
        ? isoResidue * 0.022
        : plateOpacity * (0.060 + (0.5 + 0.5 * sliceBreath) * 0.030) * volumeFade * volumeBoost;
    }
    for (const visual of this.plateVisuals) {
      visual.visible = (isolated ? isoResidue : plateOpacity) > 0.002;
    }

    this.stressRidgeMaterial.uniforms.uOpacity.value = isolated ? 0 : plateOpacity * tensionFade;
    this.stressRidgeMaterial.uniforms.uRidge.value = 0.55 + tensionRamp * 0.30 + harmonic * 0.15;

    const ringPulse = 0.5 + 0.5 * Math.sin(localTime * 1.15);
    this.tensionRig.visible = tensionFade > 0.002;
    this.tensionRingMaterials[0].opacity = tensionFade * (0.24 + ringPulse * 0.16 + beatPulse * 0.16);
    this.tensionRingMaterials[1].opacity = tensionFade * (0.12 + ringPulse * 0.10 + harmonic * 0.10);
    this.tensionRingMaterials[2].opacity = tensionFade * (0.06 + ringPulse * 0.05);
    this.tensionTickMaterial.opacity = tensionFade * (0.12 + beatPulse * 0.10);
    const stressModeX = THREE.MathUtils.lerp(previousMode[0], currentMode[0], modeMix);
    const stressModeY = THREE.MathUtils.lerp(previousMode[1], currentMode[1], modeMix);
    this.stressCompass.rotation.y = -Math.atan2(stressModeY, stressModeX);
    for (let i = 0; i < this.stressCompassMaterials.length; i++) {
      this.stressCompassMaterials[i].opacity = tensionFade * (0.16 + beatPulse * 0.18 + i * 0.04);
    }

    this.dustMaterial.uniforms.uClock.value = animationTime;
    this.dustMaterial.uniforms.uMotion.value = motion;
    this.dustMaterial.uniforms.uPixelRatio.value = ctx.pixelRatio;
    this.dustMaterial.uniforms.uOpacity.value = isolated ? 0 : plateOpacity * 0.22 * (1 - sandFade);
    this.dust.visible = !isolated && plateOpacity > 0.002 && sandFade < 0.95;

    this.grainMaterial.uniforms.uOpacity.value = grainOpacity;
    this.grainMaterial.uniforms.uIsolation.value = isolated ? 1 : 0;
    this.grainMaterial.uniforms.uIsolationFocus.value = isoPush;
    this.grainMaterial.uniforms.uGlint.value = 1 - sandFade * 0.9;
    this.grainMaterial.uniforms.uCurveEra.value = curveEra;
    this.grainGeometry.instanceCount = isolated ? 1 : GRAIN_COUNT;
    this.grains.visible = isolated || grainOpacity > 0.002;

    const haloIn = isolated ? smooth(isolationElapsed / 0.16) : 0;
    const haloBreath = 0.5 + 0.5 * Math.sin(isolationElapsed * 2.4);
    const haloScale = 0.2 + 0.10 * isoPush + 0.02 * haloBreath;
    this.isolationHalo.scale.set(haloScale, haloScale, 1);
    this.isolationHalo.material.opacity = haloIn * (0.44 + 0.12 * haloBreath);
    this.isolationHalo.visible = this.isolationHalo.material.opacity > 0.002;
    const wideScale = 0.50 + 0.20 * isoPush + 0.03 * haloBreath;
    this.isolationHaloWide.scale.set(wideScale, wideScale, 1);
    this.isolationHaloWide.material.opacity = haloIn * (0.28 + 0.08 * haloBreath);
    this.isolationHaloWide.visible = this.isolationHaloWide.material.opacity > 0.002;

    const plateTensionOpacity = isolated ? 0 : (1 - membraneBlend) * curveEra * (0.50 + tensionRamp * 0.28) * (1 - isoPush);
    this.plateTensionMaterial.uniforms.uOpacity.value = plateTensionOpacity;
    this.plateTensionMaterial.uniforms.uTension.value = clamp(
      0.58 + beatPulse * 0.85 + harmonic * 0.45 + departurePulse * 0.55,
    );

    // The single highlighted nodal curve (crossfaded between the previous and
    // current mode) and the matching floating 3D mode manifold.
    const highlightGate = isolated ? 0 : clamp(
      smooth((t - (this.membraneStart + 0.85)) / 0.9) * (1 - isoPush) * (1 - membraneBlend),
    );
    this.nodalHighlightGroup.visible = highlightGate > 0.002;
    if (this.nodalHighlightGroup.visible) {
      for (let i = 0; i < this.nodalHighlightMaterials.length; i++) {
        const weight = i === previousModeIndex
          ? 1 - modeMix
          : i === currentModeIndex ? modeMix : 0;
        this.nodalHighlightMaterials[i].uniforms.uOpacity.value = highlightGate
          * (0.60 + beatPulse * 0.40)
          * weight;
      }
    }

    const figureIn = smooth((t - (this.membraneStart + 3.95)) / 0.85);
    const figureOut = 1 - smooth((t - (this.isolationTime - 0.62)) / 0.42);
    const figureAlpha = isolated ? 0 : clamp(figureIn * figureOut);
    const figureUniforms = this.modeFigureMaterial.uniforms;
    figureUniforms.uReveal.value = figureIn;
    figureUniforms.uOpacity.value = figureAlpha * 0.92;
    figureUniforms.uAmp.value = 0.085 + beatPulse * 0.030 + harmonic * 0.015;
    this.modeFigureGroup.visible = figureAlpha > 0.002;
    if (this.modeFigureGroup.visible) {
      const sway = motion * (Math.sin(t * 0.47) * 0.055 + Math.sin(t * 0.23 + 1.2) * 0.03);
      this.modeFigureGroup.rotation.y = 0.30 + motion * t * 0.18 + sway * 0.6 + harmonic * 0.03;
      this.modeFigureGroup.rotation.x = 0.32 + motion * Math.sin(t * 0.31 + 0.6) * 0.02;
      this.modeFigureGroup.position.y = 1.04 + motion * Math.sin(t * 0.45) * 0.012 + beatPulse * 0.010;
      const figureScale = 0.88 + 0.12 * smooth((t - (this.membraneStart + 3.95)) / 0.7);
      this.modeFigureGroup.scale.setScalar(figureScale);
    }
    this.modeFigureFrameMaterial.opacity = figureAlpha * (0.30 + beatPulse * 0.16 + harmonic * 0.08);

    // Deterministic afterimage: every beat-locked mode change emits one shell
    // that scales 1.01 -> 1.32 and fades quadratically inside 0.36 s.
    const echoAge = Math.max(0, t - currentBeat);
    const echoWindow = 0.36;
    const echoProgress = clamp(echoAge / echoWindow);
    const echoEnvelope = echoAge < echoWindow && !ctx.reducedMotion
      ? Math.pow(1 - echoProgress, 2.0)
      : 0;
    const echoUniforms = this.modeFigureEchoMaterial.uniforms;
    echoUniforms.uReveal.value = figureIn;
    echoUniforms.uOpacity.value = figureAlpha * echoEnvelope * 0.46;
    echoUniforms.uAmp.value = figureUniforms.uAmp.value;
    const echoScale = 1.01 + 0.31 * (1 - Math.pow(1 - echoProgress, 3));
    this.modeFigureEcho.scale.setScalar(echoScale);
    this.modeFigureEcho.visible = figureAlpha > 0.002 && echoEnvelope > 0.002;

    const figureModeIndex = modeMix < 0.5 ? previousModeIndex : currentModeIndex;
    const figureMode = CHLADNI_MODES[figureModeIndex];
    const figureText = `3D MODE GLOBE · (m,n) = (${figureMode[0]},${figureMode[1]})\nw(θ,φ)=cos(mπθ)cos(nπφ)−cos(nπθ)cos(mπφ)`;
    if (this.modeFigureLabel.textContent !== figureText) this.modeFigureLabel.textContent = figureText;
    this.modeFigureLabel.style.opacity = String(figureAlpha * 0.92);

    const isolationCurveIn = isolated ? smooth(isolationElapsed / 0.35) : 0;
    this.isolationCurves.visible = isolationCurveIn > 0.002;
    this.isolationCurveMaterials.forEach((material, index) => {
      material.opacity = isolationCurveIn * (index === 0 ? 0.36 : 0.22) * (0.75 + 0.25 * Math.sin(isolationElapsed * 1.7 + index));
    });

    this.lissajousMaterial.uniforms.uOpacity.value = lissajousOpacity;
    for (let i = 0; i < this.lissajousTrailMaterials.length; i++) {
      this.lissajousTrailMaterials[i].uniforms.uOpacity.value = lissajousOpacity
        * (ctx.reducedMotion ? 0.035 : i === 0 ? 0.11 : 0.06);
    }
    this.lissajousFrame.setOpacity(lissajousOpacity * 0.52);
    if (lissajousOpacity > 0.002) {
      this.lissajousFrame.update(animationTime, ctx.audio, ctx.reducedMotion);
    }
    this.lissajousAxisMaterial.opacity = lissajousOpacity * 0.22;
    this.lissajousPanelMaterial.opacity = lissajousOpacity * 0.34;
    this.lissajousGroup.visible = lissajousOpacity > 0.002;
    this.updateLissajousHead(
      previousRatio, currentRatio, modeMix,
      lissajousUniforms.uPhase.value, harmonic, shaderBeatPhase, lissajousOpacity,
    );

    this.membraneMaterial.uniforms.uReveal.value = smooth((t - this.membraneStart) / 1.35);
    this.membraneMaterial.uniforms.uAmplitude.value = 0.50 + completionPulse * 0.06;
    this.membraneMaterial.uniforms.uPulse.value = completionPulse;
    this.membraneMaterial.uniforms.uTime.value = animationTime;
    this.membraneMaterial.uniforms.uWave.value = ctx.reducedMotion
      ? 0.3
      : clamp(0.25 + ctx.audio.rms * 0.55 + ctx.audio.bass * 0.25 + completionPulse * 0.5);
    this.membraneMaterial.uniforms.uMotion.value = motion;
    this.membraneMaterial.uniforms.uOpacity.value = membraneOpacity * 0.64;
    this.membraneDiskMaterial.opacity = membraneOpacity * 0.92;
    this.membraneRimMaterial.opacity = membraneOpacity * 0.50;
    this.membraneTickMaterial.opacity = membraneOpacity * 0.28;
    this.membraneContourMaterial.uniforms.uOpacity.value = membraneOpacity * 0.28;
    this.membraneTensionMaterial.uniforms.uOpacity.value = membraneOpacity * (0.34 + this.membraneMaterial.uniforms.uWave.value * 0.10);
    this.membraneTensionMaterial.uniforms.uTension.value = clamp(
      0.70 + beatPulse * 0.95 + completionPulse * 0.75 + harmonic * 0.35 + ctx.audio.rms * 0.40,
    );
    this.membraneGroup.visible = membraneOpacity > 0.002;

    this.depthGrid.setOpacity(decorationOpacity * (0.34 + tensionRamp * 0.22) * (1 - sandFade * 0.5));
    if (decorationOpacity > 0.002) {
      this.depthGrid.update(animationTime, ctx.audio, ctx.reducedMotion);
    }
    this.orbitalRig.setOpacity(decorationOpacity * 0.26 * (1 - sandFade));
    if (decorationOpacity > 0.002 && sandFade < 0.98) {
      this.orbitalRig.update(animationTime, ctx.audio, ctx.reducedMotion);
    }

    const choreography = smooth((t - this.vibrationStart) / 1.65) * motion;
    const phraseStart = Math.max(this.sectionStart, this.vibrationStart);
    const phraseDuration = Math.max(0.001, this.membraneStart - phraseStart);
    const shotPosition = clamp((t - phraseStart) / phraseDuration) * (CAMERA_SHOTS.length - 1);
    const shotIndex = ctx.reducedMotion
      ? 0
      : Math.min(CAMERA_SHOTS.length - 2, Math.floor(shotPosition));
    const shotBlend = ctx.reducedMotion ? 0 : smooth(shotPosition - shotIndex);
    const shotA = CAMERA_SHOTS[shotIndex];
    const shotB = CAMERA_SHOTS[shotIndex + 1];
    const approach = phraseStart > this.sectionStart
      ? smooth((t - this.sectionStart) / (phraseStart - this.sectionStart))
      : 1;
    let shotRadius = THREE.MathUtils.lerp(shotA.radius, shotB.radius, shotBlend);
    let shotHeight = THREE.MathUtils.lerp(shotA.height, shotB.height, shotBlend);
    let shotAngle = THREE.MathUtils.lerp(shotA.angle, shotB.angle, shotBlend);
    let shotX = THREE.MathUtils.lerp(shotA.x, shotB.x, shotBlend);
    let shotZ = THREE.MathUtils.lerp(shotA.z, shotB.z, shotBlend);
    let shotRoll = THREE.MathUtils.lerp(shotA.roll, shotB.roll, shotBlend);
    shotRadius = THREE.MathUtils.lerp(8.70, shotRadius, approach);
    shotHeight = THREE.MathUtils.lerp(6.40, shotHeight, approach);
    shotAngle = THREE.MathUtils.lerp(-0.24, shotAngle, approach);
    shotX = THREE.MathUtils.lerp(0.02, shotX, approach);
    shotZ = THREE.MathUtils.lerp(0.16, shotZ, approach);
    shotRoll = THREE.MathUtils.lerp(0, shotRoll, approach);

    const driftRadius = choreography * (
      Math.sin(localTime * 0.23) * 0.06 + Math.sin(localTime * 0.071 + 1.2) * 0.035
    );
    const driftAngle = choreography * Math.sin(localTime * 0.105 + 0.4) * 0.025;
    const driftHeight = choreography * Math.sin(localTime * 0.17) * 0.07;
    // Long eased survey breathe across the plate phrase; the shot cuts still
    // supply the major angle changes while this keeps every shot alive.
    const surveyRadius = choreography * Math.sin(localTime * 0.16 + 0.8) * 0.11;
    const surveyAngle = choreography * Math.sin(localTime * 0.07 + 1.0) * 0.014;
    const surveyLift = choreography * Math.cos(localTime * 0.11 + 0.3) * 0.055;
    const membraneOrbit = motion * membraneBlend * Math.sin(localTime * 0.17) * 0.16;
    let cameraAngle = THREE.MathUtils.lerp(shotAngle + driftAngle + surveyAngle, membraneOrbit, membraneBlend);
    let cameraRadius = THREE.MathUtils.lerp(shotRadius + driftRadius + surveyRadius, 6.35, membraneBlend)
      - beatPulse * 0.035 * motion + departureKick * 0.075 - completionPulse * 0.05 * motion;
    let cameraHeight = THREE.MathUtils.lerp(shotHeight + driftHeight + surveyLift, 4.55, membraneBlend)
      + departureKick * 0.05;
    let targetX = THREE.MathUtils.lerp(
      shotX + choreography * (1 - membraneBlend) * Math.sin(localTime * 0.13) * 0.025,
      PLATE_X + motion * membraneBlend * Math.sin(localTime * 0.17) * 0.06,
      membraneBlend,
    );
    let targetY = 0.03 + membraneBlend * 0.045;
    let targetZ = THREE.MathUtils.lerp(
      shotZ + choreography * (1 - membraneBlend) * Math.sin(localTime * 0.09) * 0.035,
      motion * membraneBlend * Math.sin(localTime * 0.13) * 0.045,
      membraneBlend,
    );
    let cameraX = targetX + Math.sin(cameraAngle) * cameraRadius;
    let cameraY = cameraHeight;
    let cameraZ = targetZ + Math.cos(cameraAngle) * cameraRadius;
    let cameraRoll = THREE.MathUtils.lerp(
      shotRoll + choreography * Math.sin(localTime * 0.12) * 0.003,
      motion * membraneBlend * Math.sin(localTime * 0.15) * 0.006,
      membraneBlend,
    );

    // Low push/orbit under tension: close enough that the near rim runs past
    // the frame, pitched only ~22° so the nodal relief and rim caustics read in
    // silhouette. The push is continuous from COMPLETION to ISOLATION, and the
    // membrane keeps a little extra stand-off for its taller relief.
    const tensionPush = clamp((t - this.membraneStart)
      / Math.max(0.001, this.isolationTime - this.membraneStart));
    const tensionRadius = 5.15 - tensionPush * 0.42 + membraneBlend * 0.90
      + motion * Math.sin(localTime * 0.095) * 0.040
      - beatPulse * 0.020 * motion;
    const tensionHeight = 2.22 - tensionPush * 0.22 + membraneBlend * 0.58
      + motion * Math.cos(localTime * 0.110) * 0.026;
    const tensionAngle = -0.055 + motion * Math.sin(localTime * 0.065 + 0.4) * 0.048;
    const tensionRoll = -0.010 + motion * Math.sin(localTime * 0.120 + 0.7) * 0.004;
    const tensionTargetX = PLATE_X + 0.05;
    const tensionTargetY = 0.100 + membraneBlend * 0.270
      + motion * Math.sin(localTime * 0.100) * 0.006;
    const tensionTargetZ = 0.015;
    cameraAngle = THREE.MathUtils.lerp(cameraAngle, tensionAngle, tensionRamp);
    cameraRadius = THREE.MathUtils.lerp(cameraRadius, tensionRadius, tensionRamp);
    cameraHeight = THREE.MathUtils.lerp(cameraHeight, tensionHeight, tensionRamp);
    targetX = THREE.MathUtils.lerp(targetX, tensionTargetX, tensionRamp);
    targetY = THREE.MathUtils.lerp(targetY, tensionTargetY, tensionRamp);
    targetZ = THREE.MathUtils.lerp(targetZ, tensionTargetZ, tensionRamp);
    cameraRoll = THREE.MathUtils.lerp(cameraRoll, tensionRoll, tensionRamp);
    cameraX = targetX + Math.sin(cameraAngle) * cameraRadius;
    cameraY = cameraHeight;
    cameraZ = targetZ + Math.cos(cameraAngle) * cameraRadius;
    // The final shot tracks onto the last grain across the final bar, so the
    // plate ghost has already receded when ISOLATION lands, then it settles
    // into one soft breath and hands cleanly to S09.
    const isoBreath = isolated ? Math.sin(isolationElapsed * 2.1) : 0;
    const trackTime = t - isoStart;
    const trackX = PLATE_X + 0.14 + Math.sin(trackTime * 0.5) * 0.035 * isoPush;
    const trackY = 0.62 + Math.sin(trackTime * 0.9) * 0.02 * isoPush + isoBreath * 0.012 * isoPush;
    const trackZ = 1.62 + Math.cos(trackTime * 0.7) * 0.015 * isoPush;
    cameraX = THREE.MathUtils.lerp(cameraX, trackX, isoPush);
    cameraY = THREE.MathUtils.lerp(cameraY, trackY, isoPush);
    cameraZ = THREE.MathUtils.lerp(cameraZ, trackZ, isoPush);
    targetX = THREE.MathUtils.lerp(targetX, PLATE_X, isoPush);
    targetY = THREE.MathUtils.lerp(targetY, 0.075, isoPush);
    targetZ = THREE.MathUtils.lerp(targetZ, 0, isoPush);
    cameraRoll = THREE.MathUtils.lerp(
      cameraRoll,
      Math.sin(trackTime * 0.6) * 0.005 * isoPush,
      isoPush,
    );
    this.camera.position.set(cameraX, cameraY, cameraZ);
    this.camera.lookAt(targetX, targetY, targetZ);
    this.camera.rotateZ(cameraRoll);

    if (this.scene.background instanceof THREE.Color) {
      (this.scene.background as THREE.Color).set('#04070a').multiplyScalar(isolated ? 0 : 1);
    }

    this.updateOverlay(
      t, beatIndex, modeMix, plateOverlayOpacity, lissajousOpacity, membraneBlend, isolated, ctx.reducedMotion,
    );
  }

  private updateLissajousHead(
    ratioA: readonly [number, number],
    ratioB: readonly [number, number],
    ratioMix: number,
    phase: number,
    harmonic: number,
    beatPhase: number,
    opacity: number,
  ): void {
    const ratioX = THREE.MathUtils.lerp(ratioA[0], ratioB[0], ratioMix);
    const ratioY = THREE.MathUtils.lerp(ratioA[1], ratioB[1], ratioMix);
    const qx = Math.sin(ratioX * phase + phase);
    const qy = Math.sin(ratioY * phase);
    const harmonicBow = Math.sin(phase * 2 - beatPhase * TAU) * harmonic * 0.012;
    const scale = 1.06 + harmonicBow;
    const x = qx * scale;
    const y = qy * scale;
    const z = 0.11 * Math.sin(phase * 2 + phase * 0.5)
      + 0.055 * Math.sin(phase * 3 - phase)
      + harmonicBow * 0.35;
    this.lissajousHeadPoint.set(x, y, z);
    this.lissajousHead.position.set(x, y, z + 0.012);
    this.lissajousHeadRing.scale.setScalar(1 + harmonic * 0.22);
    this.lissajousHeadDot.material.opacity = opacity * 0.95;
    this.lissajousHeadRing.material.opacity = opacity * (0.35 + harmonic * 0.35);
    this.lissajousHead.visible = opacity > 0.002;

    const guideX = this.lissajousGuideX.geometry.getAttribute('position') as THREE.BufferAttribute;
    const guideY = this.lissajousGuideY.geometry.getAttribute('position') as THREE.BufferAttribute;
    guideX.setXYZ(0, x, -1.02, -0.018);
    guideX.setXYZ(1, x, y, -0.018);
    guideY.setXYZ(0, -1.02, y, -0.018);
    guideY.setXYZ(1, x, y, -0.018);
    guideX.needsUpdate = true;
    guideY.needsUpdate = true;
    this.lissajousGuideX.material.opacity = opacity * 0.16;
    this.lissajousGuideY.material.opacity = opacity * 0.16;
    this.lissajousGuideX.visible = opacity > 0.002;
    this.lissajousGuideY.visible = opacity > 0.002;

    this.lissajousProjectionX.position.set(x, 0, -0.014);
    this.lissajousProjectionY.position.set(0, y, -0.014);
    this.lissajousProjectionX.material.opacity = opacity * 0.55;
    this.lissajousProjectionY.material.opacity = opacity * 0.55;
    this.lissajousProjectionX.visible = opacity > 0.002;
    this.lissajousProjectionY.visible = opacity > 0.002;
  }

  private updateOverlay(
    t: number,
    beatIndex: number,
    modeMix: number,
    plateOpacity: number,
    lissajousOpacity: number,
    membraneBlend: number,
    isolated: boolean,
    reducedMotion: boolean,
  ) {
    let departed = 0;
    let counterPulse = 0;
    for (let i = 0; i < 6; i++) {
      if (t >= this.departureTimes[i]) departed++;
      counterPulse = Math.max(counterPulse, Math.exp(-Math.pow((t - this.departureTimes[i]) / 0.17, 2)));
    }
    const remaining = isolated ? 1 : departed > 0 ? this.activeLimits[departed - 1] : GRAIN_COUNT;
    const curveField = smooth((t - (this.membraneStart - 0.2)) / 1.4) > 0.8;
    const countText = isolated
      ? 'N = 1'
      : curveField
        ? `N = ${formatCount(remaining)} · RETAINED · CURVE FIELD`
        : departed > 0
          ? `N = ${formatCount(remaining)} · DEPARTURE ${String(departed).padStart(2, '0')} / 06`
          : 'N = 1 000 000 · GPU SAND';
    if (this.grainCountLabel.textContent !== countText) this.grainCountLabel.textContent = countText;

    const trajectoryText = curveField
      ? [
        'CURVE FIELD / NODAL + STANDING-WAVE BANDS',
        'TENSION ∝ |cos(mπx)cos(nπy) − cos(nπx)cos(mπy)|',
        'RADIAL / ANGULAR DEFORMATION · BEAT-LOCKED',
        `RETAINED ${formatCount(remaining)} · ONE GRAIN AT ISOLATION`,
      ].join('\n')
      : [
        'TRAJECTORIES / 76% PRIMARY · RADIAL + TANGENTIAL',
        'VORTEX CW ↔ CCW · LIFT −2.2…+5.8 · g 2.4…6.0',
        '24% SECONDARY · BURST AT 0.22…0.58τ',
        departed > 0
          ? `WAVE ${String(departed).padStart(2, '0')} / 06 · RETAINED ${formatCount(remaining)} = PREVIOUS × 4/5`
          : 'LAUNCH 00 / 06 · EACH WAVE REMOVES EXACTLY 1/5',
      ].join('\n');
    if (this.departureLegend.textContent !== trajectoryText) this.departureLegend.textContent = trajectoryText;

    const previousModeIndex = (beatIndex - 1 + CHLADNI_MODES.length) % CHLADNI_MODES.length;
    const currentModeIndex = beatIndex % CHLADNI_MODES.length;
    const shownModeIndex = modeMix < 0.5 ? previousModeIndex : currentModeIndex;
    const shownMode = CHLADNI_MODES[shownModeIndex];
    if (this.timelinePreviousMode !== previousModeIndex || this.timelineCurrentMode !== currentModeIndex) {
      for (let i = 0; i < this.modeTimelineItems.length; i++) {
        this.modeTimelineItems[i].classList.toggle('is-current', i === currentModeIndex);
        this.modeTimelineItems[i].classList.toggle('is-previous', i === previousModeIndex && i !== currentModeIndex);
      }
      this.timelinePreviousMode = previousModeIndex;
      this.timelineCurrentMode = currentModeIndex;
    }
    const modeText = `MODE ${String(shownModeIndex + 1).padStart(2, '0')} / 08 · (m,n) = (${shownMode[0]},${shownMode[1]}) · MORPH ${Math.round(modeMix * 100)}%`;
    if (this.modeLabel.textContent !== modeText) this.modeLabel.textContent = modeText;

    const stressText = membraneBlend > 0.45
      ? [
        'J₄(j₄,₅r)·cos(4θ) · CLAMPED RIM',
        'NODAL RINGS 05 · ANGULAR LOBES 08',
        'σ_rr ∝ J₄″(j₄,₅r)·cos(4θ) · ∂w/∂r=0',
      ].join('\n')
      : [
        `MODE (m,n) = (${shownMode[0]},${shownMode[1]}) · n/m = ${(shownMode[1] / shownMode[0]).toFixed(2)}`,
        `f_nm ∝ (m/a)²+(n/b)² = ${shownMode[0] * shownMode[0] + shownMode[1] * shownMode[1]}`,
        'σ ∥ (m,n) · |F|=0 ON NODES · ∇²w MAX',
      ].join('\n');
    if (this.stressReadout.textContent !== stressText) this.stressReadout.textContent = stressText;

    const shownRatioIndex = (beatIndex + (modeMix < 0.5 ? 1 : 2)) % MELODY_RATIOS.length;
    const shownRatio = MELODY_RATIOS[shownRatioIndex];
    const ratioText = `f_y : f_x = ${shownRatio[1]} : ${shownRatio[0]} · ${MELODY_NAMES[shownRatioIndex]}`;
    if (this.lissajousRatioLabel.textContent !== ratioText) this.lissajousRatioLabel.textContent = ratioText;

    const displayClock = reducedMotion ? 0 : Math.floor(Math.max(0, t - this.sectionStart) * 12) / 12;
    const headPhase = reducedMotion ? 0 : Math.max(0, t - this.sectionStart) * TAU * 0.42;
    const headWrapped = ((headPhase % TAU) + TAU) % TAU;
    const signed = (value: number, digits: number) => `${value < 0 ? '−' : '+'}${Math.abs(value).toFixed(digits)}`;
    const harmonicText = [
      'x(τ)=sin(f_xτ+φ) · y(τ)=sin(f_yτ)',
      'z(τ)=0.11sin(2τ+φ/2)+0.055sin(3τ−φ)',
      `DEPTH HARMONICS 2:3 · φ=${headWrapped.toFixed(2)} RAD`,
    ].join('\n');
    if (this.lissajousHarmonicLabel.textContent !== harmonicText) {
      this.lissajousHarmonicLabel.textContent = harmonicText;
    }
    const headText = [
      `PHASE HEAD / φ=${headWrapped.toFixed(2)} RAD`,
      `x=${signed(this.lissajousHeadPoint.x, 2)} · y=${signed(this.lissajousHeadPoint.y, 2)} · z=${signed(this.lissajousHeadPoint.z, 3)}`,
    ].join('\n');
    if (this.lissajousPhaseLabel.textContent !== headText) {
      this.lissajousPhaseLabel.textContent = headText;
    }

    const sectionClock = displayClock;
    const scanCycle = (sectionClock * 0.17) % 1;
    const sliceIndex = Math.min(5, Math.floor(scanCycle * 6));
    const sliceHeight = 0.085 + sliceIndex * 0.088;
    const scan = reducedMotion ? 0 : scanCycle * 2.5 - 1.25;
    const crossSectionText = `STANDING-WAVE CUT ${String(sliceIndex + 1).padStart(2, '0')} / 06 · z=${signed(sliceHeight, 3)} · SCAN q=${signed(scan, 3)}`;
    if (this.crossSectionLabel.textContent !== crossSectionText) this.crossSectionLabel.textContent = crossSectionText;

    const membraneClock = Math.max(0, t - this.membraneStart);
    const ringIndex = reducedMotion ? 3 : Math.floor((membraneClock * 0.18) % 5) + 1;
    const membraneZeroText = [
      'ZERO CONTOURS / CENTER 01 · RADIAL 05 · DIAMETERS 04',
      `RING ${String(ringIndex).padStart(2, '0')} / 05 · ANGULAR LOBES 08 · CLAMPED RIM`,
    ].join('\n');
    if (this.membraneZeroLabel.textContent !== membraneZeroText) {
      this.membraneZeroLabel.textContent = membraneZeroText;
    }

    const cameraPhase = isolated
      ? 'CAMERA / SINGLE-GRAIN LOCK'
      : membraneBlend > 0.55
        ? 'CAMERA / MEMBRANE LOW ORBIT'
        : t >= this.membraneStart + 0.45
          ? 'CAMERA / LOW-PUSH TENSION ORBIT'
          : departed > 0
            ? 'CAMERA / DEPARTURE COUNTER-ORBIT'
            : t < this.vibrationStart
              ? 'CAMERA / PLATE APPROACH'
              : 'CAMERA / NODAL SURVEY';
    if (this.cameraPhaseLabel.textContent !== cameraPhase) this.cameraPhaseLabel.textContent = cameraPhase;

    if (isolated || reducedMotion || counterPulse < 0.002) {
      this.grainCountLabel.style.transform = 'none';
      this.grainCountLabel.style.color = '#c9d8ce';
      this.grainCountLabel.style.textShadow = '';
    } else {
      this.grainCountLabel.style.transform = `scale(${1 + counterPulse * 0.045})`;
      this.grainCountLabel.style.color = `rgb(${Math.round(201 + counterPulse * 32)}, ${Math.round(216 + counterPulse * 19)}, 206)`;
      this.grainCountLabel.style.textShadow = `0 0 ${8 + counterPulse * 20}px rgba(120, 220, 230, ${0.1 + counterPulse * 0.55}), 0 1px 8px #000`;
    }

    const trajectoryOpacity = isolated ? 0 : plateOpacity * smooth((t - this.vibrationStart) / 0.75);
    const decorationOpacity = Math.max(plateOpacity, membraneBlend);
    this.grainCountLabel.style.opacity = isolated ? '0' : String(plateOpacity);
    this.chladniEquation.style.opacity = isolated ? '0' : String(plateOpacity);
    this.modeLabel.style.opacity = isolated ? '0' : String(plateOpacity);
    this.modeTimelineHeading.style.opacity = isolated ? '0' : String(plateOpacity);
    this.modeTimeline.style.opacity = isolated ? '0' : String(plateOpacity);
    this.heatLegend.style.opacity = isolated ? '0' : String(plateOpacity);
    this.crossSectionLabel.style.opacity = isolated ? '0' : String(plateOpacity);
    this.departureLegend.style.opacity = isolated ? '0' : String(trajectoryOpacity);
    this.lissajousLabel.style.opacity = isolated ? '0' : String(lissajousOpacity);
    this.lissajousRatioLabel.style.opacity = isolated ? '0' : String(lissajousOpacity);
    this.lissajousHarmonicLabel.style.opacity = isolated ? '0' : String(lissajousOpacity);
    this.lissajousPhaseLabel.style.opacity = isolated ? '0' : String(lissajousOpacity);
    this.membraneEquation.style.opacity = isolated ? '0' : String(membraneBlend);
    this.membraneMetaLabel.style.opacity = isolated ? '0' : String(membraneBlend);
    this.membraneZeroLabel.style.opacity = isolated ? '0' : String(membraneBlend);
    this.cameraPhaseLabel.style.opacity = isolated ? '0' : String(decorationOpacity);
    const stressOpacity = isolated
      ? 0
      : clamp(smooth((t - (this.membraneStart + 0.4)) / 0.7))
        * (1 - smooth((t - (this.isolationTime - 1.5)) / 1.3));
    this.stressReadout.style.opacity = String(stressOpacity);

    if (this.topRule) this.topRule.style.opacity = isolated ? '0' : '1';
    if (this.sectionIndex) this.sectionIndex.style.opacity = isolated ? '0' : '1';
  }
}

export const s08: SceneModule = {
  id: 'S08',
  title: 'VIBRATION / ISOLATION',
  create: () => new VibrationScene(),
};

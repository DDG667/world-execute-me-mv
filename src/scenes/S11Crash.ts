import * as THREE from 'three';
import type { SceneContext, SceneModule } from '../core/types';
import { clamp, mulberry32, smooth } from '../core/math';
import { BaseScene } from './BaseScene';
import { MotionHud, ParticleField } from './MotionKit';
import { DepthGrid } from './DepthKit';

const fullscreenVertex = /* glsl */`
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

// A beam is a unit cylinder. Its two lattice endpoints are warped on the GPU;
// repeated-domain spacing contracts while the structure falls and buckles.
const beamVertex = /* glsl */`
  attribute vec3 aStart;
  attribute vec3 aEnd;
  attribute float aSeed;
  attribute float aFail;
  uniform float uTime;
  uniform float uCollapse;
  uniform float uRadius;
  varying vec3 vNormal;
  varying vec3 vColor;
  varying float vAlong;
  varying float vFail;
  varying float vSeed;
  varying float vDepth;

  vec3 collapsePoint(vec3 p, float seed) {
    float c = uCollapse;
    p *= 1.0 - 0.86 * c;
    p.y -= c * c * (6.4 + 4.2 * seed);
    float twist = c * (0.72 + seed * 0.85) + 0.075 * c * c * p.y;
    float cs = cos(twist), sn = sin(twist);
    p.xz = mat2(cs, -sn, sn, cs) * p.xz;
    p.x += sin(p.y * 0.72 + seed * 17.0 + uTime * 0.68) * c * c * 2.15;
    p.z += cos(p.y * 0.61 + seed * 13.0 - uTime * 0.53) * c * c * 1.85;
    p.y += sin(seed * 31.0 + uTime * 1.1) * c * c * c * 0.55;
    return p;
  }

  void main() {
    vec3 a = collapsePoint(aStart, aSeed);
    vec3 b = collapsePoint(aEnd, aSeed);
    float dead = smoothstep(aFail, aFail + 0.018, uCollapse);
    float gap = smoothstep(aFail, min(1.0, aFail + 0.15), uCollapse) * 0.52;
    vAlong = position.y + 0.5;
    float along = clamp(vAlong + sign(position.y) * gap * dead, 0.0, 1.0);
    vec3 tangent = normalize(b - a + vec3(0.00001));
    vec3 helper = abs(tangent.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 side = normalize(cross(tangent, helper));
    vec3 up = normalize(cross(tangent, side));
    vec3 world = mix(a, b, along) + side * position.x * uRadius + up * position.z * uRadius;
    vNormal = normalize(side * normal.x + tangent * normal.y + up * normal.z);
    vec3 red = vec3(0.70, 0.20, 0.16);
    vec3 yellow = vec3(0.62, 0.43, 0.10);
    vec3 blue = vec3(0.13, 0.30, 0.60);
    vec3 axis = abs(normalize(aEnd - aStart));
    vColor = axis.x > 0.9 ? red : (axis.y > 0.9 ? yellow : blue);
    vFail = aFail;
    vSeed = aSeed;
    vec4 mv = modelViewMatrix * vec4(world, 1.0);
    vDepth = -mv.z;
    gl_Position = projectionMatrix * mv;
  }
`;

const beamFragment = /* glsl */`
  uniform float uCollapse;
  uniform float uTime;
  uniform float uOpacity;
  uniform float uSortAmount;
  varying vec3 vNormal;
  varying vec3 vColor;
  varying float vAlong;
  varying float vFail;
  varying float vSeed;
  varying float vDepth;
  void main() {
    float age = uCollapse - vFail;
    float opened = smoothstep(vFail + 0.012, vFail + 0.075, uCollapse);
    if (opened > 0.0 && abs(vAlong - 0.5) < opened * 0.52) discard;
    float remaining = 1.0 - smoothstep(vFail + 0.03, vFail + 0.24, uCollapse);
    if (remaining < 0.008) discard;
    float flash = exp(-pow(age / 0.022, 2.0));
    float key = max(0.0, dot(normalize(vNormal), normalize(vec3(-0.4, 0.8, 0.55))));
    float rim = pow(1.0 - abs(key), 2.0);
    float flicker = 0.94 + 0.06 * sin(uTime * 41.0 + vSeed * 91.0);
    float gate = 1.0 - 0.6 * uSortAmount;
    vec3 color = vColor * (0.12 + key * 0.48 + rim * 0.22) * flicker;
    color += vec3(0.85, 0.52, 0.28) * flash * 1.5 * gate;
    color = mix(color, vec3(0.75, 0.015, 0.24), flash * 0.5);
    // Far lattice recedes into deep blue-black; near structure stays restrained.
    float fog = exp(-max(0.0, vDepth - 6.5) * 0.135);
    color = mix(vec3(0.008, 0.016, 0.040), color, fog);
    gl_FragColor = vec4(color * remaining, remaining * uOpacity);
  }
`;

const nodeVertex = /* glsl */`
  attribute float aSeed;
  attribute float aFail;
  uniform float uTime;
  uniform float uCollapse;
  uniform float uResolutionY;
  varying float vFlash;
  varying float vRemaining;
  varying float vSeed;
  varying float vDepth;
  vec3 collapsePoint(vec3 p, float seed) {
    float c = uCollapse;
    p *= 1.0 - 0.86 * c;
    p.y -= c * c * (6.4 + 4.2 * seed);
    float twist = c * (0.72 + seed * 0.85) + 0.075 * c * c * p.y;
    float cs = cos(twist), sn = sin(twist);
    p.xz = mat2(cs, -sn, sn, cs) * p.xz;
    p.x += sin(p.y * 0.72 + seed * 17.0 + uTime * 0.68) * c * c * 2.15;
    p.z += cos(p.y * 0.61 + seed * 13.0 - uTime * 0.53) * c * c * 1.85;
    p.y += sin(seed * 31.0 + uTime * 1.1) * c * c * c * 0.55;
    return p;
  }
  void main() {
    vec3 p = collapsePoint(position, aSeed);
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    vFlash = exp(-pow((uCollapse - aFail) / 0.035, 2.0));
    vRemaining = 1.0 - smoothstep(aFail + 0.03, aFail + 0.30, uCollapse);
    vSeed = aSeed;
    float depth = -mv.z;
    vDepth = depth;
    float depthFade = exp(-max(0.0, depth - 6.5) * 0.135);
    gl_PointSize = clamp((17.0 + vFlash * 25.0) * uResolutionY / max(2.0, depth * 360.0), 1.0, 7.0) * mix(0.4, 1.0, depthFade);
    gl_Position = projectionMatrix * mv;
  }
`;

const nodeFragment = /* glsl */`
  uniform float uSortAmount;
  varying float vFlash;
  varying float vRemaining;
  varying float vSeed;
  varying float vDepth;
  void main() {
    vec2 q = gl_PointCoord - 0.5;
    float d = length(q);
    if (d > 0.5 || vRemaining < 0.01) discard;
    float core = 1.0 - smoothstep(0.05, 0.48, d);
    float gate = 1.0 - 0.6 * uSortAmount;
    float fog = exp(-max(0.0, vDepth - 6.5) * 0.135);
    vec3 color = mix(vec3(0.62, 0.70, 0.76), vec3(0.95, 0.03, 0.30), vFlash);
    gl_FragColor = vec4(color * (0.62 + vFlash * 1.35 * gate) * fog, core * vRemaining * fog);
  }
`;

// Solid icosahedral cores sit inside the original additive node glints. Both
// use the same per-node failure attributes and absolute-time collapse field.
const nodeVolumeVertex = /* glsl */`
  attribute vec3 aOrigin;
  attribute float aSeed;
  attribute float aFail;
  uniform float uTime;
  uniform float uCollapse;
  varying float vFlash;
  varying float vRemaining;
  varying float vSeed;
  varying vec3 vNormal;
  varying float vDepth;
  vec3 collapsePoint(vec3 p, float seed) {
    float c = uCollapse;
    p *= 1.0 - 0.86 * c;
    p.y -= c * c * (6.4 + 4.2 * seed);
    float twist = c * (0.72 + seed * 0.85) + 0.075 * c * c * p.y;
    float cs = cos(twist), sn = sin(twist);
    p.xz = mat2(cs, -sn, sn, cs) * p.xz;
    p.x += sin(p.y * 0.72 + seed * 17.0 + uTime * 0.68) * c * c * 2.15;
    p.z += cos(p.y * 0.61 + seed * 13.0 - uTime * 0.53) * c * c * 1.85;
    p.y += sin(seed * 31.0 + uTime * 1.1) * c * c * c * 0.55;
    return p;
  }
  void main() {
    vec3 p = collapsePoint(aOrigin, aSeed);
    vFlash = exp(-pow((uCollapse - aFail) / 0.035, 2.0));
    vRemaining = 1.0 - smoothstep(aFail + 0.03, aFail + 0.30, uCollapse);
    vSeed = aSeed;
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    float depth = -mv.z;
    vDepth = depth;
    float depthFade = exp(-max(0.0, depth - 8.0) * 0.085);
    float radius = (0.075 + vFlash * 0.085) * max(0.001, vRemaining) * mix(0.4, 1.0, depthFade);
    p += position * radius;
    mv = modelViewMatrix * vec4(p, 1.0);
    vNormal = normalize(normalMatrix * normal);
    gl_Position = projectionMatrix * mv;
  }
`;

const nodeVolumeFragment = /* glsl */`
  uniform float uSortAmount;
  varying float vFlash;
  varying float vRemaining;
  varying float vSeed;
  varying vec3 vNormal;
  varying float vDepth;
  void main() {
    if (vRemaining < 0.01) discard;
    float key = max(0.0, dot(normalize(vNormal), normalize(vec3(-0.4, 0.8, 0.55))));
    float rim = pow(1.0 - abs(key), 2.0);
    float gate = 1.0 - 0.6 * uSortAmount;
    float fog = exp(-max(0.0, vDepth - 8.0) * 0.085);
    vec3 color = mix(vec3(0.20, 0.34, 0.46), vec3(0.95, 0.04, 0.30), vFlash);
    color *= 0.28 + key * 0.62 + rim * 0.34;
    color += vec3(0.85, 0.55, 0.38) * vFlash * 1.1 * gate;
    color = mix(vec3(0.008, 0.016, 0.040), color, fog);
    gl_FragColor = vec4(color, vRemaining * (0.68 + vSeed * 0.2) * mix(0.25, 1.0, fog));
  }
`;

// Non-dust debris retains its point glints and gains real tetrahedral mass.
// The trajectory is identical to particleVertex; only the primitive differs.
const shardVertex = /* glsl */`
  attribute vec3 aOrigin;
  attribute vec3 aVelocity;
  attribute vec4 aSeed;
  attribute float aFail;
  uniform float uTime;
  uniform float uCollapse;
  uniform float uNaN;
  uniform float uMotion;
  varying float vAlpha;
  varying float vFlash;
  varying float vSeed;
  varying vec3 vNormal;
  varying float vDepth;
  vec3 collapsePointAt(vec3 p, float seed, float c) {
    p *= 1.0 - 0.86 * c;
    p.y -= c * c * (6.4 + 4.2 * seed);
    float twist = c * (0.72 + seed * 0.85) + 0.075 * c * c * p.y;
    float cs = cos(twist), sn = sin(twist);
    p.xz = mat2(cs, -sn, sn, cs) * p.xz;
    p.x += sin(p.y * 0.72 + seed * 17.0 + uTime * 0.68) * c * c * 2.15;
    p.z += cos(p.y * 0.61 + seed * 13.0 - uTime * 0.53) * c * c * 1.85;
    p.y += sin(seed * 31.0 + uTime * 1.1) * c * c * c * 0.55;
    return p;
  }
  void main() {
    float age = max(0.0, uCollapse - aFail);
    vec3 p = collapsePointAt(aOrigin, aSeed.x, min(uCollapse, aFail));
    float drag = 1.0 - exp(-age * (1.4 + aSeed.w));
    p += aVelocity * drag * (1.3 + aSeed.y * 1.8) * uMotion;
    p.y -= age * age * (0.5 + aSeed.z * 1.8) * uMotion;
    p.x += sin(age * 9.0 + aSeed.z * 31.0) * age * 0.22 * uMotion;
    p.z += cos(age * 8.0 + aSeed.y * 27.0) * age * 0.20 * uMotion;
    float spin = uTime * mix(0.35, 2.8, aSeed.z) * uMotion + aSeed.y * 6.28318;
    float cs = cos(spin), sn = sin(spin);
    vec3 local = position;
    local.xy = mat2(cs, -sn, sn, cs) * local.xy;
    local.yz = mat2(cs, -sn, sn, cs) * local.yz;
    float scale = (0.06 + aSeed.y * 0.11) * smoothstep(0.0, 0.025, age);
    p += local * scale;
    vNormal = normalize(normalMatrix * normal);
    vAlpha = (1.0 - uNaN) * smoothstep(0.0, 0.012, age);
    vAlpha *= 1.0 - smoothstep(0.55, 1.20, age);
    vFlash = exp(-pow(age / 0.028, 2.0));
    vSeed = aSeed.x;
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    vDepth = -mv.z;
    gl_Position = projectionMatrix * mv;
  }
`;

const shardFragment = /* glsl */`
  uniform float uSortAmount;
  varying float vAlpha;
  varying float vFlash;
  varying float vSeed;
  varying vec3 vNormal;
  varying float vDepth;
  void main() {
    if (vAlpha < 0.01) discard;
    float key = max(0.0, dot(normalize(vNormal), normalize(vec3(-0.4, 0.8, 0.55))));
    float rim = pow(1.0 - abs(key), 2.0);
    float gate = 1.0 - 0.6 * uSortAmount;
    float fog = exp(-max(0.0, vDepth - 8.0) * 0.085);
    vec3 color = mix(vec3(0.8, 0.58, 0.14), vec3(0.36, 0.60, 0.70), vSeed);
    color *= 0.26 + key * 0.92 + rim * 0.30;
    color += vec3(0.85, 0.58, 0.36) * vFlash * 1.3 * gate;
    color = mix(vec3(0.008, 0.016, 0.040), color, fog);
    gl_FragColor = vec4(color, vAlpha * 0.88 * mix(0.3, 1.0, fog));
  }
`;

// Failure rings share the beam collapse transform, so each shock is born at
// the exact midpoint and normalized failure time of its source beam. Three
// orthogonal rings per source make the wavefront spatial rather than a decal.
const shockVertex = /* glsl */`
  attribute vec3 aStart;
  attribute vec3 aEnd;
  attribute float aSeed;
  attribute float aFail;
  attribute float aPlane;
  uniform float uTime;
  uniform float uCollapse;
  uniform float uNaN;
  uniform float uMotion;
  varying float vAlpha;
  varying float vAge;
  varying float vSeed;
  varying float vPlane;
  varying float vDepth;
  vec3 collapsePoint(vec3 p, float seed) {
    float c = uCollapse;
    p *= 1.0 - 0.86 * c;
    p.y -= c * c * (6.4 + 4.2 * seed);
    float twist = c * (0.72 + seed * 0.85) + 0.075 * c * c * p.y;
    float cs = cos(twist), sn = sin(twist);
    p.xz = mat2(cs, -sn, sn, cs) * p.xz;
    p.x += sin(p.y * 0.72 + seed * 17.0 + uTime * 0.68) * c * c * 2.15;
    p.z += cos(p.y * 0.61 + seed * 13.0 - uTime * 0.53) * c * c * 1.85;
    p.y += sin(seed * 31.0 + uTime * 1.1) * c * c * c * 0.55;
    return p;
  }
  void main() {
    vec3 a = collapsePoint(aStart, aSeed);
    vec3 b = collapsePoint(aEnd, aSeed);
    float age = uCollapse - aFail;
    vec3 tangent = normalize(b - a + vec3(0.00001));
    vec3 helper = abs(tangent.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 side = normalize(cross(tangent, helper));
    vec3 up = normalize(cross(side, tangent));
    vec3 axisA = side;
    vec3 axisB = up;
    if (aPlane > 0.5 && aPlane < 1.5) {
      axisA = tangent;
      axisB = up;
    } else if (aPlane > 1.5) {
      axisA = side;
      axisB = tangent;
    }
    float radius = (0.12 + max(age, 0.0) * (5.4 + aSeed * 2.0)) * mix(0.42, 1.0, uMotion);
    vec3 world = mix(a, b, 0.5) + (axisA * position.x + axisB * position.y) * radius * (1.0 + aPlane * 0.045);
    vAlpha = smoothstep(0.0, 0.012, age) * (1.0 - smoothstep(0.055, 0.30, age)) * (1.0 - uNaN);
    vAlpha *= mix(0.82, 0.34, aPlane * 0.5);
    vAge = age;
    vSeed = aSeed;
    vPlane = aPlane;
    vec4 mv = modelViewMatrix * vec4(world, 1.0);
    vDepth = -mv.z;
    gl_Position = projectionMatrix * mv;
  }
`;

const shockFragment = /* glsl */`
  uniform float uSortAmount;
  varying float vAlpha;
  varying float vAge;
  varying float vSeed;
  varying float vPlane;
  varying float vDepth;
  void main() {
    float heat = exp(-max(vAge, 0.0) * 30.0);
    float flicker = 0.88 + 0.12 * sin(vAge * 105.0 + vSeed * 37.0 + vPlane * 1.7);
    float gate = 1.0 - 0.6 * uSortAmount;
    float fog = exp(-max(0.0, vDepth - 8.0) * 0.085);
    vec3 color = mix(vec3(0.95, 0.13, 0.04), vec3(0.95, 0.72, 0.42), heat);
    color = mix(vec3(0.008, 0.016, 0.040), color, fog);
    gl_FragColor = vec4(color * (0.70 + heat * 0.55 * gate), vAlpha * 0.76 * flicker * mix(0.3, 1.0, fog));
  }
`;

// One deterministic GPU point system serves both structural debris and the
// terminal NaN sparks. Branching on uSpark keeps the update allocation-free.
const particleVertex = /* glsl */`
  attribute vec3 aVelocity;
  attribute vec4 aSeed;
  attribute float aFail;
  attribute float aKind;
  uniform float uTime;
  uniform float uCollapse;
  uniform float uNaN;
  uniform float uNaNAge;
  uniform float uMotion;
  uniform float uResolutionY;
  uniform float uSize;
  uniform float uSpark;
  varying float vAlpha;
  varying float vKind;
  varying float vSeed;
  varying float vSpin;
  varying float vDepth;
  vec3 collapsePointAt(vec3 p, float seed, float c) {
    p *= 1.0 - 0.86 * c;
    p.y -= c * c * (6.4 + 4.2 * seed);
    float twist = c * (0.72 + seed * 0.85) + 0.075 * c * c * p.y;
    float cs = cos(twist), sn = sin(twist);
    p.xz = mat2(cs, -sn, sn, cs) * p.xz;
    p.x += sin(p.y * 0.72 + seed * 17.0 + uTime * 0.68) * c * c * 2.15;
    p.z += cos(p.y * 0.61 + seed * 13.0 - uTime * 0.53) * c * c * 1.85;
    p.y += sin(seed * 31.0 + uTime * 1.1) * c * c * c * 0.55;
    return p;
  }
  void main() {
    vec3 p;
    float alpha;
    if (uSpark > 0.5) {
      float age = max(0.0, uNaNAge - aSeed.w * 0.30);
      float side = aSeed.x < 0.5 ? -1.0 : 1.0;
      vec3 center = vec3(side * (1.1 + aSeed.y * 1.7), -2.3 + aSeed.z * 1.8, -1.2);
      vec3 direction = normalize(aVelocity + vec3(0.0001));
      float reach = (0.25 + age * (1.8 + aSeed.z * 2.8)) * mix(0.30, 1.0, uMotion);
      p = center + direction * reach;
      p.x += sin(age * 13.0 + aSeed.y * 41.0) * age * 0.62 * uMotion;
      p.y += cos(age * 9.0 + aSeed.z * 29.0) * age * 0.48 * uMotion;
      p.z += sin(age * 11.0 + aSeed.x * 33.0) * age * 0.55 * uMotion;
      alpha = uNaN * smoothstep(0.0, 0.04, age) * (1.0 - smoothstep(1.8, 3.2, age));
      alpha *= 0.35 + 0.65 * aSeed.y;
    } else {
      float age = max(0.0, uCollapse - aFail);
      p = collapsePointAt(position, aSeed.x, min(uCollapse, aFail));
      float drag = 1.0 - exp(-age * (1.4 + aSeed.w));
      p += aVelocity * drag * (1.3 + aSeed.y * 1.8) * uMotion;
      p.y -= age * age * (0.5 + aSeed.z * 1.8) * uMotion;
      p.x += sin(age * 9.0 + aSeed.z * 31.0) * age * 0.22 * uMotion;
      p.z += cos(age * 8.0 + aSeed.y * 27.0) * age * 0.20 * uMotion;
      alpha = (1.0 - uNaN) * smoothstep(0.0, 0.012, age);
      alpha *= 1.0 - smoothstep(0.55, 1.20, age);
      alpha *= mix(1.0, 0.42, step(0.5, aKind));
    }
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    gl_Position = projectionMatrix * mv;
    gl_PointSize = clamp(uSize * uResolutionY / max(2.0, -mv.z * 150.0), 1.0, 7.5);
    vDepth = -mv.z;
    vAlpha = alpha;
    vKind = aKind;
    vSeed = aSeed.x;
    vSpin = uTime * mix(0.35, 2.8, aSeed.z) * uMotion + aSeed.y * 6.28318;
  }
`;

const particleFragment = /* glsl */`
  uniform vec3 uColorA;
  uniform vec3 uColorB;
  uniform float uOpacity;
  uniform float uSpark;
  varying float vAlpha;
  varying float vKind;
  varying float vSeed;
  varying float vSpin;
  varying float vDepth;
  void main() {
    vec2 q = gl_PointCoord - 0.5;
    float shape;
    float fog = exp(-max(0.0, vDepth - 8.0) * 0.06);
    vec3 color = mix(uColorA, uColorB, vSeed) * mix(0.45, 1.0, fog);
    if (uSpark > 0.5) {
      float d = length(q);
      float core = 1.0 - smoothstep(0.02, 0.48, d);
      float diagonal = abs(q.x + q.y);
      float ray = (1.0 - smoothstep(0.025, 0.11, diagonal)) * (1.0 - smoothstep(0.20, 0.50, length(q)));
      shape = core * 0.72 + ray * 0.55;
      color = mix(color, vec3(1.0, 0.82, 0.96), core * 0.55);
    } else if (vKind > 0.5) {
      float d = length(q) * 2.0;
      if (d > 1.0) discard;
      shape = pow(1.0 - d, 2.2);
    } else {
      float cs = cos(vSpin), sn = sin(vSpin);
      q = mat2(cs, -sn, sn, cs) * q;
      vec2 d = abs(q);
      float shard = (1.0 - smoothstep(0.07, 0.15, d.x)) * (1.0 - smoothstep(0.34, 0.49, d.y));
      float chip = (1.0 - smoothstep(0.12, 0.22, d.x)) * (1.0 - smoothstep(0.12, 0.22, d.y));
      shape = max(shard, chip * 0.55);
    }
    if (shape < 0.01) discard;
    gl_FragColor = vec4(color * (0.85 + shape * 0.32), shape * vAlpha * uOpacity);
  }
`;

// Actual GPU bitonic sort. Every row is a power-of-two sequence; the k/j
// stages below perform all 45 compare-exchange passes for a 512px row.
// The audio threshold changes the sort key: selected bright pixels sort by
// luminance, while sub-threshold pixels form a separate dark partition.
const sortFragment = /* glsl */`
  uniform sampler2D tInput;
  uniform vec2 uResolution;
  uniform float uStage;
  uniform float uPass;
  uniform float uThreshold;
  uniform float uTime;
  uniform float uDirection;
  uniform float uWindow;
  varying vec2 vUv;
  float sortLuminance(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
  float sortKey(vec3 c) {
    float l = sortLuminance(c);
    float selected = smoothstep(uThreshold - 0.025, uThreshold + 0.025, l);
    return mix(-l - 2.0, l, selected);
  }
  void main() {
    float x = floor(vUv.x * uResolution.x);
    float lane = floor(vUv.y * 24.0);
    // Local windows keep the image readable: every compare-exchange partner
    // and every bitonic direction rebase to the window that contains x.
    // uWindow == uResolution.x recovers the original full-row network.
    float windowSize = max(2.0, uWindow);
    float windowStart = floor(x / windowSize) * windowSize;
    float windowEnd = min(windowStart + windowSize - 1.0, uResolution.x - 1.0);
    // Stages larger than the window belong to the full-row network; they become
    // identity passes so each window still gets a complete bitonic sort.
    float activePass = uStage <= windowSize + 0.5 ? 1.0 : 0.0;
    float lower = activePass > 0.5 ? mod(floor((x - windowStart) / uPass), 2.0) : 0.0;
    float partner = activePass > 0.5
      ? clamp(lower < 0.5 ? x + uPass : x - uPass, windowStart, windowEnd)
      : x;
    vec2 partnerUv = vec2(clamp((partner + 0.5) / uResolution.x, 0.0, 1.0), vUv.y);
    vec4 a = texture2D(tInput, vUv);
    vec4 b = texture2D(tInput, partnerUv);
    float ka = sortKey(a.rgb);
    float kb = sortKey(b.rgb);
    if (mod(lane + uDirection, 2.0) > 0.5) { ka = -ka; kb = -kb; }
    bool ascending = mod(floor((x - windowStart) / uStage), 2.0) < 0.5;
    bool takeMin = activePass > 0.5 ? ascending == (lower < 0.5) : true;
    bool chooseA = takeMin ? ka <= kb : ka >= kb;
    gl_FragColor = vec4((chooseA ? a : b).rgb, 1.0);
  }
`;

// Four instanced panels reconstruct the actual sorted GPU frame as separated
// quadrants. No pixel readback or second sort is involved.
const sortPanelVertex = /* glsl */`
  attribute vec3 aOffset;
  attribute float aAngle;
  attribute float aPanel;
  uniform float uTime;
  uniform float uCollapse;
  uniform float uMotion;
  varying vec2 vUv;
  varying float vPanel;
  varying float vDepth;
  void main() {
    vec3 p = position;
    p.xy *= vec2(2.5, 1.40625);
    float cs = cos(aAngle), sn = sin(aAngle);
    p.xz = mat2(cs, -sn, sn, cs) * p.xz;
    p += aOffset;
    p.y -= uCollapse * uCollapse * 1.25;
    p.z += sin(uTime * 0.23 + aPanel * 1.7) * 0.08 * uMotion;
    float twist = uCollapse * 0.16;
    cs = cos(twist); sn = sin(twist);
    p.xz = mat2(cs, -sn, sn, cs) * p.xz;
    vUv = uv;
    vPanel = aPanel;
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    vDepth = -mv.z;
    gl_Position = projectionMatrix * mv;
  }
`;

const sortPanelFragment = /* glsl */`
  uniform sampler2D tSorted;
  uniform float uTime;
  uniform float uSortAmount;
  uniform float uNaN;
  uniform float uThreshold;
  uniform float uMotion;
  uniform float uOpacity;
  varying vec2 vUv;
  varying float vPanel;
  varying float vDepth;
  void main() {
    vec2 quadrant = vec2(mod(vPanel, 2.0), floor(vPanel * 0.5));
    vec2 uv = (vUv + quadrant) * 0.5;
    vec3 color = texture2D(tSorted, uv).rgb;
    float edgeDistance = min(min(vUv.x, 1.0 - vUv.x), min(vUv.y, 1.0 - vUv.y));
    float edge = 1.0 - smoothstep(0.004, 0.018, edgeDistance);
    float scanPhase = fract(uTime * (0.12 + 0.42 * uMotion) + vPanel * 0.17);
    float scan = exp(-pow((vUv.y - scanPhase) / 0.028, 2.0));
    float lane = 0.965 + 0.035 * sin(vUv.y * 360.0);
    float threshold = 1.0 - smoothstep(0.002, 0.006, abs(uv.y - uThreshold));
    color = color * lane * 0.5 + vec3(0.05, 0.28, 0.34) * (edge + scan * 0.9);
    color += vec3(0.95, 0.68, 0.16) * threshold * 0.24;
    float fade = 1.0 - smoothstep(5.0, 30.0, vDepth);
    float alpha = uSortAmount * (1.0 - uNaN) * uOpacity * (0.16 + edge * 0.42 + scan * 0.34) * fade;
    gl_FragColor = vec4(color, alpha);
  }
`;

// The 24 GPU sort lanes become 24 translucent, depth-separated slices in one
// instanced draw. Each slice samples its own row of the final sorted texture.
const scanVolumeVertex = /* glsl */`
  attribute float aLane;
  uniform float uTime;
  uniform float uCollapse;
  varying vec2 vUv;
  varying float vLane;
  varying float vDepth;
  vec3 collapsePoint(vec3 p, float seed) {
    float c = uCollapse;
    p *= 1.0 - 0.86 * c;
    p.y -= c * c * (6.4 + 4.2 * seed);
    float twist = c * (0.72 + seed * 0.85) + 0.075 * c * c * p.y;
    float cs = cos(twist), sn = sin(twist);
    p.xz = mat2(cs, -sn, sn, cs) * p.xz;
    p.x += sin(p.y * 0.72 + seed * 17.0 + uTime * 0.68) * c * c * 2.15;
    p.z += cos(p.y * 0.61 + seed * 13.0 - uTime * 0.53) * c * c * 1.85;
    p.y += sin(seed * 31.0 + uTime * 1.1) * c * c * c * 0.55;
    return p;
  }
  void main() {
    float depth = (aLane / 23.0 - 0.5) * 6.4;
    vec3 p = collapsePoint(vec3(position.xy, depth), 0.42);
    vUv = uv;
    vLane = aLane;
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    vDepth = -mv.z;
    gl_Position = projectionMatrix * mv;
  }
`;

const scanVolumeFragment = /* glsl */`
  uniform sampler2D tSorted;
  uniform float uTime;
  uniform float uSortAmount;
  uniform float uNaN;
  uniform float uMotion;
  varying vec2 vUv;
  varying float vLane;
  varying float vDepth;
  void main() {
    vec2 uv = vec2(vUv.x, (vLane + vUv.y) / 24.0);
    vec3 source = texture2D(tSorted, uv).rgb;
    float lanePhase = fract(vLane - uTime * (0.12 + 0.42 * uMotion));
    float scan = exp(-pow((lanePhase - 0.08) / 0.055, 2.0));
    float edge = smoothstep(0.0, 0.08, vUv.x) * smoothstep(0.0, 0.08, 1.0 - vUv.x);
    edge *= smoothstep(0.0, 0.08, vUv.y) * smoothstep(0.0, 0.08, 1.0 - vUv.y);
    float depthFade = smoothstep(2.0, 7.0, vDepth) * (1.0 - smoothstep(24.0, 42.0, vDepth));
    vec3 color = source * 0.18 + vec3(0.04, 0.34, 0.42) * (0.35 + scan * 1.8);
    float alpha = uSortAmount * (1.0 - uNaN) * edge * depthFade * (0.002 + scan * 0.006);
    gl_FragColor = vec4(color, alpha);
  }
`;

// A 383-segment instanced cylinder curve maps log10(loss) into world Y and
// adds a deterministic Z undulation. Non-finite samples break the geometry.
const lossCurveVertex = /* glsl */`
  attribute vec3 aStart;
  attribute vec3 aEnd;
  attribute vec2 aLog;
  attribute float aValid;
  attribute float aStep;
  uniform float uMinLog;
  uniform float uMaxLog;
  uniform float uProgress;
  uniform float uNaNStep;
  varying float vVisible;
  varying float vHead;
  varying float vNaN;
  varying float vLog;
  varying vec3 vNormal;
  float mapLog(float value) {
    return (clamp(value, uMinLog, uMaxLog) - uMinLog) / max(0.001, uMaxLog - uMinLog) * 3.4;
  }
  void main() {
    vec3 a = aStart;
    vec3 b = aEnd;
    a.y += mapLog(aLog.x);
    b.y += mapLog(aLog.y);
    float cursor = uProgress * 383.0;
    float revealed = smoothstep(aStep - 1.0, aStep + 1.0, cursor);
    vVisible = aValid * revealed;
    vHead = exp(-pow((aStep - cursor) / 2.4, 2.0)) * revealed;
    vNaN = uNaNStep >= 0.0 ? smoothstep(uNaNStep - 18.0, uNaNStep, aStep) : 0.0;
    vLog = mix(aLog.x, aLog.y, position.y + 0.5);
    vec3 tangent = normalize(b - a + vec3(0.00001));
    vec3 helper = abs(tangent.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 side = normalize(cross(tangent, helper));
    vec3 up = normalize(cross(tangent, side));
    vec3 world = mix(a, b, position.y + 0.5) + side * position.x + up * position.z;
    vNormal = normalize(side * normal.x + tangent * normal.y + up * normal.z);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(world, 1.0);
  }
`;

const lossCurveFragment = /* glsl */`
  uniform float uOpacity;
  varying float vVisible;
  varying float vHead;
  varying float vNaN;
  varying float vLog;
  varying vec3 vNormal;
  void main() {
    if (vVisible < 0.01) discard;
    float key = max(0.0, dot(normalize(vNormal), normalize(vec3(-0.4, 0.8, 0.55))));
    float rim = pow(1.0 - abs(key), 2.0);
    vec3 color = mix(vec3(0.34, 0.72, 0.82), vec3(0.95, 0.72, 0.16), smoothstep(1.0, 12.0, vLog));
    color = mix(color, vec3(1.0, 0.05, 0.42), max(vNaN, vHead * 0.85));
    color *= 0.6 + key * 1.1 + rim * 0.55;
    color += vec3(1.0, 0.9, 0.7) * vHead * 1.8;
    gl_FragColor = vec4(color, vVisible * uOpacity * (0.58 + vHead * 0.42));
  }
`;

const compositeFragment = /* glsl */`
  uniform sampler2D tSource;
  uniform sampler2D tSorted;
  uniform sampler2D tSpatial;
  uniform sampler2D tTree;
  uniform sampler2D tSourceDepth;
  uniform sampler2D tSpatialDepth;
  uniform float uSortAmount;
  uniform float uNaN;
  uniform float uOverflow;
  uniform float uTime;
  uniform float uCollapse;
  uniform float uThreshold;
  uniform float uMotion;
  varying vec2 vUv;
  float hash(vec2 p) { return fract(sin(dot(p, vec2(41.17, 289.31))) * 43758.5453); }
  void main() {
    // Clamp the HDR world frame first: the new post chain blooms aggressively,
    // and a clipped white bucket would erase every lattice edge inside a row.
    vec3 raw = min(texture2D(tSource, vUv).rgb, vec3(1.35));
    vec3 sorted = min(texture2D(tSorted, vUv).rgb, vec3(1.35));
    // Compress sorted highlights by luminance only, so sorted blocks stay
    // coloured instead of washing to white.
    float sortedLuma = dot(sorted, vec3(0.2126, 0.7152, 0.0722));
    sorted = min(sorted, vec3(1.0)) / (1.0 + 1.7 * sortedLuma);
    // Bright raw lattice pixels punch back through the sorted windows, so the
    // tree skeleton stays readable while the dark fill stays pixel-sorted.
    float rawLuma = dot(raw, vec3(0.2126, 0.7152, 0.0722));
    float rawKeep = smoothstep(0.055, 0.20, rawLuma);
    vec3 color = mix(raw, sorted, uSortAmount * (1.0 - uNaN) * (1.0 - 0.6 * rawKeep));
    float scan = 0.988 + 0.012 * sin(vUv.y * 720.0);
    color *= scan;
    color += vec3(0.03, 0.055, 0.085) * pow(1.0 - length(vUv - 0.5), 3.0);

    // The sort lanes are a diagnostic ruler, not a full-screen wash: they only
    // appear at the right rail. Sorted structure itself lives in the panels.
    float sortFx = uSortAmount * (1.0 - uNaN);
    float ruler = step(0.957, vUv.x);
    float rulerZone = smoothstep(0.90, 0.958, vUv.x);
    float lanePhase = fract(vUv.y * 24.0 - uTime * (0.12 + 0.42 * uMotion));
    float laneDelta = (lanePhase - 0.08) / 0.045;
    float band = exp(-laneDelta * laneDelta);
    color += vec3(0.035, 0.20, 0.26) * band * 0.12 * sortFx * rulerZone;
    float sweepPhase = fract(uTime * 0.13 * uMotion + 0.17);
    float sweepDelta = (vUv.y - sweepPhase) / 0.006;
    color += vec3(0.16, 0.42, 0.48) * exp(-sweepDelta * sweepDelta) * sortFx * 0.12 * rulerZone;
    float ticks = step(0.58, fract(vUv.y * 48.0));
    color += vec3(0.08, 0.24, 0.29) * ruler * (0.12 + ticks * 0.06) * sortFx;
    float thresholdDelta = abs(vUv.y - clamp(uThreshold, 0.02, 0.98));
    float thresholdLine = 1.0 - smoothstep(0.0015, 0.0045, thresholdDelta);
    color += vec3(0.95, 0.68, 0.16) * thresholdLine * ruler * sortFx * 0.9;
    float sourceDepth = texture2D(tSourceDepth, vUv).r;
    float spatialDepth = texture2D(tSpatialDepth, vUv).r;
    color += texture2D(tSpatial, vUv).rgb * step(spatialDepth, sourceDepth);

    if (uOverflow > 0.5 && uNaN < 0.5) {
      float tear = step(0.93, hash(vec2(floor(vUv.y * 180.0), floor(uTime * 30.0))));
      color = mix(color, vec3(1.0, 0.92, 0.78) * 1.35, tear * 0.45);
    }
    if (uNaN > 0.5) {
      vec2 cells = vec2(53.0, 31.0);
      vec2 cell = floor(vUv * cells);
      float tick = floor(uTime * 15.0);
      // Vertical tear bands carry per-column row offsets and a per-channel
      // split, so the tree survives as sliced structure instead of noise.
      float column = floor(vUv.x * 44.0);
      float bandSeed = hash(vec2(column, tick));
      float tear = step(0.84, bandSeed);
      float rowOffset = (hash(vec2(column, tick + 1.0)) - 0.5) * 0.075 * tear;
      vec2 tearUv = clamp(vUv + vec2(0.0, rowOffset), 0.0, 1.0);
      float channel = (hash(vec2(column, tick + 2.0)) - 0.5) * 0.014 * tear;
      vec3 corrupt = min(texture2D(tTree, tearUv).rgb, vec3(1.35));
      corrupt.r = min(texture2D(tTree, clamp(tearUv + vec2(channel, 0.0), 0.0, 1.0)).r, 1.35);
      corrupt.b = min(texture2D(tTree, clamp(tearUv - vec2(channel, 0.0), 0.0, 1.0)).b, 1.35);
      // 24% of cells preserve the raw lattice; dead cells stay under ~14%.
      float keep = step(0.76, hash(cell * 1.37 + tick * vec2(3.1, 5.7)));
      float black = step(0.87, hash(cell + tick * vec2(7.1, 3.7)));
      float magenta = step(0.965, hash(cell * 1.73 + tick * vec2(2.9, 11.3))) * tear;
      float seam = step(0.986, hash(cell + tick)) * step(0.82, fract(vUv.y * 93.0));
      vec3 dead = mix(corrupt, vec3(0.0), black * 0.92);
      dead = mix(dead, vec3(1.0, 0.0, 0.64), magenta * 0.85);
      dead = mix(dead, vec3(0.0), seam);
      vec3 preserved = min(texture2D(tTree, vUv).rgb, vec3(1.35));
      color = mix(dead, preserved, keep * 0.82);
      // Live NaN sparks ride over the corrupted ghost instead of being lost.
      color += texture2D(tSource, vUv).rgb * 0.45;
      // Magenta survives as a thin accent at the torn band edges.
      float edge = (1.0 - smoothstep(0.0, 0.03, fract(vUv.x * 44.0))) * tear;
      color += vec3(0.55, 0.0, 0.32) * edge * 0.32;
    }
    color = color / (1.0 + 0.35 * color);
    gl_FragColor = vec4(max(color, vec3(0.0)), 1.0);
  }
`;

interface LossTrace {
  values: number[];
  eta: number;
  overflowStep: number;
  nanStep: number;
  gradient: number;
  x: number;
}

class CrashScene extends BaseScene {
  readonly id = 'S11';
  readonly title = 'CRASH';

  private readonly world = new THREE.Scene();
  private readonly clearColor = new THREE.Color();
  private readonly worldCamera: THREE.PerspectiveCamera;
  private readonly source: THREE.WebGLRenderTarget;
  private readonly sortA: THREE.WebGLRenderTarget;
  private readonly sortB: THREE.WebGLRenderTarget;
  private readonly spatial: THREE.WebGLRenderTarget;
  private readonly tree: THREE.WebGLRenderTarget;
  private readonly spatialScene = new THREE.Scene();
  private readonly sortScene = new THREE.Scene();
  private readonly sortCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private readonly sortQuad: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  private readonly composite: THREE.ShaderMaterial;
  private readonly beamMaterial: THREE.ShaderMaterial;
  private readonly beamHaloMaterial: THREE.ShaderMaterial;
  private readonly nodeMaterial: THREE.ShaderMaterial;
  private readonly nodeVolumeMaterial: THREE.ShaderMaterial;
  private readonly shockMaterial: THREE.ShaderMaterial;
  private readonly debrisMaterial: THREE.ShaderMaterial;
  private readonly shardMaterial: THREE.ShaderMaterial;
  private readonly sparkMaterial: THREE.ShaderMaterial;
  private readonly sortPanelMaterial: THREE.ShaderMaterial;
  private readonly scanVolumeMaterial: THREE.ShaderMaterial;
  private readonly lossMaterial: THREE.ShaderMaterial;
  private beams!: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial>;
  private nodes!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private nodeVolumes!: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial>;
  private shocks!: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial>;
  private debris!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private shards!: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial>;
  private nanSparks!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private lossCurve!: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial>;
  private lossLogs!: THREE.InstancedBufferAttribute;
  private lossValidity!: THREE.InstancedBufferAttribute;
  private ambientParticles!: ParticleField;
  private depthGrid!: DepthGrid;
  private motionHud!: MotionHud;
  private hudCode!: HTMLElement;
  private beamFailures: number[] = [];
  private shockFailures: number[] = [];
  private lastTelemetry = '';

  private start = Number.NaN;
  private end = Number.NaN;
  private gapStart = Number.NaN;
  private gapEnd = Number.NaN;
  private gapSeconds = 0;
  private measuredGap = false;
  private failureBeats: number[] = [];
  private sortWidth = 512;
  private sortHeight = 288;
  private sortPasses = 45;

  private readonly lossCanvas = document.createElement('canvas');
  private readonly lossContext: CanvasRenderingContext2D;
  private readonly lossValue = document.createElement('div');
  private readonly lossMeta = document.createElement('div');
  private passPanel: HTMLDivElement | null = null;
  private passGrid: HTMLDivElement | null = null;
  private passScan: HTMLDivElement | null = null;
  private passMeta: HTMLDivElement | null = null;
  private passCells: HTMLDivElement[] = [];
  private passList: { stage: number; pass: number }[] = [];
  private lastPassScan = '';
  private lastPassMeta = '';
  private lastWindowText = '';
  private lastDrawP = -1;
  private lastDrawNan = false;
  private readonly gapReadout = document.createElement('div');
  private readonly domainReadout = document.createElement('div');
  private readonly sortReadout = document.createElement('div');
  private readonly windowReadout = document.createElement('div');
  private readonly fxReadout = document.createElement('div');
  private readonly phaseReadout = document.createElement('div');
  private readonly phaseNodes: HTMLDivElement[] = [];
  private readonly phaseFill = document.createElement('div');

  constructor() {
    super(true, 52);
    this.worldCamera = this.camera as THREE.PerspectiveCamera;
    this.worldCamera.near = 0.1;
    this.worldCamera.far = 90;
    this.worldCamera.updateProjectionMatrix();
    this.world.background = new THREE.Color('#02040a');

    const targetOptions: THREE.RenderTargetOptions = {
      type: THREE.HalfFloatType,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: false,
      stencilBuffer: false,
    };
    this.source = new THREE.WebGLRenderTarget(this.sortWidth, this.sortHeight, {
      ...targetOptions,
      depthBuffer: true,
      depthTexture: new THREE.DepthTexture(this.sortWidth, this.sortHeight),
    });
    this.sortA = new THREE.WebGLRenderTarget(this.sortWidth, this.sortHeight, targetOptions);
    this.sortB = new THREE.WebGLRenderTarget(this.sortWidth, this.sortHeight, targetOptions);
    this.spatial = new THREE.WebGLRenderTarget(this.sortWidth, this.sortHeight, {
      ...targetOptions,
      depthBuffer: true,
      depthTexture: new THREE.DepthTexture(this.sortWidth, this.sortHeight),
    });
    // The terminal NaN phase corrupts a ghost of the lattice at a fixed,
    // readable collapse so the tree survives deterministically at any t.
    this.tree = new THREE.WebGLRenderTarget(this.sortWidth, this.sortHeight, {
      ...targetOptions,
      depthBuffer: true,
    });

    this.beamMaterial = new THREE.ShaderMaterial({
      vertexShader: beamVertex,
      fragmentShader: beamFragment,
      uniforms: {
        uTime: { value: 0 },
        uCollapse: { value: 0 },
        uRadius: { value: 0.045 },
        uOpacity: { value: 1 },
        uSortAmount: { value: 0 },
      },
      transparent: true,
      depthWrite: true,
      side: THREE.DoubleSide,
    });
    this.beamHaloMaterial = new THREE.ShaderMaterial({
      vertexShader: beamVertex,
      fragmentShader: beamFragment,
      uniforms: {
        uTime: { value: 0 },
        uCollapse: { value: 0 },
        uRadius: { value: 0.11 },
        uOpacity: { value: 0.07 },
        uSortAmount: { value: 0 },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });
    this.nodeMaterial = new THREE.ShaderMaterial({
      vertexShader: nodeVertex,
      fragmentShader: nodeFragment,
      uniforms: {
        uTime: { value: 0 },
        uCollapse: { value: 0 },
        uResolutionY: { value: this.sortHeight },
        uSortAmount: { value: 0 },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.nodeVolumeMaterial = new THREE.ShaderMaterial({
      vertexShader: nodeVolumeVertex,
      fragmentShader: nodeVolumeFragment,
      uniforms: {
        uTime: { value: 0 },
        uCollapse: { value: 0 },
        uSortAmount: { value: 0 },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.shockMaterial = new THREE.ShaderMaterial({
      vertexShader: shockVertex,
      fragmentShader: shockFragment,
      uniforms: {
        uTime: { value: 0 },
        uCollapse: { value: 0 },
        uNaN: { value: 0 },
        uMotion: { value: 1 },
        uSortAmount: { value: 0 },
      },
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
    });
    this.debrisMaterial = this.makeParticleMaterial(false);
    this.shardMaterial = new THREE.ShaderMaterial({
      vertexShader: shardVertex,
      fragmentShader: shardFragment,
      uniforms: {
        uTime: { value: 0 },
        uCollapse: { value: 0 },
        uNaN: { value: 0 },
        uMotion: { value: 1 },
        uSortAmount: { value: 0 },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.sparkMaterial = this.makeParticleMaterial(true);
    this.sortPanelMaterial = new THREE.ShaderMaterial({
      vertexShader: sortPanelVertex,
      fragmentShader: sortPanelFragment,
      uniforms: {
        tSorted: { value: this.sortA.texture },
        uTime: { value: 0 },
        uCollapse: { value: 0 },
        uSortAmount: { value: 0 },
        uNaN: { value: 0 },
        uThreshold: { value: 0.6 },
        uMotion: { value: 1 },
        uOpacity: { value: 0.28 },
      },
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
    });
    this.scanVolumeMaterial = new THREE.ShaderMaterial({
      vertexShader: scanVolumeVertex,
      fragmentShader: scanVolumeFragment,
      uniforms: {
        tSorted: { value: this.sortA.texture },
        uTime: { value: 0 },
        uCollapse: { value: 0 },
        uSortAmount: { value: 0 },
        uNaN: { value: 0 },
        uMotion: { value: 1 },
      },
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
    });
    this.lossMaterial = new THREE.ShaderMaterial({
      vertexShader: lossCurveVertex,
      fragmentShader: lossCurveFragment,
      uniforms: {
        uMinLog: { value: -6 },
        uMaxLog: { value: 2 },
        uProgress: { value: 0 },
        uNaNStep: { value: -1 },
        uOpacity: { value: 0.82 },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    this.sortQuad = new THREE.Mesh(
      new THREE.PlaneGeometry(2, 2),
      new THREE.ShaderMaterial({
        vertexShader: fullscreenVertex,
        fragmentShader: sortFragment,
        uniforms: {
          tInput: { value: null },
          uResolution: { value: new THREE.Vector2(this.sortWidth, this.sortHeight) },
          uStage: { value: 2 },
          uPass: { value: 1 },
          uThreshold: { value: 0.6 },
          uTime: { value: 0 },
          uDirection: { value: 0 },
          uWindow: { value: 128 },
        },
        depthTest: false,
        depthWrite: false,
      }),
    );
    this.sortQuad.frustumCulled = false;
    this.sortScene.add(this.sortQuad);

    this.composite = new THREE.ShaderMaterial({
      vertexShader: fullscreenVertex,
      fragmentShader: compositeFragment,
      uniforms: {
        tSource: { value: this.source.texture },
        tSorted: { value: this.sortA.texture },
        tSpatial: { value: this.spatial.texture },
        tTree: { value: this.tree.texture },
        tSourceDepth: { value: this.source.depthTexture },
        tSpatialDepth: { value: this.spatial.depthTexture },
        uSortAmount: { value: 0 },
        uNaN: { value: 0 },
        uOverflow: { value: 0 },
        uTime: { value: 0 },
        uCollapse: { value: 0 },
        uThreshold: { value: 0.6 },
        uMotion: { value: 1 },
      },
      depthTest: false,
      depthWrite: false,
    });
    const result = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.composite);
    result.frustumCulled = false;
    result.renderOrder = -100;
    this.root.add(result);

    this.lossContext = this.lossCanvas.getContext('2d')!;
    this.makeOverlay();
    this.addDisposer(() => this.motionHud.dispose());
    this.addDisposer(() => {
      this.source.depthTexture?.dispose();
      this.spatial.depthTexture?.dispose();
      this.source.dispose();
      this.sortA.dispose();
      this.sortB.dispose();
      this.spatial.dispose();
      this.tree.dispose();
      this.spatialScene.traverse(object => {
        const drawable = object as THREE.Mesh;
        drawable.geometry?.dispose();
        const materials = Array.isArray(drawable.material) ? drawable.material : drawable.material ? [drawable.material] : [];
        materials.forEach(material => material.dispose());
      });
      this.spatialScene.clear();
      this.sortQuad.geometry.dispose();
      this.sortQuad.material.dispose();
      this.world.traverse(object => {
        const drawable = object as THREE.Mesh;
        drawable.geometry?.dispose();
        const materials = Array.isArray(drawable.material) ? drawable.material : drawable.material ? [drawable.material] : [];
        materials.forEach(material => material.dispose());
      });
      this.beamMaterial.dispose();
      this.beamHaloMaterial.dispose();
      this.nodeMaterial.dispose();
      this.nodeVolumeMaterial.dispose();
      this.shockMaterial.dispose();
      this.debrisMaterial.dispose();
      this.shardMaterial.dispose();
      this.sparkMaterial.dispose();
      this.lossMaterial.dispose();
      this.world.clear();
      this.sortScene.clear();
    });
  }

  private makeParticleMaterial(spark: boolean) {
    return new THREE.ShaderMaterial({
      vertexShader: particleVertex,
      fragmentShader: particleFragment,
      uniforms: {
        uTime: { value: 0 },
        uCollapse: { value: 0 },
        uNaN: { value: 0 },
        uNaNAge: { value: 0 },
        uMotion: { value: 1 },
        uResolutionY: { value: this.sortHeight },
        uSize: { value: spark ? 30 : 34 },
        uSpark: { value: spark ? 1 : 0 },
        uOpacity: { value: spark ? 0.92 : 0.82 },
        uColorA: { value: new THREE.Color(spark ? '#ff1d9a' : '#e7b52e') },
        uColorB: { value: new THREE.Color(spark ? '#fff1fb' : '#8fb7c8') },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
  }

  private makeOverlay() {
    const kicker = this.label('S11 / GRADIENT DESCENT FAILURE', 0.042, 0.105, 's11-kicker');
    kicker.style.color = '#e7b52e';
    kicker.style.fontWeight = '500';

    this.gapReadout.className = 'data-label s11-readout';
    this.gapReadout.style.cssText = 'left:4.2%;top:14.2%;color:#b8c5ce;letter-spacing:.08em;';
    this.overlay.append(this.gapReadout);

    this.domainReadout.className = 'data-label s11-readout';
    this.domainReadout.style.cssText = 'left:4.2%;top:18.1%;color:#7f94a5;letter-spacing:.06em;';
    this.overlay.append(this.domainReadout);

    this.sortReadout.className = 'data-label s11-readout';
    this.sortReadout.style.cssText = 'left:4.2%;top:21.4%;color:#7f94a5;letter-spacing:.06em;';
    this.overlay.append(this.sortReadout);

    this.windowReadout.className = 'data-label s11-readout';
    this.windowReadout.style.cssText = 'left:4.2%;top:29.0%;color:#e7b52e;letter-spacing:.06em;';
    this.overlay.append(this.windowReadout);

    this.fxReadout.className = 'data-label s11-readout';
    this.fxReadout.style.cssText = 'left:4.2%;top:26.2%;color:#667d8c;letter-spacing:.055em;';
    this.overlay.append(this.fxReadout);

    const repetitionCaption = this.label('REPETITION / DOMAIN WARP', 0.042, 0.702, 's11-formula-caption');
    repetitionCaption.style.cssText += 'padding-left:12px;border-left:2px solid rgba(231,181,46,.42);color:#8c9ba4;font-size:clamp(8px,.56vw,11px);letter-spacing:.18em;';
    const repetition = this.equation('p_k=q\\bmod d_k,\\qquad d_k=d_0(1-0.86C)', 0.042, 0.745);
    repetition.style.cssText += 'position:absolute;z-index:3;padding-left:12px;border-left:2px solid rgba(231,181,46,.68);color:#e4e8e2;font-size:clamp(15px, 1.35vw, 25px);line-height:1.15;white-space:nowrap;text-shadow:0 2px 20px #000,0 0 26px rgba(231,181,46,.1);';
    const descentCaption = this.label('DIVERGENCE / 384-STEP REPLAY', 0.042, 0.785, 's11-formula-caption');
    descentCaption.style.cssText += 'padding-left:12px;border-left:2px solid rgba(231,181,46,.42);color:#8c9ba4;font-size:clamp(8px,.56vw,11px);letter-spacing:.18em;';
    const descent = this.equation('x_{k+1}=x_k-\\eta_k(x_k^3-2x_k)', 0.042, 0.815);
    descent.style.cssText += 'position:absolute;z-index:3;padding-left:12px;border-left:2px solid rgba(231,181,46,.68);color:#e4e8e2;font-size:clamp(14px, 1.2vw, 22px);line-height:1.15;white-space:nowrap;text-shadow:0 2px 20px #000,0 0 26px rgba(231,181,46,.1);';

    const sideColumn = document.createElement('div');
    sideColumn.style.cssText = 'position:absolute;right:3.5%;top:13.5%;width:min(32vw,480px);display:flex;flex-direction:column;gap:22px;';
    const panel = document.createElement('div');
    panel.className = 's11-loss-panel';
    panel.style.cssText = 'position:relative;padding:14px 16px 12px;background:linear-gradient(135deg,rgba(3,6,12,.82),rgba(3,6,12,.28));border-top:1px solid rgba(226,235,237,.34);border-right:1px solid rgba(226,235,237,.12);backdrop-filter:blur(3px);';
    const heading = document.createElement('div');
    heading.textContent = 'TRAINING LOSS / LOG₁₀ L';
    heading.style.cssText = 'font:500 10px/1.4 "IBM Plex Mono",monospace;letter-spacing:.18em;color:#aebdc5;';
    this.lossCanvas.width = 900;
    this.lossCanvas.height = 400;
    this.lossCanvas.style.cssText = 'display:block;width:100%;height:auto;margin-top:8px;image-rendering:auto;';
    this.lossValue.style.cssText = 'margin-top:7px;font:500 clamp(13px,1.25vw,22px)/1.25 "IBM Plex Mono",monospace;letter-spacing:.06em;color:#f0eee4;';
    this.lossMeta.style.cssText = 'margin-top:4px;font:400 9px/1.5 "IBM Plex Mono",monospace;letter-spacing:.08em;color:#8496a2;white-space:pre-line;overflow-wrap:anywhere;';
    panel.append(heading, this.lossCanvas, this.lossValue, this.lossMeta);

    this.passPanel = document.createElement('div');
    this.passPanel.className = 's11-pass-panel';
    this.passPanel.style.cssText = 'position:relative;padding:12px 16px 11px;background:linear-gradient(135deg,rgba(3,6,12,.78),rgba(3,6,12,.24));border-top:1px solid rgba(226,235,237,.28);border-right:1px solid rgba(226,235,237,.1);backdrop-filter:blur(3px);';
    const passHeading = document.createElement('div');
    passHeading.textContent = 'BITONIC PASS LEDGER';
    passHeading.style.cssText = 'font:500 10px/1.4 "IBM Plex Mono",monospace;letter-spacing:.18em;color:#aebdc5;';
    this.passGrid = document.createElement('div');
    this.passGrid.className = 's11-pass-grid';
    this.passGrid.style.cssText = 'display:grid;gap:4px;margin-top:8px;';
    this.passMeta = document.createElement('div');
    this.passMeta.className = 's11-pass-meta';
    this.passMeta.style.cssText = 'margin-top:7px;font:400 9px/1.5 "IBM Plex Mono",monospace;letter-spacing:.07em;color:#8496a2;white-space:pre-line;overflow-wrap:anywhere;';
    this.passScan = document.createElement('div');
    this.passScan.className = 's11-pass-scan';
    this.passScan.style.cssText = 'margin-top:4px;font:400 9px/1.5 "IBM Plex Mono",monospace;letter-spacing:.1em;color:#e7b52e;';
    this.passPanel.append(passHeading, this.passGrid, this.passMeta, this.passScan);
    sideColumn.append(panel, this.passPanel);
    this.overlay.append(sideColumn);
    this.buildPassLedger();

    this.phaseReadout.className = 'data-label';
    this.phaseReadout.style.cssText = 'left:4.2%;bottom:11.5%;color:#e7b52e;letter-spacing:.16em;';
    this.overlay.append(this.phaseReadout);

    const rail = document.createElement('div');
    rail.style.cssText = 'position:absolute;left:4.2%;right:4.2%;bottom:5.2%;display:grid;grid-template-columns:repeat(4,1fr);gap:2px;height:28px;border-top:1px solid rgba(226,235,237,.18);';
    const names = ['01 DOMAIN INVERSION', '02 BEAM FAILURE', '03 PIXEL SORT', '04 NaN'];
    names.forEach((name, index) => {
      const node = document.createElement('div');
      node.textContent = name;
      node.style.cssText = `padding-top:9px;font:400 clamp(8px,.62vw,11px)/1.2 "IBM Plex Mono",monospace;letter-spacing:.11em;color:#53616b;transition:color .08s linear;`;
      rail.append(node);
      this.phaseNodes.push(node);
    });
    this.phaseFill.style.cssText = 'position:absolute;left:0;top:-1px;width:0;height:1px;background:#e7b52e;box-shadow:0 0 12px #e7b52e88;';
    rail.append(this.phaseFill);
    this.overlay.append(rail);

    this.motionHud = new MotionHud(this.overlay, {
      label: 'S11 / FAILURE TELEMETRY',
      code: 'PURE t / GPU BITONIC',
      accent: '#e7b52e',
    });
    this.hudCode = this.motionHud.element.querySelector<HTMLElement>('.motion-hud__code')!;
    this.hudCode.style.maxWidth = '58vw';
    this.hudCode.style.overflow = 'hidden';
    this.hudCode.style.textOverflow = 'ellipsis';
    this.hudCode.style.whiteSpace = 'nowrap';
  }

  // The GPU submits the complete bitonic network every frame. The ledger
  // mirrors that fixed stage/pass order and moves a diagnostic scan cursor.
  private buildPassLedger(): void {
    if (!this.passGrid) return;
    this.passGrid.replaceChildren();
    this.passCells = [];
    this.passList = [];
    for (let stage = 2; stage <= this.sortWidth; stage *= 2) {
      for (let pass = stage / 2; pass >= 1; pass /= 2) {
        this.passList.push({ stage, pass });
      }
    }
    this.passGrid.style.gridTemplateColumns = `repeat(${Math.min(9, Math.max(1, this.passList.length))},1fr)`;
    this.passList.forEach(({ stage, pass }) => {
      const cell = document.createElement('div');
      cell.className = 's11-pass-cell';
      cell.dataset.stage = String(stage);
      cell.dataset.pass = String(pass);
      cell.title = `stage ${stage} / pass ${pass}`;
      cell.style.cssText = 'position:relative;height:12px;overflow:hidden;border:1px solid rgba(231,181,46,.2);background:rgba(231,181,46,.055);';
      const fill = document.createElement('i');
      fill.style.cssText = 'position:absolute;left:0;top:0;bottom:0;width:100%;background:linear-gradient(90deg,rgba(231,181,46,.2),rgba(231,181,46,.62));opacity:.18;';
      cell.append(fill);
      this.passGrid!.append(cell);
      this.passCells.push(cell);
    });
    this.lastPassScan = '';
    this.lastPassMeta = '';
  }

  override init(ctx: SceneContext) {
    super.init(ctx);
    this.bindTimeline(ctx.cues);
    this.buildLattice();
    this.buildSortVolume();
    this.buildLossGraph();
    this.resize(ctx.width, ctx.height);
  }

  override enter(_t: number) {
    this.bindTimeline(this.ctx.cues);
  }

  private bindTimeline(cues: SceneContext['cues']) {
    const section = cues.sections.find(cue => cue.id === this.id);
    const l64 = cues.lyrics.find(cue => cue.line === 64);
    const l65 = cues.lyrics.find(cue => cue.line === 65);
    const lyricGapStart = l64?.end ?? section?.start ?? Number.NaN;
    const lyricGapEnd = l65?.start ?? section?.end ?? Number.NaN;
    const lyricGap = lyricGapEnd - lyricGapStart;
    this.measuredGap = Number.isFinite(lyricGap) && lyricGap > 0.001;

    if (this.measuredGap) {
      this.gapStart = lyricGapStart;
      this.gapEnd = lyricGapEnd;
      this.start = Math.max(section?.start ?? lyricGapStart, lyricGapStart);
      this.end = Math.min(section?.end ?? lyricGapEnd, lyricGapEnd);
    } else if (section) {
      this.gapStart = section.end;
      this.gapEnd = l65?.start ?? section.end;
      this.start = Math.max(section.start, section.end - 2);
      this.end = section.end;
    } else {
      this.end = lyricGapEnd;
      this.start = this.end - 2;
      this.gapStart = this.end;
      this.gapEnd = this.end;
    }
    if (!(this.end > this.start)) {
      this.start = section?.start ?? lyricGapStart;
      this.end = section?.end ?? lyricGapEnd;
    }
    this.gapSeconds = Math.max(0, this.gapEnd - this.gapStart);
    this.failureBeats = cues.beats
      .filter(beat => beat >= this.start && beat <= this.end)
      .map(beat => clamp((beat - this.start) / (this.end - this.start)));
    this.gapReadout.textContent = this.measuredGap
      ? `MEASURED L64 → L65 GAP / ${this.gapSeconds.toFixed(3)} s`
      : 'NO INSTRUMENTAL GAP / ≤ 2.000 s CRASH GLITCH';
  }

  private failureTime(seed: number, radius: number) {
    const target = 0.13 + 0.75 * (radius * 0.74 + seed * 0.26);
    let result = target;
    let distance = Number.POSITIVE_INFINITY;
    for (const beat of this.failureBeats) {
      const candidate = Math.abs(beat - target);
      if (candidate < distance) {
        distance = candidate;
        result = beat;
      }
    }
    return clamp(result, 0.08, 0.93);
  }

  private buildLattice() {
    const rng = mulberry32(0x51c0a5);
    const count = 9;
    const spacing = 1.55;
    const half = (count - 1) * 0.5;
    const maxRadius = Math.sqrt(3) * half * spacing;
    const starts: number[] = [];
    const ends: number[] = [];
    const seeds: number[] = [];
    const failures: number[] = [];

    for (let axis = 0; axis < 3; axis++) {
      for (let x = 0; x < count; x++) {
        for (let y = 0; y < count; y++) {
          for (let z = 0; z < count; z++) {
            const index = [x, y, z];
            if (index[axis] === count - 1) continue;
            const a = new THREE.Vector3(
              (x - half) * spacing,
              (y - half) * spacing,
              (z - half) * spacing,
            );
            const b = a.clone();
            b.setComponent(axis, b.getComponent(axis) + spacing);
            const seed = rng();
            starts.push(a.x, a.y, a.z);
            ends.push(b.x, b.y, b.z);
            seeds.push(seed);
            failures.push(this.failureTime(seed, a.length() / maxRadius));
          }
        }
      }
    }

    const cylinder = new THREE.CylinderGeometry(1, 1, 1, 6, 1, true);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = cylinder.index;
    geometry.setAttribute('position', cylinder.getAttribute('position'));
    geometry.setAttribute('normal', cylinder.getAttribute('normal'));
    geometry.setAttribute('uv', cylinder.getAttribute('uv'));
    geometry.setAttribute('aStart', new THREE.InstancedBufferAttribute(new Float32Array(starts), 3));
    geometry.setAttribute('aEnd', new THREE.InstancedBufferAttribute(new Float32Array(ends), 3));
    geometry.setAttribute('aSeed', new THREE.InstancedBufferAttribute(new Float32Array(seeds), 1));
    geometry.setAttribute('aFail', new THREE.InstancedBufferAttribute(new Float32Array(failures), 1));
    geometry.instanceCount = seeds.length;
    cylinder.dispose();
    this.beams = new THREE.Mesh(geometry, this.beamMaterial);
    this.beams.frustumCulled = false;
    this.world.add(this.beams);
    const beamHalos = new THREE.Mesh(geometry, this.beamHaloMaterial);
    beamHalos.frustumCulled = false;
    beamHalos.renderOrder = 1;
    this.world.add(beamHalos);

    const positions: number[] = [];
    const nodeSeeds: number[] = [];
    const nodeFailures: number[] = [];
    const nodeRecords: { position: THREE.Vector3; seed: number; fail: number }[] = [];
    for (let x = 0; x < count; x++) {
      for (let y = 0; y < count; y++) {
        for (let z = 0; z < count; z++) {
          const p = new THREE.Vector3(
            (x - half) * spacing,
            (y - half) * spacing,
            (z - half) * spacing,
          );
          const seed = rng();
          const fail = this.failureTime(seed, p.length() / maxRadius);
          positions.push(p.x, p.y, p.z);
          nodeSeeds.push(seed);
          nodeFailures.push(fail);
          nodeRecords.push({ position: p, seed, fail });
        }
      }
    }
    const pointGeometry = new THREE.BufferGeometry();
    pointGeometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    pointGeometry.setAttribute('aSeed', new THREE.Float32BufferAttribute(nodeSeeds, 1));
    pointGeometry.setAttribute('aFail', new THREE.Float32BufferAttribute(nodeFailures, 1));
    this.nodes = new THREE.Points(pointGeometry, this.nodeMaterial);
    this.nodes.frustumCulled = false;
    this.world.add(this.nodes);
    const core = new THREE.IcosahedronGeometry(1, 0);
    const nodeGeometry = new THREE.InstancedBufferGeometry();
    nodeGeometry.index = core.index;
    nodeGeometry.setAttribute('position', core.getAttribute('position'));
    nodeGeometry.setAttribute('normal', core.getAttribute('normal'));
    nodeGeometry.setAttribute('aOrigin', new THREE.InstancedBufferAttribute(new Float32Array(positions), 3));
    nodeGeometry.setAttribute('aSeed', new THREE.InstancedBufferAttribute(new Float32Array(nodeSeeds), 1));
    nodeGeometry.setAttribute('aFail', new THREE.InstancedBufferAttribute(new Float32Array(nodeFailures), 1));
    nodeGeometry.instanceCount = nodeSeeds.length;
    core.dispose();
    this.nodeVolumes = new THREE.Mesh(nodeGeometry, this.nodeVolumeMaterial);
    this.nodeVolumes.frustumCulled = false;
    this.nodeVolumes.renderOrder = 1;
    this.world.add(this.nodeVolumes);

    this.beamFailures = [...failures].sort((a, b) => a - b);
    const shockOrder = Array.from({ length: seeds.length }, (_, index) => index)
      .sort((a, b) => failures[a] - failures[b]);
    const shockCount = Math.min(28, shockOrder.length);
    const shockStarts: number[] = [];
    const shockEnds: number[] = [];
    const shockSeeds: number[] = [];
    const shockPlanes: number[] = [];
    const shockInstanceFailures: number[] = [];
    this.shockFailures = [];
    for (let i = 0; i < shockCount; i++) {
      const source = shockOrder[Math.round(i * (shockOrder.length - 1) / Math.max(1, shockCount - 1))];
      this.shockFailures.push(failures[source]);
      for (let plane = 0; plane < 3; plane++) {
        shockStarts.push(starts[source * 3], starts[source * 3 + 1], starts[source * 3 + 2]);
        shockEnds.push(ends[source * 3], ends[source * 3 + 1], ends[source * 3 + 2]);
        shockSeeds.push(seeds[source]);
        shockPlanes.push(plane);
        shockInstanceFailures.push(failures[source]);
      }
    }
    const ring = new THREE.RingGeometry(0.94, 1, 48);
    const shockGeometry = new THREE.InstancedBufferGeometry();
    shockGeometry.index = ring.index;
    shockGeometry.setAttribute('position', ring.getAttribute('position'));
    shockGeometry.setAttribute('aStart', new THREE.InstancedBufferAttribute(new Float32Array(shockStarts), 3));
    shockGeometry.setAttribute('aEnd', new THREE.InstancedBufferAttribute(new Float32Array(shockEnds), 3));
    shockGeometry.setAttribute('aSeed', new THREE.InstancedBufferAttribute(new Float32Array(shockSeeds), 1));
    shockGeometry.setAttribute('aFail', new THREE.InstancedBufferAttribute(new Float32Array(shockInstanceFailures), 1));
    shockGeometry.setAttribute('aPlane', new THREE.InstancedBufferAttribute(new Float32Array(shockPlanes), 1));
    shockGeometry.instanceCount = shockPlanes.length;
    ring.dispose();
    this.shocks = new THREE.Mesh(shockGeometry, this.shockMaterial);
    this.shocks.frustumCulled = false;
    this.world.add(this.shocks);

    this.ambientParticles = new ParticleField(this.world, {
      count: 256,
      color: '#718ba7',
      size: 0.072,
      bounds: new THREE.Vector3(11, 6, 7),
      speed: 0.12,
      opacity: 0.22,
      seed: 0x11d057,
    });
    this.depthGrid = new DepthGrid(this.world, 28, '#24495f', -8.4);
    this.depthGrid.mesh.renderOrder = -2;
    this.depthGrid.setOpacity(0.42);

    const fxRng = mulberry32(0x11c0a5);
    const debrisNodes = [...nodeRecords];
    for (let i = debrisNodes.length - 1; i > 0; i--) {
      const j = Math.floor(fxRng() * (i + 1));
      [debrisNodes[i], debrisNodes[j]] = [debrisNodes[j], debrisNodes[i]];
    }
    const debrisCount = 288;
    const debrisPositions: number[] = [];
    const debrisVelocities: number[] = [];
    const debrisSeeds: number[] = [];
    const debrisFailures: number[] = [];
    const debrisKinds: number[] = [];
    const shardPositions: number[] = [];
    const shardVelocities: number[] = [];
    const shardSeeds: number[] = [];
    const shardFailures: number[] = [];
    for (let i = 0; i < debrisCount; i++) {
      const node = debrisNodes[i];
      const dust = i % 5 === 0;
      const radial = node.position.clone().normalize();
      const velocity = new THREE.Vector3(
        (fxRng() - 0.5) * 2.2,
        (fxRng() - 0.5) * 1.8 + (dust ? 0.1 : 0.65),
        (fxRng() - 0.5) * 2.2,
      ).addScaledVector(radial, dust ? 0.25 : 0.9);
      if (dust) velocity.multiplyScalar(0.38);
      debrisPositions.push(node.position.x, node.position.y, node.position.z);
      debrisVelocities.push(velocity.x, velocity.y, velocity.z);
      const particleSeed = [node.seed, fxRng(), fxRng(), fxRng()];
      debrisSeeds.push(...particleSeed);
      debrisFailures.push(node.fail);
      debrisKinds.push(dust ? 1 : 0);
      if (!dust) {
        shardPositions.push(node.position.x, node.position.y, node.position.z);
        shardVelocities.push(velocity.x, velocity.y, velocity.z);
        shardSeeds.push(...particleSeed);
        shardFailures.push(node.fail);
      }
    }
    const debrisGeometry = new THREE.BufferGeometry();
    debrisGeometry.setAttribute('position', new THREE.Float32BufferAttribute(debrisPositions, 3));
    debrisGeometry.setAttribute('aVelocity', new THREE.Float32BufferAttribute(debrisVelocities, 3));
    debrisGeometry.setAttribute('aSeed', new THREE.Float32BufferAttribute(debrisSeeds, 4));
    debrisGeometry.setAttribute('aFail', new THREE.Float32BufferAttribute(debrisFailures, 1));
    debrisGeometry.setAttribute('aKind', new THREE.Float32BufferAttribute(debrisKinds, 1));
    this.debris = new THREE.Points(debrisGeometry, this.debrisMaterial);
    this.debris.frustumCulled = false;
    this.debris.renderOrder = 2;
    this.world.add(this.debris);
    const tetrahedron = new THREE.TetrahedronGeometry(1, 0);
    const shardGeometry = new THREE.InstancedBufferGeometry();
    shardGeometry.index = tetrahedron.index;
    shardGeometry.setAttribute('position', tetrahedron.getAttribute('position'));
    shardGeometry.setAttribute('normal', tetrahedron.getAttribute('normal'));
    shardGeometry.setAttribute('aOrigin', new THREE.InstancedBufferAttribute(new Float32Array(shardPositions), 3));
    shardGeometry.setAttribute('aVelocity', new THREE.InstancedBufferAttribute(new Float32Array(shardVelocities), 3));
    shardGeometry.setAttribute('aSeed', new THREE.InstancedBufferAttribute(new Float32Array(shardSeeds), 4));
    shardGeometry.setAttribute('aFail', new THREE.InstancedBufferAttribute(new Float32Array(shardFailures), 1));
    shardGeometry.instanceCount = shardFailures.length;
    tetrahedron.dispose();
    this.shards = new THREE.Mesh(shardGeometry, this.shardMaterial);
    this.shards.frustumCulled = false;
    this.shards.renderOrder = 2;
    this.world.add(this.shards);

    const sparkCount = 224;
    const sparkPositions: number[] = [];
    const sparkVelocities: number[] = [];
    const sparkSeeds: number[] = [];
    for (let i = 0; i < sparkCount; i++) {
      sparkPositions.push(0, 0, 0);
      sparkVelocities.push(fxRng() * 2 - 1, fxRng() * 2 - 1, fxRng() * 2 - 1);
      sparkSeeds.push(fxRng(), fxRng(), fxRng(), fxRng());
    }
    const sparkGeometry = new THREE.BufferGeometry();
    sparkGeometry.setAttribute('position', new THREE.Float32BufferAttribute(sparkPositions, 3));
    sparkGeometry.setAttribute('aVelocity', new THREE.Float32BufferAttribute(sparkVelocities, 3));
    sparkGeometry.setAttribute('aSeed', new THREE.Float32BufferAttribute(sparkSeeds, 4));
    sparkGeometry.setAttribute('aFail', new THREE.Float32BufferAttribute(new Float32Array(sparkCount), 1));
    sparkGeometry.setAttribute('aKind', new THREE.Float32BufferAttribute(new Float32Array(sparkCount), 1));
    this.nanSparks = new THREE.Points(sparkGeometry, this.sparkMaterial);
    this.nanSparks.frustumCulled = false;
    this.nanSparks.renderOrder = 3;
    this.world.add(this.nanSparks);
  }

  private buildSortVolume() {
    const panel = new THREE.PlaneGeometry(1, 1);
    const panelGeometry = new THREE.InstancedBufferGeometry();
    panelGeometry.index = panel.index;
    panelGeometry.setAttribute('position', panel.getAttribute('position'));
    panelGeometry.setAttribute('uv', panel.getAttribute('uv'));
    panelGeometry.setAttribute('aOffset', new THREE.InstancedBufferAttribute(new Float32Array([
      -4.2, 2.7, -5.2,
      -1.45, 3.0, -6.4,
      -3.9, 0.55, -6.6,
      -0.95, 0.85, -5.0,
    ]), 3));
    panelGeometry.setAttribute('aAngle', new THREE.InstancedBufferAttribute(new Float32Array([0.16, -0.2, -0.12, 0.22]), 1));
    panelGeometry.setAttribute('aPanel', new THREE.InstancedBufferAttribute(new Float32Array([0, 1, 2, 3]), 1));
    panelGeometry.instanceCount = 4;
    panel.dispose();
    const panels = new THREE.Mesh(panelGeometry, this.sortPanelMaterial);
    panels.frustumCulled = false;
    panels.renderOrder = 2;
    this.spatialScene.add(panels);

    const slice = new THREE.PlaneGeometry(10.6, 6.2);
    const volumeGeometry = new THREE.InstancedBufferGeometry();
    volumeGeometry.index = slice.index;
    volumeGeometry.setAttribute('position', slice.getAttribute('position'));
    volumeGeometry.setAttribute('uv', slice.getAttribute('uv'));
    volumeGeometry.setAttribute('aLane', new THREE.InstancedBufferAttribute(new Float32Array(
      Array.from({ length: 24 }, (_, lane) => lane),
    ), 1));
    volumeGeometry.instanceCount = 24;
    slice.dispose();
    const volume = new THREE.Mesh(volumeGeometry, this.scanVolumeMaterial);
    volume.frustumCulled = false;
    volume.renderOrder = 1;
    this.spatialScene.add(volume);
  }

  private buildLossGraph() {
    const segments = 383;
    const starts = new Float32Array(segments * 3);
    const ends = new Float32Array(segments * 3);
    const steps = new Float32Array(segments);
    const point = (step: number, target: number[]) => {
      const q = step / segments;
      target[0] = 2.4 + q * 5.2;
      target[1] = -5.6;
      target[2] = -2.4 + Math.sin(q * Math.PI * 3) * 0.55 - q * 0.8;
    };
    const a = [0, 0, 0];
    const b = [0, 0, 0];
    for (let i = 0; i < segments; i++) {
      point(i, a);
      point(i + 1, b);
      starts.set(a, i * 3);
      ends.set(b, i * 3);
      steps[i] = i;
    }
    const cylinder = new THREE.CylinderGeometry(0.016, 0.016, 1, 5, 1, true);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = cylinder.index;
    geometry.setAttribute('position', cylinder.getAttribute('position'));
    geometry.setAttribute('normal', cylinder.getAttribute('normal'));
    geometry.setAttribute('aStart', new THREE.InstancedBufferAttribute(starts, 3));
    geometry.setAttribute('aEnd', new THREE.InstancedBufferAttribute(ends, 3));
    this.lossLogs = new THREE.InstancedBufferAttribute(new Float32Array(segments * 2), 2);
    this.lossLogs.setUsage(THREE.DynamicDrawUsage);
    this.lossValidity = new THREE.InstancedBufferAttribute(new Float32Array(segments).fill(1), 1);
    this.lossValidity.setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute('aLog', this.lossLogs);
    geometry.setAttribute('aValid', this.lossValidity);
    geometry.setAttribute('aStep', new THREE.InstancedBufferAttribute(steps, 1));
    geometry.instanceCount = segments;
    cylinder.dispose();
    this.lossCurve = new THREE.Mesh(geometry, this.lossMaterial);
    this.lossCurve.frustumCulled = false;
    this.lossCurve.renderOrder = 3;
    this.world.add(this.lossCurve);

    const grid: number[] = [];
    const pushPoint = (q: number, height: number) => {
      point(q * segments, a);
      grid.push(a[0], -5.6 + height * 3.4, a[2]);
    };
    for (let row = 0; row <= 4; row++) {
      for (let column = 0; column < 16; column++) {
        pushPoint(column / 16, row / 4);
        pushPoint((column + 1) / 16, row / 4);
      }
    }
    for (let column = 0; column <= 4; column++) {
      pushPoint(column / 4, 0);
      pushPoint(column / 4, 1);
    }
    const gridGeometry = new THREE.BufferGeometry();
    gridGeometry.setAttribute('position', new THREE.Float32BufferAttribute(grid, 3));
    const gridMaterial = new THREE.LineBasicMaterial({
      color: '#365463',
      transparent: true,
      opacity: 0.2,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const guide = new THREE.LineSegments(gridGeometry, gridMaterial);
    guide.frustumCulled = false;
    this.world.add(guide);
  }

  private syncLossGraph(trace: LossTrace, progress: number, nan: boolean) {
    let maxLog = 2;
    for (const value of trace.values) {
      if (Number.isFinite(value) && value > 0) maxLog = Math.max(maxLog, Math.log10(value));
    }
    maxLog = Math.min(308, maxLog);
    this.lossMaterial.uniforms.uMaxLog.value = maxLog;
    this.lossMaterial.uniforms.uProgress.value = progress;
    this.lossMaterial.uniforms.uNaNStep.value = nan && trace.nanStep >= 0 ? trace.nanStep : -1;
    this.lossMaterial.uniforms.uOpacity.value = 0.46 + smooth(clamp((progress - 0.02) / 0.18)) * 0.42;
    for (let i = 0; i < 383; i++) {
      const a = trace.values[i];
      const b = trace.values[i + 1];
      const valid = Number.isFinite(a) && Number.isFinite(b);
      this.lossLogs.setXY(i,
        valid ? Math.log10(Math.max(1e-12, a)) : 0,
        valid ? Math.log10(Math.max(1e-12, b)) : 0,
      );
      this.lossValidity.setX(i, valid ? 1 : 0);
    }
    this.lossLogs.needsUpdate = true;
    this.lossValidity.needsUpdate = true;
  }

  override resize(width: number, height: number) {
    super.resize(width, height);
    if (!(width > 0 && height > 0)) return;
    const aspect = width / height;
    this.worldCamera.aspect = aspect;
    this.worldCamera.updateProjectionMatrix();

    // The lattice is deliberately rendered at 512×288 (16:9) before sorting.
    // This documented internal resolution keeps 45 full bitonic passes at 60fps;
    // the post chain subsequently upscales the sorted frame to the output size.
    const w = aspect >= 1 ? 512 : 256;
    const h = Math.max(64, Math.min(768, Math.round(w / aspect)));
    if (w === this.sortWidth && h === this.sortHeight) {
      this.sortReadout.textContent = `GPU BITONIC / ${this.sortWidth}×${this.sortHeight} INTERNAL / ${this.sortPasses} PASSES`;
      return;
    }
    this.sortWidth = w;
    this.sortHeight = h;
    this.source.setSize(w, h);
    this.sortA.setSize(w, h);
    this.sortB.setSize(w, h);
    this.spatial.setSize(w, h);
    this.tree.setSize(w, h);
    this.source.depthTexture?.dispose();
    this.spatial.depthTexture?.dispose();
    this.source.depthTexture = new THREE.DepthTexture(w, h);
    this.spatial.depthTexture = new THREE.DepthTexture(w, h);
    this.composite.uniforms.tSourceDepth.value = this.source.depthTexture;
    this.composite.uniforms.tSpatialDepth.value = this.spatial.depthTexture;
    this.sortQuad.material.uniforms.uResolution.value.set(w, h);
    this.nodeMaterial.uniforms.uResolutionY.value = h;
    this.debrisMaterial.uniforms.uResolutionY.value = h;
    this.sparkMaterial.uniforms.uResolutionY.value = h;
    const bits = Math.round(Math.log2(w));
    this.sortPasses = bits * (bits + 1) / 2;
    this.sortReadout.textContent = `GPU BITONIC / ${this.sortWidth}×${this.sortHeight} INTERNAL / ${this.sortPasses} PASSES`;
    this.buildPassLedger();
  }

  override update(t: number, ctx: SceneContext) {
    this.bindTimeline(ctx.cues);
    const duration = this.end - this.start;
    const p = duration > 0 ? clamp((t - this.start) / duration) : 0;
    const collapse = clamp(Math.pow(p, 1.22) + ctx.audio.onset * 0.018);
    const trace = this.simulateLoss(p);
    const finalLoss = trace.values.at(-1) ?? Number.NaN;
    const nan = Number.isNaN(finalLoss);
    const overflow = trace.overflowStep >= 0;
    const nanAge = nan && trace.nanStep >= 0
      ? Math.max(0, p - trace.nanStep / (trace.values.length - 1)) * 12
      : 0;
    this.syncLossGraph(trace, p, nan);

    const energy = clamp(
      ctx.audio.rms * 2.4 + ctx.audio.bass * 0.75 + ctx.audio.mid * 0.55
      + ctx.audio.treble * 1.4 + ctx.audio.onset * 0.65,
    );
    const threshold = clamp(0.73 - energy * 0.46 - p * 0.1, 0.08, 0.73);
    // The sort is staged late enough that the intact lattice reads first, then
    // holds a visible (never fully opaque) mix until the loss reaches NaN.
    const sortAmount = smooth(clamp((p - 0.42) / 0.10)) * (0.55 + clamp(energy, 0, 1) * 0.05);
    const direction = Math.floor(Math.max(0, t - this.start) * 2) % 2;
    // Local windows only; a full-row accent re-created the horizontal ramps
    // this pass is meant to remove.
    const windowSize = p < 0.52 ? 64 : 32;
    const windowText = `SORT WINDOW / ${windowSize} px × ${Math.ceil(this.sortWidth / windowSize)} LOCAL`;
    if (windowText !== this.lastWindowText) {
      this.windowReadout.textContent = windowText;
      this.windowReadout.style.color = '#e7b52e';
      this.lastWindowText = windowText;
    }

    this.beamMaterial.uniforms.uTime.value = t;
    this.beamMaterial.uniforms.uCollapse.value = collapse;
    this.beamMaterial.uniforms.uSortAmount.value = sortAmount;
    this.beamHaloMaterial.uniforms.uTime.value = t;
    this.beamHaloMaterial.uniforms.uCollapse.value = collapse;
    this.beamHaloMaterial.uniforms.uSortAmount.value = sortAmount;
    this.nodeMaterial.uniforms.uTime.value = t;
    this.nodeMaterial.uniforms.uCollapse.value = collapse;
    this.nodeMaterial.uniforms.uSortAmount.value = sortAmount;
    this.nodeVolumeMaterial.uniforms.uTime.value = t;
    this.nodeVolumeMaterial.uniforms.uCollapse.value = collapse;
    this.nodeVolumeMaterial.uniforms.uSortAmount.value = sortAmount;
    this.shockMaterial.uniforms.uTime.value = t;
    this.shockMaterial.uniforms.uCollapse.value = collapse;
    this.shockMaterial.uniforms.uNaN.value = nan ? 1 : 0;
    this.shockMaterial.uniforms.uSortAmount.value = sortAmount;
    this.debrisMaterial.uniforms.uTime.value = t;
    this.debrisMaterial.uniforms.uCollapse.value = collapse;
    this.debrisMaterial.uniforms.uNaN.value = nan ? 1 : 0;
    this.shardMaterial.uniforms.uTime.value = t;
    this.shardMaterial.uniforms.uCollapse.value = collapse;
    this.shardMaterial.uniforms.uNaN.value = nan ? 1 : 0;
    this.shardMaterial.uniforms.uSortAmount.value = sortAmount;
    this.sparkMaterial.uniforms.uTime.value = t;
    this.sparkMaterial.uniforms.uCollapse.value = collapse;
    this.sparkMaterial.uniforms.uNaN.value = nan ? 1 : 0;
    this.sparkMaterial.uniforms.uNaNAge.value = nanAge;
    this.shocks.visible = !nan;
    this.debris.visible = !nan;
    this.shards.visible = !nan;
    this.nanSparks.visible = nan;
    this.ambientParticles.points.visible = !nan;
    this.ambientParticles.update(t, ctx.audio, ctx.pixelRatio, ctx.reducedMotion);
    this.depthGrid.update(t, ctx.audio, ctx.reducedMotion);
    this.depthGrid.setOpacity(nan ? 0.08 : 0.42);

    const motion = ctx.reducedMotion ? 0.28 : 1;
    this.shockMaterial.uniforms.uMotion.value = motion;
    this.debrisMaterial.uniforms.uMotion.value = motion;
    this.shardMaterial.uniforms.uMotion.value = motion;
    this.sparkMaterial.uniforms.uMotion.value = motion;
    let failureImpact = 0;
    for (const beat of this.failureBeats) {
      const age = collapse - beat;
      if (age >= 0 && age < 0.09) failureImpact += Math.exp(-age * age / 0.0012);
    }
    const instability = overflow && !nan ? 0.022 : 0;
    const shake = motion * (clamp(failureImpact, 0, 1.4) * 0.11 + instability) * (nan ? 0.45 : 1);
    const shakeX = (Math.sin(t * 47.3) + Math.sin(t * 83.7) * 0.42) * shake;
    const shakeY = (Math.cos(t * 53.9) + Math.sin(t * 71.1) * 0.36) * shake * 0.72;
    // Beat-keyed dolly/roll impulses ride on a slow orbit so consecutive
    // beats read as different camera setups rather than one slow push.
    let beatKick = 0;
    let beatIndex = 0;
    for (const beat of this.failureBeats) {
      const age = p - beat;
      if (age < 0) continue;
      beatKick += Math.exp(-age * age / 0.00008) * (beatIndex % 2 === 0 ? 1 : -1);
      beatIndex++;
    }
    beatKick = clamp(beatKick, -1.2, 1.2) * motion;
    // Wide 3/4 opening shot: the lattice recedes into fog before the push and
    // orbit take over. Beat-keyed impulses keep consecutive beats distinct.
    const wide = 1 - smooth(clamp((p - 0.08) / 0.26));
    const dolly = smooth(clamp((p - 0.38) / 0.32)) * motion;
    const orbit = Math.sin(p * 2.6 + 0.35) * motion;
    this.worldCamera.position.set(
      2.9 * wide + orbit * 2.1 + Math.sin(p * 5.3 + 0.8) * 0.18 * motion + shakeX,
      2.5 * wide + 0.75 - collapse * collapse * 2.1 * motion + Math.sin(p * 3.7 + 0.4) * 0.16 * motion + shakeY,
      18.4 + wide * 1.4 - p * 5.2 - dolly * 0.5 - beatKick * 0.55,
    );
    this.worldCamera.lookAt(
      0.35 + Math.sin(p * 2.9 + 0.9) * 0.4 * motion + shakeX * 0.32,
      -collapse * collapse * 3.2 + Math.sin(p * 4.3 + 0.2) * 0.22 * motion + shakeY * 0.28,
      -p * 1.4 - dolly * 0.3,
    );
    this.worldCamera.rotateZ(
      (Math.sin(t * 0.71) * 0.022 + collapse * 0.055 + Math.sin(p * 1.9 + 0.6) * 0.045) * motion
      + beatKick * 0.035 + shakeX * 0.16,
    );

    const renderer = ctx.renderer;
    const previousTarget = renderer.getRenderTarget();
    const previousAlpha = renderer.getClearAlpha();
    renderer.getClearColor(this.clearColor);
    renderer.setRenderTarget(this.source);
    renderer.setClearColor('#02040a', 1);
    renderer.clear(true, true, true);
    renderer.render(this.world, this.worldCamera);

    // NaN frames corrupt a fixed-collapse ghost so a readable tree always
    // exists, independent of how much of the lattice has already failed.
    if (nan) {
      const ghostCollapse = 0.70;
      this.beamMaterial.uniforms.uCollapse.value = ghostCollapse;
      this.beamMaterial.uniforms.uSortAmount.value = 0.6;
      this.beamHaloMaterial.uniforms.uCollapse.value = ghostCollapse;
      this.beamHaloMaterial.uniforms.uSortAmount.value = 0.6;
      this.nodeMaterial.uniforms.uCollapse.value = ghostCollapse;
      this.nodeMaterial.uniforms.uSortAmount.value = 0.6;
      this.nodeVolumeMaterial.uniforms.uCollapse.value = ghostCollapse;
      this.nodeVolumeMaterial.uniforms.uSortAmount.value = 0.6;
      this.lossCurve.visible = false;
      this.nanSparks.visible = false;
      this.ambientParticles.points.visible = false;
      this.depthGrid.mesh.visible = false;
      renderer.setRenderTarget(this.tree);
      renderer.clear(true, true, true);
      renderer.render(this.world, this.worldCamera);
      this.lossCurve.visible = true;
      this.nanSparks.visible = true;
      this.ambientParticles.points.visible = !nan;
      this.depthGrid.mesh.visible = true;
      this.beamMaterial.uniforms.uCollapse.value = collapse;
      this.beamMaterial.uniforms.uSortAmount.value = sortAmount;
      this.beamHaloMaterial.uniforms.uCollapse.value = collapse;
      this.beamHaloMaterial.uniforms.uSortAmount.value = sortAmount;
      this.nodeMaterial.uniforms.uCollapse.value = collapse;
      this.nodeMaterial.uniforms.uSortAmount.value = sortAmount;
      this.nodeVolumeMaterial.uniforms.uCollapse.value = collapse;
      this.nodeVolumeMaterial.uniforms.uSortAmount.value = sortAmount;
      renderer.setRenderTarget(this.source);
    }

    const sortMaterial = this.sortQuad.material;
    sortMaterial.uniforms.uThreshold.value = threshold;
    sortMaterial.uniforms.uTime.value = t;
    sortMaterial.uniforms.uDirection.value = direction;
    sortMaterial.uniforms.uWindow.value = windowSize;

    let input = this.source.texture;
    let output = this.sortA;
    if (!nan && sortAmount > 0.001) {
      for (let stage = 2; stage <= this.sortWidth; stage *= 2) {
        for (let pass = stage / 2; pass >= 1; pass /= 2) {
          sortMaterial.uniforms.tInput.value = input;
          sortMaterial.uniforms.uStage.value = stage;
          sortMaterial.uniforms.uPass.value = pass;
          renderer.setRenderTarget(output);
          renderer.render(this.sortScene, this.sortCamera);
          input = output.texture;
          output = output === this.sortA ? this.sortB : this.sortA;
        }
      }
    }

    for (const material of [this.sortPanelMaterial, this.scanVolumeMaterial]) {
      material.uniforms.tSorted.value = input;
      material.uniforms.uTime.value = t;
      material.uniforms.uCollapse.value = collapse;
      material.uniforms.uSortAmount.value = sortAmount;
      material.uniforms.uNaN.value = nan ? 1 : 0;
      material.uniforms.uMotion.value = motion;
    }
    this.sortPanelMaterial.uniforms.uThreshold.value = threshold;
    const spatialMaterials = [this.sortPanelMaterial, this.scanVolumeMaterial];
    const previousAutoClear = renderer.autoClear;
    renderer.autoClear = false;
    renderer.setRenderTarget(this.spatial);
    renderer.setClearColor('#000000', 0);
    renderer.clear(true, true, true);
    if (sortAmount > 0.001 && !nan) {
      for (const material of spatialMaterials) {
        material.colorWrite = false;
        material.depthWrite = true;
        material.depthFunc = THREE.LessDepth;
      }
      renderer.render(this.spatialScene, this.worldCamera);
      for (const material of spatialMaterials) {
        material.colorWrite = true;
        material.depthWrite = false;
        material.depthFunc = THREE.AlwaysDepth;
      }
      renderer.render(this.spatialScene, this.worldCamera);
    }
    renderer.autoClear = previousAutoClear;

    this.composite.uniforms.tSorted.value = input;
    this.composite.uniforms.uSortAmount.value = sortAmount;
    this.composite.uniforms.uNaN.value = nan ? 1 : 0;
    this.composite.uniforms.uOverflow.value = overflow ? 1 : 0;
    this.composite.uniforms.uTime.value = t;
    this.composite.uniforms.uCollapse.value = collapse;
    this.composite.uniforms.uThreshold.value = threshold;
    this.composite.uniforms.uMotion.value = motion;

    renderer.setClearColor(this.clearColor, previousAlpha);
    renderer.setRenderTarget(previousTarget);

    this.domainReadout.textContent = `DOMAIN d / d₀ = ${(1 - 0.86 * collapse).toFixed(4)} · COLLAPSE C = ${collapse.toFixed(4)}`;
    this.updateOverlay(p, trace, threshold, energy, nan, collapse, sortAmount, ctx.reducedMotion);
    this.motionHud.update(t, ctx.audio, ctx.reducedMotion);
    this.motionHud.element.style.opacity = nan
      ? '0.14'
      : String(0.42 + clamp(ctx.audio.rms * 1.4) * 0.24);
  }

  private simulateLoss(progress: number): LossTrace {
    const steps = 384;
    const eta = 0.035 + 2.05 * Math.pow(progress, 3);
    const values: number[] = [];
    let x = 0.82;
    let gradient = 0;
    let overflowStep = -1;
    let nanStep = -1;
    for (let k = 0; k < steps; k++) {
      if (Number.isNaN(x) && nanStep < 0) nanStep = k;
      if (!Number.isFinite(x) && overflowStep < 0) overflowStep = k;
      const square = x * x;
      gradient = x * square - 2 * x;
      values.push(0.25 * square * square - square + 1);
      // Exact gradient of f(x) = x⁴/4 - x² + 1. Once x overflows,
      // Infinity - Infinity in this update produces a genuine IEEE-754 NaN.
      x = x - eta * gradient;
    }
    return { values, eta, overflowStep, nanStep, gradient, x };
  }

  private updateOverlay(
    p: number,
    trace: LossTrace,
    threshold: number,
    energy: number,
    nan: boolean,
    collapse: number,
    sortAmount: number,
    reducedMotion: boolean,
  ) {
    const loss = trace.values.at(-1) ?? Number.NaN;
    const phase = p < 0.2 ? 0 : p < 0.42 ? 1 : nan ? 3 : 2;
    const phaseNames = [
      'PHASE 01 / REVERSE DOMAIN REPETITION',
      'PHASE 02 / BEAM FAILURE ON BEATS',
      'PHASE 03 / GPU PIXEL SORT',
      'PHASE 04 / IEEE-754 NaN CORRUPTION',
    ];
    this.phaseReadout.textContent = phaseNames[phase];
    this.phaseReadout.style.color = phase === 3 ? '#ff269f' : '#e7b52e';
    this.phaseNodes.forEach((node, index) => {
      node.style.color = index === phase ? (phase === 3 ? '#ff269f' : '#e7b52e') : index < phase ? '#a6b2b7' : '#53616b';
    });
    this.phaseFill.style.width = `${p * 100}%`;
    this.phaseFill.style.background = phase === 3 ? '#ff269f' : '#e7b52e';

    let failedBeams = 0;
    for (const fail of this.beamFailures) {
      if (collapse >= fail) failedBeams++;
      else break;
    }
    let activeRings = 0;
    for (const fail of this.shockFailures) {
      const age = collapse - fail;
      if (age >= 0 && age <= 0.30) activeRings++;
    }
    this.fxReadout.textContent = `FX / BEAMS ${failedBeams}/${this.beamFailures.length} · RINGS ${activeRings} · NODES ${this.nodeVolumes.geometry.instanceCount} · DEBRIS 288 · SHARDS ${this.shards.geometry.instanceCount} · SCAN 24 · SPARKS ${nan ? 224 : 0}${reducedMotion ? ' · REDUCED' : ''}`;
    this.fxReadout.style.color = nan ? '#b72383' : '#667d8c';

    const status = nan ? 'NaN' : trace.overflowStep >= 0 ? 'OVERFLOW' : p < 0.2 ? 'DOMAIN' : p < 0.42 ? 'FAILURE' : 'SORT';
    const telemetry = `${status} / C ${collapse.toFixed(3)} / τ ${threshold.toFixed(3)} / η ${trace.eta.toFixed(4)} / E ${energy.toFixed(2)}`;
    if (telemetry !== this.lastTelemetry) {
      this.hudCode.textContent = telemetry;
      this.lastTelemetry = telemetry;
    }

    this.lossValue.textContent = `L(384) = ${this.formatLoss(loss)}`;
    this.lossValue.style.color = nan ? '#ff269f' : !Number.isFinite(loss) ? '#e7b52e' : '#f0eee4';
    this.lossMeta.textContent = `η = ${trace.eta.toFixed(5)} · ${nan ? `NaN @ STEP ${trace.nanStep}` : trace.overflowStep >= 0 ? `OVERFLOW @ STEP ${trace.overflowStep}` : '384-STEP FIXED REPLAY'} · τ ${threshold.toFixed(3)} · E ${energy.toFixed(3)}\nx₃₈₄ ${this.formatScalar(trace.x)} · ∇f ${this.formatScalar(trace.gradient)} · ${trace.values.length} FIXED STEPS`;
    this.lossMeta.style.color = nan ? '#b72383' : '#8496a2';

    const passCount = this.passCells.length;
    const scanIndex = passCount
      ? reducedMotion
        ? Math.floor(passCount / 2)
        : Math.floor(((p * 3.2) % 1) * passCount)
      : -1;
    const currentPass = scanIndex >= 0 ? this.passList[scanIndex] : null;
    const live = sortAmount > 0.08 && !nan;
    this.passCells.forEach((cell, index) => {
      const fill = cell.firstElementChild as HTMLElement | null;
      if (!fill) return;
      const scanning = index === scanIndex;
      fill.style.opacity = nan ? '0.12' : live ? (scanning ? '1' : '0.5') : '0.18';
      fill.style.background = nan
        ? 'linear-gradient(90deg,rgba(183,35,131,.2),rgba(255,38,159,.7))'
        : scanning
          ? 'linear-gradient(90deg,#e7b52e,#f2e9dc)'
          : 'linear-gradient(90deg,rgba(231,181,46,.2),rgba(231,181,46,.62))';
      cell.style.borderColor = scanning ? '#f2e9dc' : nan ? 'rgba(183,35,131,.4)' : 'rgba(231,181,46,.2)';
    });
    if (this.passScan) {
      const passScanText = currentPass
        ? `DIAGNOSTIC SCAN ${String(scanIndex + 1).padStart(2, '0')}/${passCount} · STAGE ${currentPass.stage} · PASS ${currentPass.pass}`
        : 'DIAGNOSTIC SCAN / AWAITING GRID';
      if (passScanText !== this.lastPassScan) {
        this.passScan.textContent = passScanText;
        this.lastPassScan = passScanText;
      }
      this.passScan.style.color = nan ? '#ff269f' : '#e7b52e';
    }
    if (this.passMeta) {
      const stages = Math.round(Math.log2(this.sortWidth));
      const passMetaText = `${this.sortWidth} LANES · ${stages} STAGES · ${passCount} PASSES / FRAME\n${nan ? 'SORT COLLAPSED / NaN' : live ? 'COMPARE-EXCHANGE / SUBMITTED' : 'PASS LEDGER / IDLE'}`;
      if (passMetaText !== this.lastPassMeta) {
        this.passMeta.textContent = passMetaText;
        this.lastPassMeta = passMetaText;
      }
      this.passMeta.style.color = nan ? '#b72383' : '#8496a2';
    }
    if (this.passPanel) this.passPanel.style.opacity = nan ? '0.4' : '1';
    // The canvas plot is 900×400 and changes imperceptibly between adjacent
    // frames; redraw only when progress or the NaN state visibly moves.
    if (Math.abs(p - this.lastDrawP) > 0.0025 || nan !== this.lastDrawNan) {
      this.drawLoss(trace, p, nan);
      this.lastDrawP = p;
      this.lastDrawNan = nan;
    }
  }

  private formatScalar(value: number): string {
    if (Number.isNaN(value)) return 'NaN';
    if (value === Number.POSITIVE_INFINITY) return '+∞';
    if (value === Number.NEGATIVE_INFINITY) return '−∞';
    if (value === 0) return '0';
    if (Math.abs(value) >= 1e5 || Math.abs(value) < 1e-3) return value.toExponential(3);
    return value.toFixed(6);
  }

  private formatLoss(value: number) {
    if (Number.isNaN(value)) return 'NaN';
    if (value === Number.POSITIVE_INFINITY) return '∞';
    if (value === Number.NEGATIVE_INFINITY) return '−∞';
    if (value !== 0 && (Math.abs(value) >= 1e4 || Math.abs(value) < 1e-3)) return value.toExponential(3);
    return value.toFixed(6);
  }

  private drawLoss(trace: LossTrace, progress: number, nan: boolean) {
    const c = this.lossContext;
    const w = this.lossCanvas.width;
    const h = this.lossCanvas.height;
    const left = 66;
    const right = w - 22;
    const top = 24;
    const bottom = h - 42;
    c.clearRect(0, 0, w, h);
    c.fillStyle = 'rgba(2,5,11,.32)';
    c.fillRect(0, 0, w, h);

    let maxLog = 2;
    for (const value of trace.values) {
      if (Number.isFinite(value) && value > 0) maxLog = Math.max(maxLog, Math.log10(value));
    }
    maxLog = Math.min(308, maxLog);
    const minLog = -6;
    const mapX = (step: number) => left + (right - left) * step / (trace.values.length - 1);
    const mapY = (value: number) => {
      const log = clamp(Math.log10(Math.max(1e-12, value)), minLog, maxLog);
      return bottom - (bottom - top) * (log - minLog) / (maxLog - minLog);
    };

    c.lineWidth = 1;
    c.font = '17px "IBM Plex Mono", monospace';
    c.textBaseline = 'middle';
    const gridStep = maxLog > 40 ? 50 : maxLog > 12 ? 10 : maxLog > 5 ? 2 : 1;
    for (let exponent = Math.ceil(minLog / gridStep) * gridStep; exponent <= maxLog; exponent += gridStep) {
      const y = bottom - (bottom - top) * (exponent - minLog) / (maxLog - minLog);
      c.strokeStyle = exponent === 0 ? 'rgba(226,235,237,.22)' : 'rgba(226,235,237,.08)';
      c.beginPath();
      c.moveTo(left, y);
      c.lineTo(right, y);
      c.stroke();
      c.fillStyle = '#6f818d';
      c.fillText(`${exponent}`, 12, y);
    }
    for (let i = 0; i <= 4; i++) {
      const x = left + (right - left) * i / 4;
      c.strokeStyle = 'rgba(226,235,237,.07)';
      c.beginPath();
      c.moveTo(x, top);
      c.lineTo(x, bottom);
      c.stroke();
      c.fillStyle = '#6f818d';
      c.textAlign = i === 4 ? 'right' : 'left';
      c.fillText(String(Math.round(i * 383)), x, h - 19);
    }
    c.textAlign = 'left';

    const visible = Math.max(2, Math.ceil(progress * trace.values.length));
    c.save();
    c.beginPath();
    c.rect(left, top - 4, (right - left) * visible / trace.values.length, bottom - top + 8);
    c.clip();
    c.beginPath();
    let drawing = false;
    for (let i = 0; i < visible; i++) {
      const value = trace.values[i];
      if (!Number.isFinite(value)) {
        drawing = false;
        continue;
      }
      const x = mapX(i);
      const y = mapY(value);
      if (!drawing) c.moveTo(x, y);
      else c.lineTo(x, y);
      drawing = true;
    }
    c.strokeStyle = maxLog > 8 ? '#e7b52e' : '#e9eee8';
    c.lineWidth = 2.4;
    c.shadowColor = maxLog > 8 ? '#e7b52e' : '#8fc5d8';
    c.shadowBlur = 8;
    c.stroke();
    c.restore();

    const visibleIndex = clamp(progress * (trace.values.length - 1), 0, trace.values.length - 1);
    let head = Math.floor(visibleIndex);
    while (head > 0 && !Number.isFinite(trace.values[head])) head--;
    if (Number.isFinite(trace.values[head])) {
      const hx = mapX(head);
      const hy = mapY(trace.values[head]);
      c.save();
      c.beginPath();
      let tailDrawing = false;
      for (let i = Math.max(0, head - 24); i <= head; i++) {
        const value = trace.values[i];
        if (!Number.isFinite(value)) {
          tailDrawing = false;
          continue;
        }
        const x = mapX(i);
        const y = mapY(value);
        if (!tailDrawing) c.moveTo(x, y);
        else c.lineTo(x, y);
        tailDrawing = true;
      }
      c.strokeStyle = nan ? '#ff6fc3' : '#fff0bd';
      c.lineWidth = 4;
      c.shadowColor = nan ? '#ff269f' : '#e7b52e';
      c.shadowBlur = 15;
      c.stroke();

      c.setLineDash([4, 7]);
      c.lineWidth = 1;
      c.strokeStyle = nan ? 'rgba(255,38,159,.42)' : 'rgba(231,181,46,.36)';
      c.beginPath();
      c.moveTo(hx, top);
      c.lineTo(hx, bottom);
      c.moveTo(left, hy);
      c.lineTo(right, hy);
      c.stroke();
      c.setLineDash([]);

      c.fillStyle = nan ? '#ff269f' : '#fff0bd';
      c.shadowBlur = 18;
      c.beginPath();
      c.arc(hx, hy, 4.5, 0, Math.PI * 2);
      c.fill();
      c.shadowBlur = 0;
      c.strokeStyle = nan ? '#ff269f' : '#e7b52e';
      c.lineWidth = 1.5;
      c.beginPath();
      c.arc(hx, hy, 9, 0, Math.PI * 2);
      c.stroke();
      c.font = '500 16px "IBM Plex Mono", monospace';
      c.fillStyle = nan ? '#ff6fc3' : '#d9e0df';
      c.fillText(`STEP ${String(head).padStart(3, '0')}`, Math.min(right - 92, hx + 13), top + 10);
      c.restore();
    }

    if (!nan && trace.overflowStep >= 0 && trace.overflowStep <= head) {
      const x = mapX(trace.overflowStep);
      c.save();
      c.setLineDash([5, 6]);
      c.strokeStyle = 'rgba(231,181,46,.58)';
      c.lineWidth = 1.5;
      c.beginPath();
      c.moveTo(x, top);
      c.lineTo(x, bottom);
      c.stroke();
      c.setLineDash([]);
      c.fillStyle = '#e7b52e';
      c.font = '500 20px "IBM Plex Mono", monospace';
      c.fillText('∞', Math.min(right - 20, x + 7), bottom - 14);
      c.restore();
    }

    if (nan && trace.nanStep >= 0) {
      const x = mapX(trace.nanStep);
      c.fillStyle = '#000';
      c.fillRect(x, top, right - x, bottom - top);
      c.fillStyle = '#ff269f';
      const cell = 18;
      for (let row = 0; row < Math.ceil((bottom - top) / cell); row++) {
        for (let column = 0; column < Math.ceil((right - x) / cell); column++) {
          if (((row * 7 + column * 11) % 13) < 3) {
            c.fillRect(x + column * cell, top + row * cell, cell, cell);
          }
        }
      }
      c.fillStyle = '#ff269f';
      c.font = '500 22px "IBM Plex Mono", monospace';
      c.fillText('NaN', Math.min(right - 58, x + 12), top + 30);
    }
  }

  override exit(_t: number) {
    // All animation is derived from absolute time; no simulation state survives exit.
  }

}

export const s11: SceneModule = { id: 'S11', title: 'CRASH', create: () => new CrashScene() };

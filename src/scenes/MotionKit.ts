import * as THREE from 'three';
import type { AudioFrame } from '../timeline/types';
import { clamp, mulberry32 } from '../core/math';

export interface ParticleFieldOptions {
  count?: number;
  color?: THREE.ColorRepresentation;
  size?: number;
  bounds?: THREE.Vector3;
  speed?: number;
  opacity?: number;
  seed?: number;
}

/** A cheap, deterministic depth field. Every point is a pure function of t. */
export class ParticleField {
  readonly points: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private readonly material: THREE.ShaderMaterial;
  constructor(scene: THREE.Scene, options: ParticleFieldOptions = {}) {
    const count = options.count ?? 480;
    const seeds = new Float32Array(count * 4);
    const random = mulberry32(options.seed ?? 0x51a7);
    for (let i = 0; i < count; i++) {
      seeds[i * 4] = random(); seeds[i * 4 + 1] = random(); seeds[i * 4 + 2] = random(); seeds[i * 4 + 3] = random();
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(count * 3), 3));
    geometry.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 4));
    geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 100);
    this.material = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      uniforms: {
        uTime: { value: 0 }, uAudio: { value: 0 }, uMotion: { value: 1 }, uPixelRatio: { value: 1 },
        uColor: { value: new THREE.Color(options.color ?? '#8fb7c8') },
        uSize: { value: options.size ?? 0.055 }, uOpacity: { value: options.opacity ?? 0.32 },
        uBounds: { value: options.bounds?.clone() ?? new THREE.Vector3(8, 4.5, 5) },
        uSpeed: { value: options.speed ?? 0.22 },
      },
      vertexShader: `
        attribute vec4 aSeed;
        uniform float uTime,uAudio,uMotion,uPixelRatio,uSize,uSpeed;
        uniform vec3 uBounds;
        varying float vAlpha;
        void main(){
          float t=uTime*uSpeed*uMotion;
          vec3 p=(aSeed.xyz-.5)*2.*uBounds;
          p.x+=sin(t*(.7+aSeed.w)+aSeed.y*31.)*(.08+.16*aSeed.z);
          p.y+=cos(t*(.9+aSeed.z)+aSeed.x*27.)*(.06+.12*aSeed.w);
          p.z+=sin(t*.43+aSeed.x*19.)*.22;
          p.y+=uAudio*.05*sin(aSeed.z*40.+uTime*2.);
          vec4 mv=modelViewMatrix*vec4(p,1.);
          gl_Position=projectionMatrix*mv;
          gl_PointSize=clamp(uSize*uPixelRatio*(180./max(2.,-mv.z)),1.,5.5);
          vAlpha=.35+.65*aSeed.w;
        }`,
      fragmentShader: `
        uniform vec3 uColor;uniform float uOpacity;varying float vAlpha;
        void main(){vec2 p=gl_PointCoord-.5;float d=length(p)*2.;if(d>1.)discard;float a=pow(max(0.,1.-d),2.)*uOpacity*vAlpha;gl_FragColor=vec4(uColor,a);}`,
    });
    this.points = new THREE.Points(geometry, this.material);
    this.points.frustumCulled = false;
    this.points.renderOrder = -2;
    scene.add(this.points);
  }
  update(t: number, audio: AudioFrame, pixelRatio: number, reducedMotion = false) {
    this.material.uniforms.uTime.value = t;
    this.material.uniforms.uAudio.value = audio.rms + audio.onset * 0.25;
    this.material.uniforms.uPixelRatio.value = pixelRatio;
    this.material.uniforms.uMotion.value = reducedMotion ? 0.18 : 1;
  }
  dispose() { this.points.removeFromParent(); this.points.geometry.dispose(); this.material.dispose(); }
}

export interface HudOptions {
  label?: string;
  code?: string;
  accent?: string;
}

/** Fine corner marks, a moving readout and a quiet scanning line. */
export class MotionHud {
  readonly element: HTMLDivElement;
  private readonly time: HTMLDivElement;
  private readonly sweep: HTMLDivElement;
  private readonly rail: HTMLDivElement;
  private lastTime = '';
  constructor(parent: HTMLElement, options: HudOptions = {}) {
    this.element = document.createElement('div');
    this.element.className = 'motion-hud';
    this.element.style.setProperty('--hud-accent', options.accent ?? '#e6b52e');
    this.element.innerHTML = `<i class="motion-hud__corner motion-hud__corner--tl"></i><i class="motion-hud__corner motion-hud__corner--tr"></i><i class="motion-hud__corner motion-hud__corner--bl"></i><i class="motion-hud__corner motion-hud__corner--br"></i><div class="motion-hud__rail"></div><div class="motion-hud__sweep"></div><div class="motion-hud__label"></div><div class="motion-hud__code"></div><div class="motion-hud__time"></div>`;
    this.element.querySelector('.motion-hud__label')!.textContent = options.label ?? 'SIGNAL / ACTIVE';
    this.element.querySelector('.motion-hud__code')!.textContent = options.code ?? 't = f(audio)';
    this.time = this.element.querySelector('.motion-hud__time')!;
    this.sweep = this.element.querySelector('.motion-hud__sweep')!;
    this.rail = this.element.querySelector('.motion-hud__rail')!;
    parent.append(this.element);
  }
  update(t: number, audio: AudioFrame, reducedMotion = false) {
    const frame = Math.floor(t * 60);
    const text = `${String(Math.floor(frame / 3600)).padStart(2,'0')}:${String(Math.floor(frame / 60) % 60).padStart(2,'0')}:${String(frame % 60).padStart(2,'0')}`;
    if (text !== this.lastTime) { this.time.textContent = text; this.lastTime = text; }
    const motion = reducedMotion ? 0.12 : 1;
    const phase = ((t * 0.11 * motion) % 1 + 1) % 1;
    this.sweep.style.transform = `translateX(${phase * 100}%)`;
    this.rail.style.transform = `scaleY(${0.72 + clamp(audio.rms * 1.8 + audio.onset * 0.1) * 0.28})`;
    this.element.style.opacity = String(0.42 + clamp(audio.rms * 1.4) * 0.24);
  }
  dispose() { this.element.remove(); }
}

import * as THREE from 'three';
import type { AudioFrame } from '../timeline/types';
import { TAU, clamp } from '../core/math';
import { circlePoints, line } from './BaseScene';

export interface OrbitalRigOptions {
  radius?: number;
  color?: THREE.ColorRepresentation;
  packets?: number;
  seed?: number;
}

/** Three nested spatial orbits with real 3D packet motion. */
export class OrbitalRig {
  readonly group = new THREE.Group();
  private readonly packets: THREE.InstancedMesh<THREE.IcosahedronGeometry, THREE.MeshBasicMaterial>;
  private readonly packetMaterial: THREE.MeshBasicMaterial;
  private readonly rings: THREE.LineLoop[] = [];
  private readonly ringMaterials: THREE.LineBasicMaterial[] = [];
  private readonly dummy = new THREE.Object3D();
  private readonly count: number;
  private readonly radius: number;
  private opacity = 1;
  private readonly tilts = [new THREE.Euler(.28,.42,.1),new THREE.Euler(1.12,-.36,.5),new THREE.Euler(.72,1.24,-.25)];
  constructor(scene: THREE.Scene, options: OrbitalRigOptions = {}) {
    this.radius = options.radius ?? 1;
    this.count = options.packets ?? 24;
    const color = options.color ?? '#e6b52e';
    this.tilts.forEach((tilt, index) => {
      const points = circlePoints(this.radius * (1 - index * .17), 160, 0);
      points.pop();
      const material = new THREE.LineBasicMaterial({ color, transparent: true, opacity: .32 - index * .055, depthWrite: false, blending: THREE.AdditiveBlending });
      const ring = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(points), material);
      ring.rotation.copy(tilt); ring.userData.tilt = tilt.clone();
      this.group.add(ring); this.rings.push(ring); this.ringMaterials.push(material);
    });
    this.packetMaterial = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: .9, depthWrite: false, blending: THREE.AdditiveBlending });
    this.packets = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(.035 * this.radius, 1), this.packetMaterial, this.count);
    this.packets.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.packets.frustumCulled = false;
    this.group.add(this.packets); scene.add(this.group);
  }
  update(t: number, audio: AudioFrame, reducedMotion = false) {
    const motion = reducedMotion ? .16 : 1;
    this.rings.forEach((ring, index) => {
      const tilt = ring.userData.tilt as THREE.Euler;
      ring.rotation.set(tilt.x + Math.sin(t * .13 + index) * .08 * motion, tilt.y + t * (.07 + index * .025) * motion, tilt.z + Math.cos(t * .11 + index) * .06 * motion);
      this.ringMaterials[index].opacity = (.2 + clamp(audio.rms * 1.4) * .16) * (1 - index * .12) * this.opacity;
    });
    for (let i = 0; i < this.count; i++) {
      const ringIndex = i % 3;
      const angle = (i / this.count * TAU * 3 + t * (.42 + ringIndex * .16) * motion) % TAU;
      const radius = this.radius * (1 - ringIndex * .17);
      const p = new THREE.Vector3(Math.cos(angle) * radius, Math.sin(angle) * radius, 0);
      p.applyEuler(this.rings[ringIndex].rotation);
      this.dummy.position.copy(p);
      const pulse = 1 + Math.pow(Math.max(0, Math.sin(angle * 2 - t * 2)), 12) * (1 + audio.onset * .8);
      this.dummy.scale.setScalar(pulse);
      this.dummy.rotation.set(t + i, t * .7 + i, 0);
      this.dummy.updateMatrix(); this.packets.setMatrixAt(i, this.dummy.matrix);
    }
    this.packets.instanceMatrix.needsUpdate = true;
    this.packetMaterial.opacity = (.55 + clamp(audio.rms * 1.2) * .35) * this.opacity;
  }
  setOpacity(value: number) { this.opacity = value; this.group.visible = value > .001; }
  dispose() { this.group.removeFromParent(); this.group.traverse(o => { const m = o as THREE.Mesh; m.geometry?.dispose(); const mats = Array.isArray(m.material) ? m.material : m.material ? [m.material] : []; mats.forEach(x => x.dispose()); }); }
}

/** A real 3D frame with a scanning translucent plane. */
export class HoloFrame {
  readonly group = new THREE.Group();
  private readonly material: THREE.ShaderMaterial;
  private readonly lineMaterial: THREE.LineBasicMaterial;
  constructor(scene: THREE.Scene, width = 3, height = 2, color: THREE.ColorRepresentation = '#6ea6bd') {
    const c = .22, w = width / 2, h = height / 2;
    const pts: THREE.Vector3[] = [];
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      pts.push(new THREE.Vector3(sx*w, sy*(h-c), 0), new THREE.Vector3(sx*w, sy*h, 0), new THREE.Vector3(sx*w, sy*h, 0), new THREE.Vector3(sx*(w-c), sy*h, 0));
    }
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    this.lineMaterial = new THREE.LineBasicMaterial({ color, transparent: true, opacity: .55, depthWrite: false, blending: THREE.AdditiveBlending });
    this.group.add(new THREE.LineSegments(geo, this.lineMaterial));
    this.material = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
      uniforms: { uTime: { value: 0 }, uOpacity: { value: .08 }, uAudio: { value: 0 }, uColor: { value: new THREE.Color(color) } },
      vertexShader: `varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader: `varying vec2 vUv;uniform float uTime,uOpacity,uAudio;uniform vec3 uColor;void main(){vec2 g=abs(fract(vUv*vec2(16.,9.))-.5);float line=1.-smoothstep(.47,.5,max(g.x,g.y));float scan=exp(-abs(vUv.y-fract(uTime*.17))*55.);float edge= smoothstep(.0,.08,vUv.x)*smoothstep(.0,.08,1.-vUv.x)*smoothstep(.0,.08,vUv.y)*smoothstep(.0,.08,1.-vUv.y);gl_FragColor=vec4(uColor,(line*.08+scan*.18+uAudio*.04)*uOpacity*edge);}`,
    });
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(width, height), this.material);
    plane.position.z = -.01; this.group.add(plane); scene.add(this.group);
  }
  update(t: number, audio: AudioFrame, reducedMotion = false) { this.material.uniforms.uTime.value = reducedMotion ? 0 : t; this.material.uniforms.uAudio.value = audio.rms + audio.onset * .2; }
  setOpacity(value: number) { this.group.visible = value > .001; this.material.uniforms.uOpacity.value = value; this.lineMaterial.opacity = .55 * value; }
  dispose() { this.group.removeFromParent(); this.group.traverse(o => { const m = o as THREE.Mesh; m.geometry?.dispose(); const mats = Array.isArray(m.material) ? m.material : m.material ? [m.material] : []; mats.forEach(x => x.dispose()); }); }
}

/** Perspective ground grid with an audio-reactive scanning ring. */
export class DepthGrid {
  readonly mesh: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  private readonly material: THREE.ShaderMaterial;
  constructor(scene: THREE.Scene, size = 30, color: THREE.ColorRepresentation = '#315a70', y = -3) {
    this.material = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
      uniforms: { uTime: { value: 0 }, uAudio: { value: 0 }, uOpacity: { value: 1 }, uColor: { value: new THREE.Color(color) } },
      vertexShader: `varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader: `varying vec2 vUv;uniform float uTime,uAudio,uOpacity;uniform vec3 uColor;void main(){vec2 p=(vUv-.5)*30.;vec2 g=abs(fract(p*.5)-.5)/fwidth(p*.5);float grid=1.-min(min(g.x,g.y),1.);float fade=1.-smoothstep(3.,14.,length(p));float ring=exp(-abs(length(p)-mod(uTime*1.8,14.))*2.)*uAudio;gl_FragColor=vec4(uColor,(grid*.16+ring*.25)*fade*uOpacity);}`,
    });
    this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(size, size), this.material);
    this.mesh.rotation.x = -Math.PI / 2; this.mesh.position.y = y; scene.add(this.mesh);
  }
  update(t: number, audio: AudioFrame, reducedMotion = false) { this.material.uniforms.uTime.value = reducedMotion ? 0 : t; this.material.uniforms.uAudio.value = audio.rms + audio.onset * .2; }
  setOpacity(value: number) { this.mesh.visible = value > .001; this.material.uniforms.uOpacity.value = value; }
  dispose() { this.mesh.removeFromParent(); this.mesh.geometry.dispose(); this.material.dispose(); }
}

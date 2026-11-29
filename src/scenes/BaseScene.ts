import * as THREE from 'three';
import type { PostQuality, Scene as SceneAPI, SceneContext } from '../core/types';
import { equation, label, position, terminal } from '../core/overlay';

export abstract class BaseScene implements SceneAPI {
  abstract id: string;
  abstract title: string;
  scene = new THREE.Scene();
  camera: THREE.PerspectiveCamera | THREE.OrthographicCamera;
  overlay: HTMLElement;
  root = new THREE.Group();
  postOverride?: Partial<PostQuality>;
  protected ctx!: SceneContext;
  private ownedTextures = new Set<THREE.Texture>();
  private extraDisposers: (() => void)[] = [];

  constructor(perspective = true, fov = 42) {
    this.overlay = document.createElement('section');
    this.overlay.className = 'scene-overlay';
    this.camera = perspective
      ? new THREE.PerspectiveCamera(fov, 1, 0.01, 500)
      : new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 500);
    this.scene.add(this.root);
    this.scene.background = new THREE.Color('#05070a');
  }

  init(ctx: SceneContext): void | Promise<void> {
    this.ctx = ctx;
    this.overlay.classList.add(`scene-${this.id}`);
    this.overlay.dataset.scene = this.id;
    this.resize(ctx.width, ctx.height);
  }
  enter(_t: number): void {}
  update(_t: number, _ctx: SceneContext): void {}
  exit(_t: number): void {}
  resize(width: number, height: number) {
    const aspect = width / height;
    if (this.camera instanceof THREE.PerspectiveCamera) {
      this.camera.aspect = aspect;
    } else {
      this.camera.left = -aspect; this.camera.right = aspect; this.camera.top = 1; this.camera.bottom = -1;
    }
    this.camera.updateProjectionMatrix();
  }
  protected equation(tex: string, x: number, y: number, display = false, className = '') {
    return position(equation(this.overlay, tex, { display, className }), x, y);
  }
  protected label(text: string, x: number, y: number, className = '') {
    return position(label(this.overlay, text, className), x, y);
  }
  protected terminal(lines: string[], x: number, y: number, className = '') {
    return position(terminal(this.overlay, lines, className), x, y);
  }
  protected canvasTexture(width: number, height: number, draw: (c: CanvasRenderingContext2D) => void) {
    const canvas = document.createElement('canvas'); canvas.width = width; canvas.height = height;
    const c = canvas.getContext('2d')!;
    draw(c);
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.minFilter = THREE.LinearFilter;
    this.ownedTextures.add(texture);
    return texture;
  }
  protected addDisposer(fn: () => void) { this.extraDisposers.push(fn); }
  dispose() {
    this.extraDisposers.forEach(fn => { try { fn(); } catch { /* already released */ } });
    this.scene.traverse(obj => {
      const mesh = obj as THREE.Mesh;
      if (mesh.geometry) mesh.geometry.dispose();
      const mats = Array.isArray(mesh.material) ? mesh.material : mesh.material ? [mesh.material] : [];
      mats.forEach(mat => {
        for (const value of Object.values(mat)) {
          if (value instanceof THREE.Texture && !value.isRenderTargetTexture) this.ownedTextures.add(value);
        }
        for (const value of Object.values((mat as THREE.ShaderMaterial).uniforms ?? {})) {
          if (value?.value instanceof THREE.Texture && !value.value.isRenderTargetTexture) this.ownedTextures.add(value.value);
        }
        mat.dispose();
      });
    });
    this.ownedTextures.forEach(tex => tex.dispose());
    this.overlay.remove();
    this.root.clear();
  }
}

export function line(points: THREE.Vector3[], color: THREE.ColorRepresentation = '#f2eee3', opacity = 1) {
  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  return new THREE.Line(geometry, new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity }));
}

export function circlePoints(radius = 1, segments = 256, z = 0) {
  return Array.from({ length: segments + 1 }, (_, i) => {
    const a = i / segments * Math.PI * 2;
    return new THREE.Vector3(Math.cos(a) * radius, Math.sin(a) * radius, z);
  });
}

export function axes(size = 1, colors = ['#e34b3f', '#e8b930', '#2d68c4']) {
  const group = new THREE.Group();
  ([[size,0,0],[0,size,0],[0,0,size]] as const).forEach((v, i) => {
    group.add(line([new THREE.Vector3(), new THREE.Vector3(...v)], colors[i], 0.75));
  });
  return group;
}

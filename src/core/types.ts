import type * as THREE from 'three';
import type { AudioFrame, Cues, LyricCue } from '../timeline/types';

export interface SceneContext {
  renderer: THREE.WebGLRenderer;
  width: number;
  height: number;
  pixelRatio: number;
  cues: Cues;
  audio: AudioFrame;
  lyric: LyricCue | null;
  lineProgress: number;
  keywordProgress: number;
  reducedMotion: boolean;
}

export interface PostQuality {
  grain: number;
  vignette: number;
  scanline: number;
  aberration: number;
  exposure: number;
  threshold: number;
  lens?: number;
  sharpen?: number;
  streak?: number;
  /** Multi-scale bloom strength multiplier. */
  bloom?: number;
  /** Warm halation bleed in the low bloom mips. */
  halation?: number;
  saturation?: number;
  contrast?: number;
  lift?: number;
  gain?: number;
  /** Display-space RGB tint, e.g. [1.02, 1.0, 0.96]. */
  tint?: [number, number, number];
}

export interface Scene {
  id: string;
  postOverride?: Partial<PostQuality>;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera | THREE.OrthographicCamera;
  overlay: HTMLElement;
  init(ctx: SceneContext): void | Promise<void>;
  resize(width: number, height: number): void;
  enter(t: number): void;
  update(t: number, ctx: SceneContext): void;
  exit(t: number): void;
  dispose(): void;
}

export interface SceneModule {
  id: string;
  title: string;
  create(): Scene;
}

export interface Engine {
  renderer: THREE.WebGLRenderer;
  getTime(): number;
  setTime(t: number): void;
  play(): Promise<void>;
  pause(): void;
  isPlaying(): boolean;
  toggleLyrics(): boolean;
  getCues(): Cues;
}

declare global {
  interface Window {
    __FILM__?: Engine;
    __renderFrame?: (t: number) => Promise<void>;
    __filmReady?: boolean;
  }
}

import * as THREE from 'three';
import cuesData from '../timeline/cues.json';
import type { AudioFrame, Cues, LyricCue } from '../timeline/types';
import { AudioPlayer } from '../audio/AudioPlayer';
import { AudioBus } from '../audio/AudioBus';
import type { FeatureSet } from '../audio/AudioBus';
import { PostChain } from './PostChain';
import { registry } from '../scenes/registry';
import type { Engine, PostQuality, Scene, SceneContext } from './types';
import { clamp, smooth } from './math';

const QUALITY: Record<string, PostQuality> = {
  S01:{grain:.018,vignette:.36,scanline:.1,aberration:.18,exposure:1.1,threshold:.55,lens:.02,sharpen:.06,streak:.1,bloom:.46,halation:.22,saturation:.96,contrast:1.08,lift:.004,gain:1.01,tint:[1.025,.998,.955]},
  S02:{grain:.025,vignette:.3,scanline:.04,aberration:.28,exposure:1.06,threshold:.73,lens:.055,sharpen:.08,streak:.18,bloom:.46,halation:.1,saturation:1,contrast:1.12,lift:0,gain:1,tint:[.96,1.02,1.06]},
  S03:{grain:.03,vignette:.14,scanline:0,aberration:.04,exposure:.96,threshold:.85,lens:0,sharpen:.02,streak:0,bloom:.24,halation:0,saturation:1.04,contrast:1.02,lift:.006,gain:1,tint:[1.02,1,.964]},
  S04:{grain:.02,vignette:.36,scanline:.08,aberration:.24,exposure:1.12,threshold:.66,lens:.03,sharpen:.06,streak:.1,bloom:.52,halation:.18,saturation:1.02,contrast:1.1,lift:0,gain:1,tint:[.98,1,1.05]},
  S05:{grain:.025,vignette:.32,scanline:.16,aberration:.4,exposure:1.05,threshold:.6,lens:.04,sharpen:.08,streak:.18,bloom:.56,halation:.28,saturation:1.07,contrast:1.06,lift:.003,gain:1,tint:[1.02,.99,1.04]},
  S06:{grain:.02,vignette:.26,scanline:0,aberration:.15,exposure:1.01,threshold:.7,lens:.012,sharpen:.04,streak:.04,bloom:.42,halation:.12,saturation:1.02,contrast:1.05,lift:0,gain:1,tint:[1.012,.998,.982]},
  S07:{grain:.028,vignette:.34,scanline:.1,aberration:.42,exposure:1.08,threshold:.64,lens:.05,sharpen:.06,streak:.12,bloom:.48,halation:.22,saturation:1.06,contrast:1.08,lift:.002,gain:1,tint:[1.022,.982,.982]},
  S08:{grain:.032,vignette:.4,scanline:.1,aberration:.18,exposure:1.1,threshold:.66,lens:.02,sharpen:.05,streak:.06,bloom:.5,halation:.1,saturation:.95,contrast:1.08,lift:0,gain:1,tint:[.97,1,1.025]},
  S09:{grain:.04,vignette:.42,scanline:.18,aberration:.3,exposure:1,threshold:.62,lens:.03,sharpen:.04,streak:.06,bloom:.5,halation:.16,saturation:1.04,contrast:1.1,lift:0,gain:1,tint:[.99,.975,1.045]},
  S10:{grain:.06,vignette:.34,scanline:.36,aberration:1.5,exposure:1.03,threshold:.52,lens:.08,sharpen:.02,streak:.1,bloom:.36,halation:.3,saturation:.9,contrast:1.12,lift:.002,gain:1,tint:[.98,1.02,.98]},
  S11:{grain:.055,vignette:.44,scanline:.42,aberration:.9,exposure:1.02,threshold:.7,lens:.05,sharpen:.05,streak:.1,bloom:.5,halation:.28,saturation:.96,contrast:1.1,lift:0,gain:1,tint:[1.02,.98,1.01]},
  S12:{grain:.05,vignette:.42,scanline:.44,aberration:.8,exposure:1.05,threshold:.70,lens:.06,sharpen:.05,streak:.15,bloom:.38,halation:.2,saturation:.98,contrast:1.1,lift:0,gain:1,tint:[1.02,.99,.95]},
  S13:{grain:.03,vignette:.47,scanline:.22,aberration:.25,exposure:.96,threshold:.68,lens:.03,sharpen:.06,streak:.08,bloom:.38,halation:.1,saturation:.88,contrast:1.08,lift:.002,gain:1,tint:[.97,.98,1.05]},
  S14:{grain:.022,vignette:.34,scanline:.05,aberration:.16,exposure:1.1,threshold:.6,lens:.04,sharpen:.08,streak:.2,bloom:.48,halation:.18,saturation:1.04,contrast:1.04,lift:.002,gain:1,tint:[1.02,.985,.985]},
  S15:{grain:.015,vignette:.5,scanline:.12,aberration:.04,exposure:.76,threshold:.85,lens:0,sharpen:0,streak:0,bloom:.36,halation:.12,saturation:.9,contrast:1.05,lift:.003,gain:1,tint:[1,.99,.96]},
};

const CAMERA_ENERGY: Record<string, number> = {
  S01:.34,S02:.46,S03:.26,S04:.56,S05:.42,S06:.32,S07:.62,S08:.36,S09:.56,S10:.66,S11:1.18,S12:.94,S13:.44,S14:.42,S15:.22,
};
// Full-screen exposure/aberration flashes are suppressed in the line-art
// electricity chapter; the camera pulse remains but the image does not blink.
const FLASH_SCALE: Record<string, number> = { S04: .06 };

interface TransitionConfig { mode: number; duration: number; glitch?: number; overlay?: number; overlayDelay?: number }
const TRANSITIONS: Record<string, TransitionConfig> = {
  S01:{mode:0,duration:0},
  S02:{mode:1,duration:.55,overlay:.18,overlayDelay:.02},
  S03:{mode:2,duration:.42,overlay:.12,overlayDelay:0},
  S04:{mode:2,duration:.42,overlay:.12,overlayDelay:0},
  S05:{mode:1,duration:.46,overlay:.14,overlayDelay:0},
  S06:{mode:0,duration:.12,overlay:.05,overlayDelay:0},
  S07:{mode:5,duration:.62,overlay:.34,overlayDelay:.12},
  S08:{mode:1,duration:.46,overlay:.12,overlayDelay:0},
  S09:{mode:6,duration:.30,overlay:.08,overlayDelay:0},
  S10:{mode:0,duration:.34,glitch:.25,overlay:.10},
  S11:{mode:4,duration:.20,glitch:1,overlay:.04},
  S12:{mode:3,duration:.16,glitch:.6,overlay:.04},
  S13:{mode:0,duration:.42,overlay:.14,overlayDelay:0},
  S14:{mode:1,duration:.50,overlay:.16,overlayDelay:.02},
  S15:{mode:7,duration:.30,overlay:.10,overlayDelay:0},
};

/** Last cue time at or before t, or -1e9 when the list has no earlier entry. */
function lastAtOrBefore(list: number[], t: number): number {
  let lo = 0, hi = list.length - 1, index = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (list[mid] <= t) { index = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return index >= 0 ? list[index] : -1e9;
}

/** First cue time strictly after t, or t itself when none remains. */
function firstAfter(list: number[], t: number): number {
  let lo = 0, hi = list.length - 1, index = list.length;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (list[mid] > t) { index = mid; hi = mid - 1; } else lo = mid + 1;
  }
  return index < list.length ? list[index] : t;
}

export class Film implements Engine {
  renderer: THREE.WebGLRenderer;
  private player = new AudioPlayer();
  private cues = cuesData as Cues;
  private bus!: AudioBus;
  private post!: PostChain;
  private host: HTMLElement;
  private active?: Scene;
  private activeIndex = -1;
  private sceneReady = false;
  private staged = new Map<number, { scene: Scene; ctx: SceneContext }>();
  private transitionStart = 0;
  private transitionDuration = .45;
  private transitionGlitch = 0;
  private transitionMode = 0;
  private overlayFadeStart = 0;
  private overlayFadeDuration = 0;
  private currentTime = 0;
  private raf = 0;
  private lastFrame = performance.now();
  private fps = 60;
  private frameMs = 16.7;
  private lyricsVisible = true;
  private hudVisible = false;
  private renderMode: boolean;
  private offline = false;
  private width = 1;
  private height = 1;
  private hud!: HTMLElement;
  private lyricEl!: HTMLElement;
  private progress!: HTMLElement;
  private start!: HTMLElement;
  private chapterCard!: HTMLElement;
  private chapterCardIndex!: HTMLElement;
  private chapterCardTitle!: HTMLElement;
  private chapterCardRule!: HTMLElement;
  private chapterCardSection = -1;
  private disposed = false;
  private context!: SceneContext;
  private activeQuality: PostQuality | null = null;
  private transitionFromQuality: PostQuality | null = null;
  private transitionToQuality: PostQuality | null = null;
  private lyricKey = '';
  private lyricHits: { el: HTMLElement; start: number; end: number }[] = [];
  private startNote!: HTMLElement;
  private startBar!: HTMLElement;
  private scanlines!: HTMLElement;
  private timecode!: HTMLElement;
  private lastTimecode = '';
  private lastScanlineActive: boolean | null = null;
  private lastChapterVisible = true;
  private lastLyricHidden = false;
  private lastProgressText = '';
  private lastLyricFilter = '';
  private motionQuery = matchMedia('(prefers-reduced-motion: reduce)');
  private keywordOnsets: number[] = [];
  private sectionImpactAt = 0;

  private onContextLost = (e: Event) => {
    e.preventDefault();
    cancelAnimationFrame(this.raf);
    this.player.pause();
  };

  constructor(host: HTMLElement) {
    this.host = host;
    this.renderMode = new URLSearchParams(location.search).has('render');
    this.offline = this.renderMode;
    this.renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance', preserveDrawingBuffer: this.renderMode });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, this.renderMode ? 1 : 1.5));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.renderer.autoClear = false;
    this.renderer.info.autoReset = false;
    this.renderer.domElement.className = 'webgl';
    this.renderer.domElement.addEventListener('webglcontextlost', this.onContextLost);
    host.append(this.renderer.domElement);
    this.post = new PostChain(this.renderer);
    this.makeUI();
    const params = new URLSearchParams(location.search);
    this.currentTime = clamp(Number(params.get('t')) || 0, 0, this.cues.duration);
    const sceneID = params.get('scene');
    if (sceneID) {
      const sec = this.cues.sections.find(s => s.id.toLowerCase() === sceneID.toLowerCase());
      if (sec) this.currentTime = sec.start + .001;
    }
    this.keywordOnsets = [...new Set(this.cues.lyrics.flatMap(line => line.keywords.map(hit => hit.start)))].sort((a, b) => a - b);
    this.sectionImpactAt = firstAfter(this.cues.beats, 0);
  }

  private makeUI() {
    this.lyricEl = document.createElement('div'); this.lyricEl.className = 'lyric-layer'; this.host.append(this.lyricEl);
    this.hud = document.createElement('div'); this.hud.className = 'hud'; this.host.append(this.hud);
    this.progress = document.createElement('div'); this.progress.className = 'progress'; this.host.append(this.progress);
    const controls = document.createElement('div'); controls.className = 'controls'; controls.textContent = 'SPACE play · ←/→ ±5s · L lyrics · H HUD · F fullscreen'; this.host.append(controls);
    this.scanlines = document.createElement('div'); this.scanlines.className = 'scanlines'; this.host.append(this.scanlines);
    this.start = document.createElement('div'); this.start.className = 'start';
    if (this.renderMode) this.start.style.transition = 'none';
    this.start.innerHTML = `<div class="start-inner"><div class="start-kicker">MILI / MIRACLE MILK / A MATHEMATICAL FILM</div><h1>world.execute<span class="fn">(me);</span></h1><button type="button">click to run world.execute(me);</button><div class="start-progress"><div class="start-progress__bar"></div></div><div class="start-note">HEADPHONES RECOMMENDED · 211.944 SECONDS · AUDIO-CLOCK MASTER</div></div>`;
    this.host.append(this.start);
    this.startNote = this.start.querySelector('.start-note')!;
    this.startBar = this.start.querySelector('.start-progress__bar')!;
    this.timecode = document.createElement('div');
    this.timecode.className = 'timecode';
    this.timecode.textContent = 'T+ 0.0 s';
    this.host.append(this.timecode);
    this.chapterCard = document.createElement('div');
    this.chapterCard.className = 'chapter-card';
    this.chapterCard.innerHTML = '<div class="chapter-card__index"></div><div class="chapter-card__title"></div><div class="chapter-card__rule"></div>';
    this.chapterCardIndex = this.chapterCard.querySelector('.chapter-card__index')!;
    this.chapterCardTitle = this.chapterCard.querySelector('.chapter-card__title')!;
    this.chapterCardRule = this.chapterCard.querySelector('.chapter-card__rule')!;
    this.host.append(this.chapterCard);
    const badge = document.createElement('div'); badge.className = 'render-badge'; badge.textContent = 'OFFLINE / 1920×1080 / 60 fps'; badge.style.display = 'none'; this.host.append(badge);
  }

  async init() {
    this.resize();
    const startBtn = this.start.querySelector('button')!;
    startBtn.disabled = true;
    const featuresPromise = fetch(new URL('../data/audio-features.json', import.meta.url).href)
      .then(async res => (res.ok ? (await res.json() as FeatureSet) : undefined))
      .catch(() => undefined);
    const audioPromise = this.renderMode
      ? Promise.resolve()
      : this.player.load(`${import.meta.env.BASE_URL}audio/world-execute-me.mp3`, p => {
          this.startBar.style.width = `${(p * 20).toFixed(1)}%`;
        }, this.cues.duration);
    const [features] = await Promise.all([featuresPromise, audioPromise]);
    this.bus = new AudioBus(this.player, this.cues, features);
    if (!this.renderMode) this.player.seek(this.currentTime);
    this.startNote.textContent = 'STAGING 15 CHAPTERS / COMPILING SHADERS / PLEASE WAIT';
    await this.stageAllScenes();
    this.startNote.textContent = 'HEADPHONES RECOMMENDED · 211.944 SECONDS · AUDIO-CLOCK MASTER';
    this.startBar.style.width = '100%';
    startBtn.disabled = false;
    await this.switchSection(this.sectionAt(this.currentTime), this.currentTime, true);
    if (this.renderMode) {
      this.start.classList.add('hidden');
      this.renderAt(this.currentTime);
    } else {
      startBtn.addEventListener('click', async () => {
        this.start.classList.add('hidden'); await this.play();
      }, { once: true });
      this.loop();
    }
    window.__FILM__ = this;
    window.__filmReady = true;
    if (this.renderMode) window.__renderFrame = async (t: number) => {
      this.offline = true; this.setTime(t);
      this.renderAt(this.getTime());
      for (let attempt = 0; attempt < 120 && !this.sceneReady; attempt++) {
        await new Promise<void>(resolve => requestAnimationFrame(() => resolve()));
      }
      if (!this.sceneReady) throw new Error(`Scene ${this.active?.id ?? 'unknown'} did not finish initializing`);
      await new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
      this.renderAt(this.getTime());
    };
  }

  private loop = () => {
    if (this.disposed) return;
    const now = performance.now();
    const raw = now - this.lastFrame; this.lastFrame = now;
    this.frameMs = this.frameMs * .92 + raw * .08;
    this.fps = this.fps * .92 + (1000 / Math.max(1, raw)) * .08;
    if (!this.offline) this.currentTime = this.player.time();
    if (this.currentTime >= this.cues.duration) { this.currentTime = this.cues.duration; this.player.pause(); }
    this.renderAt(this.currentTime);
    this.raf = requestAnimationFrame(this.loop);
  };

  private sectionAt(t: number) {
    let i = this.cues.sections.findIndex(s => t >= s.start && t < s.end);
    if (i < 0) i = this.cues.sections.length - 1;
    return i;
  }

  private makeContext(t: number): SceneContext {
    return {
      renderer: this.renderer, width: this.width, height: this.height, pixelRatio: this.renderer.getPixelRatio(),
      cues: this.cues, audio: this.bus.frame(t, false),
      lyric: this.lyricAt(t), lineProgress: 0, keywordProgress: 0,
      reducedMotion: this.motionQuery.matches,
    };
  }

  private attachScene(scene: Scene) {
    const rule = document.createElement('div'); rule.className = 'top-rule';
    const lyricSlot = document.createElement('div'); lyricSlot.className = 'lyric-slot';
    scene.overlay.prepend(rule);
    scene.overlay.append(lyricSlot);
    this.host.append(scene.overlay);
  }

  private async stageAllScenes(): Promise<void> {
    const target = new THREE.WebGLRenderTarget(64, 64, { depthBuffer: true });
    for (let index = 0; index < registry.length; index++) {
      const module = registry[index];
      this.startNote.textContent = `STAGING ${String(index + 1).padStart(2, '0')} / 15 · ${module.title} / COMPILING SHADERS`;
      const basePct = this.renderMode ? 0 : 20;
      this.startBar.style.width = `${basePct + (index / registry.length) * (100 - basePct)}%`;
      const scene = module.create();
      this.attachScene(scene);
      scene.overlay.style.display = 'none';
      const section = this.cues.sections[index];
      const ctx = this.makeContext(section.start + 0.05);
      await scene.init(ctx);
      const times = [
        section.start + (section.end - section.start) * 0.25,
        (section.start + section.end) / 2,
        section.start + (section.end - section.start) * 0.75,
        ...this.cues.lyrics.filter(c => c.line >= section.lineStart && c.line <= section.lineEnd).flatMap(c => [c.start + 0.05, ...c.keywords.map(k => k.start + 0.03)]),
        section.start + 0.05,
      ];
      for (const t of [...new Set(times)]) {
        ctx.audio = this.bus.frame(t, false);
        scene.update(t, ctx);
        this.renderer.setRenderTarget(target);
        this.renderer.clear();
        this.renderer.render(scene.scene, scene.camera);
      }
      this.staged.set(index, { scene, ctx });
      if (!this.renderMode) await new Promise<void>(resolve => requestAnimationFrame(() => resolve()));
    }
    this.renderer.setRenderTarget(null);
    target.dispose();
  }

  private baseQuality(scene: Scene): PostQuality {
    return { ...QUALITY[scene.id], ...(scene.postOverride ?? {}) };
  }

  private mergeQuality(a: PostQuality, b: PostQuality, mix: number): PostQuality {
    const m = smooth(mix);
    const get = (key: keyof PostQuality, fallback: number) => {
      const av = a[key], bv = b[key];
      const an = typeof av === 'number' ? av : fallback;
      const bn = typeof bv === 'number' ? bv : fallback;
      return an + (bn - an) * m;
    };
    const ta = a.tint ?? [1, 1, 1], tb = b.tint ?? [1, 1, 1];
    return {
      grain: get('grain', 0), vignette: get('vignette', 0), scanline: get('scanline', 0), aberration: get('aberration', 0),
      exposure: get('exposure', 1), threshold: get('threshold', .6),
      lens: get('lens', 0), sharpen: get('sharpen', 0), streak: get('streak', 0),
      bloom: get('bloom', .4), halation: get('halation', 0), saturation: get('saturation', 1),
      contrast: get('contrast', 1), lift: get('lift', 0), gain: get('gain', 1),
      tint: [ta[0] + (tb[0] - ta[0]) * m, ta[1] + (tb[1] - ta[1]) * m, ta[2] + (tb[2] - ta[2]) * m],
    };
  }

  private async switchSection(index: number, t: number, immediate = false): Promise<void> {
    if (index === this.activeIndex && this.active) return;
    const nextId = registry[index].id;
    const config = TRANSITIONS[nextId] ?? { mode: 0, duration: 0 };
    const sectionStart = this.cues.sections[index].start;
    // A seek that lands inside a chapter must cut straight in; only a real
    // boundary crossing plays the authored transition.
    const seeksInto = t > sectionStart + Math.max(.08, config.duration) + .02;
    const reduced = immediate ? false : this.motionQuery.matches;
    if (this.active) {
      this.transitionFromQuality = this.activeQuality ?? this.baseQuality(this.active);
      this.active.update(t, this.context);
      if (!immediate && !reduced && !seeksInto && config.duration > .02) this.post.savePrevious(this.active.scene, this.active.camera);
      this.active.exit(t); this.active.dispose();
    }
    const staged = this.staged.get(index);
    let next: Scene;
    if (staged) {
      this.staged.delete(index);
      next = staged.scene;
      this.context = staged.ctx;
      next.overlay.style.display = '';
    } else {
      const module = registry[index];
      next = module.create();
      this.attachScene(next);
      this.context = this.makeContext(t);
      this.active = next; this.activeIndex = index; this.sceneReady = false;
      await next.init(this.context);
    }
    this.context.width = this.width; this.context.height = this.height;
    this.context.audio = this.bus.frame(t, false);
    this.active = next; this.activeIndex = index;
    next.enter(t);
    next.resize(this.width, this.height);
    this.sceneReady = true;
    if (this.renderer.extensions.has('KHR_parallel_shader_compile')) {
      void this.renderer.compileAsync(next.scene, next.camera).catch(() => { /* parallel compilation is optional */ });
    }
    this.transitionToQuality = this.baseQuality(next);
    this.post.setQuality(this.transitionToQuality);
    this.sectionImpactAt = firstAfter(this.cues.beats, sectionStart);
    this.transitionStart = immediate ? t : sectionStart;
    this.transitionDuration = immediate || seeksInto ? 0 : reduced ? .5 : config.duration;
    this.transitionGlitch = reduced ? 0 : (config.glitch ?? 0);
    this.transitionMode = reduced ? 0 : config.mode;
    // The incoming DOM layer fades in with the picture rather than popping
    // over the outgoing frame. S07 keeps its longer iris-synchronised fade.
    const fade = !immediate && !seeksInto && this.transitionDuration > .05 ? (config.overlay ?? .45) : 0;
    this.overlayFadeStart = sectionStart + (config.overlayDelay ?? 0);
    this.overlayFadeDuration = fade;
    next.overlay.style.opacity = fade > 0 ? '0' : '1';
  }

  private lyricAt(t: number): LyricCue | null {
    return this.cues.lyrics.find(c => t >= c.start && t <= c.end) ?? null;
  }

  private updateLyrics(t: number) {
    const c = this.lyricAt(t);
    const slot = this.active?.overlay.querySelector('.lyric-slot') as HTMLElement | null;
    if (!slot) return;
    if (this.lyricEl.parentElement !== slot) slot.append(this.lyricEl);
    if (!c) {
      if (this.lastLyricHidden && this.lyricKey === '') return;
      if (this.lyricKey !== '') {
        this.lyricKey = ''; this.lyricHits = []; this.lyricEl.textContent = '';
      }
      this.lyricEl.style.opacity = '0';
      this.lyricEl.style.setProperty('--lp', '0');
      this.lastLyricHidden = true;
      return;
    }
    this.lastLyricHidden = false;
    const hits = [...c.keywords].sort((a, b) => a.start - b.start);
    const key = `${c.line}|${c.start.toFixed(3)}|${hits.map(h => h.text).join('|')}`;
    if (key !== this.lyricKey) {
      this.lyricKey = key;
      const found: LyricCue['keywords'] = [];
      let remaining = c.text;
      let html = '';
      for (const hit of hits) {
        const upper = hit.text.toUpperCase();
        const idx = remaining.toUpperCase().indexOf(upper);
        if (idx < 0) continue;
        html += this.escape(remaining.slice(0, idx));
        html += `<span class="kw">${this.escape(remaining.slice(idx, idx + upper.length))}</span>`;
        remaining = remaining.slice(idx + upper.length);
        found.push(hit);
      }
      this.lyricEl.innerHTML = html + this.escape(remaining);
      this.lyricHits = [];
      const spans = this.lyricEl.querySelectorAll<HTMLElement>('.kw');
      found.forEach((hit, index) => {
        const el = spans[index];
        if (el) this.lyricHits.push({ el, start: hit.start, end: hit.end });
      });
      this.lyricEl.style.opacity = '0';
    }
    const age = t - c.start;
    const release = c.end - t;
    const enter = smooth(age / .025);
    const exit = smooth(release / .06);
    const opacity = this.lyricsVisible ? clamp(enter * exit) : 0;
    this.lyricEl.style.opacity = String(opacity);
    this.lyricEl.style.setProperty('--lp', clamp((t - c.start) / Math.max(.001, c.end - c.start)).toFixed(4));
    if (!this.context.reducedMotion) {
      this.lyricEl.style.transform = `translateX(-50%) translateY(${((1 - enter) * 10 - (1 - exit) * 6).toFixed(2)}px) scale(${(.985 + enter * .015).toFixed(4)})`;
      const nextFilter = enter < 0.999 ? `blur(${((1 - enter) * 3.2).toFixed(2)}px)` : 'none';
      if (nextFilter !== this.lastLyricFilter) {
        this.lyricEl.style.filter = nextFilter;
        this.lastLyricFilter = nextFilter;
      }
    } else {
      this.lyricEl.style.transform = 'translateX(-50%)';
      if (this.lastLyricFilter !== 'none') {
        this.lyricEl.style.filter = 'none';
        this.lastLyricFilter = 'none';
      }
    }
    for (const h of this.lyricHits) {
      const p = t >= h.start && t <= h.end ? clamp((t - h.start) / Math.max(.001, h.end - h.start)) : 0;
      h.el.classList.toggle('kw-hit', p > 0);
      h.el.style.setProperty('--kw-p', p.toFixed(3));
      h.el.style.opacity = t < h.start ? '.76' : '1';
    }
  }
  private escape(s:string){return s.replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]!));}

  renderAt(t: number) {
    if (!this.bus || !this.active) return;
    this.currentTime = clamp(t,0,this.cues.duration);
    this.renderer.info.reset();
    const sectionIndex = this.sectionAt(t);
    if (sectionIndex !== this.activeIndex) {
      void this.switchSection(sectionIndex,t).catch(error => console.error(error));
      this.post.present(t,1,0);
      this.updateLyrics(t);
      this.updateChapterCard(t);
      this.progress.style.width = `${t/this.cues.duration*100}%`;
      this.updateTimecode(t);
      return;
    }
    if (!this.sceneReady) {
      this.post.present(t,1,0);
      this.updateLyrics(t);
      this.updateChapterCard(t);
      this.progress.style.width = `${t/this.cues.duration*100}%`;
      this.updateTimecode(t);
      return;
    }
    const cue = this.lyricAt(t);
    const lineProgress = cue ? clamp((t-cue.start)/Math.max(.001,cue.end-cue.start)) : 0;
    const hit = cue?.keywords.find(k=>t>=k.start&&t<=k.end);
    this.context.reducedMotion = this.motionQuery.matches;
    this.context.audio = this.bus.frame(t, !this.offline && this.player.isPlaying);
    this.context.lyric = cue; this.context.lineProgress = lineProgress;
    this.context.keywordProgress = hit ? clamp((t-hit.start)/Math.max(.001,hit.end-hit.start)) : 0;
    this.context.width = this.width; this.context.height = this.height;
    const mix = this.transitionDuration > 0 ? clamp((t-this.transitionStart)/this.transitionDuration) : 1;
    const base = this.baseQuality(this.active);
    this.activeQuality = base;
    const quality = mix < 1 && this.transitionFromQuality
      ? this.mergeQuality(this.transitionFromQuality, base, mix)
      : { ...base };
    const reactivity = this.context.reducedMotion ? 0.25 : 1;
    quality.exposure *= 1 + clamp(this.context.audio.rms * 0.9 + this.context.audio.onset * 0.08) * 0.03 * reactivity;
    if (quality.streak !== undefined) quality.streak += clamp(this.context.audio.onset) * 0.03 * reactivity;
    // Rhythm director: short envelopes anchored to the actual beat, downbeat
    // and keyword onsets. Continuous handheld motion is deliberately quiet so
    // each musical hit reads as a hit instead of constant drift.
    const motion = this.context.reducedMotion ? 0 : 1;
    let energy = CAMERA_ENERGY[this.active.id] ?? .4;
    // S05: let the transformer/reward visuals carry the first half; the city
    // flight gets the wilder camera treatment. The city flight begins at 66.68.
    if (this.active.id === 'S05') energy *= t < 66.68 ? .55 : 1.25;
    const flashScale = FLASH_SCALE[this.active.id] ?? 1;
    const audio = this.context.audio;
    const sinceBeat = t - lastAtOrBefore(this.cues.beats, t);
    const sinceDown = t - lastAtOrBefore(this.cues.downbeats, t);
    const sinceKeyword = t - lastAtOrBefore(this.keywordOnsets, t);
    const beatEnv = sinceBeat >= 0 && sinceBeat < .30 ? Math.exp(-sinceBeat / .055) : 0;
    const downEnv = sinceDown >= 0 && sinceDown < .55 ? Math.exp(-sinceDown / .10) : 0;
    const keywordEnv = sinceKeyword >= 0 && sinceKeyword < .45 ? Math.exp(-sinceKeyword / .075) : 0;
    const sectionEnv = Math.exp(-Math.pow((t - this.sectionImpactAt) / .055, 2));
    const drumHit = clamp((audio.onset - .26) * 1.7) * .32;
    const hitEnergy = clamp(downEnv * .78 + keywordEnv * .52 + sectionEnv * .95 + drumHit) * energy * motion;
    const n1 = Math.sin(t * .71 + 1.3) * .6 + Math.sin(t * 1.83 + 4.2) * .4;
    const n2 = Math.cos(t * .63 + 2.2) * .6 + Math.cos(t * 1.57 + .7) * .4;
    const n3 = Math.sin(t * 3.7 + .9) >= 0 ? 1 : -1;
    const beatKick = Math.pow(1 - audio.beatPhase, 10) * energy * motion;
    const shake = (0.00035 + audio.bass * 0.0011 + audio.onset * 0.0022) * energy * motion
      + beatKick * .0007 + hitEnergy * .0008;
    const warpX = n1 * shake + n3 * hitEnergy * .0009;
    const warpY = n2 * shake * .8;
    const roll = (n1 * .55 + n2 * .25) * .0007 * energy * motion
      + beatKick * .0005 + n3 * hitEnergy * .0016;
    const zoom = Math.min(1.032, 1.005 + audio.bass * .0026 * energy * motion
      + beatKick * .0022 + hitEnergy * .012 + (1 - mix) * .004 * energy * motion);
    const cutFlash = Math.pow(1 - mix, 4) * .055 * energy * motion * flashScale;
    const lineFlash = cue ? Math.max(0, 1 - (t - cue.start) / .18) * .014 * motion * flashScale : 0;
    const beatFlash = beatKick * .010 * flashScale;
    const hitFlash = hitEnergy * .040 * flashScale;
    this.post.setMotion(warpX, warpY, roll, zoom, cutFlash + lineFlash + beatFlash + hitFlash);
    if (hitEnergy > .001) {
      quality.exposure *= 1 + hitEnergy * .055 * flashScale;
      if (quality.aberration !== undefined) quality.aberration += hitEnergy * .35 * flashScale;
      if (quality.streak !== undefined) quality.streak += hitEnergy * .10 * flashScale;
      if (quality.bloom !== undefined) quality.bloom += hitEnergy * .08 * flashScale;
      if (quality.vignette !== undefined) quality.vignette = Math.min(.7, quality.vignette + hitEnergy * .025 * flashScale);
    }
    this.post.setQuality(quality);
    this.active.update(t,this.context);
    this.post.renderScene(this.active.scene,this.active.camera);
    if (this.overlayFadeDuration > 0) {
      const fade = clamp((t - this.overlayFadeStart) / this.overlayFadeDuration);
      this.active.overlay.style.opacity = String(smooth(fade));
    } else if (this.active.overlay.style.opacity !== '1') {
      this.active.overlay.style.opacity = '1';
    }
    this.post.present(t,mix,this.transitionGlitch*(1-mix),this.transitionMode);
    this.updateLyrics(t);
    this.updateChapterCard(t);
    const pct = `${(t / this.cues.duration * 100).toFixed(3)}%`;
    if (pct !== this.lastProgressText) {
      this.progress.style.width = pct;
      this.lastProgressText = pct;
    }
    this.updateTimecode(t);
    const scanlineActive = this.active.id === 'S10' || this.active.id === 'S11' || this.active.id === 'S12';
    if (scanlineActive !== this.lastScanlineActive) {
      this.lastScanlineActive = scanlineActive;
      this.host.style.setProperty('--scanline', scanlineActive ? '.7' : '.15');
      this.scanlines.style.opacity = scanlineActive ? '.45' : '0';
    }
    if (this.hudVisible) this.updateHud(t);
  }

  private updateTimecode(t: number) {
    const text = `T+ ${t.toFixed(1)} s`;
    if (text !== this.lastTimecode) {
      this.timecode.textContent = text;
      this.lastTimecode = text;
    }
  }

  private updateChapterCard(t: number) {
    const section = this.cues.sections[this.activeIndex];
    if (!section) return;
    const local = t - section.start;
    const enter = smooth(local / 0.3);
    const leave = 1 - smooth((local - .94) / .46);
    const opacity = clamp(enter * leave);
    const reduced = this.motionQuery.matches;
    const visible = opacity > .002;
    if (this.chapterCardSection !== this.activeIndex) {
      this.chapterCardSection = this.activeIndex;
      this.chapterCardIndex.textContent = `CHAPTER ${String(this.activeIndex + 1).padStart(2,'0')} / 15`;
      this.chapterCardTitle.textContent = section.title;
      this.chapterCard.style.mixBlendMode = 'normal';
      this.chapterCard.style.color = '#f2eee3';
      this.chapterCardIndex.style.color = '#e6b52e';
      this.chapterCardRule.style.background = 'linear-gradient(90deg,transparent,#e6b52e,transparent)';
    }
    if (!visible && !this.lastChapterVisible) return;
    this.lastChapterVisible = visible;
    this.chapterCard.style.visibility = visible ? 'visible' : 'hidden';
    this.chapterCard.style.opacity = String(opacity * 0.94);
    if (!visible) return;
    if (!reduced) {
      this.chapterCard.style.transform = `translate(-50%, ${(-6 + enter * 4 - leave * 3).toFixed(2)}px)`;
      this.chapterCard.style.clipPath = `inset(0 ${(1 - enter) * 48}% 0 ${(1 - enter) * 48}%)`;
    } else {
      this.chapterCard.style.transform = 'translate(-50%, 0)';
      this.chapterCard.style.clipPath = 'none';
    }
    this.chapterCardRule.style.transform = `scaleX(${enter * leave})`;
  }

  private updateHud(t:number) {
    const cue = this.lyricAt(t); const sec = this.cues.sections[this.activeIndex];
    const info = this.renderer.info;
    this.hud.textContent = `t ${t.toFixed(3)} / ${this.cues.duration.toFixed(3)} s\n${sec.id} ${sec.title}\ncue ${cue ? `L${cue.line} ${cue.text}` : 'instrumental'}\n${this.fps.toFixed(1)} fps · ${this.frameMs.toFixed(2)} ms\ncalls ${info.render.calls} · triangles ${info.render.triangles.toLocaleString()}\ngeometries ${info.memory.geometries} · textures ${info.memory.textures}\nprograms ${info.programs?.length ?? 0}`;
  }

  getTime(){return this.currentTime;}
  setTime(t:number){this.currentTime=clamp(t,0,this.cues.duration);this.player.seek(this.currentTime);if(!this.offline)this.renderAt(this.currentTime);}
  async play(){await this.player.play();this.offline=false;this.lastFrame=performance.now();}
  pause(){this.player.pause();}
  isPlaying(){return this.player.isPlaying;}
  toggleLyrics(){this.lyricsVisible=!this.lyricsVisible;return this.lyricsVisible;}
  getCues(){return this.cues;}

  resize=()=>{
    this.width=this.host.clientWidth;this.height=this.host.clientHeight;
    this.renderer.setSize(this.width,this.height,false);this.post.resize(this.width*this.renderer.getPixelRatio(),this.height*this.renderer.getPixelRatio());
    if(this.active)this.active.resize(this.width,this.height);
  };

  key(e:KeyboardEvent){
    if(e.target instanceof HTMLButtonElement && e.code==='Space')return;
    if(e.code==='Space'){e.preventDefault();this.isPlaying()?this.pause():void this.play();}
    if(e.key==='ArrowLeft')this.setTime(this.getTime()-5);
    if(e.key==='ArrowRight')this.setTime(this.getTime()+5);
    if(e.key.toLowerCase()==='l')this.toggleLyrics();
    if(e.key.toLowerCase()==='h'){this.hudVisible=!this.hudVisible;this.hud.classList.toggle('visible',this.hudVisible);}
    if(e.key.toLowerCase()==='f')void(document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen());
  }

  dispose(){
    this.disposed=true;cancelAnimationFrame(this.raf);this.renderer.domElement.removeEventListener('webglcontextlost',this.onContextLost);this.active?.dispose();this.staged.forEach(entry=>entry.scene.dispose());this.staged.clear();this.post.dispose();this.player.dispose();this.renderer.dispose();delete window.__FILM__;delete window.__renderFrame;
  }
}

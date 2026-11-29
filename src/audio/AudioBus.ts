import type { AudioFrame, Cues } from '../timeline/types';
import { clamp } from '../core/math';
import type { AudioPlayer } from './AudioPlayer';

export class AudioBus {
  private bandFrames: number[][] = [];
  private bandBass = new Float32Array(0);
  private bandMid = new Float32Array(0);
  private bandTreble = new Float32Array(0);

  constructor(private player: AudioPlayer, private cues: Cues, private features?: FeatureSet) {
    if (features && features.bands.length > 0 && features.bands[0].length > 0) {
      const bandCount = features.bands.length;
      const cols = features.bands[0].length;
      const bassLo = Math.floor(0.04 * bandCount), bassHi = Math.min(bandCount, Math.ceil(0.24 * bandCount));
      const midLo = Math.floor(0.24 * bandCount), midHi = Math.min(bandCount, Math.ceil(0.62 * bandCount));
      const trebLo = Math.floor(0.62 * bandCount), trebHi = Math.min(bandCount, Math.ceil(0.96 * bandCount));
      const bassDiv = Math.max(1, bassHi - bassLo);
      const midDiv = Math.max(1, midHi - midLo);
      const trebDiv = Math.max(1, trebHi - trebLo);
      this.bandFrames = new Array<number[]>(cols);
      this.bandBass = new Float32Array(cols);
      this.bandMid = new Float32Array(cols);
      this.bandTreble = new Float32Array(cols);
      for (let bi = 0; bi < cols; bi++) {
        const frame = new Array<number>(bandCount);
        for (let b = 0; b < bandCount; b++) {
          frame[b] = Math.pow(10, (features.bands[b][bi] ?? -120) / 20);
        }
        this.bandFrames[bi] = frame;
        let sb = 0; for (let k = bassLo; k < bassHi; k++) sb += frame[k];
        let sm = 0; for (let k = midLo; k < midHi; k++) sm += frame[k];
        let st = 0; for (let k = trebLo; k < trebHi; k++) st += frame[k];
        this.bandBass[bi] = sb / bassDiv;
        this.bandMid[bi] = sm / midDiv;
        this.bandTreble[bi] = st / trebDiv;
      }
    }
  }

  frame(t: number, useLive: boolean): AudioFrame {
    const f = this.features;
    let rms = 0, onset = 0, bands: number[] = [];
    let bass = 0, mid = 0, treble = 0;
    let hasBands = false;
    if (f) {
      const i = clamp(Math.floor(t / f.hop), 0, f.rms.length - 1);
      const j = Math.min(i + 1, f.rms.length - 1);
      const a = t / f.hop - i;
      rms = f.rms[i] * (1 - a) + f.rms[j] * a;
      onset = f.onset[i] * (1 - a) + f.onset[j] * a;
      if (this.bandFrames.length > 0) {
        const bi = clamp(Math.floor(t / f.hop * this.bandFrames.length / Math.max(1, f.rms.length)), 0, this.bandFrames.length - 1);
        bands = this.bandFrames[bi];
        bass = this.bandBass[bi];
        mid = this.bandMid[bi];
        treble = this.bandTreble[bi];
        hasBands = true;
      }
    }
    if (useLive) {
      if (!f) {
        const live = this.player.analysis();
        if (live) {
          rms = live.rms;
          bands = [live.bass, live.mid, live.treble];
        }
      } else {
        // Baked data keeps seeking deterministic; the live analyser adds small performance energy without FFT cost.
        const liveRms = this.player.rms();
        if (liveRms !== null) rms = Math.max(rms, liveRms * 0.85);
      }
    }
    let beatPhase = 0;
    const beats = this.cues.beats;
    let lo = 0, hi = beats.length - 1;
    while (lo <= hi) {
      const m = (lo + hi) >> 1;
      if (beats[m] <= t) lo = m + 1; else hi = m - 1;
    }
    const prev = beats[Math.max(0, hi)] ?? 0;
    const next = beats[Math.min(beats.length - 1, hi + 1)] ?? prev + 60 / this.cues.bpm;
    beatPhase = clamp((t - prev) / Math.max(0.001, next - prev));
    if (!hasBands) {
      const band = (a: number, b: number) => {
        if (!bands.length) return rms;
        const loIdx = Math.floor(a * bands.length), hiIdx = Math.min(bands.length, Math.ceil(b * bands.length));
        let s = 0; for (let i = loIdx; i < hiIdx; i++) s += bands[i];
        return s / Math.max(1, hiIdx - loIdx);
      };
      bass = band(0.04, 0.24);
      mid = band(0.24, 0.62);
      treble = band(0.62, 0.96);
    }
    return { rms, bass, mid, treble, onset, beatPhase, bands };
  }
}
export interface FeatureSet { hop: number; rms: number[]; onset: number[]; bands: number[][]; metadata?: Record<string, unknown>; }

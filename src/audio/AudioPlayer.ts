export class AudioPlayer {
  private context: AudioContext | null = null;
  private buffer: AudioBuffer | null = null;
  private source: AudioBufferSourceNode | null = null;
  private gain: GainNode | null = null;
  private analyser: AnalyserNode | null = null;
  private startedAt = 0;
  private offset = 0;
  private playing = false;
  private freq = new Float32Array(1024);
  private wave = new Float32Array(2048);

  get duration() { return this.buffer?.duration ?? 211.94449; }
  get isPlaying() { return this.playing; }
  get sampleRate() { return this.context?.sampleRate ?? 44100; }
  getAnalyser() { return this.analyser; }

  async load(url: string, onProgress?: (p: number) => void, targetDuration = 211.94449) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Audio HTTP ${response.status}`);
    const total = Number(response.headers.get('content-length')) || 0;
    const reader = response.body?.getReader();
    if (!reader) throw new Error('Audio response has no body');
    const chunks: Uint8Array[] = []; let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); received += value.length;
      onProgress?.(total ? received / total : 0);
    }
    const bytes = new Uint8Array(received);
    let p = 0; for (const c of chunks) { bytes.set(c, p); p += c.length; }
    this.context = new AudioContext({ latencyHint: 'interactive' });
    const decoded = await this.context.decodeAudioData(bytes.buffer);
    this.buffer = this.padToDuration(decoded, targetDuration);
    this.gain = this.context.createGain();
    this.analyser = this.context.createAnalyser();
    this.analyser.fftSize = 2048;
    this.analyser.smoothingTimeConstant = 0.55;
    this.gain.connect(this.analyser); this.analyser.connect(this.context.destination);
  }

  private padToDuration(buffer: AudioBuffer, targetDuration: number): AudioBuffer {
    const targetFrames = Math.ceil(targetDuration * buffer.sampleRate);
    if (targetFrames <= buffer.length) return buffer;
    const padded = new AudioBuffer({ numberOfChannels: buffer.numberOfChannels, length: targetFrames, sampleRate: buffer.sampleRate });
    for (let channel = 0; channel < buffer.numberOfChannels; channel++) {
      padded.copyToChannel(buffer.getChannelData(channel), channel);
    }
    return padded;
  }

  time() {
    if (!this.playing || !this.context) return this.offset;
    return Math.min(this.duration, this.offset + this.context.currentTime - this.startedAt);
  }

  async play() {
    if (!this.context || !this.buffer || this.playing) return;
    if (this.offset >= this.duration - 0.01) this.offset = 0;
    await this.context.resume();
    this.startSource(this.offset);
    this.playing = true;
  }

  private startSource(offset: number) {
    if (!this.context || !this.buffer || !this.gain) return;
    this.source?.stop();
    this.source = this.context.createBufferSource();
    this.source.buffer = this.buffer;
    this.source.connect(this.gain);
    this.source.start(0, Math.max(0, Math.min(offset, this.duration - 0.001)));
    this.startedAt = this.context.currentTime;
    this.offset = offset;
  }

  pause() {
    if (!this.playing) return;
    this.offset = this.time();
    this.playing = false;
    if (this.source) { try { this.source.stop(); } catch { /* already ended */ } }
    this.source?.disconnect(); this.source = null;
  }

  seek(t: number) {
    this.offset = Math.max(0, Math.min(t, this.duration));
    if (this.playing) this.startSource(this.offset);
  }

  rms(): number | null {
    if (!this.analyser) return null;
    this.analyser.getFloatTimeDomainData(this.wave);
    let sum = 0;
    for (let i = 0; i < this.wave.length; i++) {
      const x = this.wave[i];
      sum += x * x;
    }
    return Math.sqrt(sum / this.wave.length);
  }

  analysis() {
    if (!this.analyser) return null;
    this.analyser.getFloatFrequencyData(this.freq);
    this.analyser.getFloatTimeDomainData(this.wave);
    let sum = 0; for (const x of this.wave) sum += x * x;
    const rms = Math.sqrt(sum / this.wave.length);
    const band = (a: number, b: number) => {
      const nyquist = this.sampleRate / 2;
      const lo = Math.max(1, Math.floor(a / nyquist * this.freq.length));
      const hi = Math.min(this.freq.length - 1, Math.ceil(b / nyquist * this.freq.length));
      let s = 0; for (let i = lo; i <= hi; i++) s += Math.pow(10, this.freq[i] / 20);
      return s / Math.max(1, hi - lo + 1);
    };
    return { rms, bass: band(35, 180), mid: band(180, 2200), treble: band(2200, 14000) };
  }

  dispose() {
    this.pause();
    this.source?.disconnect(); this.gain?.disconnect(); this.analyser?.disconnect();
    void this.context?.close(); this.context = null; this.buffer = null;
  }
}

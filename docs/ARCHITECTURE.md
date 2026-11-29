# Runtime architecture

## Clock

`AudioBufferSourceNode.start(0, offset)` plus `AudioContext.currentTime` defines transport time. Requested frame deltas never accumulate into position. Pause stores `offset + currentTime − startedAt`; seek stops and recreates the source at the requested sample-accurate buffer offset. The decoded MP3 buffer is zero-padded to the ffprobe container duration when a browser trims encoder delay/padding, so transport reaches the exact 211.94449-second cue endpoint. Offline mode bypasses audio output but uses the same `render(t)` path.

Baked waveform features provide deterministic energy when paused or seeking. The 32 stored mean-square-power bands are converted from dBFS to linear amplitude before reaching scenes; the live `AnalyserNode` supplements RMS during playback. Beat phase comes from the nearest interval in `cues.json`.

## Scene lifecycle

The registry maps exactly 15 chapter IDs to factories. Before playback, all chapters are initialized and rendered at representative cue times into a tiny offscreen target. This pre-staging compiles every shader—including internal GPGPU, pixel-sort, and split-screen passes—without adding chapter-boundary frame hitches. On the measured RTX 5060, staging took about 1.65 s and held 925 geometries / 114 textures before the first chapter; those counts decrease as chapters are entered and exited.

On a boundary change the outgoing scene renders once into `previousTarget`, exits, and disposes geometries/materials/textures. The incoming pre-staged scene is revealed, enters at the exact boundary time, and renders into `currentTarget`. The post chain blends the two targets or applies a glitch wipe. The previous framebuffer remains valid independently of the disposed scene resources. Unused staged chapters are also disposed if the film is closed early.

`enter(t)` and `update(t, ctx)` receive absolute audio time. Seeking directly into a chapter calls `enter(t)` with that absolute time. Seeded random values and analytic GPU trajectories are used instead of transport-dependent simulation state. S02 evaluates its 262,144 spiral positions in a 512² GPUComputationRenderer ping-pong pass from immutable seeded orbits. S08 precomputes its eight Chladni node fields with 96 deterministic 1024² ping-pong Newton passes; playback then samples those immutable textures for one million grains.

## Rendering

WebGL2 → 4× MSAA half-float HDR scene/previous targets → per-chapter transition composite → bright-pass → four-level separable bloom chain → final ACES grade with halation, anamorphic streak, per-chapter lift/gain/saturation/contrast/tint, grain, dither, vignette, scanline and corrected chromatic aberration. The incoming/outgoing grade is interpolated across the transition. A deterministic post-space virtual camera adds handheld sway, roll, bass/beat zoom and cut/lyric flash by warping scene, bloom and streak together; `prefers-reduced-motion` zeroes the motion terms. Pixel ratio is capped for ordinary playback; offline mode is exactly 1:1 at the requested viewport.

Lyrics use cached, time-driven DOM: per-line fade/slide/blur, keyword glow and a sung-progress rule. A compact top-edge chapter slate replaces the old duplicated section index; transitions fade the incoming scene overlay and cut directly when a seek lands mid-chapter.

## Lyrics and math

Every line comes from `LYRICS.txt` and is timed by `cues.json`. Capitalized keyword events are separate timed intervals. KaTeX generates accessible HTML/MathML equation overlays. The lyric slot belongs to each chapter so its typography can change with the visual grammar.

## Data boundary

Baked assets are committed under `src/data/`. Their generators live under `tools/` and cite sources. Runtime playback never needs a model server or third-party data API.

## Offline determinism

`?render=1&t=…` exposes `window.__renderFrame(t)`. It pauses transport, evaluates absolute time, waits two browser animation frames, and renders. Playwright captures the composited page, including KaTeX and lyric DOM. Frame `i` uses `start + i / fps`, and ffmpeg receives the corresponding audio offset.

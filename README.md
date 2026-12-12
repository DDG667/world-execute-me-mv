# world.execute(me); — Real-Time Mathematical Music Film (`v2.0.0`)

[![CI](https://github.com/DDG667/world-execute-me-mv/actions/workflows/ci.yml/badge.svg)](https://github.com/DDG667/world-execute-me-mv/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-e6b52e.svg)](LICENSE)
[![Live Preview](https://img.shields.io/badge/Live%20Preview-world--execute--me.namddg667.top-7aa2f7.svg)](https://world-execute-me.namddg667.top/)
![WebGL2](https://img.shields.io/badge/WebGL2-Three.js-5b9bd5.svg)
![TypeScript](https://img.shields.io/badge/TypeScript-5.x%2F7-3178c6.svg)

An original, real-time Three.js / WebGL2 music film interpreting **Mili — *world.execute(me);*** (*Miracle Milk*). The full `211.94449`-second track drives a deterministic 15-chapter film (`S01`–`S15`) about creation, attention, isolation, corruption, execution, and love.

- **Live Preview:** https://world-execute-me.namddg667.top/

Instead of pre-rendered video clips or decorative particles, every chapter constructs live 3D geometry and shaders from real mathematics and committed empirical data: Euler polyhedra, a 46-route double-sided PCB, a He-normal weight matrix, GPT-2 BPE tokens and causal attention, USDA nutrient mass flows, a literature-constrained lycopene absorption spectrum, GPGPU Chladni nodal plates, Bessel membrane zeros, Dijkstra crack paths, caught IEEE-754 / JS exceptions, a GPU fork tree, nine mathematical heart curves, Fourier epicycles, and a ray-marched Taubin heart.

<p align="center">
  <img src="docs/contact-sheet-01.jpg" width="32%" alt="Chapters S01-S03 preview" />
  <img src="docs/contact-sheet-04.jpg" width="32%" alt="Chapters S07-S09 preview" />
  <img src="docs/contact-sheet-06.jpg" width="32%" alt="Chapters S12-S14 preview" />
</p>

## Quick Start

Requirements: **Node.js 22+**, **npm**, and a **WebGL2** browser (`ffmpeg` is needed only for offline MP4 rendering).

```bash
git clone https://github.com/DDG667/world-execute-me-mv.git
cd world-execute-me-mv
npm install
npm run dev
```

Open the URL printed by Vite. The start screen loads audio + precomputed features in parallel, stages and compiles shaders across all 15 chapters, and enables **click to run `world.execute(me);`**. Clicking starts `AudioContext.currentTime`, which acts as the master clock.

```bash
npm run build        # TypeScript check + production build into dist/
npm run preview      # Serve production build locally
npm test             # Unit tests (math & timeline invariants)
npm run verify:data  # Validate GPT-2, USDA, lycopene, audio feature & cue data
npm run check:browser # Playwright WebGL2 smoke, determinism & GPU memory leak check
npm run audit:layout  # Multi-viewport HUD/equation overlap & overflow audit
npm run benchmark     # Measure 90-frame per-scene cadence into docs/performance.json
```

## Controls & URL Flags

| Input | Action |
|---|---|
| Drag/click timeline | Seek / scrub across `0.0 – 211.94 s` |
| `Space` | Play / pause |
| `←` / `→` | Seek −5 s / +5 s |
| `L` | Toggle lyrics |
| `H` | Toggle telemetry HUD (time, cue, fps, frame ms, draws, tris, GPU memory) |
| `F` | Toggle fullscreen |
| `?scene=S08` | Jump directly to chapter `S01`–`S15` |
| `?t=SECONDS` | Start at an exact timestamp |
| `?sync=1` | Open the interactive tap-to-sync cue refinement tool |
| `?render=1` | Deterministic offline frame mode (`window.__renderFrame(t)`) |

## Project Structure

```text
.
├── LICENSE                        # MIT License
├── NOTICE                         # Third-party audio/lyrics copyright notice
├── LYRICS.txt                     # 86 authoritative lyric lines
├── index.html
├── package.json
├── vite.config.ts                 # Chunked production Vite 8 build
├── public/audio/
│   └── world-execute-me.mp3       # Mili track (excluded from MIT license; see NOTICE)
├── src/
│   ├── audio/                     # AudioPlayer + O(1) precomputed AudioBus
│   ├── core/                      # Film orchestrator, 4× MSAA HDR PostChain, math & overlay
│   ├── data/                      # Baked audio-features, GPT-2 attention, USDA eggplant, lycopene
│   ├── scenes/                    # 15 WebGL2 chapter modules (S01–S15) + DepthKit / MotionKit
│   ├── timeline/                  # Authoritative cues.json & vitest specs
│   └── tools/                     # In-browser SyncTool (?sync=1)
├── tools/                         # Data bakers, offline renderer, Playwright & layout checks
└── docs/                          # Architecture, verification, specs (docs/specs/PROMPT*.md) & contact sheets
```

## v2.0.0 Highlights

- **Visual & Climax Polish:**
  - Improved lyric & formula legibility via chapter-tuned elliptical scrims and refined keyword reveal ramps (`Film.ts`, `styles.css`).
  - Cleaner PCB-to-data handoff (`S01`), galaxy-to-title contrast (`S02`), Fraunhofer starburst balance and legible whiteout equations (`S04`), dark slate Sankey backdrop (`S07`), Chladni wide framing and 1-grain isolation highlight (`S08`), lifted Voronoi shard rig (`S09`), deeper crash-lattice atmospheric depth (`S11`), sculpted fork-tree density (`S12`), balanced 3×3 gallery spacing (`S14`), and terminal cursor prominence (`S15`).
- **Zero-Quality-Loss Performance Optimization:**
  - `PostChain`: removed dead aberration texture fetches inside `finalFragment` and bypassed the redundant full-screen transition blit when `mix >= 0.9999` while keeping 4× MSAA HDR targets and 4-level bloom untouched.
  - `AudioBus` / `AudioPlayer`: transposed & precomputed baked spectral bands/sub-band averages at initialization and replaced full 1024-bin FFT + per-frame `Math.pow` loops with lightweight time-domain `rms()`.
  - `Film`: parallelized feature + MP3 fetching with live `0–100%` staging progress, added `webglcontextlost` safety, and cached unchanged DOM styles (`progress`, `scanlines`, `chapterCard`, `lyricFilter`, `lyricHidden`).
  - Scene hotspots: immediately freed S08's `16 MB` one-shot GPGPU ping-pong targets after baking modes; gated off-screen `S05` transformer updates, hidden `S13` attention/network matrix uploads (`~265 KB/frame`), and early `S11` bitonic sort passes (`sortAmount <= 0.001`) when no sorting is active; added `.visible` culling for zero-opacity `S09` helpers and hoisted `S01` per-frame camera `Vector3` allocations.
  - Build hygiene: disabled `.js.map` emission and split vendor/data bundles (`three`, `katex`, `troika`, `data`), trimming `dist/` from `24 MB` to `16 MB`.

## Measured Performance (`v2.0.0`)

Measured on an **NVIDIA GeForce RTX 5060 Laptop GPU** (ANGLE/Vulkan, Headless Chromium 159, `1920×1080`, pixel ratio 1):

- **`npm run benchmark`** (90 continuous `requestAnimationFrame` frames per chapter after 8 warm-up frames; full table in [`docs/performance.json`](docs/performance.json)): all 15 chapters run at **60.0 fps** (`16.66–16.67 ms` mean frame interval, `16.8–16.9 ms` p95).
- **`npm run check:browser`**: **15/15** chapters rendered with `deterministic=true`, **0** errors, and GPU geometries/textures cleanly reclaimed on revisit (`80` geometries / `12` textures vs. `2436` / `190` warmed peak).
- **`npm run audit:layout`**: **0** overlapping or overflowing text/formula boxes across `1920×1080`, `1280×720`, and `960×540`.
- **`npm test` & `npm run verify:data`**: **25/25** unit tests and **24/24** data integrity checks passed.

## Offline Video Render

```bash
npm run build
npm run render -- --start 147.5 --end 151.5 --output render/execution
npm run render -- --output render/full --clean-frames
```

`tools/render.mjs` launches Playwright Chromium at `1920×1080`, steps `window.__renderFrame(t)` at `60 fps`, captures composited WebGL2 + DOM typography, and muxes audio with `ffmpeg` (uses ANGLE/Vulkan + `h264_nvenc` on Linux unless `SOFTWARE_GL=1` is set).

## Documentation & Provenance

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — module boundaries and runtime pipeline
- [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) — USDA FoodData Central FDC `169228` and literature-constrained lycopene curve provenance
- [`docs/GPT2_DATA.md`](docs/GPT2_DATA.md) — `openai-community/gpt2` small forward pass & causal matrix provenance
- [`docs/VERIFICATION.md`](docs/VERIFICATION.md) & [`docs/LAYOUT_AUDIT.md`](docs/LAYOUT_AUDIT.md) — verification suite and safe-zone layout methodology
- [`docs/specs/PROMPT.md`](docs/specs/PROMPT.md) & [`docs/specs/PROMPT.original.zh.md`](docs/specs/PROMPT.original.zh.md) — original creative specifications

## Known Limitations

- The 601-point lycopene spectrum (`src/data/lycopene-spectrum.json`) is a labeled literature-constrained reconstruction matching the published `444 / 472 / 503 nm` maxima rather than a laboratory spectrophotometer CSV.
- Vocal timing alignments in `src/timeline/cues.json` are model-assisted and include human-refinable intervals (`?sync=1`). S08 Lissajous ratios drive an authored just-intonation phrase rather than pitch-tracking the vocal melody.
- Viewports below `1200 px` wide hide minor secondary annotation notes in S06 to preserve diagram clarity while keeping all primary values and formulas visible.

## License & Copyright Notice

- All source code, shaders, build tooling, baked derived datasets (`gpt2-attention.json`, `eggplant-nutrients.json`, `lycopene-spectrum.json`, `audio-features.json`), and documentation in this repository are released under the [**MIT License**](LICENSE).
- **Exception:** `public/audio/world-execute-me.mp3` and `LYRICS.txt` remain the copyrighted property of **Mili** (*Miracle Milk*) and are **excluded** from the MIT License (see [NOTICE](NOTICE)).

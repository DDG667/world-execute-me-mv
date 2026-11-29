# Handoff — world.execute(me); film

Last updated: **2026-11-28**  
Current version: **1.5.6**  
Production entry: `dist/index.html` → `assets/index-CKvOqI9I.js`

This document is the starting point for another agent continuing work on the project. It covers the current state, architecture, invariants, verification workflow, known gaps, and the safest way to make changes.

---

## 1. What this project is

A real-time WebGL2 music film for Mili’s **world.execute(me);**:

- Duration: **211.94449 s**
- 15 chapters, **86** authoritative lyric lines, **459** beats, **115** downbeats, **129.851 BPM**
- Audio-clock master: all visuals are evaluated from absolute audio time `t`
- Stack: TypeScript, Vite, Three.js, KaTeX, Playwright, Vitest
- No runtime model/API dependency: GPT-2, USDA, lycopene and audio features are baked into `src/data/`
- Offline render path: Playwright + `window.__renderFrame(t)` + ffmpeg

The workspace is **not a git repository**. There is no commit history or `git diff` to recover from. Before large changes, create a backup or initialize a local repository.

---

## 2. Current status snapshot

| Item | Current state |
|---|---|
| Version | `1.5.6` (`package.json`, `package-lock.json`) |
| Build | `npm run build` passes |
| Tests | **25/25** (`npm test`) |
| Data checks | **24/24** (`npm run verify:data`) |
| Vulnerabilities | **0** (`npm audit --audit-level=high`) |
| Latest layout audit | Full v1.5.0 audit at 1920×1080, 1280×720 and 960×540: 0 overlaps / 0 overflow / 0 page errors |
| Latest targeted audits | S06→S07 15-frame set at 1920/1280/960: clean; S07 20-frame set at 1920/1280/960: clean |
| Dist bundle | `dist/assets/index-CKvOqI9I.js` |
| Packages | `world-execute-me-dist.zip`, `world-execute-me-source.zip` |
| Video render | Not performed for v1.5.5; production-build key frames inspected |
| Benchmark | v1.5.6: all chapters 60.0 fps mean, worst p95 16.9 ms; full pass min 59.4 fps / mean 60.1 / max 19.08 ms / 0 errors |

Do not assume the zips are current after a source change. Rebuild and rezip at the end of every pass.

---

## 3. Quick start

```bash
npm install
npm run dev                 # development server
# or
npm run build
npm run preview -- --port 4173
```

Then open the printed URL. The start screen pre-stages and compiles all 15 chapters before playback. Click the button to start audio.

Useful URL parameters:

| Parameter | Purpose |
|---|---|
| `?t=89.3` | start at an absolute time |
| `?scene=S07` | start at a chapter |
| `?render=1&t=0` | deterministic offline mode; exposes `window.__renderFrame(t)` |
| `?sync=1` | tap-to-sync cue refinement tool |

Useful globals in render mode:

- `window.__filmReady` — true after staging
- `window.__FILM__` — `Film` instance
- `window.__renderFrame(t)` — render one deterministic frame

---

## 4. Chapter map

| ID | Title | Start | End | Lyrics |
|---|---|---:|---:|---|
| S01 | BOOT | 0.000 | 11.120 | L1–6 |
| S02 | TITLE | 11.120 | 29.650 | L7–8 |
| S03 | DEFINITIONS | 29.650 | 44.320 | L9–16 |
| S04 | ELECTRICITY AND TIME | 44.320 | 59.220 | L17–24 |
| S05 | CHORUS 1 | 59.220 | 74.080 | L25–32 |
| S06 | EVERYTHING IS A POINT | 74.080 | 88.950 | L33–40 |
| S07 | SWAP | 88.950 | 103.400 | L41–48 |
| S08 | VIBRATION / ISOLATION | 103.400 | 118.340 | L49–58 |
| S09 | FRAGMENTS | 118.340 | 125.680 | L59–62 |
| S10 | ILLEGAL ARGUMENTS | 125.680 | 132.200 | L63–64 |
| S11 | CRASH | 132.200 | 147.981 | L65–65 |
| S12 | EXECUTION | 147.981 | 162.940 | L65–69 |
| S13 | DARK CHORUS | 162.940 | 177.710 | L70–77 |
| S14 | LOVE | 177.710 | 198.040 | L78–85 |
| S15 | SHUTDOWN | 198.040 | 211.944 | L86–86 |

`src/timeline/cues.json` is the single timing authority. `LYRICS.txt` is the authoritative text source. Do not retime or reword casually.

---

## 5. Repository map

```
src/
  main.ts                  entry point; creates Film
  styles.css               global overlay/lyric/HUD styles
  core/
    Film.ts                transport, section lifecycle, transitions, lyrics, UI
    PostChain.ts           HDR targets, transition modes, bloom, final grade
    BaseScene.ts           scene base, overlay helpers, texture ownership, disposal
    types.ts               Scene/SceneContext/SceneModule/Engine contracts
    overlay.ts             KaTeX/terminal/label DOM helpers
    math.ts                clamp/smooth helpers
  audio/
    AudioPlayer.ts         decoded audio, seek/pause/play, analyser
    AudioBus.ts            RMS/bands/onset/beat frame, baked features
  timeline/
    cues.json              sections, lyrics, keywords, beats, downbeats
    types.ts               cue/audio types
    cues.test.ts           timeline tests
  data/                    baked GPT-2/USDA/lycopene/audio data
  scenes/
    registry.ts            exact 15-chapter order
    S01…S15*.ts            chapter modules
    BaseScene.ts
    DepthKit.ts            shared depth/grid/orbit/holo-frame helpers
    MotionKit.ts           particles/HUD helpers
tools/                     bake/validate/render/capture/audit scripts
docs/                      architecture, shotlist, verification, evidence
dist/                      production build (not source-controlled by git)
public/audio/              served MP3
world-execute-me-*.zip     packaged production/source bundles
```

---

## 6. Runtime architecture

### Clock and audio

- `AudioBufferSourceNode.start(0, offset)` plus `AudioContext.currentTime` define transport time.
- Frame deltas never accumulate into position.
- Seeking recreates the source at a sample-accurate buffer offset.
- Baked 60 Hz/STFT features keep paused/offline frames deterministic; the live analyser supplements RMS during playback.
- `AudioBus.frame(t, playing)` returns `rms`, `bass`, `mid`, `treble`, `onset`, `beatPhase`, `bands`.

### Scene lifecycle

Every scene implements `Scene` from `src/core/types.ts`:

```ts
init(ctx): void | Promise<void>
resize(width, height): void
enter(t): void
update(t, ctx): void
exit(t): void
dispose(): void
```

- `init` builds geometry/materials/DOM once.
- `enter(t)` is called on chapter entry and on direct seeks.
- `update(t, ctx)` must be a pure function of absolute `t` plus deterministic inputs.
- `exit`/`dispose` release resources and remove overlay DOM.

`Film.stageAllScenes()` initializes all chapters and renders representative frames into a tiny target to compile shaders before playback.

### Section transitions

`Film.switchSection()` captures the outgoing WebGL frame into `PostChain.previous`, disposes the outgoing scene, reveals the pre-staged incoming scene, and blends via `PostChain.present()`.

Transition modes in `src/core/PostChain.ts`:

| Mode | Effect |
|---:|---|
| 0 | crossfade |
| 1 | radial reveal |
| 2 | diagonal wipe |
| 3 | horizontal slice wipe |
| 4 | blinds |
| 5 | singularity collapse → iris (S06→S07) |

`Film.ts` currently selects mode/duration via arrays and a small S07 special case. The S07 hand-off uses mode 5, 0.62 s, and a scene-overlay fade from 0.12–0.46 s.

### Post chain

WebGL2 → half-float HDR targets → transition composite → bright-pass → two-pass blur → final ACES/grain/vignette/scanline/chromatic aberration/streak shader. `QUALITY` in `Film.ts` supplies per-chapter settings; `scene.postOverride` can override.

### DOM overlays

- Each scene owns a `.scene-overlay` section element.
- `BaseScene.label()`, `equation()`, `terminal()` create positioned overlay elements.
- The lyric layer is moved into the active scene’s `.lyric-slot`.
- Safe zones: top ~6% for chapter tags; bottom ~8% for lyrics; formulas need dedicated bands.
- `.chapter-card` is a film-level overlay, separate from scene overlays.

---

## 7. Non-negotiable invariants

These are checked by tests, data validation, or prior audits. Do not change them without updating the corresponding checks and documentation.

### Timing and text

- `LYRICS.txt` and `cues.json` are authoritative.
- 15 contiguous sections ending at 211.94449 s.
- Four execution hits on each of L65–L67; one final hit on L86.
- Keyword intervals are approximate model-assisted alignment, not frame-perfect truth.

### Data

- GPT-2: 59 real BPE tokens, 15 real 59×59 attention matrices, 52,215 finite probabilities, future-token attention exactly 0.
- USDA eggplant: FDC 169228; 100 g Sankey mass closes exactly.
- Lycopene: 601-point reconstruction, local maxima 444/472/503 nm, 472 strongest.
- Do not fabricate missing values; generators must fail loudly.

### Exact math/state

- XOR: `0x46 ⊕ 0x4D = 0x0B`; bits 0/1/3 change.
- Clock: `φ12 = 2θ24`; 00/06/12/18/24 map to 12/6/12/6/12; 24 h continuity.
- Superellipse landmarks include `n = 2/3, 1, 2, 4, 8`; tube normals use `(dy, −dx)`.
- S14 Taubin heart: `(x² + 9/4·y² + z² − 1)³ − x²z³ − 9/80·y²z³ = 0`; camera entry `189.758476753 s`, interior `d ≤ −0.639174823`, exterior `d ≥ +0.1400000008`, escape crossing `192.077143697 s`.
- S15: 18 halvings, `N = 1` at `206.04 s`, blackout after `206.98 s`, 8 s reverse boot.
- S06 cat: both meshes opacity `1/√2`; probability bars remain exactly half.

### Determinism

- All animation must be a pure function of absolute `t` and fixed seeds.
- No `Math.random`, `setTimeout`, `setInterval`, `requestAnimationFrame` loops inside scenes (the sole bounded exception is S02’s SDF-readiness wait).
- No accumulated frame deltas, no transport-dependent simulation state.
- Backward seeks must reproduce the same state.

### Reduced motion

- Scenes use `ctx.reducedMotion` to freeze decorative motion and preserve cue states.
- Film-level transition shaders still animate; if this is a concern, address it consistently rather than per-scene.

### Disposal

- `BaseScene` disposes owned meshes/materials/textures and removes its overlay.
- Custom resources must use `addDisposer()` or be covered by scene traversal.
- Do not leak DOM nodes, render targets, textures, or event listeners.

---

## 8. Recent changes (context for the next agent)

### v1.4.1 — HUD visibility pass

- S5 first-half HUD compacted: one active token row, narrow left opening panel, smaller right head deck.
- S13 death panel moved lower-left; gravitational rail became a thin top strip.
- S14 added the nine-heart index, Fourier phase/amplitude array, signed-field legend, heartbeat rings and interior detail.
- Layout audits at 1920/1280/960 were clean.

### v1.4.2 — S07 internal hand-off and role-switch smoothing

Root cause of the hard S07 stage changes: the mask fragment hook expected `void main {` but generated shaders use `void main() {`, so stage masks never activated. Both stages stayed fully visible during every hand-off.

Fixes in `src/scenes/S07Swap.ts`:

- Corrected fragment-mask regex.
- One shared axis/edge per hand-off; incoming keeps the low side, outgoing the high side (`uStageMaskInvert`).
- Screen-space dissolve feather (~16 px), no DOM text clipping.
- 1.04 s transitions, quintic easing, reduced stage travel, slower camera look blend.
- Blade aligned to the mask line; radial iris for braid→trance; gentler state-card fade.
- F/M identity faces moved outside the card bevel (front `z=0.035`, back `z=−0.125`) so they no longer vanish during the half-turn.
- Identity/clock accent colors blend; S/M token faces scale through the crossing instead of swapping opacity in one frame.

### v1.4.3 — S06→S07 singularity hand-off

The old S07 entry used the generic 0.42 s slice wipe (mode 3), interleaving S06’s 3D proof board with S07’s red stage. S06’s DOM overlay was already removed at the cut, so the outgoing frame was a textless board; S07’s text appeared immediately on top.

Fixes:

- Added `PostChain` **mode 5**: S06 proof board scales to a central point with soft edges; a small gold singularity glow bridges the midpoint; S07 iris-opens through a 24-segment cyan aperture ring.
- S07 transition duration **0.62 s**.
- S07 scene overlay and lyric fade in from **0.12–0.46 s** so the new text arrives with the expanding stage.
- Chapter card still enters at the cut.
- Other chapter transitions unchanged.

### v1.5.6 — exact bottom tangency, dense PCBs, spherical mode globe and fast halos

- **S03 circumference:** the horizontal 2πr strip now leaves the **bottom vertex** of the circle (not the right vertex), exactly on the torus outer edge; rule, strip, ticks, labels, tracer and end-halo share that horizontal tangent. Circle/rule share the same projected plane and the circle renders above the line at contact.
- **S01 PCB:** 22 → **46 routes** in four-way mirror orbits; traces thinned to 0.009 core/0.020 glow, vias/pads scaled down; copper now covers left/right thirds, outer edges, corners and internal fanout instead of one central X. 0 pairwise crossings, 45°-only, deterministic, 6 PCB tests.
- **S15 PCB:** 22 → **46 routes** (22 four-sided BGA fan, 8 outer top/bottom buses, 8 side-edge buses, 8 mid-board interconnects), 140 segments, thin 0.009/0.020 copper, mirrored endpoints, 4-layer conflict coloring; 2–5 segments per route.
- **S15 halos:** dissolve halos now contract to the solid centre within ~0.38 s and fade out by ~0.5–0.65 s; no ring outlives its solid/particles. 202.2 s is clear; particles remain in place before fading.
- **S08 115 s:** planar Chladni/tension curves are wider/brighter with a single highlighted nodal ribbon; the 3D figure is now a **wireframe mode globe** (spherical, same m,n field wrapped over latitude/longitude, cyan/gold sign split, bright zero contours, armature) instead of a flat manifold. On each mode change, a short-lived outward echo shell scales 1.01→1.32 and fades in 0.36 s. Grain field remains absent; 117.6 s exactly one grain.
- **S04:** no net alignment change this turn; the earlier near-frontal rectifier + quadrupole rings remain. User's “line and circle” clarification was applied to S03.
- **Verification:** build; 25/25 tests; 24/24 data; layout **0/0/0** at 1920/1280/960; browser 15/15 deterministic, 0 errors; benchmark all 15 chapters 60.0 fps mean, worst p95 16.9 ms; full pass 211.94449 s, 15/15, **59.4 fps minimum**, 60.1 fps mean, **19.08 ms maximum**, 0 errors/warnings.
- No video exported.

### v1.5.5 — geometry, gravitational ripples, PCB symmetry and dissolve

- **S03 circumference:** the 2πr strip now unrolls **horizontally to the right** from the circle’s rightmost tangent point, with horizontal ticks, 0/π/2π labels, tracer and endpoint; the camera fits and pans the full strip at 16:9 and 4:3.
- **S04:** rectifier stage yaw reduced to a near-frontal 0.27 rad; all inspiral/echo/ringdown GW wavefronts replaced by closed concentric m=2 quadrupole rings; the remnant disk’s m=3 spiral arms replaced by m=2 radial ripples. No pinwheel/three-blade remains.
- **S05:** 62 s QKV/attention detail HUD (8×8 block, dimensions, derived component bars, causal formula/√d_k, 3D Q/K/V triad); 68–72.7 s camera high-frequency shake and lateral kicks reduced to 2–18% while the large flight path remains.
- **S07:** role swap rebuilt as a readable mirrored slot exchange with depth arcs, never edge-on; paired role trails/arcs/tethers/landing rings; HUD moved clear of the bit register/lyric.
- **S08:** 109–113 s tension pass with a displaced stress-ridge sheet, chromatic nodal caustics, tension rings/ticks/compass, a low push-in camera and tension readout. Grain/dust/glints remain absent; isolation still has exactly one grain.
- **S12:** removed the full ghost/tile crossfade and gated the fork lens pulse; expansions now use per-cell arrival/edge scan only. Added bevels, coordinates, gutters/vias, PCB hairlines and detailed lineage guides.
- **S14:** inspection light glides between exhibits over 0.32 s with a short raking sweep; no one-frame key-light jump.
- **S15:** solids dissolve **in place** with per-solid 168-point surface particle clouds (outward/upward, no gravity) and two contracting halos; geometry stays at its origin. PCB endpoints/routing rebuilt into exact mirror partners with deterministic 45° fan-out.
- **S01:** PCB rebuilt as 11 mirror-paired 45° routes with a symmetric two-fan layout, paired vias/pads and zero pairwise crossings.
- **Verification:** build; 22/22 tests; 24/24 data; layout **0/0/0** at 1920/1280/960; browser 15/15 deterministic, 0 errors; benchmark all 15 chapters 60.0 fps mean, worst p95 17.1 ms; full pass 211.94449 s, 15/15, **59.5 fps minimum**, 60.0 fps mean, **17.85 ms maximum**, 0 errors/warnings.
- No video exported.

### v1.5.4 — timing, physics, tangent geometry and scene curation

- S04 flashing removed/suppressed; inspiral phase accelerated; three-blade shock replaced by two-arm m=2 GW spiral ripples; one intentional merger flash.
- S03 circumference tangent geometry, focus→pullback camera, label separation.
- S05 first-half camera calmed, city half wilder, traversal ~0.20 s earlier.
- S06 eggplant/inset clipping clearance, source/callout separation.
- S07 more substructures/camera setups; S08 sand/dust fade + curve-tension second half; S12 on-cue tile expansion + countdown visual lead; S13 eight-shot fall camera; S14 curated polish; S15 flat PCB.
- Verification: layout 0/0/0, 15/15 deterministic, benchmark all 60.0 fps, full pass 56.8 fps min / 19.46 ms max / 0 errors.

### v1.5.3 — scene richness, faster chorus, S06 clearance, flat shutdown

- S02 final title drift; S03 paper/rail construction upgrade; S05 faster/climax pass; S06 post-“give” visible Sankey growth + clipping clearance; S07 richer stages; S08 isolation close; S14 richer gallery/Fourier/Taubin/interior/finale; S15 flat front-on PCB camera.
- Layout 0/0/0 at three resolutions; 15/15 deterministic browser check; full pass 211.94449 s, 59.4 fps minimum, 60.1 fps mean, 18.06 ms maximum, 0 errors.
- No video export.

### v1.5.2 — precision sync, drums and final PCB camera

- Top-right `T+ seconds` elapsed-time readout (live + render), placed above scene headers.
- S06 right-side Sankey reveal delayed to L34's “give” (≈76.48 s), compressed to complete around NUTRIENTS.
- S12 EIN–LIU line and six keywords moved −0.10 s; EXECUTION untouched.
- Lyric entry snap shortened to 0.035 s.
- S05 beat/onset camera lunges, bank/roll, FOV punches and city-window pulses.
- S15 PCB camera redesigned (high arc → low copper tracking → rise → core close-up).
- Full verification repeated: 0/0/0 layout, 60 fps benchmark, 56.5 fps full-pass minimum, 0 errors.

### v1.5.1 — rhythm and climax restoration

- Added a beat/downbeat/keyword rhythm director in `Film.ts`: short zoom/roll/exposure/aberration/bloom punches, first-beat chapter impacts and reduced continuous sway.
- Restored beat-scale cuts: S06 .12 s, S09 .30 s, S11 .20 s, S12 .16 s, S15 .30 s; most other transitions .34–.55 s; incoming text fades shortened to .04–.20 s (S07 .34 s).
- Retuned `CAMERA_ENERGY` for climax weighting (S11/S12 highest, S13/S14/S15 restrained).
- Re-verified layout (0/0/0 at three resolutions), 60 fps benchmark, full pass 56.6 fps minimum / 0 errors, deterministic chapter hashes.

### v1.5.0 — cinematic image, camera and typography pass

- **Post chain:** 4× MSAA HDR targets, four-scale bloom with halation and anamorphic streak, per-chapter lift/gain/saturation/contrast/tint grade interpolated across transitions, corrected grain/dither order, fracture/push-in transition modes, and a deterministic post-space virtual camera (sway, roll, bass/beat zoom, cut/lyric flash, reduced-motion gated).
- **Film/UI:** per-chapter transition map with mid-seek cuts, generic overlay fades, grade interpolation, kinetic lyric markup with keyword glow/progress, compact top-edge chapter slate replacing the duplicated side index, translucent start screen with staging progress, and per-frame resize removal.
- **Scenes:** S01 PCB/matrix/solids/camera rework; S02 title evolution with safer framing; S03 hero point/extrusion/camera; S04 uncropped plates, field prelude, starburst/blackout, held B.C., Vogel tilt; S05 context rig and dark atmospheric city/portal; S06 aspect-correct Sankey bundles/handoff/camera; S07 lit stage/haze/crisp moiré/superellipse; S08 granular sand/dust/camera; S09 HUD restack, 3D fracture and final failed-erase; S10 dashboard declutter/3D focal/camera/context fill; S11 windowed sort, depth fog, staged sort and readable NaN; S12 corrected atlas crop/scissor, capped tile wall, camera cuts, held energy and visible kill; S13 boot staging, fall montage, halo LOD, 3D attention; S14 blank-plate gate, matte gallery, Taubin relight, interior detail and finale; S15 three-shot camera, execution close-up/flash, board ghost, smooth blackout and terminal cursor.
- **Verification:** build, 20/20 tests, 24/24 data checks, 0/0/0 layout audit at three resolutions, 60 fps chapter benchmark, 211.94449 s full pass at 56.6 fps minimum with 0 errors/warnings, deterministic canvas hashes on all chapters.
- **Not performed:** offline video render, per request. The audio-clock/keyword timing and baked datasets are unchanged.

### Verification evidence

- `docs/VERIFICATION.md` — v1.4.1/v1.4.2/v1.4.3 gates and scene-specific checks.
- `docs/LAYOUT_AUDIT.md` — audit method and per-version results.
- `docs/FEEDBACK_REVISION.md` — chronological feedback passes (tenth/eleventh cover S07).
- `docs/ENHANCEMENTS.md` — visual additions (tenth/eleventh cover S07).

---

## 9. Verification workflow

Run these after any source change:

```bash
npm run build
npm test
npm run verify:data
npm audit --audit-level=high
```

Then start a preview server and run layout audits:

```bash
# terminal 1
npm run preview -- --port 4173

# terminal 2
FILM_URL=http://127.0.0.1:4173 npm run audit:layout
FILM_URL=http://127.0.0.1:4173 npm run audit:layout -- --scene S07
FILM_URL=http://127.0.0.1:4173 npm run audit:layout -- --times 88.9,89.3,89.5
FILM_URL=http://127.0.0.1:4173 npm run audit:layout -- --width 960 --height 540 --json /tmp/layout.json
```

Audit options: `--scene`, `--times`, `--fractions`, `--width`, `--height`, `--ratio`, `--area`, `--json`, `--url`; `FILM_URL` overrides the URL.

### Known audit-tool gaps

1. **Zero coverage can pass.** `--scene S99` can produce no samples and still exit 0; an invalid `--times` list silently falls back to a full section scan instead of rejecting the request. Validate the resolved scene/time list before rendering.
2. **Selectors omit custom HUDs.** The audit covers `.equation`, `.data-label`, `.terminal`, `.chapter-card`, `.lyric-layer`, `[class*="formula"]`, but not all of `.s05-*`, `.s13-*`, `.s14-gallery-index`, `.s14-fourier-rosette`, etc. Add a generic text-leaf collector under `.scene-overlay` or explicit selectors.
3. **Transition blade/iris/state-card are not measured.** Inspect those visually at 960/1280/1920.
4. **Zero-coverage on invalid input** is a tool bug, not evidence that the film is clean.

### Visual capture

Use Playwright against the preview server. Minimal template:

```js
import { chromium } from '@playwright/test';

const browser = await chromium.launch({
  headless: true,
  args: [
    '--autoplay-policy=no-user-gesture-required',
    '--disable-dev-shm-usage',
    '--use-gl=angle', '--use-angle=vulkan',
    '--ignore-gpu-blocklist', '--enable-features=Vulkan',
  ],
});
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
await page.goto('http://127.0.0.1:4173/?render=1&t=0', { waitUntil: 'domcontentloaded', timeout: 120000 });
await page.waitForFunction(() => window.__filmReady === true, undefined, { timeout: 120000 });
for (const t of [89.0, 89.15, 89.3, 89.5]) {
  await page.evaluate(time => window.__renderFrame(time), t);
  await page.waitForTimeout(70);
  await page.screenshot({ path: `/tmp/s6s7-${t}.jpg`, quality: 90 });
}
await browser.close();
```

If no GPU is available, set `SOFTWARE_GL=1` for the audit/browser tools.

### Packaging

After the final build:

```bash
rm -f world-execute-me-dist.zip world-execute-me-source.zip
zip -r -q world-execute-me-dist.zip dist
zip -r -q world-execute-me-source.zip \
  .gitignore index.html LYRICS.txt package.json package-lock.json \
  PROMPT.md PROMPT.original.zh.md README.md public src tools docs \
  tsconfig.json vite.config.ts -x 'docs/screenshots/*'
unzip -t world-execute-me-dist.zip
unzip -t world-execute-me-source.zip
```

The source zip intentionally excludes `node_modules`, `dist`, `docs/screenshots`, the root MP3, `PROMPT.zip`, `render/` and the zips themselves.

---

## 10. How to make a change

1. **Read first:** `docs/ARCHITECTURE.md`, `docs/VERIFICATION.md`, `docs/LAYOUT_AUDIT.md`, the relevant scene file, and `docs/FEEDBACK_REVISION.md` for prior attempts.
2. **Identify the authority:** timing/text → `cues.json` + `LYRICS.txt`; data → `src/data` + generators; formulas → scene source + `VERIFICATION.md`.
3. **Preserve `t`-determinism:** use absolute time and fixed seeds; avoid CSS transitions on scene elements (they depend on wall-clock history).
4. **Check reduced motion and disposal** while editing.
5. **Build and test** before visual review.
6. **Audit** at 1920×1080, 1280×720 and 960×540; use explicit `--times` for transitions.
7. **Inspect key frames** at the exact transition/impact times; do not rely on the text audit for 3D or custom HUD elements.
8. **Update docs** (`VERIFICATION.md`, `LAYOUT_AUDIT.md`, `FEEDBACK_REVISION.md`, `ENHANCEMENTS.md`) and bump the version.
9. **Rebuild dist and zips**, then verify `dist/index.html` points at the new asset and both zips pass `unzip -t`.

### Version bump checklist

- `package.json` `version`
- `package-lock.json` root/package versions
- `docs/VERIFICATION.md` gate entry
- `docs/LAYOUT_AUDIT.md` result entry
- `docs/FEEDBACK_REVISION.md` / `docs/ENHANCEMENTS.md` pass entry
- Rebuild `dist/`
- Rebuild both zips

---

## 11. Known gaps / suggested next work

Priority order is a suggestion, not a requirement.

1. **Fix `tools/audit_layout.mjs` zero-coverage behavior.** Unknown scene, invalid time list, and empty fraction list should exit non-zero and print the resolved sample list.
2. **Extend audit selectors.** Collect visible text leaves under `.scene-overlay` generically, or add explicit selectors for S05/S13/S14 custom HUDs and transition overlays.
3. **Decide S5 compact token deck behavior.** `.s05-token-deck.is-opening .s05-token-row:not(.is-active-line){display:none}` hides three of four rows. If intentional, document it; if not, replace with a compact multi-line summary.
4. **Strengthen S14 interior fragment containment.** `buildInteriorFragments()` checks vertices, not the line segments between them; sample segment midpoints/edges if strict containment is required.
5. **Add a transition regression suite.** Capture 960/1280/1920 frames for S06→S07 (88.9–89.6) and S07 internal hand-offs (93.3–94.5, 95.3–96.4, 99.3–100.4).
6. **Optional video render.** No full video was rendered for v1.5.0, per request. Use `npm run render -- --output render/full` on an NVIDIA host if a deliverable video is needed.

Resolved in v1.5.0: the transition configuration is now a per-chapter map, reduced-motion playback uses a plain crossfade with glitch disabled, and the latest build has been benchmarked and full-pass tested (see `docs/performance.json` and `docs/fullpass.json`).

---

## 12. Troubleshooting

| Symptom | Check |
|---|---|
| `__filmReady` never true | Console errors; shader compile failure; missing audio/data; staging timeout |
| Audit exits 0 with no frames | Known tool bug; pass a valid `--scene`/`--times` and confirm the printed frames |
| Audit cannot connect | Start `npm run preview -- --port 4173`; set `FILM_URL` |
| Transition looks frozen in render mode | `switchSection` is async; render a few frames after the boundary or use a time just after the cut |
| Colors/overlays differ between runs | Check for wall-clock CSS transitions, accumulated state, or `Math.random` |
| Dist looks stale | Rebuild; confirm `dist/index.html` asset hash matches `dist/assets/index-*.js` |
| Source zip is huge | Exclude `docs/screenshots`, `node_modules`, `dist`, root MP3, `PROMPT.zip`, `render/` |
| GPU not available | Set `SOFTWARE_GL=1`; expect slow staging/capture |

---

## 13. Key files for common tasks

| Task | Start here |
|---|---|
| Global transport/lyrics/transitions | `src/core/Film.ts` |
| Transition shader/modes | `src/core/PostChain.ts` |
| Scene contract/helpers | `src/core/types.ts`, `src/scenes/BaseScene.ts` |
| Timing/lyrics | `src/timeline/cues.json`, `LYRICS.txt` |
| GPT-2/USDA/lycopene data | `src/data/`, `docs/DATA_SOURCES.md`, `docs/GPT2_DATA.md` |
| Visual edit | `docs/SHOTLIST.md`, `docs/ENHANCEMENTS.md`, scene modules |
| S07 internal transitions | `src/scenes/S07Swap.ts` |
| S06→S07 hand-off | `src/core/Film.ts` + mode 5 in `src/core/PostChain.ts` |
| Layout audit | `tools/audit_layout.mjs`, `docs/LAYOUT_AUDIT.md` |
| Verification evidence | `docs/VERIFICATION.md` |
| Offline video | `tools/render.mjs`, README “Offline render” |

---

## 14. Final note

The project’s value is in the combination of real data, exact formulas, deterministic timing and a dense visual language. The safest improvements are local, measurable and accompanied by a targeted audit plus key-frame inspection. Avoid broad “cleanup” of cue timings, data values or scene math unless the corresponding validator and documentation are updated in the same pass.

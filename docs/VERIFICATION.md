# Verification

This file separates executable checks, source inspection, and measurements. A check is not marked complete merely because a visual exists.

## Automated mathematical checks

Run `npm test` and `npm run verify:data`. The deterministic-generator, He-normal convergence, IEEE-754, ASCII XOR, fork-count, shutdown-count, Bessel-zero, beat-period, crash-gap, S01 PCB routing, and S15 production-routing tests pass (25 tests).

| Required item | Required value | Verification |
|---|---|---|
| Platonic-solid V/E/F | (4,6,4) (8,12,6) (6,12,8) (20,30,12) (12,30,20); all V−E+F=2 | S01 live counters + source check |
| He initialization | N(0, 2/n_in), std √(2/n_in) | seeded Box–Muller convergence test + histogram |
| float64 at 2⁵³ | spacing 2; `2**53 + 1 === 2**53` true | unit test + live S03 evaluation |
| Vogel spiral | r=c√n, θ=n·137.508° | direct S04 shader/geometry formula |
| Inspiral | a∝(tc−t)^(1/4); f∝(tc−t)^(−3/8) | direct S04 formula |
| Aperture | 6 blades → 6-point star | hexagonal aperture / six diffraction spikes |
| Lycopene peaks | 444 / 472 / 503 nm, 472 strongest | data validator local maxima |
| F→M | 0x46 XOR 0x4D = 0x0B, popcount 3 | unit test + S07 live bits |
| j₄,₅ | ≈20.8269 | Bessel-series/root check + S08 label |
| GPT-2 | real BPE, n_ctx=1024, real GPT-2 small attention | forward-pass validator + provenance |
| Fork bomb | 12 doublings → 4096 | unit test + S12 PID counter |
| Shutdown | 262144=2¹⁸ →1 in 18 halvings | unit test + S15 counter |
| Taubin heart | (x²+9/4·y²+z²−1)³−x²z³−9/80·y²z³=0 | direct S14 SDF |

## Scene-specific checks

- S01: 22 copper routes verified as 45°; exact V/E/F sets `(4,6,4) (8,12,6) (6,12,8) (20,30,12) (12,30,20)`; all Euler values 2. The 262,144-sample He histogram has mean `0.000054` and std `0.062520` versus target `√(2/512)=0.0625`.
- S04: dielectric growth uses a seeded potential lattice; rectifier uses the periodic steady-state RC solution; aperture shader evaluates the hexagonal Fourier amplitude; inspiral uses exponents `1/4` and `−3/8` directly.
- S06: Sankey is validated against `balanceExact` and link totals before construction; CIE 1931 analytic color-matching functions drive wavelength colors; both cat meshes use opacity `1/√2`.
- S07: exact bytes `0x46 XOR 0x4D = 0x0B`; bit positions 0/1/3; clock maps `φ12=2θ24 (mod 2π)`; superellipse landmarks include `n=2/3,1,2,4,8`.
- S09: 24 Voronoi cells exactly cover the clipped object boundary; all 54 graph nodes are reachable; every Dijkstra parent satisfies its weighted-distance equation. Headless 1080p phase renders and seek hashes were reviewed.
- S10: all five probes are executed and caught; backward seeks clear captured-error memoization before replay; context counter exceeds 1024 and displays real BPE IDs/strings from the committed dataset.
- S14: nine equations are drawn from their formulas (marching squares for implicit curves); DFT uses 256 samples and the parametric heart’s exact `|k|≤4` harmonics; Taubin SDF and analytic gradient use `9/4` and `9/80` coefficients.

## Timeline and data checks

- 86 lyric strings compared byte-for-byte with `LYRICS.txt`.
- 15 contiguous chapter boundaries ending at 211.94449 seconds.
- Ordered beats/downbeats and keyword intervals; 129.851 BPM / 0.461992 s beat period; 459 beats and 115 inferred downbeats. Downbeat bar phase assumes 4/4 and is low confidence.
- Vocal timing is approximate model-assisted alignment (20 ms CTC grid; typical perceptual uncertainty 50–150 ms; 15 low-confidence lines). The ≤17 ms acceptance threshold is not claimed as verified; manual refinement tooling is included.
- S11 now begins exactly at L64 release (132.200 s) and ends at L65 onset (147.981 s), filling the entire measured 15.781 s gap.
- Four separate execution hits on each of L65–L67; one final hit on L86.
- Audio feature clocks aligned and finite.
- GPT-2: 59 real BPE tokens decode exactly to L25–L32; 15 real 59×59 matrices / 52,215 weights; range [0,1]; future attention exactly zero; maximum row-sum error 2.38×10⁻⁷; pinned checkpoint and safetensors SHA-256 recorded. Independently rechecked from committed JSON.
- USDA FDC 169228: 26 selected values retain IDs/units/provenance; Sankey 92.30 water + 0.98 protein + 0.18 lipid + 0.66 ash + 5.88 carbohydrate + 0.00 remainder = 100.00 g exactly.
- Lycopene: 601 points; exact local maxima 444/472/503 nm; 472 nm strongest. **Reconstruction, not measurement**; source constraints and illustrative assumptions are disclosed in README and `docs/DATA_SOURCES.md`.

## S02 GPGPU checks

- 262,144 points rendered from a 512² GPUComputationRenderer position texture.
- Position shader is a pure function of seeded orbit, assembly, and absolute local time; seeking does not depend on the previous ping-pong state.
- Headless WebGL2 compiled the compute, particle, lattice, and title programs without application errors.

## S08 GPGPU checks

- Exactly 1,000,000 GPU points before isolation; one point / one draw call / zero triangles at isolation.
- Eight modal targets, each generated by twelve 1024² ping-pong Newton steps from one seeded texture.
- Isolated frame disables grain, vignette, scanline and chromatic aberration.
- Headless WebGL2 compiled every shader without application errors; dispose returned geometry count to zero and texture count to the renderer's single internal default.
- Software-rendered initialization took about 13 s in the test environment; this is not represented as target-GPU performance.

## Aesthetic-enhancement validation

- All 15 scene modules received independent deterministic motion/detail passes; each passed a targeted strict TypeScript check.
- Feedback revisions completed for S01–S09 and S13–S15: S01 automated 22-route bounds/45° tests; S03 dark palette/LIMITATIONS; S04 AC/DC wrap fix/merger; S05 opening; S06 motion; S07 switches/semantics; S08 occlusion/ejection; S09 right-side graph; S13 boot/camera; S14 dark palette/field-safe camera; S15 final 198.04–211.94 s timeline.
- Shared MotionKit, chapter cards, transition modes and post-processing upgrades are included in the successful full production build.
- Static hygiene scan found no `Math.random`, timers, animation-frame loops, console calls, TODOs or placeholders in scene code. The sole `requestAnimationFrame` is S02's bounded SDF-readiness wait, not transport animation.
- Added particle/HUD/instanced resources are explicitly disposed or covered by existing scene/world traversal disposal.
- No screenshot, browser benchmark or video render was performed for the enhancement/feedback passes, as requested.
- S14 CPU field sanity: one intentional camera-entry crossing at 189.758476753 s hidden by full blackout (189.678476753–189.838476753 s); visible exterior d≥+0.1400000008; anchored interior d≤−0.639174823; near/ray clearance 0.045; four chamber ribs use 168 segments with minimum d=−0.191424352 and camera clearance 0.40693; point escape 190.775147–195.72 s crosses F=0 once at 192.077143697 s; aftermath holds through 198.04 s.
- S15: final reverse boot 198.04–206.04 s (8 s); histogram/readable hold 1.20 s, five solids across a 2.96 s phase, 22 trace retractions and four PCB layers complete by 205.56 s, 18th halving exactly at 206.04 s, settled beat at 206.28 s; blackout after 206.98 s; cursor through 211.94449 s.
- S15 routing regression: all 22 production routes reach their exact endpoints (error 0), use 150 ±45° segments, remain inside the rounded board with 0.36 clearance, avoid the central core, replay deterministically and match S01's per-route segment distribution; every intersecting pair is conflict-coloured into at most four deterministic layers. All traces render on the top copper plane at world `z=0.025` with ≤`0.0027` z stagger, and trace/via/pad/head/afterimage meshes sit outside the collapsing top-layer group.
- S05 first-half checks: dataset validation rejects non-finite/out-of-range/future attention; entropy/top-1/mass are computed from the stored rows; the reward optimum is solved from `3e^-3u − 0.40u = 0`; reward, KL and net readouts share the same analytic functions.
- Third spatial pass: all S01–S15 include scene-specific 3D geometry/camera/depth systems; shared `DepthKit` supplies orbital rigs, holographic frames and perspective grids where used.
- Fourth content pass: S06 adds USDA-linked microstructure/molecular/photon content and a spatial proof board; S07 adds provenance/winding/role/memory detail; S08 adds modal/standing-wave/departure readouts; S13 adds forward pulses and layer/attention/reward instrumentation; S14 adds accession plaques, DFT ledger/transfer and interior strata; S15 adds power telemetry/rails and the execution-core settle.
- S14 independent CPU recheck: camera sampling reproduces one fully black entry crossing and the exterior/interior margins above; the real 256-bin DFT retains exactly k=−4…−1,1…4 with maximum error 9.155e−16; the restrained escape crosses F=0 once at 192.077143697 s with residual 3.88e−17; only trail segments passing frustum, shell-crossing and forward-aperture checks are drawn.
- S03 math/motion audit: tangent lines and plane normals include `dz/dθ = 0.17 cos(2θ)`; the ε/N witness uses `N=ceil(1/(2ε))` and the rejected `N−1` term lies outside the band; float64 probes evaluate actual JavaScript `2**53 + k` storage/equality/loss; line endpoints remain visible after stroke reveal.
- S04 formula audit: the periodic half-wave RC solution satisfies `τV′+V=|sin|` and `V(0)=V(π)`; its displayed derivative is `(sin−V)/τ`; the aperture retains the exact six-edge Fourier integral; Vogel uses `r=c√n`, `θ=n·137.508°`; inspiral separation/frequency retain exponents `1/4` and `−3/8`, with strain amplitude proportional to `1/a`.
- S06 motion/data audit: USDA values and lycopene peaks remain data-driven; photon impacts, bond excitation and scan highlights are pure-time; probability amplitudes retain `|1/√2|²=1/2`; proof rails/scope/QED are cue-driven; new transport/impact buffers are reused and cleared on disposal.
- S06 cat audit: the Bloch vector stays fixed at `(1,0,0)`, both probability bars remain exactly half, relative phase/chamber/body motion are pure-time and reduced-motion freezes decorative motion while preserving cue states; all new face/chamber resources are under scene-graph disposal.
- S08 count/isolation audit: the GPU geometry still declares exactly 1,000,000 instances before isolation and one at isolation; the six retained counts are 800,000/640,000/512,000/409,600/327,680/262,144; all plate/membrane/Lissajous/depth/overlay decorations hide at isolation; modal texture swaps are state-keyed for backward seeks.
- S09 graph/RAM audit: 24 Voronoi cells, 54 nodes, 77 edges and 51 Dijkstra tree edges; independent Bellman–Ford comparison reports zero distance error; live/free RAM remains 39/25 KiB with contiguous compacted ranges; new traffic/graph/crack/radar resources are disposed.
- S07 state/math audit: XOR commits only bits 0/1/3 (`46→47→45→4D`) and identity cards use opposite F/M faces through a half-turn; 00:00/12:00/24:00 share the 12 o’clock direction with `φ12=2θ24` and continuous winding; σ₁ switches glyphs/end roles at the crossing; moiré probe/shader phases agree; superellipse identity error is below 7e−16 and reduced-motion keyframes are discrete.
- S07 hand-off audit: the fragment mask hook now matches the generated `void main() {`; each hand-off uses one shared axis/edge with complementary incoming/outgoing sides, a `uStageMaskInvert` uniform and a screen-space dissolve band. Transitions run 1.04 s with quintic easing; the blade and iris ring are positioned on the same boundary; the F/M face planes sit outside the card bevel (front `z=0.035`, back `z=−0.125`); AM/PM head/ghost colours and S/M token faces blend rather than snapping.
- 2026-11-26 / v1.2.1 final gate: production TypeScript/Vite build passed; 16/16 tests passed; all lyric/timeline/GPT-2/USDA/lycopene data checks passed; `npm audit` reported 0 vulnerabilities; scene hygiene scan found no TODO/placeholders/`Math.random`/timers/console calls. No screenshot, benchmark or video render was performed for this pass.
- 2026-11-26 / v1.3.0 motion-and-correctness gate: production TypeScript/Vite build passed; 19/19 tests passed; all lyric/timeline/GPT-2/USDA/lycopene data checks passed; `npm audit` reported 0 vulnerabilities; scene hygiene scan found no TODO/placeholders/`Math.random`/timers/console calls. No screenshot, benchmark or video render was performed for this pass.
- 2026-11-26 / v1.3.1 performance-and-clarity gate: production TypeScript/Vite build passed; 19/19 tests passed; all lyric/timeline/GPT-2/USDA/lycopene data checks passed; `npm audit` reported 0 vulnerabilities; S06/S07/S14 targeted strict checks and CPU math/field sanity passed; scene hygiene scan remained clean. No screenshot, benchmark or video render was performed.
- 2026-11-26 / v1.3.2 correctness gate: production TypeScript/Vite build passed; 20/20 tests passed (including the new S15 150-segment density regression); all lyric/timeline/GPT-2/USDA/lycopene data checks passed; `npm audit` reported 0 vulnerabilities; S03/S07/S15 targeted strict checks passed; scene hygiene scan found no TODO/placeholders/`Math.random`/timers/console calls. No screenshot, benchmark or video render was performed.
- S03 independent CPU math: 81/81 tangents clip with zero line/box endpoint error and minimum length 1.527; the corrected 3D tangent-plane basis has maximum `T·N` and cross-term error 5.55×10⁻¹⁷ and unit bitangent length 1−4.4×10⁻¹⁶; the radius label is the centre/point midpoint to 2.22×10⁻¹⁶; every `N=ceil(1/(2ε))` witness satisfies `|a_N−1|=ε` while `a_{N−1}` remains outside; float64 odd-request mapping is `+1→0, +3→4, +5→4, +7→8, +9→8`.
- S07 independent checks: dial angles map 00/06/12/18/24 to 12/6/12/6/12 and 04:39 into the 4–5 sector; all 1,280 superellipse tube faces agree with the outward implicit normal; projected bit-label centres align with their cells to ≈7.1×10⁻¹⁵ at 16:9, 4:3 and 2.39:1.
- S15 routing and visibility: 22 routes, 150 segments, 172 points, 4–9 segments per route, zero endpoint error, all segments ±45°, all inside the rounded board and outside the core; all traces render on the top copper plane at world `z=0.025` with ≤`0.0027` conflict-layer stagger; trace/via/pad/head/afterimage meshes are outside the collapsing top-layer group, so every one of the 22 retractions remains visible until its own head reaches the start and the board hides at `205.56 s`.
- 2026-11-27 / v1.4.0 visual-density gate: production TypeScript/Vite build passed; 20/20 tests passed; all 24 data checks passed; `npm audit` reported 0 vulnerabilities; scene hygiene scan found no console logging calls, timers, TODOs or placeholders (the bounded S02 SDF-readiness `requestAnimationFrame` remains; S10's `console` identifiers are scene objects, not logging).
- Full text-layout audit with `tools/audit_layout.mjs` sampled four points per section (60 frames) at **1920×1080, 1280×720 and 960×540**: **0 overlapping text boxes, 0 offscreen text items, 0 page errors** at every resolution. A separate transition set at `7.562, 42.7, 43.6, 58, 85.2, 85.5, 88.2, 88.6, 99.7, 101.7, 103.3, 118, 125, 132, 147.9, 161.7, 162.6, 177.7, 181.369, 189.7, 189.8, 192.1, 195.6, 206.99, 207.2 s` was also clean.
- S03/S04: 67 sampled S03–S04 frames at 1920×1080 and 1440×1080 were clean; the 42.56 s LIMIT/FLOAT handoff is clean, the rectifier formulas sit in one row, and the binary-flash shader compiles. S05/S06: 17 sampled times at 1920×1080 and 1280×720 clean; USDA/lycopene/cat/proof values and formulas unchanged. S07/S08: stage-4 ghosts/atlas/moiré envelope and the phase-head diagnostic render clean at 101.7/106.1/109.7/113.6/116.5 s. S09–S11: 0 overlaps at 118.34–146.1 s. S12/S13: 14 sampled times clean; S14/S15: 29 sampled S14 times clean and the S15 settled readout clears the lyric (`206.3 s` readout bottom 918.1 px vs lyric top 940.4 px).
- v1.4.0 visual review: key frames at S01 7.6, S02 14.5, S03 35.8, S04 47, S05 65.5, S06 76.8/80.3/84.2/87.2, S07 101.7, S08 106.1, S10 128, S11 138.8, S12 154.3, S13 173, S14 181.4/191.5/195.6 and S15 206.3 s were captured and inspected at 1920×1080. No video render or benchmark was performed.
- 2026-11-27 / v1.4.1 HUD-visibility gate: production TypeScript/Vite build passed; 20/20 tests passed; 24/24 data checks passed; `npm audit` reported 0 vulnerabilities; scene hygiene scan found no logging calls, timers, TODOs or placeholders (the bounded S02 SDF-readiness `requestAnimationFrame` remains).
- v1.4.1 layout audit: 60 frames at 1920×1080, 1280×720 and 960×540 — **0 overlaps, 0 overflow, 0 page errors** at all three resolutions. A 29-frame transition set including S5 59.5/61.2/63, S7 99.7/101.7, S13 169/175/177 and S14 181.4/187/191.5/195.6 was also clean.
- v1.4.1 visual review: S5 59.5/63 shows the 3D token ring and attention matrix clear of the compact HUD; S7 101.7 shows the invariant panel, morph timeline, curvature comb, orbit rings and stronger moiré bands; S13 175/177 shows the central falling relics/impact rings clear of the top rail and lower-left death panel; S14 181.4/187/191.5/195.6 shows the nine-heart index, Fourier phase array, signed-field legend and heartbeat rings. No video render or benchmark was performed.

## Visual review

- 81 full-HD key frames (high-quality JPEG review copies; offline rendering still uses PNG sequences) were captured across all 15 chapters and reviewed as seven labeled contact sheets in `docs/contact-sheet-*.jpg`.
- Review caught and fixed: invisible S02 Troika title (material-array opacity and async SDF readiness), missing S06 orthographic-camera constructor, over-dark S13 ReLU network, and runtime-seek transitions anchored to the seek time instead of the section boundary.
- Final review confirms visible title typography, all S06 scientific diagrams, a legible S13 network with progressive deaths, the one-grain S08 isolation, SIGKILL blackout, nine-heart exam, Taubin surface, reverse boot, and final cursor.

## Browser checks

The review procedure is:

1. Build production assets.
2. Capture key frames from all chapters with `tools/capture.mjs`.
3. Seek directly and through playback to the same timestamps and compare frames.
4. Collect `pageerror` and console errors for a complete pass.
5. Inspect `renderer.info.memory` before/after chapter changes and a full playthrough.
6. Measure fps/frame time at 1920×1080 on available hardware.

Results are appended below after the implementation passes. Software-rendered headless Chromium is not represented as RTX 3060 or Apple M1 performance.

## Measurement record

The following figures are the **pre-enhancement baseline**. The final aesthetic pass was not re-rendered or re-benchmarked, per request.

- GPU: NVIDIA GeForce RTX 5060 Laptop GPU, ANGLE Vulkan 1.4.357, headless Chromium 159.
- Resolution: 1920×1080, pixel ratio 1.
- Method: 90 continuous `requestAnimationFrame` samples per chapter after 8 warm-up frames; see `docs/performance.json`.
- Result: all 15 chapters measured 60.0 fps; worst chapter p95 ≈17.1 ms; 0% of samples below 55 fps.
- Full 211.94449 s audio-transport playthrough: exact final time 211.94449 s, 15/15 sections, 59.8006 fps minimum, 60.0159 fps mean, 17.4613 ms maximum frame interval, zero errors/warnings; recorded in `docs/fullpass.json`.
- Offline render: S12 148–149 s rendered as 60 PNG frames at 1920×1080/60 fps and muxed to a 1.000000 s H.264/AAC MP4. A full-length render is generated by `npm run render -- --output render/full --clean-frames`.
- 1080p chapter smoke test: all 15 chapters rendered, every direct-seek/step/revisit frame hash matched, zero application errors, and no sustained geometry/texture growth after full S01 warm-up. Known Chromium/NVIDIA `ReadPixels` driver notices are filtered; no application warnings remain.
- Pre-staging: all chapters initialized and rendered at representative cues before playback; measured startup staging 1.65 s, 925 geometries / 114 textures. Resource counts decrease as scenes exit. A cold S12→S13 boundary after staging had no interval above 16.9 ms, removing the earlier first-frame shader-compilation spike.
- Audio transport: browser-decoded buffer is padded from its trimmed duration to 211.9445 s (one output sample above the 211.94449 s cue endpoint); seeking to 211.9 s and playing reaches exactly 211.94449 s, then pauses. Baked FFT bands convert to positive linear amplitude (verified numerically).
- Apple M1 and RTX 3060 were not available; no figures are claimed for them.

## Acceptance summary

| Criterion | Result |
|---|---|
| Full 211.94449 s track, all chapters | Pass; exact endpoint, zero errors/warnings |
| ≥55 fps at 1080p on available GPU | Pre-enhancement baseline passed on RTX 5060 Laptop; 59.8 fps full-pass minimum. Enhanced build not re-benchmarked per request. |
| All 86 lyric lines verbatim | Pass; automated string comparison |
| Keyword sync ≤17 ms | **Not verified**; model-assisted uncertainty is 50–150 ms, manual refinement tool provided |
| All required visuals in order | Pass; 15 modules, 81-frame visual review |
| §8 correctness checklist | Pass; unit/data/source checks documented above |
| Seek determinism | Pass; direct/step/revisit hashes match in every chapter |
| Console hygiene | Pass; zero application errors/warnings in full pass |
| GPU resource growth | Pass; staged counts decrease as scenes exit; no sustained growth |
| No placeholders/TODOs | Pass; repository scan clean |

## Deliberate errors

Only S10 emits JavaScript exceptions. Each is caught inside the scene and rendered as `name`, `message`, and the real `stack`; none is logged as an unintended console error.
- 2026-11-27 / v1.4.2 S07 hand-off gate: production TypeScript/Vite build passed; 20/20 tests passed; 24/24 data checks passed; `npm audit` reported 0 vulnerabilities; S07 source hygiene scan found no `Math.random`, timers, logging calls, TODOs or placeholders.
- v1.4.2 S07 transition audit: 20 targeted frames covering the identity half-turn, all three stage hand-offs, the AM/PM colour blend and the S/M role crossing at **1920×1080, 1280×720 and 960×540** — **0 overlaps, 0 overflow, 0 page errors** at every resolution. The full 60-frame 1920×1080 audit was also clean.
- v1.4.2 S07 visual review: 91.6/92.1 show the F/M faces remaining visible through the card turn; 93.8–94.1 shows the shared-axis identity→clock wipe with the blade on the mask line; 95.8–96.1 shows the clock→braid sweep; 98.72/98.85 shows the S/M face shrink/grow through the crossing; 99.8 shows the radial braid→trance iris. No video render or benchmark was performed.
- 2026-11-27 / v1.4.3 S06→S07 hand-off gate: production TypeScript/Vite build passed; 20/20 tests passed; 24/24 data checks passed; `npm audit` reported 0 vulnerabilities.
- v1.4.3 S06→S07 transition audit: 15 frames covering 88.9–89.6 s at **1920×1080, 1280×720 and 960×540** — **0 overlaps, 0 overflow, 0 page errors** at every resolution. The full 60-frame 1920×1080 audit was also clean.
- v1.4.3 S06→S07 visual review: 89.0/89.15 show the textless S06 proof board shrinking with the S07 text still hidden; 89.25 shows the board at a small central point; 89.3/89.35 show the S07 stage opening through the segmented cyan iris with the overlay/lyric fading in; 89.5 is fully S07. No video render or benchmark was performed.

## v1.5.0 cinematic pass gate

- **Build:** `npm run build` passed (`tsc --noEmit` + Vite production bundle). Version **1.5.0**.
- **Tests:** `npm test` — 4 files / **20 tests passed**.
- **Data:** `npm run verify:data` — **24/24 checks passed**.
- **Layout:** full `npm run audit:layout` at **1920×1080, 1280×720 and 960×540** — **0 overlaps, 0 overflow, 0 page errors** at every resolution. See `docs/LAYOUT_AUDIT.md`.
- **Visual review:** 81 fresh 1920×1080 key frames captured from the production build and rebuilt into seven contact sheets (`docs/contact-sheet-01…07.jpg`). Key passes inspected at chapter entries, transitions, S05 city, S06 Sankey/lycopene, S09 final beat, S10 dashboard, S11 collapse/NaN, S12 fork/kill, S13 boot/fall, S14 gallery/Taubin/interior/finale, and S15 execution/cursor.
- **Browser smoke/determinism:** `npm run check:browser` — all 15 chapters rendered, every `t → t+0.25 → t` canvas hash matched (`deterministic=true`), 0 page errors; warmed S01 GPU counts (2,289 geometries / 159 textures) fell to 80 / 13 after the chapter sweep, with no sustained growth. Only Chromium/NVIDIA `ReadPixels` performance notices were emitted.
- **Benchmark:** 90 rAF samples per chapter at 1920×1080 — all 15 chapters averaged **60.0 fps**; worst p95 **17.1 ms**; no chapter had a sample below the 55 fps line. `docs/performance.json`.
- **Full audio pass:** complete **211.94449 s** playthrough, **15/15** sections, exact final time, **59.4 fps minimum**, **60.1 fps mean**, **19.08 ms maximum** frame interval, **0 errors / 0 warnings**. `docs/fullpass.json`.
- **Live mode:** clicked through the start screen and played 12 s of decoded audio; active chapter/time advanced with `playing=true`, 0 page errors.
- **Determinism note:** full-page screenshot hashes can differ by a handful of sub-8/255 dither/DOM pixels when a capture is taken immediately after a section change; the canvas-only chapter hashes and repeated settled frames match. No transport history is used by animation.
- **Offline video:** not exported for this pass, per the request.

The v1.5.0 performance figures supersede the pre-enhancement baseline below. The GPU is an NVIDIA RTX 5060 Laptop GPU via ANGLE/Vulkan; M1/RTX 3060 figures are not claimed.

## v1.5.1 rhythm and climax restoration gate

- Added a shared rhythm director keyed to `cues.json` beats, downbeats, keyword onsets and the first beat after each chapter boundary; continuous sway halved, event zoom/roll/flash/aberration/bloom pulses added.
- Restored beat-scale cuts (S06 .12 s, S09 .30 s, S11 .20 s, S12 .16 s, S15 .30 s, most others .34–.55 s) and shortened incoming overlay/lyric fades to .04–.20 s (S07 .34 s).
- Retuned `CAMERA_ENERGY`: S11/S12 highest; S01/S03/S06/S08/S15 restrained.
- **Verification:** build passed; layout audit **0 overlaps / 0 overflow / 0 page errors** at 1920×1080, 1280×720 and 960×540; `check:browser` 15/15 chapters with deterministic canvas hashes and 0 application errors; benchmark all chapters 60.0 fps mean, worst p95 17.0 ms; full 211.94449 s pass 15/15 sections, 56.6 fps minimum, 60.1 fps mean, 19.78 ms maximum, 0 errors/warnings.
- Key hit frames inspected: S12 EXECUTION 148.770/148.933/150.767, S11 downbeat 133.213, S14 LO-O-OVE 187.463/187.733, S15 EXECUTION 206.040/206.193, plus S05→S06 and S04→S05 cuts. The generation changes and lens flashes land on the cue/keyword times.
- No video exported.

## v1.5.2 precision-sync gate

- **S06:** right-side Sankey expansion now starts from L34's “give” character position (≈76.48 s), not L33; at 76.2/76.45 the right side is still empty, at 76.5 the source/port begins, and the strands/callouts/ledger complete around NUTRIENTS (76.88).
- **S12:** L68 line and all six EIN–LIU keyword starts/ends moved **−0.10 s** (159.02–161.62); EXECUTION remains unchanged (161.74–162.56). Countdown words/rings now fire one beat earlier; the line clears before SIGKILL.
- **Lyrics:** entry fade shortened to 0.035 s (exit 0.16 s), so text is legible on the cue frame.
- **S05:** added scene-level beat/onset camera lunges, bank/roll, FOV punches and city-window pulses across 59–73 s.
- **S15:** replaced the PCB lateral slide with a high 3/4 arc → low copper tracking pass → rise to core/histogram → core close-up; verified at 198.3–206.2.
- **Elapsed time:** top-right `T+ seconds` readout added and verified at 1920/1280/960; it sits above scene headers and clears the chapter slate.
- **Verification:** build passed; 20/20 tests; 24/24 data checks; layout audit **0/0/0** at all three resolutions; `check:browser` 15/15 deterministic, 0 application errors; benchmark all chapters 60.0 fps mean, worst p95 16.8 ms; full pass 211.94449 s, 15/15 sections, 56.5 fps minimum, 60.0 fps mean, 20.09 ms maximum, 0 errors/warnings.
- No video exported.

## v1.5.3 scene-richness and sync gate

- **S02:** final title section now has a restrained continuous camera drift/orbit; title remains framed. Title margins were rechecked at 16.3/27/29.2 after the drift/zoom interaction and the titleGroup was moved back slightly so it stays inside the frame.
- **S03:** paper fibre/ink upgrade, plate rail/page-band wipe, construction arcs/ghosts, radius sweep, tangent sparks, ε bands, 2^53 glow; formulas/labels/timing intact.
- **S05:** faster chorus camera punches/FOV snaps/roll, 5 token lanes/18 attention arcs/query trails, stronger reward energy, 40 road trails/48 sign bars, deeper portal; S05→S06 handoff flash.
- **S06:** right-side reveal begins after “give” ends (≈76.62), visibly grows over ~0.3 s to NUTRIENTS; micro callouts fade before source appears; Sankey moved right, ribbons attach to source face, no text/geometry intersections.
- **S07:** richer XOR/clock/braid/moiré/superellipse layers and camera accents; stage masks/hand-offs retained.
- **S08:** ISOLATION finale with slow track onto the last grain, residual plate silhouette/fading field, single-grain halo/breath, exactly one grain.
- **S14:** richer gallery NOTE sheets/afterimages/crane, Fourier epicycles/afterglow, Taubin micro-rim/heartbeat/veins, interior ribs/beams/motes, nine-heart constellation/QED.
- **S15:** flat front-on PCB camera, no arc/roll/low pass/shake; only a slow ≤0.5-unit push; core flash/behavior unchanged.
- **Verification:** build passed; 20/20 tests; 24/24 data; layout **0/0/0** at 1920/1280/960; `check:browser` 15/15 deterministic, 0 application errors; benchmark worst p95 16.9 ms (S03 one hitch); full pass 211.94449 s, 15/15, **59.4 fps minimum**, 60.1 fps mean, 18.06 ms maximum, 0 errors/warnings.
- No video exported.

## v1.5.4 timing, physics and scene-curation gate

- **S04 flash audit:** 10 fps screen-luminance sweep over 44.4–59.15 s found only two positive jumps >12/255: 47.9 (stage transition) and 58.0 (the single intentional merger flash). No periodic per-beat full-screen flash remains; the global S04 hit flash is scaled to 6%.
- **S04 physics:** phase scale increased; last ~2 s visibly accelerates; three orthogonal shock shells and 48-spoke fan removed; two-arm m=2 GW spiral wavefronts + ringdown replace them.
- **S03:** circumference unroll tangent at the rightmost vertex (single contact), exactly 2πr, camera focus→pullback; 2π hidden during partial unroll, x/0 separated. Layout audit clean.
- **S05:** first-half scene camera shake reduced to 0.2×; second-half city/flight 1.55×; traversal/resolve ~0.20 s earlier; handoff clean.
- **S06:** inset/lens z-separated from the fruit, leader lines gated, callouts moved right, schematic fades before the source; right-side post-“give” growth retained; no geometry/text intersections.
- **S07:** byte lattice, 24 h day ring, braid algebra/role matrix, superellipse gallery/curvature atlas, moiré instruments, 3 sub-shot setups per stage.
- **S08:** sand/dust/glints fade out after VIBRATIONS; curve-tension overlays carry COMPLETION; ISOLATION exactly one grain + curve/halo; no extra particles.
- **S12:** cue-onset tile expansion within 0.0002 s; hard on-beat ghost flash; countdown big-text visual lead +0.08 s, SIGKILL unchanged.
- **S13/S14/S15:** S13 eight-shot fall camera + extra detail; S14 curated gallery/Taubin/interior/finale; S15 flat PCB camera.
- **Verification:** build; 20/20 tests; 24/24 data; layout **0/0/0** at 1920/1280/960; browser check 15/15 deterministic, 0 application errors; benchmark all 15 chapters 60.0 fps mean, worst p95 17.1 ms; full pass 211.94449 s, 15/15, **56.8 fps minimum**, 60.1 fps mean, **19.46 ms maximum**, 0 errors/warnings.
- No video exported.
## v1.5.5 geometry, gravitational-ripple and PCB gate

- **Build/tests/data:** TypeScript/Vite build passed; **22/22** tests; **24/24** data checks.
- **S03:** horizontal 2πr strip from the rightmost tangent point; 16:9 and 4:3 full-strip frames inspected; 2π label and ticks inside frame.
- **S04:** 47 s rectifier near-frontal (yaw ≈0.27 rad); 56.6–58.9 s closed concentric m=2 quadrupole rings and damped ringdown; remnant m=3 spiral arms removed.
- **S05:** 62 s detail HUD fits at 1920/1280/960; 70 s camera high-frequency terms reduced to 2–18%; 62/70 acceptance frames inspected.
- **S07:** role swap readable at 91.5/92/92.5/93; no edge-on sliver, card/bit-register overlap or HUD/lyric overlap at 960.
- **S08:** 109/110/111/113/116 grainsVisible=false, grainOpacity=0, dustVisible=false; 117.6 one grain and isolation focus; 0 text overlaps/overflow at those frames.
- **S12:** ghost crossfade removed; 155.10–155.44 frame inspection shows no white/ghost overlay; 155.2486/156.1774 counts unchanged; bevel/coordinate/PCB detail at 156.
- **S14:** 179.6–180.8 light position/intensity glides over 0.32 s with a raking sweep; no one-frame transfer.
- **S15:** 198.8–201.9 solids remain at fixed origins; per-solid particles + two contracting halos; all five present before dissolution; S15 test 5/5.
- **PCB:** S01 22 mirror-paired routes, 0 pairwise crossings, all 45° and inside; S15 22 routes mirror-paired, 45°, board/core-clear, deterministic; tests 9/9 across S01/S15.
- **Layout:** 0 overlaps / 0 overflow / 0 page errors at **1920×1080, 1280×720 and 960×540**.
- **Browser:** 15/15 chapter smoke + deterministic canvas hashes, 0 application errors.
- **Benchmark:** all 15 chapters **60.0 fps** mean; worst p95 **17.1 ms**; no sample below the 55 fps line.
- **Full pass:** 211.94449 s, 15/15 sections, **59.5 fps minimum**, 60.0 fps mean, 17.85 ms maximum, 0 errors/warnings. Quality-first pass; no sustained frame drops.

## v1.5.6 exact tangency, dense PCBs and spherical mode globe gate

- **Build/tests/data:** TypeScript/Vite build passed; **25/25** tests; **24/24** data checks.
- **S03:** projected tangency check at 36.7: strip top and circle outer bottom both at y≈720.5; bottom-vertex contact; circle z above line. 16:9 and 4:3 captures clean.
- **S01:** 46 routes, 45°, rounded-board containment, exact mirror closure, deterministic replay, outer-third coverage; 6/6 tests.
- **S15:** 46 routes, 140 segments, 45°, core clearance, 4-layer coloring, mirror/spread checks; 6/6 tests. Halo cleared by 202.2; particles in place.
- **S08:** 113/114/115/116 show a spherical globe + fast outward echo; grainsVisible=false at 109/113/115/116; 117.6 one grain. Planar highlight active; no HUD overlap.
- **S04:** reverted the misdirected alignment edits; no net change from v1.5.5.
- **Layout:** 0 overlaps / 0 overflow / 0 page errors at 1920×1080, 1280×720 and 960×540.
- **Browser:** 15/15 deterministic, 0 errors.
- **Benchmark:** all 15 chapters 60.0 fps mean; worst p95 16.9 ms; no sample below 55 fps.
- **Full pass:** 211.94449 s, 15/15, **59.4 fps minimum**, 60.1 fps mean, 19.08 ms maximum, 0 errors/warnings.

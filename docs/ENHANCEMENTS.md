# Aesthetic enhancement pass

This pass deepens motion and visual density without changing lyric timing, source data, equations, or the 15-chapter order. No video rendering was performed for this pass.

## Shared cinematic systems

- `src/scenes/MotionKit.ts`
  - `ParticleField`: deterministic, audio-reactive GPU point field with per-scene count, colour, bounds, speed and seed.
  - `MotionHud`: corner marks, moving scan, audio-scaled rail and frame timecode.
- `src/core/Film.ts`
  - Animated chapter-entry card with paper-aware colour treatment.
  - Additional preload samples at section quartiles and every keyword hit, so new shaders compile before playback.
  - Subtle audio-reactive exposure and anamorphic-streak response.
  - Boundary-specific transition modes: crossfade, radial reveal, diagonal wipe, horizontal bands and vertical blinds.
- `src/core/PostChain.ts`
  - Restrained barrel distortion, unsharp-style micro-contrast and blue anamorphic streaks, tuned per chapter.
- `src/styles.css`
  - Animated mathematical start-screen grid, scan light, status pulse, title glow and button sweep.
  - Reduced-motion fallbacks for global decorative animation.

## Per-chapter additions

| Chapter | Added motion and detail |
|---|---|
| S01 | Current afterimages, power oscilloscope, protection scanner, matrix scan, histogram shimmer, camera dolly, ambient particles and boot HUD. |
| S02 | Core flare, spiral tracers, parallax stars, lattice energy packets/node pulses, title fringe/glint/scan, camera roll and dolly. |
| S03 | Paper fibres, construction compass, arc/line heads, tangent contact ring, epsilon breathing, term arrivals, float64 quantization pulses and plate wipes. |
| S04 | Ambient particles, arc afterimages, oscilloscope beams, rectifier current dots, iris-rim highlights, Vogel tracers, clock ticks/epoch streak, GW echoes and camera shake. |
| S05 | Attention-arc token packets, query/head sweeps, RLHF tracer/peak halo, city window flicker, spectrum shimmer, tunnel streaks, execution echo and HUD. |
| S06 | USDA ribbon-flow particles, ambient depth, prism/spectrum scan and readout, cat phase/purr tracers, proof construction arcs, QED halo and compensated camera drift. |
| S07 | XOR flip sparks/byte ghosts, clock double-cover trails/phase ring, braid glow/role echoes, moiré breathing, superellipse history tracer, ambient particles and HUD. |
| S08 | Nodal scan/highlights, grain shimmer and turbulence, Lissajous phosphor afterglow, membrane contours/radial waves, departure trails and counter pulses; all decorative layers hide at one-grain isolation. |
| S09 | Heap compaction trails/address ticks, Voronoi edge glow, Dijkstra settlement rings/sparks, failed-erase echoes, camera push, ambient particles and HUD. |
| S10 | Stack scanner/typewriter emphasis, IEEE bit-rail pulses, token arrival/overflow/eviction cascade, error-core fragmentation, cursor glitch and animated readouts; backward-seek reset preserved. |
| S11 | Structural debris/dust, beam-failure shock rings, pixel-sort scan bands/threshold rail, loss tracer/crosshairs, NaN sparks, camera shake and live HUD; decorative layers suppress at full NaN. |
| S12 | Process-birth pulses/rings, branch energy packets, rolling PID ticker, tile-cut ghosts, keystroke highlights, countdown trails and SIGKILL shock/flash; all layers hide on kill. |
| S13 | ReLU death cascade rings, causal attention scan, reward-collapse tracer, free-fall trails/impact dust/echo rings, camera drift and reduced ambient field. |
| S14 | Exam pencil/annotations, heart curve-drawing heads, DFT afterglow, Taubin iridescent rim/contours, 65-point escape trail and camera breathing. |
| S15 | Reverse-current afterimages, solid implosion rings, histogram flatten scan, rolling counter digits/pulse, power-down telemetry and cursor glow; all scene/HUD layers hide at blackout. |

## Fourth content pass

- S06: USDA-linked cellular/molecular callouts, conjugated-chain photon absorption, quantum probability/phase detail and a spatial quantifier proof board.
- S07: bit provenance, double-cover winding counters, endpoint role locks, moiré envelopes and superellipse memory ghosts.
- S08: mode timeline, nodal heat bands, standing-wave sections, harmonic/membrane/departure instrumentation and isolation-safe camera choreography.
- S13: forward activation pulses, layer I/O/death thresholds, causal-attention token scans, reward/KL decomposition and death-wave close-ups.
- S14: accession plaques, gallery inspection, harmonic ledger/partial sums, field-transfer probes, interior strata/cutaway and a frustum-safe escape/aftermath.
- S15: live power telemetry/meters, 3D power rails, execution chip and a crisp settled beat without changing the 18-halving timing.

All new animation is a pure function of absolute audio time, uses fixed seeds where randomness is needed, respects reduced-motion preferences, and releases added GPU/DOM resources on scene disposal.

## Eighth pass — visual density, readable formulas and impact

- **S01:** five compact solid tags with SVG leaders into a live five-row topology ledger (`V/E/F`, exact Euler formula, totals and `χ`); routes/board unchanged.
- **S02:** absolute/max-content formula and lattice HUD, backed plates for legibility, lattice metrics row and a live four-band orbital-density gauge.
- **S03:** readable plate-text handoff, circle title moved clear of the arc, radial point label, chord construction and a live `s=rθ`/percentage/chord panel.
- **S04:** rectifier formulas in one clear row, shader type fix, live 3D phasor with folded rectified vector and conducting-diode readout.
- **S05:** separate objective/definition bands, capped reward chart, dedicated peak/tick/axis rows and a live `A(u)=J(u)−J*` advantage gauge.
- **S06:** absolute/anchored equations, reserved lyric band, label-only shot handoff and restacked nutrient, lycopene, cat and proof layouts; added a cumulative mass ledger and clearer peak/site/relaxation/Bloch/proof rows.
- **S07:** five canonical superellipse ghosts, FORM HISTORY n-key atlas, 192-sample moiré envelope strip and 44 travelling sparks.
- **S08:** fixed top equation clipping, backed Lissajous/phase readouts and a phase-head diagnostic derived from the same `q(φ)`/`z(τ)` formulas.
- **S09:** separated phase/HUD telemetry and a second Voronoi/Dijkstra/rollback ledger.
- **S10:** single context header, float64 sign/exponent/fraction/ULP inspector and compact short-viewport layout.
- **S11:** restored formula rows, repetition/divergence captions, 9-stage/45-pass bitonic ledger and a second 384-step loss line.
- **S12:** frontier tree lens in the tile shader, fork-lineage H-tree, SIGKILL scheduler, cut wavefront/vignette and countdown collision fix.
- **S13:** impact rings/spokes/floor glow/fall beams/scars, 312 neuron-ash particles, neuron-death telemetry and gravitational rail.
- **S14:** absolute equation cards, brighter gallery layout, chamber rings, heart-surface wireframe, field iso-contours, safe motes and Fourier echo hearts.
- **S15:** shockwave rings, 56 data-collapse shards, core bloom/ray pulse, execution light and settled power readout.

All additions remain pure functions of absolute time, use fixed seeds where needed, respect reduced motion and are disposed with their scenes. `npm run audit:layout` is now part of the verification path.

## Ninth pass — HUD visibility and deeper S7/S14 content

- **S5:** compact top token deck (one active row + status/legend), narrow left opening gutter, smaller right head deck and reflowed attention legend/weight readout; the 3D token ring and attention matrix are clear.
- **S7:** live superellipse invariants (area via Lanczos Γ, numeric perimeter, curvature exponent), log-spaced morph timeline, 96-spike curvature comb, two tilted orbit rings, stronger moiré beat bands and slow stage-4 orbit/dolly.
- **S13:** death telemetry docked lower-left and gravitational rail reduced to a thin top strip; central free-fall relics and impact rings are unobstructed.
- **S14:** nine-heart gallery index with resolved counter/active state, Fourier phase-amplitude array, signed-field contour legend, heartbeat rings and more safe interior detail.

All animation remains deterministic, reduced-motion aware and disposed with its scene.

## Tenth pass — S07 hand-off and role-switch smoothing

- **Complementary stage masks:** the four S07 stages now share one transition axis and edge per hand-off. The incoming stage is revealed on one side while the outgoing stage is removed from the other; the former full-stage overlap is gone.
- **Soft edge:** a small screen-space dissolve band (about 16 px at 1080p) breaks up the vector cut through cards, strands and labels; the light blade and final iris ring are aligned to the same mask boundary.
- **Longer hand-off:** 1.04 s transitions with quintic easing, reduced stage travel and a slower camera look-target blend; the centre state card fades in/out over a wider window.
- **Role continuity:** F/M identity cards retain their faces through the half-turn and blend accent colours; clock AM/PM covers crossfade; braid S/M token faces scale through the crossing rather than switching on one frame.
- **Unchanged:** all source formulas, dataset values, cue timings, reduced-motion poses, deterministic `t` evaluation and disposal paths.

## Eleventh pass — S06→S07 singularity hand-off

- **Mode 5 singularity:** the outgoing S06 proof board scales toward a central point with soft edges; a small gold singularity glow bridges the midpoint; the S07 stage opens through a growing circular iris with a 24-segment cyan aperture ring.
- **Dedicated S07 timing:** the hand-off is 0.62 s instead of the generic 0.42 s slice wipe, and S07's DOM overlay/lyric fade in from 0.12–0.46 s so the new text does not sit over the old board.
- **Chapter continuity:** the S07 `SWAP` chapter card still enters at the section cut and carries the transition while the previous board collapses.
- **Unchanged:** all S06/S07 content, cue timings, formulas, datasets and reduced-motion scene behavior.

## Twelfth pass — cinematic image, camera and typography overhaul (v1.5.0)

This pass targets the final picture, animation and camera language only. Cue timing, lyric text, equations and datasets are unchanged.

### Shared image pipeline

- **`src/core/PostChain.ts`**
  - 4× MSAA HDR scene/previous targets remove stair-stepping from thin linework, lattices and typography baked into 3D.
  - Four-level bloom chain (1/2, 1/4, 1/8, 1/16) with weighted composite, warm halation, anamorphic streak and per-chapter bloom strength.
  - Per-chapter lift/gain, saturation, contrast and RGB tint, interpolated from the outgoing to incoming chapter across every transition.
  - Corrected grain-after-gamma order, luminance-weighted grain, 1/255 output dither, smoother vignette and a corrected chromatic-aberration green channel.
  - New fracture (mode 6) and push-in (mode 7) transitions; softer edge glow on the existing radial/diagonal/slice/blinds modes; early-out for fully mixed frames.
  - Post-space virtual camera: deterministic handheld sway, roll, bass/beat zoom breathing, lyric/cut flash and impact punch. It warps scene, bloom and streak together, so DOM text and 3D stay coherent. Reduced-motion zeroes the motion terms.
- **`src/core/Film.ts`**
  - Per-chapter transition map (mode, duration, glitch, overlay fade) with straight cuts on mid-chapter seeks and a deterministic section-anchored mix.
  - Outgoing/incoming grade interpolation, generic incoming-overlay fade, chapter-relative chapter slate, no per-frame scene resize.
  - Kinetic lyric layer: cached markup, line fade/slide/blur, keyword glow and a sung-progress underline driven by absolute `t`.
  - Compressed top-edge chapter slate removes the old duplicate section index and avoids collisions with per-scene headers.
  - Staging now reports progress per chapter and yields frames so the start screen paints.
  - The start screen is translucent over the live stage with a progress rail and reduced-motion fallbacks.

### Per-chapter

- **S01:** teal PCB relight with copper contrast, deterministic silkscreen/components/vias, beat-reactive traces, macro-cell He matrix/histogram, larger solids and a dolly/orbit camera. Title framing fixed.
- **S02:** evolving title (resolve/scan/chromatic echo/tears) with a wider, safer hold frame; deeper galaxy/lattice camera parallax.
- **S03:** hero point constellation, dimension extrusion retimed to DIMENSION, per-plate camera moves and projected station labels.
- **S04:** uncropped plate framing per stage, charged-field prelude, larger rectifier board/scopes, 3D yaw, explicit six-arm diffraction star, designed aperture blackout, held B.C. payoff, clock HUD moved off the dials, perspective Vogel tilt, stronger inspiral dolly/FOV.
- **S05:** context-ring establishing rig, darker/atmospheric city pass, earlier crane into the transformer, larger tunnel look target.
- **S06:** corrected orthographic aspect, 8-strand mass-faithful water bundle and oblique Sankey stage, handoff cleanup, earlier lycopene reveal, per-shot camera keys, parallax dust, proof/cat label cleanup.
- **S07:** lit entry core, rebuilt stage backdrops with shafts/haze/auras, sharper moiré, contour-line superellipse, continuous survey camera. Existing stage masks retained.
- **S08:** granular sand with specular/nodal density, darker plate with sharper hairlines, dust/air mote layer, long camera survey; isolation still exactly one grain.
- **S09:** HUD moved to the central gutter and bottom strip, 3D Voronoi depth/bevels/light, camera drift and final-beat failed-erase/dissolve action.
- **S10:** narrower translucent panels, 11–12px key type, visible central bus and exception cores, stage-keyed camera with roll, audio-driven helpers, line-mode stack, animated 59→906→1083 context fill, token tape at bottom center.
- **S11:** windowed bitonic sort, tone-mapped composite, restrained cyan ruler, staged sort phases, readable beam radii with depth/atmosphere, deterministic ghost-tree NaN corruption, camera orbit and beat dolly; loss canvas redraw throttled.
- **S12:** corrected cell crop sampling and per-view scissor (atlas bug), 16×16 physical-cell cap, readable per-generation camera cuts, held fork energy, lens clamp, visible SIGKILL shock/banner/grid over a capped blackout.
- **S13:** boot cage/slabs/core staging, fall-camera montage over the seven relics, impact-local glow/shake/FOV kick, halo LOD, layer-aware edges, 3D weighted attention, phase-root cleanup, warm counter-accent.
- **S14:** blank-plate gate fixed, matte card material and inspection-light ramp, readable equations on dark backing, slower staged gallery, phase-exclusive labels, recognizable Taubin heart with spectral rim, layered interior chamber/contours/beams and camera breath, brighter nine-answer finale.
- **S15:** three-shot camera plan and execution close-up, scene-local flash grade, post-collapse board ghost/shard bed, die circuit/scan detail, staggered solids with label cards, tamed sample cloud, smooth 0.12 s blackout, centered amber terminal cursor through the last sample.

All added animation remains a pure function of absolute time, uses fixed seeds, respects reduced motion and is released with its scene.

## Thirteenth pass — rhythm and climax restoration (v1.5.1)

Follow-up to the v1.5.0 image pass after feedback that the richer camera work had drifted away from the song's beat and climaxes.

- **`src/core/Film.ts` rhythm director.** Short envelopes anchored to the actual `cues.json` beat, downbeat and keyword-onset times now drive a lens zoom punch, directional roll, exposure/aberration/streak/bloom flash and a small handheld kick. Continuous sway and bass breathing were roughly halved so the musical hits stand out instead of constant drift.
- **Section entry.** The first beat after every chapter boundary gets an additional impact envelope, so the cut lands with the music rather than only at the nominal section timestamp.
- **Climax weighting.** `CAMERA_ENERGY` now weights S11/S12 highest, S07/S09/S10 high, S13/S14 medium, S01/S02/S03/S06/S08/S15 restrained.
- **Cut rhythm restored.** Transitions were shortened to roughly one beat or less: S06 .12 s, S09 .30 s, S11 .20 s, S12 .16 s, S15 .30 s, S02 .55 s, S03/S04/S13 .42 s, S05/S08 .46 s, S10 .34 s, S14 .50 s, S07’s designed .62 s singularity retained. Incoming overlays/lyrics now fade in over .04–.20 s (S07 remains .34 s) instead of .4–.6 s, so text arrives with the cut.
- **Verified:** key frames around EXECUTION hits (148.770, 148.933, 150.767), S11 downbeats, S14 LO-O-OVE and S15 EXECUTION show the intended pulse; layout audits remain 0/0/0 at 1920/1280/960; 60 fps benchmark; full pass 56.6 fps minimum, 0 errors/warnings.

## Fourteenth pass — precision sync, drums and final PCB camera (v1.5.2)

Targeted corrections after feedback on the 59–73 s chorus, the S06 right-side reveal, the EIN–LIU countdown and the final S15 PCB camera.

- **Top-right elapsed time.** A film-level `T+ 123.4 s` readout now sits at the extreme top-right in seconds (one decimal), tabular numerals, with a dark backing. It updates from absolute `t`, is visible in live and `?render` modes, hides under the start screen, and sits above scene headers without overlapping them at 960/1280/1920.
- **S06 right-side reveal after “give”.** `sankeyStart` is derived from L34’s “give” character position (`Then I will give you my NUTRIENTS`), not L33. The source port, eight water strands, other flows, callouts, mass ledger and labels stay hidden through 76.2 and begin expanding at ≈76.48 (“give”), completing around the NUTRIENTS hit (76.88). Reveal durations were compressed to ≈0.10–0.26 s so the expansion lands on the word instead of trailing it.
- **S12 EIN–LIU lead.** L68’s line and all six countdown keyword starts/ends moved **−0.10 s** (line now 159.02–161.62); EIN/DOS/TROIS/NE/FEM/LIU and the 3D countdown rings/step labels therefore fire one beat earlier, while L69 EXECUTION remains untouched at 161.74–162.56. The lyric line now clears 0.12 s before SIGKILL.
- **Lyric entry latency.** The kinetic lyric fade-in was shortened from 0.16 s to **0.035 s** (exit 0.16 s); line text and keyword highlights now become legible on the cue frame instead of trailing the vocal.
- **S05 drums (59–73 s).** Scene-level beat/onset pulses now add a forward camera lunge, bank/roll, FOV punch and a restrained city-window `uPulse` on each drum beat, on top of the global rhythm director. The 69.5/69.87 EXECUTION hits keep their dedicated shake.
- **S15 final PCB camera.** Replaced the lateral slide with a four-move plan: high three-quarter arc over board/solids → close low tracking pass across the copper routes → rise across the board to the core/histogram → close on the execution core. Added a slow roll and FOV arc; close-up still lands on N=1/206.04.
- **Global rhythm:** added a high-pass drum-onset term (`onset > .26`) to the shared hit envelope, so strong drum transients contribute to the zoom/flash even between analyzed beats.

Verification is recorded in `docs/VERIFICATION.md` and `docs/LAYOUT_AUDIT.md`; screenshot/contact sheets and zips were rebuilt for v1.5.2.

## Fifteenth pass — scene richness, faster chorus, S06 clearance, flat shutdown (v1.5.3)

Targeted scene pass from user feedback.

- **S02:** after the title resolves, the final section now has a restrained continuous camera move — slow extra orbit, lateral truck, dolly-in, vertical breathing, look-target drift and low-frequency roll — with the title still a camera child and fully framed. This removes the “too static” final hold.
- **S03:** paper/fibre/ink upgrade, camera-following stage glow, persistent five-tick plate rail with travelling head, page-band wipe with blurred ink ghost, ink-dust points, construction arcs/ghosts during point→dimension, ink-shadow radius sweep, minor axis ticks/sparks for sine/tangent, nested ε bands, and a soft 2^53 boundary glow. All formulas/labels/cue times preserved.
- **S05:** first-chorus climax pass — faster beat/downbeat/keyword camera punches, FOV snaps, stronger roll/lateral kicks, five token-stream lanes, 18 attention arcs, extra query trails, stronger reward tracer/peak pulses, 40 road light trails, 48 neon sign bars, more atmospheric depth; portal moved deeper to avoid camera-through-ring clipping; short radial handoff at the section end.
- **S06:** right-side reveal now begins after the sung word “give” ends (≈76.62 s) and grows visibly left-to-right over ≈0.30 s, full by ≈76.92 around NUTRIENTS. Microstructure callouts/leaders fade out before the source appears; the Sankey stage moved right, ribbons attach to the source-port face, and the label column/remainder label were re-spaced. No source/label/geometry intersections.
- **S07:** richer XOR sparks/byte ghosts, clock helix echoes/phase rings/packets, braid strand packets/crossing ripples, extra moiré interference layers, superellipse contour echoes/curvature-comb afterimage, per-stage ray fans, and lyric/keyword camera accents. Existing masks and 1.04 s hand-offs retained.
- **S08:** ISOLATION finale rebuilt as a deliberate close: slow track/dolly onto the last grain, residual plate/field silhouette fading over ~1 s, one-grain halo/breath, clean S09 handoff. Exactly one grain remains.
- **S14:** parchment NOTE sheets/pins on every gallery card, gold heart afterimages/shelf glint/second dust layer, crane/drift gallery camera; 96-segment Fourier epicycles with afterglow echo/partial ghost/joint sparks, rosette backing/meters; Taubin iridescent micro-rim/heartbeat/veins/breath; interior ribs/strata/beams/motes/heartbeat rings; nine-heart gold constellation/Q.E.D. finale. All math/timing preserved.
- **S15:** removed the dramatic arc/roll/low tracking pass. The PCB is now a flat, front-on, level view with only a very slow 0.5-unit push; no shake/FOV punch. The execution core scale/flash and all shutdown behavior remain.

Verification: build; layout 0/0/0 at 1920/1280/960; browser smoke/determinism; benchmark; full pass. See `docs/VERIFICATION.md` and `docs/LAYOUT_AUDIT.md`.

## Sixteenth pass — timing, physics, tangent geometry and scene curation (v1.5.4)

- **S02:** the title final section now has a restrained continuous camera drift (orbit/lateral truck/dolly/vertical breath/look drift/roll) while the title remains framed; titleGroup moved back slightly to keep margins under the global beat zoom.
- **S03:** circumference unroll is now a true **tangent** at the circle’s rightmost vertex: the ribbon’s inner edge runs straight down the tangent, only the start vertex touches the circle, length is exactly 2πr, and the camera focuses the circle then pulls back as the line extends. 2π marker is hidden during the partial unroll; x/0 labels separated.
- **S04:** removed the extra full-screen inspiral entry flash and softened beat-driven arc/light/trace pulses so there are no periodic full-screen flashes; merged the merger to a single intentional flash. The inspiral phase scale is increased so the last ~2 s visibly accelerates (a∝(t_c−t)^1/4, f∝(t_c−t)^−3/8), with stronger inward trails. The three orthogonal shock shells and 48-spoke fan were deleted and replaced with segmented **two-arm m=2 gravitational-wave spiral wavefronts** in the orbital plane, plus ringdown waves.
- **S05:** first half (59.2–66.7) camera shake/roll/FOV kicks reduced to a subtle 0.2 factor; scene density carries the rhythm. Second half city/flight is ~1.55× more aggressive. Camera traversal/simulation/portal resolved ~0.20 s earlier while lyrics/cues and the 74.08 handoff stay clean.
- **S06:** microstructure inset moved off the fruit and forward in z, leader-line opacity gated, opaque molecule nodes fade correctly, callouts moved to the right, inset/schematic fades before the source appears. Right-side give-delayed visible expansion retained; no specimen/source/label intersections.
- **S07:** added a visible 16×16 byte-space lattice instrument to XOR (exact F 0x46/M 0x4D/XOR 0x0B cells and bit columns, permutation/row scan, 3D row labels, card→lattice packet arcs, live commit ledger, left hex dump/right row key), a 24 h day-cycle ring/ticks/day pointer to the clock, braid crossing-algebra/role matrix and role echoes, a superellipse family gallery, curvature atlas, moiré bezel/vector instrument and layered chromatic echoes; 3 keyword/n-key sub-shot setups per stage plus a sustained XOR three-quarter reveal. Existing masks/1.04 s hand-offs/math retained.
- **S08:** the 10⁶ Chladni sand field (plus dust/motes/glints) now fades out just after VIBRATIONS and is gone by COMPLETION; membrane/plate **curve-tension** overlays (contour/nodal/standing-wave/radial/angular bands) carry the rhythm. ISOLATION keeps exactly one grain with residual plate edge/halo/thin nodal curves and a slow track.
- **S12:** generation changes use strict cue onset; the tile/square expansion ghost is a hard on-beat flash (0.05 s hold/0.13 s fade) instead of an eased smear, verified within 0.0002 s of 155.2486/156.1774. Countdown gains an additional 0.08 s **visual** lead for the big word/rings/camera (lyrics/cues unchanged; SIGKILL at 161.74 untouched).
- **S13:** eight distinct fall shots (wide launch, city close, low close, last-EXECUTION push, floor-level impact, token-ring close, token impact, trapped wide), motivated impacts/kicks/roll on EXECUTION/lyric/trap beats, top-weight attention prisms, shaded β·KL area, layer flatline flashes, floor shock discs/sparks/motes.
- **S14:** curated gallery (focused card only gets full plaque/NOTE/equation; inactive cards dark; crane softened), less balloon-like Taubin sheen, tamed interior beams/guides while raising the nine-heart constellation/Q.E.D. legibility.
- **S15:** flat front-on PCB camera retained; only a slow ≤0.5-unit push; no arc/roll/low pass/shake.
- **Global:** S04 full-screen hit flashes suppressed (`FLASH_SCALE .06`); S05 global rhythm scaled down in the first half and up in the city half; S12/S04 fixes above.

Verification: build/tests/data, layout 0/0/0 at three resolutions, deterministic browser check, benchmark and full pass.
## Seventeenth pass — horizontal circumference, GW rings, richer detail, in-place dissolve and symmetric PCBs (v1.5.5)

- **S03:** circumference strip now unrolls horizontally to the right from the rightmost tangent point; tick/label/tracer/end-halo and camera fit are horizontal and aspect-aware.
- **S04:** rectifier stage flattened to near-frontal; all GW wavefronts/echoes/ringdown are closed m=2 quadrupole rings; remnant m=3 spiral replaced by m=2 ripples.
- **S05:** QKV/attention 8×8 detail inset with GPT-2 dimensions, causal formula/√d_k, component bars and 3D triad; 70 s camera tremor reduced to a slow flight.
- **S07:** readable mirrored role-slot exchange with depth arcs, role trails/tethers/landing rings and clear HUD.
- **S08:** 109–113 s pressure/tension visual language (stress-ridge sheet, caustics, tension rings/compass, low push-in); no grain field; one isolation grain.
- **S12:** ghost/crossfade flicker removed; fork lens pulse gated; per-cell arrival only; beveled coordinates/PCB hairline detail.
- **S14:** 0.32 s inspection-light glide + raking sweep between boards.
- **S15:** in-place 168-point particle dissolve per solid with two contracting halos; symmetric 45° PCB fan-out.
- **S01:** 11 mirror-paired 45° routes, zero pairwise crossings, paired vias/pads.

## Eighteenth pass — bottom tangency, dense PCBs, spherical mode globe (v1.5.6)

- **S03:** horizontal 2πr tangent moved to the bottom vertex; exact torus outer-edge contact; circle/line share projected plane and circle renders above.
- **S01/S15:** 46 mirrored routes each; thinner 0.009 copper/0.020 glow; new outer, side and mid-board buses spread copper across the whole board; vias/pads reduced.
- **S15:** halos contract/fade within ~0.5–0.65 s; no lingering rings after solids/particles.
- **S08:** brighter/wider planar curves + one highlighted nodal ribbon; 3D figure replaced by a spherical wireframe mode globe with wrapped nodal contours; beat-locked outward afterimage shell expands 1.01→1.32 and fades in 0.36 s.
- **S04:** no net change; user’s line/circle note was S03.

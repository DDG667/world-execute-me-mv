# Text-layout audit

The film mixes 3D diagrams with KaTeX equations, terminals, data labels and lyrics. A block element can be full-width while its visible glyphs occupy only the centre, so checking `getBoundingClientRect()` on the block alone produces false overlaps. `tools/audit_layout.mjs` measures the union of the actual text-node rectangles instead.

## Run

```bash
# terminal 1
npm run preview -- --port 4173

# terminal 2
FILM_URL=http://127.0.0.1:4173 npm run audit:layout
FILM_URL=http://127.0.0.1:4173 npm run audit:layout -- --scene S06
FILM_URL=http://127.0.0.1:4173 npm run audit:layout -- --times 7.6,42.6,80.3
FILM_URL=http://127.0.0.1:4173 npm run audit:layout -- --json /tmp/opencode/layout.json
```

By default the tool samples four fractions of every cue section, renders deterministic frames with `window.__renderFrame(t)`, and reports:

- text pairs whose glyph boxes intersect by at least 5% of the smaller box (minimum 40 px²);
- text outside the 1920×1080 viewport;
- page errors.

It exits non-zero if any frame has an overlap, an offscreen text item or a page error.

## Safe zones

- **Top HUD:** the top 6% is reserved for chapter tags, timecode and scene navigation.
- **Formula bands:** formulas should live in dedicated bands; a formula must not share a band with a second formula or a label.
- **Lyric band:** the bottom 8% is the lyric layer. Scene labels and footnotes must stay above approximately 88% of the viewport height.
- **Diagram labels:** chart ticks, peak annotations and footnotes need their own rows; do not place a footnote under the tick row.

The audit is a regression guard, not a substitute for visual review: intentional diagram/label layering is allowed, but two independently readable text strings should not overlap.

## v1.4.0 result

- 60 frames (four per section) at **1920×1080**: 0 overlaps, 0 overflow, 0 page errors.
- 60 frames at **1280×720**: 0 overlaps, 0 overflow, 0 page errors.
- 60 frames at **960×540**: 0 overlaps, 0 overflow, 0 page errors.
- A 25-frame transition set (S01 solid reveal, S03 LIMIT/FLOAT handoff, S04 reverse/inspiral, S06 cat/proof cuts, S07 braid→trance, S08 isolation, S12 SIGKILL, S14 entry/escape, S15 blackout) was also clean.

The audit measures glyph bounds, so full-width KaTeX display blocks no longer create false positives. The v1.4.0 pass fixed the remaining S01 solid-card, S02 HUD, S03 crossfade, S04 formula, S05 reward, S06 label, S07 transition, S10 context and S14 card-number collisions.

## v1.4.1 HUD-visibility result

- 60 frames at 1920×1080, 1280×720 and 960×540: 0 overlaps, 0 overflow, 0 page errors.
- 29-frame transition set including S5 59.5/61.2/63, S7 99.7/101.7, S13 169/175/177 and S14 181.4/187/191.5/195.6: clean.
- S5 first-half HUD compacted; S13 death panel/fall rail moved to side/top gutters; S14 gallery score and Fourier trace key moved into dedicated rows; S7 stage-4 invariant/morph panels added without covering the form or lyric.

## v1.4.2 S07 hand-off result

- 20 targeted S07 frames at **1920×1080, 1280×720 and 960×540**: 0 overlaps, 0 overflow, 0 page errors. The set covers 91.6/92.1 (identity half-turn), 93.5/93.8/93.95/94.1/94.3 (identity→clock), 94.56 (AM/PM colour blend), 95.5/95.8/95.95/96.1/96.3 (clock→braid), 98.65/98.75/98.85 (S/M role crossing) and 99.5/99.8/100.1/100.3 (braid→trance iris).
- The full 60-frame 1920×1080 audit is also 0 overlaps, 0 overflow, 0 page errors.
- The audit does not include the new transition blade/iris/state-card elements; those were inspected visually at the same times and are intentionally layered above the stage content.

## v1.4.3 S06→S07 hand-off result

- 15 frames covering 88.9–89.6 s at **1920×1080, 1280×720 and 960×540**: 0 overlaps, 0 overflow, 0 page errors.
- The set includes the S06 proof-board collapse (88.9–89.25), the S07 iris opening (89.3–89.45) and the settled S07 frame (89.5–89.6). S07's scene overlay is deliberately faded in from 0.12–0.46 s; the chapter card remains visible.
- The full 60-frame 1920×1080 audit is also 0 overlaps, 0 overflow, 0 page errors.

## v1.5.0 cinematic pass result

- Full audit at **1920×1080**: 0 overlaps, 0 overflow, 0 page errors.
- Full audit at **1280×720**: 0 overlaps, 0 overflow, 0 page errors.
- Full audit at **960×540**: 0 overlaps, 0 overflow, 0 page errors.
- Fixes made from the audit: S01 solid cards now fade out when the He matrix takes focus and the formula gains a dark backing; the S04 reverse-time readout moved to the clear lower-left gutter; S04's rectifier caption and S06/S11/S14 supplementary labels were repositioned for narrow viewports; S06 energy/micro notes are suppressed below 1200 px; the S11 sort-window line gained a dedicated row; the S14 Fourier handoff caption moved to the top edge.
- The new chapter slate was checked at every chapter entry (two frames per section): it sits on the top edge above per-scene headers and no longer duplicates the old right-side section index. The old `.section-index` injection was removed.
- The audit does not measure 3D-projected labels beyond the generic text-leaf collector or intentional layered diagram labels; those were inspected in the final 81-frame contact sheets.

## v1.5.2 result

- Full audit at **1920×1080, 1280×720 and 960×540**: 0 overlaps, 0 overflow, 0 page errors.
- Added a top-right `T+ seconds` readout at the extreme corner; verified it sits above per-scene top-right headers at 960/1080 and does not collide with the top-edge chapter slate.
- S06's delayed right-side reveal and S15's new camera path do not introduce text collisions.

## v1.5.3 result

- Full audit at **1920×1080, 1280×720 and 960×540**: 0 overlaps, 0 overflow, 0 page errors.
- S02 title drift, S03 paper/rail labels, S05 denser HUD, S06 delayed Sankey with hidden micro-callouts, S07 accents, S08 isolation, S14 NOTE cards/Fourier/interior and S15 flat camera all pass the text audit at all three resolutions.

## v1.5.4 result

- Full audit at **1920×1080, 1280×720 and 960×540**: 0 overlaps, 0 overflow, 0 page errors.
- S03 tangent labels (2π hidden during partial unroll; x/0 separated), S04 physics overlays, S05 denser HUD, S06 cleared Sankey/callouts, S07 new panels, S08 curve field, S12 timing readouts, S13 camera, S14 curated gallery and S15 flat board all pass.

## v1.5.5 result

- Full audit at **1920×1080, 1280×720 and 960×540**: 0 overlaps, 0 overflow, 0 page errors.
- S05 62 s detail formula parent class renamed to avoid a false parent/KaTeX self-overlap; the visible equation and √d_k note are unaffected.
- S07 XOR readout moved up to `.765/.802` so it clears “To F to M” at 960×540 without colliding with the bit register.
- S03 horizontal strip labels, S04 GW overlays, S08 tension HUD, S12 detailed lattice, S14 raking light, S15 dissolve halos and both PCB layouts pass the text audit at all three resolutions.

## v1.5.6 result

- Full audit at **1920×1080, 1280×720 and 960×540**: 0 overlaps, 0 overflow, 0 page errors.
- S03 bottom tangent/labels, S08 spherical globe caption + echo, denser S01/S15 copper, S15 halo timing, and all previous HUDs pass at all three resolutions.

# Build a Three.js Music Video for "world.execute(me);" by Mili

## 1. Mission

Build a **real-time, audio-synchronized music video** in **three.js** for the song **"world.execute(me);" by Mili** (album *Miracle Milk*). The film must play the whole track (**3:31.94**), stay frame-accurate with the music, and show the shot list in §7 **line by line, in order**.

The song is about a simulated being (an AI, a program, a "god" of its own little world) that loves a human. That human leaves, and the being turns to execution. The visual language is **mathematics, physics, and computation**. Every image should be a real formula, algorithm, dataset, or system shown correctly, never a decorative imitation of one.

## 2. Budget and Quality Bar

- **You have an effectively unlimited token and time budget.** Do not cut scope, merge scenes to save effort, ship placeholders, or stop at "good enough." If something can be done more correctly or more beautifully, do it.
- **Quality must be exceptional.** That means:
  - **Correctness:** every equation, constant, dataset, and algorithm on screen is mathematically and factually right (see §8). If a formula is shown, the geometry next to it must be generated *by that formula*.
  - **Craft:** a cohesive art direction, deliberate composition, smooth motion, purposeful transitions, and tasteful post-processing. No programmer art, no default materials, no unstyled text.
  - **Sync:** visual events land on vocal onsets, beats, and the CAPITALIZED keywords. Drift stays under one frame (≤ 17 ms at 60 fps).
  - **Performance:** a steady 60 fps at 1920×1080 on a mid-range desktop GPU (RTX 3060 / Apple M1 class).
- No scene, effect, or data source may be quietly simplified. If something truly cannot be done as specified, say so explicitly in `README.md` along with what you did instead and why.

## 3. Inputs

- **Audio:** `./Mili - world.execute (me) ;.mp3` (44.1 kHz stereo MP3, 320 kb/s, 211.94 s). The filename contains spaces and a semicolon, so copy it into the project as `public/audio/world-execute-me.mp3`.
- **Lyrics:** given inline in §7 and **authoritative and verified**. Use them exactly as written. Do not re-transcribe, "correct," or second-guess them.

## 4. Deliverables

1. A runnable web project (Vite + TypeScript + three.js, latest stable release) that starts with `npm install && npm run dev`, plus a production build via `npm run build`.
2. `src/timeline/cues.json`: the single source of truth for timing. It holds every lyric line's start and end time (vocal onset to release), the section boundaries, beat and downbeat times, and the times of keyword hits.
3. `docs/SHOTLIST.md`: your final shot list with timestamps, written **before** scene implementation and kept up to date.
4. `tools/`: reproducible offline scripts for every baked dataset (audio analysis, GPT-2 tokens and attention, USDA nutrients, the lycopene spectrum, and so on), with the generated JSON committed to the repo.
5. `README.md`: how to run it, the controls, data sources with citations, known limitations, and the performance figures you measured.
6. **Strongly recommended:** a deterministic **offline render mode** (`?render=1`) that steps time at exactly 1/60 s per frame, captures 1920×1080 frames (WebCodecs or PNG sequence), and includes a script that muxes them with the audio into an MP4 using ffmpeg.

## 5. Technical Requirements

### 5.1 Playback and sync
- The master clock is the **Web Audio API** (`AudioContext` plus a decoded `AudioBuffer`). All animation is driven by audio time, **never by accumulated frame deltas**.
- Browsers block autoplay, so show a minimal, on-brand "click to run `world.execute(me);`" start screen.
- Pausing, seeking, and scrubbing must keep the picture correct.

### 5.2 Determinism
- Every scene is, as far as possible, a **pure function of time `t`**: `render(t)` gives the same image regardless of how playback got there.
- Seed every random generator (e.g. mulberry32 with a fixed seed per scene).
- Stateful simulations (sand grains, fracture, sorting, process trees) must re-simulate deterministically from the start of their scene when you seek into them, using a fixed-step catch-up loop.

### 5.3 Architecture
- A scene manager where each section of §7 is its own module exposing `init / enter(t) / update(t, audio) / exit / dispose`.
- A transition system (cuts, crossfades, glitch wipes, match-cuts) driven by `cues.json`.
- A shared audio-analysis bus that gives every scene real-time FFT bands, RMS, onset flags, and the beat phase.
- A post-processing chain (bloom, chromatic aberration, film grain, vignette, CRT/scanline where it fits, tone mapping), each effect tuned per scene. Keep it tasteful, never on maximum everywhere.
- Free all GPU resources on scene exit. No leaks across a full playthrough.

### 5.4 Rendering technology
- WebGL2 through three.js. Use GPGPU (`GPUComputationRenderer` or custom ping-pong render targets) for particle systems with ≥ 10⁵ elements.
- Use ray marching / SDF shaders for implicit surfaces and megastructures.
- **Math typesetting:** KaTeX, rendered to textures or overlaid in DOM, for every equation. Use SDF text (e.g. troika-three-text) for 3D typography. Pick a monospace font (JetBrains Mono or IBM Plex Mono) for code and a serif for math.

### 5.5 Lyrics on screen
- Show every lyric line, timed to `cues.json`, as typography that belongs to each scene: terminal output, code tokens, labels on diagrams, and so on.
- Each **CAPITALIZED keyword** is the visual hit of its line: it triggers the main event of that shot.
- `L` toggles the lyrics.

### 5.6 Developer controls
- `?t=SECONDS` starts playback at a given time, and `?scene=ID` jumps to a section.
- `H` toggles a debug HUD showing time, the current cue and section, fps, frame time, draw calls, and GPU memory.
- `Space` toggles play/pause, `←/→` seeks ±5 s, and `F` toggles fullscreen.

### 5.7 Hygiene
- The console stays free of unintended warnings and errors.
- The only errors allowed are the **deliberate** ones in S10 ILLEGAL ARGUMENTS, and those must be caught and displayed.

## 6. Art Direction (default; refine it, but stay consistent)

- **Base palette:** deep near-black backgrounds with phosphor-white linework.
- **Recurring accent palette:** Oliver Byrne's *Euclid* (1847) red, yellow, and blue. Introduce it in S03 and let it return throughout the film as the "signature" of the simulated being.
- **Emotional arc:**
  - S01–S04: orderly creation and curiosity.
  - S05–S07: playful and warm.
  - S08: intimacy, then loss.
  - S09–S12: fragmentation, corruption, rage, and execution.
  - S13: cold aftermath.
  - S14: tender and fragile.
  - S15: quiet death.
- **Motifs that recur across sections:**
  - The particle count `N` (see S01/S15).
  - The lattice megastructure (S02 builds it, S11 CRASH destroys it).
  - The GPT-2 token stream (S05 introduces it, S10 overflows it).
- Camera work should feel deliberate: motivated moves, consistent focal-length logic, and match-cuts between related shapes (circle → cardioid, sine → Lissajous, and so on).
- **Do not copy the official MV.** This must be an original interpretation.

## 7. Shot List (follows the lyrics in order)

**Lyrics source:** `./LYRICS.txt` has 86 lines, verified and authoritative, in the user's original order. Line numbers (`L1`, `L2`, …) below refer to that file. Use the text verbatim. The original Chinese brief, including the Chinese translation, is kept in `./PROMPT.original.zh.md`.

Each section lists its **lyric span** and its **required visuals**. Items marked *(suggestion)* are not in the original brief and may be refined. Everything else is mandatory.

### S01 BOOT: intro instrumental + L1–L6
- **PCB traces.** Copper routing grows across a circuit board in 45° segments, with vias and pads. Current pulses run along the traces on the beat. "Power line" (L1) energizes the board.
- **The five Platonic solids** (tetrahedron, cube, octahedron, dodecahedron, icosahedron) are created as objects at "OBJECT CREATION" (L4).
  - Each is labeled with live counts that satisfy **V − E + F = 2**: 4−6+4, 8−12+6, 6−12+8, 20−30+12, 12−30+20.
  - Count the vertices, edges, and faces as they appear.
- **He (Kaiming) initialization.** At "INITIALIZATION" (L6), a weight matrix fills with samples from **N(0, 2/n_in)**.
  - Show the histogram converging to that Gaussian.
  - Print the counter **N = 262144** (= 512², which is also the GPGPU particle budget) *(suggestion: this sets up the S15 bookend)*.

### S02 TITLE: L7–L8
- A **three-armed spiral galaxy** made of GPU particles (logarithmic-spiral density waves with differential rotation).
- A **ray-marched lattice megastructure:** an infinite SDF lattice (repeated domain, beams and nodes) with depth fog and soft shadows.
- The title `world.execute(me);` resolves at "SIMULATION" (L8).

### S03 DEFINITIONS: L9–L16
- **Points and DIMENSION (L9–L10):** a plate in the style of **Oliver Byrne's 1847 *Euclid***, with flat red, yellow, and blue shapes, black lines, and a cream page. It is then extruded through dimensions: point → line → plane → solid.
- **Circle and CIRCUMFERENCE (L11–L12):** the unit circle **x² + y² = 1**, drawn exactly. The circumference unrolls to length 2π.
- **Sine and TANGENTS (L13–L14):** **sin θ**, with its tangent lines drawn densely enough that their **envelope** traces the curve itself.
- **Infinity and LIMITATIONS (L15–L16):**
  - An **ε–N limit:** an ε-band around the limit L, with the first index N after which every term stays inside it. As ε shrinks, N grows.
  - Then **floating-point quantization at 2⁵³**: at 2⁵³ the spacing of float64 values becomes 2, so integers start skipping. Compute this live in JS (`2**53 + 1 === 2**53`) and show the number line breaking into a staircase.

### S04 ELECTRICITY AND TIME: L17–L24
- **AC to DC (L17–L18):**
  - A **dielectric-breakdown electric arc** labeled **E = V/ε** (ε = the vanishing gap). Use a branching discharge, e.g. a dielectric-breakdown-model or Lichtenberg-style growth.
  - Then **full-wave rectification:** sin t → |sin t| → an **RC-filtered** DC line with visible ripple.
- **Blind my vision (L19):** **diffraction starbursts from a six-blade aperture.** A 6-blade (even-count) iris gives a **6-point** star. Compute it as the Fourier transform of the hexagonal aperture, or approximate it convincingly, and close the iris on "blind."
- **So dizzy (L20):** a **Vogel sunflower spiral** with **r = c√n, θ = n · 137.508°**, rotating so the Fibonacci parastichies swim.
- **A.D to B.C (L21–L22):** time runs backward. All clocks and counters in the frame reverse *(suggestion)*.
- **Unite so deeply (L23–L24):** a **binary inspiral** with separation **a ∝ (t_c − t)^{1/4}**.
  - Make the orbital frequency rise accordingly (gravitational-wave chirp, f ∝ (t_c − t)^{−3/8}).
  - Time the merger flash to land exactly on the last syllable of L24.

### S05 CHORUS 1: L25–L32
- **A Transformer made visible.**
  - Tokenize the lyrics with the **real GPT-2 BPE tokenizer** (e.g. `tiktoken` `gpt2` encoding) and show the real token strings and IDs.
  - Show **attention patterns extracted from a real GPT-2 small (124M) forward pass**, baked offline by `tools/` into JSON, with specific layer and head indices labeled.
  - **No fabricated token IDs or attention weights.**
- **An RLHF reward curve:** reward rising and saturating under a KL penalty, peaking on "SATISFACTION" (L28).
- **A spectrum city:** buildings extruded from the live FFT of the song, with the camera flying through. "EXECUTION" (L30) triggers the first `execute` call.

### S06 EVERYTHING IS A POINT: L33–L40
- **Eggplant and NUTRIENTS (L33–L34):** a **Sankey flow diagram** of raw eggplant's nutrients per 100 g, using **USDA FoodData Central** values. Cite the FDC ID in the README and on screen in small type.
- **Tomato and ANTIOXIDANTS (L35–L36):** the **absorption spectrum of lycopene** with peaks at **444 / 472 / 503 nm** (472 nm the strongest). Plot it on a wavelength axis whose colors are physically correct.
- **Tabby cat and ENJOYMENT (L37–L38):** a **Schrödinger superposition** **(|alive⟩ + |dead⟩)/√2**, shown as a cat rendered in two interfering states whose amplitudes are 1/√2 each. Use a Bloch sphere or probability bars. The purr is a visible vibration.
- **God and EXISTENCE (L39–L40):** a **∃! uniqueness proof**, `∃x (P(x) ∧ ∀y (P(y) → y = x))`, typeset and proven step by step: existence first, then uniqueness. The final QED lands on "EXISTENCE."

### S07 SWAP: L41–L48
- **F → M (L42):** ASCII `F` = `0x46` = `01000110` and `M` = `0x4D` = `01001101`. Their XOR is `00001011`, so **exactly 3 bits flip**. Animate those three flips.
- **AM → PM (L44):** **a 12-hour clock as a double cover of the day.** The 24-hour circle wraps twice around the 12-hour dial (the map z ↦ z² on S¹), shown as a helix projected onto the dial.
- **S → M (L46):** **the braid-group generator σ₁**: strands 1 and 2 cross over, with role labels swapping.
- **The trance (L47–L48):**
  - **Moiré patterns** from two rotating or scaling line gratings.
  - **Superellipses** |x|ⁿ + |y|ⁿ = rⁿ, with n sweeping through the range (astroid → diamond → circle → squircle → near-square) and the current n shown live.

### S08 VIBRATION, then ISOLATION: L49–L58
- **VIBRATIONS (L49–L50):**
  - **Chladni figures from one million (10⁶) sand grains**, simulated on the GPU. Grains drift toward the nodal lines of a plate mode, and the mode changes with the music.
  - **Lissajous figures** whose frequency ratios follow the melody.
- **COMPLETION (L51–L52):** the circular-membrane mode **J₄(j₄,₅ r) · cos 4θ**, where **j₄,₅ ≈ 20.8269** is the 5th zero of J₄ (the first five zeros are 7.5883, 11.0647, 14.3725, 17.6160, 20.8269). It shows 5 radial rings and 8 angular lobes, height-mapped in 3D.
- **ISOLATION (L53–L58)** *(suggestion: this span was unassigned in the brief)*:
  - Each "You have left" scatters a fifth of the grains off the plate.
  - On "ISOLATION," exactly one grain remains in an empty frame.

### S09 FRAGMENTS: L59–L62
- **Memory defragmentation:** a heap map of colored blocks being compacted, in the style of an old disk defragmenter but showing RAM addresses.
- **Voronoi fracture:** a scene object shatters into Voronoi cells.
- **Dijkstra cracks:** cracks spread across the surface as shortest-path trees on a weighted graph, with wavefront order visible. Erasing "pointless FRAGMENTS" (L60) fails, leaving L62 "DISHEARTENED."

### S10 ILLEGAL ARGUMENTS: L63–L64
- **Real engine errors.** Actually trigger real JavaScript exceptions at runtime and render each caught `error.name`, `message`, and **real `error.stack`** as they happen:
  - `new Array(-1)` → `RangeError`
  - `null.x` → `TypeError`
  - `BigInt(1.5)`
  - `JSON.parse('{')`
  - deep recursion
- **IEEE-754 degradation:** precision loss (`0.1 + 0.2`), then overflow (`Number.MAX_VALUE * 2 → Infinity`), then `Infinity − Infinity → NaN`, with NaN corrupting the scene's uniforms.
- **Context window overflow:** the S05 token stream fills GPT-2's **n_ctx = 1024** tokens, then overflows. Old tokens are truncated, with the counter shown going past 1024 / 1024.

### S11 CRASH: the transition from L64 into L65
- Work out from the audio whether there is an instrumental gap between L64 and L65.
  - If there is, the crash fills it.
  - If there isn't, the crash is a violent glitch of 2 seconds or less that overlaps the start of L65.
- **Lattice collapse:** the S02 megastructure buckles and falls apart (reverse domain repetition, beams failing).
- **GPU pixel sorting:** the current frame is pixel-sorted **on the GPU** (bitonic or odd–even transposition sort in fragment-shader passes), with luminance thresholds driven by the audio.
- **Training divergence:** a loss curve explodes and its values turn to `NaN`. NaN pixels show as hard black/magenta corruption.

### S12 EXECUTION: L65–L69
- **The fork bomb** `:(){ :|:& };:` is typed into a terminal. Its process tree grows into a **3D H-tree**:
  - Each generation branches along alternating x/y/z axes.
  - Each generation's segments are scaled by 2^{−1/3}, which keeps the tree space-filling.
- **Each of the 12 sung "EXECUTION"s (L65–L67) is one fork generation:** 1 → 2 → 4 → … → **4096** (= 2¹²) processes, with a live PID counter.
- **The cut rate doubles with each generation:** shot cuts and split-screen tiles double, capped at one cut per frame or a 64×64 tile grid.
- **L68 "EIN DOS TROIS NE FEM LIU":** a six-step countdown on six beats.
- **L69 "EXECUTION":** `SIGKILL`. All 4096 processes die at once, then silence and black.

### S13 DARK CHORUS: L70–L77
- **Dying ReLUs:** a neural network where **a = max(0, z)**. Neurons whose pre-activation stays negative go permanently dark one by one, spreading layer by layer until almost the whole network is dead.
- **Gravitational collapse / free fall:** structures from earlier sections fall under **h = h_c − ½ g τ²**. They hit the floor on "trapped" (L76–L77).
- Callbacks: this section mirrors S05 (same camera grammar, inverted palette).

### S14 LOVE: L78–L85
- **Nine distinct heart curves**, presented as answers in an exam ("Question me", L80–L81). They must include:
  - the cardioid **r = 1 − sin θ**
  - the implicit heart **(x² + y² − 1)³ − x² y³ = 0**
  - the parametric heart x = 16 sin³t, y = 13 cos t − 5 cos 2t − 2 cos 3t − cos 4t
  - six more distinct, correctly rendered heart curves of your choice, each labeled with its equation
- **Fourier epicycles** (a DFT of the parametric heart) drawing the heart with rotating circles, on "algebraic expression of LO-O-OVE" (L82).
- **The Taubin heart surface:** **(x² + (9/4) y² + z² − 1)³ − x² z³ − (9/80) y² z³ = 0**, ray-marched as a glossy 3D surface.
- **"Though you are free / I am trapped" (L83–L85):** a single point escapes the heart while the camera stays trapped inside the surface.

### S15 SHUTDOWN: L86 + outro to the end of the audio
- **The S01 boot sequence plays in reverse:** solids un-create, traces retract, and the weights histogram flattens.
- **N: 262144 → 1:** the particle counter halves 18 times (2¹⁸ → 2⁰). L86 "EXECUTION" lands on the final step.
- **A cursor:** a single blinking terminal cursor on black, holding until the last sample of the audio.

## 8. Correctness Checklist (verify each item and record it in `docs/VERIFICATION.md`)

| Item | Required value |
| :--- | :--- |
| Platonic-solid V/E/F | (4,6,4) (8,12,6) (6,12,8) (20,30,12) (12,30,20), all V−E+F=2 |
| He init | N(0, 2/n_in), i.e. std = √(2/n_in) |
| float64 spacing at 2⁵³ | 2; `2**53 + 1 === 2**53` is `true` |
| Vogel spiral | r = c√n, θ = n·137.508° |
| Inspiral | a ∝ (t_c − t)^{1/4}; f ∝ (t_c − t)^{−3/8} |
| Aperture | 6 blades → 6-point star |
| Lycopene peaks | 444 / 472 / 503 nm |
| F→M | 0x46 XOR 0x4D = 0x0B → popcount 3 |
| j₄,₅ | ≈ 20.8269 |
| GPT-2 | real BPE tokens; n_ctx = 1024; real attention from GPT-2 small |
| Fork bomb | 12 doublings → 4096 = 2¹² |
| Shutdown counter | 262144 = 2¹⁸ → 1 in 18 halvings |
| Taubin heart | (x² + 9/4·y² + z² − 1)³ − x²z³ − 9/80·y²z³ = 0 |

## 9. Workflow

1. **Audio analysis:**
   - Decode the audio with ffmpeg.
   - Detect onsets, beats, downbeats, and BPM (e.g. a Python venv with librosa or aubio).
   - Align each line of `LYRICS.txt` to a vocal onset, and build an in-browser **tap-to-sync tool** for refining the result to the nearest frame.
   - Write `cues.json`.
2. **Shot list:** write `docs/SHOTLIST.md` with exact timestamps for every section, line, and keyword hit.
3. **Engine:** clock, scene manager, transitions, audio bus, post-processing, debug HUD, URL params, and render mode.
4. **Scenes:** implement S01–S15 one at a time. After each, capture screenshots at its key timestamps with a headless browser (Playwright, `?t=`), review them critically against this spec, and iterate until each scene meets §2.
5. **Full passes:** watch the whole film end to end several times, fixing sync, pacing, transitions, colour continuity, performance, and memory.
6. **Final:** production build, offline render to MP4 (if implemented), README, and VERIFICATION.

## 10. Acceptance Criteria

- [ ] Plays the full 211.94 s track with no frame drops below 55 fps at 1080p on the target hardware.
- [ ] Every line in `LYRICS.txt` appears on screen at the right time, with keyword hits synced to within one frame.
- [ ] Every visual item in §7 is present, in order, and recognizable without explanation.
- [ ] Every item in §8 is verified and documented.
- [ ] Seeking to any `?t=` gives the same frame as continuous playback.
- [ ] No unintended console errors; no GPU memory growth across a full playthrough.
- [ ] No placeholder assets, no TODOs, no "simplified for now."

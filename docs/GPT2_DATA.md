# GPT-2 tokens and attention data

`src/data/gpt2-attention.json` contains **real GPT-2 byte-level BPE tokens and real causal attention from one GPT-2 small forward pass**. Nothing in the token IDs or attention matrices is fabricated, sampled, synthesized, or renormalized for display.

## Source passage

The input is the exact contents of `LYRICS.txt` lines **L25–L32**, including all line breaks and the final newline:

```text
If I can
If I can give you all the STIMULATIONS
Then I can
Then I can be your only SATISFACTION
If I can make you happy
I will run the EXECUTION
Though we are trapped
In this strange strange SIMULATION
```

The checkpoint's tokenizer encodes this passage into **59 tokens** with `add_special_tokens=False`. Decoding those 59 IDs reproduces `source.exactText` exactly. The JSON also stores each token's original line number and character span, plus token spans for the four capitalized keywords.

GPT-2 vocabulary strings use the tokenizer's visible byte-level convention: `Ġ` represents a leading space and `Ċ` represents a newline. The `decoded` field contains the actual displayed piece, so token 1 is `ĠI` / `" I"` and each line-ending token is `Ċ` / `"\n"`.

## Model and checkpoint

| Property | Value |
| :--- | :--- |
| Checkpoint | [`openai-community/gpt2`](https://huggingface.co/openai-community/gpt2) |
| Immutable revision | `607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| Architecture | `GPT2LMHeadModel`, GPT-2 small, 124M |
| Parameters | 124,439,808 |
| Layers / heads / width | 12 / 12 / 768 |
| Vocabulary | 50,257 |
| Context length | **`n_ctx = 1024`** (`n_positions` in the config) |
| Weights | `model.safetensors`, 160 F32 tensors |
| Safetensors SHA-256 | `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707` |
| Attention implementation | PyTorch `eager` |
| Precision / device | float32 / CPU |

The model is loaded with `use_safetensors=True`, so the PyTorch pickle checkpoint is not used. Tokenizer files and model weights come from the same pinned commit. The forward call uses evaluation mode, `torch.inference_mode()`, deterministic algorithms, `use_cache=False`, `output_attentions=True`, and `output_hidden_states=True`.

## Stored attention

Fifteen complete **59 × 59** query-by-key matrices are stored:

- Layers: **0, 5, 11**
- Heads per layer: **0, 1, 4, 7, 11**
- Indices: zero-based
- Keys: `L00-H00` … `L11-H11`
- Stored values: **52,215** unrounded float32 values serialized as JSON numbers
- File size: 682,689 bytes

For a matrix key, `matrix[q][k]` is the attention from query token `q` to key token `k`. Only `k <= q` is visible. Every matrix is stored in full, including the exact zeros above the causal diagonal. Layer and head labels are in `metadata.headLabels`; `metadata.attentionKeysInOrder` defines iteration order.

Example rendering access:

```js
const data = await fetch('/data/gpt2-attention.json').then(r => r.json());
const key = 'L05-H07';
const weights = data.attention[key];
const probability = weights[queryIndex][keyIndex]; // 0 for keyIndex > queryIndex
```

The context window is 1024, but this passage uses only 59 positions. The JSON intentionally stores selected heads rather than all 144 layer/head combinations; each stored head still contains the complete passage matrix.

## Validation

The baker validates both the source tensors and the numbers after JSON serialization and after the final file is written.

| Check | Result |
| :--- | :--- |
| Token IDs decode to the exact L25–L32 text | Pass |
| Concatenated decoded token pieces equal the source text | Pass |
| No special tokens added | Pass |
| All attention values finite | Pass |
| All attention values in `[0, 1]` | Pass; observed range `0.0`–`1.0` |
| Every attention row sums to one | Pass |
| Maximum absolute row-sum error | `2.384185791015625e-7` |
| Row-sum tolerance | `2e-6` |
| Future attention (`k > q`) | Exactly zero in every stored head |
| Non-zero future weights | 0 |
| Matrix shape | 59 × 59 for all 15 heads |
| Safetensors dtype | F32 only |
| Repeated CPU bake | Byte-identical JSON SHA-256 |

Machine-readable results and per-head maxima are under `validation` in the JSON. The project-wide `npm run verify:data` command also checks that the token sequence is populated, `metadata.n_ctx` is 1024, and attention values are finite probabilities; the baker performs the stricter causal, row-sum, decoding, shape, and provenance checks above.

## Reproduce

Tested with Python 3.14.10. Dependencies and the model cache live outside the repository in `/tmp/opencode`:

```bash
python3.14 -m venv /tmp/opencode/gpt2-venv
/tmp/opencode/gpt2-venv/bin/python -m pip install --upgrade pip
/tmp/opencode/gpt2-venv/bin/python -m pip install \
  'torch==2.15.0+cpu' --index-url https://download.pytorch.org/whl/cpu
/tmp/opencode/gpt2-venv/bin/python -m pip install \
  'transformers==4.57.6' 'safetensors==0.6.2'

cd /home/CPlus/Archive/HungerG
/tmp/opencode/gpt2-venv/bin/python tools/bake_gpt2.py
```

The first run downloads only the required tokenizer/config files and `model.safetensors` from the pinned revision into `/tmp/opencode/gpt2-cache`. Subsequent runs can require a complete local cache and avoid network access:

```bash
/tmp/opencode/gpt2-venv/bin/python tools/bake_gpt2.py --offline
```

The default command regenerates `src/data/gpt2-attention.json` atomically. `--layers`, `--heads`, `--start-line`, `--end-line`, `--threads`, `--cache-dir`, and `--output` are available for deliberate variants; the defaults are the committed dataset. Exact cross-platform numerical reproduction should use the pinned CPU/eager environment, since another backend can make different floating-point rounding choices.

## Integrity hashes

```text
tools/bake_gpt2.py
b5d4c776c651068e6de1dfa78f2161e72cde7b0b61b8943b685f7260c499a616

src/data/gpt2-attention.json
8c6f99f42c8adf4b8d4e0a82a3729d03262796452c05b2610a74f5abf7b63bf1
```

The JSON additionally records the baker's own SHA-256, complete `LYRICS.txt` SHA-256, exact-excerpt SHA-256, checkpoint revision, safetensors SHA-256, and package versions.

## References

- Hugging Face checkpoint and tokenizer files: <https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e>
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019: <https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf>
- Lyric source: the repository's authoritative `LYRICS.txt`, L25–L32.

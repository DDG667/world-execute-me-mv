#!/usr/bin/env python3
"""Bake real GPT-2 BPE tokens and eager causal attention for the chorus.

Defaults reproduce src/data/gpt2-attention.json from LYRICS.txt lines 25-32.
The model and tokenizer are pinned to an immutable Hugging Face commit, and
only the checkpoint's safetensors weights are loaded. No values are sampled,
synthesized, masked after the fact, or normalized after the forward pass.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import platform
import re
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any, Sequence

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL_REPO = "openai-community/gpt2"
MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
DEFAULT_LAYERS = (0, 5, 11)
DEFAULT_HEADS = (0, 1, 4, 7, 11)
ROW_SUM_TOLERANCE = 2e-6
MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "vocab.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_version(name: str) -> str:
    try:
        return version(name)
    except Exception:
        return "unknown"


def head_key(layer: int, head: int) -> str:
    return f"L{layer:02d}-H{head:02d}"


def validate_tensor_attention(
    matrix: torch.Tensor, sequence_length: int, label: str
) -> dict[str, Any]:
    require(matrix.shape == (sequence_length, sequence_length), f"{label}: wrong shape")
    require(torch.isfinite(matrix).all().item(), f"{label}: non-finite attention")
    minimum = float(matrix.min().item())
    maximum = float(matrix.max().item())
    require(minimum >= 0.0, f"{label}: negative attention ({minimum})")
    require(maximum <= 1.0, f"{label}: attention above one ({maximum})")
    future = torch.triu(matrix, diagonal=1)
    future_count = int(torch.count_nonzero(future).item())
    require(future_count == 0, f"{label}: {future_count} non-zero future weights")
    row_error = float((matrix.sum(dim=1) - 1.0).abs().max().item())
    require(row_error <= ROW_SUM_TOLERANCE, f"{label}: row sums differ by {row_error}")
    return {
        "shape": [sequence_length, sequence_length],
        "minimum": minimum,
        "maximum": maximum,
        "maxRowSumAbsoluteError": row_error,
        "maxFutureAbsoluteWeight": float(future.abs().max().item()),
        "nonzeroFutureWeights": future_count,
    }


def validate_serialized_attention(
    payload: dict[str, Any], layers: Sequence[int], heads: Sequence[int]
) -> None:
    """Independently check the JSON numbers, not just the source tensors."""
    tokens = payload["tokens"]
    ids = [token["id"] for token in tokens]
    require(ids == payload["input"]["tokenIds"], "serialized token IDs disagree")
    require(payload["input"]["decodedText"] == payload["source"]["exactText"], "text mismatch")
    require("".join(token["decoded"] for token in tokens) == payload["source"]["exactText"], "token pieces disagree")
    require(
        all(payload["source"]["startLine"] <= token["line"] <= payload["source"]["endLine"] for token in tokens),
        "token source line is outside the excerpt",
    )
    expected_keys = [head_key(layer, head) for layer in layers for head in heads]
    require(list(payload["attention"]) == expected_keys, "serialized head keys disagree")
    n = len(tokens)
    global_minimum = math.inf
    global_maximum = -math.inf
    global_row_error = 0.0
    for key in expected_keys:
        matrix = payload["attention"][key]
        require(len(matrix) == n and all(len(row) == n for row in matrix), f"{key}: bad JSON shape")
        for query, row in enumerate(matrix):
            require(all(isinstance(value, (int, float)) for value in row), f"{key}: non-number")
            require(all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in row), f"{key}: bad probability")
            require(all(value == 0.0 for value in row[query + 1 :]), f"{key}: future weight")
            row_error = abs(math.fsum(row) - 1.0)
            global_row_error = max(global_row_error, row_error)
            global_minimum = min(global_minimum, min(row))
            global_maximum = max(global_maximum, max(row))
    require(global_row_error <= ROW_SUM_TOLERANCE, "serialized rows are not normalized")
    require(
        math.isclose(
            global_minimum,
            payload["validation"]["minimumAttentionWeight"],
            rel_tol=0.0,
            abs_tol=1e-15,
        ),
        "serialized minimum disagrees",
    )
    require(
        math.isclose(
            global_maximum,
            payload["validation"]["maximumAttentionWeight"],
            rel_tol=0.0,
            abs_tol=1e-15,
        ),
        "serialized maximum disagrees",
    )


def excerpt_metadata(
    lyrics_path: Path, start_line: int, end_line: int
) -> tuple[str, list[str]]:
    raw = lyrics_path.read_bytes()
    require(not raw.startswith(b"\xef\xbb\xbf"), "LYRICS.txt must not have a UTF-8 BOM")
    lines = raw.decode("utf-8").splitlines(keepends=True)
    require(1 <= start_line <= end_line <= len(lines), "invalid lyric line range")
    excerpt = "".join(lines[start_line - 1 : end_line])
    require(excerpt != "", "empty lyric excerpt")
    return excerpt, lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lyrics", type=Path, default=ROOT / "LYRICS.txt")
    parser.add_argument("--output", type=Path, default=ROOT / "src/data/gpt2-attention.json")
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/opencode/gpt2-cache"))
    parser.add_argument("--start-line", type=int, default=25)
    parser.add_argument("--end-line", type=int, default=32)
    parser.add_argument("--layers", type=int, nargs="+", default=list(DEFAULT_LAYERS))
    parser.add_argument("--heads", type=int, nargs="+", default=list(DEFAULT_HEADS))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--offline", action="store_true", help="require an already complete model cache")
    args = parser.parse_args()

    require(args.threads >= 1, "--threads must be positive")
    require(len(set(args.layers)) == len(args.layers), "duplicate layer")
    require(len(set(args.heads)) == len(args.heads), "duplicate head")
    require(all(layer >= 0 for layer in args.layers), "negative layer")
    require(all(head >= 0 for head in args.heads), "negative head")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    excerpt, lyric_lines = excerpt_metadata(args.lyrics, args.start_line, args.end_line)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading/checking {MODEL_REPO} at {MODEL_REVISION}", file=sys.stderr)
    snapshot = Path(
        snapshot_download(
            repo_id=MODEL_REPO,
            revision=MODEL_REVISION,
            cache_dir=str(args.cache_dir),
            allow_patterns=list(MODEL_FILES),
            max_workers=8,
            local_files_only=args.offline,
        )
    )
    require(snapshot.name == MODEL_REVISION, "snapshot is not the pinned model commit")
    weights_path = snapshot / "model.safetensors"
    require(weights_path.is_file(), "safetensors checkpoint is missing")

    print("Loading tokenizer and GPT-2 small with eager attention", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()
    config = model.config
    require(config.model_type == "gpt2", "checkpoint is not GPT-2")
    require(config.n_positions == 1024, "GPT-2 context length is not 1024")
    require(config.n_layer == 12 and config.n_head == 12, "not GPT-2 small's 12x12 attention")
    require(config.n_embd == 768, "not GPT-2 small's 768-dimensional model")
    require(all(layer < config.n_layer for layer in args.layers), "layer outside checkpoint")
    require(all(head < config.n_head for head in args.heads), "head outside checkpoint")
    require(model.num_parameters() == 124_439_808, "unexpected GPT-2 small parameter count")

    encoded = tokenizer(
        excerpt,
        add_special_tokens=False,
        return_attention_mask=False,
        return_token_type_ids=False,
        return_offsets_mapping=True,
    )
    token_ids = [int(token_id) for token_id in encoded["input_ids"]]
    offsets = encoded["offset_mapping"]
    sequence_length = len(token_ids)
    require(1 <= sequence_length <= config.n_positions, "excerpt exceeds GPT-2 context")
    decoded_text = tokenizer.decode(token_ids, clean_up_tokenization_spaces=False)
    require(decoded_text == excerpt, "GPT-2 token IDs do not decode to the exact excerpt")
    require(len(offsets) == sequence_length, "tokenizer offset count mismatch")

    excerpt_line_starts: list[int] = []
    running_offset = 0
    for selected_line in lyric_lines[args.start_line - 1 : args.end_line]:
        excerpt_line_starts.append(running_offset)
        running_offset += len(selected_line)

    tokens: list[dict[str, Any]] = []
    for index, (token_id, (char_start, char_end)) in enumerate(zip(token_ids, offsets)):
        line_index = bisect.bisect_right(excerpt_line_starts, char_start) - 1
        tokens.append(
            {
                "index": index,
                "id": token_id,
                "string": tokenizer.convert_ids_to_tokens(token_id),
                "decoded": tokenizer.decode([token_id], clean_up_tokenization_spaces=False),
                "line": args.start_line + line_index,
                "charStart": char_start,
                "charEnd": char_end,
            }
        )

    keywords: list[dict[str, Any]] = []
    running_offset = 0
    for selected_line in lyric_lines[args.start_line - 1 : args.end_line]:
        for match in re.finditer(r"\b[A-Z][A-Z.]+\b", selected_line):
            keyword_start = running_offset + match.start()
            keyword_end = running_offset + match.end()
            token_indices = [
                index
                for index, (start, end) in enumerate(offsets)
                if start < keyword_end and end > keyword_start
            ]
            require(bool(token_indices), f"keyword has no tokens: {match.group()}")
            keywords.append(
                {
                    "line": args.start_line + len(excerpt_line_starts) - 1,
                    "text": match.group(),
                    "charStart": keyword_start,
                    "charEnd": keyword_end,
                    "tokenStart": token_indices[0],
                    "tokenEndExclusive": token_indices[-1] + 1,
                }
            )
        running_offset += len(selected_line)

    input_ids = torch.tensor([token_ids], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    print(f"Running one real causal forward pass over {sequence_length} tokens", file=sys.stderr)
    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_attentions=True,
            output_hidden_states=True,
            return_dict=True,
        )
    require(outputs.logits.shape == (1, sequence_length, config.vocab_size), "bad logits shape")
    require(outputs.hidden_states is not None, "hidden states were not returned")
    require(len(outputs.hidden_states) == config.n_layer + 1, "bad hidden-state count")
    require(outputs.attentions is not None, "eager attention was not returned")
    require(len(outputs.attentions) == config.n_layer, "bad attention layer count")

    attention: dict[str, list[list[float]]] = {}
    per_head: dict[str, dict[str, Any]] = {}
    head_labels: dict[str, str] = {}
    for layer in args.layers:
        for head in args.heads:
            key = head_key(layer, head)
            require(
                outputs.attentions[layer].shape == (1, config.n_head, sequence_length, sequence_length),
                f"{key}: bad forward-pass attention shape",
            )
            matrix = outputs.attentions[layer][0, head].detach().float().cpu()
            per_head[key] = validate_tensor_attention(matrix, sequence_length, key)
            attention[key] = matrix.tolist()
            head_labels[key] = f"GPT-2 small / layer {layer} / head {head} (zero-based)"

    with safe_open(weights_path, framework="pt", device="cpu") as checkpoint:
        tensor_names = list(checkpoint.keys())
        tensor_dtypes = sorted({checkpoint.get_slice(name).get_dtype() for name in tensor_names})
    require(tensor_dtypes == ["F32"], f"unexpected checkpoint dtypes: {tensor_dtypes}")

    baker_path = Path(__file__).resolve()
    metadata = {
        "schemaVersion": 1,
        "description": "Exact GPT-2 byte-level BPE tokens and real eager causal attention from one GPT-2 small forward pass.",
        "n_ctx": config.n_positions,
        "n_layer": config.n_layer,
        "n_head": config.n_head,
        "n_embd": config.n_embd,
        "vocabSize": config.vocab_size,
        "parameterCount": model.num_parameters(),
        "modelSizeLabel": "124M",
        "checkpoint": MODEL_REPO,
        "checkpointRevision": MODEL_REVISION,
        "checkpointUrl": f"https://huggingface.co/{MODEL_REPO}/tree/{MODEL_REVISION}",
        "weightFile": "model.safetensors",
        "weightFileSha256": sha256_file(weights_path),
        "weightTensorCount": len(tensor_names),
        "weightTensorDtypes": tensor_dtypes,
        "loadedWithSafetensors": True,
        "modelClass": model.__class__.__name__,
        "tokenizer": MODEL_REPO,
        "tokenizerRevision": MODEL_REVISION,
        "tokenizerKind": "GPT-2 byte-level BPE",
        "addSpecialTokens": False,
        "selectedLayers": args.layers,
        "selectedHeads": args.heads,
        "headLabels": head_labels,
        "attentionKeysInOrder": list(attention),
        "attentionShape": [sequence_length, sequence_length],
        "attentionLayout": "weights[query_index][key_index]; only key_index <= query_index is visible",
        "attentionImplementation": "eager",
        "attentionStorage": "Unrounded float32 values serialized directly as JSON numbers",
        "outputAttentions": True,
        "outputHiddenStates": True,
        "useCache": False,
    }
    minimum = min(stats["minimum"] for stats in per_head.values())
    maximum = max(stats["maximum"] for stats in per_head.values())
    max_row_error = max(stats["maxRowSumAbsoluteError"] for stats in per_head.values())
    payload: dict[str, Any] = {
        "metadata": metadata,
        "source": {
            "file": "LYRICS.txt",
            "fileSha256": sha256_file(args.lyrics),
            "startLine": args.start_line,
            "endLine": args.end_line,
            "lineRangeLabel": f"L{args.start_line}-L{args.end_line}",
            "exactText": excerpt,
            "excerptSha256": hashlib.sha256(excerpt.encode("utf-8")).hexdigest(),
            "trailingNewlineIncluded": excerpt.endswith("\n"),
        },
        "input": {
            "tokenIds": token_ids,
            "tokenCount": sequence_length,
            "decodedText": decoded_text,
            "decodeMatchesExactText": decoded_text == excerpt,
            "offsetReference": "charStart/charEnd are zero-based character offsets into source.exactText",
            "keywords": keywords,
        },
        "tokens": tokens,
        "attention": attention,
        "validation": {
            "status": "passed",
            "tokenIdsDecodeExactly": True,
            "noSpecialTokensAdded": True,
            "allWeightsFinite": True,
            "allWeightsInUnitInterval": True,
            "causalFutureWeightsExactlyZero": True,
            "allRowsSumToOne": True,
            "rowSumAbsoluteTolerance": ROW_SUM_TOLERANCE,
            "minimumAttentionWeight": minimum,
            "maximumAttentionWeight": maximum,
            "maxRowSumAbsoluteError": max_row_error,
            "nonzeroFutureWeights": sum(stats["nonzeroFutureWeights"] for stats in per_head.values()),
            "selectedHeadCount": len(per_head),
            "storedValueCount": len(per_head) * sequence_length * sequence_length,
            "perHead": per_head,
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": package_version("transformers"),
            "tokenizers": package_version("tokenizers"),
            "safetensors": package_version("safetensors"),
            "huggingfaceHub": package_version("huggingface-hub"),
            "numpy": package_version("numpy"),
            "device": "cpu",
            "torchThreads": args.threads,
            "evaluationMode": not model.training,
            "inferenceMode": True,
            "deterministicAlgorithms": True,
        },
        "baker": {
            "path": "tools/bake_gpt2.py",
            "sha256": sha256_file(baker_path),
        },
    }

    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    round_tripped = json.loads(serialized)
    validate_serialized_attention(round_tripped, args.layers, args.heads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp")
    temporary.write_text(serialized, encoding="utf-8")
    temporary.replace(args.output)
    written = json.loads(args.output.read_text(encoding="utf-8"))
    validate_serialized_attention(written, args.layers, args.heads)
    print(
        f"Wrote {args.output} | {sequence_length} tokens | {len(per_head)} heads | "
        f"max row-sum error {max_row_error:.3g} | future weights 0 | "
        f"SHA-256 {sha256_file(args.output)}"
    )


if __name__ == "__main__":
    main()

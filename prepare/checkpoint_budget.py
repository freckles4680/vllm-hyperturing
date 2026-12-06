"""What a checkpoint would take on the card, from its headers alone.

Reads config.json and the header of every .safetensors file (names, dtypes, shapes: no
weights, no torch, no GPU) and prints, per family of tensors, what is stored and what it
would take in the formats this port runs on a 2080 Ti:

    routed experts            INT4 g128 (Marlin)              GPU
    other matrices            INT8                            GPU
    token embeddings          INT8                            pinned host RAM
    hashed n-gram tables      as stored                       host RAM or disk
    vision tower              as stored                       host RAM, streamed per layer
    vectors, scalars, packed  as stored                       GPU

then what is left for the cache and how many tokens that holds, from the config. It is
the first thing to run on a new model: it says whether the port is worth starting.

    python3 prepare/checkpoint_budget.py models/<checkpoint>
    python3 prepare/checkpoint_budget.py models/<checkpoint> --card-gib 22 --json

The token count is an estimate (K and V in FP8, one byte per value): the number that
counts is the one `MAX_LEN=auto` measures at boot.
"""

import argparse
import json
import math
import re
import struct
import sys
from pathlib import Path

GIB = 1 << 30
BITS = {
    "F64": 64, "F32": 32, "F16": 16, "BF16": 16, "F8_E4M3": 8, "F8_E5M2": 8,
    "I64": 64, "I32": 32, "I16": 16, "I8": 8, "U64": 64, "U32": 32, "U16": 16, "U8": 8,
    "BOOL": 8,
}  # fmt: skip
FLOATS = ("F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2")  # requantized from these
# INT4 with a scale (16 bit) and a zero point (4 bit) per group of 128 weights.
INT4_G128_BITS = 4 + (16 + 4) / 128

# First match wins. Names from Inkling 2 and from Qwen4-Exp (transformers 5.23).
FAMILIES = (
    ("vision", r"(^|\.)(visual|vision_tower|vision_model|vision)\."),
    ("drafter", r"(^|\.)(mtp|markov_head|draft)\b|^layers\.\d+\.|^(fuse_weight|mask_embed|norm\.)"),
    ("tables", r"ngram_embedding|ple_embedding|engram"),
    ("experts", r"\.experts\."),
    ("embeddings", r"embed_tokens\.weight$|\.embed\.weight$"),
    ("head", r"lm_head\.weight$|unembed\.weight$"),
)
# family -> (bits per weight for a float matrix, or None = as stored; where it lives)
PLAN = {
    "experts": (INT4_G128_BITS, "gpu"),
    "matrices": (8, "gpu"),
    "head": (8, "gpu"),
    "drafter": (8, "gpu"),
    "embeddings": (8, "host"),
    "tables": (None, "host"),
    "vision": (None, "host"),
    "small": (None, "gpu"),
}
ORDER = ("experts", "matrices", "head", "drafter", "small", "embeddings", "tables", "vision")
# Kept free for one step's activations on the 2080 Ti: measured on Inkling 2 Mini (2.17 GiB,
# peak 1.57). Another model's own figure comes from its first boot.
ACTIVATIONS_GIB = 2.17
# CUDA context, compiled kernels and per-request state besides the weights, same boot:
# 14.7 GiB in use after warm-up against 13.4 GiB of weights (drafter included).
RUNTIME_GIB = 1.3


def read_headers(model_dir):
    """[(name, dtype, shape)] of every tensor in the checkpoint's .safetensors files."""
    tensors = []
    files = sorted(Path(model_dir).glob("*.safetensors"))
    if not files:
        raise SystemExit(f"{model_dir}: no .safetensors files")
    for path in files:
        with open(path, "rb") as handle:
            (length,) = struct.unpack("<Q", handle.read(8))
            if length > 512 << 20:
                raise SystemExit(f"{path}: not a safetensors header")
            header = json.loads(handle.read(length))
        for name, entry in header.items():
            if name != "__metadata__":
                tensors.append((name, entry["dtype"], tuple(entry["shape"])))
    return tensors


def family(name, shape):
    for label, pattern in FAMILIES:
        if re.search(pattern, name):
            if label == "drafter" and len(shape) < 2:
                return "small"
            return label
    return "matrices" if len(shape) >= 2 else "small"


def planned_bytes(label, dtype, shape):
    """Bytes of one tensor under PLAN: only float matrices change format."""
    count = math.prod(shape)
    stored = count * BITS[dtype] / 8
    bits = PLAN[label][0]
    if bits is None or dtype not in FLOATS or len(shape) < 2:
        return stored
    return min(stored, count * bits / 8)


def summarize(tensors):
    """family -> {tensors, values, stored, planned, where}, in ORDER."""
    rows = {
        label: {"tensors": 0, "values": 0, "stored": 0.0, "planned": 0.0, "where": PLAN[label][1]}
        for label in ORDER
    }
    for name, dtype, shape in tensors:
        if dtype not in BITS:
            raise SystemExit(f"{name}: dtype {dtype} is not known here")
        row = rows[family(name, shape)]
        row["tensors"] += 1
        row["values"] += math.prod(shape)
        row["stored"] += math.prod(shape) * BITS[dtype] / 8
        row["planned"] += planned_bytes(family(name, shape), dtype, shape)
    return rows


def text_config(config):
    return config.get("text_config") or config.get("llm_config") or config


def cache_per_token(config):
    """(bytes per token of context, layers that keep K and V, notes) from config.json.

    None when the config does not say (Inkling 2: its windows and loop are not in these
    fields; README.md has the measured figure).
    """
    if "inkling" in config.get("model_type", ""):
        return None
    text = text_config(config)
    heads = text.get("num_key_value_heads") or text.get("num_attention_heads")
    layers = text.get("num_hidden_layers")
    if not heads or not layers:
        return None
    width = text.get("head_dim") or text["hidden_size"] // text["num_attention_heads"]
    notes = []
    kinds = text.get("layer_types")
    if kinds is None and "qwen4" in config.get("model_type", ""):
        # transformers' default: every 4th layer attends, the others are linear attention
        interval = text.get("full_attention_interval", 4)
        kinds = ["linear_attention" if (i + 1) % interval else "attention" for i in range(layers)]
    if kinds:
        attending = sum(kind != "linear_attention" for kind in kinds)
    else:
        attending = layers
    if attending < layers:
        notes.append(
            f"{layers - attending} of {layers} layers are linear attention: a fixed state "
            "per request, nothing per token"
        )
    per_token = attending * 2 * heads * width  # K and V, FP8
    index = text.get("indexer_head_dim")
    if index:
        per_token += attending * index
        notes.append(
            f"sparse attention: each query reads {text.get('indexer_budget')} tokens picked "
            f"by an index of {index} bytes per token and layer (counted)"
        )
    return per_token, attending, notes


def budget(
    model_dir, card_gib=22.0, gpu_util=0.95, activations_gib=ACTIVATIONS_GIB, runtime_gib=RUNTIME_GIB
):
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    rows = summarize(read_headers(model_dir))
    on_gpu = sum(row["planned"] for row in rows.values() if row["where"] == "gpu")
    on_host = sum(row["planned"] for row in rows.values() if row["where"] == "host")
    left = card_gib * gpu_util * GIB - on_gpu - (activations_gib + runtime_gib) * GIB
    result = {
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures"),
        "families": rows,
        "gpu_bytes": on_gpu,
        "host_bytes": on_host,
        "cache_bytes": left,
        "tokens": None,
        "notes": [],
    }
    cache = cache_per_token(config)
    if cache:
        per_token, attending, notes = cache
        result["bytes_per_token"] = per_token
        result["attending_layers"] = attending
        result["notes"] = notes
        result["tokens"] = max(0, int(left // per_token))
    return result


def render(result, card_gib, gpu_util, activations_gib, runtime_gib=RUNTIME_GIB):
    lines = [
        f"model_type {result['model_type']}, architectures {result['architectures']}",
        "",
        f"{'family':<12}{'tensors':>8}{'values':>10}{'stored':>11}{'planned':>11}  where",
    ]
    for label, row in result["families"].items():
        if not row["tensors"]:
            continue
        lines.append(
            f"{label:<12}{row['tensors']:>8}{row['values'] / 1e9:>9.2f}B"
            f"{row['stored'] / GIB:>7.2f} GiB{row['planned'] / GIB:>7.2f} GiB  {row['where']}"
        )
    lines += [
        "",
        f"weights on the GPU        {result['gpu_bytes'] / GIB:6.2f} GiB",
        f"in host RAM (or on disk)  {result['host_bytes'] / GIB:6.2f} GiB",
        f"card                      {card_gib:6.2f} GiB x {gpu_util}",
        f"kept for activations      {activations_gib:6.2f} GiB (Inkling 2 Mini's, measured)",
        f"context, kernels, state   {runtime_gib:6.2f} GiB (Inkling 2 Mini's, measured)",
        f"left for the cache        {result['cache_bytes'] / GIB:6.2f} GiB",
    ]
    if result["cache_bytes"] <= 0:
        lines.append("does not fit: something more has to leave the GPU or lose bits")
    elif result["tokens"] is None:
        lines.append("tokens: not derived from this config (Inkling 2: README.md, measured)")
    else:
        lines.append(
            f"about {result['tokens']:,} tokens of context, all requests together "
            f"({result['bytes_per_token'] / 1024:.2f} KiB per token over "
            f"{result['attending_layers']} layers, estimated)"
        )
    lines += [f"note: {note}" for note in result["notes"]]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_dir")
    parser.add_argument("--card-gib", type=float, default=22.0)
    parser.add_argument("--gpu-util", type=float, default=0.95)
    parser.add_argument("--activations-gib", type=float, default=ACTIVATIONS_GIB)
    parser.add_argument("--runtime-gib", type=float, default=RUNTIME_GIB)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    sizes = (args.card_gib, args.gpu_util, args.activations_gib, args.runtime_gib)
    result = budget(args.model_dir, *sizes)
    if args.json:
        json.dump(result, sys.stdout, indent=1)
        print()
    else:
        print(render(result, *sizes))


if __name__ == "__main__":
    main()

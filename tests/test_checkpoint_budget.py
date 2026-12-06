"""prepare/checkpoint_budget.py on made-up checkpoints: headers only, no GPU."""

import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "prepare"))
import checkpoint_budget as cb

GIB = 1 << 30


def write_checkpoint(folder, config, tensors):
    """A .safetensors file with a real header and no data: the tool reads headers only."""
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, (dtype, shape) in tensors.items():
        size = cb.math.prod(shape) * cb.BITS[dtype] // 8
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
    (folder / "config.json").write_text(json.dumps(config))


QWEN4 = {
    "model_type": "qwen4_exp",
    "text_config": {
        "hidden_size": 2048,
        "num_hidden_layers": 8,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
    },
}
TENSORS = {
    "model.language_model.layers.0.mlp.experts.gate_up_proj": ("BF16", (512, 1024, 2048)),
    "model.language_model.layers.0.mlp.experts.down_proj": ("BF16", (512, 2048, 512)),
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": ("BF16", (8192, 2048)),
    "model.language_model.layers.0.linear_attn.norm.weight": ("BF16", (2048,)),
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.0": ("BF16", (1 << 20, 128)),
    "model.language_model.embed_tokens.weight": ("BF16", (248320, 2048)),
    "lm_head.weight": ("BF16", (248320, 2048)),
    "model.visual.blocks.0.attn.qkv.weight": ("BF16", (3456, 1152)),
    "mtp.layers.0.mlp.experts.down_proj": ("BF16", (4, 2048, 512)),
}


def test_families():
    names = {name: cb.family(name, shape) for name, (_, shape) in TENSORS.items()}
    assert list(names.values()) == [
        "experts", "experts", "matrices", "small", "tables", "embeddings", "head", "vision",
        "drafter",
    ]  # fmt: skip
    # Inkling 2: its DSpark drafter sits at the top level of the same checkpoint
    assert cb.family("layers.0.self_attn.q_proj.weight", (8, 8)) == "drafter"
    assert cb.family("model.llm.layers.3.mlp.experts.w1_qweight", (8, 8)) == "experts"
    assert cb.family("model.llm.unembed.weight", (8, 8)) == "head"
    assert cb.family("model.llm.embed.weight", (8, 8)) == "embeddings"


def test_only_float_matrices_change_format():
    assert cb.planned_bytes("experts", "BF16", (128, 128)) == 128 * 128 * cb.INT4_G128_BITS / 8
    assert cb.planned_bytes("experts", "I32", (128, 128)) == 128 * 128 * 4  # packed already
    assert cb.planned_bytes("matrices", "BF16", (64, 64)) == 64 * 64
    assert cb.planned_bytes("matrices", "BF16", (64,)) == 64 * 2  # a vector stays
    assert cb.planned_bytes("vision", "BF16", (64, 64)) == 64 * 64 * 2
    assert cb.planned_bytes("matrices", "F8_E4M3", (64, 64)) == 64 * 64
    # the release's FP8 experts (one tensor per expert) go to INT4 like bf16 ones
    name = "model.language_model.layers.3.mlp.experts.17.gate_proj.weight"
    assert cb.family(name, (512, 2048)) == "experts"
    assert cb.planned_bytes("experts", "F8_E4M3", (512, 2048)) == 512 * 2048 * cb.INT4_G128_BITS / 8
    table = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_5.weight"
    assert cb.family(table, (1250028, 128)) == "tables"


def test_budget_of_a_qwen4_like_checkpoint(tmp_path):
    write_checkpoint(tmp_path, QWEN4, TENSORS)
    result = cb.budget(tmp_path, card_gib=22, gpu_util=0.95, activations_gib=2, runtime_gib=1)
    rows = result["families"]
    assert rows["experts"]["values"] == 512 * 1024 * 2048 + 512 * 2048 * 512
    assert rows["experts"]["planned"] == rows["experts"]["values"] * cb.INT4_G128_BITS / 8
    # embeddings, tables and the vision tower are not on the GPU
    gpu = sum(row["planned"] for row in rows.values() if row["where"] == "gpu")
    assert result["gpu_bytes"] == gpu
    assert result["host_bytes"] == (
        248320 * 2048 + (1 << 20) * 128 * 2 + 3456 * 1152 * 2
    )
    # 2 of 8 layers attend (every 4th): K and V of 2 heads x 256, plus the index
    assert result["attending_layers"] == 2
    assert result["bytes_per_token"] == 2 * (2 * 2 * 256 + 128)
    assert result["cache_bytes"] == 22 * 0.95 * GIB - gpu - 3 * GIB
    assert result["tokens"] == int(result["cache_bytes"] // result["bytes_per_token"])
    assert "does not fit" not in cb.render(result, 22, 0.95, 2)


def test_layer_types_in_the_config_win(tmp_path):
    config = json.loads(json.dumps(QWEN4))
    config["text_config"]["layer_types"] = ["linear_attention"] * 7 + ["indexed_attention"]
    write_checkpoint(tmp_path, config, TENSORS)
    assert cb.budget(tmp_path)["attending_layers"] == 1


def test_plain_transformer_and_too_large(tmp_path):
    config = {"model_type": "x", "hidden_size": 1024, "num_hidden_layers": 4, "num_attention_heads": 8}
    write_checkpoint(tmp_path, config, {"model.layers.0.mlp.w.weight": ("F32", (1 << 20, 1 << 15))})
    result = cb.budget(tmp_path)
    assert result["attending_layers"] == 4 and result["bytes_per_token"] == 4 * 2 * 8 * 128
    assert result["tokens"] == 0 and result["notes"] == []
    assert "does not fit" in cb.render(result, 22, 0.95, 2.17)


def test_inkling_has_no_token_estimate(tmp_path):
    write_checkpoint(tmp_path, {"model_type": "inkling2_loop", "num_hidden_layers": 24,
                                "num_attention_heads": 16, "hidden_size": 2304}, TENSORS)  # fmt: skip
    result = cb.budget(tmp_path)
    assert result["tokens"] is None
    assert "README.md" in cb.render(result, 22, 0.95, 2.17)


def test_no_weights_is_an_error(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(SystemExit):
        cb.budget(tmp_path)

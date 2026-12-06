"""A small random Qwen4-Exp checkpoint with the real widths (hidden 2048, heads, QSA,
PLE, hyper-connections) and few layers and experts: enough to run every kernel.

    venv-qwen4/bin/python stacks/qwen4/tiny_model.py .local/qwen4exp-tiny <a tokenizer's directory> [--released]

--released writes the tensors under the released checkpoint's names (one tensor per
expert matrix, the n-gram table in shards), which prepare/qwen4_pack.py reads.
"""

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen4ExpTextConfig

out, tok_dir = Path(sys.argv[1]), Path(sys.argv[2])
tok = AutoTokenizer.from_pretrained(tok_dir)
cfg = Qwen4ExpTextConfig(
    vocab_size=len(tok), hidden_size=2048, num_hidden_layers=4, num_attention_heads=16,
    num_key_value_heads=2, head_dim=256, num_experts=32, num_experts_per_tok=10,
    moe_intermediate_size=512, shared_expert_intermediate_size=512,
    ple_layer_ids=[2], ngram_vocab_size_base=20000, split_ngram_parts=4,
    indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128, indexer_budget=2048,
    indexer_compress_ratio=4, max_position_embeddings=262144, output_gate_type="silu",
    eos_token_id=tok.eos_token_id or 0, bos_token_id=tok.bos_token_id,
    rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
)
print(cfg.layer_types)
torch.manual_seed(0)
model = AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16)
print(type(model).__name__, sum(p.numel() for p in model.parameters()) / 1e9, "B")
model.save_pretrained(out)
tok.save_pretrained(out)
if "--released" in sys.argv:
    from safetensors.torch import save_file

    tensors = {}
    for name, value in model.state_dict().items():
        if name.endswith("experts.gate_up_proj"):
            base = name.removesuffix("gate_up_proj")
            for expert, both in enumerate(value):
                gate, up = both.chunk(2)
                tensors[f"{base}{expert}.gate_proj.weight"] = gate.contiguous()
                tensors[f"{base}{expert}.up_proj.weight"] = up.contiguous()
        elif name.endswith("experts.down_proj"):
            for expert, down in enumerate(value):
                tensors[f"{name.removesuffix('down_proj')}{expert}.down_proj.weight"] = down.contiguous()
        elif name.endswith("ngram_embedding.weight"):
            for index, part in enumerate(value.chunk(cfg.split_ngram_parts)):
                tensors[f"{name.removesuffix('weight')}shard_{index}.weight"] = part.contiguous()
        else:
            tensors[name.replace("convNd", "conv1d")] = value
    save_file(tensors, out / "model.safetensors")
print(sorted(p.name for p in out.iterdir()))

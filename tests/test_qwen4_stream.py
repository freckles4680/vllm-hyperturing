"""prepare/qwen4_stream.py against transformers' reference model (CPU, random weights).

Needs a transformers with `qwen4_exp` (venv-qwen4): skipped elsewhere.
"""

import json
import struct
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

pytest.importorskip("transformers.models.qwen4_exp")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "prepare"))
import qwen4_stream  # noqa: E402

DTYPES = {"float32": "F32", "int64": "I64", "uint8": "F8_E4M3"}


def save(path, tensors):
    """A .safetensors file from {name: numpy array} (uint8 arrays are stored as FP8)."""
    header, blobs, offset = {}, [], 0
    for name, array in tensors.items():
        blob = np.ascontiguousarray(array).tobytes()
        header[name] = {
            "dtype": DTYPES[str(array.dtype)],
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        blobs.append(blob)
        offset += len(blob)
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(blobs))


def tiny_config(**changes):
    from transformers import Qwen4ExpTextConfig

    fields = dict(
        vocab_size=512, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, num_experts=6, num_experts_per_tok=2,
        moe_intermediate_size=32, shared_expert_intermediate_size=32, hc_count=4, hc_lowrank=8,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=4,
        linear_num_value_heads=8, ple_layer_ids=[2], ple_embed_dim=64, heads_per_ngram=4,
        ngram_size=3, ngram_vocab_size_base=1000, make_ngram_vocab_size_divisible_by=64,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=4096,
        indexer_compress_ratio=4, output_gate_type="sigmoid", eos_token_id=1, bos_token_id=1,
        pad_token_id=None, max_position_embeddings=4096,
    )  # fmt: skip
    return Qwen4ExpTextConfig(**(fields | changes))


def released_layout(model, shards=4):
    """The reference model's weights under the released checkpoint's names."""
    tensors = {}
    for name, value in model.state_dict().items():
        value = value.float().numpy() if value.is_floating_point() else value.numpy()
        if name.startswith("model."):
            name = qwen4_stream.PREFIX + name.removeprefix("model.")
        name = name.replace("conv1d", "convNd")
        if name.endswith("experts.gate_up_proj"):
            base = name.removesuffix("gate_up_proj")
            for expert, both in enumerate(value):
                gate, up = np.split(both, 2)
                tensors[f"{base}{expert}.gate_proj.weight"] = gate
                tensors[f"{base}{expert}.up_proj.weight"] = up
        elif name.endswith("experts.down_proj"):
            for expert, down in enumerate(value):
                tensors[f"{name.removesuffix('down_proj')}{expert}.down_proj.weight"] = down
        elif name.endswith("ngram_embedding.weight"):
            base = name.removesuffix("weight")
            for index, part in enumerate(np.split(value, shards)):
                tensors[f"{base}shard_{index}.weight"] = part
        else:
            tensors[name] = value
    return tensors


def test_streamed_forward_matches_the_reference(tmp_path):
    from transformers import Qwen4ExpForCausalLM

    torch.manual_seed(0)
    config = tiny_config()
    model = Qwen4ExpForCausalLM(config).eval()
    with torch.no_grad():
        for parameter in model.parameters():  # zero-initialized parts would hide a wrong path
            parameter.add_(torch.randn_like(parameter) * 0.05)
    (tmp_path / "config.json").write_text(json.dumps(config.to_dict()))
    save(tmp_path / "model.safetensors", released_layout(model))
    ids = torch.randint(2, config.vocab_size, (40,))
    with torch.no_grad():
        expected = model(input_ids=ids[None]).logits[0, -1]
    got = qwen4_stream.Stream(tmp_path).forward(ids.tolist())
    assert torch.allclose(got, expected, atol=1e-4, rtol=1e-4), (got - expected).abs().max()


def test_fp8_blocks_and_table_scale(tmp_path):
    values = torch.randn(256, 384)
    scale = values.unflatten(0, (2, 128)).unflatten(2, (3, 128)).abs().amax((1, 3)) / 448
    stored = (values / scale.repeat_interleave(128, 0).repeat_interleave(128, 1)).to(torch.float8_e4m3fn)
    table = torch.randn(6, 8).clamp(-3, 3).to(torch.float8_e4m3fn)
    save(
        tmp_path / "model.safetensors",
        {
            "w.weight": stored.view(torch.uint8).numpy(),
            "w.weight_scale_inv": scale.numpy(),
            "t.shard_0.weight": table.view(torch.uint8).numpy()[:3],
            "t.shard_1.weight": table.view(torch.uint8).numpy()[3:],
            "t.weight_scale": np.array([0.5], dtype=np.float32),
        },
    )
    checkpoint = qwen4_stream.Checkpoint(tmp_path)
    assert (checkpoint.matrix("w.weight") - values).abs().max() < 0.07 * values.abs().max()
    rows = qwen4_stream.TableRows(6, 8)
    rows.bind(checkpoint, "t")
    ids = torch.tensor([[5, 0], [3, 2]])
    assert torch.equal(rows(ids), table.float()[ids] * 0.5)


def test_calibration_beats_rounding_and_resumes(tmp_path):
    """prepare/qwen4_gptq.py on a random model: the layer files, the resume, the score."""
    from transformers import Qwen4ExpForCausalLM

    import qwen4_gptq

    torch.manual_seed(0)
    config = tiny_config(  # INT4 groups are 128 wide; layers 0 and 1 are linear, 2 has the table, 3 attends
        hidden_size=128, ple_embed_dim=128, moe_intermediate_size=128, head_dim=32, indexer_head_dim=32,
        num_experts=4,
    )
    model = Qwen4ExpForCausalLM(config).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.05)
    (tmp_path / "config.json").write_text(json.dumps(config.to_dict()))
    save(tmp_path / "model.safetensors", released_layout(model))
    sequences = [torch.randint(2, config.vocab_size, (300,)).tolist() for _ in range(6)]
    (tmp_path / "calib.json").write_text(json.dumps({"sequences": sequences[:5]}))
    (tmp_path / "eval.json").write_text(json.dumps({"sequences": sequences[5:]}))
    out = tmp_path / "int4"
    qwen4_gptq.calibrate(tmp_path, tmp_path / "calib.json", out, "cpu", layers=1)
    assert qwen4_gptq.layer_file(out, 0).exists() and not qwen4_gptq.layer_file(out, 1).exists()
    qwen4_gptq.calibrate(tmp_path, tmp_path / "calib.json", out, "cpu")
    assert qwen4_gptq.layer_file(out, 3).exists()

    # What calibration carried between layers is the model run with the quantized experts.
    stream = qwen4_stream.Stream(tmp_path)

    def quantized(index):
        saved = torch.load(qwen4_gptq.layer_file(out, index))
        return tuple(qwen4_gptq.int4_awq.dequantize(*saved[name]) for name in ("gate_up_proj", "down_proj"))

    with torch.no_grad():
        expected = qwen4_gptq.final_streams(stream, sequences[:1], quantized)[0]
    carried = np.load(out / "work" / "hidden_a.npy", mmap_mode="r")[:300]
    assert torch.allclose(torch.from_numpy(np.array(carried)).float(), expected, atol=0.05, rtol=0.02)

    gptq = qwen4_gptq.score(tmp_path, tmp_path / "eval.json", out, "cpu")
    rounded = qwen4_gptq.score(tmp_path, tmp_path / "eval.json", out, "cpu", rtn=True)
    assert gptq["kl"] < rounded["kl"]


def test_cache_formats(tmp_path):
    """prepare/qwen4_kvcache.py: the 4-bit rounding, and the patched attention against the plain one."""
    from transformers import Qwen4ExpForCausalLM

    import qwen4_kvcache

    torch.manual_seed(0)
    x = torch.randn(50, 64) * torch.logspace(-3, 2, 50)[:, None]
    stored = qwen4_kvcache.nvfp4(x).unflatten(-1, (4, 16))
    groups = x.unflatten(-1, (4, 16))
    scale = qwen4_kvcache.fp8((groups.abs().amax(-1, keepdim=True) / 6).clamp(min=2.0**-9))
    levels = torch.tensor(qwen4_kvcache.VALUES) * scale.unsqueeze(-1)  # [50, 4, 1, 8]
    nearest = (groups.abs().unsqueeze(-1) - levels).abs().amin(-1)
    assert torch.allclose((stored - groups).abs(), nearest, atol=1e-6, rtol=1e-5)
    assert torch.equal(stored.sign() * (stored != 0), groups.sign() * (stored != 0))
    for bits, group in ((8, 256), (6, 16), (4, 16)):  # an integer grid: within half a step
        wide = torch.randn(20, 256)
        step = wide.unflatten(-1, (-1, group)).abs().amax(-1, keepdim=True) / (2 ** (bits - 1) - 1)
        off = (qwen4_kvcache.linear(bits, group)(wide) - wide).unflatten(-1, (-1, group)).abs()
        assert (off <= 0.57 * step).all()  # the scale itself is rounded (e4m3: up to 1/16)

    config = tiny_config()
    model = Qwen4ExpForCausalLM(config).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.05)
    (tmp_path / "config.json").write_text(json.dumps(config.to_dict()))
    save(tmp_path / "model.safetensors", released_layout(model))
    ids = torch.randint(2, config.vocab_size, (40,)).tolist()
    stream = qwen4_stream.Stream(tmp_path)
    with torch.no_grad(), mock.patch.object(qwen4_kvcache, "QUERIES", 16):
        hidden = qwen4_kvcache.final_streams(stream, [ids], ["exact", "fp8", "nvfp4"])
        expected = model(input_ids=torch.tensor(ids)[None]).logits[0]
        assert torch.allclose(stream.logits(hidden["exact"][0][None], last=False), expected, atol=1e-4, rtol=1e-4)
        coarse = qwen4_kvcache.divergence(stream, hidden["exact"][0], hidden["nvfp4"][0], ids)[0].mean()
        fine, _, loss = qwen4_kvcache.divergence(stream, hidden["exact"][0], hidden["fp8"][0], ids)
        fine = fine.mean()
        exact = stream.logits(hidden["exact"][0][None], last=False).log_softmax(-1)
        rounded = stream.logits(hidden["fp8"][0][None], last=False).log_softmax(-1)
        targets = torch.tensor(ids[1:])[:, None]
        assert torch.allclose(loss[:-1], (exact[:-1].gather(1, targets) - rounded[:-1].gather(1, targets))[:, 0])
    assert 0 < fine < coarse, (fine, coarse)


def test_index_selection():
    """`select_tokens` against the reference's loop over the queries, past the index's budget."""
    modeling = qwen4_stream.reference()
    torch.manual_seed(0)
    config = tiny_config(indexer_budget=16)
    indexer = modeling.Qwen4ExpTextDecoderLayer(config, 3).self_attn.indexer.eval()
    with torch.no_grad():
        for parameter in indexer.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.3)
        hidden = torch.randn(1, 42, config.hidden_size)
        positions = torch.arange(42).expand(3, 1, -1)
        embeddings = modeling.Qwen4ExpTextRotaryEmbedding(config)(hidden, positions)
        mask = torch.ones(42, 42, dtype=torch.bool).tril()[None, None]
        expected = indexer(hidden, embeddings, mask, None)[0, 0]
        got = qwen4_stream.select_tokens(modeling, indexer, hidden, embeddings, mask)[0, 0]
        scores = qwen4_stream.block_scores(modeling, indexer, hidden, embeddings)
    assert torch.equal(got.sum(-1), expected.sum(-1)) and got.sum() < mask.sum()
    assert not (got & ~mask[0, 0]).any()
    query, token = torch.where(got != expected)  # only blocks tied at a score of zero
    assert (scores[query, token // config.indexer_compress_ratio] == 0).all()
    assert len(query) < 0.05 * got.sum()


def test_answer_masks():
    """Only the assistant's tokens count in a score; plain text counts whole."""
    import qwen4_calib

    model_dir = Path(__file__).resolve().parent.parent / "models/Qwen4-35B-A3B-FP8"
    if not (model_dir / "tokenizer-compat").exists():
        pytest.skip("needs the checkpoint's tokenizer")
    encode = qwen4_calib.tokenizer(model_dir)
    messages = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "two three"},
        {"role": "user", "content": "four"},
        {"role": "assistant", "content": "five"},
    ]
    ids = encode(encode.apply_chat_template(messages, tokenize=False), add_special_tokens=False)["input_ids"]
    plain = encode("six seven", add_special_tokens=False)["input_ids"]
    chat, text = qwen4_calib.answer_masks(model_dir, [ids, plain])
    kept = encode.decode([token for token, keep in zip(ids, chat) if keep])
    assert "two three<|im_end|>" in kept and "five<|im_end|>" in kept
    assert not any(word in kept for word in ("one", "four", "user", "assistant", "<|im_start|>"))
    assert all(text)


def test_packed_experts_are_the_calibrated_ones(tmp_path):
    """prepare/qwen4_pack.py: AWQ tensors per expert matrix that unpack to the layer files' codes."""
    from safetensors import safe_open
    from transformers import Qwen4ExpForCausalLM

    import qwen4_gptq
    import qwen4_pack

    torch.manual_seed(0)
    config = tiny_config(
        hidden_size=128, ple_embed_dim=128, moe_intermediate_size=128, head_dim=32, indexer_head_dim=32,
        num_experts=4, num_hidden_layers=2,
    )  # fmt: skip
    model = Qwen4ExpForCausalLM(config).eval()
    source, layers, out = tmp_path / "source", tmp_path / "layers", tmp_path / "packed"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config.to_dict()))
    (source / "tokenizer.json").write_text("{}")
    save(source / "model.safetensors", released_layout(model))
    (tmp_path / "calib.json").write_text(json.dumps({"sequences": [torch.randint(2, 512, (200,)).tolist()]}))
    qwen4_gptq.calibrate(source, tmp_path / "calib.json", layers, "cpu")
    qwen4_pack.pack(source, layers, out)

    packed = json.loads((out / "config.json").read_text())
    assert packed["quantization_config"]["quant_method"] == "awq" and (out / "tokenizer.json").exists()
    tensors = {}
    for path in out.glob("*.safetensors"):
        with safe_open(path, "pt") as file:
            tensors |= {name: file.get_tensor(name) for name in file.keys()}  # noqa: SIM118
    original = qwen4_stream.Checkpoint(source)
    assert not any(name.endswith("_proj.weight") and ".experts." in name for name in tensors)
    kept = [name for name in original.entries if ".mlp.experts." not in name]
    assert kept and all(torch.equal(tensors[name].float(), original.tensor(name)) for name in kept)

    def unpack(words):  # [K, N / 8] int32 -> [N, K] codes, AutoAWQ's nibble order
        nibbles = torch.stack([(words >> (4 * slot)) & 15 for slot in range(8)], -1)
        order = torch.tensor(qwen4_pack.int4_awq.AWQ_ORDER)
        return torch.empty_like(nibbles).index_copy_(-1, order, nibbles).flatten(-2).T

    saved = torch.load(qwen4_gptq.layer_file(layers, 0))
    prefix = qwen4_stream.PREFIX + "layers.0.mlp.experts."
    for expert in range(4):
        for name, rows, stacked in (("gate_proj", slice(0, 128), "gate_up_proj"), ("up_proj", slice(128, 256), "gate_up_proj"), ("down_proj", slice(None), "down_proj")):  # fmt: skip
            codes, zeros, scales = (part[expert, rows] for part in saved[stacked])
            base = f"{prefix}{expert}.{name}."
            assert torch.equal(unpack(tensors[base + "qweight"]), codes.long())
            assert torch.equal(unpack(tensors[base + "qzeros"]), zeros.long())
            assert torch.equal(tensors[base + "scales"].T, scales)

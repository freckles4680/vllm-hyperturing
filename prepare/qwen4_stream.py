"""Qwen4-35B-A3B from its original checkpoint, one layer in memory at a time.

The FP8 checkpoint's routed experts are 30 GiB: it boots on no 22 GB card, and the host
here has 31 GB of RAM. Calibrating our own INT4 experts and scoring them against the
original both need the original's activations, so this runs transformers' reference
model (`transformers.models.qwen4_exp`, plain PyTorch) layer by layer: a layer's weights
are read from the .safetensors files (memory-mapped), every sequence goes through it,
and it is dropped before the next one loads. The 20 GiB n-gram table stays on disk: the
rows a sequence needs are read from the shards.

    venv-qwen4/bin/python prepare/qwen4_stream.py models/Qwen4-35B-A3B-FP8 "The capital of France is"

prints the most likely next tokens (a check that the weights are read right). On the CPU
this takes minutes: `--device cuda` when the card is free.

The checkpoint against the reference model's parameter names:
    layers.N.mlp.experts.E.{gate,up,down}_proj.weight (+ weight_scale_inv, FP8 in blocks
        of 128x128)                    -> mlp.experts.gate_up_proj[E], .down_proj[E]
    linear_attn.convNd, ple.convNd     -> conv1d
    ple.ple_embedding.ngram_embedding.shard_S.weight (+ one weight_scale)
                                       -> rows read from disk (`TableRows`)
"""

import argparse
import functools
import json
import struct
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

PREFIX = "model.language_model."
NUMPY = {"F32": np.float32, "F16": np.float16, "BF16": np.int16, "F8_E4M3": np.uint8, "I64": np.int64}
BLOCK = 128  # the FP8 checkpoint's scales: one per 128x128 block of a matrix


class Checkpoint:
    """Tensors of a directory of .safetensors files, memory-mapped."""

    def __init__(self, model_dir):
        self.entries = {}
        for path in sorted(Path(model_dir).glob("*.safetensors")):
            with open(path, "rb") as handle:
                (length,) = struct.unpack("<Q", handle.read(8))
                header = json.loads(handle.read(length))
            data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + length)
            for name, entry in header.items():
                if name != "__metadata__":
                    self.entries[name] = (data, entry)

    def __contains__(self, name):
        return name in self.entries

    def raw(self, name):
        """(memory-mapped array in the stored type, dtype name); BF16 as int16."""
        data, entry = self.entries[name]
        start, end = entry["data_offsets"]
        array = data[start:end].view(NUMPY[entry["dtype"]]).reshape(entry["shape"])
        return array, entry["dtype"]

    def tensor(self, name, device="cpu"):
        """A float32 (or int64) tensor on `device`; FP8 values as stored, not yet scaled."""
        array, dtype = self.raw(name)
        return decode(torch.from_numpy(np.array(array)).to(device), dtype)

    def matrix(self, name, device="cpu"):
        """A weight matrix in float32, FP8 block scales applied."""
        weight = self.tensor(name, device)
        if name + "_scale_inv" in self:
            scale = self.tensor(name + "_scale_inv", device)
            rows, cols = weight.shape
            scale = scale.repeat_interleave(BLOCK, 0)[:rows].repeat_interleave(BLOCK, 1)[:, :cols]
            weight *= scale
        return weight


def decode(stored, dtype):
    if dtype == "BF16":
        return stored.view(torch.bfloat16).float()
    if dtype == "F8_E4M3":
        return stored.view(torch.float8_e4m3fn).float()
    return stored if dtype == "I64" else stored.float()


class TableRows(nn.Module):
    """Stands in for the n-gram table's nn.Embedding: rows are read from the shards."""

    def __init__(self, num_embeddings, embedding_dim, *args, **kwargs):
        super().__init__()
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
        self.weight = nn.Parameter(torch.empty(0), requires_grad=False)  # device and dtype
        self.shards, self.dtype, self.scale = [], None, 1.0

    def bind(self, checkpoint, prefix):
        index = 0
        while f"{prefix}.shard_{index}.weight" in checkpoint:
            array, self.dtype = checkpoint.raw(f"{prefix}.shard_{index}.weight")
            self.shards.append(array)
            index += 1
        if f"{prefix}.weight_scale" in checkpoint:
            self.scale = float(checkpoint.tensor(f"{prefix}.weight_scale"))
        rows = sum(len(shard) for shard in self.shards)
        if rows != self.num_embeddings:
            raise ValueError(f"{prefix}: {rows} rows in the shards, the config says {self.num_embeddings}")

    def forward(self, ids):
        flat = ids.reshape(-1).cpu().numpy()
        per_shard = len(self.shards[0])
        out = np.empty((len(flat), self.embedding_dim), dtype=self.shards[0].dtype)
        for shard in np.unique(flat // per_shard):
            mask = flat // per_shard == shard
            out[mask] = self.shards[shard][flat[mask] % per_shard]
        rows = decode(torch.from_numpy(out), self.dtype) * self.scale
        return rows.to(self.weight.device, self.weight.dtype).view(*ids.shape, self.embedding_dim)


def block_scores(modeling, indexer, hidden_states, position_embeddings):
    """[T, T // compress_ratio]: each query's score against each block's pooled index key."""
    length = hidden_states.shape[1]
    heads, dim, ratio = indexer.index_n_heads, indexer.index_head_dim, indexer.compress_ratio
    cos, sin = position_embeddings
    query, keys = indexer.index_qk_proj(hidden_states[0]).split([heads * dim, dim], dim=-1)
    query = indexer.q_layernorm(query.view(1, length, heads, dim))
    query = modeling.apply_rotary_pos_emb(query, cos=cos, sin=sin, unsqueeze_dim=2)[0]
    blocks = length // ratio
    pooled = keys[: blocks * ratio].view(blocks, ratio, dim).float().mean(dim=1).to(keys.dtype)
    starts = torch.arange(0, blocks * ratio, ratio, device=keys.device)
    block_keys = modeling.apply_rotary_pos_emb(
        indexer.k_layernorm(pooled).unsqueeze(1), cos=cos[0, starts], sin=sin[0, starts]
    ).squeeze(1)
    return torch.relu(torch.einsum("thd,bd->tbh", query.float(), block_keys.float())).sum(-1)


def select_tokens(modeling, indexer, hidden_states, position_embeddings, attention_mask, past_key_values=None):
    """`Qwen4ExpTextQSAIndexer.forward` for one unpadded sequence without a cache, every
    query at once: the reference loops over the queries in Python (about a millisecond
    each). -> [1, 1, T, T] bool, the tokens each query may read.

    A query sees the blocks of `compress_ratio` tokens complete before it; it keeps the
    `block_topk` best by score, and the tokens after its last complete block. Blocks
    with equal scores (several at zero is common: the score is a sum of ReLUs) are
    kept in an order of torch.topk's choosing, here as in the reference.
    """
    if attention_mask.dtype != torch.bool or hidden_states.shape[0] != 1 or indexer.index_kv_heads != 1:
        raise NotImplementedError("one sequence, a boolean mask, one index key head")
    length, ratio = hidden_states.shape[1], indexer.compress_ratio
    positions = torch.arange(length, device=hidden_states.device)
    blocks = length // ratio
    complete = (positions + 1) // ratio
    chosen = torch.zeros((length, blocks), dtype=torch.bool, device=positions.device)
    if blocks:
        scores = block_scores(modeling, indexer, hidden_states, position_embeddings)
        visible = positions[None, :blocks] < complete[:, None]
        best = scores.masked_fill(~visible, float("-inf")).topk(min(indexer.block_topk, blocks), dim=1).indices
        chosen = chosen.scatter(1, best, True) & visible
    selected = F.pad(chosen.repeat_interleave(ratio, dim=1), (0, length - blocks * ratio))
    tail = (positions[None] >= (complete * ratio)[:, None]) & (positions[None] <= positions[:, None])
    return (selected | tail)[None, None]


# The matrices the Turing port keeps in int8 (vllm/turing/linear_w8.py, TURING_W8).
W8_NAMES = (
    "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj", "self_attn.q_proj",
    "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "indexer.index_qk_proj", "lm_head",
    "hyper_connection.input_mix_weight", "hyper_connection.block_inject_weight",
    "hyper_connection_mixer.input_mix_weight", "mlp.shared_expert.", "ple.key_proj", "ple.value_proj",
)  # fmt: skip


def int8_rows(name, weight, group=128):
    """`weight [N, K]` as the port's W8 linears hold it (symmetric int8, one bf16 scale
    per `group` inputs of a row), for the names in W8_NAMES; others unchanged."""
    if not any(part in name for part in W8_NAMES) or weight.shape[1] % group:
        return weight
    out = torch.empty_like(weight)
    for start in range(0, len(weight), 4096):  # the head is 248k rows
        groups = weight[start : start + 4096].float().unflatten(1, (-1, group))
        scale = (groups.abs().amax(-1) / 127).clamp_min(1e-10).to(torch.bfloat16).float()[..., None]
        out[start : start + 4096] = ((groups / scale).round().clamp(-127, 127) * scale).flatten(1)
    return out


def reference():
    from transformers.models.qwen4_exp import modeling_qwen4_exp

    return modeling_qwen4_exp


def text_config(model_dir):
    """The checkpoint's text config as transformers' Qwen4ExpTextConfig (vLLM's adapter:
    the released `qwen4_moe` is `qwen4_exp` there)."""
    from transformers import Qwen4ExpConfig

    config = json.loads((Path(model_dir) / "config.json").read_text())
    if "text_config" not in config:
        from transformers import Qwen4ExpTextConfig

        return Qwen4ExpTextConfig.from_dict(config)
    for section in ("text", "vision"):
        if f"{section}_config" in config:
            config[f"{section}_config"]["model_type"] = f"qwen4_exp_{section}"
    config["model_type"] = "qwen4_exp"
    return Qwen4ExpConfig.from_dict(config).text_config


def tokenizer_file(model_dir):
    """tokenizer.json: Qwen4 ships it under tokenizer-compat/ (its own tokenizer is custom code)."""
    for path in (Path(model_dir) / "tokenizer.json", Path(model_dir) / "tokenizer-compat" / "tokenizer.json"):
        if path.exists():
            return path
    raise FileNotFoundError(f"{model_dir}: no tokenizer.json")


class Stream:
    """The reference text model without its layers: they come and go through `layer`."""

    def __init__(self, model_dir, device="cpu", dtype=torch.float32, dense=None):
        """`dense(name, weight) -> weight`, if given, is applied to every matrix outside
        the experts as it loads (a quantization to measure, `int8_rows`)."""
        self.dense = dense
        self.modeling = reference()
        self.config = text_config(model_dir)
        self.config._attn_implementation = "sdpa"  # what the model itself picks; no mask otherwise
        self.checkpoint = Checkpoint(model_dir)
        self.device, self.dtype = torch.device(device), dtype
        self.prefix = PREFIX if PREFIX + "embed_tokens.weight" in self.checkpoint else "model."
        self.rotary = self.modeling.Qwen4ExpTextRotaryEmbedding(config=self.config).to(self.device)
        self.embed, _ = self.checkpoint.raw(self.prefix + "embed_tokens.weight")
        self.head = None  # the final mixer and the LM head, loaded at the first `logits`
        self.embed_dtype = self.checkpoint.entries[self.prefix + "embed_tokens.weight"][1]["dtype"]

    def layer(self, index, experts=True):
        """Layer `index` with its weights, on the device, in eval mode.

        `experts`: True = the checkpoint's, False = none (the caller runs the experts
        itself), or (gate_up [E, 2I, H], down [E, H, I]) to run instead.
        """
        with mock.patch.object(nn, "Embedding", TableRows):
            layer = self.modeling.Qwen4ExpTextDecoderLayer(self.config, index)
        if experts is not True:
            given = experts or (torch.empty(0), torch.empty(0))
            layer.mlp.experts.gate_up_proj = nn.Parameter(given[0].to(self.dtype))
            layer.mlp.experts.down_proj = nn.Parameter(given[1].to(self.dtype))
        layer = layer.to(self.device, self.dtype).eval().requires_grad_(False)
        prefix = f"{self.prefix}layers.{index}."
        parameters = dict(layer.named_parameters())
        for name, target in (parameters | dict(layer.named_buffers())).items():
            if name.endswith("ngram_embedding.weight"):
                continue
            if name not in parameters and prefix + name not in self.checkpoint:
                continue  # a buffer the model builds itself
            if name.startswith("mlp.experts."):
                if experts is True:
                    self._experts(prefix + "mlp.experts.", name.removeprefix("mlp.experts."), target)
                continue
            stored = prefix + name
            if stored not in self.checkpoint:
                stored = stored.replace("conv1d", "convNd")
            value = self.checkpoint.matrix(stored, self.device)
            if self.dense and value.ndim == 2:
                value = self.dense(name, value)
            if value.shape != target.shape:
                raise ValueError(f"{stored}: {tuple(value.shape)}, the model has {tuple(target.shape)}")
            target.copy_(value)
        if layer.layer_type != "linear_attention":
            indexer = layer.self_attn.indexer
            indexer.forward = functools.partial(select_tokens, self.modeling, indexer)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding.bind(
                self.checkpoint, prefix + "ple.ple_embedding.ngram_embedding"
            )
        return layer

    def expert_weights(self, index, name):
        """Layer `index`'s routed experts from the checkpoint, float32 on the device:
        "gate_up_proj" [E, 2I, H] or "down_proj" [E, H, I]."""
        config = self.config
        rows, cols = 2 * config.moe_intermediate_size, config.hidden_size
        shape = (rows, cols) if name == "gate_up_proj" else (cols, rows // 2)
        target = torch.empty((config.num_experts, *shape), device=self.device)
        self._experts(f"{self.prefix}layers.{index}.mlp.experts.", name, target)
        return target

    def _experts(self, prefix, name, target):
        for expert in range(target.shape[0]):
            if name == "down_proj":
                value = self.checkpoint.matrix(f"{prefix}{expert}.down_proj.weight", self.device)
            else:
                value = torch.cat(
                    [
                        self.checkpoint.matrix(f"{prefix}{expert}.{part}_proj.weight", self.device)
                        for part in ("gate", "up")
                    ]
                )
            target[expert].copy_(value)

    def embed_tokens(self, ids):
        """Token ids [T] -> the layers' input [1, T, hc_count * hidden]."""
        rows = torch.from_numpy(np.array(self.embed[np.asarray(ids)]))
        hidden = decode(rows, self.embed_dtype).to(self.device, self.dtype)[None]
        return hidden.repeat(1, 1, self.config.hc_count)

    def run(self, layer, hidden, ids):
        """One sequence through one layer, as Qwen4ExpTextModel.forward does without a cache."""
        length = hidden.shape[1]
        positions = torch.arange(length, device=self.device).view(1, 1, -1)
        mask = self.modeling.create_causal_mask(
            config=self.config,
            inputs_embeds=hidden[..., : self.config.hidden_size],
            attention_mask=None,
            past_key_values=None,
            position_ids=positions[0],
            allow_is_causal_skip=False,
        )
        embeddings = self.rotary(hidden, positions.expand(3, 1, -1))
        return layer(
            hidden,
            position_embeddings=embeddings,
            attention_mask=mask,
            conv_mask=None,
            past_key_values=None,
            ple_input_ids=torch.as_tensor(ids, device=self.device)[None],
        )

    def logits(self, hidden, last=True):
        """The layers' output [1, T, hc_count * hidden] -> logits [T, vocabulary], or of
        the last position alone [vocabulary]."""
        if self.head is None:
            mixer = self.modeling.Qwen4ExpTextGatedResidual(self.config, use_combine=False)
            mixer = mixer.to(self.device, self.dtype).eval().requires_grad_(False)
            for name, target in mixer.named_parameters():
                stored = f"{self.prefix}hyper_connection_mixer.{name}"
                value = self.checkpoint.matrix(stored, self.device)
                target.copy_(self.dense(stored, value) if self.dense and value.ndim == 2 else value)
            head = self.checkpoint.matrix("lm_head.weight", self.device)
            self.head = mixer, (self.dense("lm_head.weight", head) if self.dense else head).to(self.dtype)
        mixer, weight = self.head
        mixed = mixer(hidden[:, -1:] if last else hidden)[0]
        return weight @ mixed[0] if last else mixed @ weight.T

    @torch.no_grad()
    def forward(self, ids, progress=None):
        hidden = self.embed_tokens(ids)
        for index in range(self.config.num_hidden_layers):
            layer = self.layer(index)
            hidden = self.run(layer, hidden, ids)
            del layer
            if progress:
                progress(index, hidden)
        return self.logits(hidden)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_dir")
    parser.add_argument("prompt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args(argv)
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_file(args.model_dir)))
    ids = tokenizer.encode(args.prompt).ids
    stream = Stream(args.model_dir, args.device)

    def progress(index, hidden):
        print(f"layer {index:2d}  |h| {hidden.abs().max().item():.3g}", flush=True)

    logits = stream.forward(ids, progress)
    best = torch.topk(torch.softmax(logits.float(), -1), args.top)
    for share, token in zip(best.values.tolist(), best.indices.tolist()):
        print(f"{share:6.3f}  {tokenizer.decode([token])!r}")


if __name__ == "__main__":
    main()

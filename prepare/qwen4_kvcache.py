"""What a quantized K/V cache costs Qwen4-35B-A3B, measured on the original checkpoint.

The full-attention layers keep each token's key (normalized and rotated) and value for
later tokens to read. Here they go through a cache format on their way into attention,
in transformers' reference model run one layer at a time (`prepare/qwen4_stream.py`),
and the next-token distributions are compared with those from exact keys and values,
over the tokens the assistant produces (the model's predictions elsewhere in a
transcript are untrained and move with any rounding):

    venv-qwen4/bin/python prepare/qwen4_kvcache.py models/Qwen4-35B-A3B-FP8 \
        --sequences data/qwen4-calib/eval.json --limit 12 --text NOTES.md README.md \
        [--formats fp8 nvfp4] [--device cuda]

Formats:
    bf16     what the server computes in: the floor every other format is read against
    fp8      one e4m3 byte per element (what Inkling's port keeps): 8 bits
    nvfp4    vLLM's `_store_qat_row` (qwen4_exp/nvidia/ops/qsa_nvfp4.py): e2m1 codes,
             one e4m3 scale per 16 elements, scale = max / 6: 4.5 bits
    k4, v4   nvfp4 for the keys or the values alone, the other fp8
    i8, i6   signed integers with one bf16 scale per head (256 elements): e4m3 has
             three mantissa bits whatever the magnitude, an integer grid is finer
             for vectors whose elements are of one size
    i6g, i5g, i4g   integers with one e4m3 scale per 16 elements: 6.5, 5.5, 4.5 bits

Next to the KL, the loss on the transcripts' own next tokens (NLL) with each format
minus the loss with exact keys and values, paired per token: the KL says how far a
format moves the predictions, this says whether it moves them away from the text. The
checkpoint is said to be trained with the nvfp4 cache (vLLM allows that format for
this architecture alone and calls it QAT), so a move need not be a loss.

`--text` files are tokenized as plain text and cut into windows of `--window` tokens:
past `indexer_budget` (2048) tokens a query reads only the blocks the index selects, as
it does at any longer context. The index's own keys are not touched: upstream keeps
them out of the 4-bit format too.
"""

import argparse
import json
import sys
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).parent))
import qwen4_calib  # noqa: E402
from qwen4_stream import Stream  # noqa: E402

QUERIES = 1024  # attention rows per step: the reference keeps [heads, queries, keys] in fp32
LEVELS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)  # midpoints of e2m1's 0, .5, 1, 1.5, 2, 3, 4, 6
VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def fp8(x):
    return x.clamp(-448, 448).to(torch.float8_e4m3fn).to(x.dtype)


def nvfp4(x):
    """x [..., D] -> what `_store_qat_row` stores and attention reads back."""
    groups = x.float().unflatten(-1, (-1, 16))
    scale = fp8((groups.abs().amax(-1, keepdim=True) / 6).clamp(2.0**-9, 448.0))
    magnitude = groups.abs()
    code = sum(
        (magnitude >= level * scale if number % 2 else magnitude > level * scale).long()
        for number, level in enumerate(LEVELS)
    )
    values = torch.tensor(VALUES, device=x.device)[code] * scale
    return torch.copysign(values, groups).flatten(-2).to(x.dtype)


def linear(bits, group):
    """Signed integers of `bits` bits, one scale per `group` elements: the group's
    largest magnitude over the largest code, kept as an e4m3 byte (as nvfp4's) for
    groups of 16 and in bf16 for a whole head."""
    top = 2 ** (bits - 1) - 1

    def store(x):
        groups = x.float().unflatten(-1, (-1, group))
        scale = (groups.abs().amax(-1, keepdim=True) / top).clamp(min=2.0**-9)
        # Rounded to its own format from a little above, so it never lands below: a
        # scale rounded down clips the group's largest element by up to 1/16.
        scale = fp8(scale * 1.07) if group == 16 else bf16(scale * (1 + 2.0**-7))
        return ((groups / scale).round().clamp(-top, top) * scale).flatten(-2).to(x.dtype)

    return store


def bf16(x):
    return x.to(torch.bfloat16).to(x.dtype)


FORMATS = {
    "exact": (None, None),
    "bf16": (bf16, bf16),
    "fp8": (fp8, fp8),
    "nvfp4": (nvfp4, nvfp4),
    "k4": (nvfp4, fp8),
    "v4": (fp8, nvfp4),
    "i8": (linear(8, 256),) * 2,
    "i6": (linear(6, 256),) * 2,
    "i6g": (linear(6, 16),) * 2,
    "i5g": (linear(5, 16),) * 2,
    "i4g": (linear(4, 16),) * 2,
}
BITS = {"exact": 32, "bf16": 16, "fp8": 8, "nvfp4": 4.5, "k4": 6.25, "v4": 6.25}
BITS |= {"i8": 8.06, "i6": 6.06, "i6g": 6.5, "i5g": 5.5, "i4g": 4.5}


def cached(name):
    """Context: the reference attention reads keys and values through format `name`."""
    from transformers.modeling_utils import AttentionInterface

    store_key, store_value = FORMATS[name]
    plain = AttentionInterface._global_mapping["sdpa"]

    def attention(module, query, key, value, attention_mask, **kwargs):
        if store_key:  # the cache holds bf16 keys' codes
            key = store_key(key.to(torch.bfloat16).to(key.dtype))
            value = store_value(value)
        parts = [
            plain(module, query[:, :, start : start + QUERIES], key, value,
                  attention_mask[:, :, start : start + QUERIES], **kwargs)[0]
            for start in range(0, query.shape[2], QUERIES)
        ]  # fmt: skip
        return torch.cat(parts, dim=1), None

    return mock.patch.dict(AttentionInterface._global_mapping, sdpa=attention)


def final_streams(stream, sequences, formats):
    """{format: [the last layer's output per sequence]}; formats share every layer's
    work until the first attention layer tells them apart."""
    embedded = [stream.embed_tokens(ids)[0].cpu() for ids in sequences]
    hidden = {name: list(embedded) for name in formats}
    for index, kind in enumerate(stream.config.layer_types):
        layer = stream.layer(index)
        for number, ids in enumerate(sequences):
            done = {}
            for name in formats:
                source = hidden[name][number]
                key = id(source) if kind == "linear_attention" else (id(source), FORMATS[name])
                if key not in done:
                    with cached(name):
                        done[key] = stream.run(layer, source.to(stream.device)[None], ids)[0].cpu()
                hidden[name][number] = done[key]
        del layer
        print(f"layer {index:2d}", end="\r", file=sys.stderr, flush=True)
    return hidden


def divergence(stream, reference, candidate, ids, candidate_stream=None):
    """Per position: KL(reference || candidate) in nats, whether the top token agrees,
    and the loss on the sequence's own next token with the candidate minus with the
    reference (0 at the last position, which has none). `candidate_stream`: the
    stream whose head reads the candidate, when it is not the reference's."""
    other = candidate_stream or stream
    kl, agree, loss = [], [], []
    targets = torch.tensor([*ids[1:], 0], device=stream.device)[:, None]
    for start in range(0, len(reference), 256):  # the vocabulary is 248k wide
        rows = slice(start, start + 256)
        ours = torch.log_softmax(other.logits(candidate[None, rows].to(stream.device), last=False), -1)
        theirs = torch.log_softmax(stream.logits(reference[None, rows].to(stream.device), last=False), -1)
        kl.append((theirs.exp() * (theirs - ours)).sum(-1).cpu())
        agree.append((theirs.argmax(-1) == ours.argmax(-1)).cpu())
        loss.append((theirs.gather(1, targets[rows]) - ours.gather(1, targets[rows]))[:, 0].cpu())
    return torch.cat(kl), torch.cat(agree), torch.cat(loss)


def text_windows(model_dir, paths, window, per_file):
    encode = qwen4_calib.tokenizer(model_dir)
    for path in paths:
        ids = encode(Path(path).read_text(), add_special_tokens=False)["input_ids"]
        for start in range(0, min(len(ids) - window, (per_file - 1) * window) + 1, window):
            yield Path(path).name, ids[start : start + window]


def measure(model_dir, sequences, groups, formats, device="cuda"):
    """-> {format: {group: {"tokens", "kl", "kl_p99", "kl_max", "top1_agreement",
    "nll_delta", "nll_delta_se"}}}, over the positions whose next token is the
    assistant's (`qwen4_calib.answer_masks`)."""
    stream = Stream(model_dir, device)
    counted = [torch.tensor(mask[1:] + [False]) for mask in qwen4_calib.answer_masks(model_dir, sequences)]
    with torch.no_grad():
        hidden = final_streams(stream, sequences, ["exact", *formats])
        results = {}
        for name in formats:
            parts = {}
            for number, group in enumerate(groups):
                each = divergence(stream, hidden["exact"][number], hidden[name][number], sequences[number])
                parts.setdefault(group, []).append(tuple(part[counted[number]] for part in each))
            results[name] = {}
            for group, every in parts.items():
                kl, agree, loss = (torch.cat(part) for part in zip(*every))
                results[name][group] = {
                    "tokens": len(kl),
                    "kl": kl.mean().item(),
                    "kl_p99": kl.quantile(0.99).item(),
                    "kl_max": kl.max().item(),
                    "top1_agreement": agree.float().mean().item(),
                    "nll_delta": loss.mean().item(),
                    "nll_delta_se": (loss.std() / len(loss) ** 0.5).item(),
                }
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_dir")
    parser.add_argument("--sequences", help="{'sequences': [[ids]]} as prepare/qwen4_calib.py writes")
    parser.add_argument("--limit", type=int, help="only the first of --sequences")
    parser.add_argument("--longest", type=int, help="only the longest of --sequences")
    parser.add_argument("--text", nargs="*", default=[], help="plain text files, cut into windows")
    parser.add_argument("--window", type=int, default=8192)
    parser.add_argument("--per-file", type=int, default=1, help="windows per text file")
    parser.add_argument("--formats", nargs="+", default=["bf16", "fp8", "nvfp4"], choices=sorted(set(FORMATS) - {"exact"}))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--json", help="write the results here")
    args = parser.parse_args(argv)

    sequences, groups = [], []
    if args.sequences:
        sequences += json.loads(Path(args.sequences).read_text())["sequences"][: args.limit]
        if args.longest:
            sequences = sorted(sequences, key=len)[-args.longest :]
        groups += [Path(args.sequences).stem] * len(sequences)
    for name, ids in text_windows(args.model_dir, args.text, args.window, args.per_file):
        sequences.append(ids)
        groups.append(f"text x{args.window}")
    print(f"{len(sequences)} sequences, {sum(map(len, sequences)):,} tokens", flush=True)
    results = measure(args.model_dir, sequences, groups, args.formats, args.device)
    for name, by_group in results.items():
        for group, r in by_group.items():
            print(
                f"{name:6s} {BITS[name]:4} bits  {group:14s} KL {r['kl']:.6f} nats/token "
                f"(99th percentile {r['kl_p99']:.5f}, max {r['kl_max']:.4f}), top token agrees on "
                f"{100 * r['top1_agreement']:.2f}% of {r['tokens']} answer positions, "
                f"NLL {r['nll_delta']:+.5f} +- {r['nll_delta_se']:.5f}"
            )
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

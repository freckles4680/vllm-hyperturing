"""GPTQ (INT4, group 128, asymmetric) of Qwen4-35B-A3B's routed experts, layer by layer.

The original checkpoint fits neither the card nor the host's RAM, so the calibration
set goes through transformers' reference model one layer at a time
(`prepare/qwen4_stream.py`), its activations between layers on disk:

    for each layer
        attention half     every sequence, original weights; the experts' input x, the
                           residual streams and the injection weights are kept
        gate_up (w13)      H = sum over an expert's tokens of gamma^2 x x^T, then GPTQ
        down (w2)          H = sum of a a^T, a = silu(gate) * up * gamma from the
                           already quantized gate_up, so w2 also absorbs its error
        expert half        with the quantized experts: the next layer calibrates on
                           what it will see at run time

The GPTQ step, its damping and its prior for experts that saw few tokens are Inkling's
(`prepare/gptq_experts.py`), the INT4 layout `prepare/int4_awq.py`'s.

    venv-qwen4/bin/python prepare/qwen4_gptq.py calibrate models/Qwen4-35B-A3B-FP8 \
        data/qwen4-calib/calib.json data/qwen4-int4 --device cuda
    venv-qwen4/bin/python prepare/qwen4_gptq.py score models/Qwen4-35B-A3B-FP8 \
        data/qwen4-calib/eval.json data/qwen4-int4 --device cuda

`calibrate` writes data/qwen4-int4/layer_NN.pt (codes, zero points, scales per expert
matrix) and resumes at the first layer without one. `score` runs the held-out set
through the original and through the quantized experts and prints the KL divergence of
the next-token distributions (mean and median), how often the top token agrees and the
change in the loss on the transcripts' own next tokens, over the tokens the assistant
produces (`qwen4_calib.answer_masks`: the model's predictions elsewhere in a
transcript are untrained). `--rtn` on `score`
rounds to nearest instead of reading the layer files: the baseline GPTQ has to beat.

Disk: 32 KiB per calibration token while it runs (two copies of the residual streams in
fp16), 0.8 GiB per finished layer.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import int4_awq  # noqa: E402
import qwen4_calib  # noqa: E402
from gptq_experts import _run_gptq  # noqa: E402
from qwen4_kvcache import divergence  # noqa: E402
from qwen4_stream import Stream, int8_rows  # noqa: E402

CHUNK = 8192  # tokens per step of the expert half


class NoExperts(torch.nn.Module):
    """In place of a layer's MoE block: the attention half alone."""

    def forward(self, hidden):
        return torch.zeros_like(hidden)


def attention_half(stream, layer, hidden, ids):
    """One sequence through a layer whose MoE block is `NoExperts`.

    -> (x [T, H] the experts' input, base [T, hc * H] the streams before the experts'
    output is added, injection [T, hc] what multiplies that output per stream).
    """
    kept = {}
    hook = layer.mlp_hyper_connection.register_forward_hook(lambda module, args, out: kept.update(out=out))
    try:
        base = stream.run(layer, hidden, ids)
    finally:
        hook.remove()
    x, _, injection = kept["out"]
    return x[0], base[0], injection[0]


def add_experts(base, out, injection):
    """The layer's output from `attention_half`'s parts and the MoE block's output."""
    return base + (out.unsqueeze(-2) * injection.unsqueeze(-1)).flatten(-2)


def expert_rows(ids, gamma, expert):
    """(token index, routing weight) of the rows a chunk sends to `expert`."""
    token, slot = torch.where(ids == expert)
    return token, gamma[token, slot]


def hessians(chunks, num_experts, dim, inputs):
    """sum of a^T a per expert; `inputs(x, token, gamma, expert)` -> a [n, dim]."""
    first = next(iter(chunks()))[0]
    total = torch.zeros((num_experts, dim, dim), device=first.device)
    count = torch.zeros(num_experts, dtype=torch.long, device=first.device)
    for x, ids, gamma in chunks():
        for expert in ids.unique().tolist():
            token, weight = expert_rows(ids, gamma, expert)
            rows = inputs(x, token, weight, expert)
            total[expert].addmm_(rows.T, rows)
            count[expert] += len(token)
    return total, count


def swiglu(x, gate_up):
    gate, up = (x @ gate_up.T).chunk(2, dim=-1)
    return F.silu(gate) * up


def round_to_nearest(weight, step=32):
    """`int4_awq.quantize`, a few experts at a time (its clip search holds 13 candidates)."""
    parts = [int4_awq.quantize(weight[start : start + step]) for start in range(0, len(weight), step)]
    return tuple(torch.cat(part) for part in zip(*parts))


def quantize_layer(chunks, gate_up, down):
    """GPTQ of one layer's experts. `chunks()` yields (x [n, H] float32, ids [n, k],
    gamma [n, k]) over the calibration tokens; gate_up [E, 2I, H], down [E, H, I].

    -> ((codes, zeros, scales) of gate_up, the same of down, tokens per expert)
    """
    experts = gate_up.shape[0]
    h13, count = hessians(chunks, experts, gate_up.shape[2], lambda x, token, weight, _: x[token] * weight[:, None])
    c13 = _run_gptq(gate_up, h13, count)
    del h13
    quantized = int4_awq.dequantize(*c13)
    h2, _ = hessians(
        chunks,
        experts,
        down.shape[2],
        lambda x, token, weight, expert: swiglu(x[token], quantized[expert]) * weight[:, None],
    )
    c2 = _run_gptq(down, h2, count)
    return c13, c2, count


def experts_out(x, ids, gamma, gate_up, down):
    """The routed experts' output for a chunk (the shared expert is not in it)."""
    out = torch.zeros_like(x)
    for expert in ids.unique().tolist():
        token, weight = expert_rows(ids, gamma, expert)
        out.index_add_(0, token, (swiglu(x[token], gate_up[expert]) @ down[expert].T) * weight[:, None])
    return out


def route(mlp, x):
    _, gamma, ids = mlp.gate(x)
    return ids, gamma.float()


def moe_out(mlp, x, ids, gamma, gate_up, down):
    """The MoE block's output for a chunk with the given routed experts."""
    shared = torch.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    return experts_out(x, ids, gamma, gate_up, down) + shared


def load_sequences(path):
    return json.loads(Path(path).read_text())["sequences"]


def layer_file(out_dir, index):
    return Path(out_dir) / f"layer_{index:02d}.pt"


def calibrate(model_dir, calib, out_dir, device="cuda", layers=None):
    out_dir = Path(out_dir)
    work = out_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    stream = Stream(model_dir, device)
    config = stream.config
    sequences = load_sequences(calib)
    starts = np.concatenate([[0], np.cumsum([len(ids) for ids in sequences])])
    total, width = int(starts[-1]), config.hc_count * config.hidden_size
    state_file = work / "state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else None
    if state and state["tokens"] != total:
        raise SystemExit(f"{work} holds a run over {state['tokens']} tokens, {calib} has {total}")

    def streams(name, mode):
        return np.lib.format.open_memmap(work / f"hidden_{name}.npy", mode, np.float16, (total, width))

    if state is None:
        hidden = streams("a", "w+")
        for start, ids in zip(starts, sequences):
            hidden[start : start + len(ids)] = stream.embed_tokens(ids)[0].cpu().numpy()
        hidden.flush()
        state = {"tokens": total, "next": 0, "hidden": "a"}
        state_file.write_text(json.dumps(state))
    last = config.num_hidden_layers if layers is None else min(layers, config.num_hidden_layers)
    for index in range(state["next"], last):
        began = time.time()
        source = streams(state["hidden"], "r")
        other = "b" if state["hidden"] == "a" else "a"
        target = streams(other, "w+")
        inputs = np.lib.format.open_memmap(work / "x.npy", "w+", np.float16, (total, config.hidden_size))
        injection = np.empty((total, config.hc_count), np.float32)
        ids_all = np.empty((total, config.num_experts_per_tok), np.int16)
        gamma_all = np.empty((total, config.num_experts_per_tok), np.float32)

        layer = stream.layer(index, experts=False)
        mlp, layer.mlp = layer.mlp, NoExperts()
        with torch.no_grad():
            for start, ids in zip(starts, sequences):
                rows = slice(start, start + len(ids))
                hidden = torch.from_numpy(np.array(source[rows])).to(device, torch.float32)[None]
                x, base, inject = attention_half(stream, layer, hidden, ids)
                routed, gamma = route(mlp, x)
                inputs[rows], target[rows] = x.cpu().numpy(), base.cpu().numpy()
                injection[rows], ids_all[rows] = inject.cpu().numpy(), routed.cpu().numpy()
                gamma_all[rows] = gamma.cpu().numpy()
        del layer
        attention_seconds = time.time() - began

        def chunks():
            for start in range(0, total, CHUNK):
                rows = slice(start, start + CHUNK)
                yield (
                    torch.from_numpy(inputs[rows]).to(device, torch.float32),
                    torch.from_numpy(ids_all[rows]).to(device, torch.long),
                    torch.from_numpy(gamma_all[rows]).to(device),
                )

        with torch.no_grad():
            gate_up = stream.expert_weights(index, "gate_up_proj")
            down = stream.expert_weights(index, "down_proj")
            c13, c2, count = quantize_layer(chunks, gate_up, down)
            gate_up_q, down_q = int4_awq.dequantize(*c13), int4_awq.dequantize(*c2)
            x, routed, gamma = next(iter(chunks()))
            exact = experts_out(x, routed, gamma, gate_up, down)
            error = (experts_out(x, routed, gamma, gate_up_q, down_q) - exact).pow(2).sum() / exact.pow(2).sum()
            del gate_up, down, exact
            for number, (x, routed, gamma) in enumerate(chunks()):
                rows = slice(number * CHUNK, number * CHUNK + len(x))
                out = moe_out(mlp, x, routed, gamma, gate_up_q, down_q)
                base = torch.from_numpy(target[rows]).to(device, torch.float32)
                inject = torch.from_numpy(injection[rows]).to(device)
                target[rows] = add_experts(base, out, inject).cpu().numpy()
        target.flush()
        torch.save(
            {"gate_up_proj": tuple(t.cpu() for t in c13), "down_proj": tuple(t.cpu() for t in c2)},
            layer_file(out_dir, index),
        )
        state.update(next=index + 1, hidden=other)
        state_file.write_text(json.dumps(state))
        print(
            f"layer {index:2d}: experts' output off by {error.sqrt().item():.4f} (relative, first "
            f"{CHUNK} tokens), tokens per expert min/median {int(count.min())}/{int(count.median())}, "
            f"attention {attention_seconds:.0f} s, all {time.time() - began:.0f} s",
            flush=True,
        )
        del gate_up_q, down_q, mlp


def final_streams(stream, sequences, experts=None):
    """Every sequence through every layer -> [the last layer's output per sequence].

    `experts(index)` -> (gate_up, down) to run in place of the checkpoint's, or None.
    """
    hidden = [stream.embed_tokens(ids)[0].cpu() for ids in sequences]
    for index in range(stream.config.num_hidden_layers):
        layer = stream.layer(index, experts=experts(index) if experts else True)
        for number, ids in enumerate(sequences):
            hidden[number] = stream.run(layer, hidden[number].to(stream.device)[None], ids)[0].cpu()
        del layer
        print(f"layer {index:2d}", end="\r", file=sys.stderr, flush=True)
    return hidden


def score(model_dir, held_out, out_dir, device="cuda", rtn=False, limit=None, w8=False, experts=True):
    """`w8`: the candidate also holds the port's int8 matrices (qwen4_stream.int8_rows);
    `experts=False` leaves it the original experts (the int8 matrices alone)."""
    stream = Stream(model_dir, device)
    candidate = Stream(model_dir, device, dense=int8_rows) if w8 else stream
    sequences = load_sequences(held_out)[:limit]

    def quantized(index):
        if rtn:
            parts = [round_to_nearest(stream.expert_weights(index, name)) for name in ("gate_up_proj", "down_proj")]
        else:
            saved = torch.load(layer_file(out_dir, index))
            parts = [tuple(t.to(device) for t in saved[name]) for name in ("gate_up_proj", "down_proj")]
        return tuple(int4_awq.dequantize(*part) for part in parts)

    masks = qwen4_calib.answer_masks(model_dir, sequences)
    parts = []
    with torch.no_grad():
        original = final_streams(stream, sequences)
        changed = final_streams(candidate, sequences, quantized if experts else None)
        for ours, theirs, mask, ids in zip(changed, original, masks, sequences):
            # Position p predicts token p + 1: it counts when that token is the model's to give.
            counted = torch.tensor(mask[1:] + [False])
            parts.append(tuple(part[counted] for part in divergence(stream, theirs, ours, ids, candidate)))
    kl, agree, loss = (torch.cat(part) for part in zip(*parts))
    result = {
        "tokens": len(kl),
        "kl": kl.mean().item(),
        "kl_median": kl.median().item(),  # a flipped expert moves a few positions a lot
        "top1_agreement": agree.float().mean().item(),
        "nll_delta": loss.mean().item(),  # loss on the transcripts' own next tokens, minus the original's
        "nll_delta_se": (loss.std() / len(loss) ** 0.5).item(),
    }
    label = ("round to nearest" if rtn else str(out_dir)) if experts else "original experts"
    label += ", int8 matrices" if w8 else ""
    print(
        f"{label}: KL {result['kl']:.5f} nats per token (median "
        f"{result['kl_median']:.6f}), top token agrees on {100 * result['top1_agreement']:.2f}% of "
        f"{result['tokens']} answer positions, NLL {result['nll_delta']:+.5f} +- {result['nll_delta_se']:.5f}"
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("calibrate", "score"))
    parser.add_argument("model_dir")
    parser.add_argument("sequences")
    parser.add_argument("out_dir")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--layers", type=int, help="calibrate: stop after this many layers")
    parser.add_argument("--rtn", action="store_true", help="score: round to nearest, no layer files")
    parser.add_argument("--limit", type=int, help="score: only the first sequences")
    parser.add_argument("--w8", action="store_true", help="score: with the port's int8 matrices and head")
    parser.add_argument("--original-experts", action="store_true", help="score: the int8 matrices alone")
    args = parser.parse_args(argv)
    if args.command == "calibrate":
        calibrate(args.model_dir, args.sequences, args.out_dir, args.device, args.layers)
    else:
        score(
            args.model_dir, args.sequences, args.out_dir, args.device, args.rtn, args.limit, args.w8,
            not args.original_experts,
        )


if __name__ == "__main__":
    main()

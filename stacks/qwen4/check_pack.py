"""Does vLLM compute, on a packed checkpoint, what the reference model computes with the
same INT4 experts? Next-token log-probabilities of a few prompts, both ways.

    # 1. the server side (holds the card): top tokens and their log-probabilities
    venv-qwen4/bin/python stacks/qwen4/check_pack.py serve <packed dir> out.json [--max-len 8192]
    #    or from a server that is up: check_pack.py http http://127.0.0.1:18031 <model dir> out.json
    # 2. the reference (prepare/qwen4_stream.py, fp32) with the same experts
    venv-qwen4/bin/python stacks/qwen4/check_pack.py reference <source dir> <layer dir | --rtn> out.json

`--original` in place of the layer directory compares with the source's own experts: the
control, a served unquantized model against the reference (what bf16 kernels alone change).

Prompts are token ids (plain text of several lengths, the longest past the index's
budget of 2048 tokens when --max-len allows), so both sides read the same input.
"""

import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "prepare"))
TEXT = "The quick brown fox jumps over the lazy dog. Numbers: 1, 2, 3, 5, 8, 13. def add(a, b): return a + b. "
LENGTHS = (9, 40, 200, 700, 2600)
TOP = 20


def prompts(model_dir, max_len):
    from qwen4_calib import tokenizer

    ids = tokenizer(model_dir)(TEXT * 400, add_special_tokens=False)["input_ids"]
    return [ids[:length] for length in LENGTHS if length < max_len]


def serve(packed, out, max_len):
    from vllm import LLM, SamplingParams

    llm = LLM(
        str(packed), max_model_len=max_len, gpu_memory_utilization=float(os.environ.get("GPU_UTIL", 0.9)),
        enforce_eager=True, max_num_seqs=1, enable_prefix_caching=False, dtype="bfloat16",
        kv_cache_dtype=os.environ.get("KV", "auto"),
    )  # fmt: skip
    results = []
    for ids in prompts(packed, max_len):
        output = llm.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=1, temperature=0, logprobs=TOP))
        top = output[0].outputs[0].logprobs[0]
        results.append({"ids": ids, "top": {str(token): entry.logprob for token, entry in top.items()}})
        print("OK", len(ids), "tokens", flush=True)
    Path(out).write_text(json.dumps(results))


def http(url, model_dir, out, max_len):
    """The same from a server that is already up (stacks/qwen4/serve_try.sh)."""
    import urllib.request

    results = []
    for ids in prompts(model_dir, max_len):
        body = {"model": "qwen4", "prompt": ids, "max_tokens": 1, "temperature": 0, "logprobs": TOP}
        request = urllib.request.Request(
            url.rstrip("/") + "/v1/completions",
            json.dumps(body | {"return_tokens_as_token_ids": True}).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=900) as response:
            top = json.load(response)["choices"][0]["logprobs"]["top_logprobs"][0]
        results.append({"ids": ids, "top": {token.removeprefix("token_id:"): value for token, value in top.items()}})
        print("OK", len(ids), "tokens", flush=True)
    Path(out).write_text(json.dumps(results))


def reference(source, layers, out, device):
    import int4_awq
    import qwen4_gptq
    from qwen4_stream import Stream

    served = json.loads(Path(out).read_text())
    stream = Stream(source, device)

    def experts(index):
        if layers == "--rtn":
            parts = [qwen4_gptq.round_to_nearest(stream.expert_weights(index, n)) for n in ("gate_up_proj", "down_proj")]
        else:
            saved = torch.load(Path(layers) / f"layer_{index:02d}.pt")
            parts = [tuple(t.to(device) for t in saved[n]) for n in ("gate_up_proj", "down_proj")]
        return tuple(int4_awq.dequantize(*part) for part in parts)

    with torch.no_grad():
        ids = [case["ids"] for case in served]
        hidden = qwen4_gptq.final_streams(stream, ids, None if layers == "--original" else experts)
        worst = 0.0
        for case, final in zip(served, hidden):
            ours = torch.log_softmax(stream.logits(final[None].to(device)), -1)
            tokens = torch.tensor([int(token) for token in case["top"]], device=device)
            theirs = torch.tensor(list(case["top"].values()), device=device)
            off = (ours[tokens] - theirs).abs()
            same = int(ours.argmax()) == int(tokens[theirs.argmax()])
            worst = max(worst, off.max().item())
            # KL(server || reference) over the server's top tokens, which hold nearly all its mass:
            # the tail's log-probabilities move a lot between bf16 kernels and an fp32 reference
            # without moving the distribution.
            kl = (theirs.exp() * (theirs - ours[tokens])).sum().item()
            print(
                f"{len(case['ids']):5d} tokens: top token {'the same' if same else 'DIFFERENT'}, KL {kl:.5f} nats over "
                f"the server's top {len(tokens)} ({theirs.exp().sum():.4f} of its mass); their log-probabilities off "
                f"by {off.mean():.4f} on average, {off.max():.4f} at most (reference top-1 {ours.max():.3f}, "
                f"server {theirs.max():.3f})"
            )
    print(f"worst log-probability difference {worst:.4f} nats")


if __name__ == "__main__":
    command, args = sys.argv[1], sys.argv[2:]
    max_len = int(args[args.index("--max-len") + 1]) if "--max-len" in args else 8192
    if command == "serve":
        serve(Path(args[0]).resolve(), args[1], max_len)
    elif command == "http":
        http(args[0], args[1], args[2], max_len)
    else:
        reference(args[0], args[1], args[2], os.environ.get("DEVICE", "cuda"))

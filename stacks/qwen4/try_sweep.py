"""The random Qwen4-Exp model through every tile-table branch: prompt lengths, requests at
once, a prefix hit, sampling, then prefill and decode speed. stacks/qwen4/run_try.sh runs it."""

import os
import sys
import time
from pathlib import Path

from vllm import LLM, SamplingParams

if __name__ == "__main__":
    eager = "--eager" in sys.argv
    extra = {}
    if "--fp8" in sys.argv:
        extra["kv_cache_dtype"] = "fp8"
    llm = LLM(
        os.environ.get("MODEL") or str(Path(__file__).resolve().parents[2] / ".local/qwen4exp-tiny"),
        max_model_len=int(os.environ.get("MAX_LEN", 40000)), gpu_memory_utilization=0.5,
        enforce_eager=eager,
        max_num_seqs=4, enable_prefix_caching=True, dtype="bfloat16", **extra,
    )
    base = "The quick brown fox jumps over the lazy dog. "
    sp = SamplingParams(max_tokens=48, temperature=0)

    def run(label, prompts, params=sp):
        t = time.time()
        out = llm.generate(prompts, params)
        new = sum(len(o.outputs[0].token_ids) for o in out)
        lens = [len(o.prompt_token_ids) for o in out]
        print("OK", label, lens, "prompt tokens", new, "new", round(time.time() - t, 2), "s", flush=True)
        return out

    for words in (1, 3, 12, 30, 60, 120, 250, 600, 1500, 3000):  # every tile table branch
        run(f"len{words}", [f"{words}: " + base * words])
    for n in (2, 3, 4):
        run(f"conc{n}", [f"c{n}-{i}: " + base * (100 * (i + 1)) for i in range(n)])
    run("prefix-hit", ["3000: " + base * 3000 + " And then?"])
    sampled = SamplingParams(max_tokens=48, temperature=0.8, top_p=0.9)
    run("sampled", [f"s{i} " + base * 50 for i in range(3)], sampled)
    # speed, kernels compiled: prefill of an unseen long prompt, then decode on it
    t = time.time()
    o = run("prefill", ["speed A: " + base * 3000], SamplingParams(max_tokens=1, temperature=0))
    print(f"SPEED prefill {len(o[0].prompt_token_ids) / (time.time() - t):.0f} tok/s", flush=True)
    t = time.time()
    o = run("decode", ["speed A: " + base * 3000], SamplingParams(max_tokens=200, temperature=0, ignore_eos=True))
    rate = len(o[0].outputs[0].token_ids) / (time.time() - t)
    print(f"SPEED decode {rate:.1f} tok/s (4 layers, 32 experts: not the model's speed)", flush=True)

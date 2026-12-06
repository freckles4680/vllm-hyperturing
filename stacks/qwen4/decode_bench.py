"""Decode speed of a server that is up on three kinds of answer (client side, streamed).

    python3 stacks/qwen4/decode_bench.py [port=18031] [new=400] [temperature=0]

Prose, code and JSON, one request at a time, thinking off: tokens per second from the
first streamed token to the last, and from the server's counters the drafter's accepted
share of its tokens and the tokens a step emits. At temperature 0 the drafter's acceptance repeats from
run to run, so two servers compare on the same text.
"""

import json
import sys
import time
import urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else 18031
new = int(sys.argv[2]) if len(sys.argv) > 2 else 400
temperature = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0

PROMPTS = {
    "prose": "Explain how a refrigerator moves heat from its inside to the room, for a curious adult. "
    "Cover the compressor, the expansion valve and why the back of it is warm. About 500 words.",
    "code": "Write a Python module with an LRU cache class (get, put, a capacity, O(1) operations, "
    "no functools), type hints, docstrings, and pytest tests for eviction order and updates.",
    "json": "Invent an inventory of 12 products for a hardware store and return it as a JSON array of "
    "objects with the keys sku, name, category, price_eur, stock and supplier. JSON only.",
}


def counters() -> dict[str, float]:
    """The speculative decoding counters of /metrics (empty without a drafter)."""
    text = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30).read().decode()
    found = {}
    for line in text.splitlines():
        for key in ("num_drafts", "num_draft_tokens", "num_accepted_tokens"):
            if line.startswith(f"vllm:spec_decode_{key}_total"):
                found[key] = float(line.rsplit(" ", 1)[1])
    return found


def run(prompt: str) -> tuple[int, float]:
    body = {
        "model": "qwen4", "messages": [{"role": "user", "content": prompt}],
        "max_tokens": new, "temperature": temperature, "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }  # fmt: skip
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    first = last = None
    tokens = 0
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[6:])
            if event.get("usage"):
                tokens = event["usage"]["completion_tokens"]
            elif event["choices"] and first is None:
                first = time.time()
            last = time.time()
    return tokens, last - first


run(PROMPTS["prose"][:40])  # the kernels' first use
rates = []
for name, prompt in PROMPTS.items():
    before = counters()
    tokens, seconds = run(prompt)
    after = counters()
    rates.append(tokens / seconds)
    drafts = ""
    if after.get("num_drafts", 0) > before.get("num_drafts", 0):
        d = {key: after[key] - before[key] for key in after}
        drafts = (
            f"  {100 * d['num_accepted_tokens'] / d['num_draft_tokens']:3.0f}% of drafts accepted,"
            f" {1 + d['num_accepted_tokens'] / d['num_drafts']:.2f} tokens a step,"
            f" {1000 * seconds / d['num_drafts']:.1f} ms a step"
        )
    print(f"{name:6s} {tokens:4d} tokens  {tokens / seconds:6.1f} tok/s{drafts}")
print(f"mean   {sum(rates) / len(rates):6.1f} tok/s")

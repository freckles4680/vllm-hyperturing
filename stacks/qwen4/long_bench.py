"""Prefill and decode speed of a server that is up, at one context length (client side).

    python3 stacks/qwen4/long_bench.py [tokens=150000] [new=256] [port=18031]

An unseen prompt of about `tokens` tokens with one new token (prefill), then the same
prompt with `new` tokens: with the prefix cache on that is a hit and the time is the
decode's; without it the prefill's time is subtracted (noisier).
"""

import json
import sys
import time
import urllib.request

tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 150000
new = int(sys.argv[2]) if len(sys.argv) > 2 else 256
port = int(sys.argv[3]) if len(sys.argv) > 3 else 18031


def call(prompt, max_tokens):
    body = {"model": "qwen4", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    start = time.time()
    return json.load(urllib.request.urlopen(request, timeout=6000)), time.time() - start


prompt = f"{time.time()}: " + "The quick brown fox jumps over the lazy dog. " * (tokens // 10)
out, prefill = call(prompt, 1)
count = out["usage"]["prompt_tokens"]
print(f"prefill: {count} tokens in {prefill:.1f} s = {count / prefill:.0f} tok/s", flush=True)
out, hit = call(prompt, 1)
out, total = call(prompt, new + 1)
cached = hit < prefill / 4
decode = total - (hit if cached else prefill)
print(
    f"decode at {count} tokens: {new} tokens in {decode:.2f} s = {new / decode:.1f} tok/s "
    f"({'prefix hit' if cached else 'prefill time subtracted'}, second request {hit:.2f} s)"
)

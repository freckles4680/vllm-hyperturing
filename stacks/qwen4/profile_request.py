"""stacks/qwen4/profile.sh's two helpers: one timed completion request, and the kernel
table of the PyTorch profiler's traces."""

import collections
import glob
import json
import sys
import time
import urllib.request


def request(port, tokens, tag, new):
    """A prompt of about `tokens` tokens -> "seconds prompt_tokens new_tokens"."""
    prompt = f"{tag}: " + "The quick brown fox jumps over the lazy dog. " * (tokens // 10)
    body = {"model": "qwen4", "prompt": prompt, "max_tokens": new, "temperature": 0}
    call = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    start = time.time()
    usage = json.load(urllib.request.urlopen(call, timeout=3000))["usage"]
    print(f"{time.time() - start:.2f} {usage['prompt_tokens']} {usage['completion_tokens']}")


def kernels(traces, per, unit, seconds, top):
    """GPU time by kernel name over the traces in a directory, divided by `per`."""
    used, count = collections.Counter(), collections.Counter()
    for path in glob.glob(traces + "/*.json"):
        for event in json.load(open(path)).get("traceEvents", []):
            if event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
                used[event["name"]] += event.get("dur", 0)
                count[event["name"]] += 1
    total = sum(used.values()) or 1
    print(f"kernels {total / per / 1e3:.2f} {unit} of {seconds * 1e3 / per:.2f} wall (eager, profiler on)")
    for name, time_us in used.most_common(top):
        print(
            f"{time_us / per / 1e3:9.3f} {unit} {100 * time_us / total:5.1f}% {count[name] / per:8.1f}x "
            f"{time_us / count[name]:9.1f}us  {name[:90]}"
        )


if __name__ == "__main__":
    if sys.argv[1] == "--kernels":
        kernels(sys.argv[2], int(sys.argv[3]), sys.argv[4], float(sys.argv[5]), int(sys.argv[6]))
    else:
        request(sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))

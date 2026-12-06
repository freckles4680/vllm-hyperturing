#!/bin/bash
# Kernel time of one prefill, or per decode token, of the packed Qwen4 checkpoint, with
# PyTorch's profiler (the sandbox's nsys is a stub; on the host, bench/profile_*.sh's nsys
# wrapper also sees the kernels replayed inside CUDA graphs).
#   stacks/qwen4/profile.sh <name> prefill|decode [tokens=30000] [gen=128] [extra vllm args...]
# One eager server (stacks/qwen4/serve_try.sh, prefix cache on), a prompt of <tokens>
# prefilled once unprofiled (the kernels compile), then profiled: another prompt of the
# same length (prefill), or <gen> tokens on the same one (decode: a prefix hit).
# Output: the top kernels, .local/prof/qwen4-<name>/ (traces), .local/qwen4-prof-<name>.log.
set -uo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
name=$1 mode=$2 tokens=${3:-30000} gen=${4:-128}
shift 4 2> /dev/null || shift $#
port=${PORT:-18031}
rep=$R/.local/prof/qwen4-$name
rm -rf "$rep" && mkdir -p "$rep"
config="{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$rep\",\"torch_profiler_with_stack\":false,\"torch_profiler_use_gzip\":false}"
MODEL=${MODEL:-$R/data/Qwen4-35B-A3B-INT4} QUANT= PREFIX_CACHING= TRY_TIMEOUT=${TRY_TIMEOUT:-3000} \
	GPU_UTIL=${GPU_UTIL:-0.99} MAX_LEN=${MAX_LEN:-$((tokens + 4096))} PORT=$port \
	"$R/stacks/qwen4/serve_try.sh" "prof-$name" --profiler-config "$config" "$@" > /dev/null &
healthy() { [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$port/health")" = 200 ]; }
for _ in $(seq 1 60); do
	healthy && break
	sleep 5
done
healthy || {
	echo "server failed: .local/qwen4-prof-$name.log" >&2
	exit 1
}
run() { # run <tag> <max_tokens>: seconds, prompt tokens, new tokens
	python3 "$R/stacks/qwen4/profile_request.py" "$port" "$tokens" "$1" "$2"
}
run warm 1 > /dev/null
[ "$mode" = decode ] && run warm "$gen" > /dev/null
curl -s -X POST "localhost:$port/start_profile"
if [ "$mode" = decode ]; then result=$(run warm "$gen"); else result=$(run cold 1); fi
curl -s -X POST --max-time 900 "localhost:$port/stop_profile"
sleep 3
for pid in $(pgrep -f '[v]env-qwen4/bin/vllm serve'); do kill "$pid"; done
read -r seconds prompt new <<< "$result"
if [ "$mode" = decode ]; then per=$new unit="ms/token"; else per=1 unit="ms"; fi
echo "$mode: $prompt prompt tokens, $new new, $seconds s"
python3 "$R/stacks/qwen4/profile_request.py" --kernels "$rep" "$per" "$unit" "$seconds" "${TOP:-30}"

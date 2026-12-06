#!/bin/bash
# TURING_BF16=1 stacks/qwen4/run_try.sh <log name> [--eager] [--fp8]: the sweep on the random
# Qwen4-Exp model (stacks/qwen4/tiny_model.py .local/qwen4exp-tiny <tokenizer dir>) with the
# stack's own vLLM (venv-qwen4). Log: .local/qwen4-<log name>.log.
R=$(cd "$(dirname "$0")/../.." && pwd)
S=$R/stacks/qwen4 V=$R/venv-qwen4
[ -x "$V/bin/vllm" ] || { echo "no $V/bin/vllm: STACK=qwen4 scripts/build-vllm.sh first" >&2; exit 1; }
export CUDA_HOME=$(cat "$V/cuda_home") VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PATH=$CUDA_HOME/bin:$PATH
# nvcc 13.3 rejects gcc 16 (the host's default): gcc-15 where it is installed alongside.
if command -v g++-15 > /dev/null; then
	export CC=gcc-15 CXX=g++-15 NVCC_PREPEND_FLAGS="-ccbin $(command -v g++-15)"
fi
log=$R/.local/qwen4-$1.log
shift
cd "$R/.local" || exit 1 # not the project root: ./vllm there is Inkling's checkout
timeout 1500 taskset -c 0-30 "$V/bin/python" -W ignore "$S/try_sweep.py" "$@" > "$log" 2>&1
echo rc=$?
grep -E '^(OK|SPEED) ' "$log"
grep -E 'Error|error:' "$log" | grep -vE 'RuntimeWarning|Engine core initialization|^\s+raise' | sed -E 's/^\(EngineCore pid=[0-9]+\) ERROR [0-9-]+ [0-9:]+ \[[^]]*\] //' | sort -u | head -8 | cut -c1-400

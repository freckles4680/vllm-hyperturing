#!/bin/bash
# Short-context eager boot of the real checkpoint on the card, for porting work (Phase Q1).
#   stacks/qwen4/serve_try.sh <log name> [extra vllm serve args...]
# Log: .local/qwen4-<log name>.log. Port 18031, this machine only. The n-gram table is
# read from disk (31 GB of host RAM do not hold it), the vision tower is left out, and the
# checkpoint's own tokenizer code runs (--trust-remote-code: the chat encoding is in it).
# MODEL=data/Qwen4-35B-A3B-INT4 QUANT= is the packed checkpoint (prepare/qwen4_pack.py);
# the FP8 one with QUANT's load-time INT4 experts runs out of memory in the constructor.
set -uo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
V=$R/venv-qwen4
[ -x "$V/bin/vllm" ] || { echo "no $V/bin/vllm: STACK=qwen4 scripts/build-vllm.sh first" >&2; exit 1; }
export CUDA_HOME=$(cat "$V/cuda_home") VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PATH=$CUDA_HOME/bin:$PATH TURING_BF16="${TURING_BF16-1}"
# Token embeddings (0.95 GiB) in pinned host memory: the port's switch.
export TURING_EMBED_HOST="${TURING_EMBED_HOST-1}"
# The sparse attention on tensor cores (STACK=qwen4 scripts/build-sm75-kernels.sh).
[ -f "$V/hyperinkling_sm75.so" ] && export TURING_SM75_LIB="${TURING_SM75_LIB-$V/hyperinkling_sm75.so}"
# The index's prefill scores: a workspace this size is allocated at every prefill step of
# every attention layer (512 MiB by default, a quarter of what the cache gets here).
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB-64}"
# The large dense matrices and the head in INT8 (vllm/turing/linear_w8.py), 1.65 GiB less.
export TURING_W8="${TURING_W8-linear_attn.in_proj_qkvz,linear_attn.out_proj,self_attn.qkv_proj,self_attn.o_proj,indexer.index_qk_proj,lm_head,hyper_connection.input_mix,hyper_connection_mixer.input_mix,mlp.shared_expert.,ple.kv_proj}"
# Small matrices that keep their bf16 weight and take the fp16 product at prefill sizes.
export TURING_FP16="${TURING_FP16-mlp.gate,mlp.shared_expert_gate,linear_attn.in_proj_ba,fc_embedding,fc_hidden}"
# nvcc 13.3 rejects gcc 16 (the host's default): gcc-15 where it is installed alongside.
if command -v g++-15 > /dev/null; then
	export CC=gcc-15 CXX=g++-15 NVCC_PREPEND_FLAGS="-ccbin $(command -v g++-15)"
fi
log=$R/.local/qwen4-$1.log
shift
quant=${QUANT-'{"moe":{"weight":"int4_per_group_32"}}'}
cd "$R/.local" || exit 1 # not the project root: ./vllm there is Inkling's checkout
timeout "${TRY_TIMEOUT:-1500}" taskset -c 0-30 ${WRAP:-} "$V/bin/vllm" serve "${MODEL:-$R/models/Qwen4-35B-A3B-FP8}" \
	--served-model-name qwen4 --host 127.0.0.1 --port "${PORT:-18031}" --dtype bfloat16 \
	--max-model-len "${MAX_LEN:-8192}" --max-num-seqs "${MAX_SEQS:-1}" ${EAGER---enforce-eager} \
	--gpu-memory-utilization "${GPU_UTIL:-0.97}" ${PREFIX_CACHING---no-enable-prefix-caching} \
	--language-model-only --engram-config '{"disk_offload": true}' --trust-remote-code \
	${quant:+--quantization-config "$quant"} "$@" > "$log" 2>&1
echo "exit=$?"
grep -n -m1 -B2 -A0 'Traceback' "$log"
grep -n -E '^\S*(\w+Error|\w+Exception)\b|Error:|error:' "$log" | grep -v -i warn | tail -5 | cut -c1-400

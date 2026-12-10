#!/bin/bash
# Qwen4-35B-A3B on the 2080 Ti, to use: INT4 experts, MTP drafter (FOLLOWUPS.md, Phase Q).
# Two requests at a time (MAX_SEQS), images (IMAGES=0: text only).
#   stacks/qwen4/serve.sh                     # this machine only, port 8080, 400k of context:
#                                             # the attention's K/V in 4.7 GiB of pinned host
#                                             # RAM (vLLM's HiSparse, experimental), an FP8
#                                             # cache, two drafts
#   BIND=0.0.0.0 API_KEY=... stacks/qwen4/serve.sh
#   HOST_CACHE_GIB= stacks/qwen4/serve.sh     # everything on the card: 170k of context, a
#                                             # 4-bit cache, three drafts; about 10% faster
#                                             # decode, and the faster prefill past 200k
#   HOST_CACHE_GIB= MAX_LEN=200000 PREFIX_CACHE=0 stacks/qwen4/serve.sh   # the card's longest:
#                                             # the prefix cache's state snapshots do not fit
#   (the card-only lines no longer boot: on 2026-12-08 they ran out of memory in the
#   drafter's graph capture, with one slot and no images too; they need a smaller
#   KV_BYTES and MAX_LEN, not measured yet: FOLLOWUPS.md, Phase Q)
#   HOST_CACHE_GIB=11.1 MAX_LEN=1048576 stacks/qwen4/serve.sh   # the model's whole context
#                                             # (16 minutes to read a million tokens; measured
#                                             # with one slot and no images)
# SERVED_NAME (qwen4) is the model name clients send, SERVED_ALIASES more of them.
# BIND, PORT, API_KEY and the rest also come from .local/serve.env (as scripts/serve.sh:
# NAME=value lines; the command line wins). Run it in tmux: it stays in the foreground.
#
# Needs: STACK=qwen4 scripts/build-vllm.sh and build-sm75-kernels.sh, and the packed
# checkpoint (prepare/qwen4_pack.py) in models/ or data/. Inkling's server must be down:
# two engines do not share the card.
set -euo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$R"
if [ -f .local/serve.env ]; then
	while IFS='=' read -r key value || [ -n "$key" ]; do
		case "$key" in
		'' | '#'*) continue ;;
		*[!A-Za-z0-9_]* | [0-9]*)
			echo ".local/serve.env: '$key' is not a variable name (API_KEY, BIND, ...)" >&2
			exit 1 ;;
		esac
		if [ -z "${!key+set}" ]; then export "$key=$value"; fi
	done < .local/serve.env
fi
BIND=${BIND:-127.0.0.1} PORT=${PORT:-8080} API_KEY=${API_KEY:-}
V=$R/venv-qwen4
MODEL=${MODEL:-$([ -d models/Qwen4-35B-A3B-INT4 ] && echo "$R/models/Qwen4-35B-A3B-INT4" || echo "$R/data/Qwen4-35B-A3B-INT4")}
[ -x "$V/bin/vllm" ] || { echo "no $V/bin/vllm: STACK=qwen4 scripts/build-vllm.sh first" >&2; exit 1; }
[ -f "$V/hyperinkling_sm75.so" ] || { echo "no $V/hyperinkling_sm75.so: STACK=qwen4 scripts/build-sm75-kernels.sh" >&2; exit 1; }
[ -f "$MODEL/config.json" ] || { echo "no packed checkpoint at $MODEL (prepare/qwen4_pack.py)" >&2; exit 1; }
if ss -ltn 2> /dev/null | grep -q ":$PORT "; then echo "port $PORT is taken" >&2; exit 1; fi
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
[ "$used" -lt 1500 ] || { echo "the GPU holds $used MiB: stop the other engine first" >&2; exit 1; }

export CUDA_HOME=$(cat "$V/cuda_home") VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PATH=$CUDA_HOME/bin:$PATH
if command -v g++-15 > /dev/null; then
	export CC=gcc-15 CXX=g++-15 NVCC_PREPEND_FLAGS="-ccbin $(command -v g++-15)"
fi
# The port's switches (stacks/qwen4/vllm.patch): bf16 on Turing with fp16 products, the
# tensor-core kernels, embeddings in host RAM, dense matrices and head in INT8.
export TURING_BF16=1 TURING_EMBED_HOST=1 TURING_SM75_LIB=${TURING_SM75_LIB:-$V/hyperinkling_sm75.so}
# Each loaded tensor in a block of its own: the allocator's split blocks were 0.5 GiB
# that no prefill buffer could use (9 s of boot, 45k tokens of context).
export TURING_COMPACT=1
# Images: the vision tower's weights (0.85 GB in fp16) in pinned host RAM, copied to the
# card layer by layer for each image, as Inkling's HYPERINKLING_VISION_HOST; larger
# images are scaled down to IMAGE_MAX_PIXELS (1.6 MP: an A4 page is 1,575 tokens).
IMAGES=${IMAGES:-50} IMAGE_MAX_PIXELS=${IMAGE_MAX_PIXELS:-1638400}
export TURING_VISION_HOST=${TURING_VISION_HOST-1}
vision=(--language-model-only)
if [ "$IMAGES" != 0 ]; then
	vision=(--limit-mm-per-prompt "{\"image\":$IMAGES,\"video\":0}" --mm-processor-cache-gb 1
		--mm-processor-kwargs "{\"size\":{\"longest_edge\":$IMAGE_MAX_PIXELS,\"shortest_edge\":65536}}")
fi
export TURING_W8=linear_attn.in_proj_qkvz,linear_attn.out_proj,self_attn.qkv_proj,self_attn.o_proj,indexer.index_qk_proj,lm_head,hyper_connection.input_mix,hyper_connection_mixer.input_mix,mlp.shared_expert.,ple.kv_proj,fc_embedding,fc_hidden
export TURING_FP16=mlp.gate,mlp.shared_expert_gate,linear_attn.in_proj_ba
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64
# No Triton autotuning: a machine that has no tuning results yet would benchmark each
# candidate of the delta rule's Triton kernels during the boot's warm-up, with the
# model and the cache already on the card, and the benchmark's launch runs out of
# memory (every boot failed that way on a host whose ~/.triton/cache was new, while
# one with cached results booted). Those kernels only see segments under 64 tokens
# here, so the first candidate is as good as the fastest.
export VLLM_TRITON_FORCE_FIRST_CONFIG=${VLLM_TRITON_FORCE_FIRST_CONFIG-1}
# The drafter reads the LM head only for frequent tokens and the request's own
# (prepare/qwen4_draft_vocab.py; DRAFT_VOCAB= reads the whole head for every draft).
DRAFT_VOCAB=${DRAFT_VOCAB-$MODEL/draft_vocab.json}
if [ -n "$DRAFT_VOCAB" ] && [ -f "$DRAFT_VOCAB" ]; then export TURING_DRAFT_VOCAB=$DRAFT_VOCAB; fi
if [ -n "$API_KEY" ]; then export VLLM_API_KEY=$API_KEY; fi

# Prefill steps of 2,176 tokens, one block of the cache: with 2,048 every block boundary
# (where the prefix cache keeps the linear attention's state) cut a step in two, and a
# 165k prompt of real text ran at 3,070 tokens/s instead of 3,460.
# HOST_CACHE_GIB: the sparse attention's K/V in host RAM, a hot buffer and the newest
# pages on the card (11.3 KB a token: 4.7 GiB holds 446k). The 4-bit cache has no host
# tier, so the cache is FP8; the resolver's shared memory holds two drafts' rows in
# Turing's 64 KB (three need 85 KB), with a hot buffer of 6,528 rows.
# On the card stay the index's keys and the newest pages (about 1 KB a token) and, during
# a prefill, one K/V head of the context at a time (0.5 KB a token). Past 600k that
# leaves room for steps of half a block only, and half the index's score workspace.
cache=(--kv-cache-dtype nvfp4 --kv-cache-memory "${KV_BYTES:-1830000000}")
drafts=3 step=2176
HOST_CACHE_GIB=${HOST_CACHE_GIB-4.7}
if [ -n "$HOST_CACHE_GIB" ]; then
	MAX_LEN=${MAX_LEN:-400000} drafts=2
	# The pool on the card bounds the cache with the host's: with 5% over MAX_LEN a second
	# question on a 389k prompt evicted the prompt (166 s instead of 7), with 10% not.
	spare=110000000
	if [ "$MAX_LEN" -gt 600000 ]; then step=1088 spare=0 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32; fi
	cache=(--kv-cache-dtype fp8 --kv-cache-memory "${KV_BYTES:-$((490000000 + spare + 1010 * MAX_LEN))}"
		--attention-config '{"hisparse_config":{"device_buffer_size":6528}}'
		--kv-transfer-config "{\"kv_connector\":\"HiSparseConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"host_pool_gib\":$HOST_CACHE_GIB}}")
fi
# Qwen4's encoder takes the efforts xhigh, high, low and off (none) and refuses the other
# words clients send (Hermes Agent: medium) with a 400: each becomes the nearest it takes.
# medium -> high, the default: those prompts stay the same, and so does their cache.
efforts='{"medium":"high","minimal":"low","max":"xhigh"}'
# Usage also reports the prompt's cached tokens (scripts/speed_proxy.py: the prefill rate).
echo "Qwen4-35B-A3B on $BIND:$PORT, ${MAX_LEN:-170000} tokens of context," \
	"$([ -n "$API_KEY" ] && echo 'API key required' || echo 'no API key')"
cd "$R/.local" # not the project root: ./vllm there is Inkling's checkout
exec taskset -c 0-30 "$V/bin/vllm" serve "$MODEL" \
	--served-model-name "${SERVED_NAME:-qwen4}" ${SERVED_ALIASES:-} --host "$BIND" --port "$PORT" --dtype bfloat16 \
	--max-model-len "${MAX_LEN:-170000}" --max-num-seqs "${MAX_SEQS:-2}" --max-num-batched-tokens "$step" \
	$([ "${PREFIX_CACHE:-1}" = 1 ] || echo --no-enable-prefix-caching) \
	--gpu-memory-utilization 0.99 "${cache[@]}" \
	"${vision[@]}" --engram-config '{"disk_offload": true}' --trust-remote-code \
	--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$drafts}" \
	--reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice \
	--reasoning-effort-map "$efforts" --enable-prompt-tokens-details "$@"

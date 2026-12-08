#!/bin/bash
# Turing (sm75) only: compile kernels/sm75/*.cu into venv/hyperinkling_sm75.so, the
# tensor-core attention, W8 linears and prefill experts Triton cannot emit for sm75 (about a minute, no vLLM
# rebuild). start.sh uses the library when it is there (HYPERINKLING_SM75_LIB); without
# it the Triton kernels serve.
#   scripts/build-sm75-kernels.sh          # after scripts/build-vllm.sh, and after a git
#                                          # pull that changes kernels/sm75/
#   CUDA_HOME=/opt/cuda-13.2 scripts/build-sm75-kernels.sh
#   STACK=qwen4 scripts/build-sm75-kernels.sh   # the same kernels into venv-qwen4/
set -euo pipefail
cd "$(dirname "$0")/.."
venv=venv${STACK:+-$STACK}
if [ -z "${CUDA_HOME:-}" ] && [ -f "$venv/cuda_home" ]; then CUDA_HOME=$(cat "$venv/cuda_home"); fi
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
nvcc=$CUDA_HOME/bin/nvcc
[ -x "$nvcc" ] || { echo "no nvcc at $nvcc: set CUDA_HOME" >&2; exit 1; }
ccbin=()
# nvcc 13.3 rejects gcc 16 (the Fedora 44 default), as in build-vllm.sh.
if command -v g++-15 > /dev/null; then ccbin=(-ccbin g++-15); fi
out=${OUT:-$venv/hyperinkling_sm75.so}  # OUT, FLAGS: other builds (the tests' -DABLATE ones)
# --cudart shared: the CUDA runtime torch has already loaded, not a second static copy.
flags=(-O3 -arch=sm_75 --cudart shared -Xcompiler -fPIC ${FLAGS:-})
obj=$(mktemp -d)
trap 'rm -rf "$obj"' EXIT
"$nvcc" "${ccbin[@]}" "${flags[@]}" -c -o "$obj/rel_attention.o" kernels/sm75/rel_attention.cu
"$nvcc" "${ccbin[@]}" "${flags[@]}" -c -o "$obj/w8_gemm.o" kernels/sm75/w8_gemm.cu
# Qwen4's sparse attention and linear-attention chunk state (the qwen4 stack: vllm/turing/,
# TURING_SM75_LIB).
"$nvcc" "${ccbin[@]}" "${flags[@]}" -c -o "$obj/qsa_attention.o" kernels/sm75/qsa_attention.cu
"$nvcc" "${ccbin[@]}" "${flags[@]}" -c -o "$obj/gdn_chunk.o" kernels/sm75/gdn_chunk.cu
# Host code: the n-gram table's rows read from disk (Qwen4's disk-offload mode).
"$nvcc" "${ccbin[@]}" "${flags[@]}" -c -o "$obj/host_rows.o" kernels/sm75/host_rows.cu
# The expert kernel must stay within 128 registers a thread (two blocks an SM).
"$nvcc" "${ccbin[@]}" "${flags[@]}" -maxrregcount=128 -c -o "$obj/moe_int4.o" kernels/sm75/moe_int4.cu
"$nvcc" "${ccbin[@]}" -shared --cudart shared -o "$out.tmp" "$obj"/*.o
mv "$out.tmp" "$out"
echo "built $out ($("$nvcc" --version | grep -o 'release [0-9.]*'))"

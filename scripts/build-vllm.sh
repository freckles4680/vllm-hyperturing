#!/bin/bash
# Build vLLM (checkout in ./vllm) for one GPU arch, into ./venv.
#   scripts/build-vllm.sh             # sm75 (Turing: 2080 Ti 22 GB mods, Titan RTX, Quadro RTX)
#   ARCH=8.6 scripts/build-vllm.sh    # sm86 (RTX 3090 / 3090 Ti, upstream's target)
#   CUDA_HOME=/opt/cuda-13.2 ...      # a CUDA 13 toolkit kept beside the system one
#                                     # (recorded in venv/cuda_home; start.sh uses it)
#   STACK=qwen4 scripts/build-vllm.sh # another stack: ./vllm-qwen4 into ./venv-qwen4
#   OFFLINE=1 MAX_JOBS=8 STACK=qwen4 scripts/build-vllm.sh
#                                     # without uv, pip or network (the Claude sandbox): the
#                                     # venv already holds the requirements and .deps the
#                                     # fetched sources; the extensions are built in place
#                                     # and the checkout registered by hand (below)
# Everything goes into ./venv (uv, its own Python); the host's Python, CUDA toolkit
# and PATH are not changed.
set -euo pipefail
cd "$(dirname "$0")/.."
# Leave one of the 32 hardware threads free: pin the whole build (nvcc, cc1plus,
# cargo, which sizes its job count from this affinity) to CPUs 0-30.
if [ -z "${HYPERINKLING_PINNED:-}" ]; then
	HYPERINKLING_PINNED=1 exec taskset -c 0-30 "$0" "$@"
fi
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-31}"
venv=$PWD/venv${STACK:+-$STACK} src=vllm${STACK:+-$STACK}
[ -d "$src" ] || { echo "no ./$src: run scripts/setup-vllm.sh first" >&2; exit 1; }
offline=${OFFLINE:-}
if [ -n "$offline" ]; then
	[ -x "$venv/bin/cmake" ] || { echo "OFFLINE=1 needs $venv with the build requirements" >&2; exit 1; }
else
	[ -d "$venv" ] || uv venv "$venv" --python 3.14
fi
source "$venv/bin/activate"
cd "$src"
if [ -z "$offline" ]; then
	uv pip install -r requirements/build/cuda.txt
	uv pip install -r requirements/cuda.txt
fi
export TORCH_CUDA_ARCH_LIST="${ARCH:-7.5}" MAX_JOBS="${MAX_JOBS:-16}" NVCC_THREADS=2
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" PATH="${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
"$CUDA_HOME/bin/nvcc" --version | grep -q 'release 13\.' || {
	echo "$CUDA_HOME/bin/nvcc is not CUDA 13: set CUDA_HOME to a CUDA 13 toolkit" >&2
	exit 1
}
# nvcc 13.3 rejects gcc 16 (the Fedora 44 default): gcc-15 where it is installed alongside,
# else the system compiler.
if command -v gcc-15 > /dev/null && command -v g++-15 > /dev/null; then
	export CC=gcc-15 CXX=g++-15 CUDAHOSTCXX=g++-15 NVCC_CCBIN=g++-15
fi
if [ -z "$offline" ]; then
	uv pip install -e . --no-build-isolation -v
	# tests/ (the kernel tests run in this venv) and the linter CI runs (ruff.toml).
	uv pip install pytest pyarrow ruff==0.17.6
else
	# What an editable install comes to, by hand: the extensions beside their sources, the
	# package linked into site-packages, its metadata (version, plugin entry points) and
	# the vllm command. No Rust frontend without cargo: the build treats it as optional.
	site=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
	if ls "$site"/__editable__.vllm-* > /dev/null 2>&1 || { [ -e "$site/vllm" ] && [ ! -L "$site/vllm" ]; }; then
		echo "$venv holds a vllm installed by uv: build without OFFLINE, or uninstall it first" >&2
		exit 1
	fi
	CMAKE_ARGS="${CMAKE_ARGS:-} -DFETCHCONTENT_FULLY_DISCONNECTED=ON" python setup.py build_ext --inplace
	rm -rf "$site"/vllm-[0-9]*.dist-info "$site/vllm"
	python setup.py -q dist_info --output-dir "$site"
	info=$(basename "$site"/vllm-[0-9]*.dist-info)
	ln -s "$PWD/vllm" "$site/vllm"
	echo hyperinkling-offline > "$site/$info/INSTALLER"
	printf '{"url": "file://%s", "dir_info": {"editable": true}}\n' "$PWD" > "$site/$info/direct_url.json"
	printf '#!%s\nimport sys\n\nfrom vllm.entrypoints.cli.main import main\n\nif __name__ == "__main__":\n    sys.exit(main())\n' \
		"$venv/bin/python" > "$venv/bin/vllm"
	chmod +x "$venv/bin/vllm"
	{
		echo "vllm,,"
		echo "../../../bin/vllm,,"
		(cd "$site" && find "$info" -type f | sed 's/$/,,/')
		echo "$info/RECORD,,"
	} > "$site/$info/RECORD"
	echo "not installed (no network): pytest pyarrow ruff==0.17.6" >&2
fi
# start.sh serves with the same toolkit (FlashInfer's JIT kernels compile at the first boot).
echo "$CUDA_HOME" > "$venv/cuda_home"
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.get_device_capability())"

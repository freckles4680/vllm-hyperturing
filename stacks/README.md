# Stacks: one vLLM per model family

Inkling 2 runs on the vLLM commit in `patches/BASE` (`./vllm`, `./venv`) and stays there. A
model that needs a newer vLLM gets a stack of its own, so that moving its base never
touches Inkling's patch:

| | Inkling 2 (the default) | a stack, `STACK=<name>` |
|---|---|---|
| vLLM commit | `patches/BASE` | `stacks/<name>/BASE` |
| the port, one commit | `patches/vllm-hyperinkling-sm75.patch` | `stacks/<name>/vllm.patch` |
| checkout, branch | `vllm/`, `hyperinkling/sm75` | `vllm-<name>/`, `turing/<name>` |
| environment | `venv/` | `venv-<name>/` |

```bash
STACK=qwen4 BASE=<tag or commit> scripts/setup-vllm.sh   # first time; writes stacks/qwen4/BASE
STACK=qwen4 scripts/setup-vllm.sh                        # recreate vllm-qwen4/ from BASE + patch
STACK=qwen4 scripts/build-vllm.sh                        # build into venv-qwen4/ (sm75)
STACK=qwen4 scripts/build-sm75-kernels.sh                # kernels/sm75/*.cu -> venv-qwen4/
cd vllm-qwen4 && git add -A && git commit --amend --no-edit \
  && git format-patch -1 --stdout > ../stacks/qwen4/vllm.patch   # after a change to the port
```

What the stacks share is outside vLLM: `kernels/sm75/` (the CUDA `mma.sync` kernels, one
library per environment), `scripts/model_switch.py` with `scripts/models.toml` (one model
on the card at a time, each with its own command and settings), `scripts/speed_proxy.py`,
the benches and `prepare/`. Python ops a second model needs from Inkling's patch
(`ops/linear_w8.py`, `ops/moe_marlin.py`, `ops/e4m3.py`, `ops/attention_sm75.py`) are
copied into its own patch under a model-neutral package; Inkling's copy is not edited.

Which kernels and settings a model gets is decided in three places, none of them global:
vLLM picks the model's code from `architectures` in its config.json; inside that code the
kernels are chosen by the card (`is_sm75()`) and by the model's own environment switches;
the server settings (context, drafter, slots, sampling defaults) are the model's entry in
`scripts/models.toml` and the serve script it names.

## qwen4: Qwen4-35B-A3B

BASE is vLLM main at `3d9fde2d9` (2026-12-05); the port's commit message lists what it
changes (bf16 with fp16 products, the tensor-core kernels of `kernels/sm75/`, INT8 dense
matrices, the 4-bit cache, the drafter's partial head). Built on
2026-12-06 from the Claude sandbox, where the host's `uv pip install -e .` had stopped in
CMake's configure: `OFFLINE=1 MAX_JOBS=8 STACK=qwen4 scripts/build-vllm.sh` (gcc 13 and
CUDA 13.0 there, the toolkit `venv-qwen4`'s torch is built for; about an hour on four
CPUs). That path installs nothing from the network: `uv pip install --python
venv-qwen4/bin/python pytest pyarrow ruff==0.17.6` on the host adds the test tools, and
the Rust frontend is left out (optional). Python edits under `vllm-qwen4/` take effect at
the next start, as with Inkling's checkout; a change to `csrc/` needs the build again
(incremental: the build directory stays in `vllm-qwen4/build/`).

`stacks/qwen4/run_try.sh <name> [--fp8] [--eager]` runs the random model
(`tiny_model.py`; `MODEL=<dir>` for another, such as one packed by
`prepare/qwen4_pack.py`) through prompt lengths, concurrent requests, a prefix hit and
sampling. `check_pack.py` compares a served checkpoint's next-token probabilities with
the reference model's, `serve_try.sh` boots the real one short and eager (port 18031,
this machine only).

`serve.sh` serves the packed checkpoint (INT4 experts, INT8 dense matrices and head,
MTP drafter, two requests at a time, images with the vision tower in host RAM). By
default 400k tokens of context: the sparse
attention's K/V in 4.7 GiB of pinned host RAM (vLLM's HiSparse, experimental), an FP8
cache, two drafts. `HOST_CACHE_GIB=` keeps everything on the card: 170k of context, a
4-bit cache, three drafts (`MAX_LEN=200000 PREFIX_CACHE=0` for its longest); it no
longer fits the card as it is (2026-12-08, FOLLOWUPS.md "Phase Q"). On the
2080 Ti (2026-12-06), real text: prefill 3,970 tokens/s at 30k in either mode, 2,400
over a 389k prompt; decode 135 tokens/s on prose, code and JSON answers
(`decode_bench.py`) and 120 behind 375k of context, 154 in the card-only mode.
Images: DocVQA 0.935 (Inkling 0.936), a page in about a second. `scripts/serve-switch.sh`
offers the 400k mode as `qwen4`. `long_bench.py`
measures one context length, `profile.sh` the kernels of a prefill or of decode steps.
What was measured and what is left: FOLLOWUPS.md "Phase Q".

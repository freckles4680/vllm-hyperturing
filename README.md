# vllm-hyperturing

Models served with vLLM on one Turing GPU, a modded RTX 2080 Ti with 22 GB, one at a time
behind one address (`scripts/serve-switch.sh` loads the model each request names):

- **Inkling 2 Mini**: the rest of this page. The port began as
  [HyperInkling-Turing](https://github.com/freckles4680/HyperInkling-Turing), which stays the
  Inkling-only repository; this one continues it with its whole history.
- **Qwen4-35B-A3B** on its own, newer vLLM (`stacks/qwen4`, `stacks/README.md`): 400k
  tokens of context with the attention's cache in host RAM, two requests at a time, images.
- **Cloudflare Clef**, a decision model (`docs/clef.md`).

**[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines
Lab, Apache-2.0) on one Turing GPU, with vLLM.** Built and measured on a modded RTX 2080 Ti
with 22 GB. Text and images (document pages), tool calls, strict JSON output, up to ~145k
tokens of context, and speculative decoding with the DFlash2 drafter (or the model's own
DSpark).

The Inkling port is a fork of [Pento95/HyperInkling](https://github.com/Pento95/HyperInkling), which
ports Inkling 2 Mini to one RTX 3090 / 3090 Ti (Ampere, sm86). Upstream vLLM runs the model
on Hopper and Blackwell only. Turing (sm75) is missing a lot of what the Ampere port relies
on: bf16, FP8, Triton tensor-core code, and more than 64 KB of shared memory per block.
This fork runs the model in fp16 and replaces the kernels Triton cannot build well for
Turing:

- **Attention.** Prefill and decode run on the fp16 tensor cores, in CUDA `mma.sync`
  kernels built outside vLLM that keep each warp's rows in registers (`kernels/sm75/`,
  `scripts/build-sm75-kernels.sh`).
- **Linear layers at decode size.** INT8 linears of 1-64 rows (decode and verify, one
  request or several) on the fp16 tensor cores, in a CUDA `mma.sync` kernel
  (`kernels/sm75/w8_gemm.cu`); GEMVs that use no `tl.dot` for the rest, with tiles measured
  on a 2080 Ti (`gemv_sm75`, `gemv3_sm75`).
- **Prefill experts.** The INT4 expert GEMMs of prefill steps on the tensor cores too
  (`kernels/sm75/moe_int4.cu`), from the same tensors Marlin reads at decode.
- **Tile sizes.** Smaller tiles wherever the Ampere ones went past 64 KB of shared memory.
  `bench/sm75_compile.py` checks every kernel offline, with no GPU.

The sm86 path is unchanged, so the same tree still serves a 3090.

> **Scope, honestly.** A personal project, written almost entirely with an AI coding
> assistant. It is tested on **one modded 22 GB RTX 2080 Ti on native Linux** and nothing
> else. Other Turing cards below should work if they have the memory, but nobody has run
> them yet.

## Hardware

| card | memory | status |
|---|---|---|
| RTX 2080 Ti, 22 GB mod | 22 GB | **measured** (everything on this page) |
| Titan RTX, Quadro RTX 6000 / 8000 | 24 / 24 / 48 GB | should work, untested |
| RTX 2080 Ti (stock), 2080, 2070, 2060, T4 | 11 GB or less, T4 16 GB | **do not fit**: the checkpoint alone is ~17 GB |
| RTX 3090 / 3090 Ti (Ampere) | 24 GB | upstream's target, still supported here |

You also need an NVIDIA driver for CUDA 13 (580 or newer), and 32 GB of system RAM: the
token embeddings live in pinned host RAM. A display on the same card costs speed and
context (see below), so run headless when you can.

## Results on the 2080 Ti (22 GB, native Linux)

**Current build, headless (2026-12-03)**, KV cache in 8 bits, greedy. Every figure is two
runs, the drafters alternating, within twenty minutes. DFlash2 as `serve.sh` runs it (async
scheduling off), DSpark with async scheduling on; the commands are the ones of the next
table. The long prompts are Python library source here (the document set was not on the
machine), which accepts more drafts than documents do: compare step times and prefill, not
their tokens per second. The question over a document was not run for the same reason.

| headless | DFlash2 (default) | DSpark (`SPEC=dspark`) |
|---|---|---|
| decode step at 8k context | 21.9 / 21.8 ms | 22.6 / 21.7 ms |
| decode step at 90k context | 23.7 / 25.0 ms | 25.0 / 24.6 ms |
| decode on one long prompt, 8k context | 129 / 142 tok/s | 153 / 129 tok/s |
| decode on one long prompt, 90k context | **138 / 144 tok/s** | 126 / 125 tok/s |
| prefill at 8k context | 3,771 / 3,731 tok/s | 3,738 / 3,714 tok/s |
| prefill at 90k context | 2,706 / 2,703 tok/s | 2,712 / 2,699 tok/s |
| chat, one request | **132 / 129 tok/s** | 92 / 92 tok/s |
| code | **202 / 207 tok/s** | 172 / 171 tok/s |
| structured output | **214 / 227 tok/s** | 190 / 192 tok/s |
| prose | **112 / 113 tok/s** | 86 / 86 tok/s |
| six requests at once, total | **313 / 321 tok/s** | 265 / 261 tok/s |
| longest request (`MAX_LEN=auto`), one slot | 164,992 | 160,000 |

Against the desktop table below, a step is about 2 ms shorter (less clearly at 90k, where two runs differ by more),
prefill 5 to 10% faster, and six requests at once 15 to 20% faster.

What the card holds headless with `MAX_LEN=auto`, DFlash2, one boot per line, each adding
to the one above (two slots). `serve.sh` runs the second line: the vision tower's weights
in host RAM, which costs images only (+27 ms per A4 page on the 3090 Ti, not measured
here).

| setting | longest request |
|---|---|
| vision tower on the GPU (`HYPERINKLING_VISION_HOST=0`) | 156,800 |
| `HYPERINKLING_VISION_HOST=1`, the `serve.sh` default | 196,736 |
| and `NBT=1024` (prefill 13-17% slower, measured with a desktop) | 227,456 |
| and `HYPERINKLING_SPEC_ADAPTIVE=4,7` | 228,480 |
| and `MAX_SEQS=1` | 229,504 |

`GPU_UTIL=0.97` changes none of these: the length is fitted to the memory measured after
warmup, not to that share. A token costs about 19 KiB there (2.84 GiB for 156,800).

**The build of 2026-11-30, a desktop running on the card**, KV cache in 8 bits, greedy.
Every figure is two runs, the drafters alternating, on the same afternoon. DFlash2 as
`serve.sh` runs it (async scheduling off), DSpark with async scheduling on. One request:
`SPECS=dflash2 CONTEXTS="8192 90000" CONC=1 MAX_SEQS=1 bench/context_bench.sh`; by kind of
text and six at once: `bench/spec_bench.py <port> 1536`.

| | DFlash2 (default) | DSpark (`SPEC=dspark`) |
|---|---|---|
| decode step at 8k context | 23.9 / 24.2 ms | 24.5 / 24.8 ms |
| decode step at 90k context | 27.4 / 25.3 ms | 27.0 / 25.8 ms |
| decode on one long prompt, 8k context | 128 / 144 tok/s | 150 / 139 tok/s |
| decode on one long prompt, 90k context | **124 / 134 tok/s** | 117 / 116 tok/s |
| prefill at 8k context | 3,376 / 3,594 tok/s | 3,517 / 3,410 tok/s |
| prefill at 90k context | 2,486 / 2,589 tok/s | 2,566 / 2,612 tok/s |
| chat, one request | **138 / 125 tok/s** | 88 / 84 tok/s |
| code | **161 / 171 tok/s** | 150 / 143 tok/s |
| structured output | **205 / 230 tok/s** | 175 / 182 tok/s |
| prose | **106 / 108 tok/s** | 80 / 82 tok/s |
| question over a document | **152 / 153 tok/s** | 109 / 108 tok/s |
| six requests at once, total | **261 / 275 tok/s** | 214 / 244 tok/s |
| longest request, two slots | 100k as `serve.sh` sets it (116k to 144k fit, with what the desktop holds) | 137k measured once |
| time to first answer after a cold start (`serve.sh`, kernels cached) | about 1 min | |

A step costs the same with either drafter, and so does prefill: the differences are inside
the spread between two runs of one drafter (up to 8% here; the card's state moves a
figure by up to 10%, so compare back to back). DFlash2 gets more tokens out of a step on
most text (2.0 to 6.4 against 1.4 to 4.8), which is the whole difference: 30 to 55% more
on chat, prose and documents, 10 to 20% on code and structured output, and none on the
long context-bench prompt at 8k. Tokens per second depends on how many drafts the model
accepts, which changes with the text and from run to run, so step times are the stable
number, and the one to compare between builds. For reference, the same model in Unsloth
on this card gives about 40 tok/s.

Checks on this build with DFlash2 at reasoning effort 0.3: `evals/agentic_bench.sh` (95
tasks: code, tool calls, multi-turn tool use, repository fixes) passes 94 at temperature 0
and 93 at 0.6; `evals/sampling_check.py` finds no stray token in 64 sampled code answers.

**The first build on this card (2026-11-26, DSpark)**, kept for the record. With a desktop running, the step at 90k has gone from 39.7 ms
to 25.7 since then, 90k prefill from 1,071 tok/s to about 2,500, and 8k prefill from 2,250
to 3,400-3,650.

| first build | headless | desktop running on the card |
|---|---|---|
| decode at 90k context | 93 tok/s (36.5 ms a step) | 83-85 tok/s (39.7-40.8 ms a step) |
| prefill at 90k context | 1,154 tok/s | 1,071 tok/s |
| decode at 8k context | 84 tok/s (28.0 ms a step) | 85 tok/s (31.0 ms a step) |
| prefill at 8k context | 2,445 tok/s | 2,250 tok/s |
| longest request (`MAX_LEN=auto`, one slot) | ~145k tokens | ~120k tokens |

A desktop on the same GPU takes turns with the server. On the current build it costs about
2 ms a step, 5 to 10% of prefill and, at two slots, about 13k tokens of context (144k
against 156,800). To stop it,
run `sudo systemctl isolate multi-user.target` (this closes the graphical session;
`graphical.target` brings it back), or drive the display from another GPU.

**Quality on the card** (`bench/quality_battery.py`, greedy, 200 items each, about +-1 to +-3
points of noise). It is within noise of the 3090 Ti, so fp16 costs nothing measurable:

| | original checkpoint (3090 Ti) | upstream as served (3090 Ti) | **this fork (2080 Ti, fp16)** |
|---|---|---|---|
| GSM8K | 0.970 | 0.970 | **0.965** |
| tool calls, exact (names only) | 0.645 (0.735) | 0.615 (0.710) | **0.605** (0.695) |
| DocVQA as strict JSON, ANLS (valid JSON) | 0.938 (99.5%) | 0.935 (99.5%) | **0.936** (99.0%) |

### Why a 3090 is so much faster

Upstream reports **267 tok/s** decode on a 3090 Ti. That is at 8k context, one request,
DSpark on, greedy decoding, with the card undervolted to 350 W and
[gpu-unlock](https://github.com/zagitta/gpu-unlock) on. Without DSpark it is 131 tok/s, and
at 32k context 188 tok/s. Upstream publishes no 90k figure. Their 686 tok/s is the total
over 6 requests at once, not one chat. The model, checkpoint, drafter and acceptance are
the same as here, so the gap comes from how long one step takes:

- **Memory bandwidth, about 1.5-1.6x.** Decode reads the weights once a step: 1,008 GB/s on a
  3090 Ti and 936 on a 3090, against 616 on a 2080 Ti.
- **Kernels, roughly another 1.4-1.5x (an estimate: the rest of the gap).** On Ampere,
  Triton puts the verify step's 3-8 rows on tensor cores, uses bf16, async copies and
  ~100 KB of shared memory, and Marlin is tuned for it. On Turing, Triton emits no
  tensor-core instructions at all. Attention, the INT8 linears and the prefill experts
  needed hand-written CUDA kernels, the rest a dot-free GEMV, and every tile had to shrink
  to fit 64 KB. GeForce Turing also runs its tensor cores at half rate with fp32
  accumulators.
- **Prefill compute.** gpu-unlock lifts the 3090 Ti's tensor cores to ~102 TFLOPS, and
  prefill is compute-bound, which is why upstream reaches ~6,200 tok/s against our
  3,400-3,650 at 8k.

At 8k with a desktop running, a step takes ~24 ms here and, from upstream's figures,
roughly 10-11 ms on the 3090 Ti, so about 130-150 tok/s on the same kind of run against 267. Upstream's full tables, as published, are in
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## What runs where (Turing)

| part | format | kernel on sm75 |
|---|---|---|
| activations | fp16 (Turing has no bf16); bf16 checkpoint tensors cast at load | |
| routed experts (most of the weights) | INT4 g128 asymmetric (AWQ layout), GPTQ-calibrated | Marlin MoE, fp16; prefill steps of 1024 tokens or more: `kernels/sm75/moe_int4.cu` on the same tensors |
| attention projections | INT8 g128, quantized at load | 1-64 rows: CUDA tensor-core kernels (`kernels/sm75/w8_gemm.cu`); above: dequantized blocks on cuBLAS |
| LM head | INT8 g128, fp32 logits (shared with the drafter) | same |
| token embeddings | INT8 g128, in pinned host RAM | lookup |
| KV cache | FP8 E4M3, emulated in software (no FP8 hardware) | CUDA `mma.sync` attention on fp16 tensor cores (`kernels/sm75/`) |
| loop controllers, sconv taps, router | fp16 | dot-free GEMV / batched GEMV, cuBLAS above 64 rows |
| drafters (DFlash2, DSpark) | INT8 layers (INT4 on Ampere: Triton's INT4 took ~40 ms a step here); DFlash2's residual stream in fp32 (it passes fp16's range); DSpark's Markov fold INT8; KV FP8 | the W8 tensor-core kernels |
| vision tower | fp16; weights in host RAM, copied in per layer (`serve.sh`), or on the GPU | SDPA per image (FlashAttention 2 needs SM80) |

The checkpoint is the same as upstream's
([Pentium95/Inkling-2-Mini-W4A16-g128-gptq](https://huggingface.co/Pentium95/Inkling-2-Mini-W4A16-g128-gptq)).
The INT8 parts are made from it when the server loads. The patch's commit message
(`patches/vllm-hyperinkling-sm75.patch`) lists every change, NOTES.md has the reasons and the
measurements, and FOLLOWUPS.md what comes next.

## Setup (native Linux)

```bash
git clone https://github.com/freckles4680/vllm-hyperturing && cd vllm-hyperturing
scripts/setup-vllm.sh                  # vllm/ = vLLM PR #69165 at patches/BASE + this repo's patch
ARCH=7.5 scripts/build-vllm.sh         # into ./venv, sm75 only (30-60 min)
scripts/build-sm75-kernels.sh          # venv/hyperinkling_sm75.so: Turing tensor-core attention (~1 min)
hf download Pentium95/Inkling-2-Mini-W4A16-g128-gptq --local-dir models/Inkling-2-Mini-W4A16-g128-gptq
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir models/Inkling-2-Mini-DFlash2   # the default drafter (1 GB)
```

Without the second download the server drafts with DSpark, the checkpoint's own drafter:
slower on this card, about 14k tokens more context.

Building vLLM needs a CUDA 13 `nvcc`. If the system has another toolkit, for example CUDA 12
for llama.cpp, install CUDA 13 beside it without touching the system one, and pass it to the
build. The build records it in `venv/cuda_home`, and `start.sh` serves with it:

```bash
sh cuda_13.*_linux.run --silent --toolkit --toolkitpath=$HOME/cuda-13
CUDA_HOME=$HOME/cuda-13 ARCH=7.5 scripts/build-vllm.sh
```

uv brings its own Python, and the torch wheels bring their own CUDA runtime, so the system
Python and llama.cpp are left alone. The two engines cannot hold the GPU at the same time,
so stop one before you start the other. Run `scripts/build-sm75-kernels.sh` again after a
`git pull` that changes `kernels/sm75/`. Tested on Fedora 44 (gcc 15 next to the default
gcc 16). Other distributions are best effort.

The first bring-up on a new card, step by step with what to check at each stage, is in
[`docs/turing-bringup.md`](docs/turing-bringup.md).

## Serving

```bash
scripts/serve.sh                       # foreground: run it inside tmux to keep it up
BIND=127.0.0.1 PORT=9000 API_KEY=secret scripts/serve.sh
```

`scripts/serve.sh` holds the 2080 Ti settings, each one commented at the top of the file,
and runs `./start.sh`, the launcher that lists every knob with its measurements. The defaults:

- **`BIND`** is `0.0.0.0` (the LAN). Use `127.0.0.1` for this machine only. It is not called
  `HOST`, because some shells already set `HOST` to the machine's name.
- **`PORT`** is `8080`. The OpenAI-compatible API is at `http://<machine>:8080/v1`, model
  `inkling-2-mini` (alias `local`). `GET /health` answers once it is up, after a minute or
  two, and `GET /` is a 404 by design.
- **`API_KEY`** is empty, so anyone who can reach the port can use it. Set one
  (`openssl rand -hex 16`) on any network you do not fully trust.
- **`MAX_SEQS=2`** is one chat plus the side requests front ends send (titles, tags), and
  **`MAX_LEN=auto`** makes the longest request whatever the card holds at boot (144k
  measured with a desktop on it); a number caps it, and the boot then fails at once if it
  does not fit.
- **`REASONING_EFFORT=0.3`** is how long the model reasons when a request does not say
  (its own default is 0.9, which costs twice the tokens and now and then never stops
  reasoning); a client's own `reasoning_effort` wins.

To keep an address and a key for this machine without editing the scripts, put them in
`.local/serve.env` (git ignores `.local/`), one `NAME=value` a line without quotes:
`BIND=192.168.1.50`, `API_KEY=...`. `serve.sh` and `serve-switch.sh` read it at start, and
the command line still wins.

Open the port in the firewall for the LAN (`sudo firewall-cmd --add-port=8080/tcp --permanent
&& sudo firewall-cmd --reload` on Fedora). Point Open WebUI, Unsloth Studio or any OpenAI
client at the base URL above.

**Speed shown in the chat.** `serve.sh` also starts
`scripts/speed_proxy.py` on port **8081**. It is the same API, with one line under each
streamed answer giving the prefill and decode speed of that request. Point the front end at
`:8081/v1` to see it, or at `:8080/v1` for the plain API, and open 8081 in the firewall too.

**Thinking, from any client.** The server takes one signal, `reasoning_effort` (`none` to
`xhigh`; a number from 0 to 0.99 only inside `chat_template_kwargs`), and ignores every
other spelling without saying so. On port 8081 the same proxy translates the others for
requests that name no `reasoning_effort`: OpenRouter's `reasoning: {"effort": ...}` (what
Hermes Agent sends), `thinking: {"type": "disabled"}`, Ollama's `think`, `enable_thinking`,
and a number at the top level. Off becomes `none`, and the model still reasons a little
then: it has no switch. Token budgets are dropped. The proxy prints each kind of signal
once, as it arrives, with what it became.

**Where requests go.** Nowhere but this machine: the proxy opens one connection, to the
server (it refuses an upstream on a public address), writes nothing to disk, and logs the
thinking fields' own values only, never a prompt or an answer. `start.sh` turns off vLLM's
usage report (hardware and version to stats.vllm.ai, no prompts). What remains is the
network itself: the API is plain HTTP, open to the LAN unless `BIND=127.0.0.1`, and to
anyone on it unless `API_KEY` is set.

**Several models on one address.** `scripts/serve-switch.sh` replaces `serve.sh` with the
same ports. It loads whichever model a request names, one at a time, because only one fits
on the card. Open WebUI keeps chatting with `inkling-2-mini`. Cloudflare's
[Clef](https://huggingface.co/Cloudflare/clef), a decision model with no chat, answers
`POST /v1/systemone` on the same address. The 27B takes 15.6 GiB plus 4.6 GiB at its 64k
context, all on the GPU, and a fit check at boot confirms it; the 9B Clef-Flash is the
smaller option. `docs/clef.md` covers
the setup, the request format and the single log to send back.

**Sampling:** temperature 1.0 is the model's default. Its card says it can get stuck in long
reasoning loops, so cap `max_tokens` and the agent's turns.

### Docker

Build the image once (about an hour). It compiles vLLM for sm75, and compose runs it as
`hyperinkling:sm75`. Upstream's published image is sm86 only and does not run on Turing.

```bash
scripts/setup-vllm.sh
scripts/build-image.sh                 # hyperinkling:sm75 (ARCH=8.6 ... hyperinkling:sm86 for a 3090)
python3 scripts/wizard.py              # questions -> .env, with the 2080 Ti's defaults
docker compose up -d
```

The native route is the one measured above.

## Benchmarks

Every benchmark needs the GPU to itself. Scripts that boot their own server refuse a busy GPU or port.

```bash
scripts/turing-report.sh <name>        # GPU state, kernel tests, prefill/decode profiles, long-context bench:
                                       #   one file to share, .local/turing-report-<name>.txt
SPECS="dflash2 dspark" CONTEXTS="8192 90000" CONC=1 MAX_SEQS=1 bench/context_bench.sh <name>   # the results table
STEPS="system quality" scripts/turing-report.sh quality    # GSM8K, tool calls, DocVQA on their own server
venv/bin/python bench/spec_bench.py 8080 256               # draft acceptance per kind of text
evals/agentic_bench.sh <name>                              # code, tool calls, multi-turn tool use, repository fixes (95 tasks)
venv/bin/python evals/sampling_check.py --port 8080        # stray tokens in sampled output (temperature 0.6)
venv/bin/python bench/sm75_w8_gemv.py                      # W8 GEMV tiles on this card (no server)
python3 bench/sm75_compile.py                              # every Turing kernel compiled offline, no GPU
```

To compare two builds, fix the verify length (`HYPERINKLING_SPEC_ADAPTIVE=`, so 4 drafts a
step) and compare milliseconds a step. Tokens per second moves with acceptance from run to
run. `bench/intelligence.sh` adds IFEval, MMLU-Pro and a judged MT-Bench
in one report.

## Quality against the original checkpoint

Teacher-forced KL against the original NVFP4/MXFP8 checkpoint on 22 held-out transcripts
(images, tool calls, code, Italian, chat; `bench/kl_eval.py`), measured upstream on a 3090 Ti.
Compare medians: the mean is dominated by the few positions where a small difference flips
an expert.

| | KL median | KL mean | top-1 agreement |
|---|---|---|---|
| experts INT4, round to nearest | 0.0039 | 0.133 | 91.2% |
| experts INT4 GPTQ | 0.0030 | 0.117 | 92.5% |
| **as served**: + INT8 attention, head, embeddings, FP8 KV | **0.0031** | 0.123 | 92.1% |

Speculative decoding does not change the output distribution: the target verifies every
draft. The task scores on the 2080 Ti are in the results section above.

## Making the checkpoint

The published checkpoint comes from upstream's pipeline in `prepare/`: routed experts
GPTQ-calibrated to INT4 g128 on the model's own text, everything else unchanged. It was run
on a 3090 and has not been run on Turing, because you only need it to quantize another
checkpoint with Inkling 2 Mini's architecture. The steps are in
[upstream's README](https://github.com/Pento95/HyperInkling#quantizing-a-model-for-hyperinkling).

## Repository

| path | what |
|---|---|
| `scripts/serve.sh` | the 2080 Ti server on the LAN, every setting commented |
| `scripts/serve-switch.sh`, `model_switch.py`, `models.toml` | one address, the model each request names (`docs/clef.md`) |
| `scripts/clef.sh`, `clef_server.py`, `setup-clef.sh` | Cloudflare Clef (decision model) on Turing |
| `start.sh` | the launcher; every knob is an env var |
| `kernels/sm75/`, `scripts/build-sm75-kernels.sh` | the Turing tensor-core attention and W8 linear kernels |
| `patches/` | the vLLM patch and its base commit (`BASE`) |
| `stacks/` | a vLLM per model family beside Inkling's: `stacks/qwen4` (`stacks/README.md`) |
| `scripts/` | `setup-vllm.sh`, `build-vllm.sh`, `turing-report.sh`, `wizard.py`, `quick_bench.py`, ... |
| `bench/` | speed, profiles, memory matrix, KL eval, quality battery, `sm75_compile.py` |
| `tests/` | kernel tests (`venv/bin/python -m pytest -q tests/`; `test_fp16.py`, `test_sm75_attention.py` for Turing) |
| `docs/` | `turing-bringup.md`, measured tables, the upstream model cards |

## Credits

- [Pento95/HyperInkling](https://github.com/Pento95/HyperInkling): everything this fork
  starts from: the sm86 port, the checkpoint and its pipeline, the launcher and benches.
- [HyperQwen](https://github.com/syv-ai/HyperQwen), [basalt](https://github.com/jesdga95/basalt),
  [club-3090](https://github.com/noonghunna/club-3090),
  [crazydiamond-on-ampere](https://github.com/Mr-Moonsilver/crazydiamond-on-ampere) and
  [llm-compressor](https://github.com/vllm-project/llm-compressor), credited upstream for
  the ideas this builds on.
- vLLM's Inkling 2 support ([#69028](https://github.com/vllm-project/vllm/pull/69028)) and
  Ar4ikov's PR [#69165](https://github.com/vllm-project/vllm/pull/69165) (Inkling 2 on
  SM80/86/89), the vLLM base; Thinking Machines Lab for the model and its drafter.

## License

Apache-2.0, as the model and vLLM.

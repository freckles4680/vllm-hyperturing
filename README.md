# vllm-hyperturing

Current models served with vLLM on one Turing GPU, a modded RTX 2080 Ti with 22 GB (sm75),
one at a time behind one address (`scripts/serve-switch.sh` loads the model each request
names). Upstream vLLM runs neither model below Hopper; everything that makes them run, and
run fast, on a 2018 card is in this repository: a vLLM patch per model, hand-written CUDA
tensor-core kernels where Triton cannot reach Turing's, and the quantized checkpoints.

| on one 2080 Ti, 22 GB | decode, one request | prefill | context |
|---|---|---|---|
| **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (Thinking Machines Lab): text, images, tools | **112-227 tok/s** by kind of text (21.9 ms a step at 8k) | **3,771 tok/s** at 8k, 2,706 at 90k | 196,736 tokens |
| **Qwen4-35B-A3B** on its own, newer vLLM (`stacks/qwen4`): text, images, tools | **196 tok/s** (12.1 ms a step; 100 behind a 389k prompt) | **4,157 tok/s** at 30k, 2,543 over a 389k prompt | **400k** (cache in host RAM; 1M run once) |
| **Cloudflare Clef**, a decision model (`docs/clef.md`) | | | 48k as served (the model's 64k fits without a desktop on the card) |

Both chat models answer two requests at a time, with speculative decoding (Inkling: the
DFlash2 drafter or its own DSpark; Qwen4: its own MTP head). Inkling scores within noise of
its original checkpoint on the tasks below; Qwen4's quantization is measured against its
FP8 original by KL (its Qwen4 section).

The Inkling port is a fork of [Pento95/HyperInkling](https://github.com/Pento95/HyperInkling),
which ports Inkling 2 Mini to one RTX 3090 / 3090 Ti (Ampere, sm86); its sm86 path is
unchanged, so the same tree still serves a 3090. It began as
[HyperInkling-Turing](https://github.com/freckles4680/HyperInkling-Turing), which stays the
Inkling-only repository; this one continues it with its whole history.

> **Scope, honestly.** A personal project, written almost entirely with an AI coding
> assistant. It is tested on **one modded 22 GB RTX 2080 Ti on native Linux** and nothing
> else. Other Turing cards below should work if they have the memory, but nobody has run
> them yet.

## What Turing lacks, and what replaced it

Turing has fp16 tensor cores and little else that current vLLM kernels expect:

- **No bf16.** Inkling runs in fp16 (its residual stream checked for range on the card).
  Qwen4 stays bf16, and its large products run in fp16, exact for bf16 inputs: a bf16
  GEMM is 7 times slower here (35.9 against 5.2 ms for 8,192 rows of 8192x2048).
- **No FP8.** The FP8 E4M3 KV cache is decoded in software: E4M3 bytes shifted into fp16
  are exactly value x 2^-8, so the attention MMAs run in fp16 and the 2^8 goes into the
  softmax scale. Qwen4's 4-bit cache (upstream's nvfp4, sm89 and up) is decoded through a
  table of the 256 code pairs.
- **No tensor cores from Triton.** Triton emits no tensor-core instruction for sm75: every
  `tl.dot` runs on FMA. Attention, the linear layers at decode and verify sizes, prefill
  experts, and Qwen4's linear and sparse attention run on CUDA `mma.sync` kernels written
  for this card (`kernels/sm75/`, built outside vLLM by `scripts/build-sm75-kernels.sh`).
- **64 KB of shared memory per block** (Ampere ~100 KB). Tiles are smaller wherever the
  Ampere ones were over, and `bench/sm75_compile.py` checks every Triton kernel offline.
- **Half-rate fp32 accumulation on GeForce.** `mma.sync` measured 93 TFLOPS with fp16
  accumulators and 47 with fp32 (`kernels/probes/mma_rate.cu`); the expert kernel
  accumulates in fp16.

### The kernels

Each figure is the kernel alone on the 2080 Ti, before and after. Each kernel's commit has
its effect on the model and the quality checks it passed (NOTES.md has the design).

| kernel (`kernels/sm75/`) | model | replaced | before -> after |
|---|---|---|---|
| `rel_attention.cu`, decode (`rel_decode_kernel`): one-warp blocks, Q, S, P and O in registers | Inkling | Triton on FMA, then a phased `wmma` kernel | full layer at 90k keys: 1,281 -> 364 us (506 GB/s of KV); window layer ~77 -> 17 us |
| `rel_attention.cu`, prefill (`rel_prefill_kernel`): 4 warps share K/V via `ldmatrix` | Inkling | phased `wmma` kernel (~7 TFLOPS) | full layer, 2,048 rows at 90k: 327 -> 67 ms (33 TFLOPS) |
| `w8_gemm.cu`: INT8 linears of 1-64 rows (decode, verify, several requests) | both | dot-free GEMV (~290 GB/s at verify size) | LM head at 5-8 rows: 1,630 -> 840 us; qkvr 69 -> 41 us |
| `w8_gemm.cu`, split K: matrices of few 16-row tiles and many inputs, the parts added in a fixed order | Qwen4 | a block a tile (17 blocks for 272 x 8192) | hyper-connection down projection at 3 rows: 16.0 -> 8.4 us |
| `moe_int4.cu`: INT4 experts of prefill steps, fp16 accumulators | both | Marlin (37-44 TFLOPS here) | 59-61 TFLOPS |
| `qsa_attention.cu`: sparse attention on `mma.sync`, FP8 or 4-bit keys decoded in registers | Qwen4 | Triton (needs sm89 for those caches) | 1,024 rows a layer: 25 -> 2.1 ms (FP8), 2.9 (4-bit); a decode call 111 -> 60 us |
| `qsa_attention.cu`, `qsa_index_scores_kernel`: the index read from the paged cache | Qwen4 | a gather and cast of every compressed key each step | decode step at a 170k limit: 20.1 -> 16.8 ms |
| `gdn_chunk.cu`: the linear attention's delta rule, state kept in accumulators | Qwen4 | Triton (`tl.dot` on FMA) | 1,000 tokens a layer: 5.7 + 1.3 -> 1.1 + 0.7 ms; then fused, 0.35 ms for 2,048 |

Kept on Triton and retuned: the dot-free GEMV for one-row products (tiles from a grid
search on the card, 2-4x faster, 565 GB/s on the LM head), the q/r prologue at one token a
program (1,490 -> 529 us), the INT8 dequantization before cuBLAS in one launch (16 -> 5.7
ms per 1,000 prompt tokens). The small kernels of Inkling's loops keep the reference
numerics (fixed summation orders, no FMA contraction), checked bit for bit.

### Decode: from 275 ms to 22 ms a step (Inkling)

Every step below was measured on the card the day it landed. Within a row group the
conditions are the same: compare times within a group, not across groups.

| date | change | step |
|---|---|---|
| 2026-11-25 | first profile: everything on Triton FMA (DSpark, one request, 128 tokens of context) | 275 ms (218 in the INT8 linears) |
| 2026-11-25 | INT8 linears on a dot-free GEMV, drafter on cuBLAS | 37 ms |
| 2026-11-25 | GEMV tiles from a search on the card; controllers and router on the GEMV | 31.7 ms |
| 2026-11-28 | **at 90k of context**, four drafts a step: start | 42.9 ms |
| | INT8 linears of 1-8 rows on `w8_gemm.cu` | 39.4 ms |
| | sliding-window decode attention on the register kernel | 36.0 ms |
| | full-layer decode attention on it too | **27.0 ms** |
| 2026-12-03 | today's build, headless, DFlash2 | 21.9 ms at 8k, 23.7-25.0 at 90k |

Six requests at once (total): INT8 linears of 9-64 rows on tensor cores, DSpark 177 -> 219
tok/s and DFlash2 213 -> 281; INT8 draft linears 281 -> 310; headless today 313-321.

Where a step went on 2026-11-29 (8k, one request, DFlash2, 25.0 ms with a desktop on the
card; the draft linears have been INT8 since): Marlin experts 10.1 ms, INT8 linears and
head 6.7, draft linears 1.9, attention 1.8, about 600 small kernels 3.5, outside kernels
1.9. Two thirds of it is reading ~10 GB of weights at the card's 616 GB/s.

### Prefill: 159 -> 2,706 tok/s at 90k (Inkling)

One request; the earlier rows ran with a desktop on the card, the last one headless.

| change | 8k | 90k |
|---|---|---|
| attention on Triton FMA (the first measurement) | 692 | 159 |
| attention on a phased `wmma` kernel | 1,977 | 912 |
| on the register kernel (`rel_prefill_kernel`) | 2,662 | 2,018 |
| q/r prologue at one token a program | 2,792 | 2,104 |
| INT8 dequantization in one launch | 2,896 | 2,164 |
| prefill experts on `moe_int4.cu` | 3,268 | 2,378 |
| **today, headless** | **3,771** | **2,706** |

At 90k a 1,000-token chunk went from 1,090 to 497 ms of kernels, attention from 747 to 152.

## Qwen4-35B-A3B

35B parameters with 3B active: linear attention (a gated delta rule) in most of its 40
layers, a sparse attention with its own index over K/V in 10, a 20B n-gram table, an MTP
drafter, a vision tower. Released in FP8 (58 GB, the experts 30.8 GiB) for Hopper and
Blackwell. Getting it onto 22 GB:

- **Our own INT4 experts.** No 4-bit checkpoint was published, and the FP8 original fits
  neither the card nor the host's 31 GB of RAM, so `prepare/qwen4_stream.py` runs it
  through transformers' reference model one layer at a time and `prepare/qwen4_gptq.py`
  GPTQ-calibrates each layer's experts on 1.5M tokens of tool calls, code and chat (3.5
  hours on the card). Packed in AutoAWQ's layout, they run on Marlin and, at prefill, on
  `moe_int4.cu`. The drafter's experts are calibrated too, on inputs the server captured.
- **Dense matrices and LM head INT8 at load**, token embeddings in host RAM, the n-gram
  table on disk: 18.1 GiB of weights on the card.
- **The cache**: FP8 in 4.7 GiB of pinned host RAM with a hot buffer on the card (vLLM's
  HiSparse, experimental) for 400k of context, the default; or 4-bit on the card.

**Speed** (`stacks/qwen4/serve.sh`, 400k mode, real text, 2026-12-08; the last two rows
2026-12-06):

| | |
|---|---|
| prefill at 30k | 4,157-4,349 tok/s |
| prefill at 150k | 3,549 tok/s |
| prefill of a 389k prompt, whole | 2,543 tok/s |
| decode, one request (prose, code, JSON answers) | 196 tok/s (192-200 over 13 runs, 12.0-12.3 ms a step); 100 behind a 389k prompt |
| two requests at once | each at 85% of one alone (1.7x together) |
| a document page (image), short answer | about 1 s |

Without the host cache (170k, 4-bit cache, three drafts) decode was 154 tok/s (prose 129,
code 159, JSON 175) and prefill 3,485 tok/s on 150k of real text; that mode no longer fits
the card since images and the second slot came in (FOLLOWUPS.md "Phase Q"). The targets
set on 2026-12-05, 100 tok/s decode and 2,500 tok/s prefill at 150k of context, were met
with 199 and 2,637 on the text they were set with.

**How it got there**, all on 2026-12-06:

| step | decode | prefill |
|---|---|---|
| first boot: dense matrices copied in from host RAM at each call, eager | 4.5 tok/s | 148 tok/s |
| all on the card, INT8 matrices, CUDA graphs (15 -> 100 tok/s at short context), sparse attention on tensor cores | 73 at 8k | 1,810 at 8k |
| MTP drafter, 4-bit cache, delta rule on tensor cores | 130 at 8k | 2,373 at 8k |
| one user's step 25 -> 17 ms: INT8 linears of 2-24 rows on `w8_gemm.cu`, one kernel for the bf16 router and gates, the drafter reading only the LM head's frequent tiles | 154 | |
| sparse attention in registers, fused delta rule, experts on `moe_int4.cu`, fewer casts, prefill steps of one cache block | | 3,890 at 30k of real text, 3,460 at 165k |

**Decode, 2026-12-08: 17.3 -> 12.1 ms a step** (one request, the 400k mode, two drafts a
step; `stacks/qwen4/decode_bench.py`: prose, code and JSON at temperature 0, tok/s their
mean, which moves by a few with the drafts accepted). The port's commit message has each
change and its saving.

| change | step | tok/s |
|---|---|---|
| start | 17.3-17.5 ms | 136 |
| the index's decode scores stop at the longest visible column (a graph's columns are the longest context's) | 16.5-16.8 ms | 146 |
| INT8 linears of few tiles split over K; the kernel for each shape measured again | 15.9-16.4 ms | 150 |
| the delta rule reads its inputs in the projections' rows and writes its output in place | 15.3-15.5 ms | 155 |
| the n-gram ids in numpy, the K/V connector before the step's inputs | 15.0-15.2 ms | 157 |
| the drafter's input projections in INT8 | 14.7-15.0 ms | 159 |
| the fused QSA prepare on Turing (the FP8 bytes made in software) | 13.5-13.6 ms | 175 |
| hyper-connections: the silu in the down projection's launch, the up projection and the mix in one; the experts' sum and cast in one | 13.0-13.2 ms | 184 |
| routing (top-k, Marlin's alignment) in small Triton kernels; the gated norm reads z in place; the n-gram rows read in C | 12.6-12.8 ms | 189 |
| the step's graph launched before the n-gram rows are read from disk; a kernel waits for them at layer 1 | 12.3-12.5 ms | 191 |
| the drafter's frequent tokens stored first in the INT8 head: a draft reads 2,017 tiles, not 4,096 | 12.1-12.3 ms | 193 |
| the experts' fp16 input written by the hyper-connection kernel; top-k and alignment in one launch | 12.0-12.3 ms | **196** |

Prefill and context held (30k 4,076 -> 4,157 tok/s, 389k 2,496 -> 2,543, 445,652 tokens of
cache), and decode behind a 389k prompt went 67 -> 100 tok/s on the same test. Tried and
dropped: both hyper-connection projections in one launch with a grid-wide wait (30.6 us
against 19.6 for the two), double-buffered INT8 loads (no change: the small kernels are
bound by bandwidth and their launch), other block sizes for the delta rule and warp counts
for the top-k.

**Quality.** Against the FP8 original through the reference model, on 40 held-out
transcripts (21,366 answer tokens, `prepare/qwen4_gptq.py score`):

| | KL nats/token, mean | median | top token agrees |
|---|---|---|---|
| INT4 experts, round to nearest | 0.0193 | 0.0020 | 95.68% |
| INT4 experts, GPTQ (ours) | 0.0129 | 0.0012 | 96.77% |
| + INT8 dense matrices and head, as served | 0.0131 | | 96.71% |

For scale, an FP8 K/V cache alone moves it by 0.0036 and the 4-bit one by 0.0070
(`prepare/qwen4_kvcache.py`); neither changes the loss on the real next token beyond its
error bar. On the served model: GSM8K 58-59 of 60, `evals/agentic_bench.sh` 90-93 of 95,
DocVQA 0.935 as strict JSON (Inkling 0.936), no stray token in sampled code answers. The
decode build of 2026-12-08 keeps them: GSM8K 59 of 60, agentic 93 of 95, no stray token in
64 sampled answers, greedy log-probabilities within the baseline's own run-to-run noise.

**Context.** The 400k default holds 445,652 tokens; three facts planted at 3%, 50% and 93%
of a 389k prompt of real text all came back. The model's whole 1,048,576 tokens ran once
(`HOST_CACHE_GIB=11.1 MAX_LEN=1048576`): a 1,005,239-token prompt in 977 s with its three
facts, decode about 60 tok/s at that depth; shelved for 500k.

Setup and the stack's commands: [`stacks/README.md`](stacks/README.md); everything measured
and what is left: FOLLOWUPS.md, "Phase Q".

## Inkling 2 Mini on the 2080 Ti (22 GB, native Linux)

Text and images (document pages), tool calls, strict JSON output, and speculative decoding
with the DFlash2 drafter (or the model's own DSpark).

**Current build, headless (2026-12-03)**, KV cache in 8 bits, greedy. Every figure is two
runs, the drafters alternating, within twenty minutes. DFlash2 as `serve.sh` runs it (async
scheduling off), DSpark with async scheduling on. The long prompts are Python library
source here (the document set was not on the machine), which accepts more drafts than
documents do: compare step times and prefill, not their tokens per second.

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

A step costs the same with either drafter; DFlash2 gets more tokens out of one on most
text (2.0 to 6.4 against 1.4 to 4.8), which is the whole difference. Tokens per second
moves with acceptance from run to run, so step times are the number to compare between
builds. For reference, the same model in Unsloth on this card gives about 40 tok/s.

What the card holds headless with `MAX_LEN=auto`, DFlash2, one boot per line, each adding
to the one above (two slots). `serve.sh` runs the second line: the vision tower's weights
in host RAM, which costs images only.

| setting | longest request |
|---|---|
| vision tower on the GPU (`HYPERINKLING_VISION_HOST=0`) | 156,800 |
| `HYPERINKLING_VISION_HOST=1`, the `serve.sh` default | 196,736 |
| and `NBT=1024` (prefill 13-17% slower, measured with a desktop) | 227,456 |
| and `HYPERINKLING_SPEC_ADAPTIVE=4,7` | 228,480 |
| and `MAX_SEQS=1` | 229,504 |

`GPU_UTIL=0.97` changes none of these: the length is fitted to the memory measured after
warmup, not to that share. A token costs about 19 KiB there (2.84 GiB for 156,800).

A desktop on the same GPU takes turns with the server: about 2 ms a step, 5 to 10% of
prefill and, at two slots, about 13k tokens of context. To stop it, run
`sudo systemctl isolate multi-user.target` (this closes the graphical session;
`graphical.target` brings it back), or drive the display from another GPU.

**Quality on the card** (`bench/quality_battery.py`, greedy, 200 items each, about +-1 to +-3
points of noise). It is within noise of the 3090 Ti, so fp16 costs nothing measurable:

| | original checkpoint (3090 Ti) | upstream as served (3090 Ti) | **this fork (2080 Ti, fp16)** |
|---|---|---|---|
| GSM8K | 0.970 | 0.970 | **0.965** |
| tool calls, exact (names only) | 0.645 (0.735) | 0.615 (0.710) | **0.605** (0.695) |
| DocVQA as strict JSON, ANLS (valid JSON) | 0.938 (99.5%) | 0.935 (99.5%) | **0.936** (99.0%) |

With DFlash2 at reasoning effort 0.3, `evals/agentic_bench.sh` (95 tasks: code, tool
calls, multi-turn tool use, repository fixes) passes 94 at temperature 0 and 93 at 0.6;
`evals/sampling_check.py` finds no stray token in 64 sampled code answers.

<details>
<summary>Earlier builds: with a desktop on the card (2026-11-30), and the first build (2026-11-26)</summary>

**2026-11-30, a desktop running on the card**, two runs each. One request:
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
| time to first answer after a cold start (`serve.sh`, kernels cached) | about 1 min | |

**2026-11-26, the first build on this card (DSpark).**

| first build | headless | desktop running on the card |
|---|---|---|
| decode at 90k context | 93 tok/s (36.5 ms a step) | 83-85 tok/s (39.7-40.8 ms a step) |
| prefill at 90k context | 1,154 tok/s | 1,071 tok/s |
| decode at 8k context | 84 tok/s (28.0 ms a step) | 85 tok/s (31.0 ms a step) |
| prefill at 8k context | 2,445 tok/s | 2,250 tok/s |
| longest request (`MAX_LEN=auto`, one slot) | ~145k tokens | ~120k tokens |

</details>

### Why a 3090 is so much faster

Upstream reports **267 tok/s** decode on a 3090 Ti. That is at 8k context, one request,
DSpark on, greedy decoding, with the card undervolted to 350 W and
[gpu-unlock](https://github.com/zagitta/gpu-unlock) on. Without DSpark it is 131 tok/s, and
at 32k context 188 tok/s. Their 686 tok/s is the total over 6 requests at once, not one
chat. The model, checkpoint, drafter and acceptance are the same as here, so the gap comes
from how long one step takes:

- **Memory bandwidth, about 1.5-1.6x.** Decode reads the weights once a step: 1,008 GB/s on a
  3090 Ti and 936 on a 3090, against 616 on a 2080 Ti.
- **Kernels, roughly another 1.4-1.5x (an estimate: the rest of the gap).** On Ampere,
  Triton puts the verify step's 3-8 rows on tensor cores, uses bf16, async copies and
  ~100 KB of shared memory, and Marlin is tuned for it. On Turing each of those needed the
  kernels above.
- **Prefill compute.** gpu-unlock lifts the 3090 Ti's tensor cores to ~102 TFLOPS, and
  prefill is compute-bound, which is why upstream reaches ~6,200 tok/s at 8k.

Upstream's full tables, as published, are in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

### What runs where (Inkling on Turing)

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

## Hardware

| card | memory | status |
|---|---|---|
| RTX 2080 Ti, 22 GB mod | 22 GB | **measured** (everything on this page) |
| Titan RTX, Quadro RTX 6000 / 8000 | 24 / 24 / 48 GB | should work, untested |
| RTX 2080 Ti (stock), 2080, 2070, 2060, T4 | 11 GB or less, T4 16 GB | **do not fit**: Inkling's checkpoint alone is ~17 GB |
| RTX 3090 / 3090 Ti (Ampere) | 24 GB | Inkling upstream's target, still supported here |

You also need an NVIDIA driver for CUDA 13 (580 or newer), and 32 GB of system RAM: the
token embeddings live in pinned host RAM, and Qwen4's 400k mode holds its cache there
(13 GiB in use). A display on the same card costs speed and context, so run headless when
you can.

## Setup (native Linux)

```bash
git clone https://github.com/freckles4680/vllm-hyperturing && cd vllm-hyperturing
scripts/setup-vllm.sh                  # vllm/ = vLLM PR #69165 at patches/BASE + this repo's patch
ARCH=7.5 scripts/build-vllm.sh         # into ./venv, sm75 only (30-60 min)
scripts/build-sm75-kernels.sh          # venv/hyperinkling_sm75.so: the Turing tensor-core kernels (~1 min)
hf download Pentium95/Inkling-2-Mini-W4A16-g128-gptq --local-dir models/Inkling-2-Mini-W4A16-g128-gptq
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir models/Inkling-2-Mini-DFlash2   # the default drafter (1 GB)
```

Without the last download the server drafts with DSpark, the checkpoint's own drafter:
slower on this card, about 14k tokens more context. Qwen4 has its own vLLM and environment
(`STACK=qwen4` on the same scripts): [`stacks/README.md`](stacks/README.md).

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
scripts/serve.sh                       # Inkling alone; foreground: run it inside tmux
scripts/serve-switch.sh                # every model behind one address, the one each request names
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
  **`MAX_LEN=auto`** makes the longest request whatever the card holds at boot; a number
  caps it, and the boot then fails at once if it does not fit.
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

**Several models on one address.** `scripts/serve-switch.sh` replaces `serve.sh` with the
same ports. It loads whichever model a request names (`inkling-2-mini`, `qwen4`,
`clef`), one at a time, because only one fits on the card, and frees the card after two
idle hours. To clients it looks like one stock vLLM server: `/v1/models` lists every model
with its `max_model_len` without loading any, `/version`, errors and CORS as vLLM's.
Cloudflare's [Clef](https://huggingface.co/Cloudflare/clef), a decision model with no
chat, answers `POST /v1/systemone` on the same address. `docs/clef.md` covers the setup,
the request format and the single log to send back.

**Speed shown in the chat.** `serve.sh` and `serve-switch.sh` also start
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

**Sampling:** temperature 1.0 is Inkling's default. Its card says it can get stuck in long
reasoning loops, so cap `max_tokens` and the agent's turns.

### Docker

Build the image once (about an hour). It compiles vLLM for sm75, and compose runs it as
`hyperinkling:sm75` (Inkling only). Upstream's published image is sm86 only and does not
run on Turing.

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
SPECS="dflash2 dspark" CONTEXTS="8192 90000" CONC=1 MAX_SEQS=1 bench/context_bench.sh <name>   # Inkling's results table
STEPS="system quality" scripts/turing-report.sh quality    # GSM8K, tool calls, DocVQA on their own server
venv/bin/python bench/spec_bench.py 8080 256               # draft acceptance per kind of text
evals/agentic_bench.sh <name>                              # code, tool calls, multi-turn tool use, repository fixes (95 tasks)
venv/bin/python evals/sampling_check.py --port 8080        # stray tokens in sampled output (temperature 0.6)
venv-qwen4/bin/python stacks/qwen4/decode_bench.py         # Qwen4: decode and acceptance on prose, code, JSON
venv-qwen4/bin/python stacks/qwen4/long_bench.py           # Qwen4: prefill and decode at one context length
venv/bin/python bench/sm75_w8_gemv.py                      # W8 GEMV tiles on this card (no server)
python3 bench/sm75_compile.py                              # every Turing Triton kernel compiled offline, no GPU
```

To compare two builds, fix the verify length (`HYPERINKLING_SPEC_ADAPTIVE=`, so 4 drafts a
step) and compare milliseconds a step. Tokens per second moves with acceptance from run to
run. `bench/intelligence.sh` adds IFEval, MMLU-Pro and a judged MT-Bench
in one report.

## Inkling's quality against the original checkpoint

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
draft. The task scores on the 2080 Ti are in the Inkling section above.

## Making the checkpoints

Inkling's published checkpoint comes from upstream's pipeline in `prepare/`: routed experts
GPTQ-calibrated to INT4 g128 on the model's own text, everything else unchanged. It was run
on a 3090 and has not been run on Turing, because you only need it to quantize another
checkpoint with Inkling 2 Mini's architecture. The steps are in
[upstream's README](https://github.com/Pento95/HyperInkling#quantizing-a-model-for-hyperinkling).
Qwen4's runs on the 2080 Ti (`prepare/qwen4_*.py`, in the order of the Qwen4 section above;
CLAUDE.md lists them).

## Repository

| path | what |
|---|---|
| `scripts/serve.sh` | Inkling on the LAN, every setting commented |
| `scripts/serve-switch.sh`, `model_switch.py`, `models.toml` | one address, the model each request names (`docs/clef.md`) |
| `stacks/` | a vLLM per model family beside Inkling's: `stacks/qwen4` (its serve script, benches, patch) |
| `kernels/sm75/`, `scripts/build-sm75-kernels.sh` | the Turing tensor-core kernels: attention, INT8 linears, INT4 experts, Qwen4's sparse attention and delta rule |
| `scripts/clef.sh`, `clef_server.py`, `setup-clef.sh` | Cloudflare Clef (decision model) on Turing |
| `start.sh` | Inkling's launcher; every knob is an env var |
| `patches/` | Inkling's vLLM patch and its base commit (`BASE`) |
| `prepare/` | checkpoint pipelines: Inkling's experts, Qwen4's streaming GPTQ and packing |
| `scripts/` | `setup-vllm.sh`, `build-vllm.sh`, `turing-report.sh`, `wizard.py`, `quick_bench.py`, ... |
| `bench/` | speed, profiles, memory matrix, KL eval, quality battery, `sm75_compile.py` |
| `tests/` | kernel tests (`venv/bin/python -m pytest -q tests/`; `test_sm75_*.py`, `test_qwen4_kernels.py` for Turing) |
| `docs/` | `turing-bringup.md`, measured tables, the upstream model cards |

## Credits

- [Pento95/HyperInkling](https://github.com/Pento95/HyperInkling): everything the Inkling
  port starts from: the sm86 port, the checkpoint and its pipeline, the launcher and benches.
- [HyperQwen](https://github.com/syv-ai/HyperQwen), [basalt](https://github.com/jesdga95/basalt),
  [club-3090](https://github.com/noonghunna/club-3090),
  [crazydiamond-on-ampere](https://github.com/Mr-Moonsilver/crazydiamond-on-ampere) and
  [llm-compressor](https://github.com/vllm-project/llm-compressor), credited upstream for
  the ideas this builds on.
- vLLM's Inkling 2 support ([#69028](https://github.com/vllm-project/vllm/pull/69028)) and
  Ar4ikov's PR [#69165](https://github.com/vllm-project/vllm/pull/69165) (Inkling 2 on
  SM80/86/89), the vLLM base; vLLM main for Qwen4 (its sparse attention, HiSparse, the MTP
  drafter); Thinking Machines Lab and the Qwen team for the models.

## License

Apache-2.0, as the models and vLLM.

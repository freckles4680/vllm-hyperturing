# Follow-ups

What comes next, by phase. Any item that trades something for something else ships as a
wizard option, not a default. Alternative tensors go in the same HF repo as separate files,
fetched with `hf download --include` only when chosen.

What is open (2026-12-08):

| phase | open items |
|---|---|
| T, Turing (sm75) | T4; T3's acceptance per kind of text; the README speed table after the prefill rounds of 2026-11-28 (T1-T3 done on the 2080 Ti) |
| 2, the checkpoint (new files on HF) | 33 |
| 3, context (best effort) | 18, 13, 55 |
| 4, speed and upstream | 10, 7, 21, 22, 32; DFlash2's memory rows, gpu-unlock (the owner's call), Turing tensor-core GEMMs |
| Q, a second model (Qwen4 35B) | one slot until the RAM is in (boot check pending); the author rewrite's push; 500k; the card-only mode's boot; agentic bench FP8 against 4-bit; the speed proxy's effort levels for Qwen4; looped adapters (later). Q0-Q4 done: 400k, images and two requests behind the switcher; decode in the host-cache mode 136 -> 196 tok/s |
| to consider | 56, 57 |

Released upstream: `ghcr.io/pento95/hyperinkling:0.1.4` (sm86 only; this fork's compose
runs a locally built `hyperinkling:sm75`) and two HF checkpoints, the
original (README = docs/MODEL_CARD.md) and the uncensored one (README =
docs/MODEL_CARD_UNCENSORED.md): re-upload a card when it changes. A new image goes with a new
tag (`scripts/build-image.sh` refuses a published one) and the compose default.

Where each idea comes from: **[HQ]** HyperQwen (github.com/syv-ai/HyperQwen, `patches/`, docs),
**[BS]** basalt (github.com/jesdga95/basalt, MIT), **[AR]** Ar4ikov's vLLM PRs
[#69165](https://github.com/vllm-project/vllm/pull/69165) (Inkling 2 on SM80/86/89) and
[#69141](https://github.com/vllm-project/vllm/pull/69141) (compressed-tensors experts),
**[AX]** github.com/agent2x0r/inkling2-sm86-kernels (2x3090 bring-up, `labs/`, `csrc/`),
**[C3]** club-3090 (github.com/noonghunna/club-3090, its `vllm-inkling` image recipe),
**[CD]** crazydiamond-on-ampere (github.com/Mr-Moonsilver/crazydiamond-on-ampere, KV in
host RAM), **[LC]** [llm-compressor](https://github.com/vllm-project/llm-compressor), **[IK]** the model's
own structure, **[NS]** ours (measurements in this repo, nsys profiles).

## Phase T: Turing (sm75, a 22 GB 2080 Ti)

In place: `is_sm75()` routes sm75 like sm8x, the quant config admits 7.5, the vision tower
runs on per-image SDPA (FlashAttention 2 is SM80+), `ARCH=7.5` for `scripts/build-vllm.sh`
and `scripts/build-image.sh`, and the wizard scales the context to the card's memory
(`--gpu-gib`, `gpu_gib` column of `docs/memory_matrix.tsv`).

**fp16 activations** (T1, T2 done in code): `ops.use_fp16()` (Turing, or
`HYPERINKLING_FP16=1` on any GPU) and `ops.act_dtype()`; buffers, norms, controllers, the
router, vision and Marlin's activations and INT4 scales follow it, the Triton kernels take
the dtype from their pointers (bitwise the same code on bf16), `_situ` unpacks fp16 pairs,
the vision rounding uses `cvt.rn.f16.f32`, and bf16 checkpoint tensors are cast at load,
clamped at 65504 (logged). `start.sh` passes `--dtype float16` on that path. DSpark runs in fp16
too: its bf16 weights cast at load, its kernels storing in the activation dtype (the Markov
gate keeps the reference's bf16 roundings, as bit operations). Unsloth's llama.cpp DSpark
GGUFs run the same drafter on RTX 20xx in F16/F32 math. `tests/test_fp16.py` checks each changed kernel in fp16 against fp32 (W8/W4/bgemv
also ran in Triton's CPU interpreter). Shared memory (64 KB per block on Turing against
Ampere's ~100 KB) is checked offline by `bench/sm75_compile.py`: the attention tiles
(72-96 KB) and the W8 prefill tile (128 KB) were over and are smaller on sm75 (attention
BLOCK_M <= 64 and BLOCK_N 64/32, W8 BN <= 128); every kernel now fits. The bring-up on the
card, step by step, is `docs/turing-bringup.md`.

**Status on the 22 GB 2080 Ti (2026-11-26):** T1 done: GSM8K 0.965, tool calls 0.605, DocVQA
0.936, within noise of the 3090 Ti, and no fp16 overflow. T2 done: targets met, 90k decode
93 tok/s headless (36.5 ms a step at 4 drafts) and 83-85 with a desktop, prefill 1,154 /
1,071 tok/s; 8k 84 tok/s and 2,445 prefill; ~145k context headless, ~120k with a desktop
(README). T3 done: DSpark gives 2.7-3.6 tokens a step; acceptance per kind of text
(`bench/spec_bench.py`) is not measured on the card yet. Left: T4. The history of each:

T1. **fp16 on the card**: there is no bf16 GPU to compare against, so the check is fp16's
    own range and the published scores. `HYPERINKLING_FP16_CHECK=1` (eager) logs each new
    record of the residual stream's max |value| above 4096 and any non-finite value, by
    layer and pass; `bench/quality_battery.py` against README "Task accuracy". If the
    residual overflows, keep the residual blocks in fp32 in `Inkling2LoopModel.forward`.
T2. **Speed on the card**: Triton emits no tensor-core MMA for sm75, so every `tl.dot`
    runs as FMA. First profile (2080 Ti, DSpark, 1 request): 275 ms a step, 218 ms in
    `_w8_kernel` and 39 ms in the drafter's W4 kernels. W8 now has a dot-free GEMV (<= 64
    rows) and cuBLAS above; on Turing the drafter runs fp16 on cuBLAS
    (`HYPERINKLING_DRAFT_W4=0`, `HYPERINKLING_DSPARK_FOLD=bf16`). Third profile: 37 ms a
    step, 50.5 tok/s (1 request, 8k, DSpark), of which `_w8_gemv_kernel` 13.8 ms (138 us a
    call against ~10 us at the bandwidth bound), Marlin 8.3, `_k_group_kernel` 2.9, the
    controller GEMVs 2.8, `_rel_attention_kernel` 1.5. Fourth (3D-tile GEMV at untuned
    tiles, controllers on cuBLAS): 42.7 ms, worse. cuBLAS picks a 128x128 tile for the
    controllers' few rows (181 us a call); the 2.8 ms `_k_group_kernel` is the MoE router.
    `bench/sm75_w8_gemv.py` found tiles 2-4x faster (565 GB/s on the LM head), now
    `sm75_gemv_tile`'s; the controllers are back on Triton, and the router and the other
    decode-size K-group linears run on the same GEMV with fp16 weights. Fifth: 32.7 ms,
    58.4 tok/s; W8 GEMV 10.6 ms (149 calls with the router), Marlin 10.0, the controllers
    2.7, the fp16 Markov fold on cuBLAS 1.4 (7 x 202 us). Since: the controllers on the
    GEMV (batched, the down projection in 8 K slices), the fold in INT8 on Turing. Sixth:
    31.7 ms, 64.6 tok/s (GEMV 13.0 ms over 250 calls, Marlin 9.5). All of these are at a
    128-token context: decode at 90k (attention over the whole KV, `tl.dot` on FMA) is not
    measured yet (`CONTEXTS="8192 90000"` on `bench/context_bench.sh`). Measured then (one
    request, DSpark, prompts of code): 97.5k tokens fit; decode 85 tok/s at 8k and 35 at
    90k, prefill 692 and 159 tok/s. The 9 full-attention launches of a step (8 global layer
    visits and the draft's) read 1.6 GB of KV at 90k, ~3 ms at the card's bandwidth, and
    take ~43 ms on Triton's FMA dots. Since: `kernels/sm75/rel_attention.cu`, the split
    decode attention on `wmma` (one-warp blocks, 32 keys an iteration, 4 blocks per SM),
    checked on the CPU against the Triton kernel. On the card its tests pass; first timing
    2.2 ms a call at 90k (85 GB/s) against Triton's 3.5-5.2 ms, decode at 90k 41 tok/s: each
    lane read its own key, 32 scattered rows a load. Now the warp reads a key row at a time
    (one contiguous transaction), not yet timed. Prefill profile at 8k (668 tok/s, 1491 ms
    of kernels per 1000 tokens): `_rel_attention_kernel` 1097, Marlin 149, the router on
    `_k_group_kernel` 97, cuBLAS (W8 above 64 rows, dequantized) ~58, `_qr_rel_kernel` 24.
    Since: the wmma kernel also does prefill (MODE_OUT_LSE, four-warp blocks of 64 rows
    sharing the decoded keys, sliding-window layers) and the decode partials of local
    layers; K-group linears above 64 rows on cuBLAS. Not yet timed. Target (prefill:
    1000 tok/s): 70 tok/s at 1 request (~26 ms a step) with 90k+ context.
    2026-11-28 (decode at 90k, fixed k=4, one request, marginal step time without nsys):
    42.9 ms -> 39.4 with the INT8 linears of 1-8 rows on `mma.sync`
    (`kernels/sm75/w8_gemm.cu`) -> 36.0 with the sliding-window decode on a register
    kernel (`rel_decode_kernel`) -> 27.0 with the full layers on it too (NOTES.md). Not
    yet re-measured: k=7 verifies (two tiles each read the KV), batches above one request.
    2026-11-28 (prefill, `bench/context_bench.sh` one request, desktop on the card): 8k
    1,977 -> 2,662 tok/s and 90k 912 -> 2,018 with the prefill attention on a register
    kernel (`rel_prefill_kernel`). 90k profile (torch profiler, 1000 tokens): 1090 -> 497
    ms, attention 747 -> 152; now Marlin 174, cuBLAS (W8 above 64 rows) ~72, `_qr_rel_kernel`
    34 (Triton FMA dot, ~6x its write bound), the W8 dequantization's elementwise copies ~16.
    Then the q/r launch at one token a program: 34 -> 12.6 ms, prefill 8k 2,792 and 90k
    2,104 tok/s (profiled); the W8 dequantization in one launch: 8k 2,896, 90k 2,164.
    The README table is still the headless run before both rounds.
T3. **DSpark on the card** (in code): the draft's attention runs in `block_decode_attention`
    (Triton `rel_attention` on sm75, compiled in `bench/sm75_compile.py`). Its KV write is
    vLLM's `reshape_and_cache_flash` (core op, no FlashAttention kernel), and its RMSNorms
    run on Triton on sm75 (flashinfer's JIT-compile with the host's nvcc). Left: acceptance on the card
    (`bench/spec_bench.py`, `docs/turing-bringup.md` step 4).
T4. **A 22 GiB memory matrix**: `bench/memory_matrix.sh` on the card replaces the scaled
    estimate (it writes `gpu_gib`).

## Phase 2: the checkpoint

33. **llm-compressor / compressed-tensors** [LC, AR #69141]: llm-compressor calibrates GPTQ,
    AWQ and SmoothQuant schemes on the HF model and writes compressed-tensors checkpoints;
    #69141 runs such experts (W4A16, W4A8, W8A8, FP8) on Humming. Three uses here:
    (a) a second calibration of the experts, attention and head to compare with
    `prepare/gptq_experts.py` by KL median; (b) loading compressed-tensors W4A16 experts by
    repacking to the Marlin layout, so community quantizations run unchanged;
    (c) W8A8 INT8 for prefill: sm86's INT8 tensor cores run at twice the bf16 rate and
    prefill is compute-bound (vLLM has W8A8 int8 GEMMs for sm80; the MoE side needs a kernel).
    #69141 also fixes the DSpark draft quantization config and casts fp32 checkpoint tensors
    to bf16: check both against our drafter loader at the rebase (32).

## Phase 3: context (best effort: no DSpark, vision off the GPU)

18. **4-bit V in the global KV** [HQ KVarN]: KL median 0.0034 (0.0031 as served) with V in
    4 bits, groups of 32, asymmetric, K left in E4M3: ~+20% context. K is the sensitive half
    (K and V 4-bit g128 0.0047), a fixed codebook without scales fails on V's outlier dimensions
    (0.0042 at best), and V 4-bit on the windowed layers too costs 0.0046, so vLLM's equal pages
    per group need a planner change.

13. **Drafter W4 at 6-16 requests** [NS]: past ~21 rows the W4 kernels
    are tensor-core bound (int4 halves the bytes per MAC, so the bound comes at half the
    rows of INT8): 1.3 ms per step at 6 requests. fp16 accumulation doubles the MMA rate on
    GeForce; for the drafter it moves only acceptance (est. +2-3% at 6-16 requests).
    Building bf16 from bits (`code | 0x4300` = 128 + code, the zero point corrected per
    group from the row sums) gave +15-20% at 1-7 rows on split-K, worth ~0.03 ms a step.
55. **Sources in bf16** (other fine-tunes): `prepare/quantize_experts.py` and
    `gptq_experts.py` read only the release's NVFP4/MXFP8 experts (as the uncensored source
    is), and a bf16 Inkling 2 Mini does not fit 24 GiB to generate the corpus and capture.

## Phase 4: speed and polish

7. **Per-request verify length** [BS draft policy, vLLM adaptive verification]: needs decode
   graphs with per-request query lengths; docs/varlen-decode-investigation.md maps the
   changes (sconv builder varlen bound, the decode combine kernel's row bound from the
   device total, the CPU `max_query_len` as an upper bound, a varlen test). Today
   `adaptive_k.py` picks one length per step for the whole batch.
10. **Small-kernel fusion in the loop** [IK, AX `labs/lab1`, `csrc/convmix_sm86.cu`]: ~3 ms
    of a 22 ms step at 6 requests (48 layer visits x ~15 kernels of 2-5 us):
    `_attn_res_row_kernel`, `_sconv_kernel`, `_k_group_kernel` (router), `_attn_prologue`,
    `_blend_rms_norm`, routing. AX fuses short conv + residual + RMSNorm in one kernel
    (`cp.async` staging) and blend + RMSNorm with the row kept in registers. The reference
    numerics (fixed summation orders, no FMA contraction, exact `tanh`: AX measured
    `tanh.approx` flipping 0.23% of bf16 outputs) must hold: check bitwise against the
    unfused path.
    Measured at 6 requests: the controller chain (`pair_rms`, `down_split`,
    `up_from_partials`, `blend_rms_norm`) is 18 us per visit, but `blend`'s RMSNorm sums the
    whole row in one `tl.sum` and `up` must stay a `tl.dot`, so they cannot merge bitwise;
    `pair_rms` into `down_split` saves ~0.1 ms, `attn_res_row` (0.53 ms) is the other
    candidate: ~1-2% in all.
21. **Rust frontend** for the native build: vendored OpenSSL needs Perl `FindBin` (the
    container builds it).
22. **Upstream PRs**: the processing.py dummy-size fix and the oversized-image downscale are
    real upstream bugs; so is the sconv padding-row fix (NOTES).
32. **BASE to vLLM main when #69165 merges** [AR]: `patches/BASE` is its head today
    (`scripts/setup-vllm.sh` stops if a force-push removed it). #69165 hit a sampler-warmup
    OOM at `max_num_seqs` 256: keep the wizard's cap.

- **DFlash2 follow-ups** (NOTES "DFlash2"): the default since 2026-11-29. Left: DFlash2
  rows in `docs/memory_matrix.tsv` (the wizard offers it first, on DSpark's rows moved by
  what the 2080 Ti measured, `TURING_DFLASH2`); why it holds ~14k tokens less than DSpark
  at two slots when its INT8 weights are only ~0.2 GB larger.
- **gpu-unlock on Turing** (github.com/Zagitta/gpu-unlock, experimental for RTX 20): this
  card runs `mma.sync` with fp32 accumulators at half the rate of fp16 ones (47 and 93
  TFLOPS on 2026-11-29, 61 and 123 the day after: NOTES "Turing: prefill experts"); the
  unlock is reported to lift the first. It would speed up what still accumulates in fp32:
  the W8 prefill linears on cuBLAS, the attention kernels, the W8 rows kernel. Not the
  experts: `moe_int4.cu` is on fp16 accumulators already. Not tried: a kernel module on
  the host, the owner's call. Estimates from the profiles of 2026-11-28/29 (not
  measurements), if Turing gets the full doubling: prefill at 8k (306 ms per 1000
  tokens: cuBLAS linears 72, attention 33) about +14%, at most +21%; at 90k (420 ms:
  attention 152, cuBLAS 72) about +18%, at most +36%; decode of one request 1-2% (its
  step is memory bandwidth), of six 3-5%. Same arithmetic, so the output must stay bit for bit: check with the kernel tests
  and a teacher-forced scoring run before and after. First check after loading it: the
  raw rate probe (`kernels/probes/mma_rate.cu`: `mma.sync` in registers, both accumulator
  types) must read the same for fp32 as for fp16; at half of it the unlock did nothing
  on this card.

- **Turing tensor-core GEMMs** (NOTES "Turing: prefill experts"): the expert kernel is at
  61 TFLOPS on full tasks where the raw rate read 93. Left: tasks of 256 rows on 128 columns for the
  experts with that many rows (halves the dequantization per row); the scale and zero
  point words are rebuilt every 32 k; the W8 prefill linears are on cuBLAS at the fp32
  rate (46 TFLOPS, 21% of an 8k prefill), where an fp16-accumulate kernel of the same
  design could reach ~70 (a numerics change: ask first).

## Phase Q: a second model, Qwen4-35B-A3B (not looped)

The checkpoint (FP8, 58 GB) is in `models/` and its vLLM is built (`vllm-qwen4/` at main
`3d9fde2d9`, `venv-qwen4/`); our INT4 checkpoint serves on the card since 2026-12-06 (Q0c),
and behind the switcher as `qwen4`. It has its own
stack (`stacks/README.md`): `vllm-qwen4/` and `venv-qwen4/` beside Inkling's, which stay as
they are.

From the release (vLLM blog and recipe, 2026-12-04, not checked here): 35B parameters, 3B
active, plus a 20B n-gram table (20.5 GB in FP8, kept off the GPU) and a 2B MTP drafter;
1,048,576 tokens of context; 10 layers keep K and V; `model_type` `qwen4_moe` (transformers
5.26 or main: the 5.23 here has only `qwen4_exp`, the same design under its earlier name,
`vllm/models/qwen4_exp` in Inkling's checkout); official support is Hopper and Blackwell.

Target (owner, 2026-12-05, raised the same day from 128k): 100 tokens/s decode and 2,500
tokens/s prefill, both measured at 150k tokens of context, on the 2080 Ti. 150k tokens are
about 1.65 GiB of K, V and index in FP8 over 10 layers (half in 4 bits), plus about 0.2 GiB
because the index stays bf16 below sm89 (`qsa_indexer.py` refuses FP8 there), so the weights
have to stay under about 15.6 GiB. Speeds at 150k mean the decode step with a full cache and
the last prefill chunk, not the average over a short prompt.

Looped adapters (owner, 2026-12-05: later, as an option). Recurrent-depth adapters for this
model exist (sliderforthewin/Looped-Qwen4-35B-A3B: layers 12-27 run 2 or 3 times, no LoRA,
a vLLM plugin; 56 or 72 layer passes per token instead of 40). Their gains are the author's
own numbers and an outside rerun did not reproduce them. Order: plain model on the card and
measured first; then the adapter through its plugin on our INT4 experts, with and without,
on `evals/agentic_bench.sh`; only if it helps, recalibrate the experts with the looped
passes included. Not part of the speed target.

The fit was the open question (35B at INT4 g128 is about 17 GiB, which with the overheads
measured on Inkling left about 0.5 GiB of cache on 22 GB, before the drafter): answered in
Q0c-Q0e (dense matrices and head INT8 at load, embeddings in host RAM, the n-gram table on
disk, the cache in host RAM for 400k).

- Q0. On the host: `STACK=qwen4 BASE=<tag> scripts/setup-vllm.sh`, `STACK=qwen4
  scripts/build-vllm.sh`, download the checkpoint into `models/`. Then
  `prepare/checkpoint_budget.py models/<name>` (its name rules were written for
  `qwen4_exp`: check the families it prints). Decides the format: INT4 everywhere, fewer
  bits on some experts, or experts read from host RAM.
- Q0b. Our own INT4 experts (owner, 2026-12-05: as close to FP8 as possible; no established
  publisher has a 4-bit checkpoint yet, a daily search watches for one). The FP8 original
  boots on no 22 GB card (experts 30 GiB) and the host has 31 GB of RAM, so it runs through
  transformers' reference model one layer at a time: `prepare/qwen4_stream.py` (checked:
  equal to the reference on a random model; the real checkpoint on the CPU answers " Paris"),
  `prepare/qwen4_calib.py` (token sequences: 1.5M tokens, a third each of Hermes tool calls
  outside the quality battery's items, Magicoder code and UltraChat chat, the answers the
  datasets' own; Inkling's Italian Wikipedia and DocVQA pages are not in it),
  `prepare/qwen4_gptq.py calibrate|score` (GPTQ per layer, quantized experts carried forward;
  KL and top-token agreement against the original on held-out sequences, `--rtn` for the
  baseline). `tests/test_qwen4_stream.py` (CPU, venv-qwen4). The full run (2026-12-05, 3.5 hours on the
  card, about 5 minutes a layer) wrote `data/qwen4-int4/layer_NN.pt` (31 GB). Against the
  original on the 40 held-out transcripts (21,366 answer tokens):

  | experts | KL nats/token, mean | median | top token agrees | loss on the real next token |
  |---|---|---|---|---|
  | INT4 g128, GPTQ (ours) | 0.0129 | 0.0012 | 96.77% | -0.0023 +- 0.0017 |
  | INT4 g128, round to nearest | 0.0193 | 0.0020 | 95.68% | +0.0053 +- 0.0021 |

  For scale: an FP8 K/V cache alone is 0.0036 (Q2b). The experts' own output is off by 5%
  (layer 0) to 11% (layers 20-36) per layer, relative. Not tried: activation order, a finer
  damping, more tokens for the experts that saw few (some saw under 10 of 1.5M). Then: pack
  the layer files into the layout the server loads.
- Q0c. The checkpoint the card loads (2026-12-06). The FP8 checkpoint cannot boot here
  even with vLLM's load-time quantization (`--quantization-config`): the model builds the
  experts' parameters at the checkpoint's size before anything is quantized (out of memory
  in the constructor). In it only the routed experts (30.8 GiB) and the n-gram table
  (19.1 GiB) are FP8; the rest of the text model is bf16 (2.8B parameters, 5.3 GiB), and
  its config.json has no `quantization_config` at all. `prepare/qwen4_pack.py` writes a
  checkpoint with the INT4 experts in AutoAWQ's layout, which upstream's own AWQ method
  runs on Marlin (`MarlinExperts [w=int4]`; no model code changed for loading), the bf16
  tensors copied, the table's files linked (`ple_embedding_dtype` in the config), the
  drafter left out (its experts are FP8 and not calibrated). Checked on a random model
  in the released layout (`stacks/qwen4/tiny_model.py --released`): the sweep passes,
  and vLLM's next-token log-probabilities are off from the reference with the same
  experts by 0.07 nats at most, the same as an unquantized model served against the
  reference (`stacks/qwen4/check_pack.py`). On that 4-layer model prefill went from 511 to
  4,247 tokens/s and decode from 44 to 289: Triton's experts have no tensor cores on sm75,
  Marlin does (in fp16 there: the port casts, `marlin_moe_turing_fp16`).
  The real model (2026-12-06): packed into `data/Qwen4-35B-A3B-INT4` (23 GB; `models/`
  is read-only in the sandbox, move it there from the host), it serves on the card
  (`MODEL=data/Qwen4-35B-A3B-INT4 QUANT= GPU_UTIL=0.98 stacks/qwen4/serve_try.sh <name>
  --cpu-offload-gb 2.5 --cpu-offload-params linear_attn self_attn --max-num-batched-tokens
  2048`): 17.64 GiB of weights, a cache of 33,398 tokens at 8k context, " Paris" at 0.35
  after "The capital of France is" as the FP8 original through the reference. Against
  the reference with the same experts (`check_pack.py http`, five prompts of 9 to 2,600
  tokens): the same top token everywhere, KL under 0.001 nats over the server's top 20
  tokens where they hold its mass; their tail log-probabilities differ by up to 1.4 nats
  (bf16 kernels against fp32, not measured apart). The experts stay under 320 on real
  activations (fp16 holds 65,504). First speeds, a stopgap configuration (attention
  matrices in host RAM and copied in at each call, eager, nothing tuned): decode 4.5
  tokens/s, prefill 148.
  What that boot needed, and what is still a stopgap:
  - 15.6 GiB of experts and 5.3 GiB of bf16 are 20.9 of the card's 21.48 GiB (22,528 MiB
    less the driver's 528): loading alone ran out. `--gpu-memory-utilization` sizes the
    cache after the load and does not limit it.
  - Token embeddings in host memory: `TURING_EMBED_HOST=1` (the port; 0.95 GiB).
    `--cpu-offload-params` reaches the decoder layers only.
  - Stopgap: `--cpu-offload-gb 2.5` on `linear_attn self_attn` (2.42 GiB in host RAM,
    copied in per call). To replace by INT8 dense matrices at load, as Inkling
    (`ops/linear_w8.py`), 1.7 GiB saved.
  - The head stays bf16 (0.95 GiB): upstream's load-time INT4 head
    (`--quantization-config '{"targets":{"re:.*lm_head$":{"weight":
    "int4_per_group_32_asym"}}}'`) fails on an assertion in its Marlin kernel wrapper
    (`transform_w_s`, `BasevLLMParameter`). Ours to do, as Inkling's INT8 head.
  - The warmup's activations take 2.2 GiB with prefill chunks of 8,192 tokens: the boot
    used 2,048. To look at before the long-context budget is believed.
  - Chat needs the checkpoint's own tokenizer class (`--trust-remote-code`, now in
    `serve_try.sh`; without it: "the qwen4 tokenizer mode requires native chat
    encoding"). With it "What is 17 * 23?" gets 391; the reasoning and the answer come
    back as one string until `--reasoning-parser qwen4` is set (Q4).
- Q0d. Speed and context on the card (2026-12-06, the packed checkpoint, CUDA graphs,
  `stacks/qwen4/serve_try.sh` with `EAGER= QUANT= MODEL=data/Qwen4-35B-A3B-INT4
  --max-num-batched-tokens 1024 --kv-cache-dtype fp8 --kv-cache-memory <bytes>`;
  client-side, `stacks/qwen4/long_bench.py`): prefill 1,810 tokens/s at 8k and 1,780 at
  30k, decode 73 and 70 (100 with a 4k context: the decode index scores every column of
  the longest context the server allows). A 150k prompt fits and runs (158,924 tokens of
  FP8 cache in 1.75 GiB, 21.7 GiB used). Target: 100 and 2,500 at 150k. What got there,
  all in the port's commit (`stacks/qwen4/vllm.patch`):
  - Everything on the card: 18.13 GiB of weights. Dense matrices and head INT8 at load
    (`vllm/turing/linear_w8.py`, `TURING_W8`), embeddings in host RAM, n-gram table on disk.
  - bf16 products are 7 times slower than fp16 on Turing (no bf16 tensor cores: 8192 rows
    x 8192x2048, 35.9 ms against 5.2): the model stays bf16 and its large products go
    through fp16 (exact for bf16 inputs). `TURING_FP16` for small matrices kept in bf16.
  - CUDA graphs: decode 15 -> 100 tokens/s at short context (eager was launch-bound).
  - vLLM sizes the cache with a 1 GiB margin floor meant for large cards: an explicit
    `--kv-cache-memory`. The index allocates `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` (512) at
    every prefill step of every attention layer: 64.
  - The index's scores as one fp16 product a request (prefill and decode,
    `_prefill_logits_fp16`): the Triton kernel's time grew with the context.
  - The sparse attention on tensor cores for prefill rows: `kernels/sm75/qsa_attention.cu`
    (`STACK=qwen4 scripts/build-sm75-kernels.sh`, `TURING_SM75_LIB`,
    `vllm/turing/qsa_sm75.py`): 25 -> 7.8 ms a layer for 1,024 rows. Equal to the Triton
    kernel within one bf16 step on random data.
  - Gotcha met: with an FP8 cache `reshape_and_cache_flash` stored zeros for bf16 keys
    and values on this card (no bf16 conversions below sm80), so attention read an empty
    cache and the model still answered. `check_pack.py` showed it (KL of 5 nats against
    the reference); keys and values are cast to fp16 before the write. Check numerics
    after every cache or kernel change, not only that it runs.
  Prefill profile now (8k tokens, `stacks/qwen4/profile.sh`, kernel time 4.35 s): the
  linear attention's chunk kernel 1.32 s (Triton `tl.dot` on FMA, 32 blocks busy), the
  sparse attention 0.86, fp16 products 0.37, Marlin 0.36, `chunk_fwd_kernel_o` 0.32.
  Next: that chunk kernel on tensor cores; the decode index over the request's own
  columns; the MTP drafter (its experts are FP8: calibrate, pack); the held-out score
  of the INT8 matrices (`qwen4_gptq.py score --w8`); nsys in the sandbox needs the
  host's /opt/nvidia/nsight-systems/2025.3.2 mounted.
- Q0e. The 150k configuration (2026-12-06): `EAGER= QUANT= MODEL=data/Qwen4-35B-A3B-INT4
  MAX_LEN=155000 GPU_UTIL=0.99 stacks/qwen4/serve_try.sh <name> --max-num-batched-tokens
  2048 --kv-cache-dtype nvfp4 --kv-cache-memory 1503238553 --speculative-config
  '{"method":"mtp","num_speculative_tokens":3}'`: 156,597 tokens of cache, 21.9 GiB used.
  Client-side (`long_bench.py`, repetitive text, decode by subtraction):

  | context | prefill tokens/s | decode tokens/s |
  |---|---|---|
  | 8k | 2,373 | 130 |
  | 30k | 2,240 | 118 |
  | 60k | 2,122 | 110 |
  | 150k | 1,991 | 125 |

  (60k and 150k before the last kernel change.) With an FP8 cache and a 36k limit: 2,559
  at 8k, 2,463 at 30k. Since Q0d:
  - Linear attention's chunk recurrence and outputs on tensor cores
    (`kernels/sm75/gdn_chunk.cu`, `vllm/turing/gdn_sm75.py`): 5.7 -> 1.1 ms and 1.3 -> 0.7 ms a
    layer for 1,000 tokens; the state's products read an fp16 copy (Triton: bf16), 0.2-0.3%
    apart on random data.
  - Prefill chunks of 2,048 (4,096 runs out of memory).
  - The MTP drafter: in the packed checkpoint (`model-mtp.safetensors`, experts rounded
    to INT4, not calibrated), `--speculative-config`, embeddings in host RAM; 68-80% of
    drafted tokens accepted on the texts tried. Verify steps of 2-24 rows took bf16
    products for the router and gates: `TURING_FP16` sends them through fp16 (98 -> 136).
  - One-row INT8 products: tiles by shape (`gemv_tile`), 73 -> 80 without the drafter.
  - The 4-bit cache (upstream's nvfp4 layout) on this card: writer and attention in
    `kernels/sm75/qsa_attention.cu` (all rows; few rows split their keys over blocks
    and merge with the Triton merge kernel), `--kv-cache-dtype nvfp4`. Equal to a plain
    torch attention on the cache's bytes within bf16 rounding; the server against the
    reference with nvfp4-rounded keys and values: KL under 0.001. Its prefill kernel
    takes 20 ms a layer for 1,024 rows against 13 with FP8 bytes.
  - INT8 matrices on the held-out set (`score --w8`): alone KL 0.0049, 98.35%, loss
    +0.0001 +- 0.0011; with the INT4 experts 0.0131, 96.71%, -0.0010 +- 0.0018.
  - Gotcha met: the 4-bit path hands the output gate over as `[rows, heads * 256]`, the
    FP8 one as `[rows, heads, 256]`; with the flat one's strides the kernel gated every
    head but the first wrongly, and four of five test prompts still matched.
  - Decode, one user (2026-12-06; `stacks/qwen4/decode_bench.py`: prose, code and JSON
    answers of 400 tokens at temperature 0, drafter of 3). A step went from 25 ms to
    17.1, the mean from 107 tokens/s to 154 (prose 129, code 159, JSON 175; 40%, 58%
    and 66% of drafts accepted, 2.2 to 3.0 tokens a step):
    - INT8 linears of 2-24 rows on `w8_gemm.cu`'s `mma.sync` kernel, which now reads
      bf16 rows and writes bf16 (no casts): 25 -> 21.2 ms. One row and matrices of
      under 1,024 inputs stay on the Triton kernel (they tie or lose there).
    - The router, gates and `in_proj_ba` (bf16 weights) took a weight cast, an input
      cast, a cuBLAS product and an output cast per call from 2 rows, 350 copies a
      step: one kernel of fp32 FMAs in bf16. And upstream's fused prepare kernel (index
      prepare, QK norm, RoPE, gate, cache write) was off below sm_89 because the 4-bit
      store converts its scales with Triton's fp8 type: a software E4M3 there, byte for
      byte the CUDA store's (which is gone). Together 21.2 -> 19.0 ms.
    - A draft read the whole LM head (0.88 ms of a draft's 2.2: 509 MB at the card's
      bandwidth). `TURING_DRAFT_VOCAB` (`prepare/qwen4_draft_vocab.py`): the head's
      16-row tiles holding a frequent token (4,096 of 15,520: 99% of held-out tokens)
      or a token of the request; the rest score -inf. 0.27 ms a draft, acceptance
      unchanged, 19.0 -> 17.2 ms. The list is from the English calibration text: a
      language outside it loses drafts until its tokens have been seen in the request.
    - Measured and left: 2 drafts (19.7 ms a step) equal 3 (21.9) in tokens/s, 4 and 5
      lose (the MTP head's third token is accepted 20-40% of the time); the attention
      kernel's decode call is 150 us with 32 splits (16: 200); tiles of the small
      kernels (a step's time does not move with them under CUDA graphs).
    - What a step is now, by the eager profile: about 1,850 kernels; the INT8 layers
      and the experts read 3.7 GB at 4 rows (6.5 ms at the card's bandwidth), the
      verify step's head 0.9 ms. Left: the casts around Marlin (86 a step), the
      delta rule's `contiguous()` copies (90), the index's scores at decode (13 x 12
      kernels, and a gather of every compressed key).
  - 200k of context (2026-12-06). With 1.70 GiB of cache the first prefill step ran out
    of memory with 0.3-0.5 GiB "reserved by PyTorch but unallocated": loading replaces
    checkpoint tensors by smaller ones (INT8 codes, repacked experts) written into
    parts of the blocks others left, and what is left of a split block is neither
    returned to the card nor large enough for a prefill's 30-100 MiB buffers.
    `TURING_COMPACT=1` (`vllm/turing/memory.py`): after the load each tensor of 1 MiB or
    more goes through host memory into a block of its own (625 tensors, 9 s). Then:
    200k without the prefix cache (a 195k prompt: prefill 2,090 tokens/s, decode 168),
    170k with it (150k: prefill 2,046, decode 164 on a prefix hit; 30k: 2,355).
    `serve.sh`: 170k by default, `MAX_LEN=200000 PREFIX_CACHE=0`. The cache is 8.98 KB
    a token; what a prefill step needs beside it is about 0.55 GiB at 2,048 tokens.
    Gotcha met: the repeated sentence the benches send fit, a 100k prompt of real text
    (the calibration transcripts, as token ids) did not: the index's scores of all four
    heads at once, 120 MiB. A head at a time now; real text at 200k: 2,062 tokens/s at
    100k, 1,913 at 195k (the repeated sentence: 2,214 and 2,090). Check memory limits
    with real text.
  - The index's scores at decode: a CUDA graph fixes their width at the longest context,
    so a step gathered and cast every compressed key of the table in every attention
    layer (8 kernels over 11 MB at 170k: a step took 20.1 ms with a 170k limit against
    17.1 with 40k). `qsa_index_scores_kernel` reads the paged bf16 keys as they are,
    `mma.sync` fragments built from global memory (with shared memory an SM holds 7
    such warps: 115 us; without: 46 us for 4 rows and 43k columns). 16.8 ms a step at
    the 170k limit: 135, 156 and 176 tokens/s on prose, code and JSON; 187 at 150k of
    context (the repeated sentence). Gotcha met: a branch around `mma.sync` (rows past
    the end in one arm) hangs the kernel, the warp must run it together.
  - The sparse attention in registers (2026-12-06). It was 35% of a prefill (60k, eager
    profile: 9.6 s of 27.6). The `wmma` kernel kept a warp's query, decoded keys and
    probabilities in shared memory, 14 KB: four warps on an SM, 16 us an iteration of
    16 keys. Now on `mma.sync.m16n8k8` with nothing shared: the 8 query heads of a row
    and KV head as the N side (a full fragment), keys as the M side of S = K Q^T and
    as the 8 inputs of O^T += V^T P, 4-bit codes decoded into the operands' registers.
    1,024 rows: 14.7 -> 3.6 ms (4-bit), 9.4 -> 2.1 (FP8); a decode call 111 -> 60 us.
    Same error against an fp64 attention as before (`tests/test_qwen4_kernels.py`); on
    the model its outputs differ from the old kernel's by one bf16 step at most, and
    the 9-token prompt of `check_pack.py` moves from 0.004 to 0.014 nats (the others
    stay under 0.001): that prompt amplifies a rounding. GSM8K 59/60 as before, the
    agentic bench 93/95 (92 before), no stray token in 32 sampled code answers. Prefill with `serve.sh`'s defaults: 2,934 tokens/s at 8k, 2,637 at
    150k (the benches' repeated sentence); real text 2,540 at 30k, 2,381 at 150k.
    Measured first, not built: sharing a tile's keys between rows. Neighbouring rows
    share 60-68% of their 512 blocks at 30k of real text (the union of 16 rows: 1,600
    blocks, of 64: 2,500), so a shared tile computes 3 to 5 times the scores it needs.
  - Prefill after that kernel (30k, eager profile, 10.1 s of kernels): fp16 products
    23%, the delta rule 25% (`gdn_chunk_h` 9%, `gdn_chunk_o` 6%), the experts 15%, the
    attention 12%, copies 11%. A 30k prefill copied 291 GiB, by call site (a
    `sitecustomize` that wraps `Tensor.to/contiguous/copy_`): the hyper-connection's
    normalized streams cast to fp16 for their INT8 product, 2 x 32 MiB a layer, and the
    product's result cast back; the experts' 8 outputs a token cast to bf16 before
    their sum. Three changes, 2,843 -> 3,069 tokens/s at 30k (8k: 3,145; real text
    2,686 at 30k and 2,510 at 150k):
    - the hyper-connection's norm kernels write fp16 at prefill sizes
      (`linear_w8.product_dtype`; they take their type from their pointers), its two
      INT8 products run without a cast on either side and the gated mix writes bf16;
    - the experts' outputs are summed in fp16 and the sum is cast;
    - a step's short segment before a block boundary (the prefix cache's state
      snapshot) went to the Triton delta-rule kernels (under 256 tokens): the
      tensor-core ones from 64.
    GSM8K 59/60, agentic bench 93/95, sampling check clean, logits as before.
  - 2026-12-06, the delta rule and the experts (30k prefill: 3,069 -> 3,570 tokens/s,
    real text 2,686 -> 3,090):
    - `gdn_fused_kernel` (`kernels/sm75/gdn_chunk.cu`) replaces the two delta-rule
      kernels: the state lives in the fp32 accumulators of the warp that owns 16 of
      its rows (an accumulator tile is an A fragment as it stands), w, q and k of the
      chunk are staged once a block and read with ldmatrix, and the chunk's outputs
      come out of the same pass, so the per-chunk states (33 MiB a layer) are never
      written. 2,048 tokens: 1.2 + 0.8 ms -> 0.35 ms in the server (0.8 alone: a third
      is the staging's bf16 -> fp16). `tests/test_qwen4_kernels.py::test_delta_rule_chunks`.
    - The routed experts of a step of 1,024 tokens or more on Inkling's
      `moe_int4.cu` (`vllm/turing/moe_int4_sm75.py`, `TURING_MOE_INT4`): 1.36 -> 1.15 s
      of a 30k prefill, +3.5% on real text (its routing leaves more of Marlin's blocks
      padded), +0.6% on the benches' sentence.
    - Measured and dropped: a dense fp16 GEMM with fp16 accumulators for the INT8
      linears' prefill products (the design of `moe_int4.cu` without its
      dequantization). 57-62 TFLOPS against cuBLAS's 41 in runs of 20 calls, and the
      same 51 as cuBLAS after 8 s of either: a prefill holds the card at 250 W and
      1,600-1,700 MHz, and there the two are equal, at ten times cuBLAS's rounding
      error (2.3e-3 at k = 2048). In the server: no change. Time a kernel for
      seconds, or in the server, before believing a rate.
    - GSM8K 58/60, agentic bench 93/95, sampling check clean, logits as before.
    - The delta rule's preparation on tensor cores too (`gdn_kkt_kernel`,
      `gdn_wu_kernel`; `chunk_scaled_dot_kkt` 0.36 -> 0.05 ms for 2,048 tokens,
      `recompute_w_u` 0.22 -> 0.09): k k^T equal to Triton's to fp32 rounding, w and u
      to a bf16 tie (with a bf16 beta the reference rounds k beta to bf16 before the
      decay: kept). 30k: 3,570 -> 3,730 tokens/s; real text 3,180-3,300 over six
      prompts in a row (the card warms from 65 to 73 C over them: compare runs in
      the same order).
    - The MLP block's input cast once (`linear_w8.product_rows` in
      `Qwen4ExpSparseMoeBlock.forward`): the router, the shared expert's gate and
      first matrix and Marlin each cast the same 2,048 x 2,048 rows to fp16 (22 of the
      60 GiB a 49k prefill copied, by the `sitecustomize` tracer). They take fp16 rows
      now; the shared expert's output stays fp16 into the hyper-connection's kernel.
      Real text 3,215 -> 3,326.
    - The attention's 4-bit decode: a nibble went through shifts of a per-scale
      table of 8 values (about 35 integer operations an MMA, on SMs whose warps share
      the integer units); now a byte indexes a table of the 256 code pairs and one
      fp16 multiply applies the scale (exact: five significant bits). 1,024 rows at a
      steady clock 3.84 -> 2.87 ms, the same output bits; real text 3,326 -> 3,427,
      the benches' sentence 3,942.
    - The drafter's experts calibrated (`prepare/qwen4_mtp_gptq.py`; inputs captured
      from the port with `TURING_CAPTURE_MTP`, 303k rows of the calibration text): their
      output error on held-out rows 16.4% -> 7.3%, and no change in acceptance (41 /
      51 / 62% of drafts on prose / code / JSON, as before). By position: the first
      draft is accepted 80% of the time, the second 59% of those, the third 35% of
      those, the same with an FP8 cache: the head's own limit, not its precision.
      `data/Qwen4-35B-A3B-INT4/model-mtp.safetensors` is the calibrated one
      (the round-to-nearest one in `rtn/model-mtp.safetensors`: in the packed directory
      itself vLLM would load it too, before or after the calibrated one).
    - Quality on this build: GSM8K 58/60, sampling check clean, agentic bench 90/95 then
      the code suite again twice at temperature 0: 31 and 30 of 32 (28 in the first
      run), with different tasks failing each time: the suite's answers are not
      repeatable run to run (Marlin's row order, the drafts' batch sizes), so read it
      to within 2 tasks.
    - Prefill steps of 2,176 tokens, one block of the cache (`serve.sh`,
      `--max-num-batched-tokens`; 2,048 before). With the prefix cache a step may not
      cross a block boundary (the linear attention's state is kept there), so every
      block was a step of 128 tokens and one of 2,048: 41 layers of launches for 128
      tokens. `serve.sh`'s defaults, real text: 165k 3,069 -> 3,460 tokens/s, 30k
      3,405 -> 3,890 (without the prefix cache, 200k setting: 195k at 3,346, 30k at
      3,833); the same 21.8 GiB at the end. A cached prompt answers in 0.5 s. Warm
      against cold answers of a 30k prompt: the top token's log probability within
      0.007, the fourth and fifth candidates' within 0.1-0.5, with either step size
      (the state crosses steps in the cache's precision at other places).
      On that server: GSM8K 59/60, sampling check clean, tool calls 26/26, fixes 13/13;
      150k of real text at 3,485 tokens/s.
    - Where a 30k prefill is now (7.2 s of kernels): the INT8 linears' products on
      cuBLAS 31% (44 TFLOPS in the server, 51 alone at the power limit), experts 18%,
      attention 13%, hyper-connection kernels 6%, casts and copies 7%, INT8
      dequantization 4%, the delta rule 6%. One host sync a layer (the experts' plan)
      costs nothing measurable. Not done: fp16 into `o_proj` / `out_proj` (their 4,096-wide
      inputs are cast, about 1.5%); the attention's cache lookups divide by the page
      size and the ratio (shifts and a reciprocal: under 1%); folding V's scale into
      the probabilities (one multiply an MMA less, a rounding change).
  - 400k of context (2026-12-06): `HOST_CACHE_GIB=4.7 stacks/qwen4/serve.sh`. The model
    is trained for 1,048,576 positions. vLLM's HiSparse (experimental,
    `docs/design/hisparse.md` in the checkout, `--kv-transfer-config` with
    `HiSparseConnector`) keeps the sparse attention's K/V in pinned host RAM, with a hot
    buffer of the selected rows and the newest pages on the card; the index's keys and
    the linear attention's state stay on the card. What it took here:
    - the 4-bit cache has no host tier ("QSA NVFP4 does not support HiSparse"): FP8,
      11.3 KB a token in host RAM (4.7 GiB holds 446k tokens);
    - the resolver's kernel keeps its tables in shared memory: 85 KB for a verify
      step of 4 rows, 64 KB on Turing. Two drafts (3 rows) and a hot buffer of 6,528
      rows fit (`--attention-config`), three need a change to `csrc/hisparse_kernels.cu`;
    - a prefill step stages the whole context on the card for each attention layer:
      one buffer for all of them now and no second copy (the vLLM patch), or a 250k
      prompt ran out of memory.
    Measured with `serve.sh` in that mode: a chat prompt of 389,352 tokens of real
    text with three facts planted at 3%, 50% and 93% of it, all three returned; its
    prefill 2,339 tokens/s (30k: 3,840; tokens 150k-390k: 2,010: each step copies the
    context from host RAM, 11 layers x 1 KB a token); decode 136 tokens/s at short
    context (a step 17.3 ms; two drafts) and about 95 at 390k; 21.8 GB on the card,
    13 GiB of host RAM in use. Against the ordinary FP8 cache at 3k, 30k and 100k:
    the same top token, 0.003-0.006 nats over the top 20. GSM8K 58/60, sampling check
    clean, agentic bench 91/95. The default (170k, 4-bit, three drafts) is the faster
    one below 200k. Not tried: more than 400k (1M would be 11.5 GiB of host RAM and a
    1 GiB staging buffer); the hit and miss counters of the hot buffer read 0 for
    this model.
  - The model's whole context, 1,048,576 tokens (2026-12-06):
    `HOST_CACHE_GIB=11.1 MAX_LEN=1048576 stacks/qwen4/serve.sh`. A chat prompt of
    1,005,239 tokens of real text, three planted facts returned; prefill 977 s (1,028
    tokens/s), a second question on the cached prompt 600 tokens in 10 s; 21.98 GB on
    the card, 18 GiB of host RAM in use (11.1 pinned). Four attempts, each out of
    memory further in (at the first step of 800k, then at 650k and 980k of 1M):
    - the staged context was 1 KB a token on the card: one K/V head at a time now
      (the rows are head-major, the gather kernel takes any row width), 0.5 GiB at 1M;
    - the index's prefill scores gathered and cast every compressed key of the context
      for each chunk of rows (two copies, 128 MiB at 1M, 17 times a layer): one fp16
      copy a step, filled a few pages at a time into a buffer kept for the longest
      context (a buffer a step grows with it, and the allocator's freed sizes were
      284 MiB by 980k);
    - past 600k `serve.sh` takes steps of half a block (1,088) and half the index's
      score workspace: what a step of 2,176 needs beside the model does not fit with
      the 1.44 GiB of index keys and newest pages that stay on the card.
    Gotcha: the pool on the card bounds the cache together with the host's. At 400k
    with 5% over the limit a second question evicted the 389k prompt it shared (166 s
    instead of 7): `serve.sh` gives 10% there; at 1M there is no room for that, and
    the 1.005M prompt was reused with 1%. Decode in this mode: 136 tokens/s at short
    context, 120 at 375k, about 60 at 1M. Open: that, and steps of a whole block at 1M.
  - `serve.sh`'s default is the 400k host-cache mode since 2026-12-06 (the owner's call),
    and so is `qwen4` behind `scripts/serve-switch.sh`: `HOST_CACHE_GIB` defaults to
    4.7, `HOST_CACHE_GIB=` is the card-only mode (170k, 4-bit cache, three drafts,
    154 tokens/s against 135). Earlier entries' "`serve.sh`'s defaults" are that
    card-only mode. `qwen4-fast` in `scripts/models.toml` was that mode by name (gone
    since 2026-12-08: it no longer fit the card, see "Images and two requests"). A server
    answers only to the names it was started with (the switcher forwards the body as
    it is), so `serve.sh` takes `SERVED_ALIASES` and the entries set them: the alias
    `qwen4-35b-a3b` was in the config before and vLLM would have refused it. A real
    switch through `model_switch.py` on a test port: `qwen4-fast` up in 59 s, a
    request for `qwen4-35b-a3b` stopped it and had the 400k server up in 60 s, both
    answered, and the card was free after `/switch/unload`. Not tried: Clef and
    Inkling in the same run, the speed proxy with Qwen4.
  - Gotcha met on the host (2026-12-06): every Qwen4 boot behind the switcher died in the
    warm-up with `Triton Error [CUDA]: out of memory`, six in a row, while the sandbox
    booted the same checkout. vLLM keeps Triton's autotuning results on disk
    (`TRITON_CACHE_AUTOTUNING=1`, `~/.triton/cache`); the sandbox had them from early
    boots at 8k of context, the host had none and benchmarked the candidates of
    `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` (the warm-up's 4-token prefill
    takes the Triton delta rule) with the card already full. `serve.sh` sets
    `VLLM_TRITON_FORCE_FIRST_CONFIG=1`: the autotuned kernels are the delta rule's
    Triton ones, which only see segments under 64 tokens here. Not yet confirmed on
    the host when written. A test in the sandbox says nothing about a first boot
    elsewhere unless `TRITON_CACHE_DIR` points at an empty directory.
  - Where this stopped (2026-12-06, the owner's call: 1M is shelved, 500k is next):
    - 500k: not run. `HOST_CACHE_GIB=5.9 MAX_LEN=500000 stacks/qwen4/serve.sh` is what
      to try first (94.9k tokens a GiB of host cache plus 10%; steps stay 2,176 under
      600k). Check a prompt near the limit with planted facts, a second question on
      it (the prefix must be reused: the card's pool needs its 10%), and memory.
    - Decode in the host-cache mode, done 2026-12-08: 136 -> 196 tokens/s at short
      context, a step 17.3 -> 12.1 ms (README, "Decode, 2026-12-08"; the port's commit
      message has each change and its saving). Still open there: the attention at
      decode on the Triton kernel (HiSparse hands decode rows as physical row ids with
      `valid_counts`, which the CUDA kernel does not take yet: the Triton branch is
      `PHYSICAL_BLOCK_STRIDE` in `ops/qsa.py`; add a physical-row mode to `QsaArgs`,
      abi 5), and a third draft (the resolver's hash entries packed,
      `csrc/hisparse_kernels.cu`, a vLLM rebuild). Measured left in a step: Marlin's
      decode experts at about 440 GB/s (the INT8 linears reach 520), 945 kernels in the
      step's graph and 55 eager launches before it, and about 0.1 ms of the n-gram
      rows' read that layer 0 does not hide (48 cold rows take 315 us of the drive's
      time). A further 1.1% off a step is prepared outside git (`.local/decode-wip-*`):
      in_proj_ba in in_proj_qkvz's launch, and the GDN builders' state indices bound
      to MRV2's buffer instead of 33 copies a step. Alone, the top-k is 33-49 us at any
      width and the index's scores 149 us for 3 rows at 262k columns (1M tokens), so
      depth costs about 2 ms a step at 1M; a deep prompt's first token also recomputes
      up to a block past the last page boundary, staging the context for it. Decode at
      1M was not measured cleanly (the run was stopped).
  - Images and two requests (2026-12-08): `serve.sh` serves images by default (`IMAGES=0`
    for text only) and two requests at a time (`MAX_SEQS`). The vision tower (446M
    parameters, 843 MiB in fp16) waits in pinned host RAM and each layer's weights are
    copied in for each image, as Inkling's `HYPERINKLING_VISION_HOST`
    (`TURING_VISION_HOST=1`, `vllm/turing/memory.py` `stream_from_host`); `pos_embed`
    and `patch_embed` stay on the card. On Turing the tower runs in fp16: against the
    fp32 tower on three pages (transformers' tower, SDPA), fp16 0.7-1.2% relative error
    and 0.42 s a page, bf16 5.8-8.7% and 32 s with 5.7 GB of attention scores (no
    memory-efficient SDPA kernel for bf16 below sm80). Pages are scaled to 1.6 MP
    (`IMAGE_MAX_PIXELS`: about 1,600 tokens). At 400k: boot 91 s under the sampling
    profiler (weights read in 24 s instead of about 21), the cache the same 445,652
    tokens; DocVQA 0.935 +- 0.017 (`bench/quality_battery.py`, 200 pages, strict JSON
    100%; Inkling 0.936), a page's short answer in about 1 s. Two answers at once each
    stream at 85% of one alone (1.7x together), the same beside an image request.
    Gotcha met: vLLM's `support_torch_compile` decorator calls a decorated module's
    `forward` directly when it does not compile (the vision blocks), so hooks on the
    block never run. The first version hooked the blocks, and the encoder's profiling
    run met empty weights (`mat2 must be a matrix, got 1-D tensor`), which took the
    switcher's Qwen4 down. The hooks go on the layers that own the weights
    (`QKVParallelLinear` and the like, always called through `__call__`);
    `tests/test_qwen4_kernels.py::test_stream_from_host` calls a block's `forward` the
    same way. Also fixed: `compact` kept its staging buffer's pool alive through the
    last tensor's view of it (`test_compact` checks that the memory comes back).
    The card-only mode (`HOST_CACHE_GIB=`) no longer boots: on 2026-12-08 it ran out of
    memory capturing the drafter's prefill graphs with its 1.83 GB of cache, with one
    slot and no images too (it booted on 2026-12-06 in the switch test above; what grew
    since is not known). It bought about 14% of decode for 230k less context, so
    `qwen4-fast` left `scripts/models.toml` (the owner's call). To bring it back: a
    smaller `KV_BYTES` and `MAX_LEN` (not measured).
  Goals of 2026-12-05 (100 tokens/s decode and 2,500 prefill at 150k): 199 and 2,637 on
  the text they were set with; real text at 150k: 2,510. Open: agentic bench with FP8 against 4-bit.
- Q1. Boot it short and eager on the card. Known blockers in `qwen4_exp`, from reading the
  code, none run; recheck each against the release's code: routed experts are DeepGEMM
  MegaMoE (MXFP8/MXFP4, Hopper and Blackwell only) -> Marlin INT4, as Inkling
  (`ops/moe_marlin.py`, `prepare/gptq_experts.py`; community GPTQ-Int4 and AutoRound W4A16
  checkpoints exist, and an `SM86-Fast` one: read their cards first); `hc_down_silu` and
  the low-latency GEMMs are CuTe DSL (sm90+, gated on capability 90, the fallback is
  untested here); QSA sparse attention is Triton with a byte-decode FP8 path below sm89,
  written for sm80 (tiles against 64 KB of shared memory: an offline check like
  `bench/sm75_compile.py`); the cache is NVFP4 upstream, FP8 through `ops/e4m3.py` here
  unless 4 bits can be decoded as cheaply; fp16 instead of bf16.
- Q2. Memory: n-gram table from disk (`--engram-config '{"disk_offload": true}'`: 31 GB of
  host RAM do not hold it pinned beside the rest), token embeddings INT8 in host RAM, head
  and other matrices INT8, vision tower in host RAM or left out (text only).
- Q2b. A 4-bit K/V cache (owner, 2026-12-05: more context, if the loss is negligible).
  Upstream has one, `--kv-cache-dtype nvfp4`: e2m1 codes and one e4m3 scale per 16 elements,
  4.5 bits against FP8's 8 (150k tokens: 0.80 GiB of K and V against 1.43), allowed for this
  architecture alone and called QAT in the code (the model is said to be trained with it);
  its kernel needs sm89 (`qsa.py`), so the decode is ours to write (nibble -> fp16 through a
  16-entry table, times the group's scale, before the MMA). Measured on the original
  checkpoint (`prepare/qwen4_kvcache.py`: the reference model with keys and values rounded
  on their way into attention; 40 held-out transcripts, 21,366 answer tokens, against
  unrounded; the index's keys untouched):

  | format | bits | KL nats/token | top token agrees | loss on the real next token |
  |---|---|---|---|---|
  | bf16 | 16 | 0.0018 | 99.08% | -0.0007 +- 0.0006 |
  | integers, scale per head | 8.06 | 0.0025 | 98.83% | -0.0005 +- 0.0008 |
  | FP8 e4m3 | 8 | 0.0036 | 98.46% | 0.0000 +- 0.0010 |
  | integers, scale per 16 | 6.5 | 0.0031 | 98.61% | -0.0003 +- 0.0010 |
  | integers, scale per head | 6.06 | 0.0036 | 98.37% | 0.0000 +- 0.0011 |
  | integers, scale per 16 | 5.5 | 0.0041 | 98.36% | -0.0026 +- 0.0011 |
  | nvfp4 | 4.5 | 0.0070 | 98.02% | -0.0025 +- 0.0016 |
  | integers, scale per 16 | 4.5 | 0.0068 | 97.80% | +0.0006 +- 0.0014 |

  The same order on the 10 longest calibration transcripts (4,096 tokens, the sparse index
  active): bf16 0.0015, FP8 0.0031, nvfp4 0.0058. Keys and values share nvfp4's distance
  equally (either alone in 4 bits, the other FP8: 0.0052 and 0.0051). Reading: 4 bits move
  the predictions twice as far as FP8 but not away from the text (no format changes the
  loss beyond its error bar, about 0.2% of it); a 6-bit integer grid with one scale per
  head equals FP8 at 3/4 of its size, because e4m3 keeps three mantissa bits whatever the
  magnitude. Plan: nvfp4's layout on the card with FP8 as a switch, then
  `evals/agentic_bench.sh` with each; the 6-bit integers (1.08 GiB at 150k) if the tasks
  tell them apart. Gotcha met: the checkpoint is not trained to predict system, user or
  tool turns (loss about 6 nats there against under 1 on its own; it often predicts
  `<|endoftext|>`), and those positions move with any rounding: every score here and in
  `qwen4_gptq.py score` counts the assistant's tokens only (`qwen4_calib.answer_masks`).
- Q3. Speed: the model's own MTP drafter (3 tokens) if 2B more fit; W8 `mma.sync` kernels
  for decode-size linears; QSA and the GDN linear attention under nsys.
- Q4. Serving: a `[models.qwen4]` entry in `scripts/models.toml` with its own serve script
  (`--tool-call-parser qwen4 --reasoning-parser qwen4`); the speed proxy's effort
  translation per model (Qwen4 has four levels: off, low, high, xhigh).

  - Open since 2026-12-11, the owner's calls:
    - One slot until the RAM is in. Asked for: `MAX_SEQS = "1"` in Qwen4's entry of
      `scripts/models.toml` (and its description). Not made yet: the card was serving,
      and one slot with 400k, images and the host cache has never booted (an untested
      config change once left Qwen4 in a crash loop behind the switcher). When the
      switcher is stopped: boot `MAX_SEQS=1 stacks/qwen4/serve.sh` on a test port
      (a chat, an image, a deep prompt, ~4 minutes), then edit, commit, and the owner
      restarts the switcher (it reads models.toml at its start). Why one slot: sessions
      are used one at a time; a 390k conversation holds 73% of the card's pool (about 150
      blocks a request plus one per 2,176 tokens, of 450), the host pool holds 445k tokens
      for all of them, and two long sessions taking turns evict each other's cache (3.5M
      prompt tokens re-read in 312 requests on 2026-12-10/11, hit rate 77.7%). Hermes:
      context 400,000, `compression.threshold_tokens` 300,000 (its default at 75%), the
      compression timeout 300 s (a 300k re-read takes two minutes). After the RAM: a
      larger host pool, part of the 620 MiB won back on 2026-12-10 for the card's pool,
      two slots again, and where eviction starts measured (two sessions of ~200-300k
      warm while taking turns); 500k-600k retried with one slot against two.
    - The commits' author. The sandbox exports GIT_AUTHOR_* and GIT_COMMITTER_* as
      "Claude (sandbox)", which override git config: every commit made there carried that
      identity. On 2026-12-11 main's own 30 commits (from the Qwen4 stack's first, of
      2026-12-06; those the community HyperInkling history does not have) were rewritten
      to the owner's GitHub identity, author and committer, trees and dates unchanged
      (the backup branch of the old main is deleted), and the vllm-qwen4 port's commit and
      the patch's From line with them; both repositories' local config carries the
      identity for the host. Pushed by the owner the same day (`git push
      --force-with-lease origin main`: 20 of the commits were on GitHub under the old
      identity) and checked on GitHub. Not rewritten: the 132 commits shared with HyperInkling-Turing
      ("Claude" and "Claude (sandbox)"), public there; changing them means both
      repositories together. Local work branches (decode-wip and the others) still sit on
      the old commits: rebase one onto the new main before merging it. Commits from the
      sandbox need the identity passed on each `git commit`.

## To consider

56. **A server-side brake on reasoning loops** [NS]: vLLM has `repetition_detection` (per
    request) and `thinking_token_budget` (needs `--reasoning-config`). As wizard options, after
    checking them with DSpark and tool calls, if loops remain at temperature 1.0.
57. **Public cases for `bench/loop_eval.py`** [NS]: loops were measured on one private
    session, too few cases to publish rates; synthetic agent transcripts (8k-100k tokens) would
    make them repeatable.

## Tried and dropped

- INT4 attention projections and LM head on the 2080 Ti (PR #6, closed; the code is in its
  history): a dot-free INT4 GEMV (nibble planes, magic-number dequant, clip search, g32-128)
  against the INT8 one, fixed verify k=4, headless. Decode at 90k: 37.4 ms/step INT8, 42.7
  head INT4, 44.8 attention INT4, 49.6 both. Per call INT4 wins only at 1 row (1.1-1.25x); at
  5-8 rows (verify) it ties or loses even at the best searched tile, as both GEMVs are compute
  bound there (INT8 ~270 GB/s, INT4 ~136, of ~600): fewer bytes buy nothing on this path.
  KL median against the INT8 server (bench/kl/corpus.json): head 0.0006 (top-1 97.7%),
  attention 0.0045 (94.6%), both 0.0054. Only gain: context 128k -> 141k (head or attention),
  153k (both). A faster verify-size GEMV would need tensor cores (wmma), not fewer bits:
  done since, `kernels/sm75/w8_gemm.cu` (NOTES.md), 90k decode 42.9 -> 39.4 ms a step.
- Fewer bits, KL median (as served 0.0031, round to nearest with clip search): attention INT4
  0.0081 (g32 0.0064, only layers 0-5 and 18-23 0.0048, g32 there 0.0042), INT6 0.0036; LM head
  INT4 0.0042 (g64 0.0039) for ~13k tokens of context and a slower kernel; 3-bit for the 32 / 64
  / 128 least-routed experts 0.0040 / 0.0060 / 0.0138, 2-bit for 16 0.0040.
- Least-routed experts in host RAM [BS]: routing is flat (the 8 rarest of 128 take 1.7% of the
  routes, 32 take 11%, 64 29%): 8 experts free ~0.75 GiB and cost ~1 ms per decoded token.
- DSpark tuned for temperature 1.0: adaptive candidates 1,2,4,7 / 1,2,3,4,5,7 / 1,2,3, greedy
  drafts and no lookup are within noise of the defaults or worse; `SPEC=off` is 5% (chat) to
  2.1x (structured) slower.
- A bf16 drafter (a bound for drafter GPTQ): 1-9% slower at one request, +4% at 6 (noise).
- Padding of the drafter's sliding-window layers: ~15 MiB per live request (~850 tokens).
- Against club-3090's image [C3] (`single-fast`, release checkpoint, 100k limit, NBT 512, 2 requests), decode of one
  request at temperature 1.0, `bench/spec_bench.py`: chat 86 tok/s (here 144), code 144 (227),
  struct 195 (288), prose 90 (157), doc 178 (246); KV pool 113k tokens (268k).
- `NBT` above 2048: 3072 costs ~27k tokens of context and gives +1-2% prefill at 8k and 32k;
  4096 ~65k and +5-6%. With the KV overflow in host RAM (2 GiB) the context goes 370k -> 342k and a 299k request decodes
  at 35 tok/s instead of 52 (more of it in RAM) with no faster prefill. With 18 the cost per
  chunk is the same and its KL does not depend on the chunk (0.0034 at 2048 and 3072).
- KV overflow in host RAM [CD]: works, left out by choice (branch `hyperinkling/kv-host` of the
  local `vllm/`). Blocks past the GPU's in host memory mapped in the same address range, prefill
  through a GPU stage; lossless (KL scores and greedy text identical to the GPU-only ones).
  Longest request 318k with 1 GiB, 370k with 2, 421k with 3. Past the GPU's share decode pays
  ~0.7 ms per step per 1k tokens in RAM: at 1 GiB 130 tok/s at 266k and 63 at 299k, at 3 GiB 49
  at 299k and 23 at 401k (154 at 266k all on the GPU, 76 at 308k with `SPEC=off`).
- The whole KV in host RAM: dense global attention reads all of it at each step (25 GB/s over
  PCIe against 900); CD's engine can because its attention is sparse.
- Loop-core attention (layers 6-17) in bf16, as [hxyulin's recipe](https://huggingface.co/hxyulin/Inkling-2-Mini-Outer-Attention-FP8)
  does: all load-time conversions and the FP8 KV together cost 0.0001 of KL median (0.0030 ->
  0.0031), for ~17k tokens of context.
- Verify-side MoE kernel work [NS]: Marlin already reads ~900 GB/s; a second verified token
  costs less than double because tokens share experts. A warp-GEMV MoE for 1-4 tokens [AX]
  reaches ~390 GB/s per expert: below Marlin here.
- W8 attention/head kernels [NS, item 35]: up to 32 rows they read 75-90% of bandwidth
  (qkvr 765-800 GB/s, the head 870-930); past 32 rows they are bound by the dequant and
  MMAs (qkvr at 96 rows ~62 TFLOPS). Ordering the grid so row tiles of a column run
  together (weights from L2) changed nothing. Left: o (few column tiles), <1% of a step.
- SiTU fused into the experts' w13 epilogue [AX, item 34]: `_swiglu_kernel` is 0.12 ms of a
  22 ms step at 6 requests (0.5%), and each try rebuilds Marlin's C++.
- Screening the Markov head on the base logits' top-k [BS]: acceptance collapsed (counting
  6.6 -> 2.9 tokens/step); the right token comes from the Markov bias.
- A drafter-only INT4 copy of the LM head [HQ / BS 2-bit screen]: -1.5% step time for 0.23
  GiB; revisit with 13.
- vLLM's adaptive verification as shipped: the sconv backend refuses varlen decode graphs
  (7 is the way).
- HyperQwen's `kv-cache-seat-budget` (its `KVCacheGroup` API differs here),
  `terminal-request-progress` (does not apply), `tokenize-v1-route` (not needed).
- The release's MXFP8 experts on layers 20-23 [BS]: KL median
  0.0027 vs 0.0030 (noise floor 0.0003), top-1 92.5% vs 92.35%, for +1.94 GiB (~110k tokens
  of context); layer 23 alone changes nothing.
- A draft vocabulary subset [HQ `qwen3_5-mtp-draft-vocab`]: base logits and Markov fold on
  the 32k or 48k most frequent head rows. Steps 5% shorter, acceptance lower (extraction
  bench 42.5% -> 34-35%, struct -5 to -12%); document text needs the full vocabulary.
- Context lookup at the default verify length: +2% while copying (the drafter copies tables
  well on its own); it pays with the adaptive length (on by default, `ops/lookup.py`).
